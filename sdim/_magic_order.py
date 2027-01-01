"""
The active width of a circuit with T gates, and orders of its gates that lower it.

A simulator that keeps the state vector of the qudits outside the stabilizer part needs q**k amplitudes for
k such qudits.  k is the active width, and it depends on the order of the T gates and measurements.  This
module computes it from the circuit alone, without a state and at every prime q.  `sdim.magic` keeps no
state vector for the circuits it accepts (its laws are linear algebra over F_q), so nothing here runs when
it samples.

The reduced problem
-------------------
Records and resets are deferred: a record is the Z of a fresh qudit, and a reset gives a fresh qudit.  The
circuit is then a stabilizer state, a list of rotations about Paulis P_1, ..., P_m (the axes of the T gates,
all pushed to one time) and the detectors and observables O_1, ..., O_n, which commute with each other.
Faults only change signs, so they play no part.

* Two rotations may swap when their axes commute.
* Only the algebra of the P's and O's matters.  A combination that commutes with all of them and stabilizes the
  first state is a number, so the problem lives in a symplectic space W of dimension 2r (see `reduced`).
* The start is the group S of the stabilizers in W.  Where it is not maximal the state is mixed, and it is
  taken as one half of a pure state (see `pure`).
* A rotation about P keeps the part of S that commutes with P, so the width r - dim S grows by one or not
  at all.
* A Pauli that commutes with the rotations left and the outputs can be measured without a change of the law.
  Where it commutes with S as well, it joins S and the width falls.  This is how an output is read early, and
  how a qudit that nothing reads any more leaves the state.  Where it does not, it takes the place of a
  stabilizer, the width stays, and a rotation that needed a new qudit may no longer need one.

The width is the structural one: rotations are taken as general, and T gates about one axis are not merged.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._observable_sums import one_added_up

__all__: list = []


def _reduce(rows: np.ndarray, q: int) -> tuple:
    """The reduced row echelon form of `rows` over F_q without its zero rows, and the pivot columns."""
    a = np.array(rows, dtype=np.int64) % q
    pivots: list = []
    for col in range(a.shape[1]):
        top = len(pivots)
        if top == len(a):
            break
        hit = np.flatnonzero(a[top:, col])
        if not len(hit):
            continue
        if hit[0]:
            a[[top, top + hit[0]]] = a[[top + hit[0], top]]
        if a[top, col] != 1:
            a[top] = a[top] * pow(int(a[top, col]), -1, q) % q
        others = np.flatnonzero(a[:, col])
        others = others[others != top]
        a[others] = (a[others] - a[others, col, None] * a[top] % q) % q
        pivots.append(col)
    return a[:len(pivots)], pivots


def _kernel(rows: np.ndarray, q: int) -> np.ndarray:
    """A basis of the vectors v with rows @ v = 0 over F_q, one per row."""
    n = rows.shape[1]
    a, pivots = _reduce(rows, q)
    free = [c for c in range(n) if c not in set(pivots)]
    out = np.zeros((len(free), n), dtype=np.int64)
    for k, c in enumerate(free):
        out[k, c] = 1
        out[k, pivots] = -a[:, c] % q
    return out


def _dot(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """a @ b over F_q, without overflow for q below 2**31."""
    if q < 1 << 20 and a.shape[1] < 1 << 23:
        return a @ b % q
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.int64)
    for k in range(a.shape[1]):
        out = (out + a[:, k, None] * b[k] % q) % q
    return out


class Rotations(NamedTuple):
    """
    The reduced problem of a circuit.

    Attributes:
        q (int): The qudit dimension.
        form (np.ndarray): The symplectic form of W, a 2r x 2r matrix.
        axes (np.ndarray): The axes of the rotations in circuit order, one row each.
        outputs (np.ndarray): The detectors and then the observables.
        start (np.ndarray): A basis of the stabilizers of the first state.
    """

    q: int
    form: np.ndarray
    axes: np.ndarray
    outputs: np.ndarray
    start: np.ndarray

    @property
    def half(self) -> int:
        return len(self.form) // 2


def partners(q: int, commutators: np.ndarray, coins: np.ndarray, num_axes: int) -> np.ndarray:
    """
    The commutators of the axes and outputs with a partner for each coin that is not measured at the start.

    A coin is a combination of axes and outputs that commutes with all of them and does not stabilize the first
    state.  It is random and never changes, so it could be measured at the start.  Later measurements may want
    to fail to commute with it, once no rotation left needs it, and then it has to be unmeasured.  So it gets a
    partner, a Pauli that commutes with everything but the coin.  A coin made of outputs alone is needed to the
    end and gets none.

    Returns:
        np.ndarray: One row per axis or output, one column per partner.
    """
    size = len(commutators)
    centre = _kernel(commutators.T % q, q)
    if not len(centre):
        return np.zeros((size, 0), dtype=np.int64)
    # The combinations that are stabilizers, and those of the outputs alone.
    known = _dot(_kernel(_dot(centre, coins, q).T, q), centre, q) if coins.size else centre
    outputs = _dot(_kernel(centre[:, :num_axes].T, q), centre, q)
    fixed, _ = _reduce(np.vstack([known, outputs]), q)
    _, pivots = _reduce(np.vstack([fixed, centre]).T, q)
    free = centre[[k - len(fixed) for k in pivots if k >= len(fixed)]]
    # Solve (fixed, free) @ f = (0, 1).
    want = np.vstack([np.zeros((len(fixed), len(free)), dtype=np.int64), np.eye(len(free), dtype=np.int64)])
    solved, pivots = _reduce(np.hstack([np.vstack([fixed, free]), want]), q)
    out = np.zeros((size, len(free)), dtype=np.int64)
    out[pivots] = solved[:, size:]
    return out


def reduced(q: int, commutators: np.ndarray, coins: np.ndarray, num_axes: int) -> tuple:
    """
    The reduced problem from the commutators of the axes and outputs.

    Args:
        commutators (np.ndarray): The antisymmetric matrix of the axes and then the outputs.
        coins (np.ndarray): One row per axis or output. A combination of them stabilizes the first state
            when the same combination of these rows is zero.

    Returns:
        tuple: (Rotations, basis, partners), with the basis of W as positions among the axes, the outputs and
            then the `partners`.
    """
    j, f = commutators % q, partners(q, commutators, coins, num_axes)
    size, extra = f.shape
    j = np.block([[j, f], [-f.T % q, np.zeros((extra, extra), dtype=np.int64)]])
    coins = np.block([[coins % q, np.zeros((size, extra), dtype=np.int64)],
                      [np.zeros((extra, coins.shape[1]), dtype=np.int64), np.eye(extra, dtype=np.int64)]])
    _, basis = _reduce(j, q)
    form = j[np.ix_(basis, basis)]
    half = len(basis)
    # Solve x @ form = j[:, basis] for the coordinates x of every axis and output.
    if half:
        solved, _ = _reduce(np.hstack([form.T, j[:, basis].T]), q)
        x = solved[:, half:].T
        start, _ = _reduce(_dot(_kernel(coins.T, q), x, q), q) if coins.size else _reduce(x, q)
    else:
        x, start = np.zeros((len(j), 0), dtype=np.int64), np.zeros((0, 0), dtype=np.int64)
    return Rotations(q, form, x[:num_axes], x[num_axes:size], start), basis, f


def rotations_of(circuit) -> Rotations:
    """The reduced problem of an sdim circuit, also of one that `sdim.magic` refuses."""
    circuit = one_added_up(circuit)
    from . import _magic_qubit
    from .magic import _M, _M_X, _RESET, _Sweep

    sweep = _Sweep(circuit)
    q, n, gid = sweep.dimension, sweep.num_qudits, sweep.gid
    m, real = sweep.num_axes, sweep.num_detectors + sweep.num_observables
    events = np.flatnonzero((gid == _M) | (gid == _M_X) | (gid == _RESET))
    # The probes of sdim.magic._analyze: a Z fault at each T gate, then the start of each qudit and the
    # randomness of each record and reset.
    op = np.concatenate((sweep.axis_op, np.full(n, -1, dtype=np.int64), events))
    qudit = np.concatenate((sweep.axis_qudit, np.arange(n, dtype=np.int64), sweep.qa[events]))
    kind = np.concatenate((np.ones(m + n, dtype=np.int64), np.where(gid[events] == _M_X, 0, 1).astype(np.int64)))
    dedupe = np.zeros(len(op), dtype=np.int64)
    dedupe[m:] = 1
    if q == 2:
        ptr, tgt, val, _, _ = _magic_qubit.run_sweep(sweep, op, qudit, kind, dedupe, chains=False)
    else:
        ptr, tgt, val, _, _ = sweep.run(op, qudit, kind, dedupe)
    row = np.repeat(np.arange(len(op)), np.diff(ptr))
    table = np.zeros((len(op), real + m), dtype=np.int64)
    table[row, tgt] = val % q
    table = np.hstack([table[:, real:], table[:, :real]])
    j = np.zeros((m + real, m + real), dtype=np.int64)
    j[:m] = table[:m]
    j[:, :m] = (j[:, :m] - table[:m].T) % q
    coins = table[m:]
    return reduced(q, j, coins[coins.any(axis=1)].T, m)[0]


def pure(problem: Rotations) -> Rotations:
    """
    The same problem with a first state that is pure.

    Where the stabilizers leave the state mixed, it is one half of a larger stabilizer state.  The other half
    is new and nothing acts on it.
    """
    q, form, start = problem.q, problem.form, problem.start
    size, missing = len(form), problem.half - len(start)
    if not missing:
        return problem
    # A basis of what commutes with the start, without the start itself.
    free = _kernel(_dot(start, form, q), q) if len(start) else np.eye(size, dtype=np.int64)
    if len(start):
        _, pivots = _reduce(np.vstack([start, free]).T, q)
        free = free[[k - len(start) for k in pivots if k >= len(start)]]
    twin = -_dot(_dot(free, form, q), free.T, q) % q
    zeros = np.zeros((size, 2 * missing), dtype=np.int64)
    form = np.block([[form, zeros], [zeros.T, twin]])
    first = np.block([[start, zeros[:len(start)]], [free, np.eye(2 * missing, dtype=np.int64)]])
    wide = [np.hstack([rows, np.zeros((len(rows), 2 * missing), dtype=np.int64)]) for rows in (problem.axes, problem.outputs)]
    return Rotations(q, form, wide[0], wide[1], _reduce(first, q)[0])


class _State:
    """The rotations left and the stabilizers of the state."""

    def __init__(self, problem: Rotations):
        problem = pure(problem)
        self.p = problem
        self.group = problem.start
        self.left = list(range(len(problem.axes)))
        q, w = problem.q, problem.form
        self.dual = _dot(problem.axes, w, q)                 # dual[i] @ v = <P_i, v>
        self.dual_out = _dot(problem.outputs, w, q)
        self.clash = _dot(self.dual, problem.axes.T, q) != 0

    def copy(self) -> "_State":
        new = object.__new__(_State)
        new.__dict__.update(self.__dict__)
        new.left = list(self.left)
        return new

    @property
    def width(self) -> int:
        return self.p.half - len(self.group)

    def _restrict(self, dual: np.ndarray) -> bool:
        """Keeps the part of the group that commutes with the Pauli of `dual`. True when it shrinks."""
        q = self.p.q
        value = _dot(self.group, dual[:, None], q)[:, 0]
        hit = np.flatnonzero(value)
        if not len(hit):
            return False
        k = hit[-1]
        factor = value * pow(int(value[k]), -1, q) % q
        self.group = np.delete((self.group - factor[:, None] * self.group[k] % q) % q, k, axis=0)
        return True

    def ready(self) -> list:
        """The rotations that no earlier rotation left blocks."""
        left = np.array(self.left)
        return [i for i in self.left if not self.clash[i, left[left < i]].any()]

    def choices(self) -> list:
        """The rotations of `ready` without those that repeat the axis of an earlier one."""
        return list({self.p.axes[i].tobytes(): i for i in reversed(self.ready())}.values())[::-1]

    def _swap_for(self, i: int):
        """
        A Pauli m to measure before rotation i, so that the rotation needs no new qudit.

        m commutes with the rotations left and the outputs, so its outcome is random and changes no law.  It
        meets the group as the axis does, so the group keeps what commutes with the axis and gains m.  There
        is one unless a stabilizer in the span of the rotations left and the outputs fails to commute with
        the axis.
        """
        q, w = self.p.q, self.p.form
        apart = _kernel(np.vstack([self.dual[self.left], self.dual_out]), q)
        # Solve sum_k c_k <s, apart_k> = <s, P> for every s of the group.
        table = np.hstack([_dot(_dot(self.group, w, q), apart.T, q), -_dot(self.group, self.dual[i, :, None], q) % q])
        solved, pivots = _reduce(table, q)
        if len(apart) in pivots:
            return None
        c = np.zeros(len(apart), dtype=np.int64)
        c[pivots] = solved[:len(pivots), -1]
        return _dot(c[None], apart, q)[0]

    def meets(self, i: int) -> bool:
        """Whether the axis fails to commute with the group. If not, the rotation is free and never hurts."""
        return bool(_dot(self.group, self.dual[i, :, None], self.p.q).any())

    def grows(self, i: int) -> bool:
        return self.meets(i) and self._swap_for(i) is None

    def rotate(self, i: int) -> None:
        if self.meets(i):
            m = self._swap_for(i)
            if m is None:
                self._restrict(self.dual[i])
            else:
                before = self.group
                self._restrict(_dot(m[None], -self.p.form % self.p.q, self.p.q)[0])
                kept, self.group = self.group, before
                self._add(m, _reduce(np.vstack([kept, m]), self.p.q)[0])
        self.left.remove(i)

    def settle(self) -> list:
        """Takes every step that cannot raise the width now or later, and returns the rotations taken."""
        taken: list = []
        while True:
            free = [i for i in self.ready() if not self.meets(i)]
            for i in free:
                self.rotate(i)
            taken += free
            before = len(self.group)
            self._forget()
            if not free and len(self.group) == before:
                return taken

    def _forget(self) -> None:
        """
        Measures the Paulis that commute with the group, the rotations left and the outputs.

        One that fails to commute with the group waits until a rotation needs it (`_swap_for`). Its measurement
        removes a stabilizer, which can hold what is known about the qudits that still matter.
        """
        if not self.width:
            return
        q, w = self.p.q, self.p.form
        apart = _kernel(np.vstack([self.dual[self.left], self.dual_out, _dot(self.group, w, q)]), q)
        while len(apart) and self.width:
            v, apart = apart[0], apart[1:]
            bigger, _ = _reduce(np.vstack([self.group, v]), q)
            if len(bigger) == len(self.group):
                continue
            self._add(v, bigger)
            value = _dot(apart, _dot(w, v[:, None], q), q)[:, 0]
            hit = np.flatnonzero(value)
            if len(hit):
                k = hit[-1]
                factor = value * pow(int(value[k]), -1, q) % q
                apart = np.delete((apart - factor[:, None] * apart[k] % q) % q, k, axis=0)

    def _add(self, v: np.ndarray, bigger: np.ndarray) -> None:
        """The measurement of v, which leaves the group `bigger`."""
        self.group = bigger

    def key(self) -> tuple:
        return tuple(self.left), _reduce(self.group, self.p.q)[0].tobytes()


def width_of(problem: Rotations, order=None, early: bool = True) -> int:
    """
    The largest active width when the rotations run in `order` (circuit order by default).

    Raises ValueError when the order swaps two rotations that do not commute. With `early=False` nothing is
    measured before the last rotation, so this is the width of a simulator that only grows.
    """
    state = _State(problem)
    peak = 0
    if early:
        state._forget()
    for i in list(range(len(problem.axes)) if order is None else order):
        if i not in state.ready():
            raise ValueError(f"rotation {i} does not commute with an earlier one that has not run")
        state.rotate(i)
        peak = max(peak, state.width)
        if early:
            state._forget()
    if state.left:
        raise ValueError(f"the order leaves out rotations {state.left}")
    return peak


def greedy_order(problem: Rotations, rng=None) -> tuple:
    """
    An order that takes the free steps first and then the rotation that leaves the smallest state.

    Ties go to the rotation that leaves the fewest rotations, then the earliest one, or a random one with `rng`.

    Returns:
        tuple: (peak width, order).
    """
    state = _State(problem)
    order = state.settle()
    peak = 0
    while state.left:
        best = None
        for i in state.choices():
            trial = state.copy()
            trial.rotate(i)
            taken = trial.settle()
            score = (trial.width, len(trial.left), rng.random() if rng is not None else i)
            if best is None or score < best[0]:
                best = score, i, taken, trial
        peak = max(peak, state.width + state.grows(best[1]))
        order += [best[1], *best[2]]
        state = best[3]
    return peak, order


def search_order(problem: Rotations, tries: int = 20, seed: int = 0) -> tuple:
    """
    The best of the circuit order, `greedy_order`, and `greedy_order` with random ties.

    Returns:
        tuple: (peak width, order).
    """
    rng = np.random.default_rng(seed)
    order = list(range(len(problem.axes)))
    best = width_of(problem), order
    for k in range(tries + 1):
        if not best[0]:
            break
        best = min(best, greedy_order(problem, rng if k else None), key=lambda found: found[0])
    return best


def part_of(problem: Rotations, axes) -> Rotations:
    """The problem with only these rotations, in circuit order, and all the outputs."""
    q, axes = problem.q, sorted(axes)
    rows = np.vstack([problem.axes[axes], problem.outputs])
    coins = _dot(rows, _kernel(problem.start, q).T, q) if len(problem.start) else rows
    return reduced(q, _dot(_dot(rows, problem.form, q), rows.T, q), coins, len(axes))[0]


def lower_bound(problem: Rotations, parts: int = 0, size: int = 14, max_states: int = 2000) -> int:
    """
    A width that no order goes below.

    A circuit without some of its rotations never needs a larger width, since fewer rotations and the same
    outputs leave more to measure. So the exact widths of `parts` windows of `size` rotations in a row are
    bounds, spread evenly over the circuit.
    """
    if not problem.half or not len(problem.axes):
        return 0
    axes, bound = problem.axes, 0
    first = sorted({v.tobytes(): i for i, v in reversed(list(enumerate(axes)))}.values())
    for start in np.unique(np.linspace(max(len(first) - size, 0), 0, parts).astype(int)):
        part = part_of(problem, first[start:start + size])
        bound = max(bound, optimal_width(part, max_states=max_states) or 0)
    return bound


def optimal_width(problem: Rotations, max_states: int = 200_000):
    """
    The smallest peak width over all orders and all measurements that keep the law.

    The free steps of `_State.settle` never hurt, since a larger stabilizer group stays larger through every
    later step. So the search only branches over
    the rotations that grow the state or need a swap. Returns None when it sees
    more than `max_states` states.
    """
    first = _State(problem)
    first.settle()
    seen_total = 0
    for limit in range(first.width, problem.half + 1):
        seen = set()
        stack = [first]
        while stack:
            state = stack.pop()
            if not state.left:
                return limit
            for i in state.choices():
                if state.width >= limit and state.grows(i):
                    continue
                after = state.copy()
                after.rotate(i)
                after.settle()
                key = after.key()
                if key not in seen:
                    seen.add(key)
                    seen_total += 1
                    if seen_total > max_states:
                        return None
                    stack.append(after)
    return problem.half
