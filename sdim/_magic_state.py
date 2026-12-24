"""
A state engine for circuits whose T gates do not commute, or whose detectors are random without noise.

`sdim.magic` refuses these circuits, because its laws are linear algebra over F_q and need T gates that
commute.  Here the qudits that no known stabilizer fixes keep a vector of q**k amplitudes, with k the active
width of `sdim._magic_order`.  This is the reference version in Python. It is internal and not fast.

The circuit
-----------
Every record is the Z of a fresh qudit and every reset gives a fresh qudit.  The circuit is then a Clifford V
after a list of rotations of |0...0>, each about a Pauli P_i, and an output is a Pauli O_j.  A fault F, moved to
the end, turns rotation i after it into the one about w^-<F, P_i> P_i and adds -<F, O_j> to output j.  So a fault
only adds to phase digits.

The state
---------
* A group of known stabilizers. Each has a value, an affine function of the coins, faults and outcomes.
* k open qudits. Their X and Z are Paulis with such values too, and the vector holds the amplitudes in the
  basis they define.

A shot differs from another one only through the digit of each step and the outcomes, so shots that agree in
them share the vector.

The steps are ROTATE (a Pauli A of the open qudits, with a new qudit first when the axis fails to commute
with the group) and MEASURE (A joins the group and the vector shrinks by a factor q).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import _magic_order as _order
from ._observable_sums import one_added_up

__all__: list = []


class _Paulis:
    """
    Products of Paulis with exact phases, on rows of (x, z, phase).

    At odd q the operator is w^phase W(x, z) with the Weyl operator W, phase mod q.  At q = 2 it is
    i^phase X^x Z^z, phase mod 4.
    """

    def __init__(self, q: int, size: int):
        self.q, self.size = q, size
        self.phases = 4 if q == 2 else q
        self.half = 0 if q == 2 else (q + 1) // 2

    def form(self, a, b) -> int:
        """<a, b>, with W(a) W(b) = w^<a, b> W(b) W(a)."""
        n, q = self.size, self.q
        plus = int((a[n:2 * n] * b[:n] % q).sum())
        return (plus - int((a[:n] * b[n:2 * n] % q).sum())) % q

    def times(self, a, b, power: int = 1):
        """a b^power."""
        n, q = self.size, self.q
        power %= self.phases if q == 2 else q
        if q == 2:
            out = a
            for _ in range(power):
                c = out ^ b
                c[-1] = (out[-1] + b[-1] + 2 * int((out[n:2 * n] & b[:n]).sum())) % 4
                out = c
            return out
        out = (a + b * power) % q
        out[-1] = (out[-1] + self.form(a, b) * power % q * self.half) % q
        return out

    def unit(self):
        return np.zeros(2 * self.size + 1, dtype=np.int64)

    def lifted(self, row):
        """The Hermitian (or order q) Pauli of a row (x, z)."""
        n = self.size
        out = np.append(row, 0)
        if self.q == 2:
            out[-1] = int((row[:n] & row[n:]).sum()) % 4
        return out


class Normal(NamedTuple):
    """The axes and outputs of a circuit as Paulis on the first state, with one row of digits per fault."""

    q: int
    size: int
    axes: np.ndarray          # (m, 2 size + 1)
    phases: np.ndarray        # (m, 2 or 3), the angles of each rotation, see `turns`
    outputs: np.ndarray       # (n, 2 size + 1)
    axis_faults: np.ndarray   # (m, faults), the digit each unit fault adds
    output_faults: np.ndarray
    num_detectors: int
    gates: np.ndarray         # (m,), the instruction of each rotation


def turns(row, q: int) -> np.ndarray:
    """
    The angle of a rotation on each eigenvalue w^k of its axis, in turns.

    At q = 2 and 3 the row holds the angles.  At q >= 5 it is the polynomial (a, b, c), with the angle
    (a k^3 + b k^2 + c k) / q, so that every step below is exact and no table of size q is kept.
    """
    if q <= 3:
        return row
    a, b, c = (int(v) for v in row)
    k = np.arange(q, dtype=np.int64)
    return ((((a * k + b) % q * k + c) % q) * k % q) / q


def _shifted(row, c: int, t: int, q: int) -> np.ndarray:
    """The row of a rotation about P, written for the axis A with P = w^t A^c."""
    if q <= 3:
        return row[(c * np.arange(q, dtype=np.int64) + t) % q]
    a, b, d = (int(v) for v in row)
    return np.array([a * c**3 % q, (3 * a * t + b) * c**2 % q, ((3 * a * t + 2 * b) * t + d) * c % q], dtype=np.int64)


def normal_form(circuit, faults=(), angles=None) -> Normal:
    """
    The normal form of a circuit.

    Args:
        circuit (sdim.Circuit): The circuit. Its noise gates are left out.
        faults: Unit faults as tuples (after, qudit, x, z), after instruction `after` of the circuit.
        angles (dict, optional): {instruction: theta}, T gates to replace by diag(1, exp(i theta)), at q = 2.
    """
    circuit = one_added_up(circuit)
    from .gatedata import SKIPPED_ANNOTATION_IDS, t_phase_exponent, t_phase_order
    from .magic import _Sweep

    sweep = _Sweep(circuit)
    q, n = sweep.dimension, sweep.num_qudits
    gid = sweep.gid.tolist()
    fresh = sum(14 <= g <= 16 for g in gid)
    size = n + fresh
    pauli = _Paulis(q, size)

    def start(kind, a):
        row = pauli.unit()
        row[a + kind * size] = 1
        return row

    # The Paulis V^-1 X_a V and V^-1 Z_a V of the circuit so far.
    x, z = [start(0, a) for a in range(n)], [start(1, a) for a in range(n)]
    records, slots, axes, pushed, place = [], {}, [], [], []
    where = np.searchsorted(sweep.instruction, [f[0] for f in faults], side="right").tolist()
    waiting = sorted(range(len(faults)), key=lambda e: where[e], reverse=True)
    times = pauli.times
    last = n                                 # the next fresh qudit
    step = pauli.phases // q                 # the phase of w

    def push(i):
        while waiting and where[waiting[-1]] == i:
            e = waiting.pop()
            _, a, fx, fz = faults[e]
            pushed.append((e, times(times(pauli.unit(), x[a], fx), z[a], fz)))
            place.append(len(axes))

    def hadamard(a, inverse):
        if inverse:
            x[a], z[a] = z[a], times(pauli.unit(), x[a], -1)
        else:
            x[a], z[a] = times(pauli.unit(), z[a], -1), x[a]

    def turn(row, by):
        out = row.copy()
        out[-1] = (out[-1] + by * step) % pauli.phases
        return out

    ops = zip(gid, sweep.qa.tolist(), sweep.qb.tolist(), sweep.mul_a.tolist(), sweep.mul_inv.tolist())
    for i, (g, a, b, c, inv) in enumerate(ops):
        push(i)
        if g in (1, 2):
            z[a] = turn(z[a], 1 if g == 1 else -1)
        elif g in (3, 4):
            x[a] = turn(x[a], -1 if g == 3 else 1)
        elif g in (5, 6):
            hadamard(a, g == 6)
        elif g in (7, 8, 1000):
            power = {7: 1, 8: -1}.get(g, c)
            if q == 2:
                for _ in range(power % 4):
                    x[a] = times(x[a], z[a])
                    x[a][-1] = (x[a][-1] - 1) % 4
            else:
                # P^-c X P^c = X Z^-c as an ordered product, and `times` keeps the order.
                x[a] = times(x[a], z[a], -power)
            if g == 1000:
                x[a] = turn(x[a], -inv)
        elif g in (9, 10):
            s = 1 if g == 9 else -1
            z[b], x[a] = times(z[b], z[a], s), times(x[a], x[b], -s)
        elif g in (11, 12):
            s = 1 if g == 11 else -1
            x[a], x[b] = times(x[a], z[b], -s), times(x[b], z[a], -s)
        elif g == 13:
            x[a], x[b], z[a], z[b] = x[b], x[a], z[b], z[a]
        elif g == 22:
            z[a], x[a] = times(pauli.unit(), z[a], c), times(pauli.unit(), x[a], inv)
        elif g in (14, 15):
            f, last = last, last + 1
            if g == 15:
                hadamard(a, True)
            records.append(times(z[a], start(1, f)))
            x[a] = times(x[a], start(0, f), -1)
            if g == 15:
                hadamard(a, False)
            if b >= 0:
                slots[b] = records[-1]
        elif g == 16:
            f, last = last, last + 1
            x[a], z[a] = start(0, f), start(1, f)
        elif g in (23, 24):
            axes.append(z[a])
        elif g in (1001, 1002):
            # The record is the Z of its qudit, and nothing reads the X of that one later.
            if g == 1001:
                z[a] = times(z[a], slots[b], c)
            else:
                x[a] = times(x[a], slots[b], -c)
        elif g not in (0, 19, 20, 21, *SKIPPED_ANNOTATION_IDS):
            raise ValueError(f"the state engine has no op {g}")
    push(len(gid))

    outputs = []
    for row in _output_rows(sweep):
        out = pauli.unit()
        for r, c in row:
            out = times(out, records[r], c)
        outputs.append(out)

    m = len(axes)
    axes = np.array(axes, dtype=np.int64).reshape(m, 2 * size + 1)
    outputs = np.array(outputs, dtype=np.int64).reshape(len(outputs), 2 * size + 1)
    axis_faults = np.zeros((m, len(faults)), dtype=np.int64)
    output_faults = np.zeros((len(outputs), len(faults)), dtype=np.int64)
    for (e, f), first in zip(pushed, place):
        dual = np.concatenate([-f[size:2 * size], f[:size]])[:, None] % q
        # -<F, P> = sum(x_F z_P - z_F x_P)
        axis_faults[first:, e] = _order._dot(axes[first:, :-1], dual, q)[:, 0]
        output_faults[:, e] = _order._dot(outputs[:, :-1], dual, q)[:, 0]
    if q <= 3:
        base = np.array([t_phase_exponent(k, q) for k in range(q)], dtype=np.int64) / t_phase_order(q)
        phases = sweep.axis_sign[:, None] * base
        for i, theta in (angles or {}).items():
            phases[sweep.axis_instruction == i] = [0, theta / (2 * np.pi)]
    else:
        phases = np.zeros((m, 3), dtype=np.int64)
        phases[:, 0] = sweep.axis_sign % q * pow(6, -1, q) % q
    return Normal(q, size, axes, phases, outputs, axis_faults, output_faults, sweep.num_detectors,
                  sweep.axis_instruction)


def _clifford(row, q: int):
    """(a, b) when the angles are (a k^2 + b k) / q turns up to a constant, at q = 2 a k / 4. Otherwise None."""
    if q > 3:
        return None if row[0] else (int(row[1]), int(row[2]))
    f = row - row[0]
    if q == 2:
        a = 4 * f[1]
        return (int(np.rint(a)) % 4, 0) if abs(a - np.rint(a)) < 1e-9 else None
    e = np.rint(f * q).astype(np.int64) % q
    b = int(e[1] - e[q - 1]) * pow(2, -1, q) % q
    a = int(e[1] - b) % q
    k = np.arange(q, dtype=np.int64)
    gap = f - (a * k * k + b * k) / q
    return (a, b) if np.abs(gap - np.rint(gap)).max() < 1e-9 else None


def simplify(normal: Normal, quiet: bool = False) -> tuple:
    """
    The normal form with fewer rotations and the same law.

    * Rotations about one axis merge when what stands between them commutes with the axis.
    * A rotation that is a Clifford gate moves to the end, where it changes nothing.
    * A rotation goes when its axis is a stabilizer of the first state that commutes with the rotations before,
      or when it commutes with the rotations after and the outputs.

    A fault between two gates of one axis makes them differ, and then they stay apart.  With `quiet` they merge
    all the same, and the law is right only for the faults that give 0 in every row of the second result.

    Returns:
        tuple: (Normal, rows over the unit faults).
    """
    q, n = normal.q, normal.size
    p = _Paulis(q, n)
    axes, phases = list(normal.axes), [f.copy() for f in normal.phases]
    outputs, output_faults = list(normal.outputs), normal.output_faults.copy()
    faults, gates = list(normal.axis_faults), list(normal.gates)
    checks: list = []

    def commute(a, b):
        return p.form(a, b) == 0

    def absorb(i, a, b):
        # Pushes the Clifford rotation to the end, so every later Pauli Q turns into U^-1 Q U.
        def turned(pauli):
            g = p.form(axes[i], pauli)
            if q == 2:
                out = p.times(pauli, axes[i]) if a & 1 else pauli.copy()
                out[-1] = (out[-1] - a) % 4
                return out, a & 1
            out = p.times(pauli, axes[i], -2 * a * g)
            # `times` is an ordered product and the phase follows that order.
            out[-1] = (out[-1] - a * g * g - b * g) % q
            return out, -2 * a * g % q

        for j in range(i + 1, len(axes)):
            if not commute(axes[i], axes[j]):
                axes[j], c = turned(axes[j])
                faults[j] = (faults[j] + c * faults[i]) % q
        for j in range(len(outputs)):
            if not commute(axes[i], outputs[j]):
                outputs[j], c = turned(outputs[j])
                output_faults[j] = (output_faults[j] + c * faults[i]) % q

    def drop(i):
        del axes[i], phases[i], faults[i], gates[i]

    def ratio(a, b):
        # c with b = c a, as rows (x, z), or 0.
        k = np.flatnonzero(a[:-1])
        if not len(k):
            return 0
        c = int(b[k[0]]) * pow(int(a[k[0]]), -1, q) % q
        return c if not ((b[:-1] - a[:-1] * c) % q).any() else 0

    def known(pauli, i):
        return not pauli[:n].any() and all(commute(pauli, axes[j]) for j in range(i))

    def once():
        for i in range(len(axes)):
            if known(axes[i], i) or (all(commute(axes[i], b) for b in axes[i + 1:])
                                     and all(commute(axes[i], o) for o in outputs)):
                drop(i)
                return True
            found = _clifford(phases[i], q)
            if found is not None:
                absorb(i, *found)
                drop(i)
                return True
        for i in range(len(axes)):
            for j in range(i + 1, len(axes)):
                c = ratio(axes[i], axes[j])
                gap = (faults[j] - c * faults[i]) % q if c else None
                if c and (quiet or not gap.any()):
                    if gap.any():
                        checks.append(gap)
                    # axis j = w^t (axis i)^c, so its eigenvalue is c k + t.
                    t = int(axes[j][-1] - p.times(p.unit(), axes[i], c)[-1]) % p.phases
                    t = t // 2 if q == 2 else t
                    phases[i] = phases[i] + _shifted(phases[j], c, t, q)
                    if q > 3:
                        phases[i] %= q
                    drop(j)
                    return True
                if not commute(axes[i], axes[j]):
                    break
        return False

    while once():
        pass
    m = len(axes)
    new = normal._replace(axes=np.array(axes, dtype=np.int64).reshape(m, 2 * n + 1),
                          phases=np.array(phases, dtype=normal.phases.dtype).reshape(m, normal.phases.shape[1]),
                          outputs=np.array(outputs, dtype=np.int64).reshape(len(outputs), 2 * n + 1),
                          axis_faults=np.array(faults, dtype=np.int64).reshape(m, normal.axis_faults.shape[1]),
                          output_faults=output_faults, gates=np.array(gates, dtype=np.int64))
    rows, _ = _order._reduce(np.array(checks, dtype=np.int64).reshape(len(checks), normal.axis_faults.shape[1]), q)
    return new, rows


def _output_rows(sweep):
    """The records each detector and observable reads, as lists of (record, coefficient)."""
    real = sweep.num_detectors + sweep.num_observables
    rows = [[] for _ in range(real)]
    ptr, tgt, coef = sweep.rptr.tolist(), sweep.rtgt.tolist(), sweep.rcoef.tolist()
    count = int(((sweep.gid == 14) | (sweep.gid == 15)).sum())
    for r in range(count):
        for i in range(ptr[r], ptr[r + 1]):
            if tgt[i] < real:
                rows[tgt[i]].append((r, coef[i] % sweep.dimension))
    return rows


class Rotate(NamedTuple):
    """A rotation about A = X^x Z^z of the open qudits. `grow` adds one in |0> first, as the last one."""

    index: int
    grow: bool
    x: tuple
    z: tuple
    digit: np.ndarray


class Measure(NamedTuple):
    """The measurement of A, which gives outcome number `outcome` and closes one qudit."""

    outcome: int
    x: tuple
    z: tuple


class Plan(NamedTuple):
    """
    The steps of a circuit. A digit is a row over (1, coins, outcomes), plus the faults of its rotation.
    """

    q: int
    width: int
    num_coins: int
    num_outcomes: int
    steps: list
    outputs: np.ndarray       # rows over (1, coins, outcomes)
    normal: Normal
    order: list


class _Widths(_order._State):
    """Remembers what is measured, in the coordinates of the reduced problem."""

    def __init__(self, problem):
        super().__init__(problem)
        self.found: list = []

    def _add(self, v, bigger):
        super()._add(v, bigger)
        self.found.append(v)

    def measured(self) -> list:
        found, self.found = self.found, []
        return found


class _Builder:
    """The group, the open qudits and the values of both, while the steps are made."""

    def __init__(self, normal: Normal, size: int, columns: int):
        self.q, self.normal = normal.q, normal
        self.p = _Paulis(normal.q, size)
        self.axes = _padded(normal.axes, normal.size, size)
        # Every value is a row over (1, columns of coins, columns of outcomes, faults left out).
        self.columns = columns
        self.group: list = []                # [Pauli, value] with the Pauli acting as w^value
        self.open: list = []                 # [[X, value], [Z, value]] of each open qudit
        self.steps: list = []
        self.coins = self.outcomes = self.width = 0

    # A pair [Pauli, value] below stands for the operator w^value times what the Pauli does in the vector.
    def _times(self, a, b, power: int = 1):
        value = (a[1] + b[1] * (power % self.q)) % self.q
        return [self.p.times(a[0], b[0], power), value]

    def _zero(self):
        return np.zeros(self.columns, dtype=np.int64)

    def _symbol(self, k):
        row = self._zero()
        row[k] = 1
        return row

    def coin(self):
        self.coins += 1
        return self._symbol(self.coins)

    def outside(self, pauli) -> list:
        """The members of the group that do not commute with the Pauli, as (position, <member, pauli>)."""
        found = ((k, self.p.form(s[0], pauli)) for k, s in enumerate(self.group))
        return [(k, c) for k, c in found if c]

    def split(self, pauli):
        """
        The digits (x, z) on the open qudits and the value t with pauli = w^t X^x Z^z in the Weyl form.

        The Pauli has to commute with the group.
        """
        q, p = self.q, self.p
        xs = tuple(p.form(z[0], pauli) for _, z in self.open)
        zs = tuple(-p.form(x[0], pauli) % q for x, _ in self.open)
        # Divide by the logical part, then by the group. What is left is a phase.
        whole = [p.unit(), self._zero()]
        for (x, z), a, b in zip(self.open, xs, zs):
            whole = self._times(self._times(whole, x, a), z, b)
        # `whole` acts as w^value times the ordered product of X^a Z^b. Its Weyl form has another phase.
        rest = (pauli[:-1] - whole[0][:-1]) % q
        for k, c in self._solve(rest):
            whole = self._times(whole, self.group[k], c)
        assert not ((pauli - whole[0])[:-1] % q).any(), "a Pauli outside of the group and the open qudits"
        dots = sum(a * b for a, b in zip(xs, zs))
        gap = int(pauli[-1] - whole[0][-1])
        if q == 2:
            # Weyl X^a Z^b has i^(a b).
            gap -= dots
            assert gap % 2 == 0, "a Pauli that is not Hermitian"
            gap //= 2
        else:
            gap -= dots % q * p.half
        value = whole[1].copy()
        value[0] = (value[0] + gap) % q
        return xs, zs, value

    def _solve(self, rest) -> list:
        """rest as a combination of the group. The group is kept in echelon form for this."""
        out = []
        q = self.q
        for k, (s, _) in enumerate(self.group):
            c = int(rest[self.lead[k]])
            if c:
                rest = (rest - s[:-1] * c) % q
                out.append((k, c))
        return out

    def contains(self, pauli) -> bool:
        rest = pauli[:-1]
        for k, c in self._solve(rest):
            rest = (rest - self.group[k][0][:-1] * c) % self.q
        return not rest.any()

    def _join(self, member):
        """Puts a Pauli with its value into the group, with a leading 1 that no other member has."""
        q = self.q
        lead = self.lead if self.group else []
        for k, s in enumerate(self.group):
            c = int(member[0][lead[k]])
            if c:
                member = self._times(member, s, -c)
        first = int(np.flatnonzero(member[0][:-1])[0])
        member = self._times([self.p.unit(), self._zero()], member, pow(int(member[0][first]), -1, q))
        for k, s in enumerate(self.group):
            c = int(s[0][first])
            if c:
                self.group[k] = self._times(s, member, -c)
        self.group.append(member)
        self.lead = [*lead, first]

    lead: list = []

    def _drop(self, k):
        del self.group[k]
        self.lead = self.lead[:k] + self.lead[k + 1:]

    def _isolate(self, outside):
        """Makes all but one member commute with a Pauli, and returns that one without its place."""
        k, c = outside[-1]
        s = self.group[k]
        inverse = pow(c, -1, self.q)
        for i, e in outside[:-1]:
            self.group[i] = self._times(self.group[i], s, -e * inverse)
        self._drop(k)
        return s, c

    def rotate(self, i: int):
        pauli = self.axes[i]
        outside = self.outside(pauli)
        if not outside:
            xs, zs, value = self.split(pauli)
            if any(xs) or any(zs):
                self.steps.append(Rotate(i, False, xs, zs, value))
            return
        q = self.q
        s, c = self._isolate(outside)
        xs = [self.p.form(z[0], pauli) for _, z in self.open]
        zs = [-self.p.form(x[0], pauli) % q for x, _ in self.open]
        rest = [pauli, self._zero()]
        for (x, z), a, b in zip(self.open, xs, zs):
            rest = self._times(self._times(rest, x, -a), z, -b)
        rest[0] = self.p.lifted(rest[0][:-1])
        new_z = self._times([self.p.unit(), self._zero()], s, pow(c, -1, q))
        new_z[0], new_z[1] = self._weyl(new_z)
        self.open.append([[rest[0], self._zero()], new_z])
        # The value of the new X is free. This one makes the digit of the rotation vanish.
        xs, zs, value = self.split(pauli)
        self.open[-1][0][1] = -value % q
        self.width = max(self.width, len(self.open))
        self.steps.append(Rotate(i, True, xs, zs, self._zero()))

    def _weyl(self, member):
        """The same operator with the Pauli in the Weyl form and its phase in the value."""
        pauli, value = member
        plain = self.p.lifted(pauli[:-1])
        gap = int(pauli[-1] - plain[-1])
        value = value.copy()
        # The Pauli acts as w^value, so the plain one acts as w^(value - gap).
        value[0] = (value[0] - (gap // 2 if self.q == 2 else gap)) % self.q
        return plain, value

    def measure(self, pauli) -> None:
        """
        The measurement of a Pauli that joins the group.

        One that fails to commute with the group has a random outcome and leaves the vector alone.  The open
        qudits get Paulis that commute with it.
        """
        q = self.q
        outside = self.outside(pauli)
        if outside:
            s, c = self._isolate(outside)
            inverse = pow(c, -1, q)
            for pair in self.open:
                for k in (0, 1):
                    pair[k] = self._times(pair[k], s, -self.p.form(pair[k][0], pauli) * inverse)
            self._join([pauli, self.coin()])
            return
        xs, zs, value = self.split(pauli)
        if not any(xs) and not any(zs):
            return
        outcome = self.outcomes
        self.outcomes += 1
        self.steps.append(Measure(outcome, xs, zs))
        value = value.copy()
        value[self.first_outcome + outcome] = 1
        if any(xs):
            p = next(i for i in reversed(range(len(xs))) if xs[i])
            inverse = pow(xs[p], -1, q)
            use = self.open[p][1]
            change = [(zs[i] * inverse, -xs[i] * inverse) for i in range(len(xs))]
        else:
            p = next(i for i in reversed(range(len(zs))) if zs[i])
            inverse = pow(zs[p], -1, q)
            use = self.open[p][0]
            change = [(-zs[i] * inverse, 0) for i in range(len(zs))]
        for i, (cx, cz) in enumerate(change):
            if i != p:
                self.open[i] = [self._times(self.open[i][0], use, cx), self._times(self.open[i][1], use, cz)]
        del self.open[p]
        self._join([pauli, value])


def _padded(rows, size: int, wide: int):
    """Paulis on `size` qudits as Paulis on `wide` qudits."""
    gap = np.zeros((len(rows), wide - size), dtype=np.int64)
    return np.hstack([rows[:, :size], gap, rows[:, size:2 * size], gap, rows[:, 2 * size:]])


# What the kernels need for each amplitude of a shot: two vectors of 16 bytes and the tables of a rotation.
_BYTES = 48


def too_large(gate: int, width: int, q: int, limit: int):
    """The error for a state that does not fit into memory."""
    from .magic import MagicCircuitError
    return MagicCircuitError(
        "STATE_TOO_LARGE", f"the T gate of instruction {gate} leaves {width} qudits of dimension {q} that no "
        f"stabilizer fixes. Their state takes {_BYTES * q**width} bytes, and the limit is {limit}.", gates=(gate,))


def make_plan(normal: Normal, tries: int = 20, limit: int = 1 << 30) -> Plan:
    """
    The steps for a circuit, in the order that `_magic_order.search_order` finds.

    Raises:
        MagicCircuitError: STATE_TOO_LARGE when the vector needs more than `limit` bytes.
    """
    q, n, m = normal.q, normal.size, len(normal.axes)
    rows = np.vstack([normal.axes, normal.outputs])[:, :-1]
    flipped = np.hstack([rows[:, n:], -rows[:, :n] % q])
    commutators = _order._dot(flipped, rows.T, q)
    problem, basis, partners = _order.reduced(q, commutators, rows[:, :n], m)
    width, order = _order.search_order(problem, tries)

    # The partners and the other half of a mixed first state are any Paulis with the right commutators.
    state = _Widths(problem)
    solved, pivots = _order._reduce(np.hstack([flipped, partners]), q)
    real = np.zeros((partners.shape[1], 2 * n + 1), dtype=np.int64)
    real[:, pivots] = solved[:, 2 * n:].T
    twin = state.p.form[len(problem.form):, len(problem.form):]
    given, more = len(real), len(twin)
    extra = given + more
    size = n + extra
    want = np.zeros((extra, extra), dtype=np.int64)
    want[:given, :given] = -_order._dot(np.hstack([real[:, n:2 * n], -real[:, :n] % q]), real[:, :2 * n].T, q) % q
    want[given:, given:] = twin
    added = np.zeros((extra, 2 * size + 1), dtype=np.int64)
    added[:given] = _padded(real, n, size)
    added[:, n:size] = np.eye(extra, dtype=np.int64)
    # <a, b> = z_a x_b - x_a z_b, so the strictly lower half gives the whole form.
    added[:, size + n:2 * size] = np.tril(want)
    paulis = np.vstack([_padded(np.vstack([normal.axes, normal.outputs]), n, size), added[:given]])[basis]
    paulis = np.vstack([paulis, added[given:]])

    first = 1 + 2 * (len(rows) + extra) + m
    build = _Builder(normal, size, first + 2 * (len(rows) + extra) + m)
    build.first_outcome = first
    pauli = build.p

    def lift(v):
        out = pauli.unit()
        for row, c in zip(paulis, v.tolist()):
            out = pauli.times(out, row, c)
        return pauli.lifted(out[:-1])

    # The known part of the first state: the combinations of all rows without an X part.
    span, _ = _order._reduce(rows, q)
    wide = np.hstack([span, np.zeros((len(span), 1), dtype=np.int64)])
    wide = _padded(wide, n, size)[:, :-1]
    for c in _order._kernel(span[:, :n].T, q):
        build._join([pauli.lifted(_order._dot(c[None], wide, q)[0]), build._zero()])
    # What commutes with all axes, outputs and partners is a coin. The rest of the first state is pure.
    dual = np.hstack([wide[:, size:], -wide[:, :size] % q])
    for c in _order._kernel(_order._dot(dual, np.vstack([wide, added[:given, :-1]]).T, q).T, q):
        v = pauli.lifted(_order._dot(c[None], wide, q)[0])
        if not build.contains(v):
            build._join([v, build.coin()])
    for v in state.group:
        v = lift(v)
        if not build.contains(v):
            build._join([v, build._zero()])

    state._forget()
    for v in state.measured():
        build.measure(lift(v))
    for i in order:
        state.rotate(i)
        for v in state.measured():
            build.measure(lift(v))
        build.rotate(i)
        if len(build.open) == width and _BYTES * q**width > limit:
            raise too_large(int(normal.gates[i]), width, q, limit)
        state._forget()
        for v in state.measured():
            build.measure(lift(v))
        assert len(build.open) == state.width
    outputs = []
    # Every combination of outputs that commutes with the group has been measured, so nothing is open.
    assert not build.open
    ends = _padded(normal.outputs, n, size)
    for o in ends:
        build.measure(o)
    for o in ends:
        xs, zs, value = build.split(o)
        assert not any(xs) and not any(zs)
        outputs.append(value)
    outputs = np.array(outputs, dtype=np.int64).reshape(len(outputs), build.columns)
    keep = [*range(1 + build.coins), *range(first, first + build.outcomes)]
    steps = [s._replace(digit=s.digit[keep]) if isinstance(s, Rotate) else s for s in build.steps]
    return Plan(q, build.width, build.coins, build.outcomes, steps, outputs[:, keep], normal, order)


def _apply(psi, x, z, q: int, power: int = 1):
    """(X^x Z^z in the Weyl form)^power on a vector with one axis per open qudit."""
    x, z = [a * power % q for a in x], [b * power % q for b in z]
    out = psi
    for axis, (a, b) in enumerate(zip(x, z)):
        if b:
            shape = [1] * psi.ndim
            shape[axis] = q
            out = out * np.exp(2j * np.pi * (b * np.arange(q, dtype=np.int64) % q) / q).reshape(shape)
        if a:
            out = np.roll(out, a, axis=axis)
    dots = sum(a * b for a, b in zip(x, z))
    return out * (1j**dots if q == 2 else np.exp(2j * np.pi * (dots * (q + 1) // 2 % q) / q))


def rotate(psi, step: Rotate, digit: int, phases, q: int):
    """The rotation of a step on the vector, for one value of its digit."""
    if step.grow:
        grown = np.zeros((*psi.shape, q), dtype=complex)
        grown[..., 0] = psi
        psi = grown
    # The axis has the eigenvalue w^(k + digit) where A has w^k.
    f = np.exp(2j * np.pi * phases[(np.arange(q, dtype=np.int64) + digit) % q])
    c = np.fft.fft(f) / q                    # sum_k f_k Pi_k = sum_s c_s A^s
    return sum(c[s] * _apply(psi, step.x, step.z, q, s) for s in range(q))


def closed(psi, step: Measure, outcome: int, q: int):
    """The vector after outcome `outcome`, one axis shorter and not normalized."""
    if any(step.x):
        p = next(i for i in reversed(range(len(step.x))) if step.x[i])
        w = np.exp(-2j * np.pi * outcome / q)
        total = sum(w**s * _apply(psi, step.x, step.z, q, s).take(0, axis=p) for s in range(q))
        return total / np.sqrt(q)
    p = next(i for i in reversed(range(len(step.z))) if step.z[i])
    # The other digits fix the digit of qudit p.
    inverse = pow(step.z[p], -1, q)
    moved = np.moveaxis(psi, p, 0)
    at = np.full(moved.shape[1:], outcome)
    others = [b for i, b in enumerate(step.z) if i != p]
    for b, digit in zip(others, np.indices(moved.shape[1:])):
        at = at - b * digit
    return np.take_along_axis(moved, (at * inverse % q)[None], axis=0)[0]


def law(plan: Plan, fault=None) -> np.ndarray:
    """
    The joint law of the raw outputs for one set of faults, by a walk over all coins and outcomes.

    Args:
        fault: The multiple of each unit fault. None for no faults.
    """
    q, normal = plan.q, plan.normal
    fault = np.zeros(normal.axis_faults.shape[1], dtype=np.int64) if fault is None else np.asarray(fault, dtype=np.int64)
    axis_add = normal.axis_faults @ fault % q
    output_add = normal.output_faults @ fault % q
    out = np.zeros((q,) * len(plan.outputs))
    # A coin that no digit reads and one output reads alone still has to be summed, so all are.
    used = [1 + c for c in range(plan.num_coins)
            if plan.outputs[:, 1 + c].any() or any(s.digit[1 + c] for s in plan.steps if isinstance(s, Rotate))]
    first = 1 + plan.num_coins
    for values in np.ndindex(*(q,) * len(used)):
        symbols = np.zeros(first + plan.num_outcomes, dtype=np.int64)
        symbols[0] = 1
        symbols[used] = values
        stack = [(0, np.ones(()), symbols, 1.0 / q**len(used))]
        while stack:
            at, psi, symbols, weight = stack.pop()
            while at < len(plan.steps):
                step = plan.steps[at]
                at += 1
                if isinstance(step, Rotate):
                    digit = int(step.digit @ symbols + axis_add[step.index]) % q
                    psi = rotate(psi, step, digit, turns(normal.phases[step.index], q), q)
                    continue
                parts = [closed(psi, step, k, q) for k in range(q)]
                weights = [float((abs(v)**2).sum()) for v in parts]
                assert abs(sum(weights) - 1) < 1e-9
                live = [k for k in range(q) if weights[k] > 1e-12]
                for k in live:
                    after = symbols.copy()
                    after[first + step.outcome] = k
                    stack.append((at, parts[k] / np.sqrt(weights[k]), after, weight * weights[k]))
                break
            else:
                out[tuple((plan.outputs @ symbols + output_add) % q)] += weight
    return out


# An outcome with a weight below this part of the total is never drawn: rounding leaves such weights where
# the exact one is zero.
_TINY = 2.0**-40


def draw(weights, u):
    """The outcomes of draws u in [0, 1): the first k with u * total below the sum of the weights 0 .. k."""
    weights = np.where(np.asarray(weights) < _TINY * sum(weights), 0.0, weights)
    edges = np.cumsum(weights)
    last = int(np.flatnonzero(weights)[-1])
    return np.minimum(np.searchsorted(edges, np.asarray(u) * edges[-1], side="right"), last)


def sample(plan: Plan, faults, u, work: list | None = None) -> np.ndarray:
    """
    The raw outputs of one shot per row of `faults`, with one draw for each shot and coin or MEASURE.

    Shots with the same digits and outcomes so far share one vector, which changes no result.

    Args:
        faults (np.ndarray): The multiple of each unit fault, one row per shot.
        u (np.ndarray): Draws in [0, 1), one row per shot and one column per coin and then per MEASURE.
        work (list, optional): Gets (amplitudes the step touches, vectors, shots) for each step.
    """
    q, normal, shots = plan.q, plan.normal, len(faults)
    first = 1 + plan.num_coins
    symbols = np.zeros((shots, first + plan.num_outcomes), dtype=np.int64)
    symbols[:, 0] = 1
    symbols[:, 1:first] = u[:, :plan.num_coins] * q
    axis_add = _order._dot(faults, normal.axis_faults.T, q)
    groups = [(np.ones((), dtype=complex), np.arange(shots, dtype=np.int64))]
    for step in plan.steps:
        after = []
        if isinstance(step, Rotate):
            digits = (_order._dot(symbols, step.digit[:, None], q)[:, 0] + axis_add[:, step.index]) % q
            for psi, members in groups:
                for digit in np.unique(digits[members]).tolist():
                    after.append((rotate(psi, step, digit, turns(normal.phases[step.index], q), q),
                                  members[digits[members] == digit]))
        else:
            for psi, members in groups:
                parts = [closed(psi, step, k, q) for k in range(q)]
                weights = [float((abs(v)**2).sum()) for v in parts]
                found = draw(weights, u[members, plan.num_coins + step.outcome])
                symbols[members, first + step.outcome] = found
                for k in np.unique(found).tolist():
                    after.append((parts[k] / np.sqrt(weights[k]), members[found == k]))
        if work is not None:
            work.append((max(groups[0][0].size, after[0][0].size), len(after), shots))
        groups = after
    return (_order._dot(symbols, plan.outputs.T, q) + _order._dot(faults, normal.output_faults.T, q)) % q
