"""
The noiseless reference of a circuit with loops: every measurement record, without running every round.

`folded_reference(circuit)` runs the circuit once without noise, with 0 for each random outcome.  It runs
a loop only until the state repeats and holds the rest as a rule, so its time and memory don't grow
with the number of rounds.  The records are exactly those of the circuit written out.

Why this is exact
-----------------
A stabilizer state is a group of Pauli operators and a phase for each.  Take the generators in reduced
echelon form, which is unique, with the phases f.

* The X and Z parts evolve on their own.  So does the question which measurements are random.
* When the X and Z parts are the same after round k and after round k + P, the phases have gone through an
  affine map, f -> A f + b mod q, and the outcomes of these rounds are affine in f too.  That holds for
  each prime q.  At q = 2 a phase of a generator is its sign, once its power of i is fixed.
* So let the X and Z parts agree after rounds t, t + P, ..., t + m P, and let the m-th difference of the
  phases there be 0.  The next m-th difference is A times this one, so all are 0, and the same goes for
  the outcomes.  Every outcome is then a polynomial of degree below m in the number of the period,
  which its first m values fix.  m = 1 is a state that comes back.  m = 2 is a phase that grows by the
  same amount each time, which at a large q would take q rounds to come back.

A loop where no m up to _MAX_ORDER works within the rounds that are looked at is run round by round.  An
example is a loop that mixes two qudits with a matrix of large order at a large q.

Loops can hold loops.  The rounds of an outer loop then hold the results of the inner ones, and the rule is
used for them as a whole, since the outcomes of an outer round are affine in the phases as well.
"""
from __future__ import annotations

import hashlib
import math
from bisect import bisect_right

import numpy as np

from . import _backend
from ._lazy_jit import _kernel

# The highest order of differences that is looked for.
_MAX_ORDER = 6
# How many rounds of a loop are looked at for a repeat, more of them in a long loop.
_LOOK, _LOOK_LONG, _LONG = 64, 512, 1 << 14
# At most how many values a rule keeps as an array to write its rounds out from.
_TABLE = 1 << 22


# ------------------------------------------------------------------------------------------- the state


@_kernel
def _echelon(x, z, ph, dx, dz, d, order, po):
    """
    Puts the stabilizers (column i of x and z, phase ph[i], all reduced) in reduced echelon form, the X
    powers of the qudits first, and changes the X and Z powers of the destabilizers so that each still
    pairs with its stabilizer.  The phases of the destabilizers have no effect on any outcome and stay.
    A stabilizer is w^ph X^x Z^z, w a root of unity of this order and w^po the q-th root.
    """
    n = x.shape[0]
    # One line per generator: its X and Z powers, then those of its destabilizer.
    g = np.empty((n, 2 * n), np.int64)
    h = np.empty((n, 2 * n), np.int64)
    for r in range(n):
        for i in range(n):
            g[i, r] = x[r, i]
            g[i, n + r] = z[r, i]
            h[i, r] = dx[r, i]
            h[i, n + r] = dz[r, i]
    top = 0
    for col in range(2 * n):
        if top == n:
            break
        at = top
        while at < n and g[at, col] == 0:
            at += 1
        if at == n:
            continue
        if at != top:
            for r in range(2 * n):
                g[at, r], g[top, r] = g[top, r], g[at, r]
                h[at, r], h[top, r] = h[top, r], h[at, r]
            ph[at], ph[top] = ph[top], ph[at]
        dot = 0
        for r in range(n):
            if g[top, r] != 0 and g[top, n + r] != 0:
                dot = (dot + g[top, r] * g[top, n + r]) % d
        lead = g[top, col]
        if lead != 1:
            # The generator to the power e = 1 / lead, its destabilizer to the power lead.
            a, b, e, s = lead, d, 1, 0
            while b:
                t = a // b
                a, b, e, s = b, a - t * b, s, e - t * s
            e %= d
            # d is odd here, so po is 1 and the order is d.
            ph[top] = (e * ph[top] % d + (e * (e - 1) // 2) % d * dot) % d
            dot = e * e % d * dot % d
            for r in range(2 * n):
                g[top, r] = g[top, r] * e % d
                h[top, r] = h[top, r] * lead % d
        for i in range(n):
            if i == top or g[i, col] == 0:
                continue
            # Generator i times generator `top` to the power e, which clears this column.
            e = d - g[i, col]
            cross = 0
            for r in range(n):
                if g[i, n + r] != 0 and g[top, r] != 0:
                    cross = (cross + g[i, n + r] * g[top, r]) % d
            phase = (e * ph[top]) % order + po * (((e * (e - 1) // 2) % d * dot + cross * e) % d)
            ph[i] = (ph[i] + phase) % order
            back = g[i, col]            # = -e: the destabilizer of `top` takes that of i to this power
            for r in range(2 * n):
                if g[top, r] != 0:
                    g[i, r] = (g[i, r] + e * g[top, r]) % d
                if h[i, r] != 0:
                    h[top, r] = (h[top, r] + back * h[i, r]) % d
        top += 1
    for r in range(n):
        for i in range(n):
            x[r, i] = g[i, r]
            z[r, i] = g[i, n + r]
            dx[r, i] = h[i, r]
            dz[r, i] = h[i, n + r]


class _Zero:
    """What sdim.tableau._draws.with_private_draws takes for a generator, with 0 for each outcome."""

    @staticmethod
    def choice(outcomes):
        return outcomes[0]


def _zero(d):
    return 0


class _State:
    """The tableau that the blocks run on, with 0 for each random outcome."""

    def __init__(self, n: int, d: int):
        from .tableau.tableau_prime import ExtendedTableau
        self.tableau = ExtendedTableau(n, d)
        self.d = d
        self.d, self.order, self.po = self.tableau._fast_params()
        self.native = _backend._native()
        self.xcount = np.zeros(n, dtype=np.int64)

    def run(self, block):
        t = self.tableau
        if self.native is not None:
            from .tableau.tableau_runner import _BIT_CODES
            count = block.measurements
            ops, values = np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64)
            deterministic = np.empty(count, dtype=np.bool_)
            self.native.tableau_run(block.program, _BIT_CODES, t.x_block, t.z_block, t.phase_vector, t.destab_x_block,
                                    t.destab_z_block, t.destab_phase_vector, self.d, self.order, self.po, self.d == 2,
                                    ops, values, deterministic, self.xcount, _zero, None)
        else:
            from .tableau._draws import with_private_draws
            ops, values, deterministic = with_private_draws(_Zero, lambda: block.runner().run_records(t, None, False))
            t.modulo()
        return _Records(values[block.recorded] % self.d, deterministic[block.recorded])

    def set_phases(self, phase):
        self.tableau.phase_vector[:] = phase

    def canonical(self):
        """Puts the state in its unique form.  Returns a digest of its X and Z parts, and its phases."""
        t = self.tableau
        run = _echelon if self.native is None else self.native.state_echelon
        run(t.x_block, t.z_block, t.phase_vector, t.destab_x_block, t.destab_z_block, self.d, self.order, self.po)
        digest = hashlib.blake2b(t.x_block, digest_size=32)
        digest.update(t.z_block)
        return digest.digest(), t.phase_vector.copy()


class _Block:
    """Calls between two loop ends, compiled as sdim.tableau.tableau_runner compiles them."""

    def __init__(self, program, n, d, resets=False):
        from .tableau.tableau_runner import _MEASURE, _MEASURE_X, _RESET
        self.program, self.n, self.d = program, n, d
        codes = program[:, 0]
        kept = codes[(codes == _MEASURE) | (codes == _MEASURE_X) | (codes == _RESET)]
        self.measurements = len(kept)
        # A RESET leaves no record.  With `resets` its outcome is kept too.
        self.recorded = np.ones(len(kept), dtype=np.bool_) if resets else kept != _RESET
        self.records = int(np.count_nonzero(self.recorded))
        self._runner = None

    def runner(self):
        if self._runner is None:
            from .tableau.tableau_runner import TableauRunner
            self._runner = TableauRunner(None, *(self.program[:, i].copy() for i in range(5)),
                                         dict.fromkeys(range(self.measurements)), self.d, self.n, self.program, False)
        return self._runner


class _Loop:
    def __init__(self, times, body):
        self.times, self.body = times, body


# ------------------------------------------------------------------------------------------- the records


class _Records:
    """The records of a block: outcomes and whether each was determined by the state."""

    def __init__(self, values, deterministic):
        self.values, self.deterministic = values, deterministic
        self.size = len(values)

    def read(self, start, stop):
        return self.values[start:stop], self.deterministic[start:stop]


class _Sequence:
    """The records of its parts, one after another."""

    def __init__(self, parts):
        self.parts = [part for part in parts if part.size]
        self.ends = []
        size = 0
        for part in self.parts:
            size += part.size
            self.ends.append(size)
        self.size = size

    def read(self, start, stop):
        values, deterministic = [], []
        at = bisect_right(self.ends, start)
        while start < stop:
            first = self.ends[at - 1] if at else 0
            end = min(stop, self.ends[at])
            some = self.parts[at].read(start - first, end - first)
            values.append(some[0])
            deterministic.append(some[1])
            start, at = end, at + 1
        if len(values) == 1:
            return values[0], deterministic[0]
        if not values:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.bool_)
        return np.concatenate(values), np.concatenate(deterministic)


def _binomials(first: int, count: int, order: int, d: int) -> np.ndarray:
    """binom(j, s) mod d for j = first, ..., first + count - 1 (lines) and s < order."""
    out = np.empty((count, order), dtype=np.int64)
    out[:, 0] = 1 % d
    for s in range(1, order):
        out[0, s] = math.comb(first, s) % d
        # binom(j + 1, s) = binom(j, s) + binom(j, s - 1): below 2**31 numbers below 2**31.
        out[1:, s] = (out[0, s] + np.cumsum(out[:-1, s - 1])) % d
    return out


class _Periods:
    """
    The records of `periods` periods of a loop, each of which is a polynomial of degree below m in the
    number of the period: `first` holds the first m periods.
    """

    def __init__(self, first, periods, d):
        self.first, self.periods, self.d = first, periods, d
        self.length = first[0].size
        self.size = periods * self.length
        self._differences = None

    def read(self, start, stop):
        if start >= stop:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.bool_)
        length, order = self.length, len(self.first)
        if length * order > _TABLE:
            return self._read_long(start, stop)
        if self._differences is None:
            table = np.stack([part.read(0, length)[0] for part in self.first])
            for s in range(1, order):
                table[s:] = (table[s:] - table[s - 1:-1]) % self.d
            self._differences = table, self.first[0].read(0, length)[1]
        table, deterministic = self._differences
        j, last = start // length, (stop - 1) // length
        count = last - j + 1
        if order == 1:
            values = np.tile(table[0], count)
        else:
            weights = _binomials(j, count, order, self.d)
            values = np.zeros((count, length), dtype=np.int64)
            for s in range(order):
                if table[s].any():
                    values += weights[:, s:s + 1] * table[s] % self.d
            values = (values % self.d).reshape(-1)
        offset = j * length
        return (values[start - offset:stop - offset],
                np.tile(deterministic, count)[start - offset:stop - offset])

    def _read_long(self, start, stop):
        """A period at a time, for periods too long to keep: they hold long loops themselves."""
        order, values, deterministic = len(self.first), [], []
        while start < stop:
            j = start // self.length
            offset = j * self.length
            end = min(stop, offset + self.length)
            total = 0
            for u in range(order):
                # What period u of the first m counts for in the polynomial at j.
                weight = sum((-1) ** (s - u) * math.comb(s, u) * math.comb(j, s) for s in range(u, order)) % self.d
                some = self.first[u].read(start - offset, end - offset)
                total = (total + some[0] * weight) % self.d
                if u == 0:
                    deterministic.append(some[1])
            values.append(total)
            start = end
        return np.concatenate(values), np.concatenate(deterministic)


class FoldedReference:
    """
    The records of the noiseless shot whose random outcomes are all 0.

    Attributes:
        num_records (int): The number of records.
        rounds_run (int): How many rounds of loops were run to find them.
    """

    def __init__(self, records, rounds_run):
        self._records = records
        self.num_records = records.size
        self.rounds_run = rounds_run

    def read(self, start: int = 0, stop: int | None = None):
        """
        The outcomes (int64) of the records start to stop, and for each whether the state before it
        fixes the outcome (bool).  The caller owns both arrays.
        """
        stop = self.num_records if stop is None else stop
        if not 0 <= start <= stop <= self.num_records:
            raise IndexError(f"records {start} to {stop} of {self.num_records}")
        values, deterministic = self._records.read(start, stop)
        return np.array(values, dtype=np.int64), np.array(deterministic, dtype=np.bool_)


# --------------------------------------------------------------------------------------------- the run


class _Run:
    def __init__(self, state):
        self.state = state
        self.rounds = 0

    def parts(self, parts):
        made = [self.state.run(part) if type(part) is _Block else self.loop(part) for part in parts]
        return made[0] if len(made) == 1 else _Sequence(made)

    def loop(self, loop):
        times, body = loop.times, loop.body
        look = min(times, _LOOK if times < _LONG else _LOOK_LONG)
        done, phases, seen = [], [], {}
        # Two rounds at least are saved, or else looking for a repeat costs more than it saves.
        if times >= 4:
            while len(done) < look:
                at = len(done)
                key, phase = self.state.canonical()
                phases.append(phase)
                same = seen.setdefault(key, [])
                found = self._repeat(at, same, phases)
                if found is not None:
                    return self._rest(done, phases, times, body, *found)
                same.append(at)
                done.append(self.parts(body))
                self.rounds += 1
        while len(done) < times:
            done.append(self.parts(body))
            self.rounds += 1
        return _Sequence(done)

    def _repeat(self, at, same, phases):
        """
        (P, m) such that the states before rounds at, at - P, ..., at - m P have the same X and Z parts, and
        the m-th difference of their phases is 0, or None.  `same` lists the earlier rounds with these
        X and Z parts.
        """
        known = set(same)
        for before in reversed(same):
            period = at - before
            differences = [phases[at]]          # of orders 0, 1, ..., all ending at `at`
            for m in range(1, _MAX_ORDER + 1):
                earlier = at - m * period
                if earlier not in known:
                    break
                # The difference of order m from the values at `at`, ..., at - m P.
                total = np.zeros_like(phases[at])
                for i in range(m + 1):
                    total += (-1) ** i * math.comb(m, i) * phases[at - i * period]
                if not (total % self.state.order).any():
                    return period, m
        return None

    def _rest(self, done, phases, times, body, period, m):
        start = len(done) - m * period
        periods, left = divmod(times - start, period)
        first = [_Sequence(done[start + s * period:start + (s + 1) * period]) for s in range(m)]
        # The state before the rounds that are left, whose X and Z parts are the present ones.
        order, points = self.state.order, [phases[start + s * period] for s in range(m)]
        phase = np.zeros_like(points[0])
        for u in range(m):
            weight = sum((-1) ** (s - u) * math.comb(s, u) * math.comb(periods, s) for s in range(u, m)) % order
            phase = (phase + points[u] * weight) % order
        self.state.set_phases(phase)
        parts = [*done[:start], _Periods(first, periods, self.state.d)]
        for _ in range(left):
            parts.append(self.parts(body))
            self.rounds += 1
        return _Sequence(parts)


def _parts(store, n, d, resets=False):
    """The blocks and loops of a store with its loops, or None for a call that is not simulated here."""
    from .circuit import _LOOP_GATE, _ROW_TYPE
    from .tableau import tableau_runner as runner
    if store.odd or store.open_loops:
        return None
    rows = np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE)
    ends = rows["end"]
    starts = np.concatenate((np.zeros(1, dtype=np.int64), ends[:-1])) if len(rows) else ends
    size = int(ends[-1]) if len(rows) else 0
    gates, loops = rows["gate"], rows["gate"] == _LOOP_GATE
    table = len(runner._ONE_QUDIT_TABLE)
    if (gates[~loops] >= table).any():
        return None
    known = np.where(loops, 0, gates)
    one, two = runner._ONE_QUDIT_TABLE[known], runner._TWO_QUDIT_TABLE[known]
    skipped = runner._ANNOTATION_TABLE[known]
    counts = ends - starts
    has_qudits, has_targets = rows["kind"] & 1 != 0, rows["kind"] & 2 != 0
    multiply = known == 22
    fits = (((one >= 0) | multiply) & has_qudits & ~has_targets) | ((two >= 0) & has_qudits & has_targets) | (
        skipped & ~has_qudits)
    if not (fits | loops).all():
        return None
    codes = np.where(two >= 0, two, np.where(multiply, runner._MULTIPLY, np.where(skipped, runner._SKIP, one)))
    codes = np.where(codes == runner._NOISE, runner._SKIP, codes)
    program = np.zeros((size, 5), dtype=np.int64)
    program[:, 0] = np.repeat(codes, counts)
    for column, name, which in ((1, "qudits", has_qudits), (2, "targets", has_targets)):
        values = np.frombuffer(bytes(getattr(store, name)[:8 * size]), dtype=np.int64)
        used = np.repeat(which & ~loops, counts)
        if ((values < -n) | (values >= n))[used].any():
            return None
        program[:, column] = np.where(used, np.where(values < 0, values + n, values), 0)
    if (program[:, 1] == program[:, 2])[np.repeat(has_targets & ~loops, counts)].any():
        return None
    program[:, 3] = np.repeat(runner._PAULI_A_TABLE[known], counts) % d
    program[:, 4] = np.repeat(runner._PAULI_B_TABLE[known], counts) % d
    for row in np.flatnonzero(multiply & ~loops).tolist():
        scalar = runner._multiplication_scalar(store._params(row), d)
        if scalar is None:
            return None
        program[starts[row]:ends[row], 3] = scalar
        program[starts[row]:ends[row], 4] = pow(scalar, -1, d)

    # The tree: per open loop its last row, its repetitions and what it holds so far.
    stack, begin, row = [(len(rows), 1, [])], 0, 0
    kinds, times, bodies = loops.tolist(), rows["param"].tolist(), rows["body"].tolist()
    from_, to = starts.tolist(), ends.tolist()

    def block(first, stop):
        if first < stop:
            some = program[from_[first]:to[stop - 1]]
            some = some[some[:, 0] != runner._SKIP]
            if len(some):
                stack[-1][2].append(_Block(np.ascontiguousarray(some), n, d, resets))

    while True:
        while len(stack) > 1 and row > stack[-1][0]:
            block(begin, row)
            begin = row
            _, repetitions, body = stack.pop()
            if repetitions == 1:
                stack[-1][2].extend(body)
            elif repetitions and body:
                stack[-1][2].append(_Loop(repetitions, body))
        if row >= len(rows):
            block(begin, row)
            return stack[0][2]
        if kinds[row]:
            block(begin, row)
            stack.append((row + bodies[row], times[row], []))
            begin = row + 1
        row += 1


def folded_reference(circuit) -> FoldedReference | None:
    """
    The records of the noiseless shot of `circuit` whose random outcomes are all 0, without writing its
    loops out.  None for a circuit whose list of instructions has been made, a gate that the tableau
    doesn't run without Python, an index out of range, or a dimension that is not prime, and with
    numba's JIT switched off, which the tableau's fast form needs.
    """
    from .program import _under_circuit
    from .tableau.tableau_optimized import JIT_ENABLED
    n, d, parts = _under_circuit(circuit, _read_circuit, circuit)
    if parts is None or not JIT_ENABLED:
        return None
    run = _Run(_State(n, d))
    records = run.parts(parts) if parts else _Sequence([])
    return FoldedReference(records, run.rounds)


def _read_circuit(circuit):
    from .program import _open_store
    from .tableau.tableau_runner import isprime
    store = _open_store(circuit)
    n, d = circuit.num_qudits, circuit.dimension
    if store is None or type(n) is not int or type(d) is not int or not isprime(d):
        return n, d, None
    return n, d, _parts(store.folded_store(), n, d)


def _run_all(shot, parts, count, draw, getrandbits=None):
    """
    The outcomes, and whether each was fixed by the state, of `count` measurements: every round of the parts
    on a shot of sdim._native, which holds the state after them.
    """
    from .tableau.tableau_runner import _BIT_CODES
    ops, values = np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64)
    deterministic, at = np.empty(count, dtype=np.bool_), 0

    def run(parts):
        nonlocal at
        for part in parts:
            if type(part) is _Loop:
                for _ in range(part.times):
                    run(part.body)
            else:
                end = at + part.measurements
                shot.run(part.program, _BIT_CODES, ops[at:end], values[at:end], deterministic[at:end], draw, getrandbits)
                at = end
    run(parts)
    return values, deterministic


def _shot(n, d):
    native = _backend._native()
    return native.BitsShot(n) if d == 2 else native.DenseShot(n, d)


class _LateShot:
    """
    The shot of a sdim.tableau.tableau_runner.LazyTableau that runs when the tableau is first read: from
    |0...0>, every round of the loops, with the random outcomes that were drawn for the records.
    """

    def __init__(self, parts, n, d, count, outcomes):
        self.parts, self.n, self.d, self.count, self.outcomes = parts, n, d, count, outcomes

    def store(self, *arrays):
        shot, outcomes = _shot(self.n, self.d), iter(self.outcomes.tolist())
        _run_all(shot, self.parts, self.count, lambda d: next(outcomes))
        shot.store(*arrays)


# The fewest operations, written out, for which Program._looped_reference reads the loops as they are, and
# how many times longer the loops must make the circuit.
_MIN_OPERATIONS, _FOLD = 10_000, 8


def looped_parts(store, n: int, d: int):
    """
    The parts of a store with its loops for drawn_shot, or None where its operations should be written out.
    Needs sdim._native.
    """
    from .tableau.tableau_runner import isprime
    count = len(store)
    if (count < _MIN_OPERATIONS or (len(store.qudits) >> 3) * _FOLD > count or not (1 <= n <= 1024)
            or not 2 <= d < 2 ** 31 or not isprime(d)):
        return None
    return _parts(store, n, d, True) or None


# When looking for the round at which the state repeats pays: the rounds that are left must cost this many
# times what one look at the state does.  And how many looks without a repeat a loop gets at least.
_PAYS, _LOOKS = 10, 4


class _DrawnState:
    """
    The state of a shot whose outcomes are drawn, on sdim._native's packed or dense shot.  Its arrays are
    made for a look at the state only.
    """

    def __init__(self, n, d, draw, getrandbits):
        self.n, self.d, self.draw = n, d, (draw, getrandbits)
        self.shot, self.state = _shot(n, d), None
        self.random = 0         # the random outcomes so far
        self.ruled = False      # whether a rule stood in for some rounds, so that the shot is not that of all

    @property
    def order(self):
        return self.state.order

    def round_cost(self, operations):
        """About how many nanoseconds the shot takes for so many operations, measured."""
        return operations * (15 + self.n / 80 if self.d == 2 else 60 + 6 * self.n)

    def look_cost(self):
        """The same of canonical()."""
        return (40 if self.d == 2 else 80) * self.n * self.n + 20_000

    def run_all(self, parts, count):
        """The records of the parts, every round of their loops run."""
        if self.shot is None:
            shot = _ArrayShot(self.state)
        else:
            shot = self.shot
        values, deterministic = _run_all(shot, parts, count, *self.draw)
        self.random += count - int(np.count_nonzero(deterministic))
        return _Records(values % self.d, deterministic)

    def run(self, block):
        return self.run_all([block], block.measurements)

    def canonical(self):
        if self.state is None:
            self.state = _State(self.n, self.d)
        if self.shot is not None:
            t = self.state.tableau
            self.shot.store(t.x_block, t.z_block, t.phase_vector, t.destab_x_block, t.destab_z_block,
                            t.destab_phase_vector)
        return self.state.canonical()

    def set_phases(self, phase):
        """Goes on from the state of the last canonical() with other phases."""
        self.state.set_phases(phase)
        self.ruled, self.shot = True, None
        if self.d == 2:
            t = self.state.tableau
            self.shot = _backend._native().BitsShot(t.x_block, t.z_block, t.phase_vector, t.destab_x_block,
                                                    t.destab_z_block, t.destab_phase_vector)


class _ArrayShot:
    """The run method of sdim._native's shots, on the arrays of a _State."""

    def __init__(self, state):
        self.state = state

    def run(self, program, codes, ops, values, deterministic, draw, getrandbits):
        state, t = self.state, self.state.tableau
        state.native.tableau_run(program, codes, t.x_block, t.z_block, t.phase_vector, t.destab_x_block,
                                 t.destab_z_block, t.destab_phase_vector, state.d, state.order, state.po, state.d == 2,
                                 ops, values, deterministic, state.xcount, draw, getrandbits)


def _size(parts) -> tuple:
    """(operations, measurements) of the parts, with all rounds of their loops."""
    operations = measurements = 0
    for part in parts:
        if type(part) is _Loop:
            inner = _size(part.body)
            operations += part.times * inner[0]
            measurements += part.times * inner[1]
        else:
            operations += len(part.program)
            measurements += part.measurements
    return operations, measurements


class _DrawnRun(_Run):
    """
    The run of a _DrawnState.  A rule holds for rounds that draw nothing, so the state is looked at after
    such a round only, and where the rounds that are left cost more than looking does.
    """

    def loop(self, loop):
        times, body, state = loop.times, loop.body, self.state
        operations, measurements = _size(body)
        cost, look = state.round_cost(operations), state.look_cost()
        looks = min(_LOOK_LONG, max(_LOOKS, int(times * cost / (32 * look))))
        done, phases, seen, quiet = [], [], {}, False
        while len(done) < times:
            left = times - len(done)
            if left < 2 or left * cost <= _PAYS * look or not looks:
                done.append(state.run_all([_Loop(left, body)], left * measurements))
                self.rounds += left
                break
            if quiet:
                looks -= 1
                key, phase = state.canonical()
                phases.append(phase)
                at, first = len(phases) - 1, len(done) - len(phases) + 1
                same = seen.setdefault(key, [])
                found = self._repeat(at, same, phases)
                if found is not None:
                    return _Sequence([*done[:first], self._rest(done[first:], phases, times - first, body, *found)])
                same.append(at)
            before = state.random
            done.append(self.parts(body))
            self.rounds += 1
            quiet = state.random == before
            if not quiet:
                phases, seen = [], {}
        return _Sequence(done)


def drawn_shot(parts, n: int, d: int, count: int, draw, getrandbits):
    """
    (outcomes, whether each was fixed by the state, a shot whose store(...) gives the tableau after them) of
    the noiseless shot from |0...0> with `count` outcomes, a RESET's among them, with the random ones drawn
    as the run of every operation draws them.  `getrandbits` is that of
    sdim.tableau.tableau_runner.stock_getrandbits.
    """
    state = _DrawnState(n, d, draw, getrandbits)
    values, deterministic = _DrawnRun(state).parts(parts).read(0, count)
    values, deterministic = np.array(values), np.array(deterministic)
    if not state.ruled:
        return values, deterministic, state.shot
    return values, deterministic, _LateShot(parts, n, d, count, values[~deterministic])
