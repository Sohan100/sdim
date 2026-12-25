"""
Detecting regions: where in a circuit each detector and observable is sensitive to errors.

The region of a detector at a TICK is the Pauli W(a, b) on each qudit such that an error X^x Z^z
placed there adds b x - a z to the detector, mod q.  Where the detector is the outcome of one
measurement, that Pauli is the measured operator, carried back to the TICK.  At q = 2 this is
Stim's detecting region.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from . import _backend
from ._lazy_jit import _kernel
from .circuit import Circuit
from .dem import _detector_coefficients, _split_build
from ._backend import compile_operations
from ._pauli import Pauli
from ._primes import isprime
from ._program_arrays import program_arrays
from ._observable_sums import one_added_up
from ._signals import whole_tuple

__all__ = ["Regions", "detecting_regions"]


def _record_terms(circuit: Circuit) -> tuple:
    """
    ({record: [(target, coefficient)]}, number of detectors, number of observables) of a circuit,
    records counted over M and M_X from 0 and targets being detectors first, then observables.
    """
    q = int(circuit.dimension)
    _, detector_info, _, _ = _split_build(circuit, compile_operations(circuit), circuit.num_qudits, q)
    detectors, observables, _, _ = _detector_coefficients(detector_info, q)
    terms: dict = {}
    for target, coefficients in enumerate(detectors + observables):
        for record, value in coefficients.items():
            terms.setdefault(record, []).append((target, value))
    return terms, len(detectors), len(observables)


def _wanted(targets, num_detectors: int, num_observables: int) -> list:
    """The target numbers that the `targets` argument selects."""
    total = num_detectors + num_observables
    if targets is None:
        return list(range(total))
    out = set()
    for name in [targets] if isinstance(targets, str) else targets:
        kind, number = name[:1].upper(), name[1:]
        low, size = (0, num_detectors) if kind == "D" else (num_detectors, num_observables)
        if kind not in ("D", "L") or (number and not (number.isdigit() and int(number) < size)):
            raise ValueError(f"no target {name!r}: the circuit has D0 to D{num_detectors - 1} "
                             f"and {num_observables} observables")
        out.update(range(low, low + size) if not number else [low + int(number)])
    return sorted(out)


# The sweep holds, for each qudit, the targets sensitive there by rising number, with their (a, b).
# The entries of qudit k are rows offset[k] .. offset[k] + length[k] of a pool of (target, a, b)
# with room for capacity[k] of them.


@_kernel
def _room(pool, used, offset, length, capacity, k, need):
    """Gives qudit k room for `need` entries, moving it to the end of the pool if it must."""
    size = max(need, 2 * capacity[k], 4)
    if used + size > pool.shape[0]:
        grown = np.empty((max(used + size, 2 * pool.shape[0]), 3), np.int64)
        grown[:used] = pool[:used]
        pool = grown
    pool[used:used + length[k]] = pool[offset[k]:offset[k] + length[k]]
    offset[k], capacity[k] = used, size
    return pool, used + size


@_kernel
def _merge(q, pool, used, offset, length, capacity, k, part, source, source_part, factor, scratch):
    """Adds factor * source[:, source_part] to column `part` (1 or 2) of qudit k, target by target."""
    mine = pool[offset[k]:offset[k] + length[k]]
    i, j, n = 0, 0, 0
    while i < mine.shape[0] or j < source.shape[0]:
        ti = mine[i, 0] if i < mine.shape[0] else 1 << 62
        tj = source[j, 0] if j < source.shape[0] else 1 << 62
        if ti < tj:
            scratch[n] = mine[i]
            i += 1
        else:
            v = factor * source[j, source_part] % q
            j += 1
            if ti == tj:
                scratch[n] = mine[i]
                i += 1
                scratch[n, part] = (scratch[n, part] + v) % q
                if scratch[n, 1] == 0 and scratch[n, 2] == 0:
                    continue
            else:
                if v == 0:
                    continue
                scratch[n, 0], scratch[n, 1], scratch[n, 2] = tj, 0, 0
                scratch[n, part] = v
        n += 1
    if n > capacity[k]:
        length[k] = 0
        pool, used = _room(pool, used, offset, length, capacity, k, n)
    pool[offset[k]:offset[k] + n] = scratch[:n]
    length[k] = n
    return pool, used


@_kernel
def _collapse(pool, offset, length, k, part, drop):
    """
    Zeroes column `part` of qudit k.  Returns the first target where it was not zero, or -1, and
    leaves the entries alone when `drop` is False and there is one.
    """
    first = -1
    n = 0
    for i in range(offset[k], offset[k] + length[k]):
        if pool[i, part] != 0:
            if first < 0:
                first = pool[i, 0]
                if not drop:
                    return first
            pool[i, part] = 0
        if pool[i, 1] != 0 or pool[i, 2] != 0:
            pool[offset[k] + n] = pool[i]
            n += 1
    length[k] = n
    return first


@_kernel
def _sweep(q, n, gate, qa, qb, scalar, record_start, record_entries, wanted_tick, ignore, num_targets):
    """
    Carries every region from the end of the circuit to its start.  Returns (rows, count, target,
    qudit): rows of (tick, qudit, target, a, b) by falling tick, and the target and qudit of the
    first anticommutation when `ignore` is False, else -1.
    """
    pool = np.empty((max(64, 4 * n), 3), np.int64)
    offset = np.arange(n) * 4
    capacity = np.full(n, 4)
    length = np.zeros(n, np.int64)
    used = 4 * n
    scratch = np.empty((2 * num_targets + 1, 3), np.int64)
    out = np.empty((1024, 5), np.int64)
    count = 0
    record = record_start.shape[0] - 1
    tick = wanted_tick.shape[0]
    for i in range(gate.shape[0] - 1, -1, -1):
        g, a, b = gate[i], qa[i], qb[i]
        if g == 21:
            tick -= 1
            if wanted_tick[tick]:
                for k in range(n):
                    if count + length[k] > out.shape[0]:
                        grown = np.empty((max(count + length[k], 2 * out.shape[0]), 5), np.int64)
                        grown[:count] = out[:count]
                        out = grown
                    for e in range(offset[k], offset[k] + length[k]):
                        out[count, 0], out[count, 1] = tick, k
                        out[count, 2], out[count, 3], out[count, 4] = pool[e, 0], pool[e, 1], pool[e, 2]
                        count += 1
        elif g == 5 or g == 6 or g == 7 or g == 8 or g == 22:
            c, inverse = scalar[i], 0
            if g == 22:
                u, r, x0, x1 = q, c, 0, 1
                while r:
                    quotient = u // r
                    u, r = r, u - quotient * r
                    x0, x1 = x1, x0 - quotient * x1
                inverse = x0 % q
            for e in range(offset[a], offset[a] + length[a]):
                x, z = pool[e, 1], pool[e, 2]
                if g == 5:
                    pool[e, 1], pool[e, 2] = z, -x % q
                elif g == 6:
                    pool[e, 1], pool[e, 2] = -z % q, x
                elif g == 7:
                    pool[e, 2] = (z - x) % q
                elif g == 8:
                    pool[e, 2] = (z + x) % q
                else:
                    pool[e, 1], pool[e, 2] = x * inverse % q, z * c % q
        elif g == 14 or g == 15 or g == 16:
            first = _collapse(pool, offset, length, a, 2 if g == 15 else 1, ignore)
            if first >= 0 and not ignore:
                return out, count, first, a
            if g == 16:
                length[a] = 0
            else:
                record -= 1
                source = record_entries[record_start[record]:record_start[record + 1]]
                pool, used = _merge(q, pool, used, offset, length, capacity, a, 1 if g == 15 else 2,
                                    source, 1, -1 if g == 15 else 1, scratch)
        elif g == 9 or g == 10:
            sign = 1 if g == 9 else -1
            source = pool[offset[a]:offset[a] + length[a]]
            pool, used = _merge(q, pool, used, offset, length, capacity, b, 1, source, 1, -sign, scratch)
            source = pool[offset[b]:offset[b] + length[b]]
            pool, used = _merge(q, pool, used, offset, length, capacity, a, 2, source, 2, sign, scratch)
        elif g == 11 or g == 12:
            sign = 1 if g == 11 else -1
            source = pool[offset[b]:offset[b] + length[b]]
            pool, used = _merge(q, pool, used, offset, length, capacity, a, 2, source, 1, -sign, scratch)
            source = pool[offset[a]:offset[a] + length[a]]
            pool, used = _merge(q, pool, used, offset, length, capacity, b, 2, source, 1, -sign, scratch)
        elif g == 13:
            offset[a], offset[b] = offset[b], offset[a]
            length[a], length[b] = length[b], length[a]
            capacity[a], capacity[b] = capacity[b], capacity[a]
    for k in range(n):
        first = _collapse(pool, offset, length, k, 1, ignore)
        if first >= 0 and not ignore:
            return out, count, first, k
    return out, count, -1, -1


class _Pairs(dict):
    """{a * q + b: (a, b)}, one tuple for each pair."""

    def __init__(self, q: int):
        super().__init__()
        self.q = q

    def __missing__(self, code: int) -> tuple:
        pair = self[code] = divmod(code, self.q)
        return pair


class Regions(Mapping):
    """
    {target: {tick: Pauli}} of `detecting_regions`, read only.  The Paulis of a target are made
    when it is first read.
    """

    def __init__(self, dimension: int, spans: dict, rows):
        self._dimension, self._spans, self._rows, self._made = dimension, spans, rows, {}
        self._columns = None

    def _split(self) -> tuple:
        """
        The rows as lists, with one run of rows for each (target, tick).  Lists of ints and shared
        tuples give the garbage collector little to walk.
        """
        rows = self._rows
        change = (rows[1:, 0] != rows[:-1, 0]) | (rows[1:, 2] != rows[:-1, 2])
        starts = np.concatenate(([0], np.flatnonzero(change) + 1, [len(rows)])) if len(rows) else np.zeros(1, int)
        first = dict(zip(self._spans, np.searchsorted(starts, [lo for lo, _ in self._spans.values()]).tolist()))
        pairs = _Pairs(self._dimension)
        codes = (rows[:, 3] * self._dimension + rows[:, 4]).tolist()
        self._columns = (starts.tolist(), rows[starts[:-1], 0].tolist(), rows[:, 1].tolist(),
                         list(map(pairs.__getitem__, codes)), first)
        return self._columns

    def __getitem__(self, target: str) -> dict:
        made = self._made.get(target)
        if made is None:
            hi = self._spans[target][1]
            starts, ticks, qudits, pairs, first = self._columns or self._split()
            made = {}
            run = first[target]
            i = starts[run]
            while i < hi:
                j = starts[run + 1]
                pauli = object.__new__(Pauli)
                pauli.dimension, pauli.phase = self._dimension, 0
                pauli.factors = dict(zip(qudits[i:j], pairs[i:j]))
                made[ticks[run]] = pauli
                run, i = run + 1, j
            # Stored when it is whole, as other threads may read it.  They all get the same dict.
            made = self._made.setdefault(target, made)
        return made

    def __iter__(self):
        return iter(self._spans)

    def __len__(self) -> int:
        return len(self._spans)

    def __repr__(self) -> str:
        return f"Regions({dict(self)!r})"


def detecting_regions(circuit: Circuit, targets=None, ticks=None, *,
                      ignore_anticommutation_errors: bool = False) -> Regions:
    """
    The detecting region of each detector and observable at each TICK.

    Args:
        circuit (Circuit): A Clifford circuit of prime dimension.  Noise is ignored.
        targets (str or list[str], optional): "D3", "L0", or "D" or "L" for all of one kind.
            Defaults to everything.
        ticks (iterable of int, optional): TICK numbers, from 0.  Defaults to all.
        ignore_anticommutation_errors (bool): A target that is not deterministic anticommutes with a
            measurement, a reset or the start.  By default that raises; with True that part is dropped.

    Returns:
        Regions: a read-only mapping {"D0": {tick: Pauli, ...}, ..., "L0": {...}}.  Ticks where a
            region is the identity are left out.

    Raises:
        ValueError: For a composite dimension, a gate that is not Clifford, or a target that is not
            deterministic.
    """
    circuit = one_added_up(circuit, places=False)
    q = int(circuit.dimension)
    if not isprime(q):
        raise ValueError(f"detecting regions need a prime dimension, not {q}")
    if targets is not None and not isinstance(targets, str):
        targets = list(targets)
    if ticks is not None:
        ticks = list(ticks)
    if _backend._native() is not None:
        from ._region_index import regions

        found = regions(circuit, targets, ticks, bool(ignore_anticommutation_errors))
        if found is not None:
            return found
    return _detecting_regions(circuit, q, targets, ticks, ignore_anticommutation_errors)


def _detecting_regions(circuit: Circuit, q: int, targets, ticks, ignore_anticommutation_errors: bool) -> Regions:
    n = circuit.num_qudits
    terms, num_detectors, num_observables = _record_terms(circuit)
    wanted = _wanted(targets, num_detectors, num_observables)
    if targets is not None:
        keep = set(wanted)
        terms = {r: [(t, v) for t, v in entries if t in keep] for r, entries in terms.items()}

    def name(target):
        return f"D{target}" if target < num_detectors else f"L{target - num_detectors}"

    gate, qa, qb, scalar = program_arrays(circuit, "detecting_regions")
    num_ticks = int(np.count_nonzero(gate == 21))
    records = int(np.count_nonzero((gate == 14) | (gate == 15)))
    record_start = np.zeros(records + 1, np.int64)
    rows = []
    for record in range(records):
        entries = terms.get(record, ())
        record_start[record + 1] = record_start[record] + len(entries)
        rows += sorted(entries)
    record_entries = np.array(rows, np.int64).reshape(-1, 2)
    wanted_tick = np.ones(num_ticks, np.bool_)
    if ticks is not None:
        wanted_tick[:] = False
        wanted_tick[[t for t in ticks if 0 <= t < num_ticks]] = True
    out, count, target, qudit = whole_tuple(_sweep(q, n, gate, qa, qb, scalar, record_start, record_entries,
                                                   wanted_tick,
                                                   bool(ignore_anticommutation_errors),
                                                   num_detectors + num_observables))
    if target >= 0:
        raise ValueError(f"{name(int(target))} is not deterministic: it anticommutes with a measurement, "
                         f"a reset or the start on qudit {qudit}")
    out = out[:count]
    out = out[np.lexsort((out[:, 1], out[:, 0], out[:, 2]))]
    starts = np.searchsorted(out[:, 2], np.arange(num_detectors + num_observables + 1))
    return Regions(q, {name(t): (int(starts[t]), int(starts[t + 1])) for t in wanted}, out)
