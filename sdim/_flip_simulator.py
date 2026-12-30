"""
A simulator of Pauli flips that keeps its state between calls, like `stim.FlipSimulator`.

Each instance holds, for each qudit, the powers (x, z) of the Pauli X^x Z^z by which it differs from
a noiseless reference run.  A measurement flip is what the instance's result adds, mod q, to the
reference result.
"""

from __future__ import annotations

import copy
import os
import weakref
import re
from types import SimpleNamespace

import numpy as np

from ._backend import _native, compile_operations, instruction_fields, is_store
from ._lazy_jit import _kernel
from ._observable_sums import one_added_up
from ._pauli import Pauli
from ._primes import isprime
from ._program_arrays import program_arrays
from ._regions import _record_terms
from .circuit import Circuit, _copy_with_operations
from .gatedata import _MAGIC_ONLY_GATE_IDS
from .pauli_channel import parse_pauli_key

__all__ = ["FlipSimulator"]

_UNIFORM = -1       # a value of a noise table: uniform on 1 .. q - 1
_LETTERS = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1), "I": (0, 0), "_": (0, 0), "X": (1, 0), "Y": (1, 1),
            "Z": (0, 1)}


def _channel(op, q: int) -> tuple:
    """(probability, [(cumulative share, values)]) of a noise gate; no entries for uniform non-identity."""
    params = op.params or {}
    two = op.name == "N2"
    table = params.get("pauli_probs")
    if table:
        rows = [(float(p), [_UNIFORM if v == "*" else int(v) for v in
                            (key if isinstance(key, tuple) else parse_pauli_key(key, q, 2 if two else 1))])
                for key, p in table.items() if p]
    elif two and params.get("prob_dist") is not None:
        rows = [(float(p), [i // q ** 3 % q, i // q ** 2 % q, i // q % q, i % q])
                for i, p in enumerate(params["prob_dist"]) if p and i]
    else:
        probability = float(params.get("prob", 0.01))
        channel = None if two else params.get("noise_channel", params.get("channel", "d"))
        if channel == "f":
            return probability, [(1.0, [_UNIFORM, 0])]
        if channel == "p":
            return probability, [(1.0, [0, _UNIFORM])]
        if channel not in (None, "d"):
            raise ValueError(f"unknown noise channel {channel!r}")
        return probability, []
    total = sum(p for p, _ in rows)
    out, running = [], 0.0
    for p, values in rows:
        running += p / total
        out.append((running, values))
    return total, out


def _noise(circuit: Circuit, operations, gate: np.ndarray, qa, qb) -> tuple:
    """
    Arrays of the noise gates, in circuit order: the two qudits, the probability, the first and one
    past the last table row, and the rows with their cumulative shares.
    """
    q, n = int(circuit.dimension), circuit.num_qudits
    positions = np.flatnonzero((gate == 17) | (gate == 18))
    two = gate[positions] == 18
    wires = np.full((len(positions), 2), -1, np.int64)
    wires[:, 0] = qa[positions] % n
    wires[two, 1] = qb[positions][two] % n
    if is_store(operations):
        params = operations.params_at(positions)
    else:
        params = [operations[i].params for i in positions.tolist()]
    # Many gates have equal params: each kind is read once.
    native = _native()
    if native is not None:
        which, first = native.flip_number_noise(params, two.astype(np.int64))
        kinds = [SimpleNamespace(name="N2" if two[i] else "N1", params=params[i]) for i in first.tolist()]
    else:
        number: dict = {}
        which = np.empty(len(params), np.int64)
        kinds = []
        for i, (pair, entry) in enumerate(zip(two.tolist(), params)):
            key = (pair, *[v if type(v) in (float, str) else id(v) for v in entry.values()], *entry)
            found = number.get(key)
            if found is None:
                found = number[key] = len(kinds)
                kinds.append(SimpleNamespace(name="N2" if pair else "N1", params=entry))
            which[i] = found
    made = np.zeros((len(kinds), 3))
    shares: list = []
    values: list = []
    for i, op in enumerate(kinds):
        chance, rows = _channel(op, q)
        made[i] = chance, len(shares), len(shares) + len(rows)
        for share, row in rows:
            shares.append(share)
            values.append(list(row) + [0] * (4 - len(row)))
    table = made[which]
    return (wires, table[:, 0], table[:, 1:].astype(np.int64), np.array(shares, np.float64),
            np.array(values, np.int64).reshape(-1, 4))


# A sum of terms such as "rec[-1] - 2*rec[3]": what nearly every detector expression is.
_TERM = r"(?:\d+\s*\*\s*)?rec\[\s*-?\d+\s*\]"
_SUM = re.compile(rf"\s*-?\s*{_TERM}(?:\s*[+-]\s*{_TERM})*\s*")
_PARTS = re.compile(r"([+-])?\s*(?:(\d+)\s*\*\s*)?rec\[\s*(-?\d+)\s*\]")


def _sums(operations, gate: np.ndarray, q: int):
    """
    (rows of (target, record, coefficient), which records are absolute, detectors, observables) of a
    circuit whose expressions are all plain sums; else None.  A record that is not absolute counts
    from the circuit's first one, and is negative when it lies before.
    """
    positions = np.flatnonzero((gate == 19) | (gate == 20))
    if is_store(operations):
        params = operations.params_at(positions)
    else:
        params = [operations[i].params for i in positions.tolist()]
    records = (gate == 14) | (gate == 15)
    observable = gate[positions] == 20
    num_detectors = int(np.count_nonzero(~observable))
    native = _native()
    if native is not None:
        before = np.cumsum(records)[positions].astype(np.int64)
        made = native.flip_sums(list(params), gate[positions].astype(np.int64), before, q)
        return None if made is None else (*made, num_detectors, len(positions) - num_detectors)
    number: dict = {}
    try:
        which = np.fromiter((number.setdefault(entry["expr"], len(number)) for entry in params), np.int64, len(params))
    except (KeyError, TypeError):
        return None
    coefficients: list = []
    indices: list = []
    for expression in number:
        if not isinstance(expression, str) or not _SUM.fullmatch(expression):
            return None
        for sign, value, index in _PARTS.findall(expression):
            coefficients.append((-1 if sign == "-" else 1) * int(value or 1) % q)
            indices.append(int(index))
        number[expression] = len(indices)
    # The terms of expression e are those from ends[e - 1] to ends[e].
    ends = np.fromiter(number.values(), np.int64, len(number))
    sizes = np.diff(ends, prepend=0)[which]
    term = np.repeat((ends[which] - np.cumsum(sizes)), sizes) + np.arange(int(sizes.sum()))
    index = np.array(indices, np.int64)[term]
    absolute = index >= 0
    record = np.where(absolute, index, np.repeat(np.cumsum(records)[positions], sizes) + index)
    target = np.where(observable, num_detectors + np.cumsum(observable) - 1, np.cumsum(~observable) - 1)
    rows = np.stack((np.repeat(target, sizes), record, np.array(coefficients, np.int64)[term]), axis=1)
    return rows, absolute, num_detectors, len(positions) - num_detectors


def _program_arrays(obj: Circuit, operations) -> tuple:
    """program_arrays, with its qudit check in C++ when the extension is there (no numba to load)."""
    native = _native()
    fields = instruction_fields(operations) if native is not None else None
    if fields is None:
        return program_arrays(obj, "FlipSimulator")
    gate, qa, qb, no_qa, no_qb = fields
    qa[no_qa] = -1
    qb[no_qb] = -1
    bad = native.flip_check_qudits(obj.num_qudits, gate, qa, qb)[0]
    if bad >= 0 or np.isin(gate, _MAGIC_ONLY_GATE_IDS).any():
        return program_arrays(obj, "FlipSimulator")  # raises
    scalar = np.zeros(len(gate), np.int64)
    if (gate == 22).any():
        scalar = program_arrays(obj, "FlipSimulator")[3]
    return gate, qa, qb, scalar


class _Compiled:
    """What a run needs of a circuit, worked out once."""

    def __init__(self, obj: Circuit, operations):
        gate, qa, qb, scalar = _program_arrays(obj, operations)
        wires, probability, span, shares, values = _noise(obj, operations, gate, qa, qb)
        rates, which = np.unique(probability, return_inverse=True)
        self.noise = (wires, which.astype(np.int64).reshape(-1), span, shares, values)
        self.rates = rates
        self.count = int(np.count_nonzero((gate == 14) | (gate == 15)))
        self.annotated = bool(np.any((gate == 19) | (gate == 20)))
        self.sums = _sums(operations, gate, int(obj.dimension)) if self.annotated else None
        self.all_gates = gate
        self.detectors, self.observables = (0, 0) if self.sums is None else self.sums[2:]
        self._local: tuple = (None, None)

        # Only the instructions that change a flip.
        keep = (gate >= 5) & ((gate < 19) | (gate == 22))
        self.gate, self.qa, self.qb, self.scalar = gate[keep], qa[keep], qb[keep], scalar[keep]

    def local(self, earlier: int):
        """
        The rows of the sums with records counted from the circuit's first one, for a run after
        `earlier` measurements, which C++ then adds up in the pass itself; None when a sum reaches
        further or is not plain.
        """
        if not self.annotated:
            return np.zeros((0, 3), np.int64)
        if self.sums is None:
            return None
        at, rows = self._local
        rows_in, absolute = self.sums[:2]
        key = earlier if absolute.any() else 0
        if at != key:
            rows = np.array(rows_in, np.int64)
            rows[absolute, 1] -= earlier
            if len(rows) and not 0 <= rows[:, 1].min() <= rows[:, 1].max() < self.count:
                rows = None
            self._local = key, rows
        return rows


# By id(circuit): (weak reference to it, its store, key, _Compiled).  Beside the circuit and not on it,
# so that a circuit copies and pickles as before.
_KEPT: dict = {}


def _compiled(obj: Circuit) -> _Compiled:
    """
    The compiled form of a circuit.  It is kept for a circuit whose instructions are still in the
    flat store, which only grows; one whose `operations` list has been read is compiled again, since
    the list can be changed in any way.
    """
    operations = compile_operations(obj)
    at = id(obj)
    if not is_store(operations):
        _KEPT.pop(at, None)
        return _Compiled(obj, operations)
    key = (len(operations), obj.num_qudits, int(obj.dimension))
    kept = _KEPT.get(at)
    if kept is None or kept[0]() is not obj or kept[1] is not operations or kept[2] != key:
        kept = _KEPT[at] = (weakref.ref(obj, lambda _, at=at: _KEPT.pop(at, None)), operations, key,
                            _Compiled(obj, operations))
    return kept[3]


@_kernel
def _add_up(q, rows, records, total):
    """total[target] += coefficient * records[record], mod q."""
    for i in range(rows.shape[0]):
        target, record, value = rows[i, 0], rows[i, 1], rows[i, 2]
        for s in range(total.shape[1]):
            total[target, s] = (np.int64(total[target, s]) + value * np.int64(records[record, s])) % q


@_kernel
def _add_up_bits(rows, records, total):
    for i in range(rows.shape[0]):
        if rows[i, 2]:
            total[rows[i, 0]] ^= records[rows[i, 1]]


@_kernel
def _next64(state):
    """SplitMix64: the next 64 random bits."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@_kernel
def _below(state, n):
    """A uniform integer in 0 .. n - 1 for n below 2^32, by multiplication with rejection."""
    n = np.uint64(n)
    low = np.uint64(0xFFFFFFFF)
    product = (_next64(state) >> np.uint64(32)) * n
    if product & low < n:
        floor = (np.uint64(1) << np.uint64(32)) % n
        while product & low < floor:
            product = (_next64(state) >> np.uint64(32)) * n
    return np.int64(product >> np.uint64(32))


@_kernel
def _unit(state):
    return np.float64(_next64(state) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@_kernel
def _skip(state, probability):
    """The number of trials before the next one that fires."""
    if probability >= 1.0:
        return 0
    if probability <= 0.0:
        return 1 << 62
    return np.int64(min(np.floor(np.log1p(-_unit(state)) / np.log1p(-probability)), 1e18))


@_kernel
def _draw_fault(state, q, two, start, stop, shares, values, out):
    """Fills out[:4] with the powers (x1, z1, x2, z2) of one fault that fired."""
    if start == stop:
        # Uniform over the Paulis that are not the identity.
        if q == 2:
            code = 1 + _below(state, 15 if two else 3)
            for j in range(4):
                out[j] = (code >> j) & 1
            return
        size = 4 if two else 2
        out[:] = 0
        while True:
            some = False
            for j in range(size):
                out[j] = _below(state, q)
                some = some or out[j] != 0
            if some:
                return
    row = start
    if stop - start > 1:
        u = _unit(state)
        while row < stop - 1 and u >= shares[row]:
            row += 1
    for j in range(4):
        v = values[row, j]
        out[j] = 1 + _below(state, q - 1) if v < 0 else v


@_kernel
def _fill(state, q, out):
    """Uniform powers for every instance of every row, at q = 2 and 3."""
    half = out.shape[1] // 2
    for a in range(out.shape[0]):
        if q == 2:
            for w in range(out.shape[1]):
                out[a, w] = _next64(state)
        else:
            for w in range(half):
                out[a, w], out[a, w + half] = _trits(state)


@_kernel
def _run_bits(state, shots, randomize, gate, qa, qb, x, z, flips, rates, wires, which, span, shares, values):
    """The gates at q = 2 on bit-packed instances: bit s % 64 of word s // 64 is instance s."""
    words = x.shape[1]
    one = np.uint64(1)
    powers = np.zeros(4, np.int64)
    # The gates of one probability are one long row of trials, shots to a gate.
    left = np.zeros(rates.shape[0], np.int64)
    for k in range(rates.shape[0]):
        left[k] = _skip(state, rates[k])
    record, noise = 0, 0
    for i in range(gate.shape[0]):
        g = gate[i]
        if g == 17 or g == 18:
            rate = which[noise]
            s = left[rate]
            while s < shots:
                _draw_fault(state, 2, g == 18, span[noise, 0], span[noise, 1], shares, values, powers)
                w, bit = s >> 6, one << np.uint64(s & 63)
                for k in range(2 if g == 18 else 1):
                    a = wires[noise, k]
                    if powers[2 * k]:
                        x[a, w] ^= bit
                    if powers[2 * k + 1]:
                        z[a, w] ^= bit
                s += 1 + _skip(state, rates[rate])
            left[rate] = s - shots
            noise += 1
            continue
        a, b = qa[i], qb[i]
        if g <= 6:
            for w in range(words):
                x[a, w], z[a, w] = z[a, w], x[a, w]
        elif g <= 8:
            for w in range(words):
                z[a, w] ^= x[a, w]
        elif g <= 10:
            for w in range(words):
                x[b, w] ^= x[a, w]
                z[a, w] ^= z[b, w]
        elif g <= 12:
            for w in range(words):
                z[a, w] ^= x[b, w]
                z[b, w] ^= x[a, w]
        elif g == 13:
            for w in range(words):
                x[a, w], x[b, w] = x[b, w], x[a, w]
                z[a, w], z[b, w] = z[b, w], z[a, w]
        elif g == 14:
            for w in range(words):
                flips[record, w] = x[a, w]
            if randomize:
                for w in range(words):
                    z[a, w] ^= _next64(state)
            record += 1
        elif g == 15:
            for w in range(words):
                flips[record, w] = z[a, w]
            if randomize:
                for w in range(words):
                    x[a, w] ^= _next64(state)
            record += 1
        elif g == 16:
            for w in range(words):
                x[a, w] = 0
            # Z does nothing to |0>: without randomization it stays, as in Stim.
            if randomize:
                for w in range(words):
                    z[a, w] = _next64(state)


# At q = 3 a row is two bit planes, as in sdim.frame_packed: words [0, W) mark the instances where the
# power is 1 and words [W, 2 W) those where it is 2.  Negation swaps the planes.

@_kernel
def _add3(t, a, f, b, words, negate):
    """t[a] += f[b] mod 3, or -= with negate, on two-plane rows."""
    one, two = (words, 0) if negate else (0, words)
    for w in range(words):
        a0, a1, b0, b1 = t[a, w], t[a, w + words], f[b, w + one], f[b, w + two]
        na, nb = ~(a0 | a1), ~(b0 | b1)
        t[a, w] = (a0 & nb) | (b0 & na) | (a1 & b1)
        t[a, w + words] = (a1 & nb) | (b1 & na) | (a0 & b0)


@_kernel
def _negate(t, a, words):
    for w in range(words):
        t[a, w], t[a, w + words] = t[a, w + words], t[a, w]


@_kernel
def _trits(state):
    """The planes of 64 uniform values mod 3."""
    low, high = np.uint64(0), np.uint64(0)
    open_ = ~np.uint64(0)
    while open_:
        r0, r1 = _next64(state), _next64(state)
        take = open_ & ~(r0 & r1)
        low |= take & r0
        high |= take & r1
        open_ &= ~take
    return low, high


@_kernel
def _add_random3(state, t, a, words):
    for w in range(words):
        b0, b1 = _trits(state)
        a0, a1 = t[a, w], t[a, w + words]
        na, nb = ~(a0 | a1), ~(b0 | b1)
        t[a, w] = (a0 & nb) | (b0 & na) | (a1 & b1)
        t[a, w + words] = (a1 & nb) | (b1 & na) | (a0 & b0)


@_kernel
def _add_at3(t, a, words, s, value):
    """Adds value in {0, 1, 2} to instance s of a two-plane row."""
    if value:
        w, bit = s >> 6, np.uint64(1) << np.uint64(s & 63)
        low, high = t[a, w], t[a, w + words]
        power = (1 if low & bit else 2 if high & bit else 0)
        power = (power + value) % 3
        t[a, w] = (low & ~bit) | (bit if power == 1 else np.uint64(0))
        t[a, w + words] = (high & ~bit) | (bit if power == 2 else np.uint64(0))


@_kernel
def _run_trit(state, shots, randomize, gate, qa, qb, scalar, x, z, flips, rates, wires, which, span, shares, values):
    """The gates at q = 3 on two-plane rows."""
    words = x.shape[1] // 2
    powers = np.zeros(4, np.int64)
    left = np.zeros(rates.shape[0], np.int64)
    for k in range(rates.shape[0]):
        left[k] = _skip(state, rates[k])
    record, noise = 0, 0
    for i in range(gate.shape[0]):
        g = gate[i]
        if g == 17 or g == 18:
            rate = which[noise]
            s = left[rate]
            while s < shots:
                _draw_fault(state, 3, g == 18, span[noise, 0], span[noise, 1], shares, values, powers)
                for k in range(2 if g == 18 else 1):
                    a = wires[noise, k]
                    _add_at3(x, a, words, s, powers[2 * k])
                    _add_at3(z, a, words, s, powers[2 * k + 1])
                s += 1 + _skip(state, rates[rate])
            left[rate] = s - shots
            noise += 1
            continue
        a, b = qa[i], qb[i]
        if g <= 6:
            for w in range(2 * words):
                x[a, w], z[a, w] = z[a, w], x[a, w]
            _negate(x if g == 5 else z, a, words)
        elif g <= 8:
            _add3(z, a, x, a, words, g == 8)
        elif g == 22:
            if scalar[i] % 3 == 2:
                _negate(x, a, words)
                _negate(z, a, words)
        elif g <= 10:
            _add3(x, b, x, a, words, g == 10)
            _add3(z, a, z, b, words, g == 9)
        elif g <= 12:
            _add3(z, a, x, b, words, g == 12)
            _add3(z, b, x, a, words, g == 12)
        elif g == 13:
            for w in range(2 * words):
                x[a, w], x[b, w] = x[b, w], x[a, w]
                z[a, w], z[b, w] = z[b, w], z[a, w]
        elif g == 14 or g == 15:
            for w in range(2 * words):
                flips[record, w] = x[a, w] if g == 14 else z[a, w]
            if randomize:
                _add_random3(state, z if g == 14 else x, a, words)
            record += 1
        elif g == 16:
            for w in range(2 * words):
                x[a, w] = 0
            if randomize:
                for w in range(words):
                    z[a, w], z[a, w + words] = _trits(state)


@_kernel
def _add_up_trits(rows, records, total):
    words = total.shape[1] // 2
    for i in range(rows.shape[0]):
        value = rows[i, 2]
        if value:
            _add3(total, rows[i, 0], records, rows[i, 1], words, value == 2)


@_kernel
def _run_mod(state, q, randomize, gate, qa, qb, scalar, x, z, flips, rates, wires, which, span, shares, values):
    """The gates at q >= 5: x[a, s] and z[a, s] are the powers of instance s, in an unsigned type."""
    shots = x.shape[1]
    powers = np.zeros(4, np.int64)
    left = np.zeros(rates.shape[0], np.int64)
    for k in range(rates.shape[0]):
        left[k] = _skip(state, rates[k])
    record, noise = 0, 0
    for i in range(gate.shape[0]):
        g = gate[i]
        if g == 17 or g == 18:
            rate = which[noise]
            s = left[rate]
            while s < shots:
                _draw_fault(state, q, g == 18, span[noise, 0], span[noise, 1], shares, values, powers)
                for k in range(2 if g == 18 else 1):
                    a = wires[noise, k]
                    x[a, s] = (np.int64(x[a, s]) + powers[2 * k]) % q
                    z[a, s] = (np.int64(z[a, s]) + powers[2 * k + 1]) % q
                s += 1 + _skip(state, rates[rate])
            left[rate] = s - shots
            noise += 1
            continue
        a, b = qa[i], qb[i]
        if g <= 6:
            for s in range(shots):
                u, v = np.int64(x[a, s]), np.int64(z[a, s])
                x[a, s] = (q - v) % q if g == 5 else v
                z[a, s] = u if g == 5 else (q - u) % q
        elif g <= 8:
            sign = 1 if g == 7 else q - 1
            for s in range(shots):
                z[a, s] = (np.int64(z[a, s]) + sign * np.int64(x[a, s])) % q
        elif g == 22:
            c = scalar[i]
            u, v, x0, x1 = q, c, 0, 1
            while v:
                quotient = u // v
                u, v = v, u - quotient * v
                x0, x1 = x1, x0 - quotient * x1
            inverse = x0 % q
            for s in range(shots):
                x[a, s] = np.int64(x[a, s]) * c % q
                z[a, s] = np.int64(z[a, s]) * inverse % q
        elif g <= 10:
            add, take = (1, q - 1) if g == 9 else (q - 1, 1)
            for s in range(shots):
                x[b, s] = (np.int64(x[b, s]) + add * np.int64(x[a, s])) % q
                z[a, s] = (np.int64(z[a, s]) + take * np.int64(z[b, s])) % q
        elif g <= 12:
            sign = 1 if g == 11 else q - 1
            for s in range(shots):
                z[a, s] = (np.int64(z[a, s]) + sign * np.int64(x[b, s])) % q
                z[b, s] = (np.int64(z[b, s]) + sign * np.int64(x[a, s])) % q
        elif g == 13:
            for s in range(shots):
                x[a, s], x[b, s] = x[b, s], x[a, s]
                z[a, s], z[b, s] = z[b, s], z[a, s]
        elif g == 14 or g == 15:
            for s in range(shots):
                flips[record, s] = x[a, s] if g == 14 else z[a, s]
                if randomize:
                    if g == 14:
                        z[a, s] = (np.int64(z[a, s]) + _below(state, q)) % q
                    else:
                        x[a, s] = (np.int64(x[a, s]) + _below(state, q)) % q
            record += 1
        elif g == 16:
            for s in range(shots):
                x[a, s] = 0
                if randomize:
                    z[a, s] = _below(state, q)


def _seeded(seed) -> np.ndarray:
    """The state of the kernels' generator."""
    if seed is None:
        value = int.from_bytes(os.urandom(8), "little")
    elif isinstance(seed, (int, np.integer)) and seed >= 0:
        value = int(seed) % (1 << 64)
    else:
        value = int(np.random.default_rng(seed).integers(0, 1 << 64, dtype=np.uint64))
    return np.array([value], np.uint64)


class FlipSimulator:
    """
    Many instances of the Pauli flips of a noisy Clifford circuit, run piece by piece.

    The methods and their arguments are those of `stim.FlipSimulator`.  Flips are read as bool at q = 2 and
    as int64 mod q otherwise, the type `Program.sample_detectors` returns by default.
    """

    def __init__(self, *, batch_size: int, disable_stabilizer_randomization: bool = False, num_qubits: int = 0,
                 seed=None, dimension: int = 2):
        """
        Args:
            batch_size (int): The number of instances.
            disable_stabilizer_randomization (bool): Leave out the random part that a preparation or
                a measurement puts on the Pauli that the state absorbs.
            num_qubits (int): Qudits to start with; more are added as circuits use them.
            seed: A nonnegative int, or anything else `numpy.random.default_rng` takes.
            dimension (int): The prime q.
        """
        q = int(dimension)
        if not isprime(q):
            raise ValueError(f"the dimension must be prime, not {q}")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.dimension, self.batch_size = q, int(batch_size)
        self._randomize = not disable_stabilizer_randomization
        self._state = _seeded(seed)
        self._x = np.zeros((0, self._width()), self._word())
        self._z = self._x.copy()
        self._grow(num_qubits)
        self.clear(keep_qudits=True)

    # ------------------------------------------------------------- storage

    def _width(self) -> int:
        q = self.dimension
        return (q - 1) * ((self.batch_size + 63) // 64) if q <= 3 else self.batch_size

    def _word(self):
        q = self.dimension
        return np.uint64 if q <= 3 else np.uint8 if q <= 256 else np.uint16 if q <= 65536 else np.uint32

    def _flip_type(self):
        return np.bool_ if self.dimension == 2 else np.int64

    def _generator(self) -> np.random.Generator:
        """A numpy generator seeded from the stream, for what the kernels do not draw."""
        return np.random.default_rng(self._generator_seed())

    def _generator_seed(self) -> int:
        self._state += np.uint64(0x9E3779B97F4A7C15)
        return int(self._state[0])

    def _uniform(self, rows: int) -> np.ndarray:
        """Stored rows of uniform powers."""
        q = self.dimension
        if q > 3:
            return self._generator().integers(0, q, (rows, self._width()), self._word())
        out = np.empty((rows, self._width()), np.uint64)
        native = _native()
        if native is not None:
            native.flip_fill(q, self._state, out)
        else:
            _fill(self._state, q, out)
        return out

    def _grow(self, count: int) -> None:
        more = count - len(self._x)
        if more > 0:
            shape = (more, self._width())
            self._x = np.concatenate((self._x, np.zeros(shape, self._word())))
            fresh = self._uniform(more) if self._randomize else np.zeros(shape, self._word())
            self._z = np.concatenate((self._z, fresh))

    def _packed(self, values: np.ndarray) -> np.ndarray:
        """Rows of one power per instance, reduced mod q, as they are stored."""
        q = self.dimension
        if q > 3:
            return values.astype(self._word())
        padded = np.zeros((len(values), 64 * ((self.batch_size + 63) // 64)), np.bool_)
        planes = []
        for power in range(1, q):
            padded[:, :self.batch_size] = values == power
            planes.append(np.packbits(padded, axis=1, bitorder="little").view("<u8"))
        return planes[0] if q == 2 else np.concatenate(planes, axis=1)

    def _bits(self, words: np.ndarray) -> np.ndarray:
        """Stored rows as one power per instance: bool at q = 2."""
        q = self.dimension
        if q > 3:
            return words
        as_bytes = words.astype("<u8", copy=False).view(np.uint8)
        bits = np.unpackbits(as_bytes, axis=1, bitorder="little")
        if q == 2:
            return bits[:, :self.batch_size].view(np.bool_)
        half = bits.shape[1] // 2
        return bits[:, :self.batch_size] + 2 * bits[:, half:half + self.batch_size]

    def clear(self, *, keep_qudits: bool = False) -> None:
        """Forgets every qudit, record, detector and observable."""
        if not keep_qudits:
            self._x = self._x[:0]
            self._z = self._z[:0]
        # Records, detectors and observables, as stored: packed at q = 2 and 3.
        empty = np.zeros((0, self._width()), self._word())
        self._records, self._detectors, self._observables = [empty], [empty], [empty]
        self.num_measurements = self.num_detectors = self.num_observables = 0

    def copy(self, *, copy_rng: bool = False, seed=None) -> "FlipSimulator":
        """A second simulator with the same state, and new randomness unless `copy_rng`."""
        out = copy.copy(self)
        out._x, out._z = self._x.copy(), self._z.copy()
        out._records = list(self._records)
        out._detectors, out._observables = list(self._detectors), list(self._observables)
        if copy_rng and seed is not None:
            raise ValueError("give copy_rng or a seed, not both")
        out._state = self._state.copy() if copy_rng else _seeded(seed)
        return out

    @property
    def num_qubits(self) -> int:
        return len(self._x)

    # ------------------------------------------------------------- running

    def do(self, obj: Circuit) -> None:
        """
        Runs a circuit on the current state.  Its records may refer to earlier ones.

        Args:
            obj (Circuit): A Clifford circuit of the simulator's dimension, with noise and annotations.
        """
        q = self.dimension
        if int(obj.dimension) != q:
            raise ValueError(f"the circuit has dimension {obj.dimension}, the simulator {q}")
        obj = one_added_up(obj, places=False)
        made = _compiled(obj)
        self._grow(obj.num_qudits)
        width, word = self._width(), self._word()
        flips = np.empty((made.count, width), word)
        local = made.local(self.num_measurements)
        sizes = (0, 0) if local is None else (made.detectors, made.observables)
        total = np.zeros((sum(sizes), width), word)
        if local is None:
            local = np.zeros((0, 3), np.int64)
        native = _native()
        if native is not None:
            arguments = (q, self._state, self.batch_size, self._randomize, made.gate, made.qa, made.qb, made.scalar,
                         self._x, self._z, flips, made.rates, *made.noise, local, total)
            if q <= 3:
                native.flip_run_bits(*arguments)
            else:
                native.flip_run_mod(*arguments)
        else:
            if q == 2:
                _run_bits(self._state, self.batch_size, self._randomize, made.gate, made.qa, made.qb, self._x,
                          self._z, flips, made.rates, *made.noise)
                _add_up_bits(local, flips, total)
            elif q == 3:
                _run_trit(self._state, self.batch_size, self._randomize, made.gate, made.qa, made.qb, made.scalar,
                          self._x, self._z, flips, made.rates, *made.noise)
                _add_up_trits(local, flips, total)
            else:
                _run_mod(self._state, q, self._randomize, made.gate, made.qa, made.qb, made.scalar, self._x,
                         self._z, flips, made.rates, *made.noise)
                _add_up(q, local, flips, total)
        earlier = self.num_measurements
        self._records.append(flips)
        self.num_measurements += made.count
        if made.annotated:
            if total.shape[0] == made.detectors + made.observables and made.local(earlier) is not None:
                self._append_sums(total, *sizes)
            else:
                self._annotate(obj, made, earlier, flips)

    def _append_sums(self, total: np.ndarray, num_detectors: int, num_observables: int) -> None:
        self._detectors.append(total[:num_detectors])
        self._observables.append(total[num_detectors:])
        self.num_detectors += num_detectors
        self.num_observables += num_observables

    def _annotate(self, obj: Circuit, made: _Compiled, earlier: int, flips: np.ndarray) -> None:
        """Appends the flips of the circuit's detectors and observables; `flips` are its own records."""
        q = self.dimension
        plain = made.sums
        if plain is not None:
            rows, absolute, num_detectors, num_observables = plain
            record = np.where(absolute, rows[:, 1], rows[:, 1] + earlier)
            if len(record) and not 0 <= record.min() <= record.max() < earlier + made.count:
                plain = None
        if plain is None:
            rows, num_detectors, num_observables = self._general_sums(obj, made.all_gates, earlier)
            record = rows[:, 1]
        # The records that the terms reach, from `first` on.
        first = earlier
        if len(record) and record.min() < earlier:
            first = 0
            flips = self._joined(self._records)
        rows = np.stack((rows[:, 0], record - first, rows[:, 2]), axis=1)
        total = np.zeros((num_detectors + num_observables, self._width()), self._word())
        if q == 2:
            _add_up_bits(rows, flips, total)
        elif q == 3:
            _add_up_trits(rows, flips, total)
        else:
            _add_up(q, rows, flips, total)
        self._append_sums(total, num_detectors, num_observables)

    def _general_sums(self, obj: Circuit, gate: np.ndarray, earlier: int) -> tuple:
        """(rows, detectors, observables) for expressions that need evaluating."""
        # The circuit's records follow the earlier ones: put that many measurements in front.
        probe = Circuit(1, self.dimension)
        probe.add_gate("M", 0)
        positions = np.flatnonzero((gate == 14) | (gate == 15) | (gate == 19) | (gate == 20))
        operations = obj.operations
        kept = [probe.operations[0]] * earlier + [operations[i] for i in positions.tolist()]
        bare = _copy_with_operations(obj, kept)
        terms, num_detectors, num_observables = _record_terms(bare)
        rows = [(target, record, value) for record, entries in terms.items() for target, value in entries]
        return np.array(rows, np.int64).reshape(-1, 3), num_detectors, num_observables

    def append_measurement_flips(self, measurement_flip_data) -> None:
        """Appends records, given as (count, batch_size) flips."""
        data = np.asarray(measurement_flip_data)
        if data.ndim != 2 or data.shape[1] != self.batch_size:
            raise ValueError(f"measurement flips must have the shape (count, {self.batch_size})")
        if self.dimension != 2:
            data = data % self.dimension
        self._records.append(self._packed(data.astype(self._flip_type()) if self.dimension == 2 else data))
        self.num_measurements += len(data)

    # ------------------------------------------------------------- errors by hand

    def _powers(self, pauli) -> tuple:
        if isinstance(pauli, tuple):
            x, z = pauli
            return int(x) % self.dimension, int(z) % self.dimension
        if pauli not in _LETTERS:
            raise ValueError(f"a Pauli is one of 0, 1, 2, 3, 'I', '_', 'X', 'Y', 'Z' or (x, z), not {pauli!r}")
        return _LETTERS[pauli]

    def set_pauli_flip(self, pauli, *, qubit_index: int, instance_index: int) -> None:
        """Sets the flip of one qudit in one instance."""
        x, z = self._powers(pauli)
        instance = range(self.batch_size)[instance_index]
        if qubit_index < 0:
            raise IndexError("qubit_index must not be negative")
        self._grow(qubit_index + 1)
        for array, value in ((self._x, x), (self._z, z)):
            if self.dimension == 2:
                bit = np.uint64(1) << np.uint64(instance % 64)
                word = array[qubit_index, instance // 64] & ~bit
                array[qubit_index, instance // 64] = word | (bit if value else np.uint64(0))
            elif self.dimension == 3:
                bit = np.uint64(1) << np.uint64(instance % 64)
                for power in (1, 2):
                    at = (power - 1) * (array.shape[1] // 2) + instance // 64
                    array[qubit_index, at] = (array[qubit_index, at] & ~bit) | (bit if value == power else np.uint64(0))
            else:
                array[qubit_index, instance] = value

    def broadcast_pauli_errors(self, *, pauli, mask, p: float = 1) -> None:
        """Multiplies `pauli` onto the (qudit, instance) places where `mask` is True, each with probability p."""
        x, z = self._powers(pauli)
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape[1] != self.batch_size:
            raise ValueError(f"mask must be a bool array of shape (qubits, {self.batch_size})")
        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1")
        if p < 1:
            mask = mask & (self._generator().random(mask.shape) < p)
        self._grow(len(mask))
        for array, value in ((self._x, x), (self._z, z)):
            if not value:
                continue
            rows = array[:len(mask)]
            if self.dimension == 2:
                rows ^= self._packed(mask)
            else:
                total = (self._bits(rows).astype(np.int64) + value * mask) % self.dimension
                rows[...] = self._packed(total)

    # ------------------------------------------------------------- reading

    def _joined(self, parts: list) -> np.ndarray:
        """The stored rows as one array, which replaces the parts."""
        if len(parts) > 1:
            parts[:] = [np.concatenate(parts)]
        return parts[0]

    def _select(self, parts: list, row, instance) -> np.ndarray:
        """A copy of the flips asked for, unpacked: bool at q = 2 and int64 otherwise."""
        data = self._joined(parts)
        if row is not None:
            data = data[row][None]
        data = self._bits(data)
        if self.dimension != 2:
            data = data.astype(np.int64)
        if row is not None:
            data = data[0]
        if instance is not None:
            data = data[..., instance].copy()
        return data

    def get_measurement_flips(self, *, record_index=None, instance_index=None) -> np.ndarray:
        """Flips of the records: (records, batch_size), less the axes whose index is given."""
        return self._select(self._records, record_index, instance_index)

    def get_detector_flips(self, *, detector_index=None, instance_index=None) -> np.ndarray:
        """Flips of the detectors, as `get_measurement_flips`."""
        return self._select(self._detectors, detector_index, instance_index)

    def get_observable_flips(self, *, observable_index=None, instance_index=None) -> np.ndarray:
        """Flips of the observables, as `get_measurement_flips`."""
        return self._select(self._observables, observable_index, instance_index)

    def peek_pauli_flips(self, *, instance_index=None):
        """
        The current flips as `Pauli`s: a list with one per instance, or the one of `instance_index`.
        """
        x, z = self._bits(self._x).astype(np.int64), self._bits(self._z).astype(np.int64)

        def pauli(s):
            return Pauli({a: (int(x[a, s]), int(z[a, s])) for a in np.flatnonzero(x[:, s] | z[:, s]).tolist()},
                         self.dimension)

        if instance_index is not None:
            return pauli(range(self.batch_size)[instance_index])
        return [pauli(s) for s in range(self.batch_size)]
