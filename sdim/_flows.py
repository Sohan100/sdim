"""
Flows of a Clifford circuit: which Pauli at the input becomes which Pauli at the output.

The value of a Pauli is k when the state gives it the eigenvalue w^k, w = exp(2 pi i / q).  The
flow `input -> output + c_1*rec[i] + ...` holds when, for every input state and every run, the value
of `input` before the circuit is the value of `output` after it plus c_1 times the outcome of
record i, and so on, mod q.  So a measurement has the flows `Z0 -> I + rec[0]` and `Z0 -> Z0`.
Records are the outcomes of M and M_X, counted from 0; negative numbers count from the end.  At
q = 2 this is Stim's flow.  Noise is ignored.  The dimension must be prime.
"""

from __future__ import annotations

import re

from itertools import chain

import numpy as np

from ._signals import raised_by_signal_handler, whole_tuple
from . import _backend, _circuit_core
from ._lazy_jit import _kernel
from ._gc import _gc_paused
from ._pauli import Pauli
from ._primes import isprime
from ._program_arrays import program_arrays
from .circuit import Circuit

__all__ = ["Flow", "has_flow", "has_all_flows", "flow_generators", "solve_flow_measurements"]


def _stim_pauli(text: str) -> str:
    """A Pauli as Stim writes it ("1", or dense such as "-_XZ") as sdim's text; other text as it is."""
    sign, body = (text[0], text[1:]) if text[:1] in ("+", "-") else ("", text)
    if body == "1":
        return "-I" if sign == "-" else "I"
    if not body or set(body) - set("_IXYZ"):
        return text
    factors = "*".join(f"{letter}{qubit}" for qubit, letter in enumerate(body) if letter not in "_I")
    return ("-" if sign == "-" else "") + (factors or "I")


class Flow:
    """
    A flow of a circuit.

    Attributes:
        input (Pauli): The Pauli before the circuit.
        output (Pauli): The Pauli after it.
        records (dict[int, int]): {record: coefficient}.
    """

    __slots__ = ("input", "output", "records")

    def __init__(self, text: str | None = None, dimension: int = 2, *, input=None, output=None, records=None):
        """
        Args:
            text (str, optional): Such as "X0*Z1 -> Z0 + rec[0] + 2*rec[-1]", with "I" for the
                identity.  Otherwise give the three parts.
            dimension (int): The qudit dimension q.
            input (Pauli or str, optional): Defaults to the identity.
            output (Pauli or str, optional): Defaults to the identity.
            records (dict or iterable of int, optional): Coefficients by record.
        """
        if text is not None:
            # Stim writes " xor " between the terms.
            left, arrow, right = text.replace(" xor ", " + ").partition("->")
            if not arrow:
                raise ValueError(f"a flow is written 'input -> output + rec[0]', not {text!r}")
            output_text, *terms = right.split("+") if not right.strip().startswith("+") else right.strip()[1:].split("+")
            input, output, records = left.strip(), output_text.strip(), {}
            # As Stim writes them: "1 -> rec[0]" has the identity as output, and "1 -> -rec[0]" has
            # it with a minus sign at q = 2.  At odd q a minus before a record negates it.
            if output.startswith("-") and output[1:].rpartition("*")[2].strip().startswith("rec["):
                if int(dimension) == 2:
                    output, terms = "-I", [output[1:], *terms]
                else:
                    coefficient, _, record = output[1:].rpartition("*")
                    output, terms = "I", [f"{-int(coefficient.strip() or 1)}*{record.strip()}", *terms]
            elif output.rpartition("*")[2].strip().startswith("rec["):
                output, terms = "I", [output, *terms]
            # "a - 2*rec[1]" is "a + -2*rec[1]".
            terms = [part for term in terms for part in re.sub(
                r"(?<=[\]\dIXYZ])\s*-\s*(?:(\d+)\s*\*\s*)?rec\[",
                lambda found: f"+-{found[1] or 1}*rec[", term.strip()).split("+")]
            if re.search(r"\s-\s*(\d+\s*\*\s*)?rec\[", output):
                output, *more = re.sub(r"\s-\s*(?:(\d+)\s*\*\s*)?rec\[",
                                       lambda found: f"+-{found[1] or 1}*rec[", output).split("+")
                output, terms = output.strip(), [*more, *terms]
            input, output = _stim_pauli(input), _stim_pauli(output)
            for term in terms:
                term = term.strip()
                coefficient, star, record = term.rpartition("*")
                if not (record.startswith("rec[") and record.endswith("]")):
                    raise ValueError(f"not a record term: {term!r}")
                key = int(record[4:-1])
                records[key] = records.get(key, 0) + (int(coefficient) if star else 1)
        q = self_dimension = int(dimension)
        for name, value in (("input", input), ("output", output)):
            if not isinstance(value, Pauli):
                value = Pauli(value or "I", self_dimension)
            elif value.dimension != q:
                raise ValueError(f"the {name} of the flow has dimension {value.dimension}, not {q}")
            setattr(self, name, value)
        if not isinstance(records, dict):
            records = {r: 1 for r in records or ()}
        self.records = {int(r): v % q for r, v in records.items() if v % q}

    def __eq__(self, other):
        if not isinstance(other, Flow):
            return NotImplemented
        return (self.input, self.output, self.records) == (other.input, other.output, other.records)

    def __str__(self) -> str:
        terms = [f"rec[{r}]" if v == 1 else f"{v}*rec[{r}]" for r, v in sorted(self.records.items())]
        return " + ".join([f"{self.input} -> {self.output}", *terms])

    def __repr__(self) -> str:
        return f"Flow({str(self)!r}, {self.input.dimension})"


def _require_prime(q: int) -> None:
    # At composite odd q the P gate has another phase (see sdim.unitary.generate_p_matrix), and
    # finding all flows divides mod q.
    if not isprime(q):
        raise ValueError(f"flows need a prime dimension, not {q}")


# ----------------------------------------------------------------- the gates, backwards


@_kernel
def _one_qudit(q, gate, c, x, z):
    """(x', z', e): U^dag W(x, z) U = w^e W(x', z') for a one-qudit gate U (not MUL at e, c its scalar)."""
    e = 0
    if gate == 1 or gate == 2:                      # X, X_INV
        e = z if gate == 1 or q == 2 else -z % q
    elif gate == 3 or gate == 4:                    # Z, Z_INV
        e = x if gate == 4 or q == 2 else -x % q
    elif gate == 5 or gate == 6:                    # H, H_INV
        if q == 2:
            e, x, z = x & z, z, x
        elif gate == 5:
            x, z = z, -x % q
        else:
            x, z = -z % q, x
    elif gate == 7 or gate == 8:                    # P, P_INV
        if q == 2:
            e, z = x & (z ^ (gate == 7)), z ^ x
        else:
            sign = 1 if gate == 7 else -1
            e, z = sign * (x * ((q + 1) // 2) % q) % q, (z - sign * x) % q
    elif gate == 22:                                # MUL c
        u, v, x0, x1 = q, c, 0, 1
        while v:
            quotient = u // v
            u, v = v, u - quotient * v
            x0, x1 = x1, x0 - quotient * x1
        x, z = x * (x0 % q) % q, z * c % q
    return x, z, e


@_kernel
def _two_qudit(q, gate, xa, za, xb, zb):
    """(xa', za', xb', zb', e) for CNOT, CNOT_INV, CZ, CZ_INV (a the control), as `_one_qudit`."""
    e = 0
    sign = 1 if gate == 9 or gate == 11 else -1
    if gate == 9 or gate == 10:
        if q == 2:
            e = xa & zb & (xb ^ za ^ 1)
        xb, za = (xb - sign * xa) % q, (za + sign * zb) % q
    else:
        if q == 2:
            e = xa & xb & (za ^ zb)
        za, zb = (za - sign * xb) % q, (zb - sign * xa) % q
    return xa, za, xb, zb, e


# ----------------------------------------------------------------- given flows

# The sweep holds, for each qudit, the flows with a factor there by rising number, with their
# (x, z), in rows offset[k] .. offset[k] + length[k] of a pool of (flow, x, z).


@_kernel
def _store(pool, used, offset, length, capacity, k, rows, n):
    """Makes rows[:n] the entries of qudit k, moving them to the end of the pool if they do not fit."""
    if n > capacity[k]:
        size = max(2 * n, 4)
        if used + size > pool.shape[0]:
            grown = np.empty((max(used + size, 2 * pool.shape[0]), 3), np.int64)
            grown[:used] = pool[:used]
            pool = grown
        offset[k], capacity[k] = used, size
        used += size
    pool[offset[k]:offset[k] + n] = rows[:n]
    length[k] = n
    return pool, used


@_kernel
def _check(q, n, gate, qa, qb, scalar, record_start, records, offset, length, capacity, pool, phase, ok):
    """
    Carries every flow from its output to the input.  `records` holds (flow, coefficient) rows,
    those of record k at record_start[k] .. record_start[k + 1].  Clears ok[f] for a flow that does
    not commute with a measurement or a reset.  Returns the pool.
    """
    flows = phase.shape[0]
    used = pool.shape[0]
    first = np.empty((flows, 3), np.int64)
    second = np.empty((flows, 3), np.int64)
    record = record_start.shape[0] - 1
    for i in range(gate.shape[0] - 1, -1, -1):
        g, a, b = gate[i], qa[i], qb[i]
        if g == 0 or (g >= 17 and g != 22):
            continue
        if g <= 8 or g == 22:
            for e in range(offset[a], offset[a] + length[a]):
                x, z, turn = _one_qudit(q, g, scalar[i], pool[e, 1], pool[e, 2])
                pool[e, 1], pool[e, 2] = x, z
                f = pool[e, 0]
                phase[f] = (phase[f] + turn) % q
        elif g == 14 or g == 15:
            record -= 1
            part, other = (2, 1) if g == 14 else (1, 2)
            s, stop = record_start[record], record_start[record + 1]
            if length[a] == 0 and s == stop:
                continue
            e, end, count = offset[a], offset[a] + length[a], 0
            while e < end or s < stop:
                fa = pool[e, 0] if e < end else flows
                fb = records[s, 0] if s < stop else flows
                if fa < fb:
                    first[count] = pool[e]
                    e += 1
                else:
                    if fa == fb:
                        first[count] = pool[e]
                        e += 1
                    else:
                        first[count, 0], first[count, 1], first[count, 2] = fb, 0, 0
                    change = records[s, 1] if g == 14 else -records[s, 1]
                    first[count, part] = (first[count, part] + change) % q
                    s += 1
                # The part that a measurement does not commute with is the one it does not change.
                if first[count, other] != 0:
                    ok[first[count, 0]] = False
                if first[count, 1] != 0 or first[count, 2] != 0:
                    count += 1
            pool, used = _store(pool, used, offset, length, capacity, a, first, count)
        elif g == 16:
            for e in range(offset[a], offset[a] + length[a]):
                if pool[e, 1] != 0:
                    ok[pool[e, 0]] = False
            length[a] = 0
        elif g == 13:
            offset[a], offset[b] = offset[b], offset[a]
            length[a], length[b] = length[b], length[a]
            capacity[a], capacity[b] = capacity[b], capacity[a]
        elif length[a] or length[b]:
            e, end = offset[a], offset[a] + length[a]
            s, stop = offset[b], offset[b] + length[b]
            na, nb = 0, 0
            while e < end or s < stop:
                fa = pool[e, 0] if e < end else flows
                fb = pool[s, 0] if s < stop else flows
                f = min(fa, fb)
                xa, za, xb, zb = 0, 0, 0, 0
                if fa == f:
                    xa, za = pool[e, 1], pool[e, 2]
                    e += 1
                if fb == f:
                    xb, zb = pool[s, 1], pool[s, 2]
                    s += 1
                xa, za, xb, zb, turn = _two_qudit(q, g, xa, za, xb, zb)
                phase[f] = (phase[f] + turn) % q
                if xa != 0 or za != 0:
                    first[na, 0], first[na, 1], first[na, 2] = f, xa, za
                    na += 1
                if xb != 0 or zb != 0:
                    second[nb, 0], second[nb, 1], second[nb, 2] = f, xb, zb
                    nb += 1
            pool, used = _store(pool, used, offset, length, capacity, a, first, na)
            pool, used = _store(pool, used, offset, length, capacity, b, second, nb)
    return pool


class _Program:
    def __init__(self, circuit: Circuit):
        self.q = int(circuit.dimension)
        _require_prime(self.q)
        self.n = circuit.num_qudits
        self.arrays = program_arrays(circuit, "flows")
        gate = self.arrays[0]
        self.num_records = int(np.count_nonzero((gate == 14) | (gate == 15)))

    def record(self, index: int) -> int:
        if not -self.num_records <= index < self.num_records:
            raise ValueError(f"no record {index}: the circuit has {self.num_records}")
        return index % self.num_records

    def _factors(self, paulis: list) -> tuple:
        """(flow, qudit, x, z) arrays of the factors of one Pauli per flow."""
        maps = [pauli.factors for pauli in paulis]
        sizes = np.fromiter(map(len, maps), np.int64, len(maps))
        total = int(sizes.sum())
        qudit = np.fromiter(chain.from_iterable(maps), np.int64, total)
        values = chain.from_iterable(chain.from_iterable(map(dict.values, maps)))
        xz = np.fromiter(values, np.int64, 2 * total).reshape(-1, 2)
        outside = np.flatnonzero((qudit < 0) | (qudit >= self.n))
        if len(outside):
            raise ValueError(f"the flow names qudit {qudit[outside[0]]}, but the circuit has {self.n} qudits")
        return np.repeat(np.arange(len(maps)), sizes), qudit, xz[:, 0], xz[:, 1]

    def _records(self, flows: list) -> tuple:
        """(record_start, rows): (flow, coefficient) rows of record k at record_start[k] onwards."""
        maps = [flow.records for flow in flows]
        sizes = np.fromiter(map(len, maps), np.int64, len(maps))
        total = int(sizes.sum())
        index = np.fromiter(chain.from_iterable(maps), np.int64, total)
        value = np.fromiter(chain.from_iterable(map(dict.values, maps)), np.int64, total)
        outside = np.flatnonzero((index < -self.num_records) | (index >= self.num_records))
        if len(outside):
            self.record(int(index[outside[0]]))
        index = np.where(index < 0, index + self.num_records, index)
        # One record can be named twice, from the start and from the end: add the coefficients.
        key = index * len(maps) + np.repeat(np.arange(len(maps)), sizes)
        key, where = np.unique(key, return_inverse=True)
        summed = np.zeros(len(key), np.int64)
        np.add.at(summed, where, value)
        summed %= self.q
        key, summed = key[summed != 0], summed[summed != 0]
        record_start = np.searchsorted(key // max(len(maps), 1), np.arange(self.num_records + 1))
        return record_start, np.stack((key % max(len(maps), 1), summed), axis=1)

    def holds(self, flows: list, unsigned: bool) -> np.ndarray:
        """Whether each flow holds."""
        q, n, k = self.q, self.n, len(flows)
        for flow in flows:
            if flow.input.dimension != q:
                raise ValueError(f"the flow has dimension {flow.input.dimension}, the circuit {q}")
        inputs = self._factors([flow.input for flow in flows])
        outputs = self._factors([flow.output for flow in flows])
        records = self._records(flows)
        start = np.fromiter((flow.output.phase for flow in flows), np.int64, k)
        end = np.fromiter((flow.input.phase for flow in flows), np.int64, k)
        if q == 2:
            if k <= 64:
                differs, phase_differs = whole_tuple(_check_word(n, *self.arrays[:3], *records, *inputs, *outputs,
                                                                 start, end))
            else:
                differs, phase_differs = whole_tuple(_check_bits(n, k, *self.arrays, *records, *inputs, *outputs,
                                                                 start, end))
            ok = _unpack(differs, k) == 0
            return ok if unsigned else ok & (_unpack(phase_differs, k) == 0)
        flow, qudit, x, z = outputs
        order = np.lexsort((flow, qudit))
        pool = np.stack((flow, x, z), axis=1)[order]
        length = np.bincount(qudit, minlength=n)
        offset = np.cumsum(length) - length
        capacity = length.copy()
        phase = start
        ok = np.ones(k, np.bool_)
        pool = _check(q, n, *self.arrays, *records, offset, length, capacity, pool, phase, ok)
        # What is left at the input must be the input of each flow.
        left = np.empty((int(length.sum()), 4), np.int64)
        at = 0
        for wire in range(n):
            rows = pool[offset[wire]:offset[wire] + length[wire]]
            left[at:at + len(rows), 0] = rows[:, 0] * n + wire
            left[at:at + len(rows), 1:3] = rows[:, 1:]
            left[at:at + len(rows), 3] = rows[:, 0]
            at += len(rows)
        flow, qudit, x, z = inputs
        wanted = np.stack((flow * n + qudit, x, z, flow), axis=1)
        both = np.concatenate((left[:, :3], wanted[:, :3]))
        unique, counts = np.unique(both, axis=0, return_counts=True)
        ok[unique[counts == 1, 0] // n] = False
        return ok if unsigned else ok & (phase == end)


def _as_flow(flow, q: int) -> Flow:
    return flow if isinstance(flow, Flow) else Flow(flow, q)


def has_flow(circuit: Circuit, flow, *, unsigned: bool = False) -> bool:
    """
    Whether the circuit has a flow.

    Args:
        circuit (Circuit): A Clifford circuit of prime dimension.  Noise is ignored.
        flow (Flow or str): The flow.
        unsigned (bool): Ignore the phases.

    Returns:
        bool: Whether the flow holds.
    """
    if type(flow) is Flow:
        found = _native(circuit, "flows_hold", [flow], bool(unsigned))
        if found is not None:
            return found
    return _all_hold(circuit, [flow], unsigned)


def has_all_flows(circuit: Circuit, flows, *, unsigned: bool = False) -> bool:
    """Whether the circuit has every one of `flows` (see `has_flow`)."""
    return _all_hold(circuit, list(flows), unsigned)


def _native(circuit: Circuit, name: str, *arguments):
    """What a method of the circuit object gives (native/flows.md), or None where Python has to answer, errors included."""
    if _backend._native() is None or type(circuit.num_qudits) is not int or not isprime(int(circuit.dimension)):
        return None
    held = _circuit_core.readable_core(circuit)
    return None if held is None else getattr(held[0], name)(*arguments)


def _read_flows(circuit: Circuit, flows: list) -> list | None:
    """The flows as `Flow` objects, or None if one of them raises an error, which the checks of the circuit go before."""
    try:
        return [_as_flow(flow, int(circuit.dimension)) for flow in flows]
    except Exception as caught:
        if raised_by_signal_handler(caught):
            raise
        return None


def _all_hold(circuit: Circuit, flows: list, unsigned: bool) -> bool:
    read = _read_flows(circuit, flows)
    found = None if read is None else _native(circuit, "flows_hold", read, bool(unsigned))
    if found is not None:
        return found
    program = _Program(circuit)
    return bool(program.holds([_as_flow(f, program.q) for f in flows], unsigned).all())


# At q = 2 the flows are bits: bit f % 64 of word f // 64 of each row is flow f.


def _unpack(words: np.ndarray, count: int) -> np.ndarray:
    return np.unpackbits(words.astype("<u8").view(np.uint8), bitorder="little")[:count]


@_kernel
def _flip(rows, flow, qudit, values):
    for i in range(flow.shape[0]):
        if values[i]:
            rows[qudit[i], flow[i] >> 6] ^= np.uint64(1) << np.uint64(flow[i] & 63)


@_kernel
def _check_bits(n, flows, gate, qa, qb, scalar, record_start, records, in_flow, in_qudit, in_x, in_z, out_flow,
                out_qudit, out_x, out_z, start, end):
    """`_check` and the comparison with the inputs, at q = 2.  Returns (flows that fail, wrong signs)."""
    words = max((flows + 63) >> 6, 1)
    x = np.zeros((n, words), np.uint64)
    z = np.zeros((n, words), np.uint64)
    sign = np.zeros(words, np.uint64)
    bad = np.zeros(words, np.uint64)
    _flip(x, out_flow, out_qudit, out_x)
    _flip(z, out_flow, out_qudit, out_z)
    for f in range(flows):
        if start[f] != end[f]:
            sign[f >> 6] ^= np.uint64(1) << np.uint64(f & 63)
    record = record_start.shape[0] - 1
    for i in range(gate.shape[0] - 1, -1, -1):
        g = gate[i]
        if g == 0 or (g >= 17 and g != 22) or g == 22:
            continue
        a = qa[i]
        xa, za = x[a], z[a]
        if g <= 2:
            for w in range(words):
                sign[w] ^= za[w]
        elif g <= 4:
            for w in range(words):
                sign[w] ^= xa[w]
        elif g <= 6:
            for w in range(words):
                u, v = xa[w], za[w]
                sign[w] ^= u & v
                xa[w], za[w] = v, u
        elif g == 7:
            for w in range(words):
                sign[w] ^= xa[w] & ~za[w]
                za[w] ^= xa[w]
        elif g == 8:
            for w in range(words):
                sign[w] ^= xa[w] & za[w]
                za[w] ^= xa[w]
        elif g <= 12:
            b = qb[i]
            xb, zb = x[b], z[b]
            if g <= 10:
                for w in range(words):
                    sign[w] ^= xa[w] & zb[w] & ~(xb[w] ^ za[w])
                    xb[w] ^= xa[w]
                    za[w] ^= zb[w]
            else:
                for w in range(words):
                    sign[w] ^= xa[w] & xb[w] & (za[w] ^ zb[w])
                    za[w] ^= xb[w]
                    zb[w] ^= xa[w]
        elif g == 13:
            b = qb[i]
            for w in range(words):
                xa[w], x[b, w] = x[b, w], xa[w]
                za[w], z[b, w] = z[b, w], za[w]
        elif g == 16:
            for w in range(words):
                bad[w] |= xa[w]
                xa[w] = 0
                za[w] = 0
        else:
            record -= 1
            gets, other = (za, xa) if g == 14 else (xa, za)
            for s in range(record_start[record], record_start[record + 1]):
                f = records[s, 0]
                gets[f >> 6] ^= np.uint64(1) << np.uint64(f & 63)
            for w in range(words):
                bad[w] |= other[w]
    wanted_x = np.zeros((n, words), np.uint64)
    wanted_z = np.zeros((n, words), np.uint64)
    _flip(wanted_x, in_flow, in_qudit, in_x)
    _flip(wanted_z, in_flow, in_qudit, in_z)
    for a in range(n):
        for w in range(words):
            bad[w] |= (x[a, w] ^ wanted_x[a, w]) | (z[a, w] ^ wanted_z[a, w])
    return bad, sign


@_kernel
def _check_word(n, gate, qa, qb, record_start, records, in_flow, in_qudit, in_x, in_z, out_flow, out_qudit, out_x,
                out_z, start, end):
    """`_check_bits` for at most 64 flows, one word for each qudit."""
    x = np.zeros((n, 1), np.uint64)
    z = np.zeros((n, 1), np.uint64)
    _flip(x, out_flow, out_qudit, out_x)
    _flip(z, out_flow, out_qudit, out_z)
    x, z = x[:, 0], z[:, 0]
    one = np.uint64(1)
    sign, bad = np.uint64(0), np.uint64(0)
    for f in range(start.shape[0]):
        if start[f] != end[f]:
            sign ^= one << np.uint64(f)
    record = record_start.shape[0] - 1
    for i in range(gate.shape[0] - 1, -1, -1):
        g = gate[i]
        if g == 0 or g >= 17:
            continue
        a = qa[i]
        if g == 9 or g == 10:
            b = qb[i]
            xa, za, xb, zb = x[a], z[a], x[b], z[b]
            if xa | zb:
                sign ^= xa & zb & ~(xb ^ za)
                x[b] = xb ^ xa
                z[a] = za ^ zb
        elif g <= 2:
            sign ^= z[a]
        elif g <= 4:
            sign ^= x[a]
        elif g <= 6:
            u, v = x[a], z[a]
            sign ^= u & v
            x[a], z[a] = v, u
        elif g == 7:
            sign ^= x[a] & ~z[a]
            z[a] ^= x[a]
        elif g == 8:
            sign ^= x[a] & z[a]
            z[a] ^= x[a]
        elif g <= 12:
            b = qb[i]
            xa, za, xb, zb = x[a], z[a], x[b], z[b]
            sign ^= xa & xb & (za ^ zb)
            z[a] = za ^ xb
            z[b] = zb ^ xa
        elif g == 13:
            b = qb[i]
            x[a], x[b] = x[b], x[a]
            z[a], z[b] = z[b], z[a]
        elif g == 16:
            bad |= x[a]
            x[a] = 0
            z[a] = 0
        else:
            record -= 1
            bits = np.uint64(0)
            for s in range(record_start[record], record_start[record + 1]):
                bits ^= one << np.uint64(records[s, 0])
            if g == 14:
                z[a] ^= bits
                bad |= x[a]
            else:
                x[a] ^= bits
                bad |= z[a]
    wanted_x = np.zeros((n, 1), np.uint64)
    wanted_z = np.zeros((n, 1), np.uint64)
    _flip(wanted_x, in_flow, in_qudit, in_x)
    _flip(wanted_z, in_flow, in_qudit, in_z)
    for a in range(n):
        bad |= (x[a] ^ wanted_x[a, 0]) | (z[a] ^ wanted_z[a, 0])
    out = np.empty((2, 1), np.uint64)
    out[0, 0], out[1, 0] = bad, sign
    return out[0], out[1]


# ----------------------------------------------------------------- all flows


class _Row:
    """
    A flow of the part of the circuit after some point: phase + the value of the product `here` at
    that point is the value of W(out) after the circuit plus the listed records.
    """

    __slots__ = ("here", "out", "records", "phase")

    def __init__(self, here, out, records, phase=0):
        self.here, self.out, self.records, self.phase = here, out, records, phase


def _product_phase(u: dict, v: dict, q: int) -> int:
    """e with W(u) W(v) = w^e W(u + v) at odd q; at q = 2, W(u) W(v) = i^e W(u + v)."""
    total = 0
    for qudit, (c, d) in v.items():
        if qudit not in u:
            continue
        a, b = u[qudit]
        if q == 2:
            total += a * b + c * d - (a ^ c) * (b ^ d) + 2 * b * c
        else:
            total -= (a * d - c * b) * ((q + 1) // 2)
    return total % (4 if q == 2 else q)


def _times(u: dict, v: dict, factor: int, q: int) -> None:
    """u += factor * v, pointwise over qudits."""
    for qudit, (c, d) in v.items():
        a, b = u.get(qudit, (0, 0))
        a, b = (a + factor * c) % q, (b + factor * d) % q
        if a or b:
            u[qudit] = (a, b)
        else:
            del u[qudit]


def _combine(row: _Row, other: _Row, factor: int, q: int) -> None:
    """row *= other ** factor, as flows."""
    scaled_here = {k: (a * factor % q, b * factor % q) for k, (a, b) in other.here.items()}
    scaled_out = {k: (a * factor % q, b * factor % q) for k, (a, b) in other.out.items()}
    e = _product_phase(row.here, scaled_here, q) - _product_phase(row.out, scaled_out, q)
    if q == 2:
        row.phase = (row.phase + other.phase + (e % 4) // 2) % 2
    else:
        row.phase = (row.phase + factor * other.phase + e) % q
    _times(row.here, other.here, factor, q)
    _times(row.out, other.out, factor, q)
    for record, value in other.records.items():
        total = (row.records.get(record, 0) + factor * value) % q
        if total:
            row.records[record] = total
        else:
            del row.records[record]


def _generator_rows(program: _Program) -> list:
    """A basis of the flows, as rows whose `here` is the input."""
    q, n = program.q, program.n
    gate, qa, qb, scalar = (array.tolist() for array in program.arrays)
    rows: dict = {}
    touching = [set() for _ in range(n)]     # rows with a factor on each qudit
    count = 0

    def add(here, out, records):
        nonlocal count
        rows[count] = _Row(here, out, records)
        for qudit in here:
            touching[qudit].add(count)
        count += 1

    for k in range(n):
        add({k: (1, 0)}, {k: (1, 0)}, {})
        add({k: (0, 1)}, {k: (0, 1)}, {})

    def collapse(k, basis):
        """Removes one row that does not commute with a Z (0) or X (1) collapse of qudit k."""
        bad = [i for i in touching[k] if rows[i].here[k][basis]]
        if not bad:
            return
        pivot = min(bad, key=lambda i: (len(rows[i].here) + len(rows[i].records) + len(rows[i].out), i))
        inverse = pow(rows[pivot].here[k][basis], -1, q)
        for i in bad:
            if i != pivot:
                row = rows[i]
                _combine(row, rows[pivot], -row.here[k][basis] * inverse % q, q)
                for qudit in rows[pivot].here:
                    (touching[qudit].add if qudit in row.here else touching[qudit].discard)(i)
        for qudit in rows[pivot].here:
            touching[qudit].discard(pivot)
        del rows[pivot]

    def update(k, value_of):
        """Rewrites the factor of every row on qudit k by value_of(row, x, z)."""
        for i in list(touching[k]):
            row = rows[i]
            x, z = value_of(row, *row.here[k])
            if x or z:
                row.here[k] = (x, z)
            else:
                del row.here[k]
                touching[k].discard(i)

    record = program.num_records
    for index in range(len(gate) - 1, -1, -1):
        g, a, b = gate[index], qa[index], qb[index]
        if g == 0 or (g >= 17 and g != 22):
            continue
        if g <= 8 or g == 22:
            for i in touching[a]:
                row = rows[i]
                x, z, e = whole_tuple(_one_qudit(q, g, scalar[index], *row.here[a]))
                row.here[a] = (x, z)
                row.phase = (row.phase + e) % q
        elif g in (14, 15):
            record -= 1
            collapse(a, 0 if g == 14 else 1)
            # The measured operator has the value of the record just before the measurement.
            add({a: (0, 1) if g == 14 else (q - 1, 0)}, {}, {record: 1})
        elif g == 16:
            collapse(a, 0)
            update(a, lambda row, x, z: (x, 0))
        elif g == 13:
            both = touching[a] | touching[b]
            for i in both:
                here = rows[i].here
                first, second = here.pop(a, None), here.pop(b, None)
                if first:
                    here[b] = first
                if second:
                    here[a] = second
            touching[a], touching[b] = touching[b], touching[a]
        else:
            control = g in (9, 10)
            on_a, on_b = touching[a], touching[b]
            for i in on_a | on_b:
                row = rows[i]
                here = row.here
                first, second = here.get(a), here.get(b)
                xa, za = first or (0, 0)
                xb, zb = second or (0, 0)
                # Most rows are not changed: a CNOT moves x from a to b and z from b to a, a CZ
                # moves x of each to the z of the other.
                if not (xa or (zb if control else xb)):
                    continue
                xa, za, xb, zb, e = whole_tuple(_two_qudit(q, g, xa, za, xb, zb))
                if e:
                    row.phase = (row.phase + e) % q
                if xa or za:
                    here[a] = (xa, za)
                    if first is None:
                        on_a.add(i)
                elif first is not None:
                    del here[a]
                    on_a.discard(i)
                if xb or zb:
                    here[b] = (xb, zb)
                    if second is None:
                        on_b.add(i)
                elif second is not None:
                    del here[b]
                    on_b.discard(i)
    return list(rows.values())


def _pauli(factors: dict, q: int, phase: int) -> Pauli:
    """A Pauli from factors that are already reduced and not the identity."""
    pauli = object.__new__(Pauli)
    pauli.dimension, pauli.phase = q, phase
    pauli.factors = dict(sorted(factors.items())) if len(factors) > 1 else dict(factors)
    return pauli


def _flow(row: _Row, q: int) -> Flow:
    flow = object.__new__(Flow)
    flow.input, flow.output = _pauli(row.here, q, 0), _pauli(row.out, q, -row.phase % q)
    flow.records = dict(sorted(row.records.items()))
    return flow


def flow_generators(circuit: Circuit) -> list:
    """
    A list of flows that generates all flows of the circuit.

    Every flow of the circuit is a product of these: inputs, outputs and records add, and the
    phases follow from the products of the Paulis.  None of them is a product of the others.

    The list is the same on every build.  Going backwards, it starts with the X and Z of each qudit,
    and each measurement adds a flow at the end.  A measurement or reset that does not commute with
    some of the flows removes the shortest of them, by factors and records, and of those that are
    equally short the one with the lowest number in the list.  It multiplies the others by a power of
    that one.

    Args:
        circuit (Circuit): A Clifford circuit of prime dimension.  Noise is ignored.

    Returns:
        list[Flow]: The generators.  Their inputs carry no phase.
    """
    with _gc_paused():
        found = _native(circuit, "flow_generators", Flow, Pauli)
    return _flow_generators(circuit) if found is None else found


def _flow_generators(circuit: Circuit) -> list:
    program = _Program(circuit)
    return [_flow(row, program.q) for row in _generator_rows(program)]


def solve_flow_measurements(circuit: Circuit, flows) -> list:
    """
    For flows given without records, records that make each of them hold.

    Args:
        circuit (Circuit): A Clifford circuit of prime dimension.  Noise is ignored.
        flows (list of Flow or str): Their records are ignored.

    Returns:
        list: For each flow a dict {record: coefficient}, or None when no records make it hold.
            The choice is not unique when the circuit has detectors.
    """
    flows = list(flows)
    read = _read_flows(circuit, flows)
    found = None if read is None else _native(circuit, "solve_flows", read)
    return _solve_flow_measurements(circuit, flows) if found is None else found


def _solve_flow_measurements(circuit: Circuit, flows: list) -> list:
    program = _Program(circuit)
    q = program.q

    def key(row):
        """The first (side, qudit, part) of a row, and its value there, or None for no Pauli."""
        for side, factors in enumerate((row.here, row.out)):
            if factors:
                qudit = min(factors)
                part = 0 if factors[qudit][0] else 1
                return (side, qudit, part), factors[qudit][part]
        return None

    pivots: dict = {}
    constant = None     # a row without a Pauli whose phase is not 0: a measurement that always gives one value

    def reduce(row):
        while (found := key(row)) is not None:
            where, value = found
            if where not in pivots:
                return found
            pivot, inverse = pivots[where]
            _combine(row, pivot, -value * inverse % q, q)
        return None

    # Short rows first, so that the pivots stay short.
    for row in sorted(_generator_rows(program), key=lambda r: len(r.here) + len(r.out) + len(r.records)):
        found = reduce(row)
        if found is not None:
            pivots[found[0]] = row, pow(found[1], -1, q)
        elif row.phase and constant is None:
            constant = row
    out = []
    for flow in flows:
        flow = _as_flow(flow, q)
        program._factors([flow.input, flow.output])
        # Reducing the wanted Paulis to nothing leaves minus the records and phase of the product.
        row = _Row(dict(flow.input.factors), dict(flow.output.factors), {},
                   (flow.input.phase - flow.output.phase) % q)
        found = reduce(row)
        if found is None and row.phase and constant is not None:
            _combine(row, constant, -row.phase * pow(constant.phase, -1, q) % q, q)
        if found is not None or row.phase:
            out.append(None)
        else:
            out.append({record: -value % q for record, value in sorted(row.records.items())})
    return out
