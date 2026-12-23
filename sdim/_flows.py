"""
Flows of a Clifford circuit: which Pauli at the input becomes which Pauli at the output.

The value of a Pauli is k when the state gives it the eigenvalue w^k, w = exp(2 pi i / q).  The
flow `input -> output + c_1*rec[i] + ...` holds when, for every input state and every run, the value
of `input` before the circuit is the value of `output` after it plus c_1 times the outcome of
record i, and so on, mod q.  So a measurement has the flows `Z0 -> I + rec[0]` and `Z0 -> Z0`.
Records are the outcomes of M and M_X, counted from 0; negative numbers count from the end.  At
q = 2 this is Stim's flow.  Noise is ignored.
"""

from __future__ import annotations

import numpy as np

from ._lazy_jit import _kernel
from ._pauli import Pauli
from ._program_arrays import program_arrays
from .circuit import Circuit

__all__ = ["Flow", "has_flow", "has_all_flows", "flow_generators", "solve_flow_measurements"]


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
            left, arrow, right = text.partition("->")
            if not arrow:
                raise ValueError(f"a flow is written 'input -> output + rec[0]', not {text!r}")
            output_text, *terms = right.split("+") if not right.strip().startswith("+") else right.strip()[1:].split("+")
            input, output, records = left.strip(), output_text.strip(), {}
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
        self.n = circuit.num_qudits
        self.arrays = program_arrays(circuit, "flows")
        gate = self.arrays[0]
        self.num_records = int(np.count_nonzero((gate == 14) | (gate == 15)))

    def check_qudits(self, pauli: Pauli) -> None:
        for qudit in pauli.factors:
            if not 0 <= qudit < self.n:
                raise ValueError(f"the flow names qudit {qudit}, but the circuit has {self.n} qudits")

    def record(self, index: int) -> int:
        if not -self.num_records <= index < self.num_records:
            raise ValueError(f"no record {index}: the circuit has {self.num_records}")
        return index % self.num_records

    def holds(self, flows: list, unsigned: bool) -> np.ndarray:
        """Whether each flow holds."""
        q, n, k = self.q, self.n, len(flows)
        starts: list = [[] for _ in range(n)]
        terms: dict = {}
        phase = np.zeros(k, np.int64)
        for f, flow in enumerate(flows):
            if flow.input.dimension != q:
                raise ValueError(f"the flow has dimension {flow.input.dimension}, the circuit {q}")
            self.check_qudits(flow.input)
            self.check_qudits(flow.output)
            for qudit, (x, z) in flow.output.factors.items():
                starts[qudit].append((f, x, z))
            phase[f] = flow.output.phase
            mine: dict = {}
            for index, value in flow.records.items():
                record = self.record(index)
                mine[record] = (mine.get(record, 0) + value) % q
            for record, value in mine.items():
                if value:
                    terms.setdefault(record, []).append((f, value))
        length = np.array([len(entries) for entries in starts], np.int64)
        capacity = np.maximum(length, 4)
        offset = np.cumsum(capacity) - capacity
        pool = np.zeros((int(capacity.sum()), 3), np.int64)
        for qudit, entries in enumerate(starts):
            if entries:
                pool[offset[qudit]:offset[qudit] + len(entries)] = entries
        record_start = np.zeros(self.num_records + 1, np.int64)
        for record, entries in terms.items():
            record_start[record + 1] = len(entries)
        np.cumsum(record_start, out=record_start)
        records = np.array([entry for record in sorted(terms) for entry in terms[record]], np.int64).reshape(-1, 2)
        ok = np.ones(k, np.bool_)
        pool = _check(q, n, *self.arrays, record_start, records, offset, length, capacity, pool, phase, ok)
        # What is left at the input must be the input of each flow.
        left: list = [{} for _ in range(k)]
        for qudit in range(n):
            for f, x, z in pool[offset[qudit]:offset[qudit] + length[qudit]].tolist():
                left[f][qudit] = (x, z)
        for f, flow in enumerate(flows):
            ok[f] &= left[f] == flow.input.factors and (unsigned or int(phase[f]) == flow.input.phase)
        return ok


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
    program = _Program(circuit)
    return bool(program.holds([_as_flow(flow, program.q)], unsigned)[0])


def has_all_flows(circuit: Circuit, flows, *, unsigned: bool = False) -> bool:
    """Whether the circuit has every one of `flows` (see `has_flow`)."""
    program = _Program(circuit)
    return bool(program.holds([_as_flow(f, program.q) for f in flows], unsigned).all())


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
        pivot = min(bad, key=lambda i: len(rows[i].here) + len(rows[i].records) + len(rows[i].out))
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
                x, z, e = _one_qudit(q, g, scalar[index], *row.here[a])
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
                xa, za, xb, zb, e = _two_qudit(q, g, xa, za, xb, zb)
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

    Args:
        circuit (Circuit): A Clifford circuit of prime dimension.  Noise is ignored.

    Returns:
        list[Flow]: The generators.  Their inputs carry no phase.
    """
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
        program.check_qudits(flow.input)
        program.check_qudits(flow.output)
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
