"""
All detectors of a circuit: a basis of the sums of its records that have the same value in every noiseless shot,
each as short in time as it can be, at every prime q.  sdim/tableau/DETECTORS.md has the method.
"""

from __future__ import annotations

import numpy as np

from ._symbol_run import SymbolRun, circuit_arrays
from .circuit import Circuit
from .program import _linear_form, _resolve_record_references
from ._observable_sums import one_added_up

_M, _M_X, _RESET, _DETECTOR, _OBSERVABLE, _FEEDBACK = 14, 15, 16, 19, 20, 33


class FixedRecords:
    """
    A basis of the relations sum_r a_r rec[r] = constant (mod q) that hold in every noiseless shot.

    No two relations start at the same place or end at the same record.  A place is a record or a |0> that the
    circuit prepares, at its start or in a RESET, whose errors the relation notices.  So a sum of relations is
    never shorter in time than the longest of them.

    Attributes:
        dimension, num_records (int): q, and the number of M and M_X of the circuit.
        start, record, coef (np.ndarray): The terms of relation k are start[k] .. start[k + 1], by record (its
            index in rec[...]) with coefficients in [1, q), the last one 1.
        constant (np.ndarray): The value of each sum.
        from_input (np.ndarray): Whether a relation needs that the circuit starts in |0...0>.
    """

    def __init__(self, circuit, *, backend: str = "auto"):
        """
        Args:
            circuit (Circuit): Clifford gates, M, M_X, RESET and FEEDBACK.  N1 and N2 are left out, and
                annotations have no effect.
            backend (str): "auto", "native" or "numba" (see sdim._backend).

        Raises:
            ValueError: As SymbolRun raises for other gates.
        """
        n, q = int(circuit.num_qudits), int(circuit.dimension)
        arrays = circuit_arrays(circuit, noise=False)
        plain = SymbolRun._of_arrays(n, q, arrays, circuit.gate_data, resets=False, backend=backend)
        arrays, places = _with_known_digits(arrays, n)
        run = SymbolRun._of_arrays(n, q, arrays, circuit.gate_data, resets=False, backend=backend)
        relations = _shortest(run, q)
        self.dimension, self.num_records = q, plain.num_records
        # What is left without the known digits.  A relation of digits alone cannot be: they are all independent.
        kept = [[(int(places[r]), c) for r, c in relation if places[r] >= 0] for relation in relations]
        self.start = np.concatenate([[0], np.cumsum([len(k) for k in kept])]).astype(np.int64)
        terms = np.array([t for k in kept for t in k], dtype=np.int64).reshape(-1, 2)
        self.record, self.coef = terms[:, 0], terms[:, 1]
        self._begins = np.array([relation[0][0] for relation in relations], dtype=np.int64)
        self.from_input = self._begins < 2 * n
        self.constant = np.array([sum(c * int(plain.constant[r]) for r, c in k) % q for k in kept], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.constant)

    def terms(self, k: int) -> dict:
        """{record: coefficient} of a relation."""
        part = slice(self.start[k], self.start[k + 1])
        return dict(zip(self.record[part].tolist(), self.coef[part].tolist()))

    def expression(self, k: int) -> str:
        """A relation as the expression of a DETECTOR, the last record first."""
        q, text = self.dimension, ""
        for r, c in reversed(self.terms(k).items()):
            c = c - q if c > q // 2 and c != 1 else c
            factor = "" if abs(c) == 1 else f"{abs(c)} * "
            text += (" - " if c < 0 else " + ") + f"{factor}rec[{r}]"
        return text[3:]


def _with_known_digits(arrays, n):
    """
    (arrays, places): M_X and M after each |0>, whose digit is then random but known.  places[r] is the record of
    the circuit that record r of the new one is, or -1.
    """
    ends, gates, qudits, targets, first, second = arrays
    row = np.repeat(np.arange(len(gates)), np.diff(ends, prepend=np.int64(0)))
    count = len(row)
    kind = gates[row]
    resets = np.flatnonzero(kind == _RESET)
    measured = (kind == _M) | (kind == _M_X)
    # Two new operations at each of these places, first at the start and then behind each RESET.
    at = np.concatenate([np.zeros(n, dtype=np.int64), resets + 1])
    whom = np.concatenate([np.arange(n), qudits[:count][resets]])
    at, whom = np.repeat(at, 2), np.repeat(whom, 2)
    new = np.tile([_M_X, _M], len(at) // 2)
    places = np.insert(np.where(measured, np.cumsum(measured) - 1, -2), at, -1)
    places = places[places != -2]
    where = np.flatnonzero(places >= 0)
    targets = targets[:count].copy()
    feedback = np.flatnonzero(kind == _FEEDBACK)
    targets[feedback] = where[targets[feedback]]
    made = [np.insert(part, at, values).astype(np.int64) for part, values in
            ((kind, new), (qudits[:count], whom), (targets, 0), (first[row], 0), (second[row], 0))]
    return (np.arange(1, len(made[0]) + 1, dtype=np.int64), *made), places


def _shortest(run, q):
    """
    One relation for each record that is not random, as (record, coefficient) pairs in order, the last one with
    coefficient 1.  A relation loses its first record as long as an earlier one starts there too.
    """
    symbols = np.empty(run.num_symbols, dtype=np.int64)
    drawn = np.flatnonzero(run.random >= 0)
    symbols[run.random[drawn]] = drawn
    start, records, coefs = run.start.tolist(), symbols[run.symbol].tolist(), run.coef.tolist()
    first_at, found = {}, []
    for r in np.flatnonzero(run.random < 0).tolist():
        part = slice(start[r], start[r + 1])
        relation = dict(zip(records[part], [q - c for c in (coefs[part] or [1] * (start[r + 1] - start[r]))]))
        relation[r] = 1
        begin = min(relation)
        while begin in first_at:
            other = first_at[begin]
            by = relation[begin] * pow(other[begin], -1, q) % q
            for i, c in other.items():
                c = (relation.get(i, 0) - by * c) % q
                if c:
                    relation[i] = c
                else:
                    del relation[i]
            begin = min(relation)
        first_at[begin] = relation
        found.append(sorted(relation.items()))
    return found


def declared_detectors(circuit) -> list:
    """(name, {record: coefficient}) for each DETECTOR and LOGICAL_OBSERVABLE of a circuit, without constants."""
    circuit = one_added_up(circuit)
    q, seen, found, counts = int(circuit.dimension), 0, [], {_DETECTOR: 0, _OBSERVABLE: 0}
    for operation in circuit.operations:
        g = operation.gate_id
        seen += g in (_M, _M_X)
        if g not in counts:
            continue
        name = ("Detector" if g == _DETECTOR else "Observable") + f" {counts[g]}"
        counts[g] += 1
        source, records = _resolve_record_references(operation.params["expr"], seen, name)
        form = _linear_form(source, q)
        if form is None:
            raise ValueError(f"{name} is not linear in its records: {operation.params['expr']!r}.")
        found.append((name, {records[j]: c for j, c in form[1].items()}))
    return found


def missing_detectors(circuit, *, unknown_input: bool = False, backend: str = "auto") -> Circuit:
    """
    DETECTOR lines that complete those of a circuit, as Stim's method of this name, but short in time.

    Appended to the circuit, every relation between its records is a sum of declared detectors and observables.

    Args:
        circuit (Circuit): As FixedRecords takes, with detectors and observables that are linear.
        unknown_input (bool): Leave out what holds only because the circuit starts in |0...0>.
        backend (str): "auto", "native" or "numba".

    Returns:
        Circuit: The DETECTOR lines alone, on as many qudits.

    Raises:
        ValueError: If a declared detector or observable is random without noise, or not linear.
    """
    fixed = FixedRecords(circuit, backend=backend)
    q = fixed.dimension
    relations = [fixed.terms(k) for k in range(len(fixed))]
    by_end = {max(relation): k for k, relation in enumerate(relations)}
    wanted = ~fixed.from_input if unknown_input else np.ones(len(fixed), dtype=bool)
    # Each declared one as a sum of relations, from its last record on.  Then an elimination, in which the
    # relations that are not wanted go first.
    pivots = {}
    for name, left in declared_detectors(circuit):
        left, parts = dict(left), {}
        while left:
            end = max(left)
            k = by_end.get(end)
            if k is None:
                raise ValueError(f"{name} is random in a circuit without noise.")
            parts[k] = left[end]
            _subtract(left, relations[k], left[end], q)
        while parts:
            k = min(parts, key=lambda k: (wanted[k], len(relations[k]) * -1, k))
            if k not in pivots:
                pivots[k] = parts
                break
            _subtract(parts, pivots[k], parts[k] * pow(pivots[k][k], -1, q) % q, q)
    made = Circuit(circuit.num_qudits, circuit.dimension)
    for k in np.flatnonzero(wanted).tolist():
        if k not in pivots:
            made.add_gate("DETECTOR", expr=fixed.expression(k))
    return made


def _subtract(left, other, by, q):
    """left -= by other."""
    for i, c in other.items():
        c = (left.get(i, 0) - by * c) % q
        if c:
            left[i] = c
        else:
            left.pop(i, None)
