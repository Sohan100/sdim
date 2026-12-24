"""
The records of a noiseless circuit from one run with symbols (sdim._symbol_run), for sdim._measurement_records.

A form writes a record with random records only, so it is a relation as well, and `form_plan` makes a RecordPlan of
the forms.  The random records are the same in both, and so are their fills.  The rows are therefore the same bytes, and
we choose between forms and relations by what they cost:

1. On all but small circuits the run is faster than the search for relations, so a circuit without noise starts with
   its forms.
2. In a running parity a relation is short where a form has all earlier outcomes.  The run stops once the forms have
   more than about LONG terms for each record, and the circuit takes relations.
3. If the relations have too many terms as well, we take the long forms, up to the same number of terms.

These rules look at the circuit only.  So a seed gives the same rows for any number of shots.
"""

from __future__ import annotations

from itertools import groupby

import numpy as np

from . import _backend
from . import _frame_forward as frame
from . import _measurement_records as records
from ._pauli_run import _operations
from ._primes import isprime
from ._symbol_run import _N1, _N2, SymbolRun, TooManyTerms, _digit_words, circuit_arrays
from .circuit import operations_of

# The run keeps up to one number for each qudit and record.  This is the most that they may take, in bytes.  The most
# terms are those of the relations, _MOST_TERMS in sdim._measurement_records, and take 12 bytes each.
MOST_WORK = 1 << 28
# Relations have one to three terms for each record on codes.
LONG = 4
# A circuit with fewer gates than this, at q = 2 and above, and at most that many qudits looks for relations first.
_SMALL, _FEW_QUDITS = (4096, 1024), 256

_MUL = 22
_CLIFFORD = np.zeros(64, dtype=bool)
_CLIFFORD[[*range(17), 19, 20, 21, _MUL]] = True


class _Quiet:
    """What a RecordPlan and a reference shot read of a sdim._frame_forward.ForwardPlan, for gates without noise."""

    shots, n_blocks, expected, can_change = 1024, 0, 0.0, False

    def __init__(self, n: int, q: int, arrays: tuple, count: int):
        self.n, self.q, self.arrays, self.records = n, q, arrays, count
        self.native, self.fill_width = _backend._native(), _digit_words(q)

    def _rows(self):
        """(gate id, first operation, end, scalar) of each row that acts."""
        ends, gates, _, _, first = self.arrays
        begins = np.concatenate(([0], ends[:-1])) if len(ends) else ends
        acts = (gates >= 1) & (gates <= 16) | (gates == _MUL)
        return zip(*(part[acts].tolist() for part in (gates, begins, ends, first)))

    def gates(self) -> list:
        """The gates as (gate id, qudits, targets), as ForwardPlan.gates has them, without the scalars."""
        qudits, targets = self.arrays[2:4]
        return [(gate, qudits[lo:hi].tolist(), targets[lo:hi].tolist()) for gate, lo, hi, _ in self._rows() if hi > lo]

    def circuit(self):
        """The circuit without its detectors."""
        from .circuit import Circuit

        out = Circuit(self.n, self.q)
        qudits, targets = self.arrays[2:4]
        for gate, lo, hi, scalar in self._rows():
            if hi == lo:
                continue
            own = qudits[lo:hi].tolist()
            if gate == _MUL:
                for qudit in own:
                    out.add_gate("MUL", qudit, a=scalar)
            else:
                out.add_gates(frame._NAMES[gate], own, *([targets[lo:hi].tolist()] if 9 <= gate <= 13 else []))
        return out


class FormPlan(records.RecordPlan):
    """A RecordPlan whose relations are forms."""

    def __init__(self, n: int, q: int, arrays: tuple, run: SymbolRun, tables: list | None):
        *relations, constants = as_relations(run)
        super().__init__(n, q, _Quiet(n, q, arrays, run.num_records), tuple(relations), constants, tables)


def as_relations(run: SymbolRun) -> tuple:
    """The forms of the fixed records as the columns (ends, records, factors, constants) of sdim._native.record_relations."""
    q, fixed, free = run.dimension, run.random < 0, np.flatnonzero(run.random >= 0)
    count = run.num_records - len(free)
    size = len(run.symbol) - len(free) + count
    ends, rows, factors = np.empty(count + 1, np.int64), np.empty(size, np.int64), np.empty(size, np.int64)
    constants = np.empty(count, np.int64)
    module = _backend._native()
    if module is not None:
        module.forms_as_relations(q, run.constant, run.start, run.symbol, run._coef, run.random, ends, rows, factors,
                                  constants)
        return ends, rows, factors, constants
    sizes = np.diff(run.start)
    ends[0] = 0
    np.cumsum(sizes[fixed] + 1, out=ends[1:])
    last = np.zeros(size, dtype=bool)
    last[ends[1:] - 1] = True
    taken = np.repeat(fixed, sizes)
    rows[last], factors[last] = np.flatnonzero(fixed), 1
    rows[~last], factors[~last] = free[run.symbol[taken]], q - run.coef[taken]
    constants[:] = run.constant[fixed]
    return ends, rows, factors, constants


def _too_wide(n: int, q: int, count: int) -> bool:
    """Whether the run of `count` records on n qudits would take more than MOST_WORK bytes."""
    bits = 1 if q == 2 else 2 if q == 3 else 8 if q < 128 else 16 if q < 32768 else 32
    return n * count * bits > 8 * MOST_WORK


def relations_of_gates(n: int, q: int, gates, factors, most: int) -> tuple | None:
    """
    `as_relations` for the gate rows and factors of sdim._frame_forward, which leave the noise out, or None above the limits.
    The forms do not depend on the noise, since a relation holds for the rows of every fault.
    """
    code, qudits, targets = np.asarray(gates).reshape(-1, 3).T.astype(np.int64)
    if _too_wide(n, q, int(np.count_nonzero((code >= 14) & (code <= 16)))):
        return None
    first, second = np.zeros((2, len(code)), dtype=np.int64)
    scaled = code == _MUL
    if scaled.any():
        first[scaled], second[scaled] = np.asarray(factors).reshape(-1, 2)[targets[scaled]].T
        targets[scaled] = 0
    # The rows are checked, so the run has no use for the names of the gates.
    try:
        run = SymbolRun._of_arrays(n, q, (np.arange(1, len(code) + 1), code, qudits, targets, first, second), None,
                                   most_terms=most)
    except TooManyTerms:
        return None
    return as_relations(run)


def _joined(circuits: list, q: int) -> tuple | None:
    """The arrays of circuit_arrays for circuits one after the other, or None if one has something else than gates."""
    parts = []
    for circuit in circuits:
        if circuit.dimension != q or records.has_noise(circuit):
            return None
        try:
            parts.append(circuit_arrays(circuit))
        except ValueError:      # noise, or a gate that is not Clifford
            return None
        if not _CLIFFORD[parts[-1][1]].all():
            return None
    if len(parts) == 1:
        return parts[0]
    before = np.cumsum([0] + [len(part[2]) for part in parts[:-1]])
    parts = [(part[0] + shift, *part[1:]) for part, shift in zip(parts, before)]
    return tuple(np.concatenate(columns) for columns in zip(*parts))


def _scalar_can_change(circuit) -> bool:
    _, gates, _, _, params = _operations(circuit)
    return any(frame._can_change(params(int(row))) for row in np.flatnonzero(gates == _MUL))


def form_plan(circuits: list, n: int, q: int, short: bool = False) -> FormPlan | None:
    """
    The plan of circuits run one after the other on n qudits in |0>, from their forms, or None if they don't serve
    the circuits: at composite q, with noise, or above the limits, which are lower with short=True.  The answer does
    not depend on the extension.
    """
    from .program import _check_simulation

    if not circuits or not 2 <= q < 1 << 31 or not isprime(q):
        return None
    arrays = _joined(circuits, q)
    if arrays is None:
        return None
    ends, gates, qudits = arrays[:3]
    sizes = np.diff(ends, prepend=0)
    if (gates == 0).any():      # an I does nothing, but the default sampler refuses one outside the qudits
        on = qudits[np.repeat(gates == 0, sizes)]
        if ((on < -n) | (on >= n)).any():
            return None
    count = int(sizes[(gates >= 14) & (gates <= 16)].sum())
    if _too_wide(n, q, count):
        return None
    acting = int(sizes[(gates >= 1) & (gates <= 16) | (gates == _MUL)].sum())
    most = records._MOST_TERMS[0] + records._MOST_TERMS[1] * acting
    if short:
        most = min(most, int(LONG * count) + 1024)
    try:
        run = SymbolRun._of_arrays(n, q, arrays, circuits[0].gate_data, most_terms=most)
    except ValueError:      # too many terms, or a qudit that only the other samplers know what to do with
        return None
    if ((gates == 19) | (gates == 20)).any():
        _check_simulation(circuits)
    # The owner of an array with one number could change the scalar of a MUL in place.
    tables = None if (gates == _MUL).any() and any(map(_scalar_can_change, circuits)) else []
    return FormPlan(n, q, tuple(part.copy() for part in arrays[:5]), run, tables)


def first_plan(circuits: list, n: int, q: int) -> records.RecordPlan | None:
    """The plan of circuits in |0>, or None for those that neither forms nor relations serve."""
    size = 0
    for circuit in circuits:
        operations = operations_of(circuit)
        if _backend.is_store(operations):
            with operations:
                size += operations.count()
        else:
            size += len(circuit.operations)
    small = size < _SMALL[q > 2] and n <= _FEW_QUDITS
    return (None if small else form_plan(circuits, n, q, short=True)) or records.plan_of(circuits, n, q) \
        or form_plan(circuits, n, q)
