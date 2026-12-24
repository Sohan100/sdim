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

4. A circuit with noise takes relations.  At q > 2 and from DENSE_QUDITS qudits on, the search is slower than several
   shots of the default sampler if the sums of records reach many qudits.  `is_dense` finds this from a
   few strings, and the default sampler has the circuit.

These rules look at the circuit only.  So a seed gives the same rows for any number of shots.

The first call can be for one shot at q > 2.  `first_row` then runs one shot of the tableau, with random outcome f from
fill f.  A row depends on the fills only, so this is the row that the plan gives, and the plan waits for the next call.
"""

from __future__ import annotations

from itertools import groupby

import numpy as np

from . import _backend
from . import _frame_forward as frame
from . import _measurement_records as records
from ._measurement_records_kernel import _transposed_gates
from ._pauli_run import _operations
from ._primes import isprime
from ._symbol_run import _N1, _N2, SymbolRun, TooManyTerms, _digit_words, circuit_arrays
from .circuit import operations_of

# The run keeps up to one number for each qudit and record.  This is the most that they may take, in bytes.
MOST_WORK = 1 << 28
# The forms have at most this many terms, and this many more for each gate.  A term takes 12 bytes.
_MOST_TERMS = 1 << 22, 64
# Relations have one to three terms for each record on codes.
LONG = 4
# A circuit with fewer gates than this, at q = 2 and above, and at most that many qudits looks for relations first.
_SMALL, _FEW_QUDITS = (4096, 1024), 256

# At q > 2, the qudits from which on a first shot comes from the tableau, and the records up to which some plan is sure to
# serve the circuit later.  The forms of r records have at most (r / 2)^2 terms, and r / 2 more for the random ones.
_SHOT_QUDITS, _SHOT_RECORDS = 32, 1 << 12
# A circuit with noise on records.DENSE_QUDITS qudits or more is dense if a single Z goes to _DENSE_SPREAD qudits on
# average.  In the memory of a surface code it goes to about 4.
_DENSE_SPREAD = 8
_STRINGS = 32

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

    def __init__(self, n: int, q: int, arrays: tuple, run: SymbolRun, tables: list | None, constants=None,
                 reset_columns: bool = True):
        """`constants` takes the relations and gives their constants, for another start than |0>."""
        *relations, own = as_relations(run)
        relations = tuple(relations)
        own = own if constants is None else constants(relations)
        slots, columns = None, 0
        if not reset_columns:
            relations, own, slots, columns = records._measured_only(_record_gates(arrays), relations, own, _backend._native())
        super().__init__(n, q, _Quiet(n, q, arrays, run.num_records), relations, own, tables, slots, columns)


def _record_gates(arrays: tuple) -> np.ndarray:
    """The records of circuit_arrays as the rows (gate id, 0, 0) of one array, as `_measured_only` takes gates."""
    ends, gates = arrays[:2]
    records_of = np.repeat(gates, np.diff(ends, prepend=0))
    records_of = records_of[(records_of >= 14) & (records_of <= 16)]
    rows = np.zeros((len(records_of), 3), dtype=np.int64)
    rows[:, 0] = records_of
    return rows.reshape(-1)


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


def form_plan(circuits: list, n: int, q: int, short: bool = False, initial=None,
              reset_columns: bool = True) -> FormPlan | None:
    """
    The plan of circuits run one after the other on n qudits, from their forms, or None if they don't serve
    the circuits: at composite q, with noise, or above the limits, which are lower with short=True.  The answer does
    not depend on the extension.  They start in |0> or in the computational basis state `initial`.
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
    most = _MOST_TERMS[0] + _MOST_TERMS[1] * acting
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
    constants = None if initial is None else lambda relations: records._shot_constants(circuits, initial, q, relations)
    return FormPlan(n, q, tuple(part.copy() for part in arrays[:5]), run, tables, constants, reset_columns)


def spread(n: int, q: int, arrays: tuple) -> int:
    """
    The qudits that _STRINGS strings Z act on, all together, after they went back through the longest stretch of
    circuit_arrays without a measurement.  0 for wrong qudits.  native/src/record_spread.cpp has the same.
    """
    native = _backend._native()
    if native is not None:
        return native.record_spread(n, q, *(np.ascontiguousarray(part, dtype=np.int64) for part in arrays))
    ends, gates, qudits, targets, first, second = arrays
    sizes = np.diff(ends, prepend=np.int64(0))
    block = np.repeat(np.arange(len(gates)), sizes)
    code = gates[block]
    acts = (code >= 1) & (code <= 13) | (code == _MUL)
    two = (code >= 9) & (code <= 13)
    measured = (gates[block] >= 14) & (gates[block] <= 16)
    if (acts & ((qudits < 0) | (qudits >= n)) | two & ((targets < 0) | (targets >= n) | (qudits == targets))).any():
        return 0
    stretch = np.cumsum(measured)
    counts = np.bincount(stretch[acts], minlength=1)
    longest = acts & (stretch == counts.argmax())
    code, a, b = code[longest], qudits[longest], np.where(code == _MUL, block, targets)[longest]
    rows = np.zeros((2 * n, _STRINGS), dtype=np.int64)
    rows[np.arange(_STRINGS) * n // _STRINGS, np.arange(_STRINGS)] = 1
    factors = np.stack((first, second), axis=1).reshape(-1)
    _transposed_gates(rows, np.stack((code, a, b), axis=1), 0, len(code), factors, q)
    return int(((rows[:n] != 0) | (rows[n:] != 0)).sum())


def is_dense(circuits: list, n: int, q: int) -> bool:
    """Whether circuits have noise and sums of records that reach many qudits."""
    found = noise = False
    for circuit in circuits:
        try:
            arrays = circuit_arrays(circuit, noise=False)
        except ValueError:
            return False
        gates = _operations(circuit)[1]
        noise = noise or bool(((gates == 17) | (gates == 18)).any())
        found = found or spread(n, q, arrays) >= _DENSE_SPREAD * _STRINGS
    return noise and found


def first_row(program, circuit, n: int, q: int) -> np.ndarray | None:
    """
    The records of one shot, of shape (1, records), for the first call of a program with one circuit in |0>, with what
    the call draws and leaves.  None, with nothing drawn, for the calls that need a plan.
    """
    if q == 2 or n < _SHOT_QUDITS or not isprime(q):
        return None
    from .program import _check_simulation, _records_needed_cached
    from .tableau import tableau_runner

    native, store = _backend._native(), operations_of(circuit)
    if native is None or not _backend.is_store(store) or store.closed or not tableau_runner.columns_run(n, q):
        return None
    if frame.is_long([circuit]):
        return None
    state = program.__dict__
    with store:
        store._packed()
        key = store, len(store.rows), n, q
        kept, last = state.get("_record_plan"), state.get("_record_shot")
        if (kept is not None and kept[0][0] is store and kept[0][1] == key[1]
                or last is not None and last[0] is store and last[1:] == key[1:]):
            return None
        arrays = _joined([circuit], q)
        if arrays is None:
            return None
        ends, gates = arrays[:2]
        count = int(np.diff(ends, prepend=np.int64(0))[(gates >= 14) & (gates <= 16)].sum())
        if not 0 < count <= _SHOT_RECORDS or 4 * n * count > MOST_WORK:
            return None
        if ((gates == 19) | (gates == 20)).any():
            _check_simulation([circuit])
        operations = tableau_runner.flat_operations(store, n, q, _records_needed_cached)
        if operations is None or operations.measurements != count:
            return None
        quiet = _Quiet(n, q, tuple(part.copy() for part in arrays[:5]), count)
        none = np.empty(0, dtype=np.int64)
        rows = native.RecordRows(q, count, quiet.fill_width, np.zeros(1, dtype=np.int64), none, none, none)
        fills = np.empty((1, count), dtype=np.uint8 if q < 128 else np.uint32)
        rows.sample(*records._seed_key(), 0, 1, None, fills, False, _backend.native_isa(), False)
        records._leave(program, _Shot(quiet), None)
        draw = iter(fills[0].tolist()).__next__
        row = native.flat_column_shot(operations, lambda bits: draw(), _backend.native_isa()).row()
        state["_record_shot"] = key
    return row % q


class _Shot:
    """What the shot without noise after a first row needs of a plan."""

    def __init__(self, noise: _Quiet):
        self.noise = noise


def _known_dense(program, circuits: list, n: int, q: int) -> bool:
    """`is_dense`, which a program keeps under the keys of `_kept_plan` until a circuit changes."""
    store = operations_of(circuits[0]) if len(circuits) == 1 else None
    kept = program.__dict__.get("_record_dense")
    if _backend.is_store(store) and not store.closed:
        key = store, len(store.rows), len(store.pending), n, q
        if kept is not None and kept[0][0] is store and not store.folded and kept[0][1:] == key[1:]:
            return kept[1]
        dense = is_dense(circuits, n, q)
        if not store.closed and not _scalar_can_change(circuits[0]):
            # Reading the store can have packed its rows.
            program.__dict__["_record_dense"] = (store, len(store.rows), len(store.pending), n, q), dense
        return dense
    if kept is not None and kept[0] == ("copy", n, q) and kept[2].same_circuits(circuits):
        return kept[1]
    dense = is_dense(circuits, n, q)
    program.__dict__["_record_dense"] = ("copy", n, q), dense, frame._snapshot(circuits)
    return dense


def dense_for(program, circuits: list, n: int, q: int) -> bool:
    """Whether the default sampler serves circuits because they are dense, whatever basis state they start in."""
    if q == 2 or n < records.DENSE_QUDITS:
        return False
    return is_dense(circuits, n, q) if program is None else _known_dense(program, circuits, n, q)


def first_plan(circuits: list, n: int, q: int, program=None, reset_columns: bool = True,
               tell: bool = False) -> records.RecordPlan | None:
    """
    The plan of circuits in |0>, or None for those that neither forms nor relations serve.  The Program of the circuits
    keeps that they are dense.
    """
    if dense_for(program, circuits, n, q):
        return None
    size = 0
    for circuit in circuits:
        operations = operations_of(circuit)
        if _backend.is_store(operations):
            with operations:
                size += operations.count()
        else:
            size += len(circuit.operations)
    small = size < _SMALL[q > 2] and n <= _FEW_QUDITS
    plan = None if small else form_plan(circuits, n, q, short=True, reset_columns=reset_columns)
    if plan is None:
        plan = records.plan_of(circuits, n, q, reset_columns=reset_columns, tell=True)
    if plan is None or plan is records.STOPPED:
        plan = form_plan(circuits, n, q, reset_columns=reset_columns) or (plan if tell else None)
    return plan
