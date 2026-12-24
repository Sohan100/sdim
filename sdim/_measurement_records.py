"""
Measurement records from one fill for each random outcome, by the rules of `docs/measurement-records.md`.

`plan_of` reads the circuits and finds the relations between the records with their constants
(native/src/record_relations.cpp). The detectors of the relations come from the plan of `sdim._frame_forward`, and
native/src/record_rows.cpp turns them and the fills into records. Without the extension `sdim._measurement_records_kernel`
does both, with constants from one shot on the tableau, and gives the same rows.
"""

from __future__ import annotations

import copy
import random
import threading

import numpy as np

from . import _backend
from . import _frame_forward as frame
from ._primes import isprime
from ._sampling import _check_bit_packed, _sample_dtype
from .circuit import _OperationStore, operations_of
from .tableau.tableau_prime import PendingIdentity

# The relations of a circuit have at most this many terms, and this many more for each gate. A circuit with more is left to
# the sampler with a reference shot, whose shots do not cost more then. The two searches find the same relations, so this
# choice does not depend on the extension.
_MOST_TERMS = 1 << 22, 64
# The most entries that the search for relations of more than two sums writes, at q = 2 and at the others.
_MOST_SOLVING = 1 << 28, 1 << 22
# The rows of detectors between the two samplers have about this many bytes, and at least this many shots.
_PIECE_BYTES, _PIECE_SHOTS = 1 << 18, 1024
# The first call of a plan makes the table of the noise from this many shots on.
_TABLE_SHOTS = 256
_DETECTORS = np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.uint32)


class _Kinds(frame._Kinds):
    """The kinds of a store, with a copy of each table of Paulis, which can also be in the hands of somebody else."""

    def __init__(self, q: int):
        super().__init__(q)
        self.tables: list | None = []

    def store_row(self, head: tuple, value, gate: int):
        params = self.params(head, value)
        for held in (params, *params.values()):
            if type(held) is dict:
                if self.tables is not None:
                    self.tables.append((held, dict(held)))
            elif not isinstance(held, (str, float, int, type(None))):
                self.tables = None      # nothing says when it changes
        return self.noise(params, gate == frame._N2)

    def factor(self, params: dict) -> tuple:
        if frame._can_change(params):
            self.tables = None          # as above, for the scalar of a MUL
        return super().factor(params)


class RecordPlan:
    """
    Circuits ready for the shots of their records. Threads can share it.

    Attributes:
        q (int): The dimension.
        records (int): The M, M_X and RESET operations.
        relations (tuple): The records that the earlier ones fix, as columns (ends, records, factors) with the record
            itself last, and the constant of each.
        noise (ForwardPlan): The noise, with a detector for each relation.
        tables (list | None): The dicts of the noise of a store, each with a copy, or None if there is no telling whether
            the noise has changed.
        slots (np.ndarray | None): Where the values of each record go, or None if each has a column (see _measured_only).
        columns (int): The columns of the rows.
    """

    def __init__(self, n: int, q: int, noise: frame.ForwardPlan, relations: tuple, constants: np.ndarray,
                 tables: list | None = None, slots: np.ndarray | None = None, columns: int = 0):
        ends, rows, coefs = relations
        self.tables = tables
        self.q, self.records, self.noise = q, noise.records, noise
        self.relations = ends, rows, coefs, constants
        self.slots, self.columns = slots, self.records if slots is None else columns
        self.noisy = noise.n_blocks > 0 and len(constants) > 0
        self.rows = None
        if noise.native is not None:
            self.rows = _backend._native().RecordRows(q, self.records, noise.fill_width, ends, rows, coefs, constants,
                                                     slots, self.columns)
        # The rows of the detectors: packed at q = 2, else values that have room for a sum of two.
        self.dtype = _DETECTORS[0 if q <= 128 else 1 if q <= 1 << 15 else 2]
        self.width = (len(constants) + 7) // 8 if q == 2 else len(constants)
        self.packed_width = (self.columns + 7) // 8
        # For `same_records`, which has the lock of the only program with this plan.
        self.one_row = self.det_rows(1)
        self.from_table = False
        self._calls = 0
        piece = _PIECE_BYTES // max(1, self.width * self.dtype.itemsize) // _PIECE_SHOTS
        self.piece = _PIECE_SHOTS * max(1, piece)

    def same_noise(self) -> bool:
        """Whether the tables of the noise are as they were."""
        for held, kept in self.tables:
            if held != kept:
                return False
        return True

    @property
    def random(self) -> np.ndarray:
        """The numbers of the records that the earlier ones do not fix."""
        ends, rows = self.relations[:2]
        fixed = np.zeros(self.records, dtype=bool)
        fixed[rows[ends[1:] - 1]] = True
        if self.slots is not None:
            fixed |= self.slots == _LEFT_OUT
        return np.flatnonzero(~fixed)

    def expect(self, shots: int) -> None:
        """
        Says that a call of this many shots comes. A table of what each noise gate reaches is worth it for many shots, or
        from the second call on. The rows are the same with and without it.
        """
        self._calls += 1
        if not self.from_table and self.noisy and (self._calls == 2 or shots >= _TABLE_SHOTS):
            self.from_table = self.noise.make_table()

    def det_rows(self, count: int) -> tuple:
        """Room for the detectors of some shots, and for no observables."""
        det = np.empty((count, self.width), dtype=self.dtype)
        return det, det[:, :0]

    def fill(self, key: tuple, first: int, out, packed: bool, stream: bool = False, isa: str | None = None) -> None:
        """Writes the records of the shots from `first` on, a multiple of 64, to the rows of out."""
        isa = isa or _backend.native_isa()
        count = len(out)
        for lo in range(0, count, self.piece):
            rows = out[lo:lo + self.piece] if count > self.piece else out
            det = None
            if self.noisy:
                det, rest = self.det_rows(len(rows))
                if self.rows is not None:
                    self.noise.native.sample(*key, first + lo, len(rows), det, rest, self.q == 2, isa,
                                             self.from_table, False)
                else:
                    from ._frame_forward_kernel import write_rows

                    write_rows(self.noise, key, first + lo, len(rows), det, rest, self.q == 2, self.from_table)
            if self.rows is not None:
                self.rows.sample(*key, first + lo, len(rows), det, rows, packed, isa, stream)
            else:
                from ._measurement_records_kernel import record_rows

                record_rows(self, key, first + lo, det, rows, packed)


# The slots of records that have none: a random one still has its fill, and a fixed one is gone with its relation.
_NO_SLOT, _LEFT_OUT = -1, -2


def _measured_only(gates: np.ndarray, relations: tuple, constants: np.ndarray) -> tuple:
    """
    What a plan needs for the M and M_X records alone: the relations and constants, the slots of the records and the number of
    columns. A RESET record stays, without a column, if a record that stays reads it. The fills are those of all records.
    """
    codes = gates.reshape(-1, 3)[:, 0]
    resets = codes[(codes >= 14) & (codes <= 16)] == 16
    ends, rows, coefs = relations
    lengths, leads = np.diff(ends), rows[ends[1:] - 1]
    stays = np.ones(len(leads), dtype=bool)
    fixed = np.zeros(len(resets), dtype=bool)
    fixed[leads] = True
    inner = np.ones(len(rows), dtype=bool)
    inner[ends[1:] - 1] = False
    # Each pass leaves out the resets that only those of the pass before have read. More passes would change no value.
    for _ in range(8):
        read = np.zeros(len(resets), dtype=bool)
        read[rows[inner & np.repeat(stays, lengths)]] = True
        left = stays & ~(resets[leads] & ~read[leads])
        if (left == stays).all():
            break
        stays = left
    slots = np.full(len(resets), _NO_SLOT, dtype=np.int64)
    slots[fixed] = _LEFT_OUT
    columns = len(resets) - int(np.count_nonzero(resets))
    slots[~resets] = np.arange(columns)
    others = resets & read
    others[leads[stays & resets[leads]]] = True
    slots[others] = np.arange(columns, columns + int(np.count_nonzero(others)))
    terms = np.repeat(stays, lengths)
    ends = np.concatenate(([0], np.cumsum(lengths[stays]))).astype(np.int64)
    return (ends, rows[terms], coefs[terms]), constants[stays], slots, columns


def plan_of(circuits: list, n: int, q: int, initial=None, use_native: bool = True, reset_columns: bool = True) -> RecordPlan | None:
    """
    The plan of circuits run one after the other on n qudits, or None for circuits that are left to the sampler with a
    reference shot: at composite q, with something that `sdim._frame_forward` leaves out, or with very long relations.

    Args:
        circuits (list): The circuits.
        n (int): The number of qudits.
        q (int): The dimension.
        initial: The initial tableau, a computational basis state, or None for all qudits in |0>.
        use_native (bool): False leaves out the extension.
        reset_columns (bool): Whether the rows have a column for each RESET. The other columns are the same.
    """
    if not 2 <= q < 1 << 31 or not isprime(q):
        return None
    native = _backend._native() if use_native else None
    kinds = arrays = made = None
    if native is not None and len(circuits) == 1:
        made, kinds = _read_store(native, circuits[0], n, q)
    if made is None:
        kinds = frame._Kinds(q)
        try:
            arrays = frame._read_operations(circuits, n, q, kinds, use_native)
        except frame._Unusual:
            return None
        if native is not None:
            made = native.FrameForward(n, q)
            made.load(*arrays)
    if made is not None:
        gates, factors = made.gate_rows(), np.array(made.factors(), dtype=np.int64)
    else:
        gates, factors = arrays[:2]
    most = _MOST_TERMS[0] + _MOST_TERMS[1] * (len(gates) // 3)
    constants = None
    if native is not None:
        relations = native.record_relations(n, q, gates, factors, most, _MOST_SOLVING[q > 2])
        if relations is not None:
            *relations, constants = relations
    else:
        from ._measurement_records_kernel import record_relations

        relations = record_relations(n, q, gates, factors, most, _MOST_SOLVING[q > 2])
    if relations is None:
        return None
    if constants is None or initial is not None:
        constants = _shot_constants(circuits, initial, q, relations)
    slots, columns = None, 0
    if not reset_columns:
        relations, constants, slots, columns = _measured_only(gates, relations, constants)
    if made is not None:
        made.take_relations(*relations)
        noise = frame.ForwardPlan(n, q, made, None, kinds, None if kinds is None else made.counts(len(kinds.kinds)))
    else:
        counts = np.bincount(arrays[2][4::5], minlength=len(kinds.kinds)).tolist()
        noise = frame.ForwardPlan(n, q, None, (*arrays[:3], *relations, len(constants)), kinds, counts)
    tables = [] if made is not None and kinds is None else getattr(kinds, "tables", None)
    return RecordPlan(n, q, noise, relations, constants, tables, slots, columns)


def _read_store(native, circuit, n: int, q: int) -> tuple:
    """
    A FrameForward that has read the store of a circuit, and its kinds, or None for those that `prepare` makes. (None, None)
    for a circuit that is a list, or that it leaves to `_read_operations`.
    """
    store = operations_of(circuit)
    if type(store) is not _OperationStore or store.closed:
        return None, None
    try:
        with store:
            store._packed()
            made, kinds = native.FrameForward(n, q), _Kinds(q)
            found = made.read_plain(store, frame._plain_rate, kinds.fixed_factor)
            if found == 1:
                return made, None
            if found == 2:
                made = native.FrameForward(n, q)
                if made.read(store, kinds.store_row, kinds.store_factor):
                    return made, kinds
    except frame._Unusual:
        pass
    return None, None


def _shot_constants(circuits: list, initial, q: int, relations: tuple) -> np.ndarray:
    """The constants of the relations, from one shot on the tableau. The search in C++ gives them for a start in |0>."""
    ends, rows, coefs = relations
    values, deterministic = _shot(circuits, initial)
    fixed = np.zeros(len(values), dtype=bool)
    fixed[rows[ends[1:] - 1]] = True
    if not np.array_equal(fixed, deterministic):
        raise RuntimeError("the relations between the records are not those of the tableau")
    if len(ends) == 1:
        return np.empty(0, dtype=np.int64)
    return np.add.reduceat(coefs * values[rows] % q, ends[:-1]) % q


def _shot(circuits: list, initial) -> tuple:
    """The outcomes of one shot without noise in the order of the circuits, and whether each was deterministic."""
    from .program import Program, SimulationOptions
    from .tableau._draws import private_draws

    helper = Program(circuits[0], None if initial is None else copy.deepcopy(initial))
    for circuit in circuits[1:]:
        helper.append_circuit(circuit)
    helper._tableau_noise_enabled = False
    with private_draws(random.Random(0)):
        records = helper._simulate_tableau(SimulationOptions(shots=1), records=True)
    if records is not None:
        return records.values % helper._tableau_size()[1], records.deterministic
    rounds = [iter(own) for own in helper._measurement_results]
    n = len(rounds)
    found = [next(rounds[op.qudit_index % n])[0] for circuit in circuits for op in circuit.operations
             if op.gate_id in (14, 15, 16)]
    return (np.array([one.measurement_value for one in found], dtype=np.int64),
            np.array([one.deterministic for one in found], dtype=bool))


class RecordShots:
    """The shots of a plan and a seed, in order, as a source of `sdim.program._ArraySampler`."""

    def __init__(self, plan: RecordPlan, key: tuple, shots: int):
        self.plan, self.key, self.shots, self.dimension = plan, key, shots, plan.q
        self.position = 0
        # Rows do not depend on where a call begins, but whole runs cost less.
        self.alignment = max(plan.noise.shots, 512)
        self.piece = 1 << 62
        self._lock = threading.Lock()

    def next(self, count: int) -> tuple:
        with self._lock:
            first = self.position
            self.position += count
        return first, count

    def fill(self, records: tuple, out, packed: bool, threads: int | None = None) -> None:
        """Writes the rows of the shots (first, count)."""
        first, count = records
        plan = self.plan
        stream = out.nbytes >= frame._STREAM_BYTES
        size = plan.piece
        if count > size:
            from ._lazy_jit import thread_count

            work = count * (plan.records / 32 + 20 * plan.noise.expected)
            threads = min(thread_count() if threads is None else threads, max(1, int(work / frame._THREAD_NS)))
            if threads > 1:
                from .dem import _run_tasks

                parts = min(4 * threads, -(-count // size))
                edges = [min(count, -(-count // size) * i // parts * size) for i in range(parts + 1)]
                _run_tasks(lambda i: plan.fill(self.key, first + edges[i], out[edges[i]:edges[i + 1]], packed, stream),
                           parts, threads)
                return
        plan.fill(self.key, first, out, packed, stream)


def _seed_key() -> tuple:
    from .dem import _stream_key

    seed = frame._draw_seed()
    native = _backend._native()
    key = native.seed_stream_key(seed) if native is not None else None
    return tuple(map(int, _stream_key(seed))) if key is None else key


class _Pending(frame.PendingFrame):
    """The shot without noise that a call leaves."""

    def __init__(self, plan: RecordPlan, seed: int, initial):
        super().__init__(plan.noise, seed, initial)


def _leave(program, plan: RecordPlan, initial) -> None:
    """Makes a shot without noise the program's last one, which waits until it is read."""
    state = program.__dict__
    state["_pending_reference"] = _Pending(plan, random.getrandbits(64), initial)
    state["_reference_records"] = state["_measurement_results"] = None
    state.pop("_lazy_tableau", None)
    state["_stabilizer_tableau"] = None


def _shown(circuits: list) -> np.ndarray:
    """The columns of a row of all records that the M and M_X records have."""
    from .program import _measured_rows

    return _measured_rows(circuits)


def same_records(program, shots: int, dtype, bit_packed: bool, reset_columns: bool = True):
    """
    What `few_records` gives if the call before was one like it and nothing has changed since, or None. It takes the lock of
    the program alone. Rows are only added to an open store, so the numbers read here are those of one moment.
    """
    state = program.__dict__
    with program._lock:
        kept, pending, circuits = state.get("_record_plan"), state.get("_pending_reference"), program.circuits
        if kept is None or (kept[1].slots is None) is not reset_columns or type(pending) is not _Pending or len(circuits) != 1:
            return None
        key, plan, circuit = kept[0], kept[1], circuits[0]
        store = key[0]
        if (pending.plan is not plan.noise or pending.initial is not None or not pending.results or not pending.tableau
                or type(state.get("initial_tableau")) is not PendingIdentity or type(store) is not _OperationStore
                or circuit.__dict__.get("operations") is not store or store.closed
                or store.folded or store.nodes and store.exposed()
                or len(store.rows) != key[1] or len(store.pending) != key[2] or circuit.dimension != plan.q
                or bit_packed and plan.q != 2 or plan.tables and not plan.same_noise()):
            return None
        native = _backend._native()
        if native is None or plan.rows is None or plan.piece < shots:
            return None
        dtype = _sample_dtype(dtype, plan.q)
        if plan._calls < 2:
            plan.expect(shots)
        start, gamma = native.seed_stream_key(frame._draw_seed())
        state["_pending_reference"] = _Pending(plan, random.getrandbits(64), None)
        out = np.empty((shots, plan.packed_width), np.uint8) if bit_packed else np.empty((shots, plan.columns), dtype)
        isa, det = _backend.native_isa(), None
        if plan.noisy:
            det, rest = plan.one_row if shots == 1 else plan.det_rows(shots)
            plan.noise.native.sample(start, gamma, 0, shots, det, rest, plan.q == 2, isa, plan.from_table, False)
        plan.rows.sample(start, gamma, 0, shots, det, out, bit_packed, isa, False)
        return out


def few_records(program, shots: int, dtype, bit_packed: bool, reset_columns: bool = True):
    """
    The array of `Program.sample_measurements` for a few shots, or None for a call that `record_sampler` or the sampler
    with a reference shot has to answer. It gives what `record_sampler` gives and leaves the program and both generators in
    the same state, with less work before the first shot.
    """
    state = program.__dict__
    if type(state.get("initial_tableau")) is not PendingIdentity:
        return None
    n, q = program._tableau_size()
    circuits = program.circuits
    if len(circuits) != 1 or circuits[0].dimension != q:
        return None
    dtype = _sample_dtype(dtype, q)
    if bit_packed:
        _check_bit_packed(q)
        dtype = np.dtype(np.uint8)
    if shots == 1:
        from ._form_shots import first_row

        row = first_row(program, circuits[0], n, q)
        if row is not None:
            return (row if reset_columns else row[:, _shown(circuits)]).astype(dtype, order="C")
    plan = _kept_plan(program, circuits, n, q, None, reset_columns)
    if plan is None:
        return None
    key = _seed_key()
    _leave(program, plan, None)
    plan.expect(shots)
    out = _backend.output_empty((shots, plan.packed_width if bit_packed else plan.columns), dtype)
    plan.fill(key, 0, out, bit_packed)
    return out


def record_sampler(program, shots: int, bit_packed: bool, reset_columns: bool = True):
    """
    The source, the compute function and the widths of an `_ArraySampler` for a call of a Program, or None for one that is
    left to the sampler with a reference shot. Nothing has been drawn then, and nothing about the program has changed.

    A call takes one draw of 64 bits from NumPy's global generator and one from `random`.
    """
    n, q = program._tableau_size()
    circuits = program.circuits
    if not program._starts_in_basis_state() or any(circuit.dimension != q for circuit in circuits):
        return None
    initial = program._shot_initial()
    initial = None if type(initial) is PendingIdentity else copy.deepcopy(initial)
    plan = _kept_plan(program, circuits, n, q, initial, reset_columns)
    if plan is None:
        return None
    plan.expect(shots)
    source = RecordShots(plan, _seed_key(), shots)
    _leave(program, plan, initial)

    def compute(records, outs):
        source.fill(records, outs[0], bit_packed)
    return source, compute, (plan.columns,)


def _kept_plan(program, circuits: list, n: int, q: int, initial, reset_columns: bool = True) -> RecordPlan | None:
    """`plan_of` for a call, or the plan of the call before it if nothing can have changed since."""
    from ._form_shots import dense_for, first_plan, form_plan

    store = operations_of(circuits[0]) if len(circuits) == 1 else None
    kept = program.__dict__.get("_record_plan")
    if kept is not None and (kept[1].slots is None) is not reset_columns:
        kept = None
    if initial is not None:
        # The same choice as first_plan's, so that a copy of a program, which has its start as a tableau, gives its rows.
        if dense_for(program, circuits, n, q):
            return None
        plan = plan_of(circuits, n, q, initial, reset_columns=reset_columns)
        return form_plan(circuits, n, q, initial=initial, reset_columns=reset_columns) if plan is None else plan
    if type(store) is _OperationStore and not store.closed:
        # Rows are only added to an open store. A dict of a noise table can be changed by its owner, so it has a copy.
        key = store, len(store.rows), len(store.pending), n, q
        # A round more of a loop leaves the number of rows as it was, but then the store is folded again.
        if (kept is not None and kept[0][0] is store and not store.folded and kept[0][1:] == key[1:]
                and kept[1].same_noise()):
            return kept[1]
        plan = first_plan(circuits, n, q, program, reset_columns)
        if plan is not None and plan.tables is not None and not store.closed:
            program.__dict__["_record_plan"] = (store, len(store.rows), len(store.pending), n, q), plan
            return plan
    elif kept is not None and kept[0] == ("copy", n, q) and kept[2].same_circuits(circuits):
        return kept[1]
    else:
        plan = first_plan(circuits, n, q, program, reset_columns)
    program.__dict__["_record_plan"] = None if plan is None else (("copy", n, q), plan, frame._snapshot(circuits))
    return plan

