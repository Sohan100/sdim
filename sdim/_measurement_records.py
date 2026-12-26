"""
Measurement records from one fill for each random outcome, by the rules of `docs/design/measurement-records.md`.

`plan_of` reads the circuits and finds the relations between the records with their constants
(native/src/record_relations.cpp). The detectors of the relations come from the plan of `sdim._frame_forward`, and
native/src/record_rows.cpp turns them and the fills into records. Without the extension `sdim._measurement_records_kernel`
does both, with constants from one shot on the tableau, and gives the same rows.
"""

from __future__ import annotations

import copy
import itertools
import random
import threading
from functools import partial

import numpy as np

from . import _backend, _composite_records, _streams
from . import _frame_forward as frame
from ._locks import alone_under_lock
from ._primes import isprime
from ._sampling import _check_bit_packed, _sample_dtype
from .circuit import _ROW_TYPE, _OperationStore, operations_of
from .tableau.tableau_composite import PendingWeyl, WeylTableau
from .tableau.tableau_prime import PendingIdentity
from ._arrays import same_array

# The relations of a circuit have at most this many terms, and this many more for each record. In a ladder of CNOTs over all
# qudits they have more. The search and the rows would then take longer than the sampler with a reference shot, which
# serves the circuit instead. The two searches find the same relations, so this choice does not depend on the extension.
_MOST_TERMS = 1 << 16, 8
# These two numbers hold up to the first dimension here. Above it a term takes longer, and more so with larger values, while the
# sampler with a reference shot takes the same time at any q. So there it is this many terms for each gate up to a dimension,
# and _MOST_FOR_A_RECORD for each record. Codes have at most 2.2 for each record. Near the limit the relations are still a
# little faster with AVX2, and more so without it. The rows for a seed depend on these numbers.
_MOST_FOR_A_GATE = (2, None), (31, 3), (257, 1)
_MOST_FOR_A_RECORD = 3
# In a ladder a measurement reaches many sums of records, which shows after a few hundred records. So `_tangled` runs
# the search on the last records only, n and this many more, and one more for every so many qudits. It counts the sums
# that the measurements reach whose fill reaches none, since a fill that reaches sums uses one up. The circuit is left to
# the sampler with a reference shot from this many on, and one more for each record. No circuit with fewer qudits is looked at.
_PROBED, _PROBED_PER = 192, 16
_MOST_REACHED, _FEWEST_QUDITS = 1024, 64
# The most entries that the search for relations of more than two sums writes, at q = 2 and at the others.
_MOST_SOLVING = 1 << 28, 1 << 22
# At q = 2 the search stops once its fills have cleared this many entries, and this many more for each gate, and the circuit
# takes its forms (sdim._form_shots), which give the same rows. A memory experiment clears less than one entry for each gate,
# and a random circuit with thousands of qudits clears thousands.
_MOST_CLEARING = 1 << 22, 64
# The relations of a circuit over the limit serve the first row of its frames up to this many terms and bytes. A larger circuit
# runs a shot on the tableau for each first row. This doesn't change the row.
_MOST_KEPT_TERMS, _MOST_KEPT_BYTES = 1 << 23, 1 << 26
# The rows of detectors between the two samplers have about this many bytes, and at least this many shots.
_PIECE_BYTES, _PIECE_SHOTS = 1 << 18, 1024
# Each thread holds such rows. At q > 2 those of many detectors have fewer shots, to stay near this many bytes, but no fewer
# than RecordRows takes at once.
_MOST_PIECE_BYTES, _FEWEST_SHOTS = 1 << 20, 256
# The first call of a plan makes the table of the noise from this many shots on.
_TABLE_SHOTS = 256
# or for small calls from this one on, since it takes about as long as it saves in three of them
_TABLE_CALLS = 4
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
        n, q (int): The number of qudits and the dimension.
        records (int): The M, M_X and RESET operations.
        relations (tuple): The records that the earlier ones fix, as columns (ends, records, factors) with the record
            itself last, and the constant of each. At composite q also those that they fix in part (`sdim._composite_records`).
        radix (ndarray): For each record the number of values that the earlier ones leave to it, 1 or q at prime q.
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
        self.n, self.q, self.records, self.noise = n, q, noise.records, noise
        self.relations = ends, rows, coefs, constants
        self.radix = np.full(self.records, q, dtype=np.int64)
        self.radix[rows[ends[1:] - 1]] = coefs[ends[1:] - 1]
        self.slots, self.columns = slots, self.records if slots is None else columns
        if slots is not None:
            self.radix[slots == _LEFT_OUT] = 1      # it had no fill
        self.noisy = noise.n_blocks > 0 and len(constants) > 0
        self.rows = None
        if noise.native is not None:
            self.rows = _backend._native().RecordRows(q, self.records, noise.fill_width, ends, rows, coefs, constants,
                                                     slots, self.columns)
        self._make_room(len(constants))

    def _make_room(self, detectors: int) -> None:
        """What the calls share, once the noise and the relations are there."""
        q, noise = self.q, self.noise
        # The rows of the detectors: packed at q = 2, else values that have room for a sum of two.
        self.dtype = _DETECTORS[0 if q <= 128 else 1 if q <= 1 << 15 else 2]
        self.width = (detectors + 7) // 8 if q == 2 else detectors
        self.packed_width = (self.columns + 7) // 8
        # For `same_records`, which has the lock of the only program with this plan.
        self.one_row = self.det_rows(1)
        self.from_table = False
        self._calls = 0
        row = max(1, self.width * self.dtype.itemsize)
        # `same_records` takes calls of up to `few` shots.
        self.few = self.piece = _PIECE_SHOTS * max(1, _PIECE_BYTES // row // _PIECE_SHOTS)
        while q > 2 and self.piece * row > _MOST_PIECE_BYTES and self.piece > max(_FEWEST_SHOTS, noise.shots):
            self.piece //= 2

    def same_noise(self) -> bool:
        """Whether the tables of the noise are as they were."""
        for held, kept in self.tables:
            if held != kept:
                return False
        return True

    @property
    def random(self) -> np.ndarray:
        """The numbers of the records that the earlier ones do not fix."""
        return np.flatnonzero(self.radix > 1)

    def expect(self, shots: int) -> None:
        """
        Says that a call of this many shots comes. A table of what each noise gate reaches is worth it for many shots, or
        after a few calls. The rows are the same with and without it.
        """
        self._calls += 1
        if not self.from_table and self.noisy and (self._calls == _TABLE_CALLS or shots >= _TABLE_SHOTS):
            self.from_table = self.noise.make_table()

    def det_rows(self, count: int) -> tuple:
        """Room for the detectors of some shots, and for no observables."""
        det = np.empty((count, self.width), dtype=self.dtype)
        return det, det[:, :0]

    def fill(self, key: tuple, first: int, out, packed: bool, stream: bool = False, isa: str | None = None) -> None:
        """Writes the records of the shots from `first` on, a multiple of 64, to the rows of out."""
        isa = isa or _backend.native_isa()
        count = len(out)
        room, none = self.det_rows(min(count, self.piece)) if self.noisy else (None, None)
        for lo in range(0, count, self.piece):
            rows = out[lo:lo + self.piece] if count > self.piece else out
            det = None
            if self.noisy:
                det, rest = room[:len(rows)], none[:len(rows)]
                if self.rows is not None:
                    self.noise.native.sample(*key, first + lo, len(rows), det, rest, self.q == 2, isa,
                                             self.from_table, 0)
                else:
                    from ._frame_forward_kernel import write_rows

                    write_rows(self.noise, key, first + lo, len(rows), det, rest, self.q == 2, self.from_table)
            if self.rows is not None:
                self.rows.sample(*key, first + lo, len(rows), det, rows, packed, isa, stream)
            else:
                from ._measurement_records_kernel import record_rows

                record_rows(self, key, first + lo, det, rows, packed)


class CoreRecordPlan(RecordPlan):
    """
    The RecordPlan of the _PlannedRecords of a circuit object, which has a column for each record. `kinds` are those of noise that
    `sdim._frame_forward` makes tables for. The arrays of the relations are made when something asks for them.
    """

    slots = None

    def __init__(self, n: int, q: int, made, kinds=None, tables=()):
        self.n, self.q, self.made, self.tables = n, q, made, tables
        self.records = self.columns = made.records
        if made.expected is None:
            self.noise = frame.ForwardPlan(n, q, made.frame, None, kinds, made.frame.counts(len(kinds.kinds)))
        else:
            self.noise = frame.ForwardPlan.of_prepared(n, q, made.frame, made.expected)
        self.noisy = made.detectors > 0 and self.noise.n_blocks > 0
        self.rows = made.rows
        self._make_room(made.detectors)

    def __getattr__(self, name: str):
        # Only for the attributes that __init__ leaves out.
        if name == "relations":
            value = self.made.relations()
        elif name == "radix":
            ends, rows, _, _ = self.relations
            value = np.full(self.records, self.q, dtype=np.int64)
            value[rows[ends[1:] - 1]] = 1
        else:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return self.__dict__.setdefault(name, value)


# The slot of a record that is gone with its relation. A random record without a slot has -1, and still has its fill.
_LEFT_OUT = -2


def _measured_only(gates: np.ndarray, relations: tuple, constants: np.ndarray, native) -> tuple:
    """
    What a plan needs for the M and M_X records alone: the relations and constants, the slots of the records and the number of
    columns. A RESET record stays, without a column, if a record that stays reads it. The fills are those of all records.
    """
    if native is None:
        from ._measurement_records_kernel import measured_relations
    else:
        measured_relations = native.measured_relations
    ends, rows, coefs = relations
    terms, stays, slots, columns = measured_relations(gates, ends, rows, coefs)
    lengths = np.diff(ends)[stays]
    return (np.concatenate(([0], np.cumsum(lengths))), rows[terms], coefs[terms]), constants[stays], slots, columns


# What _plan_of gives for relations over the limit.
STOPPED = object()


def plan_of(circuits: list, n: int, q: int, initial=None, use_native: bool = True, reset_columns: bool = True,
            tell: bool = False, probe: bool = False, kept: list | None = None) -> RecordPlan | None:
    """
    `_plan_of` with the detectors read too, which finds what is wrong with them, and else without them. The records do not
    depend on the detectors, so these can be any expressions. Without reset_columns the rows have no column for a RESET, and
    the other columns are the same. With tell=True, STOPPED in the place of None if the relations are over the limit.
    With probe=True that is also so if `is_tangled` is True, without the search.
    `kept` is a list that gets the relations over the limit, for `first_row`, if the search in C++ finds them.
    """
    plan = _plan_of(circuits, n, q, initial, use_native, True, reset_columns, probe, kept)
    if plan is STOPPED:         # the detectors have no part in that
        return STOPPED if tell else None
    if plan is None and 2 <= q < 1 << 31 and isprime(q):
        plan = _plan_of(circuits, n, q, initial, use_native, False, reset_columns, probe)
        if plan is not None:
            from .program import Program, _check_record_references

            # What the default sampler does before it draws, for its errors.
            _check_record_references(circuits)
            Program._build_ir(circuits, 1, sample_noise=False, num_qudits=n)
    return plan


def _plan_of(circuits: list, n: int, q: int, initial, use_native: bool, sums: bool, reset_columns: bool,
             probe: bool = False, kept: list | None = None) -> RecordPlan | None:
    """
    The plan of circuits run one after the other on n qudits, or None for circuits that are left to the sampler with a
    reference shot: with something that `sdim._frame_forward` leaves out. STOPPED for circuits with very long relations.

    Args:
        circuits (list): The circuits.
        n (int): The number of qudits.
        q (int): The dimension.
        initial: The initial tableau, a computational basis state, or None for all qudits in |0>.
        use_native (bool): False leaves out the extension.
        reset_columns (bool): Whether the rows have a column for each RESET. The other columns are the same.
        sums (bool): Whether to read the detectors and observables, whose values the plan does not have.
        probe (bool): Whether to look at the last records first at prime q, as `is_tangled` does.
        kept (list | None): As in `plan_of`.
    """
    if not 2 <= q < 1 << 31:
        return None
    prime = isprime(q)
    native = _backend._native() if use_native else None
    read = _read(native, circuits, n, q, use_native, sums)
    if read is None:
        return None
    gates, factors, made, kinds, arrays = read
    if probe and prime and _tangled(native, n, q, gates, factors):
        return STOPPED
    codes = gates[::3]
    count = int(np.count_nonzero((codes >= 14) & (codes <= 16)))
    most = most_terms(q, len(codes), count, *_MOST_TERMS)
    if prime:
        relations = _relations(native, n, q, gates, factors, most, kept)
    else:
        relations = _composite_records.relations_of(q, gates, factors, most, partial(_part_relations, native, n))
    if relations is None:
        return STOPPED
    if prime:
        *relations, constants = relations
    else:
        constants = _composite_records.constants_of(circuits, initial, n, q, relations, count)
    if prime and (constants is None or initial is not None):
        constants = _shot_constants(circuits, initial, q, relations, count)
    slots, columns = None, 0
    if not reset_columns:
        relations, constants, slots, columns = _measured_only(gates, relations, constants, native)
    if made is not None:
        made.take_relations(*relations, constant=True)
        noise = frame.ForwardPlan(n, q, made, None, kinds, None if kinds is None else made.counts(len(kinds.kinds)))
    else:
        counts = np.bincount(arrays[2][4::5], minlength=len(kinds.kinds)).tolist()
        noise = frame.ForwardPlan(n, q, None, (*arrays[:3], *relations, len(constants)), kinds, counts)
    tables = [] if made is not None and kinds is None else getattr(kinds, "tables", None)
    return RecordPlan(n, q, noise, relations, constants, tables, slots, columns)


def _read(native, circuits: list, n: int, q: int, use_native: bool, sums: bool) -> tuple | None:
    """
    The gates of the circuits and their factors, with the FrameForward that has read them or None, its kinds, and the arrays
    of `_read_operations` or None. None for circuits with something that `sdim._frame_forward` leaves out.
    """
    kinds = arrays = made = None
    if native is not None and len(circuits) == 1:
        made, kinds = _read_store(native, circuits[0], n, q, sums)
    if made is None:
        kinds = frame._Kinds(q)
        try:
            arrays = frame._read_operations(circuits, n, q, kinds, use_native, sums)
        except frame._Unusual:
            return None
        if native is not None:
            made = native.FrameForward(n, q)
            made.load(*arrays)
    if made is not None:
        return made.gate_rows(), np.array(made.factors(), dtype=np.int64), made, kinds, arrays
    return *arrays[:2], None, kinds, arrays


def _tangled(native, n: int, q: int, gates, factors) -> bool:
    """Whether the last records of the gates say that the relations are too long for a plan."""
    if n < _FEWEST_QUDITS:
        return False
    if native is not None:
        probe = native.tangled_records
    else:
        from ._measurement_records_kernel import tangled_records as probe
    return probe(n, q, gates, factors, _MOST_REACHED, 1, n + _PROBED + n // _PROBED_PER)


def is_tangled(circuits: list, n: int, q: int, use_native: bool = True) -> bool:
    """
    Whether circuits are left to the sampler with a reference shot because of the length of their relations, by a look at
    their last records. It depends on the gates only.
    """
    if n < _FEWEST_QUDITS or not 2 <= q < 1 << 31 or not isprime(q):
        return False
    native = _backend._native() if use_native else None
    read = _read(native, circuits, n, q, use_native, False)
    return read is not None and _tangled(native, n, q, *read[:2])


def most_terms(q: int, gates: int, count: int, usual: int, each: int) -> int:
    """
    The most terms of the relations of a circuit at dimension q by its numbers of gates and records (see `_MOST_FOR_A_GATE`),
    or where that has no number, `usual` and `each` for each of its `count` records.
    """
    for last, terms in _MOST_FOR_A_GATE:
        if q <= last:
            return usual + each * count if terms is None else terms * gates + _MOST_FOR_A_RECORD * count
    return _MOST_FOR_A_RECORD * count


def _relations(native, n: int, q: int, gates, factors, most: int, kept: list | None = None) -> tuple | None:
    """
    The relations between the records of the gates as (ends, records, factors, constants), or None if they have more than
    `most` terms. Without the extension the constants of the search are None. `kept` is as in `plan_of`.
    """
    if native is not None:
        search = native.record_relations
    else:
        from ._measurement_records_kernel import record_relations as search

    arguments = n, q, gates, factors, most, _MOST_SOLVING[q > 2]
    if kept is not None and native is not None:
        search = partial(search, keep_terms=_MOST_KEPT_TERMS)
    found = search(*arguments, _MOST_CLEARING[0] + _MOST_CLEARING[1] * (len(gates) // 3)) if q == 2 else search(*arguments)
    if found == ():
        from ._form_shots import relations_of_gates

        found = relations_of_gates(n, q, gates, factors, most) or search(*arguments)
    if found is not None and len(found) == 5:       # over the limit
        count = int(np.count_nonzero((gates[::3] >= 14) & (gates[::3] <= 16)))
        row = native._FirstRow(q, count, *found[:3])
        if row.bytes <= _MOST_KEPT_BYTES:
            kept.append(row)
        return None
    if found is None or native is not None:
        return found
    return found if len(found) == 4 else (*found, None)


def _part_relations(native, n: int, p: int, e: int, gates, factors, most: int) -> tuple | None:
    """What `_relations` gives mod the prime power p**e, for sdim._composite_records.relations_of."""
    if e == 1:
        return _relations(native, n, p, gates, factors, most)
    if native is not None:
        search = native.power_relations
    else:
        from ._measurement_records_kernel import power_relations as search
    return search(n, p, e, gates, factors, most, _MOST_SOLVING[1])


def _read_store(native, circuit, n: int, q: int, sums: bool = True) -> tuple:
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
            if not sums:
                made.leave_sums()
            found = made.read_plain(store, frame._plain_rate, kinds.fixed_factor)
            if found == 1:
                return made, None
            if found == 2:
                made = native.FrameForward(n, q)
                if not sums:
                    made.leave_sums()
                if made.read(store, kinds.store_row, kinds.store_factor):
                    return made, kinds
    except frame._Unusual:
        pass
    return None, None


def _shot_constants(circuits: list, initial, q: int, relations: tuple, count: int | None = None) -> np.ndarray:
    """The constants of the relations, from shots without noise. The search in C++ gives them for a start in |0>."""
    ends, rows, coefs = relations

    def of(values):
        return np.add.reduceat(coefs * values[rows] % q, ends[:-1]) % q if len(ends) > 1 else np.empty(0, dtype=np.int64)

    if q % 2 and initial is None:
        # Any shot has the constants, and one on a point of phase space costs a few additions for each gate. It has no flags,
        # so two shots have to agree.
        one, two = (of(values) for values in _point_shots(circuits, count))
        if not same_array(one, two):
            raise RuntimeError("the relations between the records are not those of the circuit")
        return one
    values, deterministic = _shot(circuits, initial, count)
    fixed = np.zeros(len(values), dtype=bool)
    fixed[rows[ends[1:] - 1]] = True
    if not same_array(fixed, deterministic):
        raise RuntimeError("the relations between the records are not those of the tableau")
    return of(values)


def _joined(circuits: list, initial):
    """A program of these circuits, without noise on its tableau."""
    from .program import Program

    program = Program(circuits[0], None if initial is None else copy.deepcopy(initial))
    for circuit in circuits[1:]:
        program.append_circuit(circuit)
    program._tableau_noise_enabled = False
    return program


def _point_shots(circuits: list, count: int | None) -> np.ndarray:
    """The outcomes of two shots without noise from the start in |0>, at odd q. `count` is that of `_shot`."""
    from ._phase_shots import PointCache

    return PointCache(_joined(circuits, None)).point_plan(False).run(0, 2)[0][:, :count]


def _shot(circuits: list, initial, count: int | None = None, outcomes=None) -> tuple:
    """
    The outcomes of one shot without noise in the order of the circuits, and whether each was deterministic. With `count`
    those of the first records only, since a signal handler can add gates between the look at the gates and the shot.
    `outcomes` is what private_draws takes the random outcomes from.
    """
    from .program import SimulationOptions
    from .tableau._draws import with_private_draws

    helper = _joined(circuits, initial)
    records = with_private_draws(outcomes or random.Random(0), lambda: helper._simulate_tableau(SimulationOptions(shots=1), records=True))
    if records is not None:
        return records.values[:count] % helper._tableau_size()[1], records.deterministic[:count]
    rounds = [iter(own) for own in helper._measurement_results]
    n = len(rounds)
    order = (op.qudit_index % n for circuit in circuits for op in circuit.operations if op.gate_id in (14, 15, 16))
    found = [next(rounds[qudit])[0] for qudit in itertools.islice(order, count)]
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
        self._lock = threading.RLock()

    def next(self, count: int) -> tuple:
        return alone_under_lock(self._lock, self._take, count)

    def _take(self, count: int) -> tuple:
        first = self.position
        self.position = first + count
        return first, count

    def fill(self, records: tuple, out, packed: bool, threads: int | None = None) -> None:
        """Writes the rows of the shots (first, count)."""
        first, count = records
        plan = self.plan
        stream = _backend.streams(out.strides[0], out.nbytes)
        size = plan.piece
        if count > size:
            from ._lazy_jit import thread_count

            work = count * (plan.records / 32 + 20 * plan.noise.expected)
            threads = min(thread_count() if threads is None else threads, max(1, int(work / frame._THREAD_NS)))
            if threads > 1:
                from ._tasks import _run_tasks

                parts = min(4 * threads, -(-count // size))
                edges = [min(count, -(-count // size) * i // parts * size) for i in range(parts + 1)]
                _run_tasks(lambda i: plan.fill(self.key, first + edges[i], out[edges[i]:edges[i + 1]], packed, stream),
                           parts, threads)
                return
        plan.fill(self.key, first, out, packed, stream)


def _seed_key() -> tuple:
    seed = frame._draw_seed()
    native = _backend._native()
    key = native.seed_stream_key(seed) if native is not None else None
    if key is None:
        from ._tasks import _stream_key     # which takes a third of a short first call to import

        key = tuple(map(int, _stream_key(seed)))
    return key


class _Pending(frame.PendingFrame):
    """The shot without noise that a call leaves."""

    def __init__(self, plan: RecordPlan, seed: int, initial):
        super().__init__(plan.noise, seed, initial)


def _takes(q: int) -> bool:
    """Whether a Program takes its records from here. At composite q all samplers change together, with one switch."""
    return _streams.COMPOSITE or isprime(q)


def _leave(program, plan: RecordPlan, initial) -> None:
    """Makes a shot without noise the program's last one, which waits until it is read."""
    state = program.__dict__
    if isprime(plan.noise.q):
        state["_pending_reference"] = _Pending(plan, program._reference_seed(), initial)
    else:
        state["_pending_reference"] = frame._pending(plan.noise, state["initial_tableau"], program._reference_seed())
    state["_reference_records"] = state["_measurement_results"] = None
    state.pop("_lazy_tableau", None)
    state["_stabilizer_tableau"] = None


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
        of_core = store == "core"
        if of_core:
            store = circuit.__dict__.get("operations")
        if (pending.plan is not plan.noise or pending.initial is not None or not pending.results or not pending.tableau
                or type(state.get("initial_tableau")) is not PendingIdentity or type(store) is not _OperationStore
                or circuit.__dict__.get("operations") is not store or store.closed
                or (not _is_core(store, circuit.num_qudits, plan.q, key) if of_core else
                    store.folded or store.nodes and store.exposed()
                    or key[1:] != frame._store_key(store, plan.n, plan.q, None)[1:]) or circuit.dimension != plan.q
                or bit_packed and plan.q != 2 or plan.tables and not plan.same_noise()):
            return None
        native = _backend._native()
        if native is None or plan.rows is None or plan.few < shots:
            return None
        dtype = _sample_dtype(dtype, plan.q)
        if plan._calls < _TABLE_CALLS:
            plan.expect(shots)
        start, gamma = native.seed_stream_key(frame._draw_seed())
        state["_pending_reference"] = _Pending(plan, program._reference_seed(), None)
        out = np.empty((shots, plan.packed_width), np.uint8) if bit_packed else np.empty((shots, plan.columns), dtype)
        isa, det = _backend.native_isa(), None
        if shots > plan.piece:
            plan.fill((start, gamma), 0, out, bit_packed, isa=isa)
            return out
        if plan.noisy:
            det, rest = plan.one_row if shots == 1 else plan.det_rows(shots)
            plan.noise.native.sample(start, gamma, 0, shots, det, rest, plan.q == 2, isa, plan.from_table, 0)
        plan.rows.sample(start, gamma, 0, shots, det, out, bit_packed, isa, False)
        return out


def few_records(program, shots: int, dtype, bit_packed: bool, reset_columns: bool = True):
    """
    The array of `Program.sample_measurements` for a few shots, or None for a call that `record_sampler` or the sampler
    with a reference shot has to answer. It gives what `record_sampler` gives and leaves the program and both generators in
    the same state, with less work before the first shot.
    """
    state = program.__dict__
    if type(state.get("initial_tableau")) not in (PendingIdentity, PendingWeyl):
        return None
    n, q = program._tableau_size()
    if not _takes(q):
        return None
    circuits = program.circuits
    if len(circuits) != 1 or circuits[0].dimension != q:
        return None
    dtype = _sample_dtype(dtype, q)
    if bit_packed:
        _check_bit_packed(q)
        dtype = np.dtype(np.uint8)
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
    if not _takes(q) or not program._starts_in_basis_state() or any(circuit.dimension != q for circuit in circuits):
        return None
    initial = program.__dict__.get("initial_tableau")
    if type(initial) is not PendingWeyl:
        initial = program._shot_initial()
        if type(initial) is WeylTableau and frame._is_default(initial):
            initial = None
    initial = None if type(initial) in (PendingIdentity, PendingWeyl) else copy.deepcopy(initial)
    plan = _kept_plan(program, circuits, n, q, initial, reset_columns)
    if plan is None:
        return None
    plan.expect(shots)
    source = RecordShots(plan, _seed_key(), shots)
    _leave(program, plan, initial)
    source.pending = program._pending_reference

    def compute(records, outs):
        source.fill(records, outs[0], bit_packed)
    return source, compute, (plan.columns,)


# The gate ids of the noise channels (sdim._symbol_run).
_N1, _N2 = 17, 18
_MUL = 22


def has_noise(circuit) -> bool:
    """
    Whether an open store without loops has a noise gate. Reading its gates in the usual way makes a dict for each noise
    gate, which the store then lists as given out, so a kept plan would not be trusted. False for anything else, whose
    gates are read.
    """
    store = operations_of(circuit)
    if type(store) is not _OperationStore or store.closed or store.odd:
        return False
    with store:
        store._packed()
        if store.folded or store.closed:
            return False
        gates = np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE)["gate"]
        return bool(((gates == _N1) | (gates == _N2)).any())


def _has_no_mul(store) -> bool:
    """Whether the packed rows of an open store show that it has no MUL. False for a store that they do not show all of."""
    if store.odd:
        return False
    with store:
        store._packed()
        if store.folded or store.closed:
            return False
        return not bool((np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE)["gate"] == _MUL).any())


def _first_plan(circuits: list, n: int, q: int, reset_columns: bool, kept: list | None) -> RecordPlan | None:
    """`first_plan` of sdim._form_shots with tell=True, which is only loaded for circuits that forms can serve."""
    if any(map(has_noise, circuits)):
        return plan_of(circuits, n, q, reset_columns=reset_columns, tell=True, probe=True, kept=kept)
    from ._form_shots import first_plan

    return first_plan(circuits, n, q, reset_columns, tell=True, kept=kept)


def is_refused(program, circuits: list, n: int, q: int) -> bool:
    """Whether the program keeps that these circuits, as they are now, have no plan. The search of a long one takes a while."""
    store, key, copy_of = program.__dict__.get("_record_refused") or (None, None, None)
    if copy_of is not None:
        return key == (n, q) and copy_of.same_circuits(circuits)
    if store is None or len(circuits) != 1 or operations_of(circuits[0]) is not store or store.closed or store.folded:
        return False
    return key in (now := frame._store_key(store, n, q, None)[1:], _gates_only(now))


def _gates_only(key: tuple) -> tuple:
    """The key of an open store without the number of its params. It grows when a sampler asks for the params of the noise."""
    return *key[:3], *key[4:]


def _start(circuits: list, n: int, q: int) -> tuple:
    """
    What `_refuse` keeps of the circuits from before a search, (store, key, None) or (None, None, a copy). A signal handler can
    change them during the search.
    """
    store = operations_of(circuits[0]) if len(circuits) == 1 else None
    if type(store) is _OperationStore and not store.closed:
        store._packed()
        if not store.closed and not store.odd and dict not in map(type, store.params):
            return store, frame._store_key(store, n, q, None)[1:], None
    return None, None, frame._snapshot(circuits)


def _refuse(program, circuits: list, n: int, q: int, stopped: bool, start: tuple, kept: list | None = None) -> None:
    """
    Keeps that these circuits have no plan, with a copy of them if something in them can change in place. A search that has
    stopped has only seen the gates. `start` is from `_start`. Nothing is kept for a store that has changed since.
    """
    store, key, copy_of = start
    program.__dict__["_first_row"] = kept[0] if kept else None
    if copy_of is None:
        now = operations_of(circuits[0]) if len(circuits) == 1 else None
        if now is not store or store.closed or _gates_only(frame._store_key(store, n, q, None)[1:]) != _gates_only(key):
            return
        if stopped:
            from ._form_shots import _scalar_can_change

            fixed = _has_no_mul(store) or not _scalar_can_change(circuits[0])
        else:
            fixed = not frame._params_can_change(store)
        if fixed:
            program.__dict__["_record_refused"] = store, _gates_only(key) if stopped else key, None
            return
    program.__dict__["_record_refused"] = None, (n, q), copy_of or frame._snapshot(circuits)


# A byte for each gate id, 1 for noise.
_NOISE_BYTES = bytes(gate in (_N1, _N2) for gate in range(256))


def _tables_of(store, objects: list) -> list | None:
    """The tables in the params of a store's object, each with a copy, or None if anything else in the store could change in place."""
    tables = []
    for params in objects:
        for value in params.values():
            if type(value) is dict:
                tables.append((value, dict(value)))
            elif not isinstance(value, (str, float, int, type(None))):
                return None
    known = {id(held) for held, _ in tables}
    # Params that somebody has asked for are a dict in the store.
    return tables if all([id(value) in known for value in store.params if type(value) is dict]) else None


def _core_plan(circuit, n: int, q: int):
    """
    (key, plan) for an open circuit, with the plan of `_first_plan` made from its object (sdim._circuit_core), and the key that
    `_is_core` takes. A text that nobody has read into arrays stays unread, and loops stay folded in the store. STOPPED in the
    place of the plan if the relations are over the limit. None for a circuit that the way through the arrays has to take. That is
    also so for one without noise that forms may serve.
    """
    native = _backend._native()
    store = operations_of(circuit)
    if native is None or type(store) is not _OperationStore or store.closed or not 2 <= q < 1 << 31 or not isprime(q):
        return None
    size = None         # of an unread text
    unread = store.unread       # which another thread may take away
    if unread is None:
        if store.odd or store.exposed():
            return None
        size = len(store.params)
        if q == 2 and not store.pending and _has_forms(native.store_has_gate(store, _NOISE_BYTES), native.store_counts(store), n):
            return None         # without making an object
        from ._circuit_object import held_core

        held = held_core(circuit)
    else:
        held = unread[1]
    if held is None or held[0].num_qudits != n or held[0].dimension != q:
        return None
    core, objects = held[:2]
    noisy = core.has_gate(_NOISE_BYTES)
    if q == 2 and _has_forms(noisy, core.totals(), n):
        return None
    tables = [] if size is None else _tables_of(store, objects)
    if tables is None:
        return None
    # The numbers of most_terms().
    for_gate, for_record = next((terms for last, terms in _MOST_FOR_A_GATE if q <= last), 0), _MOST_FOR_A_RECORD
    usual = 0
    if for_gate is None:
        usual, for_gate, for_record = _MOST_TERMS[0], 0, _MOST_TERMS[1]
    ways = frame._plain_rate, frame._slow_count, *frame._digits(q), frame.rules.MAX_BLOCK_WORK
    kinds = frame._Kinds(q)

    def kind_of(gate, channel, p, slot):
        return kinds.noise(objects[slot] if channel == "t" else {"prob": p, "noise_channel": channel}, gate == _N2)

    try:
        made = native.planned_records(core, ways, (usual, for_gate, for_record, _MOST_SOLVING[q > 2], *_MOST_CLEARING,
                                                   _MOST_REACHED, _FEWEST_QUDITS, _PROBED, _PROBED_PER), kind_of)
    except frame._Unusual:
        return None
    if made is None:
        return None
    if made.state == "costly":
        from ._form_shots import relations_of_gates

        gates, factors = made.frame.gate_rows(), np.array(made.frame.factors(), dtype=np.int64)
        found = relations_of_gates(n, q, gates, factors, made.most_terms)
        made.go_on(tuple(np.ascontiguousarray(part, dtype=np.int64) for part in found) if found else None)
    key = "core", core, n, q, size
    if made.state != "ready":
        return (key, STOPPED) if noisy or q > 2 else None      # at q = 2 forms may still serve it
    return key, CoreRecordPlan(n, q, made, kinds, tables)


def _has_forms(noisy: bool, counts: tuple | None, n: int) -> bool:
    """Whether `_form_shots.first_plan` may start with the forms of a circuit at q = 2. `counts` has its number of operations first."""
    if noisy is not False or counts is None:
        return False
    from ._form_shots import _FEW_QUDITS, _SMALL

    return counts[0] >= _SMALL[0] or n > _FEW_QUDITS


def _is_core(store, n: int, q: int, key: tuple) -> bool:
    """Whether an open store still has the operations of the object in a key of `_core_plan`, for n qudits of dimension q."""
    _, core, width, dimension, params = key
    if width != n or dimension != q:
        return False
    unread = store.unread       # which another thread may take away
    if unread is not None:
        return unread[1][0] is core
    kept = store.kept_core      # that of these rows and this version
    return (kept is not None and kept[2] is not None and kept[2][0] is core and not store.pending
            and kept[:2] == (store.version, len(store.rows)) and not store.exposed()
            # The store adds a dict of params that somebody asks for.
            and (dict not in map(type, store.params) if params is None else params == len(store.params)))


def _is_kept(store, n: int, q: int, kept: tuple | None) -> bool:
    """Whether `_kept_plan` has kept a plan for an open store as it is now."""
    # A round more of a loop leaves the number of rows as it was, but then the store is folded again.
    return (kept is not None and kept[0][0] is store and not store.folded
            and kept[0][1:] == frame._store_key(store, n, q, None)[1:] and kept[1].same_noise())


def _kept_plan(program, circuits: list, n: int, q: int, initial, reset_columns: bool = True) -> RecordPlan | None:
    """`plan_of` for a call, or the plan of the call before it if nothing can have changed since."""
    if is_refused(program, circuits, n, q):
        return None
    store = operations_of(circuits[0]) if len(circuits) == 1 else None
    relations = [] if _streams.FRAMES else None
    kept = frame.kept_by(program, "_record_plan")
    if kept is not None and (kept[1].slots is None) is not reset_columns:
        kept = None
    if initial is not None:
        from ._form_shots import form_plan

        # The same choice as first_plan's, so that a copy of a program, which has its start as a tableau, gives its rows.
        if frame.is_long(circuits):
            return None
        start = _start(circuits, n, q)
        if is_tangled(circuits, n, q):
            _refuse(program, circuits, n, q, True, start)
            return None
        plan = plan_of(circuits, n, q, initial, reset_columns=reset_columns, tell=True, kept=relations)
        stopped = plan is STOPPED
        if plan is None or stopped and q == 2:
            plan = form_plan(circuits, n, q, initial=initial, reset_columns=reset_columns)
        if plan is None or plan is STOPPED:
            _refuse(program, circuits, n, q, stopped, start, relations)
            return None
        return plan
    if type(store) is _OperationStore and not store.closed:
        if kept is not None and kept[0][0] == "core" and _is_core(store, n, q, kept[0]) and kept[1].same_noise():
            return kept[1]
        # Rows are only added to an open store. A dict of a noise table can be changed by its owner, so it has a copy.
        # So can that of any dict of params that somebody has asked for. The store adds those to its params.
        # The sizes are read before the plan is made, since making it can ask for params too.
        if store.unread is None and not store.folded and not store.pending and _is_kept(store, n, q, kept):
            return kept[1]
        if frame.is_long(circuits):
            return None
        # A circuit that is compared with a copy has something that the object leaves out.
        found = _core_plan(circuits[0], n, q) if reset_columns and (kept is None or kept[0][0] != "copy") else None
        if found is not None:
            key, plan = found
            if plan is not STOPPED:
                program.__dict__["_record_plan"] = key, plan
                return plan
            if _is_core(store, n, q, key):       # a signal handler can have changed it
                _refuse(program, circuits, n, q, True, _start(circuits, n, q))
                return None
        store._packed()
        key = frame._store_key(store, n, q, None)
        if _is_kept(store, n, q, kept):         # before its loops were written out again
            return kept[1]
        if not store.odd and dict not in map(type, store.params):
            start = store, key[1:], None
            plan = _first_plan(circuits, n, q, reset_columns, relations)
            if plan is None or plan is STOPPED:
                _refuse(program, circuits, n, q, plan is STOPPED, start, relations)
                return None
            if plan.tables is not None and not store.closed:
                program.__dict__["_record_plan"] = key, plan
                return plan
    if kept is not None and kept[0] == ("copy", n, q) and kept[2].same_circuits(circuits):
        return kept[1]
    if frame.is_long(circuits):
        return None
    copy_of = frame._snapshot(circuits)
    plan = _first_plan(circuits, n, q, reset_columns, relations)
    if plan is None or plan is STOPPED:
        program.__dict__["_record_plan"] = None
        _refuse(program, circuits, n, q, plan is STOPPED, (None, None, copy_of), relations)
        return None
    program.__dict__["_record_plan"] = ("copy", n, q), plan, copy_of
    return plan

