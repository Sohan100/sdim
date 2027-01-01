"""
Measurement records from one fill for each random outcome, by the rules of `docs/design/measurement-records.md`.

`plan_of` reads the circuits and finds the relations between the records with their constants
(native/src/record_search.hpp). The detectors of the relations come from the plan of `sdim._frame_forward`, and
native/src/record_rows.cpp turns them and the fills into records. Without the extension `sdim._measurement_records_kernel`
does both, with constants from one shot on the tableau, and gives the same rows.
"""

from __future__ import annotations

import copy
import itertools
import random
import threading
from functools import lru_cache, partial

import numpy as np

from . import _backend, _composite_records, _sampling, _streams
from . import _frame_forward as frame
from ._locks import alone_under_lock
from ._primes import isprime
from ._sampling import _check_bit_packed, _sample_dtype
from .circuit import _ROW_TYPE, _OperationStore, operations_of
from .tableau.tableau_composite import PendingWeyl, WeylTableau
from .tableau.tableau_prime import PendingIdentity
from ._arrays import same_array
from ._circuit_object import held_core

# The relations of a circuit have at most this many terms, and this many more for each record. In a ladder of CNOTs over all
# qudits they have more. The search and the rows would then take longer than the frames of sdim._frame_forward, which
# serve the circuit instead (_streams.FRAMES). The two searches find the same relations, so this choice does not depend on the extension.
_MOST_TERMS = 1 << 16, 8
# These two numbers hold up to the first dimension here. Above it a term takes longer, and more so with larger values, while the
# sampler with a reference shot, which had these circuits when we took the numbers, takes the same time at any q. So there it is this many terms for each gate up to a dimension,
# and _MOST_FOR_A_RECORD for each record. Codes have at most 2.2 for each record. Near the limit the relations are still a
# little faster with AVX2, and more so without it. The rows for a seed depend on these numbers.
_MOST_FOR_A_GATE = (2, None), (31, 3), (257, 1)
_MOST_FOR_A_RECORD = 3
# In a ladder a measurement reaches many sums of records, which shows after a few hundred records. So `_tangled` runs
# the search on the last records only, n and this many more, and one more for every so many qudits. It counts the sums
# that the measurements reach whose fill reaches none, since a fill that reaches sums uses one up. The circuit is left to
# the frames from this many on, and one more for each record. No circuit with fewer qudits is looked at.
_PROBED, _PROBED_PER = 192, 16
_MOST_REACHED, _FEWEST_QUDITS = 1024, 64
# The most entries that the search for relations of more than two sums writes, at q = 2 and at the others.
_MOST_SOLVING = 1 << 28, 1 << 22
# At q = 2 the search stops once its fills have cleared this many entries, and this many more for each gate, and the circuit
# takes its forms (sdim._form_shots), which give the same rows. A memory experiment clears less than one entry for each gate,
# and a random circuit with thousands of qudits clears thousands.
_MOST_CLEARING = 1 << 22, 64
# The rows of detectors between the two samplers have about this many bytes, and at least this many shots.
_PIECE_BYTES, _PIECE_SHOTS = 1 << 18, 1024
# Each thread holds such rows. At q > 2 those of many detectors have fewer shots, to stay near this many bytes, but no fewer
# than RecordRows takes at once.
_MOST_PIECE_BYTES, _FEWEST_SHOTS = 1 << 20, 256
# The first call of a plan makes the table of the noise from this many shots on.
_TABLE_SHOTS = 256
# Records of up to this many bytes are faster with one thread and no writes around the caches, see RecordPlan.is_small.
_SMALL_BYTES = 1 << 23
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
        reset_columns (bool): Whether a RESET has a column. The extension asks for it in each call.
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
        self.reset_columns = slots is None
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
        self.shot_ns = self.records / 32 + 20 * noise.expected     # about the time of a shot on one thread
        self.from_table = False
        self._calls = 0
        row = max(1, self.width * self.dtype.itemsize)
        # The calls of `next_calls` have up to `few` shots.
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

    def work_ns(self, count: int) -> float:
        """About the time of `count` shots on one thread in ns, for the number of threads."""
        return count * self.shot_ns

    def is_small(self, count: int, itemsize: int, bit_packed: bool) -> bool:
        """Whether a call of more than `sdim.program._FEW_SHOTS` shots takes the way of few, which has one thread. `next_calls` has the same rule."""
        row = self.packed_width if bit_packed else self.columns * itemsize
        return count * row <= _SMALL_BYTES and self.work_ns(count) < 2 * frame._THREAD_NS

    def det_rows(self, count: int) -> tuple:
        """Room for the detectors of some shots, and for no observables."""
        det = np.empty((count, self.width), dtype=self.dtype)
        return det, det[:, :0]

    def fill(self, key: tuple, first: int, out, packed: bool, stream: bool = False, isa: str | None = None) -> None:
        """Writes the records of the shots from `first` on, a multiple of 64, to the rows of out."""
        isa = isa or _backend.native_isa()
        count = len(out)
        if self.noisy and self.rows is not None and self.rows.sample(*key, first, count, None, out, packed, isa, stream,
                                                                     self.noise.native, self.from_table):
            return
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


class _MadeOnce:
    """
    An attribute that is made when something asks for it and then stays in the instance. A __getattr__ would make each read of
    the other attributes slower, and functools.cached_property takes a lock before Python 3.12.
    """

    def __init__(self, make):
        self.make, self.name = make, make.__name__

    def __get__(self, plan, kind=None):
        return self if plan is None else plan.__dict__.setdefault(self.name, self.make(plan))


class CoreRecordPlan(RecordPlan):
    """
    The RecordPlan of the _PlannedRecords of a circuit object. `kinds` are those of noise that
    `sdim._frame_forward` makes tables for. The arrays of the relations and the slots are made when something asks for them.
    """

    def __init__(self, n: int, q: int, made, kinds=None, tables=()):
        self.n, self.q, self.made, self.tables = n, q, made, tables
        self.records, self.columns, self.reset_columns = made.records, made.columns, made.reset_columns
        if made.expected is None:
            self.noise = frame.ForwardPlan(n, q, made.frame, None, kinds, made.frame.counts(len(kinds.kinds)))
        else:
            self.noise = frame.ForwardPlan.of_prepared(n, q, made.frame, made.expected)
        self.noisy = made.detectors > 0 and self.noise.n_blocks > 0
        self.rows = made.rows
        self._make_room(made.detectors)

    @_MadeOnce
    def relations(self):
        return self.made.relations()

    @_MadeOnce
    def slots(self):
        return self.made.slots

    @_MadeOnce
    def radix(self):
        ends, rows, _, _ = self.relations
        value = np.full(self.records, self.q, dtype=np.int64)
        value[rows[ends[1:] - 1]] = 1
        if self.slots is not None:
            value[self.slots == _LEFT_OUT] = 1
        return value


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
            tell: bool = False, probe: bool = False) -> RecordPlan | None:
    """
    `_plan_of` with the detectors read too, which finds what is wrong with them, and else without them. The records do not
    depend on the detectors, so these can be any expressions. Without reset_columns the rows have no column for a RESET, and
    the other columns are the same. With tell=True, STOPPED in the place of None if the relations are over the limit.
    With probe=True that is also so if `is_tangled` is True, without the search.
    """
    plan = _plan_of(circuits, n, q, initial, use_native, True, reset_columns, probe)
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
             probe: bool = False) -> RecordPlan | None:
    """
    The plan of circuits run one after the other on n qudits, or None for circuits that are left to another
    sampler: with something that `sdim._frame_forward` leaves out. STOPPED for circuits with very long relations.

    Args:
        circuits (list): The circuits.
        n (int): The number of qudits.
        q (int): The dimension.
        initial: The initial tableau, a computational basis state, or None for all qudits in |0>.
        use_native (bool): False leaves out the extension.
        reset_columns (bool): Whether the rows have a column for each RESET. The other columns are the same.
        sums (bool): Whether to read the detectors and observables, whose values the plan does not have.
        probe (bool): Whether to look at the last records first at prime q, as `is_tangled` does.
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
        relations = _relations(native, n, q, gates, factors, most)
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
    Whether circuits are left to the frames because of the length of their relations, by a look at their last records. It depends on the gates only.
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


def _relations(native, n: int, q: int, gates, factors, most: int) -> tuple | None:
    """
    The relations between the records of the gates as (ends, records, factors, constants), or None if they have more than
    `most` terms. Without the extension the constants of the search are None.
    """
    if native is not None:
        search = native.record_relations
    else:
        from ._measurement_records_kernel import record_relations as search

    arguments = n, q, gates, factors, most, _MOST_SOLVING[q > 2]
    found = search(*arguments, _MOST_CLEARING[0] + _MOST_CLEARING[1] * (len(gates) // 3)) if q == 2 else search(*arguments)
    if found == ():
        from ._form_shots import relations_of_gates

        found = relations_of_gates(n, q, gates, factors, most) or search(*arguments)
    if found is None or native is not None:
        return found
    return found if len(found) == 4 else (*found, None)


def _part_relations(native, n: int, p: int, e: int, gates, factors, most: int) -> tuple | None:
    """What `_relations` gives mod the prime power p**e, for sdim._composite_records.relations_of."""
    if e == 1:
        return _relations(native, n, p, gates, factors, most)
    # The search mod p is many times faster. Where it refuses, the one mod p**e nearly always does. Some ladders of CNOT gates
    # would have relations under the limit, and their records come from the frames too.
    if n >= _FEWEST_QUDITS and _relations(native, n, p, gates, factors % p, most) is None:
        return None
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
        return store.held(_read_held, native, store, n, q, sums)
    except frame._Unusual:
        return None, None


def _read_held(native, store, n: int, q: int, sums: bool) -> tuple:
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

    def fill(self, records: tuple, out, packed: bool, threads: int | None = None, warm: bool = True) -> None:
        """Writes the rows of the shots (first, count)."""
        first, count = records
        plan = self.plan
        stream = _backend.streams(out.strides[0], out.nbytes)
        if stream and not warm:
            # Pages that the system has just cleared are in the caches. Going around them took up to 3.6 times as long at q = 2, and
            # 1.2 times at odd q for items four times as large as a value. For smaller items it took down to 0.73 times as long there.
            value = 1 if plan.q <= 1 << 8 else 2 if plan.q <= 1 << 16 else 4
            stream = plan.q != 2 and out.itemsize < 4 * value and not (plan.rows is not None and plan.rows._shifted(_backend.native_isa()))
        size = plan.piece
        if count > size:
            from ._lazy_jit import thread_count

            threads = min(thread_count() if threads is None else threads, max(1, int(plan.work_ns(count) / frame._THREAD_NS)))
            if threads > 1:
                from ._tasks import _run_tasks

                parts = min(4 * threads, -(-count // size))
                edges = [min(count, -(-count // size) * i // parts * size) for i in range(parts + 1)]
                _run_tasks(lambda i: plan.fill(self.key, first + edges[i], out[edges[i]:edges[i + 1]], packed, stream),
                           parts, threads)
                return
        plan.fill(self.key, first, out, packed, stream)


def _seed_key() -> tuple:
    """The key of the stream of the next draw."""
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


_made_calls: tuple = None, None        # the extension and its _RecordCalls
# A first call for more values than this goes the way of a large one.
_SMALL_OUTPUT = 1 << 20


def next_calls():
    """
    The _RecordCalls of the extension (native/src/next_records.cpp), or None without it. Its `next` gives what `few_records` gives for
    a program that keeps its plan, if the call before was one like it and nothing has changed since, or None.
    """
    global _made_calls
    native = _backend._native()
    if _made_calls[0] is not native:
        from . import program

        _made_calls = native, native and native._RecordCalls(vars(program), globals(), vars(frame), vars(_sampling),
                                                            vars(_streams), vars(_backend))
    return _made_calls[1]


def few_records(program, shots: int, dtype, bit_packed: bool, reset_columns: bool = True, more: bool = False):
    """
    The array of `Program.sample_measurements` for a few shots, or None for a call that `record_sampler` or the sampler
    with a reference shot has to answer. It gives what `record_sampler` gives and leaves the program and both generators in
    the same state, with less work before the first shot. With `more` there are more shots, up to `sdim.program._MORE_SHOTS`,
    and it gives None if threads would pay or the output is large. NotLoaded of sdim._circuit_object goes to the caller.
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
    given, dtype = dtype, _sample_dtype(dtype, q)
    # The conversion can run code of the user that sets other circuits. That of a dtype object, as in the second call, can't.
    if program.circuits is not circuits and not isinstance(given, np.dtype):
        return few_records(program, shots, dtype, bit_packed, reset_columns, more)
    if bit_packed:
        _check_bit_packed(q)
        dtype = np.dtype(np.uint8)
    plan = _kept_plan(program, circuits, n, q, None, reset_columns, True)
    if plan is None:
        return None
    width = plan.packed_width if bit_packed else plan.columns
    if more and (getattr(plan, "rows", None) is None or not plan.is_small(shots, dtype.itemsize, bit_packed)):
        return None
    calls = next_calls() if isprime(q) and shots * plan.columns < _SMALL_OUTPUT else None
    if calls is not None and (rows := calls.next(program, shots, given, bit_packed, reset_columns, True)) is not None:
        return rows
    key = _seed_key()
    _leave(program, plan, None)
    plan.expect(shots)
    out = _backend.output_empty((shots, width), dtype)
    plan.fill(key, 0, out, bit_packed)
    return out


def record_sampler(program, shots: int, bit_packed: bool, reset_columns: bool = True, locked: bool = False):
    """
    The source, the compute function and the widths of an `_ArraySampler` for a call of a Program, or None for one that is
    left to another sampler. Nothing has been drawn then, and nothing about the program has changed.

    A call takes one draw of 64 bits from NumPy's global generator and one from `random`. `locked` is that of `held_core`, for a
    caller that gives its locks back and calls again.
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
    plan = _kept_plan(program, circuits, n, q, initial, reset_columns, locked)
    if plan is None:
        return None
    plan.expect(shots)
    source = RecordShots(plan, _seed_key(), shots)
    _leave(program, plan, initial)
    source.pending = program._pending_reference

    def compute(records, outs, warm=True):
        source.fill(records, outs[0], bit_packed, warm=warm)

    compute.asks_warm = True        # whether the pages of the output were touched before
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
    native = _backend._native()
    if native is not None and not store.folded:
        told = native.store_has_gate(store, _NOISE_BYTES)       # None for gates that are still to be written to its rows
        if told is not None:
            return told
    gates = store.held(_plain_gates, store)
    return gates is not None and bool(((gates == _N1) | (gates == _N2)).any())


def _plain_gates(store):
    """The gate ids of the packed rows of a store, or None where they do not show all of its calls. Call with the lock."""
    store._packed()
    if store.folded or store.closed:
        return None
    return np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE)["gate"]


def _has_no_mul(store) -> bool:
    """Whether the packed rows of an open store show that it has no MUL. False for a store that they do not show all of."""
    if store.odd:
        return False
    gates = store.held(_plain_gates, store)
    return gates is not None and not bool((gates == _MUL).any())


def _first_plan(circuits: list, n: int, q: int, reset_columns: bool, same: tuple | None = None) -> RecordPlan | None:
    """
    `first_plan` of sdim._form_shots with tell=True, which is only loaded for circuits that forms can serve. `same` is a kept
    (key, plan, ..) for the same circuits with the other columns, or None.
    """
    noisy = q == 2 and any(map(has_noise, circuits))
    if len(circuits) == 1 and (q > 2 or noisy or not _may_have_forms(circuits[0], n)):
        plan = _store_plan(circuits[0], n, q, reset_columns, same)
        if plan is not None and (plan is not STOPPED or q > 2 or noisy):        # at q = 2 forms may still serve it
            return plan
    if noisy or q > 2 and any(map(has_noise, circuits)):
        return plan_of(circuits, n, q, reset_columns=reset_columns, tell=True, probe=True)
    from ._form_shots import first_plan

    return first_plan(circuits, n, q, reset_columns, tell=True)


def _may_have_forms(circuit, n: int) -> bool:
    """`_has_forms` for a circuit without noise."""
    native, store = _backend._native(), operations_of(circuit)
    return native is None or type(store) is not _OperationStore or store.closed or _has_forms(False, native.store_counts(store), n)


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


def _refuse(program, circuits: list, n: int, q: int, stopped: bool, start: tuple) -> None:
    """
    Keeps that these circuits have no plan, with a copy of them if something in them can change in place. A search that has
    stopped has only seen the gates. `start` is from `_start`. Nothing is kept for a store that has changed since.
    """
    store, key, copy_of = start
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
    if not objects:
        return None if dict in map(type, store.params) else []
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


def _core_plan(circuit, n: int, q: int, reset_columns: bool = True, known=None, locked: bool = False, found=None):
    """
    (key, plan) for an open circuit, with the plan of `_first_plan` made from its object (sdim._circuit_core), and the key that
    `_is_core` takes. `known` is a kept (key, plan, ..) for the same circuit with the other columns, which spares the search, and
    `found` is what `first_row` has kept. A text that nobody has read into arrays stays unread, and loops stay folded in the
    store. STOPPED in the place of the plan if the relations are over the limit. None for a circuit that the way through the
    arrays has to take, see `wants_object`. `locked` is that of `held_core`.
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
        if not wants_object(native, store, n, q):
            return None
        held = held_core(circuit, locked)
    else:
        held = unread[1]
    if held is None or held[0].num_qudits != n or held[0].dimension != q:
        return None
    core = held[0]
    if found is not None and found[0] is core and found[1] == size and (found[2] is None or all(a == b for a, b in found[2][2])):
        searched = found[2]
        if searched is None:
            return None
        searched[0].finish(reset_columns)
    else:
        searched = _search(native, store, held, size, known, reset_columns)
        if searched is None:
            return None
    plan = _made_plan(n, q, *searched)
    if plan is STOPPED and q == 2 and not core.has_gate(_NOISE_BYTES):      # forms may still serve it
        return None
    return ("core", core, n, q, size), plan


def wants_object(native, store, n: int, q: int) -> bool:
    """
    Whether the plan of an open store comes from its object. Else it comes from the store itself, which spares the object. A circuit
    that was made gate by gate has a row for each gate, and reading all of them twice takes up to a third of the plan's time. Small
    circuits at q = 2 whose gates come in layers have an object, since their first rows are the fastest with one, see sdim._object_shot.
    """
    kept = store.kept_core
    if store.folded or kept is not None and kept[2] is not None and kept[:2] == (store.version, len(store.rows)) and not store.pending:
        return True
    if q > 2:
        return False
    counts = native.store_counts(store)
    if counts is None or counts[0] > _SMALL[1]:
        return False
    noisy = bool(store.pending) or native.store_has_gate(store, _NOISE_BYTES) is not False
    return counts[0] <= _SMALL[noisy] and (noisy or not _has_forms(False, counts, n)) and native.store_fits_shot(store, n)


def _made_plan(n: int, q: int, made, kinds, tables):
    """The CoreRecordPlan of a _PlannedRecords after its search, or STOPPED."""
    if made.state == "costly":
        from ._form_shots import relations_of_gates

        gates, factors = made.frame.gate_rows(), np.array(made.frame.factors(), dtype=np.int64)
        relations = relations_of_gates(n, q, gates, factors, made.most_terms)
        made.go_on(tuple(np.ascontiguousarray(part, dtype=np.int64) for part in relations) if relations else None)
    return CoreRecordPlan(n, q, made, kinds, tables) if made.state == "ready" else STOPPED


def _store_plan(circuit, n: int, q: int, reset_columns: bool, same: tuple | None = None):
    """
    The plan of `plan_of` for a start in |0>, from a store and without an object, or None for a circuit that `plan_of` has to take.
    `same` is that of `_first_plan` and spares the search.
    """
    native = _backend._native()
    if native is None or not 2 <= q < 1 << 31 or not isprime(q):
        return None
    made, kinds = _read_store(native, circuit, n, q)
    if made is None:
        return None
    known = None
    if same is not None and type(same[1]) is CoreRecordPlan and same[0][0] != "copy":
        # A signal handler can have changed the circuit before it was read. It has the same version as before only if nobody has.
        store = operations_of(circuit)
        if type(store) is _OperationStore and not store.closed and (
                _is_core(store, n, q, same[0]) if same[0][0] == "core" else _is_kept(store, n, q, same)):
            known = same[1].made
    planned = native.planned_frame(made, ways_of(q), _limits(q), kinds is not None, reset_columns, known)
    return _made_plan(n, q, planned, kinds, [] if kinds is None else getattr(kinds, "tables", None))


@lru_cache(maxsize=64)
def ways_of(q: int) -> tuple:
    return frame._plain_rate, frame._slow_count, *frame._digits(q), frame.rules.MAX_BLOCK_WORK


def _limits(q: int) -> tuple:
    """The limits of a search in the extension."""
    # The numbers of most_terms().
    for_gate, for_record = next((terms for last, terms in _MOST_FOR_A_GATE if q <= last), 0), _MOST_FOR_A_RECORD
    usual = 0
    if for_gate is None:
        usual, for_gate, for_record = _MOST_TERMS[0], 0, _MOST_TERMS[1]
    return (usual, for_gate, for_record, _MOST_SOLVING[q > 2], *_MOST_CLEARING, _MOST_REACHED, _FEWEST_QUDITS, _PROBED, _PROBED_PER)


def _search(native, store, held, size, known, reset_columns: bool, only: bool = False):
    """
    (_PlannedRecords, the kinds of noise, the tables of noise) for the object `held` of a store, or None if `_core_plan` is None for it.
    With `only` the first stops after the search.
    """
    core, objects = held[:2]
    q = core.dimension
    if q == 2 and _has_forms(core.has_gate(_NOISE_BYTES), core.totals(), core.num_qudits):
        return None
    tables = [] if size is None else _tables_of(store, objects)
    if tables is None:
        return None
    kinds = frame._Kinds(q)

    def kind_of(gate, channel, p, slot):
        return kinds.noise(objects[slot] if channel == "t" else {"prob": p, "noise_channel": channel}, gate == _N2)

    try:
        made = native.planned_records(core, ways_of(q), _limits(q), kind_of, reset_columns,
                                      known[1].made if known is not None and known[0][0] == "core" and known[0][1] is core else None, only)
    except frame._Unusual:
        return None
    return None if made is None else (made, kinds, tables)


def plan_first(core, text_resets: bool) -> bool:
    """Whether two calls for one shot take less time if the first makes the plan. `text_resets` is for an unread text and the columns of RESET."""
    if not core.has_noise():
        return core.totals()[0] > _TINY[core.dimension > 2]
    short = _SMALL[0] if core.dimension == 2 and text_resets else _SHORT
    return core.totals()[0] > short and core.dimension <= _PLAN_FIRST


def first_row(program, store, held, unread: bool, wide: bool, reset_columns: bool):
    """
    The row of `few_records` for one shot and the next draw, as int64 or uint8, without the plan for many shots, from the object
    `held` of a store. The search for the relations is made here, and the plan of the next call goes on from it. None for a circuit
    whose plan `_core_plan` has to make now. Then nothing has been drawn, and what was found out is kept as well.
    """
    core = held[0]
    if plan_first(core, reset_columns and unread):
        return None
    small = core.totals()[0] <= _SHORT
    size = None if unread else len(store.params)
    searched = _search(_backend._native(), store, held, size, None, reset_columns, True)
    row = None if searched is None else searched[0].first_row(core, frame._draw_seed, wide, reset_columns)
    if row is None or not small:
        program.__dict__["_record_search"] = core, size, searched
    else:
        searched[0].finish(reset_columns)
        n, q = core.num_qudits, core.dimension
        plan = CoreRecordPlan(n, q, *searched)
        plan._calls = 1
        program.__dict__["_record_plan"] = ("core", core, n, q, size), plan
    return row


# Up to this many operations the first call for one shot takes its row from the relations and finishes the plan too, in some us. The
# row reads each operation, while the search leaves out rounds that repeat. So for longer circuits two calls take less time with a plan
# at once, and with noise that is so up to this q. Above it the values of a plan's row take longer, and the row from the relations comes
# first at any length. Without noise the row saves less, and only up to fewer operations, at q = 2 and at odd q. For unread texts
# on qubits with noise and the columns of RESET the limit is the first one of _SMALL.
_SHORT, _PLAN_FIRST, _TINY = 1 << 12, 128, (1024, 512)
# Up to this many operations at q = 2 a circuit that was made gate by gate gets an object for its plan, without noise and with noise.
_SMALL = 1536, 2500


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


def _with_columns(program, kept: tuple, reset_columns: bool) -> RecordPlan | None:
    """
    The plan that a program keeps for circuits that are still the same, with the columns of a call, or None if there is none yet.
    `kept` is (key, plan) or (key, plan, a copy or None, the plan with the other columns or None). The plan of the last call
    comes first, where the extension looks for it. A plan without RESET columns that has a column for each record serves both.
    """
    plan = kept[1]
    if plan.reset_columns is reset_columns or not plan.reset_columns and plan.columns == plan.records:
        return plan
    other = kept[3] if len(kept) > 3 else None
    if other is None or other.tables is not None and not other.same_noise():
        return None
    program.__dict__["_record_plan"] = kept[0], other, kept[2], plan
    return other


def _keep(program, key: tuple, plan: RecordPlan, copy_of, same: tuple | None) -> None:
    """Keeps the plan of a call, and that of `same` for the calls with the other columns if it is of the same circuits."""
    if program.__dict__.get("_first_row"):      # a call that was answered without a plan counts for it
        plan._calls, program.__dict__["_first_row"] = 1, 0
    if same is not None and same[0] == key:
        program.__dict__["_record_plan"] = key, plan, copy_of, same[1]
    else:
        program.__dict__["_record_plan"] = (key, plan) if copy_of is None else (key, plan, copy_of)


def _kept_plan(program, circuits: list, n: int, q: int, initial, reset_columns: bool = True, locked: bool = False) -> RecordPlan | None:
    """`plan_of` for a call, or the plan of the call before it if nothing can have changed since. `locked` is that of `held_core`."""
    searched = program.__dict__.pop("_record_search", None)     # only for this call, also if the circuit has changed
    if is_refused(program, circuits, n, q):
        return None
    store = operations_of(circuits[0]) if len(circuits) == 1 else None
    kept = frame.kept_by(program, "_record_plan")
    if initial is not None:
        from ._form_shots import form_plan

        # The same choice as first_plan's, so that a copy of a program, which has its start as a tableau, gives its rows.
        if frame.is_long(circuits):
            return None
        start = _start(circuits, n, q)
        if is_tangled(circuits, n, q):
            _refuse(program, circuits, n, q, True, start)
            return None
        plan = plan_of(circuits, n, q, initial, reset_columns=reset_columns, tell=True)
        stopped = plan is STOPPED
        if plan is None or stopped and q == 2:
            plan = form_plan(circuits, n, q, initial=initial, reset_columns=reset_columns)
        if plan is None or plan is STOPPED:
            _refuse(program, circuits, n, q, stopped, start)
            return None
        return plan
    same = None         # `kept` with its plan for the other columns, if the circuit is as it was
    if type(store) is _OperationStore and not store.closed:
        if kept is not None and kept[0][0] == "core" and _is_core(store, n, q, kept[0]) and kept[1].same_noise():
            if (plan := _with_columns(program, kept, reset_columns)) is not None:
                return plan
            same = kept
        # Rows are only added to an open store. A dict of a noise table can be changed by its owner, so it has a copy.
        # So can that of any dict of params that somebody has asked for. The store adds those to its params.
        # The sizes are read before the plan is made, since making it can ask for params too.
        if store.unread is None and not store.folded and not store.pending and _is_kept(store, n, q, kept):
            if (plan := _with_columns(program, kept, reset_columns)) is not None:
                return plan
            same = kept
        if frame.is_long(circuits):
            return None
        # A circuit that is compared with a copy has something that the object leaves out.
        found = (_core_plan(circuits[0], n, q, reset_columns, same, locked, searched) if kept is None or kept[0][0] != "copy"
                 else None)
        if found is not None:
            key, plan = found
            if plan is not STOPPED:
                _keep(program, key, plan, None, same)
                return plan
            if _is_core(store, n, q, key):       # a signal handler can have changed it
                _refuse(program, circuits, n, q, True, _start(circuits, n, q))
                return None
        store._packed()
        key = frame._store_key(store, n, q, None)
        if _is_kept(store, n, q, kept):         # before its loops were written out again
            if (plan := _with_columns(program, kept, reset_columns)) is not None:
                return plan
            same = kept
        if not store.odd and dict not in map(type, store.params):
            start = store, key[1:], None
            plan = _first_plan(circuits, n, q, reset_columns, same)
            if plan is None or plan is STOPPED:
                _refuse(program, circuits, n, q, plan is STOPPED, start)
                return None
            if plan.tables is not None and not store.closed:
                _keep(program, key, plan, None, same)
                return plan
    if kept is not None and kept[0] == ("copy", n, q) and kept[2].same_circuits(circuits):
        if (plan := _with_columns(program, kept, reset_columns)) is not None:
            return plan
        same = kept
    if frame.is_long(circuits):
        return None
    copy_of = frame._snapshot(circuits)
    if same is not None and not (same[0][0] == "copy" and same[2].same_circuits(circuits)):     # as they are in this copy
        same = None
    plan = _first_plan(circuits, n, q, reset_columns, same)
    if plan is None or plan is STOPPED:
        program.__dict__["_record_plan"] = None
        _refuse(program, circuits, n, q, plan is STOPPED, (None, None, copy_of))
        return None
    _keep(program, ("copy", n, q), plan, copy_of, same)
    return plan

