"""
Measurement records of circuits on a GPU, with the bytes of `RecordShots`. Internal: nothing in sdim calls it yet.

`record_plan` takes the relations of a `RecordPlan` of sdim._measurement_records at prime q. The kernels for circuits write the
detectors of the relations, and those of native/src/gpu/records.cpp the fills and the records. Relations that come again with
moved records, as those of the rounds of a memory, are kept once with their number.
"""

import ctypes
from typing import NamedTuple

import numpy as np

from . import _frame_forward as forward
from . import _gpu
from . import _gpu_folds as folds
from . import _measurement_records as records
from . import _poisson_plan as rules
from ._gpu_events import EventArgs, EventTiles, GpuStream
from ._gpu_frames import FramePlan, FrameTiles, _packed, arrays_of, with_columns, with_rounds
from ._primes import isprime
from ._tasks import _stream_key
from .tableau.tableau_prime import PendingIdentity

_FILL_BLOCK = 1024
_ROW_RECORDS = 32
_MOVES = 1 << 31


class RecordArgs(ctypes.Structure):
    """RecordArgs of native/src/gpu/records.cpp. Every field has 8 bytes."""

    _fields_ = [(name, ctypes.c_uint64) for name in (
        "items parts many_parts first ends own constants terms factors random fills made column groups first_group start gamma "
        "stream q nprime value_bytes fill_words records rows stride").split()]


class Relations(NamedTuple):
    """
    The relations as records.cpp reads them, sorted by levels: a relation of level k reads records of lower levels only. The
    relations levels[k] .. levels[k + 1] - 1 have level k. A row of `parts` is (first relation, its number among those that are
    kept, relations of a round, step of the records). `own` is the record that a kept relation gives. Its terms are
    ends[i] .. ends[i + 1] - 1, and a term with the bit `_MOVES` moves with the round. The factors are times 2^32 mod q.
    """

    parts: np.ndarray
    ends: np.ndarray
    own: np.ndarray
    constants: np.ndarray
    terms: np.ndarray
    factors: np.ndarray
    levels: np.ndarray

    @property
    def nbytes(self) -> int:
        """What goes to the GPU."""
        return sum(part.nbytes for part in self[:-1])


class GpuRecordPlan(NamedTuple):
    """The noise with a column for each record, the relations, and the records that have a fill."""

    dimension: int
    records: int
    noise: FramePlan
    relations: Relations
    many_relations: int
    random: np.ndarray


def _levels(ends, own, terms) -> np.ndarray:
    """For each relation 1 more than the highest level of a relation whose record it reads, or 0."""
    level, out, terms = {}, [], terms.tolist()
    ends = ends.tolist()
    for i, record in enumerate(own.tolist()):
        level[record] = now = 1 + max((level.get(t, -1) for t in terms[ends[i]:ends[i + 1]]), default=-1)
        out.append(now)
    return np.array(out, np.int64)


def fold(ends, rows, coefs, constants, q: int) -> Relations:
    """The relations (ends, records, factors) of a `RecordPlan` by levels, with those that come again kept once."""
    ends, rows, coefs, constants = (np.asarray(part, np.int64) for part in (ends, rows, coefs, constants))
    own = rows[ends[1:] - 1]
    keep = np.ones(len(rows), bool)
    keep[ends[1:] - 1] = False
    terms, factors = rows[keep], (q - coefs[keep]) % q
    sizes = np.diff(ends) - 1
    first = np.cumsum(sizes) - sizes
    level = _levels(np.append(first, len(terms)), own, terms)
    order = np.argsort(level, kind="stable")
    here = folds.ranges(first[order], sizes[order])
    own, constants, sizes, terms, factors = own[order], constants[order], sizes[order], terms[here], factors[here]
    first = np.cumsum(sizes) - sizes
    parts, moves = folds.fold(sizes, constants, terms, factors, own)
    table, at = [], 0
    for p in parts:
        table.append((p.first, at, p.last - p.first, p.step))
        at += p.last - p.first
    which = folds.kept(parts)
    here = folds.ranges(first[which], sizes[which])
    return Relations(np.array(table, np.int64).reshape(-1, 4), np.concatenate([[0], np.cumsum(sizes[which])]).astype(np.int64),
                     own[which].astype(np.uint32), constants[which].astype(np.uint32),
                     (terms[here] + moves[here] * _MOVES).astype(np.uint32),
                     ((factors[here].astype(np.uint64) << np.uint64(32)) % np.uint64(q)).astype(np.uint32),
                     np.concatenate([[0], np.cumsum(np.bincount(level))]).astype(np.int64))


def record_plan(circuits: list, n: int, q: int) -> GpuRecordPlan:
    """
    The arrays for the records of circuits that run one after the other on n qudits, all in the state 0 at the start.

    Raises:
        ValueError: For circuits that only the CPU can run: at composite q, with relations that are too long, with a gate that the
            forward sampler leaves to another one, or with too many places in the table of the noise.
    """
    if not isprime(q):
        raise ValueError("a GPU cannot draw the records of this circuit: its dimension is not a prime")
    plan = records.plan_of(circuits, n, q)
    if plan is None:
        raise ValueError("a GPU cannot draw the records of this circuit: it has no relations of a few records")
    *relations, constants = plan.relations
    noise = plan.noise
    if noise.native is not None:
        # The extension finds the relations faster, but only the numba twin has the noise as arrays.
        kinds = forward._Kinds(q)
        arrays = forward._read_operations(circuits, n, q, kinds, True, False)
        counts = np.bincount(arrays[2][4::5], minlength=len(kinds.kinds)).tolist()
        noise = forward.ForwardPlan(n, q, None, (*arrays[:3], *relations, len(constants)), kinds, counts)
    ends, rows, _ = relations
    noise = with_rounds(with_columns(arrays_of(noise), np.asarray(rows)[np.asarray(ends)[1:] - 1], plan.records))
    return GpuRecordPlan(q, plan.records, noise, fold(*relations, constants, q), len(constants),
                         plan.random.astype(np.uint32))


class RecordTiles(EventTiles):
    """The records of a `GpuRecordPlan` in tiles of its noise."""

    _FIRST_EVENTS = "sdim_frame_events"
    _MODULE = "frames"

    def __init__(self, plan: GpuRecordPlan, key: tuple, gpu: _gpu.Device | None = None):
        self.records = plan
        super().__init__(plan.noise, key, rules.FRAME_STREAM, gpu)
        if self.empty:
            return
        q, shots, value = plan.dimension, self.plan.shots, self._dtype.itemsize
        blocks = -(-len(plan.random) // _FILL_BLOCK)
        self.pairs = max(self.pairs, shots // 64 * blocks)
        # The bytes of a column for a tile. A tile has a multiple of 64 shots.
        self._column = shots // 8 if q == 2 else shots * value
        self._column_bytes = self._column * plan.records
        names = ("sdim_record_bits", "sdim_record_bit_rows") if q == 2 else ("sdim_record_values", "sdim_record_value_rows")
        with self.gpu.current():
            self._own = [self.gpu.kernel("records", name) for name in ("sdim_record_fills", *names)]
            copy = self._memory.copy_of
            r = plan.relations
            self._record_args = RecordArgs(
                parts=copy(r.parts), many_parts=len(r.parts), ends=copy(r.ends), own=copy(r.own), constants=copy(r.constants),
                terms=copy(r.terms), factors=copy(r.factors), random=copy(plan.random), fills=len(plan.random),
                start=int(key[0]), gamma=int(key[1]), stream=rules.MAGIC_STREAM, q=q, nprime=self._args.nprime, value_bytes=value,
                fill_words=plan.noise.fill_words, records=plan.records, stride=self._stride)
        self._fill_items = rules.LANES * blocks

    def _draws(self) -> bool:
        return self.records.records > 0

    def _draw(self, piece, first: int, tiles: int, rows: int | None = None) -> None:
        plan, shots, two = self.records, tiles * self.plan.shots, self.records.dimension == 2
        column, levels = tiles * self._column, plan.relations.levels
        self._draw_events(piece, first, tiles, piece.columns, column * plan.records, (1, shots) if two else (self._dtype.itemsize, column))
        args = RecordArgs.from_buffer_copy(self._record_args)
        args.made, args.column = piece.columns, column
        args.groups, args.first_group = shots // 64, first * self.plan.shots // 64
        args.rows = piece.rows if rows is None else rows
        fills, sums, turn = self._own
        args.items = self._fill_items * args.groups
        _gpu.launch(self.gpu, fills, args, piece.stream)
        for begin, end in zip(levels[:-1].tolist(), levels[1:].tolist()):
            args.first, args.items = begin, (end - begin) * (args.groups if two else shots)
            _gpu.launch(self.gpu, sums, args, piece.stream)
        args.items = (shots // 32 if two else shots) * -(-plan.records // _ROW_RECORDS)
        _gpu.launch(self.gpu, turn, args, piece.stream)


class GpuRecordStream(GpuStream):
    """The records of a circuit and a seed, as `RecordShots` gives them. In the other results they are the detectors."""

    def __init__(self, circuits: list, n: int, q: int, seed, gpu: _gpu.Device | None = None, plan: GpuRecordPlan | None = None):
        plan = record_plan(circuits, n, q) if plan is None else plan
        super().__init__(RecordTiles(plan, _stream_key(seed), gpu), (plan.records, 0))

    def sample(self, shots: int, dtype=np.int64, bit_packed: bool = False) -> np.ndarray:
        """The next `shots` rows of records."""
        return super().sample(shots, dtype, bit_packed)[0]


class DensePlan(NamedTuple):
    """
    A circuit whose relations are too long, so that its records are frames with fills. `noise` has a column for each record, and
    the records of the shot whose random outcomes are 0 as constants. The rest is what the CPU needs for the first row.
    """

    noise: FramePlan
    circuits: list
    frames: forward.ForwardPlan
    reference: np.ndarray
    deterministic: np.ndarray


def dense_plan(circuits: list, n: int, q: int) -> DensePlan:
    """
    The arrays for the records of dense circuits at prime q. The CPU takes this way when `record_plan` finds no short relations.

    Raises:
        ValueError: As `frame_plan`, at composite q, and in a version of sdim whose CPU sampler has no fills of the records in
            its frames, since there are no bytes to agree with.
    """
    if not hasattr(forward, "_zero_records"):
        raise ValueError("a GPU cannot draw the records of this circuit: this version of sdim has no frames with fills of records")
    if not isprime(q):
        raise ValueError("a GPU cannot draw the records of this circuit: its dimension is not a prime")
    twin = forward.plan_of(circuits, n, q, use_native=False, records=True)
    if twin is None:
        raise ValueError("a GPU cannot run this circuit: it has a gate that is not linear")
    frames = forward.plan_of(circuits, n, q, records=True)
    reference, deterministic = forward._zero_records(circuits, frames, PendingIdentity(n, q))
    return DensePlan(arrays_of(twin, reference), circuits, frames, reference, deterministic)


class DenseTiles(FrameTiles):
    """The records of a `DensePlan`. The first shot of a seed gets what makes its random records the fills of the relations."""

    def __init__(self, plan: DensePlan, seed, gpu: _gpu.Device | None = None):
        super().__init__(plan.noise, _stream_key(seed), gpu)
        self._first = None
        if self.empty:
            return
        q, frames = plan.noise.dimension, plan.frames
        row = np.zeros((1, frames.widths[0]), np.int64)
        forward.ForwardShots(frames, seed, 1).fill((0, 1), (row, row[:, :0]), False)
        row = (row + plan.reference) % q
        first = row[0].copy()
        forward._first_row(None, plan.circuits, frames, PendingIdentity(frames.n, q), seed, plan.reference, plan.deterministic)(first, False)
        change = (first - row[0]) % q
        column = np.flatnonzero(change)
        if not len(column):
            return
        with self.gpu.current():
            self._first = EventArgs.from_buffer_copy(self._constants)
            self._first.entries = self._memory.copy_of(np.array([0, len(column)], np.int64))
            self._first.entry = self._memory.copy_of(_packed(column, change[column], q).astype(plan.noise.entry.dtype))
            self._first.first_block, self._first.items = 0, 1

    def _draw(self, piece, first: int, tiles: int, rows: int | None = None) -> None:
        super()._draw(piece, first, tiles, rows)
        if first == 0 and self._first is not None:
            args = EventArgs.from_buffer_copy(self._first)
            args.rows = piece.rows if rows is None else rows
            _gpu.launch(self.gpu, self._kernels["sdim_frame_constants"], args, piece.stream)


class GpuDenseStream(GpuRecordStream):
    """The records of a dense circuit and a seed, as `sdim._frame_forward.frame_sampler` gives them at prime q."""

    def __init__(self, circuits: list, n: int, q: int, seed, gpu: _gpu.Device | None = None, plan: DensePlan | None = None):
        plan = dense_plan(circuits, n, q) if plan is None else plan
        GpuStream.__init__(self, DenseTiles(plan, seed, gpu), (plan.noise.width, 0))
