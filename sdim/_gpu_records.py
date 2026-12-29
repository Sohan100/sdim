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
from ._gpu_frames import FramePlan, _packed, arrays_of, with_columns, with_rounds
from ._poisson_build import MASK_BITS
from ._primes import isprime
from ._tasks import _stream_key
from .tableau.tableau_prime import PendingIdentity

_FILL_BLOCK = 1024
_ROW_RECORDS = 32
_VALUE_SHOTS = 16
_MOVES = 1 << 31


class RecordArgs(ctypes.Structure):
    """RecordArgs of native/src/gpu/records.cpp. Every field has 8 bytes."""

    _fields_ = [(name, ctypes.c_uint64) for name in (
        "items parts many_parts first ends own constants terms factors random fills made column groups first_group start gamma "
        "stream q nprime value_bytes fill_words records rows stride fill_blocks tile_pairs tile_groups first_tile").split()]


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
    """The returned record count, noise on working columns, relations and fill destinations."""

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


def record_plan(circuits: list, n: int, q: int, *, reset_columns: bool = True) -> GpuRecordPlan:
    """
    The arrays for the records of circuits that run one after the other on n qudits, all in the state 0 at the start.
    With reset_columns=False only the M and M_X outcomes go to the rows. A hidden RESET can still supply a random
    outcome or enter the relation of a later measurement.

    Raises:
        ValueError: For circuits that only the CPU can run: at composite q, with relations that are too long, with a gate that the
            forward sampler leaves to another one, or with too many places in the table of the noise.
    """
    if not isprime(q):
        raise ValueError("a GPU cannot draw the records of this circuit: its dimension is not a prime")
    plan = records.plan_of(circuits, n, q, reset_columns=reset_columns)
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
    ends, rows, coefs = relations
    width, random = plan.records, plan.random
    if plan.slots is not None:
        # First come the measured columns, then RESETs needed by a later record. Give the
        # remaining random outcomes their own columns too, in the original fill order.
        # A discarded fixed RESET has neither a relation nor a fill.
        slots = plan.slots.copy()
        width = int(np.count_nonzero(slots != records._LEFT_OUT))
        hidden = slots == -1
        slots[hidden] = np.arange(width - np.count_nonzero(hidden), width)
        rows, random = slots[rows], slots[random]
    noise = with_rounds(with_columns(arrays_of(noise), np.asarray(rows)[np.asarray(ends)[1:] - 1], width))
    return GpuRecordPlan(q, plan.columns, noise, fold(ends, rows, coefs, constants, q), len(constants),
                         random.astype(np.uint32))


class RecordTiles(EventTiles):
    """The records of a `GpuRecordPlan` in tiles of its noise."""

    _FIRST_EVENTS = "sdim_frame_events"
    _MODULE = "frames"
    _FILLS = "sdim_record_fills"

    def __init__(self, plan: GpuRecordPlan, key: tuple, gpu: _gpu.Device | None = None):
        self.records = plan
        super().__init__(plan.noise, key, rules.FRAME_STREAM, gpu)
        # Draw the full columns on device. Only the leading measured columns have output rows.
        if plan.records != plan.noise.width:
            self._stride = rules.row_bytes(plan.records, plan.dimension)
        if self.empty:
            return
        q, shots, value = plan.dimension, self.plan.shots, self._dtype.itemsize
        blocks = -(-len(plan.random) // _FILL_BLOCK)
        self.pairs = max(self.pairs, shots // 64 * blocks)
        # The bytes of a column for a tile. A tile has a multiple of 64 shots.
        self._column = shots // 8 if q == 2 else shots * value
        self._columns = self._many_columns()
        self._column_bytes = self._column * self._columns
        names = ("sdim_record_bits", "sdim_record_bit_rows") if q == 2 else ("sdim_record_values", "sdim_record_value_rows")
        with self.gpu.current():
            self._own = [self.gpu.kernel("records", name) for name in (self._FILLS, *names)]
            copy = self._memory.copy_of
            r = plan.relations
            self._record_args = RecordArgs(
                parts=copy(r.parts), many_parts=len(r.parts), ends=copy(r.ends), own=copy(r.own), constants=copy(r.constants),
                terms=copy(r.terms), factors=copy(r.factors), random=copy(plan.random), fills=len(plan.random),
                start=int(key[0]), gamma=int(key[1]), stream=rules.MAGIC_STREAM, q=q, nprime=self._args.nprime, value_bytes=value,
                fill_words=plan.noise.fill_words, records=plan.records, stride=self._stride)
        self._fill_items = rules.LANES * blocks

    def _many_columns(self) -> int:
        return self.records.noise.width

    def _draws(self) -> bool:
        return self.records.records > 0

    def _draw(self, piece, first: int, tiles: int, rows: int | None = None) -> None:
        plan, shots, two = self.records, tiles * self.plan.shots, self.records.dimension == 2
        column, levels = tiles * self._column, plan.relations.levels
        self._draw_events(piece, first, tiles, piece.columns, column * self._columns, (1, shots) if two else (self._dtype.itemsize, column))
        args = RecordArgs.from_buffer_copy(self._record_args)
        args.made, args.column = piece.columns, column
        args.groups, args.first_group = shots // 64, first * self.plan.shots // 64
        args.rows = piece.rows if rows is None else rows
        fills, sums, turn = self._own
        self._draw_fills(piece, fills, args, first, tiles)
        for begin, end in zip(levels[:-1].tolist(), levels[1:].tolist()):
            args.first, args.items = begin, (end - begin) * (args.groups if two else shots // _VALUE_SHOTS)
            _gpu.launch(self.gpu, sums, args, piece.stream)
        args.items = (shots // 32 if two else shots) * -(-plan.records // _ROW_RECORDS)
        _gpu.launch(self.gpu, turn, args, piece.stream)


    def _draw_fills(self, piece, kernel, args, first: int, tiles: int) -> None:
        args.items = self._fill_items * args.groups
        _gpu.launch(self.gpu, kernel, args, piece.stream)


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
    A circuit whose relations are too long, so that its records are frames with fills. In `records` a relation gives the sum of
    the fills that reach a record. The fills have columns of their own after those of the records, and `random` has for each fill
    of the blocks `fill_blocks` 0 or 1 plus its column. The rest is what the CPU needs for the first row.
    """

    records: GpuRecordPlan
    fill_blocks: np.ndarray
    fills: int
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
    if not isprime(q):
        raise ValueError("a GPU cannot draw the records of this circuit: its dimension is not a prime")
    if not hasattr(forward, "_zero_records"):
        raise ValueError("a GPU cannot draw the records of this circuit: this version of sdim has no frames with fills of records")
    noise = arrays_of(forward.plan_of(circuits, n, q, use_native=False, records=True))
    if noise.constants >= 0:
        raise AssertionError("the frames of records have constants")
    frames = forward.plan_of(circuits, n, q, records=True)
    reference, deterministic = forward._zero_records(circuits, frames, PendingIdentity(n, q))
    # From the records of each fill to the fills of each record.
    fills = np.flatnonzero(noise.fill_rows)
    rows = noise.fill_rows.reshape(-1)[fills].astype(np.int64) - 1
    sizes = noise.entries[rows + 1] - noise.entries[rows]
    entry = noise.entry[folds.ranges(noise.entries[rows], sizes)].astype(np.uint64)
    low = np.uint64(MASK_BITS if q == 2 else 32)
    record = (entry >> low if q == 2 else entry & np.uint64(0xFFFFFFFF)).astype(np.int64)
    order = np.argsort(record, kind="stable")
    terms = (noise.width + np.repeat(np.arange(len(fills)), sizes)[order]).astype(np.uint32)
    factors = np.ones(len(order), np.uint32) if q == 2 else (entry[order] >> low).astype(np.uint32)
    ends = np.concatenate([[0], np.cumsum(np.bincount(record, minlength=noise.width))]).astype(np.int64)
    relations = Relations(np.array([[0, 0, max(1, noise.width), 0]], np.int64), ends, np.arange(noise.width, dtype=np.uint32),
                          np.asarray(reference, np.uint32), terms, factors, np.array([0, noise.width], np.int64))
    columns = np.zeros(noise.fill_rows.size, np.uint32)
    columns[fills] = noise.width + 1 + np.arange(len(fills))
    blocks = len(noise.blocks) + noise.fill_blocks
    noise = with_rounds(noise._replace(fill_blocks=noise.fill_blocks[:0], fill_rows=noise.fill_rows[:0]))
    return DensePlan(GpuRecordPlan(q, noise.width, noise, relations, noise.width, columns), blocks, len(fills), circuits, frames, reference,
                     deterministic)


class DenseTiles(RecordTiles):
    """The records of a `DensePlan`. The first shot of a seed gets what makes its random records the fills of the relations."""

    _FILLS = "sdim_record_frame_fills"

    def __init__(self, plan: DensePlan, seed, gpu: _gpu.Device | None = None):
        self.dense, self._first = plan, None
        super().__init__(plan.records, _stream_key(seed), gpu)
        if self.empty:
            return
        q, frames = self.records.dimension, plan.frames
        row = np.zeros((1, frames.widths[0]), np.int64)
        forward.ForwardShots(frames, seed, 1).fill((0, 1), (row, row[:, :0]), False)
        row = (row + plan.reference) % q
        first = row[0].copy()
        forward._first_row(None, plan.circuits, frames, PendingIdentity(frames.n, q), seed, plan.reference, plan.deterministic)(first, False)
        change = (first - row[0]) % q
        column = np.flatnonzero(change)
        with self.gpu.current():
            args = self._record_args
            args.fill_blocks = self._memory.copy_of(plan.fill_blocks)
            args.stream, args.tile_pairs, args.tile_groups = rules.FRAME_STREAM, self.plan.pairs, self.plan.shots // 64
            if len(column):
                self._kernels["sdim_frame_constants"] = self.gpu.kernel("frames", "sdim_frame_constants")
                self._first = EventArgs.from_buffer_copy(self._args)
                self._first.entries = self._memory.copy_of(np.array([0, len(column)], np.int64))
                self._first.entry = self._memory.copy_of(_packed(column, change[column], q))
                self._first.wide, self._first.parts = 1, 0
                self._first.first_block, self._first.items = 0, 1

    def _many_columns(self) -> int:
        return self.records.records + self.dense.fills

    def _draw_fills(self, piece, kernel, args, first: int, tiles: int) -> None:
        args.first_tile, args.items = first, rules.LANES * len(self.dense.fill_blocks) * tiles
        _gpu.launch(self.gpu, kernel, args, piece.stream)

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
        GpuStream.__init__(self, DenseTiles(plan, seed, gpu), (plan.records.records, 0))
