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
from . import _backend, _gpu
from . import _gpu_events as events
from . import _gpu_folds as folds
from . import _gpu_frames as frames
from . import _measurement_records as records
from . import _poisson_plan as rules
from ._gpu_events import EventArgs, EventTiles, GpuStream
from ._gpu_frames import FramePlan, _packed, arrays_of, with_columns, with_rounds
from ._poisson_build import MASK_BITS
from ._primes import isprime
from ._tasks import _stream_key
from .circuit import Circuit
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


def _one_level(ends, rows, coefs, constants, width):
    """Resolve short deterministic bit relations before upload, or decline an expensive expansion."""
    if not 0 < width <= 256 or len(constants) != width or len(rows) > 8 * width:
        return None
    if (len(ends) != width + 1 or ends[0] or ends[-1] != len(rows) or len(coefs) != len(rows)
            or np.any(np.diff(ends) <= 0) or np.any(coefs != 1) or np.any(rows < 0) or np.any(rows >= width)):
        return None
    # A bit per original noise column and one more for the constant. Record
    # numbers need not be in order, but every dependency must be resolved.
    ends, rows = ends.tolist(), rows.tolist()
    values, depths = [0] * width, [0] * width
    owners = []
    reads = 0
    for i, value in enumerate(constants.tolist()):
        start, end = ends[i], ends[i + 1] - 1
        own = rows[end]
        if values[own] or value not in (0, 1):
            return None
        mask, depth = (1 << own) | (int(value) << width), 1
        for at in range(start, end):
            term = rows[at]
            if not values[term]:
                return None
            mask ^= values[term]
            depth = max(depth, depths[term] + 1)
        if mask.bit_count() > 24:
            return None
        values[own], depths[own] = mask, depth
        owners.append(own)
        reads |= mask ^ (1 << own)
    changed = [i for i, mask in enumerate(values) if mask != 1 << i]
    if changed and (max(depths) < 4 or sum(values[i].bit_count() for i in changed) > 16 * width):
        return None
    # The sums run together. If one reads another sum's original noise,
    # put that noise after the output columns. Unchanged inputs need no
    # copy and a terminal sum can still update its own column in place.
    where, size = list(range(width)), width
    for i in changed:
        if (reads >> i) & 1:
            where[i] = size
            size += 1
    terms, offsets, bits = [], [0], []
    for i in changed:
        mask = values[i] & ((1 << width) - 1)
        while mask:
            bit = mask & -mask
            column = where[bit.bit_length() - 1]
            if column != i:
                terms.append(column)
            mask ^= bit
        offsets.append(len(terms))
        bits.append(values[i] >> width)
    # All dependencies are gone. A single part with no moving terms
    # avoids searching these bounded expressions for periods again.
    n = len(changed)
    parts = np.array([[0, 0, n, 0]], np.int64) if n else np.empty((0, 4), np.int64)
    given = Relations(parts, np.asarray(offsets, np.int64), np.asarray(changed, np.uint32),
                      np.asarray(bits, np.uint32), np.asarray(terms, np.uint32), np.zeros(len(terms), np.uint32),
                      np.asarray([0, n] if n else [0], np.int64))
    return np.asarray([where[i] for i in owners], dtype=np.int64), size, given


_ROUND_BUILDER = with_rounds
_ROUND_BYTES = 4096


def _small_noise(mapped: FramePlan) -> FramePlan:
    """Leave a short one-level plan in the kernel's original source order."""
    # Only these three arrays can shrink when looking for repeated rounds.
    # A reduction of at most one page cannot pay for a full period search
    # at construction. No count, source order or random index changes.
    if (with_rounds is _ROUND_BUILDER and type(mapped) is FramePlan and mapped.dimension == 2
            and mapped.parts is None and mapped.block_parts is None
            and mapped.constants < 0 and not mapped.fill_rows.size
            and sum(max(8, a.nbytes) for a in (mapped.entries, mapped.entry, mapped.choice)) <= _ROUND_BYTES):
        return mapped
    return with_rounds(mapped)


def _record_readers():
    return (records.plan_of, forward._read_operations, forward._store_fields, forward._Kinds,
            forward._Kinds.__init__, forward.operations_of, forward._can_change,
            forward._fields, getattr(forward._OperationStore, "block_arrays", None),
            forward._Kinds.noise, forward._Kinds.add, forward._Kinds.note, forward._Kinds.factor,
            forward.kind_of, forward._uniform_kind, forward._plain_rate, forward.refuse,
            forward._TABLE_SIZE, forward._digits, forward.rules.tile_shots, forward.rules.block_sources,
            forward.ForwardPlan.__init__, forward.ForwardPlan._make_table,
            forward.ForwardPlan, forward.ForwardPlan.make_table, forward.ForwardPlan.kernel_arrays,
            frames._packed, frames._limbs, frames._set_counts, folds.ranges,
            arrays_of, with_columns, with_rounds)


_RECORD_READERS = _record_readers()


def _record_masks(plan):
    """Reuse a prepared plain qubit block instead of reading its gates a second time."""
    noise = plan.noise
    if (type(plan) is not records.RecordPlan or type(noise) is not forward.ForwardPlan
            or type(noise.native) is not forward._native_class() or noise.n_blocks != 1
            or noise.widths != (plan.columns, 0) or not 0 < plan.columns <= 256 or noise.q != 2
            or not np.little_endian or MASK_BITS != 4):
        return None
    if forward._Kinds is not _RECORD_READERS[3] or any(a is not b for a, b in zip(_record_readers(), _RECORD_READERS)):
        return None
    make = getattr(noise.native, "_gpu_record_masks", None)
    prepared = make() if make is not None else None
    if prepared is None:
        return None
    rank, phase, count, wide, low, middle, high, data = prepared
    if 24 + 8 * count + len(data) > _ROUND_BYTES or count * wide > frames._MOST_ENTRIES:
        return None
    from ._poisson_build import B_CELL, B_KIND, B_MANY, B_RANK, B_WIDTH, BLOCK_FIELDS
    from ._poisson_rates import FIXED, SPAN

    # Use the original count builder with the exact fixed-point mean.
    blocks = np.zeros((1, BLOCK_FIELDS), np.int64)
    blocks[0, B_KIND] = FIXED if rank == 1 else SPAN
    blocks[0, B_CELL] = -1
    blocks[0, B_MANY] = count
    blocks[0, B_RANK] = rank
    blocks[0, B_WIDTH] = wide
    rate, rem = divmod(low | middle << 64 | high << 128, noise.shots)
    if rem or not rate:
        return None
    counts, guide = frames._set_counts(blocks, np.array([frames._limbs(rate)], np.uint64), noise.shots)
    entry = np.frombuffer(data, np.uint32).copy()
    ends = np.array([0, len(entry), len(entry)], np.int64)
    kinds = np.array([[0, int(phase), 0, 0, 0, 0]], np.int64)
    return FramePlan(2, plan.columns, noise.shots, blocks, np.empty(0, np.uint64), counts, guide,
                     ends, entry, np.zeros(count, np.int64), kinds, np.empty(0, np.uint64), noise.pairs,
                     np.empty(0, np.int64), np.zeros((0, 1024), np.uint32), -1, noise.fill_width, plan.columns)


def _noise_table(plan, circuits, n, q, small=False):
    noise = plan.noise
    if noise.native is not None:
        if small and type(circuits) is list and len(circuits) == 1 and type(circuits[0]) is Circuit:
            table = _record_masks(plan)
            if table is not None:
                forward.refuse(circuits, "The frame event stream")
                return table
        *relations, constants = plan.relations
        kinds = forward._Kinds(q)
        arrays = forward._read_operations(circuits, n, q, kinds, True, False)
        counts = np.bincount(arrays[2][4::5], minlength=len(kinds.kinds)).tolist()
        noise = forward.ForwardPlan(n, q, None, (*arrays[:3], *relations, len(constants)), kinds, counts)
    return arrays_of(noise)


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
    if q == 2 and not reset_columns and plan.columns == width and not len(random):
        single = _one_level(ends, rows, coefs, constants, width)
        if single is not None:
            columns, width, sums = single
            table = _noise_table(plan, circuits, n, q, small=True)
            mapped = _small_noise(with_columns(table, columns, width))
            return GpuRecordPlan(q, plan.columns, mapped, sums, int(sums.levels[-1]), random.astype(np.uint32))
    table = _noise_table(plan, circuits, n, q)
    noise = with_rounds(with_columns(table, np.asarray(rows)[np.asarray(ends)[1:] - 1], width))
    return GpuRecordPlan(q, plan.columns, noise, fold(ends, rows, coefs, constants, q), len(constants),
                         random.astype(np.uint32))


_TABLE_INPUTS = _gpu.Memory, _gpu.Memory.copy_of, _gpu.Memory.room, np.ascontiguousarray
_TABLE_LIMIT = 1 << 20


def _upload_table(memory, columns):
    """One bounded transfer of read-only plan columns, or None to copy them individually."""
    if (type(memory) is not _TABLE_INPUTS[0] or type(memory).copy_of is not _TABLE_INPUTS[1]
            or type(memory).room is not _TABLE_INPUTS[2] or np.ascontiguousarray is not _TABLE_INPUTS[3]
            or "copy_of" in vars(memory) or "room" in vars(memory) or not columns):
        return None
    if any(type(a) is not np.ndarray or a.dtype.kind not in "iu" or a.itemsize not in (4, 8)
           or not a.dtype.isnative or not a.flags.c_contiguous for a in columns.values()):
        return None
    # Put the 8-byte columns first so every pointer is naturally aligned.
    # Reserve exactly the bytes of the separate calls, even for empty arrays.
    offsets, size = {}, 0
    views = {name: memoryview(a) for name, a in columns.items()}
    for name, a in sorted(views.items(), key=lambda pair: -pair[1].itemsize):
        offsets[name] = size
        size += max(8, a.nbytes)
    if size > _TABLE_LIMIT:
        return None
    try:
        data = bytearray(size)
    except MemoryError:
        return None
    out = memoryview(data)
    for name, start in offsets.items():
        a = views[name]
        if a.nbytes:
            out[start:start + a.nbytes] = a.cast("B")
    try:
        base = memory.room(size)
    except _gpu.GpuMemoryError:
        # Separate allocations may still fit a fragmented device.
        return None
    # A failed transfer is an error. Retrying it could conceal the cause.
    memory.gpu.driver.cuMemcpyHtoD_v2(base, ctypes.addressof(ctypes.c_ubyte.from_buffer(data)), size)
    return {name: base + offset for name, offset in offsets.items()}


class _RecordPiece:
    """One full transfer with a single page-locked host allocation."""

    # Only eligible when no launch uses a first-event table.
    seen = seen_at = seen_bytes = 0

    def __init__(self, memory, rows: int, columns: int, counts: int):
        self.stream = memory.stream()
        self.size = rows
        # Whole record tiles are multiples of 64 shots. Columns and rows
        # therefore end on 8-byte boundaries, even with one output bit.
        self.columns = memory.room(columns + rows + counts)
        self.rows = self.columns + columns
        self.number = self.rows + rows
        self.host = memory.pinned(rows)


_PIN_HOST = _gpu.Memory.pinned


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
            r = plan.relations
            inputs = dict(parts=r.parts, ends=r.ends, own=r.own, constants=r.constants,
                          terms=r.terms, factors=r.factors, random=plan.random)
            self._record_args = RecordArgs(
                **self._upload(inputs), many_parts=len(r.parts), fills=len(plan.random),
                start=int(key[0]), gamma=int(key[1]), stream=rules.MAGIC_STREAM, q=q, nprime=self._args.nprime, value_bytes=value,
                fill_words=plan.noise.fill_words, records=plan.records, stride=self._stride)
        self._fill_items = rules.LANES * blocks

    def _upload(self, columns: dict) -> dict:
        if type(self) is RecordTiles:
            table = _upload_table(self._memory, columns)
            if table is not None:
                return table
        return super()._upload(columns)

    _SINGLE_COPY_BYTES = 4 << 20

    def _make_pieces(self, tiles: int) -> int:
        """Use one allocation for a whole request where no transfers can overlap."""
        self.check()
        rows = tiles * self.plan.shots * self._stride
        fits = (type(self) is RecordTiles and not self._slots and 0 < tiles <= self.piece_tiles
                and 0 < rows <= self._SINGLE_COPY_BYTES and self._column_bytes > 0)
        if self._pieces is not None:
            capacity, _, pieces = self._pieces
            if len(pieces) != 1:
                return super()._make_pieces(tiles)
            if fits and capacity >= tiles:
                return tiles
            self.drop_pieces()
        if (fits and _gpu.Memory is _TABLE_INPUTS[0] and _gpu.Memory.room is _TABLE_INPUTS[2]
                and _gpu.Memory.pinned is _PIN_HOST):
            columns = tiles * self._column_bytes
            counts = max(8, 4 * tiles * len(self.plan.blocks))
            if (not ((columns | rows) & 7) and columns + rows + counts <=
                    min(events._PIECE_BYTES, self.gpu.free_memory() // events._PIECE_PART)):
                memory = _gpu.Memory(self.gpu)
                try:
                    piece = _RecordPiece(memory, rows, columns, counts)
                except MemoryError:
                    # The separate allocations may fit a fragmented device.
                    memory.close()
                except BaseException:
                    memory.close()
                    raise
                else:
                    self._pieces = tiles, memory, [piece]
                    return tiles
        return super()._make_pieces(tiles)

    def _run_pieces(self, pieces, tiles: int, n_tiles: int, start, finish) -> None:
        # EventTiles.run still drains all streams on errors and interrupts.
        if len(pieces) == 1 and tiles == n_tiles:
            piece = pieces[0]
            start(piece, 0, tiles)
            self.gpu.driver.cuStreamSynchronize(piece.stream)
            finish(piece, 0, tiles)
        else:
            super()._run_pieces(pieces, tiles, n_tiles, start, finish)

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

    def _write(self, rows, det, obs, bit_packed: bool, around: bool) -> None:
        # The packed record kernel already writes whole rows, with no
        # observable plane. Always copy out of the reusable pinned buffer.
        if (bit_packed is True and not around and self.tiles.plan.dimension == 2 and not self.columns[1]
                and type(rows) is np.ndarray and type(det) is np.ndarray and type(obs) is np.ndarray
                and rows.ndim == 2 and rows.dtype == det.dtype == obs.dtype == np.uint8
                and rows.flags.c_contiguous and det.flags.c_contiguous and obs.flags.c_contiguous
                and det.flags.writeable and obs.flags.writeable and det.shape == rows.shape
                and obs.shape == (len(rows), 0)):
            width, stride = int(self.columns[0]), rows.shape[1]
            if 0 < width <= 512 and stride == (width + 7) // 8:
                # The native writer validates SDIM_NATIVE_ISA on its first call.
                if _backend._native() is not None:
                    _backend.native_isa()
                if width % 8 and stride in (1, 2, 4, 8):
                    word = np.dtype(f"<u{stride}")
                    np.bitwise_and(rows.view(word), word.type((1 << width) - 1), out=det.view(word))
                else:
                    det[...] = rows
                    if width % 8:
                        det[:, -1] &= (1 << (width % 8)) - 1
                return
        super()._write(rows, det, obs, bit_packed, around)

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
