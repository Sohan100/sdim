"""
The event sampler of error models on a GPU, with the bytes of `EventStream`. Internal: nothing in sdim calls it yet.

The kernels are in native/src/gpu/events.cpp. `docs/design/gpu.md` has the plan and `docs/design/noise-events.md` the rules
that fix every bit.
"""

from __future__ import annotations

import ctypes
import functools
import operator
import threading

import numpy as np

from . import _backend, _gpu
from . import _poisson_kernel as kernel
from . import _poisson_plan as rules
from ._gpu_results import Results
from ._lazy_jit import thread_count
from ._locks import alone_under_lock
from ._poisson_build import B_EVERY, B_KIND, B_ROOM, B_WIDTH, EventPlan, build_plan
from ._poisson_rates import ONCE
from ._tasks import _run_tasks

# A piece has at most this many bytes of rows and of its other arrays, and at most this part of the free memory.
_PIECE_BYTES, _PIECE_PART = 1 << 28, 8
# Pieces that are on their way at the same time: one is drawn while the rows of the other are used.
_PIECES = 2


class EventArgs(ctypes.Structure):
    """EventArgs of native/src/gpu/events.hpp. Every field has 8 bytes."""

    _fields_ = [(name, ctypes.c_uint64) for name in (
        "items first_block blocks cells counts guide entries entry choice choices factors number seen seen_at rows wide "
        "first_tile tiles all_blocks shots shot_step column_step start gamma stream q nprime per_word value_bytes "
        "parts block_parts").split()]


def _steps(plan, first_events: str) -> list:
    """
    The launches after the counts, as (kernel, first block, blocks): neighbours that take the same kernel. `first_events` is
    the kernel for the sources of kind ONCE.
    """
    names = []
    for b in plan.blocks:
        if plan.dimension == 2 and b[B_WIDTH]:
            names.append("sdim_event_masks")
        elif b[B_KIND] == ONCE:
            names.append(first_events if b[B_EVERY] else "sdim_event_firsts")
        else:
            names.append("sdim_event_lists")
    steps = []
    for b, name in enumerate(names):
        if steps and steps[-1][0] == name:
            steps[-1][2] += 1
        else:
            steps.append([name, b, 1])
    # The table of first events is read by the launch after the one that fills it.
    return [step for name, first, n in steps
            for step in ([(name, first, n), (first_events, first, n)] if name == "sdim_event_firsts" else [(name, first, n)])]


class _Piece:
    """The arrays of one piece, on the GPU and on the host."""

    def __init__(self, memory: _gpu.Memory, tiles: int, tile_bytes: int, blocks: int, slots: int, columns: int = 0):
        self.stream = memory.stream()
        self.size = -(-tiles * tile_bytes // 4) * 4
        self.rows = memory.room(self.size)
        self.number = memory.room(4 * tiles * blocks)
        self.seen_bytes = 8 * tiles * slots
        self.seen = memory.room(self.seen_bytes)
        self.host = None
        self.columns = memory.room(columns) if columns else 0


def _close_failed_upload(init):
    """Do not let a retained constructor traceback hold an incomplete upload."""
    @functools.wraps(init)
    def call(self, *args, **kwargs):
        try:
            return init(self, *args, **kwargs)
        except BaseException:
            # The base and derived constructors upload into the same owner.
            memory = getattr(self, "_memory", None)
            if memory is not None:
                self._memory = None
                memory.close()
            raise
    return call


class EventTiles:
    """The tiles of a plan with count tables and a key, on one GPU. One thread at a time."""

    _FIRST_EVENTS = "sdim_event_lists"      # the kernel that adds what first events reach
    _MODULE = "events"                      # that has it

    @_close_failed_upload
    def __init__(self, plan, key: tuple, stream: int = rules.DEM_STREAM, gpu: _gpu.Device | None = None):
        gpu = _gpu.device() if gpu is None else gpu
        q = plan.dimension
        self.gpu, self.plan = gpu, plan
        self._dtype = np.dtype(f"u{1 if q == 2 else rules.value_bytes(q)}")
        self._stride = rules.row_bytes(plan.width, q)       # in bytes
        # The most tiles of a piece, on top of the limits of the memory. The rows do not depend on it.
        self.piece_tiles = rules.MAX_PAIRS
        self._pieces: tuple | None = None
        self.closed = False
        self._memory: _gpu.Memory | None = None
        self._steps = _steps(plan, self._FIRST_EVENTS)
        # What a subclass needs on the GPU for a tile, on top of its rows.
        self._column_bytes = 0
        # The pair numbers of a tile. Those of a circuit have more than its blocks of events.
        self.pairs = getattr(plan, "pairs", len(plan.blocks))
        # Whether every row is zero.
        self.empty = not self._stride or not self._draws()
        if self.empty:
            return
        if len(plan.blocks) and not plan.guide.size:
            raise ValueError("a GPU needs a plan with its count tables")
        # The slots of a table of first events: a power of two, and twice the most events that the block can have.
        many = np.array([1 << (2 * int(b[B_ROOM])).bit_length() if b[B_KIND] == ONCE and not b[B_EVERY] else 0
                         for b in plan.blocks], dtype=np.uint64)
        self._slots = int(many.sum())
        self._slot_sizes = many
        with gpu.current():
            self._kernels = {name: gpu.kernel(self._MODULE if name == self._FIRST_EVENTS else "events", name)
                             for name in ("sdim_event_counts", *(s[0] for s in self._steps))}
            self._memory = _gpu.Memory(gpu)
            copy = self._memory.copy_of
            self._args = EventArgs(
                blocks=copy(plan.blocks), cells=copy(plan.cells), counts=copy(plan.counts), guide=copy(plan.guide),
                entries=copy(plan.entries), entry=copy(plan.entry), choice=copy(plan.choice), choices=copy(plan.choices),
                factors=copy(plan.factors), wide=plan.entry.dtype.itemsize == 8, all_blocks=self.pairs,
                shots=plan.shots, shot_step=self._stride * (8 if q == 2 else 1),
                column_step=1 if q == 2 else self._dtype.itemsize, start=int(key[0]), gamma=int(key[1]), stream=stream, q=q,
                nprime=(-pow(q, -1, 1 << 32)) % (1 << 32) if q % 2 else 0, per_word=rules.values_per_word(q),
                value_bytes=self._dtype.itemsize)

            if getattr(plan, "parts", None) is not None:
                self._args.parts, self._args.block_parts = copy(plan.parts), copy(plan.block_parts)

    def _draws(self) -> bool:
        return len(self.plan.blocks) > 0

    def close(self) -> None:
        """Gives the memory of the GPU back, which also happens when the object goes away. Later draws raise ValueError."""
        self.closed = True
        try:
            self.drop_pieces()
        finally:
            if self._memory is not None:
                self._memory.close()

    def check(self) -> None:
        if self.closed:
            raise ValueError("this stream was closed")

    def drop_pieces(self) -> None:
        # Ctrl+C can come out of `close`, and nothing may use the pieces then.
        held, self._pieces = self._pieces, None
        if held is not None:
            held[1].close()

    def _make_pieces(self, tiles: int, *, copy_rows: bool = False) -> int:
        """The arrays for pieces of up to `tiles` tiles, or fewer if the memory is short. Returns the tiles of a piece."""
        self.check()
        tile_bytes, blocks = self.plan.shots * self._stride, len(self.plan.blocks)
        each = tile_bytes + 4 * blocks + 8 * self._slots + self._column_bytes
        tiles = min(tiles, self.piece_tiles)
        # Only each() copies whole rows to the host. On the first such call,
        # size the pinned arrays for this request and keep the usual fallback.
        if copy_rows and self._pieces is not None and self._pieces[2][0].host is None:
            self.drop_pieces()
        if self._pieces is not None and self._pieces[0] >= tiles:
            return min(tiles, self._pieces[0])
        if self._pieces is not None:
            if self._pieces[0] * 2 * each > _PIECE_BYTES:
                return self._pieces[0]
            self.drop_pieces()
        tiles = max(1, min(tiles, min(_PIECE_BYTES, self.gpu.free_memory() // _PIECE_PART) // each))
        while True:
            memory = _gpu.Memory(self.gpu)
            try:
                pieces = [_Piece(memory, tiles, tile_bytes, blocks, self._slots, tiles * self._column_bytes) for _ in range(_PIECES)]
                for piece in pieces:
                    if copy_rows:
                        piece.host = memory.pinned(piece.size)
                    first = (np.cumsum(self._slot_sizes, dtype=np.uint64) - self._slot_sizes) * np.uint64(tiles)
                    piece.seen_at = memory.copy_of(np.stack([first, self._slot_sizes], axis=1))
                self._pieces = tiles, memory, pieces
                return tiles
            except BaseException as error:
                # An exception can keep this frame alive. Free only unpublished pieces.
                if self._pieces is not None:
                    raise
                memory.close()
                if not isinstance(error, _gpu.GpuMemoryError):
                    raise
                if tiles == 1:
                    raise _gpu.GpuMemoryError(f"room for {_PIECES} tiles of {each} bytes does not fit in the memory of {self.gpu!r}: {error}") from None
                tiles //= 2

    def _start(self, piece: _Piece, first: int, tiles: int) -> None:
        """Puts the draw of some tiles and the copy of their rows on the stream of a piece."""
        self._draw(piece, first, tiles)
        size = tiles * self.plan.shots * self._stride
        self.gpu.driver.cuMemcpyDtoHAsync_v2(piece.host.ctypes.data, piece.rows, size, piece.stream)

    def _draw(self, piece: _Piece, first: int, tiles: int, rows: int | None = None) -> None:
        """Puts the draw of some tiles on the stream of a piece, into its rows or to another address."""
        self._draw_events(piece, first, tiles, piece.rows if rows is None else rows, tiles * self.plan.shots * self._stride)

    def _draw_events(self, piece: _Piece, first: int, tiles: int, rows: int, size: int, steps: tuple | None = None) -> None:
        """
        Clears `size` bytes at the address `rows` and adds what the events reach. `steps` are the steps from a shot to the next
        one and from a column to the next one, if these are not whole rows (native/src/gpu/events.hpp).
        """
        gpu = self.gpu
        driver = gpu.driver
        driver.cuMemsetD8Async(rows, 0, -(-size // 4) * 4, piece.stream)
        if piece.seen_bytes:
            driver.cuMemsetD8Async(piece.seen, 0xFF, piece.seen_bytes, piece.stream)
        args = EventArgs.from_buffer_copy(self._args)
        args.number, args.seen, args.seen_at, args.rows = piece.number, piece.seen, piece.seen_at, rows
        args.first_tile, args.tiles = first, tiles
        if steps is not None:
            args.shot_step, args.column_step = steps
        for name, block, blocks in [("sdim_event_counts", 0, 0), *self._steps]:
            args.first_block = block
            args.items = tiles * (blocks * rules.LANES or len(self.plan.blocks))
            _gpu.launch(gpu, self._kernels[name], args, piece.stream)

    def each(self, first: int, n_tiles: int, use) -> None:
        """
        use(at, rows) for the tiles first .. first + n_tiles - 1 in order: `at` is the number of the first shot of `rows`
        in the call, and `rows` are packed rows that hold until `use` returns.
        """
        shots = self.plan.shots

        def finish(piece, at, now):
            use(at * shots, piece.host[:now * shots * self._stride].view(self._dtype).reshape(now * shots, -1))

        self.run(first, n_tiles, lambda piece, at, now: self._start(piece, first + at, now), finish, copy_rows=True)

    def run(self, first: int, n_tiles: int, start, finish, *, copy_rows: bool = False) -> None:
        """
        Cuts tiles into pieces. start(piece, at, now) puts the work for the tiles first + at .. first + at + now - 1 on the
        stream of a piece, and finish(piece, at, now) runs in order when that work is done.
        """
        with self.gpu.current():
            tiles = self._make_pieces(n_tiles, copy_rows=True) if copy_rows else self._make_pieces(n_tiles)
            pieces = self._pieces[2]
            waits = _gpu.waits(self.gpu, [piece.stream for piece in pieces])
            try:
                # Not a loop here: Ctrl+C at the jump back to its start would skip the `finally` in Python 3.13.
                self._run_pieces(pieces, tiles, n_tiles, start, finish)
            finally:
                # After an error or Ctrl+C the arrays are free again only when the GPU is done with them.
                _gpu.drain(waits)

    def _run_pieces(self, pieces: list, tiles: int, n_tiles: int, start, finish) -> None:
        started = 0
        waiting: list = []
        while started < n_tiles or waiting:
            while started < n_tiles and len(waiting) < len(pieces):
                now = min(tiles, n_tiles - started)
                piece = pieces[started // tiles % len(pieces)]
                waiting.append((piece, started, now))
                start(piece, started, now)
                started += now
            self.gpu.driver.cuStreamSynchronize(waiting[0][0].stream)
            finish(*waiting[0])
            del waiting[0]

    def tiles(self, first: int, n_tiles: int) -> np.ndarray:
        """The rows of `EventStream.tiles`."""
        first, n_tiles = operator.index(first), operator.index(n_tiles)
        if first < 0 or n_tiles < 0 or (first + n_tiles) * max(1, self.pairs) > rules.MAX_PAIRS:
            raise ValueError(f"Cannot draw {n_tiles} tiles from tile {first} on.")
        shape = n_tiles * self.plan.shots, self._stride // self._dtype.itemsize
        if not n_tiles or self.empty:
            return np.zeros(shape, dtype=self._dtype)
        out = np.empty(shape, dtype=self._dtype)

        def use(at, rows):
            out[at:at + len(rows)] = rows

        self.each(first, n_tiles, use)
        return out


class GpuStream:
    """The shots of an `EventTiles` in order. One thread at a time draws, and a call that raises leaves the stream as it was."""

    def __init__(self, tiles: EventTiles, columns: tuple):
        self.tiles, self.columns = tiles, columns
        self.results = Results(tiles, *columns)
        self._lock = threading.RLock()
        self._next = 0

    def _arrays(self, first: int, shots: int, dtype, bit_packed: bool) -> tuple:
        """The shots first .. first + shots - 1 as two arrays, with tiles from the GPU also where the call cuts them."""
        size = self.tiles.plan.shots
        nd, no = ((n + 7) // 8 if bit_packed else n for n in self.columns)
        det, warm = _backend.output_empty_warm((shots, nd), dtype)
        obs = _backend.output_empty((shots, no), dtype)
        around = warm and _backend.streams(det.strides[0], det.nbytes)
        begin = first // size
        lead = first - begin * size

        def use(at, rows):
            lo = max(lead - at, 0)
            rows = rows[lo:lead + shots - at]
            to = slice(at + lo - lead, at + lo - lead + len(rows))
            self._write(rows, det[to], obs[to], bit_packed, around)

        if self.tiles.empty:
            det[...], obs[...] = 0, 0
        elif shots:
            self.tiles.each(begin, -(-(first + shots) // size) - begin, use)
        return det, obs

    def sample(self, shots: int, dtype=np.int64, bit_packed: bool = False) -> tuple:
        """The next `shots` rows as two arrays, the detectors and the observables, as `EventStream.sample` gives them."""
        dtype = np.dtype(np.uint8 if bit_packed else dtype)
        return self._taken(shots, lambda first, n: self._arrays(first, n, dtype, bit_packed))

    def _taken(self, shots: int, draw):
        """draw(first, shots) for the next shots of the stream, which moves on only when that has succeeded."""
        shots = kernel._checked_shots(shots)
        return alone_under_lock(self._lock, self._take, shots, draw)

    def _take(self, shots: int, draw):
        self.tiles.check()
        if -(-(self._next + shots) // self.tiles.plan.shots) * max(1, self.tiles.pairs) > rules.MAX_PAIRS:
            raise ValueError("the stream of this seed has no more shots")
        out = draw(self._next, shots)
        self._next += shots
        return out

    def on_gpu(self, shots: int):
        """The packed rows of the next shots as a `GpuRows`, which stay on the GPU."""
        return self._taken(shots, self.results.rows)

    def packed(self, shots: int) -> np.ndarray:
        """`EventStream.packed`."""
        return self._taken(shots, self.results.packed)

    def totals(self, shots: int) -> tuple:
        """In how many of the next shots each detector and each observable is not zero, as two arrays."""
        return self._taken(shots, self.results.totals)

    def observables(self, shots: int, drop=None) -> tuple:
        """
        The observables of the next shots in which no detector of `drop` is not zero, as packed bits at q = 2 and values
        otherwise, and the number of these shots. `drop` has a truth value for each detector.
        """
        return self._taken(shots, lambda first, n: self.results.observables(first, n, drop))

    def fired(self, shots: int) -> tuple:
        """The detectors that are not zero, by shot: offsets, detectors in rising order, and values, which are None at q = 2."""
        return self._taken(shots, self.results.fired)

    def _write(self, rows, det, obs, bit_packed: bool, around: bool) -> None:
        """Turns packed rows into the values of the caller, on as many threads as that is worth."""
        native, plan, item = _backend._native(), self.tiles.plan, rows.dtype.itemsize
        dtype, bits = det.dtype, plan.dimension == 2
        if (native is None or dtype.kind not in "biu" or not dtype.isnative
                or not bits and (bit_packed or dtype.kind == "b" or dtype.itemsize < item)):
            if bits:
                rows = np.unpackbits(rows, axis=1, count=sum(self.columns), bitorder="little")
            det_rows, obs_rows = rows[:, :self.columns[0]], rows[:, self.columns[0]:]
            for out, part in ((det, det_rows), (obs, obs_rows)):
                out[...] = np.packbits(part, axis=1, bitorder="little") if bit_packed else part
            return
        raw, isa = rows.view(np.uint8).reshape(len(rows), -1), _backend.native_isa()

        def task(lo, hi):
            native.write_event_rows(raw[lo:hi], 0 if bits else item, det[lo:hi], obs[lo:hi], *self.columns, bit_packed, around, isa)

        threads = max(1, min(thread_count(), int(kernel._BYTE_NS * (det.nbytes + obs.nbytes) / kernel._THREAD_NS)))
        # The parts meet at multiples of 64 rows.
        parts = max(1, min(4 * threads, len(rows) // 64)) if threads > 1 else 1
        edges = [len(rows) // 64 * i // parts * 64 for i in range(parts)] + [len(rows)]
        _run_tasks(lambda i: task(edges[i], edges[i + 1]), parts, threads)

    def close(self) -> None:
        """Gives the memory back after a call of another thread. Later calls raise ValueError, and rows from `on_gpu` stay."""
        alone_under_lock(self._lock, self._close)

    def _close(self) -> None:
        try:
            self.results.close()
        finally:
            self.tiles.close()


class GpuEventStream(GpuStream):
    """
    The shots of an `EventStream`, with its whole tiles from a GPU. For arrays the CPU draws a tile that a call takes in part,
    at its start or end, so a call without a whole tile does not use the GPU at all.
    """

    def __init__(self, dem, seed, gpu: _gpu.Device | None = None, stream: int = rules.DEM_STREAM, plan: EventPlan | None = None):
        if plan is not None:
            width = int(dem.num_detectors) + int(dem.num_observables)
            if plan.dimension != dem.dimension or plan.width != width:
                raise ValueError("the event plan dimension or width does not match the model")
            if (not 1 <= plan.dimension < 1 << 31 or (plan.dimension == 1 and len(plan.blocks))
                    or plan.shots != rules.tile_shots(width, plan.dimension)):
                raise ValueError("invalid event plan dimension or tile size")
        gpu = _gpu.device() if gpu is None else gpu
        # The numba kernel of the CPU reads count tables too, so both take one plan.
        plan = build_plan(dem) if plan is None else plan
        self._cpu = kernel.EventStream(dem, seed, stream, plan)
        key = self._cpu._start, self._cpu._gamma
        super().__init__(EventTiles(plan, key, stream, gpu), (dem.num_detectors, dem.num_observables))

    def _arrays(self, first: int, shots: int, dtype, bit_packed: bool) -> tuple:
        size, stop = self.tiles.plan.shots, first + shots
        begin, end = -(-first // size), stop // size
        if begin >= end or self.tiles.empty:
            return self._on_cpu(first, shots, dtype, bit_packed)
        nd, no = ((n + 7) // 8 if bit_packed else n for n in self.columns)
        det, warm = _backend.output_empty_warm((shots, nd), dtype)
        obs = _backend.output_empty((shots, no), dtype)
        head = begin * size - first
        around = warm and _backend.streams(det.strides[0], det.nbytes)

        def use(at, rows):
            to = slice(head + at, head + at + len(rows))
            self._write(rows, det[to], obs[to], bit_packed, around)

        self.tiles.each(begin, end - begin, use)
        for lo, hi in ((0, head), (end * size - first, shots)):
            if lo < hi:
                det[lo:hi], obs[lo:hi] = self._on_cpu(first + lo, hi - lo, dtype, bit_packed)
        return det, obs

    def _on_cpu(self, first: int, shots: int, dtype, bit_packed: bool) -> tuple:
        self._cpu._next = first
        return self._cpu.sample(shots, dtype, bit_packed)
