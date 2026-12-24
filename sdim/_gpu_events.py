"""
Whole tiles of the event sampler on a GPU, with the bytes of `EventStream.tiles`. Internal.

The kernels are in native/src/gpu/events.cpp. `docs/design/gpu.md` has the plan and `docs/design/noise-events.md` the rules
that fix every bit.
"""

from __future__ import annotations

import ctypes
import operator

import numpy as np

from . import _gpu
from . import _poisson_plan as rules
from ._poisson_build import B_EVERY, B_KIND, B_ROOM, B_WIDTH, EventPlan
from ._poisson_rates import ONCE

# A piece has at most this many bytes of rows and of its other arrays, and at most this part of the free memory.
_PIECE_BYTES, _PIECE_PART = 1 << 28, 8
# Pieces that are on their way at the same time: one is drawn while the rows of the other are used.
_PIECES = 2


class EventArgs(ctypes.Structure):
    """EventArgs of native/src/gpu/events.cpp. Every field has 8 bytes."""

    _fields_ = [(name, ctypes.c_uint64) for name in (
        "items first_block blocks cells counts guide entries entry choice choices factors number seen seen_at rows wide "
        "first_tile tiles all_blocks shots stride start gamma stream q nprime per_word value_bytes").split()]


def _steps(plan: EventPlan) -> list:
    """The launches after the counts, as (kernel, first block, blocks): neighbours that take the same kernel."""
    names = []
    for b in plan.blocks:
        if plan.dimension == 2 and b[B_WIDTH]:
            names.append("sdim_event_masks")
        else:
            names.append("sdim_event_firsts" if b[B_KIND] == ONCE and not b[B_EVERY] else "sdim_event_lists")
    steps = []
    for b, name in enumerate(names):
        if steps and steps[-1][0] == name:
            steps[-1][2] += 1
        else:
            steps.append([name, b, 1])
    # The table of first events is read by the launch after the one that fills it.
    return [step for name, first, n in steps
            for step in ([(name, first, n), ("sdim_event_lists", first, n)] if name == "sdim_event_firsts" else [(name, first, n)])]


class _Piece:
    """The arrays of one piece, on the GPU and on the host."""

    def __init__(self, memory: _gpu.Memory, tiles: int, tile_bytes: int, blocks: int, slots: int):
        self.stream = memory.stream()
        self.size = -(-tiles * tile_bytes // 4) * 4
        self.rows = memory.room(self.size)
        self.number = memory.room(4 * tiles * blocks)
        self.seen_bytes = 8 * tiles * slots
        self.seen = memory.room(self.seen_bytes)
        self.host = memory.pinned(self.size)


class EventTiles:
    """The tiles of a plan with count tables and a key, on one GPU. One thread at a time."""

    def __init__(self, plan: EventPlan, key: tuple, stream: int = rules.DEM_STREAM, gpu: _gpu.Device | None = None):
        gpu = _gpu.device() if gpu is None else gpu
        q = plan.dimension
        self.gpu, self.plan = gpu, plan
        self._dtype = np.dtype(f"u{1 if q == 2 else rules.value_bytes(q)}")
        self._stride = rules.row_bytes(plan.width, q)       # in bytes
        # The most tiles of a piece, on top of the limits of the memory. The rows do not depend on it.
        self.piece_tiles = rules.MAX_PAIRS
        self._pieces: tuple | None = None
        self._memory: _gpu.Memory | None = None
        self._steps = _steps(plan)
        if not len(plan.blocks) or not self._stride:
            return
        if not plan.guide.size:
            raise ValueError("a GPU needs a plan with its count tables")
        # The slots of a table of first events: a power of two, and twice the most events that the block can have.
        many = np.array([1 << (2 * int(b[B_ROOM])).bit_length() if b[B_KIND] == ONCE and not b[B_EVERY] else 0
                         for b in plan.blocks], dtype=np.uint64)
        self._slots = int(many.sum())
        self._slot_sizes = many
        with gpu.current():
            self._kernels = {name: gpu.kernel("events", name) for name in ("sdim_event_counts", *(s[0] for s in self._steps))}
            self._memory = _gpu.Memory(gpu)
            copy = self._memory.copy_of
            self._args = EventArgs(
                blocks=copy(plan.blocks), cells=copy(plan.cells), counts=copy(plan.counts), guide=copy(plan.guide),
                entries=copy(plan.entries), entry=copy(plan.entry), choice=copy(plan.choice), choices=copy(plan.choices),
                factors=copy(plan.factors), wide=plan.entry.dtype.itemsize == 8, all_blocks=len(plan.blocks),
                shots=plan.shots, stride=self._stride, start=int(key[0]), gamma=int(key[1]), stream=stream, q=q,
                nprime=(-pow(q, -1, 1 << 32)) % (1 << 32) if q % 2 else 0, per_word=rules.values_per_word(q),
                value_bytes=self._dtype.itemsize)

    def close(self) -> None:
        """Gives the memory of the GPU back, which also happens when the object goes away."""
        if self._pieces is not None:
            self._pieces[1].close()
            self._pieces = None
        if self._memory is not None:
            self._memory.close()

    def _make_pieces(self, tiles: int) -> int:
        """The arrays for pieces of up to `tiles` tiles, or fewer if the memory is short. Returns the tiles of a piece."""
        tile_bytes, blocks = self.plan.shots * self._stride, len(self.plan.blocks)
        each = tile_bytes + 4 * blocks + 8 * self._slots
        tiles = min(tiles, self.piece_tiles)
        if self._pieces is not None and self._pieces[0] >= tiles:
            return min(tiles, self._pieces[0])
        if self._pieces is not None:
            if self._pieces[0] * 2 * each > _PIECE_BYTES:
                return self._pieces[0]
            self._pieces[1].close()
            self._pieces = None
        tiles = max(1, min(tiles, min(_PIECE_BYTES, self.gpu.free_memory() // _PIECE_PART) // each))
        while True:
            memory = _gpu.Memory(self.gpu)
            try:
                pieces = [_Piece(memory, tiles, tile_bytes, blocks, self._slots) for _ in range(_PIECES)]
                for piece in pieces:
                    first = np.concatenate([[0], np.cumsum(self._slot_sizes)[:-1]]).astype(np.uint64) * np.uint64(tiles)
                    piece.seen_at = memory.copy_of(np.stack([first, self._slot_sizes], axis=1))
                break
            except _gpu.GpuMemoryError as error:
                memory.close()
                if tiles == 1:
                    raise _gpu.GpuMemoryError(f"a tile of {each} bytes does not fit in the memory of {self.gpu!r}: {error}") from None
                tiles //= 2
        self._pieces = tiles, memory, pieces
        return tiles

    def _start(self, piece: _Piece, first: int, tiles: int) -> None:
        """Puts the draw of some tiles and the copy of their rows on the stream of a piece."""
        gpu, size = self.gpu, tiles * self.plan.shots * self._stride
        driver = gpu.driver
        driver.cuMemsetD8Async(piece.rows, 0, -(-size // 4) * 4, piece.stream)
        if piece.seen_bytes:
            driver.cuMemsetD8Async(piece.seen, 0xFF, piece.seen_bytes, piece.stream)
        args = EventArgs.from_buffer_copy(self._args)
        args.number, args.seen, args.seen_at, args.rows = piece.number, piece.seen, piece.seen_at, piece.rows
        args.first_tile, args.tiles = first, tiles
        for name, block, blocks in [("sdim_event_counts", 0, 0), *self._steps]:
            args.first_block = block
            args.items = tiles * (blocks * rules.LANES or len(self.plan.blocks))
            _gpu.launch(gpu, self._kernels[name], args, piece.stream)
        driver.cuMemcpyDtoHAsync_v2(piece.host.ctypes.data, piece.rows, size, piece.stream)

    def each(self, first: int, n_tiles: int, use) -> None:
        """
        use(at, rows) for the tiles first .. first + n_tiles - 1 in order: `at` is the number of the first shot of `rows`
        in the call, and `rows` are packed rows that hold until `use` returns.
        """
        shots = self.plan.shots
        with self.gpu.current():
            tiles = self._make_pieces(n_tiles)
            pieces = self._pieces[2]
            started = 0
            waiting: list = []
            try:
                while started < n_tiles or waiting:
                    while started < n_tiles and len(waiting) < len(pieces):
                        now = min(tiles, n_tiles - started)
                        piece = pieces[started // tiles % len(pieces)]
                        waiting.append((piece, started, now))
                        self._start(piece, first + started, now)
                        started += now
                    piece, at, now = waiting[0]
                    self.gpu.driver.cuStreamSynchronize(piece.stream)
                    rows = piece.host[:now * shots * self._stride].view(self._dtype).reshape(now * shots, -1)
                    use(at * shots, rows)
                    del waiting[0]
            finally:
                # After an error or Ctrl+C the arrays are free again only when the GPU is done with them.
                for piece, _, _ in waiting:
                    self.gpu.driver.close("cuStreamSynchronize", piece.stream)

    def tiles(self, first: int, n_tiles: int) -> np.ndarray:
        """The rows of `EventStream.tiles`."""
        first, n_tiles = operator.index(first), operator.index(n_tiles)
        blocks = len(self.plan.blocks)
        if first < 0 or n_tiles < 0 or (first + n_tiles) * max(1, blocks) > rules.MAX_PAIRS:
            raise ValueError(f"Cannot draw {n_tiles} tiles from tile {first} on.")
        shape = n_tiles * self.plan.shots, self._stride // self._dtype.itemsize
        if not n_tiles or not blocks or not self._stride:
            return np.zeros(shape, dtype=self._dtype)
        out = np.empty(shape, dtype=self._dtype)

        def use(at, rows):
            out[at:at + len(rows)] = rows

        self.each(first, n_tiles, use)
        return out
