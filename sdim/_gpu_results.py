"""
What stays on a GPU of the rows of `EventTiles`, and the small arrays that it makes of them. Internal.

The numbers are those that the rows of the CPU give. The kernels are in native/src/gpu/results.cpp.
"""

import ctypes
import functools
import threading

import numpy as np

from . import _gpu
from ._locks import alone_under_lock

_GROUP = 1023       # kGroup of results.cpp


class ResultArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "items", "rows", "stride", "first", "shots", "unit", "bits", "skip", "chosen", "many_chosen", "stays", "observables",
        "number", "totals", "offsets", "column", "value")]


class GpuRows:
    """
    Packed rows in the memory of a GPU, detectors first: bits in little-endian order at q = 2, and values otherwise.

    The memory is given back by `close` or with the object. A library that reads `__cuda_array_interface__`, such as CuPy,
    sees the rows without a copy and must keep this object. The rows are ready when the object is.
    """

    def __init__(self, gpu, memory, at: int, shape: tuple, dtype: np.dtype, layout: tuple):
        self._gpu, self._memory, self._at, self._shape, self._dtype = gpu, memory, at, shape, dtype
        self._layout = layout
        self._lock = threading.RLock()

    def __reduce_ex__(self, protocol):
        raise TypeError("resident GPU rows cannot be copied")

    @property
    def gpu(self):
        return self._gpu

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    def _read(self, call, *args):
        """Retain the rows through the last stream synchronization, even if another thread closes them."""
        _gpu._check_process()
        return alone_under_lock(self._lock, self._use, call, *args)

    def _use(self, call, *args):
        self._check()
        return call(*args)

    @property
    def __cuda_array_interface__(self) -> dict:
        _gpu._check_process()
        self._check()
        return {"shape": self.shape, "typestr": self.dtype.str, "data": (self._at if self.shape[0] and self.shape[1] else 0, False),
                "strides": None, "version": 3}

    def to_host(self) -> np.ndarray:
        return self._read(self._to_host)

    def _to_host(self) -> np.ndarray:
        out = np.empty(self.shape, self.dtype)
        if out.size:
            with self.gpu.current():
                memory = _gpu.Memory(self.gpu)
                try:
                    stream = memory.stream()
                    self.gpu.driver.cuMemcpyDtoHAsync_v2(out.ctypes.data, self._at, out.nbytes, stream)
                    self.gpu.driver.cuStreamSynchronize(stream)
                finally:
                    memory.close()
        return out

    def _check(self) -> None:
        if self._memory is None:
            raise ValueError("the memory of these rows was given back")

    def close(self) -> None:
        _gpu._check_process()
        alone_under_lock(self._lock, self._close)

    def _close(self) -> None:
        memory, self._memory = self._memory, None
        if memory is not None:
            memory.close()


class _Room:
    """Arrays of a piece that grow with the calls. A piece is idle when they do."""

    def __init__(self, gpu):
        self.gpu, self.size, self.memory = gpu, 0, None

    def need(self, size: int) -> "_Room":
        if size > self.size or self.memory is None:
            self.close()
            memory = _gpu.Memory(self.gpu)
            try:
                size += size // 4
                self.at, self.host = memory.room(size), memory.pinned(size)
            except BaseException:
                memory.close()
                raise
            self.memory, self.size = memory, size
        return self

    def close(self) -> None:
        memory, self.memory, self.size = self.memory, None, 0
        if memory is not None:
            memory.close()


def _places(*sizes) -> tuple:
    """Where arrays of these sizes start in one piece of memory, and the end. Each starts at a multiple of 8 bytes."""
    at = [0]
    for size in sizes:
        at.append(at[-1] + -(-size // 8) * 8)
    return at


def _in_smaller_pieces(method):
    """Runs method(self, first, shots, ...) again with half the tiles in a piece while its arrays do not fit next to the rows."""
    @functools.wraps(method)
    def call(self, first, shots, *arguments):
        tiles = self.tiles
        usual, most = tiles.piece_tiles, -(-shots // tiles.plan.shots) + 1
        try:
            while True:
                try:
                    return method(self, first, shots, *arguments)
                except _gpu.GpuMemoryError:
                    now = min(most, tiles.piece_tiles, tiles._pieces[0] if tiles._pieces else 1)
                    self.close()
                    if now == 1:
                        raise
                    tiles.drop_pieces()
                    tiles.piece_tiles = now // 2
        finally:
            tiles.piece_tiles = usual
    return call


class Results:
    """The rows of an `EventTiles` as other things. `first` and `shots` are those of the stream and can cut tiles."""

    def __init__(self, tiles, detectors: int, observables: int):
        self.tiles, self.detectors, self.n_observables = tiles, detectors, observables
        self.unit = 1 if tiles.plan.dimension == 2 else 8 * tiles._dtype.itemsize
        self._rooms = [(_Room(tiles.gpu), _Room(tiles.gpu)) for _ in range(2)]
        self._kernels: dict = {}

    def close(self) -> None:
        for pair in self._rooms:
            for room in pair:
                room.close()

    def _empty(self, shots: int) -> bool:
        return not shots or self.tiles.empty

    def _launch(self, name: str, args: ResultArgs, items: int, piece) -> None:
        gpu = self.tiles.gpu
        if name not in self._kernels:
            self._kernels[name] = gpu.kernel("results", name)
        args.items = items
        _gpu.launch(gpu, self._kernels[name], args, piece.stream)

    def _run(self, first: int, shots: int, start, finish) -> None:
        """
        start(args, piece, rooms) after the draw of each piece, with the arguments that every kernel needs, and
        finish(args, piece, rooms, at) when it is done. `at` is the number of the first shot of the piece in the call.
        """
        tiles, size = self.tiles, self.tiles.plan.shots
        begin = first // size
        lead = first - begin * size
        held = {}

        def go(piece, at, now):
            tiles._draw(piece, begin + at, now)
            lo, hi = max(lead, at * size), min(lead + shots, (at + now) * size)
            args = ResultArgs(rows=piece.rows, stride=tiles._stride, first=lo - at * size, shots=hi - lo, unit=self.unit)
            held[at] = args, piece, self._rooms[tiles._pieces[2].index(piece)], lo - lead
            start(*held[at][:3])

        tiles.run(begin, -(-(first + shots) // size) - begin, go, lambda piece, at, now: finish(*held.pop(at)))

    def rows(self, first: int, shots: int) -> GpuRows:
        tiles, size, stride = self.tiles, self.tiles.plan.shots, self.tiles._stride
        shape = shots, stride // tiles._dtype.itemsize
        begin = first // size
        n = -(-(first + shots) // size) - begin if shots else 0
        with tiles.gpu.current():
            memory = _gpu.Memory(tiles.gpu)
            try:
                at = memory.room(-(-n * size * stride // 4) * 4)
                if not self._empty(shots):
                    self._fill(begin, n, at)
                elif shots and stride:
                    # No source at all, so every row is zero.
                    zeros = memory.stream()
                    tiles.gpu.driver.cuMemsetD8Async(at, 0, n * size * stride, zeros)
                    tiles.gpu.driver.cuStreamSynchronize(zeros)
            except BaseException:
                memory.close()
                raise
        layout = tiles.plan.dimension, self.detectors, self.n_observables
        return GpuRows(tiles.gpu, memory, at + (first - begin * size) * stride, shape, tiles._dtype, layout)

    def _fill(self, begin: int, n: int, at: int) -> None:
        tiles, each = self.tiles, self.tiles.plan.shots * self.tiles._stride
        # The rows of a piece start at a multiple of 4 bytes, which short tiles of odd rows need four of. One piece starts at 0.
        step, usual = 4 if each % 4 else 1, tiles.piece_tiles
        try:
            if step > 1 and (most := tiles._make_pieces(n)) < n:
                if most < step:
                    raise _gpu.GpuMemoryError("the memory of the GPU is too small for these rows")
                tiles.piece_tiles = most // step * step
            tiles.run(begin, n, lambda piece, i, now: tiles._draw(piece, begin + i, now, at + i * each), lambda *_: None)
        finally:
            tiles.piece_tiles = usual

    def packed(self, first: int, shots: int) -> np.ndarray:
        tiles, size = self.tiles, self.tiles.plan.shots
        shape = shots, tiles._stride // tiles._dtype.itemsize
        if self._empty(shots):
            return np.zeros(shape, tiles._dtype)
        out = np.empty(shape, tiles._dtype)
        begin = first // size
        lead = first - begin * size

        def use(at, rows):
            lo = max(lead - at, 0)
            to = out[at + lo - lead:at + len(rows) - lead]
            to[...] = rows[lo:lo + len(to)]

        tiles.each(begin, -(-(first + shots) // size) - begin, use)
        return out

    @_in_smaller_pieces
    def totals(self, first: int, shots: int) -> tuple:
        columns = self.detectors + self.n_observables
        out = np.zeros(columns, np.int64)
        driver, bits = self.tiles.gpu.driver, columns * self.unit

        def start(args, piece, rooms):
            room = rooms[0].need(8 * columns)
            driver.cuMemsetD8Async(room.at, 0, 8 * columns, piece.stream)
            args.totals, args.bits = room.at, bits
            self._launch("sdim_row_totals", args, -(-bits // 32) * -(-args.shots // _GROUP), piece)
            driver.cuMemcpyDtoHAsync_v2(room.host.ctypes.data, room.at, 8 * columns, piece.stream)

        def finish(args, piece, rooms, at):
            out[:] += rooms[0].host[:8 * columns].view(np.int64)

        if not self._empty(shots):
            self._run(first, shots, start, finish)
        return out[:self.detectors], out[self.detectors:]

    def _chosen(self, drop) -> np.ndarray:
        """Pairs of a 32-bit word of a row and the bits of the chosen detectors in it."""
        drop = np.zeros(self.detectors, bool) if drop is None else np.asarray(drop, dtype=bool)
        if drop.shape != (self.detectors,):
            raise ValueError(f"drop needs one truth value for each of the {self.detectors} detectors")
        bits = np.repeat(drop, self.unit)
        mask = np.packbits(np.concatenate([bits, np.zeros(-len(bits) % 32, bool)]), bitorder="little").view("<u4")
        word = np.flatnonzero(mask)
        return np.stack([word.astype(np.uint32), mask[word].astype(np.uint32)], axis=1)

    @_in_smaller_pieces
    def observables(self, first: int, shots: int, drop=None) -> tuple:
        chosen, dtype = self._chosen(drop), self.tiles._dtype
        bits = self.n_observables * self.unit
        each = (bits + 7) // 8
        width = each // dtype.itemsize
        if self._empty(shots):
            return np.zeros((shots, width), dtype), shots
        driver, out = self.tiles.gpu.driver, []
        with self.tiles.gpu.current():
            memory = _gpu.Memory(self.tiles.gpu)
            try:
                list_at = memory.copy_of(chosen)

                def start(args, piece, rooms):
                    _, second, end = _places(args.shots, args.shots * each)
                    room = rooms[0].need(end)
                    args.bits, args.skip, args.chosen, args.many_chosen = bits, self.detectors * self.unit, list_at, len(chosen)
                    args.stays, args.observables = room.at, room.at + second
                    self._launch("sdim_row_observables", args, args.shots, piece)
                    driver.cuMemcpyDtoHAsync_v2(room.host.ctypes.data, room.at, end, piece.stream)

                def finish(args, piece, rooms, at):
                    _, second, end = _places(args.shots, args.shots * each)
                    host = rooms[0].host
                    rows = host[second:second + args.shots * each].view(dtype).reshape(args.shots, width)
                    out.append(rows[host[:args.shots].view(bool)] if len(chosen) else rows.copy())

                self._run(first, shots, start, finish)
            finally:
                memory.close()
        out = out[0] if len(out) == 1 else np.concatenate(out)
        return out, len(out)

    @_in_smaller_pieces
    def fired(self, first: int, shots: int) -> tuple:
        dtype, values = self.tiles._dtype, self.unit > 1
        offsets = np.zeros(shots + 1, np.int64)
        columns, found = [np.zeros(0, np.uint32)], [np.zeros(0, dtype)]
        driver = self.tiles.gpu.driver

        def start(args, piece, rooms):
            room = rooms[0].need(8 * args.shots)
            args.bits, args.number = self.detectors * self.unit, room.at
            self._launch("sdim_row_sizes", args, args.shots, piece)
            driver.cuMemcpyDtoHAsync_v2(room.host.ctypes.data, room.at, 4 * args.shots, piece.stream)

        def finish(args, piece, rooms, at):
            shots, (room, lists) = args.shots, rooms
            number = room.host[:4 * shots].view(np.uint32)
            ends = np.cumsum(number, dtype=np.int64)
            n = int(ends[-1])
            offsets[at + 1:at + shots + 1] = offsets[at] + ends
            if not n:
                return
            starts = room.host[:8 * shots].view(np.int64)
            starts[0], starts[1:] = 0, ends[:-1]
            _, second, end = _places(4 * n, values * n * dtype.itemsize)
            lists.need(end)
            driver.cuMemcpyHtoD_v2(room.at, room.host.ctypes.data, 8 * shots)
            args.offsets, args.column, args.value = room.at, lists.at, lists.at + second
            self._launch("sdim_row_lists", args, shots, piece)
            driver.cuMemcpyDtoHAsync_v2(lists.host.ctypes.data, lists.at, end, piece.stream)
            driver.cuStreamSynchronize(piece.stream)
            columns.append(lists.host[:4 * n].view(np.uint32).copy())
            if values:
                found.append(lists.host[second:second + n * dtype.itemsize].view(dtype).copy())

        if not self._empty(shots):
            self._run(first, shots, start, finish)
        return offsets, np.concatenate(columns), np.concatenate(found) if values else None
