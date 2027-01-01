"""
The stream of rows of the event sampler. The numba kernels of `sdim._poisson_draw` draw them, and at prime q the native
kernels draw the same bytes: native/src/poisson_rows.cpp at q = 2 and native/src/poisson_rows_q.cpp above.

`docs/design/noise-events.md` has the rules that fix every bit. A tile of shots is drawn block by block into packed
rows: bits at q = 2, the smallest unsigned integers that hold a residue otherwise. Each pair of a tile and a
block has its own generator, so tiles can be drawn on any thread.
"""

from __future__ import annotations

import operator
import threading

import numpy as np

from . import _backend
from . import _poisson_plan as rules
from ._lazy_jit import thread_count
from ._locks import alone_under_lock, load_first
from ._poisson_rows import _slow_counts

# A call with less than _SERIAL_NS ns of work runs on the calling thread. Above that it uses one thread for each _THREAD_NS
# ns at most.
_SERIAL_NS, _BYTE_NS = rules.SERIAL_NS, rules.BYTE_NS
_THREAD_NS = 300_000
# The rows of the numba kernel are written to the arrays of a call in pieces of about so many bytes.
_PIECE_BYTES = 4 << 20
# From this size on, the first array of a size has the ones of wide types written to its new pages, which are zero.
_POOL_BYTES = 512 << 20
# A call for so few shots and bytes of detectors goes straight to one native call, if it needs one tile or two cheap ones.
_SMALL_SHOTS, _SMALL_BYTES = 1024, 1 << 16
_BITS = np.dtype(np.uint8)
# The ways of the native kernel to write a sample (Write in native/src/poisson_rows.hpp).
_WRITE_ALL, _WRITE_STREAM, _WRITE_ONES = _backend.WRITE_ALL, _backend.WRITE_STREAM, _backend.WRITE_ONES


def _checked_shots(shots) -> int:
    """A number of shots as a Python integer, whose sums and products do not overflow."""
    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"Cannot sample a negative number of shots, {shots}.")
    return shots


_TILES = None


def _load_tiles():
    global _TILES
    from ._poisson_tiles import Tiles

    _TILES = Tiles


def _tiles():
    # One import also covers private helpers called later with the stream locked.
    if _TILES is None:
        load_first(_load_tiles)
    return _TILES


class _TileMethod:
    """Load the tile code on first use. Subsequent calls see an ordinary method on EventStream."""

    def __set_name__(self, owner, name):
        self.owner, self.name = owner, name

    def __get__(self, obj, owner=None):
        method = getattr(_tiles(), self.name)
        # Keep the method on EventStream, even when a subclass made the first call.
        if vars(self.owner).get(self.name) is self:
            setattr(self.owner, self.name, method)
        return method.__get__(obj, owner)


class EventStream:
    """
    The rows of a model and a seed, drawn from noise events. Internal: `sdim._dem_event_sampler` uses it.

    A stream is one sequence of shots. `packed(shots)` returns the next ones, and the rows do not depend on how
    the shots are split over calls, on `threads` or on anything else than the model and the seed. Calls
    from several threads take turns.
    """

    def __init__(self, dem, seed=None, stream: int = rules.DEM_STREAM, plan=None, isa: str | None = None):
        from .dem import _stream_key

        native = _backend._native()
        if plan is None:
            # The native kernel makes count tables when it needs them.
            from ._poisson_build import build_plan

            plan = build_plan(dem, native is None)
        self.plan = plan
        key = native.seed_stream_key(seed) if native is not None and type(seed) is int else None
        self._start, self._gamma = _stream_key(seed) if key is None else key
        self._stream = stream
        self._columns = (dem.num_detectors, dem.num_observables)
        self._next = 0
        # The last tile drawn, when a call ended inside it.
        self._kept = (-1, None)
        self._lock = threading.RLock()
        q = self.plan.dimension
        self._nprime = (-pow(q, -1, 1 << 32)) % (1 << 32) if q % 2 and q > 1 else 0
        self._stride = rules.row_bytes(self.plan.width, 2) if q == 2 else self.plan.width
        self._dtype = np.dtype(f"u{1 if q == 2 else rules.value_bytes(q)}")
        self._tile_ns = None
        # The native kernel and its instruction set.
        self._rows = None
        if native is not None and self._stride and q > 1:
            p = self.plan
            self._isa = _backend.native_isa() if isa is None else isa
            self._rows = native.EventRows(p.blocks, p.cells, p.counts, p.guide, p.entries, p.entry, p.choice, p.choices,
                                          p.factors, p.mean, _slow_counts, p.shots, self._stride * self._dtype.itemsize,
                                          int(self._start), int(self._gamma), stream, q, self._nprime,
                                          rules.values_per_word(q))

    # Native draws write straight into output arrays. Only the other paths need packed tiles.
    _draw = _TileMethod()
    tiles = _TileMethod()
    packed = _TileMethod()
    _packed = _TileMethod()
    _written = _TileMethod()
    _write = _TileMethod()
    rows = _TileMethod()

    def _check(self, end: int) -> None:
        """Raises if the stream does not have the tiles before `end`."""
        if operator.index(end) * max(1, len(self.plan.blocks)) > rules.MAX_PAIRS:
            raise ValueError("the stream of this seed has no more shots")

    def _tile_cost(self) -> float:
        """About the time to draw a tile, in ns."""
        if self._tile_ns is None:
            p = self.plan
            events = float(p.mean[:, 2].sum()) + float(p.mean[:, 1].sum(dtype=float)) / 2 ** 64
            self._tile_ns = rules.tile_ns(p.shots, self._stride * self._dtype.itemsize, len(p.blocks), events)
        return self._tile_ns

    def _share(self, task, n_tiles: int, work: float, threads: int | None) -> None:
        """Runs task(lo, hi) for ranges of the tiles 0 .. n_tiles - 1, on as many threads as `work` ns are worth."""
        from .dem import _run_tasks

        threads = thread_count() if threads is None else threads
        threads = 1 if work < _SERIAL_NS else min(threads, int(work / _THREAD_NS))
        parts = min(n_tiles, 1 if threads <= 1 else 8 * threads)
        edges = [n_tiles * i // parts for i in range(parts + 1)] if parts else []
        _run_tasks(lambda i: task(edges[i], edges[i + 1]), parts, threads)

    def _needs_tiles(self, dtype, bit_packed: bool) -> bool:
        return (self._rows is None or dtype.kind not in "biu" or not dtype.isnative
                or self.plan.dimension > 2 and (bit_packed or dtype.kind == "b" or dtype.itemsize < self._dtype.itemsize))

    def _prepare_tiles(self, dtype, bit_packed) -> None:
        # Leave user conversions to _sample, where they follow the shot check.
        if type(bit_packed) is not bool or not (isinstance(dtype, np.dtype) or type(dtype) is type and issubclass(dtype, np.generic)):
            _tiles()
        elif self._needs_tiles(_BITS if bit_packed else np.dtype(dtype), bit_packed):
            _tiles()

    def sample(self, shots: int, dtype=np.int64, bit_packed: bool = False, threads: int | None = None) -> tuple:
        """
        The next `shots` rows as two arrays, the detectors and the observables: residues of `dtype`, or at q = 2 and
        with `bit_packed` bits in little-endian order.
        """
        if _TILES is None:
            self._prepare_tiles(dtype, bit_packed)
        return alone_under_lock(self._lock, self._sample, shots, dtype, bit_packed, threads)

    def _sample(self, shots: int, dtype, bit_packed: bool, threads: int | None) -> tuple:
        """`sample` with the lock held."""
        shots = _checked_shots(shots)
        dtype = _BITS if bit_packed else np.dtype(dtype)
        nd, no = columns = self._columns
        q = self.plan.dimension
        if self._needs_tiles(dtype, bit_packed):
            return self._written(shots, dtype, bit_packed, threads)
        if bit_packed:
            nd, no = (nd + 7) // 8, (no + 7) // 8
        size, bytes_ = self.plan.shots, nd * dtype.itemsize
        if 0 < shots <= _SMALL_SHOTS and shots * bytes_ <= _SMALL_BYTES:
            # The usual small call costs little more than its two arrays. It makes them without the pool.
            det, obs = np.empty((shots, nd), dtype), np.empty((shots, no), dtype)
            first, stop = self._next, self._next + shots
            last = (stop - 1) // size
            # A call can go over the end of a tile where two tiles are not worth a thread.
            if first // size == last or shots <= size and 2 * self._tile_cost() < _SERIAL_NS:
                self._check(last + 1)
                self._rows.sample(first, 0, shots, det, obs, *columns, bit_packed, _WRITE_ALL, self._isa)
                self._next = stop
                return det, obs
        shape, obs_shape = (shots, nd), (shots, no)
        # Small arrays never come from the pool of buffers.
        if shots * bytes_ < _SMALL_BYTES:
            det, obs, write = np.empty(shape, dtype), np.empty(obs_shape, dtype), _WRITE_ALL
        else:
            det, warm, zeros = _backend.output_empty_pages(shape, dtype)
            if not warm and shots * bytes_ > _POOL_BYTES and q == 2 and dtype.itemsize >= 4:
                # New pages are zero before the first write to them, and to write only the ones pays for the wide types.
                det = det if zeros else np.zeros(shape, dtype)
                obs, write = np.zeros(obs_shape, dtype), _WRITE_ONES
            else:
                obs = _backend.output_empty(obs_shape, dtype)
                write = _backend.write_of(bytes_, shots * bytes_) if warm else _WRITE_ALL
        first, stop = self._next, self._next + shots
        self._check(-(-stop // size))
        # The tiles from the first shot on, with a part of a tile at each end.
        begin = first // size
        n_tiles = -(-stop // size) - begin
        if n_tiles == 1:
            self._rows.sample(first, 0, shots, det, obs, *columns, bit_packed, write, self._isa)
            self._next = stop
            return det, obs

        def task(lo, hi):
            self._rows.sample(first, max(0, (begin + lo) * size - first), min(shots, (begin + hi) * size - first),
                              det, obs, *columns, bit_packed, write, self._isa)

        # A tile that an earlier call began is kept, so only the other tiles are drawn.
        drawn = n_tiles - (first % size > 0)
        self._share(task, n_tiles, drawn * self._tile_cost() + _BYTE_NS * shots * bytes_, threads)
        self._next = stop
        return det, obs

    def sample_fired(self, shots: int, lists, dtype=np.int64, bit_packed: bool = False, threads: int | None = None) -> tuple:
        """
        `sample`, and the mechanisms that fired in these shots as a `FiredMechanisms`. The rows are those of `sample`.

        Args:
            shots (int): The number of shots.
            lists (sdim._poisson_fired.FiredLists): What the lists need, made from the same model.
            dtype, bit_packed, threads: As for `sample`.
        """
        if _TILES is None:
            self._prepare_tiles(dtype, bit_packed)
        first, (det, obs) = alone_under_lock(self._lock, lambda: (self._next, self._sample(shots, dtype, bit_packed, threads)))
        return det, obs, lists.draw(self, first, shots, threads)
