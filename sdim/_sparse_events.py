"""
Sparse detector rows without a dense output array: from the tiles of the event sampler, and from the pieces that a walk
draws.

`SparseEventStream.sample_sparse(shots)` gives the next shots of an `EventStream` as `SparseDetectors`. They are the
rows that `EventStream.sample` would give next, value for value, and calls of both kinds continue the one stream.

There are two ways, with the same result. Where rows have many entries, a tile of packed rows, at most
`_poisson_plan.MAX_TILE_BYTES` of them on each thread, is drawn by the kernel of the dense rows and read into the
sparse form, natively (native/src/poisson_sparse.cpp) or in numba. Where rows are wide and mostly zero, the native
kernel (native/src/poisson_marks.cpp) marks the columns that the events touch and reads the row back from the marks, so
that nothing is paid for a column without an event.

`sparsify` and `sparsify_packed` turn the dense rows of a walk into the same form.
"""

from __future__ import annotations

import operator

import numpy as np

from . import _backend
from ._lazy_jit import _kernel
from ._locks import alone_under_lock
from .dem import SparseDetectors, _no_sparse

# The native kernel writes a row straight from its events where the packed row has at least this many bytes for each
# event that a shot expects, and draws a dense tile and reads it where it has fewer: for q = 2, q <= 256 and above.
# The rows are the same, so these only say which is faster. Measured on rotated surface codes of distance 3 to 21.
_MARKS_BYTES = (20, 20, 100)
# A task draws dense tiles of at most this many bytes at once.
_PIECE_BYTES = 1 << 21
# The work for which marked tiles get one more thread.
_MARKS_THREAD_NS = 1_000_000
# Calls of at most this many shots take the dense rows of the stream's own `sample`, which draws them alone.
_FEW_SHOTS = 32
# A call of fewer shots than this draws whole tiles up to this many shots and keeps the rows for the next calls.
_AHEAD_SHOTS = 256
_NATIVE_TYPES = (np.uint8, np.uint16, np.uint32, np.int64)


@_kernel(nogil=True)
def _scan_rows(rows, detectors, columns, bits):
    """
    The non-zero columns of rows of bits (`bits`) or of values: for each row the number of non-zero detectors, then
    their indices and values, and the columns from `detectors` on as dense observables.
    """
    shots = rows.shape[0]
    observables = columns - detectors
    counts = np.zeros(shots, dtype=np.int64)
    obs = np.zeros(shots * observables, dtype=np.uint32)
    for r in range(shots):
        for c in range(columns):
            v = (rows[r, c >> 3] >> (c & 7)) & 1 if bits else rows[r, c]
            if v:
                if c < detectors:
                    counts[r] += 1
                else:
                    obs[r * observables + c - detectors] = v
    cols = np.empty(counts.sum(), dtype=np.int64)
    values = np.empty(len(cols), dtype=np.uint32)
    at = 0
    for r in range(shots):
        for c in range(detectors):
            v = (rows[r, c >> 3] >> (c & 7)) & 1 if bits else rows[r, c]
            if v:
                cols[at] = c
                values[at] = v
                at += 1
    return counts, cols, values, obs


def _nonzeros(rows, detectors: int, columns: int, bits: bool) -> tuple:
    """(counts, columns, values, observables) of `rows`, as `_scan_rows`. The values are None for bits."""
    native = _backend._native()
    if (native is not None and rows.dtype.type in _NATIVE_TYPES and rows.dtype.isnative and rows.flags.c_contiguous
            and rows.flags.aligned):
        return native.row_nonzeros(rows, detectors, columns, bits)
    counts, cols, values, obs = _scan_rows(rows, detectors, columns, bits)
    return counts, cols, None if bits else values, obs


def _sparse(counts, cols, values, dtype) -> SparseDetectors:
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    values = np.ones(len(cols), dtype=dtype) if values is None else values.astype(dtype, copy=False)
    return SparseDetectors(offsets, cols, values)


def sparsify(det, dtype) -> SparseDetectors:
    """The sparse rows of dense detector rows, with values of `dtype`."""
    values = det.view(np.uint8) if det.dtype == np.bool_ else det
    if values.dtype.kind != "u" and values.dtype != np.int64:
        values = values.astype(np.int64)
    counts, cols, found, _ = _nonzeros(values, det.shape[1], det.shape[1], False)
    return _sparse(counts, cols, found, dtype)


def sparsify_packed(rows, detectors: int, dtype) -> SparseDetectors:
    """The sparse rows of little-endian bit-packed rows of `detectors` detectors, with values 1 of `dtype`."""
    counts, cols, found, _ = _nonzeros(rows, detectors, detectors, True)
    return _sparse(counts, cols, found, dtype)


def _join(parts: list) -> tuple:
    if len(parts) == 1:
        return parts[0]
    counts, cols, values, obs = zip(*parts)
    return (np.concatenate(counts), np.concatenate(cols), None if values[0] is None else np.concatenate(values),
            np.concatenate(obs))


def _slice(kept: tuple, lo: int, hi: int) -> tuple:
    """The rows of shots lo .. hi - 1 of the kept rows of a tile."""
    counts, cols, values, obs, offsets = kept
    a, b = int(offsets[lo]), int(offsets[hi])
    observables = len(obs) // len(counts)
    return (counts[lo:hi], cols[a:b], None if values is None else values[a:b],
            obs[lo * observables:hi * observables])


class SparseEventStream:
    """
    The sparse rows of the event sampler for a model and a seed. Internal: no public sampler uses it.

    It holds an `EventStream` and moves it on, so its dense calls and `sample_sparse` share the one sequence of shots.
    """

    def __init__(self, dem=None, seed=None, stream=None, isa: str | None = None):
        from ._poisson_build import build_plan
        from ._poisson_kernel import EventStream, _tiles

        # The kernel of the events needs the count tables in the plan.
        self.stream = EventStream(dem, seed, plan=build_plan(dem, True), isa=isa) if stream is None else stream
        # Whether to draw from the events and not through a dense tile. Both give the same rows.
        p = self.stream.plan
        events = float(p.mean[:, 2].astype(float).sum() + p.mean[:, 1].astype(float).sum() / 2 ** 64)
        need = _MARKS_BYTES[0 if p.dimension == 2 else 1 if p.dimension <= 256 else 2]
        row = self.stream._stride * self.stream._dtype.itemsize
        self._marks = _backend._native() is not None and row >= need * events
        # Even a stream that uses marks can fall back to dense tiles
        # when its guide is empty. Load before taking the stream lock.
        _tiles()
        # About the time to mark a tile: 1 us, and 120 ns for each event.
        self._mark_ns = 1000 + 120 * events * p.shots
        # The first and the end shot of the whole tiles whose rows are kept, and their rows.
        self._kept = (0, 0, None)
        # (first shot, dtype, offsets, columns, values, observables) of the kept rows, for calls of the same dtype.
        self._typed = (-1, None, None, None, None, None)
        # The tile that the last short call drew from.
        self._begun = -1

    def sample_sparse(self, shots: int, dtype=np.int64) -> tuple:
        """
        The next `shots` rows: (sparse, obs), the `SparseDetectors` with int64 offsets and indices and values of
        `dtype`, and the observables as a dense (shots, num_observables) array of `dtype`.

        Raises:
            TypeError: If shots is not an integer.
            ValueError: If shots is negative, `dtype` does not hold the values, or the stream has no more shots.
        """
        return alone_under_lock(self.stream._lock, self._sample_sparse, shots, dtype)

    def _sample_sparse(self, shots: int, dtype) -> tuple:
        """`sample_sparse` with the lock of the stream held."""
        shots = operator.index(shots)
        stream = self.stream
        if shots > 0 and self._kept[1]:
            rows = self._kept_rows(shots, dtype)
            if rows is not None:
                return rows
        dtype = np.dtype(dtype)
        p = stream.plan
        q = p.dimension
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if dtype.kind not in "biu" or (q > 2 and (dtype.kind == "b" or np.iinfo(dtype).max < q - 1)):
            raise ValueError(f"values below {q} do not fit in {dtype}")
        detectors, observables = stream._columns
        size = p.shots
        if not len(p.blocks) or not stream._stride or not shots:
            stream._next += shots
            return _no_sparse(shots, dtype), np.zeros((shots, observables), dtype=dtype)
        tile = stream._next // size
        # The first short call of a tile draws its shots alone. The next one draws the whole tile and keeps it.
        if (not self._marks and shots <= min(_FEW_SHOTS, size // 2) and not self._kept[0] <= stream._next < self._kept[1]
                and self._begun != tile):
            self._begun = tile
            det, obs = stream._sample(shots, np.uint8 if q <= 256 else np.uint32, q == 2, None)
            rows = sparsify_packed(det, detectors, dtype) if q == 2 else sparsify(det, dtype)
            obs = np.unpackbits(obs, axis=1, count=observables, bitorder="little") if q == 2 else obs
            return rows, obs.astype(dtype, copy=False)
        first, stop = stream._next, stream._next + shots
        stream._check(-(-stop // size))
        head, at = None, first
        lo, hi, rows = self._kept
        if lo <= at < hi:
            end = min(stop, hi)
            head = _slice(rows, at - lo, end - lo)
            at = end
        if at < stop:
            begin, end = at // size, -(-stop // size)
            if shots < _AHEAD_SHOTS:
                ahead = begin + _AHEAD_SHOTS // size
                if ahead > end and self._drawable(ahead):
                    end = ahead
            drawn = self._tiles(begin * size, end * size)
            # One join for all the parts: the kept head ends where the drawn tiles begin.
            joined = _join(drawn if head is None else [head] + drawn)
            base = first if head is not None else begin * size
            top = end * size
            if first > base or stop < top:
                joined = self._cut(joined, first - base, stop - base, (stop // size) * size - base, base, top)
            head = joined
        stream._next = stop
        counts, cols, values, obs = head
        return _sparse(counts, cols, values, dtype), obs.astype(dtype).reshape(shots, observables)

    def _drawable(self, tiles: int) -> bool:
        """Whether the stream has tiles 0 .. tiles - 1."""
        try:
            self.stream._check(tiles)
        except ValueError:
            return False
        return True

    def _cut(self, drawn: tuple, start: int, stop: int, keep: int, base: int, top: int) -> tuple:
        """
        Of the rows `drawn` for shots base .. top - 1: those of shots base + start .. base + stop - 1. Where the call ends
        before `top`, the rows from shot base + keep on, a tile boundary, are kept in copies.
        """
        counts, cols, values, obs = drawn
        offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        rows = (counts, cols, values, obs, offsets)
        if base + stop < top:
            tail = _slice(rows, keep, len(counts))
            kept = tuple(None if part is None else part.copy() for part in tail)
            self._kept = (base + keep, top, kept + (offsets[keep:] - offsets[keep],))
        return _slice(rows, start, stop)

    def _marks_tiles(self, first: int, n_tiles: int, begin: int, end: int) -> tuple:
        """
        The rows of the shots begin .. end - 1, counted from the first shot of tile `first`, of the tiles
        first .. first + n_tiles - 1, straight from their events.
        """
        from . import _poisson_plan as rules

        stream = self.stream
        p = stream.plan
        detectors, observables = stream._columns
        return _backend._native().poisson_marks(
            p.blocks, p.cells, p.counts, p.guide, p.entries, p.entry, p.choice, p.choices, p.factors, p.mean, p.shots,
            int(stream._start), int(stream._gamma), stream._stream, p.dimension, stream._nprime,
            rules.values_per_word(p.dimension), detectors + observables, detectors, first, n_tiles, begin, end, False,
            stream._isa)

    def _draw(self, first: int, n_tiles: int, begin: int, end: int) -> list:
        """
        The rows of the shots begin .. end - 1, counted from the first shot of tile `first`, of the tiles
        first .. first + n_tiles - 1, as a list of parts in order.
        """
        stream = self.stream
        if self._marks and _backend._native() is not None and len(stream.plan.guide):
            return [self._marks_tiles(first, n_tiles, begin, end)]
        detectors, observables = stream._columns
        size = stream.plan.shots
        step = max(1, _PIECE_BYTES // (size * stream._stride * stream._dtype.itemsize))
        parts = []
        for tile in range(first, first + n_tiles, step):
            rows = stream.tiles(tile, min(step, first + n_tiles - tile), 1)
            skip = (tile - first) * size
            parts.append(_nonzeros(rows[max(0, begin - skip):max(0, end - skip)], detectors, detectors + observables,
                                   stream.plan.dimension == 2))
        return parts

    def _tiles(self, at: int, stop: int) -> list:
        """The rows of shots at .. stop - 1, from whole tiles. `stop` is the end of a tile."""
        stream = self.stream
        size = stream.plan.shots
        begin = at // size
        n = stop // size - begin
        found = {}

        def task(lo, hi):
            tile = begin + lo
            found[lo] = self._draw(tile, hi - lo, max(0, at - tile * size), (hi - lo) * size)

        if self._marks and len(stream.plan.guide):
            self._share_marks(task, n)
        else:
            stream._share(task, n, 0, None)
        return [part for lo in sorted(found) for part in found[lo]]

    def _share_marks(self, task, n_tiles: int) -> None:
        """
        `EventStream._share` for tiles that are marked. Their cost follows the events and not the bytes of a row, and
        a thread is worth starting only for about a millisecond of it.
        """
        from .dem import _run_tasks
        from ._poisson_kernel import thread_count

        threads = min(thread_count(), int(n_tiles * self._mark_ns / _MARKS_THREAD_NS))
        parts = 1 if threads <= 1 else min(n_tiles, 8 * threads)
        edges = [n_tiles * i // parts for i in range(parts + 1)]
        _run_tasks(lambda i: task(edges[i], edges[i + 1]), parts, threads)

    def _kept_rows(self, shots: int, dtype):
        """sample_sparse for shots that are all in the kept rows, with a dtype that holds the values, or None."""
        stream = self.stream
        first, end, _ = self._kept
        lo = stream._next - first
        if lo < 0 or stream._next + shots > end:
            return None
        if self._typed[0] != first or self._typed[1] != dtype:
            dtype = np.dtype(dtype)
            q = stream.plan.dimension
            if dtype.kind not in "biu" or (q > 2 and (dtype.kind == "b" or np.iinfo(dtype).max < q - 1)):
                return None
            self._keep(dtype)
        _, _, offsets, cols, values, obs = self._typed
        a, b = offsets.item(lo), offsets.item(lo + shots)
        # Copies, so that a caller who writes to them does not change the kept rows.
        rows = SparseDetectors(offsets[lo:lo + shots + 1] - a, cols[a:b].copy(), values[a:b].copy())
        dense = obs[lo:lo + shots].copy()
        stream._next += shots
        return rows, dense

    def _keep(self, dtype) -> None:
        """The kept rows once more with values of `dtype`, for `_kept_rows`."""
        first, end, (_, cols, values, obs, offsets) = self._kept
        values = np.ones(len(cols), dtype=dtype) if values is None else values.astype(dtype)
        self._typed = (first, dtype, offsets, cols, values,
                       obs.astype(dtype).reshape(end - first, self.stream._columns[1]))
