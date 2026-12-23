"""
Sparse detector rows without a dense output array: from the tiles of the event sampler, and from the pieces that a walk
draws.

`SparseEventStream.sample_sparse(shots)` gives the next shots of an `EventStream` as `SparseDetectors`. They are the
rows that `EventStream.sample` would give next, value for value, and calls of both kinds continue the one stream. A
tile of packed rows, at most `_poisson_plan.MAX_TILE_BYTES` of them on each thread, is drawn by the kernel of the dense
rows and read into the sparse form, natively (native/src/poisson_sparse.cpp) or in numba with the same result.

`sparsify` and `sparsify_packed` turn the dense rows of a walk into the same form.
"""

from __future__ import annotations

import numpy as np

from . import _backend
from ._lazy_jit import _kernel
from .dem import SparseDetectors, _no_sparse

# Calls of at most this many shots take the dense rows of the stream's own `sample`, which draws them alone.
_FEW_SHOTS = 32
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
        from ._poisson_kernel import EventStream

        self.stream = EventStream(dem, seed, isa=isa) if stream is None else stream
        # The tile whose rows are kept, and its rows.
        self._kept = (-1, None)

    def sample_sparse(self, shots: int, dtype=np.int64) -> tuple:
        """
        The next `shots` rows: (sparse, obs), the `SparseDetectors` with int64 offsets and indices and values of
        `dtype`, and the observables as a dense (shots, num_observables) array of `dtype`.

        Raises:
            ValueError: If shots is negative, `dtype` does not hold the values, or the stream has no more shots.
        """
        stream = self.stream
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
            with stream._lock:
                stream._next += shots
            return _no_sparse(shots, dtype), np.zeros((shots, observables), dtype=dtype)
        if shots <= min(_FEW_SHOTS, size // 2) and self._kept[0] != stream._next // size:
            det, obs = stream.sample(shots, np.uint8 if q <= 256 else np.uint32, q == 2)
            rows = sparsify_packed(det, detectors, dtype) if q == 2 else sparsify(det, dtype)
            obs = np.unpackbits(obs, axis=1, count=observables, bitorder="little") if q == 2 else obs
            return rows, obs.astype(dtype, copy=False)
        with stream._lock:
            first, stop = stream._next, stream._next + shots
            stream._check(-(-stop // size))
            parts = []
            at = first
            tile = at // size
            if self._kept[0] == tile:
                hi = min(stop - tile * size, size)
                parts.append(_slice(self._kept[1], at - tile * size, hi))
                at = tile * size + hi
            if at < stop:
                parts.extend(self._tiles(at, stop))
            stream._next = stop
        counts, cols, values, obs = _join(parts)
        return _sparse(counts, cols, values, dtype), obs.astype(dtype).reshape(shots, observables)

    def _draw(self, tile: int, lo: int, hi: int) -> tuple:
        """The rows of shots lo .. hi - 1 of a tile."""
        stream = self.stream
        detectors, observables = stream._columns
        rows = stream.tiles(tile, 1, 1)
        return _nonzeros(rows[lo:hi], detectors, detectors + observables, stream.plan.dimension == 2)

    def _tiles(self, at: int, stop: int) -> list:
        """The rows of shots at .. stop - 1, from whole tiles, keeping the last one if the call ends in it."""
        stream = self.stream
        size = stream.plan.shots
        begin, end = at // size, -(-stop // size)
        partial = stop % size != 0
        n = end - begin - partial
        parts = [None] * n
        if n:
            def task(lo, hi):
                for j in range(lo, hi):
                    tile = begin + j
                    parts[j] = self._draw(tile, max(0, at - tile * size), min(size, stop - tile * size))

            stream._share(task, n, 0, None)
        if partial:
            tile = end - 1
            counts, cols, values, obs = self._draw(tile, 0, size)
            offsets = np.zeros(size + 1, dtype=np.int64)
            np.cumsum(counts, out=offsets[1:])
            self._kept = (tile, (counts, cols, values, obs, offsets))
            parts.append(_slice(self._kept[1], max(0, at - tile * size), stop - tile * size))
        return parts
