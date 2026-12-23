"""
Sparse detector rows without a dense array between: from the events of the event sampler, and from dense rows that a
walk has drawn.

`sample_sparse(stream, shots)` gives the next shots of an `EventStream` as `SparseDetectors`. They are the rows that
`stream.sample` would give next, value for value, and calls of both kinds continue the one stream. The native kernel
(native/src/poisson_sparse.cpp) marks the columns that the events of a shot touch and reads the row back from the
marks. Without the extension a tile at a time is drawn as packed rows, at most `_poisson_plan.MAX_TILE_BYTES` of them,
and read. Neither holds a value for each detector of each shot of a call.

`sparsify` and `sparsify_packed` turn dense rows into the same form.
"""

from __future__ import annotations

import numpy as np

from . import _backend
from ._lazy_jit import _kernel
from .dem import SparseDetectors, _no_sparse, _sparsify

# Fewer shots than this of a tile that no call has read are drawn alone, without count tables.
_FEW_SHOTS = 32
# The rows of the tile that a call ended in are kept, so that the next call does not draw it again.
_NATIVE_VALUES = (np.uint8, np.uint16, np.uint32, np.int64)


def sparsify(det, dtype) -> SparseDetectors:
    """The sparse rows of dense detector rows, with values of `dtype`."""
    native = _backend._native()
    if (native is not None and type(det) is np.ndarray and det.dtype.type in _NATIVE_VALUES
            and det.dtype.isnative and det.flags.c_contiguous and det.flags.aligned):
        offsets, cols, values = native.rows_nonzeros(det)
        return SparseDetectors(offsets, cols, values.astype(dtype, copy=False))
    rows = _sparsify(det)
    return rows._replace(value=rows.value.astype(dtype, copy=False))


def sparsify_packed(rows, dtype) -> SparseDetectors:
    """The sparse rows of little-endian bit-packed detector rows with zero padding bits, with values 1 of `dtype`."""
    from .dem import _packed_nonzeros

    native = _backend._native()
    offsets, cols = (native.packed_nonzeros if native is not None else _packed_nonzeros)(rows)
    return SparseDetectors(offsets, cols, np.ones(len(cols), dtype=dtype))


@_kernel(nogil=True)
def _scan_rows(rows, columns, detectors, bits):
    """
    The non-zero columns of rows of bits (`bits`) or of residues: for each row the number of non-zero detectors, then
    their indices and values, and the columns from `detectors` on as dense observables.
    """
    shots = rows.shape[0]
    counts = np.zeros(shots, dtype=np.int64)
    obs = np.zeros(shots * (columns - detectors), dtype=np.uint32)
    for r in range(shots):
        for c in range(columns):
            v = (rows[r, c >> 3] >> (c & 7)) & 1 if bits else rows[r, c]
            if v:
                if c < detectors:
                    counts[r] += 1
                else:
                    obs[r * (columns - detectors) + c - detectors] = v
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


def _draw(stream, first: int, n_tiles: int, begin: int, end: int, few: bool = False):
    """
    (counts, columns, values, observables) of the shots begin .. end - 1, counted from the first shot of tile `first`,
    of the tiles first .. first + n_tiles - 1. Values are None at q = 2, where each is 1. With `few` (one tile) the
    shots are drawn alone, and the result is None if they need the count tables.
    """
    p = stream.plan
    q = p.dimension
    detectors, observables = stream._columns
    native = _backend._native()
    if stream._rows is not None and native is not None:
        if not few:
            _ensure_counts(stream)
            p = stream.plan
        nprime = stream._nprime
        from . import _poisson_plan as rules

        return native.poisson_sparse(p.blocks, p.cells, p.counts, p.guide, p.entries, p.entry, p.choice, p.choices,
                                     p.factors, p.mean, p.shots, int(stream._start), int(stream._gamma),
                                     stream._stream, q, nprime, rules.values_per_word(q), detectors + observables,
                                     detectors, first, n_tiles, begin, end, few, stream._isa)
    if few:
        return None
    # One tile at a time: its packed rows are the only dense array.
    parts = []
    for j in range(n_tiles):
        lo, hi = max(0, begin - j * p.shots), min(p.shots, end - j * p.shots)
        if lo >= hi:
            continue
        rows = stream.tiles(first + j, 1, 1)
        counts, cols, values, obs = _scan_rows(rows[lo:hi], detectors + observables, detectors, q == 2)
        parts.append((counts, cols, None if q == 2 else values, obs))
    return _join(parts) if parts else (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                                       None if q == 2 else np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.uint32))


def _ensure_counts(stream) -> None:
    """A plan with count tables. The native dense kernel makes its own, and keeps them to itself."""
    if len(stream.plan.guide) or not len(stream.plan.blocks):
        return
    with stream._counts_lock:
        if not len(stream.plan.guide):
            from ._poisson_build import build_plan

            stream.plan = build_plan(stream._dem, True)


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

    def __init__(self, dem, seed=None, stream=None, isa: str | None = None):
        import threading

        from ._poisson_build import build_plan
        from ._poisson_kernel import EventStream

        self.stream = EventStream(dem, seed, plan=build_plan(dem, True), isa=isa) if stream is None else stream
        self.stream._dem = dem
        self.stream._counts_lock = threading.Lock()
        # The tile whose rows are kept and its rows, and the tile of which a few shots were drawn alone.
        self._kept = (-1, None)
        self._begun = -1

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
        observables = stream._columns[1]
        obs = np.zeros((shots, observables), dtype=dtype)
        size = p.shots
        with stream._lock:
            first, stop = stream._next, stream._next + shots
            stream._check(-(-stop // size))
            if not len(p.blocks) or not stream._stride or not shots:
                stream._next = stop
                return _no_sparse(shots, dtype), obs
            parts = []
            at = first
            tile = at // size
            if self._kept[0] == tile:
                hi = min(stop - tile * size, size)
                parts.append(_slice(self._kept[1], at - tile * size, hi))
                at = tile * size + hi
            elif (stream._rows is not None and shots <= min(_FEW_SHOTS, size // 2) and at % size + shots <= size
                  and tile != self._begun and tile != self._kept[0] + 1):
                self._begun = tile
                drawn = _draw(stream, tile, 1, at % size, at % size + shots, few=True)
                if drawn is not None:
                    parts.append(drawn)
                    at = stop
            if at < stop:
                parts.extend(self._tiles(at, stop))
            stream._next = stop
        counts, cols, values, flat = _join(parts)
        offsets = np.zeros(shots + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        values = np.ones(len(cols), dtype=dtype) if values is None else values.astype(dtype, copy=False)
        obs[...] = flat.reshape(obs.shape)
        return SparseDetectors(offsets, cols, values), obs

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
                parts[lo] = _draw(stream, begin + lo, hi - lo, max(0, at - (begin + lo) * size),
                                  min((hi - lo) * size, stop - (begin + lo) * size))

            stream._share(task, n, 0, None)
        out = [part for part in parts if part is not None]
        if partial:
            tile = end - 1
            counts, cols, values, flat = _draw(stream, tile, 1, 0, size)
            offsets = np.zeros(size + 1, dtype=np.int64)
            np.cumsum(counts, out=offsets[1:])
            kept = (counts, cols, values, flat, offsets)
            self._kept = (tile, kept)
            out.append(_slice(kept, max(0, at - tile * size), stop - tile * size))
        return out
