"""
Packed tiles of the event stream. Native samples of all sizes can use EventRows directly.
The thresholds in _poisson_kernel apply to every stream, including ones already in use.
"""

from __future__ import annotations

import operator

import numpy as np

from . import _backend
from . import _poisson_kernel as kernel
from . import _poisson_plan as rules
from ._locks import alone_under_lock


class Tiles:
    """Methods of EventStream in _poisson_kernel, installed there at first use."""

    def _draw(self, first: int, n_tiles: int, out) -> None:
        p = self.plan
        if self._rows is not None:
            self._rows.draw(first, n_tiles, out.view(np.uint8), self._isa)
            return
        from ._poisson_draw import _draw_tiles

        _draw_tiles(first, n_tiles, np.uint64(self._start), np.uint64(self._gamma), self._stream, p.dimension, p.shots,
                    self._stride, rules.values_per_word(p.dimension) if p.dimension > 1 else 1,
                    np.uint64(self._nprime), p.blocks, p.cells.reshape(-1), p.counts, p.guide, p.entries,
                    p.entry, p.choice, p.choices, p.factors, out)

    def tiles(self, first: int, n_tiles: int, threads: int | None = None) -> np.ndarray:
        """
        The packed rows of tiles first .. first + n_tiles - 1.

        Raises:
            ValueError: If the stream has no such tiles, or a number is negative.
            TypeError: If one is not an integer.
        """
        first, n_tiles = operator.index(first), operator.index(n_tiles)
        if first < 0 or n_tiles < 0:
            raise ValueError(f"Cannot draw {n_tiles} tiles from tile {first} on.")
        size, blocks = self.plan.shots, len(self.plan.blocks)
        self._check(first + n_tiles)
        if not blocks or not self._stride:
            return np.zeros((n_tiles * size, self._stride), dtype=self._dtype)
        out = _backend.output_empty((n_tiles * size, self._stride), self._dtype)
        flat = out.reshape(-1)

        def task(lo, hi):
            self._draw(first + lo, hi - lo, flat[lo * size * self._stride:hi * size * self._stride])

        self._share(task, n_tiles, n_tiles * self._tile_cost(), threads)
        return out

    def packed(self, shots: int, threads: int | None = None) -> np.ndarray:
        """The next `shots` rows: bits in little-endian order at q = 2, residues otherwise."""
        return alone_under_lock(self._lock, self._packed, shots, threads)

    def _packed(self, shots: int, threads: int | None) -> np.ndarray:
        """`packed` with the lock held."""
        shots, size = kernel._checked_shots(shots), self.plan.shots
        first, stop = self._next, self._next + shots
        tile, end = first // size, -(-stop // size)
        number, kept = self._kept
        head = []
        if number == tile and shots:
            head.append(kept[first % size:first % size + shots])
            tile += 1
        drawn = self.tiles(tile, max(0, end - tile), threads)
        if stop % size and end > tile:
            # A copy, so that the rows of a large call can be freed.
            self._kept = (end - 1, drawn[-size:].copy() if len(drawn) > size else drawn)
        self._next = stop
        skip = 0 if head else first % size
        body = drawn[skip:skip + shots - sum(map(len, head))]
        return np.concatenate(head + [body]) if head else body

    def _written(self, shots: int, dtype, bit_packed: bool, threads: int | None) -> tuple:
        """`_sample` without a native EventRows that takes the type."""
        det, obs = (_backend.output_empty((shots, (columns + 7) // 8 if bit_packed else columns), dtype)
                    for columns in self._columns)
        self._write(det, obs, bit_packed, threads)
        return det, obs

    def _write(self, det, obs, bit_packed: bool, threads: int | None = None) -> None:
        """The next len(det) shots in two arrays, a piece of `packed` rows at a time, so that a call needs little more memory."""
        shots, size, first = len(det), self.plan.shots, self._next
        self._check(-(-(first + shots) // size))
        q, width, (nd, no) = self.plan.dimension, self.plan.width, self._columns
        row_bytes = max(1, width if q == 2 and not bit_packed else self._stride * self._dtype.itemsize)
        tiles = max(kernel.thread_count() if threads is None else threads, kernel._PIECE_BYTES // (row_bytes * size), 1)
        lo, hi = 0, min(shots, tiles * size - first % size)
        try:
            # Keep the backward jump inside the rollback handler on Python 3.13.
            while True:
                if lo >= shots:
                    break
                rows = self._packed(hi - lo, threads)
                if q > 2 and bit_packed:
                    det[lo:hi] = np.packbits(rows[:, :nd], axis=1, bitorder="little")
                    obs[lo:hi] = np.packbits(rows[:, nd:], axis=1, bitorder="little")
                elif q > 2:
                    det[lo:hi], obs[lo:hi] = rows[:, :nd], rows[:, nd:]
                elif bit_packed:
                    whole, rest = divmod(nd, 8)
                    det[lo:hi] = rows[:, :det.shape[1]]
                    if rest:
                        det[lo:hi, whole] &= (1 << rest) - 1
                    last = np.unpackbits(rows[:, whole:], axis=1, count=rest + no, bitorder="little")
                    obs[lo:hi] = np.packbits(last[:, rest:], axis=1, bitorder="little")
                else:
                    rows = np.unpackbits(rows, axis=1, count=width, bitorder="little")
                    det[lo:hi], obs[lo:hi] = rows[:, :nd], rows[:, nd:]
                del rows
                lo, hi = hi, min(shots, hi + tiles * size)
        except BaseException:
            self._next = first
            raise

    def rows(self, shots: int, threads: int | None = None) -> np.ndarray:
        """The next `shots` rows as int64 residues, detectors first."""
        out = self.packed(shots, threads)
        if self.plan.dimension == 2:
            out = np.unpackbits(out, axis=1, count=self.plan.width, bitorder="little")
        return out.astype(np.int64)


def sparse_from_tiles(sampler, shots: int, dtype) -> tuple:
    """Sparse result of a sampler without native sparse rows. The sampler holds its lock."""
    from . import _dem_event_sampler as events

    obs = np.empty((shots, sampler._num_observables), dtype=dtype)
    parts = []
    bits = sampler._dimension == 2
    width = (sampler._num_detectors + 7) // 8 if bits else sampler._num_detectors * dtype.itemsize
    step = max(1, events._SPARSE_PIECE_BYTES // max(1, width * sampler._events.plan.shots)) * sampler._events.plan.shots
    # Restore the stream if drawing the pieces or joining them fails.
    before = sampler._events._next
    try:
        for lo in range(0, shots, step):
            part = obs[lo:lo + step]
            if bits:
                packed, ones = sampler._events.sample(len(part), bit_packed=True)
                part[...] = np.unpackbits(ones, axis=1, count=sampler._num_observables, bitorder="little")
                offsets, columns = events._packed_nonzeros(packed)
                parts.append(events._sparse_from_counts(np.diff(offsets), columns, np.ones(len(columns), dtype)))
            else:
                det = np.empty((len(part), sampler._num_detectors), dtype=dtype)
                sampler._events.fill(det, part, False)
                parts.append(events._sparsify(det))
        if not parts:
            return events._no_sparse(shots, dtype), obs
        return parts[0] if len(parts) == 1 else events._join_sparse(parts, dtype), obs
    except BaseException:
        sampler._events._next = before
        raise
