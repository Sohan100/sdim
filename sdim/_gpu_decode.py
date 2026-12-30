"""Private union-find trials for sampler rows that are already on the GPU."""

import ctypes
from functools import partial
import operator
import threading

import numpy as np

from . import _gpu
from . import _poisson_plan as rules
from ._gpu_results import GpuRows
from ._locks import IN_A_CALL, alone_under_lock

_PIECE_BYTES = 1 << 28


class DecodeArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "items", "rows", "stride", "detectors", "begin", "adjacent", "capacity", "members", "lookup", "answer")]


class CountArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "items", "rows", "stride", "detectors", "q", "answer", "counts")]


class GatherArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("items", "rows", "stride", "index", "packed")]


class SelectArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("items", "rows", "stride", "mask", "packed")]


class PrimeEventsArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "items", "rows", "stride", "detectors", "q", "mask", "fired")]


class PrimeDecodeArgs(ctypes.Structure):
    _fields_ = DecodeArgs._fields_ + [(name, ctypes.c_uint64) for name in (
        "q", "fired", "y", "z", "wall", "extra")]


def _observable_detectors(n, ptr, ends, obs, *, keep_closed=False, bad=None):
    """Keep parts with a label, and optionally those without a wall or with a conflicting edge."""
    marked = np.zeros(n, dtype=np.bool_)
    important = obs[:, 0] != 0
    if bad is not None:
        important |= bad
    seeds = ends[ptr[:-1][important]]
    if not keep_closed and not len(seeds):
        return marked
    # Each boundary ends at its own detector, so only two-ended edges connect
    # components. Hook larger roots to smaller ones, then flatten their trees.
    pairs = ptr[:-1][np.diff(ptr) == 2]
    left, right = ends[pairs], ends[pairs + 1]
    root = np.arange(n)
    while len(left):
        np.minimum.at(root, np.maximum(left, right), np.minimum(left, right))
        while not np.array_equal(root, root[root]):
            root = root[root]
        left, right = root[left], root[right]
        separate = left != right
        left, right = left[separate], right[separate]
    if keep_closed:
        # A detector without any edge can never enter a correction.
        marked[root[ends]] = True
        boundary = ptr[:-1][np.diff(ptr) == 1]
        marked[root[ends[boundary]]] = False
    marked[root[seeds]] = True
    return marked[root]


def _detector_mask(decoder, n, stride, bad=None):
    """Project only when omitted clusters cannot exceed the CPU's matrix limit."""
    ptr, ends, obs = decoder._edge_ptr, decoder._edge_det, decoder._edge_obs
    keep = _observable_detectors(n, ptr, ends, obs, keep_closed=True, bad=bad)
    omitted = n - int(np.count_nonzero(keep))
    if not omitted:
        return None
    hidden_edges = np.count_nonzero(~keep[ends[ptr[:-1]]])
    if omitted * (int(hidden_edges) + 1) > 1 << 28:
        return None
    packed = np.zeros(stride, np.uint8)
    packed[:(n + 7) // 8] = np.packbits(keep, bitorder="little")
    return packed


def _capacity(n, capacity):
    if capacity is None:
        capacity = 64 if n <= 128 else 256 if n <= 2048 else 512
    capacity = operator.index(capacity)
    if not 1 <= capacity <= 4096 or capacity & (capacity - 1):
        raise ValueError("capacity must be a power of two from 1 to 4096")
    return capacity


def _graph(decoder, capacity):
    """Compact the unweighted CPU edges, preserving their observable labels and incidence order."""
    n = operator.index(decoder.num_detectors)
    if decoder.dimension != 2 or decoder.num_observables != 1 or decoder._weighting is not None:
        raise ValueError("the trial needs unweighted binary union-find with one observable")
    if not 0 <= n <= 16384:
        raise ValueError("the trial takes up to 16384 detectors")
    capacity = _capacity(n, capacity)

    ptr, ends, coef, obs = decoder._edge_ptr, decoder._edge_det, decoder._edge_coef, decoder._edge_obs
    if any(a.dtype != np.int64 for a in (ptr, ends, coef, obs)) or ptr.ndim != 1 or not len(ptr):
        raise ValueError("expected the int64 edge arrays of a compiled decoder")
    edges = len(ptr) - 1
    if capacity * (edges + 1) > 1 << 28:
        raise ValueError("a cluster could exceed the CPU's dense fallback limit")
    if (ends.ndim != 1 or coef.shape != ends.shape or obs.shape != (edges, 1) or ptr[0] != 0
            or ptr[-1] != len(ends) or (ptr < 0).any() or (ptr > len(ends)).any()):
        raise ValueError("inconsistent edge arrays")
    sizes = np.diff(ptr)
    if (sizes < 1).any() or (sizes > 2).any() or (ends < 0).any() or (ends >= n).any():
        raise ValueError("each edge must join one or two detectors in range")
    if (coef != 1).any() or (obs < 0).any() or (obs > 1).any():
        raise ValueError("edge coefficients and observable labels must be binary")
    pairs = ptr[:-1][sizes == 2]
    if (ends[pairs] == ends[pairs + 1]).any():
        raise ValueError("a two-ended edge needs different detectors")
    # Neighbor zero denotes a boundary. All real detector numbers are shifted up by one.
    adjacent = (np.repeat(obs[:, 0], sizes) << 15).astype(np.uint16)
    adjacent[pairs] |= (ends[pairs + 1] + 1).astype(np.uint16)
    adjacent[pairs + 1] |= (ends[pairs] + 1).astype(np.uint16)
    begin = np.empty(n + 1, dtype=np.uint32)
    begin[0] = 0
    np.cumsum(np.bincount(ends, minlength=n), out=begin[1:])
    return n, capacity, begin, adjacent[np.argsort(ends, kind="stable")]


class _Workspace:
    """One column per shot. After a launch the retry pass reuses both scratch arrays."""

    def __init__(self, gpu, count, capacity, stride, select=False, bits=0, wide=False):
        memory = self.memory = _gpu.Memory(gpu)
        try:
            self.count = count
            self.members = memory.room(4 * (capacity + 1) * count)
            self.lookup = memory.room(4 * capacity * count)
            answer_size = 4 * count if bits else count
            self.answer = memory.room(answer_size)
            self.selected = memory.room(count * (bits or stride)) if bits or select else None
            self.extra = memory.room(12 * (capacity + 1) * count) if wide else None
            self.host = memory.pinned(max(answer_size, stride))
            self.tried_larger_copy = False
        except BaseException:
            memory.close()
            raise


def _unpack(packed, detectors, q):
    if q == 2:
        return np.unpackbits(packed, axis=1, count=detectors, bitorder="little")
    # Even a single retry must not retain a view of reusable pinned storage.
    return packed.view(f"<u{rules.value_bytes(q)}")[:, :detectors].copy(order="C")


def _check_answer(answer, shots, q):
    if (type(answer) is not np.ndarray or answer.dtype != np.int64 or answer.shape != (shots, 1)
            or (answer < 0).any() or (answer >= q).any()):
        raise ValueError("the retry decoder must return one reduced int64 prediction per row")
    return answer


class _RetryBatch:
    """Copy the exceptional rows before their staging area is reused, then decode them in order."""

    def __init__(self, decode, detectors, out, q=2, *, parallel=False):
        self.q = q
        self.decode, self.detectors, self.out = decode, detectors, out
        self._parallel = parallel
        self._max_rows = (8 << 20) // max(1, detectors * rules.value_bytes(q))
        self.limit = min(8192, self._max_rows)
        self.used = 0
        self.rows = None
        self.errors = 0

    def add(self, first, indices, packed):
        if self.rows is None:
            # Amortize thread startup when the first gather alone fills several batches.
            # Keep the small allocation for rare retries and cap unpacked detectors at 8 MiB.
            if self._parallel and len(indices) > 8192:
                self.limit = min(32768 if self.q == 2 else 65536, self._max_rows)
            self.rows = np.empty((self.limit, packed.shape[1]), dtype=np.uint8)
            if self.out is not None:
                self.ids = np.empty(self.limit, dtype=np.intp)
        lo = 0
        while lo < len(indices):
            count = min(len(indices) - lo, self.limit - self.used)
            at = slice(self.used, self.used + count)
            self.rows[at] = packed[lo:lo + count]
            if self.out is not None:
                np.add(indices[lo:lo + count], first, dtype=np.intp, out=self.ids[at])
            self.used += count
            lo += count
            if self.used == self.limit:
                self.flush()

    def flush(self):
        if self.used:
            rows = self.rows[:self.used]
            values = _unpack(rows, self.detectors, self.q)
            answers = _check_answer(self.decode(values), self.used, self.q)
            if self.out is not None:
                self.out[self.ids[:self.used]] = answers
            else:
                if self.q == 2:
                    actual = (rows[:, self.detectors >> 3] >> (self.detectors & 7)) & 1
                else:
                    actual = rows.view(f"<u{rules.value_bytes(self.q)}")[:, self.detectors]
                self.errors += int(np.count_nonzero(answers[:, 0] != actual))
            self.used = 0


class _UnionFind:
    """Device companion of an unmodified compiled CPU decoder, owned together with it."""

    def __init__(self, decoder, gpu=None, *, capacity=None, prune=False, retry_threads=1):
        """Batch exceptional rows on CPU when the supplied decoder supports it."""
        if isinstance(retry_threads, (bool, np.bool_)):
            raise TypeError("retry_threads must be a positive integer")
        retry_threads = operator.index(retry_threads)
        if retry_threads < 1:
            raise ValueError("retry_threads must be positive")
        recover = getattr(decoder, "_decode_gpu_retries", None) if retry_threads > 1 else None
        self._retry_decode = None if recover is None else partial(recover, threads=retry_threads)
        begin, adjacent, mask, aux = self._prepare(decoder, capacity, prune)
        self._dtype = np.dtype(f"u{rules.value_bytes(self._q)}")
        self._cpu = decoder
        self._gpu = gpu = _gpu.device() if gpu is None else gpu
        self._lock = threading.RLock()
        self._work = None
        self.last_retries = 0
        with gpu.current():
            memory = self._memory = _gpu.Memory(gpu)
            try:
                self._mask = None if mask is None else memory.copy_of(mask)
                self._begin = memory.copy_of(begin)
                self._adjacent = memory.copy_of(adjacent)
                self._upload(memory, gpu, aux)
                self._gather = gpu.kernel("decode", "sdim_gather_rows")
                self._stream = memory.stream()
            except BaseException:
                memory.close()
                raise

    def _prepare(self, decoder, capacity, prune):
        self._n, self._capacity, begin, adjacent = _graph(decoder, capacity)
        self._q, self._bits, self._wide = 2, 0, False
        self._stride = rules.row_bytes(self._n + 1, 2)
        mask = _detector_mask(decoder, self._n, self._stride) if prune else None
        return begin, adjacent, mask, ()

    def _upload(self, memory, gpu, aux):
        if self._mask is not None:
            self._select = gpu.kernel("decode", "sdim_select_rows")
        self._kernel = gpu.kernel("decode", "sdim_union_find")

    def __reduce_ex__(self, protocol):
        raise TypeError("GPU decoders cannot be copied")

    def close(self):
        _gpu._check_process()
        alone_under_lock(self._lock, self._close)

    def _close(self):
        memory, self._memory = self._memory, None
        work, self._work = self._work, None
        try:
            if memory is not None:
                memory.close()
        finally:
            if work is not None:
                work.memory.close()

    def _reserve(self, shots):
        select = self._mask is not None
        unit = 8 * self._capacity + 5 + self._stride * (2 if select else 1)
        if self._bits:
            unit = 8 * self._capacity + 8 + self._bits + (12 * (self._capacity + 1) if self._wide else 0)
        tile = rules.tile_shots(self._n + 1, self._q)
        limit = _PIECE_BYTES // unit
        count = min(shots, max(1, limit // tile * tile))
        if self._work is not None:
            if self._work.count >= count:
                return self._work
            # A signal can interrupt close after the memory has been released.
            old, self._work = self._work, None
            old.memory.close()
        count = min(count, max(1, self._gpu.free_memory() // 8 // unit))
        while True:
            try:
                self._work = _Workspace(self._gpu, count, self._capacity, self._stride, select, self._bits, self._wide)
                return self._work
            except _gpu.GpuMemoryError:
                if count == 1:
                    raise
                count //= 2

    def decode(self, rows: GpuRows) -> np.ndarray:
        """Return the CPU decoder's (shots, 1) int64 predictions for these resident rows."""
        _gpu._check_process()
        if type(rows) is not GpuRows:
            raise TypeError("expected packed rows from a GPU stream")
        # A callback while copying these rows must not wait behind their decoder.
        if rows._lock._is_owned():
            raise RuntimeError(IN_A_CALL)
        return alone_under_lock(self._lock, rows._read, self._decode, rows)

    def _count_errors(self, stream, shots):
        """Sample the next shots and return (wrong predictions, shots), retaining only exceptional rows."""
        from ._gpu_events import GpuEventStream

        _gpu._check_process()
        if type(stream) is not GpuEventStream:
            raise TypeError("expected a GPU event stream")
        if stream._lock._is_owned():
            raise RuntimeError(IN_A_CALL)
        return alone_under_lock(self._lock, stream._taken, shots, partial(self._draw, stream))

    def _draw(self, stream, first, shots):
        tiles = stream.tiles
        if self._memory is None:
            raise ValueError("the decoder was closed")
        if (tiles.gpu is not self._gpu or stream.columns != (self._n, 1) or tiles.plan.dimension != self._q
                or tiles._stride != self._stride or tiles._dtype != self._dtype):
            raise ValueError("the GPU or packed detector layout does not match")
        if not shots or tiles.empty:
            self.last_retries = 0
            return 0, shots
        pending = _RetryBatch(self._retry_decode or self._cpu.decode_shots, self._n, None, self._q,
                              parallel=self._retry_decode is not None)
        errors, retries = 0, 0

        def finish(args, piece, rooms, at):
            nonlocal errors, retries
            # The producer stream has finished this piece. The decoder must
            # return it before the next draw, including on an interruption.
            waits = _gpu.waits(self._gpu, [self._stream])
            try:
                bad, left = self._count_piece(piece.rows + args.first * args.stride, args.shots, pending)
            finally:
                _gpu.drain(waits)
            errors += bad
            retries += left

        stream.results._run(first, shots, lambda *args: None, finish)
        pending.flush()
        self.last_retries = retries
        return errors + pending.errors, shots

    def _count_piece(self, start, shots, pending):
        work = self._reserve(shots)
        if len(work.host) < 8:
            work.host = work.memory.pinned(8)
        kernel = self._gpu.kernel("decode", "sdim_count_predictions")
        errors, retries = 0, 0
        for first in range(0, shots, work.count):
            n = min(shots - first, work.count)
            at = start + first * self._stride
            self._predict(at, n, work)
            # Group j owns a word for 32 shots, reusing the released forest.
            size = 8 * ((n + 31) // 32)
            self._gpu.driver.cuMemsetD8Async(work.members, 0, size, self._stream)
            args = CountArgs(n, at, self._stride, self._n, self._q, work.answer, work.members)
            _gpu.launch(self._gpu, kernel, args, self._stream)
            words = self._copy(work, work.members, size).view(np.uint32).reshape(-1, 2)
            errors += int(words[:, 0].sum(dtype=np.uint64))
            if words[:, 1].any():
                mask = words[:, 1].copy().view(np.uint8)
                flagged = np.flatnonzero(np.unpackbits(mask, bitorder="little")).astype(np.uint32)
                retries += len(flagged)
                self._retry(at, None, work, flagged, pending, first)
        return errors, retries

    def _decode(self, rows):
        if self._memory is None:
            raise ValueError("the decoder was closed")
        if (rows.gpu is not self._gpu or rows._layout != (self._q, self._n, 1)
                or rows.dtype != self._dtype or len(rows.shape) != 2 or rows.shape[0] < 0
                or rows.shape[1] * self._dtype.itemsize != self._stride):
            raise ValueError("the GPU or packed detector layout does not match")
        shots = rows.shape[0]
        out = np.empty((shots, 1), np.int64)
        retries = 0
        if shots:
            with self._gpu.current():
                work = self._reserve(shots)
                waits = _gpu.waits(self._gpu, [self._stream])
                try:
                    retries = self._pieces(rows._at, out, work)
                finally:
                    _gpu.drain(waits)
        self.last_retries = retries
        return out

    def _pieces(self, at, out, work):
        retries = 0
        pending = None if self._retry_decode is None else _RetryBatch(self._retry_decode, self._n, out, self._q,
                                                                       parallel=True)
        for first in range(0, len(out), work.count):
            part = out[first:first + work.count]
            retries += self._piece(at + first * self._stride, part, work, pending, first)
        if pending is not None:
            pending.flush()
        return retries

    def _copy(self, work, at, size):
        driver = self._gpu.driver
        driver.cuMemcpyDtoHAsync_v2(work.host.ctypes.data, at, size, self._stream)
        driver.cuStreamSynchronize(self._stream)
        return work.host[:size]

    def _predict(self, at, n, work):
        inputs = at
        if self._mask is not None:
            inputs = work.selected
            mask = SelectArgs(n * self._stride, at, self._stride, self._mask, inputs)
            _gpu.launch(self._gpu, self._select, mask, self._stream)
        args = DecodeArgs(n, inputs, self._stride, self._n, self._begin, self._adjacent, self._capacity,
                          work.members, work.lookup, work.answer)
        _gpu.launch(self._gpu, self._kernel, args, self._stream)

    def _piece(self, at, out, work, pending, first):
        n = len(out)
        self._predict(at, n, work)
        values = self._copy(work, work.answer, n if self._q == 2 else 4 * n)
        if self._q != 2:
            values = values.view(np.uint32)
        out[:, 0] = values
        flagged = np.flatnonzero(values >= self._q).astype(np.uint32)
        if len(flagged):
            self._retry(at, out, work, flagged, pending, first)
        return len(flagged)

    def _retry(self, at, out, work, flagged, pending, first):
        # Copy just the exceptional rows. The staging area for flags now holds packed bytes.
        # Each gather has at most _PIECE_BYTES bytes and uses piece-local 32-bit row numbers.
        stride = self._stride
        # If retries split a copy, try a larger staging area once. Both the host
        # allocation and the existing device lookup columns bound the gather.
        if pending is not None and len(flagged) * stride > len(work.host) and not work.tried_larger_copy:
            work.tried_larger_copy = True
            size = min(1 << 18, 4 * self._capacity * work.count, stride * work.count)
            if size > len(work.host):
                try:
                    work.host = work.memory.pinned(size)
                except _gpu.GpuMemoryError:
                    pass
        batch = max(1, min(len(work.host), 4 * self._capacity * work.count) // stride)
        for lo in range(0, len(flagged), batch):
            ids = flagged[lo:lo + batch]
            size = len(ids) * stride
            if len(ids) == 1:
                packed = at + int(ids[0]) * stride
            else:
                self._gpu.driver.cuMemcpyHtoD_v2(work.members, ids.ctypes.data, ids.nbytes)
                args = GatherArgs(size, at, stride, work.members, work.lookup)
                _gpu.launch(self._gpu, self._gather, args, self._stream)
                packed = work.lookup
            data = self._copy(work, packed, size).reshape(-1, stride)
            if pending is None:
                detectors = _unpack(data, self._n, self._q)
                out[ids] = _check_answer(self._cpu.decode_shots(detectors), len(ids), self._q)
            else:
                pending.add(first, ids, data)


class _PrimeUnionFind(_UnionFind):
    """Unweighted odd-prime growth on one observable with exact whole-row retries."""

    def _prepare(self, decoder, capacity, prune):
        from ._gpu_prime import _prime_labels

        q, n = operator.index(decoder.dimension), operator.index(decoder.num_detectors)
        if q <= 2 or decoder.num_observables != 1 or decoder._weighting is not None:
            raise ValueError("expected unweighted odd-prime union-find with one observable")
        capacity = _capacity(n, capacity)
        ptr, ends = decoder._edge_ptr, decoder._edge_det
        if isinstance(ptr, np.ndarray) and ptr.ndim == 1 and capacity * ptr.size > 1 << 28:
            raise ValueError("a cluster could exceed the CPU's dense fallback limit")
        y, z, bad, walls = _prime_labels(q, n, ptr, ends, decoder._edge_coef, decoder._edge_obs)

        # The top bit marks an inconsistent interior edge. On a compact graph
        # the same bit on a terminal holds its normalized label.
        sizes = np.diff(ptr)
        pairs = ptr[:-1][sizes == 2]
        boundary = ptr[:-1][sizes == 1]
        adjacent = np.repeat(bad.astype(np.uint16) << 15, sizes)
        adjacent[pairs] |= (ends[pairs + 1] + 1).astype(np.uint16)
        adjacent[pairs + 1] |= (ends[pairs] + 1).astype(np.uint16)
        order = np.argsort(ends, kind="stable")
        self._wide = q > 4095 or bool(z.any()) or bool((walls > 1).any())
        if self._wide:
            wall = np.zeros(len(ends), np.uint32)
            wall[boundary] = walls
            aux = y, z, wall[order]
        else:
            adjacent[boundary] |= walls.astype(np.uint16) << 15
            aux = y, None, None
        begin = np.empty(n + 1, dtype=np.uint32)
        begin[0] = 0
        np.cumsum(np.bincount(ends, minlength=n), out=begin[1:])
        self._q, self._n, self._capacity = q, n, capacity
        self._stride = rules.row_bytes(n + 1, q)
        self._bits = rules.row_bytes(n + 1, 2)
        mask = _detector_mask(decoder, n, self._bits, bad) if prune else None
        return begin, adjacent[order], mask, aux

    def _upload(self, memory, gpu, aux):
        self._y, self._z, self._wall = (None if a is None else memory.copy_of(a) for a in aux)
        self._events = gpu.kernel("decode", "sdim_prime_events")
        self._kernel = gpu.kernel("decode", "sdim_prime_growth")

    def _predict(self, at, n, work):
        pack = PrimeEventsArgs(n * self._bits, at, self._stride, self._n, self._q, self._mask or 0, work.selected)
        _gpu.launch(self._gpu, self._events, pack, self._stream)
        args = PrimeDecodeArgs(n, at, self._stride, self._n, self._begin, self._adjacent, self._capacity,
                               work.members, work.lookup, work.answer, self._q, work.selected,
                               self._y, self._z or 0, self._wall or 0, work.extra or 0)
        _gpu.launch(self._gpu, self._kernel, args, self._stream)
