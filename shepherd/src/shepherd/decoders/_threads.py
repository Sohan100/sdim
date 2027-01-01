"""
Batches of decoding on several threads.

The work is split by shots. Each chunk of shots gets its own arrays, the native kernels
(`decode_match`, `decode_match_sparse`, `fired_detectors`, `decode_growth`) read tables that
nothing writes and release the GIL, and no lock is taken inside them. The predictions of a shot
do not depend on the other shots of its batch, so they are the same for any number of threads.

PyMatching keeps the GIL while it decodes, and a `Matching` object is not safe to call from two
threads. The shots that the native matcher leaves to it (those with two corrections of least
weight that move the observables differently) are therefore decoded after the threads have
finished, on the calling thread. So is everything that only the numba kernels can do.

A batch is decoded on the calling thread alone when it is small. Otherwise its first shots are decoded
there and timed, and each thread that starts must have `_SECONDS_PER_THREAD` of the rest.

Threads are started for each call and joined before it returns. Starting and joining four takes
about 0.23 ms, and inside a call the last one can start later than that. On four cores, batches of
10 to 40 ms on one thread reached 0.53 to 0.85 of the speed-up of four forked processes. Longer
batches reached at least 0.74 of it, and at least 0.78 at code distances of 11 and more.
"""

from __future__ import annotations

import os
import time

import numpy as np

from sdim.dem import _run_tasks

from shepherd.decoder import checked_sparse_rows
from shepherd.decoders._jit import jit_enabled, sdim_native

# A batch of fewer shots than this is one chunk, so the plain call takes it.
FEWEST_SHOTS = 128
# The most threads of a call, or the number of cores the process may use if that is larger. It
# lets a test ask for more threads than a small machine has cores.
_MOST_THREADS = 16
# The shots decoded on the calling thread, and timed, before any thread starts. A probe that
# takes under `_PROBE_SECONDS` is mostly the fixed cost of a call, so `_PROBE_MORE` further
# shots are then timed for the estimate.
_PROBE = 64
_PROBE_MORE = 192
_PROBE_SECONDS = 3e-4
# The least decoding, on one thread, for each thread. Starting threads and passing the
# interpreter lock among them cost about a millisecond on a busy machine.
_SECONDS_PER_THREAD = 2e-3
# A batch with fewer detector entries than this (shots times detectors) is left to the plain
# call without timing it: splitting a call of well under a millisecond costs a tenth of it.
_MIN_ENTRIES = 1 << 20
# Chunks per thread, so a thread that draws cheap shots takes more of them, and the fewest
# shots of a chunk, so the Python work around a kernel call stays small beside it.
_CHUNKS_PER_THREAD = 4
_MIN_CHUNK = 64
# The most bytes of detector values that one chunk covers, which bounds a chunk's arrays.
_MAX_CHUNK_ENTRIES = 1 << 22


def _cores() -> int:
    """The number of cores this process may use."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def check_threads(threads) -> int:
    """`threads` as an int of at least 1, cut to the most threads a call starts."""
    if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)):
        raise TypeError(f"threads must be an integer, not {type(threads).__name__}")
    if threads < 1:
        raise ValueError(f"threads must be at least 1, not {threads}")
    if threads > _MOST_THREADS:
        threads = min(threads, max(_MOST_THREADS, _cores()))
    return int(threads)


def _short(detections) -> bool:
    """
    Whether a batch of dense rows is too small for threads, whatever its syndromes, or is not a
    2-D array, which the plain call then refuses. It comes before anything else, so that a call
    for a few shots costs what the plain call costs.
    """
    shape = getattr(detections, "shape", ())
    return len(shape) != 2 or shape[0] < FEWEST_SHOTS or shape[0] * shape[1] < _MIN_ENTRIES


def _probe(decode, shots: int) -> tuple[list, int, float]:
    """
    `decode(first, past)` of the first shots on the calling thread. Returns what the calls gave,
    the shots they covered, and the estimated seconds of one thread for the others.
    """
    began = time.perf_counter()
    found = [decode(0, _PROBE)]
    took, timed, done = time.perf_counter() - began, _PROBE, _PROBE
    if took < _PROBE_SECONDS and shots - done >= 2 * _PROBE_MORE:
        began = time.perf_counter()
        found.append(decode(done, done + _PROBE_MORE))
        took, timed, done = time.perf_counter() - began, _PROBE_MORE, done + _PROBE_MORE
    return found, done, took / timed * (shots - done)


def _usable(threads: int, seconds: float) -> int:
    """`threads`, or fewer when `seconds` of decoding cannot keep that many busy."""
    if _SECONDS_PER_THREAD <= 0:
        return threads
    return max(1, min(threads, int(seconds / _SECONDS_PER_THREAD)))


def _bounds(begin: int, end: int, threads: int, width: int) -> list[tuple[int, int]]:
    """The chunks of the shots begin .. end - 1, each as (first, past the last)."""
    shots = end - begin
    count = min(threads * _CHUNKS_PER_THREAD, max(1, shots // _MIN_CHUNK))
    count = max(count, -(-shots * max(1, width) // _MAX_CHUNK_ENTRIES))
    count = min(count, shots)
    edges = [begin + shots * k // count for k in range(count + 1)]
    return list(zip(edges[:-1], edges[1:]))


def _run(chunk, bounds: list, threads: int) -> list:
    """`chunk(first, past)` of every pair in `bounds` on up to `threads` threads, in order."""
    found = [None] * len(bounds)

    def task(i: int) -> None:
        found[i] = chunk(*bounds[i])

    _run_tasks(task, len(bounds), threads)
    return found


# -- matching ------------------------------------------------------------------------------------

def _matching_tables(decoder, seconds: float) -> bool:
    """
    Whether `decode_match` can take the shots of `decoder`, making its tables first if the
    `seconds` of decoding ahead pay for that. The same conditions as `_certifies`, without
    `fast`, which is free to use the matcher here: where every correction of least weight moves
    the same observables, any exact matcher gives that prediction.
    """
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

    # The matcher reads the detector bytes as little-endian words.
    if not (np.little_endian and decoder._batch and jit_enabled() and 0 < decoder.num_observables <= 64
            and hasattr(sdim_native(), "decode_match")):
        return False
    if decoder._certified is None:
        decoder._build_lift()
        if seconds < 2 * decoder._build_cost(True):
            return False
        made = matching._masks_and_tables(decoder)
        if made:
            decoder._near = matching._match_tables(decoder, made[1])
            if decoder._near is not None:
                decoder._few = matching._few_rows(decoder, decoder._near)
        decoder._certified = made
    return decoder._certified is not False and decoder._near is not None


def _predict_left(decoder, out: np.ndarray, left: list, packed, row_bytes: int) -> None:
    """
    Fills out[left] with PyMatching's predictions. `left` holds the shot numbers each chunk left to
    it, and `packed(rows)` gives their bit-packed rows. The rows are read from the input a block
    at a time, so no more than one block of them is held, however many shots are left.
    """
    rows = np.concatenate(left)
    step = max(1, _MAX_CHUNK_ENTRIES // max(1, row_bytes))
    for start in range(0, rows.size, step):
        block = rows[start:start + step]
        out[block] = decoder._predict_packed(packed(block))


def decode_matching(decoder, detections: np.ndarray, threads: int) -> np.ndarray:
    """
    `CompiledMatchingDecoder.decode_shots` on up to `threads` threads, with the same
    predictions. Only the native matcher runs on the threads: a decoder it does not take (q
    above 2, edges that need the lift, no native module) decodes on the calling thread.
    """
    if (threads == 1 or _short(detections) or not decoder._num_nodes or not decoder.num_observables
            or not (isinstance(detections, np.ndarray) and detections.dtype.kind in "biu")):
        return decoder.decode_shots(detections)
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

    matching._check_shape(detections, decoder.num_detectors)
    shots = detections.shape[0]
    out = np.empty((shots, decoder.num_observables), dtype=np.int64)

    def alone(first: int, past: int) -> None:
        out[first:past] = decoder.decode_shots(detections[first:past])

    _, done, seconds = _probe(alone, shots)
    threads = _usable(threads, seconds)
    if threads == 1 or not _matching_tables(decoder, seconds):
        alone(done, shots)
        return out

    match = sdim_native().decode_match
    near, keep = decoder._near, decoder._certified[4]
    width = keep.shape[0]
    no = decoder.num_observables
    weights = matching._NO_WEIGHTS
    booleans = ()
    if detections.dtype.kind == "b":
        # A boolean is true whatever its byte is.
        if matching._reads_booleans():
            booleans = (True,)
        else:
            detections = detections.view(np.uint8) != 0

    def chunk(first: int, past: int):
        block = detections[first:past]
        count = past - first
        if block.dtype.itemsize == 1 and block.shape[1] >= 8 * width and block.shape[1] % 8 == 0:
            src = np.ascontiguousarray(block).view(np.uint64)
            if not src.flags.aligned:       # bytes can start anywhere, the matcher reads words
                src = src.copy()
        elif block.dtype.itemsize == 1:
            # Bit 0 of each byte is x mod 2, and `keep` clears the bytes past the last node.
            src = np.zeros((count, width), dtype=np.uint64)
            columns = min(block.shape[1], 8 * width)
            np.copyto(src.view(np.uint8)[:, :columns], block[:, :columns], casting="unsafe")
        else:
            src = matching._fired_mod2(block, decoder._matchable, padded=True).base.view(np.uint64)
        predicted = np.zeros((count, no), dtype=np.int64)
        packed = np.empty((count, -(-width // 8)), dtype=np.uint64)
        rest = np.empty(count, dtype=np.int64)
        left = match(near, src, keep, packed, predicted, rest, weights, *booleans)
        out[first:past] = predicted
        return rest[:left] + first

    def left_rows(rows: np.ndarray) -> np.ndarray:
        block = detections[rows, :decoder._num_nodes]
        fired = block.view(np.uint8) != 0 if block.dtype.kind == "b" else block & 1
        fired[:, ~decoder._matchable] = 0
        return np.packbits(fired.astype(np.uint8, copy=False), axis=1, bitorder="little")

    found = _run(chunk, _bounds(done, shots, threads, detections.shape[1]), threads)
    _predict_left(decoder, out, found, left_rows, detections.shape[1])
    return out


def decode_matching_sparse(decoder, shot_ptr, detectors, values, threads: int) -> np.ndarray:
    """`CompiledMatchingDecoder.decode_shots_sparse` on up to `threads` threads, as `decode_matching`."""
    if threads == 1 or (size := np.size(shot_ptr) - 1) < FEWEST_SHOTS or size * decoder.num_detectors < _MIN_ENTRIES:
        return decoder.decode_shots_sparse(shot_ptr, detectors, values)
    ptr, idx, val = checked_sparse_rows(shot_ptr, detectors, values, decoder.num_detectors, decoder.dimension)
    shots = len(ptr) - 1

    def part(first: int, past: int):
        low, high = ptr[first], ptr[past]
        return ptr[first:past + 1] - low, idx[low:high], val[low:high]

    if not decoder._num_nodes or not decoder.num_observables:
        return decoder.decode_shots_sparse(ptr, idx, val)
    out = np.empty((shots, decoder.num_observables), dtype=np.int64)

    def alone(first: int, past: int) -> None:
        out[first:past] = decoder.decode_shots_sparse(*part(first, past))

    _, done, seconds = _probe(alone, shots)
    threads = _usable(threads, seconds)
    if (threads == 1 or not hasattr(sdim_native(), "decode_match_sparse")
            or not _matching_tables(decoder, seconds)):
        alone(done, shots)
        return out

    match = sdim_native().decode_match_sparse
    near, matchable = decoder._near, decoder._matchable
    predictions = (True,) if getattr(near, "has_unread", False) else ()
    nodes, no = decoder._num_nodes, decoder.num_observables
    row_bytes = (nodes + 7) // 8

    def kept(events, amounts) -> np.ndarray:
        """Which events are fired nodes of the matching graph."""
        keep = (amounts & 1).astype(bool)
        if nodes < decoder.num_detectors:
            keep &= events < nodes
        if not matchable.all():
            keep[keep] = matchable[events[keep]]
        return keep

    def chunk(first: int, past: int):
        offsets, events, amounts = part(first, past)
        keep = kept(events, amounts)
        if not keep.all():
            counts = np.zeros(len(keep) + 1, dtype=np.int64)
            np.cumsum(keep, out=counts[1:])
            offsets, events = counts[offsets], events[keep]
        count = past - first
        predicted = np.zeros((count, no), dtype=np.int64)
        packed = np.empty((count, row_bytes), dtype=np.uint8)
        rest = np.empty(count, dtype=np.int64)
        left = match(near, np.ascontiguousarray(offsets), np.ascontiguousarray(events), packed, predicted, rest,
                     *predictions)
        out[first:past] = predicted
        return rest[:left] + first

    def left_rows(rows: np.ndarray) -> np.ndarray:
        counts = ptr[rows + 1] - ptr[rows]
        shot = np.repeat(np.arange(rows.size), counts)
        at = np.repeat(ptr[rows] - (np.cumsum(counts) - counts), counts) + np.arange(shot.size)
        keep = kept(idx[at], val[at])
        shot, events = shot[keep], idx[at][keep]
        packed = np.zeros((rows.size, row_bytes), dtype=np.uint8)
        np.bitwise_or.at(packed, (shot, events >> 3), (1 << (events & 7)).astype(np.uint8))
        return packed

    # A chunk holds one bit-packed row per shot, so the chunks are bounded by that too.
    width = max(row_bytes, int(ptr[-1]) // shots)
    found = _run(chunk, _bounds(done, shots, threads, width), threads)
    _predict_left(decoder, out, found, left_rows, row_bytes)
    return out


# -- union find ----------------------------------------------------------------------------------

def decode_union_find(decoder, detections: np.ndarray, threads: int) -> np.ndarray:
    """`CompiledUnionFind.decode_shots` on up to `threads` threads, with the same predictions."""
    if threads == 1 or _short(detections):
        return decoder.decode_shots(detections)
    detections = np.asarray(detections)
    growth = decoder._native_growth()
    if growth is None or detections.shape[1] != decoder.num_detectors:
        return decoder.decode_shots(detections)
    from shepherd.decoders import union_find

    scan = union_find._private_scan(decoder, detections, growth)
    if scan is not None:
        return _union_find(decoder, growth, detections.shape[0], detections.shape[1],
                           lambda a, b: union_find._scanned(scan, detections[a:b], decoder.dimension),
                           threads, private=True)
    return _union_find(decoder, growth, detections.shape[0], detections.shape[1],
                       lambda first, past: decoder._fired(detections[first:past]), threads)


def decode_union_find_sparse(decoder, shot_ptr, detectors, values, threads: int) -> np.ndarray:
    """`CompiledUnionFind.decode_shots_sparse` on up to `threads` threads, with the same predictions."""
    if threads == 1 or (size := np.size(shot_ptr) - 1) < FEWEST_SHOTS or size * decoder.num_detectors < _MIN_ENTRIES:
        return decoder.decode_shots_sparse(shot_ptr, detectors, values)
    ptr, idx, val = checked_sparse_rows(shot_ptr, detectors, values, decoder.num_detectors, decoder.dimension)
    shots = len(ptr) - 1
    growth = decoder._native_growth()
    if growth is None:
        return decoder.decode_shots_sparse(ptr, idx, val)

    def part(first: int, past: int):
        low, high = ptr[first], ptr[past]
        return ptr[first:past + 1] - low, idx[low:high], val[low:high]

    return _union_find(decoder, growth, shots, max(1, int(ptr[-1]) // shots), part, threads)


def _union_find(decoder, growth, shots: int, width: int, part, threads: int, *, private=False) -> np.ndarray:
    """
    Union find of `shots` shots. `part(first, past)` gives the CSR form of those shots. What the
    native kernel leaves goes to the numba kernel afterwards, on the calling thread, and the
    decoder's `last_sparse_rows` and counts are set as `_decode_sparse` sets them.
    """
    from shepherd.decoders import union_find

    grow = sdim_native().decode_growth
    out = np.zeros((shots, decoder.num_observables), dtype=np.int64)
    large = np.zeros(shots, dtype=np.bool_)
    defer = union_find._defer_unread(decoder, growth)
    settings = (union_find.ENUM_CAP, decoder.max_cluster_cells, union_find.DENSE_FALLBACK_MAX_CELLS,
                union_find.MAX_SPARSE_NODES)

    def chunk(first: int, past: int):
        batch = part(first, past)
        rest = np.empty(past - first, dtype=np.int64)
        held = None
        if defer:
            pending = np.zeros(past - first, dtype=np.bool_)
            left = grow(growth, *batch, settings[1], settings[2], settings[0],
                        out[first:past], rest, large[first:past], pending)
            held = union_find._hold_unread(first, batch, pending, private)
        else:
            left = grow(growth, *batch, decoder.max_cluster_cells, union_find.DENSE_FALLBACK_MAX_CELLS,
                        union_find.ENUM_CAP, out[first:past], rest, large[first:past])
        rows = rest[:left]
        big = np.flatnonzero(large[first:past])
        return (rows + first, union_find._take_shots(rows, *batch) if left else None,
                union_find._take_shots(big, *batch) if big.size else None, held)

    found, done, seconds = _probe(chunk, shots)
    threads = _usable(threads, seconds)
    if threads == 1:
        found.append(chunk(done, shots))
    else:
        found += _run(chunk, _bounds(done, shots, threads, width), threads)

    info = np.zeros(3, dtype=np.int64)
    failed = -1
    sparse_rows = large.copy()
    left = [(rows, batch) for rows, batch, _, _ in found if batch is not None]
    if left:
        rows = np.concatenate([r for r, _ in left])
        batch = _joined([b for _, b in left])
        predicted = np.zeros((rows.size, decoder.num_observables), dtype=np.int64)
        was_sparse = np.zeros(rows.size, dtype=np.bool_)
        failed = decoder._run_kernel(*batch, predicted, was_sparse, info)
        out[rows], sparse_rows[rows] = predicted, was_sparse
        failed = failed if failed < 0 else int(rows[failed])
    big = [b for _, _, b, _ in found if b is not None]
    uncounted = (_joined(big), settings) if big else None
    parts = [held for _, _, _, held in found if held is not None]
    if parts:
        state = union_find._DelayedSparse(grow, growth, settings, sparse_rows, uncounted, parts)
        union_find._remember_unread(decoder, state, info)
    else:
        union_find._remember(decoder, sparse_rows, tuple(info.tolist()), uncounted)
    if failed >= 0:
        raise ValueError(
            f"row {failed} of the detections passed to decode_shots: the sparse elimination "
            f"of a cluster above max_cluster_cells = {decoder.max_cluster_cells} needs more "
            f"than {union_find.MAX_SPARSE_NODES} non-zero entries, the most it can index. The "
            f"cluster's dense matrix is also above the {union_find.DENSE_FALLBACK_MAX_CELLS} cells "
            f"that the decoder falls back to. Decode at a lower error rate or a smaller distance.")
    return out


def _joined(batches: list) -> tuple:
    """Several CSR batches of shots as one."""
    ptr = [np.zeros(1, dtype=np.int64)]
    end = 0
    for shot_ptr, _, _ in batches:
        ptr.append(shot_ptr[1:] + end)
        end += shot_ptr[-1]
    return (np.concatenate(ptr), np.concatenate([b[1] for b in batches]),
            np.concatenate([b[2] for b in batches]))
