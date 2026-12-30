"""
Sampling and decoding in one loop of sdim's native module (docs/design/sample-and-decode.md).

Internal: `shepherd.worker.run_batch` uses it for the decoders with `_loop_tables`. `count_errors` gives what `sample_sparse` and `decode_shots_sparse` give for the same
sampler and shots, and leaves the sampler at the same place. It draws, decodes and counts one tile of shots at a time on every
thread, so its memory does not grow with the number of shots.
"""

from __future__ import annotations

import operator
from typing import NamedTuple

import numpy as np

from shepherd.decoders import _threads
from shepherd.decoders._jit import sdim_native

# The shots that a native call leaves come back as arrays. A call has so many tiles that they take about this many bytes if it
# leaves all of its shots.
_LEFT_BYTES = 64 << 20
# A run of fewer tiles takes the two ordinary calls. The loop draws whole tiles, which costs more than a few shots.
_FEWEST_TILES = 1
# The shots of two ordinary calls in a longer run, once the loop leaves more than half of the shots.
_APART = 1 << 14


class Counts(NamedTuple):
    """
    What `count_errors` found in `shots` shots: the wrong predictions, the shots that post-selection drops, and those with a
    cluster above `max_cluster_cells`. `predictions` has a row for each shot, or is None.
    """

    shots: int
    errors: int
    discards: int
    sparse_path_shots: int
    predictions: np.ndarray | None


def _tables(decoder, shots: int) -> tuple | None:
    """
    The tables and limits of a decoder for `sample_decode` and `shots` more shots, or None for one that the loop does not take,
    or not yet.
    """
    # Of the class itself: a subclass can decode in another way.
    tables = type(decoder).__dict__.get("_loop_tables")
    return None if tables is None else tables(decoder, shots)


def _team() -> int:
    """The threads of a call that names none: those of sdim, and one in a worker process, which has others beside it."""
    from multiprocessing import parent_process

    from sdim._lazy_jit import thread_count

    return thread_count() if parent_process() is None else 1


def _decoded(decoder, offsets, detectors, values, observables: int) -> tuple:
    """(predictions, whether each shot had a large cluster) of the decoder's own call."""
    if not hasattr(decoder, "decode_shots_sparse"):     # "none"
        shots = len(offsets) - 1
        return np.zeros((shots, observables), dtype=np.int64), np.zeros(shots, dtype=np.bool_)
    found = decoder.decode_shots_sparse(offsets, detectors, values)
    large = getattr(decoder, "last_sparse_rows", None)
    return found, np.zeros(len(found), dtype=np.bool_) if large is None else large


def _decoded_left(decoder, offsets, detectors, values, observables: int) -> tuple:
    """`_decoded` for the shots that a native call left."""
    ask = getattr(decoder, "_loop_left", None)      # what the decoder does with a shot that its kernel leaves
    if ask is None:
        return _decoded(decoder, offsets, detectors, values, observables)
    return ask(offsets, detectors, values), np.zeros(len(offsets) - 1, dtype=np.bool_)


def _two_calls(events, decoder, shots: int, mask, observables: int, predictions: bool) -> Counts:
    """`count_errors` with the sampler's sparse rows and the decoder's own call."""
    rows, obs = events._sparse(shots, events._dtype, 0)
    offsets, found, values = rows.offsets, rows.detector_index, rows.value
    if mask is not None:
        before = np.concatenate(([0], np.cumsum(mask[found])))
        kept = before[offsets[1:]] == before[offsets[:-1]]
        sizes = np.diff(offsets)
        cells = np.repeat(kept, sizes)
        offsets, found, values = np.concatenate(([0], np.cumsum(sizes[kept]))), found[cells], values[cells]
        obs = obs[kept]
    predicted, large = _decoded(decoder, offsets, found, values, observables)
    wrong = int((predicted != obs).any(axis=1).sum())
    return Counts(shots, wrong, shots - len(obs), int(np.count_nonzero(large)), predicted if predictions else None)


def count_errors(sampler, decoder, shots: int, *, postselect=None, predictions: bool = False,
                 threads: int | None = None) -> Counts | None:
    """
    Draws the next `shots` shots of a compiled sampler, decodes them and counts the logical errors. None, with nothing drawn,
    for a sampler or decoder that the loop does not take, or not yet.

    Args:
        sampler: A sampler of `DetectorErrorModel.compile_sampler` for the model that the decoder was compiled for.
        decoder: The compiled decoder.
        shots: The number of shots.
        postselect: As for `sample_sparse`. A shot with such a detector fired is a discard, and no error.
        predictions: Whether to return the prediction of each shot. Not with `postselect`.
        threads: The most threads, by default as many as sdim uses, and one in a process that `multiprocessing` started.

    Raises:
        ValueError: The number of shots is negative, the sampler and the decoder are of different sizes, or `predictions` is
            given with `postselect`. Also what the decoder raises for a shot.
    """
    from sdim._dem_event_sampler import EventDemSampler
    from sdim.dem import _postselect_indices

    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"cannot draw {shots} shots")
    if predictions and postselect is not None:
        raise ValueError("the shots that postselect drops have no predictions")
    native = getattr(sdim_native(), "sample_decode", None)
    tables = None if native is None or type(sampler) is not EventDemSampler else _tables(decoder, shots)
    if tables is None:
        return None
    q, detectors, observables = sampler._dimension, sampler._num_detectors, sampler._num_observables
    if decoder.num_observables != observables or getattr(decoder, "num_detectors", detectors) != detectors \
            or getattr(decoder, "dimension", q) != q:
        raise ValueError("the sampler and the decoder are of different models")
    mask = None
    if postselect is not None:
        mask = np.zeros(detectors, dtype=np.bool_)
        mask[_postselect_indices(postselect, detectors)] = True
    threads = _team() if threads is None else _threads.check_threads(threads)
    out = np.zeros((shots, observables), dtype=np.int64) if predictions else None

    def run(events) -> Counts | None:
        rows = events._rows
        if rows is None:
            return None
        size = events.plan.shots
        if shots < _FEWEST_TILES * size:
            return _two_calls(events, decoder, shots, mask, observables, predictions)
        # A shot that is left has its number, an offset, a detector and a value for each fired one, and its observables. An
        # event fires about two detectors.
        room = 16 + 32 * rows.events + 8 * observables
        step = max(threads, int(_LEFT_BYTES / (room * size))) * size
        errors = discards = large = done = 0
        pays = True
        while done < shots:
            if not pays:
                now = min(shots - done, _APART)
                part = _two_calls(events, decoder, now, mask, observables, predictions)
                errors, discards, large = errors + part.errors, discards + part.discards, large + part.sparse_path_shots
                if out is not None:
                    out[done:done + now] = part.predictions
                done += now
                continue
            first = events._next
            now = min(shots - done, step - first % size)
            events._check(-(-(first + now) // size))
            wrong, dropped, big, left, offsets, found, values, obs = native(
                rows, *tables, first, now, q, detectors, observables, mask, None if out is None else out[done:done + now],
                threads, events._isa)
            if len(left):
                part, big_part = _decoded_left(decoder, offsets, found, values, observables)
                wrong += int((part != obs.reshape(len(left), observables)).any(axis=1).sum())
                big += int(np.count_nonzero(big_part))
                if out is not None:
                    out[done + left] = part
            errors, discards, large = errors + wrong, discards + dropped, large + big
            events._next = first + now
            done += now
            pays = 2 * len(left) <= now
        return Counts(shots, errors, discards, large, out)

    return sampler._in_one_loop(run)
