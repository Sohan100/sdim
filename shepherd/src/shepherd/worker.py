"""
worker.py -- what each worker process does: sample a batch from a task's DEM, decode it, and
count the errors.

The collector starts every worker with `init_worker`, which hands it the DEM and decoder of every
task once. After that each batch is just `run_batch(strong_id, shots)`, so DEMs are not sent
again with every batch. The first batch of a task in a worker compiles the DEM sampler and the
decoder; later batches of that task reuse them. With a decoder cache directory, cacheable decoders
are loaded from it instead of compiled (see decoder_cache.py).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from sdim.dem import DetectorErrorModel, GeneratorLineModel

from shepherd import _loop_task, decoder_cache
from shepherd.decoder import _loop_table_builder
from shepherd.stats import AnonTaskStats
from shepherd.task import compile_task_sampler, decoder_model, is_magic_model

# Compiled (sampler, decoder) pairs kept per worker. Older ones are dropped beyond this.
MAX_COMPILED_TASKS = 8

# Batches from this size can take the loop that samples and decodes tile by tile (decoders/_sample_decode.py).
_LOOP_SHOTS = 1024
# A larger batch whose decoder is not ready for the loop goes the other way in pieces of so many shots or detector values.
_APART_SHOTS, _APART_VALUES = 1 << 12, 1 << 23

# A fault-count stratum is drawn in chunks of at most this many detector and observable values
# (a multiple of 256 shots, and at least 256 shots), so a batch's memory does not grow with it.
FAULT_COUNT_CHUNK_VALUES = 1 << 22


@dataclass(frozen=True)
class WorkerTask:
    """What a worker needs to know about a task. Sent to each worker once, at startup."""

    strong_id: str
    dimension: int
    dem: Any        # DetectorErrorModel, the MagicDetectorErrorModel of a circuit with T gates, or a LoopModel
    decoder: str
    postselection: tuple[int, ...]
    # What the decoder is compiled from (`shepherd.task.decoder_model`), built by the collecting
    # process so that no worker builds it again. None: the worker builds it from `dem`.
    decoder_model: Any = None
    # `Task.correction`: "exact" corrects each prediction after decoding (`sdim.magic.ExactCorrector`);
    # "r2b" and "optimal" sample and score through `sdim.magic.MagicLoop`.
    correction: str = "first_order"
    # The `sdim.magic.MagicOperatorModel` of a task with correction "r2b" or "optimal", else None.
    operator_model: Any = None
    # The most shots that a worker will be asked for in all, or 0 if that is not known. Only the way depends on it, not the law.
    expected_shots: int = 0


@dataclass
class _Compiled:
    sampler: Any   # CompiledDemSampler or MagicSampler: cannot be pickled, so it is made inside the worker
    decoder: Any   # CompiledDecoder
    postselection: np.ndarray
    dimension: int
    # The sdim.magic.ExactCorrector of a task with correction="exact", else None.
    corrector: Any = None
    # Whether the sampler and the decoder are those of a `LoopModel`.
    by_passes: bool = False
    # The sdim.magic.MagicLoop of a task with correction "r2b" or "optimal", which is then also the sampler.
    loop: Any = None
    rng: Any = None


class WorkerState:
    """
    The tasks and decoders one worker may be asked to run, and what it has compiled so far.

    A worker process has one (see `init_worker`). A `collect` that runs its batches in the calling
    process makes one for that call and hands it to each batch, so calls that nest (a decoder that
    collects) or overlap in threads never see each other's tasks or decoders.
    """

    def __init__(self, tasks: dict[str, WorkerTask], custom_decoders: dict[str, Any],
                 decoder_cache_dir: Path | None = None):
        self.tasks = dict(tasks)
        self.decoders = dict(custom_decoders)
        self.compiled: OrderedDict[str, _Compiled] = OrderedDict()
        self.cache_dir = decoder_cache_dir


# The state of this worker process, for batches that are given none.
_state = WorkerState({}, {})


def init_worker(tasks: dict[str, WorkerTask], custom_decoders: dict[str, Any],
                decoder_cache_dir: Path | None = None) -> None:
    """Process initializer: stores the tasks and decoders this worker may be asked to run."""
    global _state
    _state = WorkerState(tasks, custom_decoders, decoder_cache_dir)


def _resolve_decoder(name: str, state: WorkerState) -> Any:
    if name in state.decoders:
        return state.decoders[name]
    # Imported here so a run with only custom decoders never imports the registry's modules.
    from shepherd.decoder import Decoder
    decoder = Decoder.lookup(name)()
    state.decoders[name] = decoder
    return decoder


def sampler_dtype(compiled_decoder: Any) -> Any:
    """
    The dtype the worker samples a task in, for its compiled decoder.

    "auto" (the narrowest unsigned dtype that holds q - 1, uint8 up to q = 256) when the decoder
    takes narrow detections, or deduplicates syndromes so that only the distinct rows are
    converted to int64 (see `decode_batch`). Narrow arrays make sampling, postselection and
    finding the distinct syndromes faster. Any other decoder gets every row as int64, so the
    worker samples int64 for it, and the decoder gets the sampler's arrays with no copy.
    """
    if (getattr(compiled_decoder, "takes_narrow_detections", False)
            or getattr(compiled_decoder, "deduplicate_syndromes", True)):
        return "auto"
    return np.dtype(np.int64)


def _get_compiled(strong_id: str, state: WorkerState | None = None, by_passes: bool = True) -> _Compiled:
    """The compiled task, which is kept. Without `by_passes` it is made anew, from the written-out model."""
    state = _state if state is None else state
    if by_passes and strong_id in state.compiled:
        state.compiled.move_to_end(strong_id)
        return state.compiled[strong_id]
    task = state.tasks[strong_id]
    decoder = _resolve_decoder(task.decoder, state)
    if isinstance(task.dem, _loop_task.LoopModel):
        # Neither of the two writes the passes out. The model is written out where one of them does not take it.
        compiled_decoder = task.dem.decoder(decoder) if by_passes else None
        sampler = None if compiled_decoder is None else task.dem.sampler()
        if sampler is not None:
            compiled = _Compiled(sampler, compiled_decoder, np.zeros(0, dtype=np.int64), task.dimension, by_passes=True)
            _keep_compiled(state, strong_id, compiled)
            return compiled
        task = replace(task, dem=task.dem.written())
    # A Clifford task's DEM is its own decoder model; a task with T gates gives first-order lines.
    model = task.decoder_model if task.decoder_model is not None else decoder_model(task.dem, decoder)
    if state.cache_dir is not None and decoder_cache.is_cacheable(decoder):
        compiled_decoder = decoder_cache.load_or_compile(state.cache_dir, decoder, model)
    else:
        compiled_decoder = decoder.compile_decoder_for_dem(model)
    if task.correction in ("r2b", "optimal"):
        compiled = _loop_compiled(task, compiled_decoder, model)
        _keep_compiled(state, strong_id, compiled)
        return compiled
    corrector = None
    if task.correction == "exact" and not needs_fired(compiled_decoder):
        # A decoder that reads the fired faults ("genie") predicts from the exact law of those faults already.
        corrector = _exact_corrector(task, compiled_decoder, model)
    compiled = _Compiled(
        # seed=None: fresh entropy, so every worker draws its own stream. With a narrow dtype,
        # decode_batch and run_batch widen to int64 where unsigned arithmetic would wrap around:
        # in uint8, (0 - 1) % 3 is 255 % 3 = 0.
        sampler=compile_task_sampler(task.dem, sampler_dtype(compiled_decoder)),
        decoder=compiled_decoder,
        postselection=np.asarray(task.postselection, dtype=np.int64),
        dimension=task.dimension,
        corrector=corrector,
    )
    _keep_compiled(state, strong_id, compiled)
    return compiled


def _keep_compiled(state: WorkerState, strong_id: str, compiled: _Compiled) -> None:
    """Keeps a compiled task for later batches, dropping the oldest beyond MAX_COMPILED_TASKS."""
    state.compiled[strong_id] = compiled
    while len(state.compiled) > MAX_COMPILED_TASKS:
        state.compiled.popitem(last=False)


def _loop_compiled(task: WorkerTask, compiled_decoder: Any, model: Any) -> _Compiled:
    """
    The loop of a task with correction "r2b" or "optimal": a `sdim.magic.MagicLoop` on the circuit's
    operator model with fresh entropy, which samples the shots with their fired faults and scores
    the decoder's hypothesis under the rule.
    """
    if task.operator_model is None:
        raise ValueError(f"correction={task.correction!r} needs the operator model of the circuit")
    if not needs_fired(compiled_decoder):
        if not isinstance(model, GeneratorLineModel):
            raise ValueError(f"decoder {task.decoder!r} reads no mechanisms (reads_mechanisms = False), so it "
                             f"names no lines of the first-order model, which correction={task.correction!r} reads")
        if not callable(getattr(compiled_decoder, "decode_shots_with_lines", None)):
            raise ValueError(f"decoder {task.decoder!r} does not name the lines of its correction "
                             f"(decode_shots_with_lines), which correction={task.correction!r} reads")
    from sdim.magic import compile_loop
    loop = compile_loop(task.operator_model, seed=None)
    return _Compiled(sampler=loop, decoder=compiled_decoder, postselection=np.asarray(task.postselection,
                                                                                      dtype=np.int64),
                     dimension=task.dimension, loop=loop, rng=np.random.default_rng())


def run_loop_batch(compiled: _Compiled, shots: int, rule: str) -> tuple[int, int]:
    """
    Samples `shots` shots through the task's `MagicLoop`, decodes them and draws their failures.

    The decoder names its lines (`decode_shots_with_lines`), read as a hypothesis; "genie"
    takes the faults that fired. Each kept shot fails with probability 1 - pass, pass =
    Pr(observables = prediction | detectors, faults, correction) of `MagicLoop.score`, which is
    0 or q**-k: a shot with pass 0 or 1 draws nothing.

    Returns:
        tuple: (errors, discards).
    """
    loop = compiled.loop
    det, obs, status, discards = loop.sample(shots, postselect=compiled.postselection)
    if len(det) == 0:
        return 0, int(discards)
    if needs_fired(compiled.decoder):
        hypothesis = status.faults
    else:
        rows = det if getattr(compiled.decoder, "takes_narrow_detections", False) else det.astype(np.int64)
        _, shot_ptr, line, power = compiled.decoder.decode_shots_with_lines(rows)
        hypothesis = loop.read_lines(shot_ptr, line, power)
    passes = loop.score(status, hypothesis=hypothesis, correction=rule)
    certain = (passes == 0.0) | (passes == 1.0)
    errors = int((passes[certain] == 0.0).sum())
    unsure = passes[~certain]
    if len(unsure):
        errors += int((compiled.rng.random(len(unsure)) >= unsure).sum())
    return errors, int(discards)


def _exact_corrector(task: WorkerTask, compiled_decoder: Any, model: Any) -> Any:
    """
    The `sdim.magic.ExactCorrector` of a task with correction="exact", once its decoder is checked.

    The decoder must have been compiled on the first-order lines of the task's model (`model`),
    and name the lines behind each correction (`decode_shots_with_lines`), so that the corrector
    reads them as lines of that same model, which it takes rather than building it again.
    """
    if not is_magic_model(task.dem):
        raise ValueError("correction='exact' is for a task with T gates, whose model is a "
                         "MagicDetectorErrorModel")
    if not isinstance(model, GeneratorLineModel):
        raise ValueError(f"decoder {task.decoder!r} reads no mechanisms (reads_mechanisms = False), so it "
                         f"names no lines of the first-order model, which correction='exact' reads")
    if not callable(getattr(compiled_decoder, "decode_shots_with_lines", None)):
        raise ValueError(f"decoder {task.decoder!r} does not name the lines of its correction "
                         f"(decode_shots_with_lines), which correction='exact' reads")
    from sdim.magic import compile_corrector
    return compile_corrector(task.dem, lines=model)


def warm_decoder_cache(strong_id: str, state: WorkerState | None = None) -> None:
    """Compiles a task's decoder into the decoder cache, so other workers load it from there."""
    _get_compiled(strong_id, state)


def decode_batch(decoder: Any, detections: np.ndarray, num_observables: int,
                 corrector: Any = None) -> np.ndarray:
    """
    Runs the decoder, decoding each distinct syndrome once when the decoder allows it.

    `detections` may have any integer dtype (the sampler's, uint8 for q <= 256). The decoder gets
    them as int64, as `CompiledDecoder.decode_shots` promises, unless it sets
    `takes_narrow_detections`. With deduplication the distinct syndromes are found in the given
    dtype, which is faster for a narrow one, and only those are converted. With a `corrector`
    (the `sdim.magic.ExactCorrector` of a task with correction="exact"), each row's prediction is
    `decode_exact`'s; it depends on the syndrome alone, so deduplication gives the same.
    """
    return _decode_batch_counted(decoder, detections, num_observables, corrector)[0]


def decode_exact(decoder: Any, corrector: Any, detections: np.ndarray) -> np.ndarray:
    """
    The predictions of a decoder, corrected after decoding (a task with correction="exact").

    The decoder decodes the rows with the lines of its model behind each correction
    (`decode_shots_with_lines`), the corrector reads those lines as a hypothesis
    (`ExactCorrector.read_lines`), and the prediction of each row is the readout of largest
    probability given its hypothesis and its syndrome under the exact law
    (`ExactCorrector.correct`). The decoder's own prediction is the reference that `correct`
    returns for a row the hypothesis does not explain, and that it prefers among equally
    likely readouts (see `sdim.magic.ExactCorrector`).

    Args:
        decoder: A compiled decoder with `decode_shots_with_lines`, compiled on the corrector's
            first-order model (`corrector.lines`, or an equal model).
        corrector: The `sdim.magic.ExactCorrector` of the task's model.
        detections: (shots, num_detectors) integer array, as the decoder takes it.

    Returns:
        (shots, num_observables) int64 array of predictions in [0, q).
    """
    first_order, shot_ptr, line, power = decoder.decode_shots_with_lines(detections)
    first_order = np.asarray(first_order)
    _check_shape(first_order, detections.shape[0], corrector.num_observables)
    hypothesis = corrector.read_lines(shot_ptr, line, power)
    return corrector.correct(detections, hypothesis, first_order).predictions


def _ordered_rows(columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row indices in numeric lexicographic order and a mask of the first of each run."""
    # Compare the high byte first. Flip the sign bit on a private copy for signed integers.
    dtype = columns.dtype
    data = columns.astype(dtype.newbyteorder(">"), order="C", copy=dtype.kind == "i")
    if dtype.kind == "i":
        data.view(np.uint8)[:, ::dtype.itemsize] ^= 128
    keys = data.view(np.dtype((np.void, data.shape[1] * dtype.itemsize))).reshape(-1)
    order = keys.argsort(kind="stable")
    sorted_keys = keys[order]
    first = np.empty(len(keys), dtype=bool)
    first[0] = True
    first[1:] = sorted_keys[:-1] != sorted_keys[1:]
    return order, first


def _row_order(detections: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compare fewer columns in long records. Keep the complete rows for the decoder."""
    shots, width = detections.shape
    if shots >= 8 and width >= 2048:
        # A unique prefix fixes a row's final place. Sort all the tied rows together by their
        # full keys. They stay in the same prefix groups and fill exactly the places left.
        order, first = _ordered_rows(detections[:, :256])
        tied = ~first
        tied[:-1] |= ~first[1:]
        count = np.count_nonzero(tied)
        if count == 0:
            return order, first
        if 4 * count <= shots:
            subset = order[tied]
            within, first[tied] = _ordered_rows(detections[subset])
            order[tied] = subset[within]
            return order, first
    if shots >= 8 and width >= 256:
        # At low noise there can be very few columns with any events. A column of zeros
        # cannot break a tie, even when it comes between two of those columns.
        active = np.flatnonzero(np.bitwise_or.reduce(detections, axis=0))
        if active.size == 0:
            order = np.arange(shots)
            return order, order == 0
        if 4 * active.size < width:
            return _ordered_rows(detections[:, active])
    return _ordered_rows(detections)


def _distinct_indices(detections: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the distinct integer rows in numeric order, and the row of each shot."""
    shots, width = detections.shape
    if shots == 1:
        return np.zeros(1, dtype=np.intp), np.zeros(1, dtype=np.intp)
    if width == 1:
        _, indices, inverse = np.unique(detections[:, 0], return_index=True, return_inverse=True)
        return indices, inverse.reshape(-1)
    order, first = _row_order(detections)
    inverse = np.empty(shots, dtype=np.intp)
    inverse[order] = np.cumsum(first) - 1
    return order[first], inverse


def _matching_in_parts(decoder: Any, detections: np.ndarray, indices: np.ndarray) -> np.ndarray | None:
    """Keep only a piece of a large sorted copy during matching, in the same order."""
    import sys
    from shepherd.decoder import Decoder

    # Only this built-in decoder. A user decoder may observe the batch size, and its
    # last_sparse_rows has to refer to all distinct rows at once. Matching is optional.
    module = sys.modules.get(Decoder._lazy["pymatching"])
    if (type(decoder) is not getattr(module, "CompiledMatchingDecoder", None) or decoder.dimension == 2
            or "decode_shots" in vars(decoder) or hasattr(decoder, "last_sparse_rows")
            or not decoder.takes_narrow_detections):
        return None
    step = max(1, _APART_VALUES // detections.shape[1])
    out = np.empty((indices.size, decoder.num_observables), dtype=np.int64)
    for start in range(0, indices.size, step):
        block = indices[start:start + step]
        out[start:start + step] = decoder.decode_shots(detections[block])
    return out


def _decode_batch_counted(decoder: Any, detections: np.ndarray, num_observables: int,
                          corrector: Any = None) -> tuple[np.ndarray, int]:
    """
    `decode_batch`, and the number of shots the decoder solved on its sparse path. A decoder
    reports them by setting `last_sparse_rows` in `decode_shots`: one boolean per row it was
    given. The count is over the shots, so a distinct syndrome counts once for every shot that
    has it. It is 0 for a decoder without that attribute.
    """
    shots = detections.shape[0]

    if shots == 0:
        return np.zeros((0, num_observables), dtype=np.int64), 0

    def sparse_rows(rows: int) -> np.ndarray | None:
        mask = getattr(decoder, "last_sparse_rows", None)
        if mask is None or np.shape(mask) != (rows,):
            return None
        return np.asarray(mask, dtype=bool)

    def for_decoder(rows: np.ndarray) -> np.ndarray:
        if getattr(decoder, "takes_narrow_detections", False):
            return rows
        return rows.astype(np.int64, copy=False)

    def decode(rows: np.ndarray) -> np.ndarray:
        if corrector is not None:
            return decode_exact(decoder, corrector, rows)
        return np.asarray(decoder.decode_shots(rows))
    
    if getattr(decoder, "deduplicate_syndromes", True) and detections.shape[1] > 0:
        if detections.dtype == np.uint8:
            # A bytewise comparison has the same order as a lexicographic
            # comparison of uint8s. One opaque value per shot also keeps
            # embedded and trailing zeros, without a dtype field per detector.
            width = detections.shape[1]
            rows = np.ascontiguousarray(detections).view(np.dtype((np.void, width))).reshape(-1)
            distinct, inverse = np.unique(rows, return_inverse=True)
            unique = distinct.view(np.uint8).reshape(-1, width)
        elif detections.dtype.itemsize > 1 and detections.dtype.kind in "iu":
            indices, inverse = _distinct_indices(detections)
            if corrector is None and indices.size * detections.shape[1] > _APART_VALUES:
                predictions = _matching_in_parts(decoder, detections, indices)
                if predictions is not None:
                    _check_shape(predictions, indices.size, num_observables)
                    return predictions[inverse], 0
            unique = detections[indices]
        else:
            unique, inverse = np.unique(detections, axis=0, return_inverse=True)
        predictions = decode(for_decoder(unique))
        _check_shape(predictions, unique.shape[0], num_observables)
        mask = sparse_rows(unique.shape[0])
        inverse = inverse.reshape(-1)
        return predictions[inverse], 0 if mask is None else int(mask[inverse].sum())

    predictions = decode(for_decoder(detections))
    _check_shape(predictions, shots, num_observables)
    mask = sparse_rows(shots)
    return predictions, 0 if mask is None else int(mask.sum())


def _use_sparse_rows(decoder: Any) -> bool:
    """Decoders that accept either form can prefer the faster dense sampler."""
    return (callable(getattr(decoder, "decode_shots_sparse", None))
            and not getattr(decoder, "prefers_dense_samples", False))


def _decode_sparse_batch_counted(decoder: Any, sparse: Any, num_observables: int) -> tuple[np.ndarray, int]:
    """
    `_decode_batch_counted` for a batch in the sampler's sparse form, through the decoder's
    `decode_shots_sparse`.

    `sparse` holds `offsets`, `detector_index` (strictly increasing within a shot) and `value`,
    as `CompiledDemSampler.sample_sparse` returns them. With `deduplicate_syndromes` the shots
    with no defect share one decoded row, which is the only syndrome found without reading the
    rows: so the empty syndrome is decoded once, as on the dense path, and the predictions and
    the count of shots on the decoder's sparse path are those of the dense path. Other repeated
    syndromes are decoded once per shot, which gives the same predictions, since a decoder
    answers the same syndrome the same way.
    """
    offsets = np.asarray(sparse.offsets, dtype=np.int64)
    shots = offsets.shape[0] - 1
    if shots == 0:
        return np.zeros((0, num_observables), dtype=np.int64), 0
    detectors, values = sparse.detector_index, sparse.value
    counts = np.diff(offsets)
    rows = np.arange(shots)
    if getattr(decoder, "deduplicate_syndromes", True):
        nonempty = counts > 0
        n_rows = int(nonempty.sum())
        if n_rows < shots:
            # One empty row at the end stands for every shot without a defect.
            offsets = np.zeros(n_rows + 2, dtype=np.int64)
            np.cumsum(counts[nonempty], out=offsets[1:n_rows + 1])
            offsets[-1] = offsets[-2]
            rows = np.full(shots, n_rows, dtype=np.int64)
            rows[nonempty] = np.arange(n_rows)
    predictions = np.asarray(decoder.decode_shots_sparse(offsets, detectors, values))
    _check_shape(predictions, offsets.shape[0] - 1, num_observables)
    mask = getattr(decoder, "last_sparse_rows", None)
    sparse_path_shots = 0
    if mask is not None and np.shape(mask) == (offsets.shape[0] - 1,):
        sparse_path_shots = int(np.asarray(mask, dtype=bool)[rows].sum())
    return predictions[rows], sparse_path_shots


def _check_shape(predictions: np.ndarray, shots: int, num_observables: int) -> None:
    if predictions.shape != (shots, num_observables):
        raise ValueError(f"decode_shots returned shape {predictions.shape}, expected "
                         f"({shots}, {num_observables})")


def needs_fired(compiled_decoder: Any) -> bool:
    """
    Whether a compiled decoder reads the fired mechanisms of each shot (`needs_fired = True`).

    Such a decoder has `decode_shots_fired(detections, fired, sampler)`: `detections` as for
    `decode_shots`, `fired` the `FiredMechanisms` of those shots, one list per row in order, and
    `sampler` the task's `CompiledDemSampler`, whose `apply_fired` replays a list. The worker then
    asks the sampler for the lists and decodes every shot, without deduplicating syndromes, since
    two shots with one syndrome can have different lists. Other decoders never get lists, and
    their path and speed do not change.
    """
    return bool(getattr(compiled_decoder, "needs_fired", False))


def decode_fired(decoder: Any, detections: np.ndarray, fired: Any, sampler: Any,
                 num_observables: int) -> np.ndarray:
    """Runs a decoder that `needs_fired` on a batch and its fired lists, and checks the shape."""
    predictions = np.asarray(decoder.decode_shots_fired(detections, fired, sampler))
    _check_shape(predictions, detections.shape[0], num_observables)
    return predictions


def _wrong(predictions: np.ndarray, observables: np.ndarray, d: int) -> np.ndarray:
    """One bool per shot: whether any predicted observable differs from the sampled one mod q."""
    # In int64: with unsigned observables, predictions - observables would wrap around.
    return ((predictions - observables.astype(np.int64)) % d != 0).any(axis=1)


@dataclass(frozen=True)
class _SparseRows:
    """Dense rows in the form of `CompiledDemSampler.sample_sparse`, for `decode_shots_sparse`."""

    offsets: np.ndarray
    detector_index: np.ndarray
    value: np.ndarray


def _sparse_rows(detections: np.ndarray) -> _SparseRows:
    """The non-zero detectors of each row, in increasing order: one pass over the dense rows."""
    rows, cols = np.nonzero(detections)
    offsets = np.zeros(detections.shape[0] + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=detections.shape[0]), out=offsets[1:])
    return _SparseRows(offsets, cols.astype(np.int64), detections[rows, cols])


def run_fault_count_batch(strong_id: str, strata: list[tuple[int, int]], state: WorkerState | None = None
                          ) -> tuple[str, AnonTaskStats, list[tuple[int, int, int, int]]]:
    """
    Draws and decodes shots of a task with a fixed fault count, for each (k, shots) of `strata`.

    `CompiledDemSampler.sample_with_fault_count(k, shots)` draws dense rows for each stratum
    with the task's post-selection. A decoder that `needs_fired` also gets the fired lists.
    Otherwise, if the decoder provides `decode_shots_sparse` and `prefers_dense_samples` is
    false, the worker finds the non-zero detectors in one pass over the rows. Other decoders
    get dense rows, deduplicated if requested.

    Each stratum is drawn in chunks of `fault_count_chunk_shots` shots, so the memory of a
    batch is that of one chunk, about FAULT_COUNT_CHUNK_VALUES detector and observable values,
    whatever its size. A chunk is a multiple of 256 shots, the block of the sampler's
    fault-count stream, so a stratum returns the shots of a single call of the same size.

    Cost. `sample_with_fault_count` is dense per shot: it fills a row of num_detectors +
    num_observables values for every shot, which dominates for a big circuit, plus the k
    firings and their generator entries. Decoding then costs what it costs in `run_batch`, after
    one pass over each dense row for a sparse decoder. Nothing depends on q.

    Returns:
        The strong id, the totals of the batch, and (k, shots, errors, discards) per stratum.
    """
    state = _state if state is None else state
    if is_magic_model(state.tasks[strong_id].dem):
        raise ValueError("sampling='fault_count' is not supported for a circuit with T gates: its "
                         "task is sampled by sdim.magic, which draws no shots of a fixed fault count")
    if isinstance(state.tasks[strong_id].dem, _loop_task.LoopModel):    # its sampler draws no shots of a fixed fault count
        state.tasks[strong_id] = replace(state.tasks[strong_id], dem=state.tasks[strong_id].dem.written())
        state.compiled.pop(strong_id, None)
    compiled = _get_compiled(strong_id, state)
    start = time.perf_counter()
    chunk = fault_count_chunk_shots(compiled.sampler)
    per_k = []
    totals = AnonTaskStats()
    for k, shots in strata:
        errors = discards = sparse_path_shots = 0
        for lo in range(0, shots, chunk):
            e, dropped, sparse = _fault_count_chunk(compiled, k, min(chunk, shots - lo))
            errors += e
            discards += dropped
            sparse_path_shots += sparse
        per_k.append((int(k), int(shots), errors, discards))
        totals = totals + AnonTaskStats(shots=int(shots), errors=errors, discards=discards,
                                        sparse_path_shots=sparse_path_shots)
    totals.seconds = time.perf_counter() - start
    return strong_id, totals, per_k


def fault_count_chunk_shots(sampler: Any) -> int:
    """Shots per call of `sample_with_fault_count` in `run_fault_count_batch` for a sampler."""
    width = max(1, sampler.num_detectors + sampler.num_observables)
    return max(1, FAULT_COUNT_CHUNK_VALUES // width // 256) * 256


def _fault_count_chunk(compiled: _Compiled, k: int, shots: int) -> tuple[int, int, int]:
    """Draws and decodes one chunk of a stratum: (errors, discards, sparse_path_shots)."""
    if needs_fired(compiled.decoder):
        detections, observables, fired, discards = compiled.sampler.sample_with_fault_count(
            k, shots, return_fired=True, postselect=compiled.postselection)
        predictions = decode_fired(compiled.decoder, detections, fired, compiled.sampler,
                                   observables.shape[1])
        sparse_path_shots = 0
    else:
        detections, observables, discards = compiled.sampler.sample_with_fault_count(
            k, shots, postselect=compiled.postselection)
        if _use_sparse_rows(compiled.decoder):
            # As in run_batch, the decoder reads the non-zero detectors of each shot.
            predictions, sparse_path_shots = _decode_sparse_batch_counted(
                compiled.decoder, _sparse_rows(detections), observables.shape[1])
        else:
            predictions, sparse_path_shots = _decode_batch_counted(compiled.decoder, detections,
                                                                   observables.shape[1])
    errors = int(_wrong(predictions, observables, compiled.dimension).sum())
    return errors, int(discards), int(sparse_path_shots)


def _counted_in_one_loop(compiled: _Compiled, shots: int) -> AnonTaskStats | None:
    """The totals of a batch, without `seconds`, from the loop that samples and decodes, or None if it does not take the task."""
    # "none" has tables too, but reads no rows, and drawing dense ones for it is up to three times faster than the loop.
    if (shots < _LOOP_SHOTS or compiled.corrector is not None or _loop_table_builder(compiled.decoder) is None
            or not callable(getattr(compiled.decoder, "decode_shots_sparse", None))):
        return None
    from shepherd.decoders._sample_decode import count_errors
    found = count_errors(compiled.sampler, compiled.decoder, shots,
                         postselect=compiled.postselection if len(compiled.postselection) else None)
    return None if found is None else AnonTaskStats(shots=shots, errors=found.errors, discards=found.discards,
                                                    sparse_path_shots=found.sparse_path_shots)


def run_batch(strong_id: str, shots: int, state: WorkerState | None = None) -> tuple[str, AnonTaskStats]:
    """
    Samples `shots` shots of a task, decodes them, and counts errors and discards.

    `state` holds the task: that of the calling `collect` when it runs in one process, or None for
    the state of this worker process.
    """
    state = _state if state is None else state
    compiled = _get_compiled(strong_id, state)
    start = time.perf_counter()
    if compiled.loop is not None:
        errors, discards = run_loop_batch(compiled, shots, state.tasks[strong_id].correction)
        return strong_id, AnonTaskStats(shots=shots, errors=errors, discards=discards,
                                        seconds=time.perf_counter() - start)
    totals = AnonTaskStats()
    while compiled.by_passes:
        done, errors = _loop_task.count_errors(compiled.sampler, compiled.decoder, shots - totals.shots,
                                               state.tasks[strong_id].expected_shots)
        totals = totals + AnonTaskStats(shots=done, errors=errors)
        if totals.shots >= shots:
            totals.seconds = time.perf_counter() - start
            return strong_id, totals
        # So many events are for the whole graph. From here on it goes as for a circuit without loops.
        paused = time.perf_counter()
        try:
            compiled = _get_compiled(strong_id, state, by_passes=False)
        except MemoryError:
            compiled.decoder._whole_fails = True        # it only saves time
        start += time.perf_counter() - paused
    while True:
        left = shots - totals.shots
        part = _counted_in_one_loop(compiled, left)
        if part is None:
            part = _counted_apart(compiled, _shots_apart(compiled, left))
        totals = totals + part
        if totals.shots >= shots:
            break
    totals.seconds = time.perf_counter() - start
    return strong_id, totals


def _shots_apart(compiled: _Compiled, shots: int) -> int:
    """How many of the next `shots` shots to sample and then decode: all, or some if the loop may take the others after them."""
    if shots <= _APART_SHOTS or _loop_table_builder(compiled.decoder) is None:
        return shots
    return min(shots, max(_APART_SHOTS, _APART_VALUES // max(1, compiled.sampler.num_detectors)))


def _counted_apart(compiled: _Compiled, shots: int) -> AnonTaskStats:
    """The totals of a batch, without `seconds`, from a call of the sampler and one of the decoder."""
    # The sampler drops the shots in which a post-selected detector is non-zero. `shots` counts the
    # attempted shots, so the stream and the statistics are those of sampling them all and filtering.
    if needs_fired(compiled.decoder):
        # The decoder reads each shot's fired mechanisms, so it gets the dense rows with their lists.
        detections, observables, fired, discards = compiled.sampler.sample(
            shots, return_fired=True, postselect=compiled.postselection)
        predictions = decode_fired(compiled.decoder, detections, fired, compiled.sampler,
                                   observables.shape[1])
        sparse_path_shots = 0
    # The exact sampler of a circuit with T gates has no sparse form, so its batches are dense,
    # as are those corrected after decoding.
    elif (compiled.corrector is None and _use_sparse_rows(compiled.decoder)
            and callable(getattr(compiled.sampler, "sample_sparse", None))):
        # The decoder reads the non-zero detectors of each shot, so the batch never becomes a dense
        # (shots, num_detectors) array. The shots are those of the dense path for the same stream.
        sparse, observables, discards = compiled.sampler.sample_sparse(
            shots, postselect=compiled.postselection)
        predictions, sparse_path_shots = _decode_sparse_batch_counted(compiled.decoder, sparse,
                                                                      observables.shape[1])
    else:
        detections, observables, discards = compiled.sampler.sample(
            shots, postselect=compiled.postselection)
        # Only a decoder that opts in itself can skip sorting its sampled rows. A subclass may decode
        # differently, and an exact correction can make solving the same syndrome twice expensive.
        choose = type(compiled.decoder).__dict__.get("_matching_draws")
        draws = choose(compiled.decoder, detections) if compiled.corrector is None and choose is not None else None
        if draws is not None:
            rows, inverse = draws
            predictions = compiled.decoder.decode_shots(rows)
            _check_shape(predictions, len(rows), observables.shape[1])
            if inverse is not None:
                predictions = predictions[inverse]
            sparse_path_shots = 0
        else:
            predictions, sparse_path_shots = _decode_batch_counted(compiled.decoder, detections,
                                                                   observables.shape[1], compiled.corrector)
    wrong = _wrong(predictions, observables, compiled.dimension)
    return AnonTaskStats(shots=shots, errors=int(wrong.sum()), discards=discards, sparse_path_shots=sparse_path_shots)
