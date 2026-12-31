"""
_loop_task.py -- a task whose circuit repeats many rounds, without writing the rounds out.

Internal: `Task`, `collect` and `run_batch` use it, and its names may change. native/folded-decoder-graph.md has the
measurements.

sdim keeps the error model of a circuit with a REPEAT as one pass of the loop with its count. From that come the text that
`Task.strong_id` hashes, a decoder on a graph of a few passes (`decoders/_from_circuit.py`) and a sampler. The ids are those of
the written-out model, the shots have its law, and the predictions are its predictions. Everything that this way does not take
goes the way of the written-out model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# A thread draws and decodes about so many events at a time. The rows of more would leave the cache, which took up to a third
# longer with 65,000 of them, and with 8,000 the calls cost up to a quarter more (d = 3 to 9, 2,000 and 20,000 rounds, 4 cores).
_EVENTS = 20_000
# Nor do their rows take more than so many bytes while they are drawn, a bit for each detector at q = 2. With four times as many a
# batch took up to a third longer.
_BYTES = 3 << 20
# The pieces whose places in the stream are taken at a time.
_PIECES = 1024
# A loop of fewer passes than so many times those of the short model is written out, which takes no longer.
_FEWEST = 4
# A circuit of fewer operations than this goes the way without loops, before anything is loaded for the way by passes. Loading
# takes longer there than writing out the model. From `Task` to the end of a first batch of 1,000 shots, union-find, q = 2, 4 cores,
# Python 3.13, a new process each time, written out and by passes in ms: surface d = 3 41.1 and 44.7 at 89,000 operations, 48.0 and
# 39.2 at 111,000, repetition d = 9 31.5 and 33.0 at 98,000, 37.7 and 36.6 at 113,000.
_SMALLEST = 100_000
# With fewer lines than this a run of many shots for matching starts with the written-out model. At 20,000 shots, d = 3 and 9 and
# 37,000 and 59,000 lines the two set-ups cost 15 to 30 % of the run. With 87,000 to 140,000 lines the other way was faster or as fast.
_FEW_LINES = 80_000
# Only the longest loop is kept. A model that would still have more than this share of its detectors is written out.
_MOST_LEFT = 0.3


class LoopModel:
    """The error model of a circuit with a long loop, as the circuit was when this was made."""

    def __init__(self, circuit: Any, core: Any, folded: Any, block: int, short: int):
        self._circuit, self._core, self._folded = circuit, core, folded
        self._block, self._short = block, short
        self._shared = False
        self.dimension = folded.dimension
        # The model with a few passes. It has the gates, the tables and the observables of the whole one.
        self.few = folded.with_passes(block, short)
        passes, detectors, *_ = folded.blocks[block]
        self.num_detectors = self.few.num_detectors + (passes - short) * detectors
        self.num_observables = self.few.num_observables

    def written(self) -> Any:
        """The written-out DetectorErrorModel, a new one for each call."""
        model = self._folded._written(True)
        if model is None and self._is_current():        # too large for the walk
            from shepherd.task import circuit_model
            model = circuit_model(self._circuit)
        return self._folded.unroll() if model is None else model

    def share(self) -> None:
        """From now on every task with this LoopModel gets the same written-out model, as with a model given to all of them."""
        self._shared = True

    def shared_or_written(self) -> Any:
        """`written()`, or the model that another task got from here after `share`."""
        if not self._shared:
            return self.written()
        model = self.__dict__.get("_model")
        # Two threads may both write it out here, and then both get the one that was ready first.
        return self.__dict__.setdefault("_model", self.written()) if model is None else model

    def _is_current(self) -> bool:
        """Whether the circuit is still the one that this was made from."""
        from sdim._circuit_object import held_core
        held = held_core(self._circuit)
        return held is not None and held[0] is self._core

    def text_pieces(self):
        """`str(self.written())` as it stands inside a JSON string, in pieces of bytes, or None where it has to be written out."""
        from sdim._loop_model import text_pieces
        return text_pieces(self._folded, self._block, self._short)

    def sampler(self) -> Any | None:
        """A sampler with fresh entropy, or None."""
        from sdim._loop_model import LoopSampler
        return LoopSampler.of(self._folded)

    def soon_whole(self, decoder: Any, sampler: Any, shots: int) -> bool:
        """
        Whether so many shots make the matching decoder go over to the whole graph, of a circuit so small that starting with it
        takes less time than setting up both.
        """
        from sdim.dem import _held_mechanisms

        from shepherd.decoders import _folded
        from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder
        if type(decoder) is not MatchingDecoder:
            return False
        # More than the edges, as several lines can have the same detectors. And fewer events than detectors fire.
        lines = len(_held_mechanisms(self.few)) * self._folded.blocks[self._block][0] / self._short
        return lines < _FEW_LINES and shots * sampler.events > _folded._EVENTS_PER_EDGE * lines

    def decoder(self, decoder: Any) -> Any | None:
        """`decoder` compiled on the graph of a few passes, or None where that would not pay or not give the same predictions."""
        from shepherd.decoders._from_circuit import _on_a_short_graph
        return _on_a_short_graph(decoder, self._folded)

    def __reduce__(self) -> tuple:
        # The native walk can't be pickled. It is made again from the circuit, unless that was changed since.
        if self._is_current():
            return _loaded, (self._circuit,)
        return _same, (self.written(),)


def _same(model: Any) -> Any:
    return model


def _loaded(circuit: Any) -> Any:
    found = model_of(circuit)
    if found is None:           # this process has no extension, say
        from shepherd.task import circuit_model
        return circuit_model(circuit)
    return found


def model_of(circuit: Any) -> Any | None:
    """
    The LoopModel of a circuit, or its DetectorErrorModel where the loops are too short for one, or None for a circuit without
    loops, for a small one and for one that only `DetectorErrorModel.from_circuit` reads.
    """
    try:
        from sdim._circuit_object import held_core
        from sdim.circuit import _has_loops
        held = held_core(circuit) if _has_loops(circuit) else None
        if held is None or held[0].totals()[0] < _SMALLEST:
            return None
        from sdim._core_errors import FoldedErrorModel, _one_observable_in_several_lines
    except ImportError:         # an older sdim
        return None
    if not hasattr(FoldedErrorModel, "_sections") or _one_observable_in_several_lines(circuit):
        return None
    folded = FoldedErrorModel.from_core(held[0], held[1])
    if folded is None:
        return None
    found = _by_passes(circuit, held[0], folded)
    return folded._written(True) if found is None else found


def _by_passes(circuit: Any, core: Any, folded: Any) -> LoopModel | None:
    from shepherd.decoders._from_circuit import longest_block, short_passes
    block = longest_block(folded)
    if block is None:
        return None
    passes, detectors, *_ = folded.blocks[block]
    short = short_passes(folded.spans[block])
    if not detectors or passes < _FEWEST * short:
        return None
    every = core.totals()[3]
    if every - (passes - short) * detectors > _MOST_LEFT * every or folded.with_passes(block, short) is None:
        return None
    return LoopModel(circuit, core, folded, block, short)


def takes(decoder: Any, q: int) -> bool:
    """Whether `decoder` can be compiled from a LoopModel. One that is kept on disk is compiled from the written-out model."""
    from shepherd.decoder_cache import is_cacheable
    from shepherd.decoders._from_circuit import _takes
    return _takes(decoder, q) and not is_cacheable(decoder)


def count_errors(sampler: Any, decoder: Any, shots: int) -> tuple[int, int]:
    """
    Draws up to `shots` shots, decodes them, and returns how many it did and how many of them have a wrong prediction. It stops
    before the last one where the whole graph would now decode them sooner. Each thread draws, decodes and counts a piece of the
    shots at a time, so no rows are joined and none are held for longer than that.
    """
    from sdim.dem import _run_tasks

    from shepherd.decoders._sample_decode import _team
    threads = _team() if decoder._releases else 1
    events = max(sampler.events, 1.0)
    # At least one piece for each thread, if they have something to do.
    step = min(int(min(_EVENTS, max(_EVENTS / 4, shots * events / threads)) / events), _BYTES // max(1, sampler.row_bytes))
    step = max(1, step)
    done = errors = 0
    while done < shots:
        sizes = [min(step, shots - at) for at in range(done, min(shots, done + _PIECES * step), step)]
        places, found = sampler.places(sizes), [None] * len(sizes)

        def piece(i: int) -> None:
            # Asked before the draw: shots that were drawn count, whatever they are.
            if decoder._wants_whole():
                return
            *rows, observables = sampler.rows(places[i])
            found[i] = int(np.count_nonzero((decoder._decode_piece(*rows) != observables).any(axis=1)))

        _run_tasks(piece, len(sizes), threads)
        counted = [(size, wrong) for size, wrong in zip(sizes, found) if wrong is not None]
        done += sum(size for size, _ in counted)
        errors += sum(wrong for _, wrong in counted)
        if len(counted) < len(sizes):
            break
    return done, errors
