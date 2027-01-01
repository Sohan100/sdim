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

from itertools import islice
from typing import Any

import numpy as np

# A thread draws and decodes about so many events at a time. The rows of more would leave the cache, which took up to a third
# longer with 65,000 of them, and with 8,000 the calls cost up to a quarter more (d = 3 to 9, 2,000 and 20,000 rounds, 4 cores).
_EVENTS = 20_000
# Rows that are drawn together take no more than so many bytes meanwhile, a bit for each detector at q = 2 and up to four bytes above.
# With a bit more for each detector at q > 2 that has to stay under the 8 MiB of kKeptBytes in native/src/poisson_sparse.hpp. sdim
# frees larger records after every call and makes them anew for the next one, which took up to three times as long. With 3 MiB the
# calls were so short at large q that the threads waited for each other. A piece with more rows is drawn in several parts and decoded
# in one call, as a call costs 0.1 ms however few events it has.
_BYTES = 7 << 20
# The most parts of a piece. By then the decoder's call is a small share.
_PARTS = 64
# The pieces whose places in the stream are taken at a time, if each has one part.
_PIECES = 1024
# The first piece of a decoder's first batch is so many times smaller than the others. Its thousand events say well enough how
# many a shot has, and with a whole piece a call of 20,000 shots lost 17 ms before it went over (repetition d = 9, 1,500 rounds).
_FIRST = 16
# A loop of fewer passes than so many times those of the short model is written out, which takes no longer.
_FEWEST = 4
# A circuit of fewer operations than this goes the way without loops, before anything is loaded for the way by passes. Loading
# takes longer there than writing out the model. From `Task` to the end of a first batch of 1,000 shots, union-find, q = 2, 4 cores,
# Python 3.13, a new process each time, written out and by passes in ms: surface d = 3 41.1 and 44.7 at 89,000 operations, 48.0 and
# 39.2 at 111,000, repetition d = 9 31.5 and 33.0 at 98,000, 37.7 and 36.6 at 113,000.
_SMALLEST = 100_000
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

    def decoder(self, decoder: Any) -> Any | None:
        """`decoder` compiled on the graph of a few passes, or None where that would not pay or not give the same predictions."""
        from shepherd.decoders._from_circuit import _on_a_short_graph
        return _on_a_short_graph(decoder, self._folded, for_task=True)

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
    loops, for a small one, for one with T gates and for one that only `DetectorErrorModel.from_circuit` reads.
    """
    try:
        from sdim._circuit_object import held_core
        from sdim.circuit import _has_loops
        held = held_core(circuit) if _has_loops(circuit) else None
        if held is None or held[0].totals()[0] < _SMALLEST:
            return None
        # Only now, since this reads all instructions and `circuit_model` asks for the circuits that return above.
        from shepherd.task import has_t_gates
        if has_t_gates(circuit):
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
    return _takes(decoder, q, for_task=True) and not is_cacheable(decoder)


def _joined(parts: list[tuple]) -> tuple:
    """The sparse rows of several calls of `LoopSampler.rows` as those of one."""
    if len(parts) == 1:
        return parts[0]
    offsets, *rest = zip(*parts)
    counts = np.concatenate([np.diff(ptr) for ptr in offsets])
    return np.concatenate(([0], np.cumsum(counts))), *map(np.concatenate, rest)


def count_errors(sampler: Any, decoder: Any, shots: int, expected: int = 0) -> tuple[int, int]:
    """
    Draws up to `shots` shots, decodes them, and returns how many it did and how many of them have a wrong prediction. It stops
    before the last one where the whole graph would decode them and the later ones sooner. `expected` is how many shots this
    decoder gets in all, if that is known. Each thread draws, decodes and counts a piece of the
    shots at a time and holds no rows for longer than that. Only the parts of one piece are joined.
    """
    from sdim.dem import _run_tasks

    from shepherd.decoders._sample_decode import _team
    # Only between two batches. The first is often so small that the whole graph would not pay for it alone, and it says how
    # many events a shot has.
    if decoder._wants_whole(expected - decoder._shots):
        return 0, 0
    # What the decoder has done at the end of this batch. It counts its shots after each piece, so the pieces of a block that
    # are done already are never taken for shots to come.
    last = decoder._shots + shots
    threads = _team() if decoder._releases else 1
    events = max(sampler.events, 1.0)
    # At least one piece for each thread, if they have something to do.
    most = max(1, _BYTES // max(1, sampler.row_bytes))
    step = min(max(1, int(min(_EVENTS, max(_EVENTS / 4, shots * events / threads)) / events)), _PARTS * most)
    block = step * max(8 * threads, _PIECES // -(-step // most))
    # A small piece comes first if none has said yet how many events a shot has. A large first batch then goes over early. Only a
    # decoder that may go over counts its shots.
    small = max(1, step // _FIRST) if decoder._goes_over and not decoder._shots and shots > step else 0
    done = errors = 0
    while done < shots:
        sizes = [min(step, shots - at) for at in range(done, min(shots, done + block), step)] if done or not small else [small]
        parts = [[min(most, size - at) for at in range(0, size, most)] for size in sizes]
        places, found = iter(sampler.places([part for some in parts for part in some])), [None] * len(sizes)
        places = [list(islice(places, len(some))) for some in parts]

        def piece(i: int) -> None:
            # Asked before the draw: shots that were drawn count, whatever they are.
            if decoder._wants_whole(last - decoder._shots):
                return
            *rows, observables = _joined([sampler.rows(place) for place in places[i]])
            found[i] = int(np.count_nonzero((decoder._decode_piece(*rows) != observables).any(axis=1)))

        _run_tasks(piece, len(sizes), threads)
        counted = [(size, wrong) for size, wrong in zip(sizes, found) if wrong is not None]
        done += sum(size for size, _ in counted)
        errors += sum(wrong for _, wrong in counted)
        if len(counted) < len(sizes):
            break
    return done, errors
