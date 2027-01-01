"""
_from_circuit.py -- a decoder from a circuit, without writing out the error model of its rounds.

Internal: its names may change. The measurements are in native/folded-decoder-graph.md.

sdim keeps the error model of a circuit with a REPEAT as one pass of each loop with its count
(`sdim._core_errors.FoldedErrorModel`). The decoders of `_folded` need the graph of a few passes. This
module connects the two. It makes the models of a few passes and of one more, and `_folded` compiles
and compares them. The whole model is written out only where the short graph would not give the
predictions of the whole one bit for bit, or would not be faster:

- a circuit that the folded model does not take, or one without a loop that repeats,
- "pymatching" at q > 2 for a decoder requested directly. In a study, _LoopMatching can keep
  the loop sampler and use a short graph where the whole search fits, including ties,
- edges on more than two detectors, for "union_find",
- other decoders, and settings that `_folded` does not know,
- too few passes for the short graph to pay.
"""

from __future__ import annotations

from sdim import _core_errors
from sdim._circuit_object import held_core
from shepherd.decoders import _folded, union_find
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

# The passes of the short model, at least (`short_passes`).
_SHORT = 12
# The short graph is taken where the whole one has at least so many edges and so many times its passes. The first
# number is where union-find decodes as fast on it. The second is where making it takes as long as making the
# whole one, which for "pymatching" counts the tables of the exact kernel. (0, 0) takes it for any loop.
_FEWEST = {"union_find": (25_000, 3), "pymatching": (0, 5)}


def short_passes(span: int) -> int:
    """
    The passes of the short model for a block whose noise gates reach `span` passes ahead, w below.

    From w passes on, one more pass adds one pass of lines (native/core-error-model.md, part 4). A decoder
    needs more than that, since it also reads the order of the lines, and "pymatching" splits a line on many
    detectors into edges next to it. An edge whose lowest detector lies in pass i has its probability from
    lines of passes i - 2w to i + w, and these are alike from pass w on up to the end of the block. So the
    edges of passes 3w to K - 1 - w are alike in a model with K passes, and two such passes are enough to
    find the period. The order of the lines needs less, as a gate reaches w passes ahead and no further.
    """
    return max(_SHORT, 4 * span + 4)


def decoder_for_circuit(decoder, circuit, dimension: int = 2):
    """
    The compiled decoder of a circuit, with the predictions of
    `decoder.compile_decoder_for_dem(DetectorErrorModel.from_circuit(circuit))` bit for bit.

    Args:
        decoder: A `shepherd.decoder.Decoder`.
        circuit: An sdim circuit, or the text of a Stim circuit, which `sdim.stim_io.from_stim` reads.
        dimension: The qudit dimension of a text.

    Raises:
        As `from_stim`, `shepherd.task.circuit_model` and `compile_decoder_for_dem` do.
    """
    from shepherd.task import circuit_model, decoder_model

    if isinstance(circuit, str):
        from sdim.stim_io import from_stim
        circuit = from_stim(circuit, dimension)
    folded = _folded_model(circuit)
    if folded is not None:
        compiled = _on_a_short_graph(decoder, folded)
        if compiled is not None:
            return compiled
    # The walk that is there already writes the model of `from_circuit` out in less time than that takes.
    model = None if folded is None else folded._written(True)
    return decoder.compile_decoder_for_dem(decoder_model(circuit_model(circuit), decoder) if model is None else model)


def _folded_model(circuit):
    """The `FoldedErrorModel` of a circuit that keeps its loops, or None."""
    held = held_core(circuit)
    if held is None or _core_errors._one_observable_in_several_lines(circuit):
        return None
    return _core_errors.FoldedErrorModel.from_core(held[0], held[1])


def _takes(decoder, q: int, *, for_task: bool = False) -> bool:
    """Whether the short graph can give the predictions of this decoder at dimension q."""
    if type(decoder) is union_find.QuditUnionFindDecoder:
        return not decoder._options
    return type(decoder) is matching.MatchingDecoder and (q == 2 or for_task and 2 < q < 1 << 31)


def longest_block(folded) -> int | None:
    """The block of a `FoldedErrorModel` with the most detectors, the one that is folded. The others are written out."""
    blocks = folded.blocks
    return max(range(len(blocks)), key=lambda b: blocks[b][0] * blocks[b][1]) if blocks else None


def decoder_for_folded(decoder, folded):
    """`decoder_for_circuit` for the `FoldedErrorModel` of a circuit. ValueError where only `from_circuit` can write it out."""
    compiled = _on_a_short_graph(decoder, folded)
    return decoder.compile_decoder_for_dem(folded.unroll()) if compiled is None else compiled


def _on_a_short_graph(decoder, folded, *, for_task: bool = False):
    """The decoder of a `FoldedErrorModel` on a short graph, or None where the whole model has to be written out."""
    if not _takes(decoder, folded.dimension, for_task=for_task):
        return None
    block = longest_block(folded)
    if block is None:
        return None
    passes, detectors, *_ = folded.blocks[block]
    short = short_passes(folded.spans[block])
    name = "pymatching" if type(decoder) is matching.MatchingDecoder else "union_find"
    folded_decoder = {"union_find": _folded.FoldedUnionFind, "pymatching": _folded.FoldedMatching}[name]
    if name == "pymatching" and folded.dimension > 2:
        folded_decoder = _folded._LoopMatching
    fewest = _FEWEST[name]
    # A look at the numbers first, as two models of a few passes cost more than the whole one of a short loop.
    if detectors == 0 or passes <= short + 1 or passes < fewest[1] * folded_decoder._shortest:
        return None

    def compiled(k: int):
        model = folded.with_passes(block, k)
        if model is None:
            raise _folded.NotFolded("the model of a few passes is too large")
        return decoder.compile_decoder_for_dem(model)

    try:
        # A user who has the memory for the whole graph may need it for a shot, so nothing is refused for its size.
        return folded_decoder.fitted(compiled, passes, short, always=not any(fewest), as_whole=True, fewest=fewest,
                                     most_memory=float("inf"),
                                     flat=lambda: decoder.compile_decoder_for_dem(folded.unroll()))
    except ValueError:              # NotFolded, or an error that the whole model has to word with its own numbers
        return None
