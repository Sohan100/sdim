"""Lifting on the loop sampler's sparse events has to give the whole graph's predictions, including ties."""
import json
import pickle

import numpy as np
import pytest

pytest.importorskip("pymatching")
from test_folded_codes import TIES, equal_weights, memory

from shepherd.decoder import Decoder
from shepherd.decoders import _folded
from shepherd.decoders._jit import sdim_native

pytestmark = pytest.mark.skipif(not hasattr(sdim_native(), "decode_match_folded"), reason="needs native matching")


@pytest.mark.parametrize("q", (3, 101, 2147483647))
@pytest.mark.parametrize("passes", (1, 4, 7))
def test_both_sides_of_a_gap(q, passes):
    """Equal-cost alternatives at both ends of a gap, at the cutoff and one step beyond it."""
    decoder = Decoder.create("pymatching", matching_passes=passes)

    def compile_passes(k):
        return decoder.compile_decoder_for_dem(equal_weights("surface", 3, q, k))

    short = _folded._LoopMatching(compile_passes, 384, 12, 112, as_whole=True)
    whole = compile_passes(384)
    n = whole.num_detectors
    rows = np.zeros((96, n), dtype=np.int64)
    rng = np.random.default_rng(320)
    for i in range(1, len(rows) - 1):
        gap = 2 * short._radius + i % 2
        a = (0, n // 2, n - gap - 23)[i % 3]
        first = a + np.array([0, 1, 3, 7, 11])
        second = a + 11 + gap + np.array([0, 1, 4, 8, 11])
        rows[i, np.r_[first, second]] = rng.integers(1, q, 10)
    expected = whole.decode_shots(rows)
    for dec in (short, pickle.loads(pickle.dumps(short))):
        np.testing.assert_array_equal(dec.decode_shots(rows), expected)
        assert dec._whole is None and dec.last_counts[1] == 141
        ptr, det, val = sdim_native().fired_detectors(rows, q)
        np.testing.assert_array_equal(dec.decode_shots_sparse(ptr, det, val), expected)
        dec._whole_graph()
        np.testing.assert_array_equal(dec.decode_shots(rows[::-1]), expected[::-1])


@pytest.mark.parametrize("cell", [c for c in json.loads(TIES.read_text()) if c["q"] == 3])
def test_equal_paths_and_lifting_order(cell):
    """The 19 saved qudit ties. These rows span the graph, so no window can decide them."""
    decoder = Decoder.create("pymatching")

    def compile_passes(k):
        return decoder.compile_decoder_for_dem(memory("surface", cell["d"], 3, k, cell["p"]))

    short = _folded._LoopMatching(compile_passes, 60, 8, 32, as_whole=True)
    whole = compile_passes(60)
    rows = np.zeros((len(cell["shots"]), whole.num_detectors), dtype=np.int64)
    for row, (events, values) in zip(rows, cell["shots"]):
        row[events] = values
    np.testing.assert_array_equal(short.decode_shots(rows), whole.decode_shots(rows))
    assert short._whole is not None


def test_no_boundary():
    """A detector that cannot reach the boundary disallows the split even in an otherwise open graph."""
    decoder = Decoder.create("pymatching")

    def compile_passes(k):
        from sdim.dem import DetectorErrorModel, ErrorMechanism

        # The first pair in each period has a boundary. The second never does.
        lines = [ErrorMechanism(0.01, [edge]) for i in range(0, 4 * k, 4)
                 for edge in ({i: 1}, {i: 1, i + 1: 2}, {i + 2: 1, i + 3: 2})]
        return decoder.compile_decoder_for_dem(DetectorErrorModel(3, 4 * k, 1, lines))

    with pytest.raises(_folded.NotFolded, match="finite bound"):
        _folded._LoopMatching(compile_passes, 300, 12, 64, as_whole=True)


@pytest.mark.skipif(not hasattr(getattr(sdim_native(), "LiftRows", None), "_sparse"), reason="needs the sparse lift")
def test_sparse_lift_inputs():
    """Zeros, signed values, empty rows, and invalid indices even after a successful call."""
    q = 2147483647
    compiled = Decoder.create("pymatching").compile_decoder_for_dem(memory("repetition", 5, q, 14, 0.005))
    solve = compiled._row_lift(False)._sparse
    ptr = np.array([0, 0, 3, 3, 5], dtype=np.int64)
    det = np.array([0, 1, 4, 8, 10], dtype=np.int64)
    val = np.array([np.iinfo(np.int64).min, q, -3, 1, np.iinfo(np.int64).max], dtype=np.int64)
    rows = np.zeros((4, compiled.num_detectors), dtype=np.int64)
    rows[np.repeat(np.arange(4), np.diff(ptr)), det] = val
    expected = compiled.decode_shots(rows)
    np.testing.assert_array_equal(solve(ptr, det, val, 4), expected)
    for start, col, values in (
            (ptr[:0], det, val), (ptr, det, val[:-1]), (ptr, det[1:], val[1:]),
            (np.array([0, 3, 2, 5], dtype=np.int64), det, val),
            (np.array([0, 3, 6, 5], dtype=np.int64), det, val),
            (ptr, np.array([0, 1, 4, 8, 8], dtype=np.int64), val),
            (ptr, np.array([0, 1, 4, 8, compiled.num_detectors], dtype=np.int64), val)):
        with pytest.raises(ValueError, match="invalid sparse"):
            solve(start, col, values, 4)
    np.testing.assert_array_equal(solve(ptr, det, val, 4), expected)


@pytest.mark.skipif(not hasattr(getattr(sdim_native(), "LiftRows", None), "_sparse"), reason="needs the sparse lift")
def test_offsets_changed_by_a_call(monkeypatch):
    """A replacement matcher cannot skip the next event by moving a row boundary."""
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

    compiled = Decoder.create("pymatching").compile_decoder_for_dem(memory("repetition", 5, 3, 14, 0.005))
    ptr = np.array([0, 1, 2], dtype=np.int64)
    original = matching._edges_call(compiled._matching)

    def changed(events):
        ptr[1] = 2
        return original(events)

    monkeypatch.setattr(matching, "_edges_call", lambda graph: changed)
    with pytest.raises(ValueError, match="invalid sparse offsets"):
        compiled._lift_sparse(ptr, np.array([0, 1], dtype=np.int64), np.ones(2, dtype=np.int64))


@pytest.mark.parametrize("q", (3, 101, 2147483647))
def test_first_lift_of_single_edges(q, monkeypatch):
    """Every individual line of a repetition memory, both charges, plus a shot that needs another pass."""
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

    decoder = Decoder.create("pymatching")

    def compile_passes(k):
        return decoder.compile_decoder_for_dem(memory("repetition", 5, q, k, 0.001))

    short = _folded._LoopMatching(compile_passes, 384, 12, 112, as_whole=True)
    graph = short._levels[0].compiled
    edge = np.arange(len(graph.edge_u))
    inner = graph.edge_v >= 0
    rows = np.zeros((edge.size, graph.num_detectors), dtype=np.int64)
    rows[edge, graph.edge_u] = graph.edge_cu
    rows[edge[inner], graph.edge_v[inner]] = graph.edge_cv[inner]
    for signed in (rows, -rows):
        expected = graph.decode_shots(signed)
        found = short._first_lift(*sdim_native().fired_detectors(signed, q))
        np.testing.assert_array_equal(found, expected)

    k = int(np.flatnonzero(inner)[0])
    unequal = rows[k:k + 1].copy()
    unequal[0, graph.edge_v[k]] *= -1
    assert short._first_lift(*sdim_native().fired_detectors(unequal, q)) is None

    data = np.zeros((5, short.num_detectors), dtype=np.int64)
    data[1:3, :graph.num_detectors] = rows[[k, np.flatnonzero(~inner)[0]]]
    data[3] = data[1] + np.roll(data[2], 200 * short.period.detectors)
    expected = compile_passes(384).decode_shots(data)
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    monkeypatch.setattr(graph, "_lift_sparse", lambda *args: pytest.fail("the first lift should settle the row"))
    np.testing.assert_array_equal(short.decode_shots(data), expected)
