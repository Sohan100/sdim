"""
The window decoding prototype (`shepherd.decoders._window`).

The graph it repeats must be the graph of the long experiment, one window over everything must
decode like the whole graph, and windows must still correct every single fault, which a distance 3
code allows. `benchmarks/bench_window_decoding.py` measures logical error rates.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim.dem import DetectorErrorModel  # noqa: E402

from shepherd.benchmarking.ler import z_memory_circuit  # noqa: E402
from shepherd.codes.css import repetition_code, surface_code  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders._window import Rounds, WindowDecoder, edge_rounds  # noqa: E402

CASES = [("pymatching", 2, surface_code), ("union_find", 2, surface_code), ("union_find", 3, surface_code),
         ("union_find", 65537, repetition_code), ("pymatching", 3, repetition_code)]


def _model(code, q, rounds, distance=3, p=0.004):
    return DetectorErrorModel.from_circuit(z_memory_circuit(code(distance, q), p=p, rounds=rounds))


def _layout(code, q):
    """The detectors of the first round, of each round between, and of the last, from three models."""
    sizes = [_model(code, q, rounds).num_detectors for rounds in (4, 5, 6)]
    middle = sizes[1] - sizes[0]
    assert sizes[2] - sizes[1] == middle
    ends = sizes[0] - 3 * middle
    for first in range(1, ends):
        try:
            edge_rounds(Decoder.create("union_find").compile_decoder_for_dem(_model(code, q, 12)),
                        (first, middle, ends - first))
        except ValueError:
            continue
        return first, middle, ends - first
    raise AssertionError("no layout repeats")


def _compiled(name, code, q, rounds):
    dem = _model(code, q, rounds)
    return dem, Decoder.create(name).compile_decoder_for_dem(dem)


@pytest.mark.parametrize("name, q, code", CASES)
def test_the_repeated_graph_is_the_graph_of_the_long_experiment(name, q, code):
    layout = _layout(code, q)
    short = edge_rounds(_compiled(name, code, q, 12)[1], layout)
    for rounds in (9, 14, 23):
        long = edge_rounds(_compiled(name, code, q, rounds)[1], layout)
        assert list(short.items(0, long.short, long.short)) == list(long.items(0, long.short, long.short))


@pytest.mark.parametrize("name, q, code", CASES)
def test_one_window_over_everything_is_the_whole_graph(name, q, code):
    dem, compiled = _compiled(name, code, q, 12)
    windows = WindowDecoder(compiled, _layout(code, q), commit=100, buffer=3)
    detections = np.asarray(dem.compile_sampler(3).sample(300)[0])
    whole = windows.whole(windows.rounds_of(dem.num_detectors))
    assert np.array_equal(windows.decode_shots(detections), whole.decode_shots(detections))


@pytest.mark.parametrize("commit", (1, 2, 5))
@pytest.mark.parametrize("name, q, code", CASES)
def test_windows_correct_every_single_fault(name, q, code, commit):
    compiled = _compiled(name, code, q, 12)[1]
    windows = WindowDecoder(compiled, _layout(code, q), commit=commit, buffer=3)
    long = _model(code, q, 17)
    nd = long.num_detectors
    rows = [vector for m in long.mechanisms for vector in m.generators]
    detections = np.zeros((len(rows), nd), dtype=np.int64)
    observables = np.zeros((len(rows), long.num_observables), dtype=np.int64)
    for k, vector in enumerate(rows):
        for t, c in vector.items():
            (detections if t < nd else observables)[k, t if t < nd else t - nd] = c % q
    assert np.array_equal(windows.decode_shots(detections), observables)


def test_error_rate_stays_with_the_whole_graph():
    dem, compiled = _compiled("pymatching", surface_code, 2, 40)
    windows = WindowDecoder(compiled, _layout(surface_code, 2), commit=6, buffer=6)
    detections, observables = (np.asarray(a) for a in dem.compile_sampler(11).sample(20000))
    a, b = windows.decode_shots(detections), compiled.decode_shots(detections)
    # The shots that only one of the two gets wrong are few and fall on both sides.
    only = [int(((x != observables) & (y == observables)).sum()) for x, y in ((a, b), (b, a))]
    assert (b != observables).any() and sum(only) < 100
    assert abs(only[0] - only[1]) <= 4 * max(1, sum(only)) ** 0.5


def test_arguments_are_checked():
    dem, compiled = _compiled("pymatching", surface_code, 2, 12)
    layout = _layout(surface_code, 2)
    for commit, buffer in ((0, 3), (3, 0)):
        with pytest.raises(ValueError, match="commit must be at least 1"):
            WindowDecoder(compiled, layout, commit, buffer)
    with pytest.raises(ValueError, match="are not rounds of"):
        WindowDecoder(compiled, (layout[0] + 1, layout[1], layout[2]), 3, 3)
    windows = WindowDecoder(compiled, layout, 3, 3)
    with pytest.raises(ValueError, match="are not rounds of"):
        windows.decode_shots(np.zeros((1, dem.num_detectors + 1), dtype=np.int64))
    with pytest.raises(ValueError, match="do not repeat"):
        Rounds([(k, [{k: 1}]) for k in range(20)], (2, 2, 2), 20)


@pytest.mark.parametrize("name", ["pymatching", "union_find"])
@pytest.mark.parametrize("q", [2, 3, 5, 7, 257, 65537])
def test_supplied_graph_carries_a_correction_across_two_cuts(name, q):
    # Each edge touches two detectors two rounds apart and shifts one observable.
    # Only the decoder settings come from the repetition code.
    _, compiled = _compiled(name, repetition_code, q, 12)
    length = 11
    value = 5.0 if name == "pymatching" else 0.02
    graph = Rounds(((value, [{i: 1, i + 2: q - 1, length: 1}]) for i in range(length - 2)),
                   (1, 1, 1), length)
    decoder = WindowDecoder(compiled, graph.layout, commit=1, buffer=3, graph=graph)
    rows = np.zeros((2 * (length - 2), length), dtype=np.int64)
    powers = np.tile([1, q - 1], length - 2)
    for shot, power in enumerate(powers):
        u = shot // 2
        rows[shot, u], rows[shot, u + 2] = power, q - power
    expected = powers[:, None]
    np.testing.assert_array_equal(decoder.whole(length).decode_shots(rows), expected)
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    # The same syndromes in read-only strided storage with the sign bit set.
    high = np.uint64((2**63 // q + 1) * q)
    storage = np.zeros((len(rows), length * 2), dtype=np.uint64)
    storage[:, ::2] = rows.astype(np.uint64) + high
    storage.flags.writeable = False
    np.testing.assert_array_equal(decoder.decode_shots(storage[:, ::2]), expected)
    np.testing.assert_array_equal(decoder.decode_shots(rows[:0]), expected[:0])


def test_graph_and_input_shapes():
    _, compiled = _compiled("pymatching", surface_code, 2, 12)
    graph = edge_rounds(compiled, _layout(surface_code, 2))
    with pytest.raises(ValueError, match="layout"):
        WindowDecoder(compiled, (1, 1, 1), 1, 3, graph=graph)
    with pytest.raises(ValueError, match="nonempty"):
        Rounds([], (1, 0, 1), 2)
    decoder = WindowDecoder(compiled, graph.layout, 1, 3, graph=graph)
    with pytest.raises(ValueError, match="shape"):
        decoder.decode_shots(np.zeros(compiled.num_detectors))


@pytest.mark.parametrize("name", ["pymatching", "union_find"])
def test_overlapping_corrections_add_modulo_q(name):
    _, compiled = _compiled(name, repetition_code, 3, 12)
    weight = 5.0 if name == "pymatching" else 0.02
    items = [(weight, [{0: 1, 2: 2, 11: 1}]), (weight, [{1: 1, 2: 2, 11: 2}])]
    rows = np.zeros((2, 11), dtype=np.int64)
    rows[:, :3] = [[1, 2, 0], [1, 1, 1]]
    graph = Rounds(items, (1, 1, 1), 11)
    closed = WindowDecoder(compiled, graph.layout, 1, 3, graph=graph)
    # The line-based prototype cannot match three fired detectors without a boundary.
    # The first cut drops detector 0, then the two remaining detectors can be matched.
    np.testing.assert_array_equal(closed.decode_shots(rows), [[2], [1 if name == "pymatching" else 0]])
    np.testing.assert_array_equal(closed.whole(11).decode_shots(rows), [[2], [0]])
    # Supply a boundary so both decoders can combine the two corrections to detector 2.
    boundary = 15.0 if name == "pymatching" else 0.001
    graph = Rounds(items + [(boundary, [{2: 1}])], (1, 1, 1), 11)
    decoder = WindowDecoder(compiled, graph.layout, 1, 3, graph=graph)
    np.testing.assert_array_equal(decoder.decode_shots(rows), [[2], [0]])


@pytest.mark.parametrize("width", [63, 64])
def test_matching_with_many_crossing_detectors(width):
    # The logical observable and the crossing detectors together need 64 or 65 bits.
    _, compiled = _compiled("pymatching", repetition_code, 2, 12)
    nd = 9 * width
    graph = Rounds(((5.0, [{i: 1, i + width: 1, nd: 1}]) for i in range(nd - width)),
                   (width, width, width), nd)
    decoder = WindowDecoder(compiled, graph.layout, commit=2, buffer=1, graph=graph)
    rows = np.zeros((width, nd), dtype=np.uint8)
    index = np.arange(width)
    rows[index, width + index] = rows[index, 2 * width + index] = 1
    np.testing.assert_array_equal(decoder.decode_shots(rows), np.ones((width, 1), dtype=np.int64))


def test_matching_checks_external_graph():
    _, compiled = _compiled("pymatching", repetition_code, 2, 12)
    for edge, message in [({0: 1, 1: 1, 2: 1}, "two detectors"), ({0: 1, 12: 1}, "observable")]:
        graph = Rounds([(5.0, [edge])], (1, 1, 1), 11)
        decoder = WindowDecoder(compiled, graph.layout, 1, 3, graph=graph)
        with pytest.raises(ValueError, match=message):
            decoder.decode_shots(np.zeros((1, 11), dtype=np.uint8))


def test_nearly_certain_absence_on_cut_edges():
    _, compiled = _compiled("pymatching", repetition_code, 2, 12)
    # Both edges end outside the first window, so their tiny probabilities combine.
    # Computing the probability of no error directly would round it to one.
    graph = Rounds([(40.0, [{1: 1, 3: 1}]), (100.0, [{1: 1, 3: 1, 11: 1}])], (1, 1, 1), 11)
    decoder = WindowDecoder(compiled, graph.layout, 1, 2, graph=graph)
    np.testing.assert_allclose(decoder.window(0, 3, 11).decoder.edge_weight, [40.0])


@pytest.mark.parametrize("q", [2, 3, 5, 7])
@pytest.mark.parametrize("boundary", [False, True])
def test_retry_open_events_matches_whole_graph(q, boundary):
    _, compiled = _compiled("pymatching", repetition_code, q, 12)
    items = [(5.0, [{0: 1, 2: q - 1, 11: 1}]), (5.0, [{1: 1, 2: q - 1, 11: 2 % q}])]
    if boundary:
        items.append((15.0, [{2: 1}]))
    graph = Rounds(items, (1, 1, 1), 11)
    decoder = WindowDecoder(compiled, graph.layout, 1, 3, graph=graph, retry_unmatched=True)
    rows = np.zeros((7, 11), dtype=np.int64)
    rows[:, :3] = [[0, 0, 0], [1, 1, 1], [1, q - 1, 0], [1, 1, 1],
                   [1, 0, q - 1], [0, 1, q - 1], [1, 0, 0]]
    expected = decoder.whole(11).decode_shots(rows)
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    assert decoder.last_retries == (0 if boundary else 3)
    np.testing.assert_array_equal(decoder.decode_shots(rows[:1]), expected[:1])
    assert decoder.last_retries == 0


@pytest.mark.parametrize("q", [2, 3, 5, 7])
def test_late_refusal_reopens_earlier_rounds(q):
    _, compiled = _compiled("pymatching", repetition_code, q, 12)
    pairs = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7), (6, 8)]
    items = [(5.0, [{u: 1, v: q - 1, **({9: 1} if v == 1 else {})}]) for u, v in pairs]
    graph = Rounds(items, (1, 2, 2), 9)
    decoder = WindowDecoder(compiled, graph.layout, 1, 1, graph=graph, retry_unmatched=True)
    # The last window sees two disconnected components. Earlier rounds connect them.
    rows = np.zeros((3, 9), dtype=np.int64)
    rows[1, 7:] = [1, q - 1]
    rows[2, 7] = 1
    expected = decoder.whole(5).decode_shots(rows)
    assert expected[1, 0] != 0
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    assert decoder.last_retries == 2


@pytest.mark.parametrize("q", [2, 3, 5, 7])
@pytest.mark.parametrize("extra", [1, 2, 4, 8])
def test_reopen_only_as_far_left_as_the_connecting_edge(q, extra):
    _, compiled = _compiled("pymatching", repetition_code, q, 12)
    # Two paths with just one connecting edge, a known number of cuts before the last window.
    length = 25
    nd = 2 * length
    bridge = 2 * (length - 2 - extra)
    items = [(5.0, [{i: 1, i + 2: q - 1}]) for i in range(nd - 2)]
    items.append((5.0, [{bridge: 1, bridge + 1: q - 1, nd: 1}]))
    graph = Rounds(items, (2, 2, 2), nd)
    decoder = WindowDecoder(compiled, graph.layout, 1, 1, graph=graph, retry_unmatched="left")
    rows = np.zeros((5, nd), dtype=np.int64)
    rows[1, -2:] = rows[3, -2:] = [1, q - 1]
    rows[2, -2] = 1                 # remains unmatched even over the whole circuit
    rows[4, :3] = [1, 0, q - 1]   # resolved at the first cut
    expected = decoder.whole(length).decode_shots(rows)
    assert expected[1, 0] != 0
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    assert decoder.last_retries == 3
    assert decoder.last_whole_retries == 1
    np.testing.assert_array_equal(decoder.decode_shots(rows[[3, 1]]), expected[[3, 1]])
    assert decoder.last_retries == 2 and decoder.last_whole_retries == 0


@pytest.mark.parametrize("mode", [True, "left"])
def test_two_bridges_do_not_stop_at_a_more_expensive_match(mode):
    _, compiled = _compiled("pymatching", repetition_code, 2, 12)
    items = [(1., [{i: 1, i + 2: 1}]) for i in range(12)]
    items.extend([(1., [{0: 1, 1: 1}]), (20., [{8: 1, 9: 1, 14: 1}])])
    graph = Rounds(items, (2, 2, 2), 14)
    decoder = WindowDecoder(compiled, graph.layout, 1, 1, graph=graph, retry_unmatched=mode)
    rows = np.zeros((3, 14), dtype=np.uint8)
    rows[[0, 2], -2:] = 1
    expected = decoder.whole(7).decode_shots(rows)
    assert not expected.any()
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    assert decoder.last_retries == decoder.last_whole_retries == 2


@pytest.mark.parametrize("q", [2, 3, 5, 7])
def test_refusal_of_a_repeated_syndrome_in_the_buffer(q):
    _, compiled = _compiled("pymatching", repetition_code, q, 12)
    graph = Rounds([(1., [{0: 1, 1: q - 1, 11: 1}])], (1, 1, 1), 11)
    decoder = WindowDecoder(compiled, graph.layout, 1, 1, graph=graph, retry_unmatched=True)
    rows = np.zeros((4, 11), dtype=np.int64)
    rows[[1, 3], 1] = 1
    rows[2, :2] = [1, q - 1]
    np.testing.assert_array_equal(decoder.decode_shots(rows), decoder.whole(11).decode_shots(rows))
    assert decoder.last_retries == 2


@pytest.mark.parametrize("q", [3, 5, 7])
def test_transient_buffer_refusal(monkeypatch, q):
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as m

    _, c = _compiled("pymatching", repetition_code, q, 12)
    g = Rounds([(1., [{1: 1, 2: q - 1, 11: 1}])],
               (1, 1, 1), 11)
    w = WindowDecoder(c, g.layout, 1, 2, graph=g,
                      retry_unmatched=True)
    x = np.zeros((4, 11), dtype=np.int64)
    x[[1, 3], 1:3] = [1, q - 1]
    expected = w.whole(11).decode_shots(x)
    first = w.window(0, 3, 11).decoder._matching
    original = m._edges_call
    calls = []

    def refuse(events):
        calls.append(tuple(events))
        raise ValueError("transient refusal")

    monkeypatch.setattr(m, "_edges_call",
                        lambda graph: refuse if graph is first
                        else original(graph))
    np.testing.assert_array_equal(w.decode_shots(x), expected)
    assert calls == [(1, 2)]
    assert w.last_retries == w.last_whole_retries == 2


@pytest.mark.parametrize("mode", [True, "left"])
def test_retry_strided_unsigned_pair(mode):
    _, compiled = _compiled("pymatching", repetition_code, 3, 12)
    items = [(5., [{i: 1, i + 2: 2}]) for i in range(48)]
    items.append((5., [{44: 1, 45: 2, 50: 1}]))
    graph = Rounds(items, (2, 2, 2), 50)
    decoder = WindowDecoder(compiled, graph.layout, 1, 1, graph=graph, retry_unmatched=mode)
    x = np.zeros((3, 100), dtype=np.dtype("u8").newbyteorder())[:, ::2]
    x[[0, 2], -2:] = [2**63 + 2, 2**63]
    x.flags.writeable = False
    canonical = np.zeros(x.shape, dtype=np.int64)
    canonical[[0, 2], -2:] = [1, 2]
    np.testing.assert_array_equal(decoder.decode_shots(x), decoder.whole(25).decode_shots(canonical))
    assert decoder.last_retries == 2
    assert decoder.last_whole_retries == (0 if mode == "left" else 2)


def _incident_edges(compiled):
    return [[(compiled.edge_dets[e], compiled.edge_coefs[e], tuple(compiled.edge_obs[e]))
             for e in edges] for edges in compiled._det_edges]


@pytest.mark.parametrize("q", [2, 3, 5, 7])
def test_union_find_keeps_incident_order_across_repeated_rounds(q):
    _, short = _compiled("union_find", surface_code, q, 12)
    model, full = _compiled("union_find", surface_code, q, 24)
    layout = _layout(surface_code, q)
    graph = edge_rounds(short, layout, preserve_order=True)
    decoder = WindowDecoder(short, layout, 100, 3, graph=graph)
    rounds = decoder.rounds_of(model.num_detectors)
    reconstructed = decoder.whole(rounds)
    assert _incident_edges(reconstructed) == _incident_edges(full)
    rng = np.random.default_rng(42)
    x = np.zeros((64, model.num_detectors), dtype=np.int64)
    x[np.arange(64)[:, None], rng.integers(16, size=(64, 3))] = rng.integers(1, q, size=(64, 3))
    np.testing.assert_array_equal(decoder.decode_shots(x), full.decode_shots(x))


@pytest.mark.parametrize("begin,u,v,a,b", [(0, 0, 1, 3, 4), (6, 11, 13, 15, 17)])
def test_cut_preserves_first_incident_slot(begin, u, v, a, b):
    from shepherd.decoders.union_find import CompiledUnionFind

    layout = (1, 2, 3)
    compiled = CompiledUnionFind(
        dimension=2, num_detectors=18, num_observables=1,
        edge_dets=[(v, a), (u, v), (v, b)], edge_coefs=[(1, 1)] * 3,
        edge_obs=np.array([[0], [0], [1]]), edge_prob=np.array([.01, .02, .03]),
    )
    graph = edge_rounds(compiled, layout, preserve_order=True)
    decoder = WindowDecoder(compiled, layout, 1, 1, graph=graph)
    cut = decoder.window(begin, begin + 2, 9).decoder
    local = v - graph.start(begin, 9)
    assert [cut.edge_dets[e] for e in cut._det_edges[local]] == [(local,), (0, local)]
    assert cut.edge_prob[cut._det_edges[local][0]] == .03


def test_inconsistent_repeated_growth_order_is_rejected():
    from shepherd.decoders.union_find import CompiledUnionFind

    # In eight rounds the long steps make two chains. In nine rounds one
    # joins both bridges, closing a cycle in the required order of visits.
    pairs = ([(2 * i, 2 * i + 4) for i in (1, 3, 5)] + [(14, 15)]
             + [(2 * i + 1, 2 * i + 3) for i in reversed(range(7))]
             + [(0, 1)] + [(2 * i, 2 * i + 4) for i in (0, 2, 4)])
    compiled = CompiledUnionFind(
        dimension=2, num_detectors=16, num_observables=1,
        edge_dets=pairs, edge_coefs=[(1, 1)] * len(pairs),
        edge_obs=np.zeros((len(pairs), 1), dtype=np.int64), edge_prob=np.full(len(pairs), .1),
    )
    graph = edge_rounds(compiled, (2, 2, 2), preserve_order=True)
    decoder = WindowDecoder(compiled, graph.layout, 1, 2, graph=graph)
    assert _incident_edges(decoder.whole(8)) == _incident_edges(compiled)
    with pytest.raises(ValueError, match="inconsistent incident"):
        decoder.whole(9)


@pytest.mark.parametrize("shots,rounds,commit,buffer", [
    (0, 31, 3, 3), (1, 37, 3, 6), (958, 31, 1, 1), (16385, 35, 3, 3), (83, 200, 12, 3),
])
def test_binary_runs_match_individual_windows(monkeypatch, shots, rounds, commit, buffer):
    from shepherd.decoders import _window
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

    _, compiled = _compiled("pymatching", surface_code, 2, 12)
    layout = _layout(surface_code, 2)
    dec = WindowDecoder(compiled, layout, commit, buffer, retry_unmatched=True)
    ref = WindowDecoder(compiled, layout, commit, buffer, retry_unmatched=True)
    rng = np.random.default_rng(43813 + commit)
    x = rng.integers(0, 256, (shots, dec.edges.start(rounds, rounds)), dtype=np.uint8)
    if shots >= 1024:
        x[32:] = 0
    if shots > 40:
        x[6:40:2] = x[:1]
    x.flags.writeable = False
    original = x.copy()
    native = _window.sdim_native()
    run = getattr(native, "_decode_match_windows", None)
    calls = []
    if run is not None:
        # Exercise native tables even in a short test with the JIT disabled.
        monkeypatch.setattr(matching, "_BUILD_SCALE", 0)
        monkeypatch.setattr(matching, "jit_enabled", lambda: True)

        def record(*args):
            calls.append((len(args[1]), args[4]))
            return run(*args)

        monkeypatch.setattr(native, "_decode_match_windows", record)
    predicted = dec.decode_shots(x)
    with monkeypatch.context() as patch:
        patch.setattr(_window, "sdim_native", lambda: None)
        expected = ref.decode_shots(x)
    np.testing.assert_array_equal(predicted, expected)
    np.testing.assert_array_equal(dec._last_retry, ref._last_retry)
    np.testing.assert_array_equal(x, original)
    assert not dec.last_retries
    if run is not None:
        assert sum(n for n, _ in calls) == shots
        assert all(0 < n <= 16384 and k >= 2 for n, k in calls)
    np.testing.assert_array_equal(dec.decode_shots(x[:3, ::-1]), ref.decode_shots(x[:3, ::-1]))
    np.testing.assert_array_equal(dec.decode_shots(x[:3].astype(np.int64)), expected[:3])


def test_build_matching_tables_between_windows(monkeypatch):
    """Start grouping after two ordinary steps, preserving their outgoing corrections."""
    from shepherd.decoders import _window
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

    _, compiled = _compiled("pymatching", surface_code, 2, 12)
    layout = _layout(surface_code, 2)
    dec = WindowDecoder(compiled, layout, 3, 6)
    ref = WindowDecoder(compiled, layout, 3, 6)
    interior = dec.window(3, 12, 113).decoder
    x = (np.random.default_rng(8891).random((52, dec.edges.start(113, 113))) < 0.08).astype(np.uint8)
    with monkeypatch.context() as patch:
        patch.setattr(_window, "sdim_native", lambda: None)
        patch.setattr(matching, "jit_enabled", lambda: False)
        expected = ref.decode_shots(x)

    native = _window.sdim_native()
    run = getattr(native, "_decode_match_windows", None)
    starts = []
    if run is not None:
        monkeypatch.setattr(matching, "jit_enabled", lambda: True)
        monkeypatch.setattr(matching, "_BUILD_SCALE", 1.0)
        blocks = []

        def timed(decoder, certified, began, shots, whole=True):
            if decoder is interior:
                blocks.append(shots)
                if len(blocks) == 2:
                    decoder._costs[1] = 1.0  # make building pay without a timing threshold

        def record(*args):
            assert args[0] is interior._near
            starts.append((args[2], args[4]))
            return run(*args)

        monkeypatch.setattr(matching.CompiledMatchingDecoder, "_timed", timed)
        monkeypatch.setattr(native, "_decode_match_windows", record)
    np.testing.assert_array_equal(dec.decode_shots(x), expected)
    if run is not None:
        assert blocks == [len(x), len(x)]
        assert starts == [(dec.edges.start(9, 113), 32)]


def test_grouped_windows_preserve_open_shots(monkeypatch):
    """A refusal at either end must survive successful matching through the middle."""
    from shepherd.decoders import _window
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

    _, compiled = _compiled("pymatching", repetition_code, 2, 12)
    # Closed pairs at the two ends. Each interior detector has its own boundary.
    items = [(1., [{0: 1, 1: 1, 62: 1}]), (1., [{60: 1, 61: 1, 62: 1}])]
    items.extend((1., [{i: 1, 62: 1}]) for i in range(2, 60))
    graph = Rounds(items, (2, 2, 2), 62)
    dec = WindowDecoder(compiled, graph.layout, 2, 4, graph=graph, retry_unmatched=True)
    ref = WindowDecoder(compiled, graph.layout, 2, 4, graph=graph, retry_unmatched=True)
    x = np.zeros((6, 62), dtype=np.uint8)
    x[:, 14] = 1
    x[[1, 3], 0] = 1
    x[[2, 3], 60] = 1
    x[4, :2] = x[5, -2:] = 1
    native = _window.sdim_native()
    run = getattr(native, "_decode_match_windows", None)
    calls = []
    if run is not None:
        monkeypatch.setattr(matching, "_BUILD_SCALE", 0.)
        monkeypatch.setattr(matching, "jit_enabled", lambda: True)

        def observe(*args):
            calls.append(args[4])
            return run(*args)

        monkeypatch.setattr(native, "_decode_match_windows", observe)
    actual = dec.decode_shots(x)
    with monkeypatch.context() as patch:
        patch.setattr(_window, "sdim_native", lambda: None)
        expected = ref.decode_shots(x)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, dec.whole(31).decode_shots(x))
    np.testing.assert_array_equal(actual[:, 0], [1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(dec._last_retry, [False, True, True, True, False, False])
    assert dec.last_retries == dec.last_whole_retries == 3
    if run is not None:
        assert calls == [12]


@pytest.mark.parametrize("name, q", [("pymatching", 2), ("union_find", 2), ("union_find", 3)])
def test_forward_only_columns_match_dense_windows(name, q):
    layout = _layout(surface_code, q)
    decoder = WindowDecoder(_compiled(name, surface_code, q, 12)[1], layout, commit=3, buffer=6)
    dem = _model(surface_code, q, 40)
    values = np.asarray(dem.compile_sampler(17).sample(128)[0], dtype=np.uint8)
    values.setflags(write=False)

    class Columns:
        shape, ndim, dtype = values.shape, values.ndim, values.dtype
        start = end = 0

        def __getitem__(self, key):
            rows, cols = key
            assert rows == slice(None) and cols.step is None
            assert self.start <= cols.start <= self.end < cols.stop <= self.shape[1]
            assert cols.stop - cols.start <= 9 * layout[1]
            self.start, self.end = cols.start, cols.stop
            return values[key]

    expected = decoder.decode_shots(values)
    columns = Columns()
    actual = decoder.decode_shots(columns)
    assert columns.start > 0 and columns.end == dem.num_detectors
    assert actual.dtype == expected.dtype and np.array_equal(actual, expected)
