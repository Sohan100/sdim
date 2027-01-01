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


@pytest.mark.parametrize("q", (3, 65537, 2147483647))
def test_first_match_from_a_circuit(q, monkeypatch, tmp_path):
    """A direct decoder, including its pickled form, must give the answers of the full model."""
    from concurrent.futures import ThreadPoolExecutor
    from sdim.dem import DetectorErrorModel
    from shepherd.benchmarking.ler import z_memory_circuit
    from shepherd.codes.css import repetition_code
    from shepherd.decoders._from_circuit import _folded_model, decoder_for_circuit, decoder_for_folded

    circuit = z_memory_circuit(repetition_code(9, q), p=0.0001, rounds=2048)
    decoder = Decoder.create("pymatching")
    dem = DetectorErrorModel.from_circuit(circuit)
    flat = decoder.compile_decoder_for_dem(dem)
    made = decoder_for_circuit(decoder, circuit)
    assert isinstance(made, _folded._LoopMatching)
    rows = dem.compile_sampler(seed=514).sample(29)[0].astype(np.int64)
    rows[0] = 0
    rows[1::4] *= -1
    rows[2::5] += q
    want = flat.decode_shots(rows)
    reloaded = pickle.loads(pickle.dumps(made))
    # Exercise the serialized fallback when edge names have no single repeated offset.
    original = _folded._Folded.__getstate__
    known = made._lines

    def between(obj):
        state = original(obj)
        # Another caller finishes naming the graph just after the snapshot is taken.
        obj._lines = known
        return state

    with monkeypatch.context() as patch:
        patch.setattr(made, "_lines", False)
        patch.setattr(_folded._Folded, "__getstate__", between)
        separate = pickle.loads(pickle.dumps(made))
    monkeypatch.setattr(_folded, "_LIFT_VALUES", 4 * flat.num_detectors)
    mapped = np.memmap(tmp_path / "rows", mode="w+", dtype=rows.dtype, offset=1, shape=rows.shape)
    mapped[:] = rows
    assert mapped.flags.c_contiguous and not mapped.flags.aligned
    fired = sdim_native().fired_detectors

    def bounded(batch, dimension):
        assert batch.flags.aligned and batch.flags.c_contiguous
        assert batch.size <= _folded._LIFT_VALUES
        return fired(batch, dimension)

    with monkeypatch.context() as patch:
        patch.setattr(sdim_native(), "fired_detectors", bounded)
        np.testing.assert_array_equal(made.decode_shots(mapped), want)
    for short in (made, reloaded, separate, decoder_for_folded(decoder, _folded_model(circuit))):
        np.testing.assert_array_equal(short.decode_shots(rows[:1]), want[:1])
        assert short._whole is None
        np.testing.assert_array_equal(short.decode_shots(rows[::-1]), want[::-1])
        np.testing.assert_array_equal(short._decode_shots_threads(rows, 3), want)
        ptr, det, val = sdim_native().fired_detectors(rows, q)
        np.testing.assert_array_equal(short.decode_shots_sparse(ptr, det, val), want)
        with ThreadPoolExecutor(3) as pool:
            groups = list(pool.map(short.decode_shots, np.array_split(rows, 5)))
        np.testing.assert_array_equal(np.concatenate(groups), want)
        # A uint64 outside signed range needs reduction before conversion, even on a byte-swapped array.
        unsigned = rows.astype(np.dtype("u8").newbyteorder("S"))
        unsigned[0, 0] = 2**64 - 1
        np.testing.assert_array_equal(short.decode_shots(unsigned), flat.decode_shots(unsigned))
        # One region spanning the whole graph, then repeat the sparse rows.
        dense = np.zeros((1, rows.shape[1]), dtype=np.uint8)
        dense[0, ::max(1, short._radius)] = 1
        np.testing.assert_array_equal(short.decode_shots(dense), flat.decode_shots(dense))
        assert short._whole is not None
        np.testing.assert_array_equal(short.decode_shots(rows), want)
        got = short.decode_shots_with_lines(rows[:3])
        expected = flat.decode_shots_with_lines(rows[:3])
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(a, b)


def test_repeated_columns_match_individual_passes():
    """Include an empty stretch, detectors untouched by a pass, and empty observable columns."""
    rng = np.random.default_rng(234)
    for i in range(60):
        count = int(rng.integers(1, 44))
        ptr = np.cumsum(np.r_[0, rng.integers(0, 6, count)], dtype=np.int64)
        edges = _folded.Edges(ptr, rng.integers(0, 73, ptr[-1]), rng.integers(-4, 4, ptr[-1]),
                              rng.integers(0, 17, (count, i % 4)), rng.random(count), 73)
        first = int(rng.integers(count))
        size = int(rng.integers(count - first + 1))
        step = int(rng.integers(1, 19))
        period = _folded.Period(first, size, step)
        more = i + 2
        parts = [edges.part(0, first, 0)]
        parts.extend(edges.part(first, first + size, step * k) for k in range(more))
        parts.append(edges.part(first, count, more * step))
        expected = _folded._joined(parts, edges.num_detectors + more * step)
        actual = _folded.with_more_passes(edges, period, more)
        assert _folded._same(actual, expected)
        for a, b in zip(actual[:5], expected[:5]):
            assert a.dtype == b.dtype


def test_reloaded_matcher_with_no_observables():
    """A nonempty syndrome still has no recorded corrections if there is nothing to predict."""
    from sdim.dem import DetectorErrorModel, ErrorMechanism

    decoder = Decoder.create("pymatching")

    def build(k):
        lines = []
        for i in range(k):
            lines.append(ErrorMechanism(0.01, [{i: 1}]))
            if i:
                lines.append(ErrorMechanism(0.01, [{i - 1: 1, i: 2}]))
        return decoder.compile_decoder_for_dem(DetectorErrorModel(3, k, 0, lines))

    short = _folded._LoopMatching(build, 800, 12, 96, as_whole=True)
    reloaded = pickle.loads(pickle.dumps(short))
    rows = np.zeros((4, 800), dtype=np.int64)
    rows[1, 2] = 2
    rows[3, -2:] = [1, 2]
    flat = build(800)
    for batch in (rows, rows[:0], np.full(rows.shape, None, dtype=object)):
        np.testing.assert_array_equal(reloaded.decode_shots(batch), flat.decode_shots(batch))
        np.testing.assert_array_equal(reloaded._decode_shots_threads(batch, 2), flat.decode_shots(batch))
        expected = flat.decode_shots_with_lines(batch)
        assert expected[2].size == 0
        for a, b in zip(reloaded.decode_shots_with_lines(batch), expected, strict=True):
            np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="shape"):
        reloaded.decode_shots_with_lines(rows[:, :-1])
    with pytest.raises(ValueError, match="shape"):
        reloaded.decode_shots(rows[:, :-1])
    with pytest.raises(ValueError, match="threads"):
        reloaded._decode_shots_threads(rows, 0)


@pytest.mark.parametrize("q", (2, 3, 2147483647))
def test_named_calls_reuse_the_full_search_after_loading(q, monkeypatch):
    """Every named call, including the first after loading, must use the full search order."""
    from sdim.dem import DetectorErrorModel
    from shepherd.benchmarking.ler import z_memory_circuit
    from shepherd.codes.css import repetition_code
    from shepherd.decoders._from_circuit import decoder_for_circuit

    circuit = z_memory_circuit(repetition_code(9, q), p=0.0001, rounds=2048)
    model = DetectorErrorModel.from_circuit(circuit)
    rows = model.compile_sampler(seed=514).sample(16)[0].astype(np.int64)
    rows[1::4] *= -1
    decoder = Decoder.create("pymatching")
    live = decoder_for_circuit(decoder, circuit)
    assert isinstance(live, _folded.FoldedMatching)
    loaded = pickle.loads(pickle.dumps(live))
    expected = decoder.compile_decoder_for_dem(model).decode_shots_with_lines(rows)
    assert len(expected[2]) > 1

    def no_rebuild():
        pytest.fail("the named decoder already knows each edge's line")

    for compiled in (loaded, live):
        for repeat in range(2):
            if repeat:
                monkeypatch.setattr(compiled, "_flat", no_rebuild)
            for a, b in zip(compiled.decode_shots_with_lines(rows), expected, strict=True):
                np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(compiled.decode_shots(rows), expected[0])


@pytest.mark.parametrize("q", (2, 3, 2147483647))
@pytest.mark.parametrize("surface", (False, True))
def test_same_lines_after_loading(q, surface):
    """Check the order of peeling and the choice at a tie, including after a second pickle."""
    from sdim.dem import DetectorErrorModel
    from shepherd.benchmarking.ler import z_memory_circuit
    from shepherd.codes.css import repetition_code, surface_code
    from shepherd.decoders._from_circuit import _folded_model, _on_a_short_graph, decoder_for_circuit

    code = surface_code(7, q) if surface else repetition_code(9, q)
    decoder = Decoder.create("pymatching")

    def circuit(rounds):
        return z_memory_circuit(code, p=0.005 if surface else 0.0001, rounds=rounds)

    def folded(c):
        return _on_a_short_graph(decoder, _folded_model(c), for_task=True)

    c = circuit(2048)
    dem = DetectorErrorModel.from_circuit(c)
    rows = dem.compile_sampler(seed=514).sample(128 if surface else 16)[0].astype(np.int64, copy=False)
    rows[1::4] *= -1
    # At q=2 row 63 of the surface memory can have two different sets of named edges.
    if surface:
        rows = rows[63:64].copy()
    expected = decoder.compile_decoder_for_dem(dem).decode_shots_with_lines(rows)
    assert len(expected[2]) > 1
    direct = decoder_for_circuit(decoder, c)
    short = direct if q == 2 else folded(c)
    assert isinstance(short, _folded.FoldedMatching)

    def check(matcher):
        for a, b in zip(matcher.decode_shots_with_lines(rows), expected, strict=True):
            np.testing.assert_array_equal(a, b)

    if direct is not short:
        check(direct)
        check(pickle.loads(pickle.dumps(direct)))
    before = pickle.dumps(short)
    loaded = pickle.loads(before)
    assert loaded._whole is None
    check(loaded)
    check(short)
    assert short._whole is not None
    after = pickle.dumps(short)
    check(pickle.loads(after))
    assert len(after) <= len(before) + 64
    # Changing the pass count may use a few extra bytes for integers, never a graph per pass.
    longer = folded(circuit(8192))
    assert isinstance(longer, _folded.FoldedMatching)
    assert len(pickle.dumps(longer)) <= len(before) + 64


def test_matching_line_repeat_starts_after_edge_repeat():
    """The first two errors have the same edges as a pass but the opposite line order."""
    from sdim.dem import DetectorErrorModel
    from sdim.stim_io import from_stim
    from shepherd.decoders._from_circuit import decoder_for_circuit

    text = """R 0 1 2
X_ERROR(0.01) 1
X_ERROR(0.01) 0
M 0 1
DETECTOR rec[-2]
DETECTOR rec[-2] rec[-1]
REPEAT 1024 {
    R 0 1
    X_ERROR(0.01) 0
    X_ERROR(0.01) 1
    M 0 1
    DETECTOR rec[-2]
    DETECTOR rec[-2] rec[-1]
}
M 2
OBSERVABLE_INCLUDE(0) rec[-1]"""
    decoder = Decoder.create("pymatching")
    compiled = decoder_for_circuit(decoder, text)
    assert isinstance(compiled, _folded.FoldedMatching)
    saved = pickle.dumps(compiled)
    longer = decoder_for_circuit(decoder, text.replace("1024", "8192"))
    assert len(pickle.dumps(longer)) <= len(saved) + 64
    rows = np.zeros((2, compiled.num_detectors), dtype=np.int64)
    rows[0, [0, 1, 2, 3, -2, -1]] = 1
    rows[1, 1::51] = 1
    full = decoder.compile_decoder_for_dem(DetectorErrorModel.from_circuit(from_stim(text)))
    expected = full.decode_shots_with_lines(rows)
    for model in (compiled, pickle.loads(saved)):
        for a, b in zip(model.decode_shots_with_lines(rows), expected, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("q", (3, 65537, 2147483647))
def test_one_longer_region(q, monkeypatch):
    """One long region, unmodified ends, and an eventual shot needing the whole graph."""
    from concurrent.futures import ThreadPoolExecutor

    decoder = Decoder.create("pymatching")

    def build(k):
        return decoder.compile_decoder_for_dem(equal_weights("repetition", 5, q, k))

    short = _folded._LoopMatching(build, 1600, 12, 96, as_whole=True)
    full = build(short.passes)
    rows = np.zeros((8, full.num_detectors), dtype=np.int64)
    s = short.period.detectors
    pattern = np.arange(0, 142 * s, max(1, short._radius - 1))
    for i, left in enumerate((0, 1, 440 * s, rows.shape[1] - 142 * s)):
        rows[i, left + pattern] = np.arange(pattern.size) % (q - 1) + 1
        rows[i + 4, left + pattern] = q - rows[i, left + pattern]
    expected = full.decode_shots(rows)
    before = len(pickle.dumps(short))

    def interrupted(k):
        assert short._levels[0].passes < k <= short.passes // 3
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(short, "_compiled", interrupted)
        with pytest.raises(KeyboardInterrupt):
            short.decode_shots(rows)
    assert short._whole is None and len(short._levels) == 1

    # Build the extra window both on a cold graph and from independent threads.
    with monkeypatch.context() as patch:
        patch.setattr(_folded.matching, "_is_loaded", lambda: False)
        with ThreadPoolExecutor(3) as pool:
            parts = list(pool.map(short.decode_shots, np.array_split(rows, 3)))
    np.testing.assert_array_equal(np.concatenate(parts), expected)
    assert short._whole is None and len(short._levels) == 2
    assert short._levels[1].passes <= short.passes // 3
    assert len(pickle.dumps(short)) <= before + 64
    saved = pickle.loads(pickle.dumps(short))
    assert saved._whole is None and len(saved._levels) == 1
    for dec in (short, saved):
        np.testing.assert_array_equal(dec.decode_shots(rows[::-1]), expected[::-1])
        assert dec._whole is None and len(dec._levels) == 2
        ptr, det, val = sdim_native().fired_detectors(rows, q)
        np.testing.assert_array_equal(dec.decode_shots_sparse(ptr, det, val), expected)
        assert len(dec._levels) == 2
    long = np.zeros_like(rows[:1])
    long[:, ::short._radius] = 1
    np.testing.assert_array_equal(short.decode_shots(long), full.decode_shots(long))
    assert len(short._levels) == 1 and short._whole is not None
    for got, want in zip(saved.decode_shots_with_lines(rows), full.decode_shots_with_lines(rows), strict=True):
        np.testing.assert_array_equal(got, want)
    assert len(saved._levels) == 1 and saved._whole is not None

    # When the source lines have no single period, naming takes the supplied full
    # graph instead of expanding the short one. Release the extra window there too.
    def flat():
        assert len(other._levels) == 1
        return full

    other = _folded._LoopMatching(build, 1600, 12, 96, as_whole=True, flat=flat)
    np.testing.assert_array_equal(other.decode_shots(rows), expected)
    assert len(other._levels) == 2
    other._find_lines()
    other._lines = False
    for got, want in zip(other.decode_shots_with_lines(rows), full.decode_shots_with_lines(rows), strict=True):
        np.testing.assert_array_equal(got, want)
    assert len(other._levels) == 1 and other._whole is full


def test_one_more_pass_at_the_tail():
    """Reaching the true tail on the last affordable pass needs no padding on the right."""
    decoder = Decoder.create("pymatching")

    def build(k):
        return decoder.compile_decoder_for_dem(equal_weights("repetition", 5, 3, k))

    short = _folded._LoopMatching(build, 1200, 12, 96, as_whole=True)
    level = short._levels[0]
    budget = (level.passes + 1) * short.period.edges * _folded._BYTES_PER_EDGE
    first = level.lo + (short.passes - level.passes - 1) * short.period.detectors + short._radius
    row = np.zeros((1, short.num_detectors), dtype=np.int64)
    row[0, first::short._radius] = 1
    row[0, -1] = 2
    short._most_memory = budget - 1
    with pytest.raises(_folded.TooLong):
        short.decode_shots(row)
    assert short._whole is None and len(short._levels) == 1
    short._most_memory = budget
    np.testing.assert_array_equal(short.decode_shots(row), build(short.passes).decode_shots(row))
    assert short._whole is None and short._levels[1].passes == level.passes + 1


def test_first_edges_in_the_larger_window(monkeypatch):
    """Nearby pairs all have one forced edge. The bounds of their window can be reused."""
    decoder = Decoder.create("pymatching")

    def build(k):
        return decoder.compile_decoder_for_dem(equal_weights("repetition", 5, 3, k))

    short = _folded._LoopMatching(build, 1200, 12, 96, as_whole=True)
    full = build(short.passes)
    s = short.period.detectors
    inner = (full.edge_v >= 0) & (np.abs(full.edge_u - full.edge_v) == 1)
    k = np.flatnonzero(inner & (full.edge_u // s == 100))[0]
    offset = np.arange(0, 143, 4) * s
    row = np.zeros((1, full.num_detectors), dtype=np.int64)
    row[0, full.edge_u[k] + offset] = full.edge_cu[k]
    row[0, full.edge_v[k] + offset] = full.edge_cv[k]
    expected = full.decode_shots(row)
    monkeypatch.setattr(_folded.matching, "_is_loaded", lambda: False)
    np.testing.assert_array_equal(short.decode_shots(row), expected)
    longer = short._levels[1].compiled
    bounds = longer._first_bounds[0]
    assert bounds is not None
    np.testing.assert_array_equal(short.decode_shots(row), expected)
    assert longer._first_bounds[0] is bounds and "_matching" not in vars(longer)


@pytest.mark.parametrize("q", (3, 2147483647))
@pytest.mark.parametrize("sparse", (False, True))
def test_many_short_calls_take_the_whole_graph(q, sparse, monkeypatch):
    """One shot at a time is faster on the whole graph. The switch to it must not change a prediction."""
    monkeypatch.setattr(_folded, "_SHORT_CALLS", 5)
    decoder = Decoder.create("pymatching")

    def compile_passes(k):
        return decoder.compile_decoder_for_dem(equal_weights("surface", 3, q, k))

    short, whole = _folded._LoopMatching(compile_passes, 384, 12, 112, as_whole=True), compile_passes(384)
    n = whole.num_detectors
    rng = np.random.default_rng(7)
    rows = np.zeros((40, n), dtype=np.int64)
    for row in rows[1:]:
        row[rng.integers(0, n, 8)] = rng.integers(1, q, 8)
    expected = whole.decode_shots(rows)
    limit = 5 + n // 64

    def decode(compiled, rows):
        if not sparse:
            return compiled.decode_shots(rows)
        return compiled.decode_shots_sparse(*sdim_native().fired_detectors(np.ascontiguousarray(rows), q))

    assert limit > 20
    for shots in (slice(None), slice(0, 1)):        # many events, and none
        np.testing.assert_array_equal(decode(short, rows[shots]), expected[shots])
    assert short._short_calls == .125
    short._short_calls = 0
    for call in range(limit + 5):
        i = 1 + call % (len(rows) - 2)
        shots = slice(i, i + 1 + call % 2)
        np.testing.assert_array_equal(decode(short, rows[shots]), expected[shots])
        assert (short._whole is not None) == (call >= limit)
        if call == 20:
            copied = pickle.loads(pickle.dumps(short))
            assert copied._short_calls == 0 and short._short_calls == 21
    np.testing.assert_array_equal(decode(short, rows), expected)
    for wrong in (rows[:1, :-1], rows[0], np.array(3)):
        with pytest.raises(ValueError):
            short.decode_shots(wrong)
    # Without the memory for the whole graph, the decoder goes on as before.
    monkeypatch.setattr(_folded, "_SHORT_CALLS", -n)

    def no_memory():
        raise MemoryError

    monkeypatch.setattr(copied, "_whole_graph", no_memory)
    for i in range(3):
        np.testing.assert_array_equal(decode(copied, rows[i:i + 1]), expected[i:i + 1])
    assert copied._whole_fails
