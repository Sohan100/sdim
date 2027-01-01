"""Skipping an unobserved part in native matching must preserve ties, refusals and weights."""
import numpy as np
import pytest

pytest.importorskip("pymatching")

from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
from test_pymatching_lift import reference_decode


@pytest.mark.skipif(not hasattr(matching._sdim_native(), "_match_tables_first"), reason="needs native first tables")
@pytest.mark.parametrize("shots", [1, 8, 31, 32, 64])
def test_short_first_call_leaves_component_search_to_full_tables(monkeypatch, shots):
    monkeypatch.setattr(matching, "_BUILD_SCALE", float("inf"))
    u = np.array([0, 0, 1, 2, 2, 3], np.int64)
    v = np.array([-1, 1, -1, -1, 3, -1], np.int64)
    decoder = matching.CompiledMatchingDecoder(
        dimension=2, num_detectors=4, num_observables=1, edge_u=u, edge_v=v,
        edge_cu=np.ones_like(u), edge_cv=np.ones_like(u),
        edge_obs=np.array([[1], [0], [0], [0], [0], [0]], np.int64), edge_weight=np.ones(6))
    data = np.zeros((64, 4), np.uint8)
    data[::2, 0] = 1
    data[::3, 3] = 1
    for rows in (data[:shots], data):
        np.testing.assert_array_equal(decoder.decode_shots(rows), rows[:, :1])
    assert decoder._local.has_unread == (shots >= matching._PART_SHOTS)
    monkeypatch.setattr(matching, "_BUILD_SCALE", 0)
    assert decoder._certifies(4097, True)
    assert decoder._near.has_unread
    np.testing.assert_array_equal(decoder.decode_shots(data), data[:, :1])


@pytest.mark.skipif(matching._native_match() is None, reason="needs native matching")
def test_unread_matching_parts(monkeypatch):
    native = matching._sdim_native()
    monkeypatch.setattr(matching, "_BUILD_SCALE", 0)
    monkeypatch.setattr(matching, "jit_enabled", lambda: True)
    # Node 1 has two tied paths to different observable classes. The unread chain 3..66
    # is 64 edges from its boundary at most. Its last event is safe in PyMatching
    # (distance 2**31-128), but exceeds the native solver's conservative clock bound.
    # The island 67--68 has no boundary, so one event can refuse the entire shot.
    n, high = 69, 2 ** 24 - 1
    u = np.array([0, 0, 1, 2, *range(3, 67), 67], dtype=np.int64)
    v = np.array([-1, 1, 2, -1, -1, *range(3, 66), 68], dtype=np.int64)
    weight = np.full(len(u), float(high))
    obs = np.zeros((len(u), 1), dtype=np.int64)
    obs[0] = 1
    decoder = matching.CompiledMatchingDecoder(
        dimension=2, num_detectors=n, num_observables=1, edge_u=u, edge_v=v,
        edge_cu=np.ones_like(u), edge_cv=np.ones_like(u), edge_obs=obs, edge_weight=weight)
    assert not decoder._guard() and decoder._certifies(4097, True)
    keep = decoder._certified[4]
    events = [[66], [0, 66], [1, 3], [0, 3, 67], [0, 3], [3], [0], [3, 4]]
    rows = np.zeros((len(events), 8 * len(keep)), dtype=np.uint8)
    for i, fired in enumerate(events):
        rows[i, fired] = 1
    dense = rows[:, :n].copy()
    packed = np.packbits(rows, axis=1, bitorder="little")
    ptr = np.cumsum([0, *map(len, events)], dtype=np.int64)
    idx = np.concatenate(events).astype(np.int64)
    tied = decoder._matching.decode_batch(dense[2:3])[0, 0]
    expected = np.array([0, 1, tied, 0, 1, 0, 1, 0], dtype=np.int64)[:, None]
    np.testing.assert_array_equal(decoder.decode_shots(dense), expected)
    np.testing.assert_array_equal(decoder.decode_shots_sparse(ptr, idx, np.ones_like(idx)), expected)
    out = np.empty_like(expected)
    rest = np.empty(len(rows), dtype=np.int64)
    weights = np.empty_like(rest)
    raw = np.empty_like(packed)
    words = np.empty((len(rows), (len(keep) + 7) // 8), dtype=np.uint64)

    def check(left, left_rows, predict):
        unresolved = [2, 3] if predict else [0, 1, 2, 3]
        np.testing.assert_array_equal(rest[:left], unresolved)
        np.testing.assert_array_equal(left_rows[:left, :len(keep)], packed[unresolved])
        solved = np.delete(np.arange(len(rows)), unresolved)
        np.testing.assert_array_equal(out[solved], expected[solved])

    # Direct tables start unprojected. Public tables enable skipping after the clock check.
    local = native.match_tables_local(n, u, v, weight, obs)
    check(native.decode_match_sparse(local, ptr, idx, raw, out, rest, True), raw, False)
    local._allow_unread()
    for tables in (local, decoder._local_tables(), decoder._near):
        assert tables.has_unread and tables.guarded
        for predict in (False, True):
            out.fill(-1)
            check(native.decode_match_sparse(tables, ptr, idx, raw, out, rest, predict), raw, predict)
            out.fill(-1)
            left = native.decode_match(tables, rows.view(np.uint64), keep, words, out, rest,
                                       weights[:0] if predict else weights)
            check(left, words.view(np.uint8), predict)
            if not predict:
                np.testing.assert_array_equal(weights[4:], [8 * high, 4 * high, 4 * high, 4 * high])

    class Recorder:
        @property
        def _rows_graph(self):
            return self

        def decode_batch(self, given, *, bit_packed_shots):
            seen.append(given.copy())
            return decoder._matching.decode_batch(given, bit_packed_shots=bit_packed_shots)

    # The original event count, even for the wholly unread row, sets the small-call budget.
    seen, selected = [], [2, 4, 7]
    few = matching._few_rows(decoder, decoder._near, 1)
    np.testing.assert_array_equal(few(dense[selected], Recorder()), expected[selected])
    np.testing.assert_array_equal(np.concatenate(seen), packed[selected])


@pytest.mark.skipif(not hasattr(matching._sdim_native(), "LiftRows"), reason="needs native lifted matching")
@pytest.mark.parametrize("q", [3, 5, 4])
@pytest.mark.parametrize("shots", [1, 71])
def test_lift_preserves_all_events_on_every_mixed_pass(q, shots, monkeypatch):
    # Two identical pairs, each with one boundary, only the first one read.
    # With all four fired, peeling the inner edges leaves +2 on *both*
    # components. That second call to PyMatching must see both residuals.
    ones = np.ones(4, dtype=np.int64)
    decoder = matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=10, num_observables=1,
        edge_u=np.array([0, 7, 0, 7], dtype=np.int64), edge_v=np.array([1, 8, -1, -1], dtype=np.int64),
        edge_cu=ones, edge_cv=(q - 1) * ones, edge_weight=np.ones(4),
        edge_obs=np.array([[0], [0], [1], [0]], dtype=np.int64))
    sent = []
    original = matching._edges_call

    def recorder(graph):
        decode = original(graph)

        def call(events):
            sent.append(tuple(events.tolist()))
            return decode(events)

        return call

    monkeypatch.setattr(matching, "_edges_call", recorder)
    rows = np.zeros((shots, 10), dtype=np.uint8)
    rows[:, [7, 8, 9]] = 1                  # 9 has no edge
    assert not decoder.decode_shots(rows).any()
    assert not sent
    rows[:, [0, 1]] = 1
    np.testing.assert_array_equal(decoder.decode_shots(rows), np.full((shots, 1), 2))
    assert sent == [(0, 1, 7, 8), (0, 7)]
    sent.clear()
    # A second call exercises the reused native buffers after mixed rows.
    rows[:, [0, 1]] = 0
    assert not decoder.decode_shots(rows).any()
    assert not sent


def _equal_edges(q, weight=1.0):
    u = np.array([0, 0, 1, 2, 3, 4, 5], np.int64)
    v = np.array([-1, 1, 2, 3, 4, 5, -1], np.int64)
    return matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=6, num_observables=2, edge_u=u, edge_v=v,
        edge_cu=np.where(u % 2, q - 1, 1), edge_cv=np.where(v < 0, 0, 1),
        edge_obs=np.array([[1, 0], [1, 2], [0, 1], [0, 0], [0, 0], [1, 0], [0, 0]], np.int64),
        edge_weight=np.full(len(u), weight, np.float64), matching_passes=3)


@pytest.mark.parametrize("q", [3, 4, 6, 65537, 2147483646, 2147483647])
@pytest.mark.parametrize("weight", [1., 0.25])
def test_uniform_lift_all_event_sets_against_the_general_decoder(q, weight):
    # Include tied paths, two boundary events, and charges that need a second pass.
    data = (np.arange(64)[:, None] >> np.arange(6)) & 1
    data = data * np.array([1, 2, 1 - q, q - 1, 1, -2], np.int64)
    decoder = _equal_edges(q, weight)
    expected = _equal_edges(q, weight)._decode_blocks(data)
    for rows, want in ((data, expected), (data[::-1].copy(), expected[::-1])):
        np.testing.assert_array_equal(decoder.decode_shots(rows), want)


@pytest.mark.skipif(not hasattr(matching._sdim_native(), "LiftRows"), reason="needs native lifted matching")
def test_uniform_lift_does_not_bypass_a_replaced_graph(monkeypatch):
    decoder = _equal_edges(3)
    graph = decoder._matching
    if not hasattr(graph, "_matching_graph"):
        pytest.skip("PyMatching uses its public method")

    class Wrapped:
        def decode_to_edges_array(self, events):
            raise KeyboardInterrupt

    data = np.array([[1, 0, 0, 0, 0, 0]], np.int64)
    with monkeypatch.context() as patch:
        patch.setattr(graph, "_matching_graph", Wrapped())
        with pytest.raises(KeyboardInterrupt):
            decoder.decode_shots(data)


@pytest.mark.skipif(not hasattr(matching._sdim_native(), "LiftRows"), reason="needs native lifted matching")
@pytest.mark.parametrize("shots", [1, 65])
def test_replaced_graph_sees_unread_events_after_warming(monkeypatch, shots):
    # A boundary on each component. Only the second component is read.
    ones = np.ones(2, np.int64)
    decoder = matching.CompiledMatchingDecoder(
        dimension=3, num_detectors=2, num_observables=1,
        edge_u=np.arange(2, dtype=np.int64), edge_v=-ones,
        edge_cu=ones, edge_cv=np.zeros_like(ones), edge_weight=np.ones(2),
        edge_obs=np.array([[0], [1]], np.int64))
    graph = decoder._matching
    if not hasattr(graph, "_matching_graph"):
        pytest.skip("PyMatching uses its public method")

    class Wrapped:
        def decode_to_edges_array(self, events):
            assert events.tolist() == [0]
            raise KeyboardInterrupt

    data = np.array([[1, 0]], np.int64)
    assert not decoder.decode_shots(data).any()
    with monkeypatch.context() as patch:
        patch.setattr(graph, "_matching_graph", Wrapped())
        with pytest.raises(KeyboardInterrupt):
            if shots == 1:
                decoder.decode_shots(data)
            else:
                offsets = np.ones(shots + 1, np.int64)
                offsets[0] = 0
                decoder.decode_shots_sparse(offsets, np.array([0], np.int64), np.array([1], np.int64))
    assert not decoder.decode_shots(data).any()


@pytest.mark.skipif(not hasattr(getattr(matching._sdim_native(), "LiftRows", None), "_uniform_edges"),
                    reason="needs native equal-weight matching")
def test_uniform_pairs_only_take_unique_short_matchings():
    decoder = _equal_edges(3)
    seen = []
    call = matching._edges_call(decoder._matching)

    def record(events):
        seen.append(tuple(events.tolist()))
        return call(events)

    # Use the native entry point to observe where it needs PyMatching.
    lift = matching._sdim_native().LiftRows(
        record, decoder._matchable, decoder.num_detectors, decoder.num_observables,
        decoder._adj_start, decoder._adj_other, decoder._adj_edge, decoder._edge_u, decoder._edge_v,
        decoder._coef_u, decoder._coef_v, decoder._inv_u, decoder._inv_v, decoder._obs, decoder.dimension)
    lift._uniform_edges(decoder.edge_weight)
    events = [[0], [2, 3], [0, 2, 3], [0, 1, 4, 5], [1, 2, 3], [0, 5], [1, 3], [2]]
    rows = np.zeros((len(events), decoder.num_detectors), np.int64)
    for k, fired in enumerate(events):
        rows[k, fired] = 1
    # Just one pass here. Later residuals have their own matching.
    result = lift(rows, 1)
    other = _equal_edges(3)
    other.matching_passes = 1
    np.testing.assert_array_equal(result, other._decode_blocks(rows))
    # The two events at 0 and 5 each have a boundary edge and share no neighbour.
    assert seen == [(1, 2, 3), (1, 3), (2,)]


@pytest.mark.skipif(not hasattr(getattr(matching._sdim_native(), "LiftRows", None), "_uniform"),
                    reason="needs native equal-weight matching")
@pytest.mark.parametrize("q", [3, 6, 65537, 2147483647])
def test_larger_uniform_batches_leave_dense_rows_to_the_general_lift(q):
    n = 32
    u = np.r_[0, np.arange(n, dtype=np.int64)].astype(np.int64)
    v = np.r_[-1, np.arange(1, n), -1].astype(np.int64)

    def make():
        return matching.CompiledMatchingDecoder(
            dimension=q, num_detectors=n, num_observables=1, edge_u=u, edge_v=v,
            edge_cu=np.ones_like(u), edge_cv=np.where(v < 0, 0, q - 1),
            edge_obs=(np.arange(len(u)) == 0).astype(np.int64)[:, None], edge_weight=np.ones(len(u)))

    decoder = make()
    sparse = np.zeros((1000, n), np.int64)
    sparse[::2, 0] = -1
    sparse[::3, 7:9] = [1, -1]
    sparse[::11, 9] = q - 1
    decoder.decode_shots(sparse[:1])
    lift = decoder._lift_rows[1]
    assert lift._uniform
    dense = np.ones_like(sparse)
    assert lift(dense, decoder.matching_passes) is None
    other = make()
    for data in (sparse, dense, sparse[::-1].copy()):
        np.testing.assert_array_equal(decoder.decode_shots(data), other._decode_blocks(data))


@pytest.mark.parametrize("q", [3, 4, 6, 65537, 2147483646, 2147483647])
def test_mixed_components_match_the_per_shot_reference(q):
    # Two identical chains, only one with an observable. Cover every fired
    # set with both equal and unequal charges, and ambiguous pairs too.
    u = np.array([0, 0, 1, 2, 3, 3, 4, 5], np.int64)
    v = np.array([-1, 1, 2, -1, -1, 4, 5, -1], np.int64)
    decoder = matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=6, num_observables=1, edge_u=u, edge_v=v,
        edge_cu=np.ones_like(u), edge_cv=np.where(v < 0, 0, q - 1),
        edge_obs=(np.arange(len(u)) == 0).astype(np.int64)[:, None], edge_weight=np.ones(len(u)),
        matching_passes=3)
    for powers in (1, np.array([q - 1, 1, -2, -1, 1, q - 1], np.int64)):
        rows = ((np.arange(64, dtype=np.int64)[:, None] >> np.arange(6)) & 1) * powers
        expected = reference_decode(decoder, rows, 3)[0][-1]
        np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
        np.testing.assert_array_equal(decoder.decode_shots(np.tile(rows, (16, 1))), np.tile(expected, (16, 1)))
