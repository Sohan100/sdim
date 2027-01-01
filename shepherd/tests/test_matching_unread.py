"""Skipping an unobserved part in native matching must preserve ties, refusals and weights."""
import numpy as np
import pytest

pytest.importorskip("pymatching")

from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching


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
