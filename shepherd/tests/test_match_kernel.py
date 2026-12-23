"""
`sdim._native.decode_match`, the exact matching solver of the "pymatching" decoder at q = 2.

It may predict a shot only when every correction of minimum weight, in PyMatching's integer
weights, moves the same observables, and must leave every other shot, packed, to PyMatching. The
oracles are a sum over all corrections on small graphs, and PyMatching's own matchings, their
weights included, on larger graphs and on circuits.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

pytest.importorskip("pymatching")

from shepherd.decoders import pymatching_binarized_qudit_syndromes as _decoders
from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder

from test_pymatching_batch import compare_decoder, per_shot

pytestmark = pytest.mark.skipif(_decoders._native_match() is None, reason="sdim._native has no decode_match")

AMBIGUOUS = -3


@pytest.fixture(autouse=True)
def certify_at_once(monkeypatch):
    monkeypatch.setattr(_decoders, "_BUILD_SCALE", 0)
    # Without numba's JIT the decoder makes no tables, but the solver is native and works there too.
    monkeypatch.setattr(_decoders, "jit_enabled", lambda: True)


def decoder_of(nodes, u, v, weight, obs) -> CompiledMatchingDecoder:
    ones = np.ones(len(u), dtype=np.int64)
    return CompiledMatchingDecoder(dimension=2, num_detectors=nodes, num_observables=obs.shape[1], edge_u=u,
                                   edge_cu=ones, edge_v=v, edge_cv=ones, edge_obs=obs, edge_weight=weight)


def random_graph(rng, nodes: int, edges: int, observables: int = 1, coboundary: bool = False):
    """Edges between near nodes and to the boundary, with few different weights, so that ties are common."""
    u = rng.integers(0, nodes, size=edges)
    v = np.clip(u + rng.integers(-3, 4, size=edges), 0, nodes - 1)
    v = np.where(rng.random(edges) < rng.choice([0.0, 0.1, 0.4]), -1, v)
    u, v = u[u != v], v[u != v]
    pairs = np.unique(np.stack([np.where(v < 0, u, np.minimum(u, v)), np.where(v < 0, -1, np.maximum(u, v))], 1), axis=0)
    u, v = pairs[:, 0], pairs[:, 1]
    weight = rng.integers(1, rng.choice([2, 4, 50]), size=len(u)).astype(np.float64)
    if rng.random() < 0.3:
        weight = weight * 0.37 + 0.01
    obs = (rng.random((len(u), observables)) < rng.choice([0.05, 0.5])).astype(np.int64)
    if coboundary:
        obs[v >= 0] = 0
    return u, v, weight, obs


def checks(nodes, u, v) -> np.ndarray:
    h = np.zeros((len(u), nodes), dtype=np.int64)
    h[np.arange(len(u)), u] = 1
    h[np.flatnonzero(v >= 0), v[v >= 0]] = 1
    return h


def solve(compiled, detections):
    """decode_match on uint8 `detections`: (solved, predictions, twice the integer weights or the reasons)."""
    compiled._build_lift()
    made = _decoders._masks_and_tables(compiled)
    near = _decoders._match_tables(compiled, made[1])
    assert near is not None
    keep = made[4]
    shots, width = len(detections), keep.shape[0]
    src = np.zeros((shots, 8 * width), dtype=np.uint8)
    cols = min(8 * width, detections.shape[1])
    src[:, :cols] = detections[:, :cols]
    src |= 254                                      # only bit 0 counts
    packed = np.zeros((shots, -(-width // 8)), dtype=np.uint64)
    out = np.zeros((shots, compiled.num_observables), dtype=np.int64)
    rest, weights = np.zeros(shots, dtype=np.int64), np.zeros(shots, dtype=np.int64)
    left = _decoders._native_match()(near, src.view(np.uint64), keep, packed, out, rest, weights)
    solved = weights >= 0
    assert np.array_equal(rest[:left], np.flatnonzero(~solved))
    fired = (src & keep.view(np.uint8))[rest[:left]]
    assert np.array_equal(packed[:left].view(np.uint8)[:, :width], np.packbits(fired, axis=1, bitorder="little"))

    # Feed the same events directly. Every prediction and every fallback
    # syndrome must match, including shots with ambiguous corrections.
    rows, events = np.nonzero(src & keep.view(np.uint8))
    ptr = np.zeros(shots + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=shots), out=ptr[1:])
    sparse_out = np.full_like(out, -1)
    sparse_rest = np.full_like(rest, -1)
    sparse_packed = np.full((shots, width), 255, dtype=np.uint8)
    count = _decoders._sdim_native().decode_match_sparse(
        near, ptr, events.astype(np.int64), sparse_packed, sparse_out, sparse_rest)
    assert count == left
    np.testing.assert_array_equal(sparse_rest[:count], rest[:left])
    np.testing.assert_array_equal(sparse_packed[:count], packed[:left].view(np.uint8)[:, :width])
    np.testing.assert_array_equal(sparse_out[solved], out[solved])
    return solved, out, weights


def assert_exact(compiled, detections) -> np.ndarray:
    """Solved shots have PyMatching's weight and the predictions of its graph with the paths' fault ids."""
    solved, out, weights = solve(compiled, detections)
    fired = np.zeros((len(detections), compiled._num_nodes), dtype=np.uint8)
    fired[:] = detections[:, :compiled._num_nodes] & compiled._matchable
    # A shot that cannot be matched raises here, so none of those is solved.
    expected, weight = compiled._matching.decode_batch(fired[solved], return_weights=True)
    scale = _decoders.integer_weights(compiled.edge_weight)[1]
    assert np.array_equal(out[solved], expected[:, :compiled.num_observables])
    assert np.array_equal(weights[solved], np.rint(2 * scale * weight).astype(np.int64))
    return weights


@pytest.mark.parametrize("seed", range(60))
def test_it_solves_no_shot_with_two_best_predictions(seed):
    """Every set of at most 11 edges is a correction: their least weight, and the predictions that reach it."""
    rng = np.random.default_rng(seed)
    nodes = int(rng.integers(2, 7))
    u, v, weight, obs = random_graph(rng, nodes, 11, observables=2, coboundary=seed % 2 == 0)
    if len(u) == 0:
        pytest.skip("no edge")
    compiled = decoder_of(nodes, u, v, weight, obs)
    exact = _decoders.integer_weights(weight)[0]
    sets = (np.arange(1 << len(u))[:, None] >> np.arange(len(u))) & 1
    syndrome = (sets @ checks(nodes, u, v) % 2) @ (1 << np.arange(nodes))
    moved = (sets @ obs % 2) @ np.array([1, 2])
    total = sets @ exact
    detections = ((np.arange(1 << nodes)[:, None] >> np.arange(nodes)) & 1).astype(np.uint8)
    solved, out, weights = solve(compiled, detections)
    for s in range(1 << nodes):
        fired = detections[s, :compiled._num_nodes] & compiled._matchable
        mine = np.flatnonzero(syndrome == fired @ (1 << np.arange(compiled._num_nodes)))
        if len(mine) == 0:
            assert not solved[s]
            continue
        best = mine[total[mine] == total[mine].min()]
        if len(set(moved[best])) > 1:
            assert not solved[s]
        if solved[s]:
            assert weights[s] == 2 * total[best[0]]
            assert out[s] @ np.array([1, 2]) == moved[best[0]]
    assert solved[0] and weights[0] == 0


@pytest.mark.parametrize("seed", range(40))
def test_random_graphs_with_ties(seed):
    rng = np.random.default_rng(1000 + seed)
    nodes = int(rng.integers(8, 70))
    u, v, weight, obs = random_graph(rng, nodes, 3 * nodes, observables=int(rng.integers(1, 4)), coboundary=seed % 2 == 0)
    compiled = decoder_of(nodes, u, v, weight, obs)
    faults = (rng.random((800, len(u))) < rng.choice([0.03, 0.15, 0.4])).astype(np.int64)
    assert_exact(compiled, (faults @ checks(nodes, u, v) % 2).astype(np.uint8))


@pytest.mark.parametrize("family, rotated, L, noise, p, share", [
    ("surface", True, 11, "dep", 0.01, 0.99), ("surface", True, 7, "biased", 0.01, 0.99),
    ("surface", False, 7, "dep1", 0.01, 0.99), ("surface", True, 6, "dep", 0.03, 0.8),
    ("repetition", True, 9, "dep", 0.05, 0.9), ("surface", True, 5, "dep", 0.1, 0.8)])
def test_circuits(family, rotated, L, noise, p, share):
    """Large clusters, blossoms, pairs beyond the first lists, and observables that are no coboundary."""
    compiled, dem = compare_decoder(family, rotated, L, 2, noise, p)
    detections = np.asarray(dem.sample(1000, seed=L)[0], dtype=np.uint8)
    weights = assert_exact(compiled, detections)
    assert (weights >= 0).mean() > share
    assert set(weights[weights < 0]) <= {AMBIGUOUS}
    assert compiled.decode_shots(detections).tobytes() == per_shot(compiled).decode_shots(detections).tobytes()


def test_a_long_chain_has_more_events_than_presolve_takes():
    """A chain of 20,000 nodes with some 2,000 events a shot, matched by hand from the left."""
    nodes = 20_000
    u = np.concatenate([np.arange(nodes), [0]])
    v = np.concatenate([np.arange(1, nodes), [-1, -1]])
    weight = np.ones(nodes + 1)
    obs = np.zeros((nodes + 1, 1), dtype=np.int64)
    obs[-1] = 1
    compiled = decoder_of(nodes, u, v, weight, obs)
    faults = (np.random.default_rng(1).random((20, nodes + 1)) < 0.05).astype(np.int64)
    faults[:, -1] = 0
    fired = faults[:, :nodes].copy()
    fired[:, 1:] ^= faults[:, :nodes - 1]
    weights = assert_exact(compiled, fired.astype(np.uint8))
    assert np.array_equal(weights, 4 * faults.sum(axis=1))      # the faults are the lighter correction
    assert (fired.sum(axis=1) > 1500).all()


def test_sparse_too_many_events_still_packs_the_last_byte():
    nodes = 8195
    u = np.arange(nodes)
    decoder = decoder_of(nodes, u, np.full_like(u, -1), np.ones(nodes), np.ones((nodes, 1), np.int64))
    solved, _, _ = solve(decoder, np.ones((1, nodes), dtype=np.uint8))
    assert not solved[0]


def test_threads_share_one_set_of_tables():
    compiled, dem = compare_decoder("surface", True, 9, 2, "dep", 0.012)
    detections = np.asarray(dem.sample(2000, seed=3)[0], dtype=np.uint8)
    expected = per_shot(compiled).decode_shots(detections)
    compiled.decode_shots(detections[:10])
    assert compiled._near is not None
    results = [None] * 4

    def run(t):
        results[t] = compiled.decode_shots(detections)

    threads = [threading.Thread(target=run, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r is not None and r.tobytes() == expected.tobytes() for r in results)


def test_it_refuses_arrays_that_do_not_fit():
    compiled, _ = compare_decoder("surface", True, 3, 2, "dep", 0.01)
    compiled._build_lift()
    made = _decoders._masks_and_tables(compiled)
    near, keep = _decoders._match_tables(compiled, made[1]), made[4]
    width = keep.shape[0]
    good = [np.zeros((4, width), np.uint64), keep, np.zeros((4, 1), np.uint64), np.zeros((4, 1), np.int64),
            np.zeros(4, np.int64), np.zeros(0, np.int64)]
    match = _decoders._native_match()
    assert match(near, *good) == 0
    for at, bad in [(0, np.zeros((4, width - 1), np.uint64)), (1, keep[:-1]), (1, keep | np.uint64(2)),
                    (2, np.zeros((3, 1), np.uint64)), (3, np.zeros((3, 1), np.int64)),
                    (3, np.zeros((4, 65), np.int64)), (4, np.zeros(3, np.int64)), (5, np.zeros(3, np.int64))]:
        with pytest.raises(ValueError):
            match(near, *[bad if i == at else a for i, a in enumerate(good)])


def test_sparse_solver_checks_offsets_events_and_buffers():
    decoder, _ = compare_decoder("surface", True, 3, 2, "dep", 0.01)
    near = _decoders._match_tables(decoder, _decoders._masks_and_tables(decoder)[1])
    solve_sparse = _decoders._sdim_native().decode_match_sparse
    packed = np.empty((2, (decoder._num_nodes + 7) // 8), dtype=np.uint8)
    out = np.empty((2, 1), dtype=np.int64)
    rest = np.empty(2, dtype=np.int64)
    args = [np.array([0, 2, 2], np.int64), np.array([0, 1], np.int64), packed, out, rest]
    solve_sparse(near, *args)
    for i, bad in [(0, [0, 3, 2]), (0, [0, -1, 2]), (0, [0, 2]), (0, [0, 0, 1]),
                   (1, [-1, 2]), (1, [2, 2]), (1, [1, decoder._num_nodes]),
                   (2, packed[:1]), (3, np.empty((2, 65), np.int64)), (4, rest[:1])]:
        with pytest.raises(ValueError):
            solve_sparse(near, *args[:i], np.asarray(bad, dtype=args[i].dtype), *args[i + 1:])


def test_zero_weights_give_no_tables():
    """An edge of weight 0 could close a cycle that costs nothing; the solver then takes no shot."""
    u, v = np.array([0, 1, 1]), np.array([1, -1, 2])
    compiled = decoder_of(3, u, v, np.array([1.0, 2.0, 3.0]), np.zeros((3, 1), np.int64))
    compiled._build_lift()
    found = _decoders._masks_and_tables(compiled)[1]
    assert _decoders._match_tables(compiled, found) is not None
    compiled.edge_weight = np.array([1.0, 0.0, 3.0])
    assert _decoders._match_tables(compiled, found) is None


@pytest.mark.parametrize("cycle", [False, True])
def test_multiple_active_lists_grow(cycle):
    """Several distant events exhaust their near lists in the same matching search."""
    nodes = 1025
    u = np.r_[np.arange(nodes), 0].astype(np.int64)
    v = np.r_[np.arange(1, nodes), -1, -1].astype(np.int64)
    weight = np.ones(nodes + 1, dtype=np.float64)
    obs = np.zeros((nodes + 1, 2), dtype=np.int64)
    obs[::5, 0] = 1
    if cycle:
        # A chord with a different label also exercises the separate mask lists.
        u = np.append(u, 0)
        v = np.append(v, 2)
        weight = np.append(weight, 300.)
        obs = np.vstack((obs, [0, 1]))
    compiled = decoder_of(nodes, u, v, weight, obs)
    fired = np.zeros((8, nodes), dtype=np.uint8)
    for k in range(len(fired)):
        fired[k, np.array([110, 215, 420, 525, 750, 855]) + k] = 1
    weights = assert_exact(compiled, fired)
    if not cycle:
        assert (weights >= 0).all()
    np.testing.assert_array_equal(compiled.decode_shots(fired), per_shot(compiled).decode_shots(fired))


def test_declared_window_projection_bounds():
    compiled = decoder_of(3, np.arange(3, dtype=np.int64), -np.ones(3, dtype=np.int64),
                          np.ones(3), np.eye(3, dtype=np.int64))
    assert compiled._certifies() and compiled._near is not None
    run = _decoders._sdim_native()._decode_match_windows
    rows = np.array([[0, 0, 1]], dtype=np.uint8)
    first = np.zeros((1, 1), dtype=np.uint8)

    def fallback(packed):
        raise AssertionError("the unique boundary correction must be certified")

    # The third bit is a declared correction only in the first call.
    np.testing.assert_array_equal(run(compiled._near, rows, 0, 1, 1, first, 2, fallback), rows)
    with pytest.raises(ValueError, match="projection"):
        run(compiled._near, rows, 0, 1, 1, first, 1, fallback)


def test_short_window_paths_outside_an_unrelated_cycle():
    """A short cycle off the fired path must not force a round trip for a unique result."""
    nodes = 16
    edges = [(i, -1, 4, 0) for i in range(nodes)]
    edges += [(0, 15, 2, 1), (1, 2, 1, 0), (2, 3, 1, 0), (1, 3, 1, 1)]
    u, v, weight, obs = np.asarray(edges, dtype=np.int64).T.copy()
    compiled = decoder_of(nodes, u, v, weight.astype(np.float64), obs[:, None])
    assert compiled._certifies() and compiled._near is not None
    run = _decoders._sdim_native()._decode_match_windows
    rows = np.zeros((8192, nodes), dtype=np.uint8)
    rows[:, [0, 15]] = 1

    def fallback(packed):
        raise AssertionError("the only optimal path carries observable 0")

    actual = run(compiled._near, rows, 0, 8, 1, np.empty((len(rows), 0), dtype=np.uint8), 1, fallback)
    np.testing.assert_array_equal(actual, np.ones((len(rows), 1), dtype=np.uint8))


@pytest.mark.parametrize("nodes,step", [(16, 8), (24, 16), (64, 24), (72, 8), (72, 24), (72, 64)])
def test_short_window_projection_matches_every_step(nodes, step):
    """Check sparse, dense and tied rows, including the low bit of the last input byte."""
    rng = np.random.default_rng(1749 + step + nodes)
    shots, windows, nc = 8192, 8, 8
    u = np.concatenate([np.arange(nodes), np.arange(nodes - 1), np.arange(nodes - 8)])
    v = np.concatenate([-np.ones(nodes, dtype=np.int64), np.arange(1, nodes), np.arange(8, nodes)])
    obs = rng.integers(0, 2, size=(len(u), 16), dtype=np.int64)
    w = rng.integers(1, 4, size=len(u)).astype(np.float64)
    compiled = decoder_of(nodes, u.astype(np.int64), v.astype(np.int64), w, obs)
    assert compiled._certifies() and compiled._near is not None
    run = _decoders._sdim_native()._decode_match_windows
    rows = np.zeros((shots, 3 + nodes + (windows - 1) * step), dtype=np.uint8)
    for part, rate in zip(np.split(rows, 4), (0.0, 0.04, 0.19, 0.70)):
        part[:] = rng.random(part.shape) < rate
    rows[0, 3 + nodes - 1] = 1
    rows[1, [3, 3 + nodes - 1]] = 1
    rows |= 254
    rows.flags.writeable = False
    first = rng.integers(0, 2, size=(shots, nc), dtype=np.uint8)
    first[:2] = 0
    first.flags.writeable = False
    expected = np.zeros((shots, 16), dtype=np.uint8)
    expected[:, 8:] = first

    def fallback(packed):
        return np.ascontiguousarray(compiled._predict_packed(packed), dtype=np.uint8)

    for i in range(windows):
        start = 3 + i * step
        block = rows[:, start:start + nodes] & 1
        block[:, :nc] ^= expected[:, 8:]
        answer = compiled._matching.decode_batch(block)[:, :16]
        expected[:, :8] ^= answer[:, :8]
        expected[:, 8:] = answer[:, 8:]
        actual = run(compiled._near, rows, 3, step, i + 1, first, 8, fallback)
        np.testing.assert_array_equal(actual, expected)


def _window_tie_decoder(columns=2):
    """Two equal paths from 0 to 15 have different projections.

    All other sites outside the diamond have independent boundary edges.
    Site 7 carries the additional columns and can force WindowPairs.make
    to decline an otherwise eligible table.
    """
    nodes = 16
    u = np.array([*range(nodes), 0, 2, 0, 3], dtype=np.int64)
    v = np.array([-1] * nodes + [2, 15, 3, 15], dtype=np.int64)
    weight = np.array([4.0] * nodes + [1.0] * 4)
    obs = np.zeros((len(u), columns), dtype=np.int64)
    obs[0, 0] = 1
    obs[1, :2] = 1
    obs[7, 2:] = 1
    obs[8, 0] = 1
    obs[14, 1] = 1
    obs[16, :2] = 1
    compiled = decoder_of(nodes, u, v, weight, obs)
    assert compiled._certifies() and compiled._near is not None
    return compiled


@pytest.mark.parametrize("reject", [False, True], ids=["built", "rejected"])
def test_window_concurrent_first_use_and_dispatch_threshold(reject):
    """Concurrent calls share the graph and have independent lookup scratch."""
    from concurrent.futures import ThreadPoolExecutor

    compiled = _window_tie_decoder(17 if reject else 2)
    near = compiled._near
    run = _decoders._sdim_native()._decode_match_windows
    gate = threading.Barrier(2)

    def check(side, shots, synchronize):
        rows = np.full((shots, 16), 254, dtype=np.uint8)
        first = np.zeros((shots, 1), dtype=np.uint8)
        expected = np.zeros((shots, 2), dtype=np.uint8)

        # Duplicate genuine ties expose the general matcher's pending cache.
        rows[:2, [0, 15]] = 255
        expected[:2] = 1

        # Seven events exercise the suffix lookup with different keys and
        # projections in the two calls. Site 7 always stays silent.
        rows[2:66, 4] = 255
        rows[2:66, 8 + side:14 + side] = 255
        expected[2:66, side] = 1
        rows.flags.writeable = False
        first.flags.writeable = False
        calls = []

        def fallback(packed):
            assert packed.dtype == np.uint8
            assert packed.flags.c_contiguous
            calls.append(packed.copy())
            # Select the optimal path through site 2.
            return np.ones((len(packed), 2), dtype=np.uint8)

        if synchronize:
            gate.wait(timeout=30)
        actual = run(near, rows, 0, 8, 1, first, 1, fallback)
        np.testing.assert_array_equal(actual, expected)
        assert len(calls) == 1
        pending = 2 if shots == 8192 and not reject else 1
        np.testing.assert_array_equal(calls[0], np.tile(np.array([[1, 128]], np.uint8), (pending, 1)))

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(check, side, 8192, True) for side in range(2)]
        for future in futures:
            future.result()

    # A previously initialized table must still obey the dispatch threshold.
    check(0, 8191, False)
    check(1, 8192, False)


@pytest.mark.parametrize("shots", [2, 4096], ids=["general", "small"])
@pytest.mark.parametrize("bad_shape", [None, (1, 2), (2, 1)], ids=["valid", "rows", "columns"])
def test_window_final_ties_and_fallback_shape(shots, bad_shape):
    """The last fallback receives corrected rows and completes both suspended shots."""
    compiled = _window_tie_decoder()
    run = _decoders._sdim_native()._decode_match_windows
    offset = 3
    rows = np.full((shots, offset + 24), 254, dtype=np.uint8)
    first = np.zeros((shots, 1), dtype=np.uint8)

    # Incoming carry cancels site 0. Site 1 contributes both logical and
    # crossing bits, making site 0 fire in the second window.
    first[[0, -1], 0] = 1
    rows[[0, -1], offset:offset + 2] = 255
    rows[[0, -1], -1] = 255
    rows[-1, -8] = 255
    rows.flags.writeable = False
    first.flags.writeable = False
    calls = []

    def fallback(packed):
        assert packed.dtype == np.uint8
        assert packed.flags.c_contiguous
        np.testing.assert_array_equal(packed, np.array([[1, 128], [1, 129]], np.uint8))
        calls.append(len(packed))
        if bad_shape is not None:
            return np.zeros(bad_shape, dtype=np.uint8)
        # Both corrections use the path through site 2. The second row
        # also includes the independent logical contribution of site 8.
        return np.array([[1, 1], [0, 1]], dtype=np.uint8)

    args = (compiled._near, rows, offset, 8, 2, first, 1, fallback)
    if bad_shape is not None:
        with pytest.raises(ValueError, match="invalid fallback result"):
            run(*args)
    else:
        actual = run(*args)
        expected = np.zeros((shots, 2), dtype=np.uint8)
        expected[0] = [0, 1]
        expected[-1] = [1, 1]
        np.testing.assert_array_equal(actual, expected)
    assert calls == [2]


@pytest.mark.parametrize("no", [63, 64], ids=["top-bit-carry", "all-logical"])
def test_window_full_projection_word(no):
    """Bit 63 survives native prediction, carry extraction and fallback packing."""
    compiled = _window_tie_decoder(64)
    run = _decoders._sdim_native()._decode_match_windows
    rows = np.zeros((4, 32), dtype=np.uint8)
    first = np.zeros((4, 64 - no), dtype=np.uint8)
    rows[0, 7] = 1
    rows[1, 16 + 7] = 1
    rows[2, [16, 16 + 7, 31]] = 1
    if no == 63:
        first[3, 0] = 1
    calls = []

    def fallback(packed):
        assert packed.dtype == np.uint8
        assert packed.flags.c_contiguous
        np.testing.assert_array_equal(packed, np.array([[129, 128]], np.uint8))
        calls.append(len(packed))
        # Site 7 contributes bits 2 through 63. The path through site 2
        # contributes bits 0 and 1.
        return np.ones((1, 64), dtype=np.uint8)

    actual = run(compiled._near, rows, 0, 16, 2, first, no, fallback)
    expected = np.zeros((4, 64), dtype=np.uint8)
    expected[0, 2:no] = 1
    expected[1, 2:] = 1
    expected[2] = 1
    if no == 63:
        # The first window's high bit fires site 0 in the following window.
        expected[0, 0] = 1
        expected[3, 0] = 1
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, expected)
    assert calls == [1]


def test_unreachable_prices_at_the_event_limit():
    """One event in each of 8,192 closed pairs leaves every event without a partner."""
    n = 2 * 8192
    u = np.arange(0, n, 2, dtype=np.int64)
    decoder = decoder_of(n, u, u + 1, np.ones(len(u)), np.zeros((len(u), 1), np.int64))
    fired = np.zeros((3, n), np.uint8)
    fired[0, u] = 1
    fired[1, :6] = 1
    fired[2, :8192] = 1
    solved, out, weights = solve(decoder, fired)
    assert not solved[0]
    assert weights[0] == -1  # no partner at any finite price
    # Refusal leaves the next shot independent. The event limit itself is inclusive.
    assert solved[1:].all()
    np.testing.assert_array_equal(out[1:], 0)
    price = _decoders.integer_weights(np.ones(len(u)))[0][0]
    np.testing.assert_array_equal(weights[1:], [6 * price, 8192 * price])
