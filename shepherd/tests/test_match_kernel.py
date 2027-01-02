"""
`sdim._native.decode_match`, the exact matching solver of the "pymatching" decoder at q = 2.

It may predict a shot only when every correction of minimum weight, in PyMatching's integer
weights, moves the same observables, and must leave every other shot, packed, to PyMatching. The
oracles are a sum over all corrections on small graphs, and PyMatching's own matchings, their
weights included, on larger graphs and on circuits.
"""

from __future__ import annotations

import copy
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


@pytest.mark.parametrize("nodes, answered", ((8195, True), ((1 << 20) + 3, False)))
def test_sparse_too_many_events_still_packs_the_last_byte(nodes, answered):
    u = np.arange(nodes)
    decoder = decoder_of(nodes, u, np.full_like(u, -1), np.ones(nodes), np.ones((nodes, 1), np.int64))
    solved, predictions, _ = solve(decoder, np.ones((1, nodes), dtype=np.uint8))
    assert solved[0] == answered
    assert not answered or predictions[0, 0] == nodes % 2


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
    # The running decoder has already read the positive edges. A new
    # decoder gets the zero and cannot build usable tables from them.
    assert _decoders._match_tables(compiled, found) is not None
    for fresh in (copy.copy(compiled), decoder_of(3, u, v, compiled.edge_weight, compiled.edge_obs)):
        fresh._build_lift()
        assert _decoders._match_tables(fresh, found) is None
        assert fresh._local_tables() is None


@pytest.mark.parametrize("n, no", [(65535, 32), (65535, 33), (65536, 32), (65536, 64)])
@pytest.mark.parametrize("uniform", [False, True])
def test_local_labels_survive_recovery(n, no, uniform, monkeypatch):
    # Over 32 KiB of packed words. The arrays must own their storage
    # after the tables that made them are gone.
    m = 4101
    u = np.arange(m, dtype=np.int64)
    u[-1] = n - 1
    v = np.r_[u[1:], -1]
    w = np.full(m, 1.25) if uniform else np.linspace(1.25, 2.0, m)
    obs = np.random.default_rng(50).integers(-4, 4, size=(m, no))
    obs[-1, -1] = -1
    monkeypatch.setattr(_decoders, "_is_loaded", lambda: False)
    monkeypatch.setattr(_decoders, "_use_columns", lambda edges: False)
    d = decoder_of(n, u.copy(), v.copy(), w.copy(), obs.copy())
    assert d._local_tables() is not None
    d.edge_u.fill(0)
    d.edge_v.fill(-1)
    d.edge_weight.fill(0)
    d.edge_obs.fill(0)
    d._forget_graphs()
    a, b, weights, q = d._lift_graph()
    assert q == 2
    for actual, expected in ((a, u), (b, v), (weights, w), (d._observables(), obs & 1)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("m", [4096, 4097])
def test_masks_outlive_the_caller_and_cover_bit_63(m):
    native = _decoders._sdim_native()
    u, v = np.arange(m, dtype=np.int64), np.full(m, -1, dtype=np.int64)
    w = np.ones(m)
    v[0] = m - 1  # one interior edge, all the others to the boundary
    obs = np.random.default_rng(18).integers(-4, 4, size=(m, 64), dtype=np.int64)
    obs[[0, -1], -1] = -3
    expected = obs & 1
    masks = native._matching_masks(obs)
    obs.fill(0)
    np.testing.assert_array_equal(masks, expected.astype(np.uint64) @ (np.uint64(1) << np.arange(64, dtype=np.uint64)))
    src = np.zeros((2, (m + 7) // 8), dtype=np.uint64)
    src.view(np.uint8)[:, m - 1] = 1
    src.view(np.uint8)[1, 0] = 1
    keep = np.zeros(src.shape[1], dtype=np.uint64)
    keep.view(np.uint8)[:m] = 1
    packed = np.empty((2, (src.shape[1] + 7) // 8), np.uint64)
    tables = [native._match_tables_masks(m, u, v, w, masks, parts) for parts in (True, False)]
    masks.fill(0)
    del masks, u, v, w
    for t in tables:
        out = np.empty((2, 64), dtype=np.int64)
        rest, cost = np.empty(2, dtype=np.int64), np.empty(2, dtype=np.int64)
        assert native.decode_match(t, src, keep, packed, out, rest, cost) == 0
        np.testing.assert_array_equal(out, expected[[-1, 0]])


def test_local_tables_accept_unaligned_columns():
    native = _decoders._sdim_native()
    u, v, w = np.array([0]), np.array([-1]), np.ones(1)
    obs = np.ones((1, 1), np.int64)
    masks = native._matching_masks(obs)

    def unaligned(a):
        other = np.ndarray(a.shape, a.dtype, bytearray(a.nbytes + 1), offset=1)
        other[...] = a
        assert not other.flags.aligned
        return other

    # array_args.hpp makes an aligned copy before the function reads it.
    np.testing.assert_array_equal(native._matching_masks(unaligned(obs)), masks)
    for make, labels in ((native._saved_match_tables, obs), (native._match_tables_masks, masks)):
        for i in range(4):
            args = [u, v, w, labels]
            args[i] = unaligned(args[i])
            made = make(1, *args, True)
            t = made[0] if isinstance(made, tuple) else made
            assert t.usable
            src = np.ones((1, 1), np.uint64)
            out = np.zeros((1, 1), np.int64)
            rest, cost = np.empty(1, np.int64), np.empty(1, np.int64)
            assert native.decode_match(t, src, src[0], np.empty_like(src), out, rest, cost) == 0
            assert out[0, 0] == 1 and cost[0] == 2 * _decoders.integer_weights(w)[0][0]


def test_loaded_graph_retries_without_the_native_solver(monkeypatch):
    obs = np.zeros((2, 64), np.int64)
    obs[0, -1] = 1
    expected = obs.copy()
    d = decoder_of(2, np.arange(2), np.array([-1, -1]), np.ones(2), obs)
    assert "_matching" in vars(d)
    obs.fill(0)
    monkeypatch.setattr(_decoders, "_sdim_native", lambda: None)
    d._forget_graphs()
    rows = np.eye(2, dtype=np.uint8)
    np.testing.assert_array_equal(d.decode_shots(rows), expected)
    np.testing.assert_array_equal(d.decode_shots_sparse(np.arange(3), np.arange(2), np.ones(2, np.int64)), expected)
    assert not copy.copy(d).decode_shots(rows).any()


@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_local_rounding_across_a_bucket_boundary(direction):
    # At half the largest weight the shorter route changes sides.
    # Its rounded length also changes the queue from four buckets to three.
    hi = 2**24 - 1
    x = np.nextafter(hi / 2, hi / 2 + direction)
    u = np.array([0, 0, 1, 2, 3])
    v = np.array([-1, 1, 2, 3, -1])
    w = np.array([hi, x, x, x, x])
    obs = np.eye(5, 1, dtype=np.int64)
    native = _decoders._sdim_native()
    src = np.eye(1, 8, 1, dtype=np.uint8).view(np.uint64)
    keep = (np.arange(8) < 4).astype(np.uint8).view(np.uint64)
    for tables in (native._match_tables_first(4, u, v, w, obs),
                   native._saved_match_tables(4, u, v, w, obs, True)[0]):
        out = np.empty((1, 1), dtype=np.int64)
        rest, cost = np.empty(1, dtype=np.int64), np.empty(1, dtype=np.int64)
        assert native.decode_match(tables, src, keep, np.empty_like(src), out, rest, cost) == 0
        assert out[0, 0] == (direction >= 0)
        rounded = hi // 2 + int(direction >= 0)
        assert cost[0] == 4 * min(hi + rounded, 3 * rounded)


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


@pytest.mark.parametrize("tail", [1, 64])
@pytest.mark.parametrize("same", [True, False])
def test_pair_projection_beyond_the_shortest_cycle(tail, same):
    """Two shortest paths meet at 3. Their labels must agree even along a shared tail."""
    last = 3 + tail
    # A short cycle elsewhere has nonzero label. It cannot affect the fired pair.
    edges = [(0, 1, 1, 1), (0, 2, 1, int(same)), (1, 3, 1, 0), (2, 3, 1, 0),
             (0, -1, last, 0), (last, -1, last, 0),
             (last + 1, last + 2, 1, 1), (last + 2, last + 3, 1, 0), (last + 1, last + 3, 1, 0),
             (last + 1, -1, last, 0)]
    edges.extend((k, k + 1, 1, 0) for k in range(3, last))
    u, v, weight, obs = np.asarray(edges, dtype=np.int64).T.copy()
    compiled = decoder_of(last + 4, u, v, weight.astype(np.float64), obs[:, None])
    fired = np.zeros((1, last + 4), dtype=np.uint8)
    fired[0, [0, last]] = 1
    status = assert_exact(compiled, fired)[0]
    if same:
        assert status >= 0
    else:
        assert status == AMBIGUOUS
    np.testing.assert_array_equal(compiled.decode_shots(fired), per_shot(compiled).decode_shots(fired))


@pytest.mark.parametrize("bridge", [2, 3])
@pytest.mark.parametrize("common", [False, True])
def test_boundary_potentials_on_tight_components(bridge, common):
    """Independent boundary paths can be replaced by pairs at exactly twice their price."""
    n = 8
    potentials = np.array([2, 5, 7, 1, 0, 3, 3, 4])
    terms = np.full(n, 3)
    if not common:
        terms[3:] = 6
    u = np.concatenate((np.arange(n), np.arange(n - 1))).astype(np.int64)
    v = np.concatenate((np.full(n, -1), np.arange(1, n))).astype(np.int64)
    weight = np.array([1.] * n + [2, 2, bridge, 2, 2, 2, 2])
    labels = np.concatenate((potentials ^ terms, potentials[:-1] ^ potentials[1:]))
    bits = 1 << np.arange(3)
    obs = ((labels[:, None] & bits) != 0).astype(np.int64)
    compiled = decoder_of(n, u, v, weight, obs)
    fired = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    solved, outcomes, weights = solve(compiled, fired)

    # For every syndrome one optimum takes all boundary paths. Replacing
    # two paths by the bridge changes its projection exactly in these rows.
    ambiguous = (bridge == 2) & (terms[2] != terms[3]) & (fired[:, 2] & fired[:, 3]).astype(bool)
    np.testing.assert_array_equal(solved, ~ambiguous)
    assert (weights[ambiguous] == AMBIGUOUS).all()
    prices, _ = _decoders.integer_weights(weight)
    boundary = prices[:n]
    np.testing.assert_array_equal(weights[solved], 2 * (fired[solved] @ boundary))
    np.testing.assert_array_equal(outcomes[solved], (fired[solved] @ obs[:n]) & 1)


@pytest.mark.parametrize("nodes", [4, 64, 65])
@pytest.mark.parametrize("different", [False, True])
def test_tight_boundary_paths_through_two_interior_events(nodes, different):
    """The middle pair and both end boundaries cost as much as the two outer pairs."""
    edges = [(0, -1, 1, 1), (3, -1, 1, int(not different)),
             (0, 1, 3, 0), (1, 2, 4, 0), (2, 3, 3, 0)]
    edges.extend((i, -1, 1, 0) for i in range(4, nodes))
    u, v, weight, mask = np.asarray(edges, dtype=np.int64).T.copy()
    compiled = decoder_of(nodes, u, v, weight.astype(np.float64), mask[:, None])
    rows = np.zeros((16, nodes), dtype=np.uint8)
    rows[:, :4] = (np.arange(16)[:, None] >> np.arange(4)) & 1
    status = assert_exact(compiled, rows)
    prices = _decoders.integer_weights(weight)[0]
    assert status[-1] == (AMBIGUOUS if different else 2 * (prices[2] + prices[4]))
    np.testing.assert_array_equal(compiled.decode_shots(rows), per_shot(compiled).decode_shots(rows))


@pytest.mark.parametrize("field, value", [(3, -1), (8, -1), (3, -(1 << 62)), (3, (1 << 63) - 1)])
def test_invalid_matching_distances_refuse_the_table(field, value):
    compiled, _ = compare_decoder("surface", True, 3, 2, "dep", 0.01)
    compiled._build_lift()
    found = list(_decoders._masks_and_tables(compiled)[1])
    found[field] = found[field].copy()
    found[field].flat[0] = value
    assert _decoders._match_tables(compiled, tuple(found)) is None


@pytest.mark.parametrize("last", [4, 6])
def test_four_events_reconsider_the_first_tie(last):
    """The last pairing either wins outright or ties two different projections."""
    edges = [(0, 1, 6), (0, 2, 6), (0, 3, last), (1, 2, last), (1, 3, 6), (2, 3, 6)]
    edges.extend((i, -1, 20) for i in range(4))
    u, v, w = np.array(edges, dtype=np.int64).T.copy()
    obs = np.zeros((len(w), 64), dtype=np.int64)
    obs[1:3, 63] = 1
    compiled = decoder_of(4, u, v, w.astype(np.float64), obs)
    fired = np.ones((1, 4), dtype=np.uint8)
    solved, out, weight = solve(compiled, fired)
    if last == 6:
        assert not solved[0] and weight[0] == AMBIGUOUS
    else:
        assert solved[0] and weight[0] == 4 * _decoders.integer_weights(w)[0][2]
        np.testing.assert_array_equal(out[0], obs[2])


@pytest.mark.parametrize("single", [0, 1, 2])
def test_three_events_choose_each_singleton(single):
    u = np.array([0, 0, 1, 0, 1, 2], dtype=np.int64)
    v = np.array([1, 2, 2, -1, -1, -1], dtype=np.int64)
    weight = np.array([2., 2., 2., 4., 4., 4.])
    weight[3 + single] = 3.
    obs = np.eye(6, dtype=np.int64)
    compiled = decoder_of(3, u, v, weight, obs)
    solved, out, cost = solve(compiled, np.ones((1, 3), dtype=np.uint8))
    prices = _decoders.integer_weights(weight)[0]
    assert solved[0] and cost[0] == 2 * (prices[2 - single] + prices[3 + single])
    np.testing.assert_array_equal(out[0], obs[2 - single] ^ obs[3 + single])


def test_unique_pair_beats_tied_singleton():
    u = np.array([0, 0, 1], dtype=np.int64)
    v = np.array([1, -1, -1], dtype=np.int64)
    weight = np.array([1., 2., 1.])
    obs = np.eye(3, dtype=np.int64)
    compiled = decoder_of(2, u, v, weight, obs)
    fired = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    solved, out, cost = solve(compiled, fired)
    np.testing.assert_array_equal(solved, [False, True])
    np.testing.assert_array_equal(cost, [AMBIGUOUS, 2 * _decoders.integer_weights(weight)[0][0]])
    np.testing.assert_array_equal(out[1], obs[0])


def test_pair_at_excluded_radius_can_tie_boundaries(monkeypatch):
    """The pair is absent from both initial lists. It ties the two singletons."""
    u = np.array([0, 0, 1], dtype=np.int64)
    v = np.array([1, -1, -1], dtype=np.int64)
    weight = np.array([2., 1., 1.])
    obs = np.array([[1], [0], [0]], dtype=np.int64)
    compiled = decoder_of(2, u, v, weight, obs)
    make = _decoders._match_tables
    radius = _decoders.integer_weights(weight)[0][0]

    def clipped(decoder, found):
        limited = list(found)
        limited[8] = np.full_like(found[8], radius)
        return make(decoder, tuple(limited))

    monkeypatch.setattr(_decoders, "_match_tables", clipped)
    solved, _, cost = solve(compiled, np.ones((1, 2), dtype=np.uint8))
    assert not solved[0] and cost[0] == AMBIGUOUS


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
