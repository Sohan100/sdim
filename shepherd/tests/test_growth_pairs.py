"""A first round of independent pairs and a round where only the first pair fits."""

import numpy as np
import pytest
from shepherd.decoders import union_find as uf
from shepherd.decoders._jit import sdim_native

native = sdim_native()
pytestmark = pytest.mark.skipif(not hasattr(native, "decode_growth"), reason="native growth required")


@pytest.mark.parametrize("q", [2, 3, 4, 5, 65537, 2147483629])
@pytest.mark.parametrize("budget", [3, 4])
def test_disjoint_pairs_and_partial_fallback(q, budget):
    c = 2 if q > 4 else 1
    graph = uf.CompiledUnionFind(
        dimension=q, num_detectors=8, num_observables=2, max_cluster_cells=budget,
        edge_dets=[(1, 0), (2, 3), (3, 4), (6,), (5, 7), (5,)],
        edge_coefs=[(c, q-1), (1, q-1), (1, q-1), (1,), (1, q-1), (1,)],
        edge_obs=np.array([[1, 0], [0, 1], [1, 0], [1, 1], [0, 0], [0, 0]], dtype=np.int64),
        edge_prob=np.full(6, 0.02))
    graph.edge_line = np.arange(6, dtype=np.int64)
    graph.edge_line_scale = np.ones(6, dtype=np.int64)

    pair = [1, q-c, 1, q-1, 0, 0, 0, 0]
    # Three full edges for six defects, but the second and third share an endpoint.
    overlap = [1, q-c, 1, q-1, 1, 0, 1, 0]
    mismatch = [1, q-c, 1, 1, 0, 0, 0, 0]
    hidden = [1, q-c, 0, 0, 0, 1, 0, q-1]
    rows = np.array([pair, overlap, pair, mismatch, pair, hidden, [0]*8], dtype=np.int64)
    reference = graph.decode_shots_with_lines(rows)[0]
    flags = graph.last_sparse_rows.copy()
    counts = graph.last_sparse_fill, graph.last_dense_fallbacks
    np.testing.assert_array_equal(reference[[0, 5]], [[q-1, 1], [q-1, 0]])
    assert flags[1] and flags[0] == flags[5] == (budget < 4)
    csr = graph._fired(rows)
    for call, args in ((graph.decode_shots, (rows,)), (graph.decode_shots_sparse, csr)):
        np.testing.assert_array_equal(call(*args), reference)
        np.testing.assert_array_equal(graph.last_sparse_rows, flags)
        assert (graph.last_sparse_fill, graph.last_dense_fallbacks) == counts

    out = np.full_like(reference, -7)
    rest = np.empty(len(rows), dtype=np.int64)
    left = native.decode_growth(graph._native_growth(), *csr, budget, budget, uf.ENUM_CAP,
                                out, rest, np.zeros(len(rows), dtype=np.bool_))
    assert 1 in rest[:left] and (0 in rest[:left]) == (budget < 4)
    assert np.all(out[rest[:left]] == -7)


@pytest.mark.parametrize("q", [2, 3, 4, 5, 6, 65537, 2147483646, 2147483647])
def test_one_edge_in_either_orientation(q):
    # A nontrivial unit when available, including at large even q.
    a = 5 if q > 6 else q - 1
    for b in (a, q - a, 1):
        graph = uf.CompiledUnionFind(
            dimension=q, num_detectors=2, num_observables=2, max_cluster_cells=4,
            edge_dets=[(1, 0), (0,), (1,)], edge_coefs=[(a, b), (1,), (q - 1,)],
            edge_obs=np.array([[1, q - 1], [1, 1], [0, 0]], dtype=np.int64), edge_prob=np.full(3, 0.01))
        shifts = [q - 1, 0, 1, q // 2, q - 1]
        rows = np.array([[(b * v) % q, (a * v) % q] for v in shifts], dtype=np.int64)
        expected = np.array([[v, (-v) % q] for v in shifts], dtype=np.int64)
        np.testing.assert_array_equal(graph.decode_shots(rows), expected)
        assert not graph.last_sparse_rows.any()
        np.testing.assert_array_equal(graph.decode_shots_sparse(*graph._fired(rows)), expected)
        assert not graph.last_sparse_rows.any()


def test_parallel_edges_need_the_full_first_round():
    # Two parallel edges make a 2-by-3 matrix even though the first edge fits the syndrome.
    graph = uf.CompiledUnionFind(
        dimension=3, num_detectors=2, num_observables=1, max_cluster_cells=4,
        edge_dets=[(0, 1), (1, 0)], edge_coefs=[(1, 2), (2, 1)],
        edge_obs=np.array([[1], [0]], dtype=np.int64), edge_prob=np.array([0.02, 0.01]))
    graph.edge_line = np.arange(2, dtype=np.int64)
    graph.edge_line_scale = np.ones(2, dtype=np.int64)
    rows = np.array([[1, 2], [0, 0], [2, 1]], dtype=np.int64)
    expected = graph.decode_shots_with_lines(rows)[0]
    np.testing.assert_array_equal(graph.decode_shots(rows), expected)
    np.testing.assert_array_equal(graph.last_sparse_rows, [True, False, True])
