"""Sparse thresholds when an internal edge fills after a component wakes again."""
import numpy as np
import pytest
from shepherd.decoders._jit import sdim_native
from shepherd.decoders.union_find import CompiledUnionFind

pytestmark = pytest.mark.skipif(not hasattr(sdim_native(), "decode_growth"), reason="native growth required")


@pytest.mark.parametrize("q", [2, 3, 4, 5, 6, 9])
@pytest.mark.parametrize("reverse", [False, True])
def test_pending_internal_edge(q, reverse):
    # After two rounds 1 and 4 belong to the same root as 0. Their first
    # advances therefore move edge (1,4) by only a half. In round three
    # (1,2) fills and cancels the charges of 0 and 3. Thus the component
    # has 5 vertices and 4 full edges, a matrix of exactly 25 cells.
    #
    # When 6 also fires, (8,4) eventually wakes the hidden component. Only
    # on its next active round do (1,4) and the terminal at 4 fill. There
    # are now 8 vertices and 9 filled edges, exactly 80 cells.
    edges = [(0, 1), (0, 4), (2, 3), (1, 2), (1, 4), (4,), (5,),
             (6, 7), (7, 8), (8, 4)]
    if reverse:
        edges = [e[::-1] for e in reversed(edges)]
    factors = [1, q-1, q-1, 1, q-1, 1, 1, q-1, 1]
    coef = [tuple((factors[t] if j == 0 else -factors[t]) % q
                  for j, t in enumerate(edge)) for edge in edges]
    labels = np.array([[int(e == (5,))] for e in edges], np.int64)
    decoder = CompiledUnionFind(
        dimension=q, num_detectors=9, num_observables=1,
        edge_dets=edges, edge_coefs=coef, edge_obs=labels,
        edge_prob=np.full(len(edges), .02))
    tables = decoder._native_growth()
    native = sdim_native()
    assert tables is not None and native is not None
    few = native.GrowthRows(tables)
    x = np.zeros((4, 9), np.int64)
    x[1:, 5] = 1
    x[2:, 0] = 1
    x[2:, 3] = q-1
    x[3, 6] = 1
    which = np.array([3, 1, 2, 0, 2, 3, 0, 1]*4)
    csr = decoder._fired(x[which])
    costs = np.array([0, 2, 25, 80])[which]
    for budget in (80, 1, 2, 24, 25, 26, 29, 30, 71, 72, 79, 80, 81, 8192):
        out = np.zeros((len(which), 1), np.int64)
        flags = np.ones(len(which), bool)
        rest = np.full(len(which), -7, np.int64)
        left = native.decode_growth(tables, *csr, budget, 1 << 28, 4096, out, rest, flags)
        assert left == 0 and (rest == -7).all()
        np.testing.assert_array_equal(out[:, 0], x[which, 5])
        np.testing.assert_array_equal(flags, costs > budget)
        for k in (4, 2, 3, 1):
            result = few(x[:k], budget, 1 << 28, 4096)
            assert (result is None) == (budget < (0, 2, 25, 80)[k-1])
            if result is not None:
                np.testing.assert_array_equal(result[0][:, 0], x[:k, 5])
                assert not result[1].any()
