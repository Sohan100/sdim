"""Observable shifts fixed by the cluster charge and shifts that need the ordered solve."""

import numpy as np
import pytest

from shepherd.decoders import union_find as uf
from shepherd.decoders._jit import sdim_native

native = sdim_native()
pytestmark = pytest.mark.skipif(not hasattr(native, "decode_growth"), reason="native growth required")


def _decoder(q, n, edges, coefs, shifts):
    return uf.CompiledUnionFind(
        dimension=q, num_detectors=n, num_observables=1, max_cluster_cells=15,
        edge_dets=edges, edge_coefs=coefs, edge_obs=np.array(shifts, np.int64)[:, None],
        edge_prob=np.full(len(edges), .02))


@pytest.mark.parametrize("star,shifts,want", [
    (True, [0, 0, 1, 1], 1),   # Both boundaries give parity.
    (True, [0, 0, 1, 0], 0),   # Only the second boundary gives minimum weight.
    (True, [0, 1, 0, 0], 1),   # Detector 2 forces the labelled internal edge.
    (False, [0, 0, 1, 0], 1),  # A tie keeps the first boundary.
])
def test_binary_charge(star, shifts, want):
    edges = [(0, 1), (0, 2), (0,), (1,)] if star else [(0, 1), (1, 2), (0,), (2,)]
    dec = _decoder(2, 3, edges, [(1, 1), (1, 1), (1,), (1,)], shifts)
    rows = np.array([[1, 1, 1], [1, 1, 0], [1, 1, 1]], np.uint8)
    np.testing.assert_array_equal(dec.decode_shots(rows)[:, 0], [want, 0, want])


@pytest.mark.parametrize("q", [2, 5])
def test_closed_cycle_with_half_grown_boundary(q):
    # The four cycle edges close in round one. The boundary stays half-grown.
    # The two powers incident to detector 1 sum to one in every solution.
    for shift in (0, 1):
        dec = _decoder(q, 4, [(0, 1), (1, 2), (2, 3), (3, 0), (0,)],
                       [(1, 1)] * 4 + [(1,)], [shift, shift, 0, 0, 1])
        assert dec.decode_shots(np.ones((1, 4), np.uint8))[0, 0] == shift
        assert dec.last_sparse_rows.tolist() == [True]  # 4 * (4 + 1) > 15


@pytest.mark.parametrize("q,r", [(3, 1), (4, 3), (5, 2), (2147483647, 2147483644)])
@pytest.mark.parametrize("walls", ["right", "equal", "different"])
def test_normalized_boundary_shifts(q, r, walls):
    # The detector factors are 1, -1, 1/r. The right boundary coefficient
    # times its factor is -1, so equal raw shifts would disagree.
    edges, coefs, shifts = [(0, 1), (1, 2)], [(1, 1), (1, r)], [0, 0]
    if walls != "right":
        edges.append((0,))
        coefs.append((1,))
        shifts.append(1)
    right = 1 if walls == "different" else q - 1
    dec = _decoder(q, 3, edges + [(2,)], coefs + [(q - r,)], shifts + [right])
    # Tail -r forces the right boundary in the lightest solution. Tail r
    # has a tie when both boundaries are present, won by the left one.
    rows = np.array([[1, 1, q - r], [1, 1, r]], np.int64)
    np.testing.assert_array_equal(dec.decode_shots(rows)[:, 0], [right, 1])
    np.testing.assert_array_equal(dec.decode_shots_sparse(*dec._fired(rows))[:, 0], [right, 1])


@pytest.mark.parametrize("q,unit", [(2, 1), (5, 4), (5, 2)])
def test_late_boundary_merge(q, unit):
    # A central active root reaches one or both stopped ends. The wall
    # at 7 keeps the graph visible but never grows. Scale whole detector
    # equations by units so the correction and sparse counts must agree.
    rows = np.zeros((3, 8), np.int64)
    rows[:, [0, 6]] = 1
    rows[np.arange(3), [2, 3, 4]] = q - 1
    edges = [(t, t + 1) for t in range(7)] + [(0,), (6,), (7,)]
    for left, right in ((0, 0), (1, 1), (0, 1)):
        shifts = [0] * 7 + [left, right, 1]
        base = _decoder(q, 8, edges, [(1, q - 1)] * 7 + [(1,)] * 3, shifts)
        want = base.decode_shots_reference(rows)
        assert want[[0, 2], 0].tolist() == [right, left]
        scale = np.array([1, unit, 1, unit, 1, unit, 1, unit])
        coefs = [(int(scale[t]), q - int(scale[t + 1])) for t in range(7)]
        dec = _decoder(q, 8, edges, coefs + [(1,), (1,), (unit,)], shifts)
        dec.max_cluster_cells = 30
        np.testing.assert_array_equal(dec.decode_shots(rows * scale % q), want)
        assert dec.last_sparse_rows.tolist() == [False, True, False]  # 20, 80 and 30 cells


def test_charge_with_pending_rows_and_late_gain_conflict():
    # The first chain reaches 15 cells. Only the hidden chain can exceed
    # that budget. The last triangle has gain -1 and must leave the shot.
    dec = _decoder(3, 10,
        [(0, 1), (1, 2), (0,), (2,), (3, 4), (4, 5), (5, 6), (3,), (7, 8), (8, 9), (9, 7), (7,)],
        [(1, 1), (1, 1), (1,), (2,), (1, 2), (1, 2), (1, 2), (1,), (1, 1), (1, 1), (1, 1), (1,)],
        [0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 1])
    rows = np.zeros((5, 10), np.int64)
    rows[:, :3] = [1, 1, 2]
    rows[1, 3] = 1
    rows[2:4, 3:7] = 1
    rows[3, 7:] = 1
    out = np.full((5, 1), -7, np.int64)
    rest = np.full(5, -1, np.int64)
    large = np.ones(5, np.bool_)
    pending = np.ones(5, np.bool_)
    left = native.decode_growth(dec._native_growth(), *dec._fired(rows), 15, 20, uf.ENUM_CAP,
                                out, rest, large, pending)
    assert rest[:left].tolist() == [3]
    assert out[:, 0].tolist() == [2, 2, 2, -7, 2]
    assert np.flatnonzero(large).tolist() == [3]
    assert np.flatnonzero(pending).tolist() == [1, 2]
    events = tuple(a.copy() for a in dec._fired(rows[:3]))
    np.testing.assert_array_equal(dec.decode_shots_sparse(*events)[:, 0], [2, 2, 2])
    events[2].fill(0)
    assert dec.last_sparse_rows.tolist() == [False, False, True]
