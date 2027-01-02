"""Matching before PyMatching has been loaded must agree on the same graph, including ties."""
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("pymatching")
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
from shepherd.decoders._jit import sdim_native

pytestmark = pytest.mark.skipif(not hasattr(sdim_native(), "fired_detectors"), reason="needs native rows")


def path(q, middle=1.0, coefficient=1):
    """Two checks with a boundary on either side. Either boundary can change a different observable."""
    return matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=2, num_observables=2,
        edge_u=np.array([0, 0, 1], dtype=np.int64), edge_v=np.array([-1, 1, -1], dtype=np.int64),
        edge_cu=np.array([coefficient, 1, 1], dtype=np.int64), edge_cv=np.array([0, q - 1, 0], dtype=np.int64),
        edge_obs=np.array([[1, 0], [0, 0], [0, q - 1]], dtype=np.int64),
        edge_weight=np.array([1., middle, 1.]))


@pytest.mark.parametrize("q", (3, 4, 5, 6, 36, 101, 257, 65537, 2147483646, 2147483647))
def test_disjoint_lift_before_import(q, monkeypatch):
    rows = np.array([[0, 0], [1, -1], [-1, 1], [0, -1], [-2, 0], [2 * q, q]], dtype=np.int64)
    expected = path(q).decode_shots(rows)
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    compiled = path(q)
    assert "_matching" not in vars(compiled)
    np.testing.assert_array_equal(compiled.decode_shots(rows[:0]), expected[:0])
    np.testing.assert_array_equal(compiled.decode_shots(rows), expected)
    np.testing.assert_array_equal(compiled.decode_shots(rows[::-1]), expected[::-1])
    ptr, det, val = sdim_native().fired_detectors(rows, q)
    np.testing.assert_array_equal(compiled.decode_shots_sparse(ptr, det, val), expected)
    # The largest unsigned integer must be reduced before casting to int64.
    high = np.array([[2**64 - 1, 0]], dtype=np.uint64)
    np.testing.assert_array_equal(compiled.decode_shots(high), [[(2**64 - 1) % q, 0]])
    misaligned = np.ndarray(rows.shape, dtype=np.int64, buffer=bytearray(rows.nbytes + 1), offset=1)
    misaligned[:] = rows
    np.testing.assert_array_equal(compiled.decode_shots(misaligned), expected)
    copied = pickle.loads(pickle.dumps(compiled))
    with ThreadPoolExecutor(3) as pool:
        out = list(pool.map(copied.decode_shots, np.array_split(rows, 3)))
    np.testing.assert_array_equal(np.concatenate(out), expected)
    assert "_matching" not in vars(compiled) and "_matching" not in vars(copied)


@pytest.mark.parametrize("q", (3, 6, 2147483646, 2147483647))
@pytest.mark.parametrize("middle, row", [(2., (1, -1)), (1., (1, 1)), (0., (1, -1)), (3., (1, -1))])
def test_tie_or_residual_needs_graph(q, middle, row, monkeypatch):
    rows = np.array([row], dtype=np.int64)
    baseline = path(q, middle).decode_shots(rows)
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    compiled = path(q, middle)
    np.testing.assert_array_equal(compiled.decode_shots(rows), baseline)
    assert "_matching" in vars(compiled)


def test_first_call_checks_shape_and_coefficients(monkeypatch):
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    with pytest.raises(ValueError, match="shape"):
        path(3).decode_shots(np.zeros((1, 1), dtype=np.int64))
    with pytest.raises(ValueError, match="inverse"):
        path(6, coefficient=2).decode_shots(np.array([[2, 0]], dtype=np.int64))
    with pytest.raises(ValueError):
        path(3).decode_shots_sparse([0, 2], [1, 1], [1, 1])


@pytest.mark.parametrize("other", ((0, 1), (1, 0), (0, -1)))
def test_repeated_pair_away_from_first_event(other, monkeypatch):
    """A pair on another component, including a reversed edge or boundary, still has to be checked."""
    u = np.array([0, other[0], 2], dtype=np.int64)
    v = np.array([other[1] if other[1] < 0 else 1, other[1], -1], dtype=np.int64)
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    compiled = matching.CompiledMatchingDecoder(
        dimension=3, num_detectors=3, num_observables=1, edge_u=u, edge_v=v,
        edge_cu=np.ones(3, dtype=np.int64), edge_cv=np.where(v < 0, 0, 2),
        edge_obs=np.ones((3, 1), dtype=np.int64), edge_weight=np.ones(3))
    with pytest.raises(ValueError):
        compiled.decode_shots(np.array([[0, 0, 1]], dtype=np.int64))


def test_long_paths_keep_the_block_limit(monkeypatch):
    """Few events can still match along long paths. A miss must use the ordinary bounded blocks."""
    n = 35
    q = 5
    u = np.arange(n - 1, dtype=np.int64)

    def build():
        return matching.CompiledMatchingDecoder(
            dimension=q, num_detectors=n, num_observables=1,
            edge_u=u, edge_v=u + 1, edge_cu=np.ones_like(u), edge_cv=np.full_like(u, q - 1),
            edge_obs=(u == n // 2).astype(np.int64)[:, None], edge_weight=np.ones(len(u)))

    rows = np.zeros((12, n), dtype=np.int64)
    rows[np.arange(12), np.arange(12)] = 1
    rows[:, -1] = -1
    ptr, idx, val = sdim_native().fired_detectors(rows, q)
    expected = build()._decode_blocks(rows)
    monkeypatch.setattr(matching, "_BLOCK_ENTRIES", n * 2)
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    decoder = build()
    lift = decoder._row_lift

    class Bounded:
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, rows, passes):
            assert len(rows) <= 2
            return self.inner(rows, passes)

        def _sparse(self, offsets, *rest):
            assert len(offsets) <= 3
            return self.inner._sparse(offsets, *rest)

    def bounded(large):
        inner = lift(large)
        return None if inner is None else Bounded(inner)

    monkeypatch.setattr(decoder, "_row_lift", bounded)
    np.testing.assert_array_equal(decoder.decode_shots_sparse(ptr, idx, val), expected)
    decoder = build()
    lift = decoder._row_lift
    monkeypatch.setattr(decoder, "_row_lift", bounded)
    np.testing.assert_array_equal(decoder.decode_shots(np.tile(rows, (8, 1))), np.tile(expected, (8, 1)))


def test_few_events_can_still_mean_a_large_result(monkeypatch):
    rows = np.zeros((12, 2), dtype=np.int64)
    rows[8, 0] = 1
    expected = path(3).decode_shots(rows)
    monkeypatch.setattr(matching, "_BLOCK_ENTRIES", 6)
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    compiled = path(3)
    events = sdim_native().fired_detectors(rows, 3)
    assert compiled._first_edges(*events) is None
    np.testing.assert_array_equal(compiled.decode_shots_sparse(*events), expected)


def test_first_bounds_are_reused_only_until_the_graph_is_loaded(monkeypatch):
    """A stream of first shots should pay for sorting and finding the shortest edge once."""
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    compiled = path(3)
    rows = np.array([[1, -1]], dtype=np.int64)
    expected = np.zeros((1, 2), dtype=np.int64)
    np.testing.assert_array_equal(compiled.decode_shots(rows), expected)
    bounds = compiled._first_bounds[0]
    assert bounds is not None
    np.testing.assert_array_equal(compiled.decode_shots(rows), expected)
    assert compiled._first_bounds[0] is bounds
    assert "_first_bounds" not in vars(pickle.loads(pickle.dumps(compiled)))
    compiled._forget_graphs()
    assert "_first_bounds" not in vars(compiled)
    np.testing.assert_array_equal(compiled.decode_shots(rows), expected)
    assert compiled._first_bounds[0] is not bounds
    compiled.decode_shots(np.array([[1, 1]], dtype=np.int64))
    assert "_matching" in vars(compiled) and "_first_bounds" not in vars(compiled)


@pytest.mark.parametrize("sparse", (False, True))
@pytest.mark.parametrize("row", ((0, 0), (1, -1)))
def test_many_short_calls_load_the_graph(row, sparse, monkeypatch):
    """A loaded solver is faster, so a long stream without a tie must not stay with the first way for ever."""
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    monkeypatch.setattr(matching, "_FIRST_BUDGET", 4 * (1 + matching._EVENT_COST))
    compiled = path(3)
    rows = np.array([row, (0, 0)], dtype=np.int64)
    events = sdim_native().fired_detectors(rows, 3)
    for call in range(200):
        out = compiled.decode_shots_sparse(*events) if sparse else compiled.decode_shots(rows)
        np.testing.assert_array_equal(out, np.zeros((2, 2)))
        if "_matching" in vars(compiled):
            break
    # A sparse call without an event returns before it needs any solver.
    assert call == (4 if any(row) else 199 if sparse else 64)
    assert ("_matching" in vars(compiled)) == (any(row) or not sparse)


@pytest.mark.parametrize("name, change", (("edge_weight", 0), ("edge_weight", 2), ("dimension", 5)))
def test_changes_after_the_first_call(name, change, monkeypatch):
    """A decoder whose graph is there from the start keeps its weights and dimension. So must one that makes it later."""
    rows = np.array([[1, 1], [1, 2], [2, 1], [0, 1], [2, 2]], dtype=np.int64)

    def decode():
        compiled = path(3, 3.0)
        first = compiled.decode_shots(rows[1:2])
        if name == "dimension":
            object.__setattr__(compiled, name, change)
        else:
            compiled.edge_weight[change] = 9.0
        return compiled, first, compiled.decode_shots(rows[3:4]), compiled.decode_shots(rows)

    expected = decode()
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    got = decode()
    for a, b in zip(got[1:], expected[1:]):
        np.testing.assert_array_equal(a, b)
    copied = pickle.loads(pickle.dumps(got[0]))
    assert "_fixed_edges" not in vars(copied)


def test_graph_loaded_while_checking_pairs(monkeypatch):
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    compiled = path(3)
    loaded = compiled._load_matching

    def load_during_check():
        # Only the outer check starts a load. The graph builder also
        # checks for the Python package while choosing its loader.
        monkeypatch.setattr(matching, "_is_loaded", lambda: False)
        loaded()
        return False

    monkeypatch.setattr(matching, "_is_loaded", load_during_check)
    assert not compiled._can_start()
    assert "_matching" in vars(compiled) and "_first_bounds" not in vars(compiled)


def test_first_residual_can_use_equal_weight_solver(monkeypatch):
    """An empty first shot must not send the following sparse batch to dense residuals."""
    if not hasattr(getattr(sdim_native(), "LiftRows", None), "_uniform"):
        pytest.skip("needs the equal-weight solver")
    rows = np.zeros((1000, 2), dtype=np.int64)
    rows[7] = 1
    expected = path(3)._decode_blocks(rows)
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    compiled = path(3)
    np.testing.assert_array_equal(compiled.decode_shots(rows[:1]), expected[:1])
    assert "_matching" not in vars(compiled)
    np.testing.assert_array_equal(compiled.decode_shots(rows), expected)
    assert compiled._lift_rows[1]._uniform
