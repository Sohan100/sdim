"""Equal-weight boundary matches must leave two-edge ties to PyMatching."""
import copy
import pickle

import numpy as np
import pytest

pytest.importorskip("pymatching")

from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

pytestmark = pytest.mark.skipif(
    not hasattr(getattr(matching._sdim_native(), "LiftRows", None), "_uniform_edges"),
    reason="needs native equal-weight matching")


def _chain(q):
    # 0--1--2--3 with boundary edges at 0, 2 and 3. Only the first boundary flips the observable.
    u = np.array([0, 0, 1, 2, 2, 3], np.int64)
    v = np.array([-1, 1, 2, -1, 3, -1], np.int64)
    return matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=4, num_observables=1, edge_u=u, edge_v=v,
        edge_cu=np.ones_like(u), edge_cv=np.where(v < 0, 0, q - 1),
        edge_obs=np.eye(6, 1, dtype=np.int64), edge_weight=np.ones(6), matching_passes=1)


def _check_lift(decoder, rows, monkeypatch):
    expected = decoder._decode_blocks(rows)
    decode = matching._edges_call(decoder._matching)
    seen = []

    def record(events):
        seen.append(tuple(events.tolist()))
        return decode(events)

    monkeypatch.setattr(matching, "_edges_call", lambda graph: record)
    lift = matching._lift_rows(decoder)
    lift._uniform_edges(decoder.edge_weight)
    np.testing.assert_array_equal(lift(rows, decoder.matching_passes), expected)
    return seen


@pytest.mark.parametrize("q", [3, 6, 2147483647])
def test_boundary_pair_with_and_without_a_common_neighbour(q, monkeypatch):
    # The last row forces 0--1 and 2--3 despite the extra edge 1--2.
    rows = np.array([[-1, 0, 0, 1], [-1, 0, 1, 0], [1, -1, 1, -1]], np.int64)
    assert _check_lift(_chain(q), rows, monkeypatch) == [(0, 2)]


@pytest.mark.parametrize("q", [6, 2147483647])
@pytest.mark.parametrize("cycle", [False, True])
def test_signed_pair_residual_and_forced_chain(q, cycle, monkeypatch):
    # The first pair leaves +1 at 0 for the second pass. Closing the chain
    # gives the second row a choice between two perfect matchings.
    edges = [(0, -1), (0, 1), (1, 2), (2, 3)]
    if cycle:
        edges.append((0, 3))
    u, v = np.array(edges, np.int64).T.copy()
    decoder = matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=4, num_observables=len(u), edge_u=u, edge_v=v,
        edge_cu=np.ones_like(u), edge_cv=np.where(v < 0, 0, q - 1),
        edge_obs=np.eye(len(u), dtype=np.int64), edge_weight=np.ones(len(u)), matching_passes=2)
    rows = np.array([[-1, 2, 0, 0], [1, -1, 1, -1]], np.int64)
    assert _check_lift(decoder, rows, monkeypatch) == ([(0, 1, 2, 3)] if cycle else [])


@pytest.mark.parametrize("q", [5, 6, 65537, 2147483647])
def test_lift_at_the_forced_pair_limit_and_in_the_vector_tail(q):
    # Reverse the edges and give the endpoints different coefficients. A perfect
    # pairing at 64 events fits the mask. The next event needs the general solver.
    n = 69
    u = np.r_[0, np.arange(1, n), n - 1].astype(np.int64)
    v = np.r_[-1, np.arange(n - 1), -1].astype(np.int64)
    c = 2 if q % 2 else q - 1

    def make():
        return matching.CompiledMatchingDecoder(
            dimension=q, num_detectors=n, num_observables=3, edge_u=u, edge_v=v,
            edge_cu=np.full_like(u, c), edge_cv=np.where(v < 0, 0, q - 1),
            edge_obs=np.arange(3 * len(u), dtype=np.int64).reshape(-1, 3) % q,
            edge_weight=np.ones(len(u)), matching_passes=4)

    rows = np.zeros((6, n), np.int32)
    for row, k in zip(rows, [2, 62, 63, 64, 65, 66]):
        row[n - k:] = np.resize([1, -2, 256, 65536], k)
    for data in (rows, rows.astype(np.uint32)):
        np.testing.assert_array_equal(make().decode_shots(data), make()._decode_blocks(data))


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("shots", [1, 4101])
def test_same_type_replacement(inside, warm, shots, monkeypatch):
    """A new graph can prefer two boundaries to an edge that used to be cheaper."""
    def make(weight):
        return matching.CompiledMatchingDecoder(
            dimension=3, num_detectors=2, num_observables=1,
            edge_u=np.array([0, 1, 0], np.int64), edge_v=np.array([-1, -1, 1], np.int64),
            edge_cu=np.ones(3, np.int64), edge_cv=np.array([0, 0, 2], np.int64),
            edge_obs=np.array([[0], [0], [1]], np.int64),
            edge_weight=np.array([1, 1, weight], np.float64), matching_passes=2)

    decoder, other = make(1), make(10)._matching
    rows = np.tile(np.array([[1, 2]], np.int32), (4101, 1))
    if warm:
        np.testing.assert_array_equal(decoder.decode_shots(rows[:1]), [[1]])
    with monkeypatch.context() as patch:
        if inside:
            patch.setattr(decoder._matching, "_matching_graph", other._matching_graph)
        else:
            patch.setattr(decoder, "_matching", other)
        assert not decoder.decode_shots(rows[:shots]).any()
    # A long call immediately after restoration can use the original solver again.
    monkeypatch.setattr(decoder, "_decode_blocks", lambda x: pytest.fail("lost the original graph"))
    assert (decoder.decode_shots(rows) == 1).all()


def test_first_sparse_batch_then_replaced_graph(monkeypatch):
    q = 6
    rows = np.zeros((1000, 4), np.int64)
    rows[::5] = [-1, 0, 0, 1]
    rows[1::7] = [2, 0, -2, 0]
    expected = _chain(q)._decode_blocks(rows)
    decoder = _chain(q)
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    assert decoder._lift_rows[1]._uniform

    class Replacement:
        def decode_to_edges_array(self, events):
            assert events.tolist() == [0, 3]
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(decoder._matching, "_matching_graph", Replacement())
        with pytest.raises(KeyboardInterrupt):
            decoder.decode_shots(rows)
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)


@pytest.mark.parametrize("q", [6, 65537, 2147483647])
def test_large_sparse_batch_and_fallback(q, monkeypatch):
    rows = np.zeros((matching._LIFT_BATCH + 1, 4), np.int32)
    rows[::257] = [-1, 0, 0, 1]
    rows[255::256] = [2, 0, -2, 0]
    rows[-1] = [0, 0, q - 1, 1]
    rows = rows[::-1]
    expected = _chain(q)._decode_blocks(rows)
    decoder = _chain(q)
    with monkeypatch.context() as patch:
        patch.setattr(decoder, "_decode_blocks", lambda rows: pytest.fail("unexpected block fallback"))
        np.testing.assert_array_equal(decoder.decode_shots(rows[1:]), expected[1:])
    assert decoder._lift_rows[1]._uniform
    assert decoder._lift_few(rows) is None
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32, np.int64, np.uint64])
def test_empty_groups_follow_the_view_and_keep_edges_and_tail(dtype, monkeypatch):
    q = 5
    rows = np.zeros((4099, 4), dtype)
    rows[[31, 32, 255, 256, 386, 4063, 4098]] = [4, 0, 0, 1]
    rows[[101, 102, 103, 104]] = [5, 0, 0, 0]
    decoder = _chain(q)
    monkeypatch.setattr(decoder, "_decode_blocks", lambda rows: pytest.fail("unexpected block fallback"))
    for view in (rows, rows[::-1], rows[::2], np.broadcast_to(rows[31], rows.shape)):
        np.testing.assert_array_equal(decoder.decode_shots(view), _chain(q)._decode_blocks(view))


def _uniform_model(q):
    if not hasattr(matching._sdim_native().LiftRows, "_direct_only"):
        pytest.skip("requires a graph-free solver")
    from shepherd.benchmarking.ler import z_memory_circuit
    from shepherd.codes.css import repetition_code
    from shepherd.decoder import Decoder
    from shepherd.task import Task

    circuit = z_memory_circuit(repetition_code(3, q), rounds=3, p=.005)
    model = Task(circuit, "pymatching").dem()

    def build():
        return Decoder.create("pymatching").compile_decoder_for_dem(model)

    return build


@pytest.mark.parametrize("q", [3, 257, 2147483647])
def test_loaded_empty_prefix_then_an_event(q):
    build = _uniform_model(q)
    reference = build()
    decoder = build()
    _ = decoder._matching
    rows = np.zeros((64, decoder.num_detectors), np.uint32)
    if not hasattr(matching._sdim_native().LiftRows, "_quiet"):
        pytest.skip("requires the quiet batch check")
    for view in (rows, rows[:1], rows.copy()):
        assert not decoder.decode_shots(view).any()
    assert "_adj_start" not in vars(decoder)
    edge = np.flatnonzero((reference.edge_v < 0) & reference.edge_obs.any(axis=1))[0]
    rows[-1, reference.edge_u[edge]] = reference.edge_cu[edge]
    expected = reference._decode_blocks(rows)
    assert expected.any()
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    assert "_adj_start" in vars(decoder)
    np.testing.assert_array_equal(decoder.decode_shots(rows[::-1]), expected[::-1])


def test_empty_lift_limits():
    quiet = getattr(matching._sdim_native().LiftRows, "_quiet", None)
    if quiet is None:
        pytest.skip("requires the quiet batch check")
    rows = np.zeros((64, 32), np.uint32)
    out = quiet(rows, 32, 5)
    assert out.shape == (64, 5) and out.dtype == np.int64 and not out.any()
    for invalid in (rows[:0], rows.reshape(-1), rows.view(np.float32), rows[::-1], rows[:, ::-1],
                    np.zeros((65, 32), np.uint8), np.zeros((64, 32), np.int64)):
        assert quiet(invalid, 32, 5) is None
    assert quiet(rows, 31, 5) is None
    assert quiet(rows, 32, 1 << 21) is None
    rows[-1, -1] = 1 << 24
    assert quiet(rows, 32, 5) is None


@pytest.mark.parametrize("active", [False, True])
def test_first_batches_share_the_short_call_budget(active, monkeypatch):
    build = _uniform_model(3)
    reference = build()
    rows = np.zeros((65, reference.num_detectors), np.int32)
    edge = np.flatnonzero(reference.edge_obs.any(axis=1))[0]
    rows[-1, reference.edge_u[edge]] = reference.edge_cu[edge]
    if reference.edge_v[edge] >= 0:
        rows[-1, reference.edge_v[edge]] = reference.edge_cv[edge]
    expected = reference._decode_blocks(rows)
    assert expected.any()
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    monkeypatch.setattr(matching, "_FIRST_BUDGET", 64)
    decoder = build()
    first = rows if active else np.zeros_like(rows)
    np.testing.assert_array_equal(decoder.decode_shots(first), expected if active else np.zeros_like(expected))
    assert decoder._first_bounds[2]._direct_only
    for _ in range(63 - (matching._EVENT_COST if active else 0)):
        assert not decoder.decode_shots(rows[:1]).any()
    assert "_matching" not in vars(decoder)
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    assert "_matching" in vars(decoder) and "_first_bounds" not in vars(decoder)


@pytest.mark.parametrize("q", [3, 65537, 2147483647])
def test_quiet_call_fixes_the_boundary_ends(q, monkeypatch):
    """The graph and the lift must agree even when the lift is built on a later call."""
    build = _uniform_model(q)
    reference = build()
    boundary = reference.edge_v < 0
    marked = reference.edge_obs.any(axis=1)
    left = np.flatnonzero(boundary & marked)[0]
    right = np.flatnonzero(boundary & ~marked)[0]
    rows = np.zeros((65, reference.num_detectors), np.int32)
    rows[-1, reference.edge_u[left]] = reference.edge_cu[left]
    expected = reference._decode_blocks(rows)
    assert expected.any()

    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    decoder = build()
    assert not decoder.decode_shots(rows[:1]).any()
    decoder.edge_u[[left, right]] = decoder.edge_u[[right, left]]
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    assert "_matching" not in vars(decoder)
    decoder._load_matching()
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    np.testing.assert_array_equal(decoder._decode_blocks(rows), expected)
    for got, want in zip(decoder.decode_shots_with_lines(rows), reference.decode_shots_with_lines(rows)):
        np.testing.assert_array_equal(got, want)

    # Rebuilding the graph after a memory error must preserve both predictions
    # and the identity of the recorded lines, even after the model was dropped.
    def fail(*args):
        raise MemoryError

    with monkeypatch.context() as install:
        install.setattr(decoder, "_lift_few", fail)
        with pytest.raises(MemoryError):
            decoder.decode_shots(rows)
    assert "_matching" not in vars(decoder)
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    for got, want in zip(decoder.decode_shots_with_lines(rows), reference.decode_shots_with_lines(rows)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("loaded", [False, True])
@pytest.mark.parametrize("q", [2, 3, 2147483647])
def test_a_copy_takes_the_present_weights(q, loaded, monkeypatch):
    """The first call fixes the graph of a decoder. A copy makes its own from the arrays as they are."""
    decoder = matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=2, num_observables=1, edge_u=np.array([0, 1, 0]), edge_v=np.array([-1, -1, 1]),
        edge_cu=np.array([1, 1, 1]), edge_cv=np.array([0, 0, q - 1]), edge_obs=np.array([[0], [0], [1]]),
        edge_weight=np.ones(3), matching_passes=2)
    if not loaded:
        monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    row = np.array([[1, q - 1]])
    assert decoder.decode_shots(row).tolist() == [[1]]
    decoder.edge_weight[2] = 10.0       # now the two edges to the boundary are shorter
    for copied in (copy.deepcopy(decoder), pickle.loads(pickle.dumps(decoder))):
        assert copied.edge_weight.tolist() == [1, 1, 10]
        assert copied.decode_shots(row).tolist() == [[0]]
    assert decoder.decode_shots(row).tolist() == [[1]]


@pytest.mark.parametrize("q", [3, 2147483647])
def test_later_batches_of_an_uneven_graph(q):
    """Large batches ask once whether the weights are equal. A copy with other weights asks again."""
    decoder = matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=2, num_observables=1, edge_u=np.array([0, 1, 0]), edge_v=np.array([-1, -1, 1]),
        edge_cu=np.array([1, 1, 1]), edge_cv=np.array([0, 0, q - 1]), edge_obs=np.array([[0], [0], [1]]),
        edge_weight=np.array([1.0, 1.0, 10.0]), matching_passes=2)
    rows = np.zeros((matching._LIFT_BATCH, 2), np.int64)
    rows[::7] = 1, q - 1
    for _ in range(3):
        assert not decoder.decode_shots(rows).any()
    assert decoder._row_lift(True) is None
    decoder.edge_weight[:] = 1.0
    assert not decoder.decode_shots(rows).any()         # the first call fixed the graph
    for copied in (copy.deepcopy(decoder), pickle.loads(pickle.dumps(decoder))):
        for _ in range(3):
            assert copied.decode_shots(rows).ravel().tolist() == rows[:, 0].tolist()


@pytest.mark.parametrize("loaded", [False, True])
@pytest.mark.parametrize("rows", [1, 65, 5000])
def test_the_first_call_fixes_the_dimension(rows, loaded, monkeypatch):
    """Making the graph or a pickle does not. So a dimension that is set before the first call counts."""
    monkeypatch.setattr(matching, "_is_loaded", lambda: loaded)
    decoder, fresh = (matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=2, num_observables=1, edge_u=np.array([0, 1, 0]), edge_v=np.array([-1, -1, 1]),
        edge_cu=np.array([1, 2, 1]), edge_cv=np.array([0, 0, 2]), edge_obs=np.array([[1], [0], [1]]),
        edge_weight=np.array([1.0, 1.0, 10.0]), matching_passes=2) for q in (3, 5))
    pickle.dumps(decoder)
    object.__setattr__(decoder, "dimension", 5)
    block = np.zeros((rows, 2), np.int64)
    block[::7] = 2, 2
    expected = fresh.decode_shots(block)
    assert expected[0, 0] == 2
    assert np.array_equal(decoder.decode_shots(block), expected)
    object.__setattr__(decoder, "dimension", 3)
    assert np.array_equal(decoder.decode_shots(block), expected)


def test_fixed_dimension_on_sparse_and_recorded_rows(monkeypatch):
    build = _uniform_model(3)
    reference = build()
    left = np.flatnonzero((reference.edge_v < 0) & reference.edge_obs.any(axis=1))[0]
    rows = np.zeros((65, reference.num_detectors), np.int64)
    at = reference.edge_u[left]
    rows[:, at] = np.arange(1, 66)
    expected = reference._decode_blocks(rows)
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    decoder = build()
    assert not decoder.decode_shots(np.zeros_like(rows[:1])).any()
    object.__setattr__(decoder, "dimension", 5)
    np.testing.assert_array_equal(decoder._decode_blocks(rows), expected)
    sparse = decoder.decode_shots_sparse(np.arange(66), np.full(65, at), rows[:, at].copy())
    np.testing.assert_array_equal(sparse, expected)
    for got, want in zip(decoder.decode_shots_with_lines(rows), reference.decode_shots_with_lines(rows)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("q", [3, 65537, 2147483647])
def test_first_uniform_model_then_an_ambiguous_row(q, monkeypatch):
    """An undecided row late in the batch must hand *every* row to ordinary decoding."""
    build = _uniform_model(q)
    reference = build()
    rows = np.zeros((8193, reference.num_detectors), np.int32)
    edge = np.flatnonzero(reference.edge_obs.any(axis=1))[0]
    rows[::31, reference.edge_u[edge]] = reference.edge_cu[edge]
    if reference.edge_v[edge] >= 0:
        rows[::31, reference.edge_v[edge]] = reference.edge_cv[edge]
    expected = reference._decode_blocks(rows)
    assert expected.any()
    monkeypatch.setattr(matching, "_is_loaded", lambda: False)
    decoder = build()
    accepted = []
    first = decoder._first_pairs

    def record(view):
        result = first(view)
        accepted.append(result is not None)
        return result

    monkeypatch.setattr(decoder, "_first_pairs", record)
    # A short call fixes the edges even before a direct solver has been made.
    assert not decoder.decode_shots(rows[1:2]).any()
    decoder.edge_weight[0] *= 2
    np.testing.assert_array_equal(decoder.decode_shots(rows), expected)
    assert "_matching" not in vars(decoder)
    solve = decoder._first_bounds[2]
    assert solve._direct_only
    np.testing.assert_array_equal(decoder.decode_shots(rows[::-1]), expected[::-1])
    assert decoder._first_bounds[2] is solve
    rows[-1] = 1
    assert solve(rows, decoder.matching_passes) is None
    np.testing.assert_array_equal(decoder.decode_shots(rows), reference._decode_blocks(rows))
    assert accepted == [True, True, False]
    assert "_matching" in vars(decoder) and "_first_bounds" not in vars(decoder)

    # A concurrent import can install the graph while the first solver
    # is being made. Neither shortcut may bypass it then.
    other = build()
    make = matching._lift_rows

    def install(decoder, *, direct=False):
        if direct:
            decoder._load_matching()
        return make(decoder, direct=direct)

    monkeypatch.setattr(matching, "_lift_rows", install)
    monkeypatch.setattr(other, "_first_edges", lambda *args: pytest.fail("bypassed the loaded graph"))
    np.testing.assert_array_equal(other.decode_shots(rows[:-1]), expected[:-1])
    assert "_matching" in vars(other)


@pytest.mark.parametrize("q", [3, 6, 2147483647])
def test_second_pass_can_still_require_the_graph(q):
    if not hasattr(matching._sdim_native().LiftRows, "_direct_only"):
        pytest.skip("requires a graph-free solver")
    solver = matching._lift_rows(_chain(q), direct=True)
    rows = np.zeros((129, 4), np.int64)
    rows[8] = [1, 0, 0, 0]
    # Peeling (1, 2) leaves a charge at 1, which has no edge to the boundary.
    rows[-1] = [0, 1, 1, 0]
    answer, active = solver(rows, 1)
    assert active
    np.testing.assert_array_equal(answer, _chain(q)._decode_blocks(rows))
    assert solver(rows, 2) is None
