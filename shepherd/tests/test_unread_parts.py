"""Predictions, corrections and diagnostics on disconnected decoder graphs."""

import pickle
from importlib.util import find_spec

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd.decoder import Decoder
from shepherd.decoders import _threads, union_find


@pytest.fixture(autouse=True)
def _small_batches(monkeypatch):
    # Give the native workers enough pieces even on the small graphs below.
    monkeypatch.setattr(_threads, "_MIN_ENTRIES", 0)
    monkeypatch.setattr(_threads, "_SECONDS_PER_THREAD", 0.0)
    if find_spec("pymatching") is not None:
        from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
        monkeypatch.setattr(matching, "_BUILD_SCALE", 0)


def _calls(decoder, rows):
    shot, detector = np.nonzero(rows)
    offsets = np.cumsum([0, *np.bincount(shot, minlength=len(rows))], dtype=np.int64)
    events = offsets, detector, rows[shot, detector]
    yield decoder.decode_shots(rows)
    yield decoder.decode_shots_sparse(*events)
    yield decoder._decode_shots_threads(rows, 3)
    yield decoder._decode_shots_sparse_threads(*events, 3)


def _graph(name, q, nodes, edges, labels):
    # Build from arrays for composite q too. DEM line extraction requires a field.
    args = dict(dimension=q, num_detectors=nodes, num_observables=labels.shape[1], edge_obs=labels)
    if name == "union_find":
        return union_find.CompiledUnionFind(
            **args, edge_dets=edges, edge_coefs=[(1, q - 1) if len(e) == 2 else (1,) for e in edges],
            edge_prob=np.full(len(edges), 0.01))
    pytest.importorskip("pymatching")
    from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

    v = np.array([e[1] if len(e) == 2 else -1 for e in edges], dtype=np.int64)
    return matching.CompiledMatchingDecoder(
        **args, edge_u=np.array([e[0] for e in edges], dtype=np.int64), edge_v=v,
        edge_cu=np.ones(len(edges), dtype=np.int64), edge_cv=np.where(v < 0, 0, q - 1),
        edge_weight=np.ones(len(edges)))


@pytest.mark.parametrize("name", ["union_find", "pymatching"])
@pytest.mark.parametrize("q", [2, 3, 4, 5])
@pytest.mark.parametrize("parts, observables", [(1, 1), (9, 1), (9, 0), (9, 3), (9, 64)])
def test_predictions_on_separate_trees(name, q, parts, observables):
    # Each pair has a single boundary and a unique solution over Z_q, even at q=4.
    # For syndromes (a, b), the boundary power is a + b and the link power is -b.
    n = 2 * parts
    edges = [e for i in range(0, n, 2) for e in ((i,), (i, i + 1))]
    labels = np.zeros((n, observables), dtype=np.int64)
    if observables:
        labels[0, 0] = 1
    if observables > 1:
        labels[8, 1] = labels[-1, -1] = q - 1  # Includes bit 63 on the widest model.
    decoder = _graph(name, q, n, edges, labels)
    rows = np.random.default_rng(41).integers(0, q, (529, n), dtype=np.uint8)
    rows[0] = 0
    rows[1:n + 1] = np.eye(n, dtype=np.uint8)
    powers = rows.astype(np.int64)
    powers[:, ::2] += powers[:, 1::2]
    powers[:, 1::2] *= -1
    expected = powers @ labels % q
    saved = rows.copy()
    for result in _calls(decoder, rows):
        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(rows, saved)
    again = pickle.loads(pickle.dumps(decoder))
    for length in (0, 1, 7):
        signed = rows[:length].astype(np.int64) - q
        np.testing.assert_array_equal(again.decode_shots(signed), expected[:length])


@pytest.mark.parametrize("q", [2, 3, 4, 5])
def test_unmatched_component_without_a_boundary_can_refuse_the_whole_shot(q):
    # Detector 3 may be ignored. A single hit in the closed pair (1, 2) rules out the whole match.
    decoder = _graph("pymatching", q, 4, [(0,), (1, 2), (3,)], np.array([[1], [0], [0]]))
    rows = np.tile([[1, 0, 0, 1], [1, 1, 0, 1], [1, 0, 1, 1], [1, 1, q - 1, 1]], (131, 1))
    for result in _calls(decoder, rows):
        np.testing.assert_array_equal(result, np.tile([[1], [0], [0], [1]], (131, 1)))


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("name", ["union_find", "pymatching"])
def test_correction_keeps_unlabelled_lines(name, q):
    if name == "pymatching":
        pytest.importorskip("pymatching")
    lines = [{0: 1}, {1: 1, 4: 1}, {2: 1}, {3: 1, 5: 1}]
    dem = DetectorErrorModel(q, 4, 2, [ErrorMechanism(0.01, [line]) for line in lines])
    decoder = Decoder.create(name, edges="generators").compile_decoder_for_dem(dem)
    rows = np.array([[1, 0, 0, 0], [1, q - 1, 1, 1], [0, 0, q - 1, 0]])
    np.testing.assert_array_equal(decoder.decode_shots(rows), rows[:, [1, 3]])
    result, offsets, line, power = decoder.decode_shots_with_lines(rows)
    np.testing.assert_array_equal(result, rows[:, [1, 3]])
    assert (line >= 0).all() and (line < len(lines)).all()
    for i, row in enumerate(rows):
        at = slice(offsets[i], offsets[i + 1])
        made = np.zeros(4, dtype=np.int64)
        np.add.at(made, line[at], power[at])
        np.testing.assert_array_equal(made % q, row)
        if name == "union_find":
            edges, values, complete = decoder.decode_correction(row)
            assert complete
            made.fill(0)
            for edge, value in zip(edges, values, strict=True):
                made[decoder.edge_dets[edge][0]] += value
            np.testing.assert_array_equal(made % q, row)


@pytest.mark.parametrize("q", [2, 3, 5])
def test_unlabelled_component_controls_sparse_counters(q, monkeypatch):
    # Only the unlabelled two-detector component exceeds five matrix cells.
    decoder = _graph("union_find", q, 3, [(0,), (0, 1), (2,)], np.array([[0], [0], [1]]))
    decoder.max_cluster_cells = 5
    rows = np.tile([[1, 0, 1], [0, 0, 1], [1, q - 1, 1], [0, q - 1, 0]], (131, 1))
    expected = rows[:, 2:]
    sparse = np.tile([True, False, False, True], 131)
    # Count the whole batch through the reference elimination.
    reference = pickle.loads(pickle.dumps(decoder))
    with monkeypatch.context() as patch:
        patch.setattr(union_find, "sdim_native", lambda: None)
        np.testing.assert_array_equal(reference.decode_shots(rows), expected)
        counts = reference.last_sparse_fill, reference.last_dense_fallbacks
    assert counts[0][0] > 0 and counts[1] > 0
    for result in _calls(decoder, rows):
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(decoder.last_sparse_rows, sparse)
        assert (decoder.last_sparse_fill, decoder.last_dense_fallbacks) == counts
    decoder.decode_shots(rows[1:2])
    assert not decoder.last_sparse_rows.any()
    assert decoder.last_sparse_fill == (0, 0) and decoder.last_dense_fallbacks == 0


@pytest.mark.parametrize("q", [2, 3, 5])
def test_sparse_counters_survive_reusing_the_input(q, monkeypatch):
    # The first shot has a large cluster in each part. Count it once even though
    # the other three shots need the unlabelled part to decide their flags.
    edges = [(0, 1), (0,), (2,), (3, 4), (3,)]
    decoder = _graph("union_find", q, 5, edges, np.array([[0], [0], [0], [1], [0]]))
    decoder.max_cluster_cells = 2
    rows = np.tile([[1, q - 1, 0, 1, q - 1], [1, q - 1, 0, 0, 0],
                    [0, 0, 1, 0, 0], [q - 1, 1, 0, 0, 0]], (128, 1))
    reference = pickle.loads(pickle.dumps(decoder))
    with monkeypatch.context() as patch:
        patch.setattr(union_find, "sdim_native", lambda: None)
        expected = reference.decode_shots(rows)
    assert reference.last_dense_fallbacks > 0
    for threads in (1, 3):
        shot, detector = np.nonzero(rows)
        offsets = np.cumsum([0, *np.bincount(shot)], dtype=np.int64)
        values = rows[shot, detector]
        actual = decoder._decode_shots_sparse_threads(offsets, detector.copy(), values, threads)
        values.fill(0)
        np.testing.assert_array_equal(actual, expected)
        assert decoder.last_dense_fallbacks == reference.last_dense_fallbacks
        assert decoder.last_sparse_fill == reference.last_sparse_fill
        np.testing.assert_array_equal(decoder.last_sparse_rows, rows[:, 0] != 0)


def test_a_partner_in_an_unlabelled_part_can_change_the_second_pass():
    # Detector 3 starts one of the two possible boundaries half grown on the second pass.
    rows = np.tile([[1, 0, 0, 0], [1, 0, 0, 1]], (263, 1))
    answers = []
    for partner in (1, 2):
        mechanisms = [ErrorMechanism(0.01, [{0: 1, i: 1}]) for i in (1, 2)]
        for i, wall in enumerate(({1: 1}, {2: 1, 4: 1}), start=1):
            mechanisms.append(ErrorMechanism(0.01, [wall, {3: 1}] if i == partner else [wall]))
        dem = DetectorErrorModel(2, 4, 1, mechanisms)
        decoder = Decoder.create("union_find", _weighting="second_pass").compile_decoder_for_dem(dem)
        pair = decoder.decode_shots_reference(rows[:2])
        answers.append(pair[1, 0])
        for result in _calls(decoder, rows):
            np.testing.assert_array_equal(result, np.tile(pair, (263, 1)))
    assert answers == [0, 1]


@pytest.mark.parametrize("action", ["read", "replace", "count", "interrupt"])
def test_reading_sparse_flags_keeps_the_original_batch(action, monkeypatch):
    decoder = _graph("union_find", 2, 3, [(0, 1), (0,), (2,)], np.array([[0], [0], [1]]))
    decoder.max_cluster_cells = 2
    rows = np.array([[1, 1, 0], [0, 0, 0], [1, 1, 0]], dtype=np.int64)
    events = decoder._fired(rows)
    native = union_find.sdim_native()
    calls, reads = [], []
    if native is not None:
        grow = native.decode_growth

        def interleave(*args, **kwargs):
            if kwargs.get("unread_only"):
                calls.append(1)
                if len(calls) == 1:
                    if action == "interrupt":
                        raise KeyboardInterrupt
                    if action == "read":
                        reads.append(decoder.last_sparse_rows)
                    if action == "replace":
                        decoder.decode_shots(np.zeros((2, 3), dtype=np.int64))
            return grow(*args, **kwargs)

        monkeypatch.setattr(native, "decode_growth", interleave)
    decoder.decode_shots_sparse(*events)
    assert not calls
    for array in events:
        array.fill(0)
    if native is not None and action == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            _ = decoder.last_sparse_rows
    flags = decoder.last_sparse_rows
    np.testing.assert_array_equal(flags, [True, False, True])
    if native is not None:
        assert calls
        if action == "read":
            assert reads[0] is flags
        if action == "count":
            run = decoder._run_kernel

            def replace(*args, **kwargs):
                monkeypatch.setattr(decoder, "_run_kernel", run)
                decoder.decode_shots(np.zeros_like(rows[:2]))
                return run(*args, **kwargs)

            monkeypatch.setattr(decoder, "_run_kernel", replace)
            assert decoder.last_dense_fallbacks > 0
        if action in ("replace", "count"):
            np.testing.assert_array_equal(decoder.last_sparse_rows, [False, False])
            assert decoder.last_sparse_fill == (0, 0) and decoder.last_dense_fallbacks == 0
            return
    assert flags is decoder.last_sparse_rows and decoder.last_dense_fallbacks > 0


@pytest.mark.parametrize("q", [3, 6, 2147483646, 2147483647])
def test_unread_bound_excludes_a_cycle_with_inconsistent_gains(q):
    # The triangle identifies a charge with its negative. Only detector 3
    # is both unobserved and safe to leave out. Its matrix has two cells.
    dec = union_find.CompiledUnionFind(
        dimension=q, num_detectors=5, num_observables=1,
        edge_dets=[(0, 1), (1, 2), (2, 0), (0,), (3,), (4,)],
        edge_coefs=[(1, q - 1), (1, q - 1), (1, 1), (1,), (1,), (1,)],
        edge_obs=np.array([[0], [0], [0], [0], [0], [1]]), edge_prob=np.full(6, 0.01))
    dec.max_cluster_cells = 4
    if (growth := dec._native_growth()) is not None:
        assert growth.unread_cells == 2
    rows = np.array([[0, 0, 0, 1, q - 1], [0, 0, 0, q - 1, 0]], dtype=np.int64)
    for result in _calls(dec, rows):
        np.testing.assert_array_equal(result[:, 0], rows[:, 4])
        assert not dec.last_sparse_rows.any()
        assert dec.last_sparse_fill == (0, 0) and dec.last_dense_fallbacks == 0
