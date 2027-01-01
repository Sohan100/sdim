"""Sparse and dense input must give the same matching predictions."""
import pickle

import numpy as np
import pytest

pytest.importorskip("pymatching")

from sdim.dem import DetectorErrorModel, SparseDetectors
from shepherd import worker
from shepherd.decoder import Decoder
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
from test_collect import repetition_circuit
from test_pymatching_lift import hand_built, hand_built_faults


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("build", [0, float("inf")])
def test_sparse_matches_dense_with_ties_refusals_and_empty_shots(fast, build, monkeypatch):
    decoder = hand_built("surface", 2, 13, fast)
    data = hand_built_faults(decoder, 333, 31)
    data[::7] = 0
    data[1::7, :3] = [-3, 2, 3]
    expected = decoder.decode_shots(data)
    monkeypatch.setattr(matching, "_BUILD_SCALE", build)
    monkeypatch.setattr(matching, "_BLOCK_ENTRIES", 437)
    rows = worker._sparse_rows(data)
    for d in (decoder, pickle.loads(pickle.dumps(decoder))):
        result = d.decode_shots_sparse(rows.offsets, rows.detector_index, rows.value)
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == np.int64


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_sparse_predictions_on_sampler_rows(q):
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=q, p=0.04))
    decoder = matching.MatchingDecoder(edges="generators").compile_decoder_for_dem(dem)
    a, b = (dem.compile_sampler(77, dtype="auto") for _ in range(2))
    for n in (0, 1, 300):
        rows, obs, discarded = a.sample_sparse(n, postselect=[2])
        dense, obs2, discarded2 = b.sample(n, postselect=[2])
        assert discarded == discarded2
        np.testing.assert_array_equal(obs, obs2)
        np.testing.assert_array_equal(decoder.decode_shots_sparse(*rows), decoder.decode_shots(dense))


@pytest.mark.parametrize("q", [2, 3, 4, 5, 6, 65537, 2147483646, 2147483647])
def test_sparse_lift_skips_empty_rows_in_each_block(monkeypatch, q):
    u = np.array([0, 0, 1, 2, 3], np.int64)
    v = np.array([-1, 1, 2, -1, -1], np.int64)
    decoder = matching.CompiledMatchingDecoder(
        dimension=q, num_detectors=4, num_observables=2, edge_u=u, edge_v=v,
        edge_cu=np.ones_like(u), edge_cv=np.where(v < 0, 0, q - 1),
        edge_obs=np.array([[1, q-1], [0, 0], [0, 0], [0, 0], [0, 0]], np.int64),
        # The last edge also keeps qubits on the lift path.
        edge_weight=np.array([1., 1., 1., 1., 0.]))
    assert not decoder._batch
    data = np.zeros((411, 4), np.int64)
    data[[0, 7, 93, 200, 211, 405]] = [
        [q, 0, 0, 0], [-1, 0, 0, 0], [2, 0, -2, 0],
        [0, 0, 0, 1], [-(2**63), 0, 0, 1], [q-1, 0, 0, 0]]
    expected = decoder.decode_shots(data)
    raw = worker._sparse_rows(data)
    rows = raw.offsets, raw.detector_index, raw.value
    original = tuple(a.copy() for a in rows)
    sizes = []
    dense = SparseDetectors.to_dense

    def measure(batch, width):
        sizes.append(batch.num_shots)
        return dense(batch, width)

    monkeypatch.setattr(SparseDetectors, "to_dense", measure)
    monkeypatch.setattr(matching, "_BLOCK_ENTRIES", 100 * 4)
    np.testing.assert_array_equal(decoder.decode_shots_sparse(*rows), expected)
    assert sizes == [3, 2, 11]  # last short block uses the ordinary few-shot reader
    for got, want in zip(rows, original):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("method", ["decode_shots", "_decode_blocks"])
def test_sparse_lift_respects_rebound_dense_method(monkeypatch, method):
    decoder = hand_built("repetition", 3, 7)
    other = hand_built("surface", 3, 7)
    monkeypatch.setattr(decoder, method, getattr(other, method))
    data = np.zeros((100, decoder.num_detectors), np.int64)
    data[0, 0] = 1
    raw = worker._sparse_rows(data)
    with pytest.raises(ValueError, match="detections must have shape"):
        decoder.decode_shots_sparse(raw.offsets, raw.detector_index, raw.value)


def test_sparse_qubits_need_no_dense_rows(monkeypatch):
    decoder = hand_built("repetition", 2, 13)
    # Include a detector that has no edge, past the end of the matching graph.
    decoder.num_detectors += 1
    dense = np.zeros((300, decoder.num_detectors), dtype=np.uint8)
    dense[:, -1] = 1
    dense[1::2, [0, 7, 8, 29]] = 1
    expected = decoder.decode_shots(dense)
    rows = worker._sparse_rows(dense)

    def unexpected(*args, **kwargs):
        pytest.fail("expanded sparse syndromes")

    monkeypatch.setattr(decoder, "decode_shots", unexpected)
    monkeypatch.setattr(SparseDetectors, "to_dense", unexpected)
    monkeypatch.setattr(matching, "_BUILD_SCALE", 0)
    np.testing.assert_array_equal(decoder.decode_shots_sparse(rows.offsets, rows.detector_index, rows.value), expected)


@pytest.mark.parametrize("ptr, idx, val", [
    ([], [], []), ([0, 1], [], []), ([0, 1, 0], [], []), ([0, 1], [-1], [1]),
    ([0, 1], [999], [1]), ([0, 1], [0], []), ([0, 2], [1, 1], [1, 1]),
    ([0, 2], [7, 1], [1, 1]), ([0, 1], [[0]], [1]),
    (0, [], []), ([0, 1], 0, [1]), ([0, 1], [0], 1),
    ([0, 1.5], [0], [1]), ([0, 1], [0.5], [1]), ([0, 1], [0], [1.5]),
    ([0, 2**63 - 1, -2, 1], [0], [1]),
])
def test_bad_sparse_input(ptr, idx, val):
    with pytest.raises(ValueError):
        hand_built("repetition", 2, 5).decode_shots_sparse(ptr, idx, val)


@pytest.mark.parametrize("name", ["union_find", "pymatching"])
def test_single_sparse_defect_uses_one_element_lists(name):
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=3, p=0.08))
    decoder = Decoder.create(name).compile_decoder_for_dem(dem)
    dense = np.zeros((1, dem.num_detectors), dtype=np.int64)
    dense[0, 1] = 1
    expected = decoder.decode_shots(dense)
    assert expected.any()
    rows = ([0, 1], [1], [1])
    np.testing.assert_array_equal(decoder.decode_shots_sparse(*rows), expected)
    with pytest.raises(ValueError, match="1-D"):
        decoder.decode_shots_sparse([0, 1], 1, 1)
    for i in range(3):
        bad = list(rows)
        bad[i] = np.array(rows[i], dtype=object)
        with pytest.raises(ValueError):
            decoder.decode_shots_sparse(*bad)


@pytest.mark.parametrize("name", ["union_find", "pymatching"])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_sparse_input_types_on_nonempty_model(name, q):
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=q, p=0.08))
    decoder = Decoder.create(name).compile_decoder_for_dem(dem)
    dense, _ = dem.compile_sampler(123, dtype="auto").sample(400)
    expected = decoder.decode_shots(dense)
    assert expected.any()
    rows = worker._sparse_rows(dense)
    ptr, idx, val = rows.offsets, rows.detector_index, rows.value
    for args in ((ptr, idx, val), (ptr.tolist(), idx.tolist(), val.tolist()),
                 (ptr.astype(np.int32), idx.astype(np.uint8), val.astype(np.uint8))):
        np.testing.assert_array_equal(decoder.decode_shots_sparse(*args), expected)

    # Boolean values lose the distinction between nonzero residues for q > 2.
    binary = decoder.decode_shots(dense.astype(bool))
    assert binary.any()
    np.testing.assert_array_equal(decoder.decode_shots_sparse(ptr, idx, val.astype(bool)), binary)

    # Shift each value by the largest multiple of q that leaves room for q - 1.
    shift = np.uint64(((2**64 - q) // q) * q)
    np.testing.assert_array_equal(decoder.decode_shots_sparse(ptr, idx, val.astype(np.uint64) + shift), expected)

    floats = [rows.offsets * 1.0, rows.detector_index.astype(np.float32), rows.value.astype(float) - q]
    np.testing.assert_array_equal(decoder.decode_shots_sparse(*floats), expected)
    np.testing.assert_array_equal(decoder.decode_shots_sparse(floats[0], rows.detector_index, rows.value), expected)
    for array in floats:
        first = array[0]
        for bad in (0.5, np.nan, np.inf, -np.inf, float(2**63), -float(2**64)):
            array[0] = bad
            with pytest.raises(ValueError):
                decoder.decode_shots_sparse(*floats)
        array[0] = first


@pytest.mark.parametrize("passes", [1, 4])
@pytest.mark.parametrize("fast", [False, True])
def test_unsigned_values_reduce_before_narrowing(passes, fast):
    decoder = hand_built("surface", 3, 13, fast)
    decoder.matching_passes = passes
    dense = hand_built_faults(decoder, 100, 31) % 3
    rows = worker._sparse_rows(dense)
    # 2**64 - 4 is a multiple of 3. Include a zero residue in a final shot.
    values = np.append(rows.value.astype(np.uint64) + np.uint64(2**64 - 4), np.uint64(2**64 - 1))
    result = decoder.decode_shots_sparse(np.append(rows.offsets, len(values)),
                                         np.append(rows.detector_index, 0), values)
    np.testing.assert_array_equal(result[:-1], decoder.decode_shots(dense))
    assert not result[-1].any()


def test_worker_keeps_matching_on_dense_samples_and_counts_sparse_rows_equally(monkeypatch):
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=2, p=0.04))
    task = worker.WorkerTask("t", 2, dem, "pymatching", (1,))
    state = worker.WorkerState({"t": task}, {})
    compiled = worker._get_compiled("t", state)
    counts = []
    sparse = compiled.decoder.decode_shots_sparse

    def counted(*args):
        counts.append(len(args[0]) - 1)
        return sparse(*args)

    monkeypatch.setattr(compiled.decoder, "decode_shots_sparse", counted)
    compiled.sampler = dem.compile_sampler(31, dtype="auto")
    _, dense = worker.run_batch("t", 513, state)
    assert not counts
    monkeypatch.setattr(compiled.decoder, "prefers_dense_samples", False)
    compiled.sampler = dem.compile_sampler(31, dtype="auto")
    _, other = worker.run_batch("t", 513, state)
    assert len(counts) == 1 and 0 < counts[0] < 513
    assert (other.errors, other.discards, other.sparse_path_shots) == (dense.errors, dense.discards, 0)
