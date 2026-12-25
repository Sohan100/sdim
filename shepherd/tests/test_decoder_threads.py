"""Decoding on several threads gives the predictions and the statistics of one thread."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel, ErrorMechanism

import shepherd.decoders._threads as threading_
import shepherd.decoders.pymatching_binarized_qudit_syndromes as matching
import shepherd.decoders.union_find as uf
from shepherd.benchmarking.ler import z_memory_circuit
from shepherd.codes.css import repetition_code, surface_code
from shepherd.decoder import Decoder
from shepherd.decoders._jit import jit_enabled, sdim_native

THREADS = (1, 2, 3, 4, 16)
PRIMES = (2, 3, 5, 7, 65537, 2147483629)


@pytest.fixture(autouse=True)
def _threads_for_every_batch(monkeypatch):
    """Without this, small test batches would decode on the calling thread."""
    monkeypatch.setattr(threading_, "_SECONDS_PER_THREAD", 0.0)
    monkeypatch.setattr(threading_, "_MIN_ENTRIES", 0)


def _model(q, code="surface", distance=5, rounds=3, p=0.04):
    build = surface_code if code == "surface" else repetition_code
    return DetectorErrorModel.from_circuit(z_memory_circuit(build(distance, q), p=p, rounds=rounds))


def _samples(dem, shots, seed=11, dtype="auto"):
    return dem.compile_sampler(seed, dtype=dtype).sample(shots)[0]


def _tied_model():
    """
    Detector 0 reaches the boundary through detector 1 or through detector 2, by paths of equal
    weight of which only the first moves the observable: a shot with detector 0 fired has two
    corrections of least weight with different observables.
    """
    nd = 3
    lines = [{0: 1, 1: 1, nd: 1}, {1: 1}, {0: 1, 2: 1}, {2: 1}]
    return DetectorErrorModel(2, nd, 1, [ErrorMechanism(0.1, [line]) for line in lines])


def _csr(detections, q):
    shots, detector = np.nonzero(detections % q)
    ptr = np.zeros(detections.shape[0] + 1, dtype=np.int64)
    np.cumsum(np.bincount(shots, minlength=detections.shape[0]), out=ptr[1:])
    return ptr, detector.astype(np.int64), detections[shots, detector].astype(np.int64)


def _check(decoder, detections, q):
    expected = decoder.decode_shots(detections)
    rows = _csr(detections, q)
    for threads in THREADS:
        np.testing.assert_array_equal(decoder._decode_shots_threads(detections, threads), expected)
        np.testing.assert_array_equal(decoder._decode_shots_sparse_threads(*rows, threads), expected)


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("name", ["pymatching", "union_find"])
def test_predictions_equal_one_thread(name, q):
    dem = _model(q)
    decoder = Decoder.create(name).compile_decoder_for_dem(dem)
    _check(decoder, _samples(dem, 3000), q)


@pytest.mark.parametrize("name", ["pymatching", "union_find"])
@pytest.mark.parametrize("dtype", ["uint8", "int64", "bool", "fortran", "strided", "narrow_rows"])
def test_detection_layouts(name, dtype):
    dem = _model(2)
    detections = _samples(dem, 2000).astype(np.uint8)
    if dtype == "int64":
        detections = detections.astype(np.int64) + 2 * (np.arange(detections.shape[1]) % 3)
    elif dtype == "bool":
        detections = detections.astype(bool)
    elif dtype == "fortran":
        detections = np.asfortranarray(detections)
    elif dtype == "strided":
        detections = np.repeat(detections, 2, axis=0)[::2]
    elif dtype == "narrow_rows":
        detections = detections + 2 * (np.arange(detections.shape[1], dtype=np.uint8) % 3)
    decoder = Decoder.create(name).compile_decoder_for_dem(dem)
    expected = decoder.decode_shots(detections)
    for threads in (1, 4):
        np.testing.assert_array_equal(decoder._decode_shots_threads(detections, threads), expected)


def test_first_call_of_a_fresh_decoder():
    dem = _model(2, distance=7, rounds=7, p=0.02)
    detections = _samples(dem, 20000)
    expected = Decoder.create("pymatching").compile_decoder_for_dem(dem).decode_shots(detections)
    for threads in (2, 4):
        fresh = Decoder.create("pymatching").compile_decoder_for_dem(dem)
        np.testing.assert_array_equal(fresh._decode_shots_threads(detections, threads), expected)


def test_ties_go_to_pymatching_on_the_calling_thread():
    # Detectors 0 and 1 reach the boundary by edges of equal weight that move different
    # observables, so no shot with one of them fired has a single answer.
    dem = _tied_model()
    decoder = Decoder.create("pymatching").compile_decoder_for_dem(dem)
    detections = np.random.default_rng(0).integers(0, 2, (4000, 3), dtype=np.uint8)
    _check(decoder, detections, 2)


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_union_find_statistics_of_large_clusters(q):
    dem = _model(q, distance=5, rounds=5, p=0.12)
    decoder = Decoder.create("union_find", max_cluster_cells=8).compile_decoder_for_dem(dem)
    detections = _samples(dem, 1500)
    expected = decoder.decode_shots(detections)
    rows, counts = decoder.last_sparse_rows.copy(), (decoder.last_sparse_fill, decoder.last_dense_fallbacks)
    assert rows.any()
    for threads in (1, 4):
        np.testing.assert_array_equal(decoder._decode_shots_threads(detections, threads), expected)
        np.testing.assert_array_equal(decoder.last_sparse_rows, rows)
        assert (decoder.last_sparse_fill, decoder.last_dense_fallbacks) == counts


def test_union_find_failure_names_the_row(monkeypatch):
    dem = _model(2, distance=5, rounds=5, p=0.12)
    decoder = Decoder.create("union_find", max_cluster_cells=8).compile_decoder_for_dem(dem)
    detections = _samples(dem, 1500)
    monkeypatch.setattr(uf, "MAX_SPARSE_NODES", 1)
    monkeypatch.setattr(uf, "DENSE_FALLBACK_MAX_CELLS", 1)
    with pytest.raises(ValueError) as one:
        decoder.decode_shots(detections)
    with pytest.raises(ValueError) as many:
        decoder._decode_shots_threads(detections, 4)
    assert str(one.value) == str(many.value)


@pytest.mark.parametrize("name", ["pymatching", "union_find"])
@pytest.mark.parametrize("shots", [0, 1, 127, 128, 129, 1000, 1500])
def test_small_batches(name, shots):
    dem = _model(2)
    decoder = Decoder.create(name).compile_decoder_for_dem(dem)
    _check(decoder, _samples(dem, shots), 2)


@pytest.mark.parametrize("name", ["pymatching", "union_find"])
def test_threads_argument(name):
    decoder = Decoder.create(name).compile_decoder_for_dem(_model(2))
    detections = np.zeros((10, decoder.num_detectors), dtype=np.uint8)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            decoder._decode_shots_threads(detections, bad)
    for bad in (1.5, True, None):
        with pytest.raises(TypeError):
            decoder._decode_shots_threads(detections, bad)


@pytest.mark.parametrize("name", ["pymatching", "union_find"])
def test_wrong_shape_is_refused(name):
    decoder = Decoder.create(name).compile_decoder_for_dem(_model(2))
    with pytest.raises(ValueError):
        decoder._decode_shots_threads(np.zeros((1000, decoder.num_detectors + 1), dtype=np.uint8), 4)


def test_one_decoder_from_several_threads():
    import threading

    dem = _model(2, distance=7, rounds=7, p=0.02)
    detections = _samples(dem, 5000)
    decoder = Decoder.create("pymatching").compile_decoder_for_dem(dem)
    expected = decoder.decode_shots(detections)
    found = [None] * 4

    def run(i):
        found[i] = decoder._decode_shots_threads(detections, 2)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for predictions in found:
        np.testing.assert_array_equal(predictions, expected)


def test_threads_really_run_and_ties_reach_pymatching(monkeypatch):
    """The threaded path is the one that decodes here, and its leftover shots are decoded after it."""
    if not hasattr(sdim_native(), "decode_match") or not jit_enabled():
        pytest.skip("the matcher that runs on the threads needs sdim's native module and numba's JIT")
    dem = _tied_model()
    decoder = Decoder.create("pymatching").compile_decoder_for_dem(dem)
    detections = np.random.default_rng(0).integers(0, 2, (4000, 3), dtype=np.uint8)
    chunks, leftovers = [], []
    run, packed = threading_._run, decoder._predict_packed

    def counted_run(chunk, bounds, threads):
        chunks.append(len(bounds))
        return run(chunk, bounds, threads)

    def counted_packed(rows):
        leftovers.append(len(rows))
        return packed(rows)

    monkeypatch.setattr(matching, "_BUILD_SCALE", 0)   # the tables are made however fast the decoding is
    monkeypatch.setattr(threading_, "_run", counted_run)
    monkeypatch.setattr(decoder, "_predict_packed", counted_packed)
    expected = decoder.decode_shots(detections)
    np.testing.assert_array_equal(decoder._decode_shots_threads(detections, 4), expected)
    assert chunks and chunks[-1] > 1
    assert leftovers and leftovers[-1] > 0


@pytest.mark.parametrize("rounds", [1, 2, 3])       # 40, 60 and 80 detectors: with and without whole words
@pytest.mark.parametrize("offset", [0, 1, 7])
def test_the_matcher_gets_aligned_words(monkeypatch, offset, rounds):
    native = sdim_native()
    if not hasattr(native, "decode_match") or not jit_enabled():
        pytest.skip("the matcher that runs on the threads needs sdim's native module and numba's JIT")
    dem = _model(2, rounds=rounds)
    decoder = Decoder.create("pymatching").compile_decoder_for_dem(dem)
    rows = _samples(dem, 3000).astype(np.uint8)
    buffer = np.zeros(rows.size + 16, dtype=np.uint8)
    start = -buffer.ctypes.data % 8 + offset
    detections = buffer[start:start + rows.size].reshape(rows.shape)
    detections[...] = rows
    expected = decoder.decode_shots(rows)
    aligned = []

    def match(near, words, *rest):
        aligned.append(words.flags.aligned and words.flags.c_contiguous)
        return native.decode_match(near, words, *rest)

    monkeypatch.setattr(threading_, "sdim_native", lambda: SimpleNamespace(decode_match=match))
    np.testing.assert_array_equal(decoder._decode_shots_threads(detections, 4), expected)
    assert len(aligned) > 1 and all(aligned)
    np.testing.assert_array_equal(detections, rows)


def test_a_big_endian_host_does_not_use_the_words(monkeypatch):
    dem = _model(2)
    detections = _samples(dem, 2000).astype(np.uint8)
    expected = Decoder.create("pymatching").compile_decoder_for_dem(dem).decode_shots(detections)
    monkeypatch.setattr(np, "little_endian", False)
    monkeypatch.setattr(threading_, "_run", lambda *a: pytest.fail("the matcher assumes little-endian words"))
    decoder = Decoder.create("pymatching").compile_decoder_for_dem(dem)
    np.testing.assert_array_equal(decoder._decode_shots_threads(detections, 4), expected)


def test_small_batches_are_left_to_the_plain_call(monkeypatch):
    monkeypatch.setattr(threading_, "_MIN_ENTRIES", 1 << 20)
    monkeypatch.setattr(threading_, "_run", lambda *a: pytest.fail("threads for a small batch"))
    for name in ("pymatching", "union_find"):
        dem = _model(2)
        decoder = Decoder.create(name).compile_decoder_for_dem(dem)
        _check(decoder, _samples(dem, 2000), 2)


def test_the_number_of_threads_is_capped(monkeypatch):
    monkeypatch.setattr(threading_, "_cores", lambda: 4)
    assert [threading_.check_threads(t) for t in (1, 16, 17, 10**6)] == [1, 16, 16, 16]
    monkeypatch.setattr(threading_, "_cores", lambda: 64)
    assert [threading_.check_threads(t) for t in (17, 64, 10**6)] == [17, 64, 64]

    monkeypatch.setattr(threading_, "_cores", lambda: 4)
    asked = []
    run = threading_._run

    def counted_run(chunk, bounds, threads):
        asked.append(threads)
        return run(chunk, bounds, threads)

    monkeypatch.setattr(threading_, "_run", counted_run)
    dem = _model(2)
    detections = _samples(dem, 20000)
    for name in ("pymatching", "union_find"):
        decoder = Decoder.create(name).compile_decoder_for_dem(dem)
        np.testing.assert_array_equal(
            decoder._decode_shots_threads(detections, 10**6), decoder.decode_shots(detections))
    assert all(threads <= 16 for threads in asked)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_shots_left_to_pymatching_are_not_held_twice(sparse, monkeypatch):
    """
    Every shot here has two corrections of least weight, so all are left to PyMatching. Their
    bit-packed rows take 30 MB, and the chunks used to keep them and join them into a second copy.
    """
    if not hasattr(sdim_native(), "decode_match") or not jit_enabled():
        pytest.skip("the matcher that runs on the threads needs sdim's native module and numba's JIT")
    import tracemalloc

    copies, shots = 800, 100_000
    lines = []
    for k in range(copies):
        a, b, c = 3 * k, 3 * k + 1, 3 * k + 2
        lines += [{a: 1, b: 1, 3 * copies: 1}, {b: 1}, {a: 1, c: 1}, {c: 1}]
    dem = DetectorErrorModel(2, 3 * copies, 1, [ErrorMechanism(0.1, [line]) for line in lines])
    decoder = Decoder.create("pymatching").compile_decoder_for_dem(dem)
    if sparse:
        arguments = (np.arange(shots + 1), np.zeros(shots, dtype=np.int64), np.ones(shots, dtype=np.int64))
        call, plain = decoder._decode_shots_sparse_threads, decoder.decode_shots_sparse
    else:
        detections = np.zeros((shots, 3 * copies), dtype=np.uint8)
        detections[:, 0] = 1
        arguments = (detections,)
        call, plain = decoder._decode_shots_threads, decoder.decode_shots
    expected = plain(*arguments)
    small = tuple(a[:2001] if sparse and i == 0 else a[:2000] for i, a in enumerate(arguments))
    call(*small, 4)                                      # tables and imports before the measure

    left = []
    predict = decoder._predict_packed
    monkeypatch.setattr(decoder, "_predict_packed", lambda rows: left.append(len(rows)) or predict(rows))
    monkeypatch.setattr(threading_, "_MAX_CHUNK_ENTRIES", 1 << 20)
    tracemalloc.start()
    try:
        got = call(*arguments, 4)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(got, expected)
    assert sum(left) > shots // 2                        # the leftover path is the one measured
    assert peak < 24 << 20, f"{peak / 2 ** 20:.0f} MB"
