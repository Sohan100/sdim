"""Sparse detector rows are the dense rows of the same seed converted, value for value and in the same order."""

import os
import random
import shutil
import subprocess
import sys

import numpy as np
import pytest

from sdim import _sparse_events
from sdim._backend import _native, _without_native, native_supported_isas
from sdim._poisson_kernel import EventStream
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable, _sparsify

from ._streams import DEM_CHAIN

DIMENSIONS = (2, 3, 5, 7, 65537, 2147483629)


def _model(q, width, mechanisms, seed, most=3, tables=True):
    """
    Mechanisms of one to `most` generators on `width` - 1 detectors and one observable, with tables and dependent
    generators among them. Many share targets and some fire often, so that values cancel.
    """
    rng = random.Random(seed)
    table = PauliTable(2, [(1, 0), (0, 1), (1, 1)], [0.02, 0.03, 0.01])
    out = []
    for i in range(mechanisms):
        n = rng.randint(1, most)
        generators = [{t: rng.randrange(1, q) for t in rng.sample(range(width), rng.randint(1, 4))} for _ in range(n)]
        if n > 2 and rng.random() < 0.3:
            generators[1:3] = [dict(generators[0]), {}]
        if tables and i % 5 == 0:
            out.append(ErrorMechanism(table.probability, (generators * 2)[:2], table=table))
        else:
            out.append(ErrorMechanism(rng.choice((0.001, 0.02, 0.3, 0.9)), generators))
    return DetectorErrorModel(q, width - 1, 1, out)


MODELS = {
    "small": lambda q: _model(q, 9, 24, q % 1000),
    # Lines of one size, which the kernels draw apart, and more than 64 columns to a summary bit.
    "lines": lambda q: _model(q, 5000, 300, 1 + q % 1000, most=1, tables=False),
    "wide": lambda q: _model(q, 300, 200, 2 + q % 1000, most=4),
}


def _ways(dem, seed):
    """The streams of each route: numba's, and with every instruction set both ways to the native rows."""
    with _without_native():
        yield "numba", _sparse_events.SparseEventStream(dem, seed)
    for isa in native_supported_isas():
        for marks in (False, True):
            stream = _sparse_events.SparseEventStream(dem, seed, isa=isa)
            stream._marks = marks
            yield f"{isa}, marks {marks}", stream


def _same(got, det):
    expected = _sparsify(det)
    for name, a, b in zip(expected._fields, got, expected):
        np.testing.assert_array_equal(a, b, err_msg=name)
        assert a.dtype == b.dtype, name


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("q", DIMENSIONS)
def test_event_rows_are_the_dense_rows(q, name):
    dem = MODELS[name](q)
    dtype = np.int64 if q > 1 << 16 else np.uint16 if q > 256 else np.uint8
    calls = [1, 1, 3, 0, 30, 1, 700, 2000, 5, 1]
    dense, obs = EventStream(dem, 11).sample(sum(calls), dtype)
    for _, stream in _ways(dem, 11):
        at = 0
        for shots in calls:
            sparse, got_obs = stream.sample_sparse(shots, dtype)
            _same(sparse, dense[at:at + shots])
            np.testing.assert_array_equal(got_obs, obs[at:at + shots])
            at += shots


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_dense_and_sparse_calls_share_one_stream(q):
    dem = MODELS["wide"](q)
    total = 4000
    dense, obs = EventStream(dem, 3).sample(total, np.int64)
    for _, stream in _ways(dem, 3):
        rng = random.Random(1)
        at = 0
        while at < total:
            shots = min(total - at, rng.choice((1, 2, 31, 200, 900)))
            if rng.random() < 0.5:
                sparse, got_obs = stream.sample_sparse(shots)
                _same(sparse, dense[at:at + shots])
            else:
                det, got_obs = stream.stream.sample(shots, np.int64)
                np.testing.assert_array_equal(det, dense[at:at + shots])
            np.testing.assert_array_equal(got_obs, obs[at:at + shots])
            at += shots


@pytest.mark.parametrize("q", [2, 3])
def test_values_that_cancel_leave_the_row(q):
    # q mechanisms on one detector that fire almost always: the sum is often 0 mod q.
    dem = DetectorErrorModel(q, 2, 0, [ErrorMechanism(0.999999, [{0: 1}]) for _ in range(q)]
                             + [ErrorMechanism(0.999999, [{1: 1}])])
    dense, _ = EventStream(dem, 5).sample(2000, np.int64)
    assert (dense[:, 0] == 0).mean() > 0.2
    for _, stream in _ways(dem, 5):
        sparse, _ = stream.sample_sparse(2000)
        _same(sparse, dense)
        assert (sparse.value != 0).all()


@pytest.mark.parametrize("marks", [False, True])
def test_shots_do_not_depend_on_threads(monkeypatch, marks):
    dem = _model(3, 400, 600, 7)
    with monkeypatch.context() as patch:
        patch.setattr(_sparse_events, "_FEW_SHOTS", 0)
        for threads in (1, 4):
            patch.setattr("sdim._poisson_kernel.thread_count", lambda threads=threads: threads)
            patch.setattr("sdim._poisson_kernel._THREAD_NS", 1)
            stream = _sparse_events.SparseEventStream(dem, 9)
            stream._marks = marks and _native() is not None
            sparse, obs = stream.sample_sparse(20_000)
            if threads == 1:
                first = sparse, obs
    for a, b in zip((*first[0], first[1]), (*sparse, obs)):
        np.testing.assert_array_equal(a, b)


def test_wide_and_dense_rows_take_different_ways():
    if _native() is None:
        pytest.skip("both ways are native")
    wide = DetectorErrorModel(3, 4000, 0, [ErrorMechanism(0.001, [{j: 1}]) for j in range(0, 4000, 40)])
    dense = DetectorErrorModel(3, 8, 0, [ErrorMechanism(0.3, [{j: 1}]) for j in range(8)])
    assert _sparse_events.SparseEventStream(wide, 1)._marks
    assert not _sparse_events.SparseEventStream(dense, 1)._marks


def test_empty_models_and_calls():
    empty = DetectorErrorModel(3, 4, 1, [ErrorMechanism(0.0, [{0: 1}])])
    for _, stream in _ways(empty, 1):
        for shots in (0, 5, 3000):
            sparse, obs = stream.sample_sparse(shots)
            assert sparse.num_shots == shots and not len(sparse.value) and obs.shape == (shots, 1) and not obs.any()
    with pytest.raises(ValueError):
        _sparse_events.SparseEventStream(MODELS["small"](5), 1).sample_sparse(-1)
    with pytest.raises(ValueError):
        _sparse_events.SparseEventStream(MODELS["small"](65537), 1).sample_sparse(1, np.uint16)


@pytest.mark.parametrize("q", (2, 3))
def test_shot_counts_are_integers(q):
    """Any integer type counts shots, and anything else is refused before the stream moves."""
    dem = MODELS["small"](q)
    for kept in (False, True):
        for (_, stream), (_, other) in zip(_ways(dem, 3), _ways(dem, 3)):
            if kept:
                for s in (stream, other):
                    s.sample_sparse(1)
                    s.sample_sparse(1)
            for bad in (1.5, "3", None, np.float64(2)):
                with pytest.raises(TypeError, match="integer"):
                    stream.sample_sparse(bad)
            for count in (np.uint8(3), True, np.int64(5)):
                (got, obs), (want, want_obs) = stream.sample_sparse(count), other.sample_sparse(int(count))
                assert got.num_shots == int(count) and np.array_equal(obs, want_obs)
                for a, b in zip((got.offsets, got.detector_index, got.value), (want.offsets, want.detector_index,
                                                                              want.value)):
                    assert np.array_equal(a, b)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_sampler_rows_are_the_dense_rows(q):
    """`CompiledDemSampler.sample_sparse` against `sample`, on the stream of this run (SDIM_DEM_CHAIN or not)."""
    dem = MODELS["wide"](q)
    for dtype in (None, "auto"):
        kwargs = {} if dtype is None else {"dtype": dtype}
        dense, obs = dem.compile_sampler(4, **kwargs).sample(3000)
        sampler = dem.compile_sampler(4, **kwargs)
        at = 0
        for shots in (1, 20, 600, 2379):
            sparse, got_obs = sampler.sample_sparse(shots)
            _same(sparse, dense[at:at + shots])
            np.testing.assert_array_equal(got_obs, obs[at:at + shots])
            at += shots


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.int64, np.int8, np.bool_])
def test_sparsify_reads_any_width(dtype):
    # Widths around the 64 bytes that the native scanner passes over at once.
    rng = np.random.default_rng(1)
    for width in (0, 1, 7, 64, 133, 511, 512, 513, 1030):
        det = (rng.random((50, width)) < 0.05).astype(dtype)
        _same(_sparse_events.sparsify(det, dtype), det)
        packed = np.packbits(det != 0, axis=1, bitorder="little")
        _same(_sparse_events.sparsify_packed(packed, width, dtype), (det != 0).astype(dtype))


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_short_calls_that_change_dtype_and_start_inside_a_tile(q):
    dem = MODELS["wide"](q)
    for _, stream in _ways(dem, 8):
        size = stream.stream.plan.shots
        other = EventStream(dem, 8)
        # A dense call, short calls inside one tile, calls that cross tiles, and a change of dtype at each.
        stream.stream.sample(3, np.int64)
        other.sample(3, np.int64)
        kinds = [np.int64, np.uint32, np.int32]
        for i, shots in enumerate([1, 1, 2, size, 1, 3, 2 * size + 1, 5, 5, size - 1]):
            sparse, obs = stream.sample_sparse(shots, kinds[i % 3])
            det, want_obs = other.sample(shots, np.int64)
            _same(sparse, det.astype(kinds[i % 3]))
            np.testing.assert_array_equal(obs, want_obs)


def test_dense_rows_of_the_chain_walk_are_made_sparse_without_nonzero(monkeypatch):
    if not DEM_CHAIN or _native() is None:
        pytest.skip("the native route of the chain stream, SDIM_DEM_CHAIN=1")
    dem = MODELS["wide"](3)
    sampler = dem.compile_sampler(4, dtype="auto")

    def refuse(*args):
        raise AssertionError("np.nonzero on the dense rows")

    # Building the walk's plan uses NumPy's nonzero, so it is built first.
    sampler.sample_sparse(1)

    monkeypatch.setattr(np, "nonzero", refuse)
    sampler.sample_sparse(3000)


@pytest.mark.parametrize("q", [2, 3])
def test_decoders_give_the_same_predictions(q):
    decoder_module = pytest.importorskip("shepherd.decoder")
    dem = DetectorErrorModel(q, 6, 1, [ErrorMechanism(0.05, [{i: 1, i + 1: q - 1}]) for i in range(5)]
                             + [ErrorMechanism(0.05, [{0: 1, 6: 1}]), ErrorMechanism(0.05, [{5: 1}])])
    dense, _ = EventStream(dem, 2).sample(500, np.int64)
    sparse, _ = _sparse_events.SparseEventStream(dem, 2).sample_sparse(500)
    union = decoder_module.Decoder.create("union_find").compile_decoder_for_dem(dem)
    np.testing.assert_array_equal(union.decode_shots_sparse(sparse.offsets, sparse.detector_index, sparse.value),
                                  union.decode_shots(dense))
    # The matching decoder reads dense rows: those of the sparse rows give its predictions.
    try:
        matching = decoder_module.Decoder.create("pymatching").compile_decoder_for_dem(dem)
    except ImportError:
        return
    np.testing.assert_array_equal(matching.decode_shots(sparse.to_dense(6)), matching.decode_shots(dense))


_FAILING_NEW = """
#include <cstdio>
#include <cstdlib>
#include <new>
static thread_local long left = 0;
extern "C" void fail_at(long n) { left = n; }
extern "C" long remaining() { return left; }
void* operator new(std::size_t size) {
    if (left > 0 && --left == 0) throw std::bad_alloc();
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
"""

_NO_MEMORY = """
import ctypes, sys
import numpy as np
from sdim.dem import DetectorErrorModel, ErrorMechanism
shim = ctypes.CDLL(sys.argv[1])
shim.fail_at.argtypes, shim.remaining.restype = [ctypes.c_long], ctypes.c_long
q, way = int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(1)
dem = DetectorErrorModel(q, 40, 1, [
    ErrorMechanism(0.05, [{int(t): int(rng.integers(1, q)) for t in rng.choice(41, 2, replace=False)}]) for _ in range(60)])
def stream():
    return dem.compile_sampler(3)._events
def draw(events):
    sparse, obs = events.sparse(300, np.dtype(np.int64), way)
    return *sparse, obs
right = stream()
rows = [draw(right) for _ in range(2)]
failed = 0
for n in range(1, 2000):
    events = stream()
    shim.fail_at(n)
    try:
        got = [draw(events)]
        done = shim.remaining() > 0
    except MemoryError:
        failed += 1
        done, got = False, []
    shim.fail_at(0)
    got += [draw(events) for _ in range(2 - len(got))]
    # The stream has moved on or not when a call fails, but its rows are those of a place in it.
    assert any(all((a == b).all() for a, b in zip(got[-1], own) if a.shape == b.shape) and
               all(a.shape == b.shape for a, b in zip(got[-1], own)) for own in rows)
    if done:
        break
else:
    raise AssertionError("every call failed")
print("failed", failed)
"""


@pytest.mark.parametrize("q", (2, 3, 257))
@pytest.mark.parametrize("way", (1, 2))
def test_a_call_after_one_without_memory(q, way, tmp_path):
    """Each C++ allocation of a call fails in turn, and the next call on the same stream works."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if _native() is None or not sys.platform.startswith("linux") or compiler is None:
        pytest.skip("needs the extension, Linux and a C++ compiler")
    if "san" in os.environ.get("LD_PRELOAD", ""):
        pytest.skip("a sanitizer replaces operator new itself")
    (tmp_path / "new.cpp").write_text(_FAILING_NEW)
    subprocess.run([compiler, "-shared", "-fPIC", "-O1", "-o", str(tmp_path / "new.so"), str(tmp_path / "new.cpp")], check=True)
    done = subprocess.run([sys.executable, "-c", _NO_MEMORY, str(tmp_path / "new.so"), str(q), str(way)], capture_output=True,
                          text=True, timeout=300, env=dict(os.environ, LD_PRELOAD=str(tmp_path / "new.so"), SDIM_DEM_EVENTS="1"))
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    assert int(done.stdout.split()[1]) >= (5 if way == 1 else 1), done.stdout
