"""
The GPU code without a GPU: the driver of tests/gpu/driver.cpp runs the kernels on the CPU.

Each test of rows runs twice, with the kernels compiled as C++ and with the PTX that sdim ships, which tests/gpu/ptx_to_c.py
turns into C. What is left for a real GPU is its own compiler and its memory. benchmarks/gpu/perlmutter.sh looks at those.
"""

import copy
import dis
import gc
import importlib.util
import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import threading
from contextlib import closing, nullcontext
from pathlib import Path

import numpy as np
import pytest

from sdim import Circuit, Program, _gpu, _gpu_events, _gpu_results
from sdim import _frame_forward as forward
from sdim import _measurement_records as measurement_records
from sdim import _poisson_plan as rules
from sdim._backend import _without_native
from sdim._frame_forward import ForwardShots, plan_of
from sdim._gpu_decode import CountArgs, DecodeArgs, GatherArgs, PrimeDecodeArgs, PrimeEventsArgs, SelectArgs
from sdim._gpu_decode import _observable_detectors, _PrimeUnionFind, _UnionFind
from sdim._gpu_events import EventArgs, EventTiles, GpuEventStream
from sdim._gpu_frames import GpuFrameStream, frame_plan, with_rounds
from sdim._gpu_records import _MOVES, GpuDenseStream, GpuRecordStream, RecordArgs, dense_plan, fold, record_plan
from sdim._gpu_results import ResultArgs
from sdim._poisson_build import build_plan
from sdim._poisson_kernel import EventStream
from sdim._poisson_rates import ONCE
from sdim.dem import DetectorErrorModel, ErrorMechanism, _stream_key

from .gpu.ptx_to_c import translate
from .test_frame_draws import random_circuit
from .test_frame_forward import surface_like
from .test_event_sampler import _random_model
from .test_signals import SIGNAL, _at_line
from .testdata import make_event_vectors as vectors

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("events", "frames", "records", "results", "decode")
CXX = shutil.which("g++") or shutil.which("clang++")
CASES = json.loads(vectors.PATH.read_text(encoding="utf-8"))
needs_compiler = pytest.mark.skipif(CXX is None or not sys.platform.startswith("linux"), reason="needs g++ or clang++ on Linux")


@pytest.fixture(scope="session")
def libraries(tmp_path_factory):
    """The stand-in driver with the kernels from both sources."""
    at = tmp_path_factory.mktemp("gpu")
    for module in MODULES:
        (at / f"{module}.c").write_text(translate((ROOT / f"sdim/_gpu_ptx/{module}.ptx").read_text(encoding="ascii")))
    flags = [*os.environ.get("SDIM_TEST_GPU_FLAGS", "-O1").split(), "-fPIC", "-pthread"]
    made = {}
    for name, sources in {"source": [ROOT / f"native/src/gpu/{m}.cpp" for m in MODULES], "ptx": [f"{m}.c" for m in MODULES]}.items():
        objects = []
        for source in (*sources, ROOT / "tests/gpu/driver.cpp"):
            objects.append(at / f"{name}-{Path(source).stem}.o")
            language = ["-x", "c", "-Wno-overflow"] if str(source).endswith(".c") else ["-x", "c++", "-std=c++20"]
            subprocess.run([CXX, *flags, *language, "-c", at / source, "-o", objects[-1]], check=True)
        made[name] = str(at / f"lib{name}.so")
        subprocess.run([CXX, *flags, "-shared", *objects, "-o", made[name], "-ldl"], check=True)
    return made


@pytest.fixture(params=["source", "ptx"])
def gpu(request, libraries, monkeypatch):
    """GPU 0 of the stand-in driver, which must have everything back at the end."""
    use(monkeypatch, libraries[request.param])
    device = _gpu.device()
    held = device.driver.library.sdim_test_held
    before = held()
    yield device
    assert held() == before


@pytest.fixture
def driver(libraries, monkeypatch):
    """The stand-in driver, not asked for anything yet."""
    use(monkeypatch, libraries["source"])
    return monkeypatch


def use(monkeypatch, library):
    for name in ("ORDER", "THREADS", "MEMORY", "COUNT", "FAIL"):
        monkeypatch.delenv(f"SDIM_TEST_GPU_{name}", raising=False)
    monkeypatch.setattr(_gpu, "_LIBRARIES", (library,))
    monkeypatch.setattr(_gpu, "_found", None)
    monkeypatch.setattr(_gpu, "_process", None)


def on_gpu(dem, seed, device, stream=rules.DEM_STREAM):
    return EventTiles(build_plan(dem), _stream_key(seed), stream, device)


class _BoundaryDecoder:
    """Two marked boundary edges. Either endpoint alone changes the prediction."""

    dimension = 2
    num_detectors = 9
    num_observables = 1
    _weighting = None
    _edge_ptr = np.array([0, 1, 2], np.int64)
    _edge_det = np.array([0, 8], np.int64)
    _edge_coef = np.ones(2, np.int64)
    _edge_obs = np.ones((2, 1), np.int64)

    def __init__(self):
        self.retried = []

    def decode_shots(self, detectors):
        assert detectors.dtype == np.uint8 and detectors.shape[1] == 9
        self.retried.append(detectors.copy())
        return (detectors[:, :1] ^ detectors[:, 8:]).astype(np.int64)


@needs_compiler
@pytest.mark.parametrize("prune", [False, True])
def test_union_find_retries_the_original_rows(gpu, monkeypatch, prune):
    """Start within a tile, close the producer and decode over several pieces with a short last piece."""
    model = DetectorErrorModel(2, 9, 1, [ErrorMechanism(0.42, [{i: 1}]) for i in (0, 2, 5, 8, 9)])
    cpu = _BoundaryDecoder()
    tile = rules.tile_shots(10, 2)
    monkeypatch.setattr("sdim._gpu_decode._PIECE_BYTES", tile * (17 if prune else 15))
    with closing(GpuEventStream(model, 734, gpu)) as stream:
        stream.on_gpu(3).close()
        rows = stream.on_gpu(2 * tile + 13)
    with closing(rows), closing(_UnionFind(cpu, gpu, capacity=1, prune=prune)) as decoder:
        packed = rows.to_host()
        bits = np.unpackbits(packed, axis=1, count=9, bitorder="little")
        expected = (bits[:, :1] ^ bits[:, 8:]).astype(np.int64)
        overflow = (bits[:, [0, 8]] if prune else bits).sum(axis=1) > 1
        assert overflow.any() and not overflow.all()
        # Omitted detectors must still reach the CPU on a retry.
        assert bits[overflow, 2].any() and bits[overflow, 5].any()
        for _ in range(2):
            cpu.retried.clear()
            result = decoder.decode(rows)
            assert result.dtype == np.int64 and result.shape == expected.shape
            np.testing.assert_array_equal(result, expected)
            assert decoder.last_retries == np.count_nonzero(overflow)
            np.testing.assert_array_equal(np.concatenate(cpu.retried), bits[overflow])
            np.testing.assert_array_equal(rows.to_host(), packed)
            result.fill(-1)
        assert decoder._work.count == tile
        decoder.close()
        with pytest.raises(ValueError, match="closed"):
            decoder.decode(rows)


@needs_compiler
def test_union_find_owns_a_call_until_its_stream_is_idle(gpu, monkeypatch):
    model = DetectorErrorModel(2, 9, 1, [])
    with (closing(GpuEventStream(model, 17, gpu)) as stream, closing(_UnionFind(_BoundaryDecoder(), gpu)) as decoder,
          closing(stream.on_gpu(0)) as empty, closing(stream.on_gpu(5)) as rows):
        assert decoder.decode(empty).shape == (0, 1)
        launch = _gpu.launch

        def stop(*args):
            launch(*args)
            for call in (rows.close, decoder.close, lambda: decoder.decode(rows), rows.to_host):
                with pytest.raises(RuntimeError, match="in the middle of another call"):
                    call()
            raise KeyboardInterrupt

        with monkeypatch.context() as context:
            context.setattr(_gpu, "launch", stop)
            with pytest.raises(KeyboardInterrupt):
                decoder.decode(rows)
        assert not gpu.driver.library.sdim_test_queued()
        np.testing.assert_array_equal(decoder.decode(rows), np.zeros((5, 1), np.int64))
        for obj in (decoder, rows):
            with pytest.raises(TypeError):
                copy.copy(obj)
        rows.close()
        with pytest.raises(ValueError, match="given back"):
            decoder.decode(rows)


@needs_compiler
def test_union_find_checks_layout_before_use(gpu, monkeypatch):
    # Both shapes occupy two packed bytes, but the ninth detector is an observable in the other model.
    with (closing(GpuEventStream(DetectorErrorModel(2, 8, 2, []), 7, gpu)) as stream,
          closing(_UnionFind(_BoundaryDecoder(), gpu)) as decoder, closing(stream.on_gpu(2)) as rows):
        with pytest.raises(ValueError, match="layout"):
            decoder.decode(rows)
        with pytest.raises(AttributeError):
            rows.shape = (2, 2)
        with monkeypatch.context() as context:
            context.setattr(_gpu, "_process", -1)
            context.setattr(decoder, "_lock", object())
            context.setattr(rows, "_lock", object())
            for call in (decoder.close, lambda: decoder.decode(rows), rows.close, rows.to_host,
                         lambda: rows.__cuda_array_interface__):
                with pytest.raises(_gpu.GpuError, match="forked"):
                    call()


def test_union_find_components_with_an_observable():
    # Two branches meet at detector 6. The boundary at 5 does not connect 5 to boundary 2.
    ptr = np.array([0, 2, 4, 6, 7, 9, 10, 12])
    ends = np.array([0, 6, 6, 3, 7, 3, 2, 2, 1, 5, 5, 4])
    obs = np.array([[0], [0], [1], [1], [0], [0], [0]])
    marked = _observable_detectors(9, ptr, ends, obs)
    np.testing.assert_array_equal(np.flatnonzero(marked), [0, 1, 2, 3, 6, 7])
    assert not _observable_detectors(9, ptr, ends, np.zeros_like(obs)).any()


def test_union_find_validates_graph_and_capacity_without_a_device():
    for capacity in (0, 3, 4097, 8192):
        with pytest.raises(ValueError, match="capacity"):
            _UnionFind(_BoundaryDecoder(), capacity=capacity)
    for field, value in (("dimension", 3), ("num_observables", 2), ("num_detectors", 16385),
                         ("_weighting", ()), ("_edge_coef", np.array([1, 2], np.int64)),
                         ("_edge_det", np.array([0, 9], np.int64)), ("_edge_ptr", np.array([0, 2, 1], np.int64))):
        cpu = _BoundaryDecoder()
        setattr(cpu, field, value)
        with pytest.raises(ValueError):
            _UnionFind(cpu)


@needs_compiler
@pytest.mark.parametrize("capacity", [4, 16])
def test_union_find_packed_predictions_and_gather(gpu, monkeypatch, capacity):
    """The binary prediction certificate and CPU handoff, including arbitrary item order and partial bytes."""
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "134")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    # The chain 0–1–2–3 has one marked edge, 0–1. Fired 0,1 alone predict 1. Adding 3 eventually
    # reopens that pair into an unsolved odd component, which contributes 0. Parallel edges at 4,5
    # disagree. Detector 6 has one boundary, 7 has conflicting boundaries and 8 has two agreeing ones.
    marked = 1 << 15
    begin = np.array([0, 1, 3, 5, 6, 8, 10, 11, 13, 15], np.uint32)
    adjacent = np.array([marked + 2, marked + 1, 3, 2, 4, 3, marked + 6, 6, marked + 5, 5,
                         marked, 0, marked, marked, marked], np.uint16)
    fired = np.array([0, 3, 11, 15, 48, 64, 128, 256, 257, 259, 271], np.uint16)
    expected = np.array([0, 1, 0, 1, 2, 1, 2, 1, 1, 0, 0], np.uint8)
    if capacity == 4:
        # Overflow from growth at fired 0,8 and from five initial defects at fired 0,1,2,3,8.
        expected[[8, 10]] = 3
    # Start a byte off alignment and set the observable and every padding bit.
    rows = np.tile(np.column_stack([fired & 255, (fired >> 8) | 254]).astype(np.uint8), (25, 1))
    shots = len(rows)
    pick = np.array([shots - 1, 4, 6, 4, 8], np.uint32)
    with gpu.current():
        memory = _gpu.Memory(gpu)
        try:
            stream = memory.stream()
            at = memory.copy_of(np.concatenate(([np.uint8(0)], rows.ravel()))) + 1
            decode = DecodeArgs(shots, at, 2, 9, memory.copy_of(begin), memory.copy_of(adjacent), capacity,
                                memory.room(4 * shots * (capacity + 1)), memory.room(4 * shots * capacity), memory.room(shots))
            gather = GatherArgs(2 * len(pick), at, 2, memory.copy_of(pick), memory.room(2 * len(pick)))
            answer = memory.pinned(shots)
            packed = memory.pinned(gather.items)
            _gpu.launch(gpu, gpu.kernel("decode", "sdim_union_find"), decode, stream)
            _gpu.launch(gpu, gpu.kernel("decode", "sdim_gather_rows"), gather, stream)
            gpu.driver.cuMemcpyDtoHAsync_v2(answer.ctypes.data, decode.answer, shots, stream)
            gpu.driver.cuMemcpyDtoHAsync_v2(packed.ctypes.data, gather.packed, gather.items, stream)
            gpu.driver.cuStreamSynchronize(stream)
            np.testing.assert_array_equal(answer, np.tile(expected, 25))
            np.testing.assert_array_equal(packed.reshape(-1, 2), rows[pick])
        finally:
            memory.close()


class _PrimeDecoder:
    """Return the last detector on a retry so losing a pruned column is observable."""

    num_observables = 1
    _weighting = None

    def __init__(self, q, n, edges):
        self.dimension, self.num_detectors = q, n
        self._edge_ptr = np.cumsum([0] + [len(ends) for ends, _, _ in edges], dtype=np.int64)
        self._edge_det = np.array([t for ends, _, _ in edges for t in ends], np.int64)
        self._edge_coef = np.array([c for _, coefs, _ in edges for c in coefs], np.int64)
        self._edge_obs = np.array([label for _, _, label in edges], np.int64).reshape(-1, 1)
        self.retried = []

    def decode_shots(self, detectors):
        assert detectors.flags.owndata and detectors.flags.aligned
        self.retried.append(detectors)
        return detectors[:, -1:].astype(np.int64)


def _check_prime_rows(gpu, cpu, values, expected, *, capacity=8, retries=()):
    q, n = cpu.dimension, cpu.num_detectors
    packed = np.full((len(values), n + 1), q - 1, dtype=f"<u{rules.value_bytes(q)}")
    packed[:, :n] = np.asarray(values).reshape(len(values), n)
    # Start one byte off alignment. The final column is always a nonzero observable.
    with gpu.current():
        memory = _gpu.Memory(gpu)
        at = memory.copy_of(np.concatenate(([np.uint8(0)], packed.view(np.uint8).ravel()))) + 1
        rows = _gpu_results.GpuRows(gpu, memory, at, packed.shape, packed.dtype, (q, n, 1))
    with closing(rows), closing(_PrimeUnionFind(cpu, gpu, capacity=capacity, prune=True)) as decoder:
        for _ in range(2):
            cpu.retried.clear()
            result = decoder.decode(rows)
            assert result.dtype == np.int64 and result.shape == (len(values), 1)
            np.testing.assert_array_equal(result[:, 0], expected)
            assert decoder.last_retries == len(retries)
            if retries:
                np.testing.assert_array_equal(np.concatenate(cpu.retried), packed[list(retries), :n])
            else:
                assert not cpu.retried
            np.testing.assert_array_equal(rows.to_host(), packed)
            result.fill(-1)


@needs_compiler
@pytest.mark.parametrize("q", [3, 5, 257, 4093, 4099, 65537, 2147483647])
def test_prime_union_find_signs_and_products(gpu, monkeypatch, q):
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "134")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    # The charges alternate in sign. Both end boundaries have the same normalized label.
    cpu = _PrimeDecoder(q, 3, [((0, 1), (1, 1), 0), ((1, 2), (1, 1), 0),
                               ((0,), (1,), 1), ((2,), (1,), 1)])
    rows = [(q - 1, 0, 0), (0, 1, 0), (1, 1, 0), (q - 1, 2, q - 1), (0, 0, 0)]
    _check_prime_rows(gpu, cpu, rows, [(a - b + c) % q for a, b, c in rows])
    # The closed pair admits just (2t,t), contributing 4t. The largest prime
    # overflows even 64 bits if the three factors are multiplied before reduction.
    cpu = _PrimeDecoder(q, 3, [((0, 1), (2, 1), 4 % q), ((2,), (q - 1,), 1)])
    rows = [(2 * (q - 2) % q, q - 2, 0), (1, 0, 1), (0, 0, q - 1)]
    _check_prime_rows(gpu, cpu, rows, [(-8) % q, q - 1, 1])


@needs_compiler
@pytest.mark.parametrize("q", [3, 5, 257, 65537])
@pytest.mark.parametrize("reason", ["gain", "label", "walls", "capacity", "unreduced"])
def test_prime_union_find_retries_only_the_affected_row(gpu, q, reason):
    # The neutral pairs stop before either wall. Firing all three gives
    # nonzero charge 4, so every wall and all three links eventually grow.
    cpu = _PrimeDecoder(q, 4, [
        ((0, 1), (1, q - 1), 1), ((1, 2), (1, q - 1), 0),
        ((0, 2), (1, 1 if reason == "gain" else q - 1), 2 if reason == "label" else 1),
        ((0,), (1,), 1), ((2,), (1,), int(reason == "walls")), ((3,), (1,), 0)])
    bad = (q, 0, 0, q - 1) if reason == "unreduced" else (1, 1, 2, q - 1)
    rows, expected = [(0, 0, 0, 1), bad], [0, q - 1]
    if reason not in ("gain", "label"):
        # With a consistent cycle both neutral pairs are independent of the spanning tree.
        rows.extend([(1, q - 1, 0, 1), (0, 1, q - 1, 1)])
        expected.extend([1, 0])
    _check_prime_rows(gpu, cpu, rows, expected, capacity=2 if reason == "capacity" else 8, retries=(1,))


@needs_compiler
@pytest.mark.parametrize("q", [3, 65537])
def test_prime_union_find_empty_rows_and_graph(gpu, q):
    _check_prime_rows(gpu, _PrimeDecoder(q, 0, []), [(), ()], [0, 0])
    _check_prime_rows(gpu, _PrimeDecoder(q, 1, [((0,), (1,), 1)]), [], [])


def test_prime_union_find_checks_before_upload():
    for q in (2, 4, 1 << 31):
        with pytest.raises(ValueError):
            _PrimeUnionFind(_PrimeDecoder(q, 1, [((0,), (1,), 1)]))
    for edge in (((0,), (0,), 0), ((0,), (3,), 1), ((0,), (1,), 3), ((0, 0), (1, 2), 1)):
        with pytest.raises(ValueError):
            _PrimeUnionFind(_PrimeDecoder(3, 1, [edge]))


def test_prime_union_find_rejects_excess_capacity_before_normalization(monkeypatch):
    # 4096 * (65536 + 1) exceeds the dense fallback bound.
    cpu = _PrimeDecoder(3, 1, [])
    edges = 1 << 16
    cpu._edge_ptr = np.arange(edges + 1, dtype=np.int64)
    cpu._edge_det = np.zeros(edges, np.int64)
    cpu._edge_coef = np.ones(edges, np.int64)
    cpu._edge_obs = np.zeros((edges, 1), np.int64)
    monkeypatch.setattr("sdim._gpu_prime._prime_labels", lambda *args: pytest.fail("normalized a refused graph"))
    with pytest.raises(ValueError, match="dense fallback"):
        _PrimeUnionFind(cpu, capacity=4096)


class _CountDecoder(_PrimeDecoder):
    """Only the two outer detectors contribute. Detector 2 is unobserved."""

    def __init__(self, q, n):
        super().__init__(q, n, [((0,), (1,), 1), ((2,), (1,), 0), ((n - 1,), (1,), 1)])

    def decode_shots(self, detectors):
        self.retried.append(detectors)
        return detectors[:, [0, -1]].sum(axis=1, dtype=np.int64)[:, None] % self.dimension

    def _decode_gpu_retries(self, detectors, *, threads):
        assert threads == 3
        return self.decode_shots(detectors)


@needs_compiler
@pytest.mark.parametrize("q,n,prune,threads", [(2, 7, False, 1), (2, 8, True, 3), (2, 9, True, 1),
                                               (3, 9, False, 3), (3, 9, True, 1),
                                               (257, 8, True, 3), (65537, 9, True, 3)])
def test_union_find_counts_direct_and_retried_errors(gpu, monkeypatch, q, n, prune, threads):
    # The first two sources shift both the prediction and the observable. The last changes only the observable.
    model = DetectorErrorModel(q, n, 1, [
        ErrorMechanism(0.41, [{0: q - 1, n: q - 1}]), ErrorMechanism(0.38, [{n - 1: 1, n: 1}]),
        ErrorMechanism(0.43, [{2: q - 1}]), ErrorMechanism(0.16, [{n: q - 1}])])
    cpu = _CountDecoder(q, n)
    cls = _UnionFind if q == 2 else _PrimeUnionFind
    with (closing(GpuEventStream(model, 334, gpu)) as stream, closing(GpuEventStream(model, 334, gpu)) as twin,
          closing(cls(cpu, gpu, capacity=1, prune=prune, retry_threads=threads)) as decoder):
        stream.tiles.piece_tiles = 1
        tile = stream.tiles.plan.shots
        for shots in (0, 31, 1, 32, 33, 2 * tile + 13, 0, 7):
            det, obs = twin.sample(shots)
            wrong = (det[:, 0] + det[:, -1]) % q != obs[:, 0]
            retry = np.count_nonzero(det[:, [0, -1]] if prune else det, axis=1) > 1
            cpu.retried.clear()
            if shots > tile:
                assert wrong[retry].any() and wrong[~retry].any() and det[retry, 2].any()
                # A stopped retry must leave the stream on the same row, even across pieces.
                def stop(rows):
                    with pytest.raises(RuntimeError):
                        decoder._count_errors(stream, 0)
                    raise KeyboardInterrupt

                with monkeypatch.context() as patch:
                    patch.setattr(cpu, "decode_shots", stop)
                    with pytest.raises(KeyboardInterrupt):
                        decoder._count_errors(stream, shots)
                assert stream._next == twin._next - shots and not gpu.driver.library.sdim_test_queued()
            assert decoder._count_errors(stream, np.int64(shots)) == (int(wrong.sum()), shots)
            assert decoder.last_retries == int(retry.sum()) and stream._next == twin._next
            if retry.any():
                np.testing.assert_array_equal(np.concatenate(cpu.retried), det[retry])
            else:
                assert not cpu.retried
        np.testing.assert_array_equal(stream.packed(37), twin.packed(37))


@needs_compiler
@pytest.mark.parametrize("q", [2, 65537])
def test_union_find_counts_without_detectors(gpu, q):
    cls = _UnionFind if q == 2 else _PrimeUnionFind
    cpu = _PrimeDecoder(q, 0, [])
    with closing(cls(cpu, gpu, capacity=1)) as decoder:
        for noise in ([], [ErrorMechanism(0.43, [{0: q - 1}])]):
            model = DetectorErrorModel(q, 0, 1, noise)
            with (closing(GpuEventStream(model, 7, gpu)) as stream, closing(GpuEventStream(model, 7, gpu)) as twin):
                for shots in (0, 1, 97):
                    decoder.last_retries = 17
                    expected = np.count_nonzero(twin.sample(shots)[1])
                    assert decoder._count_errors(stream, shots) == (expected, shots)
                    assert stream._next == twin._next and decoder.last_retries == 0 and not cpu.retried


def test_event_stream_rejects_a_mismatched_plan_before_upload(monkeypatch):
    monkeypatch.setattr(_gpu, "device", lambda: pytest.fail("looked for a device"))
    # Equal row byte counts do not imply equal detector layouts or dimensions.
    for q, other, n in ((2, 2, 9), (3, 5, 8)):
        model = DetectorErrorModel(q, 8, 1, [])
        wrong = build_plan(DetectorErrorModel(other, n, 1, []))
        with pytest.raises(ValueError, match="plan"):
            GpuEventStream(model, 7, plan=wrong)
    model = DetectorErrorModel(2, 8, 1, [ErrorMechanism(0.4, [{0: 1}])])
    plan = build_plan(model)
    for shots in (0, plan.shots + 1):
        with pytest.raises(ValueError, match="plan"):
            GpuEventStream(model, 7, plan=plan._replace(shots=shots))
    with pytest.raises(ValueError, match="plan"):
        GpuEventStream(DetectorErrorModel(1, 8, 1, []), 7, plan=plan._replace(dimension=1))


@needs_compiler
def test_union_find_count_then_copy_after_a_failed_allocation(gpu, monkeypatch):
    model = DetectorErrorModel(2, 9, 1, [ErrorMechanism(0.4, [{0: 1, 9: 1}])])
    plan = build_plan(model)
    shots = 3 * plan.shots
    expected = EventStream(model, 71).tiles(3, 1)

    def fail(memory, size):
        raise _gpu.GpuMemoryError("no pinned space")

    with (closing(GpuEventStream(model, 71, gpu, plan=plan)) as stream,
          closing(_UnionFind(_BoundaryDecoder(), gpu, capacity=1)) as decoder):
        # Even the smallest decoder workspace needs a place for the counts.
        with monkeypatch.context() as patch:
            patch.setattr(_gpu.Memory, "pinned", fail)
            with pytest.raises(_gpu.GpuMemoryError, match="no pinned space"):
                decoder._count_errors(stream, 1)
        assert stream._next == 0 and not gpu.driver.library.sdim_test_queued()
        assert decoder._count_errors(stream, shots) == (0, shots)
        assert all(piece.host is None for piece in stream.tiles._pieces[2])
        # Copying a few rows now needs space for one tile, regardless of the earlier draw.
        with monkeypatch.context() as patch:
            patch.setattr(_gpu.Memory, "pinned", fail)
            with pytest.raises(_gpu.GpuMemoryError, match="no pinned space"):
                stream.packed(13)
        assert stream._next == shots and stream.tiles._pieces is None
        np.testing.assert_array_equal(stream.packed(13), expected[:13])
        held = stream.tiles._pieces
        assert held[0] == 1 and all(piece.host is not None for piece in held[2])
        with closing(stream.on_gpu(17)) as rows:
            np.testing.assert_array_equal(rows.to_host(), expected[13:30])
        assert stream.tiles._pieces is held and stream._next == shots + 30


@needs_compiler
@pytest.mark.parametrize("case", CASES, ids=lambda case: f"{case['model']}-{case['q']}")
@pytest.mark.parametrize("order", ["0", "5"])
def test_a_gpu_gives_the_stored_rows(gpu, case, order, monkeypatch):
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", order)
    model, seed, first, shots = vectors.MODELS[case["model"]]
    drawn = on_gpu(model(case["q"]), seed, gpu)
    size = drawn.plan.shots
    begin = first // size
    rows = drawn.tiles(begin, -(-(first + shots) // size) - begin)
    drawn.close()
    if case["q"] == 2:
        rows = np.unpackbits(rows, axis=1, count=drawn.plan.width, bitorder="little")
    first -= begin * size
    assert vectors.digest(rows[first:first + shots]) == case["sha256"]


@needs_compiler
@pytest.mark.parametrize("q", [2, 3, 4, 5, 6, 127, 131, 251, 256, 257, 65521, 65537, 2147483629])
def test_random_models_give_the_rows_of_the_cpu(gpu, q, monkeypatch):
    """Every size of a value, composite q, tables, and items in any order on several threads."""
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "3")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    for seed in range(3):
        dem = _random_model(q, 40, 60, seed, most=5, tables=True)
        drawn = on_gpu(dem, seed, gpu, seed)
        rows = drawn.tiles(5, 3)
        drawn.close()
        assert rows.any()
        assert np.array_equal(rows, EventStream(dem, seed, seed).tiles(5, 3))


@needs_compiler
def test_the_pieces_of_a_call_do_not_show(gpu, monkeypatch):
    dem = _random_model(3, 40, 60, 1, tables=True)
    expected = EventStream(dem, 9).tiles(2, 11)
    drawn = on_gpu(dem, 9, gpu)
    assert np.array_equal(drawn.tiles(2, 11), expected)
    # Fewer tiles, then more than there is room for, in pieces that end inside the call.
    monkeypatch.setattr("sdim._gpu_events._PIECE_BYTES", 1)
    assert np.array_equal(drawn.tiles(4, 1), expected[2 * drawn.plan.shots:3 * drawn.plan.shots])
    drawn.close()
    for tiles in (1, 2, 3, 4):
        drawn = on_gpu(dem, 9, gpu)
        drawn.piece_tiles = tiles
        assert np.array_equal(drawn.tiles(2, 11), expected)
        drawn.close()


@needs_compiler
def test_an_unseeded_event_stream_has_one_key_for_cpu_and_gpu_tiles(gpu):
    model = DetectorErrorModel(5, 1, 1, [ErrorMechanism(0.4, [{0: 1, 1: 2}])])
    with closing(GpuEventStream(model, None, gpu)) as stream:
        args = stream.tiles._args
        assert (args.start, args.gamma) == (stream._cpu._start, stream._cpu._gamma)
        expected = stream._cpu.tiles(0, 1)
        np.testing.assert_array_equal(np.hstack(stream.sample(3)), expected[:3])
        np.testing.assert_array_equal(stream.packed(len(expected) - 3), expected[3:])


@needs_compiler
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("q", [2, 3, 257, 65537])
def test_calls_of_any_size_go_on_in_one_stream(gpu, q, native):
    """Parts of tiles from the CPU and whole ones from the GPU, in every type, with and without the extension."""
    dem = _random_model(q, 40, 60, 2, tables=True)
    size = rules.tile_shots(40, q)
    types = [(np.int64, False), (np.uint32, False)] + [(np.uint8, True), (np.uint8, False), (bool, False)] * (q == 2)
    with nullcontext() if native else _without_native():
        for dtype, packed in types:
            ours, expected = GpuEventStream(dem, 6, gpu), EventStream(dem, 6)
            for shots in (3, size - 3, 2 * size, 5 * size + 7, 0, size - 8, 1, 3 * size):
                for a, b in zip(ours.sample(shots, dtype, packed), expected.sample(shots, dtype, packed), strict=True):
                    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
            ours.close()


def _fired(rows):
    """The detectors that are not zero by shot, as `fired` gives them."""
    shot, column = np.nonzero(rows)
    return np.concatenate([[0], np.cumsum(np.bincount(shot, minlength=len(rows)))]), column, rows[shot, column]


@needs_compiler
@pytest.mark.parametrize("q", [2, 3, 256, 257, 65537])
@pytest.mark.parametrize("observables", [1, 9])
def test_results_from_the_gpu_are_those_of_the_rows_of_the_cpu(gpu, q, observables, monkeypatch):
    """Totals, post-selected observables, fired detectors and rows, for calls that start and end inside tiles."""
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "5")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    # 31 columns take 4 bytes at q = 2, and 75 take 10, so rows start inside words.
    for width in (31, 75):
        dem = _random_model(q, width, 60, width, tables=True)
        dem = DetectorErrorModel(q, width - observables, observables, dem.mechanisms)
        ours, expected, drop = GpuEventStream(dem, 6, gpu), EventStream(dem, 6), np.zeros(width - observables, bool)
        drop[[2, 7, width - observables - 1]] = True
        size = ours.tiles.plan.shots
        ours.tiles.piece_tiles = 3
        for shots in (5, 7 * size + 100, 0, size - 9, 2 * size):
            det, obs = expected.sample(shots)
            totals = ours.totals(shots)
            assert np.array_equal(totals[0], np.count_nonzero(det, axis=0)) and np.array_equal(totals[1], np.count_nonzero(obs, axis=0))

            for chosen in (None, drop):
                det, obs = expected.sample(shots)
                stays = ~det[:, drop].any(axis=1) if chosen is not None else np.ones(shots, bool)
                got, kept = ours.observables(shots, chosen)
                assert kept == stays.sum() and len(got) == kept
                assert np.array_equal(got, np.packbits(obs[stays] != 0, axis=1, bitorder="little") if q == 2 else obs[stays])

            offsets, column, value = ours.fired(shots)
            wanted = _fired(expected.sample(shots)[0])
            assert np.array_equal(offsets, wanted[0]) and np.array_equal(column, wanted[1])
            assert value is None if q == 2 else np.array_equal(value, wanted[2])

            assert np.array_equal(ours.packed(shots), expected.packed(shots))
            rows = ours.on_gpu(shots)
            assert np.array_equal(rows.to_host(), expected.packed(shots))
            seen = rows.__cuda_array_interface__
            assert seen["shape"] == rows.shape and np.dtype(seen["typestr"]) == rows.dtype and seen["version"] == 3
            rows.close()
            with pytest.raises(ValueError, match="given back"):
                rows.to_host()
        with pytest.raises(ValueError, match="one truth value"):
            ours.observables(3, drop[1:])
        ours.close()


def _frames(circuit, n, q, seed, shots, dtype=np.int64, packed=False):
    """The first rows of the frame sampler on the CPU."""
    plan = plan_of([circuit], n, q)
    source = ForwardShots(plan, seed, shots)
    outs = [np.empty((shots, (w + 7) // 8 if packed else w), np.uint8 if packed else dtype) for w in plan.widths]
    source.fill(source.next(shots), outs, packed)
    return outs


def _with_constants(q, p):
    """A detector whose value is random without noise, and constants on detectors and observables."""
    circuit = Circuit(3, q)
    circuit.add_gate("H", 0)
    for r in range(4):
        circuit.add_gate("CNOT", 0, 1)
        if p:
            circuit.add_gate("N2", 1, 2, prob=p)
        circuit.add_gates("M", [1, 2])
        circuit.add_gate("DETECTOR", expr=f"rec[-1] + {1 + r % (q - 1)}")
        circuit.add_gate("DETECTOR", expr="rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-1] + {q - 1}")
    return circuit


@needs_compiler
def test_a_circuit_that_is_not_linear_is_refused(gpu):
    circuit = Circuit(1, 3)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]*rec[-1]")
    with pytest.raises(ValueError, match="not linear"):
        GpuFrameStream([circuit], 1, 3, 0, gpu)


@needs_compiler
@pytest.mark.parametrize("q", [2, 3, 4, 5, 6, 257, 65537])
def test_circuits_give_the_rows_of_the_cpu(gpu, q, monkeypatch):
    """Every kind of noise, unequal rates, fills that reach a detector, and constants."""
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "7")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    circuits = [(random_circuit(q, seed), 4) for seed in range(8)]
    circuits += [(surface_like(q, 12, 3, own_rates=own), 24) for own in (False, True)]
    circuits += [(_with_constants(q, p), 3) for p in (0, 0.01)]
    fills = first_events = unequal = constants = 0
    for seed, (circuit, n) in enumerate(circuits):
        made = frame_plan([circuit], n, q)
        fills += len(made.fill_blocks)
        first_events += int((made.blocks[:, 0] == ONCE).sum())
        unequal += int((made.blocks[:, 5] >= 0).sum())
        constants += made.constants >= 0
        shots = 5 * made.shots + 70
        for dtype, packed in [(np.int64, False), (np.uint32, False)] + [(np.uint8, True)] * (q == 2):
            ours, wanted = GpuFrameStream([circuit], n, q, seed, gpu, made), _frames(circuit, n, q, seed, shots, dtype, packed)
            ours.tiles.piece_tiles = 2
            at = 0
            for some in (made.shots - 9, 3 * made.shots, 1, shots - 4 * made.shots + 8):
                for a, b in zip(ours.sample(some, dtype, packed), wanted, strict=True):
                    assert a.dtype == b.dtype and np.array_equal(a, b[at:at + some])
                at += some
            ours.close()
        det, obs = _frames(circuit, n, q, seed, shots)
        ours = GpuFrameStream([circuit], n, q, seed, gpu, made)
        totals = ours.totals(shots)
        assert np.array_equal(totals[0], np.count_nonzero(det, axis=0)) and np.array_equal(totals[1], np.count_nonzero(obs, axis=0))
        ours.close()
    assert fills and first_events and unequal and constants == 2


def _records(circuit, n, q, seed, shots, packed=False):
    plan = measurement_records.plan_of([circuit], n, q)
    plan.expect(shots)
    out = np.empty((shots, plan.packed_width if packed else plan.columns), np.uint8 if packed else np.int64)
    plan.fill(tuple(map(int, _stream_key(seed))), 0, out, packed)
    return out


def _coins(q, n, rounds):
    """Only random records, more of them than a block of fills has."""
    circuit = Circuit(n, q)
    for _ in range(rounds):
        circuit.add_gates("H", list(range(n)))
        circuit.add_gates("M", list(range(n)))
    return circuit


@needs_compiler
@pytest.mark.parametrize("q", (2, 3, 5, 7, 251, 257, 65537, 2147483629))
def test_records_are_those_of_the_cpu(gpu, q, monkeypatch):
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "7")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    circuits = [(random_circuit(q, seed), 4) for seed in range(8)]
    circuits += [(surface_like(q, 12, rounds), 24) for rounds in (3, 9)] + [(_with_constants(q, p), 3) for p in (0, 0.01)]
    circuits += [(_coins(q, 30, 40), 30)]
    folded = 0
    for seed, (circuit, n) in enumerate(circuits):
        made = record_plan([circuit], n, q)
        folded += made.many_relations > len(made.relations.own)
        # Few tiles, but parts of them at both ends.
        few = min(made.noise.shots, 256)
        shots = 4 * few + 3 * made.noise.shots + 70
        for dtype, packed in [(np.int64, False), (np.uint32, False)] + [(np.uint8, True)] * (q == 2):
            ours, wanted = GpuRecordStream([circuit], n, q, seed, gpu, made), _records(circuit, n, q, seed, shots, packed)
            ours.tiles.piece_tiles = 2
            at = 0
            for some in (few - 9, 3 * made.noise.shots, 1, shots - few - 3 * made.noise.shots + 8):
                a = ours.sample(some, dtype, packed)
                assert a.dtype == dtype and np.array_equal(a, wanted[at:at + some])
                at += some
            ours.close()
        ours = GpuRecordStream([circuit], n, q, seed, gpu, made)
        assert np.array_equal(ours.totals(shots)[0], np.count_nonzero(_records(circuit, n, q, seed, shots), axis=0))
        ours.close()
    assert folded and len(made.random) == 1200


def _written_out(made):
    """The relations as (record, constant, terms, factors), sorted by record, from the parts of `Relations`."""
    out, given = [], set()
    ends = [*made.parts[1:, 0].tolist(), int(made.levels[-1])]
    for (first, kept, size, step), end in zip(made.parts.tolist(), ends, strict=True):
        for number in range(first, end):
            time, i = divmod(number - first, size)
            i += kept
            at = slice(made.ends[i], made.ends[i + 1])
            terms = made.terms[at].astype(np.int64)
            terms = (terms & ~_MOVES) + (terms >= _MOVES) * time * step
            out.append((int(made.own[i]) + time * step, int(made.constants[i]), terms.tolist(), made.factors[at].tolist()))
    # A relation reads no record that its own level or a later one gives.
    given = {}
    for k, (begin, end) in enumerate(zip(made.levels[:-1].tolist(), made.levels[1:].tolist())):
        given |= {out[i][0]: k for i in range(begin, end)}
    for record, _, terms, _ in out:
        assert all(given.get(t, -1) < given[record] for t in terms)
    return sorted(out)


@pytest.mark.parametrize("q", (2, 7))
def test_relations_that_come_again_are_kept_once(q):
    sizes = []
    for rounds in (40, 400):
        ends, rows, coefs, constants = measurement_records.plan_of([surface_like(q, 12, rounds)], 24, q).relations
        made = fold(ends, rows, coefs, constants, q)
        assert _written_out(made) == _written_out(fold_nothing(ends, rows, coefs, constants, q))
        sizes.append(made.nbytes)
    assert sizes[0] == sizes[1]
    # Terms that stay, and one that moves only from some place on.
    for late in (90, 5):
        rng = np.random.default_rng(late)
        own = np.arange(10, 210)
        relations = [[3, o - 7 if k < late else 4, o] for k, o in enumerate(own)]
        factors = [[q - 1, 1, 1]] * 200
        constants = rng.integers(0, q, 4)[np.arange(200) % 4]
        arrays = np.arange(201) * 3, np.concatenate(relations), np.concatenate(factors), constants
        made = fold(*arrays, q)
        assert len(made.own) < 60
        assert _written_out(made) == _written_out(fold_nothing(*arrays, q))


def _rounds(q, rounds):
    """A repetition memory of 6 qudits with first events: an unequal table and a depolarizing error on every pair."""
    circuit, data, ancillas = Circuit(12, q), list(range(6)), list(range(6, 12))
    for r in range(rounds):
        circuit.add_gates("N1", data, pauli_probs={(1, 0): 0.01, (0, 1): 0.002, (q - 1, 1): 0.02})
        for step in (0, 1):
            targets = [(k + step) % 6 for k in data]
            circuit.add_gates("CNOT" if step == 0 else "CNOT_INV", targets, ancillas)
            circuit.add_gates("N2", targets, ancillas, prob=0.004)
        circuit.add_gates("M", ancillas)
        circuit.add_gates("RESET", ancillas)
        for k in data:
            circuit.add_gate("DETECTOR", expr=f"rec[{k - 6}]" + (f" - rec[{k - 12}]" if r else ""))
    return circuit


@needs_compiler
@pytest.mark.parametrize("q", (2, 3, 257))
def test_the_noise_of_rounds_is_kept_once(gpu, q):
    """With equal rates, with first events, and with rates of their own, which stay as they are."""
    folded = 0
    for make, n, equal in ((lambda r: _rounds(q, r), 12, True), (lambda r: surface_like(q, 12, r), 24, True),
                           (lambda r: surface_like(q, 12, r, own_rates=True), 24, False)):
        sizes = []
        for rounds in (40, 80):
            circuit = make(rounds)
            plan = record_plan([circuit], n, q)
            noise = plan.noise
            sizes.append(noise.entry.nbytes + noise.entries.nbytes + noise.choice.nbytes + (0 if noise.parts is None else noise.parts.nbytes))
            shots = 3 * noise.shots + 7
            ours = GpuRecordStream([circuit], n, q, 3, gpu, plan)
            assert np.array_equal(ours.sample(shots), _records(circuit, n, q, 3, shots))
            ours.close()
            whole = frame_plan([circuit], n, q)
            if whole.fill_rows.any() or whole.constants >= 0:
                continue
            made = with_rounds(whole)
            folded += made.parts is not None
            ours, wanted = (GpuFrameStream([circuit], n, q, 3, gpu, one) for one in (made, whole))
            for a, b in zip(ours.sample(shots), wanted.sample(shots), strict=True):
                assert np.array_equal(a, b)
            ours.close()
            wanted.close()
        assert not equal or sizes[1] < 1.2 * sizes[0]
    assert folded


def test_a_plan_with_constants_keeps_its_rounds():
    with pytest.raises(ValueError, match="without fills and constants"):
        with_rounds(frame_plan([_with_constants(3, 0.01)], 3, 3))


def _tangled(q, n, layers, rounds):
    """Random pairs of CNOT with noise between measurements of every qudit, so that relations have many records."""
    rng = np.random.default_rng(q)
    circuit = Circuit(n, q)
    circuit.add_gates("H", np.flatnonzero(rng.random(n) < 0.5).tolist())
    circuit.add_gate("X", 0)
    for _ in range(rounds):
        for _ in range(layers):
            order = rng.permutation(n).tolist()
            circuit.add_gates("CNOT", order[::2], order[1::2])
            circuit.add_gates("N2", order[::2], order[1::2], prob=0.002)
        for k in range(n - 1):
            circuit.add_gate("CNOT", k, k + 1)
        circuit.add_gates("M", list(range(n)))
    return circuit


@needs_compiler
@pytest.mark.skipif(not hasattr(forward, "_zero_records"), reason="the frames of the CPU have no fills of records")
@pytest.mark.parametrize("q", (2, 3, 257, 65537, 2147483629))
def test_records_of_dense_circuits_are_those_of_the_cpu(gpu, q, monkeypatch):
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "7")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    n = {2: 300, 3: 200}.get(q, 150)
    circuit = _tangled(q, n, 10, 3 if q < 257 else 2)
    assert measurement_records.plan_of([circuit], n, q, tell=True) is measurement_records.STOPPED
    made = dense_plan([circuit], n, q)
    first, shots = made.records.noise.shots - 9, 3 * made.records.noise.shots + 70
    np.random.seed(5)
    wanted = Program(circuit).sample_measurements(shots)
    np.random.seed(5)
    seed = forward._draw_seed()
    for dtype, packed in [(np.int64, False)] + [(np.uint8, True)] * (q == 2):
        ours = GpuDenseStream([circuit], n, q, seed, gpu, made)
        rows = np.concatenate([ours.sample(some, dtype, packed) for some in (1, first, shots - first - 1)])
        assert np.array_equal(rows, np.packbits(wanted.astype(np.uint8), axis=1, bitorder="little") if packed else wanted)
        ours.close()
    ours = GpuDenseStream([circuit], n, q, seed, gpu, made)
    assert np.array_equal(ours.totals(shots)[0], np.count_nonzero(wanted, axis=0))
    ours.close()


def test_dense_circuits_that_the_gpu_refuses():
    with pytest.raises(ValueError, match="not a prime|no frames"):
        dense_plan([_coins(6, 2, 1)], 2, 6)


def fold_nothing(*arguments):
    with pytest.MonkeyPatch.context() as m:
        m.setattr("sdim._gpu_folds._FEWEST_SAVED", 1 << 60)
        return fold(*arguments)


@needs_compiler
def test_circuits_without_records_and_those_for_the_cpu(gpu):
    ours = GpuRecordStream([Circuit(2, 3)], 2, 3, 1, gpu)
    assert ours.sample(70).shape == (70, 0)
    ours.close()
    with pytest.raises(ValueError, match="not a prime"):
        record_plan([_coins(6, 2, 1)], 2, 6)


@needs_compiler
def test_results_of_a_model_without_errors(gpu):
    ours = GpuEventStream(DetectorErrorModel(3, 4, 1, []), 6, gpu)
    assert not ours.totals(9)[0].any() and ours.observables(9)[1] == 9 and not ours.fired(9)[0].any()
    assert not ours.packed(9).any() and not ours.on_gpu(9).to_host().any()
    ours.close()


@needs_compiler
def test_a_call_that_raises_leaves_the_stream(driver):
    dem = vectors.mixed_model(3)
    ours = GpuEventStream(dem, 6)
    ours.sample(100)
    driver.setenv("SDIM_TEST_GPU_FAIL", "cuLaunchKernel")
    with pytest.raises(_gpu.GpuError):
        ours.sample(5000)
    driver.delenv("SDIM_TEST_GPU_FAIL")
    expected = EventStream(dem, 6)
    expected.sample(100)
    assert np.array_equal(ours.sample(5000)[0], expected.sample(5000)[0])
    ours.close()


@pytest.fixture
def on_signal():
    """on_signal(what) makes what() the handler of the signal that tests/test_signals.py sends."""
    old = signal.getsignal(SIGNAL)
    yield lambda what: signal.signal(SIGNAL, lambda *_: what())
    signal.signal(SIGNAL, old)


@needs_compiler
@pytest.mark.parametrize("name", ["sample", "close"])
def test_a_signal_handler_that_uses_the_stream_it_stops_is_refused(driver, on_signal, name):
    """It must not wait for the call that it stops, nor free the memory that this one goes on with."""
    dem = vectors.mixed_model(3)
    ours, expected, refused = GpuEventStream(dem, 6), EventStream(dem, 6), []

    def handler():
        with pytest.raises(RuntimeError, match="in the middle of another call"):
            ours.sample(10) if name == "sample" else ours.close()
        refused.append(True)

    on_signal(handler)
    launch = _gpu_events._gpu.launch

    def stopped(*arguments):
        launch(*arguments)
        signal.raise_signal(SIGNAL)

    with driver.context() as inside:
        inside.setattr(_gpu, "launch", stopped)
        rows = ours.sample(20000)
    assert refused
    assert np.array_equal(rows[0], expected.sample(20000)[0])
    assert np.array_equal(ours.sample(5000)[0], expected.sample(5000)[0])
    ours.close()


@needs_compiler
def test_a_signal_handler_that_looks_for_gpus_during_the_first_look(driver, on_signal):
    """Its devices stay the devices of the process."""
    seen, init = [], _gpu._Driver.__init__

    def slow(self):
        init(self)
        if not seen:
            seen.append(None)
            signal.raise_signal(SIGNAL)

    driver.setattr(_gpu._Driver, "__init__", slow)
    on_signal(lambda: seen.append(_gpu.devices()[0]))
    assert _gpu.devices()[0] is seen[1]


def _place(name):
    """(the call that a signal stops, its lock, the same call afterwards) for a place that takes a lock of the GPU code."""
    if name == "look":
        _gpu._found = _gpu._process = None

        def look():
            assert (_gpu._found is None) == (_gpu._process is None)
            assert len(_gpu.devices()) == 1 and _gpu._process == os.getpid()
        return _gpu._look, _gpu._lock, look
    device = _gpu.device()
    if name in ("context", "kernel"):
        def use():
            with device.current():
                if name == "kernel":
                    assert device.kernel("events", "sdim_event_counts")
        device._context = None
        device._modules.clear()
        return use, device._lock, use
    dem = vectors.mixed_model(3)
    ours = GpuEventStream(dem, 6, device)
    if name == "close":
        ours.sample(5000)

        def closed():
            ours.close()
            with pytest.raises(ValueError):
                ours.sample(5000)
        return ours.close, ours._lock, closed

    def rows():
        assert np.array_equal(ours.sample(5000)[0], EventStream(dem, 6).sample(5000)[0])
        ours.close()
    return lambda: ours.sample(5000), ours._lock, rows


@needs_compiler
@pytest.mark.parametrize("name", ["look", "context", "kernel", "sample", "close"])
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")      # a signal in a finalizer
def test_no_lock_stays_held_after_a_signal(driver, on_signal, name):
    """A signal at up to 150 lines spread over a call. The same call then works."""
    class Stop(Exception):
        pass

    def stop():
        raise Stop

    on_signal(stop)
    _place(name)[0]()                               # what a process does once
    _, total = _at_line(_place(name)[0], 0)
    stopped = 0
    for k in sorted({1 + i * total // 150 for i in range(150)}):
        call, lock, again = _place(name)
        try:
            _at_line(call, k)
        except Stop:
            stopped += 1
        assert not lock._is_owned(), k
        again()
    assert stopped > 5


@needs_compiler
def test_an_empty_model_and_no_tiles(gpu):
    for dem in (DetectorErrorModel(3, 4, 1, []), DetectorErrorModel(2, 0, 0, [])):
        drawn = on_gpu(dem, 1, gpu)
        assert np.array_equal(drawn.tiles(0, 2), EventStream(dem, 1).tiles(0, 2))
        drawn.close()
    drawn = on_gpu(vectors.mixed_model(2), 1, gpu)
    assert drawn.tiles(3, 0).shape == (0, 2)
    for bad in ((-1, 1), (0, -1), (rules.MAX_PAIRS, 1)):
        with pytest.raises(ValueError, match="Cannot draw"):
            drawn.tiles(*bad)
    drawn.close()


@needs_compiler
@pytest.mark.parametrize("kind", ["event", "frame", "record", "dense"])
def test_interrupted_uploads_release_memory_with_a_live_traceback(gpu, monkeypatch, kind):
    if kind == "dense" and not hasattr(forward, "_zero_records"):
        pytest.skip("the frames of the CPU have no fills of records")
    if kind == "event":
        model = DetectorErrorModel(3, 9, 1, [ErrorMechanism(0.28, [{0: 1, 9: 2}])])
        factory, args, plan, field = GpuEventStream, (model, 17, gpu), build_plan(model), "guide"
    else:
        # Stop in each derived constructor after the common tables have been uploaded.
        factory, build, field = {
            "frame": (GpuFrameStream, frame_plan, "fill_rows"),
            "record": (GpuRecordStream, record_plan, "random"),
            "dense": (GpuDenseStream, dense_plan, "fill_blocks"),
        }[kind]
        circuits = [_with_constants(3, 0.01) if kind == "frame" else _coins(3, 3, 3)]
        args, plan = (circuits, 3, 3, 17, gpu), build(circuits, 3, 3)
    held = gpu.driver.library.sdim_test_held
    original = _gpu.Memory.copy_of

    def interrupted(call, target=None):
        before = held()

        def stop(memory, array):
            address = original(memory, array)
            if target is None or array is target:
                raise KeyboardInterrupt("after upload")
            return address

        with monkeypatch.context() as patch:
            patch.setattr(_gpu.Memory, "copy_of", stop)
            with pytest.raises(KeyboardInterrupt, match="after upload") as caught:
                call()
        assert caught.value.__traceback__ is not None and held() == before

    interrupted(lambda: factory(*args, plan=plan), getattr(plan, field))
    with closing(factory(*args, plan=plan)) as stream:
        # A failure preparing the first piece must release its buffers but keep the plan.
        interrupted(lambda: stream.packed(13))
        assert stream._next == 0 and stream.tiles._pieces is None
        assert stream.packed(13).shape[0] == 13 and stream._next == 13


@needs_compiler
def test_resident_row_allocation_checks_the_padded_size(gpu, monkeypatch):
    model = DetectorErrorModel(2, 7, 1, [])
    with closing(GpuEventStream(model, 1, gpu)) as stream:
        # One byte per row. Rounding the final partial tile would exceed sys.maxsize.
        def refuse(*args):
            pytest.fail("invalid allocation reached the driver")

        with monkeypatch.context() as patch, closing(_gpu.Memory(gpu)) as memory:
            patch.setattr(_gpu.Memory, "_new", refuse)
            for allocate in (memory.room, memory.pinned):
                for size in (-1, sys.maxsize + 1):
                    with pytest.raises(_gpu.GpuMemoryError):
                        allocate(size)
            with pytest.raises(_gpu.GpuMemoryError):
                stream.on_gpu(sys.maxsize)
        assert stream._next == 0
        with closing(stream.on_gpu(1)) as rows:
            assert not rows.to_host().any()


@needs_compiler
def test_a_short_memory_takes_smaller_pieces(gpu, monkeypatch):
    dem = vectors.mixed_model(5)
    drawn = on_gpu(dem, 2, gpu)
    each = 1024 * drawn._stride
    monkeypatch.setattr("sdim._gpu_events._PIECE_PART", 1)
    monkeypatch.setenv("SDIM_TEST_GPU_MEMORY", str(40 * each))
    assert np.array_equal(drawn.tiles(0, 30), EventStream(dem, 2).tiles(0, 30))
    assert drawn._pieces[0] < 30
    drawn.close()
    monkeypatch.setenv("SDIM_TEST_GPU_MEMORY", str(1 << 30))
    drawn = on_gpu(dem, 2, gpu)
    monkeypatch.setenv("SDIM_TEST_GPU_MEMORY", str(each))
    with pytest.raises(_gpu.GpuMemoryError, match="does not fit in the memory of <GPU 0"):
        drawn.tiles(0, 3)
    with pytest.raises(MemoryError):
        drawn.tiles(0, 3)
    # The stream works again when there is room.
    monkeypatch.setenv("SDIM_TEST_GPU_MEMORY", str(1 << 30))
    assert np.array_equal(drawn.tiles(0, 3), EventStream(dem, 2).tiles(0, 3))
    drawn.close()


@needs_compiler
def test_an_interrupt_waits_for_the_gpu(gpu):
    """What a signal handler raises between two pieces leaves no work on the streams, and the next call is right."""
    dem = vectors.mixed_model(3)
    drawn = on_gpu(dem, 4, gpu)
    drawn.piece_tiles = 1

    def stop(at, rows):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        drawn.each(0, 6, stop)
    assert np.array_equal(drawn.tiles(0, 6), EventStream(dem, 4).tiles(0, 6))
    drawn.close()


def dense_model(q):
    """Lists of fired detectors that need far more room than the rows at q = 2."""
    return DetectorErrorModel(q, 2000, 1, [ErrorMechanism(0.4, [{i: 1}]) for i in range(2001)])


@needs_compiler
@pytest.mark.parametrize("q", (2, 3))
def test_results_that_do_not_fit_take_smaller_pieces(gpu, monkeypatch, q):
    dem = dense_model(q)
    shots = 40000
    with monkeypatch.context() as m:
        m.setenv("SDIM_TEST_GPU_MEMORY", str(16 << 20))
        ours, sizes = GpuEventStream(dem, 3, gpu), []
        make = ours.tiles._make_pieces
        m.setattr(ours.tiles, "_make_pieces", lambda n: sizes.append(make(n)) or sizes[-1])
        got = ours.fired(shots)
        assert len(sizes) > 1 or q > 2
        assert ours.tiles.piece_tiles == GpuEventStream(dem, 3, gpu).tiles.piece_tiles
        ours.close()
    ours = GpuEventStream(dem, 3, gpu)
    for a, b in zip(got, ours.fired(shots), strict=True):
        assert (a is b is None) or np.array_equal(a, b)
    ours.close()
    det = EventStream(dem, 3).sample(shots, np.uint32)[0]
    assert np.array_equal(got[1], np.nonzero(det)[1])
    # One tile that is too large still raises, and the stream has not moved.
    monkeypatch.setenv("SDIM_TEST_GPU_MEMORY", str(3 << 20))
    ours = GpuEventStream(dem, 3, gpu)
    if q == 2:
        with pytest.raises(_gpu.GpuMemoryError):
            ours.fired(shots)
        assert ours._next == 0
    ours.close()


@needs_compiler
@pytest.mark.parametrize("name", ("cuMemAlloc_v2", "cuMemAllocHost_v2", "cuStreamCreate"))
def test_an_interrupt_after_an_allocation_loses_nothing(gpu, monkeypatch, name):
    call = getattr(gpu.driver, name)

    def interrupted(*arguments):
        call(*arguments)
        raise KeyboardInterrupt

    drawn = on_gpu(vectors.mixed_model(3), 4, gpu)
    with monkeypatch.context() as m:
        m.setattr(gpu.driver, name, interrupted)
        with pytest.raises(KeyboardInterrupt):
            drawn.tiles(0, 3)
    drawn.close()       # the fixture sees whether something is still held


@needs_compiler
def test_an_interrupt_while_memory_is_given_back(gpu):
    """At every line of the code that does it: nothing is lost, and no later call uses what is gone."""
    dem, held = vectors.mixed_model(3), gpu.driver.library.sdim_test_held
    size, code = build_plan(dem).shots, {_gpu.__file__, _gpu_events.__file__, _gpu_results.__file__}

    def interrupted(call, line):
        """Whether `call` had so many lines."""
        left = [line]

        def trace(frame, event, argument):
            if frame.f_code.co_filename not in code or frame.f_code.co_name == "current":
                return None
            if event == "line":
                left[0] -= 1
                if left[0] < 0:
                    sys.settrace(None)
                    raise KeyboardInterrupt
            return trace

        before = sys.gettrace()
        sys.settrace(trace)
        try:
            call()
        except KeyboardInterrupt:
            return True
        finally:
            sys.settrace(before)
        return False

    wanted = EventStream(dem, 5).sample(size, np.uint32)
    for what in ("pieces", "results", "stream", "rows"):
        line, more = 0, True
        while more:
            start = held()
            ours = GpuEventStream(dem, 5, gpu)
            ours.sample(size)
            ours._next = 0
            ours.fired(size)
            rows = ours.on_gpu(size)
            more = interrupted({"pieces": ours.tiles.drop_pieces, "results": ours.results.close, "stream": ours.close, "rows": rows.close}[what], line)
            if not ours.tiles.closed:
                ours._next = 0
                for a, b in zip(ours.sample(size, np.uint32), wanted, strict=True):
                    assert np.array_equal(a, b)
                ours._next = 0
                assert np.array_equal(ours.fired(size)[1], np.nonzero(wanted[0])[1])
            ours.close()
            rows.close()
            del rows, ours
            gc.collect()
            assert held() == start, (what, line)
            line += 1
        assert line > 5


@needs_compiler
@pytest.mark.parametrize("how", ("close", "finalizer"))
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_an_interrupt_between_two_frees_loses_nothing(gpu, monkeypatch, how):
    held, calls = gpu.driver.library.sdim_test_held, []
    start = held()
    memory = _gpu.Memory(gpu)

    def interrupted(name):
        call = gpu.driver.raw[name]

        def run(handle):
            calls.append(name)
            call(handle)
            if len(calls) == 2:
                raise KeyboardInterrupt
        return run

    for name in ("cuStreamSynchronize", "cuStreamDestroy_v2", "cuMemFree_v2", "cuMemFreeHost"):
        monkeypatch.setitem(gpu.driver.raw, name, interrupted(name))
    with gpu.current():
        memory.room(100)
        memory.pinned(100)
        memory.stream()
    if how == "close":
        with pytest.raises(KeyboardInterrupt):
            memory.close()
    else:
        del memory
        gc.collect()
    assert held() == start
    # Nothing waits for a stream that is gone.
    assert calls == ["cuStreamSynchronize", "cuStreamDestroy_v2", "cuMemFreeHost", "cuMemFree_v2"]


@needs_compiler
def test_an_interrupt_at_a_jump_waits_for_the_gpu(gpu):
    """Python looks for signals where a loop jumps back, and in 3.13 the exception table of a `try` can leave that out."""
    drawn, queued = on_gpu(vectors.mixed_model(3), 4, gpu), gpu.driver.library.sdim_test_queued
    wanted = EventStream(vectors.mixed_model(3), 4).tiles(0, 5)
    drawn.piece_tiles = 1
    names: dict = {}

    def interrupted(number):
        """Whether the call had so many places where Python looks for signals."""
        left = [number]

        def trace(frame, event, argument):
            code = frame.f_code
            if code.co_filename != _gpu_events.__file__ or code.co_name not in ("run", "_run_pieces"):
                return None
            frame.f_trace_opcodes = True
            if event == "opcode":
                if code not in names:
                    names[code] = {i.offset: i.opname for i in dis.get_instructions(code)}
                if names[code].get(frame.f_lasti, "").startswith(("JUMP_BACKWARD", "RESUME")):
                    left[0] -= 1
                    if left[0] < 0:
                        sys.settrace(None)
                        raise KeyboardInterrupt
            return trace

        before = sys.gettrace()
        sys.settrace(trace)
        try:
            drawn.tiles(0, 5)
        except KeyboardInterrupt:
            return True
        finally:
            sys.settrace(before)
        return False

    number = 0
    while interrupted(number):
        assert queued() == 0, number
        assert np.array_equal(drawn.tiles(0, 5), wanted)
        number += 1
    assert number >= 5
    drawn.close()


@needs_compiler
def test_a_collection_can_give_memory_back_while_a_kernel_is_looked_up(gpu, monkeypatch):
    look = gpu.driver.cuModuleGetFunction

    def collected(*arguments):
        gc.collect()
        look(*arguments)

    monkeypatch.setattr(gpu.driver, "cuModuleGetFunction", collected)
    made = []

    def work():
        with gpu.current():
            memory = _gpu.Memory(gpu)
            memory.room(100)
            memory.itself = memory
            del memory
            made.append(gpu.kernel("events", "sdim_event_counts"))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(60)
    assert made


@needs_compiler
def test_a_few_short_tiles_of_odd_rows_stay_on_the_gpu(gpu):
    """The rows of one tile are no multiple of 4 bytes, and the call has fewer than four tiles."""
    dem = DetectorErrorModel(3, 300000, 1, [ErrorMechanism(0.3, [{i: 1}]) for i in range(0, 300001, 1000)])
    ours, cpu = GpuEventStream(dem, 3, gpu), EventStream(dem, 3)
    assert ours.tiles.plan.shots == 1 and ours.tiles._stride % 4
    for shots in (2, 3, 1, 5):
        rows = ours.on_gpu(shots)
        assert np.array_equal(rows.to_host(), cpu.packed(shots))
        rows.close()
    ours.close()


@needs_compiler
def test_a_closed_stream_raises(gpu):
    ours = GpuEventStream(vectors.mixed_model(3), 5, gpu)
    ours.sample(3000)
    rows = ours.on_gpu(3000)
    ours.close()
    ours.close()
    for call in (ours.sample, ours.packed, ours.totals, ours.observables, ours.fired, ours.on_gpu):
        with pytest.raises(ValueError, match="closed"):
            call(3000)
    with pytest.raises(ValueError, match="closed"):
        ours.sample(1)      # which the CPU would draw
    with pytest.raises(ValueError, match="closed"):
        ours.tiles.tiles(0, 1)
    assert rows.to_host().shape[0] == 3000
    rows.close()


@needs_compiler
def test_errors_of_the_driver_have_their_name(driver):
    dem = vectors.mixed_model(2)
    drawn = on_gpu(dem, 4, None)
    for name in ("cuLaunchKernel", "cuMemsetD8Async", "cuStreamSynchronize", "cuMemcpyDtoHAsync_v2"):
        driver.setenv("SDIM_TEST_GPU_FAIL", name)
        with pytest.raises(_gpu.GpuError, match=f"{name} failed: test error"):
            drawn.tiles(0, 2)
        driver.delenv("SDIM_TEST_GPU_FAIL")
        assert np.array_equal(drawn.tiles(0, 2), EventStream(dem, 4).tiles(0, 2))
    drawn.close()


def test_a_refused_module_gives_the_log_of_the_driver(driver):
    device = _gpu.device()
    device._modules.clear()
    driver.setenv("SDIM_TEST_GPU_FAIL", "cuModuleLoadDataEx")
    with device.current(), pytest.raises(_gpu.GpuError, match=r"for events.ptx. The driver says: line 7: a test error"):
        device.kernel("events", "sdim_event_counts")


def test_the_result_file_has_no_paths_and_no_names():
    spec = importlib.util.spec_from_file_location("report", ROOT / "benchmarks/gpu/report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    names = {"jdoe", "m9999_g", "m9999", "ab"}
    dirty = 'File "/pscratch/sd/j/jdoe/sdim-gpu/x/compare.py", line 3: ~/.nv/a.db /global/homes/a/ab nid001234 login07 m9999_g ab able'
    assert report.clean(dirty, names) == 'File "compare.py", line 3: a.db ... ... ... ... ... able'
    table = "  q=2 d=3, 262144 shots: cpu 0.00115 / 3.69, 3/4, https://example.org"
    assert report.clean(table, names) == table


def test_without_a_driver(monkeypatch):
    use(monkeypatch, "libsdim-has-no-such-driver.so")
    assert not _gpu.available() and _gpu.devices() == []
    assert "the CUDA driver was not found" in _gpu.why_not()
    with pytest.raises(_gpu.GpuError, match="sdim cannot use a GPU: the CUDA driver was not found"):
        _gpu.device()


@needs_compiler
def test_a_driver_without_a_gpu(driver):
    driver.setenv("SDIM_TEST_GPU_COUNT", "0")
    assert _gpu.why_not() == "the CUDA driver has no GPU" and _gpu.devices() == []
    driver.setattr(_gpu, "_found", None)
    driver.setenv("SDIM_TEST_GPU_FAIL", "cuInit")
    assert "cuInit failed" in _gpu.why_not()
    driver.setattr(_gpu, "_found", None)
    driver.delenv("SDIM_TEST_GPU_FAIL")
    driver.setenv("SDIM_TEST_GPU_COUNT", "2")
    assert [gpu.number for gpu in _gpu.devices()] == [0, 1] and _gpu.available()
    assert repr(_gpu.device(1)) == "<GPU 1: test, 1 GiB>"
    with pytest.raises(_gpu.GpuError, match="there is no GPU 2, only 2 of them"):
        _gpu.device(2)


def _child(pipe):
    try:
        _gpu.device()
        pipe.send("no error")
    except _gpu.GpuError as error:
        pipe.send(str(error))


@needs_compiler
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_forked_process(driver):
    """CUDA does not survive a fork. A process that was forked before the first use is fine."""
    context = multiprocessing.get_context("fork")

    def ask():
        ours, theirs = context.Pipe()
        process = context.Process(target=_child, args=(theirs,))
        process.start()
        text = ours.recv() if ours.poll(60) else "no answer"
        process.join()
        return text, process.exitcode

    assert ask() == ("no error", 0)
    _gpu.device()
    text, code = ask()
    assert "forked after its first use" in text and code == 0
    assert _gpu.available()


def test_the_ptx_is_made_from_the_sources():
    made = subprocess.run([sys.executable, ROOT / "native/src/gpu/build.py", "--check"], capture_output=True, text=True)
    assert made.returncode == 0, made.stdout


@pytest.mark.parametrize("file, arguments", [("events.hpp", EventArgs), ("records.cpp", RecordArgs),
                                             ("results.cpp", ResultArgs), ("decode.cpp", DecodeArgs),
                                             ("decode.cpp", GatherArgs), ("decode.cpp", SelectArgs),
                                             ("decode.cpp", PrimeEventsArgs), ("decode.cpp", PrimeDecodeArgs),
                                             ("decode.cpp", CountArgs)])
def test_the_arguments_have_the_same_fields_on_both_sides(file, arguments):
    text = (ROOT / "native/src/gpu" / file).read_text(encoding="utf-8")
    body = text.split(f"struct {arguments.__name__} {{")[1].split("};")[0]
    names = []
    for line in body.splitlines():
        for part in line.split("//")[0].strip().rstrip(";").split(","):
            if part.strip():
                names.append(part.split()[-1].lstrip("*"))
    assert names == [name for name, _ in arguments._fields_]


def test_importing_sdim_does_not_load_the_gpu():
    code = "import sys, sdim, sdim.dem; print('sdim._gpu' in sys.modules, 'sdim._gpu_events' in sys.modules)"
    made = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert made.stdout.split() == ["False", "False"]
