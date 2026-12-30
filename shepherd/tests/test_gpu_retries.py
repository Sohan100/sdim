"""CPU-only retry dispatch and accounting for device rows, independent of the GPU driver."""
from types import SimpleNamespace

import numpy as np
import pytest

from shepherd.decoders import _threads, union_find as uf


def _walls(q, cls=uf.CompiledUnionFind):
    return cls(dimension=q, num_detectors=1024, num_observables=1,
               edge_dets=[(0,), (1023,)], edge_coefs=[(1,), (1,)],
               edge_obs=np.array([[1], [q - 1]], np.int64), edge_prob=np.full(2, .08))


@pytest.mark.parametrize("q,dtype", [(2, "u1"), (3, "u1"), (5, "u1"), (257, "u2"),
                                     (65537, "u4"), (2147483647, "u4")])
@pytest.mark.parametrize("shots,threads,expensive", [(16, 2, True), (67, 4, False), (67, 4, True)])
def test_retry_pool_threshold(monkeypatch, q, dtype, shots, threads, expensive):
    cpu = _walls(q)
    if cpu._native_growth() is None:
        pytest.skip("requires native growth")
    x = np.zeros((shots, 1024), dtype)
    x[:, 0] = np.resize(np.array([0, 1, q - 1, q, q + 1, np.iinfo(dtype).max], dtype), shots)
    x[2::3, -1] = q - 1
    x.flags.writeable = False
    original = x.copy()
    expected = cpu.decode_shots(x)
    np.testing.assert_array_equal(expected[:, 0], (x[:, 0].astype(np.int64) - x[:, -1]) % q)
    expected_rows = cpu.last_sparse_rows.copy()
    expected_counts = cpu.last_sparse_fill, cpu.last_dense_fallbacks
    spans, launches = [], []
    fired, run = cpu._fired, _threads._run

    def observed(values):
        start = (values.ctypes.data - x.ctypes.data) // x.strides[0]
        spans.append((start, start + len(values)))
        return fired(values)

    def record(chunk, bounds, count):
        launches.append((list(bounds), count))
        return run(chunk, bounds, count)

    clock = iter(()) if q == 2 else iter((0., .04 if expensive else 0.))
    monkeypatch.setattr(_threads, "time", SimpleNamespace(perf_counter=clock.__next__))
    monkeypatch.setattr(_threads, "_run", record)
    monkeypatch.setattr(cpu, "_fired", observed)
    actual = cpu._decode_gpu_retries(x, np.int64(threads))
    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(cpu.last_sparse_rows, expected_rows)
    assert (cpu.last_sparse_fill, cpu.last_dense_fallbacks) == expected_counts
    np.testing.assert_array_equal(x, original)
    first = 0 if q == 2 else min(4, shots // 16)
    workers = threads if expensive or q == 2 else 1
    cuts = [first + i * (shots - first) // workers for i in range(workers + 1)]
    chunks = list(zip(cuts, cuts[1:]))
    assert launches == ([(chunks, workers)] if workers > 1 else [])
    assert sorted(spans) == ([(0, first)] if first else []) + chunks


def test_ineligible_retries_use_ordinary_call(monkeypatch):
    class Derived(uf.CompiledUnionFind):
        pass

    class View(np.ndarray):
        pass

    x = np.zeros((32, 1024), np.uint8)
    raw = np.zeros(x.size * 2 + 1, np.uint8)
    unaligned = np.ndarray(x.shape, dtype=np.uint16, buffer=raw, offset=1)
    assert not unaligned.flags.aligned
    ordinary = object()

    def fallback(cpu, data, threads=4, native=False):
        seen = []
        monkeypatch.setattr(cpu, "decode_shots", lambda z: seen.append(z) or ordinary)
        monkeypatch.setattr(cpu, "_native_growth", lambda: None if native else pytest.fail("unexpected growth"))
        assert cpu._decode_gpu_retries(data, threads) is ordinary
        assert len(seen) == 1 and seen[0] is data

    fallback(_walls(3, Derived), x)
    fallback(_walls(3), x, 1)
    fallback(_walls(3), x, native=True)
    for data in (x[:15], x[:0], x[:, ::-1], x[:, :-1], x[0], x.view(View), x.astype("u2"), x.tolist()):
        fallback(_walls(3), data)
    for data in (x, unaligned, x.astype(np.dtype("u2").newbyteorder("S"))):
        fallback(_walls(257), data)
    fallback(_walls(2), x.astype("u2"))
    for key, value in [("dimension", np.int64(3)), ("dimension", 4), ("dimension", 1 << 31),
                       ("num_observables", 2), ("num_observables", np.int64(1)),
                       ("num_detectors", np.int64(1024)), ("_weighting", (1,))]:
        cpu = _walls(3)
        setattr(cpu, key, value)
        fallback(cpu, x)
    for threads, error in [(True, TypeError), (1.0, TypeError), (0, ValueError)]:
        with pytest.raises(error):
            _walls(3)._decode_gpu_retries(x, threads)
