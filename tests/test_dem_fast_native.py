"""
`sdim._native.dem_fast_bits` and `dem_fast_residues` against the numba kernels of the fast walk,
`sdim.dem_fast._walk_bits` and `_walk_residues`: the same rows for a seed. And the first call of
sample_detectors(method="dem") in a process loads no numba.
"""

import subprocess
import sys

import numpy as np
import pytest

import sdim.dem as dem_module
from sdim import _backend
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable

pytestmark = pytest.mark.skipif(getattr(_backend._native(), "dem_fast_bits", None) is None,
                                reason="needs sdim._native's dem_fast_bits")

QS = (2, 3, 5, 7, 65537, 2147483629)
DTYPES = (np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64)


def _model(q, nd, no, seed):
    """Mechanisms of every kind the walk has: one and several generators, over 64 of them, and tables."""
    rng = np.random.default_rng(seed)
    n = nd + no

    def generator():
        return {int(t): int(rng.integers(1, q)) for t in rng.choice(n, size=min(n, rng.integers(0, 4)), replace=False)}

    mechanisms = []
    for p, ranks, count in ((0.001, (1,), 300), (0.02, (1, 2), 60), (0.3, (1, 2, 5, 64), 12), (1.0, (1,), 2),
                            (0.05, (65, 130), 4), (1e-12, (1,), 40), (0.0, (1,), 2)):
        for _ in range(count):
            r = int(ranks[rng.integers(len(ranks))])
            mechanisms.append(ErrorMechanism(p, [generator() for _ in range(r)]))
    table = PauliTable(2, [[1, 0], [0, 1], [1, q - 1]], [0.1, 0.05, 0.02])
    wide = PauliTable(4, [[1, 1, 0, 1]], [0.2])
    # A * is a number of its own in every shot, uniform on 1 .. q - 1.
    starred = dem_module._MixedPauliTable(2, [["*", 0], [1, "*"], ["*", "*"]], [0.1, 0.05, 0.1])
    for t in (table, wide, table, starred, starred):
        mechanisms.append(ErrorMechanism(t.probability, [generator() for _ in range(t.num_coords)], table=t))
    return DetectorErrorModel(q, nd, no, mechanisms)


def _both(monkeypatch, draw):
    """draw() with the native kernels, which must be the ones that run, and with numba's."""
    native = _backend._native()
    used = []
    for name in ("dem_fast_bits", "dem_fast_residues"):
        kernel = getattr(native, name)
        monkeypatch.setattr(native, name, lambda *a, kernel=kernel: used.append(kernel(*a)) or used[-1])
    got = draw()
    assert used and all(used)
    monkeypatch.setattr(native, "dem_fast_bits", None)
    monkeypatch.setattr(native, "dem_fast_residues", None)
    want = draw()
    monkeypatch.undo()
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return got


@pytest.mark.parametrize("q", QS)
@pytest.mark.parametrize("nd, no", [(1, 0), (8, 1), (13, 3), (64, 9), (301, 2)])
def test_the_rows_of_a_seed(q, nd, no, monkeypatch):
    model = _model(q, nd, no, nd + no)
    for shots in (1, 255, 256, 257, 1000):
        dtype = np.uint8 if q <= 256 else np.uint32
        det, obs = _both(monkeypatch, lambda: model.compile_sampler(11, dtype=dtype, fast=True).sample(shots))
        assert det.shape == (shots, nd) and obs.shape == (shots, no)
        assert shots < 256 or det.any()


@pytest.mark.parametrize("q", QS)
def test_dtypes_chunks_and_packed_rows(q, monkeypatch):
    model = _model(q, 70, 5, 3)
    for dtype in DTYPES:
        if np.iinfo(dtype).max < q - 1:
            continue
        _both(monkeypatch, lambda: model.compile_sampler(5, dtype=dtype, fast=True).sample(600))

    def split():
        sampler = model.compile_sampler(5, fast=True)
        return [part for shots in (300, 1, 255, 513) for part in sampler.sample(shots)]

    _both(monkeypatch, split)
    if q == 2:
        _both(monkeypatch, lambda: model.compile_sampler(5, fast=True).sample(777, bit_packed=True))


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_the_number_of_threads_changes_nothing(q, monkeypatch):
    model = _model(q, 40, 2, 9)
    monkeypatch.setattr(dem_module, "_SAMPLE_PARALLEL_WORK", 0)
    rows = []
    for threads in (1, 4):
        with monkeypatch.context() as patch:
            patch.setattr(dem_module, "_thread_count", lambda: threads)
            rows.append(model.compile_sampler(2, fast=True).sample(5000))
    assert all(np.array_equal(a, b) for a, b in zip(*rows))


FIRST_CALL = r"""
import sys
from sdim import Circuit, Program

q, shots = int(sys.argv[1]), int(sys.argv[2])
circuit = Circuit(3, q)
circuit.add_gate("N1", [0, 1, 2], prob=0.05)
circuit.add_gate("CNOT", 0, 1)
circuit.add_gate("M", [0, 1, 2])
circuit.add_gate("DETECTOR", expr="rec[-2]")
circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3]")
Program(circuit).sample_detectors(shots, method="dem")
assert "numba" not in sys.modules, "numba was imported"
"""


@pytest.mark.parametrize("q", (2, 3, 5, 65537))
@pytest.mark.parametrize("shots", (1, 1000))
def test_a_first_call_loads_no_numba(q, shots):
    subprocess.run([sys.executable, "-c", FIRST_CALL, str(q), str(shots)], check=True, timeout=300)


@pytest.mark.parametrize("isa", ("scalar", "avx2", "avx512"))
@pytest.mark.parametrize("q", (2, 3, 2147483629))
def test_every_instruction_set_gives_the_same_rows(q, isa, monkeypatch):
    if isa != "scalar" and isa not in _backend._native().supported_isas():
        pytest.skip(f"this CPU has no {isa}")
    model = _model(q, 131, 3, 4)
    monkeypatch.setattr(_backend, "native_isa", lambda: isa)
    native = _backend._native()
    for dtype in (np.uint32, np.int64) if q > 256 else (np.uint8, np.int64):
        rows = model.compile_sampler(8, dtype=dtype, fast=True).sample(700)
        with monkeypatch.context() as patch:
            patch.setattr(native, "dem_fast_bits", None)
            patch.setattr(native, "dem_fast_residues", None)
            want = model.compile_sampler(8, dtype=dtype, fast=True).sample(700)
        assert all(np.array_equal(a, b) for a, b in zip(rows, want))


# At 1500000001 three draws of ten are rejected and repeated, and 300 needs two bytes.
@pytest.mark.parametrize("q", (300, 511, 1500000001))
def test_dimensions_with_repeated_draws_and_two_bytes(q, monkeypatch):
    model = _model(q, 40, 3, 6)
    _both(monkeypatch, lambda: model.compile_sampler(3, dtype=np.uint32, fast=True).sample(1000))
