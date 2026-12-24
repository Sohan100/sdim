"""
The model of the reference shot's outcomes at q = 2 (sdim._reference_affine): the native elimination and
product give the bytes of the numba kernels, on every instruction set, and a cached Program at q = 2 makes and
uses its model without numba.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

from sdim import _backend, _reference_affine

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None, reason="needs sdim._native")


def shots_of(rng, n, k, *, rank=None, wrong=False):
    """
    (rec, rows, reference, A): packed records of k + 64 shots, record rows[j] the draw j, the others random sums
    of draws and some of them equal or zero. With `rank`, the draws span only that many dimensions. With
    `wrong`, one record is no function of the draws.
    """
    m = k + 64
    draws = rng.integers(0, 2, size=(k, m), dtype=np.uint8)
    if rank is not None:
        draws[rank:] = 0
    a = rng.integers(0, 2, size=(n, k), dtype=np.uint8)
    a[rng.integers(0, n, size=n // 4)] = a[0]
    a[rng.integers(0, n, size=n // 8)] = 0
    rows = np.sort(rng.permutation(n)[:k]).astype(np.int64)
    a[rows] = np.eye(k, dtype=np.uint8)
    records = (a.astype(np.int64) @ draws % 2).astype(np.uint8)
    if wrong:
        other = next(i for i in range(n) if i not in set(rows.tolist()))
        records[other] = rng.integers(0, 2, size=m)
    words = (m + 63) >> 6
    padded = np.zeros((n, 64 * (words + 1)), dtype=np.uint8)
    padded[:, :m] = records
    padded[:, m:] = rng.integers(0, 2, size=(n, padded.shape[1] - m))      # the kernel's words past shot m
    rec = np.packbits(padded, axis=1, bitorder="little").view(np.uint64)
    return np.ascontiguousarray(rec), rows, rng.integers(0, 2, size=n, dtype=np.int64), a


def by_numba(rec, rows, reference):
    n, k = rec.shape[0], rows.shape[0]
    m = k + 64
    kw, mw = (k + 63) >> 6, (m + 63) >> 6
    matrix = np.empty((mw * 64, mw), dtype=np.uint64)
    if not _reference_affine._solve_bits(rec, rows, m, mw, np.zeros((m, kw + mw), dtype=np.uint64), matrix):
        return None
    columns = np.empty((n, kw), dtype=np.uint64)
    slots = np.full(1 << (2 * n - 1).bit_length(), -1, dtype=np.int64)
    if not _reference_affine._model_bits(rec, n, mw, matrix, k, np.zeros((mw * 8, 256, mw), dtype=np.uint64),
                                         np.empty(mw, dtype=np.uint64), slots, columns):
        return False
    base = np.empty(n, dtype=np.int64)
    _reference_affine._apply_rows(columns, reference, reference[rows], np.zeros(kw, dtype=np.uint64), base)
    return columns, base


def test_the_native_model_has_the_bytes_of_the_numba_model():
    rng = np.random.default_rng(11)
    for k in (1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 200, 321):
        for n in (k + 1, 2 * k + 5):
            rec, rows, reference, a = shots_of(rng, n, k)
            want = by_numba(rec, rows, reference)
            assert want
            bits = np.unpackbits(want[0].view(np.uint8), axis=1, bitorder="little")[:, :k]
            assert np.array_equal(bits, a)
            for isa in native.supported_isas():
                got = native.reference_model_bits(rec, rows, reference, isa)
                for x, y in zip(got, want):
                    assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
            draws = rng.integers(-3, 4, size=k)
            out = np.empty(n, dtype=np.int64)
            _reference_affine._apply_rows(*want, draws, np.zeros(want[0].shape[1], dtype=np.uint64), out)
            assert native.reference_model_outcomes(*want, draws).tobytes() == out.tobytes()


def test_shots_that_give_no_model():
    rng = np.random.default_rng(12)
    for k in (3, 64, 130):
        for options, answer in (({"rank": k - 1}, None), ({"rank": 0}, None), ({"wrong": True}, False)):
            rec, rows, reference, _ = shots_of(rng, 2 * k + 5, k, **options)
            assert by_numba(rec, rows, reference) is answer
            for isa in native.supported_isas():
                assert native.reference_model_bits(rec, rows, reference, isa) is answer


def test_arrays_that_do_not_fit_are_refused():
    rec, rows, reference, _ = shots_of(np.random.default_rng(13), 40, 20)
    for bad in ((rec, rows + 40, reference), (rec, rows - 40, reference), (rec, rows, reference[1:]),
                (rec[:, :1].copy(), rows, reference), (rec, rows[:0], reference)):
        with pytest.raises(ValueError):
            native.reference_model_bits(*bad)
    with pytest.raises(ValueError):
        native.reference_model_bits(rec, rows, reference, "nothing")
    columns, base = native.reference_model_bits(rec, rows, reference)
    with pytest.raises(ValueError):
        native.reference_model_outcomes(columns, base[1:], np.zeros(20, dtype=np.int64))
    with pytest.raises(ValueError):
        native.reference_model_outcomes(columns, base, np.zeros(65, dtype=np.int64))


def test_a_program_makes_and_uses_its_model_without_numba():
    code = """
import copy, random, sys, numpy as np
from sdim import Circuit, Program, program
program._REPLAY_REFERENCE = False
c = Circuit(20, 2)
for _ in range(4):
    c.add_gate("H", list(range(20)))
    c.add_gate("CNOT", list(range(0, 20, 2)), list(range(1, 20, 2)))
    c.add_gate("N1", list(range(20)), prob=0.01, noise_channel="d")
    c.add_gate("M", list(range(20)))
p = Program(c)
for k in range(5):
    random.seed(k); np.random.seed(k)
    got = p.sample_measurements(7)
    random.seed(k); np.random.seed(k)
    assert np.array_equal(got, Program(copy.deepcopy(c)).sample_measurements(7))
print(bool(p._frame_cache.affine), "numba" in sys.modules)
"""
    # There is no model with numba's compiler off, so the child does not take that from a run without it.
    env = {name: value for name, value in os.environ.items() if name != "NUMBA_DISABLE_JIT"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env).stdout.split()
    assert out == ["True", "False"]
