"""Rows from contiguous detector additions agree with both existing kernels and a modular oracle."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import _backend

NATIVE = _backend._native()
ISA = "avx2" if "avx2" in _backend.native_supported_isas() else "scalar"
pytestmark = pytest.mark.skipif(NATIVE is None, reason="needs native record rows")


def _check_selected(plan):
    # AVX2 by itself need not have the extra BMI and LZCNT features required by record shifts.
    plan._choose_shifts(1)
    supported = plan._shifted(ISA)
    plan._choose_shifts(-1)
    assert plan._shifted(ISA) == supported


def _plan(q, lag=26, *, edit=None, mutate=False):
    # Alternating previous and penultimate rounds, with direct detectors in between.
    lags = [0] * (3 * lag + 1) + [lag] * lag + [0] * lag
    lags += ([lag] * lag + [2 * lag] * lag) * max(25, 512 // lag)
    lags += [0] * (7 if edit == "tail" else lag + 1)
    n = len(lags)
    ends, rows, factors, constants = [0], [], [], [0] * n
    for j, distance in enumerate(lags):
        if distance:
            if j == 3 * lag + 1 and edit == "two":
                rows.append(j - distance - 1)
                factors.append(2)
            rows.append(j - distance)
            factors.append({"negative": 1, "scale": 3}.get(edit, q - 1))
        rows.append(j)
        factors.append(1)
        ends.append(len(rows))
    if edit == "constant":
        constants[n // 2] = 2
    arrays = [np.array(a, np.int64) for a in (ends, rows, factors, constants)]
    plan = NATIVE.RecordRows(q, n, 64, *arrays)
    if mutate:
        # Inputs are copied before lazy shift preparation, even on simultaneous first calls.
        for a in arrays:
            a.fill(0)
    return plan, lags


def _sample(plan, det, out, *, stream=False, isa=ISA):
    assert plan.sample(123, 457, 64, len(out), det, out, False, isa, stream)


def _expected(q, lags, det):
    x = det.astype(np.uint64)
    for j, distance in enumerate(lags):
        if distance:
            x[:, j] = (x[:, j] + x[:, j - distance]) % q
    return x


@pytest.mark.parametrize("q", [32769, 65537, 2147483629, 2**31 - 1])
@pytest.mark.parametrize("lag,shots", [(7, 65), (8, 64), (9, 127), (15, 63), (16, 65), (26, 257), (33, 129)])
def test_addition_run_boundaries(q, lag, shots):
    plan, lags = _plan(q, lag, mutate=True)
    n = len(lags)
    rng = np.random.default_rng(q)
    det = rng.integers(q, size=(shots, n), dtype=np.uint32)
    det[::5] = q - 1
    det[1::5] = 0
    before = det.copy()
    expected = _expected(q, lags, det)
    if lag == 26:
        assert n == 1458
        _check_selected(plan)
    for way, dtype, stream in ((-1, np.uint32, True), (-1, np.int64, False), (-1, np.uint16, False),
                               (-1, np.uint8, True), (1, np.uint32, False), (0, np.uint32, False)):
        plan._choose_shifts(way)
        room = np.full(5 + shots * n, 0x5A, dtype=dtype)
        out = room[2:-3].reshape(shots, n)
        _sample(plan, det, out, stream=stream)
        np.testing.assert_array_equal(out, expected.astype(dtype))
        assert np.all(room[:2] == 0x5A) and np.all(room[-3:] == 0x5A)
    np.testing.assert_array_equal(det, before)


@pytest.mark.parametrize("edit", [None, "constant", "negative", "scale", "two", "tail"])
def test_irregular_or_absent_detectors(edit):
    q = 65537
    plan, lags = _plan(q, edit=edit)
    n = len(lags)
    # Only compare out-of-range raw words in cases where both calls use the shift algorithm.
    shifted = plan._shifted(ISA)
    backing = bytearray(65 * n * 4 + 1)
    values = np.ndarray((65, n), np.uint32, buffer=backing, offset=int(shifted))
    values[:] = np.random.default_rng(555).integers(q, size=values.shape, dtype=np.uint32)
    for mode in ("ordinary", "absent", "out-of-range"):
        if mode == "out-of-range":
            if not shifted:
                continue
            values[::3, -2] = 2**32 - 1
            values[1::3, 3] = q
        det = None if mode == "absent" else values
        result = []
        for way in (1, -1):
            plan._choose_shifts(way)
            out = np.empty_like(values)
            _sample(plan, det, out)
            result.append(out)
        np.testing.assert_array_equal(*result)


@pytest.mark.parametrize("offset", [-1457, -3, 0, 5, 1458])
def test_input_output_overlap(offset):
    q = 2147483629
    plan, lags = _plan(q)
    n, count = len(lags), 65
    a = np.random.default_rng(21).integers(q, size=n * (count + 2), dtype=np.uint32)
    outputs = []
    for way in (1, -1):
        plan._choose_shifts(way)
        room = a.copy()
        det = room[n:n + n * count].reshape(count, n)
        out = room[n + offset:n + offset + n * count].reshape(count, n)
        _sample(plan, det, out)
        outputs.append(room)
    np.testing.assert_array_equal(*outputs)


def test_shared_first_use():
    q = 2147483629
    plan, lags = _plan(q, mutate=True)
    det = np.random.default_rng(q).integers(q, size=(65, len(lags)), dtype=np.uint32)
    expected = _expected(q, lags, det)

    def draw(i):
        out = np.empty_like(det)
        _sample(plan, det, out, stream=bool(i % 2))
        return out

    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(draw, range(12)):
            np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("q", [3, 7, 127, 128, 129, 257, 32749, 32768])
@pytest.mark.parametrize("lag", [15, 16, 17, 26, 32])
def test_addition_runs_narrow(q, lag):
    plan, lags = _plan(q, lag, mutate=True)
    n, count = len(lags), 65
    dtype = np.uint8 if q <= 128 else np.uint16
    values = np.random.default_rng(q).integers(q, size=(count, n), dtype=dtype)
    values[::4] = q - 1
    values[1::4] = 0
    before = values.copy()
    expected = _expected(q, lags, values)
    for outtype, stream in ((dtype, False), (np.uint32, True)):
        room = np.full(count * n + 7, 0x5A, dtype=outtype)
        out = room[3:-4].reshape(count, n)
        _sample(plan, values, out, stream=stream)
        np.testing.assert_array_equal(out, expected)
        assert np.all(room[:3] == 0x5A) and np.all(room[-4:] == 0x5A)
    np.testing.assert_array_equal(values, before)
    if lag == 26:
        _check_selected(plan)
    if not plan._shifted(ISA):
        return
    # Private callers can provide non-canonical residues and partially overlapping buffers.
    values[::3, -2] = np.iinfo(dtype).max
    values[1::3, 3] = q
    results = []
    for way in (1, -1):
        plan._choose_shifts(way)
        room = np.zeros(count * n + 5, dtype)
        room[:-5] = values.ravel()
        _sample(plan, room[:-5].reshape(count, n), room[5:].reshape(count, n))
        results.append(room)
    np.testing.assert_array_equal(*results)


@pytest.mark.parametrize("q", [3, 257, 65537])
def test_detector_additions_keep_the_other_isas(q):
    plan, lags = _plan(q, 26)
    small = np.uint8 if q == 3 else np.uint16 if q == 257 else np.uint32
    det = np.random.default_rng(q + 1).integers(q, size=(65, len(lags)), dtype=small)
    expected = _expected(q, lags, det)
    for isa in _backend.native_supported_isas():
        for way in (0, 1, -1):
            plan._choose_shifts(way)
            if not way or isa in ("scalar", "sse2"):
                assert not plan._shifted(isa)
            out = np.empty_like(det)
            _sample(plan, det, out, isa=isa)
            np.testing.assert_array_equal(out, expected)
