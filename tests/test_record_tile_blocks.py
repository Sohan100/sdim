"""Record byte transposes across private block sizes, strides and dispatch cutovers."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import _backend


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(NATIVE is None or "avx2" not in _backend.native_supported_isas(), reason="needs AVX2")


def _array(values):
    return np.array(values, np.int64)


def _plan(q, n, *, links=()):
    ends, ids, factors = [0], [], []
    earlier = dict(links)
    for j in range(n):
        if j in earlier:
            ids.append(earlier[j])
            factors.append(q-1)
        ids.append(j)
        factors.append(1)
        ends.append(len(ids))
    constants = (np.arange(n, dtype=np.int64)*3+4) % q
    plan = NATIVE.RecordRows(q, n, 8, _array(ends), _array(ids), _array(factors), constants)
    plan._choose_shifts(0)
    return plan, constants


def _sample(plan, given, out, *, isa="avx2", stream=False):
    assert plan.sample(5, 3, 128, len(out), given, out, False, isa, stream)


@pytest.mark.parametrize("width", [4097, 4111, 4112, 4113, 4127, 4128, 4129])
@pytest.mark.parametrize("q", [5, 128])
def test_many_blocks_cross_the_megabyte_threshold(width, q):
    # 4097 * 256 bytes exceeds kPlainBytes. Test 4 complete blocks
    # plus tails on both sides of the 16- and 32-byte boundaries.
    links = [(1024, 0), (2048, 1024), (3072, 1023), (4096, 2048)]
    p, c = _plan(q, width, links=links)
    count = 257
    room = np.random.default_rng(q+width).integers(q, size=count * width+9, dtype=np.uint8)
    given = room[2:-7].reshape(count, width)
    snapshot = given.copy()
    expected = (given + c) % q
    for j, k in links:
        expected[:, j] = (expected[:, j] + expected[:, k]) % q
    for dtype, stream in ((np.uint8, False), (np.uint8, True), (np.uint16, False), (np.int32, True)):
        result = np.full(count * width+11, 231, dtype)
        out = result[3:-8].reshape(count, width)
        _sample(p, given, out, stream=stream)
        np.testing.assert_array_equal(out, expected)
        assert (result[:3] == 231).all() and (result[-8:] == 231).all()
        np.testing.assert_array_equal(given, snapshot)
    _sample(p, given, given)
    np.testing.assert_array_equal(given, expected)


@pytest.mark.parametrize("q", [7, 128, 129, 32768, 32769])
@pytest.mark.parametrize("count", [31, 32, 33, 256, 257])
def test_input_and_output_strides_may_differ(q, count):
    n, cols = 1031, 1241
    leaders = np.arange(n, dtype=np.int64)
    leaders += leaders // 5
    plan = NATIVE.RecordRows(q, cols, 8, np.arange(n+1, dtype=np.int64), leaders,
                             np.ones(n, np.int64), np.zeros(n, np.int64))
    plan._choose_shifts(0)
    raw = np.uint8 if q <= 128 else np.uint16 if q <= 32768 else np.uint32
    det = np.random.default_rng(q).integers(q, size=(count, n), dtype=raw)
    control = np.empty((count, cols), np.uint32)
    _sample(plan, det, control, isa="scalar")
    np.testing.assert_array_equal(control[:, leaders], det)
    for stream in (False, True):
        actual = np.empty_like(control)
        _sample(plan, det, actual, stream=stream)
        np.testing.assert_array_equal(actual, control)


@pytest.mark.parametrize("offset", [-33, -5, 0, 5, 33])
@pytest.mark.parametrize("count", [255, 256, 257, 513])
def test_partial_overlap_preserves_the_existing_chunk_order(offset, count):
    # Only full in-place use assumes a pre-call snapshot. Partial aliasing
    # can modify a later input chunk before either implementation reads it.
    q, width = 7, 33
    plan, constants = _plan(q, width)
    base = np.random.default_rng(6538).integers(q, size=(count+2)*width, dtype=np.uint8)
    results = []
    for isa in ("scalar", "avx2"):
        data = base.copy()
        det = data[width:-width].reshape(count, width)
        out = data[width+offset:width+offset+count*width].reshape(count, width)
        _sample(plan, det, out, isa=isa)
        if not offset:
            np.testing.assert_array_equal(out, (base[width:-width].reshape(count, width) + constants) % q)
        results.append(data)
    np.testing.assert_array_equal(*results)


def test_concurrent_automatic_and_forced_dispatch():
    q, width, count = 7, 1301, 257
    plan, constants = _plan(q, width)
    given = np.random.default_rng(431).integers(q, size=(count, width), dtype=np.uint8)
    expected = (given + constants) % q

    def draw(k):
        plan._choose_shifts(k % 3 - 1)
        out = np.empty_like(given)
        _sample(plan, given, out, stream=bool(k % 2))
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(draw, range(12)):
            np.testing.assert_array_equal(rows, expected)
