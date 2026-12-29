"""Independent residue checks on partial byte transposes, including streamed output."""
import numpy as np
import pytest

from sdim import _backend


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(NATIVE is None or "avx2" not in _backend.native_supported_isas(), reason="needs AVX2")


@pytest.mark.parametrize("q", [3, 5, 7, 31, 125, 128])
@pytest.mark.parametrize("width", [15, 16, 17, 31, 32, 33, 65, 127, 442, 482, 1025])
def test_record_transpose_tails(q, width):
    rng = np.random.default_rng(71 * q + width)
    indices = np.arange(width, dtype=np.int64)
    ends = np.arange(width + 1, dtype=np.int64)
    constants = rng.integers(q, size=width, dtype=np.int64)
    plan = NATIVE.RecordRows(q, width, 8, ends, indices, np.ones(width, dtype=np.int64), constants)
    plan._choose_shifts(0)
    for shots in (15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 255, 256, 257, 513):
        area = rng.integers(q, size=shots * width + 3, dtype=np.uint8)
        given = area[1:-2].reshape(shots, width)
        expected = (given + constants) % q
        for dtype, stream in ((np.uint8, False), (np.uint8, True), (np.int32, False), (np.int64, True)):
            guard = np.full(shots * width + 7, 231, dtype=dtype)
            out = guard[3:-4].reshape(shots, width)
            plan.sample(5, 3, 128, shots, given, out, False, "avx2", stream)
            assert np.all(guard[:3] == 231) and np.all(guard[-4:] == 231)
            np.testing.assert_array_equal(out, expected)
        # Finishing the detector transpose before writing matters when the caller reuses its buffer.
        plan.sample(5, 3, 128, shots, given, given, False, "avx2", False)
        np.testing.assert_array_equal(given, expected)
