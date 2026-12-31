"""The cached AVX2 expansion must stop before the end of both field arrays."""
import numpy as np
import pytest

from sdim import _backend


@pytest.mark.skipif("avx2" not in _backend.native_supported_isas(), reason="needs the AVX2 writer")
@pytest.mark.parametrize("columns", [
    32, 33, 34, 39, 56, 63, 64, 65, 72, 79, 80, 95, 96, 97, 120, 127, 128, 129,
    160, 192, 200, 255, 256, 257, 264, 480, 510, 511, 512, 513,
])
def test_aligned_expansion(columns):
    rng = np.random.default_rng(7224 + columns)
    write = _backend._native().write_event_rows
    for first in (0, 3, 8, 16, 64):
        for shots in (1, 2, 3, 17, 256):
            widths = (first, columns) if first else (columns, 1)
            used = (sum(widths) + 7) // 8
            pitch = used + int(shots == 17) * 7
            bits = rng.integers(256, size=(shots, pitch), dtype=np.uint8)
            ref = np.unpackbits(bits, count=sum(widths), axis=1, bitorder="little")
            offset = 1 + (columns + shots) % 32
            storage = [np.full(shots * size + 64, 0xDC, np.uint8) for size in widths]
            out = [a[offset:offset + shots * n].reshape(shots, n) for n, a in zip(widths, storage)]
            write(bits, 0, *out, *widths, False, False, "avx2")
            np.testing.assert_array_equal(np.concatenate(out, axis=1), ref)
            for array, target in zip(storage, out):
                assert (array[:offset] == 0xDC).all()
                assert (array[offset + target.size:] == 0xDC).all()
