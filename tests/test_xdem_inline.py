"""Check short packed rows against dense, padded draws on a fresh native plan."""
from pathlib import Path

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "XdemShots"), reason="needs native xDEM")
PREFIX = np.array([731, 41, 53, 97], dtype=np.uint32)
FILES = sorted((Path(__file__).parent / "testdata" / "xtim" / "xdem").glob("*.xdem"))


def _check(plan, reference, nd, no, n, ids, lo=0):
    # Include repeated lines and invalid shot IDs. Padding the draw after
    # n leaves all earlier coin streams unchanged, even on a partial tile.
    fs = np.asarray([s for group in ids for s in group], dtype=np.int64)
    first = np.cumsum([0] + list(map(len, ids)), dtype=np.int64)
    dense = np.full((lo+1025, nd+no), 0xa5, np.uint8)
    reference.draw(fs, first, lo, lo+1025, PREFIX, nd, dense, None, "scalar")
    for isa in {"scalar", _backend.native_isa()}:
        outputs = [np.full((lo+n+1, (k+7)//8), 0xa5, np.uint8) for k in (nd, no)]
        plan.draw(fs, first, lo, lo+n, PREFIX, nd, *outputs, isa)
        for got, bits in zip(outputs, (dense[:, :nd], dense[:, nd:])):
            assert (got[:lo] == 0xa5).all() and (got[-1] == 0xa5).all()
            want = np.packbits(bits[lo:lo+n], axis=1, bitorder="little")
            np.testing.assert_array_equal(got[lo:lo+n], want)


@pytest.mark.parametrize("nd,no", [
    (0, 1), (1, 0), (8, 8), (9, 1), (17, 7), (26, 0), (32, 8), (33, 1), (41, 0), (56, 8),
    (63, 1), (64, 0), (64, 1), (65, 0), (107, 1), (128, 0), (129, 1), (191, 2), (192, 8),
    (249, 7), (256, 0), (17, 9),
])
@pytest.mark.parametrize("plain", [False, True])
def test_short_output_splits_restarts_and_reuse(nd, no, plain):
    k, width = 20, nd+no
    ptr = np.arange(k+1, dtype=np.int64)
    line = ptr[:-1]
    image = np.zeros((k, (width+63)//64), np.uint64)
    for i in range(k):
        bit = (width-1-3*i) % width
        image[i, bit//64] = 1 << (bit % 64)
    gauge = np.array([[(5 << (i % 9)) ^ (1 << 63)] for i in range(k)], np.uint64)
    exponent = np.full(k, 2, np.int64) if plain else 1+2*(line % 2)
    target = (width-1-7*line) % width
    args = ptr, target, ptr, line, exponent, ptr, (line+1) % k, image, gauge, line % 2, width
    plan, reference = NATIVE.XdemShots(*args), NATIVE.XdemShots(*args)
    for count in (0, 1, 12, 13, 20, 1):
        ids = [[0, 255, 256, 1023, -1, 1024] if i < count else [] for i in range(k)]
        _check(plan, reference, nd, no, 1024, ids)
    _check(plan, reference, nd, no, 2, [[0, 0, 1]]*k)
    _check(plan, reference, nd, no, 257, [[-2**63, 0, 255, 256, 511, 512, 513, 2**63-1]]*k, lo=256)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_grouped_reader_rows_match_dense_reference(path):
    model = mx.XdemModel.from_file(path, sampler_only=True)
    nd, no = model.num_detectors, model.num_observables
    args = (*model._kernel_tables(), nd+no)
    plan, reference = NATIVE.XdemShots(*args), NATIVE.XdemShots(*args)
    rng = np.random.default_rng(781)
    p = np.array([line.p for line in model.lines])
    for n in (32, 1024, 257, 1024):
        # Deliberately keep collisions so file order and duplicates matter.
        ids = [rng.integers(n, size=k) for k in rng.binomial(n, p)]
        _check(plan, reference, nd, no, n, ids)
