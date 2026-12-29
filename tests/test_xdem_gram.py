"""The two-word xDEM solver vs the same law forced through the general four-word plan."""
from pathlib import Path

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "XdemShots"), reason="needs native xDEM")


def _draws(args, nd, no, fs, first):
    *cols, image, gauge, sign, n = args
    assert 64 < max(n, len(image)) <= 128 and n == nd + no
    extra = 129 - len(image)
    # No line references any padded axis. Images, labels and columns
    # have identical indices. Only the compiled word count changes.
    wide = NATIVE.XdemShots(*cols, np.pad(image, ((0, extra), (0, 0))),
                            np.pad(gauge, ((0, extra), (0, 0))), np.pad(sign, (0, extra)), n)
    short = NATIVE.XdemShots(*args)
    prefix = np.array([0xace, 0xbad, 0xdef, 0xffff], np.uint32)
    for isa in {"scalar", _backend.native_isa()}:
        for shots in (1024, 1025, 257):
            want = np.full((shots, n), 99, np.uint8)
            got = np.full_like(want, 53)
            wide.draw(fs, first, 0, shots, prefix, nd, want, None, "scalar")
            short.draw(fs, first, 0, shots, prefix, nd, got, None, isa)
            np.testing.assert_array_equal(got, want)
            ds, os = [np.full((shots, (k+7)//8), 0xa5, np.uint8) for k in (nd, no)]
            short.draw(fs, first, 0, shots, prefix, nd, ds, os, isa)
            for output, columns in ((ds, want[:, :nd]), (os, want[:, nd:])):
                np.testing.assert_array_equal(output, np.packbits(columns, axis=1, bitorder="little"))


@pytest.mark.parametrize("width,axes", [(17, 65), (65, 7), (107, 72), (128, 127)])
@pytest.mark.parametrize("shape", ["identical", "paired", "random", "sparse"])
def test_duplicate_and_cancelled_gauge_columns(width, axes, shape):
    rng = np.random.default_rng(581 + axes)
    count = 43
    image = rng.bit_generator.random_raw((axes, (width+63)//64))
    if width % 64:
        image[:, -1] &= np.uint64((1 << (width % 64))-1)
    gauge = rng.bit_generator.random_raw((axes, 1))
    if shape == "identical":
        gauge[:] = np.uint64(2**64-1)
    elif shape == "paired":
        gauge &= np.uint64(0x5555555555555555)
        gauge |= gauge << np.uint64(1)
    elif shape == "sparse":
        gauge &= np.uint64((1 << 63) | 0x3033)
    sign = rng.integers(0, 2, axes, dtype=np.int64)
    ptr = np.arange(count+1, dtype=np.int64)
    idx = rng.integers(width, size=count, dtype=np.int64)
    x = rng.integers(axes, size=count, dtype=np.int64)
    rot = np.concatenate([rng.choice(axes, min(9, axes), replace=False) for _ in range(count)]).astype(np.int64)
    exp = rng.choice(np.array([1, 2, 3], np.int64), size=len(rot))
    k = min(9, axes)
    rot[k:2*k] = rot[:k]
    exp[k:2*k] = exp[:k]
    args = ptr, idx, ptr * min(9, axes), rot, exp, ptr, x, image, gauge, sign, width
    # One shot per line, a cancelled pair, then random multi-line shots.
    ids = [[i, count if i < 2 else 2*count+i, *rng.integers(3*count, 1025, size=61)]
           for i in range(count)]
    fs = np.array(ids, dtype=np.int64).ravel()
    _draws(args, width-1, 1, fs, ptr * len(ids[0]))


@pytest.mark.parametrize("name", ["cultivation_d5", "color5_cultivation"])
def test_two_word_examples_against_padded_solver(name):
    path = Path(__file__).parent / "testdata" / "xtim" / "xdem" / (name + ".xdem")
    model = mx.XdemModel.from_file(path, sampler_only=True)
    nd, no = model.num_detectors, model.num_observables
    args = (*model._kernel_tables(), nd+no)
    rng = np.random.default_rng(701)
    counts = rng.binomial(1024, np.array([line.p for line in model.lines]))
    fs = rng.integers(0, 1024, size=counts.sum(), dtype=np.int64)
    first = np.cumsum(np.r_[0, counts], dtype=np.int64)
    _draws(args, nd, no, fs, first)
