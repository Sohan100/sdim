"""Two-word projected xDEM laws vs independent unprojected and padded plans."""
import random

import numpy as np
import pytest

from sdim import _backend

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "XdemShots"), reason="needs native xDEM")


def _linear(images, g):
    result = 0
    while g:
        result ^= images[(g & -g).bit_length()-1]
        g &= g-1
    return result


def _plan(width, gauges, images, pad=0):
    size = len(gauges)
    words = (width+63)//64
    cols = np.arange(size, dtype=np.int64)
    ptr = np.arange(size+1, dtype=np.int64)
    gauge = np.zeros((size+pad, 1), np.uint64)
    image = np.zeros((size+pad, words), np.uint64)
    signs = np.arange(size+pad, dtype=np.int64) % 2
    for i, (g, x) in enumerate(zip(gauges, images)):
        gauge[i, 0] = g
        for j in range(words):
            image[i, j] = (x >> (64*j)) & (2**64-1)
    if pad:
        # Gauge zero cannot map to a nonzero image. This unused axis
        # defeats the certificate without changing any firing.
        image[-1, 0] = 1
    return NATIVE.XdemShots(ptr, (cols*13+2) % width, ptr, cols, 1+2*((cols//2) % 2),
                             ptr, (cols+1) % size, image, gauge, signs, width)


@pytest.mark.parametrize("nd,no", [(64, 1), (107, 0), (107, 1), (119, 9)])
@pytest.mark.parametrize("kind", ["equal", "full", "dependent", "sparse", "free"])
def test_projected_gauge_laws(nd, no, kind):
    rng = random.Random(718 + nd)
    width = nd+no
    images = [rng.getrandbits(width) | 1 for _ in range(64)]
    if kind == "equal":
        gauges = [2**64-1] * 72
    elif kind == "full":
        gauges = [1 << j for j in range(64)] + [rng.getrandbits(64) for _ in range(8)]
    elif kind == "dependent":
        gauges = [rng.getrandbits(64) for _ in range(18)] * 4
    elif kind == "sparse":
        gauges = [(1 << 63) ^ rng.getrandbits(9) for _ in range(72)]
    else:
        gauges = [(rng.getrandbits(5) << 55) | (1 << 63) for _ in range(72)]
    readout = [_linear(images, g) for g in gauges]
    k = len(gauges)
    projected = _plan(width, gauges, readout)
    rejected = _plan(width, gauges, readout, pad=1)
    general = _plan(width, gauges, readout, pad=129-k)
    for n in (257, 1025):
        # Include a full-rank call (64 possible pivots), null columns,
        # halved weights, repeated laws and a partial last coin stream.
        groups = [[0] for _ in range(k)]
        for s in range(1, n):
            for j in rng.sample(range(k), 2 + rng.randrange(10)):
                groups[j].append(s)
        ids = np.array([s for rows in groups for s in rows], np.int64)
        first = np.cumsum([0] + list(map(len, groups)), dtype=np.int64)
        prefix = np.array([0xffff, 0xbad, 0xacf, 0], np.uint32)
        expected = np.full((n, width), 0xa5, np.uint8)
        general.draw(ids, first, 0, n, prefix, nd, expected, None, "scalar")
        for plan in (rejected, projected):
            for isa in {"scalar", _backend.native_isa()}:
                got = np.full_like(expected, 0x5a)
                plan.draw(ids, first, 0, n, prefix, nd, got, None, isa)
                np.testing.assert_array_equal(got, expected)
