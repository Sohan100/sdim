"""The compact plain XOR may clear outputs only after it owns all input indices."""
import numpy as np
import pytest

from sdim import _backend

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_xdem_short_plan"), reason="needs native xDEM")


def _even_plan(width):
    ptr = np.arange(4, dtype=np.int64)
    idx = np.array([0, width-1, width//2], dtype=np.int64)
    axis = np.zeros(3, np.int64)
    # The even exponent contributes an image shift but no coin.
    return NATIVE.XdemShots(ptr, idx, ptr, axis, np.full(3, 2, np.int64), ptr, axis,
                             np.array([[1]], np.uint64), np.array([[1]], np.uint64),
                             np.array([0], np.int64), width)


@pytest.mark.parametrize("which", ["fs", "first"])
def test_private_plain_output_aliases_firings(which):
    plan = _even_plan(8)
    fs = np.array([1, 4, 7, 10], np.int64)
    first = np.array([0, 1, 3, 4], np.int64)
    prefix = np.array([11, 12, 13, 14], np.uint32)
    expected = np.empty((32, 1), np.uint8)
    obs = np.empty((32, 0), np.uint8)
    plan.draw(fs, first, 0, 32, prefix, 8, expected, obs, "scalar")
    assert expected.any()
    aliased = (fs if which == "fs" else first).view(np.uint8).reshape(32, 1)
    plan.draw(fs, first, 0, 32, prefix, 8, aliased, obs, "scalar")
    np.testing.assert_array_equal(aliased, expected)


@pytest.mark.parametrize("nd,no", [(0, 8), (1, 1), (9, 7), (17, 8), (26, 0), (32, 8)])
def test_private_plain_short_even_turns(nd, no):
    plan = _even_plan(nd+no)
    rates = np.array([.01, .998, 1.])
    for n, seed in [(2, 1), (32, 0), (1024, 2**64-1)]:
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
        counts = rng.binomial(n, rates)
        fs = rng.integers(n, size=counts.sum(), dtype=np.int64)
        first = np.cumsum(np.r_[0, counts], dtype=np.int64)
        for a, b in zip(first, first[1:]):
            if len(set(fs[a:b])) < b-a:
                fs[a:b] = rng.choice(n, size=b-a, replace=False)
        prefix = np.random.SeedSequence(seed, spawn_key=(1,)).pool
        dense = np.empty((n, nd+no), np.uint8)
        plan.draw(fs, first, 0, n, prefix, nd, dense, None, "scalar")
        ds, os = [np.full((n, (w+7)//8), 0xa5, np.uint8) for w in (nd, no)]
        assert plan._draw_packed(seed, rates, nd, ds, os, "scalar")
        for got, bits in ((ds, dense[:, :nd]), (os, dense[:, nd:])):
            np.testing.assert_array_equal(got, np.packbits(bits, axis=1, bitorder="little"))
