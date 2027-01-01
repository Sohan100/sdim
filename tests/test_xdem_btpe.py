"""BTPE counts must leave the following inversions, hit IDs and redraws in sync."""

from __future__ import annotations

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


_NATIVE = getattr(_backend._native(), "XdemShots", None)
pytestmark = pytest.mark.skipif(not hasattr(_NATIVE, "_draw_packed"), reason="needs native short batches")


def _columns(n, seed, p):
    """One detector per line, in a single little-endian byte."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    counts = rng.binomial(n, p)
    ids = rng.integers(n, size=int(counts.sum()), dtype=np.int64)
    expected = np.zeros((n, 1), np.uint8)
    for i, row in enumerate(np.split(ids, np.cumsum(counts)[:-1])):
        if len(set(row)) < len(row):
            row = rng.choice(n, size=len(row), replace=False)
        expected[row, 0] |= 1 << i
    return expected


@pytest.mark.parametrize("n", [61, 64, 65, 127, 256, 257, 1024])
def test_btpe_stream_includes_complements_redraws_and_later_inversion(n):
    p = np.array([.5, .496, .503, 0., 1., .01, .99, .5])
    text = "".join(f"error({rate:.17g}) D{i}\n" for i, rate in enumerate(p))
    draw = _NATIVE(*mx.read_xdem(text)._kernel_tables(), 8)
    for seed in (1, 5, 7):
        d, o = np.full((n, 1), 0xA5, np.uint8), np.empty((n, 0), np.uint8)
        assert draw._draw_packed(seed, p, 8, d, o, "scalar")
        expected = _columns(n, seed, p)
        np.testing.assert_array_equal(d, expected)
        np.testing.assert_array_equal(mx.read_xdem(text).sample(n, seed=seed, bit_packed=True)[0], expected)


@pytest.mark.parametrize("p, seed", [(.5, 4), (.05, 33), (.95, 33)])
def test_btpe_squeeze_agrees_on_both_sides_of_the_mass_test(p, seed):
    # Seed 4 accepts in the squeeze band. Seed 33 rejects and proposes
    # again. Include later counts, hit IDs, collisions and the complement.
    rates = np.array([p, .01, .02])
    text = "".join(f"error({rate:.17g}) D{i} L0\n" for i, rate in enumerate(rates))
    draw = _NATIVE(*mx.read_xdem(text)._kernel_tables(), 4)
    d, o = np.full((1024, 1), 0xA5, np.uint8), np.full((1024, 1), 0x5A, np.uint8)
    assert draw._draw_packed(seed, rates, 3, d, o, "scalar")
    expected = _columns(1024, seed, rates)
    np.testing.assert_array_equal(d, expected)
    np.testing.assert_array_equal(o, np.unpackbits(expected, axis=1).sum(axis=1, keepdims=True) % 2)
    actual = mx.read_xdem(text).sample(1024, seed=seed, threads=1, bit_packed=True)
    np.testing.assert_array_equal(actual[0], d)
    np.testing.assert_array_equal(actual[1], o)


@pytest.mark.parametrize("p, seed", [(.5, 552), (.2, 1869), (.8, 2167), (30 / 1024, 1), (1 - 30 / 1024, 1)])
def test_btpe_stirling_and_mean_cutoffs_replay_every_line(p, seed):
    # At seed 552 the proposal is between the two Stirling thresholds.
    # The next two are near a comparison. Never publish partial rows.
    rates = np.array([p, .01, .02])
    text = "".join(f"error({rate:.17g}) D{i} L0\n" for i, rate in enumerate(rates))
    draw = _NATIVE(*mx.read_xdem(text)._kernel_tables(), 4)
    d, o = np.full((1024, 1), 0xA5, np.uint8), np.full((1024, 1), 0x5A, np.uint8)
    assert not draw._draw_packed(seed, rates, 3, d, o, "scalar")
    assert (d == 0xA5).all() and (o == 0x5A).all()
    expected = _columns(1024, seed, rates)
    parity = np.unpackbits(expected, axis=1).sum(axis=1, keepdims=True) % 2
    actual = mx.read_xdem(text).sample(1024, seed=seed, bit_packed=True)
    np.testing.assert_array_equal(actual[0], expected)
    np.testing.assert_array_equal(actual[1], parity)
