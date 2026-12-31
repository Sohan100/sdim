"""An inactive prefix advances precisely the same PCG64 stream as NumPy."""

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


_NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(_NATIVE, "_xdem_one_as_read"), reason="needs native xDEM reader")


def _rng(seed):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(0,))))


def _check(p, seed):
    # One independent bit for every Bernoulli. Make following words
    # observable even when a zero rate consumes no word or a tie restarts.
    want = _rng(seed).binomial(1, p).astype(np.uint8)[None, :]
    packed = np.packbits(want, bitorder="little", axis=1)
    model = mx.read_xdem("".join(f"error({rate:.17g}) D{i}\n" for i, rate in enumerate(p)))
    eager, flat = model._as_read("xdem_one")
    for draw in (eager, _NATIVE._xdem_one_as_read):
        got = np.zeros_like(want)
        draw(seed, *flat, got, None)
        np.testing.assert_array_equal(got, want)
    for threads in (None, 1):
        dets, obs = model.sample(1, seed=seed, threads=threads, bit_packed=True)
        np.testing.assert_array_equal(dets, packed)
        assert obs.shape == (1, 0)


@pytest.mark.parametrize("size", [127, 128, 129, 130, 131, 132, 471, 3243])
@pytest.mark.parametrize("seed", [0, 2**32, 2**64 - 1])
def test_quiet_prefix_at_each_tail_length_and_late_hit(size, seed):
    p = np.full(size, 1e-9)
    _check(p, seed)
    p[-9:] = [0., 0.25, 0.5, 1., 0.51, 0.001, 0.75, 0.49, 0.4]
    _check(p, seed)


@pytest.mark.parametrize("lane", range(4))
def test_group_with_zero_complement_or_boundary_restarts_at_its_first_word(lane):
    seed = 37
    u = _rng(seed).random(192)
    i = next(i for i in range(64 + lane, 128, 4) if 0.5 < u[i] < .9)
    p = np.full(len(u), 1e-9)
    p[i+1:] = np.linspace(.15, .85, len(u)-i-1)
    for rate in (0., 1., .75, 1-u[i], 1-u[i]-5e-11, 1-u[i]+5e-11):
        p[i] = rate
        _check(p, seed)
