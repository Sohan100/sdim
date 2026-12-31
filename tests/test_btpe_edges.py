"""BTPE proposals near simultaneous branch and rounding boundaries."""
import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

_NATIVE = getattr(_backend._native(), "XdemShots", None)
pytestmark = pytest.mark.skipif(not hasattr(_NATIVE, "_draw_packed"), reason="needs short xDEM batches")


def _expected(n, seed, p):
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    counts = rng.binomial(n, p)
    ids = rng.integers(0, n, size=int(counts.sum()), dtype=np.int64)
    columns = np.zeros((n, len(p)), np.uint8)
    for i, part in enumerate(np.split(ids, np.cumsum(counts)[:-1])):
        if len(set(part)) < len(part):
            part = rng.choice(n, size=len(part), replace=False)
        columns[part, i] = 1
    return np.packbits(columns, axis=1, bitorder="little"), np.bitwise_xor.reduce(columns, axis=1, keepdims=True)


# Rates chosen by solving for the first proposal on the child-0 stream.
# Near a guard the helper may refuse, but the public draw must replay from
# the original seed, including the later inversion and complemented lines.
@pytest.mark.parametrize(("n", "seed", "rate"), [
    pytest.param(999, 0, .038, id="mode-rounded-up"),
    pytest.param(257, 2, .12015503875968991, id="mode-rounded-down"),
    pytest.param(1024, 0, .08156548110369671, id="span-integer"),
    pytest.param(1024, 171, .04499313191996762, id="squeeze-switch"),
    pytest.param(1024, 0, .0334989697278439, id="proposal-integer"),
    pytest.param(1024, 0, .035642701365155884, id="adjacent-mass"),
    pytest.param(1024, 2, .08270896785873666, id="tail-split"),
    pytest.param(1024, 7, .03506856937431333, id="box-edge"),
    pytest.param(1024, 82, .05973521102777478, id="triangle-edge"),
])
def test_btpe_guard_refuses_and_neighbors_replay(n, seed, rate):
    accepted = 0
    for offset in (0., -1e-6, 1e-6):
        rates = np.array([rate + offset, .01, .997])
        text = "".join(f"error({x:.17g}) D{i} L0\n" for i, x in enumerate(rates))
        draw = _NATIVE(*mx.read_xdem(text)._kernel_tables(), 4)
        d, o = np.full((n, 1), 0xA5, np.uint8), np.full((n, 1), 0x5A, np.uint8)
        ok = draw._draw_packed(seed, rates, 3, d, o, "scalar")
        if offset == 0:
            assert not ok
        expected = _expected(n, seed, rates)
        if ok:
            accepted += 1
            for got, want in zip((d, o), expected):
                np.testing.assert_array_equal(got, want)
        else:
            assert (d == 0xA5).all() and (o == 0x5A).all()
        public = mx.read_xdem(text).sample(n, seed=seed, threads=1, bit_packed=True)
        for got, want in zip(public, expected):
            np.testing.assert_array_equal(got, want)
    assert accepted  # At least one neighboring proposal uses BTPE.
