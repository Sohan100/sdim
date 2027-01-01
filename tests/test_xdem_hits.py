"""A warmed, private power-of-two draw must leave the same next PCG64 draw."""

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None, reason="requires a native xDEM prefix draw")


def _pair(seed):
    return tuple(np.random.Generator(np.random.PCG64(seed)) for _ in range(2))


@pytest.mark.parametrize("shots", [2, 4, 32, 512, 1024, 8192, 32768])
@pytest.mark.parametrize("extra", [0, 1, 2, 3])
def test_hits_and_next_draw(shots, extra):
    actual, reference = _pair(20261229 + shots + extra)
    n = 16384 + extra
    for rng in (actual, reference):
        rng.random(23)
        rng.integers(2**32, size=2, dtype=np.uint32)
    hits = mx._pcg_hits(native._xdem_pcg_shot_prefix, actual, shots, n)
    np.testing.assert_array_equal(hits, reference.integers(shots, size=n, dtype=np.int64))
    assert actual.bit_generator.state == reference.bit_generator.state
    np.testing.assert_array_equal(actual.integers(2**32, size=9, dtype=np.uint32),
                                  reference.integers(2**32, size=9, dtype=np.uint32))
    np.testing.assert_array_equal(actual.choice(shots, 2, replace=False), reference.choice(shots, 2, replace=False))


def test_refused_prefix_preserves_state_and_buffer():
    rng, _ = _pair(14)
    draw = native._xdem_pcg_shot_prefix
    for buffer in (False, True):
        if buffer:
            rng.integers(2**32, dtype=np.uint32)
        saved = rng.bit_generator.state
        for shots, n in [(1, 7), (3, 12), (1024, 4), (1023, 16386), (0, 100)]:
            assert mx._pcg_hits(draw, rng, shots, n) is None
        if buffer:
            assert mx._pcg_hits(draw, rng, 1024, 16388) is None
        assert rng.bit_generator.state == saved
    for out in (np.full(7, 5, np.int64), np.full(33, 5, np.uint8)[1:].view(np.int64)):
        old = out.copy()
        assert not draw(2, out, 0, 1, 2, 3)
        np.testing.assert_array_equal(old, out)


@pytest.mark.parametrize("shots", [1023, 1024, 1025, 4096])
def test_fired_redraw_and_fallback(monkeypatch, shots):
    a, b = _pair(71)
    p = np.tile(np.array([.0001, .0005, .001, .005]), 16386)
    calls = []
    original = mx._pcg_hits

    def observe(*args):
        calls.append(args[2:])
        return original(*args)

    mx._hits_compatible(native._xdem_pcg_shot_prefix, np.__version__)
    monkeypatch.setattr(mx, "_pcg_hits", observe)
    actual = mx._fired(a, shots, p, ranges=True, _compact=True)
    reference = mx._fired(b, shots, p, ranges=True)
    for arr, want in zip(actual, reference):
        np.testing.assert_array_equal(arr, want)
    assert a.bit_generator.state == b.bit_generator.state
    if (mx._draws_as_binomial(native.xdem_count_offsets)
            and mx._hits_compatible(native._xdem_pcg_shot_prefix, np.__version__)):
        assert bool(calls) == (shots in (1024, 4096))

    # Replacing the public draw hook must suppress the prefix.
    calls.clear()
    a, b = _pair(313)
    monkeypatch.setattr(mx, "_try_count_offsets", lambda *args: None)
    actual = mx._fired(a, shots, p, ranges=True, _compact=True)
    reference = mx._fired(b, shots, p, ranges=True)
    assert not calls and a.bit_generator.state == b.bit_generator.state
    for arr, want in zip(actual, reference):
        np.testing.assert_array_equal(arr, want)
