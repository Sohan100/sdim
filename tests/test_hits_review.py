"""Independent prefix-draw checks for SDIM's compact xDEM sampler."""

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

native = _backend._native()
prefix = getattr(native, "_xdem_pcg_shot_prefix", None)
pytestmark = pytest.mark.skipif(prefix is None, reason="requires native PCG64 hit prefixes")


def _rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def test_native_words_at_wrap_and_output_boundaries():
    # Set the full public state without depending on the size of SeedSequence's entropy.
    rng = _rng(37)
    limit = (1 << 128) - 1
    mask = (1 << 64) - 1
    target = np.full(266, -1, np.int64)
    for state, inc in ((0, 1), (limit, limit), ((1 << 127) + 123, (1 << 126) + 1)):
        for exponent in range(1, 16):
            shots = 1 << exponent
            rng.bit_generator.state = dict(rng.bit_generator.state,
                                           state=dict(state=state, inc=inc), has_uint32=0, uinteger=0)
            for count in (4, 264):
                target[:] = -1
                assert prefix(shots, target[1:count+1], state & mask, state >> 64, inc & mask, inc >> 64)
                assert target[0] == -1 and np.all(target[count+1:] == -1)
                oracle = _rng(0)
                oracle.bit_generator.state = rng.bit_generator.state
                expected = oracle.integers(shots, size=count, dtype=np.int64)
                np.testing.assert_array_equal(target[1:count+1], expected)


@pytest.mark.parametrize("n", [5, 6, 7, 8, 16384, 16385, 16386, 16387])
def test_tail_restores_explicit_stale_uint32_after_large_jump(n):
    a, b = _rng(5), _rng(5)
    for rng in (a, b):
        rng.bit_generator.advance((1 << 111) + 237)
        rng.bit_generator.state = dict(rng.bit_generator.state, has_uint32=0, uinteger=0xACED1234)
    actual = mx._pcg_hits(prefix, a, 32768, n)
    np.testing.assert_array_equal(actual, b.integers(32768, size=n, dtype=np.int64))
    assert a.bit_generator.state == b.bit_generator.state
    np.testing.assert_array_equal(a.bit_generator.random_raw(8), b.bit_generator.random_raw(8))


def _supported():
    if not mx._draws_as_binomial(native.xdem_count_offsets) or not mx._hits_compatible(prefix, np.__version__):
        pytest.skip("requires NumPy-compatible binomial and prefix draws")


def _compare(seed, shots, p):
    actual, reference = _rng(seed), _rng(seed)
    got = mx._fired(actual, shots, p, ranges=True, _compact=True)
    want = mx._fired(reference, shots, p, ranges=True)
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a, b)
    assert actual.bit_generator.state == reference.bit_generator.state
    return len(got[0])


def test_replaced_prefix_or_failed_probe_cannot_touch_live_draw(monkeypatch):
    _supported()
    p = np.full(66000, 0.00032)
    calls = []

    def altered(shots, out, *words):
        calls.append(len(out))
        assert prefix(shots, out, *words)
        out[0] ^= 1
        return True

    monkeypatch.setattr(native, "_xdem_pcg_shot_prefix", altered)
    assert _compare(73, 1024, p) >= 16384
    assert not calls
    monkeypatch.setattr(native, "_stock_xdem_pcg_shot_prefix", altered)
    assert _compare(73, 1024, p) >= 16384
    assert calls and all(n < 100 for n in calls)
    assert not mx._hits_compatible(altered, np.__version__)


def test_exact_dispatch_boundaries_include_rejected_draw(monkeypatch):
    _supported()
    # Every count is 0, 1 or 2. Use an actual NumPy prefix that ends at the requested count.
    p = np.full(80000, 0.125)
    calls = []

    def observe(draw, rng, shots, n):
        calls.append(n)
        return None  # A late refusal must replay through NumPy on the untouched live generator.

    monkeypatch.setattr(mx, "_pcg_hits", observe)
    for n in (16383, 16384, 16385):
        for seed in range(24):
            cumulative = _rng(seed).binomial(2, p).cumsum()
            end = int(cumulative.searchsorted(n))
            if end < len(p) and cumulative[end] == n:
                break
        else:
            pytest.fail("no exact prefix")
        calls.clear()
        assert _compare(seed, 2, p[:end+1]) == n
        assert calls == ([] if n < 16384 else [n])
