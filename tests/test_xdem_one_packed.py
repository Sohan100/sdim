"""One-shot packed arrays must be fresh, separately aligned and fully initialized."""

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


_NATIVE = _backend._native()
_FRESH = getattr(_NATIVE, "_xdem_one_packed", None)
pytestmark = pytest.mark.skipif(_FRESH is None, reason="requires native single packed rows")


def _model(nd, no, rate):
    image = (f" D{nd-1}" if nd else "") + (f" L{no-1}" if no else "")
    return mx.read_xdem(
        f"xdem 1 detectors {nd} observables {no} gauge 1 hidden 0 tc 2\n"
        f"axis Q0{' img' + image if image else ''} gauge g0\n"
        f"error({rate}) rot +Q0\nerror({rate}){image} x Q0\n"
    )


@pytest.mark.parametrize("nd,no", [(0, 0), (1, 0), (0, 1), (7, 9), (8, 8), (65, 7), (127, 129), (256, 0)])
@pytest.mark.parametrize("rate", [0, 0.25, 1])
def test_one_packed_ownership_padding_and_replay(nd, no, rate):
    model = _model(nd, no, rate)
    eager, flat = model._as_read("xdem_one")
    for seed in (0, 1, 3, 1 << 32, (1 << 64) - 1):
        expected = tuple(np.zeros((1, (bits + 7)//8), np.uint8) for bits in (nd, no))
        eager(seed, *flat, *expected)
        direct = _FRESH(seed, flat, np.empty)
        if direct is None:
            pytest.skip("NumPy direct allocator unavailable")
        first, second = (model.sample(1, seed=seed, bit_packed=True, threads=t) for t in (None, 1))
        for pair in (direct, first, second):
            for row, want in zip(pair, expected, strict=True):
                assert row.dtype == np.uint8 and row.flags.c_contiguous and row.flags.owndata
                assert row.flags.writeable and row.flags.aligned
                np.testing.assert_array_equal(row, want)
                row.fill(0xA5)
        for a, b in zip(first, second, strict=True):
            assert a is not b and not np.shares_memory(a, b)


def test_one_packed_declines_unsupported_allocator_and_layout():
    _, flat = _model(1, 1, 1)._as_read("xdem_one")
    assert _FRESH(1, flat, object()) is None
    for malformed in (flat[:6], (*flat[:-2], 256, 1), (*flat[:-2], -1, 1), (*flat[:-2], 2, -1)):
        assert _FRESH(1, malformed, np.empty) is None


def test_one_packed_preserves_replaced_allocator_and_draw(monkeypatch):
    model = _model(9, 1, 1)
    zeros, calls = np.zeros, []

    def observed(shape, **kw):
        calls.append(shape)
        return zeros(shape, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(np, "zeros", observed)
        expected = model.sample(1, seed=1, threads=1, bit_packed=True)
        assert calls == [(1, 2), (1, 1)]

    def unexpected(*args):
        pytest.fail("used a replaced row constructor")

    monkeypatch.setattr(_NATIVE, "_xdem_one_packed", unexpected)
    actual = model.sample(1, seed=1, threads=1, bit_packed=True)
    for row, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(row, want)


def test_one_packed_public_dispatch_and_axis_checks(monkeypatch):
    model = _model(9, 1, 1)
    _, flat = model._as_read("xdem_one")
    if _FRESH(11, flat, np.empty) is None:
        pytest.skip("NumPy direct allocator unavailable")
    bad = np.frombuffer(flat[4], np.int64).copy()
    bad[2] = 10
    with pytest.raises(ValueError, match="axis image"):
        _FRESH(11, (*flat[:4], bad.tobytes(), *flat[5:]), np.empty)
    calls = []

    def traced(seed, columns, empty):
        calls.append(seed)
        return _FRESH(seed, columns, empty)

    monkeypatch.setattr(_NATIVE, "_xdem_one_packed", traced)
    monkeypatch.setattr(_NATIVE, "_stock_xdem_one_packed", traced)
    model.sample(1, seed=11, bit_packed=True)
    model.sample(1, seed=14, bit_packed=True, threads=1)
    model.sample(1, seed=18, bit_packed=False)
    assert calls == ([11, 14] if mx._ONE_ZEROS is not None else [])
