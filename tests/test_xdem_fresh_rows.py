"""Fresh native rows must have the ownership and bytes of caller-allocated rows."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


_NATIVE = _backend._native()
_SHOTS = getattr(_NATIVE, "XdemShots", None)
pytestmark = pytest.mark.skipif(not hasattr(_SHOTS, "_fresh_packed"), reason="requires the fresh packed rows binding")


def _draw(text):
    model = mx.read_xdem(text)
    d, o = model.num_detectors, model.num_observables
    return _SHOTS(*model._kernel_tables(), d + o), model._arrays()[0], d, o


@pytest.mark.parametrize("text", [
    "error(0.01) D0 D8\n",
    "error(0.01) L9\n",
    "error(0.01) D128 L126\nerror(0.98) D0 D8 L1\n",
    "xdem 1 detectors 9 observables 1 gauge 1 hidden 0 tc 2\n"
    "axis Q0 img D0 D8 L0 gauge g0\n"
    "error(1) D1 rot +Q0\nerror(0.02) L0 x Q0\n",
])
def test_native_rows_are_independent_owning_arrays(text):
    draw, p, nd, no = _draw(text)
    for n in (2, 32, 257, 1024):
        expected = np.empty((n, (nd + 7) // 8), np.uint8), np.empty((n, (no + 7) // 8), np.uint8)
        assert draw._draw_packed(53, p, nd, *expected, "scalar")
        args = 53, p, nd, n, "scalar", np.empty
        actual = draw._fresh_packed(*args)
        if actual is False:
            pytest.skip("the checked native NumPy allocator is unavailable")
        for a, b in zip(actual, expected, strict=True):
            assert type(a) is np.ndarray and a.dtype == b.dtype and a.shape == b.shape
            assert a.flags.owndata and a.flags.c_contiguous and a.flags.writeable and a.flags.aligned
            np.testing.assert_array_equal(a, b)
            a.fill(0xA5)
        again = draw._fresh_packed(*args)
        for a, b in zip(again, expected, strict=True):
            np.testing.assert_array_equal(a, b)
        assert all((a == 0xA5).all() for a in actual)
        refs = [weakref.ref(x) for x in actual]
        del actual
        gc.collect()
        assert all(ref() is None for ref in refs)


def test_fresh_refusals_and_metadata():
    draw, p, nd, _ = _draw("error(0.01) D0 L0\n")
    assert draw._fresh_packed(0, p, nd, 32, "scalar", lambda *_: None) is False
    if draw._fresh_packed(0, p, nd, 32, "scalar", np.empty) is False:
        pytest.skip("the checked native NumPy allocator is unavailable")
    for count in (0, 1, 1025):
        assert draw._fresh_packed(0, p, nd, count, "scalar", np.empty) is None
    for rate in (30 / 1024, np.nan, -0.1, 1.1):
        assert draw._fresh_packed(0, np.array([rate]), nd, 1024, "scalar", np.empty) is None
    for rates, width in ((p, -1), (p, 3), (p[:0], 1)):
        with pytest.raises(ValueError):
            draw._fresh_packed(0, rates, width, 32, "scalar", np.empty)


def test_patched_allocator_is_still_observed_after_warmup(monkeypatch):
    model = mx.read_xdem("error(0.01) D8 L0\n")
    expected = model.sample(32, seed=9, bit_packed=True)
    calls = []
    original = np.empty

    def empty(shape, *args, **kwargs):
        calls.append(shape)
        return original(shape, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", empty)
        got = model.sample(32, seed=9, bit_packed=True)
    assert calls[:2] == [(32, 2), (32, 1)]
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_array_equal(a, b)
