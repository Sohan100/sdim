"""Only live, unchanged bindings may use the allocator inside the packed call."""

from pathlib import Path

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


_NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(_NATIVE, "_xdem_same_bindings")
                                or not hasattr(_NATIVE, "_stock_xdem_fresh_packed"),
                                reason="requires native checks and fresh rows")


@pytest.mark.parametrize("name", ["ccz_toy_obs", "cultivation_d3_rate"])
@pytest.mark.parametrize("lean", [False, True])
def test_short_guard_reuses_pair_until_an_edit(name, lean, monkeypatch):
    path = Path(__file__).parent / "testdata" / "xtim" / "xdem" / (name + ".xdem")
    model = mx.XdemModel.from_file(path, sampler_only=lean)
    args = dict(seed=765, threads=1, bit_packed=True)
    expected = model.sample(32, **args)
    ready = mx._packed_plan(model)
    assert type(ready) is mx._FreshPair and ready is mx._packed_plan(model)
    for owner, attr in ((np, "empty"), (np, "uint8"), (mx, "native_isa"),
                        (_NATIVE, "_stock_xdem_fresh_packed"), (_NATIVE, "_stock_xdem_draw_packed")):
        with monkeypatch.context() as patch:
            patch.setattr(owner, attr, object())
            assert type(mx._packed_plan(model)) is tuple
        assert mx._packed_plan(model) is ready
    for a, b in zip(model.sample(32, **args), expected, strict=True):
        np.testing.assert_array_equal(a, b)
    if model.num_axes:
        model.axes[0].sign ^= 1
    else:
        model.axes.append(mx.XdemAxis(0, frozenset(), frozenset(), frozenset()))
    assert mx._packed_plan(model) is None


def test_retained_pair_cannot_hide_replaced_plan_hook(monkeypatch):
    model = mx.read_xdem("error(0.01) D2 L0\n")
    model.sample(32, seed=5, bit_packed=True)
    ready = mx._packed_plan(model)
    assert type(ready) is mx._FreshPair
    calls = []
    original = np.empty

    def traced(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(mx, "_packed_plan", lambda _: ready)
    monkeypatch.setattr(np, "empty", traced)
    model.sample(32, seed=5, bit_packed=True)
    assert calls[:2] == [(32, 1), (32, 1)]


def test_disabled_native_context_skips_even_cached_checks(monkeypatch):
    model = mx.read_xdem("error(0.01) D0 L0\n")
    model.sample(32, seed=5, bit_packed=True)
    saved = vars(model)["_short_plan"]
    calls = []

    def seen(*args):
        calls.append(True)
        return saved[4](*args)

    monkeypatch.setitem(vars(model), "_short_plan", saved[:4] + (seen,) + saved[5:])
    with _backend._without_native():
        assert mx._packed_plan(model) is None
    assert not calls
    assert mx._packed_plan(model)[0] is saved[3]
    assert calls == [True]
