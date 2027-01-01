"""Guard the first and later xDEM draws against edited metadata and intercepted APIs."""
from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

_SHOTS = getattr(_backend._native(), "XdemShots", None)
pytestmark = pytest.mark.skipif(not hasattr(_SHOTS, "_draw_packed"), reason="needs native short packed draws")

_TEXT = """xdem 1 detectors 9 observables 10 gauge 1 hidden 0 tc 2
axis Q0 img D0 D8 L0 L9 gauge g0
error(0.02) D1 L1 rot +Q0
error(0.01) D3 L8 x Q0
"""


def _draw(model, n):
    return model.sample(n, seed=51, threads=1, bit_packed=True)


@pytest.mark.parametrize("n", [1, 32])
def test_edited_gauge_width_keeps_the_same_error(n, monkeypatch):
    text = _TEXT.replace("gauge 1 ", "gauge 65 ").replace("gauge g0", "gauge g64")
    model, control = mx.read_xdem(text), mx.read_xdem(text)
    assert "_flat" in vars(model)
    # A now-too-small gauge word cannot hold the original g64 axis.
    model.num_gauge = control.num_gauge = 1
    with monkeypatch.context() as patch:
        patch.setattr(mx.XdemModel, "_as_read", lambda *args: None)
        with pytest.raises(IndexError) as expected:
            _draw(control, n)
    with pytest.raises(IndexError) as actual:
        _draw(model, n)
    assert actual.value.args == expected.value.args


@pytest.mark.parametrize("n", [1, 32])
@pytest.mark.parametrize("owner,name", [
    ("module", "_check_threads"), ("module", "_mask_of"), ("module", "_fired"), ("rng", "default_rng"),
    *((where, key) for where in ("model", "class") for key in
      ("_native_shots", "_readout_sizes", "_arrays", "_kernel_tables", "_bitsets", "_selected")),
])
def test_short_and_one_respect_replaced_hooks_after_warmup(n, owner, name, monkeypatch):
    model = mx.read_xdem(_TEXT)
    _draw(model, 32)
    assert "_short_plan" in vars(model)

    class Intercepted(Exception):
        pass

    def hook(*args, **kwargs):
        raise Intercepted(name)

    target = {"model": model, "class": mx.XdemModel, "module": mx, "rng": np.random}[owner]
    monkeypatch.setattr(target, name, hook)
    with pytest.raises(Intercepted, match=name):
        _draw(model, n)


@pytest.mark.parametrize("n", [1, 32])
def test_invalid_threads_and_postselection_precede_seed_validation(n):
    model = mx.read_xdem(_TEXT)
    _draw(model, 32)
    for value, error in ((False, ValueError), (-1, ValueError), (1.0, TypeError)):
        with pytest.raises(error, match="threads"):
            model.sample(n, threads=value, seed=-1, bit_packed=True)
    for mask in ([9], [1, 1], [True]):
        with pytest.raises(ValueError, match="postselect"):
            model.sample(n, threads=1, seed=-1, postselect=mask, bit_packed=True)
    with pytest.raises(ValueError):
        model.sample(n, threads=1, seed=-1, bit_packed=True)


@pytest.mark.parametrize("lean", [False, True])
def test_short_plan_retains_neither_caller_nor_results(tmp_path, monkeypatch, lean):
    path = tmp_path / "mixed.xdem"
    path.write_text(_TEXT, newline="\n")     # with other line ends the reader for sampler_only makes no plan
    model = mx.XdemModel.from_file(path, sampler_only=lean)
    control = mx.XdemModel.from_file(path, sampler_only=lean)
    monkeypatch.setattr(control, "_as_read", lambda name: None)
    saved = [weakref.ref(model)]
    for n, packed, mask in [(32, True, None), (1025, False, None), (4097, True, [1]),
                            (257, True, None), (1, True, None)]:
        opts = dict(seed=567, threads=1, bit_packed=packed, postselect=mask)
        actual, expected = model.sample(n, **opts), control.sample(n, **opts)
        assert len(actual) == len(expected) and actual[2:] == expected[2:]
        for col in (0, 1):
            assert actual[col].dtype == expected[col].dtype == np.uint8
            np.testing.assert_array_equal(actual[col], expected[col])
            saved.append(weakref.ref(actual[col]))
        del actual
    # Even retaining the plan itself must not keep the caller or rows alive.
    plan = vars(model)["_short_plan"]
    del model
    gc.collect()
    assert plan is not None and all(ref() is None for ref in saved)


@pytest.mark.parametrize("lean", [False, True])
def test_the_line_ends_of_windows_give_the_same_rows(tmp_path, lean):
    path, draws = tmp_path / "mixed.xdem", []
    for newline in ("\n", "\r\n"):
        path.write_text(_TEXT, newline=newline)
        model = mx.XdemModel.from_file(path, sampler_only=lean)
        draws.append([model.sample(n, seed=567, threads=1, bit_packed=packed)[:2] for n in (32, 1025) for packed in (True, False)])
    assert draws[0][2][0].any()
    for want, got in zip(*draws):
        for x, y in zip(want, got):
            np.testing.assert_array_equal(x, y)
