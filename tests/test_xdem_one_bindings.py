"""A single explicit thread must still observe the hooks and metadata of its current reader."""

from pathlib import Path

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


_NATIVE = _backend._native()
_MATCH = getattr(_NATIVE, "_xdem_same_bindings", None)
pytestmark = pytest.mark.skipif(_MATCH is None, reason="requires the CPython short-plan identity check")
_PATH = Path(__file__).parent / "testdata" / "xtim" / "xdem" / "ccz_toy_obs_p5.xdem"


def _draw(model, seed=1, packed=True):
    return model.sample(1, seed=seed, threads=1, bit_packed=packed)


@pytest.mark.parametrize("lean", [True, False])
def test_one_bindings_replay_and_release(lean):
    model = mx.XdemModel.from_file(_PATH, sampler_only=lean)
    control = mx.XdemModel.from_file(_PATH)
    _ = control.axes, control.lines
    before = dict(vars(model))
    assert _MATCH(mx._ONE_BINDINGS, before)
    for seed in (0, 1, 17, 42, 2**32, 2**64 - 1):
        for packed in (True, False):
            for a, b in zip(_draw(model, seed, packed), _draw(control, seed, packed), strict=True):
                np.testing.assert_array_equal(a, b)
    assert vars(model).keys() == before.keys() and all(vars(model)[k] is v for k, v in before.items())
    _ = model.axes
    assert mx._explicit_one(model) is None


@pytest.mark.parametrize("owner,name", [
    ("class", "_as_read"), ("instance", "_as_read"), ("instance", "_native_shots"),
    ("module", "_check_threads"), ("module", "_one_caller"), ("module", "_stock_sample"),
    ("rng", "default_rng"), ("module", "native_isa"), ("native", "xdem_one"),
])
def test_one_repicks_hooks_after_warmup(monkeypatch, owner, name):
    model = mx.XdemModel.from_file(_PATH)
    _draw(model)

    class Called(Exception):
        pass

    def hook(*args, **kwargs):
        raise Called(name)

    target = {"class": mx.XdemModel, "instance": model, "module": mx,
              "rng": np.random, "native": _NATIVE}[owner]
    with monkeypatch.context() as patch:
        patch.setattr(target, name, hook)
        with pytest.raises(Called, match=name):
            _draw(model)
    _draw(model)


@pytest.mark.parametrize("name", ["num_detectors", "num_observables", "num_gauge"])
def test_one_sizes_and_deferred_lines_rechecked(name):
    model = mx.XdemModel.from_file(_PATH, sampler_only=True)
    _draw(model)
    value = getattr(model, name)
    setattr(model, name, np.int64(value))
    assert mx._explicit_one(model) is None
    setattr(model, name, value)
    assert mx._explicit_one(model) is not None
    record = vars(model).pop("_flat")
    assert mx._explicit_one(model) is None
    vars(model)["_flat"] = record
    model.lines._p = model.lines._p.copy()
    assert mx._explicit_one(model) is None


def test_one_declines_disabled_or_replaced_matcher(monkeypatch):
    model = mx.XdemModel.from_file(_PATH)
    _draw(model)
    with _backend._without_native():
        assert mx._explicit_one(model) is None

    def unexpected(*args):
        pytest.fail("called a replaced binding checker")

    monkeypatch.setattr(_NATIVE, "_xdem_same_bindings", unexpected)
    assert mx._explicit_one(model) is not None
