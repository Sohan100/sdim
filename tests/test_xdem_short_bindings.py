"""The optional native shortcut must decline edits that the Python guards observe."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


_NATIVE = _backend._native()
_MATCH = getattr(_NATIVE, "_xdem_same_bindings", None)
pytestmark = pytest.mark.skipif(_MATCH is None, reason="requires the CPython short-plan identity check")


def _warm(lean=False):
    path = Path(__file__).parent / "testdata" / "xtim" / "xdem" / "ccz_toy_obs.xdem"
    model = mx.XdemModel.from_file(path, sampler_only=lean)
    a, b = (model.sample(32, seed=81, threads=1, bit_packed=True) for _ in range(2))
    for left, right in zip(a, b, strict=True):
        np.testing.assert_array_equal(left, right)
    saved = vars(model)["_short_plan"]
    assert saved[4] is _MATCH and _MATCH(saved[5], vars(model))
    return model


@pytest.mark.parametrize("owner,name", [
    ("class", "_as_read"), ("instance", "_as_read"), ("native", "XdemShots"),
    ("native", "_stock_xdem_shots"), ("module", "_unhooked"), ("module", "_stock_sample"),
    ("module", "_half_weight_solution"), ("rng", "SeedSequence"), ("line", "__setattr__"),
])
def test_warm_bindings_recheck_each_reference(owner, name, monkeypatch):
    model = _warm()
    target = {"instance": model, "class": mx.XdemModel, "module": mx, "line": mx.XdemLine,
              "native": _NATIVE, "rng": np.random}[owner]
    saved = vars(model)["_short_plan"]
    with monkeypatch.context() as patch:
        if owner == "instance":
            patch.setitem(vars(target), name, lambda *args, **kwargs: None)
        else:
            patch.setattr(target, name, lambda *args, **kwargs: None)
        assert not _MATCH(saved[5], vars(model))
        assert mx._packed_plan(model) is None
    assert _MATCH(saved[5], vars(model)) and mx._packed_plan(model)[0] is saved[3]


@pytest.mark.parametrize("name", ["num_detectors", "num_observables", "num_gauge"])
def test_equal_noninteger_size_is_not_the_original_binding(name):
    model = _warm()
    setattr(model, name, np.int64(getattr(model, name)))
    assert mx._packed_plan(model) is None


def test_compact_same_shape_replacement_does_not_reuse_old_probabilities():
    model = _warm(lean=True)
    model.lines._p = model.lines._p.copy()
    assert mx._packed_plan(model) is None


def test_native_check_only_recognizes_well_formed_identity_groups():
    state = {"a": object(), "b": None}
    assert _MATCH(((None, "a", state["a"], "absent", None),), state)
    for group in (None, (), (None, "a"), (None, 1, None), (None, "b", None), (1, "a", None)):
        assert not _MATCH((group,), state)
