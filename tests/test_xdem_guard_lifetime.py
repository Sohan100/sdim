"""One-shot and short plans release outputs and recheck live reader bindings."""
import gc
from pathlib import Path
import sys
from types import ModuleType
import weakref

import numpy as np
import pytest

from sdim import _backend, _magic_xdem as mx


NATIVE = _backend._native()
NEEDS_READER = pytest.mark.skipif(not hasattr(NATIVE, "xdem_read"), reason="needs native binary reader")
FIXTURE = Path(__file__).parent / "testdata/xtim/xdem/ccz_toy_obs_p5.xdem"


def test_decline_without_matcher_does_not_scan_other_symbols():
    module = ModuleType("no_binding_matcher")
    looked_up = []

    def missing(key):
        looked_up.append(key)
        raise AttributeError(key)

    module.__getattr__ = missing
    assert mx._one_extension(module) is None
    assert looked_up in ([], ["_stock_xdem_same_bindings"])


@NEEDS_READER
def test_checked_reader_symbols_require_matching_interpreter_support():
    if sys.version_info < (3, 12) or not hasattr(NATIVE, "_xdem_same_bindings"):
        assert not hasattr(NATIVE, "_xdem_checked_one") or not hasattr(NATIVE, "XdemShots")
    if hasattr(NATIVE, "_xdem_same_bindings"):
        assert NATIVE._xdem_same_bindings is NATIVE._stock_xdem_same_bindings
    if hasattr(NATIVE, "_xdem_checked_one"):
        assert NATIVE._xdem_checked_one is NATIVE._stock_xdem_checked_one


def _results(model, n, threads, packed):
    outputs = model.sample(n, seed=77, threads=threads, bit_packed=packed)
    references = []
    for value in outputs:
        references.append(weakref.ref(value))
        if isinstance(value.base, np.ndarray):
            references.append(weakref.ref(value.base))
    return references


def _exercise(lean):
    model = mx.XdemModel.from_file(FIXTURE, sampler_only=lean)
    inputs = [weakref.ref(model)]
    if "_flat" in vars(model):
        inputs.extend(weakref.ref(item) for item in vars(model)["_flat"][0][:3])
    outputs = []
    for n in (1, 32, 1024, 1, 32):
        for threads in (None, 1):
            for packed in (True, False):
                outputs.extend(_results(model, n, threads, packed))
    gc.collect()
    assert all(ref() is None for ref in outputs)
    return inputs


@NEEDS_READER
@pytest.mark.parametrize("lean", [False, True])
def test_no_reader_or_result_retention(lean):
    references = _exercise(lean)
    gc.collect()
    assert all(ref() is None for ref in references)


@NEEDS_READER
@pytest.mark.parametrize("fresh_allocator", [False, True])
def test_older_or_freethreaded_extension_fallback(monkeypatch, fresh_allocator):
    def draw():
        model = mx.XdemModel.from_file(FIXTURE, sampler_only=True)
        return [model.sample(n, seed=37, threads=t, bit_packed=True)
                for n in (1, 32, 1, 32) for t in (None, 1)]

    before = draw()
    with monkeypatch.context() as patch:
        patch.setattr(mx, "_ONE_EXTENSION", None)
        for name in ["xdem_same_bindings", "xdem_checked_one"] + ([] if fresh_allocator else ["xdem_one_packed"]):
            for prefix in ("_", "_stock_"):
                patch.delattr(NATIVE, prefix + name, raising=False)
        after = draw()
        assert mx._ONE_EXTENSION is None
    for ref, actual in zip(before, after, strict=True):
        for a, b in zip(ref, actual, strict=True):
            np.testing.assert_array_equal(a, b)


@NEEDS_READER
@pytest.mark.parametrize("name", ["XdemLine", "XdemAxis", "XdemModel", "_LineTable", "_Reader"])
def test_class_replacement_does_not_enter_the_cached_route(monkeypatch, name):
    model = mx.XdemModel.from_file(FIXTURE, sampler_only=True)
    model.sample(1, seed=13, threads=1, bit_packed=True)
    model.sample(32, seed=13, threads=1, bit_packed=True)

    class Temporary:
        def __getattr__(self, key):
            pytest.fail(f"unexpected lookup on replacement: {key}")

    replacement = Temporary()
    ref = weakref.ref(replacement)
    with monkeypatch.context() as patch:
        patch.setattr(mx, name, replacement)
        assert not mx._unhooked()
        assert model._as_read("xdem_one") is None
        assert mx._one_rows(model, 13, True) is None
    del replacement
    gc.collect()
    assert ref() is None and mx._unhooked()
    assert model._as_read("xdem_one") is not None
