"""Explicit one-shot layout checks retain live hooks and the native ISA contract."""
from pathlib import Path

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(
    not hasattr(NATIVE, "_xdem_same_bindings") or not hasattr(NATIVE, "_xdem_one_packed"),
    reason="needs the CPython reader and direct NumPy allocator")


@pytest.fixture(params=[True, False])
def model(request):
    path = Path(__file__).parent / "testdata/xtim/xdem/ccz_toy_obs_p5.xdem"
    obj = mx.XdemModel.from_file(path, sampler_only=request.param)
    flat = vars(obj)["_flat"][0]
    if NATIVE._xdem_one_packed(5, flat, np.empty) is None:
        pytest.skip("no direct NumPy allocator")
    assert flat[3] is not None and vars(obj)["_unmade_axes"][1] == 7
    assert mx._one_rows(obj, 5, True) is not None
    return obj


def test_length_override_is_live(model, monkeypatch):
    want = model.sample(1, seed=5, threads=1, bit_packed=True)
    original = model._length
    seen = []

    def length(name):
        seen.append(name)
        return original(name)

    monkeypatch.setattr(model, "_length", length)
    assert mx._one_rows(model, 5, True) is None
    assert not seen
    got = model.sample(1, seed=5, threads=1, bit_packed=True)
    assert "axes" in seen
    for a, b in zip(want, got, strict=True):
        np.testing.assert_array_equal(a, b)


def test_nonreader_axes_decline(model, monkeypatch):
    make, count = vars(model)["_unmade_axes"]
    for alternate in [None, (make,), [make, count], (make, np.int64(count)), (make, -1),
                      (make, 0), (make, 257), (make, count, count)]:
        with monkeypatch.context() as patch:
            patch.setitem(vars(model), "_unmade_axes", alternate)
            assert mx._one_rows(model, 5, True) is None
    assert mx._one_rows(model, 5, True) is not None


def test_isa_check_remains_explicit_only(model, monkeypatch):
    monkeypatch.setattr(_backend, "_default_isa", None)
    monkeypatch.setenv("SDIM_NATIVE_ISA", "intentionally-invalid")
    assert mx._one_rows(model, 5, False) is not None
    with pytest.raises(ValueError, match="SDIM_NATIVE_ISA"):
        model.sample(1, seed=5, threads=1, bit_packed=True)
