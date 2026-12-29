"""Exercise complete and compact reads, edits, errors and forced fallbacks on public examples."""
from pathlib import Path

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_xdem_short_plan"), reason="needs native xDEM reader")
FILES = sorted((Path(__file__).parent / "testdata" / "xtim" / "xdem").glob("*.xdem"))


def _compare(model, control, n, *, seed=7, **opts):
    opts.setdefault("bit_packed", True)
    got = model.sample(n, seed=seed, **opts)
    want = control.sample(n, seed=seed, **opts)
    assert len(got) == len(want) and got[2:] == want[2:]
    for a, b in zip(got[:2], want[:2]):
        assert a.shape == b.shape and a.dtype == b.dtype == np.uint8
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_reader_mixed_calls_and_edits(path, monkeypatch):
    # Separate objects. Materialize all editable rows on the control so
    # it cannot dispatch through the flat reader, even on the first call.
    control = mx.XdemModel.from_file(path)
    assert isinstance(control.lines, list)
    _ = control.axes
    monkeypatch.setattr(control, "_as_read", lambda name: None)
    for lean in (False, True):
        model = mx.XdemModel.from_file(path, sampler_only=lean)
        assert model._as_read("XdemShots") is not None
        _compare(model, control, 1024, seed=2**64-1, threads=1)
        assert "_short_plan" in vars(model)
        for problem, exception in (
            (dict(threads=False), ValueError), (dict(threads=1.0), TypeError),
            (dict(postselect=[model.num_detectors]), ValueError),
            (dict(postselect=[0, 0]), ValueError), ({}, ValueError),
        ):
            with pytest.raises(exception) as want:
                control.sample(32, seed=-1, bit_packed=True, **problem)
            with pytest.raises(exception) as got:
                model.sample(32, seed=-1, bit_packed=True, **problem)
            assert got.value.args == want.value.args
        _compare(model, control, 2, seed=0)
        _compare(model, control, 257, seed=2**32)
        _compare(model, control, 1025, seed=2**64, postselect=[0], threads=1)
        _compare(model, control, 513, bit_packed=False)
        _compare(model, control, 1024, seed=2**64-1, threads=1)
        assert model.to_text() == control.to_text()

    # Accessing editable fields must invalidate an already retained plan.
    editable = mx.XdemModel.from_file(path)
    _compare(editable, control, 32, seed=0)
    assert "_short_plan" in vars(editable)
    for item in (editable, control):
        item.lines[0].p = 1.
        item.lines[0].targets = item.lines[0].targets ^ frozenset({0})
        if item.num_axes:
            item.axes[0].sign ^= 1
    assert mx._packed_plan(editable) is None
    _compare(editable, control, 1024, seed=0)
    _compare(editable, control, 1, seed=0, threads=1)


@pytest.mark.parametrize("lean", [False, True])
def test_unsupported_native_reader_plan_replays_without_partial_writes(monkeypatch, lean):
    path = next(p for p in FILES if p.stem == "ccz_toy_obs")
    control = mx.XdemModel.from_file(path)
    monkeypatch.setattr(control, "_as_read", lambda name: None)
    model = mx.XdemModel.from_file(path, sampler_only=lean)
    declined = []

    def incompatible(*args):
        declined.append(True)
        raise ValueError("unsupported private reader layout")

    with monkeypatch.context() as patch:
        patch.setattr(NATIVE, "_xdem_short_plan", incompatible)
        _compare(model, control, 257)
    assert declined and "_short_plan" not in vars(model)
    _compare(model, control, 1024)
