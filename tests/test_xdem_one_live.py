"""Live one-shot binding checks must keep no model, rows or replaced handlers."""
import gc
from pathlib import Path
import weakref

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(
    not hasattr(NATIVE, "_xdem_same_bindings") or not hasattr(NATIVE, "_xdem_one_packed"),
    reason="needs the CPython xDEM reader and stock NumPy allocator")
FILES = sorted((Path(__file__).parent / "testdata" / "xtim" / "xdem").glob("*.xdem"))


def available(model):
    _, flat = model._as_read("xdem_one")
    if NATIVE._xdem_one_packed(11, flat, np.empty) is None:
        pytest.skip("NumPy direct allocator unavailable")
    return flat


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_live_one_on_all_reader_layouts(path):
    for lean in (False, True):
        model = mx.XdemModel.from_file(path, sampler_only=lean)
        flat = available(model)
        before = dict(vars(model))
        for seed in (0, 11, 765, 2**64-1):
            want = tuple(np.zeros((1, (w+7)//8), np.uint8) for w in flat[-2:])
            NATIVE.xdem_one(seed, *flat, *want)
            for threads in (1, None):
                got = mx._one_rows(model, seed, threads is not None)
                assert got is not None
                rows = model.sample(1, seed=seed, threads=threads, bit_packed=True)
                for expected, fresh, public in zip(want, got, rows, strict=True):
                    assert fresh.flags.owndata and public.flags.owndata
                    np.testing.assert_array_equal(fresh, expected)
                    np.testing.assert_array_equal(public, expected)
                    assert not np.shares_memory(fresh, public)
        assert vars(model).keys() == before.keys()
        assert all(vars(model)[k] is v for k, v in before.items())


@pytest.mark.parametrize("name", ["distillation_15_1_3", "ccz_toy_obs_p5"])
def test_no_live_state_after_caller_release(name):
    path = next(p for p in FILES if p.stem == name)
    model = mx.XdemModel.from_file(path)
    available(model)
    rows = mx._one_rows(model, 21, True)
    assert rows is not None
    refs = list(map(weakref.ref, [model, *rows]))
    del model, rows
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("name", ["distillation_15_1_3", "ccz_toy_obs_p5"])
def test_live_route_declines_replaced_hooks_and_materialized_lists(name, monkeypatch):
    path = next(p for p in FILES if p.stem == name)
    model = mx.XdemModel.from_file(path)
    available(model)
    assert mx._one_rows(model, 21, True) is not None

    def unexpected(*args, **kwargs):
        pytest.fail("dispatched through a replacement from the positive branch")

    for owner, attr in [(mx, "_explicit_one"), (mx, "_one_layout"), (mx, "_first_draw"),
                        (np, "empty"), (np, "zeros"), (NATIVE, "xdem_one"),
                        (NATIVE, "_xdem_one_packed"), (NATIVE, "_xdem_same_bindings")]:
        with monkeypatch.context() as patch:
            patch.setattr(owner, attr, unexpected)
            assert mx._one_rows(model, 21, True) is None
        assert mx._one_rows(model, 21, True) is not None
    with _backend._without_native():
        assert mx._one_rows(model, 21, True) is None
    _ = model.lines
    assert mx._one_rows(model, 21, True) is None


def test_eager_plain_validation_before_a_quiet_shot():
    model = mx.read_xdem("error(0) D0\n")
    flat = available(model)
    assert mx._one_rows(model, 2, True) is not None
    vars(model)["_flat"] = (flat[0], flat[1][:-1], *flat[2:]), model.num_gauge
    for threads in (None, 1):
        assert mx._one_rows(model, 2, threads is not None) is None
        with pytest.raises(ValueError, match="inconsistent buffer sizes"):
            model.sample(1, seed=2, threads=threads, bit_packed=True)
