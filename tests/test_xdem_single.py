"""One live compatibility proof per range. A medium-only cache never authorizes short replay."""
import importlib.util
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


FILES = Path(__file__).parent / "testdata" / "xtim" / "xdem"
NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_stock_xdem_same_bindings")
                                or not hasattr(NATIVE, "_stock_xdem_draw_dense"),
                                reason="requires the private dense reader and binding matcher")


@pytest.fixture
def fresh(monkeypatch):
    spec = importlib.util.spec_from_file_location("sdim._xdem_medium_only", mx.__file__)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    assert mod._short_compatible.cache_info().currsize == 0
    return mod


def _load(module, name="ch_cultivation", lean=True):
    return module.XdemModel.from_file(FILES / (name + ".xdem"), sampler_only=lean)


def _reference(name="ch_cultivation"):
    model = _load(mx, name, False)
    model._as_read = lambda _: None
    return model


def _public_equal(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype == np.uint8 and a.strides == b.strides
        assert type(a.base) is type(b.base)


def _raw(mod, model, n, seed):
    return mod._dense_rows(model, n, seed, model.num_detectors, model.num_observables)


@pytest.mark.parametrize("name", ["ch_cultivation", "cultivation_d3_rate", "cultivation_d5"])
@pytest.mark.parametrize("lean", [True, False])
def test_medium_then_short_probe_and_packed_handoff(fresh, name, lean):
    m, control = _load(fresh, name, lean), _reference(name)
    info = fresh._short_compatible.cache_info
    special = vars(m)["_flat"][0][3] is not None
    saved = None
    for n in (1025, 2048, 3073, 4096):
        out = _raw(fresh, m, n, 765)
        assert out is not None
        _public_equal((out[:, :m.num_detectors], out[:, m.num_detectors:]), control.sample(n, seed=765))
        assert info().misses == 1 and "_short_plan" not in vars(m)
        if special:
            if saved is None:
                saved = vars(m)["_medium_plan"]
            assert vars(m)["_medium_plan"] is saved
        else:
            assert "_medium_plan" not in vars(m)
    # Check which of the two keys was validated, including the live NumPy version.
    assert fresh._short_compatible(NATIVE.XdemShots, np.__version__, True)
    assert info().misses == 1
    for n in (2, 32, 1024):
        opts = dict(seed=2**64-1, bit_packed=True, threads=1)
        _public_equal(m.sample(n, **opts), control.sample(n, **opts))
        assert info().misses == 2 and "_short_plan" in vars(m)
        assert "_medium_plan" not in vars(m)
    short = vars(m)["_short_plan"]
    _public_equal(m.sample(4096, seed=765), control.sample(4096, seed=765))
    assert vars(m)["_short_plan"] is short and "_medium_plan" not in vars(m)
    assert info().misses == 2


@pytest.mark.parametrize("seed", [0, 734, 2**32, 2**64-1])
def test_both_medium_hit_samplers_match_the_live_generator(fresh, seed):
    m, control = _load(fresh), _reference()
    for n in (1025, 2048, 4095, 4096):
        out = _raw(fresh, m, n, seed)
        assert out is not None
        _public_equal((out[:, :m.num_detectors], out[:, m.num_detectors:]), control.sample(n, seed=seed))
    assert fresh._short_compatible.cache_info().misses == 1


@pytest.mark.parametrize("n", [32, 1024])
def test_short_or_general_first_and_medium_second(fresh, n):
    m, control = _load(fresh), _reference()
    opts = dict(seed=4, bit_packed=True, threads=1)
    _public_equal(m.sample(n, **opts), control.sample(n, **opts))
    short = vars(m)["_short_plan"]
    assert fresh._short_compatible.cache_info().misses == 1
    assert _raw(fresh, m, 1025, 4) is not None
    assert fresh._short_compatible.cache_info().misses == 2
    assert vars(m)["_short_plan"] is short and "_medium_plan" not in vars(m)


@pytest.mark.parametrize("packed", [False, True])
def test_large_batches_need_no_probe_and_share_the_medium_plan(fresh, packed):
    m, control = _load(fresh), _reference()
    for n in (4097, 20000):
        opts = dict(seed=4, bit_packed=packed)
        _public_equal(m.sample(n, **opts), control.sample(n, **opts))
    plan = vars(m)["_medium_plan"]
    assert fresh._short_compatible.cache_info().misses == 0 and "_short_plan" not in vars(m)
    assert _raw(fresh, m, 1025, 4) is not None
    assert fresh._short_compatible.cache_info().misses == 1 and vars(m)["_medium_plan"] is plan
    _public_equal(m.sample(100, seed=5, bit_packed=True), control.sample(100, seed=5, bit_packed=True))
    assert fresh._short_compatible.cache_info().misses == 2 and "_medium_plan" not in vars(m)
    _public_equal(m.sample(4097, **opts), control.sample(4097, **opts))


@pytest.mark.parametrize("field", ["axes", "lines", "pickle"])
def test_medium_cache_drops_on_materialization_or_copy(fresh, field):
    m = _load(fresh, lean=False)
    assert _raw(fresh, m, 1025, 7) is not None
    assert "_medium_plan" in vars(m)
    if field == "pickle":
        other = pickle.loads(pickle.dumps(m))
        assert "_medium_plan" not in vars(other)
        _public_equal(other.sample(1025, seed=90), _reference().sample(1025, seed=90))
    else:
        getattr(m, field)
    assert "_medium_plan" not in vars(m)
    assert _raw(fresh, m, 1025, 7) is None


def test_medium_cache_cannot_hide_new_hooks(fresh, monkeypatch):
    m = _load(fresh)
    assert _raw(fresh, m, 4096, 41) is not None
    original = fresh._fired
    calls = []

    def fire(*args, **options):
        calls.append(args[1])
        return original(*args, **options)

    with monkeypatch.context() as patch:
        patch.setattr(fresh, "_fired", fire)
        assert _raw(fresh, m, 4096, 41) is None
        _public_equal(m.sample(4096, seed=41), _reference().sample(4096, seed=41))
        assert calls == [4096]
    assert "_short_plan" not in vars(m)


def test_medium_cannot_bypass_failed_short_check(fresh, monkeypatch):
    m = _load(fresh)
    assert _raw(fresh, m, 4096, 7) is not None
    assert "_medium_plan" in vars(m) and "_short_plan" not in vars(m)
    blocked = []

    def restricted(make, version, medium=False):
        blocked.append(medium)
        return medium

    monkeypatch.setattr(fresh, "_short_compatible", restricted)
    _public_equal(m.sample(32, bit_packed=True, seed=58), _reference().sample(32, bit_packed=True, seed=58))
    assert blocked and all(v is False for v in blocked)
    assert "_short_plan" not in vars(m)
