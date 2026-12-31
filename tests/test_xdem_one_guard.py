"""Native one-shot metadata checks retain no model, pointers or stale reader state."""
import gc
from pathlib import Path
import weakref

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

NATIVE = _backend._native()
CHECK = getattr(NATIVE, "_xdem_checked_one", None)
pytestmark = pytest.mark.skipif(CHECK is None or not hasattr(NATIVE, "_xdem_same_bindings"),
                                reason="requires the guarded CPython one-shot reader")


def reader():
    path = Path(__file__).parent / "testdata/xtim/xdem/ccz_toy_obs_p5.xdem"
    return mx.XdemModel.from_file(path, sampler_only=True)


def direct(state):
    return CHECK(39, state, True, mx._ONE_FIELDS)


def available(state):
    flat = state["_flat"][0]
    if NATIVE._xdem_one_packed(39, flat, np.empty) is None:
        pytest.skip("no direct NumPy allocator")
    assert direct(state) is not None


@pytest.mark.parametrize("owner,key", [("native", "_xdem_checked_one"),
                                       ("native", "_stock_xdem_checked_one"),
                                       ("module", "_ONE_FIELDS")])
def test_guard_checks_its_own_bindings(owner, key, monkeypatch):
    model = reader()
    available(vars(model))
    before = mx._one_rows(model, 39, True)
    assert before is not None

    def unexpected(*args):
        pytest.fail("a replaced guard must not receive state")

    with monkeypatch.context() as patch:
        patch.setattr(NATIVE if owner == "native" else mx, key, unexpected)
        assert mx._one_rows(model, 39, True) is None
        result = model.sample(1, seed=39, bit_packed=True, threads=1)
        for old, current in zip(before, result, strict=True):
            np.testing.assert_array_equal(old, current)
    assert mx._one_rows(model, 39, True) is not None


def test_guard_accepts_an_older_extension_without_new_symbols(monkeypatch):
    model = reader()
    available(vars(model))
    before = direct(vars(model))
    with monkeypatch.context() as patch:
        patch.setattr(mx, "_ONE_EXTENSION", None)
        patch.delattr(NATIVE, "_xdem_checked_one")
        patch.delattr(NATIVE, "_stock_xdem_checked_one")
        after = mx._one_rows(model, 39, True)
        assert after is not None
        for old, current in zip(before, after, strict=True):
            np.testing.assert_array_equal(old, current)


def test_guard_reads_probabilities_and_owns_no_columns():
    model = mx.read_xdem("error(0) D0 L0\n")
    state = dict(vars(model))
    available(state)
    flat, gauge = state["_flat"]
    p = flat[0].copy()
    state["_flat"] = (p, *flat[1:]), gauge
    for prob in (1, 0, 1):
        p[0] = prob
        dets, obs = direct(state)
        np.testing.assert_array_equal(dets, [[prob]])
        np.testing.assert_array_equal(obs, [[prob]])
        assert dets.flags.owndata and obs.flags.owndata
    refs = list(map(weakref.ref, [p, dets, obs, model]))
    del p, dets, obs, state, flat, model
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_guard_checks_silent_plain_columns_before_sampling():
    state = vars(mx.read_xdem("error(0) D0 D1\n"))
    available(state)
    flat, gauge = state["_flat"]
    for j in (1, 2):
        column = flat[j]
        for bad in (column.astype(np.uint64), column.astype(np.float64), column.astype(">i8"),
                    column.astype("datetime64[ns]"), column[:, None], column[::-1]):
            changed = list(flat)
            changed[j] = bad
            state["_flat"] = tuple(changed), gauge
            assert direct(state) is None
    state["_flat"] = (flat[0], flat[1][:-1], *flat[2:]), gauge
    assert direct(state) is None


def test_guard_declines_nonreader_records():
    model = reader()
    state = vars(model)
    available(state)
    flat, gauge = state["_flat"]
    for record in (None, (flat,), (list(flat), gauge), (flat[:-1], gauge), (flat, np.int64(gauge))):
        assert direct(dict(state, _flat=record)) is None
    for key in ("num_gauge", "num_detectors", "num_observables"):
        assert direct(dict(state, **{key: np.int64(state[key])})) is None
    assert direct(dict(state, axes=[])) is None
    assert direct(dict(state, lines=[])) is None
    assert direct(dict(state, _unmade_axes=(None, 2**100))) is None
    assert CHECK(39, state, True, mx._ONE_FIELDS[:-1]) is None
    assert CHECK(39, state, True, (None, *mx._ONE_FIELDS[1:])) is None
    model.lines._p = model.lines._p.copy()
    assert direct(state) is None
