"""Exact dense one-shot draws with a shared NumPy allocation and editable readers."""
from pathlib import Path

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

from . import _xdem_text


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_xdem_checked_dense_one"),
                                reason="needs the CPython one-shot helper")
FILES = sorted((Path(__file__).parent / "testdata" / "xtim" / "xdem").glob("*.xdem"))


def compare(model, threads):
    record = model.__dict__.get("_flat")
    assert record is not None
    raw = record[0]
    for seed in (0, 7, 241, 2**64-1):
        expected = np.zeros((1, raw[5]+raw[6]), np.uint8)
        NATIVE.xdem_one(seed, *raw, expected, None)
        pair = mx._one_rows(model, seed, threads is not None, packed=False)
        if pair is None:
            pytest.skip("direct allocator unavailable")
        assert pair[1] == raw[5]
        np.testing.assert_array_equal(pair[0], expected)
        d, o = model.sample(1, seed=seed, threads=threads)
        assert d.base is o.base and d.base.shape == expected.shape
        assert d.shape == (1, raw[5]) and o.shape == (1, raw[6])
        assert d.dtype == o.dtype == np.uint8 and d.flags.writeable and o.flags.writeable
        np.testing.assert_array_equal(np.concatenate((d, o), axis=1), expected)
        p, q = model.sample(1, seed=seed, threads=threads, bit_packed=True)
        np.testing.assert_array_equal(np.packbits(d, axis=1, bitorder="little"), p)
        np.testing.assert_array_equal(np.packbits(o, axis=1, bitorder="little"), q)
        d.fill(42)
        o.fill(82)
        np.testing.assert_array_equal(np.hstack(model.sample(1, seed=seed, threads=threads)), expected)


@pytest.mark.parametrize("threads",[1,None])
@pytest.mark.parametrize("lean",[False,True])
@pytest.mark.parametrize("file",FILES,ids=lambda f:f.stem)
def test_short_draws_from_file(file, lean, threads):
    compare(mx.XdemModel.from_file(file, sampler_only=lean), threads)


@pytest.mark.parametrize("line",["error(0.4) D0 D1 L0", "error(0) D0", "error(1) L0", "error(1) D254 L0"])
def test_dense_single_plain(line):
    model=_xdem_text.read(line+"\n", sampler_only=True)
    compare(model, None)
    compare(model, 1)


def test_wide_and_replaced_binding(monkeypatch):
    wide=_xdem_text.read("error(0.9) D256\n", sampler_only=True)
    assert mx._one_rows(wide, 0, False, packed=False) is None
    assert wide.sample(1, seed=0)[0].shape==(1,257)
    model=_xdem_text.read("error(1) D0 L0\n", sampler_only=True)
    mx._one_rows(model,0,False)
    def forbidden(*args):
        pytest.fail("unrecognized direct binding")
    monkeypatch.setattr(NATIVE, "_xdem_checked_dense_one", forbidden)
    assert mx._one_rows(model, 0, False, packed=False) is None
    assert model.sample(1, seed=0)[0].tolist()==[[1]]


def test_zero_initializer_and_changed_layout(monkeypatch):
    model=_xdem_text.read("error(0) D0 L0\n", sampler_only=True)
    calls=[]
    original=np.zeros
    def zeros(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)
    with monkeypatch.context() as scope:
        scope.setattr(np,"zeros",zeros)
        assert mx._one_rows(model,1,False,packed=False) is None
        assert model.sample(1, seed=1)[0].tolist()==[[0]]
        assert calls
    raw,gauge=model.__dict__["_flat"]
    model.__dict__["_flat"]=((*raw[:2],np.asarray(raw[2],dtype=np.int32),*raw[3:]),gauge)
    assert mx._one_rows(model,1,False,packed=False) is None
