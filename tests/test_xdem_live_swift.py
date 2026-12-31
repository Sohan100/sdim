"""Sparse packed preflight, output ownership and typed fallback tests."""
import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

from . import _xdem_text


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_stock_xor_xdem_full"), reason="native XOR needed")


def _case(n):
    hits = np.array([0, 1, 2, 1, 2, 3, 4, 2], np.int64)
    first = np.zeros(n+1, np.int64)
    first[1:] = np.bincount([0, 63, 64, 65, 65, 127, 128, n-1], minlength=n).cumsum()
    ptr = np.arange(n+1, dtype=np.int64) * 2
    idx = np.arange(2*n, dtype=np.int64) % 12
    return hits, first, ptr, idx


@pytest.mark.parametrize("n", [129, 511, 512, 513, 575, 576, 4096, 4097])
def test_sparse_packed_crosses_chunks_and_is_reversible(n):
    arrays = _case(n)
    hits, first, ptr, idx = arrays
    d, o = np.full((5,2), 0x5a, np.uint8), np.full((5,1), 0x5a, np.uint8)
    width = np.zeros((5, 12), np.uint8)
    for j in np.flatnonzero(np.diff(first)):
        np.bitwise_xor.at(width, np.ix_(hits[first[j]:first[j+1]], idx[ptr[j]:ptr[j+1]]), 1)
    assert NATIVE._xor_xdem_full(d, o, 9, 3, *arrays, True)
    for a, b in zip((d,o), (width[:,:9], width[:,9:]), strict=True):
        np.testing.assert_array_equal(a, np.packbits(b, axis=1, bitorder="little") ^ 0x5a)
    assert NATIVE._xor_xdem_full(d, o, 9, 3, *arrays)
    assert (d == 0x5a).all() and (o == 0x5a).all()


@pytest.mark.parametrize("field,where,value", [
    (0, -1, 5), (0, -1, -1), (1, 2048, 8), (1, 2048, 0), (1, -1, 7),
    (2, 2048, 0), (2, 2048, -1), (2, 2048, 2**63-1), (2, -1, 8191),
    (3, -1, 12), (3, -1, 2**63-1), (3, -1, -1),
])
def test_sparse_declines_invalid_active_and_inactive_offsets(field, where, value):
    arrays = _case(4096)
    arrays[field][where] = value
    d, o = np.full((5,2), 0x5a, np.uint8), np.full((5,1), 0x5a, np.uint8)
    assert not NATIVE._xor_xdem_full(d, o, 9, 3, *arrays, True)
    assert (d == 0x5a).all() and (o == 0x5a).all()


@pytest.mark.parametrize("field", [0, 1, 4, 5])
def test_full_dispatch_guard_before_first_write(field):
    class Subclass(np.ndarray):
        pass

    model = _xdem_text.read("error(1) D0 L0\n")
    _, _, ptr, idx = model._arrays(omit_empty_mask=True)
    d, o = [np.zeros((4,1), np.uint8) for _ in range(2)]
    args = [d, o, 1, 1, np.array([0,2,1], np.int64), np.array([0,3], np.int64), ptr, idx]
    assert mx._live_packed_xor(model, *args)
    d.fill(0)
    o.fill(0)
    a = args[field]
    for bad in (a.view(Subclass), a.reshape(-1,1,1), a[::-1], a.astype(np.int32), a.astype(np.float64)):
        args[field] = bad
        assert not mx._live_packed_xor(model, *args)
        if field in (0, 1):
            assert not bad.any()
    args[field] = a
    if field in (0, 1):
        a.flags.writeable = False
    else:
        args[field] = a.astype(a.dtype.newbyteorder("S"))
    assert not mx._live_packed_xor(model, *args)
    assert not d.any() and not o.any()


def test_sparse_rate_fallback_and_padding(monkeypatch):
    model = _xdem_text.read("error(0.00001) D0 L2\n" * 1023 + "error(0.00002) D8 L0\n")
    _, _, ptr, idx = model._arrays(omit_empty_mask=True)
    hits = np.array([0,1,2,3], np.int64)
    counts = np.zeros(1024, np.int64)
    counts[[0,63,127,1023]] = 1
    first = np.r_[0, counts.cumsum()]
    for isa in ("scalar", "avx2", None):
        monkeypatch.setattr(_backend, "_default_isa", isa)
        if isa is None:
            monkeypatch.setenv("SDIM_NATIVE_ISA", "invalid")
        d, o = np.zeros((4,2), np.uint8), np.zeros((4,1), np.uint8)
        assert mx._live_packed_xor(model, d, o, 9, 3, hits, first, ptr, idx)
        np.testing.assert_array_equal(d, [[1,0],[1,0],[1,0],[0,1]])
        np.testing.assert_array_equal(o[:,0], [4,4,4,1])
        assert _backend._default_isa is isa
