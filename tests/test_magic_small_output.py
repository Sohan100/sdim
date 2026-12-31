"""Ownership and representation of short native magic sampler outputs."""
import numpy as np
import pytest

from sdim import _backend, magic
from sdim.stim_io import from_stim


pytestmark = pytest.mark.skipif(_backend._native() is None, reason="requires native sampler")
PAIR = """RX 0 1
T 0
X_ERROR(0.125) 0
T_DAG 0
Z_ERROR(0.25) 1
MX 0 1
DETECTOR rec[-2]
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
"""


def _circuit(nd, observable):
    text = PAIR if observable else PAIR.partition("OBSERVABLE")[0]
    return from_stim(text + "DETECTOR rec[-1]\n"*(nd-2), dimension=2)


@pytest.mark.parametrize("nd,obs", [(2,False), (2,True), (31,True), (32,True), (33,True), (127,True)])
@pytest.mark.parametrize("dtype", [np.uint8, np.int64])
def test_short_rows_fresh_across_pool_cutoffs(nd, obs, dtype):
    circ = _circuit(nd, obs)
    # One separate draw gives rows independent of these boundaries, including
    # a 256x32 int64 detector array at the output pool threshold.
    sizes = [64]*20 + [255, 1, 256, 257, 63, 64, 65, 511, 1024, 2048, 17]
    expected = magic.compile_sampler(circ, seed=4671, dtype=dtype).sample(sum(sizes), threads=1)
    sampler = magic.compile_sampler(circ, seed=4671, dtype=dtype)
    at, kept = 0, []
    for i, n in enumerate(sizes):
        packed = i%4 == 1
        pair = sampler.sample(n, threads=1, bit_packed=packed)
        for rows, whole in zip(pair, expected, strict=True):
            target = whole[at:at+n]
            if packed:
                target = np.packbits(target, axis=1, bitorder="little")
            assert rows.dtype == target.dtype and rows.shape == target.shape
            assert rows.flags.writeable and rows.flags.c_contiguous and rows.flags.aligned
            assert rows.tobytes() == target.tobytes()
            assert all(not np.shares_memory(rows, old) for old, _ in kept)
            rows.fill(37+i)
            kept.append((rows,37+i))
        at += n
    assert all((a==value).all() for a,value in kept)


@pytest.mark.parametrize("item,dtype", [(1,np.uint8), (8,np.int64)])
def test_private_rest_size_errors_never_touch_the_caller(item, dtype):
    s = magic.compile_sampler(_circuit(2,True), seed=71, dtype=dtype)
    s.sample(1)
    held = s._compiled.held
    rest = held.call(1,3,1,64,None,0,item,"scalar")[2]
    ref = [a.copy() for a in rest]
    for bad in ((rest[0][:-1],rest[1]), (rest[0],rest[1][:-1]), (rest[0],)):
        with pytest.raises(ValueError, match="wrong sizes|rest is"):
            held.call(13,3,0,64,bad,64,item,"scalar")
    d,o,tail = held.call(13,3,0,64,rest,64,item,"scalar")
    assert tail is None
    for a,b,c in zip((d,o),rest,ref,strict=True):
        assert a.flags.owndata and a.base is None and not np.shares_memory(a,b)
        np.testing.assert_array_equal(a,c[64:128])
        a.fill(0xa5)
        np.testing.assert_array_equal(b,c)
