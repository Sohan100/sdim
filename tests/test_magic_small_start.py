"""Differential tests for the first blocks of a compiled qubit sampler."""
import numpy as np
import pytest

from sdim import _backend, magic
from sdim.stim_io import from_stim


pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs native compiler")
TEXT = """RX 0 1
T 0
X_ERROR(0.125) 0
T_DAG 0
Z_ERROR(0.25) 1
MX 0 1
DETECTOR rec[-2]
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
"""
ONE = TEXT.replace("Z_ERROR(0.25) 1\n", "")
CANCEL = ONE.replace("T_DAG 0", "X_ERROR(0.25) 0\nT_DAG 0")
TWO = TEXT.replace("Z_ERROR(0.25) 1", "T 1\nX_ERROR(0.25) 1\nT_DAG 1")
THREE = """RX 0 1 2
T 0
T 1
T 2
CX 0 1
CX 0 2
X_ERROR(0.125) 0
CX 0 2
CX 0 1
T_DAG 2
T_DAG 1
T_DAG 0
MX 0 1 2
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
"""
CASES = (ONE, TEXT, CANCEL, TWO, THREE, ONE.partition("OBSERVABLE")[0],
         ONE.replace("0.125", "0.001"), TEXT.replace("0.25", "0.125"),
         TEXT + "DETECTOR rec[-1]\n" * 61, TEXT + "DETECTOR rec[-1]\n" * 62)


def _same(a, b):
    if b is None:
        assert a is None
    elif type(b) is tuple:
        assert type(a) is tuple and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y)
    else:
        assert type(a) is np.ndarray and a.dtype == b.dtype and a.shape == b.shape
        assert a.flags.writeable and a.flags.c_contiguous
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("text", CASES)
@pytest.mark.parametrize("item", [1, 8])
def test_direct_compiler_matches_scalar(text, item):
    s = magic.compile_sampler(from_stim(text, dimension=2), seed=17, merge=False)
    s.sample(1)   # initialize geometric tables
    assert s._compiled is not None
    draw = s._compiled.held.call
    for isa in ("avx2", "avx512"):
        if isa not in _backend.native_supported_isas():
            continue
        for n in (1, 64, 256, 257, 512, 767, 1024, 1025, 1536, 1793, 2047, 2048, 2049):
            for start, step in ((1, 3), (2**64-1, 2**64-3), (0, 0)):
                args = start, step, (n+255)//256, n, None, 0, item
                scalar = draw(*args, "scalar")
                assert scalar is not None
                _same(draw(*args, isa), scalar)
        prefix = draw(7, 3, 1, 239, None, 0, item, "scalar")[2]
        assert prefix is not None
        for n in (1, 17, 18, 272, 273, 274, 1041, 1042, 2064, 2065, 2066):
            args = 19, 3, (n-17+255)//256, n, prefix, 239, item
            _same(draw(*args, isa), draw(*args, "scalar"))
        with pytest.raises(ValueError, match="states do not cover"):
            draw(1, 3, 1, 257, None, 0, item, isa)


@pytest.mark.parametrize("text", CASES)
def test_public_carry_across_layouts_and_plans(monkeypatch, text):
    sizes = [64]*24 + [1, 254, 2, 1024, 1025, 8193, 17]
    circ = from_stim(text, dimension=2)
    with monkeypatch.context() as patch:
        patch.setattr(_backend, "native_isa", lambda: "scalar")
        ref = magic.compile_sampler(circ, seed=73341, merge=False, dtype="auto")
        expected = ref.sample(sum(sizes), threads=1)
    s = magic.compile_sampler(circ, seed=73341, merge=False, dtype="auto")
    at = 0
    for i, n in enumerate(sizes):
        packed = i % 3 == 0
        actual = s.sample(n, threads=1, bit_packed=packed)
        for a, b in zip(actual, expected, strict=True):
            block = b[at:at+n]
            want = np.packbits(block, axis=1, bitorder="little") if packed else block
            assert a.dtype == want.dtype and a.shape == want.shape and a.tobytes() == want.tobytes()
            a.fill(0xaa)
        at += n
    assert s._next_block == (at + 255)//256
    assert s._rest[2] == at % 256
