"""The private one-shot file columns may be contiguous but not aligned."""

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


_NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(_NATIVE, "xdem_one"), reason="needs the native one-shot sampler")


def _unaligned(a):
    view = np.ndarray(a.shape, a.dtype, bytearray(a.nbytes + 1), offset=1)
    view[:] = a
    assert view.size and view.flags.c_contiguous and not view.flags.aligned
    return view


@pytest.mark.parametrize("slot", [*range(10), None])
def test_contiguous_byte_offset_reader_columns(slot):
    # The last line fires after a long inactive prefix. All seven special
    # columns are nonempty, including the two rotations of the same axis.
    text = ("xdem 1 detectors 9 observables 1 gauge 1 hidden 0 tc 1\n"
            "axis Q0 img D8 gauge g0\n" + "error(0.000000001) D2\n" * 131 +
            "error(1) D0 L0 x Q0 rot +Q0 late +Q0\n")
    model = mx.read_xdem(text)
    eager, flat = model._as_read("xdem_one")
    original = flat[:3] + flat[3]
    cols = tuple(_unaligned(a) if slot is None or slot == i else a for i, a in enumerate(original))
    raw = (*cols[:3], cols[3:], *flat[4:])
    expected = np.zeros((1, 2), np.uint8), np.zeros((1, 1), np.uint8)
    eager(3, *flat, *expected)
    for draw in (eager, getattr(_NATIVE, "_xdem_one_as_read", eager)):
        got = tuple(np.zeros_like(a) for a in expected)
        draw(3, *raw, *got)
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(a, b)
    fresh = getattr(_NATIVE, "_xdem_one_packed", None)
    if fresh is not None and (got := fresh(3, raw, np.empty)) is not None:
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(a, b)
    assert _NATIVE.xdem_rotating(raw[3]) == 1
    want = _NATIVE.xdem_law([131], *flat)
    for a, b in zip(_NATIVE.xdem_law([131], *raw), want, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(cols, original, strict=True):
        np.testing.assert_array_equal(a, b)
