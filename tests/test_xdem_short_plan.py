"""The private reader plan must preserve the existing xDEM solver's inputs and outputs."""

from pathlib import Path

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

NATIVE = _backend._native()
PLAN = getattr(NATIVE, "_xdem_short_plan", None)
pytestmark = pytest.mark.skipif(PLAN is None, reason="needs the native xDEM reader plan")
FILES = sorted((Path(__file__).parent / "testdata" / "xtim" / "xdem").glob("*.xdem"))


def _rows(plan, lines, nd, no, packed=True):
    # Each individual line, adjacent pairs, no lines and all lines. No
    # dependence on how likely a line is to fire with the supplied rates.
    n = 2 * lines + 2
    each = np.arange(lines, dtype=np.int64)
    ids = np.stack([each, lines + each, lines + (each + 1) % lines, np.full_like(each, n-1)], axis=1)
    first = np.arange(lines+1, dtype=np.int64) * 4
    prefix = np.array([71, 83, 97, 29], dtype=np.uint32)
    det = np.full((n, (nd+7)//8 if packed else nd+no), 0xA5, np.uint8)
    obs = np.full((n, (no+7)//8), 0xA5, np.uint8) if packed else None
    plan.draw(np.sort(ids, axis=1).ravel(), first, 0, n, prefix, nd, det, obs, "scalar")
    if not packed:
        return det
    return np.concatenate((np.unpackbits(det, axis=1, bitorder="little", count=nd),
                           np.unpackbits(obs, axis=1, bitorder="little", count=no)), axis=1)


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.stem)
def test_reader_examples_match_general_solver(path):
    model = mx.XdemModel.from_file(path, sampler_only=True)
    _, flat = model._as_read("XdemShots")
    p, _, _, _, _, nd, no = flat
    direct = PLAN(*flat, model.num_gauge)
    classic = NATIVE.XdemShots(*model._kernel_tables(), nd + no)
    want = _rows(classic, len(p), nd, no, False)
    for packed in (False, True):
        np.testing.assert_array_equal(_rows(direct, len(p), nd, no, packed), want)


def _array(seq):
    return np.asarray(seq, np.int64)


def _raw(width=10, axes=1):
    a = axes - 1
    # Both signs of a rotation, the same axis also present in late,
    # cancellations, and a flip of the last possible axis.
    raw = (np.arange(6), [0, 1, 1, 1, 1, 1, 1], [a], np.arange(7),
           [2*a, 2*a+1]*3, [0, 1, 2, 3, 4, 4, 4], [2*a, 2*a+1, 2*a+1, 2*a])
    header = [0, 0, 0, 1, 0] * a + [1, 2, 0, width-1, 1, 63, 1, 0]
    return [np.full(6, 0.01), _array(range(7)), _array([1]*6), tuple(map(_array, raw)),
            _array(header).tobytes(), width-1, 1]


@pytest.mark.parametrize("width,axes", [(10, 1), (64, 65), (65, 1), (128, 129), (129, 1), (256, 256)])
def test_reader_last_axis_and_last_bit(width, axes):
    p, ptr, idx, special, packed, nd, no = _raw(width, axes)
    # Assemble general tables independently. Combined exponents are
    # +2, -2, 0, 0, +1, -1 on signed axis axes-1.
    image = np.zeros((axes, (width+63)//64), np.uint64)
    image[-1, 0] = 1
    image[-1, -1] |= np.uint64(1 << ((width-1) % 64))
    gauge = np.zeros((axes, 1), np.uint64)
    gauge[-1, 0] = 1 << 63
    sign = np.zeros(axes, np.int64)
    sign[-1] = 1
    classic = NATIVE.XdemShots(ptr, idx, _array([0, 1, 2, 2, 2, 3, 4]), _array([axes-1]*4),
                               _array([2, 2, 1, 3]), special[1], special[2], image, gauge, sign, width)
    direct = PLAN(p, ptr, idx, special, packed, nd, no)
    np.testing.assert_array_equal(_rows(direct, 6, nd, no), _rows(classic, 6, nd, no, False))


def test_reader_unaligned_input_is_copied():
    def unaligned(x):
        a = np.ndarray(x.shape, x.dtype, bytearray(x.nbytes+1), offset=1)
        a[:] = x
        return a

    p, ptr, idx, fields, packed, nd, no = _raw()
    expected = _rows(PLAN(p, ptr, idx, fields, packed, nd, no), 6, nd, no)
    src = [unaligned(a) for a in (p, ptr, idx, *fields)]
    plan = PLAN(*src[:3], tuple(src[3:]), packed, nd, no)
    for a in src:
        a[:] = 0
    np.testing.assert_array_equal(_rows(plan, 6, nd, no), expected)


def test_reader_refuses_malformed_columns():
    for slot, bad in [(0, np.zeros(6, np.int64)), (0, np.full(6, np.nan)),
                      (1, np.arange(7, dtype=np.uint64)), (1, np.arange(7, dtype=">i8")),
                      (1, np.arange(7, dtype=np.int32)), (1, np.arange(7).reshape(-1, 1)),
                      (1, np.repeat(np.arange(7), 2)[::2]), (1, _array([0, 2, 1, 3, 4, 5, 6])),
                      (1, np.arange(8)), (2, _array([0, 1, 10, 3, 4, 5])),
                      (3, ()), (4, b"\0"), (4, _array([0, 0, 0, 0]*257).tobytes()),
                      (5, -1), (6, 256), (6, (1 << 63) - 1)]:
        raw = _raw()
        raw[slot] = bad
        with pytest.raises((TypeError, ValueError, BufferError)):
            PLAN(*raw)
    for part, index, value in [(0, 1, 0), (0, 5, 6), (1, -1, 2), (2, 0, 1), (3, 1, 2),
                               (4, 0, -1), (5, -1, -1), (6, 1, 2)]:
        raw = _raw()
        raw[3][part][index] = value
        with pytest.raises(ValueError):
            PLAN(*raw)
    for index, value in [(0, 2), (1, -1), (2, -1), (3, 10), (5, 64), (7, -1)]:
        raw = _raw()
        words = np.frombuffer(raw[4], np.int64).copy()
        words[index] = value
        raw[4] = words.tobytes()
        with pytest.raises(ValueError):
            PLAN(*raw)
    with pytest.raises(ValueError):
        PLAN(*_raw(), 63)


@pytest.mark.parametrize("lean", [False, True])
def test_reader_private_plan_dispatch_and_fallback(monkeypatch, lean):
    path = next(p for p in FILES if p.stem == "ccz_toy")
    model = mx.XdemModel.from_file(path, sampler_only=lean)
    calls = []

    def direct(*args):
        calls.append(PLAN(*args))
        return calls[-1]

    monkeypatch.setattr(NATIVE, "_xdem_short_plan", direct)
    one = mx._packed_plan(model)
    assert len(calls) == 1 and one[0] is calls[0] and mx._packed_plan(model)[0] is one[0]
    assert "axes" not in vars(model)
    monkeypatch.setattr(NATIVE, "_xdem_short_plan", None)
    other = mx.XdemModel.from_file(path, sampler_only=lean)
    fallback = mx._packed_plan(other)
    assert fallback is not None and "axes" not in vars(other)
    want = _rows(fallback[0], other.num_lines, other.num_detectors, other.num_observables)
    np.testing.assert_array_equal(_rows(one[0], model.num_lines, model.num_detectors, model.num_observables), want)
    _ = model.axes
    assert mx._packed_plan(model) is None
