"""Private probe tables can use arbitrary X and Z orders and nonzero selectors."""

from itertools import product

import numpy as np
import pytest
from sdim import _backend


def _check_layouts(native, d, layouts):
    # Coordinates 0, 1, 2, 3 select X0, Z0, X1, Z1 respectively.
    # Use out-of-range sentinels for unused slots and unreferenced qudits.
    count, second, kind = [], [], []
    for layout in layouts:
        count.append(len(layout))
        second.extend([(-7 if k == 2 else 9) if k >= 2 else 0 for k in layout] + [-5] * (4 - len(layout)))
        kind.extend([k % 2 for k in layout] + [9] * (4 - len(layout)))
    # The two H gates are undone before measuring. A fault on either qudit
    # reaches its own record as X before the first H and as Z after both Hs.
    gates = [5, 5, 6, 6, 14, 14]
    codes, first, other, ops = [], [], [], []
    start, ptr, tgt, val = [0], [0], [], []
    for code, layout in enumerate(layouts):
        for op in (1, -1):
            codes.append(code)
            first.append(0 if any(k < 2 for k in layout) else 75)
            other.append(1 if any(k >= 2 for k in layout) else -13)
            ops.append(op)
            start.append(start[-1] + len(layout))
            for k in layout:
                if k % 2 == (op == 1):
                    tgt.append(k // 2)
                    val.append(1 if k < 2 else d - 1)
                ptr.append(len(tgt))
    rows = (gates, [0, 1] * 3, [-1] * 6, [1] * 6, [1] * 6, [-1] * 4 + [0, 1],
            [0, 1, 2], [0, 1], [1, d - 1], codes, first, other, ops, count, second, kind, [0] * len(count))
    inputs = [np.array(row, dtype=np.int64) for row in rows]
    result = native.dem_responses(*inputs, d, 2)
    for actual, expected in zip(result, (start, ptr, tgt, val), strict=True):
        np.testing.assert_array_equal(actual, expected)

    # The last bit of the mask must never hide a malformed second pair.
    inputs[11][codes.index(63)] = -11
    assert native.dem_responses(*inputs, d, 2) == ("index", -11)
    inputs[15][4 * 63 + 3] = 2
    assert native.dem_responses(*inputs, d, 2) is None


def test_all_private_probe_layouts():
    native = _backend._native()
    if native is None:
        pytest.skip("the native backward sweep is unavailable")
    # Codes 62 and 63 are in the mask, 64 and 65 use the ordinary loop.
    pairs = [(0, 1), (0, 1, 2, 3)] * 2
    layouts = [p for n in range(5) for p in product(range(4), repeat=n)]
    for lo in range(0, len(layouts), 62):
        batch = layouts[lo:lo + 62]
        batch += [()] * (62 - len(batch))
        for d in (2, 3):
            _check_layouts(native, d, batch + pairs)


def test_empty_probes_and_large_record_index():
    native = _backend._native()
    if native is None:
        pytest.skip("the native backward sweep is unavailable")
    columns = ([14], [0], [-1], [1], [1], [0], [0, 1], [0], [1], [0, 0], [4, 4], [-1, -1],
               [0, -1], [0], [9] * 4, [9] * 4, [0])
    inputs = [np.array(row, dtype=np.int64) for row in columns]
    result = native.dem_responses(*inputs, 2, 1)
    for actual, expected in zip(result, ([0, 0, 0], [0], [], []), strict=True):
        np.testing.assert_array_equal(actual, expected)
    inputs[5][0] = np.iinfo(np.int64).max
    assert native.dem_responses(*inputs, 2, 1) is None
