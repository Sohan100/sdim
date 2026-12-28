"""Backward probes share scratch space across dimensions and probe orders."""

import numpy as np
import pytest
from sdim import _backend


def _fanout(native, d, n, reverse):
    # Multiply the control, then add or subtract it once on each other qudit.
    # Each successive probe sees a larger set of targets in the backward walk.
    factor = 2 if d % 2 == 1 and d > 3 else d - 1
    signs = [0] + [1 if j % 2 else -1 for j in range(1, n)]
    gates = [22] + [9 if sign > 0 else 10 for sign in signs[1:]] + [14] * n
    controls = [0] * n + list(range(n))
    targets = [-1] + list(range(1, n)) + [-1] * n
    mul = [factor] + [1] * (2 * n - 1)
    inv = [pow(factor, -1, d)] + [1] * (2 * n - 1)
    record = [-1] * n + list(range(n))

    # One shared target for cancellation, one distinct target and one zero.
    rptr = list(range(0, 3 * n + 1, 3))
    rtgt = [k for j in range(n) for k in (0, j + 1, n + 1)]
    rcoef = [k for j in range(n) for k in (1, 1 + j % (d - 1), 0)]
    probes = list(range(-1, 2 * n))
    if reverse:
        probes.reverse()
    count = len(probes)
    rows = (gates, controls, targets, mul, inv, record, rptr, rtgt, rcoef,
            [0] * count, [0] * count, [1] * count, probes, [4], [0, 0, 1, 1], [0, 1, 0, 1], [1])
    inputs = [np.array(row, dtype=np.int64) for row in rows]
    start, ptr, tgt, val = native.dem_responses(*inputs, d, n)

    # A forward X fault reaches the directly measured control and the later
    # copies, or only qudit 1 if injected there. Z faults reach no record.
    expected_ptr, expected_tgt, expected_val = [0], [], []
    for op in probes:
        for qudit in (0, 1):
            coeff = {}
            if op < n + qudit:
                scale = factor if op < 0 and qudit == 0 else 1
                coeff[0] = scale
                coeff[qudit + 1] = scale * rcoef[3 * qudit + 1]
                if qudit == 0:
                    for j in range(max(1, op + 1), n):
                        coeff[0] += scale * signs[j]
                        coeff[j + 1] = scale * signs[j] * rcoef[3 * j + 1]
            for target, value in coeff.items():
                if value % d:
                    expected_tgt.append(target)
                    expected_val.append(value % d)
            expected_ptr.extend([len(expected_tgt)] * 2)
    for actual, expected in ((start, range(0, 4 * count + 1, 4)), (ptr, expected_ptr),
                             (tgt, expected_tgt), (val, expected_val)):
        assert actual.dtype == np.int64
        np.testing.assert_array_equal(actual, expected)

    # The binary shortcut must still reject out-of-range record coefficients.
    inputs[8][0] = d
    assert native.dem_responses(*inputs, d, n) is None


def test_backward_fanout_switches_dimension_and_order():
    native = _backend._native()
    if native is None:
        pytest.skip("the native backward sweep is unavailable")
    for i, (d, n) in enumerate(((3, 64), (2, 96), (5, 144), (2, 208), (4, 48), (2147483629, 24))):
        _fanout(native, d, n, bool(i % 2))
        _fanout(native, d, n, not i % 2)
