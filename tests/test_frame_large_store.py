"""Gate padding leaves the event stream and the last few detector terms intact."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit
from sdim._frame_forward import plan_of
from .test_frame_forward import ISAS, NATIVE, rows

pytestmark = pytest.mark.skipif(not NATIVE, reason="needs the native store reader")


@pytest.mark.parametrize("gate, wires, delta, q", [
    ("N1", 5, -1, 2),
    ("N2", 49, 0, 2),
    ("N1", 513, 1, 2),
    ("N2", 5, 0, 3),
    ("N1", 5, 1, 6),
    ("N2", 5, 1, 2**31 - 2),
    ("N1", 5, -1, 2**31 - 1),
])
def test_last_detector_terms_of_a_large_store(gate, wires, delta, q):
    # The padded store has 1,536 rows. Its first two detectors and final
    # observable use three terms. The others bring the total to one before,
    # at, or one past the initial term capacity of a large store.
    length = 1536
    count = length // 2
    width, more = divmod(length + min(wires, 512) + delta - 3, count)
    assert width == 2

    def make(padded):
        c = Circuit(wires, q)
        if padded:
            # These gates touch only a spare wire and consume no random draws.
            for k in range(length - count - 7):
                c.add_gates("P" if k % 2 else "P_INV", [2] * 96)
        for sites in (1024, 1):
            if gate == "N1":
                c.add_gates("N1", [0] * sites, noise_channel="d", prob=0.01)
            else:
                c.add_gates("N2", [0] * sites, [1] * sites, prob=0.01)
        c.add_gate("M", 0)
        c.add_gate("M", 1)
        c.add_gate("DETECTOR", expr="rec[-1]")
        c.add_gate("DETECTOR", expr="rec[-2]")
        for k in range(count):
            c.add_gate("DETECTOR", expr="rec[-1]+rec[-2]+rec[-1]" if k < more else "rec[-1]+rec[-2]")
        c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
        return plan_of([c], wires, q)

    # A thread can keep gate storage from an earlier plan. Use a new
    # thread so every padded circuit starts with no reserved gate space.
    with ThreadPoolExecutor(max_workers=1) as pool:
        large = pool.submit(make, True).result()
    small = make(False)
    assert large.native.gate_count() == 96 * (length - count - 7) + 2
    expected = rows(small, 5791, 0, 65, "scalar")
    for isa in ISAS:
        det, obs = rows(large, 5791, 0, 65, isa)
        np.testing.assert_array_equal(det, expected[0])
        np.testing.assert_array_equal(obs, expected[1])
        a, b = det[:, :1], det[:, 1:2]
        assert a.any() or b.any()
        assert np.all(det[:, 2:2 + more] == (2 * a + b) % q)
        assert np.all(det[:, 2 + more:] == (a + b) % q)
        np.testing.assert_array_equal(obs, a)
