"""Separate the low X and high Z halves of an equal-rate two-column frame table."""

import numpy as np
import pytest

from sdim import _backend
from sdim._frame_draws import FLIP, PHASE
from sdim._frame_forward import ForwardPlan, ForwardShots, _Kinds, _counter
from sdim._poisson_plan import FRAME_STREAM
from tests._poisson_reference import Generator
from tests.test_frame_table_rows import _pauli_rows

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs native frame tables")


@pytest.mark.parametrize("channel,form", [("f", FLIP), ("p", PHASE)])
def test_fixed_columns_pick_x_or_z_and_honor_block_first(channel, form):
    # An X on wire 0 flips a. Only a Z flips b between the two H gates on
    # wire 1. The second block has a nonzero first site and a different wire.
    width, sites = 4103, 16384 + 257
    kinds = _Kinds(2)
    group, kind = kinds.noise({"noise_channel": channel, "prob": 1 / 1024}, False)
    noise = np.empty((sites, 5), np.int64)
    noise[:16384] = group, 1, 0, 0, kind
    noise[16384:] = group, 1, 1, 0, kind
    gates = np.array([(5, 1, 0), (5, 1, 0), (14, 0, 0), (14, 1, 0)], np.int64)
    # D0=a, Dlast=a+b, L0=b. The last two places exceed the 12-bit limit.
    ends = np.ones(width + 2, np.int64)
    ends[0], ends[-2], ends[-1] = 0, 3, 4
    frame = _backend._native().FrameForward(2, 2)
    frame.load(gates.ravel(), np.empty(0, np.int64), noise.ravel(), ends,
               np.array([0, 0, 1, 1], np.int64), np.ones(4, np.int64), width)
    plan = ForwardPlan(2, 2, frame, None, kinds, frame.counts(len(kinds.kinds)))
    assert plan.shots == 64 and plan.widths == (width, 1) and plan.make_table("places")
    blocks, _ = frame.parts()
    assert [(b[3], b[4]) for b in blocks] == [(0, 16384), (16384, 257)]
    assert all(b[0] == form and b[6] for b in blocks)
    seed = 47
    shots = 12800      # 12 events per site
    key = ForwardShots(plan, seed, shots, from_table=False).key
    events = _counter(plan.means)(0, Generator(key, FRAME_STREAM, 0).step()[0])
    assert events > 256
    before = frame.bytes()
    for first, n, packed in [(0, shots, True), (17, 2 * plan.shots + 53, False)]:
        args = plan, seed, first, n, packed
        expected = _pauli_rows(*args, table=False)
        det, obs = _pauli_rows(*args, table=True)
        np.testing.assert_array_equal(det, expected[0])
        np.testing.assert_array_equal(obs, expected[1])
        assert 0 < frame.bytes() - before - 8 * sites <= 32
        a, b = det[:, 0] & 1, obs[:, 0] & 1
        if form == FLIP:
            assert a.any() and not b.any()
        else:
            assert b.any() and not a.any()
