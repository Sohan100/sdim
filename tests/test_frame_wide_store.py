"""Repeated wide rows, with TICK moved as an independent control for the flat reader."""
from concurrent.futures import ThreadPoolExecutor
import math
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim.circuit import operations_of
from .test_frame_flat_rounds import _digest, _random_state

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs native frame calls")


def _store(rows, slots, copies, width, checks, late, moved, change):
    # One initial round, one template and the copies. Each round finishes
    # with TICK, which starts the next interval after a run of detectors.
    steps = copies + 2
    tail = rows - (1 + steps * (11 + checks))
    pad = slots - (8 + steps * (width + 25 + checks) + tail - 1)
    assert pad > 0 and tail >= 5
    c = Circuit(8, 2)
    c.add_gates("I", [0] * pad)
    c.add_gates("RESET", list(range(8)))
    measured = [4, 5, 6]
    targets = [0, 1, 2]
    for turn in range(steps):
        different = moved and turn % 3 == 2 and turn + 1 < steps
        # One alteration after 16 complete copies exercises the irregular suffix.
        altered = turn == steps - 2
        name = "f" if altered and change == "channel" else "d"
        prob = math.nextafter(0.01, 1.0) if altered and change == "rate" else 0.01
        c.add_gates("N1", [0, 1, 2, 3] + [0] * (width - 7), noise_channel=name, prob=prob)
        c.add_gates("H", measured)
        if different:
            c.add_gate("TICK")
        c.add_gates("N1", measured, noise_channel="d", prob=0.01)
        c.add_gates("CNOT", targets, measured)
        c.add_gates("N2", targets, measured, prob=0.0125)
        c.add_gates("H_INV", measured)
        c.add_gates("N1", measured, noise_channel="f", prob=0.003)
        c.add_gates("M", measured)
        c.add_gates("RESET", measured)
        c.add_gates("N1", measured, noise_channel="f", prob=0.003)
        for k in range(checks):
            back = 1 + k % 3
            expr = f"rec[-{back}]"
            if turn:
                expr += f" + rec[-{back + 3}]"
            c.add_gate("DETECTOR", expr=expr)
        if not different:
            c.add_gate("TICK")
    if late:
        c.add_gate("N1", 1, noise_channel="d", prob=0.01001)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    for _ in range(tail - 4 - int(late)):
        c.add_gate("TICK")
    store = operations_of(c)
    assert store._packed() == rows
    assert len(store.qudits) == len(store.targets) == slots * 8
    return c


def _trace(rows, slots, copies, width, checks, late, moved, change):
    random.seed(31075)
    np.random.seed(85301)
    c = _store(rows, slots, copies, width, checks, late, moved, change)
    p = Program(c)
    steps = copies + 2
    first = p.sample_detectors(1, dtype="auto")
    assert first[0].shape == (1, checks * steps + 1) and first[1].shape == (1, 1)
    trace = [(_digest(first), _random_state())]
    plan = p.__dict__["_forward_plan"][1]
    frame = plan.native
    blocks, kinds = frame.parts()
    counts = frame.counts(len(kinds))
    split = (width - 3) if change else 0
    expected = [width * steps - split, 3 * steps, 6 * steps]
    if split or late:
        expected.append(split or 1)
    assert list(counts) == expected
    assert sum(block[4] for block in blocks) == sum(counts)
    assert frame.records() == 6 * steps + 9 and frame.gate_count() == 15 * steps + 9
    trace.append((blocks, kinds, counts, frame.widths()))
    if late:
        assert plan.make_table("places")
    for shots in (8, 65, 257):
        arrays = p.sample_detectors(shots, dtype="auto", bit_packed=shots != 65)
        trace.append((_digest(arrays), _random_state()))
    records = p.sample_measurements(17, dtype="auto", bit_packed=True)
    trace.append((_digest([records]), _random_state()))
    return trace


def _compare(rows, slots, copies, width, checks, late, change=""):
    # New threads keep each read independent of previously reserved native buffers.
    old = random.getstate(), np.random.get_state()
    try:
        case = rows, slots, copies, width, checks, late
        with ThreadPoolExecutor(max_workers=1) as pool:
            plain = pool.submit(_trace, *case, False, change).result()
        with ThreadPoolExecutor(max_workers=1) as pool:
            control = pool.submit(_trace, *case, True, change).result()
        assert plain == control
    finally:
        random.setstate(old[0])
        np.random.set_state(old[1])


@pytest.mark.parametrize("rows, slots, copies, width, checks, late", [
    (8191, 65536, 16, 256, 3, False),
    (8192, 65535, 16, 256, 3, False),
    (8192, 65536, 16, 256, 3, False),
    (8193, 65537, 15, 274, 3, False),
    (9748, 146414, 21, 195, 3, False),   # 4,095 sites in copies of the first group
    (9748, 146414, 17, 241, 3, True),    # 4,097 sites, then a new kind in the same group
    (16383, 146414, 18, 256, 3, False),
    (16384, 146414, 18, 256, 3, False),
    # At 440 detectors per round the final detector ends at row 9,021.
    # The suffix then has 1,023, 1,024 or 1,025 rows, including its TICK.
    (10044, 146414, 18, 256, 440, False),
    (10045, 146414, 18, 256, 440, False),
    (10046, 146414, 18, 256, 440, False),
])
def test_wide_rounds_match_rows_with_moved_ticks(rows, slots, copies, width, checks, late):
    _compare(rows, slots, copies, width, checks, late)


@pytest.mark.parametrize("change", ["rate", "channel"])
def test_wide_rounds_stop_at_changed_noise(change):
    _compare(10045, 146414, 18, 256, 440, False, change)
