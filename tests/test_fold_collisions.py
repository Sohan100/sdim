"""Exercise exact duplicates and folded-bitmap collisions on either side of the 2048-event cutoff."""

import numpy as np
import pytest

from sdim import _backend
from sdim._frame_forward import ForwardShots
from sdim._poisson_plan import FRAME_STREAM
from sdim._poisson_tables import choice_table, count_table
from tests._poisson_reference import Generator, choose
from tests.test_short_choices import _plan


pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="requires native frame tables")


def _oracle(plan, kind, sites, seed, expected_events, axis=None):
    # Group 1 is block 0. Group 0 is a quiet third wire. Inspect only tile 1.
    key = ForwardShots(plan, seed, 128, from_table=False).key
    gen = Generator(key, FRAME_STREAM, plan.pairs)
    counts = count_table(64 * sites * kind.rate)
    word = gen.step()[0]
    events = counts.first + sum(int(t) <= word for t in counts.thresholds)
    assert events == expected_events
    table = choice_table(list(kind.weights))
    assert table.bits == 2 and len({int(t) for t in table.threshold if t}) == 1

    # Four counters let us rule out fixtures where a wrong decision cancels
    # out by parity. The low and high 64 bits encode the two measured wires.
    exact = folded_only = every = visible_only = 0
    seen, folded, visible = {}, set(), set()
    distinct = duplicate = hidden = previous_batch = 0
    for i in range(0, events, 8):
        if i % 32 == 0:
            where = gen.step()
        sources, values = gen.step(), gen.step()
        for lane in range(min(8, events - i)):
            shot = (where[lane] >> (16 * ((i // 8) % 4))) & 63
            gate = (sources[lane] * sites) >> 64
            wire = gate % 2 if axis is None else axis
            bit = kind.rows[choose(table, values[lane])][wire]
            key, slot = (gate, shot), (gate % 1024, shot)
            if bit:
                mask = 1 << (shot + 64 * wire)
                every ^= mask
                if slot not in folded:
                    folded_only ^= mask
                if key not in visible:
                    visible_only ^= mask
                visible.add(key)
                if key not in seen:
                    exact ^= mask
                    distinct += slot in folded
                else:
                    duplicate += 1
                    hidden += not seen[key][0]
                    previous_batch += seen[key][1] // 256 != (i + lane) // 256
            folded.add(slot)
            seen.setdefault(key, (bit, i + lane))
    assert distinct and duplicate and hidden and previous_batch
    assert exact not in (folded_only, every, visible_only)

    a, b = np.array([(exact >> k) & 1 for k in range(128)], np.uint8).reshape(2, 64)
    det = np.zeros((64, plan.widths[0]), np.uint8)
    det[:, 0], det[:, -1] = a, a ^ b
    return det, b[:, None]


def _draw(plan, seed, first, count, packed, isa, from_table):
    src = ForwardShots(plan, seed, first + count, isa=isa, from_table=from_table)
    src.next(first)
    rows = tuple(np.full((count, (n + 7) // 8 if packed else n), 0xA5, np.uint8) for n in plan.widths)
    src.fill(src.next(count), rows, packed, threads=1)
    return rows


@pytest.mark.parametrize("sites,seed,events,case,axis", [
    (3278, 1, 2047, "biased01", None), (3260, 2, 2048, "biased01", None),
    (3281, 1, 2049, "biased01", None),
    # The heavy outcome is invisible. The other two map to the same active axis.
    (3910, 2, 1916, "read_x", 0), (3910, 2, 1916, "read_z", 1),
])
def test_folded_slot_and_true_duplicates_across_exact_limit(sites, seed, events, case, axis):
    plan, (kind,) = _plan(case, sites)
    assert plan.shots == 64 and plan.pairs == 3
    expected = _oracle(plan, kind, sites, seed, events, axis)
    before = plan.native.bytes()
    # Activate on exactly 6144 complete shots. Check one pair per gate.
    _draw(plan, seed, 0, 6144, True, "scalar", True)
    assert 0 < plan.native.bytes() - before - 8 * (sites + 1) <= 128
    for packed in (False, True):
        want = tuple(np.packbits(a, bitorder="little", axis=1) for a in expected) if packed else expected
        for table, isa in [(False, "scalar"), *((True, name) for name in _backend.native_supported_isas())]:
            got = _draw(plan, seed, 64, 64, packed, isa, table)
            for a, b in zip(got, want, strict=True):
                np.testing.assert_array_equal(a, b, err_msg=f"{isa=} {table=} {packed=} {events=}")
