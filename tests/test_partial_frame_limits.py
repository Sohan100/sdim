"""Compare partial table draws to whole-tile gate draws, including tail and full groups."""
import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._frame_forward import ForwardShots, plan_of

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="compare native table and gate runs")


def _plan(q, width, obs, rate, mixed=False):
    c = Circuit(4, q)
    if mixed:
        c.add_gate("H", 1)
    for r in range(16):
        a, b = r % 3, (r + 1) % 3
        c.add_gate("CNOT", a, b)
        # For ordinary blocks pair every H so all noiseless outputs are
        # fixed. Their short table needs no random fill. Mixed blocks also
        # exercise random fills and first-event tables.
        if not mixed:
            c.add_gate("H", a)
        c.add_gate("N1", a, noise_channel="f", prob=rate)
        c.add_gate("N1", b, noise_channel="p", prob=rate)
        c.add_gate("N1", a, noise_channel="d", prob=rate * (1.125 if r % 2 else 1))
        c.add_gate("N2", a, b, prob=rate * (1.125 if r % 2 else 1))
        c.add_gate("H", a)
    if mixed:
        c.add_gate("N2", 1, 0, pauli_probs={(1, 0, 1, 0): 0.04, (0, 1, 0, 1): 0.02})
        c.add_gate("N1", 0, noise_channel="f", prob=0.5)
        c.add_gate("N1", 1, noise_channel="d", prob=0.75)
    c.add_gates("M", [0, 1, 2, 3])
    for kind, n in (("DETECTOR", width), ("LOGICAL_OBSERVABLE", obs)):
        for i in range(n):
            c.add_gate(kind, expr=("rec[-4] + rec[-3]", "rec[-2]", "rec[-3] + rec[-2]", "rec[-1]")[i % 4])
    plan = plan_of([c], 4, q)
    assert plan.native is not None and plan.make_table("bits" if q == 2 else "places")
    assert plan.widths == (width, obs)
    return plan


def _draw(plan, seed, first, n, table, packed, isa):
    draws = ForwardShots(plan, seed, first + n, isa=isa, from_table=table)
    draws.next(first)
    out = tuple(np.full((n, (w + 7) // 8 if packed else w), 255, np.uint8 if packed else np.int64)
                for w in plan.widths)
    draws.fill(draws.next(n), out, packed, threads=1)
    return out


@pytest.mark.parametrize("q,width,obs", [
    (2, 5, 1), (2, 24, 1), (2, 64, 64), (2, 65, 0), (2, 128, 0), (2, 0, 96), (2, 64, 0),
    # Ordinary blocks for 3 and 4 words, including observable-only,
    # completely full and uneven rows. Five words takes the general path.
    (2, 120, 1), (2, 128, 128), (2, 192, 1), (2, 256, 0), (2, 0, 255), (2, 258, 0),
    (2, 65, 1), (2, 1, 65), (2, 513, 1), (3, 5, 1), (5, 5, 1), (257, 5, 1),
    (65537, 5, 1), (2147483629, 5, 1),
])
@pytest.mark.parametrize("rate", [0.001, 0.013, 0.047])
def test_partial_ring_paths(q, width, obs, rate):
    plan = _plan(q, width, obs, rate, mixed=q == 2 and width % 2 == 1)
    t = plan.shots
    for seed, first, n in (
        (0, 0, 1), (1, 0, 64), ((1 << 32) - 1, 1, t - 2),
        (1 << 32, t - 1, 2), ((1 << 63) - 1, t - 3, t + 8),
        (1 << 63, t + 1, 2 * t + 13), ((1 << 64) - 1, (1 << 40) + 17, 63),
        (0x5555555555555555, (1 << 40) + t - 63, 63),
        (0xAAAAAAAAAAAAAAAA, 2 * t - 1, 1),
    ):
        # Draw the entire enclosing interval through the gates and slice it, so
        # the reference never relies on a partial table's selection or offset.
        base = first // t * t
        block = ((first + n - base + t - 1) // t) * t
        entire = _draw(plan, seed, base, block, False, False, "scalar")
        expected = [a[first - base:first - base + n] for a in entire]
        for isa in dict.fromkeys(("scalar", _backend.native_isa())):
            for packed in (False, True) if q == 2 else (False,):
                found = _draw(plan, seed, first, n, True, packed, isa)
                for x, y in zip(expected, found, strict=True):
                    target = np.packbits(x.astype(np.uint8), axis=1, bitorder="little") if packed else x
                    np.testing.assert_array_equal(target, y)
