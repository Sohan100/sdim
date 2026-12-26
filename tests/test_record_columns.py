"""The noise of the records at q = 2 as columns (FrameForward.draw_columns), which gives the rows of the way through rows of detectors."""

import pickle
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim._measurement_records import plan_of

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="the columns are those of the extension")

KEYS = ((0, 1), (123, 457), (2**64 - 1, 2**63 + 1))


def noisy_circuit(rng, n: int, count: int, rate: float, kinds: int = 3) -> Circuit:
    circuit = Circuit(n, 2)
    for _ in range(count):
        a, b = rng.sample(range(n), 2)
        roll = rng.random()
        if roll < 0.4:
            circuit.add_gate(rng.choice(("CNOT", "CNOT", "CZ", "SWAP")), a, b)
        elif roll < 0.5:
            circuit.add_gate(rng.choice(("H", "P")), a)
        elif roll < 0.75:
            prob = rate * rng.choice((1, 1, 0.3))
            kind = rng.randrange(kinds)
            if kind == 2:
                circuit.add_gate("N2", a, b, prob=prob)
            else:
                circuit.add_gate("N1", a, noise_channel="fd"[kind], prob=prob)
        else:
            circuit.add_gate(rng.choice(("M", "M", "RESET", "M_X")), a)
    for a in range(n):
        circuit.add_gate("M", a)
    return circuit


def through_rows(plan, key, first, count, packed, isa, dtype=np.uint8):
    det, none = plan.det_rows(count)
    out = np.empty((count, plan.packed_width if packed else plan.columns), dtype=dtype)
    plan.noise.native.sample(*key, first, count, det, none, True, isa, plan.from_table, 0)
    assert plan.rows.sample(*key, first, count, det, out, packed, isa, False)
    return out


def through_columns(plan, key, first, count, packed, isa, dtype=np.uint8, stream=False):
    """None if this is not the way. No byte after the last row changes."""
    out = np.full((count + 1, plan.packed_width if packed else plan.columns), 0x5A, dtype=dtype)
    done = plan.rows.sample(*key, first, count, None, out[:count], packed, isa, stream, plan.noise.native, plan.from_table)
    assert (out[count] == 0x5A).all()
    if not done:
        assert (out == 0x5A).all()
        return None
    return out[:count]


@pytest.mark.parametrize("rate", (0.0004, 0.01, 0.3))
@pytest.mark.parametrize("n, count", ((3, 40), (12, 300), (40, 2500)))
def test_same_rows(n, count, rate):
    rng = random.Random(1000 * n + int(1e4 * rate))
    taken, sizes = 0, set()
    for _ in range(4):
        plan = plan_of([noisy_circuit(rng, n, count, rate)], n, 2)
        if plan is None or not plan.noisy:
            continue
        sizes.add(plan.noise.shots)
        for table in (False, True):
            plan.from_table = table and plan.noise.make_table()
            for shots in (5, 63, 64, 65, 200, 511, 513, 1024, 1700):
                key, first = rng.choice(KEYS), 1024 * rng.choice((0, 1, 77))
                packed = rng.random() < 0.5
                for isa in _backend.native_supported_isas():
                    found = through_columns(plan, key, first, shots, packed, isa)
                    if found is None:
                        assert plan.from_table      # a table of sets with many places
                        continue
                    taken += 1
                    np.testing.assert_array_equal(found, through_rows(plan, key, first, shots, packed, isa))
    assert taken > 100 and sizes


def test_every_type_and_streams():
    rng = random.Random(5)
    plan = plan_of([noisy_circuit(rng, 30, 1500, 0.01)], 30, 2)
    for dtype in (np.uint8, np.int16, np.uint32, np.int64):
        for isa in _backend.native_supported_isas():
            for stream in (False, True):
                found = through_columns(plan, KEYS[1], 0, 1300, False, isa, dtype, stream)
                np.testing.assert_array_equal(found, through_rows(plan, KEYS[1], 0, 1300, False, isa, dtype))


def test_when_it_is_not_the_way():
    rng = random.Random(6)
    plan, isa = plan_of([noisy_circuit(rng, 12, 300, 0.01)], 12, 2), _backend.native_isa()
    assert through_columns(plan, KEYS[1], 0, 4, True, isa) is None              # so few shots are faster without
    assert through_columns(plan, KEYS[1], 64, 100, True, isa) is None           # not the start of a block
    assert through_columns(plan, KEYS[1], 0, 0, True, isa) is None
    circuit = Circuit(2, 3)
    circuit.add_gate("N1", 0, prob=0.1)
    circuit.add_gate("M", 0)
    odd = plan_of([circuit], 2, 3)
    assert through_columns(odd, KEYS[1], 0, 100, False, isa) is None
    out, det = np.zeros((100, plan.columns), np.uint8), plan.det_rows(100)[0]
    arguments = *KEYS[1], 0, 100
    with pytest.raises(ValueError, match="wrong shape or type"):
        plan.rows.sample(*arguments, det, out, False, isa, False, plan.noise.native)
    with pytest.raises(ValueError, match="wrong shape or type"):
        plan.rows.sample(*arguments, None, out, False, isa, False, object())
    with pytest.raises(ValueError, match="no more shots"):
        plan.rows.sample(*KEYS[1], 2**63 - 1024, 512, None, out.repeat(6, 0)[:512], False, isa, False, plan.noise.native)
    # The plan of another circuit has other detectors.
    other = plan_of([noisy_circuit(rng, 12, 400, 0.01)], 12, 2)
    if other.rows.detectors() != plan.rows.detectors():
        assert not plan.rows.sample(*arguments, None, out, False, isa, False, other.noise.native)


@pytest.mark.parametrize("n, count, rate", ((4, 60, 0.02), (25, 900, 0.003)))
def test_calls_of_a_program(monkeypatch, n, count, rate):
    """First and later calls, of an object, a copy and a pickle, with and without packed bits, against calls through rows."""
    from sdim import _measurement_records as records

    circuit = noisy_circuit(random.Random(n), n, count, rate)
    calls = [(shots, packed) for shots in (1, 5, 100, 1000, 3000, 100, 1024) for packed in (False, True)]

    def rows(made):
        np.random.seed(8)
        random.seed(8)
        program = Program(made)
        return [program.sample_measurements(shots, bit_packed=packed) for shots, packed in calls]

    found = [rows(made) for made in (circuit, pickle.loads(pickle.dumps(circuit)), circuit + Circuit(n, 2))]

    seen = [0]

    def slow(self, key, first, out, packed, stream=False, isa=None):
        isa, seen[0] = isa or _backend.native_isa(), seen[0] + 1
        for lo in range(0, len(out), 1024):
            part = out[lo:lo + 1024]
            part[:] = through_rows(self, key, first + lo, len(part), packed, isa)

    monkeypatch.setattr(records.RecordPlan, "fill", slow)
    monkeypatch.setattr(records, "_made_calls", (_backend._native(), None))
    wanted = rows(circuit)
    assert seen[0] >= len(calls) - 2
    for one in found:
        for a, b in zip(one, wanted, strict=True):
            np.testing.assert_array_equal(a, b)
