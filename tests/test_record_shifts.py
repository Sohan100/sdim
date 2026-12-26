"""Records at q > 2 summed by shifts in the row of a shot (native/src/record_shifts.hpp) are those of the columns."""
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, Program, _backend
from sdim import _measurement_records as records

NATIVE = _backend._native()
ISAS = [isa for isa in _backend.native_supported_isas() if isa in ("avx2", "avx512")] if NATIVE is not None else []
pytestmark = pytest.mark.skipif(not ISAS, reason="needs the extension and AVX2")
PRIMES = (3, 5, 127, 131, 257, 32749, 65537, 2147483629)


def small_type(q):
    return np.uint8 if q <= 128 else np.uint16 if q <= 1 << 15 else np.uint32


def random_relations(rng, q, count):
    """Relations of `count` records: some random, terms at a few distances, near and far, with any factors."""
    distances = [rng.choice((1, 2, 3, 7, 15, 16, 31, 32, 33, 63, 64, 65, 100)) for _ in range(3)]
    ends, rows, factors, constants = [0], [], [], []
    free, odd, chain = rng.choice((0, 0.05, 0.4)), rng.choice((0, 0, 0.2)), rng.choice((0.3, 0.9))
    for j in range(count):
        if rng.random() < free:
            continue
        near = {j - d for d in distances if d <= j and rng.random() < chain}
        if j and rng.random() < 0.05:
            near |= set(rng.sample(range(j), min(j, rng.randint(1, 9))))
        for t in sorted(near):
            rows.append(t)
            factors.append(rng.randrange(1, q) if rng.random() < odd else rng.choice((1, q - 1)))
        rows.append(j)
        factors.append(1)
        ends.append(len(rows))
        constants.append(rng.choice((0, 0, rng.randrange(q))))
    return tuple(np.array(x, dtype=np.int64) for x in (ends, rows, factors, constants))


def both(made, isa, count, det, dtype, stream=False, first=0):
    outs = []
    for way in 0, 1:
        made._choose_shifts(way)
        assert made._shifted(isa) == bool(way)
        room = np.full(count * made_columns[made] + 5, 1, dtype=dtype)
        out = room[2:-3].reshape(count, -1)
        made.sample(9, 7, first, count, det, out, False, isa, stream)
        assert room[:2].tolist() == [1, 1] and room[-3:].tolist() == [1, 1, 1]
        outs.append(out)
    return outs


made_columns = {}


@pytest.mark.parametrize("q", PRIMES)
def test_random_relations(q):
    rng, numbers = random.Random(q), np.random.default_rng(q)
    small = small_type(q)
    for case in range(60):
        count = rng.choice((64, 65, 127, 128, 200, 333, 1000))
        relations = random_relations(rng, q, count)
        detectors = len(relations[3])
        if detectors < 64:
            continue
        made = NATIVE.RecordRows(q, count, rng.choice((8, 16, 64)), *relations)
        made_columns[made] = count
        shots = rng.choice((64, 65, 130, 300))
        det = numbers.integers(0, q, (shots, detectors)).astype(small)
        det[::3] = q - 1
        for isa in ISAS:
            for given in det, None:
                for dtype in {small, np.int64, np.uint32}:
                    a, b = both(made, isa, shots, given, dtype, stream=case % 2 == 1, first=64 * (case % 3))
                    assert (a == b).all(), (case, isa, dtype)
        del made_columns[made]


def rounds(q, n, count, seed):
    """Checks of a line of n qudits, `count` rounds, with noise."""
    rng = random.Random(seed)
    c = Circuit(n, q)
    ways = [rng.choice(("CNOT", "CNOT_INV")) for _ in range(n)]
    for a in range(n):
        c.add_gate("RESET", a)
    for _ in range(count):
        for a in range(0, n, 2):
            c.add_gate("N1", a, prob=0.05, noise_channel="d")
        for a in range(1, n, 2):
            c.add_gate(ways[a], a - 1, a)
            if a + 1 < n:
                c.add_gate(ways[a - 1], a + 1, a)
        for a in range(1, n, 2):
            c.add_gate("M", a)
        for a in range(1, n, 2):
            c.add_gate("RESET", a)
    for a in range(0, n, 2):
        c.add_gate("M_X" if rng.random() < 0.2 else "M", a)
    return c


@pytest.mark.parametrize("q", (3, 5, 257, 65537))
def test_programs_of_rounds_take_them(q):
    circuit = rounds(q, 41, 40, q)
    rows = []
    for way in 0, 1, -1:
        plan = records.plan_of([circuit], circuit.num_qudits, q)
        plan.rows._choose_shifts(way)
        made = {}
        for isa in ISAS:
            out = np.empty((1500, plan.columns), dtype=np.int64)
            plan.fill((5, 7), 0, out, False, False, isa)
            made[isa] = out
        assert all((out == made[ISAS[0]]).all() for out in made.values())
        rows.append(made[ISAS[0]])
    assert (rows[0] == rows[1]).all() and (rows[0] == rows[2]).all()
    if "avx512" in ISAS:
        assert plan.rows._shifted("avx512")
    assert not plan.rows._shifted("scalar")


def test_random_circuits():
    for seed in range(150):
        rng = random.Random(seed)
        q, n = rng.choice((3, 5, 257, 65537)), rng.randint(2, 9)
        c = Circuit(n, q)
        for _ in range(rng.randint(150, 500)):
            gate = rng.choice(("H", "P", "CNOT", "CNOT_INV", "M", "M", "M", "M_X", "RESET", "N1"))
            qudits = rng.sample(range(n), 2 if gate.startswith("CNOT") else 1)
            c.add_gate(gate, *qudits, **({"prob": 0.2, "noise_channel": "d"} if gate == "N1" else {}))
        plan = records.plan_of([c], n, q)
        if plan is None or plan.rows is None:
            continue
        for isa in ISAS:
            got = []
            for way in 0, 1:
                plan.rows._choose_shifts(way)
                out = np.empty((200, plan.columns), dtype=np.uint32)
                plan.fill((seed, 7), 0, out, False, False, isa)
                got.append(out)
            assert (got[0] == got[1]).all(), (seed, isa)


def test_threads_share_the_steps():
    circuit = rounds(3, 41, 40, 1)
    expected = None
    for _ in range(5):
        plan = records.plan_of([circuit], circuit.num_qudits, 3)
        plan.rows._choose_shifts(1)

        def one(_, plan=plan):
            out = np.empty((256, plan.columns), dtype=np.uint8)
            plan.fill((5, 7), 0, out, False)
            return out

        with ThreadPoolExecutor(8) as pool:
            outs = list(pool.map(one, range(16)))
        expected = outs[0] if expected is None else expected
        assert all((out == expected).all() for out in outs)


@pytest.mark.parametrize("q", (4, 6))
def test_composite_dimensions_keep_the_columns(q):
    circuit = rounds(q, 41, 40, 2)
    program = Program(circuit)
    program.sample_measurements(100)
    plan = records.plan_of([circuit], circuit.num_qudits, q)
    if plan is not None and plan.rows is not None and (plan.radix[plan.radix > 1] < q).any():
        plan.rows._choose_shifts(1)
        assert not any(plan.rows._shifted(isa) for isa in ISAS)
