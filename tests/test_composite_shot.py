"""The shot of a circuit object by the prime powers of q, against the same shot on a WeylTableau."""
import random
from math import gcd

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._circuit_core import composite_records, core_of_text, counted_records, held_of
from sdim._composite_shot import composite_shot
from sdim._prime_powers import prime_powers

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")

DIMENSIONS = [4, 6, 8, 9, 12, 15, 30, 36, 1000006, 2147483646]
ONE = ["X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV"]
TWO = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]


def random_circuit(q, n, gates, rng, noise=True, tables=False):
    c = Circuit(n, q)
    repeat = [1, 1, 1] + [k for p, e in prime_powers(q) for k in range(p, min(q, 28), p) if e > 1]
    names = ONE + 3 * ["one"] + 3 * TWO[:2] + TWO + ["MUL", "M", "M", "M_X", "RESET", "MR", "TICK"] + noise * ["N1", "N1", "N2"]
    for _ in range(gates):
        name, a = rng.choice(names), rng.randrange(n)
        some = rng.sample(range(n), rng.randint(1, n))
        if name == "one":
            c.add_gate(rng.choice("HP"), some)
        elif name in ONE or name in ("M", "M_X", "RESET"):
            c.add_gate(name, some if rng.random() < .3 else a)
        elif name == "MR":
            c.add_gate("M", a)
            c.add_gate("RESET", a)
        elif name == "TICK":
            c.add_gate(name)
        elif name == "MUL":
            c.add_gate(name, a, a=next(k for k in iter(lambda: rng.randrange(1, q), None) if gcd(k, q) == 1))
        elif name == "N1":
            if tables:
                c.add_gate(name, a, pauli_probs={(1, 0): .4, (q - 1, 1): .3})
            else:
                c.add_gate(name, some, prob=rng.choice((.05, .4)), noise_channel=rng.choice("dfp"))
        elif n > 1:
            b = rng.choice([i for i in range(n) if i != a])
            if name == "N2":
                c.add_gate(name, a, b, prob=rng.choice((.05, .4)))
            else:
                for _ in range(rng.choice(repeat) if name != "SWAP" else 1):
                    c.add_gate(name, a, b)
    c.add_gate("M", list(range(n)))
    return c


def compare(c, seed):
    """How many errors, random and fixed outcomes the shot has."""
    held = held_of(c)
    got = composite_records(held.core, seed, held.objects)
    qudits, values, fixed = got.arrays()
    errors = got.errors()
    want, flags, _ = composite_shot(c, seed, errors)
    assert values.tolist() == want and fixed.tolist() == flags
    assert qudits.tolist() == [op.qudit_index for op in c.operations if op.gate_id in (14, 15, 16)]
    return np.array([len(errors), len(flags) - sum(flags), sum(flags)])


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", DIMENSIONS)
def test_the_shot_is_that_of_the_tableau(q, tables):
    rng, total = random.Random(q + tables), np.zeros(3)
    for k in range(25):
        total += compare(random_circuit(q, 1 + k % 6, 40, rng, tables=tables), rng.getrandbits(64))
    assert (total > 25).all()


@pytest.mark.parametrize("q", DIMENSIONS)
def test_wider_shots(q):
    rng = random.Random(q)
    compare(random_circuit(q, 40, 150 if q < 1e6 else 60, rng), 7)


@pytest.mark.parametrize("q", [4, 8, 9])
def test_an_error_before_an_outcome_that_is_random_in_part(q):
    """
    The control is uniform and its copy to the power p is a multiple of p, so with X^x before the measurement the outcome is x
    mod p and random above it.  A shift added to the outcome of a shot without the error would be another allowed value.
    """
    p = prime_powers(q)[0][0]
    c = Circuit(2, q)
    c.add_gate("H", 0)
    for _ in range(p):
        c.add_gate("CNOT", 0, 1)
    c.add_gate("N1", 1, prob=1.0, noise_channel="f")
    c.add_gate("M", 1)
    c.add_gate("M", 0)
    held, seen = held_of(c), set()
    for seed in range(200):
        got = composite_records(held.core, seed)
        (_, x, _, _, _), = got.errors()
        _, (first, second), fixed = got.arrays()
        assert first % p == x % p and (first - x - p * second) % q == 0 and not fixed.any()
        assert composite_shot(c, seed, got.errors())[0] == [first, second]
        seen.add((x, int(first)))
    assert len(seen) > (q - 1) * (q // p) / 2


@pytest.mark.parametrize("q", [2, 3, 5, 7, 131, 65537, 2147483629])
def test_at_a_prime_it_is_the_counted_shot(q):
    """With Z^((q + 1) / 2) after each P for the counted shot at odd q, whose P has another phase."""
    for seed in range(20):
        rng = random.Random(seed)
        c = random_circuit(q, 1 + seed % 6, 60, rng)
        other = Circuit(c.num_qudits, q)
        if q < 200:
            for op in c.operations:
                other.operations.append(op)
                if q > 2 and op.name in ("P", "P_INV"):
                    for _ in range((q + 1) // 2):
                        other.add_gate("Z" if op.name == "P" else "Z_INV", op.qudit_index)
        else:
            other.operations = [op for op in c.operations if op.name not in ("P", "P_INV")]
            c = other
        one, two = composite_records(held_of(c).core, seed), counted_records(held_of(other).core, seed)
        assert one.errors() == two.errors()
        assert all(np.array_equal(a, b) for a, b in zip(one.arrays(), two.arrays()))


def test_a_loop_runs_its_rounds():
    round_ = Circuit(3, 12)
    for name, at in (("H", (0,)), ("CNOT", (0, 1)), ("CNOT", (0, 1)), ("N1", (1,)), ("M", (1,)), ("CNOT", (1, 2)), ("RESET", (0,))):
        round_.add_gate(name, *at, **({"prob": .3} if name == "N1" else {}))
    assert compare(round_ * 50, 1)[1] > 10


@pytest.mark.parametrize("q", [2, 3])
def test_a_measurement_with_a_reset(q):
    """Text has one row for both, and the RESET has a record too."""
    text = "H 0 1\nCX 0 2\nDEPOLARIZE1(0.4) 0 1 2\nMR 0 1 2\nREPEAT 9 {\n    H 1\n    CX 1 0 1 2\n    X_ERROR(0.3) 0 2\n    MR 2 0\n}\nM 0 1 2\n"
    core = core_of_text(text, q)
    for seed in range(30):
        one, two = composite_records(core, seed), counted_records(core, seed)
        assert one.errors() == two.errors() and np.any(one.arrays()[1])
        assert all(np.array_equal(a, b) for a, b in zip(one.arrays(), two.arrays()))
