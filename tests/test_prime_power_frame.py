"""native/src/prime_power_frame.cpp against WeylTableau: every record, and the size of the set it is drawn from."""
import random
from math import gcd

import numpy as np
import pytest

from sdim import _backend
from sdim._prime_powers import outcome_by_parts, prime_powers
from sdim.tableau.tableau_composite import WeylTableau
from sdim.tableau._draws import with_chosen_outcomes
from sdim.tableau.tableau_gates import _apply_pauli_powers

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None, reason="needs the extension")
ISAS = native.supported_isas() if native is not None else []
OPS = ["H", "H_INV", "P", "P_INV", "CNOT", "CNOT_INV", "X", "Z", "MUL", "M", "RESET"]
CODE = {name: i for i, name in enumerate(OPS)}
METHOD = {"H": "hadamard", "H_INV": "hadamard_inv", "P": "phase", "P_INV": "phase_inv", "CNOT": "cnot",
          "CNOT_INV": "cnot_inv"}


def repeats(q):
    """How often a gate is repeated, so that outcomes come up that are random in a part of their values only."""
    return [1, 1, 1] + [k for p, e in prime_powers(q) for k in range(p, min(q, 28), p) if e > 1]


def random_ops(n, q, steps, rng):
    ops = []
    while len(ops) < steps:
        name = rng.choice(OPS + ["CNOT", "CNOT", "M"])
        a, b = rng.randrange(n), 0
        if name in ("CNOT", "CNOT_INV"):
            if n == 1:
                continue
            b = rng.choice([i for i in range(n) if i != a])
        elif name in ("X", "Z"):
            b = rng.randrange(q)
        elif name == "MUL":
            b = next(k for k in iter(lambda: rng.randrange(1, q), None) if gcd(k, q) == 1)
        count = rng.choice(repeats(q)) if name[0] in "CP" else 1
        ops += [(CODE[name], a, b)] * count
    return ops


def tableau_run(n, q, ops, draws):
    """(s, kappa, outcome) for each measurement.  Part i of measurement j draws draws[i][j]."""
    tableau, found, drawn = WeylTableau(n, q), [], []

    def chooser(s, kappa):
        j = len(found)
        m = outcome_by_parts(q, s, kappa, lambda i, part: int(draws[i][j]) % part)
        drawn.append((s, kappa, m))
        return m

    def work():
        for code, a, b in ops:
            name = OPS[code]
            if name in METHOD:
                getattr(tableau, METHOD[name])(*((a, b) if name.startswith("CNOT") else (a,)))
            elif name == "MUL":
                tableau.multiply(a, b)
            elif name in "XZ":
                _apply_pauli_powers(tableau, a, b if name == "X" else 0, b if name == "Z" else 0)
            else:
                result = tableau.measure_z(a)
                m = int(result.measurement_value)
                found.append((1, m, m) if result.deterministic else drawn[-1])
                if name == "RESET":
                    _apply_pauli_powers(tableau, a, -m, 0)

    with_chosen_outcomes(chooser, work)
    return found


def frame_run(n, p, e, ops, draws, isa):
    frame = native.PrimePowerFrame(n, p, e, isa)
    return [tuple(map(int, row)) for row in zip(*frame.run(np.array(ops, dtype=np.int64).reshape(-1, 3), draws))]


def check(n, q, ops, rng, isas):
    measured = sum(OPS[c] in ("M", "RESET") for c, _, _ in ops)
    draws = [np.array([rng.randrange(p ** e) for _ in range(measured)], dtype=np.int64) for p, e in prime_powers(q)]
    expected = tableau_run(n, q, ops, draws)
    for i, (p, e) in enumerate(prime_powers(q)):
        part = p ** e
        wanted = [(gcd(s, part), kappa % (part // gcd(s, part)), m % part) for s, kappa, m in expected]
        for isa in isas:
            assert frame_run(n, p, e, ops, draws[i], isa) == wanted, (n, q, p, isa)
    return expected


@pytest.mark.parametrize("q", [2, 3, 5, 4, 8, 9, 16, 25, 27, 32, 49, 64, 81, 125, 128, 243, 256, 6, 12, 15, 18, 30, 36, 72])
def test_records_are_those_of_the_tableau(q):
    rng = random.Random(q)
    found = []
    for k in range(40):
        n = 1 + k % 7
        found += check(n, q, random_ops(n, q, 90, rng), rng, ISAS)
    sizes = {s for s, _, _ in found}
    assert {1, q} <= sizes
    if any(e > 1 for _, e in prime_powers(q)):
        assert any(1 < gcd(s, p ** e) < p ** e for s in sizes for p, e in prime_powers(q) if e > 1)


@pytest.mark.parametrize("q", [512, 3 ** 9, 3 ** 10, 181 ** 2, 2 ** 15, 2 ** 16, 2 ** 17, 46337 ** 2, 2 ** 30, 3 ** 19, 5 ** 13,
                               1000006, 2147483646, 2147483629])
def test_records_at_large_powers(q):
    rng = random.Random(q)
    for k in range(12):
        n = 1 + k % 5
        check(n, q, random_ops(n, q, 60, rng), rng, ISAS)


@pytest.mark.parametrize("q", [4, 8, 9, 12, 36])
@pytest.mark.parametrize("n", [17, 40])
def test_records_of_wider_circuits(q, n):
    """Wide enough for the vector loops."""
    rng = random.Random(q * n)
    check(n, q, random_ops(n, q, 500, rng), rng, ISAS)


@pytest.mark.parametrize("q", [4, 9, 32771, 2 ** 17])
def test_records_of_a_long_circuit(q):
    """So many collapses that the frame gives them to all strings and clears its list, more than once."""
    rng = random.Random(q)
    n, ops = 6, []
    for _ in range(3000):
        a, b = rng.sample(range(n), 2)
        ops += [(CODE["H"], a, 0), (CODE["CNOT"], a, b), (CODE["P"], b, 0), (CODE["M"], rng.randrange(n), 0)]
    check(n, q, ops, rng, ISAS[-1:])


@pytest.mark.parametrize("q", [4, 9, 2 ** 17, 3 ** 10])
def test_records_of_many_measurements_in_a_row(q):
    """The strings of the measurements that come next take their changes together."""
    rng = random.Random(q)
    n, ops = 72, []
    for _ in range(3):
        for _ in range(3):
            ops += [(CODE[rng.choice("HP")], a, 0) for a in range(n)]
            order = rng.sample(range(n), n)
            ops += [(CODE["CNOT"], a, b) for a, b in zip(order[::2], order[1::2])]
        ops += [(CODE[rng.choice(["M", "RESET"])], a, 0) for a in rng.choices(range(n), k=n)]
    check(n, q, ops, rng, ISAS)
