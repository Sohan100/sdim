"""Outcomes of a WeylTableau that come from outside, and their split into the prime powers of q."""
import itertools
import random
from collections import Counter
from math import prod

import pytest

from sdim import Circuit, Program
from sdim._prime_powers import outcome_by_parts, prime_powers
from sdim.tableau._draws import chosen_outcomes, outcome_chooser
from sdim.tableau.tableau_composite import WeylTableau

DIMENSIONS = [4, 6, 8, 9, 12, 15, 30, 36, 1000006, 2147483646]


def circuit_of(n, q, seed, gates=60):
    r = random.Random(seed)
    c = Circuit(n, q)
    for _ in range(gates):
        g = r.choice(["H", "H_INV", "P", "P_INV", "CNOT", "CNOT", "CNOT_INV", "X", "Z", "M", "M", "M_X", "RESET", "N1"])
        a = r.randrange(n)
        if g.startswith("CNOT"):
            if n > 1:
                c.add_gate(g, *r.sample(range(n), 2))
        elif g == "N1":
            c.add_gate(g, a, prob=0.3)
        else:
            c.add_gate(g, a)
    c.add_gate("M", list(range(n)))
    return c


def rows(program):
    return [(r.qudit_index, r.deterministic, int(r.measurement_value))
            for shots in program.measurement_results for r in itertools.chain.from_iterable(shots)]


@pytest.mark.parametrize("q", DIMENSIONS + [2, 3, 97, 2**30, 3**19, 2147483629, 2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23])
def test_prime_powers(q):
    found = prime_powers(q)
    assert prod(p ** e for p, e in found) == q
    assert [p for p, _ in found] == sorted({p for p, _ in found})
    assert all(e > 0 and all(p % k for k in range(2, min(p, 50000)) if k * k <= p) for p, e in found)


@pytest.mark.parametrize("q", [2, 3, 4, 6, 8, 9, 12, 15, 30, 36])
def test_the_parts_give_each_allowed_outcome_equally_often(q):
    parts = [p ** e for p, e in prime_powers(q)]
    for s in (d for d in range(2, q + 1) if q % d == 0):
        eta = q // s
        for kappa in range(eta):
            seen = Counter(outcome_by_parts(q, s, kappa, lambda i, part: drawn[i])
                           for drawn in itertools.product(*map(range, parts)))
            assert sorted(seen) == [kappa + eta * k for k in range(s)]
            assert len(set(seen.values())) == 1


def test_only_random_parts_draw_and_a_prime_takes_the_number_itself():
    asked = []

    def draw(i, part):
        asked.append((i, part))
        return 3

    m = outcome_by_parts(36, 9, 1, draw)
    assert asked == [(1, 9)] and m % 4 == 1 and m % 9 == 3
    assert outcome_by_parts(7, 7, 0, draw) == 3


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("n", [1, 3, 8])
def test_a_tableau_takes_its_outcomes_from_outside(q, n):
    """With the draws of the default given from outside, the shot is the default one.  Nothing else is drawn."""
    for seed in range(4):
        circuit = circuit_of(n, q, seed)
        random.seed(seed)
        usual = Program(circuit)
        usual.simulate()
        after = random.getstate()

        def chooser(s, kappa):
            assert q % s == 0 and s > 1 and 0 <= kappa < q // s
            return (kappa + q // s * random.randint(0, q - 1)) % q

        random.seed(seed)
        given = Program(circuit)
        with chosen_outcomes(chooser):
            given.simulate()
        assert random.getstate() == after
        assert rows(given) == rows(usual)
        assert given.stabilizer_tableau == usual.stabilizer_tableau


@pytest.mark.parametrize("q", DIMENSIONS)
def test_outcomes_by_parts_run_through_a_tableau(q):
    """measure_z refuses a value that isn't allowed, so this runs through only if the parts are right."""
    parts = [p ** e for p, e in prime_powers(q)]
    asked = Counter()
    for seed in range(4):
        own = random.Random(seed)

        def draw(i, part):
            assert part == parts[i]
            asked[i] += 1
            return own.randrange(part)

        random.seed(seed)
        with chosen_outcomes(lambda s, kappa: outcome_by_parts(q, s, kappa, draw)):
            Program(circuit_of(5, q, seed)).simulate()
    assert all(asked[i] for i in range(len(parts)))


def test_a_value_that_is_not_allowed_is_refused_and_the_chooser_ends_with_its_block():
    q = 6
    tableau = WeylTableau(1, q)
    tableau.hadamard(0)
    with pytest.raises(ValueError, match="not an allowed outcome"):
        with chosen_outcomes(lambda s, kappa: q):
            tableau.measure_z(0)
    assert outcome_chooser() is None
    with chosen_outcomes(lambda s, kappa: 4):
        assert tableau.measure_z(0).measurement_value == 4
        assert tableau.measure_z(0).deterministic
