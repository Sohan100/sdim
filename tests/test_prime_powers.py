"""Outcomes of a WeylTableau that come from outside, and their split into the prime powers of q."""
import itertools
import random
from collections import Counter
from math import prod

import numpy as np
import pytest

from sdim import Circuit, Program, _streams
from sdim._prime_powers import outcome_by_parts, part_seeds, prime_powers, seeded_outcomes
from sdim.tableau._draws import outcome_chooser, with_chosen_outcomes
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
        with_chosen_outcomes(chooser, given.simulate)
        assert random.getstate() == after
        assert rows(given) == rows(usual)
        assert given.stabilizer_tableau == usual.stabilizer_tableau


@pytest.mark.parametrize("q", DIMENSIONS)
def test_outcomes_by_parts_run_through_a_tableau(q, monkeypatch):
    """measure_z refuses a value that isn't allowed, so this runs through only if the parts are right."""
    monkeypatch.setattr("sdim._streams.COMPOSITE", False)       # its shots choose their outcomes themselves
    parts = [p ** e for p, e in prime_powers(q)]
    asked = Counter()
    for seed in range(4):
        own = random.Random(seed)

        def draw(i, part):
            assert part == parts[i]
            asked[i] += 1
            return own.randrange(part)

        random.seed(seed)
        with_chosen_outcomes(lambda s, kappa: outcome_by_parts(q, s, kappa, draw), Program(circuit_of(5, q, seed)).simulate)
    assert all(asked[i] for i in range(len(parts)))


def test_a_value_that_is_not_allowed_is_refused_and_the_chooser_ends_with_its_work():
    q = 6
    tableau = WeylTableau(1, q)
    tableau.hadamard(0)
    with pytest.raises(ValueError, match="not an allowed outcome"):
        with_chosen_outcomes(lambda s, kappa: q, lambda: tableau.measure_z(0))
    assert outcome_chooser() is None
    first, second = with_chosen_outcomes(lambda s, kappa: 4, lambda: [tableau.measure_z(0) for _ in range(2)])
    assert first.measurement_value == second.measurement_value == 4 and second.deterministic


@pytest.mark.parametrize("q", [2, 3, 5, 7, 97, 65537, 2147483629])
def test_at_a_prime_the_outcomes_are_those_of_the_record_fills(q, monkeypatch):
    """Row 0 of the sampler of docs/design/measurement-records.md, on more random outcomes than a block has."""
    n = 40
    c = Circuit(n, q)
    for _ in range(30):
        c.add_gate("H", list(range(n)))
        c.add_gate("M", list(range(n)))
    monkeypatch.setattr(_streams, "EVENTS", True)
    np.random.seed(5)
    row = np.asarray(Program(c).sample_measurements(1)).reshape(-1).tolist()
    np.random.seed(5)
    from sdim._frame_forward import _draw_seed
    seed = int(_draw_seed())
    assert part_seeds(q, seed) == [seed]
    chooser = seeded_outcomes(q, seed)
    assert [chooser(q, 0) for _ in range(30 * n)] == row


@pytest.mark.parametrize("q", [4, 6, 9, 12, 36])
def test_the_streams_of_the_parts_are_uniform_and_independent(q):
    count = 400 * q
    seen = np.zeros(q)
    pairs = np.zeros((q, q))
    chooser = seeded_outcomes(q, 11)
    before = chooser(q, 0)
    for _ in range(count):
        m = chooser(q, 0)
        seen[m] += 1
        pairs[before, m] += 1
        before = m
    for table in (seen, pairs):
        mean = count / table.size
        chi, free = ((table - mean) ** 2 / mean).sum(), table.size - 1
        assert abs(chi - free) < 5 * (2 * free) ** 0.5


def test_a_part_with_a_fixed_outcome_leaves_its_stream_alone():
    """So a part can draw its numbers alone, without a word from the others."""
    q = 12
    seeds = part_seeds(q, 3)
    assert len(set(seeds)) == 2 and 3 not in seeds
    whole = seeded_outcomes(q, 3)
    steps = [(12, 0), (3, 1), (4, 2), (3, 0), (6, 1), (12, 0)]
    got = [whole(s, kappa) for s, kappa in steps]
    for i, part in enumerate((4, 3)):
        alone = seeded_outcomes(part, seeds[i])
        for (s, kappa), m in zip(steps, got):
            size = {4: {12: 4, 3: 1, 4: 4, 6: 2}, 3: {12: 3, 3: 3, 4: 1, 6: 3}}[part][s]
            rest = kappa % (part // size)
            assert m % part == (rest if size == 1 else alone(size, rest))


@pytest.mark.parametrize("q, parts", [
    (1, ()), (2, ((2, 1),)), (6, ((2, 1), (3, 1))), (49, ((7, 2),)), (2 ** 30, ((2, 30),)), (2147483647, ((2147483647, 1),)),
    (2147483646, ((2, 1), (3, 2), (7, 1), (11, 1), (31, 1), (151, 1), (331, 1))), (46337 ** 2, ((46337, 2),)),
    (2 * 211 * 1000003, ((2, 1), (211, 1), (1000003, 1))), (211 ** 2 * 223, ((211, 2), (223, 1)))])
def test_the_parts_of_q(q, parts):
    assert prime_powers(q) == parts
