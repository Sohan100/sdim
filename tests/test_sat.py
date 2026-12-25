"""The MaxSAT problems: their optimum, against the shortest error search, Stim's problem and brute force."""

from itertools import product

import numpy as np
import pytest

from sdim import Circuit
from sdim._error_search import shortest_error
from sdim._sat import likeliest_error_sat_problem, shortest_error_sat_problem
from sdim.dem import DetectorErrorModel, ErrorMechanism


def _solve(text):
    """The optimal cost of a WDIMACS problem, or None: unit propagation and branch and bound."""
    lines = [line.split() for line in text.splitlines() if line and line[0] not in "c"]
    top = int(lines[0][4])
    hard, soft = [], []
    for words in lines[1:]:
        weight, clause = int(words[0]), [int(w) for w in words[1:-1]]
        (hard if weight == top else soft).append((weight, clause))
    hard = [clause for _, clause in hard]
    watching = {}
    for clause in hard:
        for literal in clause:
            watching.setdefault(-literal, []).append(clause)
    best = [None]

    def propagate(value, queue):
        while queue:
            literal = queue.pop()
            if value.get(abs(literal)) is not None:
                if value[abs(literal)] != (literal > 0):
                    return False
                continue
            value[abs(literal)] = literal > 0
            for clause in watching.get(literal, ()):
                free = []
                for other in clause:
                    set_to = value.get(abs(other))
                    if set_to is None:
                        free.append(other)
                    elif set_to == (other > 0):
                        break
                else:
                    if not free:
                        return False
                    if len(free) == 1:
                        queue.append(free[0])
        return True

    def cost(value):
        return sum(weight for weight, clause in soft
                   if all(value.get(abs(a)) is not None and value[abs(a)] != (a > 0) for a in clause))

    # Branch on the variables of the soft clauses first, "unused" before "used".
    order = [abs(clause[0]) for _, clause in soft]

    def search(value):
        if best[0] is not None and cost(value) >= best[0]:
            return
        variable = next((v for v in order if v not in value), None)
        if variable is None:
            for clause in hard:
                if not any(value.get(abs(a)) == (a > 0) for a in clause):
                    free = [a for a in clause if abs(a) not in value]
                    if not free:
                        return
                    variable = abs(free[0])
                    break
        if variable is None:
            best[0] = cost(value)
            return
        for literal in (-variable, variable):
            more = dict(value)
            if propagate(more, [literal]):
                search(more)

    start = {}
    if propagate(start, [clause[0] for clause in hard if len(clause) == 1]) and all(clause for clause in hard):
        search(start)
    return best[0]


def _random_model(rng, q, mechanisms=6, detectors=3, rank=1):
    out = []
    for _ in range(int(rng.integers(1, mechanisms + 1))):
        generators = []
        for _ in range(int(rng.integers(1, rank + 1))):
            targets = rng.choice(detectors + 1, int(rng.integers(1, 4)), replace=False)
            generators.append({int(t): int(rng.integers(1, q)) for t in sorted(targets)})
        out.append(ErrorMechanism(float(rng.uniform(0.001, 0.4)), generators))
    return DetectorErrorModel(q, detectors, 1, out)


def test_equals_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    rng = np.random.default_rng(1)
    solvable = 0
    for trial in range(1000):
        n = int(rng.integers(2, 5))
        theirs = stim.Circuit()
        theirs.append("R", range(n))
        for _ in range(int(rng.integers(1, 6))):
            a, b = rng.choice(n, 2, replace=False).tolist()
            theirs.append("CX", [a, b])
            theirs.append("X_ERROR", [int(rng.integers(n))], float(rng.uniform(0.001, 0.3)))
        theirs.append("M", range(n))
        for _ in range(int(rng.integers(1, 4))):
            picks = rng.choice(n, int(rng.integers(1, 3)), replace=False)
            theirs.append("DETECTOR", [stim.target_rec(int(r) - n) for r in picks])
        theirs.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1 - int(rng.integers(n)))], 0)
        ours = from_stim(str(theirs))
        for mine, other in ((shortest_error_sat_problem(ours), theirs.shortest_error_sat_problem),
                            (likeliest_error_sat_problem(ours), theirs.likeliest_error_sat_problem)):
            text = other()
            # With no mechanism on an observable Stim writes -1 as an unsigned number for the
            # literal, which a solver takes as a free variable; there is no logical error then.
            expected = None if "18446744073709551615" in text else _solve(text)
            found = _solve(mine)
            assert found == expected, (trial, str(theirs), mine)
            solvable += found is not None
    assert solvable > 500


@pytest.mark.parametrize("q", [2, 3, 5])
def test_shortest_cost_is_the_size_of_the_shortest_error(q):
    rng = np.random.default_rng(q)
    found_some = 0
    for trial in range(150):
        model = _random_model(rng, q, mechanisms=5 if q < 5 else 4, rank=2 if q < 5 else 1)
        best = shortest_error(model, 6)
        cost = _solve(shortest_error_sat_problem(model))
        assert cost == (None if best is None else len(best)), trial
        found_some += cost is not None
    assert found_some > 30


@pytest.mark.parametrize("q", [2, 3, 5])
def test_likeliest_cost_against_brute_force(q):
    rng = np.random.default_rng(q + 10)
    for trial in range(100):
        model = _random_model(rng, q, mechanisms=4)
        odds = [np.log((1 - m.probability + m.probability / q) / (m.probability / q)) for m in model.mechanisms]
        weights = [round(100 * value / max(odds)) for value in odds]
        best = None
        for multiples in product(range(q), repeat=len(model.mechanisms)):
            total = [0] * 4
            for a, mechanism in zip(multiples, model.mechanisms):
                for t, v in mechanism.generators[0].items():
                    total[t] = (total[t] + a * v) % q
            if not any(total[:3]) and total[3]:
                cost = sum(w for a, w in zip(multiples, weights) if a)
                best = cost if best is None else min(best, cost)
        assert _solve(likeliest_error_sat_problem(model)) == best, trial


def test_tables_and_refusals():
    circuit = Circuit(2, 3)
    circuit.add_gate("N1", [0, 1], pauli_probs={(1, 0): 0.01, (2, 1): 0.02})
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-2] - rec[-1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    assert _solve(shortest_error_sat_problem(circuit)) == 2
    text = likeliest_error_sat_problem(circuit)
    assert "table rows" in text and _solve(text) is not None
    for call in (shortest_error_sat_problem, likeliest_error_sat_problem):
        with pytest.raises(ValueError, match="WDIMACS"):
            call(circuit, format="CNF")
    with pytest.raises(ValueError, match="quantization"):
        likeliest_error_sat_problem(circuit, quantization=0)
    nothing = DetectorErrorModel(3, 1, 1, [ErrorMechanism(0.1, [{0: 1}])])
    assert _solve(shortest_error_sat_problem(nothing)) is None
    with pytest.raises(ValueError, match="clauses"):
        shortest_error_sat_problem(DetectorErrorModel(65537, 1, 1, [ErrorMechanism(0.1, [{0: 1, 1: 1}])]))
