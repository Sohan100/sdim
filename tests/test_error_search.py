"""The shortest logical error search, against Stim at q = 2 and against brute force at q > 2."""

from itertools import combinations, product

import numpy as np
import pytest

from sdim import Circuit
from sdim._error_search import _Errors, _truncated_search, shortest_error, shortest_graphlike_error
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable

EVERY = 10 ** 9


def _model(q, num_detectors, num_observables, generators):
    return DetectorErrorModel(q, num_detectors, num_observables,
                              [ErrorMechanism(0.01, [dict(g) for g in gens]) for gens in generators])


def _check(model, found, max_degree=None, parts=False):
    """
    A returned set is detector-free and logical, holds each mechanism once (unless its parts count
    on their own), and each entry is an effect its mechanism lists, within the degree limit.
    """
    q = model.dimension
    detectors, observables = {}, {}
    assert parts or len({error.mechanism for error in found}) == len(found)
    for error in found:
        assert max_degree is None or len(error.detectors) <= max_degree, error
        table = model.mechanisms[error.mechanism].table
        if table is not None:
            assert list(error.coefficients) in table.coefficients.tolist()
        assert any(error.coefficients)
        effect = {}
        for a, gen in zip(error.coefficients, model.mechanisms[error.mechanism].generators):
            for t, v in gen.items():
                effect[t] = (effect.get(t, 0) + a * v) % q
        effect = {t: v for t, v in effect.items() if v}
        flips = dict(error.detectors)
        flips.update({model.num_detectors + k: v for k, v in error.observables.items()})
        assert effect == flips
        for t, v in error.detectors.items():
            detectors[t] = (detectors.get(t, 0) + v) % q
        for t, v in error.observables.items():
            observables[t] = (observables.get(t, 0) + v) % q
    assert not any(detectors.values())
    assert any(observables.values())


def _size(found):
    return None if found is None else len(found)


def _listed(model, mech, max_degree):
    """The effects a mechanism can apply: every combination of its generators, or the rows of its table."""
    q, nd = model.dimension, model.num_detectors
    if mech.table is None:
        rows = product(range(q), repeat=len(mech.generators))
    else:
        rows = [row for row, p in zip(mech.table.coefficients.tolist(), mech.table.probabilities.tolist()) if p]
    vectors = set()
    for c in rows:
        v = [0] * (nd + model.num_observables)
        for a, gen in zip(c, mech.generators):
            for t, x in gen.items():
                v[t] = (v[t] + a * x) % q
        if any(v) and (max_degree is None or sum(map(bool, v[:nd])) <= max_degree):
            vectors.add(tuple(v))
    return sorted(vectors)


def _brute(model, max_degree, max_size):
    """The smallest logical set, over every listed effect of every set of mechanisms, one to each."""
    q, nd = model.dimension, model.num_detectors
    effects = [e for e in (_listed(model, mech, max_degree) for mech in model.mechanisms) if e]
    for size in range(1, max_size + 1):
        for chosen in combinations(range(len(effects)), size):
            for vectors in product(*(effects[i] for i in chosen)):
                total = [sum(x) % q for x in zip(*vectors)]
                if not any(total[:nd]) and any(total[nd:]):
                    return size
    return None


def _brute_parts(model):
    """
    The smallest logical set of the graphlike search: every listed effect with at most two detectors
    is an error of its own.  The fewest of them that reach each sum, one effect after another.
    """
    q, nd = model.dimension, model.num_detectors
    best = {(0,) * (nd + model.num_observables): 0}
    for mech in model.mechanisms:
        for effect in _listed(model, mech, 2):
            for total, size in list(best.items()):
                new = tuple((a + b) % q for a, b in zip(total, effect))
                if size + 1 < best.get(new, size + 2):
                    best[new] = size + 1
    return min((size for total, size in best.items() if not any(total[:nd]) and any(total[nd:])), default=None)


def _random_generators(rng, q, num_detectors, num_observables, count, max_degree, max_rank=1):
    out = []
    for _ in range(count):
        gens = []
        for _ in range(int(rng.integers(1, max_rank + 1))):
            degree = int(rng.integers(1, max_degree + 1))
            targets = rng.choice(num_detectors, size=min(degree, num_detectors), replace=False).tolist()
            gen = {t: int(rng.integers(1, q)) for t in targets}
            for k in range(num_observables):
                if rng.random() < 0.3:
                    gen[num_detectors + k] = int(rng.integers(1, q))
            gens.append(gen)
        out.append(gens)
    return out


# --------------------------------------------------------------------- q = 2, against Stim


def _stim_dem(stim, model):
    lines = []
    for mech in model.mechanisms:
        targets = [f"D{t}" if t < model.num_detectors else f"L{t - model.num_detectors}"
                   for t in mech.generators[0]]
        lines.append(f"error(0.01) {' '.join(targets)}")
    lines += [f"detector D{t}" for t in range(model.num_detectors)]
    lines += [f"logical_observable L{k}" for k in range(model.num_observables)]
    return stim.DetectorErrorModel("\n".join(lines))


def _stim_size(search):
    try:
        return len(search())
    except ValueError:
        return None


def test_graphlike_equals_stim_on_random_models():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(1)
    found_some = 0
    for _ in range(1000):
        nd = int(rng.integers(2, 14))
        model = _model(2, nd, int(rng.integers(1, 3)), _random_generators(rng, 2, nd, 2, int(rng.integers(2, 30)), 3))
        model.num_observables = 2
        theirs = _stim_dem(stim, model)
        ours = shortest_graphlike_error(model)
        assert _size(ours) == _stim_size(lambda: theirs.shortest_graphlike_error(ignore_ungraphlike_errors=True))
        if ours:
            found_some += 1
            _check(model, ours)
    assert found_some > 500


def test_general_equals_stim_on_random_models():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(2)
    found_some = 0
    for trial in range(1000):
        nd = int(rng.integers(2, 9))
        model = _model(2, nd, 2, _random_generators(rng, 2, nd, 2, int(rng.integers(2, 16)), 4))
        theirs = _stim_dem(stim, model).compile_sampler if False else _stim_dem(stim, model)
        circuit_size = _stim_size(lambda: _stim_search(stim, theirs))
        ours = shortest_error(model, 12, max_detectors=EVERY)
        assert _size(ours) == circuit_size, trial
        if ours:
            found_some += 1
            _check(model, ours)
            if len(ours) <= 4:
                exact = shortest_error(model, 4)
                assert _size(exact) == len(ours), trial
                _check(model, exact)
    assert found_some > 500


def _stim_search(stim, dem):
    circuit_like = dem
    return circuit_like.search_for_undetectable_logical_errors() if hasattr(
        circuit_like, "search_for_undetectable_logical_errors") else _via_circuit(stim, dem)


def _via_circuit(stim, dem):
    """Stim searches circuits, so the model is written as one: each error flips its own records."""
    qubits = dem.num_detectors + dem.num_observables
    circuit = stim.Circuit()
    circuit.append("R", range(qubits))
    for line in dem.flattened():
        if line.type != "error":
            continue
        targets = [t.val if t.is_relative_detector_id() else dem.num_detectors + t.val for t in line.targets_copy()]
        product_targets = []
        for t in targets:
            product_targets += [stim.target_x(t)]
        circuit.append("CORRELATED_ERROR", product_targets, line.args_copy()[0])
    circuit.append("M", range(qubits))
    for t in range(dem.num_detectors):
        circuit.append("DETECTOR", [stim.target_rec(t - qubits)])
    for k in range(dem.num_observables):
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(dem.num_detectors + k - qubits)], k)
    return circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=64, dont_explore_edges_with_degree_above=64,
        dont_explore_edges_increasing_symptom_degree=False)


def _random_circuits(stim, rng):
    """A random Clifford circuit, noise, its inverse, and measurements, for sdim and for Stim."""
    n = int(rng.integers(2, 6))
    ours, theirs = Circuit(n, 2), stim.Circuit()
    theirs.append("R", range(n))
    gates = []
    for _ in range(int(rng.integers(3, 25))):
        kind = rng.integers(4)
        a, b = rng.choice(n, 2, replace=False).tolist()
        gates.append([("H", [a]), ("P", [a]), ("CNOT", [a, b]), ("CZ", [a, b])][kind])
    inverse = {"H": "H", "P": "P_INV", "CNOT": "CNOT", "CZ": "CZ"}
    names = {"H": "H", "P": "S", "P_INV": "S_DAG", "CNOT": "CX", "CZ": "CZ"}

    def noise():
        a = int(rng.integers(n))
        if rng.random() < 0.5:
            ours.add_gate("N1", a, prob=0.01, noise_channel="d")
            theirs.append("DEPOLARIZE1", [a], 0.01)
        else:
            ours.add_gate("N1", a, prob=0.01, noise_channel="f")
            theirs.append("X_ERROR", [a], 0.01)

    for name, qubits in gates + [(inverse[g], q) for g, q in gates[::-1]]:
        ours.add_gate(name, *qubits)
        theirs.append(names[name], qubits)
        if rng.random() < 0.5:
            noise()
    ours.add_gate("M", list(range(n)))
    theirs.append("M", range(n))
    detectors = [t for t in range(n) if rng.random() < 0.7] or [0]
    observable = rng.choice(n, int(rng.integers(1, n + 1)), replace=False).tolist()
    for t in detectors:
        ours.add_gate("DETECTOR", expr=f"rec[{t - n}]")
        theirs.append("DETECTOR", [stim.target_rec(t - n)])
    ours.add_gate("LOGICAL_OBSERVABLE", expr=" + ".join(f"rec[{t - n}]" for t in observable))
    theirs.append("OBSERVABLE_INCLUDE", [stim.target_rec(t - n) for t in observable], 0)
    return ours, theirs


def test_equals_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(3)
    for trial in range(1000):
        ours, theirs = _random_circuits(stim, rng)
        graphlike = _stim_size(lambda: theirs.shortest_graphlike_error(ignore_ungraphlike_errors=True))
        assert _size(shortest_graphlike_error(ours)) == graphlike, trial
        general = _stim_size(lambda: theirs.search_for_undetectable_logical_errors(
            dont_explore_detection_event_sets_with_size_above=64, dont_explore_edges_with_degree_above=64,
            dont_explore_edges_increasing_symptom_degree=False))
        assert _size(shortest_error(ours, 20, max_detectors=EVERY)) == general, trial


@pytest.mark.parametrize("task", ["repetition_code:memory", "surface_code:rotated_memory_x",
                                  "surface_code:rotated_memory_z", "surface_code:unrotated_memory_z"])
@pytest.mark.parametrize("distance", [3, 5])
def test_equals_stim_on_codes(task, distance):
    stim = pytest.importorskip("stim")
    from sdim.circuit_io import read_circuit  # noqa: F401  (the import path of the reader below)
    from sdim.stim_io import from_stim

    theirs = stim.Circuit.generated(task, distance=distance, rounds=distance, after_clifford_depolarization=0.001,
                                    before_measure_flip_probability=0.001)
    ours = from_stim(str(theirs))
    found = shortest_graphlike_error(ours)
    assert len(found) == len(theirs.shortest_graphlike_error())
    _check(DetectorErrorModel.from_circuit(ours), found)


# --------------------------------------------------------------------- q > 2, against brute force


@pytest.mark.parametrize("q", [3, 5])
def test_graphlike_equals_brute_force(q):
    rng = np.random.default_rng(q)
    sizes = []
    for trial in range(200 if q == 3 else 60):
        nd = int(rng.integers(2, 5))
        model = _model(q, nd, 1, _random_generators(rng, q, nd, 1, int(rng.integers(2, 7)), 3, max_rank=2))
        found = shortest_graphlike_error(model)
        expected = _brute_parts(model)
        if expected is None or expected > 4:
            assert found is None or len(found) > 4, trial
        else:
            assert _size(found) == expected, trial
            _check(model, found, 2, parts=True)
            sizes.append(expected)
    assert len(sizes) > 20 and max(sizes) >= 3


def test_general_equals_brute_force_q3():
    rng = np.random.default_rng(33)
    sizes = []
    for trial in range(200):
        nd = int(rng.integers(2, 5))
        model = _model(3, nd, 1, _random_generators(rng, 3, nd, 1, int(rng.integers(2, 7)), 4, max_rank=2))
        found = shortest_error(model, 4)
        expected = _brute(model, None, 4)
        assert _size(found) == expected, trial
        if found:
            _check(model, found)
            sizes.append(len(found))
            truncated = shortest_error(model, 8, max_detectors=8)
            if truncated:
                assert len(truncated) >= len(found)
                _check(model, truncated)
    assert len(sizes) > 50 and max(sizes) >= 3


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_a_chain_at_every_q(q):
    """A repetition code of length 5 with gains: the answer is the five errors of the chain."""
    rng = np.random.default_rng(7)
    n = 5
    gens = []
    for i in range(n):
        gen = {t: int(rng.integers(1, q)) for t in (i - 1, i) if 0 <= t < n - 1}
        if i == 0:
            gen[n - 1] = 1
        gens.append([gen])
    model = _model(q, n - 1, 1, gens)
    for found in (shortest_graphlike_error(model), shortest_error(model, n),
                  shortest_error(model, n, max_detectors=4)):
        assert len(found) == n
        _check(model, found)
    assert shortest_graphlike_error(model, n - 1) is None
    assert shortest_error(model, n - 1) is None
    assert "D0" in str(shortest_graphlike_error(model))


def test_a_gain_loop_ends_a_chain():
    """At q = 3 a loop with a gain other than 1 can absorb a chain, which no plain cycle does."""
    # D0 - D1 twice with different ratios, and a tail D0 - D2 - D3 that ends in the boundary.
    gens = [[{0: 1, 1: 1}], [{0: 1, 1: 2}], [{0: 1, 2: 1}], [{2: 1, 3: 1}], [{3: 1, 4: 1}]]
    model = _model(3, 4, 1, gens)
    found = shortest_graphlike_error(model)
    assert len(found) == 5
    _check(model, found)


def _random_model(rng, q):
    """Small models with mechanisms of rank 1 to 3, with and without tables, some listing part of a line."""
    nd = int(rng.integers(2, 5))
    mechanisms = []
    for _ in range(int(rng.integers(2, 6))):
        tabled = rng.random() < 0.4
        rank = (4 if q < 5 and rng.random() < 0.2 else 2) if tabled else int(rng.choice([1, 1, 2, 3 if q < 5 else 2]))
        generators = []
        for _ in range(rank):
            generators += _random_generators(rng, q, nd, 1, 1, 3, max_rank=1)[0]
        if tabled:
            rows = [c for c in product(range(q), repeat=rank) if any(c)]
            picks = rng.choice(len(rows), int(rng.integers(1, min(len(rows), 2 * q) + 1)), replace=False)
            chosen = {rows[i] for i in picks.tolist()}
            if rng.random() < 0.4:      # the whole line of one row
                base = rows[int(picks[0])]
                chosen |= {tuple(a * x % q for x in base) for a in range(1, q)}
            chosen = sorted(chosen)
            table = PauliTable(rank, np.array(chosen), np.full(len(chosen), 0.01 / len(chosen)))
            mechanisms.append(ErrorMechanism(table.probability, generators, table=table))
        else:
            mechanisms.append(ErrorMechanism(0.01, generators))
    return DetectorErrorModel(q, nd, 1, mechanisms)


@pytest.mark.parametrize("q", [2, 3, 5])
def test_all_searches_against_brute_force_with_tables_and_limits(q):
    rng = np.random.default_rng(100 + q)
    found_some = graphlike_found = 0
    for trial in range(1500 if q < 5 else 400):
        model = _random_model(rng, q)
        limit = [None, 1, 2, 3][int(rng.integers(4))]
        expected = _brute(model, limit, 4)
        found = shortest_error(model, 4, max_degree=limit)
        assert _size(found) == expected, (trial, limit, model)
        if found:
            found_some += 1
            _check(model, found, limit)
        truncated = shortest_error(model, 6, max_degree=limit, max_detectors=50)
        if truncated:
            _check(model, truncated, limit)
            assert expected is None or len(truncated) >= expected, (trial, limit, model)
            if q == 2 and limit is None and all(m.table is None and len(m.generators) == 1 for m in model.mechanisms):
                assert len(truncated) == expected
        two = _brute_parts(model)
        graphlike = shortest_graphlike_error(model)
        assert _size(graphlike) == two, (trial, model)
        if graphlike:
            graphlike_found += 1
            _check(model, graphlike, 2, parts=True)
            assert shortest_graphlike_error(model, two - 1) is None
    assert found_some > 80 and graphlike_found > 80


def test_a_channel_that_lists_only_x_never_applies_x_squared():
    """Two X channels on a detector and a logical: at q = 3 no listed effects cancel the detector."""
    only_x = PauliTable(2, np.array([[1, 0]]), np.array([0.01]))
    mechanisms = [ErrorMechanism(0.01, [{0: 1, 1: 1}, {}], table=only_x),
                  ErrorMechanism(0.01, [{0: 1}, {}], table=only_x)]
    model = DetectorErrorModel(3, 1, 1, mechanisms)
    assert shortest_error(model, 4) is None and shortest_graphlike_error(model) is None
    assert shortest_error(model, 4, max_detectors=4) is None
    # A third one lets the three add up: 1 + 1 + 1 = 0.
    model.mechanisms.append(ErrorMechanism(0.01, [{0: 1}, {}], table=only_x))
    for found in (shortest_error(model, 4), shortest_graphlike_error(model)):
        assert len(found) == 3
        _check(model, found)


@pytest.mark.parametrize("q", [4, 6, 9])
def test_composite_dimensions_are_refused_by_name(q):
    model = _model(q, 1, 1, [[{0: 1, 1: 1}], [{0: 1}]])
    for search in (shortest_graphlike_error, lambda m: shortest_error(m, 3),
                   lambda m: shortest_error(m, 3, max_detectors=3)):
        with pytest.raises(ValueError, match=f"prime dimension, not {q}"):
            search(model)


# (q, detectors, generators, right size) of models that a review found answered wrongly
MAX_DEGREE_2 = [
    (3, 3, [[{2: 1, 3: 1}, {0: 2, 1: 1, 2: 1}], [{1: 2}, {0: 2, 2: 2}]], None),
    (3, 3, [[{0: 1, 1: 1}, {2: 1}], [{0: 1, 1: 2}, {1: 2, 2: 2, 3: 2}]], None),
    (5, 3, [[{1: 2}], [{0: 1, 2: 2}, {0: 2, 1: 1, 3: 3}], [{0: 2, 2: 2}]], None),
    (5, 3, [[{2: 1, 3: 2}, {0: 4, 1: 1, 2: 1}], [{1: 3}, {0: 3, 2: 4}]], None),
    (5, 3, [[{0: 3}, {0: 3, 1: 2, 2: 4}], [{2: 4}], [{2: 4, 3: 3}, {0: 1, 1: 2}]], 2),
]
# (q, detectors, generators, size of the truncated search, smallest size)
TRUNCATED = [
    (3, 2, [[{1: 2}, {0: 1}], [{0: 1, 1: 2, 2: 2}]], 2),
    (5, 2, [[{1: 3}, {0: 2}], [{0: 1, 1: 3, 2: 3}]], 2),
    (5, 2, [[{0: 3, 1: 1}], [{0: 4, 1: 4}], [{0: 1, 1: 4, 2: 2}]], 3),
    (3, 3, [[{1: 1, 2: 2}], [{1: 1, 3: 2}, {2: 2}]], 2),
    (3, 3, [[{1: 1, 2: 1}], [{1: 1, 2: 2}, {1: 2, 2: 1}], [{0: 2, 2: 2, 3: 1}], [{0: 2, 2: 1, 3: 2}]], 4),
]


@pytest.mark.parametrize("q, detectors, generators, right", MAX_DEGREE_2)
def test_the_degree_limit_holds_for_a_whole_mechanism(q, detectors, generators, right):
    model = _model(q, detectors, 1, generators)
    assert _brute(model, 2, 6) == right
    found = shortest_error(model, 6, max_degree=2)
    assert _size(found) == right
    if found:
        _check(model, found, 2)


@pytest.mark.parametrize("q, detectors, generators, smallest", TRUNCATED)
def test_the_truncated_search_holds_each_mechanism_once(q, detectors, generators, smallest):
    model = _model(q, detectors, 1, generators)
    assert _size(shortest_error(model, 30)) == smallest
    found = shortest_error(model, 30, max_detectors=99)
    if found:
        assert len(found) >= smallest
        _check(model, found)


def test_the_reviewed_table_models_have_no_logical_error():
    only_x = PauliTable(2, [(1, 0)], [0.01])
    x_or_z = PauliTable(2, [(1, 0), (0, 1)], [0.01, 0.01])
    for model in (
            DetectorErrorModel(3, 1, 1, [ErrorMechanism(0.01, [{0: 1}, {}], table=only_x),
                                         ErrorMechanism(0.01, [{0: 1, 1: 1}, {}], table=only_x)]),
            DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.02, [{0: 1}, {1: 1}], table=x_or_z),
                                         ErrorMechanism(0.01, [{0: 1, 1: 1, 2: 1}])])):
        assert shortest_error(model, 6) is None
        assert shortest_error(model, 6, max_detectors=9) is None


def test_a_loop_of_gains_without_a_logical_set_returns_at_once():
    side = 4
    n = side * side
    gens = [{i * side + j: 1, (i + a) * side + j + b: 2} for i in range(side) for j in range(side)
            for a, b in ((0, 1), (1, 0)) if i + a < side and j + b < side]
    gens += [{n - 1: 1, n: 1, n + 3: 1}, {n: 1, n + 1: 1}, {n + 1: 1, n + 2: 1}, {n: 1, n + 2: 1}]
    assert shortest_graphlike_error(_model(3, n + 3, 1, [[g] for g in gens])) is None


def test_graphlike_counts_two_parts_of_a_channel_as_stim_does():
    """A circuit where Stim's set of 4 uses two parts of one two-qubit depolarizing channel."""
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    theirs = stim.Circuit('''
        R 0 1 2 3
        DEPOLARIZE2(0.01) 0 1
        CX 1 3
        DEPOLARIZE2(0.01) 1 2
        CX 1 0
        Y_ERROR(0.01) 0
        M 0 1 2 3
        DETECTOR rec[-4]
        DETECTOR rec[-3]
        DETECTOR rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ''')
    model = DetectorErrorModel.from_circuit(from_stim(str(theirs)))
    assert len(theirs.shortest_graphlike_error(canonicalize_circuit_errors=True)) == 4
    found = shortest_graphlike_error(model)
    assert len(found) == 4 == _brute_parts(model)
    _check(model, found, 2, parts=True)


@pytest.mark.parametrize("q, detectors, generators", [
    (3, 3, [[{0: 1, 1: 1, 2: 1, 3: 1}, {1: 2, 2: 2}], [{1: 1}, {1: 1, 0: 1, 2: 1}]]),
    (5, 3, [[{2: 1, 3: 3}], [{0: 2, 1: 3}, {1: 1, 2: 3, 0: 1}], [{0: 4, 1: 4}]]),
])
def test_graphlike_counts_parts_at_odd_q(q, detectors, generators):
    model = _model(q, detectors, 1, generators)
    expected = _brute_parts(model)
    assert expected is not None
    found = shortest_graphlike_error(model)
    assert len(found) == expected
    _check(model, found, 2, parts=True)


@pytest.mark.parametrize("q", [2, 3, 5])
def test_truncated_search_of_degree_two_is_exact_and_no_larger_than_the_state_search(q):
    rng = np.random.default_rng(q)
    settled_sets = 0
    for _ in range(150):
        num_detectors = int(rng.integers(2, 7))
        mechanisms = []
        for _ in range(int(rng.integers(3, 12))):
            generators = []
            for _ in range(int(rng.integers(1, 3))):
                flips = rng.choice(num_detectors, int(rng.integers(0, 3)), replace=False)
                generator = {int(d): int(rng.integers(1, q)) for d in flips}
                if rng.random() < 0.3:
                    generator[num_detectors] = int(rng.integers(1, q))
                if generator:
                    generators.append(generator)
            if generators:
                mechanisms.append(ErrorMechanism(0.01, generators, "f"))
        model = DetectorErrorModel(q, num_detectors, 1, mechanisms)
        for limit in (1, 3, 20):
            found = shortest_error(model, limit, max_detectors=2, max_degree=2)
            errors = _Errors(model, 2)
            if errors.pure is not None:
                continue
            exact = shortest_error(model, limit, max_degree=2)
            states = _truncated_search(errors, limit, 2, False)
            size = 99 if found is None else len(found)
            assert size <= (99 if states is None else len(states)), model
            if found is not None:
                assert exact is not None and len(exact) <= size, model
                settled_sets += 1
    assert settled_sets > 50


@pytest.mark.parametrize("q", [3, 5])
def test_truncated_search_of_degree_two_counts_one_outcome_of_each_mechanism(q):
    # One shot of the first mechanism can flip D0 and D1 together, the sum of its two generators.
    model = DetectorErrorModel(q, 2, 1, [ErrorMechanism(0.01, [{0: 1, 2: 1}, {1: 1, 2: q - 1}], "f"),
                                         ErrorMechanism(0.01, [{0: q - 1, 1: q - 1, 2: 1}], "f")])
    found = shortest_error(model, 5, max_detectors=2, max_degree=2)
    _check(model, found, max_degree=2)
    assert len(found) == _brute(model, 2, 3) == 2
    # The states alone list only the effects of smallest support, and miss that sum.
    assert _truncated_search(_Errors(model, 2), 5, 2, False) is None

    rng = np.random.default_rng(10 + q)
    equal = larger = 0
    for _ in range(120):
        generators = _random_generators(rng, q, 3, 1, int(rng.integers(2, 6)), 2, max_rank=2)
        model = DetectorErrorModel(q, 3, 1, [ErrorMechanism(0.01, g, "f") for g in generators])
        smallest = _brute(model, 2, 4)
        states = _truncated_search(_Errors(model, 2), 4, 2, False)
        found = shortest_error(model, 4, max_detectors=2, max_degree=2)
        if states is not None:
            assert found is not None and len(found) <= len(states), model
        if found is None:
            larger += smallest is not None
            continue
        _check(model, found, max_degree=2)
        assert smallest is not None and len(found) >= smallest, model
        equal += len(found) == smallest
        larger += len(found) > smallest
    # Never a set that cannot happen.  The size stays an upper bound at odd q: where the graph's set
    # takes a mechanism twice, the states cannot form its sums.
    assert equal > 30 and larger < equal / 5, (equal, larger)


def test_truncated_search_of_degree_two_refuses_a_composite_dimension():
    model = DetectorErrorModel(4, 1, 1, [ErrorMechanism(0.01, [{0: 1, 1: 1}], "f")])
    with pytest.raises(ValueError, match="prime"):
        shortest_error(model, 3, max_detectors=2, max_degree=2)


def test_a_truncated_result_says_that_it_is_an_upper_bound():
    model = DetectorErrorModel(3, 1, 1, [ErrorMechanism(0.01, [{0: 1, 1: 1}], "f"),
                                         ErrorMechanism(0.01, [{0: 1}], "f")])
    found = shortest_error(model, 3, max_detectors=3)
    assert found.upper_bound and str(found).splitlines()[-1].startswith("an upper bound")
    exact = shortest_error(model, 3)
    assert not exact.upper_bound and len(str(exact).splitlines()) == len(exact) == 2


@pytest.mark.parametrize("q", [2, 3, 5])
def test_truncated_search_with_higher_limits_against_every_set(q):
    rng = np.random.default_rng(20 + q)
    equal = larger = 0
    for _ in range(120):
        generators = _random_generators(rng, q, 4, 1, int(rng.integers(2, 6)), 3, max_rank=2)
        model = DetectorErrorModel(q, 4, 1, [ErrorMechanism(0.01, g, "f") for g in generators])
        smallest = _brute(model, 4, 4)
        found = shortest_error(model, 4, max_detectors=4, max_degree=4)
        if found is None:
            larger += smallest is not None
            continue
        _check(model, found, max_degree=4)
        assert smallest is not None and len(found) >= smallest, model
        equal += len(found) == smallest
        larger += len(found) > smallest
    # At odd q each step cancels a detector with one multiple, which a smallest set need not allow.
    assert equal > 30 and larger <= (0 if q == 2 else equal / 6), (equal, larger)


def test_truncated_search_ends_at_its_state_limit():
    model = DetectorErrorModel(2, 6, 1, [ErrorMechanism(0.01, [{a: 1, b: 1, 6: 1}], "f")
                                         for a in range(6) for b in range(a)])
    with pytest.raises(ValueError, match="partial sets"):
        shortest_error(model, 6, max_detectors=4, max_states=3)
