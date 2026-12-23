"""The shortest logical error search, against Stim at q = 2 and against brute force at q > 2."""

from itertools import combinations, product

import numpy as np
import pytest

from sdim import Circuit
from sdim._error_search import shortest_error, shortest_graphlike_error
from sdim.dem import DetectorErrorModel, ErrorMechanism

EVERY = 10 ** 9


def _model(q, num_detectors, num_observables, generators):
    return DetectorErrorModel(q, num_detectors, num_observables,
                              [ErrorMechanism(0.01, [dict(g) for g in gens]) for gens in generators])


def _check(model, found):
    """A returned set is detector-free and logical, and each entry is its mechanism's effect."""
    q = model.dimension
    detectors, observables = {}, {}
    for error in found:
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


def _brute(model, max_degree, max_size):
    """
    The smallest logical set, over every coefficient of every set of mechanisms.  With `max_degree`
    a mechanism may appear twice, as two errors of low degree.
    """
    q, nd = model.dimension, model.num_detectors
    effects = []  # per mechanism: the vectors it can apply
    for mech in model.mechanisms:
        vectors = set()
        for c in product(range(q), repeat=len(mech.generators)):
            v = [0] * (nd + model.num_observables)
            for a, gen in zip(c, mech.generators):
                for t, x in gen.items():
                    v[t] = (v[t] + a * x) % q
            if any(v) and (max_degree is None or sum(map(bool, v[:nd])) <= max_degree):
                vectors.add(tuple(v))
        effects.append(sorted(vectors))
    if max_degree is not None:
        effects += effects
    for size in range(1, max_size + 1):
        for chosen in combinations(range(len(effects)), size):
            for vectors in product(*(effects[i] for i in chosen)):
                total = [sum(x) % q for x in zip(*vectors)]
                if not any(total[:nd]) and any(total[nd:]):
                    return size
    return None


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
        expected = _brute(model, 2, 4)
        if expected is None:
            assert found is None or len(found) > 4, trial
        else:
            assert _size(found) == expected, trial
            _check(model, found)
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
