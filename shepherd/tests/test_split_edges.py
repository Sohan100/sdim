"""The "split" edge set of "pymatching" (decoders/_split_edges.py)."""
from __future__ import annotations

import math
from itertools import product

import numpy as np
import pytest

from sdim import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism

import shepherd.decoders.pymatching_binarized_qudit_syndromes as matching
from shepherd.benchmarking.ler import z_memory_circuit
from shepherd.codes.css import repetition_code, surface_code
from shepherd.decoder import Decoder
from shepherd.decoders._split_edges import split_model

ARRAYS = ("edge_u", "edge_cu", "edge_v", "edge_cv", "edge_obs", "edge_weight")


def _compile(dem, edges="split", **settings):
    return Decoder.create("pymatching", edges=edges, **settings).compile_decoder_for_dem(dem)


def _weights(compiled):
    return {(int(u), int(v)): float(w) for u, v, w in zip(compiled.edge_u, compiled.edge_v, compiled.edge_weight)}


def _random_model(seed, detectors=9, observables=2, mechanisms=30):
    rng = np.random.default_rng(seed)
    found = []
    for _ in range(mechanisms):
        generators = []
        for _ in range(int(rng.integers(1, 5))):
            support = rng.choice(detectors, int(rng.choice([0, 1, 1, 1, 2, 2, 3])), replace=False)
            generator = {int(t): 1 for t in support}
            generator.update({detectors + o: 1 for o in range(observables) if rng.random() < 0.25})
            generators.append(generator or {int(rng.integers(detectors)): 1})
        found.append(ErrorMechanism(float(rng.uniform(1e-4, 0.3)), generators))
    return DetectorErrorModel(2, detectors, observables, found)


def _split_by_hand(dem):
    """
    From the definition: the detector pairs that "lines" has and "split" leaves out, and the
    pairs that keep their edge but lose a line with other observables.
    """
    nd = dem.num_detectors
    pairs, kept = set(), set()
    for mech in dem.mechanisms:
        outcomes = set()
        for a in product((0, 1), repeat=len(mech.generators)):
            total = set()
            for on, generator in zip(a, mech.generators):
                if on:
                    total ^= {t for t, v in generator.items() if v % 2}
            outcomes.add(frozenset(total))
        for line in outcomes:
            detectors = sorted(t for t in line if t < nd)
            if len(detectors) != 2:
                continue
            key = (tuple(detectors), frozenset(t for t in line if t >= nd))
            pairs.add(key)
            singles = [[s - {d} for s in outcomes if d in s and sum(t < nd for t in s) == 1] for d in detectors]
            if not any(x ^ y == key[1] for x in singles[0] for y in singles[1]):
                kept.add(key)
    gone = {pair for pair, _ in pairs} - {pair for pair, _ in kept}
    return gone, {pair for pair, _ in pairs - kept} - gone


def test_a_line_that_its_mechanism_splits_makes_no_edge():
    mechanism = ErrorMechanism(0.1, [{0: 1}, {1: 1, 2: 1}])
    dem = DetectorErrorModel(2, 2, 1, [mechanism])
    assert set(_weights(_compile(dem, "lines"))) == {(0, -1), (0, 1), (1, -1)}
    split = _weights(_compile(dem))
    assert split == {key: w for key, w in _weights(_compile(dem, "lines")).items() if key != (0, 1)}


def test_a_line_that_another_mechanism_holds_whole_keeps_its_weight():
    dem = DetectorErrorModel(2, 2, 1, [ErrorMechanism(0.1, [{0: 1}, {1: 1}]),
                                       ErrorMechanism(0.05, [{0: 1, 1: 1}])])
    assert _weights(_compile(dem)) == _weights(_compile(dem, "lines"))


def test_lines_of_different_mechanisms_split_nothing():
    dem = DetectorErrorModel(2, 2, 0, [ErrorMechanism(0.1, [{0: 1}]), ErrorMechanism(0.1, [{1: 1}]),
                                       ErrorMechanism(0.1, [{0: 1, 1: 1}])])
    assert _weights(_compile(dem)) == _weights(_compile(dem, "lines"))


@pytest.mark.parametrize("seed", range(40))
def test_the_edge_set_on_random_models(seed):
    dem = _random_model(seed)
    lines = _weights(_compile(dem, "lines", hyperedges="drop"))
    split = _weights(_compile(dem, hyperedges="drop"))
    gone, lighter = _split_by_hand(dem)
    assert set(lines) - set(split) == gone
    assert set(split) <= set(lines)
    assert all(math.isclose(split[key], lines[key], rel_tol=1e-12) for key in set(split) - lighter)


def _models():
    yield from (_random_model(seed) for seed in range(60))
    for build, distance in ((surface_code, 3), (surface_code, 5), (repetition_code, 5)):
        yield DetectorErrorModel.from_circuit(z_memory_circuit(build(distance, 2), p=0.01, rounds=3))


@pytest.mark.parametrize("hyperedges", ["decompose", "drop"])
def test_every_builder_gives_the_same_edges(monkeypatch, hyperedges):
    """The native builder where there is one, the numba arrays and the walk in Python."""
    for dem in _models():
        first = _compile(dem, hyperedges=hyperedges)
        with monkeypatch.context() as patch:
            patch.setattr(matching, "native_matching_edges", lambda *a: None)
            arrays = _compile(dem, hyperedges=hyperedges)
            patch.setattr(matching, "matching_edge_arrays", lambda *a: None)
            walked = _compile(dem, hyperedges=hyperedges)
        for other in (arrays, walked):
            assert other.num_dropped_hyperedges == first.num_dropped_hyperedges
            for name in ARRAYS:
                assert np.asarray(getattr(other, name)).tobytes() == np.asarray(getattr(first, name)).tobytes(), name


def test_table_mechanisms():
    """A general Pauli channel goes through the Python builder, as one mechanism."""
    c = Circuit(2, 2)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N1", 0, pauli_probs={"X": 0.2})
    c.add_gate("N2", 0, 1, prob=0.01)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    dem = DetectorErrorModel.from_circuit(c)
    assert any(m.table is not None for m in dem.mechanisms)
    split = _compile(dem)
    assert split.approximate_tables
    assert set(_weights(split)) <= set(_weights(_compile(dem, "lines")))


def test_predictions_and_the_recorded_setting():
    dem = DetectorErrorModel.from_circuit(z_memory_circuit(surface_code(3, 2), p=0.01, rounds=3))
    decoder = Decoder.create("pymatching", edges="split")
    assert decoder.resolved_params(dem)["edges"] == "split"
    assert decoder.fingerprint() != Decoder.create("pymatching").fingerprint()
    compiled = decoder.compile_decoder_for_dem(dem)
    assert compiled.edges == "split"
    detections = dem.compile_sampler(3).sample(2000)[0]
    predicted = compiled.decode_shots(detections)
    with_lines = compiled.decode_shots_with_lines(detections)[0]
    np.testing.assert_array_equal(predicted, with_lines)


@pytest.mark.parametrize("q", [3, 5])
def test_only_q_2(q):
    dem = DetectorErrorModel.from_circuit(z_memory_circuit(repetition_code(3, q), p=0.01, rounds=2))
    decoder = Decoder.create("pymatching", edges="split")
    with pytest.raises(ValueError, match="q = 2"):
        decoder.compile_decoder_for_dem(dem)
    with pytest.raises(ValueError, match="q = 2"):
        decoder.resolved_params(dem)


def test_union_find_refuses_it():
    with pytest.raises(ValueError):
        Decoder.create("union_find", edges="split")
