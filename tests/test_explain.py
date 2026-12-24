"""Explaining errors, against Stim at q = 2 and by inserting the faults at q > 2."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim._error_search import shortest_graphlike_error
from sdim._explain import explain_errors
from sdim._pauli import Pauli
from sdim.dem import DetectorErrorModel

from ._clifford_circuits import GATES, random_gates


def _symptom(explained):
    return (frozenset(f"D{d}" for d in explained.detectors), frozenset(f"L{k}" for k in explained.observables))


def _letters(location, invisible=True):
    """Every (tick, {(qubit, letter)}) of a location at q = 2."""
    out = set()
    powers = product((0, 1), repeat=len(location.invisible)) if invisible else [()]
    for chosen in powers:
        factors = dict(location.pauli.factors)
        for use, extra in zip(chosen, location.invisible):
            for qudit, (x, z) in extra.factors.items():
                a, b = factors.get(qudit, (0, 0))
                factors[qudit] = ((a + use * x) % 2, (b + use * z) % 2)
        out.add((location.tick, frozenset((k, {(1, 0): "X", (1, 1): "Y", (0, 1): "Z"}[v])
                                          for k, v in factors.items() if v != (0, 0))))
    return out


def test_equals_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    rng = np.random.default_rng(1)
    compared = 0
    for trial in range(1000):
        n = int(rng.integers(2, 5))
        block = random_gates(rng, n, int(rng.integers(1, 8)))
        theirs = stim.Circuit()
        theirs.append("R", range(n))
        inverse = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X",
                   "Z": "Z_INV", "Z_INV": "Z", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV",
                   "CZ_INV": "CZ", "SWAP": "SWAP"}
        for name, qudits in block + [(inverse[name], qudits) for name, qudits in block[::-1]]:
            theirs.append(GATES[name][0], qudits)
            if rng.random() < 0.4:
                kind = str(rng.choice(["X_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"]))
                theirs.append(kind, rng.choice(n, 2 if kind == "DEPOLARIZE2" else 1, replace=False).tolist(), 0.01)
            if rng.random() < 0.3:
                theirs.append("TICK")
        theirs.append("M", range(n))
        for a in range(n):
            theirs.append("DETECTOR", [stim.target_rec(a - n)])
        theirs.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
        ours = from_stim(str(theirs))
        expected = {}
        for error in theirs.explain_detector_error_model_errors():
            terms = [t.dem_target for t in error.dem_error_terms]
            key = (frozenset(f"D{t.val}" for t in terms if t.is_relative_detector_id()),
                   frozenset(f"L{t.val}" for t in terms if t.is_logical_observable_id()))
            expected[key] = {(location.tick_offset,
                              frozenset((t.gate_target.value, t.gate_target.pauli_type)
                                        for t in location.flipped_pauli_product))
                             for location in error.circuit_error_locations}
        if not expected:
            continue
        symptoms = [_Symptom({int(d[1:]): 1 for d in ds}, {int(o[1:]): 1 for o in os}) for ds, os in expected]
        for explained in explain_errors(ours, symptoms):
            found = set().union(*(_letters(location) for location in explained.locations))
            assert found == expected[_symptom(explained)], (trial, str(explained))
            compared += 1
    assert compared > 1500


class _Symptom:
    def __init__(self, detectors, observables):
        self.detectors, self.observables = detectors, observables


def _noisy_circuit(q, rng):
    n = int(rng.integers(2, 4))
    block = random_gates(rng, n, int(rng.integers(1, 8)))
    inverse = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X",
               "Z": "Z_INV", "Z_INV": "Z", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV",
               "CZ_INV": "CZ", "SWAP": "SWAP"}
    circuit = Circuit(n, q)
    for name, qudits in block + [(inverse[name], qudits) for name, qudits in block[::-1]]:
        circuit.add_gate(name, *qudits)
        if rng.random() < 0.4:
            kind = str(rng.choice(["f", "p", "d", "d2", "class", "table"]))
            if kind == "d2":
                circuit.add_gate("N2", *rng.choice(n, 2, replace=False).tolist(), prob=0.01)
            elif kind == "class":
                circuit.add_gate("N1", int(rng.integers(n)), pauli_probs={"X*": 0.01, "Z*": 0.02, "X*Z*": 0.005})
            elif kind == "table":
                circuit.add_gate("N1", int(rng.integers(n)), pauli_probs={(1, 1): 0.01, (2 % q, 0): 0.02})
            else:
                circuit.add_gate("N1", int(rng.integers(n)), prob=0.01, noise_channel=kind)
        if rng.random() < 0.3:
            circuit.add_gate("TICK")
    circuit.add_gate("M", list(range(n)))
    for a in range(n):
        circuit.add_gate("DETECTOR", expr=f"rec[{a - n}]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + rec[-2]")
    return circuit


def _records(circuit, position, pauli):
    """The records of a run with the noise gates removed and `pauli` inserted at `position`."""
    n, q = circuit.num_qudits, circuit.dimension
    out = Circuit(n, q)
    for i, op in enumerate(circuit.operations):
        if i == position:
            for qudit, (x, z) in pauli.factors.items():
                for _ in range(x):
                    out.add_gate("X", qudit)
                for _ in range(z):
                    out.add_gate("Z", qudit)
        if op.name not in ("N1", "N2"):
            out.operations.append(op)
    results = Program(out).simulate()
    return [results[a].measurement_value for a in range(n)]


@pytest.mark.parametrize("q", [3, 5])
def test_each_fault_causes_its_error(q):
    rng = np.random.default_rng(q)
    checked = 0
    for _ in range(150):
        circuit = _noisy_circuit(q, rng)
        n = circuit.num_qudits
        model = DetectorErrorModel.from_circuit(circuit)
        for explained in explain_errors(circuit, model):
            for location in explained.locations[:3]:
                faults = [location.pauli]
                if location.invisible:
                    factors = dict(location.pauli.factors)
                    for qudit, (x, z) in location.invisible[0].factors.items():
                        a, b = factors.get(qudit, (0, 0))
                        factors[qudit] = (a + x, b + z)
                    faults.append(Pauli(factors, q))
                for fault in faults:
                    records = _records(circuit, location.instruction, fault)
                    detectors = {a: v for a, v in enumerate(records) if v}
                    observable = (records[n - 1] + records[n - 2]) % q
                    if circuit.operations[location.instruction].params.get("pauli_probs", {}).get((1, 1)):
                        # A table counts a nonzero multiple.
                        scales = range(1, q)
                    else:
                        scales = [1]
                    assert any(detectors == {d: k * v % q for d, v in explained.detectors.items()}
                               and observable == k * explained.observables.get(0, 0) % q for k in scales)
                    checked += 1
    assert checked > 300


def test_flipped_records_shortest_errors_and_text():
    circuit = Circuit(2, 3)
    circuit.add_gate("N1", [0, 1], prob=0.01, noise_channel="f")
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-2] - rec[-1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    found = explain_errors(circuit, shortest_graphlike_error(circuit))
    assert len(found) == 2
    for explained in found:
        (location,) = explained.locations
        assert location.record in (0, 1) and location.tick == 0
        assert f"flipping rec[{location.record}]" in str(explained)
    model = DetectorErrorModel.from_circuit(circuit)
    assert {e.locations[0].source for e in explain_errors(circuit)} == {m.source for m in model.mechanisms}
    assert len(explain_errors(circuit)) == 2
    with pytest.raises(ValueError, match="prime dimension"):
        explain_errors(Circuit(1, 4))


def test_coordinates_as_stim_explains_them():
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    theirs = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                    after_clifford_depolarization=0.001)
    ours, info = from_stim(str(theirs), return_info=True)
    expected = {}
    for error in theirs.explain_detector_error_model_errors():
        dets = tuple(sorted(t.dem_target.val for t in error.dem_error_terms if t.dem_target.is_relative_detector_id()))
        if any(t.dem_target.is_logical_observable_id() for t in error.dem_error_terms):
            continue
        coords = {t.dem_target.val: tuple(t.coords) for t in error.dem_error_terms}
        qubits = {tuple(q.coords) for place in error.circuit_error_locations
                  for q in place.flipped_pauli_product}
        expected[dets] = (coords, qubits)
    compared = 0
    for error in explain_errors(ours, info=info):
        dets = tuple(sorted(error.detectors))
        if error.observables or dets not in expected:
            continue
        coords, qubits = expected[dets]
        assert error.detector_coordinates == coords
        seen = {location.qudit_coordinates[a] for location in error.locations
                for a in range(len(location.qudits)) if location.pauli.factors.get(location.qudits[a])}
        assert seen & qubits, (dets, seen, qubits)
        compared += 1
    assert compared > 50


@pytest.mark.parametrize("q", [3, 5])
def test_the_value_added_to_a_record(q):
    circuit = Circuit(1, q)
    circuit.add_gate("N1", 0, pauli_probs={(2, 0): 0.01})
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="2*rec[-1]")
    (error,) = explain_errors(circuit, [SimpleNamespace(detectors={0: 4 % q}, observables={})])
    assert (error.locations[0].record, error.locations[0].record_value) == (0, 2)
    assert "flipping rec[0] by 2" in str(error)


def test_every_location_as_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    letter = {(1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
    rng = np.random.default_rng(7)
    compared = 0
    for trial in range(60):
        n = int(rng.integers(2, 5))
        theirs = stim.Circuit()
        theirs.append("R", range(n))
        for _ in range(int(rng.integers(3, 20))):
            a, b = (int(v) for v in rng.choice(n, 2, replace=False))
            r = rng.random()
            if r < 0.3:
                theirs.append(str(rng.choice(["H", "S", "S_DAG"])), [a])
            elif r < 0.55:
                theirs.append(str(rng.choice(["CX", "CZ", "SWAP"])), [a, b])
            elif r < 0.75:
                theirs.append(str(rng.choice(["X_ERROR", "Z_ERROR", "DEPOLARIZE1"])), [a], 0.01)
            elif r < 0.8:
                theirs.append("DEPOLARIZE2", [a, b], 0.01)
            elif r < 0.9:
                theirs.append("TICK")
            else:
                theirs.append(str(rng.choice(["M", "MX", "R"])), [a])
        theirs.append("M", range(n))
        total = theirs.num_measurements
        for flow in theirs.without_noise().flow_generators():
            records = flow.measurements_copy()
            if records and not flow.input_copy().weight and not flow.output_copy().weight:
                theirs.append("DETECTOR", [stim.target_rec((m % total) - total) for m in records])
        expected = {}
        for error in theirs.explain_detector_error_model_errors():
            key = tuple(sorted(t.dem_target.val for t in error.dem_error_terms))
            expected[key] = {(place.tick_offset, tuple(sorted((t.gate_target.value, t.gate_target.pauli_type)
                                                              for t in place.flipped_pauli_product)))
                             for place in error.circuit_error_locations}
        ours = from_stim(str(theirs))
        asked = [SimpleNamespace(detectors={d: 1 for d in key}, observables={}) for key in expected]
        for key, error in zip(expected, explain_errors(ours, asked)):
            seen = set()
            for location in error.locations:
                for powers in product(range(2), repeat=len(location.invisible)):
                    factors = {a: list(v) for a, v in location.pauli.factors.items()}
                    for used, pauli in zip(powers, location.invisible):
                        for a, (x, z) in pauli.factors.items() if used else ():
                            old = factors.setdefault(a, [0, 0])
                            factors[a] = [old[0] ^ x, old[1] ^ z]
                    if product_of := tuple(sorted((a, letter[tuple(v)]) for a, v in factors.items() if any(v))):
                        seen.add((location.tick, product_of))
            assert seen == expected[key], (trial, key, str(theirs))
            compared += 1
    assert compared > 60
