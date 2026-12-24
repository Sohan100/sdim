"""A PAULI_EXPECTATION does nothing to the qudits, so every pass over a circuit treats it like a DECISION at the same place."""
import dataclasses
import random

import numpy as np
import pytest

import sdim.gatedata as gatedata
from sdim import Circuit, Program, read_circuit, write_circuit
from sdim._circuit_utilities import depth, expand_to_generators, is_unitary, layers, ops_array, pauli_arrays
from sdim._clifford_tableau import CliffordTableau
from sdim._diagram_slices import timeslice_svg, without_noise
from sdim._diagram_stepper import stepper_html
from sdim._flip_simulator import FlipSimulator
from sdim._flows import flow_generators, has_flow
from sdim._inverse import inverse
from sdim._pauli_string import PauliString
from sdim._tags import TaggedModel
from sdim._time_reverse import time_reversed_for_flows
from sdim.dem import DetectorErrorModel

DECLARED = {"DECISION": {"index": 0, "rec": 0}, "PAULI_EXPECTATION": {"index": 0, "pauli": "X0*Z2"}}


def _pair(q, seed, unitary=False):
    """The same random circuit twice, once with a DECISION and once with a PAULI_EXPECTATION at each chosen place."""
    rng = random.Random(seed)
    calls = [("H", (0,), {})] if unitary else [("M", (1,), {}), ("H", (0,), {})]
    for _ in range(12):
        a, b = rng.sample(range(3), 2)
        names = ["H", "P", "X", "Z", "CNOT", "CZ", "TICK", "?"]
        name = rng.choice(names if unitary else names + ["M", "M_X", "RESET", "N1"])
        calls.append((name, (a, b) if name in ("CNOT", "CZ") else () if name in ("TICK", "?") else (a,),
                      {"prob": 0.1} if name == "N1" else {}))
    calls.append(("?", (), {}))
    if not unitary:
        calls += [("N1", (1,), {"prob": 0.1}), ("M", (1,), {}), ("M", (1,), {}), ("DETECTOR", (), {"expr": f"rec[-1] + {q - 1}*rec[-2]"})]
    made = []
    for declared, params in DECLARED.items():
        c = Circuit(3, q)
        for name, qudits, more in calls:
            c.add_gate(*((declared,) if name == "?" else (name, *qudits)), **(params if name == "?" else more))
        made.append(c)
    return made


def _plain(value):
    """A value as nested lists and text, without the name of the declaration and its parameters."""
    if isinstance(value, Circuit):
        return [_plain(op) for op in value.operations]
    if hasattr(value, "gate_id") and hasattr(value, "params"):
        return ["declared"] if value.name in DECLARED else [value.name, value.qudit_index, value.target_index, repr(value.params)]
    if isinstance(value, np.ndarray):
        return [35 if v == 40 else v for v in value.ravel().tolist()]
    if dataclasses.is_dataclass(value):
        return [_plain(getattr(value, f.name)) for f in dataclasses.fields(value) if f.name != "params"]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return str(value).replace("PAULI_EXPECTATION", "DECISION")


def _result(call, circuit):
    np.random.seed(5)
    random.seed(5)
    try:
        return _plain(call(circuit))
    except (ValueError, NotImplementedError) as error:
        return [type(error).__name__, _plain(str(error))]


def _images(circuit):
    tableau = CliffordTableau.from_circuit(circuit)
    return [str(tableau.xs), str(tableau.zs)]


def _flips(circuit):
    simulator = FlipSimulator(batch_size=20, num_qubits=3, dimension=circuit.dimension, seed=3)
    simulator.do(circuit)
    return simulator.get_measurement_flips()


PASSES = {
    "depth": depth, "noisy depth": lambda c: depth(c, noise=True), "layers": layers, "is_unitary": is_unitary,
    "expand": expand_to_generators, "ops_array": ops_array, "pauli_arrays": pauli_arrays, "slices": timeslice_svg,
    "stepper": stepper_html, "inverse": inverse, "without_noise": without_noise, "reverse": time_reversed_for_flows,
    "tagged model": TaggedModel.from_circuit, "model": DetectorErrorModel.from_circuit,
    "shots": lambda c: Program(c).sample_detectors(50), "records": lambda c: Program(c).sample_measurements(3),
    "repeated": lambda c: Program(c * 3).sample_measurements(3), "joined": lambda c: c + c,
    "flows": flow_generators, "has_flow": lambda c: has_flow(c, "Z1 -> Z1", unsigned=True), "tableau": _images,
    "pauli": lambda c: PauliString([1, 0, 0], [0, 0, 1], c.dimension).after(c), "flips": _flips,
}


@pytest.mark.parametrize("name", PASSES)
@pytest.mark.parametrize("q", (2, 3, 5))
def test_a_declaration_is_like_a_decision(q, name):
    served = 0
    for seed in range(12):
        decision, expectation = (_result(PASSES[name], c) for c in _pair(q, seed, unitary=name == "inverse" or seed % 4 == 3))
        assert decision == expectation, seed
        served += decision[:1] not in  (["ValueError"], ["NotImplementedError"])
    assert served or name in ("reverse", "inverse"), decision      # these refuse both


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("native", (True, False))
def test_a_file_keeps_the_declaration(q, native, tmp_path, monkeypatch):
    if not native:
        from sdim import _backend
        monkeypatch.setattr(_backend, "_native", lambda: None)
    for tags in (False, True):
        monkeypatch.setattr(gatedata, "_TAGS", tags)
        c = Circuit(2, q)
        c.add_gate("M", 0)
        c.add_gate("PAULI_EXPECTATION", index=3, pauli="X0*Z1", expr="rec[-1]", **({"tag": 'a "b" # c'} if tags else {}))
        c.add_gate("PAULI_EXPECTATION", index=1, pauli="Z1")
        c.add_gate("H", 1)
        write_circuit(c, "c.chp", directory=str(tmp_path))
        again = read_circuit(str(tmp_path / "c.chp"))
        assert [(op.name, op.qudit_index, op.params) for op in again.operations] == [(op.name, op.qudit_index, op.params)
                                                                                     for op in c.operations]


def test_a_file_without_a_width_counts_the_qudits_of_the_declaration(tmp_path):
    path = tmp_path / "c.chp"
    path.write_text("#\nd 3\nh 0\npauli_expectation 0 X0*Z4\nm 0\n")
    assert read_circuit(str(path)).num_qudits == 5
