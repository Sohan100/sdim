"""Text and SVG diagrams."""

import xml.dom.minidom

import numpy as np
import pytest

from sdim import Circuit, gatedata
from sdim._diagrams import _PAIRS, _label, circuit_svg, circuit_text, matchgraph_svg, matchgraph_text
from sdim.dem import DetectorErrorModel

from ._clifford_circuits import random_gates


def _bell(q=3):
    circuit = Circuit(3, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("TICK")
    circuit.add_gate("CNOT", 0, 2)
    circuit.add_gate("TICK")
    circuit.add_gate("N1", 0, prob=0.01, noise_channel="f")
    circuit.add_gate("M", [0, 2])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return circuit


def test_circuit_text():
    assert circuit_text(_bell(2)) == "\n".join([
        "q0: -H-:-@-:-N1-M--L0-",
        "       : | :",
        "q1: ---:-|-:----------",
        "       : | :",
        "q2: ---:-+-:-M--D0----",
    ])


def test_regions_in_diagrams():
    circuit = _bell()
    text = circuit_text(circuit, "D0", ignore_anticommutation_errors=True)
    assert "X" in text or "Z" in text
    two = circuit_text(circuit, ["D0", "L0"], ignore_anticommutation_errors=True)
    assert "(D0)" in two and "(L0)" in two
    with pytest.raises(ValueError, match="not deterministic"):
        circuit_text(circuit, "L0")
    svg = circuit_svg(circuit, "D0", ignore_anticommutation_errors=True)
    xml.dom.minidom.parseString(svg)
    assert "<title>D0 " in svg


def test_every_gate_is_drawn():
    circuit = Circuit(3, 3)
    for name in ("I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "M", "M_X", "RESET", "T", "T_INV"):
        circuit.add_gate(name, 1)
    for name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP", "CS", "CH"):
        circuit.add_gate(name, 2, 0)
    circuit.add_gate("N2", 0, 1, prob=0.01)
    circuit.add_gate("MUL", 0, a=2)
    circuit.add_gate("CCZ", qudits=[0, 1, 2])
    text = circuit_text(circuit)
    for word in ("X'", "Z'", "H'", "P'", "MX", "R", "T'", "MUL2", "N2", "x", "@'", "S", "CCZ"):
        assert word in text
    xml.dom.minidom.parseString(circuit_svg(circuit))


def test_matching_graph():
    circuit = Circuit(2, 3)
    circuit.add_gate("N1", 0, prob=0.01, noise_channel="f")
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    assert matchgraph_text(circuit) == "D0:1 D1:1  L0:1  p=0.015"
    model = DetectorErrorModel.from_circuit(circuit)
    assert matchgraph_text(model) == matchgraph_text(circuit)
    for svg in (matchgraph_svg(model), matchgraph_svg(model, [(0, 0), (1, 0)]),
                matchgraph_svg(model, {0: (0, 0, 0), 1: (0, 0, 1)})):
        xml.dom.minidom.parseString(svg)
        assert svg.count("<circle") == 2 and "#d62728" in svg
    xml.dom.minidom.parseString(matchgraph_svg(DetectorErrorModel(3)))
    assert matchgraph_text(DetectorErrorModel(3)) == ""


@pytest.mark.parametrize("task", ["repetition_code:memory", "surface_code:rotated_memory_z"])
def test_matching_graph_has_the_edges_of_stim(task):
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    theirs = stim.Circuit.generated(task, distance=5, rounds=3, after_clifford_depolarization=0.001,
                                    before_measure_flip_probability=0.001)
    ours = from_stim(str(theirs))
    edges = set()
    for line in matchgraph_text(ours).splitlines():
        words = line.split()
        edges.add((frozenset(w.split(":")[0] for w in words if w[0] == "D"),
                   frozenset(w.split(":")[0] for w in words if w[0] == "L")))
    expected = set()
    for instruction in theirs.detector_error_model().flattened():
        if instruction.type != "error":
            continue
        targets = instruction.targets_copy()
        detectors = frozenset(f"D{t.val}" for t in targets if t.is_relative_detector_id())
        if 1 <= len(detectors) <= 2:
            expected.add((detectors, frozenset(f"L{t.val}" for t in targets if t.is_logical_observable_id())))
    assert edges == expected


@pytest.mark.parametrize("q, shots", [(2, 1000), (3, 300)])
def test_each_wire_reads_as_the_circuit(q, shots):
    rng = np.random.default_rng(q)
    for _ in range(shots):
        n = int(rng.integers(2, 6))
        circuit = Circuit(n, q)
        expected = [[] for _ in range(n)]
        for name, qudits in random_gates(rng, n, int(rng.integers(1, 30))):
            circuit.add_gate(name, *qudits)
            labels = _PAIRS[name] if name in _PAIRS else (_label(name, {}),)
            for qudit, label in zip(qudits, labels):
                expected[qudit].append(label)
            if rng.random() < 0.15:
                circuit.add_gate("TICK")
        lines = circuit_text(circuit).splitlines()[::2]
        got = [[word for word in line.split(" ", 1)[1].split("-") if word not in ("", "|", ":")] for line in lines]
        assert got == expected, circuit_text(circuit)


def test_sweeps_and_identity_errors_are_drawn(monkeypatch):
    for switch in ("_SWEEP_VALUES", "_IDENTITY_ERRORS", "_OBSERVABLE_PARTS"):
        monkeypatch.setattr(gatedata, switch, True)
    circuit = Circuit(3, 2)
    circuit.add_gate("SWEEP", 1, index=0, pauli="X")
    circuit.add_gate("I_ERROR", qudits=[0, 0])
    circuit.add_gate("II_ERROR", qudits=[0, 2])
    circuit.add_gate("M", 0)
    lines = circuit_text(circuit).split("\n")
    assert [lines[0].count("I_ERROR"), lines[0].count("II_ERROR"), lines[2].count("SWEEP")] == [2, 1, 1]
    assert "II_ERROR" in lines[4] and "SWEEP" in circuit_svg(circuit)
    circuit.add_gate("LOGICAL_OBSERVABLE", index=0, expr="rec[-1]")
    for draw in (circuit_text, circuit_svg):
        with pytest.raises(ValueError, match="A diagram does not support LOGICAL_OBSERVABLE with index"):
            draw(circuit)
