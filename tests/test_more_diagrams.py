"""Tests of sdim._diagram_slices, sdim._diagram_3d and sdim._diagram_stepper."""

import base64
import json
import re
import shutil
import struct
import subprocess
import xml.etree.ElementTree as ElementTree

import numpy as np
import pytest

from sdim import Circuit
from sdim import _diagram_3d as diagram_3d
from sdim import _diagram_slices as slices
from sdim import _diagram_stepper as stepper
from sdim.gatedata import parse_pauli_product
from sdim.stim_io import from_stim
from tests._statevector import Fault, _product_rotation, detector_law, gate_matrix

SVG = "{http://www.w3.org/2000/svg}"


def small_circuit(q):
    circuit = Circuit(4, q)
    circuit.add_gate("H", [0, 1])
    circuit.add_gate("X_INV", 2)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("CNOT", 1, 2)
    circuit.add_gate("TICK")
    circuit.add_gate("N1", 0, prob=0.1, noise_channel="f")
    circuit.add_gate("N2", 2, 3, prob=0.1)
    circuit.add_gate("M", [1, 2])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    circuit.add_gate("TICK")
    circuit.add_gate("RESET", 1)
    return circuit


def texts(svg):
    return [t.text for t in ElementTree.fromstring(svg).iter(f"{SVG}text")]


def test_layers_split_a_tick_where_a_qudit_is_used_again():
    layers = slices._layers(small_circuit(3))
    assert [(layer.tick, layer.part, layer.parts) for layer in layers] == [
        (0, 1, 3), (0, 2, 3), (0, 3, 3), (1, 1, 2), (1, 2, 2), (2, 1, 1)]
    for layer in layers:
        qudits = [q for glyph in layer.glyphs for q in glyph.qudits]
        assert len(qudits) == len(set(qudits))


def test_labels_are_weyl_operators():
    three, two = texts(slices.timeslice_svg(small_circuit(3))), texts(slices.timeslice_svg(small_circuit(2)))
    assert "X^2" in three and "X" in two and "X^2" not in two
    assert "E X^*" in three and "E X" in two
    circuit = Circuit(2, 5)
    circuit.add_gate("Z_INV", 0)
    circuit.add_gate("SPP", pauli=[(0, 2, 2), (1, 1, 3)])
    circuit.add_gate("N1", 1, pauli_probs={(2, 1): 0.5})
    got = texts(slices.timeslice_svg(circuit))
    assert {"Z^4", "P[Y^2]", "P[X*Z^3]", "E X^2*Z"} <= set(got)


def test_noise_can_be_left_out():
    circuit = small_circuit(2)
    assert "DEP2" in texts(slices.timeslice_svg(circuit))
    assert "DEP2" not in texts(slices.timeslice_svg(circuit, noise=False))
    assert [op.name for op in slices.without_noise(circuit).operations if op.name.startswith("N")] == []
    assert len(circuit.operations) - len(slices.without_noise(circuit).operations) == 2


def test_ticks_and_coordinates():
    circuit = small_circuit(2)
    assert "tick 0 (1/3)" not in texts(slices.timeslice_svg(circuit, ticks=1))
    assert "tick 1 (1/2)" in texts(slices.timeslice_svg(circuit, ticks=1))
    # The nearest two qudits end up one apart, and a qudit without coordinates goes below.
    assert slices._positions(4, {0: (0, 0), 1: (2, 0)}, {2}) == [(0.0, 0.0), (1.0, 0.0), (0.0, 2.0), None]
    assert slices._positions(5, None, set()) == [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    with pytest.raises(ValueError, match="qudit 7"):
        bad = Circuit(2, 2)
        bad.add_gate("H", 7)
        slices.timeslice_svg(bad)


def read_accessor(model, index):
    accessor = model["accessors"][index]
    view = model["bufferViews"][accessor["bufferView"]]
    data = base64.b64decode(model["buffers"][0]["uri"].split(",", 1)[1])
    assert len(data) == model["buffers"][0]["byteLength"]
    width = 3 if accessor["type"] == "VEC3" else 1
    code = {5126: "f", 5123: "H"}[accessor["componentType"]]
    count = accessor["count"] * width
    assert view["byteLength"] == count * struct.calcsize(code) and view["byteOffset"] % 4 == 0
    values = struct.unpack_from(f"<{count}{code}", data, view["byteOffset"])
    return np.array(values).reshape(accessor["count"], width)


def check_gltf(text):
    model = json.loads(text)
    assert model["asset"]["version"] == "2.0"
    assert model["scenes"][0]["nodes"] == list(range(len(model["nodes"])))
    for mesh in model["meshes"]:
        primitive, = mesh["primitives"]
        positions = read_accessor(model, primitive["attributes"]["POSITION"])
        described = model["accessors"][primitive["attributes"]["POSITION"]]
        np.testing.assert_allclose(positions.min(axis=0), described["min"])
        np.testing.assert_allclose(positions.max(axis=0), described["max"])
        if "indices" in primitive:
            assert read_accessor(model, primitive["indices"]).max() < len(positions)
        assert primitive["material"] < len(model["materials"])
    return model


@pytest.mark.parametrize("q", (2, 3))
def test_timeline_3d(q):
    model = check_gltf(diagram_3d.timeline_3d_gltf(small_circuit(q)))
    names = [node["name"] for node in model["nodes"]]
    assert any("CNOT on q0, q1" in name for name in names) and "q3" in names
    quiet = check_gltf(diagram_3d.timeline_3d_gltf(small_circuit(q), noise=False))
    assert len(quiet["nodes"]) < len(model["nodes"])
    page = diagram_3d.timeline_3d_html(small_circuit(q))
    assert ("X^2" in page) == (q == 3)


def surface_code():
    stim = pytest.importorskip("stim")
    text = str(stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                      after_clifford_depolarization=0.001))
    return from_stim(text, return_info=True)


def test_a_surface_code():
    circuit, info = surface_code()
    svg = slices.timeslice_svg(circuit, info.qubit_coords, noise=False)
    ElementTree.fromstring(svg)
    check_gltf(diagram_3d.timeline_3d_gltf(circuit, info.qubit_coords))
    model = check_gltf(diagram_3d.matchgraph_3d_gltf(circuit, info.detector_coords))
    assert sum(node["name"].startswith("D") and ":" not in node["name"] for node in model["nodes"]) == 24


def test_matchgraph_3d():
    circuit = Circuit(2, 3)
    circuit.add_gate("RESET", [0, 1])
    circuit.add_gate("N1", [0, 1], prob=0.1, noise_channel="f")
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    model = check_gltf(diagram_3d.matchgraph_3d_gltf(circuit))
    names = [node["name"] for node in model["nodes"]]
    assert "D0" in names and "D1" in names and any(name.startswith("boundary D1:") and "L0:" in name for name in names)
    assert "Matching graph" in diagram_3d.matchgraph_3d_html(circuit, [(0, 0, 0), (1, 0, 1)])


def test_an_empty_circuit():
    circuit = Circuit(1, 2)
    ElementTree.fromstring(slices.timeslice_svg(circuit))
    json.loads(diagram_3d.timeline_3d_gltf(circuit))
    assert json.loads(diagram_3d.matchgraph_3d_gltf(circuit)) == {"asset": {"version": "2.0", "generator": "sdim"}}
    stepper.stepper_html(circuit)


def test_the_3d_page_explains_itself():
    circuit, info = surface_code()
    graph = diagram_3d.matchgraph_3d_html(circuit, info.detector_coords)
    assert "edge that flips an observable" in graph and "D0 at (0, 4, 0)" in graph and "boundary D" in graph
    timeline = diagram_3d.timeline_3d_html(circuit, info.qubit_coords, noise=False)
    assert "measurement</span>" in timeline and "noise</span>" not in timeline


def test_the_stepper_places_detectors():
    circuit, info = surface_code()
    data = stepper._data(circuit, info.qubit_coords, True, info.detector_coords)
    assert len(data["marks"]) == data["detectors"] == 24
    # The first detector is at (0, 4), where one of the qudits is.
    assert data["marks"][0] in data["at"]
    assert stepper._data(circuit, None, True, info.detector_coords)["marks"] == [None] * 24
    assert stepper._data(circuit, info.qubit_coords, True)["marks"] == [None] * 24


def pages(circuit):
    return [slices.timeslice_html(circuit), diagram_3d.timeline_3d_html(circuit),
            diagram_3d.matchgraph_3d_html(circuit), stepper.stepper_html(circuit)]


def test_pages_ask_for_nothing():
    for page in pages(small_circuit(3)):
        assert "default-src 'none'" in page
        # The only addresses are the name of the SVG namespace.
        assert set(re.findall(r"[a-z]+://[^\"' )<]+", page)) <= {"http://www.w3.org/2000/svg"}
        assert not re.search(r"<(?:link|img|iframe)\b|src=|@import|url\(|fetch\(|XMLHttpRequest|WebSocket|import\(",
                             page)


def propagate(circuit, errors):
    """The stepper's own propagation, run in node on the data of its page."""
    if shutil.which("node") is None:
        pytest.skip("needs node")
    data = json.dumps(stepper._data(circuit, None, True))
    script = (f"{stepper._PROPAGATE}\nprocess.stdout.write(JSON.stringify(propagate({data}, "
              f"{json.dumps(errors)})));")
    return json.loads(subprocess.run(["node", "-"], input=script, capture_output=True, text=True,
                                     check=True).stdout)


def random_clifford(q, seed):
    rng = np.random.default_rng(seed)
    circuit = Circuit(3, q)
    names = ("H", "H_INV", "P", "P_INV", "MUL", "CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP", "SPP", "SPP_INV", "X")
    for _ in range(15):
        name = names[rng.integers(len(names))]
        a, b = (int(v) for v in rng.choice(3, 2, replace=False))
        if name.startswith(("CNOT", "CZ", "SWAP")):
            circuit.add_gate(name, a, b)
        elif name == "MUL":
            circuit.add_gate(name, a, a=int(rng.integers(1, q)))
        elif name.startswith("SPP"):
            circuit.add_gate(name, pauli=[(a, int(rng.integers(q)), 1), (b, 1, int(rng.integers(q)))])
        else:
            circuit.add_gate(name, a)
    return circuit


def unitary(circuit):
    """The dense matrix of a circuit of gates, from the matrices of the test oracle."""
    q, n = circuit.dimension, circuit.num_qudits
    state = np.eye(q ** n, dtype=complex).reshape((q,) * n + (q ** n,))
    for op in circuit.operations:
        if op.name in ("SPP", "SPP_INV"):
            matrix = _product_rotation(op.name, op.params["pauli"], q)
            axes = [factor[0] for factor in parse_pauli_product(op.params["pauli"], q).factors]
        else:
            matrix = gate_matrix(op.name, q, op.params)
            axes = [op.qudit_index] + ([] if op.target_index is None else [op.target_index])
        k = len(axes)
        state = np.moveaxis(np.tensordot(matrix.reshape((q,) * (2 * k)), state, axes=(range(k, 2 * k), axes)),
                            range(k), axes)
    return state.reshape(q ** n, q ** n)


def pauli(q, x, z):
    matrix = np.ones((1, 1))
    for a, b in zip(x, z):
        one = np.linalg.matrix_power(gate_matrix("X", q), a) @ np.linalg.matrix_power(gate_matrix("Z", q), b)
        matrix = np.kron(matrix, one)
    return matrix


@pytest.mark.parametrize("q", (2, 3, 5))
def test_errors_through_gates_against_matrices(q):
    for seed in range(4):
        circuit = random_clifford(q, seed)
        rng = np.random.default_rng(100 + seed)
        x, z = rng.integers(q, size=(2, 3)).tolist()
        got = propagate(circuit, [{"step": 0, "qudit": i, "x": x[i], "z": z[i]} for i in range(3)])
        u = unitary(circuit)
        image = u @ pauli(q, x, z) @ u.conj().T
        want = pauli(q, *got["frames"][-1])
        # The same up to a phase.
        assert abs(abs(np.trace(want.conj().T @ image)) - q ** 3) < 1e-7, seed


@pytest.mark.parametrize("q", (2, 3))
def test_shifted_detectors_against_the_statevector(q):
    circuit = Circuit(3, q)
    circuit.add_gate("RESET", [0, 1, 2])
    circuit.add_gate("CNOT", 0, 2)
    circuit.add_gate("CNOT", 1, 2)
    circuit.add_gate("M", 2)
    circuit.add_gate("CNOT", "rec[-1]", 0)
    circuit.add_gate("H", 1)
    circuit.add_gate("M_X", 1)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-3]")
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2] + rec[-3]")
    for after in (0, 3, 4, 6, 8, 9):
        for qudit in range(3):
            # A layer boundary for the page: the operations up to `after` come first.
            layers = slices._layers(circuit)
            done = [k for k, layer in enumerate(layers)
                    if any(g.index <= after and qudit in g.qudits for g in layer.glyphs)]
            step = done[-1] + 1 if done else 0
            got = propagate(circuit, [{"step": step, "qudit": qudit, "x": 1, "z": 0}])
            last = max((i for i, op in enumerate(circuit.operations[:after + 1])
                        if qudit in (op.qudit_index, op.target_index)), default=-1)
            law = detector_law(circuit, faults=[Fault(last, qudit, 1, 0)])
            outcome = np.unravel_index(int(np.argmax(law)), law.shape)
            assert abs(law[outcome] - 1) < 1e-9
            assert got["detectors"] + got["observables"] == [int(v) for v in outcome], (after, qudit)
