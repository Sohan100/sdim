"""Tests of sdim._diagram_slices, sdim._diagram_3d and sdim._diagram_stepper."""

import base64
import itertools
import json
import math
import random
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
from sdim import _diagrams as diagrams
from sdim import _diagram_stepper as stepper
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable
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


def test_qudits_at_one_place_are_set_apart():
    at = slices._positions(3, {0: (0, 0, 0), 1: (0, 0, 1), 2: (1, 0, 0)}, set())
    assert len(set(at)) == 3 and min(math.dist(a, b) for a, b in itertools.combinations(at, 2)) >= 1
    # The third coordinate gives the order.
    assert slices._positions(2, {0: (0, 0, 1), 1: (0, 0, 0)}, set()) == [(1.0, 0.0), (0.0, 0.0)]
    circuit = Circuit(2, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("X", 1)
    svg = slices.timeslice_svg(circuit, {0: (0, 0, 0), 1: (0, 0, 1)})
    boxes = [(r.get("x"), r.get("y")) for r in ElementTree.fromstring(svg).iter(f"{SVG}rect") if r.get("rx")]
    assert len(boxes) == 2 and boxes[0] != boxes[1]
    for page in (diagram_3d.timeline_3d_html(circuit, {0: (0, 0, 0), 1: (0, 0, 1)}),
                 stepper.stepper_html(circuit, {0: (0, 0, 0), 1: (0, 0, 1)})):
        assert page


def graph_of(circuit, coordinates=None):
    scene = diagram_3d._matchgraph_scene(circuit, coordinates)
    edges = [(centre, name) for centre, size, _, label, name in scene.boxes if size == 0.04]
    nodes = [centre for centre, size, _, _, _ in scene.boxes if size == 0.18]
    return scene, edges, nodes


def repetition(q, rounds_of_noise):
    circuit = Circuit(3, q)
    circuit.add_gate("RESET", [0, 1, 2])
    for name, qudit, p in rounds_of_noise:
        circuit.add_gate("N1", qudit, prob=p, noise_channel=name)
    circuit.add_gate("M", [0, 1, 2])
    circuit.add_gate("DETECTOR", expr="rec[-3]")
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    return circuit


def test_parallel_and_collinear_edges_are_apart():
    circuit = Circuit(2, 2)
    circuit.add_gate("RESET", [0, 1])
    circuit.add_gate("N1", 0, prob=0.1, noise_channel="f")
    circuit.add_gate("N1", 1, prob=0.2, noise_channel="f")
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    model = DetectorErrorModel.from_circuit(circuit)
    model.mechanisms.append(type(model.mechanisms[0])(0.1, [{0: 1, 1: 1}]))
    _, edges, _ = graph_of(model)
    assert len(edges) == 3 and len({centre for centre, _ in edges}) == 3
    assert len({name for _, name in edges}) == 3
    # D0 D2 does not run through D1, which lies between them.
    line = DetectorErrorModel.from_circuit(repetition(2, []))
    for flips in ({0: 1, 1: 1}, {1: 1, 2: 1}, {0: 1, 2: 1}):
        line.mechanisms.append(type(model.mechanisms[0])(0.1, [flips]))
    _, edges, nodes = graph_of(line, [(0, 0), (1, 0), (2, 0)])
    assert min(math.dist(centre, node) for centre, _ in edges for node in nodes) > 0.2


@pytest.mark.parametrize("q", (2, 3, 5))
def test_the_chance_of_an_edge(q):
    scene, edges, _ = graph_of(repetition(q, [("f", 0, 0.2)]))
    assert edges[0][1].endswith("chance=0.2")
    # Two sources of one edge together.
    _, edges, _ = graph_of(repetition(q, [("f", 0, 0.2), ("f", 0, 0.1)]))
    want = 0.2 + 0.1 - 0.2 * 0.1 * q / (q - 1)
    assert len(edges) == 2 - 1 and float(edges[0][1].split("chance=")[1]) == pytest.approx(want, abs=1e-6)
    assert "chance" in scene.note and "not shown" in scene.note


def test_errors_left_out_are_counted():
    circuit = repetition(2, [])
    model = DetectorErrorModel.from_circuit(circuit)
    kind = type(DetectorErrorModel.from_circuit(repetition(2, [("f", 0, 0.1)])).mechanisms[0])
    model.mechanisms.append(kind(0.1, [{0: 1, 1: 1, 2: 1}]))
    model.mechanisms.append(kind(0.1, [{3: 1}]))
    model = DetectorErrorModel(model.dimension, model.num_detectors, 1, model.mechanisms)
    scene, _, _ = graph_of(model)
    assert "1 errors can flip more than two detectors and 1 can flip only an observable" in scene.note


@pytest.mark.parametrize("q", (2, 3))
def test_the_label_of_a_two_qudit_table(q):
    def labels(table):
        circuit = Circuit(2, q)
        circuit.add_gate("N2", 0, 1, prob_dist=table)
        return texts(slices.timeslice_svg(circuit))

    one = np.zeros(q ** 4)
    one[0], one[q ** 3 + 1] = 0.9, 0.1
    assert "E X,Z" in labels(one)
    some = np.zeros(q ** 4)
    some[0], some[1], some[2] = 0.8, 0.1, 0.1
    assert "N2" in labels(some)
    even = np.full(q ** 4, 0.1 / (q ** 4 - 1))
    even[0] = 0.9
    assert "DEP2" in labels(even)


def test_the_stepper_refuses_what_it_does_not_know():
    class Unknown:
        name = "LOGICAL_OBSERVABLE_PART"

    class Source:
        dimension, operations = 2, [Unknown()]

    with pytest.raises(ValueError, match="LOGICAL_OBSERVABLE_PART"):
        stepper._data(Source(), None, True)


@pytest.mark.parametrize("bad", (math.nan, math.inf))
def test_coordinates_that_are_not_finite(bad):
    circuit = small_circuit(2)
    for call in (slices.timeslice_svg, diagram_3d.timeline_3d_gltf, stepper.stepper_html):
        with pytest.raises(ValueError, match="Qudit 1 "):
            call(circuit, {0: (0, 0), 1: (bad, 0)})


def test_coordinates_of_very_different_sizes():
    at = slices._positions(4, {0: (0, 0), 1: (1e-9, 0), 2: (1e9, 0), 3: (-1e308, 1e308)}, set())
    assert max(abs(v) for point in at for v in point) <= 4 and len(set(at)) == 4
    ElementTree.fromstring(slices.timeslice_svg(small_circuit(2), {0: (0, 0), 1: (1e-9, 0), 2: (1e9, 0)}))


def test_numbers_above_2_to_the_53():
    # q is below 2**31, so only what the reader types can be larger, and it is read whole.
    assert "BigInt(text)" in stepper.stepper_html(Circuit(2, 3))


def test_ticks_of_any_integer_type():
    circuit = small_circuit(2)
    assert slices.timeslice_svg(circuit, ticks=np.int64(0)) == slices.timeslice_svg(circuit, ticks=0)


def test_too_large_a_picture_is_refused(monkeypatch):
    monkeypatch.setattr(slices, "_MOST_SVG", 5)
    monkeypatch.setattr(diagram_3d, "_MOST_3D", 5)
    for call in (slices.timeslice_svg, diagram_3d.timeline_3d_html):
        with pytest.raises(ValueError, match="ticks"):
            call(small_circuit(2))
    with pytest.raises(ValueError, match="ticks"):
        slices.timeslice_svg(small_circuit(2), ticks=0)


def test_the_viewer_names_every_line_near_the_pointer():
    if shutil.which("node") is None:
        pytest.skip("needs node")
    start = diagram_3d._VIEWER.index("function under(e)")
    under = diagram_3d._VIEWER[start:diagram_3d._VIEWER.index("let last = null", start)]
    script = ("const canvas = {getBoundingClientRect: () => ({left: 0, top: 0})}, drawn = [];\n"
              "const edges = [['a', 0], ['b', 3], ['c', 40]].map(([name, y]) => ({p: [0, y], q: [100, y], name}));\n"
              f"{under}process.stdout.write(JSON.stringify(under({{clientX: 50, clientY: 1}})));")
    got = json.loads(subprocess.run(["node", "-"], input=script, capture_output=True, text=True, check=True).stdout)
    # The one painted last comes first.
    assert got == "b\na"


def test_pages_take_long_lists_and_long_circuits():
    for page in pages(small_circuit(2)):
        # A spread of a long list into a call overflows the stack.
        assert not re.search(r"Math\.(?:max|min)\([^()]*\.\.\.", page.replace("Math.hypot", ""))
    # The scale that fits the window has no lower limit.
    assert "base = Math.min(" in diagram_3d._VIEWER


def test_a_long_page_of_slices_scrolls():
    circuit = Circuit(8, 2)
    for _ in range(60):
        circuit.add_gate("H", list(range(8)))
        circuit.add_gate("TICK")
    coordinates = {i: (i, 0) for i in range(8)}
    page = slices.timeslice_html(circuit, coordinates)
    width = int(re.search(r'<svg [^>]*width="(\d+)"', page)[1])
    least = int(re.search(r"min-width:(\d+)px", page)[1])
    panel = float(re.search(r'<rect x="2" y="2" width="([\d.]+)"', page)[1]) + 4
    assert panel > 200 and least == math.ceil(width * 200 / panel) < width


def chances(model):
    edges, large, only = diagram_3d._chance_edges(model)
    return {(tuple(sorted(d.items())), tuple(sorted(o.items()))): chance for d, o, chance in edges}, large, only


def test_an_error_of_one_power_is_an_edge():
    circuit = Circuit(1, 3)
    circuit.add_gate("RESET", 0)
    circuit.add_gate("N1", 0, pauli_probs={(1, 0): 0.1})
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    got, _, _ = chances(DetectorErrorModel.from_circuit(circuit))
    assert got == {(((0, 1),), ()): pytest.approx(0.1)}


@pytest.mark.parametrize("seed", range(40))
def test_chances_against_every_outcome(seed):
    rng = random.Random(seed)
    q, detectors, observables = rng.choice((3, 5, 7, 2)), rng.randint(1, 4), rng.randint(0, 2)
    targets = range(detectors + observables)
    generators = [{t: rng.randrange(1, q) for t in rng.sample(targets, rng.randint(1, min(3, len(targets))))}
                  for _ in range(rng.randint(1, 4 if q < 7 else 3))]
    probability = rng.random() / 2
    got, large, only = chances(DetectorErrorModel(q, detectors, observables, [ErrorMechanism(probability, generators)]))
    outcomes: dict = {}
    for coefficients in itertools.product(range(q), repeat=len(generators)):
        flips = {t: sum(a * g.get(t, 0) for a, g in zip(coefficients, generators)) % q for t in targets}
        key = tuple((t, v) for t, v in flips.items() if v)
        if key:
            outcomes[key] = outcomes.get(key, 0.0) + probability / q ** len(generators)

    def degree(key):
        return sum(t < detectors for t, _ in key)

    assert large == any(degree(key) > 2 for key in outcomes)
    assert only == any(degree(key) == 0 for key in outcomes)
    covered = set()
    for (flipped, observed), chance in got.items():
        if "*" in dict(flipped).values():
            match = [key for key in outcomes if {t for t, _ in key if t < detectors} == {t for t, _ in flipped}]
        else:
            vector = dict(flipped) | {detectors + k: v for k, v in observed}
            match = [tuple(sorted((t, v * a % q) for t, v in vector.items())) for a in range(1, q)]
        assert chance == pytest.approx(sum(outcomes.get(key, 0.0) for key in match))
        covered.update(match)
    assert all(key in covered for key in outcomes if 1 <= degree(key) <= 2)


def test_an_edge_of_any_powers_and_one_of_one_ratio():
    q = 3
    model = DetectorErrorModel(q, 2, 0, [ErrorMechanism(0.1, [{0: 1}, {1: 1}]), ErrorMechanism(0.1, [{0: 1}, {1: 1}]),
                                         ErrorMechanism(0.3, [{0: 1, 1: 1}])])
    scene, edges, _ = graph_of(model)
    names = [name for _, name in edges]
    # Two errors of one span happen together with the chance 1 - 0.9 * 0.9, and both detectors then
    # move in 4 of the 9 outcomes.
    assert f"D0:* D1:* chance={0.19 * 4 / 9:g}" in names
    assert f"D0:1 D1:1 chance={0.3 * 2 / 3:g}" in names
    assert "each by a power of its own" in scene.note


def test_an_error_of_a_large_dimension_needs_no_list():
    q = 1000003
    model = DetectorErrorModel(q, 3, 0, [ErrorMechanism(0.1, [{0: 1, 2: 1}, {1: 2, 2: 1}, {0: 1, 1: 5}])])
    got, large, _ = chances(model)
    assert large == 1 and got
    assert all(chance > 0 for chance in got.values())


def test_only_the_page_of_a_graph_has_a_size_limit(monkeypatch):
    monkeypatch.setattr(diagram_3d, "_MOST_3D", 2)
    circuit = repetition(2, [("f", 0, 0.2), ("f", 1, 0.2)])
    check_gltf(diagram_3d.matchgraph_3d_gltf(circuit))
    with pytest.raises(ValueError, match="matchgraph_3d_gltf"):
        diagram_3d.matchgraph_3d_html(circuit)


def test_rows_of_one_power_and_several_errors_on_one_edge():
    q = 5
    table = PauliTable(2, [[1, 0], [2, 0], [0, 1]], [0.1, 0.05, 0.2])
    # The first coordinate flips D0 and the second D1.
    model = DetectorErrorModel(q, 2, 0, [ErrorMechanism(table.probability, [{0: 1}, {1: 1}], table=table),
                                         ErrorMechanism(0.3, [{0: 1}])])
    got, _, _ = chances(model)
    other = 0.3 * 4 / 5
    assert got[((0, 1),), ()] == pytest.approx(4 / 5 * (1 - (1 - 0.15 / 0.8) * (1 - other / 0.8)))
    assert got[((1, 1),), ()] == pytest.approx(0.2)
    lines = diagrams.matchgraph_text(model).splitlines()
    assert any(line.startswith("D1:1 boundary") for line in lines)
    assert any(line.startswith("D0:") for line in lines)


def test_the_text_graph_holds_an_error_of_one_power():
    circuit = Circuit(1, 3)
    circuit.add_gate("RESET", 0)
    circuit.add_gate("N1", 0, pauli_probs={(1, 0): 0.1})
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    assert diagrams.matchgraph_text(circuit) == "D0:1 boundary  p=0.1"


def test_chances_at_the_largest_dimension():
    q, p = 2147483647, 0.25
    # Two generators: D0 alone and D1 with L0.  Each of D0 and D1 moves with chance (q - 1) / q.
    model = DetectorErrorModel(q, 2, 1, [ErrorMechanism(p, [{0: 1}, {1: 1, 2: 1}]),
                                         ErrorMechanism(p, [{0: 1, 1: 3}])])
    got, large, only = chances(model)
    share = (q - 1) / q
    assert got[((0, 1), (1, 3)), ()] == pytest.approx(p * share)
    assert got[((0, "*"), (1, "*")), ((0, "*"),)] == pytest.approx(p * share ** 2)
    assert got[((0, 1),), ()] == pytest.approx(p * (q - 1) / q ** 2)
    assert got[((1, 1),), ((0, 1),)] == pytest.approx(p * (q - 1) / q ** 2)
    assert (large, only) == (0, 0)
    # An observable that moves on its own has too many powers to name.
    model = DetectorErrorModel(q, 1, 1, [ErrorMechanism(p, [{0: 1}, {1: 1}])])
    got, large, only = chances(model)
    assert got == {(((0, 1),), ((0, "*"),)): pytest.approx(p * share)} and (large, only) == (0, 1)


def every_outcome(model):
    """{flips: chance} of the sum of one outcome of every mechanism."""
    q = model.dimension
    total = {(0,) * (model.num_detectors + model.num_observables): 1.0}
    for m in model.mechanisms:
        if m.table is None:
            listed = [(c, m.probability / q ** len(m.generators))
                      for c in itertools.product(range(q), repeat=len(m.generators))]
        else:
            listed = list(zip(m.table.coefficients.tolist(), m.table.probabilities.tolist()))
        rest = 1 - sum(p for _, p in listed)
        made: dict = {}
        for flips, chance in total.items():
            made[flips] = made.get(flips, 0.0) + chance * rest
            for coefficients, p in listed:
                key = tuple((v + sum(a * g.get(t, 0) for a, g in zip(coefficients, m.generators))) % q
                            for t, v in enumerate(flips))
                made[key] = made.get(key, 0.0) + chance * p
        total = made
    return total


@pytest.mark.parametrize("seed", range(40))
def test_several_errors_on_one_edge(seed):
    """Tables and uniform errors that all move D0 and L0 by powers of one vector."""
    rng = random.Random(seed)
    q = rng.choice((3, 5, 7))
    mechanisms = []
    for _ in range(rng.randint(2, 4)):
        if rng.random() < 0.7:
            powers = rng.sample(range(1, q), rng.randint(1, q - 1))
            chances_of = [rng.random() / q for _ in powers]
            table = PauliTable(2, [[a, 0] for a in powers], chances_of)
            mechanisms.append(ErrorMechanism(table.probability, [{0: 1, 1: 2}, {}], table=table))
        else:
            mechanisms.append(ErrorMechanism(rng.random() / 2, [{0: 1, 1: 2}]))
    model = DetectorErrorModel(q, 1, 1, mechanisms)
    got, _, _ = chances(model)
    assert list(got) == [(((0, 1),), ((0, 2),))]
    assert got[((0, 1),), ((0, 2),)] == pytest.approx(1 - every_outcome(model)[0, 0])


@pytest.mark.parametrize("p, want", ((0.9, 0.99), (0.3, 0.51)))
def test_two_errors_of_one_power(p, want):
    circuit = Circuit(1, 3)
    circuit.add_gate("RESET", 0)
    for _ in range(2):
        circuit.add_gate("N1", 0, pauli_probs={(1, 0): p})
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    got, _, _ = chances(DetectorErrorModel.from_circuit(circuit))
    assert got == {(((0, 1),), ()): pytest.approx(want)}


def test_many_powers_are_still_added():
    q = 10007
    powers = random.Random(0).sample(range(1, q), 100)
    table = PauliTable(2, [[a, 0] for a in powers], [0.001] * 100)
    model = DetectorErrorModel(q, 1, 0, [ErrorMechanism(table.probability, [{0: 1}, {}], table=table)] * 2)
    got, _, _ = chances(model)
    # The two cancel where one has the negative of the other's power.
    cancelled = sum((q - a) in powers for a in powers) * 0.001 ** 2
    assert got[((0, 1),), ()] == pytest.approx(1 - 0.9 ** 2 - cancelled, rel=1e-12)


def graph_words(line):
    """The words of an edge in a text line, an SVG tooltip or a name on the page, the chance apart."""
    words = line.replace("chance=", "p=").split()
    flips = tuple(sorted(w for w in words if w[0] in "DL"))
    return flips, next(w for w in words if w.startswith("p="))


@pytest.mark.parametrize("q", (2, 3, 5, 7))
def test_text_svg_and_page_have_the_same_edges(q):
    for seed in range(15):
        rng = random.Random(seed)
        circuit = Circuit(3, q)
        circuit.add_gate("RESET", [0, 1, 2])
        for _ in range(8):
            a, b = rng.sample(range(3), 2)
            kind = rng.choice(("CNOT", "N1", "N2", "table"))
            if kind == "CNOT":
                circuit.add_gate("CNOT", a, b)
            elif kind == "table":
                circuit.add_gate("N1", a, pauli_probs={(rng.randrange(1, q), rng.randrange(q)): rng.random() / 3})
            else:
                circuit.add_gate(kind, *([a] if kind == "N1" else [a, b]), prob=rng.random() / 4)
        circuit.add_gate("M", [0, 1, 2])
        circuit.add_gate("DETECTOR", expr="rec[-3]")
        circuit.add_gate("DETECTOR", expr="rec[-2] - rec[-3]")
        circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
        text = sorted(graph_words(line) for line in diagrams.matchgraph_text(circuit).splitlines())
        root = ElementTree.fromstring(diagrams.matchgraph_svg(circuit))
        svg = sorted(graph_words(line.find(f"{SVG}title").text) for line in root.iter(f"{SVG}line"))
        _, edges, _ = graph_of(circuit)
        assert text == svg == sorted(graph_words(name) for _, name in edges), seed


def test_an_error_that_can_flip_an_observable_alone_keeps_its_edges():
    circuit = Circuit(2, 3)
    circuit.add_gate("RESET", [0, 1])
    circuit.add_gate("N2", 0, 1, prob=0.1)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    lines = diagrams.matchgraph_text(circuit).splitlines()
    assert [line.split("  p=")[0] for line in lines] == [
        "D0:1 boundary", "D0:1 boundary  L0:1", "D0:1 boundary  L0:2"]


@pytest.mark.parametrize("p, want", ((0.9, 0.99), (0.01, 0.0199)))
def test_two_tables_of_one_power_in_the_text(p, want):
    circuit = Circuit(1, 3)
    circuit.add_gate("RESET", 0)
    for _ in range(2):
        circuit.add_gate("N1", 0, pauli_probs={(1, 0): p})
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    assert diagrams.matchgraph_text(circuit) == f"D0:1 boundary  p={want:g}"


@pytest.mark.parametrize("q", (5, 4099))
def test_an_observable_of_its_own(q):
    model = DetectorErrorModel(q, 1, 1, [ErrorMechanism(0.1, [{0: 1}, {1: 1}])])
    got, _, only = chances(model)
    assert only == 1
    # The detector moves whatever the observable does, with all of this chance.
    assert sum(got.values()) == pytest.approx(0.1 * (q - 1) / q)
    if q <= 4096:
        assert len(got) == q
    else:
        scene, edges, _ = graph_of(model)
        assert edges[0][1].startswith("boundary D0:1 L0:*") and "zero included" in scene.note
