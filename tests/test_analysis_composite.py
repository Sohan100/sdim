"""The analysis features at composite q: each gives a right answer or refuses with a clear message.

Only the diagrams without regions answer there."""

import numpy as np
import pytest

from sdim import Circuit
from sdim._clifford_unitary import CliffordTableau, tableau_from_unitary
from sdim._diagrams import circuit_svg, circuit_text, matchgraph_svg, matchgraph_text
from sdim._error_search import shortest_error, shortest_graphlike_error
from sdim._flows import Flow, flow_generators, has_all_flows, has_flow, solve_flow_measurements
from sdim._pauli import Pauli
from sdim._regions import detecting_regions

COMPOSITE = [4, 6, 9]


def _circuit(q):
    circuit = Circuit(2, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("TICK")
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 0, prob=0.1, noise_channel="f")
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return circuit


@pytest.mark.parametrize("q", COMPOSITE)
def test_error_search_and_matching_graph_refuse(q):
    circuit = _circuit(q)
    for call in (lambda: shortest_graphlike_error(circuit), lambda: shortest_error(circuit, 3),
                 lambda: matchgraph_text(circuit), lambda: matchgraph_svg(circuit)):
        with pytest.raises(ValueError, match="prime dimension"):
            call()


@pytest.mark.parametrize("q", COMPOSITE)
def test_flows_refuse(q):
    circuit = _circuit(q)
    flow = Flow("Z0 -> Z0", q)
    for call in (lambda: has_flow(circuit, flow), lambda: has_flow(circuit, "Z0 -> Z0", unsigned=True),
                 lambda: has_all_flows(circuit, [flow]), lambda: flow_generators(circuit),
                 lambda: solve_flow_measurements(circuit, [flow])):
        with pytest.raises(ValueError, match="prime dimension"):
            call()


@pytest.mark.parametrize("q", COMPOSITE)
def test_tableaus_refuse(q):
    with pytest.raises(ValueError, match="prime"):
        tableau_from_unitary(np.eye(q), q)
    with pytest.raises(ValueError, match="prime"):
        CliffordTableau([Pauli("X0", q)], [Pauli("Z0", q)])


@pytest.mark.parametrize("q", COMPOSITE)
def test_regions_refuse_and_circuit_diagrams_answer(q):
    circuit = _circuit(q)
    with pytest.raises(ValueError, match=f"prime dimension, not {q}"):
        detecting_regions(circuit, "D0", ignore_anticommutation_errors=True)
    text = circuit_text(circuit)
    assert "D0" in text and "L0" in text
    assert circuit_svg(circuit).startswith("<svg")
    for draw in (circuit_text, circuit_svg):
        with pytest.raises(ValueError, match="prime dimension"):
            draw(circuit, "D0", ignore_anticommutation_errors=True)


