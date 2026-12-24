"""The analysis calls answer for a circuit as it is after each join, not for one that an earlier call has read."""

import pytest

from sdim import Circuit
from sdim._explain import explain_errors
from sdim._flows import Flow, flow_generators, has_flow, solve_flow_measurements
from sdim._regions import detecting_regions
from sdim._time_reverse import time_reversed_for_flows


def _start(q):
    circuit = Circuit(3, q)
    circuit.add_gate("RESET", [0, 1, 2])
    circuit.add_gate("M", 1)
    return circuit


def _part(q):
    circuit = Circuit(3, q)
    circuit.add_gate("TICK")
    circuit.add_gate("N1", [0, 1, 2], prob=0.01, noise_channel="d")
    for _ in range(6):
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("CNOT_INV", 0, 1)
    circuit.add_gate("X", 1)
    circuit.add_gate("M", 1)
    circuit.add_gate("DETECTOR", expr=f"rec[-1] + {q - 1}*rec[-2]")
    return circuit


def _reversed(circuit):
    return [(op.name, op.qudit_index, op.target_index, op.params) for op in time_reversed_for_flows(circuit)[0].operations]


CALLS = {
    "explain_errors": lambda c: [(e.detectors, e.locations) for e in explain_errors(c)],
    "detecting_regions": lambda c: dict(detecting_regions(c)),
    "flow_generators": flow_generators,
    "has_flow": lambda c: [has_flow(c, Flow(f"I -> rec[{k}]", c.dimension), unsigned=True) for k in range(2)]
    + [has_flow(c, Flow("I -> Z1 + rec[-1]", c.dimension)), has_flow(c, Flow(f"I -> Z1 + {c.dimension - 1}*rec[-1]", c.dimension))],
    "solve_flow_measurements": lambda c: solve_flow_measurements(c, [Flow("I -> Z1", c.dimension)]),
    "time_reversed_for_flows": _reversed,
}


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("name", CALLS)
def test_each_join_is_seen(name, q):
    call, part, grown = CALLS[name], _part(q), _start(q)
    for rounds in range(1, 11):
        grown += part
        new = _start(q)
        for _ in range(rounds):
            new += _part(q)
        assert call(grown) == call(new), rounds
    grown *= 2
    new = _start(q)
    for copy in range(2):
        if copy:
            new += _start(q)
        for _ in range(10):
            new += _part(q)
    assert call(grown) == call(new)
