"""Every public call refuses a circuit whose instructions were set by hand to a qudit that it doesn't have."""
import random

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim._determined import count_determined_measurements
from sdim._flip_simulator import FlipSimulator
from sdim._flows import flow_generators, has_all_flows, has_flow, solve_flow_measurements
from sdim._regions import detecting_regions
from sdim._time_reverse import time_reversed_for_flows
from tests.test_observable_sums import ENTRIES

# These only write the circuit down.
TEXTS = {"circuit_io.write_circuit", "stim_io.to_stim", "magic.canonical_report"}
QUBITS_ONLY = {"magic.xdem_from_circuit", "magic.detector_error_model"}
CALLS = {
    "detectors": lambda c, path: Program(c).sample_detectors(1),
    "many detectors": lambda c, path: Program(c).sample_detectors(300),
    "measurements": lambda c, path: Program(c).sample_measurements(1),
    "many measurements": lambda c, path: Program(c).sample_measurements(300),
    "measurements on the tableau": lambda c, path: Program(c).sample_measurements(2, method="tableau"),
    "simulate": lambda c, path: Program(c).simulate(shots=1),
    "simulate and show": lambda c, path: Program(c).simulate(shots=1, show_gate=True),
    "has_flow": lambda c, path: has_flow(c, "1 -> 1"),
    "has_all_flows": lambda c, path: has_all_flows(c, []),
    "flow_generators": lambda c, path: flow_generators(c),
    "solve_flow_measurements": lambda c, path: solve_flow_measurements(c, []),
    "detecting_regions": lambda c, path: detecting_regions(c),
    "count_determined_measurements": lambda c, path: count_determined_measurements(c),
    "time_reversed_for_flows": lambda c, path: time_reversed_for_flows(c, []),
    "FlipSimulator.do": lambda c, path: FlipSimulator(batch_size=4, num_qubits=3, dimension=c.dimension).do(c),
    **{name: call for name, call in ENTRIES.items() if name not in TEXTS},
}
GATES = ("X", "X_INV", "Z", "Z_INV", "H", "P", "M", "RESET", "CNOT", "CZ")


def build(q, gate, qudits=(1, 2)) -> Circuit:
    c = Circuit(3, q)
    for qudit in range(3):
        c.add_gate("RESET", qudit)
    c.add_gate("N1", 0, prob=0.1)
    c.add_gate(gate, *((1, 2) if gate in ("CNOT", "CZ") else (1,)))
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    c.operations[4].qudit_index = qudits[0]
    if gate in ("CNOT", "CZ"):
        c.operations[4].target_index = qudits[1]
    return c


@pytest.mark.parametrize("name, q", [(name, q) for name in CALLS for q in (2, 3) if q == 2 or name not in QUBITS_ONLY])
def test_a_qudit_outside_of_the_circuit_is_refused(name, q, tmp_path, monkeypatch):
    if name == "magic.detector_error_model":
        pytest.importorskip("stim")
    monkeypatch.chdir(tmp_path)
    call = CALLS[name]
    random.seed(1)
    np.random.seed(1)
    call(build(q, "X"), tmp_path)           # as it is, the circuit is fine
    for gate in GATES:
        for bad in (3, -4, 5_000_000):
            for qudits in ((bad, 2), (1, bad))[:1 + (gate in ("CNOT", "CZ"))]:
                with pytest.raises((IndexError, ValueError)):
                    call(build(q, gate, qudits), tmp_path)
                    pytest.fail(f"{gate} on {qudits}")


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("gate", ("X", "Z_INV", "H"))
def test_flows_count_negative_qudits_from_the_end(q, gate):
    """add_gate counts them so."""
    def told(qudit):
        c = build(q, gate, (qudit, 0))
        return repr(flow_generators(c)), count_determined_measurements(c), repr(detecting_regions(c))
    assert told(-2) == told(1) and told(-1) == told(2)
