"""Time reversal for flows, against Stim at q = 2 and against the flow check and sampling at q > 2."""

import numpy as np
import pytest

from sdim import Circuit
from sdim._flows import Flow, flow_generators, has_all_flows
from sdim._time_reverse import time_reversed_for_flows

from ._clifford_circuits import GATES, random_gates


def _random(rng, q, n):
    """A circuit with collapses, its flows, and its records-only flows as detectors."""
    steps = []
    for _ in range(int(rng.integers(1, 5))):
        steps += [(name, qudits) for name, qudits in random_gates(rng, n, int(rng.integers(1, 5)))]
        for a in range(n):
            if rng.random() < 0.4:
                steps.append((["M", "M_X", "RESET"][int(rng.integers(3))], [a]))
    circuit = Circuit(n, q)
    for name, qudits in steps:
        circuit.add_gate(name, *qudits)
    generators = flow_generators(circuit)
    detectors = [f for f in generators if not f.input.factors and not f.output.factors]
    for flow in detectors[:3]:
        circuit.add_gate("DETECTOR", expr=" + ".join(f"{v}*rec[{r}]" for r, v in sorted(flow.records.items())))
    observables = [detectors[i] for i in rng.permutation(len(detectors))[:int(rng.integers(0, 3))]]
    for flow in observables:
        circuit.add_gate("LOGICAL_OBSERVABLE", expr=" + ".join(f"{v}*rec[{r}]" for r, v in sorted(flow.records.items())))
    others = [f for f in generators if f.input.factors or f.output.factors]
    chosen = [others[i] for i in rng.permutation(len(others))[:int(rng.integers(0, 4))]]
    return steps, circuit, chosen


def _detector_flows(circuit):
    """The detectors and observables of a circuit as flows from and to the identity."""
    out = []
    for op in circuit.operations:
        if op.name in ("DETECTOR", "LOGICAL_OBSERVABLE") and op.params["expr"] != "0":
            out.append(Flow("I -> " + op.params["expr"], int(circuit.dimension)))
    return out


def _to_stim(stim, circuit, num_qudits):
    out = stim.Circuit()
    out.append("I", range(num_qudits))
    stim_name = {name: entry[0] for name, entry in GATES.items()}
    stim_name.update({"M": "M", "M_X": "MX", "RESET": "R"})
    records = observed = 0
    for op in circuit.operations:
        records += op.name in ("M", "M_X")
        if op.name in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            picks = [] if op.params["expr"] == "0" else Flow("I -> " + op.params["expr"]).records
            targets = [stim.target_rec(r - records if r >= 0 else r) for r in picks]
            if op.name == "DETECTOR":
                out.append("DETECTOR", targets)
            else:
                out.append("OBSERVABLE_INCLUDE", targets, observed)
                observed += 1
        else:
            qudits = [a for a in (op.qudit_index, op.target_index) if a is not None]
            out.append(stim_name[op.name], qudits)
    return out


def _stim_flow(stim, flow, n):
    paulis = []
    for pauli in (flow.input, flow.output):
        text = ["_"] * n
        for a, (x, z) in pauli.factors.items():
            text[a] = {(1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[x, z]
        paulis.append(stim.PauliString("".join(text)))
    return stim.Flow(input=paulis[0], output=paulis[1], included_observables=[],
                     measurements=sorted(flow.records))


def _layout(circuit):
    """Collapses, detectors and records of a Stim circuit, in order, and the records of each observable."""
    collapses, detectors, observables, records = [], [], {}, 0
    for instruction in circuit.flattened():
        targets = instruction.targets_copy()
        if instruction.name in ("M", "MX", "R", "RX"):
            for t in targets:
                collapses.append((instruction.name, t.value))
                records += instruction.name[0] == "M"
        elif instruction.name == "DETECTOR":
            detectors.append(tuple(sorted(records + t.value for t in targets)))
        elif instruction.name == "OBSERVABLE_INCLUDE":
            index = int(instruction.gate_args_copy()[0])
            observables[index] = observables.get(index, set()) ^ {records + t.value for t in targets}
    return collapses, detectors, observables


def test_equals_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(1)
    turned = flows_compared = 0
    for trial in range(1000):
        n = int(rng.integers(2, 5))
        _, circuit, flows = _random(rng, 2, n)
        ours, our_flows = time_reversed_for_flows(circuit, flows)
        theirs, their_flows = _to_stim(stim, circuit, n).time_reversed_for_flows([_stim_flow(stim, f, n) for f in flows])
        mine = _to_stim(stim, ours, n)
        where = (trial, str(_to_stim(stim, circuit, n)), str(mine), str(theirs))
        their_collapses, their_detectors, their_observables = _layout(theirs)
        my_collapses, my_detectors, my_observables = _layout(mine)
        # Stim writes a reset into the X basis as RX.
        their_collapses = [c for name, a in their_collapses for c in ([("R", a)] if name == "RX" else [(name, a)])]
        assert my_collapses == their_collapses, where
        assert sorted(my_detectors) == sorted(their_detectors), where
        assert my_observables == their_observables, where
        if flows:
            assert mine.has_all_flows([_stim_flow(stim, f, n) for f in our_flows], unsigned=True), where
            assert theirs.has_all_flows(their_flows, unsigned=True), where
        turned += any(c[0] == "R" for c in my_collapses)
        flows_compared += len(flows)
    assert turned > 250 and flows_compared > 500


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_reversed_flows_and_detectors_hold(q):
    rng = np.random.default_rng(q % 1000 + 1)
    for trial in range(150):
        n = int(rng.integers(2, 4))
        _, circuit, flows = _random(rng, q, n)
        keep = bool(trial % 3 == 0)
        out, back = time_reversed_for_flows(circuit, flows, dont_turn_measurements_into_resets=keep)
        if keep:
            assert sum(o.name in ("M", "M_X") for o in out.operations) == sum(
                o.name in ("M", "M_X", "RESET") for o in circuit.operations), trial
        assert [(f.input.factors, f.output.factors) for f in back] == [
            (f.output.factors, f.input.factors) for f in flows]
        assert has_all_flows(out, back + _detector_flows(out), unsigned=True), trial
        # Twice reversed, the flows hold on a circuit again.
        again, forth = time_reversed_for_flows(out, back)
        assert has_all_flows(again, forth + _detector_flows(again), unsigned=True), trial


@pytest.mark.parametrize("q", [2, 3])
def test_basic_reversals(q):
    def names(circuit):
        return [op.name for op in circuit.operations]

    reset = Circuit(1, q)
    reset.add_gate("RESET", 0)
    out, (flow,) = time_reversed_for_flows(reset, ["I -> Z0"])
    assert names(out) == ["M"] and flow == Flow("Z0 -> rec[0]", q)
    out, (flow,) = time_reversed_for_flows(out, [flow])
    assert names(out) == ["RESET"] and flow == Flow("I -> Z0", q)
    measure = Circuit(1, q)
    measure.add_gate("M_X", 0)
    out, (flow,) = time_reversed_for_flows(measure, [f"X0^{q - 1} -> rec[0]"])
    assert names(out) == ["RESET", "H"] and has_all_flows(out, [flow], unsigned=True)


def test_refusals():
    circuit = Circuit(1, 3)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match="RESET"):
        time_reversed_for_flows(circuit)
    circuit = Circuit(1, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", 0)
    with pytest.raises(ValueError, match="does not hold"):
        time_reversed_for_flows(circuit, ["Z0 -> Z0"])
    with pytest.raises(ValueError, match="does not hold"):
        time_reversed_for_flows(circuit, ["X0 -> X0"])
    with pytest.raises(ValueError, match="prime"):
        time_reversed_for_flows(Circuit(1, 9))


@pytest.mark.parametrize("q", [2, 5])
def test_noise_and_observables_keep_their_places(q):
    """The model of the reversed circuit has the same error probabilities and as many detectors."""
    circuit = Circuit(2, q)
    circuit.add_gate("RESET", [0, 1])
    circuit.add_gate("N1", 0, prob=0.01)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N2", 0, 1, prob=0.02)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    out, _ = time_reversed_for_flows(circuit)
    names = [op.name for op in out.operations]
    assert names.index("N2") < names.index("N1") and names[-2:] == ["DETECTOR", "LOGICAL_OBSERVABLE"]
    assert [op.params["prob"] for op in out.operations if op.name in ("N1", "N2")] == [0.02, 0.01]
