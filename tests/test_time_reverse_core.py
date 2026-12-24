"""`time_reversed_for_flows` on the circuit object against the way through Python, which a build without the extension takes."""

import copy
import pickle
import re

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, _backend, _time_reverse
from sdim._flows import Flow, flow_generators, has_all_flows, has_flow
from sdim._time_reverse import _reversed_in_python, _time_reversed, time_reversed_for_flows

from ._clifford_circuits import random_gates
from .test_error_index import _gates, flat_circuit, looped_circuit

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")

PRIMES = [2, 3, 5, 7, 2147483647]


class Named(Circuit):
    pass


def _calls(circuit):
    """What each instruction holds, with the types and the order of its parameters."""
    return [repr([(key, value) for key, value in vars(op).items() if key != "gate_data"]) for op in circuit.operations]


def _answer(reverse, *arguments):
    try:
        out, flows = reverse(*arguments)
    except ValueError as error:
        return str(error)
    return _calls(out), [(f, list(f.records.items()), f.input.phase, f.output.phase) for f in flows]


def assert_same(circuit, flows=(), keep=False):
    """Compares both ways, before and after the instructions of the circuit are made. Gives whether the extension answered."""
    flows = list(flows)
    native = _time_reversed(circuit, flows, keep)       # first, as a copy makes the instructions
    given = copy.deepcopy(circuit)
    python = _answer(_reversed_in_python, pickle.loads(pickle.dumps(circuit)), flows, keep)
    if native is None:
        assert _answer(lambda: time_reversed_for_flows(circuit, flows, dont_turn_measurements_into_resets=keep)) == python
        return False
    assert _answer(lambda: native) == python
    listed = _time_reversed(given, flows, keep)
    assert listed is not None and _answer(lambda: listed) == python
    return True


def _odd_noise(rng, circuit):
    """Noise whose parameters have another order, type or name than the usual ones."""
    a = int(rng.integers(circuit.num_qudits))
    for i in rng.permutation(5)[:2].tolist():
        if i == 0:
            circuit.add_gate("NOISE1", a, prob=0.25, noise_channel="f")
        elif i == 1:
            circuit.add_gate("N1", a, prob=0, noise_channel="p")
        elif i == 2:
            circuit.add_gate("n1", a, noise_channel="d", prob=1e-3)
        elif i == 3:
            circuit.add_gate("N1", a)
        elif circuit.num_qudits > 1:
            circuit.add_gate("NOISE2", a, (a + 1) % circuit.num_qudits, prob=0)


def free_circuit(rng, q):
    """Gates and collapses on any start, with some loops."""
    n = int(rng.integers(2, 7))
    out = Circuit(n, q)
    for _ in range(int(rng.integers(1, 5))):
        part = Circuit(n, q)
        _gates(rng, part, random_gates(rng, n, int(rng.integers(1, 6))), 0.2)
        for k in range(n):
            if rng.random() < 0.3:
                part.add_gate(str(rng.choice(["M", "M_X", "RESET", "MEASURE"])), k)
        if rng.random() < 0.3:
            _odd_noise(rng, part)
        if rng.random() < 0.5:
            part *= int(rng.choice([2, 7, 8, 9, 20, 45]))
        out += part
    return out


def _with_sums(rng, circuit):
    """Adds sums of records that hold, now and then one that doesn't. Gives some flows of the circuit."""
    q, generators = circuit.dimension, flow_generators(circuit)
    closed = [f for f in generators if not f.input.factors and not f.output.factors]
    for flow in closed[:6]:
        name = str(rng.choice(["DETECTOR", "D", "LOGICAL_OBSERVABLE"]))
        circuit.add_gate(name, expr=" + ".join(f"{v}*rec[{r}]" for r, v in flow.records.items()))
    if rng.random() < 0.1:
        circuit.add_gate("DETECTOR", expr=str(rng.choice(["0", "rec[-1]", "rec[-1] - rec[-2]"])))
    chosen = [generators[i] for i in rng.permutation(len(generators))[:int(rng.integers(0, 5))].tolist()]
    if chosen and rng.random() < 0.1:
        chosen[0] = Flow(dimension=q, input=chosen[0].output, output=chosen[0].input, records=chosen[0].records)
    return chosen


@pytest.mark.parametrize("make", [flat_circuit, looped_circuit, free_circuit])
@pytest.mark.parametrize("q", PRIMES)
def test_equals_python(q, make):
    rng = np.random.default_rng(q % 1000 + 17)
    answered = tried = 0
    while tried < (60 if q < 100 else 40):
        circuit = make(rng, q)
        if circuit.num_qudits * circuit.__dict__["operations"].__len__() > 6000:
            continue
        tried += 1
        flows = _with_sums(rng, circuit) if make is free_circuit else []
        answered += assert_same(circuit, flows, bool(tried % 3 == 0))
    assert answered > tried // 2


def test_not_prime():
    with pytest.raises(ValueError, match="prime"):
        time_reversed_for_flows(Circuit(1, 4))


@pytest.mark.parametrize("name,distance", [("surface_code:rotated_memory_z", 3), ("surface_code:unrotated_memory_x", 3),
                                           ("repetition_code:memory", 5), ("color_code:memory_xyz", 3)])
def test_stim_codes(name, distance):
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    for rounds in (3, 12):
        source = stim.Circuit.generated(name, distance=distance, rounds=rounds, after_clifford_depolarization=0.001,
                                        before_measure_flip_probability=0.002, after_reset_flip_probability=0.003)
        circuit = from_stim(str(source))
        assert assert_same(circuit)
        out, _ = time_reversed_for_flows(from_stim(str(source)))
        theirs = source.time_reversed_for_flows([])[0]
        assert (sum(op.name == "DETECTOR" for op in out.operations), sum(op.name in ("M", "M_X") for op in out.operations)) == (
            theirs.num_detectors, theirs.num_measurements)


@pytest.mark.parametrize("q", PRIMES)
def test_rounds_that_repeat_stay_a_loop(q):
    def circuit(rounds):
        body = Circuit(3, q)
        for name, qudits in (("H", [0]), ("P", [1]), ("CNOT", [1, 2]), ("CNOT_INV", [1, 2]), ("P_INV", [1]), ("TICK", [])):
            body.add_gate(name, *qudits)
        body.add_gate("N1", [0, 2], prob=0.1, noise_channel="d")
        body.add_gate("M_X", 1)
        inner = Circuit(3, q)
        inner.add_gate("X", 0)
        inner.add_gate("SWAP", 0, 2)
        body += inner * 30
        out = Circuit(3, q)
        out.add_gate("H", 1)
        out += body * rounds
        out.add_gate("Z", 2)
        return out

    for rounds in (1, 7, 8, 9, 10, 23, 64):
        for flow in flow_generators(circuit(rounds)):
            if len(flow.records) < 3:
                assert assert_same(circuit(rounds), [flow]), rounds
    # Both flows go through all rounds, and one names a record in the middle.
    long = 1_000_000
    records = Flow(dimension=q, input="X0", output="X0", records={}).input
    middle = Flow(dimension=q, input=records, output=records, records={long // 2: 1, long // 2 - 1: q - 1})
    if has_flow(circuit(long), middle, unsigned=True):
        out, back = time_reversed_for_flows(circuit(long), [middle])
        assert len(out.__dict__["operations"].rows) // 32 < 5000
        assert has_all_flows(out, back, unsigned=True)
    out, _ = time_reversed_for_flows(circuit(long))
    assert len(out.__dict__["operations"].rows) // 32 < 1000


def test_changed_instructions_and_subclasses():
    rng = np.random.default_rng(3)
    for trial in range(30):
        source = free_circuit(rng, 3)
        if len(source.operations) > 400:
            continue
        circuit = Named(source.num_qudits, 3)
        circuit += source
        assert_same(circuit)
        for op in circuit.operations:
            if op.name == "N1" and "prob" in op.params:
                op.params["prob"] = 0.125
        python = _answer(_reversed_in_python, circuit, [], False)
        assert _answer(time_reversed_for_flows, circuit) == python
        shared = circuit + circuit
        assert _answer(time_reversed_for_flows, shared) == _answer(_reversed_in_python, shared, [], False)


def test_the_parameters_of_the_reverse_are_its_own():
    circuit = Circuit(1, 3)
    circuit.add_gate("RESET", 0)
    circuit.add_gate("N1", 0, pauli_probs={(1, 0): 0.1})
    out, _ = time_reversed_for_flows(circuit)
    out.operations[0].params["pauli_probs"][1, 0] = 0.3
    assert circuit.operations[1].params["pauli_probs"] == {(1, 0): 0.1}


def test_the_reverse_can_be_changed_and_run():
    stim = pytest.importorskip("stim")
    from sdim import Program
    from sdim.stim_io import from_stim

    out, _ = time_reversed_for_flows(from_stim(str(stim.Circuit.generated("repetition_code:memory", distance=3, rounds=20))))
    detectors, observables = Program(out).sample_detectors(5)[:2]
    assert not np.any(detectors) and not np.any(observables)
    count = len(out.operations)
    out.add_gate("H", 0)
    out += out.copy()
    assert len(out.operations) == 2 * count + 2


def test_threads():
    rng = np.random.default_rng(8)
    circuit = looped_circuit(rng, 3)
    want = _answer(_reversed_in_python, pickle.loads(pickle.dumps(circuit)), [], False)
    with ThreadPoolExecutor(6) as pool:
        assert all(found == want for found in pool.map(lambda _: _answer(time_reversed_for_flows, circuit), range(24)))


def test_without_the_extension(monkeypatch):
    circuit = flat_circuit(np.random.default_rng(1), 3)
    want = _answer(time_reversed_for_flows, circuit)
    monkeypatch.setattr(_time_reverse._backend, "_native", lambda: None)
    assert _answer(time_reversed_for_flows, circuit) == want


@pytest.mark.parametrize("q, text", [(2, "rec[-1] + rec[-1]"), (2, "2*rec[-1]"), (2, "0*rec[-1]"), (3, "rec[-1] + 2*rec[-1]"),
                                     (3, "rec[-1] + rec[-1]"), (3, "rec[-2] + rec[-1] + 2*rec[-1]"),
                                     (2147483647, "rec[-1] + 2147483646*rec[-1]")])
@pytest.mark.parametrize("gate", ["M", "M_X"])
def test_a_record_that_a_detector_names_twice(q, text, gate):
    """A record that cancels is still named, so its measurement becomes a reset, and no detector needs it afterwards."""
    circuit = Circuit(2, q)
    circuit.add_gate("RESET", [0, 1])
    if gate == "M_X":
        circuit.add_gate("H", [0, 1])
    circuit.add_gate(gate, [0, 1])
    circuit.add_gate("DETECTOR", expr=text)
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    for keep in (False, True):
        # Python answers for a sum that writes a coefficient 0.
        assert assert_same(circuit, keep=keep) == (text != "0*rec[-1]")


@pytest.mark.parametrize("q", [2, 3])
def test_canceled_records_in_loops(q):
    rng = np.random.default_rng(q)
    answered = 0
    for _ in range(150):
        circuit = Circuit(2, q)
        circuit.add_gate("RESET", [0, 1])
        circuit.add_gate("M", [0, 1])
        body = Circuit(2, q)
        for _ in range(rng.integers(1, 5)):
            body.add_gate(["M", "RESET", "M"][rng.integers(3)], int(rng.integers(2)))
        for _ in range(rng.integers(3)):
            k = int(rng.integers(1, 3))
            other = int(rng.integers(1, 3))
            texts = [f"rec[-{k}] + {q - 1}*rec[-{k}]", f"rec[-{k}] + {q - 1}*rec[-{k}] + rec[-{other}]", f"rec[-{k}]"]
            body.add_gate("DETECTOR", expr=texts[rng.integers(3)])
        circuit += body * int(rng.choice([1, 3, 12]))
        if rng.random() < 0.5:
            circuit.add_gate("DETECTOR", expr=f"rec[-1] + {q - 1}*rec[-1]")
        answered += assert_same(circuit)
    assert answered > 100


@pytest.mark.parametrize("layers", [0, 2])
@pytest.mark.parametrize("sums", [["-1 -1"], ["-2 -2"], ["-1 -1", "-1"], ["-1 -1", "-2"], ["-2 -2", "-1 -2"], ["-1 -1 -1"],
                                  ["-1 -1", "-1 -1"], ["-1 -1 -2 -2"], ["-1 -2 -2"]])
def test_canceled_records_as_in_stim(sums, layers):
    """The gates and the records that detectors need are those of Stim, which leaves out empty detectors."""
    stim = pytest.importorskip("stim")
    text = "R 0 1\n" + "H 0 1\n" * layers + "M 0 1\n"
    for s in sums:
        text += "DETECTOR " + " ".join(f"rec[{k}]" for k in s.split()) + "\n"
    circuit = Circuit(2, 2)
    circuit.add_gate("RESET", [0, 1])
    for _ in range(layers):
        circuit.add_gate("H", [0, 1])
    circuit.add_gate("M", [0, 1])
    for s in sums:
        circuit.add_gate("DETECTOR", expr=" + ".join(f"rec[{k}]" for k in s.split()))
    want = stim.Circuit(text).time_reversed_for_flows([])[0]
    for reverse in (lambda: time_reversed_for_flows(circuit), lambda: _reversed_in_python(circuit, [], False)):
        assert _by_qudit(reverse()[0]) == _by_qudit_of_stim(want)


def _placed(steps, sums, records):
    """The gates of each qudit in order, and the places of the measurements that each detector needs."""
    gates = {}
    for name, a in steps:
        gates.setdefault(a, []).append(name)
    return gates, [sorted(records[k] for k in needed) for needed in sums if needed]


def _by_qudit(circuit):
    steps, sums, records, count = [], [], [], {}
    for op in circuit.operations:
        if op.name == "DETECTOR":
            sums.append([int(k) for k in re.findall(r"rec\[(-\d+)\]", op.params["expr"])])
            continue
        steps.append((op.name.replace("RESET", "R").replace("H_INV", "H"), op.qudit_index))
        count[op.qudit_index] = count.get(op.qudit_index, 0) + 1
        if op.name == "M":
            records.append((op.qudit_index, count[op.qudit_index]))
    return _placed(steps, sums, records)


def _by_qudit_of_stim(circuit):
    steps, sums, records, count = [], [], [], {}
    for op in circuit.flattened():
        if op.name == "DETECTOR":
            sums.append([records[t.value] for t in op.targets_copy()])
            continue
        for t in op.targets_copy():
            steps.append((op.name, t.value))
            count[t.value] = count.get(t.value, 0) + 1
            if op.name == "M":
                records.append((t.value, count[t.value]))
    gates, _ = _placed(steps, [], records)
    return gates, [sorted(needed) for needed in sums if needed]
