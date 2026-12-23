"""The flip simulator, against Stim at q = 2, and against the tableau and the exact noise laws at q > 2."""

from itertools import product

import copy
import pickle

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim._flip_simulator import FlipSimulator

from ._clifford_circuits import GATES, random_gates

LETTERS = {(1, 0): 1, (1, 1): 2, (0, 1): 3}
INVERSE = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X", "Z": "Z_INV",
           "Z_INV": "Z", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV", "CZ_INV": "CZ", "SWAP": "SWAP"}


def _both(rng, stim, n):
    """The same circuit for sdim and Stim, whose noise always fires."""
    ours, theirs = Circuit(n, 2), stim.Circuit()
    theirs.append("I", range(n))
    records = 0
    for _ in range(int(rng.integers(1, 5))):
        for name, qudits in random_gates(rng, n, int(rng.integers(1, 8))):
            ours.add_gate(name, *qudits)
            theirs.append(GATES[name][0], qudits)
            if rng.random() < 0.25:
                a = int(rng.integers(n))
                channel, stim_name = [("f", "X_ERROR"), ("p", "Z_ERROR")][int(rng.integers(2))]
                ours.add_gate("N1", a, prob=1.0, noise_channel=channel)
                theirs.append(stim_name, [a], 1.0)
        for a in range(n):
            if rng.random() < 0.4:
                name, stim_name = [("M", "M"), ("M_X", "MX"), ("RESET", "R")][int(rng.integers(3))]
                ours.add_gate(name, a)
                theirs.append(stim_name, [a])
                records += name != "RESET"
        if records:
            picks = rng.choice(records, int(rng.integers(1, min(records, 3) + 1)), replace=False) - records
            ours.add_gate("DETECTOR", expr=" + ".join(f"rec[{r}]" for r in picks))
            theirs.append("DETECTOR", [stim.target_rec(int(r)) for r in picks])
    return ours, theirs


def test_equals_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(1)
    for trial in range(1000):
        n = int(rng.integers(2, 6))
        ours, theirs = _both(rng, stim, n)
        a = FlipSimulator(batch_size=3, disable_stabilizer_randomization=True, num_qubits=n)
        b = stim.FlipSimulator(batch_size=3, disable_stabilizer_randomization=True, num_qubits=n)
        # A second run goes on from the state of the first, and its detectors see only its own records.
        for _ in range(2):
            a.do(ours)
            b.do(theirs)
        assert (a.num_measurements, a.num_detectors) == (b.num_measurements, b.num_detectors), trial
        np.testing.assert_array_equal(a.get_measurement_flips(), b.get_measurement_flips())
        np.testing.assert_array_equal(a.get_detector_flips(), b.get_detector_flips())
        for mine, other in zip(a.peek_pauli_flips(), b.peek_pauli_flips()):
            assert {k: LETTERS[v] for k, v in mine.factors.items()} == {k: other[k] for k in range(n) if other[k]}, trial


@pytest.mark.parametrize("q", [3, 5, 65537, 2147483629])
def test_flips_are_the_shifts_of_the_tableau(q):
    """Noise that always applies one Pauli shifts each result by the tableau's change."""
    rng = np.random.default_rng(q % 1000)
    for _ in range(60):
        n = int(rng.integers(2, 4))
        block = random_gates(rng, n, int(rng.integers(1, 10)))
        noisy, clean, powers = Circuit(n, q), Circuit(n, q), []
        for name, qudits in block + [(INVERSE[name], qudits) for name, qudits in block[::-1]]:
            noisy.add_gate(name, *qudits)
            clean.add_gate(name, *qudits)
            if rng.random() < 0.3:
                a, x, z = int(rng.integers(n)), int(rng.integers(1, 3)), int(rng.integers(0, 3))
                noisy.add_gate("N1", a, pauli_probs={(x, z): 1.0})
                for gate, count in (("X", x), ("Z", z)):
                    for _ in range(count):
                        clean.add_gate(gate, a)
        for circuit in (noisy, clean):
            circuit.add_gate("M", list(range(n)))
        sim = FlipSimulator(batch_size=2, disable_stabilizer_randomization=True, dimension=q, seed=1)
        sim.do(noisy)
        expected = [r.measurement_value for r in Program(clean).simulate()]
        assert sim.get_measurement_flips(instance_index=1).tolist() == expected


def _law(q, two, **params):
    """{(x1, z1, ...): probability} of one noise gate, from its description."""
    size = 4 if two else 2
    out = {}
    if "pauli_probs" in params:
        for key, p in params["pauli_probs"].items():
            stars = [i for i, v in enumerate(key) if v == "*"]
            for values in product(range(1, q), repeat=len(stars)):
                pauli = list(key)
                for i, v in zip(stars, values):
                    pauli[i] = v
                out[tuple(pauli)] = out.get(tuple(pauli), 0) + p / (q - 1) ** len(stars)
    else:
        channel = params.get("noise_channel", "d")
        support = [u for u in product(range(q), repeat=size) if any(u) and (channel != "f" or not u[1])
                   and (channel != "p" or not u[0])]
        out = {u: params["prob"] / len(support) for u in support}
    out[(0,) * size] = 1 - sum(out.values())
    return out


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("two, params", [
    (False, {"noise_channel": "f", "prob": 0.3}), (False, {"noise_channel": "p", "prob": 0.3}),
    (False, {"noise_channel": "d", "prob": 0.4}), (True, {"prob": 0.5}),
    (False, {"pauli_probs": {(1, 0): 0.1, (1, 1): 0.25}}),
    (False, {"pauli_probs": {("*", 0): 0.1, (0, "*"): 0.2, ("*", "*"): 0.05}}),
    (True, {"pauli_probs": {(1, 0, 0, 1): 0.2, (0, 1, 1, 0): 0.1}}),
    (False, {"noise_channel": "d", "prob": 0.001}),
])
def test_noise_has_the_law_of_the_gate(q, two, params):
    shots = 200_000
    circuit = Circuit(2, q)
    circuit.add_gate("N2" if two else "N1", *((0, 1) if two else (0,)), **params)
    sim = FlipSimulator(batch_size=shots, disable_stabilizer_randomization=True, dimension=q, seed=5)
    sim.do(circuit)
    x, z = sim._bits(sim._x).astype(np.int64), sim._bits(sim._z).astype(np.int64)
    columns = [x[0], z[0]] + ([x[1], z[1]] if two else [])
    codes = sum(c * q ** i for i, c in enumerate(columns[::-1]))
    counts = np.bincount(codes, minlength=q ** len(columns))
    law = _law(q, two, **params)
    for code, u in enumerate(product(range(q), repeat=len(columns))):
        p = law.get(u, 0)
        assert abs(counts[code] - shots * p) <= 5 * np.sqrt(shots * p * (1 - p)) + 0.5, (u, counts[code], shots * p)


@pytest.mark.parametrize("q", [2, 3, 7])
def test_stabilizer_randomization(q):
    """Results that are random stay random, and detectors of fixed combinations stay zero."""
    circuit = Circuit(2, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-2] - rec[-1]")
    sim = FlipSimulator(batch_size=70_000, dimension=q, seed=2)
    sim.do(circuit)
    flips = sim.get_measurement_flips().astype(np.int64)
    assert not sim.get_detector_flips().any()
    counts = np.bincount(flips[0], minlength=q)
    assert np.all(np.abs(counts - 70_000 / q) < 5 * np.sqrt(70_000 / q))
    reset = Circuit(2, q)
    reset.add_gate("RESET", [0, 1])
    reset.add_gate("M", [0, 1])
    sim.do(reset)
    assert not sim.get_measurement_flips()[2:].any()


@pytest.mark.parametrize("q", [2, 5])
def test_errors_by_hand_copies_and_refusals(q):
    sim = FlipSimulator(batch_size=70, disable_stabilizer_randomization=True, num_qubits=2, dimension=q, seed=1)
    sim.set_pauli_flip("Y", qubit_index=2, instance_index=-1)
    mask = np.zeros((2, 70), np.bool_)
    mask[1, ::2] = True
    sim.broadcast_pauli_errors(pauli="X", mask=mask)
    sim.broadcast_pauli_errors(pauli=3, mask=mask)
    assert sim.num_qubits == 3
    assert sim.peek_pauli_flips(instance_index=69).factors == {2: (1, 1)}
    assert sim.peek_pauli_flips(instance_index=0).factors == {1: (1, 1)}
    assert sim.peek_pauli_flips(instance_index=1).factors == {}
    sim.broadcast_pauli_errors(pauli="X", mask=mask, p=0)
    other = sim.copy()
    other.set_pauli_flip("I", qubit_index=2, instance_index=69)
    assert sim.peek_pauli_flips(instance_index=69).factors and not other.peek_pauli_flips(instance_index=69).factors
    sim.append_measurement_flips(np.ones((2, 70), int))
    assert sim.num_measurements == 2 and sim.get_measurement_flips(record_index=-1).all()
    sim.clear()
    assert (sim.num_qubits, sim.num_measurements) == (0, 0)
    with pytest.raises(ValueError, match="dimension"):
        sim.do(Circuit(1, 3))
    with pytest.raises(ValueError, match="prime"):
        FlipSimulator(batch_size=1, dimension=4)
    with pytest.raises(ValueError, match="mask"):
        sim.broadcast_pauli_errors(pauli="X", mask=np.zeros((1, 3), np.bool_))


@pytest.mark.parametrize("q", [2, 5])
def test_detector_expressions_of_every_kind(q):
    """Plain sums are read directly; other linear expressions are evaluated.  Records reach back into earlier runs."""
    first = Circuit(2, q)
    first.add_gate("N1", [0, 1], noise_channel="f", prob=0.5)
    first.add_gate("M", [0, 1])
    second = Circuit(2, q)
    second.add_gate("M", [0, 1])
    for expr in ("rec[-1] - 2*rec[-3]", "-rec[0] + rec[1]", "(rec[-1] + rec[-4]) * 3", "2 * (rec[-2])"):
        second.add_gate("DETECTOR", expr=expr)
    second.add_gate("LOGICAL_OBSERVABLE", expr="rec[-4] + rec[-4]")
    sim = FlipSimulator(batch_size=130, dimension=q, seed=3, num_qubits=2)
    sim.do(first)
    sim.do(second)
    r = sim.get_measurement_flips().astype(np.int64)
    expected = np.array([r[3] - 2 * r[1], -r[0] + r[1], (r[3] + r[0]) * 3, 2 * r[2]]) % q
    np.testing.assert_array_equal(sim.get_detector_flips().astype(np.int64), expected)
    np.testing.assert_array_equal(sim.get_observable_flips().astype(np.int64), [2 * r[0] % q])


def test_what_is_kept_of_a_circuit():
    circuit = Circuit(2, 3)
    circuit.add_gate("N1", 0, prob=1.0, noise_channel="f")
    circuit.add_gate("M", 0)

    def flips(c):
        simulator = FlipSimulator(batch_size=8, num_qubits=c.num_qudits, dimension=3, seed=1)
        simulator.do(c)
        return simulator.get_measurement_flips()

    assert flips(circuit).shape == (1, 8)
    for other in (copy.deepcopy(circuit), pickle.loads(pickle.dumps(circuit))):
        assert flips(other).shape == (1, 8)
    # The circuit grows after a run, and a read of its operations lets them change in place.
    circuit.add_gate("M", 1)
    assert flips(circuit).shape == (2, 8)
    del circuit.operations[1]
    assert flips(circuit).shape == (1, 8)


@pytest.mark.parametrize("q", [2, 3, 5, 257])
def test_law_of_one_and_two_qudit_noise(q):
    circuit = Circuit(2, q)
    circuit.add_gate("N1", 0, prob=0.3, noise_channel="d")
    circuit.add_gate("M", 0)
    circuit.add_gate("RESET", 0)
    circuit.add_gate("N2", 0, 1, prob=0.4)
    circuit.add_gate("M", [0, 1])
    shots = 200_000
    simulator = FlipSimulator(batch_size=shots, num_qubits=2, dimension=q, seed=5)
    simulator.do(circuit)
    records = simulator.get_measurement_flips().astype(np.int64)
    # Uniform over the Paulis that are not the identity: q of the q^2 - 1 faults shift a record by v != 0.
    one = 0.3 * q / (q * q - 1)
    # Of the q^4 - 1 faults on two qudits, q^3 shift one record by v.
    two = 0.4 * q**3 / (q**4 - 1)
    for row, rate in zip(records, (one, two, two)):
        for v in {1, q - 1}:
            assert abs(np.mean(row == v) - rate) < 6 * np.sqrt(rate / shots) + 1e-9, (q, v)
