"""`has_fixed_detectors` of the extension says whether a circuit has a detector error model, without making it."""
import random

import pytest

from sdim import Circuit, _backend
from sdim._circuit_object import held_core
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None, reason="needs the extension")
TWO = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")
GATES = ("H", "H_INV", "P", "P_INV", *TWO, "MUL", "M", "M", "M", "M_X", "M_X", "RESET", "N1", "X", "Z")


def fixed(circuit) -> bool:
    return native.has_fixed_detectors(held_core(circuit)[0])


def has_model(circuit) -> bool:
    try:
        DetectorErrorModel.from_circuit(circuit)
    except ValueError:
        return False
    return True


def random_circuit(q: int, rng) -> Circuit:
    n = rng.randint(1, 4)
    circuit, records = Circuit(n, q), 0
    for _ in range(rng.randint(1, 14)):
        gate, a = rng.choice(GATES), rng.randrange(n)
        if gate in TWO:
            if n > 1:
                circuit.add_gate(gate, *rng.sample(range(n), 2))
        elif gate == "MUL":
            circuit.add_gate(gate, a, a=rng.randrange(1, q))
        elif gate == "N1":
            circuit.add_gate(gate, a, noise_channel="d", prob=0.1)
        else:
            circuit.add_gate(gate, a)
            records += gate in ("M", "M_X")
        if records and rng.random() < 0.5:
            terms = [f"{rng.choice((1, 1, q - 1, rng.randrange(1, q)))}*rec[-{rng.randint(1, min(records, 3))}]"
                     for _ in range(rng.randint(1, 3))]
            circuit.add_gate(rng.choice(("DETECTOR", "LOGICAL_OBSERVABLE")), expr=" + ".join(terms))
    return circuit


@pytest.mark.parametrize("q", (2, 3, 5, 257, 65537))
def test_it_agrees_with_the_error_model(q):
    rng = random.Random(q)
    found = [0, 0]
    for _ in range(600):
        circuit = random_circuit(q, rng)
        want = has_model(circuit)
        assert fixed(circuit) == want, circuit
        found[want] += 1
    assert min(found) > 100


@pytest.mark.parametrize("q", (2, 3))
def test_loops(q):
    rounds = "R 0 1\nREPEAT 49 {\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nMR 1\nDETECTOR rec[-1]\n}\nM 0\n"
    assert fixed(from_stim(rounds, q))
    assert not fixed(from_stim("H 0\n" + rounds[6:].replace("DETECTOR", "OBSERVABLE_INCLUDE(1)"), q))


def test_what_it_leaves_to_the_error_model():
    for text in ("DEPOLARIZE1(0.75) 0\n", "PAULI_CHANNEL_1(0.1, 0.2, 0.3) 0\n"):
        assert not fixed(from_stim(text + "M 0\nDETECTOR rec[-1]\n"))
    circuit = Circuit(1, 3)
    circuit.add_gate("N1", 0, noise_channel="d", prob=0.95)     # above full mixing
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    assert not fixed(circuit) and not has_model(circuit)
    circuit = Circuit(1, 3)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1] + 1")
    assert not fixed(circuit) and not has_model(circuit)
