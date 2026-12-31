"""`has_fixed_detectors` of the extension says whether a circuit has a detector error model, without making it."""
import random
import time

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


@pytest.mark.parametrize("q", (2, 3, 5, 257, 65537))
@pytest.mark.parametrize("pair", ("rec[-1]", "rec[-1] rec[-2]"))
def test_repeated_measurements(q, pair):
    chain = f"M 0\nREPEAT 128 {{\nM 0\nDETECTOR {pair}\n}}\n"
    assert fixed(from_stim(chain, q))
    # A random first outcome cancels from adjacent sums only in characteristic two.
    assert fixed(from_stim("H 0\n" + chain, q)) == (q == 2 and pair == "rec[-1] rec[-2]")


@pytest.mark.parametrize("middle", ("H 0", "MX 0", "H 1\nCX 1 0", "H 1\nSWAP 0 1"))
def test_repeated_measurements_recheck_after_change(middle):
    assert not fixed(from_stim(f"M 0\n{middle}\nM 0\nDETECTOR rec[-1]\n"))


def test_middle_measurement_breaks_the_two_hadamards():
    # Without the middle check, both Hadamards cancel during the walk.
    assert not fixed(from_stim("H 0\nM 0\nH 0\nM 0\nDETECTOR rec[-1]\n"))


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("gate", ("CX 0 1", "SWAP 0 1", "CX 1 0"))
def test_a_gate_invalidates_the_last_measurement_on_each_qudit(q, gate):
    # Walking back, the final measurement sets the cache on qudit 1. The gate
    # then puts a noncommuting term there. Only the first measurement catches it.
    if gate == "CX 1 0":
        circuit = from_stim(f"MX 1\n{gate}\nM 0\nDETECTOR rec[-1]\nMX 1\n", q)
    else:
        circuit = from_stim(f"H 0 1\nM 1\n{gate}\nMX 0\nDETECTOR rec[-1]\nM 1\n", q)
    assert not has_model(circuit)
    assert not fixed(circuit)


@pytest.mark.parametrize("gate", ("R 0", "MR 0"))
def test_a_reset_separates_repeated_measurements(gate):
    circuit = from_stim(f"H 0\nM 0\n{gate}\nM 0\nDETECTOR rec[-1]\n", 3)
    assert has_model(circuit) and fixed(circuit)


@pytest.mark.parametrize("q", (3, 5, 257))
@pytest.mark.parametrize("cancel", (True, False))
def test_cancellation_at_the_first_target_of_a_merged_suffix(q, cancel):
    circuit = Circuit(1, q)
    circuit.add_gate("H", 0)
    for _ in range(3):
        circuit.add_gate("M", 0)
    # The last record contributes to targets 3, 2 and 0. The middle one
    # keeps 3, meets 2 and inserts 1. Only the sum at 2 can be random.
    for expr in (f"rec[-1] + {q - 1}*rec[-3]", f"rec[-2] + {q - 1}*rec[-3]",
                 f"rec[-1] + {q - 1 if cancel else 1}*rec[-2]", f"rec[-1] + rec[-1] + {q - 2}*rec[-3]"):
        circuit.add_gate("DETECTOR", expr=expr)
    assert has_model(circuit) == cancel
    assert fixed(circuit) == cancel


# Rounds without a reset, so that the detectors of all rounds stay on the measured qudits. At q > 2 their sums don't cancel.
ROUNDS = ("M 0\nDETECTOR rec[-1] rec[-2]", "M 0 1\nDETECTOR rec[-1] rec[-3]\nDETECTOR rec[-2] rec[-4]", "M 0\nDETECTOR rec[-1] rec[-3]",
          "M 0\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-1] rec[-2]", "M 0\nH 1\nDETECTOR rec[-1] rec[-2]",
          "M 1\nMX 2\nDETECTOR rec[-1] rec[-3]\nDETECTOR rec[-2] rec[-4]")


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("body", ROUNDS)
def test_rounds_without_a_reset(q, body):
    for start in ("", "H 0\n", "H 2\n", "CX 0 1\n", "H 0\nCX 0 1\n"):
        circuit = from_stim(f"{start}M 0 1 0 1\nREPEAT 9 {{\n{body}\n}}\n", q)
        assert fixed(circuit) == has_model(circuit), (start, body)


@pytest.mark.parametrize("body", ROUNDS[:-1])
def test_rounds_without_a_reset_take_linear_time(body):
    circuit = from_stim(f"M 0 1 0 1\nREPEAT 200000 {{\n{body}\n}}\n", 3)
    start = time.perf_counter()
    assert fixed(circuit)
    assert time.perf_counter() - start < 5      # half a minute or more if each round looks at the rounds after it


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
