"""The rules of docs/design/frame-events.md: the plain Python reference of the draws, forwards, backwards and against exact laws."""

import itertools
import random

import numpy as np
import pytest
from ._frame_reference import Frame, blocks, source, value_words
from ._law import chi_square_test, circuit_law

from sdim import Circuit
from sdim import _frame_draws as rules
from sdim._poisson_rates import RATE_BITS

LARGE = 2147483629
DIMENSIONS = (2, 3, 4, 5, 6, 9, LARGE)


def full_mixing(q, r):
    return 1 - 1 / q ** r


def noise_gates(q):
    """One gate of every form in the note, as (gate, params), with both sides of full mixing."""
    gates = []
    for channel, r in (("f", 1), ("p", 1), ("d", 2)):
        top = full_mixing(q, r)
        gates += [("N1", {"noise_channel": channel, "prob": p}) for p in (0.02, 0.3, top, (1 + top) / 2, 1.0) if p <= 1]
    top = full_mixing(q, 4)
    gates += [("N2", {"prob": p}) for p in (0.05, top, (1 + top) / 2, 1.0) if p <= 1]
    gates += [("N1", {"pauli_probs": {"X": 0.1, "Z": 0.05}}), ("N1", {"pauli_probs": {"X": 0.75, "XZ": 0.25}}),
              ("N1", {"pauli_probs": {"X*": 0.1, "X*Z*": 0.05, "Z*": 0.2}}),
              ("N2", {"pauli_probs": {"X,Z": 0.1, "I,XZ": 0.2}}), ("N2", {"pauli_probs": {"X*,Z*": 0.3, "I,X*Z*": 0.1}})]
    if q < 4:
        weights = np.random.default_rng(5).random(q ** 4)
        weights[0] *= 20
        gates.append(("N2", {"prob_dist": list(weights / weights.sum())}))
    return gates


def random_circuit(q, seed, n=4, length=40, detectors=5):
    """Random gates, measurements, resets and noise of every form. Its detectors can be random without noise."""
    rng = random.Random(seed)
    circuit = Circuit(n, q)
    noise = noise_gates(q)
    measured = 0
    for _ in range(length):
        a, b = rng.sample(range(n), 2)
        kind = rng.random()
        if kind < 0.2:
            circuit.add_gate(rng.choice(("H", "H_INV", "P", "P_INV")), a)
        elif kind < 0.5:
            circuit.add_gate(rng.choice(("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")), a, b)
        elif kind < 0.55 and q > 2:
            circuit.add_gate("MUL", a, a=q - 1)
        elif kind < 0.75:
            gate, params = rng.choice(noise)
            circuit.add_gate(gate, a, *([b] if gate == "N2" else []), **params)
        else:
            gate = rng.choice(("M", "M_X", "RESET"))
            circuit.add_gate(gate, a)
            measured += gate != "RESET"
    for a in range(n):
        circuit.add_gate("M", a)
    measured += n
    for k in range(detectors):
        terms = [(rng.randrange(1, min(q, 1000)), r) for r in rng.sample(range(measured), min(3, measured))]
        # Some name a record again, with any factor, with the same one up to q times, or with the one that takes it out.
        factor, record = rng.choice(terms)
        terms += [(factor, record)] * rng.choice((0, 0, 1, 2, min(q, 20) - 1)) + [(rng.randrange(1, min(q, 1000)), record)] * rng.choice((0, 0, 1))
        terms += [(q - factor, record)] * rng.choice((0, 0, 1))
        rng.shuffle(terms)
        terms = [f"{v}*rec[{r}]" for v, r in terms]
        circuit.add_gate("DETECTOR" if k else "LOGICAL_OBSERVABLE", expr=" + ".join(terms))
    return circuit


@pytest.mark.parametrize("q", DIMENSIONS)
def test_forward_and_backward_give_the_same_rows(q):
    seen, random_ones = set(), 0
    for seed in range(12):
        frame = Frame(random_circuit(q, seed))
        first, shots = ((0, 1), (0, 65), (63, 2), (100, 64))[seed % 4]
        _, rows = frame.forward(seed, first, shots)
        assert rows == frame.backward(seed, first, shots)
        assert len(rows) == shots
        seen |= {(s.form, s.rate is None) for s in frame.sources}
        random_ones += any(columns for columns in frame.responses()[1].values())
    # Every form, and detectors that are random without noise.
    assert random_ones
    forms = {rules.FLIP, rules.PHASE, rules.ONE, rules.TWO, rules.FIRST + 1, rules.FIRST + 2, rules.FIRST + 3}
    if full_mixing(q, 4) < 1:
        forms.add(rules.FIRST + 5)      # at large q no binary64 number is above full mixing for N2
    assert {form for form, _ in seen} >= forms
    assert {every for _, every in seen} == {False, True}


@pytest.mark.parametrize("q", (2, 3, 5))
def test_each_channel_has_its_law(q):
    """Every form of noise gate, read out through one X and one Z part of each qudit where its law is small enough."""
    failures = []
    for gate, params in noise_gates(q):
        two = gate == "N2"
        circuit = Circuit(4, q)
        # Bell pairs keep both parts of the Pauli on qudit 0, and of the one on qudit 1.
        for a in range(1 + two):
            circuit.add_gate("H", a)
            circuit.add_gate("CNOT", a, 2 + a)
        circuit.add_gate(gate, 0, *([1] if two else []), **params)
        for a in range(1 + two):
            circuit.add_gate("CNOT_INV", a, 2 + a)
            circuit.add_gate("H_INV", a)
            circuit.add_gates("M", [a, 2 + a])
        records = range(4 if two else 2)
        for r in records:
            circuit.add_gate("DETECTOR", expr=f"rec[{r}]")
        frame = Frame(circuit)
        rows = np.array(frame.backward(7, 0, 6000))
        law = circuit_law(circuit)
        result = chi_square_test(rows, np.zeros((6000, 0), dtype=np.int64), law)
        failures += [(gate, params, result)] if not getattr(result, "passed", result) else []
    assert not failures


def test_blocks_can_be_computed_from_the_counts_of_a_loop():
    """The block and the place of a source follow from its number in its form and class."""
    q = 3
    circuit = Circuit(2, q)
    for k in range(3000):
        circuit.add_gate("N1", k % 2, noise_channel="d", prob=0.2 if k % 3 else 0.21)
        circuit.add_gate("N1", k % 2, noise_channel="f", prob=0.001)
    frame = Frame(circuit)
    shots, parts = blocks(frame.sources, q)
    assert shots == 64
    for form, group in itertools.groupby(parts, key=lambda part: part[0][0].form):
        group = list(group)
        sources = [s for s in frame.sources if s.form == form]
        size = rules.block_sources(max(s.rate for s in sources), shots, RATE_BITS)
        assert all(part[0][0] is sources[size * k] for k, part in enumerate(group))
        assert all(len(part) * largest * shots <= rules.MAX_BLOCK_EVENTS << RATE_BITS for part, largest in group)
    assert len(parts) > 2


@pytest.mark.parametrize("q", DIMENSIONS)
def test_sources_that_cannot_fire_are_left_out(q):
    circuit = Circuit(2, q)
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.0)
    circuit.add_gate("N2", 0, 1, prob=0.0)
    assert [source(k, op, q) for k, op in enumerate(circuit.operations)] == [None, None]
    assert blocks([], q) == (1024, [])


def test_value_words_of_a_uniform_pauli_follow_the_digits():
    circuit = Circuit(2, LARGE)
    circuit.add_gate("N2", 0, 1, prob=0.1)
    circuit.add_gate("N1", 0, prob=0.1)
    assert [value_words(source(k, op, LARGE), LARGE) for k, op in enumerate(circuit.operations)] == [4, 2]
