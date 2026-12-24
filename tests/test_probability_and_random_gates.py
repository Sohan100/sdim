"""sdim._outcome_probability against projectors made in this file, and sdim._random_gates against circuits."""
import numpy as np
import pytest

from sdim._clifford_tableau import CliffordTableau
from sdim._outcome_probability import joint_probability, outcome_probabilities
from sdim._pauli_string import PauliString
from sdim._random_gates import BLOCK_GATES, RandomGates


def matrix(string):
    q = string.dimension
    k = np.arange(q)
    made = np.ones((1, 1)) * np.exp(2j * np.pi * int(string.phase) / (4 if q == 2 else q))
    for x, z in zip(string.x.tolist(), string.z.tolist()):
        one = np.zeros((q, q), dtype=complex)
        one[(k + x) % q, k] = np.exp(2j * np.pi * z * k / q)
        made = np.kron(made, one)
    return made


def projector(string, value):
    q = string.dimension
    step = np.exp(-2j * np.pi * value / q) * matrix(string)
    return sum(np.linalg.matrix_power(step, k) for k in range(q)) / q


@pytest.mark.parametrize("q,n", [(2, 1), (2, 3), (3, 1), (3, 2), (5, 2)])
def test_probabilities_are_those_of_projectors(q, n):
    rng = np.random.default_rng(q * 10 + n)
    for _ in range(20):
        state = CliffordTableau.random(n, q, rng=rng)
        rho = np.eye(q ** n)
        for k in range(n):
            rho = projector(state.z_output(k), 0) @ rho
        strings = PauliString.random(n, q, (4,), rng=rng)
        if rng.integers(2):
            strings = state.zs ** rng.integers(q, size=n)
        values = rng.integers(q, size=strings.shape[0])
        expected = [np.trace(projector(strings.row(k), v) @ rho).real for k, v in enumerate(values)]
        for given in (state, state.to_state()):
            assert np.allclose(outcome_probabilities(given, strings, values), expected)
        kept = rho
        for k, v in enumerate(values):
            p = projector(strings.row(k), v)
            kept = p @ kept @ p
        assert np.isclose(joint_probability(state, strings, values), np.trace(kept).real)
        assert np.isclose(joint_probability(state.to_state(), strings.row(0), values[0]), expected[0])
        assert CliffordTableau.from_state(state.to_state()) == state


def test_probability_refusals():
    state = CliffordTableau(2, 2)
    for bad in (lambda: outcome_probabilities(state, PauliString.from_text("iZ_")),
                lambda: outcome_probabilities(state, PauliString.from_text("Z_"), 2),
                lambda: joint_probability(state, PauliString.from_text("-iZ_"))):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.parametrize("q", (2, 3, 2147483629))
@pytest.mark.parametrize("n", (1, 4, 70))
def test_random_gates_are_those_of_their_circuit(q, n):
    gates = RandomGates(n, 300, q, seed=7)
    listed = list(gates)
    assert len(listed) == 300 == len(gates) and listed == list(RandomGates(n, 300, q, seed=7))
    assert listed[:100] == list(RandomGates(n, 100, q, seed=7))
    assert listed != list(RandomGates(n, 300, q, seed=8))
    assert all((target is None) == (name not in ("CNOT", "CNOT_INV", "CZ", "CZ_INV")) and qudit != target
               for name, qudit, target in listed)
    strings = PauliString.random(n, q, (3,), rng=1)
    circuit = gates.circuit()
    assert gates.conjugate(strings) == strings.after(circuit)
    assert gates.conjugate(strings, inverse=True) == strings.before(circuit)
    assert gates.conjugate(gates.conjugate(strings.row(0)), inverse=True) == strings.row(0)


def test_random_gates_over_blocks():
    count = 2 * BLOCK_GATES + 5
    gates = RandomGates(3, count, 3, seed=1, gate_set=["H", "CNOT", "SWAP", "P_INV"])
    assert gates.num_blocks == 3 and len(gates.block(2)[0]) == 5
    p = PauliString.random(3, 3, rng=2)
    assert gates.conjugate(p) == p.after(gates.circuit())
    assert gates.conjugate(gates.conjugate(p), inverse=True) == p
    assert RandomGates(3, 0).conjugate(PauliString.random(3, rng=1)) == PauliString.random(3, rng=1)
    for bad in (lambda: RandomGates(0, 1), lambda: RandomGates(2, -1), lambda: RandomGates(2, 1, 4),
                lambda: RandomGates(2, 1, gate_set=["MUL"]), lambda: RandomGates(1, 1, gate_set=["CNOT"]),
                lambda: gates.conjugate(PauliString.random(2, 3, rng=1))):
        with pytest.raises(ValueError):
            bad()


def test_the_blocks_of_a_stream_differ():
    gates = RandomGates(50, 2 * BLOCK_GATES, seed=1)
    assert not np.array_equal(gates.block(0)[1], gates.block(1)[1])
