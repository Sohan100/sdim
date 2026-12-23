"""Tableaus from unitaries and back, against Stim at q = 2 and dense matrices at q > 2."""

import numpy as np
import pytest

from sdim._clifford_unitary import CliffordTableau, tableau_from_unitary, unitary_from_tableau
from sdim._pauli import Pauli
from sdim.unitary import generate_t_matrix

from ._clifford_circuits import GATES, random_gates
from .test_flows import _embed, _gate_matrix, _matrix


def _random_unitary(rng, q, n, count):
    ops = random_gates(rng, n, count)
    unitary = np.eye(q ** n, dtype=complex)
    for name, qudits in ops:
        params = {}
        unitary = _embed(q, n, qudits, _gate_matrix(q, name, params)) @ unitary
    if q > 2:
        c = int(rng.integers(1, q))
        unitary = _embed(q, n, [0], _gate_matrix(q, "MUL", {"a": c})) @ unitary
    return ops, unitary


def _same_up_to_phase(a, b):
    k = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    return np.allclose(a * (b[k] / a[k]), b)


@pytest.mark.parametrize("q, largest", [(2, 3), (3, 3), (5, 2), (7, 2)])
def test_images_and_back_against_matrices(q, largest):
    rng = np.random.default_rng(q)
    for _ in range(40):
        n = int(rng.integers(1, largest + 1))
        _, unitary = _random_unitary(rng, q, n, int(rng.integers(1, 30)))
        unitary = unitary * np.exp(2j * np.pi * rng.random())
        tableau = tableau_from_unitary(unitary, q)
        for k in range(n):
            for generator, image in ((Pauli({k: (1, 0)}, q), tableau.x_images[k]),
                                     (Pauli({k: (0, 1)}, q), tableau.z_images[k])):
                assert np.allclose(unitary @ _matrix(generator, n) @ unitary.conj().T, _matrix(image, n))
        back = unitary_from_tableau(tableau)
        assert _same_up_to_phase(back, unitary)
        assert tableau_from_unitary(back, q) == tableau
        first = back[np.flatnonzero(np.abs(back[:, 0]) > 1e-6)[0], 0]
        assert abs(first.imag) < 1e-9 and first.real > 0


def test_equals_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(6)
    letters = {1: (1, 0), 2: (1, 1), 3: (0, 1)}

    def pauli(string):
        return Pauli({k: letters[string[k]] for k in range(len(string)) if string[k]}, 2,
                     int(string.sign == -1))

    for trial in range(1000):
        n = int(rng.integers(1, 6))
        circuit = stim.Circuit()
        circuit.append("I", range(n))
        for name, qudits in random_gates(rng, n, int(rng.integers(1, 25))):
            circuit.append(GATES[name][0], qudits)
        theirs = stim.Tableau.from_circuit(circuit)
        unitary = theirs.to_unitary_matrix(endian="big")
        ours = tableau_from_unitary(unitary)
        assert ours.x_images == [pauli(theirs.x_output(k)) for k in range(n)], trial
        assert ours.z_images == [pauli(theirs.z_output(k)) for k in range(n)], trial
        assert _same_up_to_phase(unitary_from_tableau(ours), unitary), trial


def test_refusals():
    with pytest.raises(ValueError, match="not a Clifford"):
        tableau_from_unitary(generate_t_matrix(3), 3)
    with pytest.raises(ValueError, match="not a Clifford"):
        tableau_from_unitary(np.diag([1, 1, 1, 1j]), 2)
    with pytest.raises(ValueError, match="not unitary"):
        tableau_from_unitary(np.ones((2, 2)), 2)
    with pytest.raises(ValueError, match="q\\^n rows"):
        tableau_from_unitary(np.eye(6), 2)
    with pytest.raises(ValueError, match="prime"):
        tableau_from_unitary(np.eye(4), 4)
    with pytest.raises(ValueError, match="do not commute"):
        unitary_from_tableau(CliffordTableau([Pauli("X0", 3)], [Pauli("X0", 3)]))
    assert str(tableau_from_unitary(np.eye(3), 3)) == "X0 -> X0\nZ0 -> Z0"
