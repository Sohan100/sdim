"""sdim._expectation against full states, Stim and products of stabilizers."""
import itertools

import numpy as np
import pytest

from sdim import Program, _clifford_tableau
from sdim._clifford_tableau import CliffordTableau
from sdim._expectation import expectation_phases, expectation_values
from sdim._pauli_string import PauliString
from tests.test_clifford_tableau import circuit_matrix, matrix, to_stim
from tests.test_pauli_run import random_circuit

BLOCKS = ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector")


@pytest.fixture(params=("auto", "numba"), autouse=True)
def backend(request, monkeypatch):
    monkeypatch.setattr(_clifford_tableau, "_BACKEND", request.param)


def random_state(q, n, gates, rng):
    """(circuit, state of the simulator after it)."""
    circuit = random_circuit(rng, n, q, gates)
    program = Program(circuit)
    program.simulate()
    return circuit, program.stabilizer_tableau


@pytest.mark.parametrize("q,n", [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (5, 1), (5, 2), (7, 1)])
def test_all_paulis_of_full_states(q, n):
    rng = np.random.default_rng(q + 10 * n)
    labels = np.array(list(itertools.product(range(q), repeat=2 * n)))
    order = 4 if q == 2 else q
    phases = rng.integers(order, size=len(labels))
    paulis = PauliString(labels[:, :n], labels[:, n:], q, phases)
    for _ in range(4):
        circuit, state = random_state(q, n, 12 * n, rng)
        psi = circuit_matrix(circuit)[:, 0]
        expected = np.array([psi.conj() @ matrix(p) @ psi for p in paulis])
        before = [getattr(state, name).copy() for name in BLOCKS]
        assert np.allclose(expectation_values(state, paulis), expected, atol=1e-9)
        # A few at once take another way.
        assert np.array_equal([expectation_phases(state, p) for p in paulis], expectation_phases(state, paulis))
        assert all(np.array_equal(a, getattr(state, name)) for a, name in zip(before, BLOCKS))


def test_the_values_of_stim():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(3)
    found = set()
    for n in (1, 5, 40, 130):
        tableau = CliffordTableau.from_circuit(random_circuit(rng, n, 2, 15 * n))
        sim = stim.TableauSimulator()
        sim.set_state_from_stabilizers([to_stim(p) for p in tableau.zs])
        powers = rng.integers(2, size=(2 * n, n))
        signs = PauliString.weyl(0 * powers, 0 * powers, 2, 2 * rng.integers(2, size=2 * n))
        paulis = tableau(PauliString(0 * powers, powers)) * signs
        others = PauliString.weyl(rng.integers(2, size=(20, n)), rng.integers(2, size=(20, n)), 2)
        for strings in (paulis, others):
            values = expectation_values(tableau, strings)
            assert values.dtype == np.int64
            assert values.tolist() == [sim.peek_observable_expectation(to_stim(p)) for p in strings]
            assert [int(expectation_values(tableau, p)) for p in list(strings)[:5]] == values[:5].tolist()
            found |= set(values.tolist())
    assert found == {-1, 0, 1}


@pytest.mark.parametrize("q", (2, 3, 5, 7, 65537, 2147483629))
def test_products_of_stabilizers(q):
    rng = np.random.default_rng(q)
    n, order = 70, 4 if q == 2 else q
    tableau = CliffordTableau.from_circuit(random_circuit(rng, n, q, 900))
    for count in (3, 90):
        powers, phases = rng.integers(q, size=(count, n)), rng.integers(order, size=count)
        inside = tableau(PauliString(0 * powers, powers, q)).times_phase(phases)
        assert np.array_equal(expectation_phases(tableau, inside), phases)
        moves = rng.integers(q, size=(count, n))
        moves[:, 0] = 1
        assert (expectation_phases(tableau, tableau(PauliString(moves, powers, q))) == -1).all()


def test_shapes_and_refusals():
    paulis = PauliString.identity(3, 3, (2, 4))
    assert expectation_values(CliffordTableau(3, 3), paulis).shape == (2, 4)
    assert expectation_phases(CliffordTableau(3, 3), PauliString.identity(3, 3)).shape == ()
    assert expectation_phases(CliffordTableau(3, 3), PauliString.identity(3, 3, (0,))).shape == (0,)
    for other in (PauliString.identity(2, 3), PauliString.identity(3, 5)):
        with pytest.raises(ValueError):
            expectation_phases(CliffordTableau(3, 3), other)
    assert expectation_values(CliffordTableau(1), PauliString([0], [0], 2, 1)) == 1j
