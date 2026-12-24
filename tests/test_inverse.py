"""Circuit inverse, against Stim at q = 2 and against dense matrices at every small q."""

import numpy as np
import pytest

from sdim import Circuit
from sdim._inverse import inverse
from sdim.unitary import generate_p_matrix

from ._clifford_circuits import GATES, random_gates
from .test_flows import _branches


def test_equals_stim_on_random_circuits():
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(1)
    names = {name: stim_name for name, (stim_name, _) in GATES.items()}
    for _ in range(1000):
        n = int(rng.integers(2, 6))
        circuit, theirs = Circuit(n, 2), stim.Circuit()
        for name, qudits in random_gates(rng, n, int(rng.integers(1, 30))):
            circuit.add_gate(name, *qudits)
            theirs.append(names[name], qudits)
            if rng.random() < 0.15:
                circuit.add_gate("TICK")
                theirs.append("TICK")
        expected = theirs.inverse()
        found = stim.Circuit()
        for op in inverse(circuit).operations:
            if op.name == "TICK":
                found.append("TICK")
            else:
                found.append(names[op.name], [q for q in (op.qudit_index, op.target_index) if q is not None])
        assert stim.Tableau.from_circuit(found) == stim.Tableau.from_circuit(expected)
        assert [op.name for op in inverse(circuit).operations].count("TICK") == str(expected).count("TICK")


@pytest.mark.parametrize("q", [2, 3, 4, 5, 6, 9])
def test_undoes_the_circuit(q):
    rng = np.random.default_rng(q)
    for _ in range(200 if q < 5 else 50):
        n = int(rng.integers(1, 3 if q > 5 else 4))
        ops = []
        for name, qudits in random_gates(rng, max(n, 2), int(rng.integers(1, 15))):
            if max(qudits) >= n:
                continue
            ops.append((name, qudits, {}))
            if rng.random() < 0.15:
                units = [a for a in range(1, q) if np.gcd(a, q) == 1]
                ops.append(("MUL", [int(rng.integers(n))], {"a": int(rng.choice(units))}))
        circuit = Circuit(n, q)
        for name, qudits, params in ops:
            circuit.add_gate(name, *qudits, **params)
        back = [(op.name, [w for w in (op.qudit_index, op.target_index) if w is not None], op.params or {})
                for op in inverse(circuit).operations]
        (matrix, _), = _branches(q, n, ops + back)
        product = matrix
        assert np.allclose(product, product[0, 0] * np.eye(q ** n), atol=1e-8)
        assert abs(abs(product[0, 0]) - 1) < 1e-8


@pytest.mark.parametrize("name, args", [("M", [0]), ("M_X", [0]), ("RESET", [0]), ("N1", [0]), ("N2", [0, 1])])
def test_refuses_what_cannot_be_undone(name, args):
    circuit = Circuit(2, 3)
    circuit.add_gate(name, *args)
    with pytest.raises(ValueError, match="no inverse"):
        inverse(circuit)


def test_composite_phase_gate_matrix_is_the_one_used():
    # The test above means something at composite odd q only if the matrices have that P.
    assert not np.allclose(generate_p_matrix(9), generate_p_matrix(9).T @ generate_p_matrix(9))
