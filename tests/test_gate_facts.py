"""`sdim._gate_facts` against the matrices of the statevector oracle."""
import numpy as np
import pytest

from sdim import Circuit, gatedata
from sdim._gate_facts import gate_facts, num_measurements, reference_values
from sdim.gatedata import GateData

from ._statevector import gate_matrix, weyl

CLIFFORD = ("I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")


def _same_up_to_phase(a, b):
    k = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    return np.allclose(a, a[k] / b[k] * b) and np.isclose(abs(a[k] / b[k]), 1)


def _pauli(text, q, n):
    """The matrix of an image string such as "w^2*X0*Z1^4"."""
    phase, powers = 1, [[0, 0] for _ in range(n)]
    if text.startswith("-"):
        phase, text = -1, text[1:]
    for part in text.split("*"):
        if part.startswith("w^"):
            phase = np.exp(2j * np.pi * int(part[2:]) / q)
            continue
        name, _, power = part.partition("^")
        letter, qudit = name[0], int(name[1:])
        x, z = {"X": (1, 0), "Z": (0, 1), "Y": (1, 1)}[letter]
        powers[qudit] = [(powers[qudit][0] + x * int(power or 1)) % q, (powers[qudit][1] + z * int(power or 1)) % q]
    matrix = np.eye(1)
    for x, z in powers:
        matrix = np.kron(matrix, weyl(q, x, z))
    return phase * matrix


@pytest.mark.parametrize("q", (2, 3, 5, 7))
@pytest.mark.parametrize("name", CLIFFORD)
def test_images_inverse_order_and_symmetry_match_the_matrices(name, q):
    facts = gate_facts(name, q)
    u = gate_matrix(name, q)
    n = facts.num_qudits
    for images, generator in ((facts.x_images, (1, 0)), (facts.z_images, (0, 1))):
        for i, image in enumerate(images):
            factors = [weyl(q, *generator) if j == i else np.eye(q) for j in range(n)]
            pauli = factors[0] if n == 1 else np.kron(*factors)
            assert np.allclose(u @ pauli @ u.conj().T, _pauli(image, q, n))
    identity = np.eye(len(u))
    powers = [k for k in range(1, facts.order + 1) if _same_up_to_phase(np.linalg.matrix_power(u, k), identity)]
    assert powers == [facts.order]
    assert _same_up_to_phase(gate_matrix(facts.inverse, q) @ u, identity)
    if n == 2:
        swap = gate_matrix("SWAP", q)
        assert facts.is_symmetric == _same_up_to_phase(swap @ u @ swap, u)
    if facts.hadamard_conjugated:
        h = gate_matrix("H", q)
        if n == 2:
            h = np.kron(h, h)
        assert _same_up_to_phase(h @ u @ h.conj().T, gate_matrix(facts.hadamard_conjugated, q))


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("name", ("T", "T_INV", "CS", "CS_INV", "CH", "CCZ"))
def test_order_and_inverse_of_the_other_unitaries(name, q):
    facts = gate_facts(name, q)
    if name == "CCZ":
        k = np.arange(q)
        u = np.diag(np.exp(2j * np.pi / q) ** (np.einsum("i,j,k->ijk", k, k, k).ravel() % q))
    else:
        u = gate_matrix(name, q)
    identity = np.eye(len(u))
    if facts.order is not None:
        assert [k for k in range(1, facts.order + 1)
                if _same_up_to_phase(np.linalg.matrix_power(u, k), identity)] == [facts.order]
    if facts.inverse not in (None, "CCZ"):
        assert _same_up_to_phase(gate_matrix(facts.inverse, q) @ u, identity)


def test_every_gate_of_the_table_has_facts():
    table = GateData(3)
    for name in table.gateMap:
        assert gate_facts(name, 3).name == name
    for alias, name in table.aliasMap.items():
        assert gate_facts(alias.lower(), 5).name == name
        assert alias in gate_facts(name, 5).aliases
    with pytest.raises(ValueError, match="no gate"):
        gate_facts("SQRT_X", 2)
    with pytest.raises(ValueError, match="prime"):
        gate_facts("H", 4)


@pytest.mark.parametrize("q", (2, 3, 5))
def test_reference_values_and_record_counts(q):
    circuit = Circuit(2, q)
    circuit.add_gate("X", 0)
    circuit.add_gate("N1", 0, prob=0.5)
    circuit.add_gate("M", 0)
    circuit.add_gate("RESET", 0)
    circuit.add_gate("M", 1)
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    circuit.add_gate("DETECTOR", expr="rec[0] - 3*rec[-1] + 1")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[1]")
    # The records are 1 (qudit 0) and 0 (qudit 1); the RESET between them is not one.
    assert reference_values(circuit) == ((1 % q, (1 - 0 + 1) % q), (0,))
    assert sum(num_measurements(op) for op in circuit.operations) == 2
    assert [op.name for op in circuit.operations][1] == "N1"  # the circuit itself keeps its noise


def test_reference_values_refuses_a_product_of_records():
    circuit = Circuit(2, 3)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[0]*rec[1]")
    with pytest.raises(ValueError, match="linear"):
        reference_values(circuit)


def test_reference_values_counts_observables_with_an_index(monkeypatch):
    monkeypatch.setattr(gatedata, "_OBSERVABLE_PARTS", True)
    monkeypatch.setattr(gatedata, "_SWEEP_VALUES", True)
    circuit = Circuit(2, 5)
    circuit.add_gate("X", 0)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("LOGICAL_OBSERVABLE", index=2, expr="rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="3*rec[0]")
    circuit.add_gate("DETECTOR", expr="2*rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", index=2, expr="rec[0] + rec[1]")
    assert reference_values(circuit) == ((2,), (0, 0, 2, 3))
    product = circuit.copy()
    product.add_gate("LOGICAL_OBSERVABLE", index=0, pauli="Z0")
    with pytest.raises(ValueError, match="LOGICAL_OBSERVABLE with index or pauli"):
        reference_values(product)
    swept = Circuit(1, 5)
    swept.add_gate("SWEEP", 0, index=0, pauli="X")
    with pytest.raises(ValueError, match="SWEEP"):
        reference_values(swept)
