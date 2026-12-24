"""Tests of sdim._qiskit_interop.  All but the first need Qiskit, which sdim does not install."""

import numpy as np
import pytest

from sdim import Circuit
from sdim._clifford_tableau import CliffordTableau
from sdim._pauli_string import PauliString
from sdim._qiskit_interop import _circuit_from_qiskit, from_qiskit, to_qiskit, to_qiskit_label
from tests.test_circuit_utilities import assert_same_up_to_phase, random_circuit, unitary


def test_label_and_dimension():
    string = PauliString.from_text("-XYZ_")
    assert to_qiskit_label(string) == "-IZYX"
    with pytest.raises(ValueError, match="q = 2"):
        to_qiskit(Circuit(1, 3))
    with pytest.raises(ValueError, match="q = 2"):
        to_qiskit_label(PauliString.identity(1, 3))


@pytest.fixture(scope="module")
def qiskit():
    return pytest.importorskip("qiskit")


def reversed_qubits(matrix, n):
    """A matrix with qudit 0 most significant in Qiskit's order, qubit 0 least significant."""
    order = [int(format(i, f"0{n}b")[::-1], 2) for i in range(2 ** n)]
    return matrix[np.ix_(order, order)]


def operator(circuit_q):
    from qiskit.quantum_info import Operator
    return np.asarray(Operator(circuit_q).data)


def test_every_qiskit_gate(qiskit):
    from sdim._qiskit_interop import _FROM_QISKIT
    for name in _FROM_QISKIT:
        if name in ("measure", "reset"):
            continue
        for a, b in ((0, 1), (1, 0)):
            source = qiskit.QuantumCircuit(2)
            two = len({k for step in _FROM_QISKIT[name] for k in step[1:]}) == 2
            getattr(source, name)(*((a, b) if two else (a,)))
            got = reversed_qubits(unitary(from_qiskit(source)), 2)
            assert_same_up_to_phase(operator(source), got)


def test_random_circuits_both_ways(qiskit):
    for seed in range(20):
        circuit = random_circuit(2, 3, 20, seed, spp=True)
        converted = to_qiskit(circuit)
        assert_same_up_to_phase(reversed_qubits(unitary(circuit), 3), operator(converted))
        assert_same_up_to_phase(unitary(circuit), unitary(from_qiskit(converted)))


def test_random_qiskit_cliffords(qiskit):
    from qiskit.quantum_info import random_clifford
    for seed in range(20):
        clifford = random_clifford(3, seed=seed)
        source = clifford.to_circuit()
        tableau = from_qiskit(clifford)
        assert tableau == CliffordTableau.from_circuit(from_qiskit(source))
        assert to_qiskit(tableau) == clifford


def test_pauli_strings(qiskit):
    from qiskit.quantum_info import Pauli, PauliList
    for label in ("XZ", "-iYIX", "iZZ", "-I"):
        string = from_qiskit(Pauli(label))
        assert to_qiskit(string) == Pauli(label)
    string = from_qiskit(Pauli("-XZ"))
    assert str(string) == str(PauliString.from_text("-ZX"))
    strings = PauliList(["XI", "-ZZ", "iYX"])
    assert to_qiskit(from_qiskit(strings)) == strings


def test_measurements_resets_and_barriers(qiskit):
    circuit = Circuit(2, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("TICK")
    circuit.add_gate("M", [1, 0])
    circuit.add_gate("RESET", 0)
    circuit.add_gate("M_X", 1)
    converted = to_qiskit(circuit)
    names = [instruction.operation.name for instruction in converted.data]
    assert names == ["h", "cx", "barrier", "measure", "measure", "reset", "h", "measure", "h"]
    assert converted.num_clbits == 3
    back = from_qiskit(converted)
    assert [op.name for op in back.operations] == ["H", "CNOT", "TICK", "M", "M", "RESET", "H", "M", "H"]
    assert [op.qudit_index for op in back.operations if op.name == "M"] == [1, 0, 1]


@pytest.mark.parametrize("name, args", [("N1", (0,)), ("T", (0,)), ("DETECTOR", ()), ("CCZ", ([0, 1, 2],))])
def test_to_qiskit_names_what_it_refuses(qiskit, name, args):
    circuit = Circuit(3, 2)
    circuit.add_gate(name, *args)
    with pytest.raises(ValueError, match=name):
        to_qiskit(circuit)


def test_from_qiskit_names_what_it_refuses(qiskit):
    for build, name in ((lambda c: c.t(0), "'t'"), (lambda c: c.rz(0.5, 0), "'rz'"),
                        (lambda c: c.ccx(0, 1, 2), "'ccx'"), (lambda c: c.cx(0, 1, ctrl_state=0), "'cx_o0'"),
                        (lambda c: c.append(qiskit.circuit.Gate("h", 1, []), [0]), "'h'")):
        source = qiskit.QuantumCircuit(3)
        build(source)
        with pytest.raises(ValueError, match=name):
            from_qiskit(source)


class _Conditioned:
    """An operation as Qiskit 1.x has it after c_if, which Qiskit 2 cannot make."""

    def __init__(self, operation):
        self.name, self.base_class = operation.name, operation.base_class
        self._condition = ("c", 1)


@pytest.mark.parametrize("name", ["x", "cx", "measure", "reset", "barrier"])
def test_a_condition_is_refused(qiskit, name):
    source = qiskit.QuantumCircuit(2, 1)
    source.h(0)
    {"x": lambda: source.x(1), "cx": lambda: source.cx(0, 1), "measure": lambda: source.measure(0, 0),
     "reset": lambda: source.reset(0), "barrier": lambda: source.barrier()}[name]()
    last = source.data[-1]
    source.data[-1] = last.replace(operation=last.operation.to_mutable())
    fake = type("Source", (), {"num_qubits": 2, "qubits": source.qubits,
                               "data": [source.data[0], type("Instruction", (), {
                                   "operation": _Conditioned(source.data[-1].operation),
                                   "qubits": source.data[-1].qubits})()]})()
    with pytest.raises(ValueError, match=rf"'{name}' \(number 1\) has a condition"):
        _circuit_from_qiskit(fake)


def test_an_open_control_is_refused(qiskit):
    from qiskit.circuit.library import CXGate
    source = qiskit.QuantumCircuit(2)
    source.append(CXGate(ctrl_state=0), [0, 1])
    with pytest.raises(ValueError, match="no counterpart"):
        from_qiskit(source)
