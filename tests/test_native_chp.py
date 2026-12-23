"""sdim._native's write_chp and read_chp_lines against the Python code of sdim.circuit_io."""

import random

import pytest

from sdim import Circuit, _backend
from sdim.circuit_io import read_circuit, write_circuit

pytestmark = pytest.mark.skipif(_backend._native() is None or not hasattr(_backend._native(), "write_chp"),
                                reason="needs sdim._native")

QS = (2, 3, 5, 7, 65537, 2147483629)


def _circuit(q, seed, loops=False):
    rng = random.Random(seed)
    circuit = Circuit(5, q)
    circuit.add_gate("M", [0, 1])
    for _ in range(rng.randrange(5, 40)):
        kind = rng.randrange(12 if loops else 11)
        a, b, c = rng.sample(range(5), 3)
        if kind == 0:
            circuit.add_gate(rng.choice(["h", "H_INV", "P", "X", "M", "Reset", "M_X"]), [a, b])
        elif kind == 1:
            circuit.add_gate(rng.choice(["CNOT", "cz_inv", "SWAP"]), [a, b], [b, c])
        elif kind == 2:
            circuit.add_gate("N1", [a, b, c], prob=rng.choice([0.001, 1e-300, 1, 0]))
        elif kind == 3:
            circuit.add_gate("N1", a, prob=0.01, noise_channel=rng.choice(["d", "f", "p"]))
            circuit.add_gate("N2", a, b, prob=0.01)
        elif kind == 4:
            circuit.add_gate("N1", [a, b], pauli_probs={"X": 0.01, "Z": 0.02})
        elif kind == 5:
            circuit.add_gate("TICK")
        elif kind == 6:
            circuit.add_gate("DETECTOR", expr="rec[-1] + 2*rec[-2]")
        elif kind == 7:
            circuit.add_gate("CNOT", "rec[-1]", a)      # FEEDBACK: written from its parameters
        elif kind == 8:
            circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]", index=rng.randrange(3))
        elif kind == 9:
            circuit.add_gate("SPP", pauli="X0*Z1")
        elif kind == 10:
            circuit.add_gate("X", a)
        else:
            body = Circuit(5, q)
            body.add_gate("H", a)
            circuit += body * 3
    return circuit


def _both(function):
    results = []
    for native in (True, False):
        try:
            if native:
                results.append(("value", function()))
            else:
                with _backend._without_native():
                    results.append(("value", function()))
        except Exception as error:  # noqa: BLE001
            results.append(("error", type(error).__name__, str(error)))
    assert results[0] == results[1]
    return results[0]


@pytest.mark.parametrize("q", QS)
@pytest.mark.parametrize("loops", [False, True])
def test_the_same_file_and_circuit(q, loops, tmp_path):
    for seed in range(40):
        def write():
            path = write_circuit(_circuit(q, seed, loops), "a.chp", "made here", str(tmp_path))
            with open(path, "rb") as file:
                return file.read()

        _, data = _both(write)

        def read():
            circuit = read_circuit(str(tmp_path / "a.chp"))
            return circuit.num_qudits, circuit.dimension, repr(circuit.operations)

        _both(read)
        assert data.count(b"\n") > 3


def test_a_line_break_in_a_parameter_is_the_same_error(tmp_path):
    def write():
        circuit = Circuit(2, 3)
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]\n+ 0")
        return write_circuit(circuit, "a.chp", directory=str(tmp_path))

    assert _both(write)[0] == "error"


def test_the_native_writer_leaves_the_store(tmp_path):
    circuit = Circuit(2, 3)
    circuit.add_gate("H", [0, 1])
    write_circuit(circuit, "a.chp", directory=str(tmp_path))
    assert type(circuit.__dict__["operations"]) is not list


_WORDS = ["H", "h", "CNOT", "N1", "n2", "CCZ", "TICK", "D", "d", "DETECTOR", "DECISION", "OUTPUT_QUBITS", "TPP", "SPP_DAG",
          "M", "nope", "0", "1", "2", "-1", "+1", "007", "1234567890123456789", "1.5", "X0*Z1", "rec[-1]", "#", "#x", "a#",
          'prob=0.1', 'prob="0.2"', "prob=x", "prob=", '=1', 'expr="rec[-1]"', 'expr="os"', 'pauli_probs="X:0.1"',
          'pauli_probs="X:0.1 X:0.1"', 'k="a \\"b\\" \\\\c"', 'k="a', "k='a b'", 'k=a"b"', "k=\\", "\\", '"', "é", "k=é",
          "\x0c", "\x1c", "\t", "index=1", "A=B=C", 'prob="0.1"x']


@pytest.mark.parametrize("q", (2, 3, 2147483629))
def test_random_lines(q, tmp_path):
    rng = random.Random(q)
    path = tmp_path / "a.chp"
    outcomes = set()
    for _ in range(1500):
        lines = []
        for _ in range(rng.randrange(1, 4)):
            line = rng.choice(["M", "H", "CNOT", "N1", "N2", "TICK", "DETECTOR", "CCZ", rng.choice(_WORDS)])
            for _ in range(rng.randrange(0, 4)):
                line += rng.choice([" ", " ", " ", "  ", "\t", ""]) + rng.choice(_WORDS)
            lines.append(line)
        path.write_text(f"c\n#\nd {q}\nM 0\n" + "\n".join(lines) + rng.choice(["\n", ""]), encoding="utf-8")

        def read():
            circuit = read_circuit(str(path))
            return circuit.num_qudits, circuit.dimension, repr(circuit.operations)

        outcomes.add(_both(read)[0])
    assert outcomes == {"value", "error"}
