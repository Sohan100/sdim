"""sdim._native's write_chp and ChpScan against the Python code of sdim.circuit_io."""

import random

import pytest

from sdim import Circuit, _backend
from sdim.circuit_io import read_circuit, write_circuit
from sdim.gatedata import GateData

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


def _read_both(path, data):
    path.write_bytes(data)

    def read():
        circuit = read_circuit(str(path))
        tables = [gate.params["pauli_probs"] for gate in circuit.operations if "pauli_probs" in gate.params]
        return (circuit.num_qudits, circuit.dimension, repr(circuit.operations),
                [tables.index(table) for table in tables], len({id(table) for table in tables}))

    return _both(read)


@pytest.mark.parametrize("q", QS)
def test_headers_and_line_endings(q, tmp_path):
    body = f"d {q} qudits=4\nM 0 # a comment\n\n  # another\nH -1\nCNOT rec[-1] 2\nM_X 3\nCZ rec[-2] 1\n"
    for text in (body, "#\n" + body, "c\n  #  \n\n# c\n" + body, "#\n\x1c\n\u3000\u3000\n" + body,
                 "#\nM 0\nH 1\n", "#\nM 5\nH -7\n", "#\n", "#", "", "c\nH 0\n", "#\nD 1\n", "#\nH 0\nd 3\n"):
        for data in (text, text.replace("\n", "\r\n"), text.replace("\n", "\r"), text.rstrip("\n")):
            _read_both(tmp_path / "a.chp", ("#\n" if text == body else "").encode() + data.encode())


@pytest.mark.parametrize("lines, message", [
    ('M 0\nCNOT rec[-2] 1\n', "does not exist"),
    ('M 0 1\nH 0\n', "acts on one qudit and takes no target"),
    ('H 0\nnope 1\n', "nope"),
    ('N1 0 prob=2\nH 0 x\n', "neither a qudit index"),      # the whole file is split before a gate is added
    ('H 0\nN1 0 prob=0.1 prob=0.1\nH 0 1 2\n', "given twice"),
    ('H 0 1 2\nN1 0 prob=0.1 prob=0.1\n', "Unexpected number of arguments"),
    ('DETECTOR expr="open(0)"\n', "may hold numbers"),
    ('CNOT 1 1\n', "two different qudits"),
])
def test_errors_are_the_same_and_name_their_line(lines, message, tmp_path):
    outcome = _read_both(tmp_path / "a.chp", f"#\nd 3\n{lines}".encode())
    assert outcome[0] == "error" and message in outcome[2] and "gate line" in outcome[2]


@pytest.mark.parametrize("header, qudits", (("d 3 qudits=2", 2), ("d 3", 3)))
def test_a_negative_index_is_read_as_it_is(header, qudits, tmp_path):
    # add_gate takes it: -1 to -n count from the end, and a lower one raises where the circuit is used.
    outcome = _read_both(tmp_path / "a.chp", f"#\n{header}\nH 0\nH -3\n".encode())
    assert outcome[0] == "value" and outcome[1][0] == qudits and "qudit_index=-3" in outcome[1][2]


def test_lines_with_one_table_share_it(tmp_path):
    lines = 'N1 0 pauli_probs="X:0.01"\nN1 1 pauli_probs="X:0.01"\nN1 2 pauli_probs="Z:0.01"\nM 0\n'
    outcome = _read_both(tmp_path / "a.chp", f"#\nd 5\n{lines}".encode())
    assert outcome[0] == "value" and outcome[1][4] == 2


def test_gates_with_parameters_have_their_own_dicts(tmp_path):
    path = tmp_path / "a.chp"
    path.write_text("#\nd 2\n" + "N1 0 prob=0.1\n" * 4)
    first, *others = [gate.params for gate in read_circuit(str(path)).operations]
    first["prob"] = 0.5
    assert [params["prob"] for params in others] == [0.1] * 3


def test_a_replaced_gate_lookup_is_asked_for_every_line(tmp_path, monkeypatch):
    path = tmp_path / "a.chp"
    path.write_text("#\nd 2\n" + "H 0\nM 0\n" * 3 + "CNOT rec[-3] 1\n")
    asked = []
    original = GateData.get_gate_id
    monkeypatch.setattr(GateData, "get_gate_id", lambda self, name: asked.append(name) or original(self, name))
    circuit = read_circuit(str(path))
    assert asked.count("H") >= 3 and len(circuit.operations) == 7


@pytest.mark.parametrize("index", ["9" * 18, "9223372036854775808", "9" * 40], ids=["18", "19", "40"])
def test_a_long_index_in_a_run_of_equal_lines(tmp_path, index):
    """A run of equal lines reads its indices itself: 18 digits are an index, and more are refused as on a single line."""
    path = tmp_path / "long.chp"
    path.write_text(f"#\nd 3\nH 0\nH 1\nH {index}\n")
    result = _both(lambda: read_circuit(str(path)))
    if len(index) == 18:
        assert result[0] == "value" and result[1].num_qudits == 10 ** 18, result[0]
    else:
        assert result[0] == "error" and f"'{index}' is neither a qudit index" in result[2], result
