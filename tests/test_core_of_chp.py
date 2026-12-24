"""The circuit object made from the text of a .chp file is the one of the circuit that read_circuit gives."""
import pathlib
import random
import sys

import numpy as np
import pytest

from sdim import _backend, circuit_io, read_circuit, write_circuit
from sdim._circuit_core import core_of_chp, core_of_store, counted_shot, frame_shots

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_core_of_store import add_sums, held_of  # noqa: E402
from test_noisy_core_shot import PRIMES, random_circuit  # noqa: E402

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


@pytest.fixture(autouse=True)
def short_texts_too(monkeypatch):
    """Files of any length are read into an object, as long ones are."""
    monkeypatch.setattr("sdim.circuit_io._SMALL_TEXT", 0)


def core_of(text, q, declared=0, skip=2):
    return core_of_chp(text, skip, declared, q, lambda line: circuit_io._read_gate_line(line, "x", {}))


def check(path, lines, q, declared=0):
    """Whether the object takes the file. If so, read_circuit takes it too, and both give the same rows."""
    text = "#\n" + f"d {q}" + (f" qudits={declared}" if declared else "") + "\n" + "".join(line + "\n" for line in lines)
    path.write_text(text, encoding="utf-8")
    found = core_of(text, q, declared)
    if found is None:
        return False
    circuit = read_circuit(str(path))
    core, objects = found
    want, others = core_of_store(circuit.__dict__["operations"], circuit.num_qudits, q)
    assert core.num_qudits == circuit.num_qudits and core.totals() == want.totals()
    # Gates of the store have a table each, and lines with the same text share one.
    assert core.rows() == want.rows() or objects and core.rows() < want.rows()
    np.testing.assert_array_equal(counted_shot(core, 3, objects), counted_shot(want, 3, others))
    rows, expected = frame_shots(core, 20, 7, "auto", objects), frame_shots(want, 20, 7, "auto", others)
    assert (rows is None) == (expected is None)
    if rows is not None:
        for a, b in zip(rows, expected):
            np.testing.assert_array_equal(a, b)
    return True


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", PRIMES)
def test_written_circuits(q, tables, tmp_path):
    rng = random.Random(q)
    path = tmp_path / "c.chp"
    taken = 0
    for _ in range(12):
        n = rng.choice([2, 3, 12])
        circuit = random_circuit(rng, q, n, rng.choice([5, 60, 200]), tables and q < 100)
        add_sums(circuit, rng, q, held_of(circuit).core.totals()[1], False)
        write_circuit(circuit, str(path))
        lines = path.read_text().splitlines()[3:]
        taken += check(path, lines, q, n) and check(path, lines, q) and check(path, lines, q, 1)
    assert taken == 12


WORDS = ["", " ", "  ", "\t", "0", "1", "-1", "2", "9", "00", "+1", "1234567890", "99999999999999999999", "#", "# note", "H", "M", "D",
         "h", "TICK", "T", "CCZ", "N1", "N2", "MUL", "CNOT", "DETECTOR", "OUTPUT_QUBITS", "SPP X0*Z1", "prob=0.1", 'prob="0.1"',
         "prob=2", 'noise_channel="f"', 'noise_channel="q"', "a=2", "scalar=1", "a=0", 'expr="rec[-1]"', 'expr="rec[-99]"',
         'expr="rec[-1] + rec[-1]"', 'expr="rec[-1] * rec[-1]"', 'expr="0"', "expr=rec[-1]", 'expr="rec[-1]" index=0', "rec[-1]", '"',
         "\\", "=", "\x0b", "\x1c", "\x85", "\u2003", "é", 'pauli_probs="X:0.1"']


@pytest.mark.parametrize("q", [2, 3, 5])
def test_damaged_files(q, tmp_path):
    rng = random.Random(q)
    path = tmp_path / "c.chp"
    taken = 0
    for _ in range(1500):
        circuit = random_circuit(rng, q, 3, 4)
        add_sums(circuit, rng, q, 3, False)
        write_circuit(circuit, str(path))
        lines = path.read_text().splitlines()[3:]
        for _ in range(rng.randrange(1, 3)):
            k = rng.randrange(len(lines))
            parts = lines[k].split(" ")
            place = rng.randrange(len(parts) + 1)
            if rng.random() < 0.5:
                parts.insert(place, rng.choice(WORDS))
            else:
                parts[place:place + 1] = [rng.choice(WORDS)]
            lines[k] = " ".join(parts)
        taken += check(path, lines, q, rng.choice([0, 0, 3, 5]))
    assert 40 < taken < 1400


def test_a_line_is_read_once_for_its_kind(tmp_path):
    lines = []

    def read(line):
        lines.append(line)
        return circuit_io._read_gate_line(line, "x", {})

    text = "H 0\nH 1\n# a note\n\nM 1\nM 0\n" + 'DETECTOR expr="rec[-1]"\nDETECTOR expr="rec[-2] + rec[-1]"\n' * 3
    core, objects = core_of_chp(text, 0, 0, 3, read)
    assert core.totals()[1] == 2 and objects == [] and lines == ["H 0", "M 1", 'DETECTOR expr="rec[-1]"']


def test_a_file_without_gates():
    core, _ = core_of("#\nd 3\n", 3)
    assert core.num_qudits == 1 and core.rows() == 0
    assert core_of("#\nd 3\nH 0\nCNOT 1 1\n", 3) is None
    assert core_of("#\nd 3\nH 999999999\n", 3) is None      # more qudits than the object holds
    assert core_of("#\nd 3\nH 0", 3)[0].rows() == 1
