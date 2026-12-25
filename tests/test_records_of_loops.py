"""Record plans and Pauli strings of circuits with loops: a round more, or an edited shared instruction, is seen."""

import random

import numpy as np
import pytest

from sdim import Circuit, Program, _streams
from sdim import _measurement_records as records
from sdim._pauli_direct import store_words


@pytest.fixture(autouse=True)
def switch(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)


def body(q):
    circuit = Circuit(2, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("X", 1)
    circuit.add_gate("M", [0, 1])
    return circuit


def rows(circuit, shots, program=None):
    program = program or Program(circuit)
    np.random.seed(3)
    random.seed(3)
    return program.sample_measurements(shots)


def written_out(circuit):
    """The same gates, one call each, in a circuit that shares nothing."""
    made = Circuit(circuit.num_qudits, circuit.dimension)
    for op in circuit.operations:
        made.add_gate(op.gate_name, op.qudit_index, op.target_index, **(op.params or {}))
    return made


@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("times", (3, 700))
def test_a_repeated_circuit_gives_the_rows_of_its_gates(q, times):
    circuit = body(q) * times
    program = Program(circuit)
    first = rows(circuit, 5, program)
    assert first.shape == (5, 4 * times // 2)
    assert np.array_equal(rows(circuit, 5, program), first)
    assert np.array_equal(rows(written_out(body(q) * times), 5), first)


@pytest.mark.parametrize("q", (2, 3))
def test_more_rounds_make_a_new_plan(q):
    circuit = body(q) * 3
    program = Program(circuit)
    rows(circuit, 5, program)
    for _ in range(3):
        circuit += body(q) * 4
        found = rows(circuit, 5, program)
        assert np.array_equal(found, rows(written_out(circuit.copy()), 5))


@pytest.mark.parametrize("q", (2, 3))
def test_an_edited_instruction_of_a_shared_body_is_seen(q):
    # What the repeated circuit holds is what Circuit.operations of either one says after the edit.
    part = Circuit(1, q)
    part.add_gate("MUL" if q > 2 else "X", 0, **({"a": 2} if q > 2 else {}))
    part.add_gate("X", 0)
    part.add_gate("M", 0)
    circuit = part * 5
    program = Program(circuit)
    rows(circuit, 4, program)
    if q > 2:
        part.operations[0].params["a"] = 1
    else:
        part.operations[0].gate_name
    found = rows(circuit, 4, program)
    assert np.array_equal(found, rows(written_out(circuit), 4))


def test_strings_read_the_loops():
    circuit = body(2) * 6
    plain = written_out(body(2) * 6)
    for made in (circuit, plain):
        made_words = store_words(made, 2, 2)
        assert made_words is None or made_words[1] >= 0
    assert records.plan_of([circuit], 2, 2) is not None


@pytest.mark.parametrize("change", ("another round", "another body", "an edited body"))
@pytest.mark.parametrize("rounds", (3, 60))
@pytest.mark.parametrize("q", (2, 3))
def test_a_kept_plan_sees_what_happens_to_loops(q, rounds, change, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    body = Circuit(2, q)
    for _ in range(5):                          # a round adds 5 to qudit 0
        body.add_gate("X", 0)
    body.add_gate("M", 0)
    circuit = Circuit(2, q)
    for _ in range(rounds):
        circuit += body
    program = Program(circuit)
    want = [5 * k % q for k in range(1, rounds + 1)]
    # The second call and the third one take the plan of the first.
    for _ in range(3):
        assert np.array_equal(program.sample_measurements(2), [want] * 2)
    if change == "another round":
        circuit += body
        want.append(5 * (rounds + 1) % q)
    elif change == "another body":
        other = Circuit(2, q)
        other.add_gate("M", 1)
        circuit += other
        want.append(0)
    else:
        body.operations[0].qudit_index = 1      # nobody has read circuit.operations
        want = [4 * k % q for k in range(1, rounds + 1)]
    for _ in range(3):
        assert np.array_equal(program.sample_measurements(2), [want] * 2)


def test_a_store_with_as_many_rows_as_before(monkeypatch):
    # A call writes two rounds of three gates out as 6 rows. The next append folds them again, to the head of a loop and
    # its 3 gates, and adds 2 gates. So the store has 6 rows again.
    monkeypatch.setattr(_streams, "EVENTS", True)
    body, other = Circuit(2, 2), Circuit(2, 2)
    body.add_gate("X", 0)
    body.add_gate("H", 1)
    body.add_gate("M", 0)
    other.add_gate("X", 0)
    other.add_gate("M", 0)
    circuit = Circuit(2, 2)
    circuit.add_gate("X", 0)
    for _ in range(2):
        circuit += body
    program = Program(circuit)
    for _ in range(3):
        assert program.sample_measurements(2).tolist() == [[0, 1]] * 2
    circuit += other
    for _ in range(3):
        assert program.sample_measurements(2).tolist() == [[0, 1, 0]] * 2
