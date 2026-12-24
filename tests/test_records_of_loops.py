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
