"""
Which programs draw noise events. A subclass of Program that overrides what makes the shots keeps its own way, and a circuit
with feedback draws events from the NumPy seed alone.
"""

import random
from itertools import chain

import numpy as np
import pytest

from sdim import Circuit, Program, _streams
from sdim import _measurement_records as records
from sdim._feedback_rewrite import FeedbackProgram

from .test_feedback_rewrite import test_no_spare_qudit_shows as _no_spare_qudit_shows

DIMENSIONS = (2, 3, 5, 6, 65537)
CALLS = {
    "one detector shot": lambda p: p.sample_detectors(1),
    "detectors": lambda p: p.sample_detectors(300),
    "detector chunks": lambda p: tuple(np.concatenate(part) for part in zip(*p.iter_detectors(300, chunk_size=77))),
    "one record shot": lambda p: (p.sample_measurements(1),),
    "records": lambda p: (p.sample_measurements(300),),
    "record chunks": lambda p: (np.concatenate(list(p.iter_measurements(300, chunk_size=77))),),
}


@pytest.fixture(autouse=True)
def switched_on(monkeypatch):
    switch(monkeypatch, True)


def switch(patch, on: bool) -> None:
    patch.setattr(_streams, "EVENTS", on)


def seeded(numbers: int, others: int = 1) -> None:
    np.random.seed(numbers)
    random.seed(others)


def circuit(q: int, feedback: bool = False, noise: float = 0.2) -> Circuit:
    made = Circuit(3, q)
    made.add_gate("H", 0)
    for r in range(3):
        made.add_gates("N1", [0, 1], noise_channel="d", prob=noise)
        made.add_gate("CNOT", 0, 2)
        made.add_gate("CNOT_INV", 1, 2)
        made.add_gate("M", 2)
        if feedback:
            made.add_gate("FEEDBACK", 1, rec=-1, pauli="X")
        made.add_gate("RESET", 2)
        if r:
            made.add_gate("DETECTOR", expr="rec[-1]" if feedback else "rec[-1] - rec[-2]")
    made.add_gate("M", 0)
    made.add_gate("M", 1)
    made.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2] - rec[-1]")
    return made


def assert_same(a, b) -> None:
    assert len(a) == len(b)
    for one, other in zip(a, b):
        np.testing.assert_array_equal(one, other)


class Plain(Program):
    """Overrides nothing that makes a shot."""

    extra = 3

    def __init__(self, made):
        super().__init__(made)
        self.note = "mine"

    def sample_detectors(self, *args, **kwargs):
        return super().sample_detectors(*args, **kwargs)

    def report(self):
        return self.note


class Counting(Program):
    gates = 0

    def apply_gate(self, instruction):
        self.gates += 1
        return super().apply_gate(instruction)


class Child(Counting):
    pass


class Mixin:
    def _build_ir(self, *args, **kwargs):
        return Program._build_ir(*args, **kwargs)


class Mixed(Mixin, Program):
    pass


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("name", CALLS)
def test_a_subclass_that_leaves_the_shots_alone_gives_the_rows_of_a_program(q, name):
    found = []
    for kind in (Program, Plain):
        seeded(3)
        found.append((*CALLS[name](kind(circuit(q))), [random.random()], [np.random.random()]))
    assert_same(*found)


@pytest.mark.parametrize("kind", (Counting, Child, Mixed))
@pytest.mark.parametrize("q", (2, 3, 6))
@pytest.mark.parametrize("name", CALLS)
def test_a_subclass_with_its_own_shots_keeps_them(kind, q, name, monkeypatch):
    found = []
    for on in (True, False):
        switch(monkeypatch, on)
        seeded(3)
        program = kind(circuit(q))
        rows = CALLS[name](program)
        gates = program.__dict__.get("gates", 0)
        found.append((*rows, [gates], [random.random()], [np.random.random()]))
        assert gates or kind is Mixed or q < 6      # at prime q the extension runs the reference shot without apply_gate
    assert_same(*found)


@pytest.mark.parametrize("on_class", (False, True))
def test_a_replaced_gate_method_counts(on_class, monkeypatch):
    seen = []
    original = Program.apply_gate

    def replaced(*args):
        seen.append(args[-1].gate_id)
        return original(program, args[-1])

    program = Program(circuit(6))
    if on_class:
        monkeypatch.setattr(Program, "apply_gate", replaced)
    else:
        program.apply_gate = replaced
    counted = []
    for on in (False, True):
        switch(monkeypatch, on)
        del seen[:]
        CALLS["one detector shot"](program)
        counted.append(len(seen))
    assert counted[0] == counted[1] > 0


@pytest.mark.parametrize("kind", (Counting, Plain))
def test_simulate_follows_the_same_choice(kind, monkeypatch):
    found = []
    for on in (True, False):
        switch(monkeypatch, on)
        seeded(4)
        found.append([np.asarray(part) for part in kind(circuit(3)).simulate(shots=200, raw_detector_output=True)[1]])
    same = all(np.array_equal(a, b) for a, b in zip(*found))
    assert same is (kind is Counting)


@pytest.mark.parametrize("q", (2, 3, 5, 65537, 2147483629))
@pytest.mark.parametrize("name", CALLS)
def test_the_rows_of_a_feedback_circuit_follow_the_numpy_seed_alone(q, name):
    found = []
    kept = FeedbackProgram(circuit(q, True))
    for others in (1, 2, 3):
        for program in (kept, FeedbackProgram(circuit(q, True))):
            seeded(5, others)
            state = random.getstate()
            found.append(CALLS[name](program))
            assert random.getstate() == state       # nothing is drawn from `random`
    for rows in found[1:]:
        assert_same(found[0], rows)


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_a_feedback_circuit_draws_events(q, monkeypatch):
    rows = []
    for on in (True, False, True):
        switch(monkeypatch, on)
        seeded(6)
        program = FeedbackProgram(circuit(q, True))
        rows.append(np.concatenate(program.sample_detectors(400), axis=1))
    assert np.array_equal(rows[0], rows[2]) and not np.array_equal(rows[0], rows[1])


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_the_switch_may_change_between_the_calls_of_a_feedback_circuit(q, monkeypatch):
    alone = {}
    for on in (True, False):
        switch(monkeypatch, on)
        seeded(7)
        alone[on] = FeedbackProgram(circuit(q, True)).sample_detectors(90), FeedbackProgram(circuit(q, True)).sample_measurements(90)
    for first in (True, False):
        switch(monkeypatch, first)
        program = FeedbackProgram(circuit(q, True))
        for on, others in ((first, 1), (not first, 2), (first, 3), (not first, 4)):
            switch(monkeypatch, on)
            seeded(7, others)
            assert_same(program.sample_detectors(90), alone[on][0])
            np.testing.assert_array_equal(program.sample_measurements(90), alone[on][1])


@pytest.mark.parametrize("q", (2, 3, 5))
def test_the_rates_of_a_feedback_circuit(q, monkeypatch):
    shots, means = 60_000, []
    for on in (True, False):
        switch(monkeypatch, on)
        seeded(8)
        det, obs = FeedbackProgram(circuit(q, True, 0.05)).sample_detectors(shots)
        means.append((np.concatenate((det, obs), axis=1) != 0).mean(axis=0))
    assert np.all(np.abs(means[0] - means[1]) < 5 * np.sqrt(0.5 / shots))
    assert means[0][:2].min() > 0.01


@pytest.mark.parametrize("q", (2, 3, 5))
def test_the_shot_that_a_feedback_circuit_leaves(q):
    _no_spare_qudit_shows(q)        # with the event samplers on


@pytest.mark.parametrize("frames", (False, True))
@pytest.mark.parametrize("q", (2, 3, 65537))
def test_a_dense_feedback_circuit(q, frames, monkeypatch):
    """Its rewritten circuit has frames with fills where its relations are too long, and follows the NumPy seed alone."""
    monkeypatch.setattr(_streams, "FRAMES", frames)
    monkeypatch.setattr(records, "_MOST_TERMS", (0, 0))
    monkeypatch.setattr(records, "_MOST_FOR_A_RECORD", 1)
    monkeypatch.setattr(records, "_MOST_FOR_A_GATE", ((1 << 31, 0),))
    n, rng, made = 120, random.Random(1), Circuit(120, q)
    made.add_gates("H", list(range(0, n, 2)))
    for _ in range(5 * n):
        made.add_gate("CNOT", *rng.sample(range(n), 2))
    made.add_gates("N1", list(range(n)), noise_channel="d", prob=0.02)
    made.add_gates("M", list(range(n)))
    made.add_gate("FEEDBACK", 1, rec=-1, pauli="X")
    made.add_gates("M", list(range(n)))
    found, shots = [], []
    for others in (1, 2):
        for program in (FeedbackProgram(made), FeedbackProgram(made)):
            seeded(9, others)
            found.append(program.sample_measurements(40).astype(np.int64))
            shots.append([[one.measurement_value for one in chain(*own)] for own in program.measurement_results])
        assert program._program.events is frames
    assert all(np.array_equal(found[0], rows) for rows in found) and all(shot == shots[0] for shot in shots)
    # The second round has the values of the first, and qudit 1 the last record more.
    rows = found[0]
    wanted = rows[:, :n].copy()
    wanted[:, 1] = (wanted[:, 1] + rows[:, n - 1]) % q
    assert rows[:, n - 1].any() and np.array_equal(rows[:, n:], wanted)
