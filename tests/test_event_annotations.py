"""Annotations do nothing, so with sdim._streams.EVENTS a circuit has the rows of the same circuit without them."""

import random

import numpy as np
import pytest

from sdim import Circuit, Program, _streams, gatedata

LAST = {"OUTPUT_QUBITS": {"name": "out", "qudits": [0, 2]}, "DECISION": {"index": 0, "rec": "rec[-1]"},
        "PAULI_EXPECTATION": {"index": 3, "pauli": "Z0*Z2", "expr": "rec[-1]"}}
BETWEEN = {"I_ERROR": {"qudits": [0], "args": [0.25]}, "II_ERROR": {"qudits": [0, 1], "args": [0.25]}}
DECLARED = (*LAST, *BETWEEN)


@pytest.fixture(autouse=True)
def events(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(gatedata, "_IDENTITY_ERRORS", True)


def as_lists(made):
    """The numbers of an array, or of nested lists of arrays or measurement results."""
    if isinstance(made, dict):
        return {key: as_lists(value) for key, value in made.items()}
    if isinstance(made, (list, tuple)):
        return [as_lists(x) for x in made]
    return made.tolist() if isinstance(made, np.ndarray) else getattr(made, "measurement_value", made)


def circuit(q, noise, names):
    """Three rounds of checks with these annotations between the gates and at the end."""
    c = Circuit(5, q)

    def note(params):
        for name in params:
            if name in names:
                c.add_gate(name, **params[name])
    for r in range(3):
        note(BETWEEN)
        c.add_gate("H", 4)
        c.add_gate("CNOT", [0, 2], [1, 3])
        note(BETWEEN)
        if noise:
            c.add_gate("N1", [0, 1, 4], noise_channel="d", prob=0.2)
        c.add_gate("CNOT", 4, 1)
        c.add_gate("M", [1, 3])
        c.add_gate("DETECTOR", expr="rec[-1]" if r == 0 else "rec[-1] - rec[-3]")
    c.add_gate("M", [0, 2, 4])
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    note({**BETWEEN, **LAST})
    return c


@pytest.mark.parametrize("q", (2, 3, 5, 7, 65537, 2147483629))
@pytest.mark.parametrize("noise", (False, True))
@pytest.mark.parametrize("names", [(name,) for name in DECLARED] + [DECLARED], ids="+".join)
def test_annotations_do_not_change_a_row(q, noise, names):
    calls = [lambda p, n: p.sample_measurements(n), lambda p, n: p.sample_detectors(n),
             lambda p, n: p.simulate(shots=n + 1),
             lambda p, n: list(p.iter_measurements(n, chunk_size=100))]
    for call in calls:
        for listed in (False, True):        # a circuit whose operations were read has a list of them
            rows = []
            for extra in ((), names):
                c = circuit(q, noise, extra)
                assert not listed or c.operations
                program = Program(c)
                random.seed(7)
                np.random.seed(7)
                rows.append([as_lists(call(program, n)) for n in (1, 40, 700)])
            assert rows[0] == rows[1]
