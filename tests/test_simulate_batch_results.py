"""The result objects of simulate with several shots, made by the extension, against those of the Python loop."""

import copy
import pickle
import random

import numpy as np
import pytest

import sdim.program as program_module
from sdim import Circuit, Program, _backend
from sdim.tableau.dataclasses import MeasurementResult

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None or not hasattr(native, "extend_results"), reason="needs the extension")


def circuit(q: int) -> Circuit:
    made = Circuit(4, q)
    made.add_gate("H", 0)
    made.add_gate("CNOT", 0, 1)
    made.add_gates("N1", [0, 1, 2], noise_channel="d", prob=0.3)
    made.add_gates("M", [0, 1, 2])
    made.add_gate("RESET", 1)
    made.add_gate("M_X", 0)
    made.add_gate("M", 1)       # qudit 3 has no round
    return made


def simulated(q: int, shots: int):
    random.seed(5)
    np.random.seed(5)
    program = Program(circuit(q))
    return program.simulate(shots=shots)[0], program


@pytest.mark.parametrize("q", (2, 3, 4, 6, 257, 65537, 2147483629))
@pytest.mark.parametrize("shots", (2, 3, 300))
def test_equal_to_the_python_loop(q, shots, monkeypatch):
    calls = []

    class Counted:
        def __getattr__(self, name):
            if name == "extend_results":
                return lambda *args: calls.append(1) or native.extend_results(*args)
            return getattr(native, name)
    with monkeypatch.context() as patch:
        patch.setattr(_backend, "_native", lambda: Counted())
        fast, program = simulated(q, shots)
    assert calls and fast is program.measurement_results
    monkeypatch.setattr(program_module, "_fast_result_class", lambda cls: False)
    slow, _ = simulated(q, shots)
    assert fast == slow and repr(fast) == repr(slow)
    assert [len(own) for own in fast] == [2, 3, 1, 0] and all(len(row) == shots for own in fast for row in own)
    for own, other in zip(fast, slow):
        for row, expected in zip(own, other):
            for one, two in zip(row, expected):
                assert type(one) is MeasurementResult and list(vars(one).items()) == list(vars(two).items())
                assert [type(value) for value in vars(one).values()] == [type(value) for value in vars(two).values()]
    assert pickle.loads(pickle.dumps(fast)) == copy.deepcopy(fast) == fast


def test_a_replaced_result_class_is_called(monkeypatch):
    made = []

    class Own(MeasurementResult):
        def __init__(self, *args):
            made.append(args)
            super().__init__(*args)
    monkeypatch.setattr(program_module, "MeasurementResult", Own)
    results, _ = simulated(3, 9)
    assert len(made) >= 6 * 8 and all(type(one) is Own for one in results[0][0][1:])


def int64(values) -> np.ndarray:
    """The type that `extend_results` takes, which is not the default of NumPy 1 on Windows."""
    return np.array(values, dtype=np.int64)


def arguments(**changed) -> list:
    given = dict(cls=MeasurementResult, results=[[[], []], [[]]], qudits=int64([0, 1, 0]), rounds=int64([0, 0, 5]),
                 deterministic=np.array([True, False, True]), reference=int64([0, 2, 1]),
                 records=np.array([[1, 2], [1, 0], [1, 1]], dtype=np.int32), dimension=3)
    given.update(changed)
    return list(given.values())


def test_rounds_and_values():
    args = arguments()
    assert native.extend_results(*args) is True
    values = [[[(one.qudit_index, one.deterministic, one.measurement_value) for one in row] for row in own]
              for own in args[1]]
    assert values == [[[(0, True, 1), (0, True, 2)], []], [[(1, False, 0), (1, False, 2)]]]     # and none for round 5


@pytest.mark.parametrize("changed", (dict(qudits=int64([0, 2, 0])), dict(qudits=int64([0, -1, 0])),
                                     dict(rounds=int64([0, -1, 0])), dict(results=([[], []], [[]])),
                                     dict(results=[[[], ()], [()]])))
def test_other_lists_are_left_alone(changed):
    args = arguments(**changed)
    before = copy.deepcopy(args[1])
    assert native.extend_results(*args) is False and args[1] == before


@pytest.mark.parametrize("changed, error", (
    (dict(rounds=int64([0])), ValueError), (dict(reference=int64([0, 1])), ValueError),
    (dict(dimension=0), ValueError), (dict(dimension=1 << 31), ValueError), (dict(cls=int), TypeError),
    (dict(cls=3), TypeError), (dict(records=np.zeros((3, 2))), TypeError)))
def test_wrong_arguments_raise(changed, error):
    args = arguments(**changed)
    with pytest.raises(error):
        native.extend_results(*args)
    assert not any(row for own in args[1] for row in own)
