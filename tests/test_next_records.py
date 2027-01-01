"""
Calls of `Program.sample_measurements` for a few shots that native/src/next_records.cpp answers. They have to give the rows of the longer
way, take the same draws and leave the program in the same state, and they have to see every change since the call before.
"""
import copy
import pickle
import random
import threading

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _measurement_records as records, _object_shot, _streams, program as module, read_circuit, write_circuit
from sdim.tableau.tableau_prime import ExtendedTableau

from .test_measurement_records import seeded

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
PRIMES = (2, 3, 5, 257, 65537)


@pytest.fixture(autouse=True)
def streams(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)


def noisy(q, seed=1, n=5):
    circuit = Circuit(n, q)
    rng = random.Random(seed)
    for _ in range(4):
        for a in range(n):
            circuit.add_gate(rng.choice(("H", "P", "X")), a)
            circuit.add_gate("N1", a, noise_channel=rng.choice("dfp"), prob=.2)
        circuit.add_gate("CNOT", *rng.sample(range(n), 2))
        for a in range(n):
            circuit.add_gate(rng.choice(("M", "M_X", "RESET")), a)
    return circuit


def answered(monkeypatch):
    """The answers of the short way, as a list that grows: True for rows."""
    calls = records.next_calls()
    out = []

    class Counting:
        @staticmethod
        def next(*args):
            rows = calls.next(*args)
            out.append(rows is not None)
            return rows
    monkeypatch.setattr(module, "_RECORD_CALLS", Counting)
    monkeypatch.setattr(records, "next_calls", lambda: Counting)
    return out


def without(monkeypatch):
    monkeypatch.setattr(module, "_RECORD_CALLS", None)
    monkeypatch.setattr(records, "next_calls", lambda: None)
    monkeypatch.setattr(_object_shot, "first_row", lambda *args: None)


def session(program, calls, seed=3):
    """The rows of some calls, with the state of both generators after each and the shot that the last one leaves."""
    seeded(seed)
    out = []
    for shots, options in calls:
        rows = program.sample_measurements(shots, **options)
        out.append((rows.dtype.str, rows.shape, rows.flags.c_contiguous, rows.tobytes(), random.getstate(), np.random.get_state()[1].tobytes(),
                    np.random.get_state()[2]))
    shot = [[(m.measurement_value, m.deterministic) for of in qudit for m in of] for qudit in program.measurement_results]
    return out, shot


CALLS = [(1, {}), (1, {}), (3, {"dtype": np.uint32}), (64, {}), (1, {"dtype": "auto"}), (65, {"dtype": np.int32}), (300, {}), (512, {}), (2, {}),
         (513, {}), (4097, {}), (1, {})]


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("form", ("object", "file", "copy", "pickle"))
def test_the_rows_the_draws_and_the_shot_are_those_of_the_longer_way(q, form, monkeypatch, tmp_path):
    for seed in range(4):
        circuit = noisy(q, seed)
        if form == "file":
            write_circuit(circuit, str(tmp_path / "c.chp"))

        def fresh():
            if form == "file":
                return read_circuit(str(tmp_path / "c.chp"))
            return {"object": lambda: noisy(q, seed), "copy": lambda: copy.deepcopy(circuit),
                    "pickle": lambda: pickle.loads(pickle.dumps(circuit))}[form]()
        calls = CALLS + [(5, {"bit_packed": True}), (1, {"bit_packed": True}), (1, {})] * (q == 2)
        with monkeypatch.context() as patch:
            without(patch)
            wanted = session(Program(fresh()), calls)
        with monkeypatch.context() as patch:
            short = answered(patch)
            assert session(Program(fresh()), calls) == wanted
            if form in ("object", "file"):         # the others are compared with a copy in the longer way
                # All but the one with 4097 shots, and the first if that is one shot without a plan. At q > 2 the store gives a plan at once.
                assert sum(short) == len(calls) - 2 + (form == "object" and q > 2)


def changed_ways(q):
    def add(p): p.circuits[0].add_gate("M", 0)
    def noise(p): p.circuits[0].add_gate("N1", 0, noise_channel="d", prob=.5)
    def instruction(p): p.circuits[0].operations[0].params
    def replace(p): p.circuits[0] = noisy(q, 8)
    def append(p): p.append_circuit(noisy(q, 9))
    def operations(p): p.circuits[0].operations = list(noisy(q, 10).operations)
    def simulate(p): p.simulate()
    def results(p): p.measurement_results
    def tableau(p): p.stabilizer_tableau
    def start(p): p.initial_tableau = ExtendedTableau(5, q)
    def detectors(p): p.sample_detectors(2)
    def columns(p): p.sample_measurements(2, _reset_columns=False)
    return [value for value in locals().values() if callable(value)]


@pytest.mark.parametrize("q", (2, 3, 257))
def test_a_change_between_two_calls_is_seen(q, monkeypatch):
    for change in changed_ways(q):
        found = []
        for short in (False, True):
            with monkeypatch.context() as patch:
                if not short:
                    without(patch)
                program = Program(noisy(q))
                seeded(5)
                rows = [program.sample_measurements(2) for _ in range(2)]
                try:
                    change(program)
                    rows += [program.sample_measurements(2) for _ in range(3)]
                    end = [random.getrandbits(64), int(np.random.randint(1 << 60, dtype=np.int64))]
                except Exception as error:
                    end = [type(error), str(error)]
                found.append(([(r.shape, r.tobytes()) for r in rows], end))
        assert found[0] == found[1], change.__name__


@pytest.mark.parametrize("name, value", [("EVENTS", False), ("COMPOSITE", False)])
def test_a_switch_between_two_calls_counts(name, value, monkeypatch):
    program = Program(noisy(3))
    program.sample_measurements(1)
    short = answered(monkeypatch)
    program.sample_measurements(1)
    monkeypatch.setattr(_streams, name, value)
    program.sample_measurements(1)
    assert short[:2] == [True, False] and not any(short[1:])


def test_without_native_and_a_replaced_method_take_the_longer_way(monkeypatch):
    program = Program(noisy(3))
    program.sample_measurements(1)
    short = answered(monkeypatch)
    with _backend._without_native():
        program.sample_measurements(1)
    assert not any(short)
    monkeypatch.setattr(_backend, "_native", lambda: None)
    program.sample_measurements(1)
    assert not any(short)
    monkeypatch.undo()
    monkeypatch.setattr(_streams, "EVENTS", True)
    short = answered(monkeypatch)

    class Own(Program):
        def apply_gate(self, *args, **options):
            return super().apply_gate(*args, **options)

    class Plain(Program):
        pass
    for kind, taken in ((Own, False), (Plain, True)):
        del short[:]
        own = kind(noisy(3))
        for _ in range(3):
            own.sample_measurements(1)
        assert any(short) is taken


@pytest.mark.parametrize("options", [{"dtype": np.float64}, {"dtype": np.int8}, {"dtype": "x"}, {"bit_packed": True}, {"bit_packed": np.arange(2)}])
def test_wrong_arguments_give_the_same_error_and_draw_nothing(options, monkeypatch):
    errors = []
    for short in (False, True):
        with monkeypatch.context() as patch:
            if not short:
                without(patch)
            program = Program(noisy(257))
            seeded(1)
            program.sample_measurements(1)
            with pytest.raises(Exception) as error:
                program.sample_measurements(1, **options)
            errors.append((error.type, str(error.value), random.getrandbits(64), int(np.random.randint(1 << 60, dtype=np.int64))))
    assert errors[0] == errors[1]


def test_one_program_in_several_threads():
    circuit = noisy(3)
    program, failed = Program(circuit), []
    program.sample_measurements(1)

    def work():
        try:
            for k in range(300):
                rows = program.sample_measurements(1 + k % 3)
                assert rows.shape == (1 + k % 3, 20) and rows.min() >= 0 and rows.max() < 3
        except BaseException as error:
            failed.append(error)
    threads = [threading.Thread(target=work) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failed


def test_a_call_gives_the_lock_back_after_an_error(monkeypatch):
    program = Program(noisy(3))
    program.sample_measurements(1)

    def broken():
        raise OSError("no seed")
    from sdim import _frame_forward
    monkeypatch.setattr(_frame_forward, "_draw_seed", broken)
    with pytest.raises(OSError, match="no seed"):
        program.sample_measurements(1)
    free = []
    thread = threading.Thread(target=lambda: free.append(program._lock.acquire(blocking=False)))
    thread.start()
    thread.join()
    assert free == [True]


class _Slotted:
    __slots__ = ("num_qudits", "dimension", "operations", "gate_data")


@pytest.mark.parametrize("q", (2, 3))
def test_circuits_without_a_dict(q):
    source = Circuit(2, q)
    source.add_gate("H", 0)
    source.add_gate("CNOT", 0, 1)
    source.add_gate("M", [0, 1])
    circuit = _Slotted()
    circuit.num_qudits, circuit.dimension, circuit.gate_data = 2, q, source.gate_data
    circuit.operations = list(source.operations)
    rows = []
    for each in source, circuit:
        np.random.seed(5)
        random.seed(5)
        program = Program(each)
        rows.append([program.sample_measurements(3).tolist() for _ in range(4)])
    assert rows[0] == rows[1]


@pytest.mark.parametrize("q", (2, 3))
def test_a_large_output_leaves_the_short_way(q, monkeypatch):
    """Above 512 shots at most 8 MiB is for one thread."""
    circuit = Circuit(20, q)
    for a in range(20):
        circuit.add_gate("H", a)
    for _ in range(40):
        for a in range(20):
            circuit.add_gate("M", a)
    answers = answered(monkeypatch)
    program = Program(circuit)
    program.sample_measurements(1)
    del answers[:]
    # 800 records in a shot, 8 bytes each.
    rows = [program.sample_measurements(shots) for shots in (1, 512, 1000, 1400, 4096)]
    assert answers == [True, True, True, False, False]
    del answers[:]
    program.sample_measurements(1000, dtype="auto")
    assert answers == [True]
    without(monkeypatch)
    assert [r.shape for r in rows] == [(shots, 800) for shots in (1, 512, 1000, 1400, 4096)]
