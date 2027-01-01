"""The first `sample_measurements(1)` of a program, which takes its row from one shot and not from a plan."""
import copy
import pickle
import random
import subprocess
import sys
import threading
from functools import partial

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _frame_forward, _object_shot, read_circuit, write_circuit
from sdim.pauli_channel import canonical_pauli_probs
from sdim.stim_io import from_stim

NATIVE = _backend._native() is not None
LARGE = 2147483647
pytestmark = pytest.mark.skipif(not NATIVE, reason="the shot is in the extension")


def seeded(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)


def random_circuit(q: int, n: int, operations: int, seed: int, noise: float = 0.1) -> Circuit:
    draw = random.Random(seed)
    circuit = Circuit(n, q)
    for _ in range(operations):
        kind, a = draw.random(), draw.randrange(n)
        if kind < 0.2:
            circuit.add_gate(draw.choice(["M", "M_X", "RESET"]), a)
        elif kind < 0.2 + noise:
            circuit.add_gate("N1", a, prob=draw.choice([0.0, 0.05, 0.5, 1.0]), noise_channel=draw.choice("dfp"))
        elif kind < 0.25 + noise and n > 1:
            circuit.add_gate("N2", a, (a + 1) % n, prob=0.2)
        elif kind < 0.6 + noise and n > 1:
            circuit.add_gate(draw.choice(["CNOT", "CNOT_INV", "CZ", "SWAP"]), a, (a + draw.randrange(1, n)) % n)
        else:
            circuit.add_gate(draw.choice(["H", "H_INV", "P", "P_INV", "X", "Z"]), a)
    return circuit


def chain_code(q: int, checks: int, rounds: int, fresh: bool = False) -> Circuit:
    """A repetition code without loops, with checks that are used again or come fresh in each round."""
    circuit = Circuit(checks + 1 + checks * (rounds if fresh else 1), q)
    for r in range(rounds):
        first = checks + 1 + (checks * r if fresh else 0)
        for i in range(checks):
            circuit.add_gate("RESET", first + i)
            circuit.add_gate("N1", i, prob=0.02, noise_channel="d")
            circuit.add_gate("CNOT", i, first + i)
            circuit.add_gate("CNOT_INV", i + 1, first + i)
            circuit.add_gate("M", first + i)
    for i in range(checks + 1):
        circuit.add_gate("M_X" if i % 2 else "M", i)
    return circuit


def gauge_code(q: int, checks: int, rounds: int) -> Circuit:
    """Checks of two kinds in turn that don't commute, so that they are random in every round."""
    circuit = Circuit(2 * checks, q)
    for r in range(rounds):
        for a in range(checks):
            circuit.add_gate("RESET", checks + a)
            circuit.add_gate("N1", a, prob=0.02, noise_channel="d")
            if r % 2:
                circuit.add_gate("H", a)
        for a in range(checks):
            circuit.add_gate("CNOT", a, checks + a)
            circuit.add_gate("CNOT_INV", (a + 1) % checks, checks + a)
        for a in range(checks):
            circuit.add_gate("M", checks + a)
            if r % 2:
                circuit.add_gate("H_INV", a)
    return circuit


def ways(monkeypatch) -> list:
    """Notes for each later `shot_row` whether it gave a row, or "seed" if it stopped."""
    native, found = _backend._native(), []

    class Seen:
        def __getattr__(self, name):
            return getattr(native, name)

        @staticmethod
        def shot_row(*args):
            row = native.shot_row(*args)
            found.append("seed" if type(row) is int else row is not None)
            return row

    seen = Seen()
    own = _object_shot._backend

    class Backend:
        def __getattr__(self, name):
            return getattr(own, name)

        @staticmethod
        def _native():
            return seen

    monkeypatch.setattr(_object_shot, "_backend", Backend())
    return found


def both_ways(make, seed: int, **options) -> tuple:
    """What a first call and a call with a plan give and leave, on the circuit of make()."""
    left = []
    for planned in False, True:
        program = Program(make())
        if planned:
            program.__dict__["_first_row"] = True      # as if there had been a first call
        seeded(seed)
        row = program.sample_measurements(1, **options)
        after = random.random(), np.random.random()
        again = program.sample_measurements(70, **options)
        left.append((row, after, again, str(program.measurement_results)))
        assert "_record_plan" in program.__dict__
    return left


def same(one: tuple, two: tuple) -> None:
    for a, b in zip(one, two):
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape and a.flags.c_contiguous and a.flags.writeable
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b


@pytest.mark.parametrize("reset_columns", [True, False])
@pytest.mark.parametrize("q", [2, 3, 5, 257, LARGE])
def test_the_row_is_that_of_the_plan(q, reset_columns, monkeypatch):
    used = ways(monkeypatch)
    for seed in range(24):
        make = partial(random_circuit, q, 1 + seed % 7, (3, 40, 300)[seed % 3], seed, 0.1 * (seed % 4 > 0))
        types = [{}, {"dtype": "auto"}, {"dtype": np.uint32}] + [{"bit_packed": True}, {"dtype": np.uint8}] * (q == 2)
        for options in types:
            same(*both_ways(make, seed, _reset_columns=reset_columns, **options))
    assert used.count(True) > len(used) // 4      # large rates are left to a plan


TEXTS = ("R 0 1\nH 0\nCX 0 1\nM 0 1\nR 1", "M 0\nR 0", "R 0 1 2", "H 0\nX_ERROR(0.5) 0", "MR 0 1\nH 0\nMR 0\nDEPOLARIZE1(0.3) 0\nM 0 1",
         "H 0\nMXX 0 1\nDEPOLARIZE2(0.2) 0 1\nMZZ 0 1\nMPP X0*X1*Z2\nR 2\nM 0 1 2",
         "R 0 1 2\nREPEAT 40 {\n H 1\n CX 1 0 1 2\n DEPOLARIZE1(0.05) 0 1 2\n H 1\n MR 1\n REPEAT 3 {\n  R 2\n  M 2\n }\n}\nM 0 1 2",
         "H 0\nM 0\nX_ERROR(0.1) 1\nCX rec[-1] 1\nM 1\nR 0")


@pytest.mark.parametrize("reset_columns", [True, False])
@pytest.mark.parametrize("text", TEXTS)
def test_texts(text, reset_columns):
    def outcome(planned):
        program = Program(from_stim(text))
        if planned:
            program.__dict__["_first_row"] = True
        seeded(5)
        rows = [program.sample_measurements(1, _reset_columns=reset_columns, bit_packed=packed) for packed in (False, True)]
        return *rows, random.random(), np.random.random()

    try:
        wanted = outcome(True)
    except ValueError as error:
        with pytest.raises(type(error)) as found:
            outcome(False)
        assert str(found.value) == str(error)
        return
    same(outcome(False), wanted)


@pytest.mark.parametrize("q", [2, 3, LARGE])
def test_codes_take_one_shot_and_long_dense_circuits_a_plan(q, monkeypatch):
    used = ways(monkeypatch)
    for make, asked in ((partial(chain_code, q, 8, 90), [True]), (partial(chain_code, q, 8, 90, True), [True]),
                        (partial(random_circuit, q, 20, 3000, 1, 0.0), [False]), (partial(chain_code, q, 40, 200), [])):
        del used[:]
        same(*both_ways(make, 3, _reset_columns=False))
        assert used == asked


@pytest.mark.parametrize("reset_columns", [True, False])
@pytest.mark.parametrize("q", [2, 3, LARGE])
def test_a_shot_with_many_random_outcomes_stops(q, reset_columns, monkeypatch):
    """The plan then gives the row for the same draw, and the whole shot does if there is no plan."""
    from sdim import _measurement_records as records

    used, make = ways(monkeypatch), partial(gauge_code, q, 20, 8)
    for options in [{}, {"dtype": "auto"}, {"dtype": np.uint32}] + [{"bit_packed": True}] * (q == 2):
        same(*both_ways(make, 4, _reset_columns=reset_columns, **options))
    assert used == ["seed"] * len(used) and used
    del used[:]
    monkeypatch.setattr(records, "_kept_plan", lambda *args, **kwargs: None)
    seeded(4)
    program = Program(make())
    row = program.sample_measurements(1, _reset_columns=reset_columns)
    after, left = (random.random(), np.random.random()), str(program.measurement_results)
    monkeypatch.undo()
    assert used == ["seed", True]
    program = Program(make())
    program.__dict__["_first_row"] = True
    seeded(4)
    same((row, after, left), (program.sample_measurements(1, _reset_columns=reset_columns), (random.random(), np.random.random()),
                              str(program.measurement_results)))


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("text", [True, False])
def test_a_change_after_a_shot_has_stopped(q, text, monkeypatch, tmp_path):
    """The row is that of the circuit from before, as if the change came after the call."""
    def make():
        if not text:
            return gauge_code(q, 20, 8)
        write_circuit(gauge_code(q, 20, 8), str(tmp_path / "c.chp"))
        return read_circuit(str(tmp_path / "c.chp"))

    seeded(4)
    wanted = Program(make()).sample_measurements(1), random.random(), np.random.random()
    circuit, own = make(), _object_shot.planned_row
    program = Program(circuit)

    def change(*args):
        circuit.add_gate("M", 0)
        return own(*args)
    monkeypatch.setattr(_object_shot, "planned_row", change)
    seeded(4)
    same((program.sample_measurements(1), random.random(), np.random.random()), wanted)
    assert program.sample_measurements(1).shape[1] == wanted[0].shape[1] + 1


def test_noise_with_a_table_takes_a_plan(monkeypatch):
    used = ways(monkeypatch)

    def make():
        circuit = Circuit(2, 3)
        circuit.add_gate("N1", 0, pauli_probs=canonical_pauli_probs({"X": 0.4}, 3, 1))
        circuit.add_gate("M", [0, 1])
        return circuit
    same(*both_ways(make, 2))
    assert used == [False]


@pytest.mark.parametrize("q", [2, 3, LARGE])
def test_a_change_after_the_call(q):
    """The shot without noise that the call leaves is that of the circuit as it was."""
    left = []
    for changes in False, True:
        circuit = random_circuit(q, 5, 200, 8)
        program = Program(circuit)
        seeded(1)
        row = program.sample_measurements(1)
        if changes:
            circuit.add_gate("H", 0)
            circuit.add_gate("M", 0)
        left.append((row, str(program.measurement_results)))
        seeded(2)
        fresh = Program(circuit)
        wanted = fresh.sample_measurements(3)
        seeded(2)
        np.testing.assert_array_equal(program.sample_measurements(3), wanted)
    same(*left)


@pytest.mark.parametrize("q", [2, 3])
def test_copies_and_pickles(q):
    circuit = random_circuit(q, 5, 200, 9)
    program = Program(circuit)
    seeded(1)
    row = program.sample_measurements(1)
    for made in copy.deepcopy(program), pickle.loads(pickle.dumps(program)), copy.copy(program):
        seeded(1)
        np.testing.assert_array_equal(made.sample_measurements(1), row)
        assert str(made.measurement_results) == str(Program.measurement_results.fget(made))


@pytest.mark.parametrize("q", [2, 3])
def test_an_interrupted_draw_changes_nothing(q, monkeypatch):
    circuit = random_circuit(q, 5, 200, 10)
    program = Program(circuit)
    with monkeypatch.context() as patch:
        def stop():
            raise KeyboardInterrupt
        patch.setattr(_frame_forward, "_draw_seed", stop)
        with pytest.raises(KeyboardInterrupt):
            program.sample_measurements(1)
    assert program.measurement_results == [] and program._lock.acquire(blocking=False)
    program._lock.release()
    seeded(4)
    row = program.sample_measurements(1)
    seeded(4)
    np.testing.assert_array_equal(Program(circuit).sample_measurements(1), row)


@pytest.mark.parametrize("q", [2, 3])
def test_first_calls_from_threads_while_the_circuit_grows(q):
    """Each row is one of the circuit before or after an added gate."""
    for _ in range(20):
        circuit = random_circuit(q, 5, 200, 11)
        before = Program(circuit).sample_measurements(1).shape[1]
        programs = [Program(circuit) for _ in range(3)]
        start, widths, errors = threading.Barrier(4), [], []

        def call(program):
            try:
                start.wait()
                widths.extend(program.sample_measurements(1).shape[1] for _ in range(3))
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=call, args=(program,)) for program in programs]
        for thread in threads:
            thread.start()
        start.wait()
        for _ in range(5):
            circuit.add_gate("M", 0)
        for thread in threads:
            thread.join()
        assert not errors and set(widths) <= set(range(before, before + 6))
        assert Program(circuit).sample_measurements(1).shape == (1, before + 5)


@pytest.mark.parametrize("q", [2, 3])
def test_a_first_call_of_some_more_shots(q, monkeypatch):
    """A small output takes the short way, and has the rows of the other one."""
    from sdim import _measurement_records as records

    circuit = random_circuit(q, 5, 200, 12)
    made, own = [], records.few_records
    monkeypatch.setattr(records, "few_records", lambda *args: made.append(own(*args)) or made[-1])
    seeded(1)
    rows = Program(circuit).sample_measurements(1000)
    assert made[0] is rows
    monkeypatch.setattr(records, "few_records", lambda *args: None)
    seeded(1)
    np.testing.assert_array_equal(Program(circuit).sample_measurements(1000), rows)


@pytest.mark.parametrize("q, dtype, around", [(2, np.int64, False), (2, np.uint8, False), (3, np.int64, False), (3, np.int32, False),
                                              (3, np.uint8, True), (257, np.uint16, True), (LARGE, np.int64, True)])
def test_how_new_pages_are_written(q, dtype, around, monkeypatch):
    """Pages that were touched before go around the caches, and new ones only with values that are not widened. The rows are the same."""
    from sdim import _measurement_records as records

    plan = records.record_sampler(Program(random_circuit(q, 5, 200, 13)), 9000, False)[0].plan
    seen, fill, shifted = [], type(plan).fill, plan.rows is not None and plan.rows._shifted(_backend.native_isa())
    monkeypatch.setattr(type(plan), "fill", lambda self, *args: seen.append(args[4]) or fill(self, *args))
    monkeypatch.setattr(_backend, "streams", lambda row_bytes, size: True)
    outs = []
    for warm in True, False:
        out = np.empty((9000, plan.columns), dtype=dtype)
        records.RecordShots(plan, _backend._native().seed_stream_key(5), 9000).fill((0, 9000), out, False, 1, warm)
        outs.append(out)
    np.testing.assert_array_equal(*outs)
    assert seen == [True, around and not shifted]


@pytest.mark.parametrize("call", ["sample_measurements(1", "sample_measurements(64", "sample_measurements(6000",
                                  "iter_measurements(64, chunk_size=10"])
@pytest.mark.parametrize("reset_columns", [True, False])
def test_nothing_loads_under_a_lock(call, reset_columns):
    """A detector that isn't a sum needs sdim._circuit_core, which a first call in a new process loads before it takes the locks."""
    code = """
import builtins, sys
from sdim import Circuit, Program
c = Circuit(2, 3)
c.add_gate("H", 0)
c.add_gate("M", [0, 1])
c.add_gate("DETECTOR", expr="rec[-1] * rec[-2]")
p = Program(c)
own, held = builtins.__import__, []
def load(name, *args, **kwargs):
    before = set(sys.modules)
    made = own(name, *args, **kwargs)
    if set(sys.modules) - before and (p._lock._is_owned() or c.__dict__["operations"].lock._is_owned()):
        held.append(name)
    return made
builtins.__import__ = load
made = p.CALL, _reset_columns=LAYOUT)
builtins.__import__ = own
rows = made if hasattr(made, "shape") else next(made)
assert rows.shape[1] == 2 and "sdim._circuit_core" in sys.modules
assert not held, held
""".replace("CALL", call).replace("LAYOUT", str(reset_columns))
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@pytest.mark.parametrize("q", [2, 3])
def test_a_program_that_has_been_refused_a_plan(q, monkeypatch):
    from sdim import _form_shots
    from sdim import _measurement_records as records

    monkeypatch.setattr(records, "_MOST_TERMS", (1, 0))
    monkeypatch.setattr(records, "_MOST_FOR_A_GATE", ())
    monkeypatch.setattr(records, "_MOST_FOR_A_RECORD", 0)
    monkeypatch.setattr(_form_shots, "form_plan", lambda *args, **kwargs: None)
    for seed in range(6):
        circuit = random_circuit(q, 6, 300, seed)
        program = Program(circuit)
        seeded(seed)
        row = program.sample_measurements(1)
        other = Program(circuit)
        other.__dict__["_first_row"] = True
        seeded(seed)
        np.testing.assert_array_equal(other.sample_measurements(1), row)
        assert "_record_refused" in other.__dict__
