"""The first `sample_measurements(1)` of a program, which takes its row from a shot or from the relations, before there is a plan."""
import copy
import pickle
import random
import subprocess
import sys
import threading
from functools import partial

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _frame_forward, _measurement_records, _object_shot, read_circuit, write_circuit
from sdim._circuit_object import held_core
from sdim.circuit import operations_of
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


def chain_code(q: int, checks: int, rounds: int, fresh: bool = False, noisy: bool = True) -> Circuit:
    """A repetition code without loops, with checks that are used again or come fresh in each round."""
    circuit = Circuit(checks + 1 + checks * (rounds if fresh else 1), q)
    for r in range(rounds):
        first = checks + 1 + (checks * r if fresh else 0)
        for i in range(checks):
            circuit.add_gate("RESET", first + i)
            if noisy:
                circuit.add_gate("N1", i, prob=0.02, noise_channel="d")
            circuit.add_gate("CNOT", i, first + i)
            circuit.add_gate("CNOT_INV", i + 1, first + i)
            circuit.add_gate("M", first + i)
    for i in range(checks + 1):
        circuit.add_gate("M_X" if i % 2 else "M", i)
    return circuit


def layered_code(q: int, checks: int, gates: int, rounds: int) -> Circuit:
    """Checks on so many neighbours of a line, in layers of gates as the circuits of codes have them."""
    circuit = Circuit(2 * checks + gates, q)
    for _ in range(rounds):
        circuit.add_gate("RESET", list(range(checks)))
        for a in range(checks, 2 * checks + gates):
            circuit.add_gate("N1", a, prob=0.02, noise_channel="d")
        for k in range(gates):
            for i in range(checks):
                circuit.add_gate("CNOT_INV" if k % 2 else "CNOT", checks + i + k, i)
        circuit.add_gate("M", list(range(checks)))
    circuit.add_gate("M", list(range(checks, 2 * checks + gates)))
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


def with_object(make):
    """A maker whose circuit has its object already, as after a call that made one. Other long circuits are planned without it."""
    def made():
        circuit = make()
        assert held_core(circuit) is not None
        return circuit
    return made


def ways(monkeypatch) -> list:
    """Notes for each later first call where its row came from: "shot" for the tableau, "search" for the relations or "plan"."""
    from sdim import _measurement_records as records

    found, own = [], records.first_row

    def first_row(*args):
        row = own(*args)
        found.append("plan" if row is None else "search")
        return row

    native = _backend._native()

    class Seen:
        def __getattr__(self, name):
            return getattr(native, name)

        @staticmethod
        def shot_row(*args):
            row = native.shot_row(*args)
            if row is not None:
                found.append("shot")
            return row

    backend = _object_shot._backend

    class Backend:
        def __getattr__(self, name):
            return getattr(backend, name)

        @staticmethod
        def _native():
            return Seen()

    monkeypatch.setattr(records, "first_row", first_row)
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
            same(*both_ways(with_object(make), seed, _reset_columns=reset_columns, **options))
    assert "search" in used and used.count("plan") < len(used) * 3 // 4       # large rates are left to a plan
    assert ("shot" in used) == (q == 2 and not reset_columns)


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


@pytest.mark.parametrize("reset_columns", [True, False])
@pytest.mark.parametrize("q", [2, 3, LARGE])
def test_small_codes_on_qubits_take_a_shot_and_others_a_search(q, reset_columns, monkeypatch):
    """A search leaves its relations to the next call, which makes the plan from them in the layout that it asks for."""
    from sdim import _measurement_records as records

    monkeypatch.setattr(records, "_PLAN_FIRST", 0)      # as at a large q, where long circuits are searched first too
    used, searches, own = ways(monkeypatch), [], records._search
    monkeypatch.setattr(records, "_search", lambda *args: searches.append(1) or own(*args))
    made = [(partial(layered_code, q, 8, 4, 12), True), (partial(layered_code, q, 8, 2, 12), True),
            (partial(layered_code, q, 8, 4, 80), False), (partial(chain_code, q, 8, 200), False), (partial(gauge_code, q, 40, 60), False)]
    for plain, shot in made:
        del used[:]
        same(*both_ways(plain, 3, _reset_columns=reset_columns))
        assert used == ["shot" if not reset_columns else "search"] * (shot and q == 2)      # the others have a plan from the store
        del used[:]
        make = with_object(plain)
        same(*both_ways(make, 3, _reset_columns=reset_columns))
        assert used == ["shot" if shot and q == 2 and not reset_columns else "search"]
        if used == ["search"]:
            del searches[:]
            program, later = Program(make()), Program(make())
            seeded(5)
            program.sample_measurements(1, _reset_columns=reset_columns)
            rows = program.sample_measurements(3, _reset_columns=reset_columns)
            assert len(searches) == 1 and "_record_search" not in program.__dict__
            later.__dict__["_first_row"] = True
            seeded(5)
            later.sample_measurements(1, _reset_columns=reset_columns)
            np.testing.assert_array_equal(later.sample_measurements(3, _reset_columns=reset_columns), rows)


@pytest.mark.parametrize("q", [2, 3, LARGE])
def test_the_layouts_in_turn_after_a_search(q, monkeypatch):
    monkeypatch.setattr(_measurement_records, "_PLAN_FIRST", 0)
    for first in True, False:
        for make in with_object(partial(gauge_code, q, 40, 60)), with_object(partial(chain_code, q, 3, 5)), partial(gauge_code, q, 40, 60):
            program, planned = Program(make()), Program(make())
            planned.__dict__["_first_row"] = True
            for one in program, planned:
                seeded(6)
                one.rows = [one.sample_measurements(1 + k % 2, _reset_columns=first ^ (k % 3 == 1)) for k in range(6)]
            for a, b in zip(program.rows, planned.rows):
                np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("text", [True, False])
def test_a_change_after_a_search(q, text, tmp_path, monkeypatch):
    """The next call has the rows of the circuit as it is then, and a copy of the program searches for itself."""
    monkeypatch.setattr(_measurement_records, "_PLAN_FIRST", 0)
    circuit = with_object(partial(gauge_code, q, 40, 60))()
    if text:
        write_circuit(circuit, str(tmp_path / "c.chp"))
        circuit = read_circuit(str(tmp_path / "c.chp"))
    program = Program(circuit)
    program.sample_measurements(1)
    assert "_record_search" in program.__dict__
    for twin in copy.copy(program), copy.deepcopy(program), pickle.loads(pickle.dumps(program)):
        assert "_record_search" not in twin.__dict__
    circuit.add_gate("H", 0)
    circuit.add_gate("M", 0)
    seeded(7)
    rows = program.sample_measurements(5)
    seeded(7)
    np.testing.assert_array_equal(Program(circuit).sample_measurements(5), rows)


@pytest.mark.parametrize("q", [2, 3])
def test_a_table_of_noise_that_changes_after_a_search(q, monkeypatch):
    monkeypatch.setattr(_measurement_records, "_PLAN_FIRST", 0)
    probs = canonical_pauli_probs({"X": 0.4}, q, 1)
    circuit = gauge_code(q, 40, 30)
    circuit.add_gate("N1", 0, pauli_probs=probs)
    circuit.add_gate("M", 0)
    held_core(circuit)
    program = Program(circuit)
    program.sample_measurements(1)
    for key in list(probs):
        probs[key] = 1.0 / len(probs)
    seeded(8)
    rows = program.sample_measurements(50)
    seeded(8)
    np.testing.assert_array_equal(Program(circuit).sample_measurements(50), rows)


@pytest.mark.parametrize("q", [2, 3])
def test_loops_take_a_plan(q, monkeypatch):
    used = ways(monkeypatch)
    for rounds in 600, 9000:
        del used[:]
        text = f"R 0 1 2\nREPEAT {rounds} {{\n DEPOLARIZE1(0.01) 0 2\n CX 0 1\n CX 2 1\n MR 1\n}}\nM 0 1 2"
        same(*both_ways(lambda: from_stim(text, dimension=q), 9))
        assert used in ([], ["plan"])


def test_noise_with_a_table_takes_a_plan(monkeypatch):
    used = ways(monkeypatch)

    def make():
        circuit = Circuit(2, 3)
        circuit.add_gate("N1", 0, pauli_probs=canonical_pauli_probs({"X": 0.4}, 3, 1))
        circuit.add_gate("M", [0, 1])
        return circuit
    same(*both_ways(with_object(make), 2))
    assert used == ["plan"]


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
@pytest.mark.parametrize("q", [2, 3])
def test_nothing_loads_under_a_lock(call, reset_columns, q):
    """
    A detector that isn't a sum needs sdim._circuit_core for an object, which a first call in a new process loads before it takes the locks.
    At q = 3 there is no object.
    """
    code = """
import builtins, sys
from sdim import Circuit, Program
c = Circuit(2, DIMENSION)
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
assert rows.shape[1] == 2 and ("sdim._circuit_core" in sys.modules) is (DIMENSION == 2)
assert not held, held
""".replace("CALL", call).replace("LAYOUT", str(reset_columns)).replace("DIMENSION", str(q))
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


@pytest.mark.parametrize("reset_columns", [True, False])
@pytest.mark.parametrize("q", [2, 3, LARGE])
def test_the_first_call_counts(q, reset_columns):
    """The table of a plan is made at the same call as if the first call had had a plan."""
    for make in partial(chain_code, q, 3, 5), with_object(partial(chain_code, q, 3, 5)), with_object(partial(gauge_code, q, 40, 60)):
        program, planned = Program(make()), Program(make())
        planned.__dict__["_first_row"] = 0
        for _ in range(6):
            for one in program, planned:
                seeded(4)
                one.rows = one.sample_measurements(1, _reset_columns=reset_columns)
            np.testing.assert_array_equal(program.rows, planned.rows)
            if "_record_plan" in program.__dict__:
                assert program._record_plan[1]._calls == planned._record_plan[1]._calls


def test_a_frame_that_has_no_rows_to_plan():
    from sdim import _measurement_records as records

    native, limits = _backend._native(), records._limits(3)
    store = chain_code(3, 3, 5)
    made, kinds = records._read_store(native, store, 7, 3)
    planned = native.planned_frame(made, records.ways_of(3), limits, kinds is not None, True)
    assert planned.state == "ready"
    for frame in made, None, object():
        with pytest.raises((TypeError, ValueError)):
            native.planned_frame(frame, records.ways_of(3), limits, False, True)
    small = Circuit(1, 3)
    small.add_gate("M", 0)
    other, _ = records._read_store(native, small, 1, 3)
    with pytest.raises(ValueError, match="another circuit"):
        native.planned_frame(other, records.ways_of(3), limits, False, True, planned)


@pytest.mark.parametrize("noisy", [True, False])
@pytest.mark.parametrize("q", [2, 3, 127, 131, LARGE])
def test_long_circuits_with_an_object(q, noisy, monkeypatch):
    """They are searched first only with noise and at a large q, where the values of a plan's row take longer."""
    used = ways(monkeypatch)
    for reset_columns in True, False:
        del used[:]
        make = partial(chain_code, q, 8, 200, noisy=noisy)
        same(*both_ways(with_object(make), 3, _reset_columns=reset_columns))
        if noisy:
            assert used == (["search"] if q > 128 else ["plan"])
        else:
            assert "search" not in used


@pytest.mark.parametrize("q", [2, 3, LARGE])
def test_texts_without_noise(q, tmp_path):
    """Which of them get a plan in the first call, with the rows and the state of a call with a plan."""
    for rounds, tiny in (3, True), (40, False), (200, False):
        write_circuit(chain_code(q, 8, rounds, noisy=False), str(tmp_path / "c.chp"))

        def make():
            return read_circuit(str(tmp_path / "c.chp"))
        for reset_columns in True, False:
            same(*both_ways(make, 5, _reset_columns=reset_columns))
            program = Program(make())
            program.sample_measurements(1, _reset_columns=reset_columns)
            if q > 2:       # the small ones have taken their row first, and then finished the plan
                assert "_record_plan" in program.__dict__ and ("_pending_reference" in program.__dict__)
            else:
                assert ("_record_plan" in program.__dict__) is (rounds == 200 and not reset_columns)
            assert _object_shot.takes_plan(operations_of(make()).unread[1][0], reset_columns) is (
                not tiny if q > 2 else rounds == 200 and not reset_columns)


@pytest.mark.parametrize("reset_columns", [True, False])
@pytest.mark.parametrize("noisy", [True, False])
@pytest.mark.parametrize("size", [200, 1000, 1100, 1600, 2400, 2600])
def test_dense_circuits_around_the_limits(size, noisy, reset_columns):
    """Random gates have a run for nearly each operation, so above 256 runs these circuits get a plan at once and no object."""
    def make():
        rng, circuit = random.Random(size), Circuit(6, 2)
        for k in range(size - 6):
            kind = rng.random()
            if kind < .1:
                circuit.add_gate("M" if k % 2 else "RESET", rng.randrange(6))
            elif kind < .5:
                circuit.add_gate("CNOT", *rng.sample(range(6), 2))
            elif noisy and kind < .6:
                circuit.add_gate("N1", rng.randrange(6), prob=.02, noise_channel="d")
            else:
                circuit.add_gate(rng.choice("HP"), rng.randrange(6))
        circuit.add_gate("M", list(range(6)))
        return circuit
    same(*both_ways(make, 5, _reset_columns=reset_columns))
    program = Program(make())
    program.sample_measurements(1, _reset_columns=reset_columns)
    assert (operations_of(program.circuits[0]).kept_core is not None) is (size == 200)
    assert ("_record_plan" in program.__dict__) is (size > 200 or reset_columns)     # a shot leaves it to the next call


@pytest.mark.parametrize("q", [2, 3])
def test_circuits_replaced_before_the_lock(q, monkeypatch):
    """A handler that empties the list of circuits after the first look at it doesn't make the call fail."""
    circuit = Circuit(2, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", [0, 1])
    program, own = Program(circuit), sys.modules["sdim.program"]._only_store

    def only_store(circuits):
        store = own(circuits)
        program.circuits = []
        return store
    monkeypatch.setattr("sdim.program._only_store", only_store)
    assert program.sample_measurements(1).shape == (1, 0)


@pytest.mark.parametrize("size", [1500, 1600, 4000, 4200])
def test_noisy_texts_with_reset_columns_plan_first(size, tmp_path):
    """On qubits with noise the limit for a plan in the first call is lower with the columns of RESET."""
    write_circuit(chain_code(2, 8, size // 40), str(tmp_path / "c.chp"))

    def make():
        return read_circuit(str(tmp_path / "c.chp"))
    core = operations_of(make()).unread[1][0]
    operations = core.totals()[0]
    assert abs(operations - size) < 64
    assert _object_shot.takes_plan(core, True) is (operations > 1536)
    assert _object_shot.takes_plan(core, False) is (operations > 4096)
    for reset_columns in True, False:
        same(*both_ways(make, 5, _reset_columns=reset_columns))


@pytest.mark.parametrize("noisy", [True, False])
def test_noise_is_told_by_the_store(noisy, monkeypatch):
    """`has_noise` gives the same from the extension and from the gates, before and after a gate is added."""
    circuit, native = chain_code(2, 3, 4, noisy=noisy), _backend._native()
    told = []
    for _ in range(2):
        told.append(_measurement_records.has_noise(circuit))
        with monkeypatch.context() as patch:
            patch.setattr(_backend, "_native", lambda: None)
            assert _measurement_records.has_noise(circuit) is told[-1]
        circuit.add_gate("N1", 0, prob=.1, noise_channel="d")
    assert told == [noisy, True]
    assert native is None or native.store_has_gate(operations_of(circuit), _measurement_records._NOISE_BYTES) is not False


@pytest.mark.parametrize("rounds", [40, 49])
def test_noisy_circuits_with_an_object_take_their_row_first(rounds):
    """The lower limit for texts is not for a second program on a circuit that has an object."""
    circuit = chain_code(2, 8, rounds)
    assert 1536 < native_counts(circuit) <= 2500
    assert held_core(circuit) is not None       # as a simulation makes it
    searches, own = [], _measurement_records._search
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_measurement_records, "_search", lambda *args: searches.append(len(args) > 6 and args[6]) or own(*args))
        Program(circuit).sample_measurements(1)
    assert searches == [True]       # the search of a first row, which stops before the plan


def native_counts(circuit) -> int:
    return _backend._native().store_counts(operations_of(circuit))[0]


def fresh_surface_code(d: int, rounds: int, noisy: bool = True) -> Circuit:
    """A rotated surface code on qubits with new ancillas in each round and, if `noisy`, a noise gate wherever an error can happen."""
    faces = [(r, c, (r + c) % 2) for r in range(d + 1) for c in range(d + 1)
             if 0 < r < d and 0 < c < d or r in (0, d) and 0 < c < d and (r + c) % 2 == 1 or c in (0, d) and 0 < r < d and (r + c) % 2 == 0]
    assert len(faces) == d * d - 1
    circuit = Circuit(d * d + rounds * len(faces), 2)

    def layer(name, *places):
        """A gate on each place, with the noise after all of them or before a measurement."""
        for late in (name != "M", name == "M"):
            for place in places:
                if late:
                    circuit.add_gate(name, *place)
                elif noisy:
                    for qubit in place:
                        circuit.add_gate("N1", qubit, prob=.001, noise_channel="d")
    data = [(qubit,) for qubit in range(d * d)]
    layer("RESET", *data)
    circuit.add_gate("TICK")
    for k in range(rounds):
        ancillas = range(d * d + k * len(faces), d * d + (k + 1) * len(faces))
        layer("RESET", *((ancilla,) for ancilla in ancillas))
        for place in data if noisy else ():
            circuit.add_gate("N1", *place, prob=.001, noise_channel="d")
        circuit.add_gate("TICK")
        turned = [(ancilla,) for ancilla, face in zip(ancillas, faces) if face[2]]
        for step in range(6):
            if step in (0, 5):
                layer("H_INV" if step else "H", *turned)
            else:
                pairs = []
                for ancilla, (r, c, x) in zip(ancillas, faces):
                    down, right = divmod(step - 1, 2) if x else divmod(step - 1, 2)[::-1]
                    row, column = r - 1 + down, c - 1 + right
                    if 0 <= row < d and 0 <= column < d:
                        pairs.append((ancilla, row * d + column) if x else (row * d + column, ancilla))
                layer("CNOT", *pairs)
            circuit.add_gate("TICK")
        layer("M", *((ancilla,) for ancilla in ancillas))
    layer("M", *data)
    return circuit


def test_a_surface_code_with_new_ancillas_keeps_its_shot(monkeypatch):
    """A d = 5 code made gate by gate, whose first call takes three times as long if a limit takes its tableau shot away."""
    used, make = ways(monkeypatch), partial(fresh_surface_code, 5, 5)
    circuit = make()
    for k in range(2302 - native_counts(circuit)):      # its detectors and its observable, which have no part in the limits but their number
        circuit.add_gate("TICK")
    assert native_counts(circuit) == 2302
    row = Program(circuit).sample_measurements(1, _reset_columns=False)
    assert used == ["shot"] and row.shape == (1, 145)
    del used[:]
    same(*both_ways(make, 5, _reset_columns=False))
    assert used == ["shot"]


@pytest.mark.parametrize("noisy, most", [(True, 2500), (False, 1536)])
def test_limits_of_codes_with_an_object(noisy, most, monkeypatch):
    """A code made gate by gate in layers has its first row from a shot up to a number of operations, and a plan at once above it."""
    used = ways(monkeypatch)
    for size in most, most + 1:
        circuit = fresh_surface_code(5, 5, noisy)
        for k in range(size - native_counts(circuit)):
            circuit.add_gate("TICK")
        assert native_counts(circuit) == size
        del used[:]
        Program(circuit).sample_measurements(1, _reset_columns=False)
        assert used == ["shot"] * (size == most)
        assert (operations_of(circuit).kept_core is not None) is (size == most)


@pytest.mark.parametrize("reset_columns", [True, False])
@pytest.mark.parametrize("rounds", [5, 20, 38, 39, 49, 50, 51, 61, 63])
def test_codes_ordered_by_check_have_a_plan_at_once(rounds, reset_columns, monkeypatch):
    """A tableau shot gives up on circuits with a run for each gate. Such a code gets no object for it then and isn't searched twice."""
    used, searches, own = ways(monkeypatch), [], _measurement_records._search
    monkeypatch.setattr(_measurement_records, "_search", lambda *args: searches.append(1) or own(*args))
    make = partial(chain_code, 2, 8, rounds)
    small = rounds == 5         # at most 256 operations, which always take the shot
    circuit = make()
    Program(circuit).sample_measurements(1, _reset_columns=reset_columns)
    assert (operations_of(circuit).kept_core is not None) is small
    assert used == (["search" if reset_columns else "shot"] if small else []) and len(searches) == (small and reset_columns)
    same(*both_ways(make, 207, _reset_columns=reset_columns))


def test_no_shot_is_refused_for_its_runs():
    """What `store_fits_shot` says about the rows of a store is what `shot_row` finds in the object of the same circuit."""
    native, seen = _backend._native(), set()
    names = ["H", "X", "M", "RESET", "CNOT", "N1", "DETECTOR", "TICK"]
    for seed in range(150):
        rng = random.Random(seed)
        circuit, longest = Circuit(40, 2), rng.choice([1, 2, 4, 8, 16])
        circuit.add_gate("M", 0)
        records, several = 1, rng.random() < .5
        for _ in range(1200 // longest):
            name = rng.choice(names if seed % 2 else [x for x in names if x != "CNOT"])      # a shot takes only pairs with a check
            for qubit in rng.sample(range(0, 40, 2), rng.randint(1, longest)):
                if name == "N1":
                    circuit.add_gate(name, qubit, prob=rng.choice([.01, .02]) if several else .01, noise_channel="d")
                elif name == "CNOT":
                    circuit.add_gate(name, qubit, qubit + 1)
                elif name == "DETECTOR":
                    circuit.add_gate("DETECTOR", expr=f"rec[-{rng.randint(1, records)}]")
                elif name == "TICK":
                    circuit.add_gate(name)
                else:
                    circuit.add_gate(name, qubit)
                    records += name == "M"
        store = operations_of(circuit)
        fits, counts = native.store_fits_shot(store, 40), native.store_counts(store)
        core = held_core(circuit)[0]
        runs = gate_runs(circuit)
        assert fits is (runs <= max(256, counts[0] // 3))
        row = native.shot_row(core, _measurement_records.ways_of(2), _backend.native_isa(), lambda: 5, True) if counts[0] <= 2500 else None
        assert fits or row is None
        seen.add((fits, row is not None))
    assert seen == {(True, True), (True, False), (False, False)}


def gate_runs(circuit) -> int:
    """The runs of equal gates in a circuit, without TICK and Paulis. A Pauli ends a run."""
    runs, last = 0, None
    for op in circuit.operations:
        if op.gate_name == "TICK":
            continue
        kind = None if op.gate_name == "X" else (op.gate_name, None if op.gate_name == "DETECTOR" else str(op.params))
        runs += kind is not None and kind != last
        last = kind
    return runs


@pytest.mark.parametrize("noisy", [True, False])
@pytest.mark.parametrize("text", [True, False])
@pytest.mark.parametrize("n", [1023, 1024, 40000])
def test_wide_circuits_with_noise_take_no_shot(n, text, noisy, monkeypatch):
    """The tableau of a shot grows with the square of the qubits, and the search for the relations doesn't."""
    def make():
        if text:
            return from_stim(("X_ERROR(0.1) 0\n" if noisy else "") + f"R 0\nX {n - 1}\nM 0 {n - 1}\n")
        circuit = Circuit(n, 2)
        if noisy:
            circuit.add_gate("N1", 0, prob=.1, noise_channel="f")
        circuit.add_gate("RESET", 0)
        circuit.add_gate("X", n - 1)
        circuit.add_gate("M", [0, n - 1])
        return circuit
    used = ways(monkeypatch)
    row = Program(make()).sample_measurements(1, dtype=np.int64, _reset_columns=False)
    assert row.tolist() == [[0, 1]]
    assert ("shot" in used) is (noisy and n < 1024)
    left = []
    for planned in False, True:         # without the reference, whose tableau is large here
        program = Program(make())
        if planned:
            program.__dict__["_first_row"] = True
        seeded(3)
        left.append([program.sample_measurements(shots, _reset_columns=False) for shots in (1, 1, 70)] + [random.random(), np.random.random()])
    same(*left)


@pytest.mark.parametrize("noisy", [True, False])
@pytest.mark.parametrize("operations", [100, 1200])
@pytest.mark.parametrize("n", [256, 257, 1023])
def test_wide_circuits_without_noise_take_no_shot(n, operations, noisy, monkeypatch):
    """Above 256 qubits their plan comes from the forms. It takes as long after a shot, so the first call makes it."""
    def make():
        rng, circuit = random.Random(n), Circuit(n, 2)
        for _ in range(operations // 25):
            circuit.add_gate(rng.choice(["H", "M", "RESET"]), rng.sample(range(n), 25))
            if noisy:
                circuit.add_gate("N1", rng.randrange(n), prob=.01, noise_channel="d")
        circuit.add_gate("M", list(range(0, n, 20)))
        return circuit
    make = with_object(make)
    used = ways(monkeypatch)
    rows = both_ways(make, 7, dtype=np.int64, _reset_columns=False)
    assert ("shot" in used) is (noisy or n == 256)
    assert ("plan" in used) is (not noisy and n > 256)
    same(*rows)


@pytest.mark.parametrize("change", ["copy", "deepcopy", "instructions"])
def test_a_search_goes_when_its_circuit_has_changed(change):
    """A first call at a large q keeps its search for the next call, and a call after an edit drops it."""
    program = Program(with_object(partial(chain_code, 131, 8, 110))())
    program.sample_measurements(1)
    assert "_record_search" in program.__dict__
    other = copy.deepcopy(program) if change == "deepcopy" else copy.copy(program) if change == "copy" else None
    if other is None:
        operations = program.circuits[0].operations
        operations.append(operations[0])
    else:
        program.circuits[0].add_gate("X", 0)
    fresh = Program(program.circuits[0].copy())
    assert program.sample_measurements(3).shape == fresh.sample_measurements(3).shape
    assert "_record_search" not in program.__dict__
