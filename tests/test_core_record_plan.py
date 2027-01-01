"""sample_measurements on a circuit from a text, whose plan comes from the object of the circuit, gives the rows of the way through arrays."""
import pathlib
import pickle
import random
import signal
import sys
import threading

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _streams, read_circuit
from sdim import _measurement_records as records
from sdim._circuit_object import held_core
from sdim.circuit import operations_of
from sdim.stim_io import from_stim

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from .test_core_detectors import forms  # noqa: E402
from .test_core_of_store import add_sums, held_of, named  # noqa: E402
from .test_measurement_records import LARGE, MIXING, dense_circuit, ladder_circuit  # noqa: E402
from .test_noisy_core_shot import random_circuit  # noqa: E402

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")
ROUNDS = "R 0 1\nH 0\nREPEAT 40 {\nCX 0 1\nDEPOLARIZE2(0.05) 0 1\nMR 1\nDETECTOR rec[-1]\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"


@pytest.fixture(autouse=True)
def short_texts_too(monkeypatch):
    monkeypatch.setattr("sdim.circuit_io._SMALL_TEXT", 0)
    monkeypatch.setattr(_streams, "COMPOSITE", True)


def told(program, calls, change=None):
    """What calls of a program give and leave behind."""
    out = []
    for i, (shots, options) in enumerate(calls):
        if i == 2 and change:
            change(program.circuits[0])
        random.seed(shots)
        np.random.seed(shots)
        rows = program.sample_measurements(shots, **options)
        out += (rows.dtype, rows.shape, rows.tobytes()), (random.random(), np.random.random())
    out.append(repr(program.measurement_results))
    tableau = program.stabilizer_tableau
    out.append({name: np.asarray(value).tolist() for name, value in vars(tableau).items() if isinstance(value, np.ndarray)})
    return out


def counted(monkeypatch):
    """The plans that come from an object from now on."""
    plans, way, core_plan = [], records.CoreRecordPlan, records._core_plan

    def plan(*args):
        plans.append(way(*args))
        return plans[-1]

    def refused(*args):
        found = core_plan(*args)
        if found is not None and found[1] is records.STOPPED:
            plans.append(found[1])
        return found
    monkeypatch.setattr(records, "CoreRecordPlan", plan)
    monkeypatch.setattr(records, "_core_plan", refused)
    return plans


def by_arrays(monkeypatch, make, *args):
    with monkeypatch.context() as patch:
        patch.setattr(records, "_core_plan", lambda *args: None)
        patch.setattr(records, "_store_plan", lambda *args: None)
        return told(make(), *args)


CALLS = [(1, {}), (1, {}), (3, {"dtype": "auto"}), (300, {}), (1300, {"chunk_size": 100}), (1, {"dtype": np.uint32}), (2, {})]


def any_circuit(rng, q, noise, tables):
    """A random_circuit, without its noise if asked for, and without MUL at composite q, where not every factor is allowed."""
    circuit = random_circuit(rng, 2 if q in (4, 6) else q, rng.choice([2, 5]), rng.choice([10, 80]), tables)
    out = Circuit(circuit.num_qudits, q)
    for op in circuit.operations:
        if noise or op.gate_id not in (17, 18):
            out.add_gate(op.gate_name, op.qudit_index, op.target_index, **(op.params or {}))
    return out


@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("q", [2, 3, 4, 6, 257, 65537])
def test_random_circuits(q, noise, monkeypatch, tmp_path):
    rng, plans = random.Random(q), counted(monkeypatch)
    for k in range(8):
        circuit = any_circuit(rng, q, noise, noise and k > 4 and q in (2, 3))
        if q in (2, 3, 257, 65537):
            add_sums(circuit, rng, q, held_of(circuit).core.totals()[1], k % 3 == 0)
        circuit = named(circuit * (1 + 3 * (k % 2)))
        calls = CALLS + ([(n, {"bit_packed": True}) for n in (1, 3, 1300)] if q == 2 else [])
        want = by_arrays(monkeypatch, lambda: Program(circuit), calls)
        for made in forms(circuit, tmp_path).values():
            assert told(Program(made), calls) == want
    assert bool(plans) is (q not in (4, 6))


@pytest.mark.parametrize("q", [2, 3, 7])
def test_the_plan_is_that_of_the_arrays(q, monkeypatch):
    plans = counted(monkeypatch)
    for text in ROUNDS, ROUNDS.replace("DEPOLARIZE2(0.05) 0 1\n", ""), "M 0\nM 0\n", "H 0\nM 0\n", "H 0\nX_ERROR(0) 0\nM 0\n":
        Program(from_stim(text, q)).sample_measurements(2)
        ours, theirs = plans[-1], records.plan_of([from_stim(text, q)], from_stim(text, q).num_qudits, q)
        assert ours.records == theirs.records == ours.columns
        for a, b in zip((*ours.relations, ours.radix, ours.random), (*theirs.relations, theirs.radix, theirs.random)):
            assert a.dtype == b.dtype and a.tolist() == b.tolist()
        assert (ours.noisy, ours.width, ours.piece, ours.few) == (theirs.noisy, theirs.width, theirs.piece, theirs.few)
        assert ours.noise.expected == theirs.noise.expected
        with pytest.raises(AttributeError):
            ours.nothing
    assert len(plans) == 5


@pytest.mark.parametrize("q", [2, 5])
def test_changes_between_calls(q, monkeypatch):
    """A circuit that is read, or changed, after a call. The plan stays for the first and is made again for the others."""
    def held(circuit):
        circuit.operations
    changes = {
        "read": lambda c: operations_of(c)._read_in(), "held": held, "gate": lambda c: c.add_gate("M", 0), "noise": lambda c: c.add_gate("N1", 0, prob=1.0, noise_channel="f"),
        "one more": lambda c: c.add_gate("H", 1), "rate": lambda c: next(o for o in c.operations if o.gate_id == 18).params.update(prob=1.0),
    }
    for name, change in changes.items():
        for text in ROUNDS, ROUNDS.replace("REPEAT 40 {\n", "").replace("}\n", ""):
            want = by_arrays(monkeypatch, lambda: Program(from_stim(text, q)), CALLS, change)
            assert told(Program(from_stim(text, q)), CALLS, change) == want, name


def test_the_plan_stays(monkeypatch):
    plans = counted(monkeypatch)
    circuit = from_stim(ROUNDS, 3)
    program = Program(circuit)
    for shots in 1, 1, 300, 5000, 1:
        program.sample_measurements(shots)
    assert len(plans) == 1
    assert _circuit_core._is_unread(circuit)        # nothing has made the arrays
    again = pickle.loads(pickle.dumps(program))
    assert again.sample_measurements(2).shape == program.sample_measurements(2).shape


@pytest.mark.parametrize("q, noise", [(2, 0.01), (3, 0.01), (3, 0), (2, 0)])
def test_relations_over_the_limit(q, noise, monkeypatch, tmp_path):
    """The program keeps that there is no plan, and the sampler with a reference shot takes the circuit."""
    for change in {}, {"_FEWEST_QUDITS": 1 << 30, "_MOST_TERMS": (0, 0), "_MOST_FOR_A_GATE": ((2, None), (31, 0)), "_MOST_FOR_A_RECORD": 0}:
        for name, value in change.items():
            monkeypatch.setattr(records, name, value)
        circuit = ladder_circuit(q, 70, 4, noise)
        want = by_arrays(monkeypatch, lambda: Program(circuit), CALLS)
        for made in forms(circuit, tmp_path).values():
            assert told(Program(made), CALLS) == want
        plans = counted(monkeypatch)
        program = Program(forms(circuit, tmp_path)["file"])
        for _ in range(3):
            program.sample_measurements(1)
        assert len(plans) <= 1
        if noise or q > 2:
            assert plans == [records.STOPPED] and program.__dict__["_record_refused"] is not None


@pytest.mark.parametrize("unread", [False, True])
@pytest.mark.parametrize("q", [2, 3])
def test_a_circuit_that_changes_during_the_search(q, unread, monkeypatch):
    """As a signal handler can. Neither a plan nor a refusal is kept for the circuit after the change."""
    def make():
        circuit = from_stim(ROUNDS, q) if unread else built(q)
        assert held_core(circuit) is not None       # so that the plan comes from it at q > 2 too
        return circuit

    way = records._core_plan
    for stopped in False, True:
        for changes in False, True:
            program = Program(make())
            left = [lambda circuit: circuit.add_gate("M", 0)] if changes else []

            def plan(circuit, *args, left=left, stopped=stopped):
                key, found = way(circuit, *args)
                if left:
                    left.pop()(circuit)
                return key, records.STOPPED if stopped else found
            with monkeypatch.context() as patch:
                patch.setattr(records, "_core_plan", plan)
                program.sample_measurements(2)
                assert records.is_refused(program, program.circuits, program.circuits[0].num_qudits, q) is (stopped and not changes)
            fresh = Program(make())
            if changes:
                fresh.circuits[0].add_gate("M", 0)
            if changes or not stopped:
                for each in program, fresh:
                    np.random.seed(1)
                    random.seed(1)
                    each.rows = each.sample_measurements(50).tolist()
                assert program.rows == fresh.rows


@pytest.mark.parametrize("reset_columns", [False, True])
@pytest.mark.parametrize("q", [3, 2147483629])
def test_a_circuit_that_changes_around_the_read_of_a_store(q, reset_columns, monkeypatch):
    """The relations of a kept plan for the other columns serve the circuit that they are of, and no other."""
    way = records._read_store
    for before in False, True:
        circuit = built(q)
        program, left = Program(circuit), []

        def read(native, circuit, *args, left=left, before=before):
            if before and left:
                left.pop()()
            made = way(native, circuit, *args)
            if left:
                left.pop()()
            return made
        with monkeypatch.context() as patch:
            patch.setattr(records, "_read_store", read)
            program.sample_measurements(2, _reset_columns=not reset_columns)
            assert circuit.__dict__["operations"].kept_core is None     # no object was made
            left.append(lambda circuit=circuit: [circuit.add_gate("H", 0), circuit.add_gate("M", 0), circuit.add_gate("M", 0)])
            width = program.sample_measurements(2, _reset_columns=reset_columns).shape[1]
        fresh = Program(built(q))
        if before:
            assert width == program.sample_measurements(1, _reset_columns=reset_columns).shape[1]
        fresh.circuits[0].add_gate("H", 0)
        fresh.circuits[0].add_gate("M", [0])
        fresh.circuits[0].add_gate("M", [0])
        for each in program, fresh:
            np.random.seed(1)
            random.seed(1)
            each.rows = each.sample_measurements(50, _reset_columns=reset_columns).tolist()
        assert program.rows == fresh.rows


@pytest.mark.parametrize("forms_serve", [False, True])
def test_a_search_that_clears_too_much(forms_serve, monkeypatch):
    monkeypatch.setattr(records, "_MOST_CLEARING", (0, 0))
    if not forms_serve:
        monkeypatch.setattr("sdim._form_shots.relations_of_gates", lambda *args: None)
    text = "H 0 1 2\nCX 0 1 1 2 2 0\n" + ROUNDS
    want = by_arrays(monkeypatch, lambda: Program(from_stim(text, 2)), CALLS)
    plans = counted(monkeypatch)
    assert told(Program(from_stim(text, 2)), CALLS) == want
    assert type(plans[0]).__name__ == "CoreRecordPlan"
    with pytest.raises(ValueError, match="didn't stop"):
        plans[0].made.go_on(None)


TABLE = {(1, 0): 0.2, (0, 1): 0.1}


def built(q, table=None, rounds=1):
    circuit = Circuit(3, q)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 1, **({"pauli_probs": table} if table is not None else {"prob": 0.3, "noise_channel": "d"}))
    circuit.add_gate("N1", 2, prob=0.99, noise_channel="d")      # a rate that needs a table
    circuit.add_gate("RESET", 2)
    for a in 0, 1, 2:
        circuit.add_gate("M", a)
    return circuit * rounds if rounds > 1 else circuit


@pytest.mark.parametrize("rounds", [1, 50])
@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_circuits_built_in_python(q, tables, rounds, monkeypatch):
    """They take the object too, also with tables, and one plan serves all calls until something changes, a table included."""
    def make():
        return Program(built(q, dict(TABLE) if tables else None, rounds))

    def rate(circuit):
        params = next(op.params for op in circuit.operations if op.gate_id == 17)
        if tables:
            params["pauli_probs"][1, 0] = 0.8
        else:
            params["prob"] = 0.9

    changes = {"nothing": None, "gate": lambda c: c.add_gate("M", 0), "rate": rate, "rounds": lambda c: c.__imul__(2),
               "written out": lambda c: operations_of(c)._packed(), "listed": lambda c: c.operations}
    for name, change in changes.items():
        want = by_arrays(monkeypatch, make, CALLS, change)
        with monkeypatch.context() as patch:
            plans = counted(patch)
            assert told(make(), CALLS, change) == want, name
        assert type(plans[0]).__name__ == "CoreRecordPlan"
        if change is None:
            assert len(plans) == 1


def test_a_table_in_the_hands_of_its_owner(monkeypatch):
    """The circuit has a copy, so the rows stay."""
    for way in None, records._core_plan:
        with monkeypatch.context() as patch:
            if way is None:
                patch.setattr(records, "_core_plan", lambda *args: None)
                patch.setattr(records, "_store_plan", lambda *args: None)
            table = dict(TABLE)
            program, rows = Program(built(3, table)), []
            for p in 0.2, 0.2, 0.8, 0.0:
                table[1, 0] = p
                np.random.seed(2)
                random.seed(2)
                rows.append(program.sample_measurements(200).tolist())
        if way is None:
            want = rows
    assert rows == want and rows == rows[:1] * 4


def test_params_that_somebody_asks_for_between_calls(monkeypatch):
    """A rate that changes in the params of one row of an open store."""
    for q in 2, 3:
        found = []
        for way in (whole := records._core_plan), lambda *args: None:
            with monkeypatch.context() as patch:
                patch.setattr(records, "_core_plan", way)
                if way is not whole:
                    patch.setattr(records, "_store_plan", way)
                circuit = built(q)
                program, rows = Program(circuit), []
                for p in None, None, 1.0, 0.0:
                    if p is not None:
                        row = next(i for i in range(len(circuit.operations)) if circuit.operations[i].gate_id == 17)
                        circuit.operations[row].params["prob"] = p
                    np.random.seed(2)
                    random.seed(2)
                    rows.append(program.sample_measurements(200).tolist())
            found.append(rows)
        assert found[0] == found[1] and found[0][1] != found[0][3]


@pytest.mark.parametrize("options", [{"_reset_columns": False}, {"method": "tableau"}, {"reference": "phase"}, {"dtype": np.int8}])
def test_other_calls(options, monkeypatch):
    def calls(program):
        random.seed(3)
        np.random.seed(3)
        try:
            return [program.sample_measurements(n, **options).tolist() for n in (1, 5)], program.sample_measurements(3).tolist()
        except ValueError as error:
            return str(error)
    with monkeypatch.context() as patch:
        patch.setattr(records, "_core_plan", lambda *args: None)
        patch.setattr(records, "_store_plan", lambda *args: None)
        want = calls(Program(from_stim(ROUNDS, 3)))
    assert calls(Program(from_stim(ROUNDS, 3))) == want


def test_errors_are_those_of_the_arrays(monkeypatch, tmp_path):
    """A circuit that the object can't take whole goes the other way, with its errors."""
    path = tmp_path / "bad.chp"
    for line in "DETECTOR rec[-5]", "DETECTOR 2*rec[-1] + 1", "LOGICAL_OBSERVABLE rec[-1]*rec[-1]", "M 7":
        path.write_text(f"#\nH 0\nM 0\n{line}\n")
        found = []
        for way in (whole := records._core_plan), lambda *args: None:
            with monkeypatch.context() as patch:
                patch.setattr(records, "_core_plan", way)
                if way is not whole:
                    patch.setattr(records, "_store_plan", way)
                np.random.seed(1)
                random.seed(1)
                try:
                    found.append(Program(read_circuit(str(path))).sample_measurements(4).tolist())
                except Exception as error:
                    found.append((type(error), str(error)))
        assert found[0] == found[1]


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs a timer")
def test_signals_and_threads_during_the_search(tmp_path):
    """The search runs without the GIL, and a signal can end it. The program then answers the next call."""
    circuit = forms(dense_circuit(LARGE, 1000, (MIXING, 0.0), (MIXING, 0.0)), tmp_path)["file"]
    program, calls = Program(circuit), []

    def stop(*_):
        raise KeyboardInterrupt

    before = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        with pytest.raises(KeyboardInterrupt):
            records._core_plan(circuit, 1000, LARGE)
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        with pytest.raises(KeyboardInterrupt):
            program.sample_measurements(1)
        signal.signal(signal.SIGALRM, lambda *_: calls.append(None))
        signal.setitimer(signal.ITIMER_REAL, 0.03, 0.03)
        _, found = records._core_plan(circuit, 1000, LARGE)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    assert found is not records.STOPPED and len(calls) > 1
    assert _circuit_core._is_unread(circuit) and program.sample_measurements(2).shape == (2, found.records)

    ran, done = [0], threading.Event()

    def other():
        while not done.is_set():
            ran[0] += 1

    thread = threading.Thread(target=other)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    thread.start()
    try:
        first = ran[0]
        records._core_plan(circuit, 1000, LARGE)
        assert ran[0] > first + 10_000
    finally:
        done.set()
        sys.setswitchinterval(interval)
        thread.join()
