"""sample_detectors for few shots from the object of a circuit gives what the forward frame sampler gives without it."""
import os
import pathlib
import pickle
import random
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, _core_reference, _frame_forward, read_circuit, write_circuit, _streams
from sdim.circuit import _OperationStore
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_core_of_store import add_sums, held_of, named  # noqa: E402
from test_noisy_core_shot import PRIMES, random_circuit  # noqa: E402

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")
# Before NumPy 1.24 sdim goes the longer way, which reads the circuit into arrays.
SHORT_WAY = hasattr(np.random, "get_bit_generator")


@pytest.fixture(autouse=True)
def short_texts_too(monkeypatch):
    """Files of any length are read into an object, as long ones are."""
    monkeypatch.setattr("sdim.circuit_io._SMALL_TEXT", 0)


@pytest.fixture
def objects_run(monkeypatch):
    """The way over the object of a circuit is C++ and works with numba's JIT off too, where sdim doesn't take it."""
    monkeypatch.setattr("sdim.tableau.tableau_runner.JIT_ENABLED", True)


def told(program, calls):
    """What calls of a program give and leave behind."""
    out = []
    for shots, options in calls:
        random.seed(shots)
        np.random.seed(shots)
        rows = program.sample_detectors(shots, **options)
        out.append([(x.dtype, x.shape, x.tolist()) for x in rows])
        out.append((random.random(), np.random.random(), program._tableau_size()))
    out.append(repr(program.measurement_results))
    tableau = program.stabilizer_tableau
    out.append({name: np.asarray(value).tolist() for name, value in vars(tableau).items() if isinstance(value, np.ndarray)})
    return out


def both(make, calls, monkeypatch):
    """The calls on make() with the object and without it, and how many came from the object."""
    used, few = [], _circuit_core.few_detectors

    def counted(*args):
        rows = few(*args)
        used.append(rows is not None)
        return rows
    results = []
    for way in counted, lambda *args: None:
        with monkeypatch.context() as patch:
            patch.setattr(_streams, "EVENTS", True)
            patch.setattr(_circuit_core, "few_detectors", way)
            patch.setattr(_frame_forward, "takes_few", lambda store: True)
            results.append(told(Program(make()), calls))
    assert results[0] == results[1]
    return sum(used)


CALLS = [(1, {}), (1, {"dtype": "auto"}), (3, {}), (1, {})]


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", PRIMES)
def test_random_circuits(q, tables, monkeypatch):
    rng = random.Random(q)
    used = 0
    for k in range(12):
        circuit = random_circuit(rng, q, rng.choice([2, 5]), rng.choice([10, 80]), tables and q < 100)
        add_sums(circuit, rng, q, held_of(circuit).core.totals()[1], k % 3 == 0)
        if k % 3 == 0:
            circuit = circuit * 4
        used += both(lambda circuit=circuit: named(circuit), CALLS + ([(2, {"bit_packed": True})] if q == 2 else []), monkeypatch)
    assert used >= 12 or tables or not SHORT_WAY


@pytest.mark.parametrize("q", [2, 3])
def test_loops(q, monkeypatch):
    text = ("R 0 1\nH 0\nREPEAT 5 {\nCX 0 1\nREPEAT 3 {\nDEPOLARIZE2(0.2) 0 1\nMR 1\n}\nDETECTOR rec[-1] rec[-2]\n}\n"
            "M 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    assert bool(both(lambda: from_stim(text, q), CALLS, monkeypatch)) == SHORT_WAY


def test_a_circuit_that_the_object_leaves(monkeypatch):
    for expr in "rec[-1] * rec[-1]", "1":
        c = Circuit(2, 3)
        c.add_gate("N1", 0, prob=0.5, noise_channel="d")
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr=expr)
        assert both(lambda c=c: named(c), CALLS, monkeypatch) == 0


def test_the_circuit_of_the_reference_shot():
    c = Circuit(3, 5)
    for gate in "X", "Z_INV", "H", "P", "M", "M_X", "RESET":
        c.add_gate(gate, 1)
    c.add_gate("MUL", 2, a=3)
    c.add_gate("CZ", 0, 2)
    core, *_ = _circuit_core.held_core(c)
    assert _core_reference.PendingShot(core, 0).circuit().operations == c.operations


def test_a_change_after_the_call(monkeypatch):
    monkeypatch.setattr(_frame_forward, "takes_few", lambda store: True)
    monkeypatch.setattr(_streams, "EVENTS", True)
    c = Circuit(1, 3)
    c.add_gate("X", 0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    p = Program(c)
    p.sample_detectors(1)
    assert type(p._pending_reference) is (_core_reference.PendingShot if SHORT_WAY else _frame_forward.PendingFrame)
    c.add_gate("X", 0)
    c.add_gate("M", 0)
    assert len(p.measurement_results[0]) == 1 and p.measurement_results[0][0][0].measurement_value == 1
    c.add_gate("DETECTOR", expr="rec[-1]")
    assert p.sample_detectors(1)[0].shape == (1, 2)


def test_tables_that_change(monkeypatch):
    monkeypatch.setattr(_frame_forward, "takes_few", lambda store: True)
    monkeypatch.setattr(_streams, "EVENTS", True)
    c = Circuit(1, 3)
    c.add_gate("N1", 0, pauli_probs={(1, 0): 1.0})
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    p = Program(c)
    assert p.sample_detectors(1)[0].tolist() == [[1]]
    _, objects, _ = _circuit_core.held_core(c)
    table = objects[0]["pauli_probs"]
    del table[1, 0]
    table[2, 0] = 1.0
    assert p.sample_detectors(1)[0].tolist() == [[2]]


def test_the_first_shot_imports_no_error_model(tmp_path):
    path = tmp_path / "c.chp"
    circuit = Circuit(1, 3)
    circuit.add_gate("N1", 0, prob=0.1, noise_channel="d")
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    write_circuit(circuit, str(path))
    code = ("import sys; from sdim import Program, _streams, read_circuit; _streams.EVENTS = True; "
            f"circuit = read_circuit({str(path)!r}); "
            "Program(circuit).sample_detectors(1); "
            "assert 'sdim._circuit_core' in sys.modules; assert 'sdim.dem' not in sys.modules")
    root = str(pathlib.Path(_backend.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": root}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


ROUND = ("R 0 1 2\nH 0\nCNOT 0 1\nDEPOLARIZE1(0.2) 0 1 2\nX_ERROR(0.3) 2\nM 0 1 2\nDETECTOR rec[-1]\n"
         "OBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-3] rec[-1]\n")
FORMS = "plus", "list", "text", "chp", "chp plus text", "copy"


def joined(form, q, path, text=ROUND):
    one, name = from_stim(text, q), str(path / "c.chp")
    if form == "text":
        # Its second round has the same records as those of the other forms.
        return from_stim(text * 2, q)
    if form == "chp":
        write_circuit(one + one, name)
        return read_circuit(name)
    if form == "chp plus text":
        start = Circuit(3, q)
        start.add_gate("I", 0)
        write_circuit(start, name)
        return read_circuit(name) + one + one
    both = one + one
    return pickle.loads(pickle.dumps(both)) if form == "list" else both.copy() if form == "copy" else both


def by_hand(form, q, text=ROUND):
    """The circuit with each observable written as one line."""
    start = "I 0\n" if form == "chp plus text" else ""
    c = from_stim(start + "".join([line + "\n" for line in text.splitlines() if "OBSERVABLE" not in line]) * 2, q)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-4] + rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-6] + rec[-4] + rec[-3] + rec[-1]")
    return c


@pytest.mark.parametrize("q", (2, 3, 65537))
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("events", (False, True))
def test_joined_circuits_count_an_observable_once_in_every_form(q, form, events, tmp_path, monkeypatch):
    """Detectors, observables, one shot, raw records and the error model, against a circuit without joins."""
    monkeypatch.setattr(_streams, "EVENTS", events)
    monkeypatch.setattr(_frame_forward, "takes_few", lambda store: True)
    calls = [lambda p, n=n: [x.tolist() for x in p.sample_detectors(n)] for n in (1, 3, 200)]
    calls += [lambda p, n=n, m=m: p.sample_measurements(n, method=m).tolist() for n, m in ((1, "tableau"), (3, "frame"), (3, "tableau"))]
    calls.append(lambda p: repr(p.simulate(shots=1)))
    calls.append(lambda p: repr(p.simulate(shots=3, raw_detector_output=True)))

    def told_of(circuit, call):
        random.seed(3)
        np.random.seed(3)
        return call(Program(circuit)), random.random(), np.random.random()
    for call in calls:
        assert told_of(joined(form, q, tmp_path), call) == told_of(by_hand(form, q), call)
    fixed = ROUND.replace("H 0\n", "")      # a model needs detectors and observables that are not random without noise
    # Behind each # are positions in the user's circuit, which has other lines here.
    models = [[line.split(" #")[0] for line in str(DetectorErrorModel.from_circuit(c)).splitlines()]
              for c in (joined(form, q, tmp_path, fixed), by_hand(form, q, fixed))]
    assert models[0] == models[1] and "OBSERVABLES 2" in models[0]


def rows_of(plan, isa, first, count, threads, dtype, packed=False):
    widths = [(w + 7) // 8 if packed else w for w in plan.widths]
    out = [np.full((count, w), 77, dtype) for w in widths]
    source = _frame_forward.ForwardShots(plan, 5, 3000, isa=isa, from_table=False)
    source.fill((first, count), tuple(out), packed, threads)
    return out


@pytest.mark.parametrize("q", [2, 3, 5, 257, 65537, 2147483629])
def test_every_width_of_a_run(q, monkeypatch):
    """Detectors in blocks, with the records dropped that no lookback reaches, are those of the arrays."""
    # The forward frame sampler only knows the factor of MUL as a=.
    factor = _frame_forward._Kinds.factor
    monkeypatch.setattr(_frame_forward._Kinds, "factor", lambda self, params: factor(self, {"a": params.get("scalar"), **params}))
    monkeypatch.setattr(_circuit_core, "_MOST_WRITTEN", 0)
    rng = random.Random(q)
    text = ("R 0 1 2\nH 0\nREPEAT 900 {\nCX 0 1\nREPEAT 3 {\nDEPOLARIZE2(0.01) 0 1\nMR 1 2\nDETECTOR rec[-1] rec[-2]\n}\nM 1\n"
            "DETECTOR rec[-1]\nDETECTOR rec[-6] rec[-1] rec[-7]\nOBSERVABLE_INCLUDE(1) rec[-2]\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-6000]\n")
    circuit = random_circuit(rng, q, 5, 60, False)
    add_sums(circuit, rng, q, held_of(circuit).core.totals()[1], False)
    for n, c in (3, from_stim(text, q)), (5, circuit * 40):
        core, plan = _circuit_core.object_plan(c, n, True)
        old = _frame_forward.plan_of([c], n, q)
        assert plan.of_core and tuple(plan.widths) == tuple(old.widths) and plan.shots == old.shots
        want = rows_of(old, None, 0, 2100, 1, np.uint32)
        for isa in _backend.native_supported_isas():
            for most in 1, 1 << 40:
                monkeypatch.setattr(_frame_forward, "_MOST_EVENTS", most)
                for first, count, threads in (0, 2100, 2), (5, 3, 1), (63, 130, 1), (512, 1000, 1):
                    for a, b in zip(rows_of(plan, isa, first, count, threads, np.uint32), want):
                        assert (a == b[first:first + count]).all()
                    if q == 2:
                        for a, b in zip(rows_of(plan, isa, first, count, threads, np.uint8, True), want):
                            assert (a == np.packbits(b[first:first + count].astype(np.uint8), axis=1, bitorder="little")).all()


@pytest.mark.usefixtures("objects_run")
@pytest.mark.parametrize("q", [2, 3])
def test_calls_of_many_shots(q, monkeypatch):
    text = "R 0 1\nREPEAT 50 {\nDEPOLARIZE2(0.1) 0 1\nMR 1\nDETECTOR rec[-1]\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
    monkeypatch.setattr(_streams, "EVENTS", True)
    calls, results, used = [(1000, {}), (300, {"dtype": np.int64})] + [(1000, {"bit_packed": True})] * (q == 2), [], []
    plan = _circuit_core.object_plan
    monkeypatch.setattr(_circuit_core, "object_plan", lambda *args: used.append(plan(*args)) or used[-1])
    for most in 0, 1 << 26:
        monkeypatch.setattr(_circuit_core, "_MOST_WRITTEN", most)
        used.clear()
        results.append(told(Program(from_stim(text, q)), calls))
        assert used and all((x is not None) == (most == 0) for x in used)
    assert results[0] == results[1]


LONG = "R 0\nREPEAT %d {\nDEPOLARIZE1(0.01) 0\nMR 0\nDETECTOR rec[-1]\n}\n"


def no_arrays(monkeypatch):
    """Whatever writes the loops of a circuit out for the frames raises an error."""
    def written(*args, **kwargs):
        raise AssertionError("the loops are written out")
    monkeypatch.setattr(_frame_forward, "plan_of", written)
    monkeypatch.setattr(_OperationStore, "_packed", written)


@pytest.mark.usefixtures("objects_run")
@pytest.mark.parametrize("q, shots", [(2, (1, 63, 255, 256, 511, 512, 513)), (3, (1, 63, 64, 255, 512, 513))])
def test_the_loops_of_a_long_circuit_are_never_written_out(q, shots, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    calls = [(count, {"bit_packed": packed}) for count in shots for packed in (False, True)[:1 + (q == 2)]]
    want = [told(Program(from_stim(LONG % 600, q)), [call] * 2) for call in calls]
    monkeypatch.setattr(_circuit_core, "_MOST_WRITTEN", 1000)
    monkeypatch.setattr(_circuit_core, "_MOST_WRITTEN_FOR_FEW", 1000)
    for call, rows in zip(calls, want):
        program = Program(from_stim(LONG % 600, q))
        with monkeypatch.context() as patch:
            no_arrays(patch)
            for _ in range(2):
                random.seed(call[0])
                np.random.seed(call[0])
                got = program.sample_detectors(call[0], **call[1])
                assert [(x.dtype, x.shape, x.tolist()) for x in got] == rows[0]
        assert told(program, [call] * 2) == rows        # with the results, whose lists have every round


@pytest.mark.usefixtures("objects_run")
def test_a_circuit_above_the_border(monkeypatch):
    """2 ** 26 + 2 operations, with the borders as they are."""
    monkeypatch.setattr(_streams, "EVENTS", True)
    no_arrays(monkeypatch)
    text = f"R 0\nREPEAT {2 ** 13} {{\nREPEAT {2 ** 12} {{\nX 0 0\n}}\n}}\nDEPOLARIZE1(0.5) 0\nM 0\nDETECTOR rec[-1]\n"
    circuit = from_stim(text, 3)
    assert _circuit_core.held_core(circuit)[0].totals()[0] > 1 << 26
    for shots in 63, 64, 512:
        assert Program(circuit).sample_detectors(shots)[0].shape == (shots, 1)


@pytest.mark.usefixtures("objects_run")
def test_packed_rows_of_few_shots(monkeypatch):
    """They are the rows of the arrays, and are not drawn as whole numbers first."""
    monkeypatch.setattr(_streams, "EVENTS", True)
    rounds, shots, few = 30000, 100, _circuit_core.few_detectors
    results, peaks = [], []
    for way in "object", "arrays":
        with monkeypatch.context() as patch:
            patch.setattr(_circuit_core, "few_detectors", lambda *args: pytest.fail("whole numbers") if way == "object" else few(*args))
            if way == "arrays":
                patch.setattr(_circuit_core, "in_blocks", lambda *args: False)
                patch.setattr(_frame_forward, "takes_few", lambda store: False)
            program = Program(from_stim(LONG % rounds, 2))
            if way == "object":
                # A looped circuit with many rows is one that few_detectors would take.
                patch.setattr(_circuit_core, "_MOST_WRITTEN_FOR_FEW", 1000)
            random.seed(5)
            np.random.seed(5)
            tracemalloc.start()
            results.append([x.tobytes() for x in program.sample_detectors(shots, bit_packed=True)] + [random.random(), np.random.random()])
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
    assert results[0] == results[1]
    assert peaks[0] < 2 * rounds * shots / 8 + (1 << 20)


def test_loops_stay_loops():
    """The runs of a round are held once, however many rounds there are."""
    size = 0        # of the plan of a few rounds, which can have got the larger memory of an earlier plan
    for rounds in 40, 4000000:
        circuit = from_stim("R 0\nREPEAT %d {\nDEPOLARIZE1(0.001) 0\nMR 0\n}\n" % rounds, 2)
        core, plan = _circuit_core.object_plan(circuit, 1, False)
        assert plan.records == 2 * rounds + 1 and plan.native.bytes() < size + (1 << 20) or rounds == 40
        size = plan.native.bytes()
        del plan, core, circuit


def forms(circuit, tmp_path) -> dict:
    """The circuit from a text, from a file, as a list of instructions, as a copy and from a pickle."""
    path = tmp_path / "circuit.chp"
    write_circuit(circuit, str(path))
    listed = read_circuit(str(path))
    assert listed.operations
    return {"file": read_circuit(str(path)), "object": listed, "copy": read_circuit(str(path)).copy(),
            "pickle": pickle.loads(pickle.dumps(read_circuit(str(path)))), "built": circuit}


def without_text_frames(monkeypatch):
    """The way through the arrays."""
    monkeypatch.setattr(_circuit_core, "text_frame", lambda *args: None)
    monkeypatch.setattr(_circuit_core, "few_detectors", lambda *args: None)


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5, 257, 65537])
def test_many_shots_of_a_file(q, tables, monkeypatch, tmp_path):
    """The table that is made from the object gives the rows of the one from the arrays, in one array and in pieces."""
    if tables and q > 100:
        pytest.skip("no tables of this size")
    monkeypatch.setattr(_streams, "EVENTS", True)
    rng, used, found = random.Random(q), [], _circuit_core.text_frame
    for k in range(6):
        circuit = random_circuit(rng, q, rng.choice([2, 5]), rng.choice([10, 80]), tables)
        add_sums(circuit, rng, q, held_of(circuit).core.totals()[1], k % 3 == 0)
        circuit = circuit * (1 + 3 * (k % 2))
        calls = [(70, {}), (300, {"dtype": "auto"}), (1300, {"chunk_size": 100}), (5, {}), (2100, {"dtype": np.uint32})]
        if q == 2:
            calls += [(count, {"bit_packed": True}) for count in (3, 300, 1300)]
        with monkeypatch.context() as patch:
            without_text_frames(patch)
            want = told(Program(named(circuit)), calls)
        monkeypatch.setattr(_circuit_core, "text_frame", lambda *args: used.append(found(*args)) or used[-1])
        for made in forms(named(circuit), tmp_path).values():
            assert told(Program(made), calls) == want
        monkeypatch.setattr(_circuit_core, "text_frame", found)
    assert any(x is not None for x in used)


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("threads", [1, 3])
def test_pieces_of_a_text(q, threads, monkeypatch):
    text = ("R 0 1\nH 0\nREPEAT 40 {\nCX 0 1\nDEPOLARIZE2(0.05) 0 1\nMR 1\nDETECTOR rec[-1]\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
            "DETECTOR rec[-1]\n")       # the last one is random without noise, so the table keeps fills
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(_circuit_core, "thread_count", lambda: threads)
    monkeypatch.setattr(_frame_forward, "_THREAD_NS", 1)

    def pieces(size):
        np.random.seed(4)
        random.seed(4)
        got = list(Program(from_stim(text, q)).iter_detectors(5000, chunk_size=size))
        return [np.concatenate(part) for part in zip(*got)]

    with monkeypatch.context() as patch:
        without_text_frames(patch)
        patch.setattr(_streams, "EVENTS", True)
        want = pieces(5000)
    for size in 100, 512, 1024, 5000:
        assert all((a == b).all() for a, b in zip(pieces(size), want))
    held = _circuit_core.held_core(from_stim(text, q))[0]
    start, gamma = _backend._native().seed_stream_key(9)
    for shots in 100, 3000:     # without the table and with it
        frame = _circuit_core.core_frame(held, shots)
        assert frame.q == q and frame.shots >= 64 and frame.pairs > 0
        rows = []
        for isa in _backend.native_supported_isas():
            det, obs = np.empty((700, 41), np.uint8), np.empty((700, 1), np.uint8)
            frame.fill(start, gamma, 1024, 700, det, obs, False, _circuit_core._share_shots, isa)
            rows.append((det.tolist(), obs.tolist()))
        assert all(row == rows[0] for row in rows)
        for det, obs in ((np.empty((700, 40), np.uint8), np.empty((700, 1), np.uint8)),
                         (np.empty((699, 41), np.uint8), np.empty((700, 1), np.uint8)),
                         (np.empty((700, 41), np.uint8), np.empty((700, 1), np.uint16)),
                         (np.empty((700, 41), np.float64), np.empty((700, 1), np.float64))):
            with pytest.raises(ValueError):
                frame.fill(start, gamma, 0, 700, det, obs, False, _circuit_core._share_shots, _backend.native_isa())
        with pytest.raises(ValueError, match="no more shots"):
            frame.fill(start, gamma, 1 << 62, 1, *(np.empty((1, n), np.uint8) for n in (41, 1)), False, _circuit_core._share_shots,
                       _backend.native_isa())


def test_a_text_that_grows_between_calls(monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)
    text = "R 0\nREPEAT 9 {\nDEPOLARIZE1(0.1) 0\nMR 0\nDETECTOR rec[-1]\n}\n"

    def rows(way):
        out, circuit = [], from_stim(text, 3)
        program = Program(circuit)
        way()
        for step in range(4):
            out += told(program, [(200, {}), (600, {"dtype": "auto"}), (2, {})])
            if step == 1:
                circuit.operations
            circuit.add_gate("N1", 0, prob=0.25, noise_channel="d")
            circuit.add_gate("M", 0)
            circuit.add_gate("DETECTOR", expr="rec[-1]")
        return out

    want = rows(lambda: without_text_frames(monkeypatch))
    monkeypatch.undo()
    monkeypatch.setattr(_streams, "EVENTS", True)
    assert rows(lambda: None) == want


@pytest.mark.parametrize("q", [2, 5])
def test_counts_and_columns_of_a_store(q):
    rng = random.Random(q)
    native = _backend._native()
    for k in range(10):
        circuit = random_circuit(rng, q, 4, 60, False)
        add_sums(circuit, rng, q, held_of(circuit).core.totals()[1], False)
        circuit = named(circuit * (1 + k % 3))
        gates = np.array([op.gate_id for op in circuit.operations])
        core = held_of(circuit).core
        columns = gates[(gates >= 14) & (gates <= 16)]
        assert core.measured_columns().tolist() == np.flatnonzero(columns != 16).tolist()
        again = pickle.loads(pickle.dumps(circuit))
        store = again.__dict__["operations"]
        if type(store) is _OperationStore and not store.pending and not store.odd:
            totals = core.totals()
            assert native.store_counts(store) == (totals[0], *totals[3:])
    text = "MR 0 1\nREPEAT 3 {\nR 0\nMX 1 0\nREPEAT 2 {\nMR 1\n}\n}\nM 0\n"
    core = _circuit_core.held_core(from_stim(text, q))[0]
    gates = np.array([op.gate_id for op in from_stim(text, q).operations])
    assert core.measured_columns().tolist() == np.flatnonzero(gates[(gates >= 14) & (gates <= 16)] != 16).tolist()
