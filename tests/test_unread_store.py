"""A circuit from a .chp file has only its text and the object of the engines until something asks for its gates."""
import copy
import pathlib
import pickle
import random
import sys
import threading
import time

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, circuit_io, read_circuit, write_circuit, _streams
from sdim.circuit import _READ_SLOTS, _OperationStore
from sdim.gatedata import GateData
from sdim.stim_io import from_stim

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from test_core_of_store import add_sums, held_of, named  # noqa: E402
from test_noisy_core_shot import random_circuit  # noqa: E402

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")


@pytest.fixture(autouse=True)
def short_texts_too(monkeypatch):
    """Files of any length are read into an object, as long ones are."""
    monkeypatch.setattr("sdim.circuit_io._SMALL_TEXT", 0)


def unread(circuit):
    store = circuit.__dict__["operations"]
    return type(store) is _OperationStore and store.unread is not None


@pytest.fixture
def pair(tmp_path, monkeypatch):
    """pair(seed, q): two readings of a file, the first one with only its text."""
    def make(seed=1, q=3, tables=False, size=40):
        rng = random.Random(seed)
        circuit = random_circuit(rng, q, 4, size, tables)
        add_sums(circuit, rng, q, held_of(circuit).core.totals()[1], False)
        circuit = named(circuit)
        path = str(tmp_path / "c.chp")
        write_circuit(circuit, path)
        lazy = read_circuit(path)
        with monkeypatch.context() as patch:
            patch.setattr(_circuit_core, "core_of_chp", lambda *args: None)
            full = read_circuit(path)
        assert unread(lazy) and not unread(full)
        return lazy, full
    return make


def seeded(call):
    def run(c):
        random.seed(5)
        np.random.seed(5)
        return call(c), random.random(), np.random.random()
    return run


def changed(change):
    def run(c):
        out = change(c)
        return list((c if out is None else out).operations), c.num_qudits
    return run


def iadd(c):
    c += c.copy()


def imul(c):
    c *= 3


def written(c, name="w.chp"):
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as where:
        write_circuit(c, os.path.join(where, name))
        return pathlib.Path(where, name).read_text()


USES = {
    "operations": lambda c: list(c.operations),
    "repr": repr,
    "str": str,
    "len": lambda c: len(c.operations),
    "copy": changed(lambda c: c.copy()),
    "copy.copy": changed(copy.copy),
    "deepcopy": changed(copy.deepcopy),
    "pickle": changed(lambda c: pickle.loads(pickle.dumps(c))),
    "add": changed(lambda c: c + c),
    "add to another": changed(lambda c: Circuit(5, c.dimension) + c),
    "iadd": changed(iadd),
    "mul": changed(lambda c: c * 3),
    "imul": changed(imul),
    "add_gate": changed(lambda c: c.add_gate("H", 0)),
    "add_gate noise": changed(lambda c: c.add_gate("N1", 1, prob=0.25, noise_channel="f")),
    "add_gate list": changed(lambda c: c.add_gate("H", [0, 1, 2])),
    "add_gates": changed(lambda c: c.add_gates("CNOT", [0, 1], [1, 2])),
    "replace operations": changed(lambda c: setattr(c, "operations", c.operations[:3])),
    "write": written,
    "simulate": seeded(lambda c: str(Program(c).simulate(shots=2, show_measurement=False))),
    "tableau": seeded(lambda c: Program(c).sample_measurements(3, method="tableau").tolist()),
    "measurements": seeded(lambda c: Program(c).sample_measurements(70).tolist()),
    "detectors": seeded(lambda c: [x.tolist() for x in Program(c).sample_detectors(1)]),
    "many detectors": seeded(lambda c: [x.tolist() for x in Program(c).sample_detectors(100)]),
    "program of two": seeded(lambda c: Program([c, c]).sample_measurements(3).tolist()),
}


@pytest.mark.parametrize("events", ["0", "1"])
@pytest.mark.parametrize("name", USES)
def test_uses(name, events, pair, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", events == "1")
    for seed, q in (1, 2), (2, 3), (3, 5), (4, 3):
        results = []
        for circuit in pair(seed, q, tables=seed == 4):
            try:
                results.append(USES[name](circuit))
            except Exception as error:
                results.append((type(error), str(error)))
        assert results[0] == results[1]


def test_equal_and_slots(pair):
    a, b = pair()
    assert a == b and not unread(a)
    a, b = pair()
    assert b == a
    x, y = a.__dict__["operations"], b.__dict__["operations"]
    if type(x) is type(y) is _OperationStore:
        for name in _READ_SLOTS:
            getattr(x, name)


def test_every_slot_reads_the_text(pair):
    for name in sorted(_READ_SLOTS):
        a, b = pair()
        x, y = a.__dict__["operations"], b.__dict__["operations"]
        got = getattr(x, name)
        assert not unread(a) and type(got) is type(getattr(y, name))
    a, _ = pair()
    with pytest.raises(AttributeError):
        a.__dict__["operations"].no_such_slot
    assert unread(a)


def test_an_error_leaves_the_text(pair):
    a, b = pair()
    store = a.__dict__["operations"]
    read, core = store.unread
    fail = [MemoryError(), KeyboardInterrupt()]

    def reader():
        if fail:
            raise fail.pop()
        return read()
    store.unread = reader, core
    with pytest.raises(KeyboardInterrupt):
        a.operations
    assert unread(a)
    with pytest.raises(MemoryError):
        a.copy()
    assert unread(a) and _circuit_core.held_core(a) is core
    assert a.operations == b.operations


def test_a_handler_that_reads_first(pair):
    a, b = pair()
    store = a.__dict__["operations"]
    read, core = store.unread
    entered = []

    def reader():
        made = read()
        if not entered:
            entered.append(1)
            a.add_gate("X", 2)      # as a signal handler would
        return made
    store.unread = reader, core
    a.add_gate("H", 0)
    b.add_gate("X", 2)
    b.add_gate("H", 0)
    assert a.operations == b.operations


def test_threads(pair):
    for seed in range(1, 11):
        a, b = pair(seed, size=400)
        start, out = threading.Barrier(4), []

        def run():
            start.wait()
            out.append(len(a.__dict__["operations"].rows))
        threads = [threading.Thread(target=run) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(set(out)) == 1 and len(out) == 4 and a.operations == b.operations


def test_the_text_is_a_copy(tmp_path):
    path = tmp_path / "c.chp"
    path.write_text("#\nd 3 qudits=2\nH 0\nM 0\n")
    c = read_circuit(str(path))
    path.write_text("#\nd 3 qudits=2\nX 1\n")
    assert [op.gate_name for op in c.operations] == ["H", "M"]


def test_held_core(pair):
    a, b = pair()
    first = _circuit_core.held_core(a)
    assert _circuit_core.held_core(a) is first and unread(a)
    a.__dict__["operations"].rows
    assert _circuit_core.held_core(a) is first          # nothing has changed
    kept = _circuit_core.held_core(b)
    assert _circuit_core.held_core(b) is kept
    for c in a, b:
        before = _circuit_core.held_core(c)[0].totals()[1]
        c.add_gate("M", 0)
        assert _circuit_core.held_core(c)[0].totals()[1] == before + 1
        c.add_gates("M", [0, 1])
        assert _circuit_core.held_core(c)[0].totals()[1] == before + 3
        c.add_gate("T", 0)
        core, objects, _ = _circuit_core.held_core(c)       # which no engine runs
        assert _circuit_core.noiseless_shot(core, 1) is None and _circuit_core.noisy_records(core, objects) is None
        c.operations[-1].params = {"tag": 5}
        assert _circuit_core.held_core(c) is None
    a, _ = pair()
    a.num_qudits = 9
    assert _circuit_core.held_core(a)[0].num_qudits == 9
    a, _ = pair(4, tables=True)
    first = _circuit_core.held_core(a)
    assert first[1]
    a.__dict__["operations"].rows
    assert _circuit_core.held_core(a) is not first      # its tables can now be changed


def test_other_files_are_read_at_once(tmp_path, monkeypatch):
    path = tmp_path / "c.chp"
    path.write_text("#\nd 3\nT 0\nM 0\n")
    assert not unread(read_circuit(str(path)))
    path.write_text("#\nd 3\nH 0\n")
    assert unread(read_circuit(str(path)))
    calls = []
    add_gate = Circuit.add_gate
    monkeypatch.setattr(Circuit, "add_gate", lambda *args, **params: (calls.append(1), add_gate(*args, **params))[1])
    assert not unread(read_circuit(str(path)))
    assert circuit_io._ADD_GATE is add_gate


def test_a_short_file_goes_into_the_arrays(monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setattr(_streams, "EVENTS", False)
    path = tmp_path / "c.chp"

    def unread(lines):
        path.write_text("#\n" + "H 0\n" * lines)
        return read_circuit(str(path)).__dict__["operations"].unread is not None

    enough = circuit_io._SMALL_TEXT // 4 + 1
    assert not unread(5) and unread(enough)
    monkeypatch.setattr(_streams, "EVENTS", True)
    assert unread(5) and unread(enough)


def test_two_users_of_a_circuit_at_its_first_use(tmp_path):
    """The other one has filled the slots after this one found one empty."""
    path = str(tmp_path / "c.chp")
    write_circuit(random_circuit(random.Random(3), 3, 4, 60), path)
    slots = sorted(_READ_SLOTS)
    for name in slots:
        store = read_circuit(path).__dict__["operations"]
        assert store.unread is not None
        store._read_in()
        assert store.__getattr__(name) is getattr(store, name)
    with pytest.raises(AttributeError, match="has no attribute 'nothing'"):
        read_circuit(path).__dict__["operations"].nothing


@pytest.mark.parametrize("use", [lambda c: c + c, lambda c: len(c.operations), lambda c: Program(c).sample_detectors(2),
                                 lambda c: Program(c).sample_measurements(1, method="tableau"), lambda c: c * 2, copy.copy,
                                 _circuit_core.held_core])
def test_three_threads_at_a_first_use(tmp_path, use):
    path, errors = str(tmp_path / "c.chp"), []
    write_circuit(random_circuit(random.Random(3), 3, 4, 20), path)
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        end = time.monotonic() + 1.0
        while time.monotonic() < end and not errors:
            circuit, start = read_circuit(path), threading.Barrier(3)

            def run(circuit=circuit, start=start):
                start.wait()
                try:
                    use(circuit)
                except Exception as error:      # noqa: BLE001
                    errors.append(error)

            threads = [threading.Thread(target=run) for _ in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
    finally:
        sys.setswitchinterval(before)
    assert not errors


@pytest.mark.parametrize("look", [lambda c: len(c.operations), lambda c: c + c, lambda c: c.add_gate("H", 0), copy.copy])
@pytest.mark.parametrize("use", [lambda c: c + c, lambda c: len(c.operations), lambda c: c.add_gate("X", 0),
                                 lambda c: Program(c).sample_measurements(1, method="tableau"),
                                 lambda c: Program(c).sample_detectors(1)])
def test_a_look_at_every_line_of_a_first_use(tmp_path, use, look):
    """What a signal handler can do, which runs between two lines."""
    path = str(tmp_path / "c.chp")
    write_circuit(random_circuit(random.Random(3), 3, 4, 12), path)
    use(read_circuit(path))
    want, line = read_circuit(path).operations, 0
    while True:
        circuit, count = read_circuit(path), 0

        def trace(frame, event, _):
            nonlocal count
            if not frame.f_code.co_filename.endswith(("circuit.py", "circuit_io.py", "_circuit_core.py", "program.py", "_frame_forward.py")):
                return None
            if event in ("line", "return"):
                count += 1
                if count == line:
                    sys.settrace(None)
                    look(circuit)
            return trace

        sys.settrace(trace)
        try:
            use(circuit)
        finally:
            sys.settrace(None)
        assert list(circuit.operations)[:len(want)] == want
        if count < line:
            break
        line += 1 if line < 60 else 7


@pytest.mark.parametrize("change", [None, "alias", "names", "other"])
def test_one_gate_table_in_a_circuit(monkeypatch, tmp_path, change):
    path = str(tmp_path / "c.chp")
    write_circuit(random_circuit(random.Random(3), 3, 4, 60, True), path)
    made = []
    for least in 0, 10 ** 9:        # late, and at once
        monkeypatch.setattr(circuit_io, "_SMALL_TEXT", least)
        circuit = read_circuit(path)
        table = circuit.gate_data
        if change == "alias":
            table.aliasMap["M"] = "H"
        elif change == "names":
            del table.gateMap["M"]
        elif change == "other":
            circuit.gate_data = GateData(3)
        assert all(x.gate_data is table for x in circuit.operations)
        circuit.add_gate("H", 0)
        assert circuit.operations[-1].gate_data is circuit.gate_data
        made.append((pickle.dumps(circuit), repr([(x.name, x.gate_id, x.params) for x in circuit.operations])))
    assert len(made[0][0]) == len(made[1][0]) and made[0][1] == made[1][1]


def test_one_gate_table_of_a_stim_text():
    for text in ("H 0\nM 0\nDETECTOR rec[-1]\n", "REPEAT 3 {\n    H 0\n    M 0\n}\n"):
        circuit = from_stim(text, 3)
        assert all(x.gate_data is circuit.gate_data for x in circuit.operations)
