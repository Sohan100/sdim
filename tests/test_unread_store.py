"""A circuit from a .chp file has only its text and the object of the engines until something asks for its gates."""
import copy
import pathlib
import pickle
import random
import sys
import threading

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _circuit_core, circuit_io, read_circuit, write_circuit
from sdim.circuit import _READ_SLOTS, _OperationStore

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
    monkeypatch.setenv("SDIM_FRAME_EVENTS", events)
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
    monkeypatch.delenv("SDIM_FRAME_EVENTS", raising=False)
    path = tmp_path / "c.chp"

    def unread(lines):
        path.write_text("#\n" + "H 0\n" * lines)
        return read_circuit(str(path)).__dict__["operations"].unread is not None

    enough = circuit_io._SMALL_TEXT // 4 + 1
    assert not unread(5) and unread(enough)
    monkeypatch.setenv("SDIM_FRAME_EVENTS", "1")
    assert unread(5) and unread(enough)
