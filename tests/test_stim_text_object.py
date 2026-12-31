"""from_stim gives a circuit that keeps the object of its text, and reads the arrays when somebody asks for them."""
import copy
import pathlib
import pickle
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from sdim import Program, _backend, _circuit_core, stim_io
from sdim.circuit import operations_of
from sdim.stim_io import from_stim

sys.path.insert(0, str(pathlib.Path(__file__).parent))

pytestmark = pytest.mark.skipif(not _backend.native_available(), reason="needs the extension")

LINES = ["H 0", "S 1", "X 0 2", "CX 0 1 1 2", "CZ 2 0", "SWAP 0 1", "M 0 1", "MX 2", "R 1", "RX 0", "MR 2", "TICK", "H[T] 0",
         "X_ERROR(0.1) 0", "Z_ERROR(0.2) 1", "DEPOLARIZE1(0.1) 0 1 2", "DEPOLARIZE2(0.05) 0 1", "DETECTOR rec[-1]",
         "DETECTOR(1, 2) rec[-1] rec[-2]", "OBSERVABLE_INCLUDE(0) rec[-1]", "OBSERVABLE_INCLUDE(2) rec[-2]", "SHIFT_COORDS(0, 1)",
         "QUBIT_COORDS(1, 2) 0", "", "# a remark", "MPP X0*Z1", "S_DAG 0", "C_XYZ 0", "MR 0 1", "MR 1 1"]
RARE = ["T 0", "CCZ 0 1 2", "CX rec[-1] 0", "DETECTOR rec[-9]", "OBSERVABLE_INCLUDE(1) rec[-9]"]


def text_of(rng, depth=0):
    lines = ["M 0 1"] if depth == 0 else []
    for _ in range(rng.randint(1, 8)):
        if depth < 2 and rng.random() < 0.15:
            lines += [f"REPEAT {rng.randint(1, 5)} {{", text_of(rng, depth + 1), "}"]
        else:
            lines.append(rng.choice(LINES if rng.random() < 0.98 else RARE))
    return "\n".join(lines)


def without_object(text, q, monkeypatch):
    """The circuit from the arrays alone."""
    with monkeypatch.context() as patch:
        patch.setattr(stim_io, "_store_of_text", None)
        return from_stim(text, q, return_info=True)[0]


CALLS = {
    "simulate": lambda p: repr(p.simulate(1)),
    "detectors": lambda p: [x.tolist() for x in p.sample_detectors(1)],
    "more detectors": lambda p: [x.tolist() for x in p.sample_detectors(70)],
    "records": lambda p: np.asarray(p.sample_measurements(3)).tolist(),
}


def told(circuit, name):
    """What a call gives, what it leaves behind, and what it draws."""
    random.seed(1)
    np.random.seed(1)
    try:
        program = Program(circuit)
        out = CALLS[name](program)
        return out, repr(program.measurement_results), str(program.stabilizer_tableau), random.random(), np.random.random()
    except ValueError as error:         # such as for a T gate
        return str(error)


@pytest.mark.parametrize("events", [False, True])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_circuit_is_that_of_the_arrays(q, events, monkeypatch):
    monkeypatch.setattr("sdim._streams.EVENTS", events)
    rng, unread = random.Random(q), 0
    for _ in range(400):
        text = text_of(rng)
        try:
            want = without_object(text, q, monkeypatch)
        except ValueError as error:
            with pytest.raises(ValueError) as found:
                from_stim(text, q)
            assert str(found.value) == str(error)
            continue
        got = from_stim(text, q)
        unread += operations_of(got).unread is not None
        assert (got.num_qudits, got.dimension) == (want.num_qudits, want.dimension)
        if name := rng.choice([None, *CALLS]):
            assert told(got, name) == told(want, name), (name, text)
        assert got.operations == want.operations, text
        assert str(got) == str(want)
    assert unread > 20


def fields_of(circuit):
    """Everything that the store of a circuit holds, without what it derives from that."""
    store = operations_of(circuit)
    return ([bytes(getattr(store, name)) for name in ("rows", "qudits", "targets")], store.count(), len(store.rows),
            *(repr(getattr(store, name)) for name in ("heads", "params", "odd", "terms", "term_ends", "folded", "open_loops", "item_size")))


@pytest.mark.parametrize("q", [2, 3, 5])
def test_the_arrays_of_the_object_are_those_of_the_text(q, monkeypatch):
    from_object, texts = _backend._native().read_core_arrays, []
    rng = random.Random(10 + q)
    more = ["CX rec[-1] 0 rec[-2] 1", "CZ 1 rec[-1]", "T 0 1", "CS 0 1 1 2", "CCZ 0 1 2", "S 0 1", "S_DAG 2", "I 7", "M", "X_ERROR(0) 0",
            "DETECTOR", "OBSERVABLE_INCLUDE(3)", "DETECTOR rec[-1] rec[-1]", "Z_ERROR(0.6) 0", "MX 0 1", "RX 0 1", "SPP X0*Z1"]
    for _ in range(600):
        lines = text_of(rng).split("\n")
        for _ in range(rng.randint(0, 3)):
            lines.insert(rng.randint(1, len(lines)), rng.choice(more))
        text = "\n".join(lines)
        try:
            want = without_object(text, q, monkeypatch)
        except ValueError:
            continue
        seen = []
        monkeypatch.setattr(_backend._native(), "read_core_arrays", lambda *a: seen.append(from_object(*a)) or seen[0])
        got = from_stim(text, q)
        found = fields_of(got)
        if seen and seen[0] is not None:
            assert found == fields_of(want), text
            texts.append(text)
    assert len(texts) > 20


def test_what_changes_and_copies(monkeypatch):
    text = "R 0 1\nREPEAT 5 {\nX_ERROR(0.1) 0\nCX 0 1\nMR 1\nDETECTOR rec[-1]\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    want = without_object(text, 2, monkeypatch)
    for way in copy.copy, copy.deepcopy, lambda c: pickle.loads(pickle.dumps(c)), lambda c: c * 1, lambda c: c + from_stim("H 0"):
        assert way(from_stim(text)).operations == way(want).operations
    circuit = from_stim(text)
    assert operations_of(circuit).unread is not None
    circuit.add_gate("H", 0)
    want = without_object(text, 2, monkeypatch)
    want.add_gate("H", 0)
    assert _circuit_core.held_core(circuit)[0].totals() == _circuit_core.held_core(want)[0].totals()
    assert circuit.operations == want.operations


def test_limits_are_those_of_the_call(monkeypatch):
    text = "REPEAT 100 {\nH 0\nM 0\n}"
    circuit = from_stim(text)
    monkeypatch.setattr(stim_io, "MAX_INSTRUCTIONS", 5)
    assert len(circuit.operations) == 200


@pytest.mark.parametrize("line", ["T 0", "REPEAT 3 {\nT_DAG 0\n}", "CS 0 1", "CCZ 0 1 2"])
def test_a_program_refuses_gates_that_are_not_clifford(line):
    circuit = from_stim(f"H 0\n{line}\nM 0")
    assert operations_of(circuit).unread is not None
    with pytest.raises(ValueError, match="does not"):
        Program(circuit)
    program = Program(from_stim("H 0\nM 0"))
    program.circuits[0] = from_stim(f"H 0\n{line}\nM 0")
    for call in CALLS.values():
        with pytest.raises(ValueError):
            call(program)


def test_a_lower_limit_on_observables(monkeypatch):
    monkeypatch.setattr(stim_io, "MAX_OBSERVABLES", 9)
    with pytest.raises(ValueError, match="MAX_OBSERVABLES"):
        from_stim("M 0\nOBSERVABLE_INCLUDE(9) rec[-1]")


def test_read_constructs_only_the_lazy_store(monkeypatch):
    def unexpected_init(self, *args):
        pytest.fail("reading a native text allocated an eager operation store")

    with monkeypatch.context() as patch:
        patch.setattr(stim_io.circuit_module._OperationStore, "__init__", unexpected_init)
        circuit = from_stim("REPEAT 2 {\nH 0\nM 0\n}")
        assert operations_of(circuit).unread is not None
    circuit.add_gate("X", 0)
    assert [op.name for op in circuit.operations] == ["H", "M", "H", "M", "X"]


def test_a_gate_table_that_changes_before_the_text_is_read_again(monkeypatch):
    circuit = from_stim("H 0\nM 0")
    circuit.gate_data.add_gate("MINE", 1)
    assert [op.gate_name for op in circuit.operations] == ["H", "M"]
    circuit.add_gate("MINE", 0)
    assert circuit.operations[-1].gate_name == "MINE"


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_text_gate_table_is_shared_only_with_its_own_instructions(q):
    c = from_stim("H 0\nM 0", q)
    other = from_stim("H 0\nM 0", q)
    assert "gate_data" not in vars(c)
    barrier = Barrier(2)

    def get_table(through_operations):
        barrier.wait()
        return c.operations[0].gate_data if through_operations else c.gate_data

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(get_table, [False, True])
    assert a is b is c.gate_data
    assert a.dimension == q
    a.add_gate("MINE", 1)
    assert "MINE" not in other.gate_data.gateMap


@pytest.mark.parametrize("method", ["add_gate", "add_gates"])
def test_replacing_the_table_before_access_keeps_the_original_for_text(method):
    c = from_stim("H 0")
    replacement = stim_io.Circuit(1).gate_data
    replacement.add_gate("MINE", 1)
    c.gate_data = replacement
    getattr(c, method)("MINE", 0)
    original, added = c.operations
    assert "MINE" not in original.gate_data.gateMap
    assert added.gate_data is replacement


@pytest.mark.parametrize("make", [copy.copy, copy.deepcopy, lambda c: c.copy(),
                                  lambda c: pickle.loads(pickle.dumps(c)), lambda c: c * 2, lambda c: c + c,
                                  repr, lambda c: c == from_stim("H 0\nM 0")])
def test_text_table_in_copies_and_comparisons(make):
    text = "H 0\nM 0"
    lazy = from_stim(text)
    eager = from_stim(text, return_info=True)[0]
    assert "gate_data" not in vars(lazy)
    assert make(lazy) == make(eager)


def test_subclass_and_explicit_table_are_eager():
    class Derived(stim_io.Circuit):
        pass

    table = Derived(1).gate_data
    assert vars(Derived(1, gate_data=table))["gate_data"] is table
    assert vars(stim_io.Circuit(1, gate_data=table))["gate_data"] is table


@pytest.mark.parametrize("replace", [False, True])
def test_deleting_an_unread_table_does_not_restore_it(replace):
    circuit = from_stim("H 0")
    if replace:
        circuit.gate_data = stim_io.Circuit(1).gate_data
    del circuit.gate_data
    assert circuit.gate_data is None
    assert circuit.operations[0].gate_data is not None


def test_text_uses_constructors_in_effect_at_read_time(monkeypatch):
    original = from_stim("H 0")
    cls = stim_io.gatedata.GateData
    init = cls.__init__

    def custom(self, dimension=2):
        init(self, dimension)
        self.add_gate("CUSTOM", 1)

    with monkeypatch.context() as patch:
        patch.setattr(cls, "__init__", custom)
        changed = from_stim("H 0")
        assert "CUSTOM" not in original.gate_data.gateMap
    assert "CUSTOM" in changed.gate_data.gateMap

    circuit_init = stim_io.Circuit.__init__

    def check_table(self, n, q, store, gate_data):
        gate_data.add_gate("SEEN", 1)
        circuit_init(self, n, q, store, gate_data)

    monkeypatch.setattr(stim_io.Circuit, "__init__", check_table)
    assert "SEEN" in from_stim("H 0").gate_data.gateMap


def test_ancilla_pickle_keeps_the_eager_field_order():
    circuit = from_stim("M(0.1) 0")
    assert list(circuit.__getstate__())[:5] == ["num_qudits", "dimension", "operations", "gate_data", "_ancilla"]
    joined = from_stim("H 0")
    joined += circuit
    assert list(joined.__getstate__())[:5] == ["num_qudits", "dimension", "operations", "gate_data", "_ancilla"]


def test_deletion_during_first_access_does_not_republish_the_table(monkeypatch):
    circuit = from_stim("H 0")
    table_type = stim_io.circuit_module._TextTable
    get = table_type.get

    def interrupted(table):
        del circuit.gate_data
        return get(table)

    with monkeypatch.context() as patch:
        patch.setattr(table_type, "get", interrupted)
        assert circuit.gate_data is None
    assert "gate_data" not in vars(circuit)
    assert circuit.gate_data is None
    assert circuit.operations[0].gate_data is not None


@pytest.mark.parametrize("q", [2, 3, 5])
def test_short_decimal_and_detector_rows(q, monkeypatch):
    text = """QUBIT_COORDS(0, 11) 0
M 0 1 2
DETECTOR(21, 8, 0) rec[-1] rec[-2]
DETECTOR(1,  0.25, -1e-2) rec[-2] rec[-1]
DETECTOR rec[-1] rec[-1]
DETECTOR rec[-3] rec[-1] rec[-2]
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(2) rec[-1] rec[-2]
"""
    got = from_stim(text, q)
    assert operations_of(got).unread is not None
    want = without_object(text, q, monkeypatch)
    assert got.operations == want.operations


def test_whole_numbers_keep_their_limits():
    parse = _backend._native()._CircuitCore.from_text
    assert parse("REPEAT 0003 {\nM 0\n}\nDETECTOR rec[-0003]", 2, 100) is not None
    for digits in (str(2**60 + 1), str(2**64 + 1), "0" * 100 + "9" * 100):
        assert parse("REPEAT " + digits + " {\nM 0\n}", 2, 2**61) is None
        assert parse("M 0\nDETECTOR rec[-" + digits + "]", 2, 100) is None
    assert parse("REPEAT " + str(2**60) + " {\nM 0\n}", 2, 2**61) is not None
