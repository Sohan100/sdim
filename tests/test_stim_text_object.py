"""from_stim gives a circuit that keeps the object of its text, and reads the arrays when somebody asks for them."""
import copy
import gc
import pathlib
import pickle
import random
import re
import signal
import sys
import weakref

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
         "QUBIT_COORDS(1, 2) 0", "", "# a remark", "MPP X0*Z1", "S_DAG 0", "C_XYZ 0", "MR 0 1", "MR 1 1", "Y 0 2", "CY 0 1 1 2", "SQRT_XX 2 0", "MRX 1 0", "RY 1", "MRY 2"]
RARE = ["MZZ 0 1", "T 0", "CCZ 0 1 2", "CX rec[-1] 0", "DETECTOR rec[-9]", "OBSERVABLE_INCLUDE(1) rec[-9]"]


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


@pytest.mark.parametrize("q", [2, 3])
def test_detectors_with_many_tags(q, monkeypatch):
    rows = [f"DETECTOR{f'[t{k * 7 % 40}]' if k % 3 else ''}({k}) rec[-{1 + k % 2}]" + " rec[-3]" * (k % 5 > 2) for k in range(150)]
    text = "\n".join(["M[t3] 0 1 2", *rows, "H[last] 0", "DETECTOR[last] rec[-1]"])
    got = from_stim(text, q)
    assert operations_of(got).unread is not None
    assert got.operations == without_object(text, q, monkeypatch).operations
    # The operations have no tags, the rows of the object do.
    core = _backend._native()._CircuitCore.from_text(text + "\n", q, 100)
    tags = [f"t{k * 7 % 40}" if k % 3 else "" for k in range(150)]
    assert [core.row(k)[-1] for k in range(153)] == ["t3", *tags, "last", "last"]


def test_whole_numbers_keep_their_limits():
    parse = _backend._native()._CircuitCore.from_text
    assert parse("REPEAT 0003 {\nM 0\n}\nDETECTOR rec[-0003]", 2, 100) is not None
    for digits in (str(2**60 + 1), str(2**64 + 1), "0" * 100 + "9" * 100):
        assert parse("REPEAT " + digits + " {\nM 0\n}", 2, 2**61) is None
        assert parse("M 0\nDETECTOR rec[-" + digits + "]", 2, 100) is None
    assert parse("REPEAT " + str(2**60) + " {\nM 0\n}", 2, 2**61) is not None


# Names that give no object, with what is missing for one.
LEFT = {
    "MXX": "pairs of qubits read as products of two Paulis", "MYY": "as MXX", "MZZ": "as MXX",
    "MPAD": "targets that are values and no qubits",
    "PAULI_CHANNEL_1": "a table of probabilities for noise that comes from a text", "PAULI_CHANNEL_2": "as PAULI_CHANNEL_1",
    "HERALDED_ERASE": "such a table on the ancilla and a qubit", "HERALDED_PAULI_CHANNEL_1": "as HERALDED_ERASE",
    "E": "Pauli products as targets of noise", "CORRELATED_ERROR": "as E",
    "ELSE_CORRELATED_ERROR": "a chain of lines that becomes one table",
    "I_ERROR": "any number of probabilities, which are only checked", "II_ERROR": "as I_ERROR",
    "PAULI_EXPECTATION": "a row that holds a Pauli product and records",
}
SPECIAL = {
    "MPP": "MPP X0*Y1", "TPP": "TPP X0*Y1", "SPP": "SPP X0*Y1", "TPP_INV": "TPP_INV X0*Y1", "SPP_INV": "SPP_INV X0*Y1",
    "TPP_DAG": "TPP_DAG X0*Y1", "SPP_DAG": "SPP_DAG X0*Y1", "CCZ": "CCZ 0 1 2 2 1 0", "TICK": "TICK", "DETECTOR": "DETECTOR rec[-1]",
    "OBSERVABLE_INCLUDE": "OBSERVABLE_INCLUDE(0) rec[-1]", "OUTPUT_QUBITS": "OUTPUT_QUBITS a 0 1", "DECISION": "DECISION(0) rec[-1]",
    "SHIFT_COORDS": "SHIFT_COORDS(1)", "QUBIT_COORDS": "QUBIT_COORDS(1) 0", "REPEAT": "REPEAT 2 {\nH 0\n}", "MPAD": "MPAD 0 1",
    "PAULI_CHANNEL_1": "PAULI_CHANNEL_1(0.1, 0.1, 0.1) 0", "PAULI_CHANNEL_2": f"PAULI_CHANNEL_2({', '.join(['0.01'] * 15)}) 0 1",
    "HERALDED_ERASE": "HERALDED_ERASE(0.1) 0", "HERALDED_PAULI_CHANNEL_1": "HERALDED_PAULI_CHANNEL_1(0.1, 0.1, 0.1, 0.1) 0",
    "E": "E(0.1) X0*Y1", "CORRELATED_ERROR": "CORRELATED_ERROR(0.1) X0", "I_ERROR": "I_ERROR(0.1) 0", "II_ERROR": "II_ERROR(0.1) 0 1",
    "ELSE_CORRELATED_ERROR": "E(0.1) X0\nELSE_CORRELATED_ERROR(0.1) Z0", "PAULI_EXPECTATION": "PAULI_EXPECTATION(0) X0*Z1",
    **{name: f"{name}(0.1) 0 1 2 0" for name in ("X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2")},
}


def names_of_the_reader():
    """Every name that from_stim knows, from its tables and from the text in its code."""
    names = {*stim_io.ONE_QUBIT, *stim_io.TWO_QUBIT, *stim_io._ALIASES, *stim_io._QUDIT_OK, *stim_io._NO_ARGUMENTS, *stim_io._HERALDED,
             *stim_io._MEASUREMENTS, *stim_io._ONE_PROBABILITY}
    todo = list(stim_io._Reader.instruction.__code__.co_consts)
    while todo:
        part = todo.pop()
        if isinstance(part, (tuple, frozenset)):
            todo += part
        elif isinstance(part, str) and re.fullmatch("[A-Z][A-Z_0-9]*", part):
            names.add(part)
    known = {"REPEAT"}      # which is no instruction there
    for name in names:
        try:
            stim_io._from_stim_python(f"{name} 0", 2)
        except ValueError as error:
            if "unknown or unsupported" in str(error):
                continue
        known.add(name)
    return known


@pytest.mark.parametrize("q", [2, 3])
def test_every_name_gives_an_object_or_is_known_not_to(q, monkeypatch):
    names = names_of_the_reader()
    assert {"Y", "MRY", "SQRT_YY_DAG", "PAULI_CHANNEL_2", "E"} <= names and LEFT.keys() | SPECIAL.keys() <= names
    without = set()
    for name in sorted(names):
        line = SPECIAL.get(name, f"{name} 0 1 2 0 3 1")
        for tag in ("", "[a]"):
            head, rest = re.fullmatch(r"([A-Z_0-9]+)(.*)", line, re.DOTALL).groups()
            text = f"M 0\nH 0 1 2\n{head}{tag}{rest}\nREPEAT 3 {{\nS 0\n{line if name != 'OBSERVABLE_INCLUDE' else ''}\n}}\nM 0 1 2 3\nDETECTOR rec[-1] rec[-5]"
            if name in ("PAULI_EXPECTATION", "REPEAT"):
                text = text.replace("{\nS 0\n" + line, "{\nS 0") if name[0] == "P" else f"H 0\n{line}"
            try:
                want = without_object(text, q, monkeypatch)
            except ValueError as error:
                with pytest.raises(ValueError) as found:
                    from_stim(text, q)
                assert q > 2 and str(found.value) == str(error), text
                continue
            got = from_stim(text, q)
            store = operations_of(got)
            if store.unread is None:
                without.add(name)
                assert tag or name in LEFT or q > 2, text
                continue
            if not tag:     # a tag on a line without gates leaves another layout
                assert fields_of(got) == fields_of(want), text      # before a call changes them
            assert got.operations == want.operations == stim_io._from_stim_python(text, q).operations, text
            for call in CALLS:
                assert told(from_stim(text, q), call) == told(without_object(text, q, monkeypatch), call), (call, text)
    if q == 2:
        assert {name for name in without if name in LEFT} == LEFT.keys()


@pytest.mark.parametrize("text", [
    "Y", "Y 0 x", "Y !0", "Y(0.1) 0", "Y 0 rec[-1]", "CY 0", "CY 0 0", "CY 0 1 rec[-1] 2", "CY rec[-1] 0 rec[-2] 1", "CY 0 rec[-1]",
    "XCZ 0 rec[-1]", "YCZ 1 1", "SQRT_XX 0 1 2", "II 0 0", "II 0", "II 0 1", "II 5 7", "SQRT_XX", "C_XYZ 9", "SQRT_Z[T] 0", "SQRT_Z_DAG[T] 0", "MY !0",
    "MRX !0 1", "MRY(0.1) 0", "MY(0.1) 0", "RY 0 0", "MRX(0.1) 1", "CY sweep[0] 1", "Y[a] 0 1", "Y[R_X(0.5)] 0", "SQRT_YY 16777216 0", "ISWAP 0 1 1 0",
])
@pytest.mark.parametrize("q", [2, 3])
def test_targets_of_words(text, q, monkeypatch):
    text = f"M 0 1\n{text}\nM 0"
    try:
        want = without_object(text, q, monkeypatch)
    except ValueError as error:
        with pytest.raises(ValueError) as found:
            from_stim(text, q)
        assert str(found.value) == str(error)
        return
    got = from_stim(text, q)
    assert got.num_qudits == want.num_qudits and fields_of(got) == fields_of(want) and got.operations == want.operations


def repeated_shot_texts():
    """(q, text) without noise. Texts whose rounds repeat, whose records have few or many terms, and of every q that an object takes."""
    rng = random.Random(5)
    for q, n, layers, loops in (2, 4, 6, False), (2, 9, 30, True), (2, 70, 5, False), (3, 6, 20, True), (3, 40, 4, False), (257, 5, 8, True):
        lines = ["H 0", "MR 0"]
        for layer in range(layers):
            pairs = rng.sample(range(n), 2 * (n // 2))
            body = [f"H {' '.join(map(str, rng.sample(range(n), n // 2)))}", f"CX {' '.join(map(str, pairs))}", f"M {pairs[0]} {pairs[-1]}"]
            if q == 2:
                body += [f"Y {pairs[1]}", f"C_XYZ {pairs[1]}", f"S {pairs[2]}"]
            if loops and layer % 5 == 0:
                body = ["REPEAT 6 {", *body, "}"]
            lines += body
        yield pytest.param(q, "\n".join([*lines, f"M {' '.join(map(str, range(n)))}", "DETECTOR rec[-1]"]), id=f"q{q}-n{n}")
    yield pytest.param(2, "H 0\nREPEAT 400 {\nMR 1\nCX 0 1\n}\nM 0 1\nDETECTOR rec[-1]", id="left-out")
    yield pytest.param(2, "H 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]", id="noise")
    yield pytest.param(2, "H 0\nCX 0 1", id="no-record")


@pytest.mark.parametrize("q, text", list(repeated_shot_texts()))
@pytest.mark.parametrize("call_of", ["simulate", "tableau"])
def test_many_shots_of_an_object(q, text, call_of, monkeypatch):
    """
    What the object keeps for later shots changes no outcome, flag, tableau or draw, and leaves the store unread, so that the samplers
    keep to the object.
    """
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    ours, theirs = from_stim(text, q), without_object(text, q, monkeypatch)
    core = _circuit_core.held_core(ours)[0]

    def shot(circuit, seed):
        random.seed(seed)
        np.random.seed(seed)
        program = Program(circuit)
        if call_of == "simulate":
            made = repr(program.simulate(1))
        else:
            made = program.sample_measurements(1, method="tableau")[0].tolist()
        end = program.stabilizer_tableau
        return made, repr(program.measurement_results), end.x_block.tolist(), end.phase_vector.tolist(), random.random(), np.random.random()

    for call in range(14):
        assert shot(ours, call) == shot(theirs, call), call
    assert operations_of(ours).unread is not None and _circuit_core.held_core(ours)[0] is core
    rows = []
    for circuit in (ours, theirs):
        random.seed(3)
        np.random.seed(3)
        rows.append(Program(circuit).sample_measurements(40, dtype="auto")[0])
    assert np.array_equal(*rows)
    ours.add_gate("H", 0)
    theirs.add_gate("H", 0)
    ours.add_gate("M", 0)
    theirs.add_gate("M", 0)
    for call in range(6):
        assert shot(ours, call) == shot(theirs, call), call
    assert ours.operations == theirs.operations


def test_an_object_that_changes_drops_what_it_kept(monkeypatch):
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    circuit = from_stim("H 0\nM 0")
    core = _circuit_core.held_core(circuit)[0]
    for _ in range(3):
        core.noiseless_records(1, "scalar")
    assert core.wants_forms() == 4
    Program(circuit).simulate(1)
    assert core.wants_forms() == 0 and len(core.noiseless_records(1, "scalar").row()[0]) == 1
    core.append(14, [0, 0])
    assert len(core.noiseless_records(1, "scalar").row()[0]) == 3


@pytest.mark.parametrize("call_of", ["simulate", "tableau"])
def test_no_memory_for_the_arrays_of_later_shots(call_of, monkeypatch):
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    monkeypatch.setattr("sdim._symbol_run._KEPT_TERMS", 0)
    monkeypatch.setattr("sdim._symbol_run._KEPT_TERMS_PER_GATE", 0)
    circuit = from_stim("H 0\nM 0", 2 if call_of == "simulate" else 3)

    def full(*args):
        raise MemoryError

    circuit.__dict__["operations"].unread = (full, *circuit.__dict__["operations"].unread[1:])
    for _ in range(12):
        shot = Program(circuit)
        assert len(shot.simulate(1) if call_of == "simulate" else shot.sample_measurements(1, method="tableau")[0]) == 1
    assert operations_of(circuit).unread is not None


@pytest.mark.parametrize("call_of, calls", [("simulate", 7), ("tableau", 1)])
@pytest.mark.parametrize("kind", [ValueError, OverflowError, MemoryError])
def test_an_error_of_a_signal_handler_while_the_arrays_are_made(kind, call_of, calls, monkeypatch):
    """It comes out of the call, and the next call makes the shot."""
    monkeypatch.setattr("sdim._streams.EVENTS", True)
    # Without room for the forms call 8 of simulate makes the arrays for a frame. At q = 2 the object needs none for tableau shots.
    monkeypatch.setattr("sdim._symbol_run._KEPT_TERMS", 0)
    monkeypatch.setattr("sdim._symbol_run._KEPT_TERMS_PER_GATE", 0)
    circuit = from_stim("H 0\nM 0", 2 if call_of == "simulate" else 3)

    def shot():
        return Program(circuit).simulate(1) if call_of == "simulate" else Program(circuit).sample_measurements(1, method="tableau")

    def handler(number, frame):
        raise kind("time is up")

    for _ in range(calls):
        shot()
    store = operations_of(circuit)
    read, held = store.unread

    def interrupted(*args):
        signal.raise_signal(signal.SIGINT)
        return read()

    before = signal.signal(signal.SIGINT, handler)
    try:
        store.unread = interrupted, held
        with pytest.raises(kind, match="time is up"):
            shot()
    finally:
        signal.signal(signal.SIGINT, before)
    store.unread = read, held
    for _ in range(8):
        assert np.size(shot()[0]) == 1


def test_the_arrays_of_tableau_shots_go_when_the_store_is_read():
    circuit = from_stim("H 0\nM 0", 3)
    for _ in range(3):
        Program(circuit).sample_measurements(1, method="tableau")
    read = operations_of(circuit).unread[0]
    assert read.shot_arrays[0]._derived
    read = weakref.ref(read)
    assert read() is not None
    circuit.add_gate("H", 0)
    gc.collect()
    assert read() is None and _circuit_core.held_core(circuit) is not None
