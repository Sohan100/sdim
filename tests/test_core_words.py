"""The words of a PauliRun straight from a circuit object (core_words in native/src/pauli_store.cpp), against those from arrays."""
import copy
import pickle
import threading

import numpy as np
import pytest

from sdim import Circuit, _backend, _pauli_direct, _pauli_run
from sdim._circuit_core import new_core
from sdim._circuit_object import held_core, ready_core
from sdim._pauli_direct import string_through
from sdim._pauli_rows import generators
from sdim._pauli_run import PADDING, PauliRun
from sdim.stim_io import from_stim
from tests.test_pauli_direct import draw_state, layered_circuit

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
DIMENSIONS = (2, 3, 5, 65537, 2147483629)


def by_arrays(circuit, monkeypatch):
    """The PauliRun that the arrays of the circuit give in Python."""
    with monkeypatch.context() as patch:
        patch.setattr(_pauli_run, "store_words", lambda *args: None)
        return PauliRun(circuit)


def same(new, old):
    assert new.count == old.count and np.array_equal(new.words[:new.count], old.words[:old.count])
    assert len(new.words) == new.count + PADDING and not new.words[new.count:].any()
    for name in ("words", "last", "scalars"):
        ours, theirs = getattr(new, name), getattr(old, name)
        assert (ours is None) == (theirs is None)
        if ours is not None:
            assert ours.dtype == theirs.dtype and ours.ndim == theirs.ndim and ours.flags.writeable
            assert ours.flags.c_contiguous and (name == "words" or np.array_equal(ours, theirs))


def with_loops(rng, n, q, depth=0):
    c = Circuit(n, q)
    for _ in range(int(rng.integers(1, 4))):
        c += layered_circuit(rng, n, q, int(rng.integers(0, 6)))
        if depth < 2 and rng.random() < 0.6:
            c += with_loops(rng, n, q, depth + 1) * int(rng.integers(1, 4))
    return c


@pytest.mark.parametrize("q", DIMENSIONS)
def test_words_of_an_object(q, monkeypatch):
    rng = np.random.default_rng(q)
    for trial in range(40):
        n = int(rng.choice([1, 2, 5, 70]))
        c = with_loops(rng, n, q) if trial % 2 else layered_circuit(rng, n, q, int(rng.integers(0, 30)))
        old = by_arrays(c, monkeypatch)
        assert held_core(c) is not None and ready_core(c).pauli_words("scalar") is not None
        same(PauliRun(c), old)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_a_circuit_from_a_text_is_not_read_again(q, monkeypatch):
    rng = np.random.default_rng(q)
    n, lines = 70, []
    for _ in range(400):
        a = int(rng.integers(n))
        b = (a + int(rng.integers(1, n))) % n
        lines.append(str(rng.choice([f"H {a}", f"S {a}", f"S_DAG {a}", f"X {a}", f"Z {b}", f"CX {a} {b}", f"CZ {a} {b}", f"SWAP {a} {b}",
                                     "TICK", *([f"Y {a}", f"CY {a} {b}", f"SQRT_YY {a} {b}", f"C_NXYZ {a}"] if q == 2 else [])])))
    text = "\n".join(lines[:200] + ["REPEAT 3 {"] + lines[200:300] + ["}"] + lines[300:])
    text += f"\nH {n - 1}"
    old = by_arrays(from_stim(text, q), monkeypatch)
    c = from_stim(text, q)
    n = c.num_qudits
    store = c.__dict__["operations"]
    assert store.unread is not None
    run = PauliRun(c)
    same(run, old)
    for inverse in (False, True):
        start = draw_state(rng, n, q)
        state, expected = start.copy(), start.copy()
        phase = old.run(expected, inverse=inverse)
        assert string_through(c, state, inverse=inverse) == phase and np.array_equal(state, expected)
        if q == 2:
            signs = (phase + np.count_nonzero(start == 3) - np.count_nonzero(expected == 3)) % 4
            assert string_through(c, start, inverse=inverse, letters=True) == signs
        for kind in "XZ":
            assert all(map(np.array_equal, generators(run, kind, inverse=inverse), generators(old, kind, inverse=inverse)))
    assert store.unread is not None
    for other in (copy.copy(c), copy.deepcopy(c), pickle.loads(pickle.dumps(c))):
        same(PauliRun(other), old)
    c.add_gate("H", 0)
    same(PauliRun(c), by_arrays(c, monkeypatch))


@pytest.mark.parametrize("q", (3, 2147483629))
def test_a_state_that_is_not_reduced(q):
    c = from_stim("H 0\nCX 0 1", q)
    state = np.zeros((2, 2), np.uint32)
    state[1, 1] = q
    with pytest.raises(ValueError, match="the state must be reduced mod q"):
        string_through(c, state)
    c.operations        # the arrays give the same message
    c = from_stim("H 0\nCX 0 1", q)
    c.__dict__["operations"]._read_in()
    with pytest.raises(ValueError, match="the state must be reduced mod q"):
        string_through(c, state)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_other_gates_have_the_same_message(q):
    for text, name in (("H 0\nM 0", "M"), ("H 0\nR 0\nH 0", "RESET"), ("DEPOLARIZE1(0.1) 0", "N1")):
        with pytest.raises(ValueError, match=f"can only go through Clifford gates, and the circuit has {name}\\."):
            PauliRun(from_stim(text, q))
        c = from_stim(text, q)
        n = c.num_qudits
        assert string_through(c, draw_state(np.random.default_rng(0), n, q)) is None


def test_changes_after_a_run(monkeypatch):
    c = from_stim("H 0\nCX 0 1\nS 1", 5)
    first = PauliRun(c)
    words = first.words.copy()
    c.add_gate("MUL", 0, a=2)
    c.add_gate("MUL", 1, a=3)
    c.add_gate("MUL", 0, a=2)
    second = PauliRun(c)
    assert np.array_equal(first.words, words) and second.scalars.tolist() == [[2, 3], [3, 2]]
    held_core(c)
    same(PauliRun(c), second)
    c.operations[-1].params["a"] = 4
    assert PauliRun(c).scalars.tolist() == [[2, 3], [3, 2], [4, 4]]
    second.words[:] = 0         # an array of its own
    same(PauliRun(c), by_arrays(c, monkeypatch))


def test_a_long_loop_around_nothing():
    core = new_core(1, 2)
    core.append(5, 0)
    core.open_loop(2 ** 40)
    core.append(21)
    core.close_loop()
    assert core.pauli_words("scalar") is None       # left to the code that writes loops out


def test_threads_that_ask_at_once(monkeypatch):
    rng = np.random.default_rng(3)
    text = "\n".join(f"H {a}\nCX {a} {(a + 1) % 500}" for a in rng.integers(500, size=3000))
    old, c, made = by_arrays(from_stim(text), monkeypatch), from_stim(text), []
    gate = threading.Barrier(5)

    def work(k):
        gate.wait()
        for _ in range(20):
            if k == 4:
                c.__dict__["operations"]._read_in()
            made.append(PauliRun(c))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 100
    for run in made:
        same(run, old)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_arrays_are_read_in_one_call(q, monkeypatch):
    rng = np.random.default_rng(q + 1)
    c = layered_circuit(rng, 70, q, 40)
    old = by_arrays(c, monkeypatch)         # every call is in the arrays after it
    assert ready_core(c) is None
    monkeypatch.setattr(_pauli_direct, "_store", None)
    same(PauliRun(c), old)
    for inverse in (False, True):
        state = draw_state(rng, 70, q)
        expected = state.copy()
        phase = old.run(expected, inverse=inverse)
        assert string_through(c, state, inverse=inverse) == phase and np.array_equal(state, expected)
    assert ready_core(c) is None


@pytest.mark.parametrize("q", DIMENSIONS)
def test_arrays_that_other_code_can_change(q, monkeypatch):
    """Instructions that a circuit has given away can be changed by whoever holds them, and the next call sees it."""
    rng = np.random.default_rng(q + 2)
    c = layered_circuit(rng, 9, q, 6)
    c.add_gate("H", 3)
    d = Circuit(9, q)
    d += c
    start = draw_state(rng, 9, q)
    for circuit in (c, d):
        for change in (lambda: None, lambda: setattr(circuit.operations[-1], "gate_id", 1), lambda: circuit.add_gate("P", 2),
                       lambda: circuit.operations.pop(0)):
            change()
            run = PauliRun(circuit)
            same(run, by_arrays(circuit, monkeypatch))
            state, expected = start.copy(), start.copy()
            phase = string_through(circuit, state)
            assert phase is None or phase == run.run(expected) and np.array_equal(state, expected)


def test_an_object_that_is_no_circuit():
    """Any object with the fields of a circuit will do, also one without a __dict__."""
    class Fields:
        __slots__ = ("num_qudits", "dimension", "operations", "gate_data")

    c = layered_circuit(np.random.default_rng(4), 9, 2, 6)
    fields = Fields()
    for name in Fields.__slots__:
        setattr(fields, name, getattr(c, name))
    assert ready_core(fields) is None
    same(PauliRun(fields), PauliRun(c))


def loop_text(rng, n, depth):
    """(a text with loops, its lines without them)"""
    short, long = [], []
    for _ in range(int(rng.integers(1, 5))):
        if depth and rng.random() < 0.6:
            inner, lines = loop_text(rng, n, depth - 1)
            rounds = int(rng.choice([1, 2, 3, 7, 100, 513]) if depth == 1 else rng.integers(1, 5))
            short += [f"REPEAT {rounds} {{", *inner, "}"]
            long += lines * rounds
            continue
        for _ in range(int(rng.choice([0, 1, 3, 70]))):
            gate = str(rng.choice(["H", "S", "S_DAG", "X", "Z", "CX", "CZ", "SWAP", "TICK"]))
            size = int(rng.choice([1, 2, 5]))
            qubits = rng.permutation(n)[:2 * size if gate in ("CX", "CZ", "SWAP") else size]
            line = gate if gate == "TICK" else f"{gate} {' '.join(map(str, qubits))}"
            short.append(line)
            long.append(line)
    return short, long


@pytest.mark.parametrize("isa", _backend.native_supported_isas())
@pytest.mark.parametrize("q", (2, 3, 2147483629))
def test_loops_against_their_gates_written_out(q, isa, monkeypatch):
    monkeypatch.setattr(_backend, "_default_isa", isa)
    rng = np.random.default_rng(q)
    n = 11
    for _ in range(25):
        short, long = loop_text(rng, n, 2)
        # With this line both have n qudits.
        loops, plain = (from_stim("\n".join([f"H {n - 1}", *lines, "S 0"]), q) for lines in (short, long))
        run = PauliRun(loops)
        assert ready_core(loops) is not None
        same(run, by_arrays(plain, monkeypatch))
        for inverse in (False, True):
            state = draw_state(rng, n, q)
            other = state.copy()
            assert string_through(loops, state, inverse=inverse) == string_through(plain, other, inverse=inverse) is not None
            assert np.array_equal(state, other)


def test_a_long_body_and_many_rounds(monkeypatch):
    rng = np.random.default_rng(3)
    body = [f"CX {a} {b}" if k % 3 else f"H {a}" for k, (a, b) in enumerate(rng.permuted(np.tile(np.arange(50), (6000, 1)), axis=1)[:, :2])]
    for lines, rounds in ((body, 3), (["H 0", "CX 0 1", "S 1"], 70001)):
        loops = from_stim("\n".join([f"REPEAT {rounds} {{", *lines, "}"]))
        plain = from_stim("\n".join(lines * rounds))
        same(PauliRun(loops), by_arrays(plain, monkeypatch))
        for inverse in (False, True):
            state = draw_state(rng, loops.num_qudits, 2)
            other = state.copy()
            assert string_through(loops, state, inverse=inverse) == string_through(plain, other, inverse=inverse)
            assert np.array_equal(state, other)


def test_a_wrong_instruction_set_is_no_error_here(monkeypatch):
    monkeypatch.setattr(_backend, "_default_isa", None)
    monkeypatch.setenv("SDIM_NATIVE_ISA", "no such name")
    for q in (2, 3):
        c = from_stim("H 0\nCX 0 1", q)
        assert PauliRun(c).count == (1 if q == 2 else 2)
        assert string_through(c, draw_state(np.random.default_rng(1), 2, q)) is not None
    with pytest.raises(ValueError, match="is not supported here"):
        _backend.native_isa()


def arrays_of(text):
    c = from_stim(text)
    c.__dict__["operations"]._read_in()
    return c


def test_odd_sizes_and_arrays():
    for make in (lambda: from_stim("H 0\nCX 0 1"), lambda: arrays_of("H 0\nY 0\nCX 0 1"), lambda: Circuit(2, 2)):
        c = make()
        c.num_qudits = -1
        with pytest.raises(ValueError, match="negative dimensions are not allowed"):
            PauliRun(c)
        c = make()
        c.dimension = 2.0
        assert string_through(c, np.zeros(2, np.uint8)) == 0
    c = from_stim("H 0\nCX 0 1", 3)
    start = np.array([[1, 2], [0, 1]], np.uint32)
    odd = np.zeros(17, np.uint8)[1:].view(np.uint32).reshape(2, 2)
    for through in (lambda s: string_through(c, s), PauliRun(c).run):
        odd[:], even = start, start.copy()
        assert not odd.flags.aligned and through(odd) == through(even)
        assert np.array_equal(odd, even)


def test_a_multiplication_at_q_2_goes_straight_through():
    c = Circuit(2, 2)
    for k in range(100):
        c.add_gate("H", k % 2)
        c.add_gate("MUL", 0, a=1)
    bits = np.array([1, 2], np.uint8)
    old = bits.copy()
    phase = PauliRun(c).run(old)
    assert held_core(c) is not None and string_through(c, bits) == phase and np.array_equal(bits, old)


def test_many_short_loops_and_loops_of_one_round(monkeypatch):
    rng = np.random.default_rng(8)
    pick = ["H 0", "S 1", "CX 0 1", "CZ 2 0", "SWAP 1 2", "S_DAG 2"]
    for outer in (1, 2, 300):
        short, long = [], []
        for k in range(400):
            lines = [str(line) for line in rng.choice(pick, size=int(rng.integers(1, 5)))]
            rounds = int(rng.choice([1, 1, 2, 9, 600] if outer < 300 else [1, 2]))
            short += [f"REPEAT {rounds} {{", *lines, "}", *lines[:k % 3]]
            long += lines * rounds + lines[:k % 3]
        loops = from_stim("\n".join([f"REPEAT {outer} {{", *short, "}", "H 2"]))
        plain = from_stim("\n".join([*long * outer, "H 2"]))
        same(PauliRun(loops), by_arrays(plain, monkeypatch))
        for inverse in (False, True):
            state = draw_state(rng, 3, 2)
            other = state.copy()
            assert string_through(loops, state, inverse=inverse) == string_through(plain, other, inverse=inverse)
            assert np.array_equal(state, other)


def test_kept_loops_go_when_the_circuit_changes(monkeypatch):
    text = "H 0\nREPEAT 3 {\nS 0\nCX 0 1\n}"
    c = from_stim(text)
    first = PauliRun(c)
    core = ready_core(c)
    copied, pickled = copy.deepcopy(c), pickle.loads(pickle.dumps(c))
    core.open_loop(5)
    core.append_row(7, 1, [1])
    assert core.pauli_words("scalar") is None and core.pauli_string(np.zeros(2, np.uint8), False, False, "scalar") == -1
    core.close_loop()
    words, count, last, _ = core.pauli_words("scalar")
    other = by_arrays(from_stim(text + "\nREPEAT 5 {\nS 1\n}"), monkeypatch)
    assert count == other.count and bytes(last) == other.last.tobytes()
    for old in (copied, pickled):
        same(PauliRun(old), first)
    c = from_stim(text)
    PauliRun(c)
    c.add_gate("H", 1)
    same(PauliRun(c), by_arrays(from_stim(text + "\nH 1"), monkeypatch))


def test_a_huge_dimension_is_the_same_error():
    c = from_stim("H 0")
    c.dimension = 2 ** 70
    with pytest.raises(TypeError):
        string_through(c, np.zeros((1, 2), np.uint32))
