"""one_shot keeps the forms with a circuit from its fourth call on, and the shots stay the same."""
import copy
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, _backend, _symbol_run
from sdim._symbol_run import SymbolRun, one_shot
from sdim.circuit import _OperationStore
from tests.test_symbol_run import random_circuit

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")
PRIMES = (2, 3, 5, 131, 32771, 65537, 2147483629)


def forms(circuit):
    kept = circuit.__dict__["operations"].shot_forms
    return None if kept is None or kept == 1 else kept[-1]


def plain_circuit(q, n, gates, rng):
    """A random circuit of the gates that a run reads from the store."""
    c = random_circuit(q, n, gates, rng)
    plain = Circuit(n, q)
    for op in c.operations:
        if op.gate_name not in ("MUL", "FEEDBACK"):
            plain.add_gate(op.gate_name, op.qudit_index, op.target_index)
    return plain


@pytest.mark.parametrize("q", PRIMES)
def test_the_shots_are_those_of_a_run(q):
    rng = np.random.default_rng(q)
    for resets in (True, False):
        for k in range(12):
            c = plain_circuit(q, int(rng.integers(1, 12)), int(rng.integers(5, 200)), rng)
            run = SymbolRun(c, resets=resets)
            for call in range(9):
                seed, shot = int(rng.integers(2 ** 63)), int(rng.choice([0, 1, 63, 64, 500, 511, 512, 2 ** 40]))
                assert (forms(c) is None) == (call < 4)
                got = one_shot(c, seed, shot=shot, resets=resets)
                expected = run.sample(1, seed, first=shot)
                assert got.dtype == expected.dtype and got.flags.writeable and np.array_equal(got, expected)
            if q == 2:
                packed = one_shot(c, 5, resets=resets, bit_packed=True)
                assert np.array_equal(packed, run.sample(1, 5, bit_packed=True))


def test_many_symbols_and_an_empty_circuit():
    for n in (0, 255, 256, 257, 1000):
        c = Circuit(max(n, 1), 3)
        if n:
            c.add_gate("H", list(range(n)))
            c.add_gate("M", list(range(n)))
        expected = SymbolRun(c).sample(1, 8)
        assert all(np.array_equal(one_shot(c, 8), expected) for _ in range(6)) and forms(c) is not None


@pytest.mark.parametrize("q", (2, 5))
def test_a_changed_circuit_starts_again(q):
    c = Circuit(3, q)
    c.add_gate("H", [0, 1, 2])
    c.add_gate("M", [0, 1])
    for change in (lambda: c.add_gate("M", 2), lambda: c.add_gate("X", 0), lambda: c.add_gate("M", [0, 1, 2]),
                   lambda: setattr(c, "num_qudits", 5), lambda: c.add_gate("MUL", 0, a=1), lambda: c.add_gate("M", 0)):
        for _ in range(6):
            assert np.array_equal(one_shot(c, 3), SymbolRun(c).sample(1, 3))
        change()
        assert np.array_equal(one_shot(c, 4), SymbolRun(c).sample(1, 4))
        # The other kind of record has another key.
        assert np.array_equal(one_shot(c, 4, resets=False), SymbolRun(c, resets=False).sample(1, 4))


@pytest.mark.parametrize("q", (2, 3, 131))
def test_joins_and_loops_between_two_shots(q):
    """A join or another round can leave the number of rows, and an added gate the version, as they were."""
    one = Circuit(3, q)
    one.add_gate("H", [0, 1])
    one.add_gate("CNOT", 0, 2)
    one.add_gate("M", [0, 1, 2])
    whole = Circuit(3, q)
    whole.add_gate("M", 2)

    def same():
        for shot in (1, 70):
            assert np.array_equal(one_shot(whole, 3, shot=shot), SymbolRun(whole).sample(1, 3, first=shot))

    def edit():
        one.operations[2].target_index = 1      # `whole` has the same instruction

    def join():
        nonlocal whole
        whole += one

    def times():
        nonlocal whole
        whole *= 3
    changes = [join, join, join, lambda: whole.add_gate("H", 2), join, lambda: whole.add_gate("M", 1), times, times, join,
               join, lambda: whole.add_gate("X", 0), edit, join]
    for calls in (1, 6):
        for change in changes[calls // 6 * 3:]:
            for _ in range(calls):
                same()
            change()
            same()


def test_a_shared_instruction_that_changes():
    one = Circuit(2, 3)
    one.add_gate("X", 0)
    one.add_gate("M", [0, 1])
    # Calls of its own make it a store, which a join with += keeps and which shares the instructions of `one`.
    whole = Circuit(2, 3)
    for _ in range(40):
        whole.add_gate("I", 0)
    whole += one
    whole += one
    assert type(whole.__dict__["operations"]) is _OperationStore
    for _ in range(6):
        assert one_shot(whole, 3)[0].tolist() == [1, 0, 2, 0]
    assert forms(whole) is not None
    one.operations[0].qudit_index = 1
    assert one_shot(whole, 3)[0].tolist() == SymbolRun(whole).sample(1, 3)[0].tolist() == [0, 1, 0, 2]


def test_copies_and_pickles_have_no_forms():
    def make():
        c = Circuit(2, 3)
        c.add_gate("H", [0, 1])
        c.add_gate("M", [0, 1])
        return c

    c = make()
    for _ in range(5):
        shot = one_shot(c, 9)
    assert forms(c) is not None
    longer = c + c
    assert np.array_equal(one_shot(longer, 9), SymbolRun(longer).sample(1, 9))
    for other in (c.copy(), copy.deepcopy(c), pickle.loads(pickle.dumps(c))):
        other.add_gate("M", 0)
        assert np.array_equal(one_shot(other, 9), SymbolRun(other).sample(1, 9))
    assert pickle.dumps(c) == pickle.dumps(make())
    # The list of instructions is there now, and it can change in any way.
    c.operations.pop()
    assert one_shot(c, 9).shape != shot.shape


def test_forms_with_many_terms_are_not_kept(monkeypatch):
    monkeypatch.setattr(_symbol_run, "_KEPT_TERMS", 3)
    monkeypatch.setattr(_symbol_run, "_KEPT_TERMS_PER_GATE", 0)
    for more in (False, True):
        c = Circuit(4, 2)
        c.add_gate("H", [0, 1])
        c.add_gate("CNOT", 0, 2)
        c.add_gate("M", [0, 1, 2] + [2] * more)
        for _ in range(7):
            assert np.array_equal(one_shot(c, 2), SymbolRun(c).sample(1, 2))
        assert (forms(c) is None) == more


def test_errors_stay_the_same_after_the_fourth_call():
    c = Circuit(2, 3)
    c.add_gate("M", [0, 1])
    for _ in range(5):
        one_shot(c, 1)
    for wrong in ({"seed": -1}, {"seed": 2 ** 64}, {"seed": 0, "shot": -1}, {"seed": 0, "shot": 2 ** 63 - 1},
                  {"seed": 0, "bit_packed": True}, {"seed": 0, "backend": "other"}):
        with pytest.raises(ValueError):
            one_shot(c, **wrong)
    with pytest.raises(ValueError):
        _backend._native().symbol_kept_shot(forms(c), 0, -1)


def test_no_memory_for_the_forms(monkeypatch):
    module = _backend._native()

    class NoRoom:
        def __getattr__(self, name):
            return getattr(module, name)

        def symbol_kept_shots(self, *args):
            raise MemoryError

    monkeypatch.setattr(_backend, "_choose", lambda backend: NoRoom())
    c = Circuit(1, 2)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    assert all(np.array_equal(one_shot(c, k), SymbolRun(c).sample(1, k)) for k in range(7)) and forms(c) is None


def test_several_threads_and_a_growing_circuit():
    """A shot is one of the circuit as it was at some time during the call."""
    c = Circuit(4, 2)
    c.add_gate("H", [0, 1, 2, 3])
    c.add_gate("M", [0, 1, 2, 3])
    whole = Circuit(4, 2)
    whole.add_gate("H", [0, 1, 2, 3])
    whole.add_gate("M", [0, 1, 2, 3])
    for _ in range(300):
        whole.add_gate("H", 0)
        whole.add_gate("M", 0)
    expected = SymbolRun(whole).sample(1, 6)[0]

    def shots(_):
        return all(np.array_equal(s, expected[:len(s)]) for s in (one_shot(c, 6)[0] for _ in range(400)))

    with ThreadPoolExecutor(3) as pool:
        tasks = [pool.submit(shots, k) for k in range(3)]
        for _ in range(300):
            c.add_gate("H", 0)
            c.add_gate("M", 0)
        assert all(task.result() for task in tasks)
    assert np.array_equal(one_shot(c, 6)[0], expected)
