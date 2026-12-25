"""one_shot keeps the forms with a circuit from its fourth call on, or a frame from the eighth, and the shots stay the same."""
import copy
import pickle
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from math import ceil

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


def kept_frame(c, resets, most_bytes=1 << 22, most_runs=1 << 30, isa="scalar"):
    store = _symbol_run._store(c, "auto")[1]
    return _backend._native().symbol_kept_frame(store, c.num_qudits, resets, isa, most_bytes, most_runs, 1)


def test_the_shots_of_a_frame_are_those_of_a_run():
    module, rng, none = _backend._native(), np.random.default_rng(4), 0
    for k in range(400):
        n = int(rng.choice([1, 2, 3, 5, 8, 17, 63, 64, 65, 130]))
        c = plain_circuit(2, n, int(rng.integers(0, 12 * n + 20)), rng)
        resets = bool(k % 2)
        frame, run = kept_frame(c, resets), SymbolRun(c, resets=resets)
        if frame is None:       # a random RESET without a record
            assert not resets
            none += 1
            continue
        for shot in (0, 1, 63, 64, 512, 2 ** 40):
            seed = int(rng.integers(2 ** 63))
            assert bytes(module.symbol_kept_shot(frame, seed, shot)) == run.sample(1, seed, first=shot).tobytes()
    assert 0 < none < 200


def test_a_frame_with_short_and_long_strings():
    # The outcomes of the first layer turn over chains of very different length.
    n = 200
    c = Circuit(n, 2)
    c.add_gate("H", 0)
    for a in range(n - 3):
        c.add_gate("CNOT", a, a + 1)
    c.add_gate("H", [n - 1, n - 2])
    c.add_gate("M", [n - 1, n - 2, 5])
    c.add_gate("M_X", list(range(n)))
    c.add_gate("M", list(range(n)))
    c.add_gate("RESET", list(range(0, n, 3)))
    for a, b in ((-1, 3), (4, -2)):
        c.add_gate("CZ", a % n, b % n)
    c.add_gate("M", list(range(n)))
    frame, run = kept_frame(c, True), SymbolRun(c)
    for seed in range(20):
        assert bytes(_backend._native().symbol_kept_shot(frame, seed, 3)) == run.sample(1, seed, first=3).tobytes()


def test_a_frame_with_more_outcomes_than_a_generator_draws():
    """From shot 64 on the values depend on how many blocks of 1024 random outcomes there are."""
    for count in (1024, 1025, 2100):
        c = Circuit(1, 2)
        for _ in range(count):
            c.add_gate("H", 0)
            c.add_gate("M", 0)
        frame, run = kept_frame(c, True), SymbolRun(c)
        for shot in (0, 63, 64, 1000, 2 ** 40):
            assert bytes(_backend._native().symbol_kept_shot(frame, 5, shot)) == run.sample(1, 5, first=shot).tobytes()


def test_a_frame_within_its_limits():
    c = Circuit(100, 2)
    c.add_gate("H", 0)
    for a in range(99):
        c.add_gate("CNOT", a, a + 1)
    c.add_gate("M", list(range(100)))
    assert kept_frame(c, True) is not None
    assert kept_frame(c, True, most_bytes=1000) is None and kept_frame(c, True, most_runs=0) is not None      # a small one
    c.add_gate("X", 99)
    assert kept_frame(c, True) is not None
    wide = Circuit((1 << 14) + 1, 2)
    wide.add_gate("M", 0)
    assert kept_frame(wide, True) is None
    c.add_gate("MUL", 0, a=1)
    assert kept_frame(c, True) is None


def mixed_circuit(n, layers):
    """Its strings are on half of the qubits."""
    rng, c = np.random.default_rng(1), Circuit(n, 2)
    for _ in range(layers):
        order = rng.permutation(n).tolist()
        c.add_gate("H", order[::2])
        c.add_gate("P", order[::3])
        c.add_gate("CNOT", order[:n // 2], order[n // 2:])
    c.add_gate("M", list(range(n)))
    return c


def test_all_that_a_frame_keeps_counts():
    # 8 bytes for a gate, and 16 for a random outcome with its qubit, its record and a string of one entry are not all.
    n = 64
    c = Circuit(n, 2)
    for _ in range(50):
        c.add_gate("H", list(range(n)))
        c.add_gate("M", list(range(n)))
    gates, records = 50 * n, 50 * n
    assert kept_frame(c, True, most_bytes=8 * gates + 21 * records) is None
    assert kept_frame(c, True, most_bytes=8 * gates + 40 * records) is not None
    # Too many gates are seen before the run.
    assert kept_frame(c, True, most_bytes=100) is None


@pytest.mark.parametrize("prices", ([20.5], [3.0], [16.0, 40.2], [20.5, 21.0], [None], [20.5, None]))
def test_a_frame_that_takes_too_long_comes_later(monkeypatch, prices):
    """The clock decides only which call makes the frame.  A try that was stopped or came late changes no shot."""
    monkeypatch.setattr(_symbol_run, "_KEPT_TERMS", 0)
    monkeypatch.setattr(_symbol_run, "_KEPT_TERMS_PER_GATE", 0)
    module, asked, c = _backend._native(), [], mixed_circuit(1000, 12)
    run, call = SymbolRun(c), 0

    class Slow:
        def __getattr__(self, name):
            return getattr(module, name)

        def symbol_kept_frame(self, store, n, resets, isa, most, shots, threads):
            asked.append((call, shots))
            price = prices[len(asked) - 1] if len(asked) <= len(prices) else 0
            if price == 0:
                return module.symbol_kept_frame(store, n, resets, isa, most, 1 << 30, threads)
            # A real try too, which stops at the first question, and one that finds no room.
            tried = module.symbol_kept_frame(store, n, resets, isa, most if price else 100, 0, threads)
            assert tried is None if price is None else type(tried) is float and tried > 1
            return price

    monkeypatch.setattr(_backend, "_choose", lambda backend: Slow())
    expected, at = [(8, 4)], 8
    for price in prices:
        if price is None:
            at = None
            break
        at = max(2 * at, ceil(price))
        expected.append((at, 2 * at))
    for call in range(1, 50):
        assert np.array_equal(one_shot(c, call, shot=call), run.sample(1, call, first=call))
        assert (forms(c) is not None) == (at is not None and call >= at)
    assert asked == expected


def repetition(n):
    """Its strings grow, up to all data qubits."""
    c = Circuit(2 * n, 2)
    data, ancillas = list(range(n)), list(range(n, 2 * n - 1))
    c.add_gate("H", data)
    c.add_gate("CNOT", data[:-1], ancillas)
    c.add_gate("CNOT", data[1:], ancillas)
    c.add_gate("M", ancillas)
    c.add_gate("M", data)
    return c


def test_the_memory_that_a_frame_may_keep(monkeypatch):
    monkeypatch.setattr(_symbol_run, "_KEPT_TERMS", 0)
    monkeypatch.setattr(_symbol_run, "_KEPT_TERMS_PER_GATE", 0)
    module, limits = _backend._native(), []

    class Seen:
        def __getattr__(self, name):
            return getattr(module, name)

        def symbol_kept_frame(self, *args):
            limits.append(args[4])

    monkeypatch.setattr(_backend, "_choose", lambda backend: Seen())
    for n in (10, 4000, 16000):
        c = Circuit(n, 2)
        c.add_gate("H", list(range(20)) if n > 20 else 0)
        c.add_gate("M", list(range(20)) if n > 20 else 0)
        for call in range(9):
            one_shot(c, call)
    assert limits == [1 << 22, 4000 * 4000 // 2, 1 << 26]


def test_the_price_of_a_frame():
    c = repetition(3000)
    early, late = kept_frame(c, True, most_bytes=1 << 30, most_runs=0), kept_frame(c, True, most_bytes=1 << 30, most_runs=2)
    # The clock of a busy machine allows no closer look.
    assert type(early) is float and type(late) is float and 1 < late < 10000


def test_a_frame_that_will_be_too_large_is_seen_at_the_stop():
    # The frame keeps 199 KB, 23 of them for the gates and records.  The first question comes after some 25 short strings.
    c = repetition(600)
    assert kept_frame(c, True, most_bytes=250000) is not None and kept_frame(c, True, most_bytes=120000) is None
    assert type(kept_frame(c, True, most_bytes=120000, most_runs=0)) is float      # too close to say no
    assert kept_frame(c, True, most_bytes=60000, most_runs=0) is None


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs a timer")
def test_signals_are_handled_while_a_frame_is_made():
    n = 6000
    c = mixed_circuit(n, 20)
    store = _symbol_run._store(c, "auto")[1]
    start = time.perf_counter()
    _backend._native().symbol_values_of_store(store, n, 2, True, "scalar", 0, 0, 1)
    run = time.perf_counter() - start

    class Stop(Exception):
        pass

    def stop(*_):
        raise Stop

    before = signal.signal(signal.SIGALRM, stop)
    try:
        # Behind the run of the frame's records.
        signal.setitimer(signal.ITIMER_REAL, 1.5 * run)
        start = time.perf_counter()
        with pytest.raises(Stop):
            kept_frame(c, True, most_bytes=1 << 30)
        stopped = time.perf_counter() - start
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    start = time.perf_counter()
    assert kept_frame(c, True, most_bytes=1 << 30) is not None
    assert stopped < time.perf_counter() - start


@pytest.mark.skipif(not hasattr(signal, "raise_signal") or not hasattr(signal, "SIGUSR1"), reason="needs a signal")
@pytest.mark.parametrize("from_handler", (True, False))
def test_an_error_of_a_signal_handler_reaches_the_caller(monkeypatch, from_handler):
    module, c = _backend._native(), Circuit(1, 2)
    c.add_gate("H", 0)
    c.add_gate("M", 0)

    def full(*_):
        raise MemoryError

    class NoRoom:
        def __getattr__(self, name):
            return getattr(module, name)

        def symbol_kept_shots(self, *args):
            if from_handler:
                signal.raise_signal(signal.SIGUSR1)
            raise MemoryError

    monkeypatch.setattr(_backend, "_choose", lambda backend: NoRoom())
    before = signal.signal(signal.SIGUSR1, full)
    try:
        for call in range(3):
            one_shot(c, call)
        if from_handler:
            with pytest.raises(MemoryError):
                one_shot(c, 3)
        else:
            assert np.array_equal(one_shot(c, 3), SymbolRun(c).sample(1, 3))
    finally:
        signal.signal(signal.SIGUSR1, before)


def test_the_eighth_call_keeps_a_frame(monkeypatch):
    monkeypatch.setattr(_symbol_run, "_KEPT_TERMS", 0)
    monkeypatch.setattr(_symbol_run, "_KEPT_TERMS_PER_GATE", 0)
    rng = np.random.default_rng(6)
    for q in (2, 3):
        c = plain_circuit(q, 6, 150, rng)
        c.add_gate("H", [0, 1])
        c.add_gate("M", [0, 1])
        for call in range(12):
            assert (forms(c) is not None) == (q == 2 and call >= 8)
            assert np.array_equal(one_shot(c, call, shot=7), SymbolRun(c).sample(1, call, first=7))
        c.add_gate("H", 1)
        c.add_gate("M", 1)
        for call in range(12):
            assert np.array_equal(one_shot(c, call, bit_packed=q == 2), SymbolRun(c).sample(1, call, bit_packed=q == 2))


def test_errors_stay_the_same_after_the_fourth_call():
    c = Circuit(2, 3)
    c.add_gate("M", [0, 1])
    for _ in range(5):
        one_shot(c, 1)
    for wrong in ({"seed": -1}, {"seed": 2 ** 64}, {"seed": 0, "shot": -1}, {"seed": 0, "shot": 2 ** 63 - 512},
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

        symbol_kept_frame = symbol_kept_shots

    monkeypatch.setattr(_backend, "_choose", lambda backend: NoRoom())
    c = Circuit(1, 2)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    assert all(np.array_equal(one_shot(c, k), SymbolRun(c).sample(1, k)) for k in range(12)) and forms(c) is None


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
