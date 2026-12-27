"""
`with store:` and the locks of several circuits, with an exception at every point where a signal handler of Python
can raise one: after a call, at the start of a function and at a jump back.
"""
import signal
import sys
import threading
import time

import pytest

import sdim.circuit as module
from sdim import Circuit, Program, program
from sdim.circuit import _OperationStore

NATIVE = module._load_store()


class _Stop(Exception):
    pass


@pytest.fixture(params=["native", "python"])
def mode(request, monkeypatch):
    if request.param == "native" and not NATIVE:
        pytest.skip("needs the C++ extension")
    if request.param == "python":
        monkeypatch.setattr(module, "_NATIVE_STORE", [None])
        monkeypatch.setattr(program, "_NATIVE_STORE", module._NATIVE_STORE)
        monkeypatch.setattr(module, "_append_known", module._no_append_known)
    return request.param


def _circuit(calls=3):
    circuit = Circuit(2, 3)
    for k in range(calls):
        circuit.add_gate("H", k % 2)
    return circuit


def _with(lock, body):
    with lock:
        body()


def _after_store(circuit):
    store = circuit.__dict__["operations"]
    assert type(store) is _OperationStore
    return store


def _stop_at(number, work):
    """
    Runs work() with an exception at the point `number` where CPython can run a signal handler in the code of sdim or
    of _with, or without one where work() has fewer points.  Whether there was one, and the points it came to.
    """
    seen, before = [0], {}

    def points(frame):
        """
        Whether the last instruction was one that looks for signals after it.  A call that raises does not, and its
        exception goes to a PUSH_EXC_INFO.  Another one raised there would leave the first in sys.exception() for good.
        """
        if names(frame.f_code).get(frame.f_lasti) == "PUSH_EXC_INFO":
            return False
        name = names(frame.f_code).get(before.get(frame))
        return name is None or name.startswith(("CALL", "RESUME", "JUMP_BACKWARD")) and "INTRINSIC" not in name

    def trace(frame, event, _):
        code = frame.f_code
        if code is not _with.__code__ and "sdim" + sep not in code.co_filename and "contextlib" not in code.co_filename:
            return None
        frame.f_trace_opcodes, frame.f_trace_lines = True, False
        if event == "opcode":
            here = points(frame)
            before[frame] = frame.f_lasti
            if here:
                seen[0] += 1
                if seen[0] == number:
                    raise _Stop
        return trace
    old, stopped = sys.gettrace(), False
    # CPython 3.13 sends the instructions of a function only once a trace function has asked for them, and forgets that
    # when tracing ends.  So the first call only asks.  In 3.12 the first trace function of a process that asks gets none
    # until the next sys.settrace.
    sys.settrace(trace)
    try:
        number, first = 0, number
        work()
        sys.settrace(trace)
        number, seen[0] = first, 0
        before.clear()
        work()
    except _Stop:
        stopped = True
    finally:
        sys.settrace(old)
        before.clear()
    return stopped, seen[0]


sep = module.os.sep
_NAMES = {}


def names(code):
    import dis
    if code not in _NAMES:
        _NAMES[code] = {step.offset: step.opname for step in dis.get_instructions(code)}
    return _NAMES[code]


def _free(stores, locks):
    return not any([lock._is_owned() for lock in locks]) and all([store.readers == 0 for store in stores])


@pytest.mark.parametrize("kind", ["under", "alone", "reader"])
def test_returning_from_a_callback_releases_the_lock(kind):
    from sdim._locks import alone_under_lock, under_lock

    store, stopped, number = _after_store(_circuit()), True, 0
    lock = store.lock

    def body():
        assert lock._is_owned()
        return 1

    def work():
        if kind == "reader":
            assert store.held(body) == 1
        else:
            call = under_lock if kind == "under" else alone_under_lock
            assert call(lock, body) == 1
    while stopped:
        number += 1
        stopped, points = _stop_at(number, work)
        assert _free([store], [lock]) and sys.exception() is None, number
    assert number > 3 and number == points + 1


@pytest.mark.parametrize("kind", ["store", "one circuit", "a list", "two", "three with a list"])
def test_an_exception_leaves_no_lock_held(mode, kind):
    first, second, listed = _circuit(), _circuit(5), _circuit()
    listed.operations.append(listed.operations[0])
    listed.operations = list(listed.operations)
    circuits = {"store": [first], "one circuit": [first], "a list": [listed], "two": [first, second],
                "three with a list": [second, listed, first, second]}[kind]
    stores = [c.__dict__["operations"] for c in circuits if type(c.__dict__["operations"]) is _OperationStore]
    locks = [module._run_lock_of(c) for c in circuits] + [store.lock for store in stores]
    inside, number, stopped = [], 0, True
    points = 0

    def body():
        inside.append(all([lock._is_owned() for lock in locks]))

    def work():
        _with(stores[0] if kind == "store" else program._circuit_locks(circuits), body)
    while stopped:
        number += 1
        stopped, points = _stop_at(number, work)
        # Without the extension the locks of several circuits can wait for the end of the traceback.
        assert _free(stores, locks) and sys.exception() is None, number
    # The start of _with, and after the call of body and the one of __exit__, at least.
    assert number > 3 and number == points + 1 and inside and all(inside)


def test_the_points_are_those_of_signals(mode):
    """A Python __enter__ that takes the lock is found, so that the test above sees what it should."""
    class Old:
        def __enter__(self):
            lock.acquire()

        def __exit__(self, *_):
            lock.release()
    Old.__enter__.__code__ = Old.__enter__.__code__.replace(co_filename="sdim" + sep)
    Old.__exit__.__code__ = Old.__exit__.__code__.replace(co_filename="sdim" + sep)
    lock, held, number, stopped = module.RLock(), 0, 0, True
    while stopped:
        number += 1
        stopped, _ = _stop_at(number, lambda: _with(Old(), int))
        if lock._is_owned():
            held += 1
            lock.release()
    assert held == 2            # after acquire(), and at the start of __exit__


def test_an_exception_of_the_body_goes_out(mode):
    first, second = _circuit(), _circuit()
    for lock in (_after_store(first), program._circuit_locks([first, second])):
        with pytest.raises(_Stop):
            with lock:
                with lock if type(lock) is _OperationStore else program._circuit_locks([second, first]):
                    raise _Stop
        assert _free([_after_store(first), _after_store(second)], [_after_store(first).lock, _after_store(second).lock])


def test_an_append_of_another_thread_waits(mode):
    circuit = _circuit()
    store, done = _after_store(circuit), threading.Event()
    # A gate that the circuit has already: C++ appends it, unless it sees that something reads the store.
    thread = threading.Thread(target=lambda: (circuit.add_gate("H", 0), done.set()))
    if mode == "python":        # its append takes the lock itself
        with store:
            store._pack()
    with store:
        thread.start()
        assert not done.wait(0.1) and store.count() == 3
    assert done.wait(20)
    thread.join()
    assert store.count() == 4


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
def test_a_signal_while_it_waits(mode):
    """A handler raises while the second of two locks is not to be had: the first one is given back."""
    first, second = sorted([_circuit(), _circuit()], key=id)
    held, go = threading.Event(), threading.Event()

    def hold():
        with _after_store(second):
            held.set()
            go.wait(20)

    def handler(*_):
        raise _Stop
    thread, before = threading.Thread(target=hold), signal.signal(signal.SIGALRM, handler)
    try:
        thread.start()
        assert held.wait(20)
        with pytest.raises(_Stop):
            signal.setitimer(signal.ITIMER_REAL, 0.1)
            with program._circuit_locks([first, second]):
                raise AssertionError
        assert not _after_store(first).lock._is_owned() and _after_store(first).readers == 0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
        go.set()
        thread.join()
    assert _after_store(second).readers == 0


def _stop_at_random_times(work, free):
    """
    Runs work() over and over for a second, with a signal handler that raises about 0.1 ms after each start. Gives how often it
    raised, and whether free() was true every time. It ends at the first time that it was not.
    """
    stopped, end, armed = 0, time.monotonic() + 1, [False]

    def handler(*_):
        if armed[0]:
            armed[0] = False
            raise _Stop

    def rounds():
        # CPython 3.11 can overlook a signal until the next one, so the time ends the loop too.
        late = time.monotonic() + 0.01
        while time.monotonic() < late:
            work()
    before = signal.signal(signal.SIGALRM, handler)
    try:
        while time.monotonic() < end:
            try:
                armed[0] = True
                signal.setitimer(signal.ITIMER_REAL, 1e-4)
                rounds()
                armed[0] = False
            except _Stop:
                stopped += 1
            if not free():
                return stopped, False
    finally:
        armed[0] = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    return stopped, True


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
def test_signals_at_random_times(mode):
    circuits = [_circuit(), _circuit()]
    stores = [_after_store(circuit) for circuit in circuits]

    def work():
        _with(stores[0], int)
        if mode == "native":
            _with(program._circuit_locks(circuits), int)
    stopped, free = _stop_at_random_times(work, lambda: _free(stores, [store.lock for store in stores]))
    if not free:
        plain = threading.RLock()
        if not _stop_at_random_times(lambda: _with(plain, int), lambda: not plain._is_owned())[1]:
            pytest.xfail("Python 3.14 can run a signal handler between __enter__ and the block, which leaves a plain RLock held "
                         "too, and the store of a circuit still takes its lock with `with` (see sdim/_locks.py)")
    assert free
    assert stopped > 10


def test_a_program_of_two_circuits_runs(mode):
    first, second = _circuit(), Circuit(2, 3)
    second.add_gate("M", [0, 1])
    made = Program(first)
    made.append_circuit(second)
    assert len(made.simulate(shots=2)) == 2
    for circuit in (first, second):
        assert not module._run_lock_of(circuit)._is_owned()
        if type(circuit.__dict__["operations"]) is _OperationStore:     # without the extension the run made a list
            assert _after_store(circuit).readers == 0
