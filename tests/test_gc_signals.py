"""Deliver SIGINT at a chosen step of a collector pause, without timers."""
import gc
import signal
import sys
import threading

import pytest

from sdim import _backend, _gc, read_circuit
from sdim.stim_io import from_stim


class Interrupted(BaseException):
    pass


@pytest.fixture(autouse=True)
def sigint():
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("Python delivers signals on its main thread")
    if hasattr(signal, "pthread_sigmask") and signal.SIGINT in signal.pthread_sigmask(signal.SIG_BLOCK, []):
        pytest.skip("SIGINT is blocked")

    def stop(signum, frame):
        raise Interrupted

    enabled, owner = gc.isenabled(), _gc._paused_by
    previous = signal.signal(signal.SIGINT, stop)
    try:
        gc.enable()
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        _gc._paused_by = owner
        (gc.enable if enabled else gc.disable)()


def _interrupt(call, at):
    if sys.gettrace() is not None:
        pytest.skip("the debugger or test runner owns the trace hook")

    def trace(frame, event, arg):
        if at(frame, event):
            sys.settrace(None)
            signal.raise_signal(signal.SIGINT)
        return trace

    with pytest.raises(Interrupted):
        try:
            sys.settrace(trace)
            call()
        finally:
            sys.settrace(None)
    assert not _gc._lock._is_owned()


@pytest.mark.parametrize("entering", [True, False], ids=["enter", "exit"])
@pytest.mark.parametrize("operation", ["chp", "stim", "deferred", "iadd", "imul"])
def test_interrupted_read_can_be_retried(tmp_path, operation, entering):
    if operation == "chp":
        path = tmp_path / "one.chp"
        path.write_text("#\nd 2\nH 0\nM 0\n")

        def read():
            return read_circuit(str(path))
    else:
        if not _backend.native_available():
            pytest.skip("the deferred Stim reader needs the extension")
        text = "REPEAT 2 {\n" + "M 0\nDETECTOR rec[-1]\n" * 200 + "}\nM 0\n"
        more = "H 0\n" + "M 0\n" * 60

        def read():
            nonlocal circuit
            if operation == "stim":
                return from_stim(text, return_info=True)[0]
            if operation == "iadd":
                circuit += piece
            elif operation == "imul":
                circuit *= 3
            else:
                circuit.operations
            return circuit

        circuit, piece = from_stim(text), from_stim(more)
    expected = read().operations
    if operation != "chp":
        circuit, piece = from_stim(text), from_stim(more)
        assert vars(circuit)["operations"].unread is not None

    def edge(frame, event):
        # Just after switching off or just before switching on, with the lock released.
        return (event == ("return" if entering else "call") and frame.f_code is _gc.under_lock.__code__
                and frame.f_back.f_code is _gc._gc_paused.call.__code__ and not gc.isenabled())

    _interrupt(read, edge)
    assert gc.isenabled() and _gc._paused_by is None
    assert read().operations == expected


@pytest.mark.parametrize("claimed", [False, True], ids=["before-claim", "after-claim"])
def test_interrupted_entry_preserves_the_next_owner(monkeypatch, claimed):
    ready, release = threading.Event(), threading.Event()

    def hold():
        ready.set()
        release.wait(20)

    worker = threading.Thread(target=_gc._gc_paused().call, args=(hold,))
    under_lock = _gc.under_lock

    def handoff(lock, call, *args):
        try:
            return under_lock(lock, call, *args)
        except Interrupted:
            # The first pause never switched off. Another thread takes the switch before cleanup.
            assert gc.isenabled() and not lock._is_owned()
            worker.start()
            assert ready.wait(10)
            assert (gc.isenabled(), _gc._paused_by) == (False, worker.ident)
            raise

    def edge(frame, event):
        return (event == "line" and frame.f_code is _gc._gc_paused._off.__code__
                and frame.f_locals["self"].was_enabled and gc.isenabled()
                and (_gc._paused_by == threading.get_ident()) == claimed)

    monkeypatch.setattr(_gc, "under_lock", handoff)
    try:
        _interrupt(lambda: _gc._gc_paused().call(lambda: pytest.fail("interrupted body ran")), edge)
        assert ready.is_set() and (gc.isenabled(), _gc._paused_by) == (False, worker.ident)
    finally:
        release.set()
        if worker.ident is not None:
            worker.join(10)
    assert not worker.is_alive() and gc.isenabled() and _gc._paused_by is None


@pytest.mark.parametrize("nested", [False, True])
def test_interrupt_inside_an_existing_pause(nested):
    def inside():
        before = gc.isenabled(), _gc._paused_by
        with pytest.raises(Interrupted):
            _gc._gc_paused().call(signal.raise_signal, signal.SIGINT)
        assert (gc.isenabled(), _gc._paused_by) == before

    if nested:
        _gc._gc_paused().call(inside)
        assert gc.isenabled() and _gc._paused_by is None
    else:
        gc.disable()
        inside()


@pytest.mark.parametrize("entering", [True, False], ids=["enter", "exit"])
def test_returning_handler_can_pause_again(entering):
    if sys.gettrace() is not None:
        pytest.skip("the debugger or test runner owns the trace hook")
    pause = _gc._gc_paused
    target = (pause._off if entering else pause._on).__code__
    observed = []

    def handler(signum, frame):
        observed.append((pause().call(gc.isenabled), gc.isenabled(), _gc._paused_by))

    def trace(frame, event, arg):
        # The outer pause owns the switch, just before disabling or just after enabling collection.
        if (event == "line" and frame.f_code is target and gc.isenabled()
                and _gc._paused_by == threading.get_ident()):
            sys.settrace(None)
            signal.raise_signal(signal.SIGINT)
        return trace

    signal.signal(signal.SIGINT, handler)
    try:
        sys.settrace(trace)
        outer = pause().call(gc.isenabled)
    finally:
        sys.settrace(None)
    assert observed == [(False, True, threading.get_ident())]
    assert not outer and gc.isenabled() and _gc._paused_by is None and not _gc._lock._is_owned()
