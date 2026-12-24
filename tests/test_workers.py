"""
`sdim._workers`: no call returns or raises while one of its threads still runs a task, and an
interrupt is not lost. Interrupts are planted right after a thread is started, where
`threading.Thread.start` lost them, and sent as real signals.
"""

import pathlib
import signal
import threading
import time
import types

import pytest

from sdim import _magic_engine, _workers
from sdim.dem import _run_tasks

_start = _workers._start


class Tasks:
    """Tasks that take a while. Counts those that the calling thread does not run."""

    def __init__(self, seconds=0.02):
        self.seconds, self.running, self.done, self.lock = seconds, 0, [], threading.Lock()
        self.caller = threading.current_thread()

    def __call__(self, i):
        if threading.current_thread() is self.caller:
            time.sleep(self.seconds)            # an interrupt here would leave the count wrong
        else:
            with self.lock:
                self.running += 1
            time.sleep(self.seconds)
            with self.lock:
                self.running -= 1
        self.done.append(i)


def engine_run(task, count, threads):
    _magic_engine._run(task, count, threads)


RUNNERS = [_run_tasks, engine_run]


def check_nothing_runs(tasks):
    assert tasks.running == 0
    done = len(tasks.done)
    time.sleep(3 * tasks.seconds)
    assert len(tasks.done) == done and tasks.running == 0


def plant(monkeypatch, start):
    """Replaces the start of a thread by `start(number of the call, function, args)`."""
    calls = []

    def planted(function, args):
        calls.append(1)
        return start(len(calls), function, args)

    monkeypatch.setattr(_workers, "_start", planted)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("raised", [KeyboardInterrupt(), TimeoutError("alarm")],
                         ids=["interrupt", "a handler's own exception"])
@pytest.mark.parametrize("which", [1, 3])
def test_an_interrupt_after_a_thread_runs(monkeypatch, run, raised, which):
    tasks = Tasks()

    def start(number, function, args):
        handle = _start(function, args)
        if number == which:
            time.sleep(0.005)                   # so that the thread is in a task
            raise raised
        return handle

    plant(monkeypatch, start)
    with pytest.raises(type(raised)) as caught:
        run(tasks, 200, 4)
    assert caught.value is raised
    assert len(tasks.done) < 20                 # the workers stopped at their next task
    check_nothing_runs(tasks)


@pytest.mark.parametrize("run", RUNNERS)
def test_an_interrupt_before_a_thread_is_created(monkeypatch, run):
    tasks = Tasks()

    def start(number, function, args):
        raise KeyboardInterrupt

    plant(monkeypatch, start)
    began = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        run(tasks, 10, 4)
    assert time.monotonic() - began < 2 and not tasks.done


@pytest.mark.parametrize("run", RUNNERS)
def test_a_thread_that_comes_up_after_the_call_has_ended_does_nothing(monkeypatch, run):
    tasks, late = Tasks(), []

    def start(number, function, args):
        late.append(threading.Timer(0.4, function, args))
        late[0].start()
        raise KeyboardInterrupt

    plant(monkeypatch, start)
    with pytest.raises(KeyboardInterrupt):
        run(tasks, 10, 2)
    late[0].join()
    assert not tasks.done


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("inside", [False, True], ids=["plain", "in an except block"])
@pytest.mark.parametrize("message", _workers._NO_MORE_THREADS)
def test_no_more_threads_leaves_the_tasks_to_the_others(monkeypatch, run, inside, message):
    tasks = Tasks(0.001)

    def start(number, function, args):
        if number == 2:
            raise RuntimeError(message)
        return _start(function, args)

    plant(monkeypatch, start)
    if inside:                                  # the refusal then has a __context__
        try:
            raise ValueError("handled by the caller")
        except ValueError:
            run(tasks, 20, 4)
    else:
        run(tasks, 20, 4)
    assert sorted(tasks.done) == list(range(20))


@pytest.mark.parametrize("run", RUNNERS)
def test_another_runtime_error_of_a_start_is_raised(monkeypatch, run):
    def start(number, function, args):
        raise RuntimeError("something else")

    plant(monkeypatch, start)
    with pytest.raises(RuntimeError, match="something else"):
        run(Tasks(), 10, 3)


@pytest.mark.skipif(not hasattr(signal, "pthread_kill"), reason="needs pthread_kill")
@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("interrupts", [1, 3])
def test_signals_while_the_caller_waits(run, interrupts):
    """The first ends the call. Those that follow do not cut the wait short, the last comes out."""
    main, raised = threading.main_thread().ident, []
    sent, running = [], []

    def handler(signum, frame):
        raised.append(KeyboardInterrupt(len(raised)))
        raise raised[-1]

    def task(i):
        if threading.get_ident() == main:
            time.sleep(0.05)                    # the workers take the other tasks meanwhile
            return
        running.append(i)
        time.sleep(0.1)                         # the caller has no task left and waits
        if not sent:
            sent.append(1)
            for _ in range(interrupts):
                signal.pthread_kill(main, signal.SIGALRM)
                time.sleep(0.05)
        time.sleep(0.2)
        running.remove(i)

    old = signal.signal(signal.SIGALRM, handler)
    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            run(task, 3, 3)
    finally:
        signal.signal(signal.SIGALRM, old)
    assert not running
    assert len(raised) == interrupts and caught.value is raised[-1]


def test_stop_is_called_again_when_an_interrupt_cuts_it_short():
    calls, release = [], threading.Event()
    caller = threading.current_thread()

    def task(i):
        if threading.current_thread() is caller:
            time.sleep(0.02)
            raise ValueError("a task fails")
        release.wait(10)

    def stop():
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        release.set()

    began = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        _magic_engine._run(task, 4, 2, stop)
    assert len(calls) == 2 and time.monotonic() - began < 5


def test_an_interrupt_that_cuts_the_end_of_a_call_short(monkeypatch):
    """`finally` waits again."""
    tasks, sleeps = Tasks(0.1), []

    def sleep(seconds):
        sleeps.append(1)
        if len(sleeps) == 1:
            raise KeyboardInterrupt
        time.sleep(seconds)

    def start(number, function, args):
        handle = _start(function, args)
        time.sleep(0.005)
        raise KeyboardInterrupt

    plant(monkeypatch, start)
    monkeypatch.setattr(_workers, "time", types.SimpleNamespace(sleep=sleep, monotonic=time.monotonic))
    monkeypatch.setattr(_workers._Finish, "until_done", lambda self: self._once())
    with pytest.raises(KeyboardInterrupt):
        _run_tasks(tasks, 40, 2)
    check_nothing_runs(tasks)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs a timer signal")
@pytest.mark.parametrize("run", RUNNERS)
def test_timer_signals_at_random_places(run):
    """One signal in each call, after 0 to 1 ms: every one comes out, and nothing runs after it."""
    class Alarm(BaseException):
        pass

    armed, fired, seen, tasks = [False], [], 0, Tasks(0.0002)

    def handler(signum, frame):
        if armed[0]:
            armed[0] = False
            fired.append(1)
            raise Alarm

    old = signal.signal(signal.SIGALRM, handler)
    try:
        until, k = time.monotonic() + 3, 0
        while time.monotonic() < until:
            k += 1
            try:
                armed[0] = True
                signal.setitimer(signal.ITIMER_REAL, 1e-6 + (k % 997) * 1e-6)
                run(tasks, 8, 2 + k % 2)
                armed[0] = False
            except Alarm:
                seen += 1
            signal.setitimer(signal.ITIMER_REAL, 0)
            assert tasks.running == 0, k
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert seen == len(fired) and seen > 20


def test_only_the_workers_module_starts_threads():
    """So that every call has the same way out."""
    package = pathlib.Path(_workers.__file__).parent
    starts = ("threading.Thread(", "threading.Timer(", "ThreadPoolExecutor", "start_new_thread",
              "start_joinable_thread")
    found = {path.name for path in package.rglob("*.py")
             if path.name != "_workers.py" and any(s in path.read_text(encoding="utf-8") for s in starts)}
    assert not found
