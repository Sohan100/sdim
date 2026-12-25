"""
`sdim._workers`: no call returns or raises while one of its threads still runs a task, and an
interrupt is not lost. Interrupts are planted right after a thread is started, where
`threading.Thread.start` lost them, and sent as real signals.
"""

import _thread
import functools
from sdim import _workers
import gc
import pathlib
import random
import signal
import sys
import threading
import time
import types

import numpy as np
import pytest

from sdim import _backend, _magic_engine, _tasks, _workers, dem, magic
from sdim.dem import _run_tasks
from sdim.stim_io import from_stim

_start = _workers._start

# Only the extension can wait for the threads where no signal handler runs.
needs_last_wait = pytest.mark.skipif(_backend._native() is None or not hasattr(signal, "setitimer"),
                                     reason="needs the extension and a timer signal")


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


def interrupt_twice(monkeypatch, second):
    """The first interrupt comes when a thread has started, `second()` when the caller has just caught it."""
    def start(number, function, args):
        handle = _start(function, args)
        time.sleep(0.005)
        raise KeyboardInterrupt

    def finish(self, *args):
        second()
        raise KeyboardInterrupt

    plant(monkeypatch, start)
    monkeypatch.setattr(_workers._Finish, "__init__", finish)


@needs_last_wait
@pytest.mark.parametrize("run", RUNNERS)
def test_a_second_interrupt_before_the_wait(monkeypatch, run):
    tasks = Tasks(0.1)
    interrupt_twice(monkeypatch, lambda: None)
    with pytest.raises(KeyboardInterrupt):
        run(tasks, 40, 2)
    check_nothing_runs(tasks)


@needs_last_wait
def test_signals_faster_than_the_clock_do_not_hold_the_last_wait(monkeypatch):
    """A sleep that starts over with what is left after each signal would never end."""
    tasks = Tasks(0.1)
    old = signal.signal(signal.SIGALRM, lambda *_: None)
    try:
        interrupt_twice(monkeypatch, lambda: signal.setitimer(signal.ITIMER_REAL, 5e-6, 5e-6))
        began = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            _run_tasks(tasks, 40, 2)
        assert time.monotonic() - began < 5
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    check_nothing_runs(tasks)


@needs_last_wait
@pytest.mark.parametrize("kind", ["faults", "state"])
def test_interrupted_calls_of_a_sampler_that_keeps_a_block(monkeypatch, kind):
    """
    One to three signals in each call, microseconds apart. No thread runs a task when a call has ended, and the
    rows are those of a sampler that nothing interrupted.
    """
    path = pathlib.Path(__file__).parent / "testdata" / "xtim" / "xdem" / "distillation_15_1_3_gatenoise.stim"
    lines = path.read_text().splitlines(True)
    circuit = from_stim("".join(line for line in lines if not line.startswith("OUTPUT_QUBITS")))
    monkeypatch.setattr(dem, "_SAMPLE_PARALLEL_WORK", 0)        # threads for small calls too
    if kind == "faults":
        made = magic.model(circuit)

        def make():
            return magic.MagicSampler(made, seed=3, dtype="auto")

        sizes = [1000, 100, 700, 37]
    else:
        def make():
            return _magic_engine.StateSampler(circuit, seed=3, strict=True)

        sizes = [2000, 100, 1700, 37]

    def running():
        for frame in sys._current_frames().values():
            top = frame
            while frame is not None and frame.f_code is not _workers._Team._run.__code__:
                frame = frame.f_back
            if frame is not None and top is not frame:
                return True
        return False

    class Alarm(BaseException):
        pass

    armed, left, raised = [False], [0], [0]

    def handler(signum, frame):
        if armed[0] and left[0]:
            left[0] -= 1
            raised[0] += 1
            raise Alarm

    def arm(signals, after, then):
        left[0], armed[0] = signals, True
        signal.setitimer(signal.ITIMER_REAL, after, then)

    def disarm():
        armed[0] = False
        signal.setitimer(signal.ITIMER_REAL, 0)

    rng = random.Random(1)
    plain, sampler = make(), make()
    for n in sizes:
        plain.sample(n, threads=4)
    took = {}
    for n in sizes:
        began = time.perf_counter()
        plain.sample(n, threads=4)
        took[n] = time.perf_counter() - began
    reference = make().sample(400 * max(sizes), threads=1)[:2]
    old = signal.signal(signal.SIGALRM, handler)
    places, calls = {0}, 0
    try:
        until = time.monotonic() + 30
        while raised[0] < 300 and time.monotonic() < until:
            n = sizes[calls % len(sizes)]
            calls += 1
            failed, out = 0, None
            while out is None:
                try:
                    try:
                        # After four tries the call runs through, also one that the signals slow down.
                        signals = rng.choice((1, 2, 3)) if failed < 4 else 0
                        arm(signals, rng.uniform(1e-6, 1.2 * took[n]), rng.uniform(5e-6, 3e-5))
                        out = sampler.sample(n, threads=4)[:2]
                        armed[0] = False
                    finally:
                        disarm()
                except Alarm:
                    armed[0] = False
                    failed += 1
                assert not running()
                # The next call would wait for ever for a lock that was left held.
                assert not sampler._lock._is_owned()
            # A call that raised has left the stream where it was, or had drawn its rows already. Few rows can
            # equal those a call further on, so every place where the stream can be is kept.
            fits = {at + j * n for at in places for j in range(failed + 1)}
            places = {at + n for at in fits if at + n <= len(reference[0])
                      and all(np.array_equal(a, b[at:at + n]) for a, b in zip(out, reference))}
            assert places, f"call {calls} returned other rows: {n} shots, {failed} tries before, from {sorted(fits)[:5]}"
            if max(places) > len(reference[0]) - 10 * max(sizes):
                sampler, places = make(), {0}
    finally:
        disarm()
        signal.signal(signal.SIGALRM, old)
    assert raised[0] >= 20          # a loaded machine gets through fewer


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

    old, collecting = signal.signal(signal.SIGALRM, handler), gc.isenabled()
    try:
        gc.collect()
        gc.disable()                # Python drops what a handler raises while the callback of a weak reference runs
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
        if collecting:
            gc.enable()
    assert seen == len(fired) and seen > 20


def test_only_the_workers_module_starts_threads():
    """So that every call has the same way out."""
    package = pathlib.Path(_workers.__file__).parent
    starts = ("threading.Thread(", "threading.Timer(", "ThreadPoolExecutor", "start_new_thread",
              "start_joinable_thread")
    found = {path.name for path in package.rglob("*.py")
             if path.name != "_workers.py" and any(s in path.read_text(encoding="utf-8") for s in starts)}
    assert not found


@pytest.mark.parametrize("extension", [True, False])
def test_a_thread_without_memory_for_its_first_frame(monkeypatch, extension):
    # Such a thread starts and ends without running anything: `int` stands for it, which needs no Python frame.
    def dead_start(function, args):
        joinable = getattr(_thread, "start_joinable_thread", None)
        if joinable is None:
            _thread.start_new_thread(int, args)
            return None
        return joinable(functools.partial(int, *args), daemon=True)

    if not extension:
        monkeypatch.setattr(_backend, "_native", lambda: None)
    monkeypatch.setattr(sys, "unraisablehook", lambda unraisable: None)
    monkeypatch.setattr(_workers, "_start", dead_start)
    done = []
    began = time.monotonic()
    dem._run_tasks(done.append, 8, 4)
    assert sorted(done) == list(range(8))
    assert time.monotonic() - began < 10


def test_a_lost_error_of_a_task_is_not_a_result(monkeypatch):
    real = _tasks.run_on_threads

    def forgets(work, more, failures, **kwargs):
        real(work, more, failures, **kwargs)
        failures.clear()                        # as if there had been no memory to add to it

    def task(i):
        if i == 3:
            raise ValueError("lost")

    monkeypatch.setattr(_tasks, "run_on_threads", forgets)
    with pytest.raises(MemoryError, match="did not run"):
        dem._run_tasks(task, 8, 4)


@pytest.mark.parametrize("threads", [1, 4])
def test_an_interrupt_inside_a_system_error_comes_out_as_itself(threads):
    def task(i):
        raise SystemError("returned a result with an exception set") from KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        dem._run_tasks(task, 4, threads)


def test_a_held_interrupt_does_not_restart_the_wait_for_a_start(monkeypatch):
    team = _workers._Team(lambda ended: None, 1)
    team.state[0] = _workers._STARTING_UP       # its start raised, and it never comes up

    def interrupted(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(_workers.time, "sleep", interrupted)
    began = time.monotonic()
    while time.monotonic() - began < 10:
        try:
            team.wait()
            break
        except KeyboardInterrupt:
            pass
    assert time.monotonic() - began < 1
