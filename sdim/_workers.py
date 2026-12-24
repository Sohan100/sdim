"""
Plain threads for one call, waited for on every way out of it, also when a signal handler raises.

A handler that raises (Ctrl+C) can do so between any two steps of the calling thread.
`threading.Thread` is not safe against that: an interrupted `start` can lose the exception or leave
a lock of `threading` held, after which new threads block for good, `join` until Python 3.12 can
mark a running thread as stopped, and an exception raised while a finished `Thread` is freed is
dropped. So the threads here are started by one call into C, and the caller follows each through
bytes that only that thread writes.

A `try` does not cover every step of its block: an interrupt at the jump of a loop can pass it by.
So the loops are in functions of their own, and the `try` around such a function holds only the
call. For the same reason no lock is taken here in code that the calling thread runs, `work`
included: an interrupt can leave a lock held.

A second interrupt can still pass by the handling of the first. So everything runs inside a `with`
block whose exit, in the extension, waits for the threads where no signal handler runs. Without the
extension that last wait is missing: two interrupts within microseconds of each other can then
leave the call while a thread still runs.
"""

from __future__ import annotations

import _thread
import contextlib
import time

# What a start raises when there are no more threads. Any other error of it is raised.
_NO_MORE_THREADS = ("can't start new thread", "can't create new thread at interpreter shutdown")
_STARTING = 0.1    # seconds for a thread whose start raised to show that it was created
_POLL = 0.001      # seconds between two looks at a worker
_STARTING_UP, _STARTED = 1, 2    # `_Team.state` of a thread whose start was called, and returned


def _start(function, args):
    """Starts function(*args) on a new thread. Returns what can be joined, or None before Python 3.13."""
    joinable = getattr(_thread, "start_joinable_thread", None)
    if joinable is None:
        _thread.start_new_thread(function, args)
        return None
    return joinable(lambda: function(*args), daemon=True)


def run_on_threads(work, more: int, failures, stop=None, step=None) -> None:
    """
    Calls work(ended) on the calling thread and on up to `more` further threads, and returns or
    raises only when none of them runs it any more.

    Args:
        work: Takes tasks until there are none or `ended[0]` is set, which it reads before each
            task. It records the exceptions of its tasks in `failures` and does not raise them.
            It takes no lock to hand out tasks or to record.
        more: Threads to start. Fewer run when the system has no more threads.
        failures: The list that `work` records into. The caller raises from it.
        stop: Called after a failure or an interrupt, to end the tasks that run.
        step: Seconds between two looks for a failure while the calling thread waits, or None to
            wait for the workers without looking.

    Raises:
        BaseException: What was raised in the calling thread outside `work`, such as a
            KeyboardInterrupt. It is raised when the workers have ended, the latest one when
            there are several.
    """
    team = _Team(work, more)
    with _last_wait(team, failures, stop):
        error = None
        try:
            team.start_and_work(step)
        except BaseException as caught:
            error = caught
        finish = _Finish(team, failures, stop, error)
        try:
            finish.until_done()
        finally:
            team.wait()         # at once, unless an interrupt cut `until_done` itself short
        if finish.error is not None:
            try:
                raise finish.error
            finally:
                finish.error = error = None


def _last_wait(team, failures, stop):
    """A context whose exit returns only when no thread of `team` runs, however many interrupts come."""
    from ._backend import _native

    native = _native()
    if native is None:
        return contextlib.nullcontext()
    return native.WorkerWait(team.ended, team.state, team.begun, team.finished, failures, stop)


class _Team:
    """The threads of one call. `wait` returns when none of them runs `work` or ever will."""

    def __init__(self, work, more: int):
        self.work, self.more = work, more
        self.ended = bytearray(1)
        self.begun, self.finished = bytearray(more), bytearray(more)
        self.locks, self.handles = [], []   # one of each for every thread; a lock is held until its thread ends
        self.state = bytearray(more)        # 0, _STARTING_UP or _STARTED for each thread

    def _run(self, k):
        self.begun[k] = 1
        try:
            if not self.ended[0]:
                self.work(self.ended)
        finally:
            self.finished[k] = 1
            self.locks[k].release()

    def start_and_work(self, step) -> None:
        for k in range(self.more):
            lock = _thread.allocate_lock()
            lock.acquire()
            self.locks.append(lock)
            self.state[k] = _STARTING_UP
            try:
                self.handles.append(_start(self._run, (k,)))
            except RuntimeError as refused:
                if str(refused) not in _NO_MORE_THREADS:
                    raise
                self.state[k] = 0           # this thread and the ones that run share the tasks
                break
            self.state[k] = _STARTED
        self.work(self.ended)
        for k in range(self.state.count(_STARTED)):
            # The lock only wakes the caller. After an interrupt here the bytes are read instead.
            while not self.finished[k] and not (self.ended[0] and step is not None):
                if self.locks[k].acquire(True, -1 if step is None else step):
                    break

    def wait(self) -> None:
        self.ended[0] = 1
        for k in range(len(self.state)):
            if not self.state[k]:
                continue
            if self.state[k] != _STARTED:   # its start raised: it may or may not exist
                until = time.monotonic() + _STARTING
                while not self.begun[k] and time.monotonic() < until:
                    time.sleep(_POLL)
                if not self.begun[k]:
                    continue                # if it comes up later, it sees `ended` and does nothing
            while not self.finished[k]:
                time.sleep(_POLL)
        for handle in self.handles:
            if handle is not None:
                handle.join()               # until the thread itself is gone, so a fork finds none


class _Finish:
    """Ends a team, also over further interrupts, and keeps the latest one in `error`."""

    def __init__(self, team, failures, stop, error):
        self.team, self.failures, self.stop, self.error = team, failures, stop, error
        self.stops_left = 3                 # an interrupt can cut stop() short, so it is tried again

    def _once(self) -> None:
        self.team.ended[0] = 1
        if self.stop is not None and self.stops_left and (self.error is not None or self.failures):
            self.stops_left -= 1
            self.stop()
            self.stops_left = 0
        self.team.wait()

    def until_done(self) -> None:
        while True:
            try:
                self._once()
                return
            except BaseException as caught:
                self.error = caught
