"""
Holds a lock around a call in the one form that always gives it back.

`with lock:` can leave the lock held: a signal handler that raises (Ctrl+C) can run between `__enter__`
and the block from Python 3.14 on, and there may be no memory for the arguments of `__exit__` before
Python 3.12. The next call then waits forever.

This module imports nothing of sdim, so any module can use it.
"""
from _thread import RLock, get_ident
from sys import _getframe
from time import monotonic, sleep

# For a call that draws while this thread is already in one: a signal handler or a finalizer made it. An RLock would let
# it in, and then both calls get wrong rows.
IN_A_CALL = ("the sampler is in the middle of another call of this thread, so a signal handler or finalizer can't draw "
             "from it")


# The idents of the threads that prepare a fork. `sdim.circuit._before_fork` looks through the frames of the other
# threads for the locks that the child has to release. A call that took a lock after that look and before the fork
# would leave it held in the child, so each function that takes one looks here first and waits. A call that has
# passed this point already has its frame, where the look finds the lock.
FORKING = []

# The idents of the threads that load modules inside a call. A child that is forked in the middle of a load waits forever
# when it needs the module too, since the thread that would finish it is not there. So a fork waits for these threads.
LOADING = []


def let_fork() -> None:
    """Waits while another thread prepares a fork, which takes about a millisecond."""
    until = monotonic() + 1.0
    while FORKING and get_ident() not in FORKING and get_ident() not in LOADING:
        if monotonic() > until:
            # A fork handler of other code waits, maybe for this thread. Or Ctrl+C has ended the handler that clears this.
            FORKING.clear()
            return
        sleep(0.0002)


def load_first(load) -> None:
    """
    `load()`, which imports modules that a call is the first to need. A fork of another thread waits until it is done. Call it
    before the call takes a lock, since a module that loads can wait for a thread that wants the lock.
    """
    me = get_ident()
    try:
        _start_load(me)
        load()
    finally:
        try:
            LOADING.remove(me)
        except ValueError:          # interrupted before the append, or a fork has waited too long
            pass


def _start_load(me: int) -> None:
    # A function of its own, so that Ctrl+C at the end of a turn of this loop still reaches the clean-up of load_first.
    LOADING.append(me)
    while FORKING and me not in FORKING:
        LOADING.remove(me)      # the fork came first
        let_fork()
        LOADING.append(me)


def wait_for_loads() -> None:
    """Waits, before a fork, for the modules that other threads load through `load_first`."""
    me, until = get_ident(), None
    while any(ident != me for ident in LOADING):
        if until is None:
            until = monotonic() + (1.0 if _imports(_getframe()) else 60.0)
        elif monotonic() > until:
            # The load waits, maybe for this thread, which is in the middle of an import itself or holds a lock of other code.
            LOADING.clear()
            return
        sleep(0.0002)


def _imports(frame) -> bool:
    while frame is not None and frame.f_globals.get("__name__") != "importlib._bootstrap":
        frame = frame.f_back
    return frame is not None


class CopiedLock(RLock):
    """An RLock for an object that can be pickled or copied in depth. The new object gets a lock of its own."""

    def __reduce_ex__(self, protocol):
        return CopiedLock, ()


def under_lock(lock, call, *args):
    """`call(*args)` while this thread holds `lock`, which must be an RLock."""
    if lock._is_owned():
        return call(*args)      # a call inside a call: the outer one gives the lock back
    if FORKING:
        let_fork()
    try:
        lock.acquire()          # in the `try`, for a signal handler that raises right after it
        result = call(*args)    # keep the instruction after the call inside the try too
    finally:
        try:
            lock.release()      # needs no memory
        except RuntimeError:    # the lock was not taken, since `acquire` was interrupted
            pass
    return result


def alone_under_lock(lock, call, *args):
    """`under_lock` for a call that draws rows: RuntimeError when this thread already holds the lock."""
    if lock._is_owned():
        raise RuntimeError(IN_A_CALL)
    if FORKING:
        let_fork()
    try:
        lock.acquire()
        result = call(*args)
    finally:
        try:
            lock.release()
        except RuntimeError:
            pass
    return result
