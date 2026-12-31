"""
Holds a lock around a call in the one form that always gives it back.

`with lock:` can leave the lock held: a signal handler that raises (Ctrl+C) can run between `__enter__`
and the block from Python 3.14 on, and there may be no memory for the arguments of `__exit__` before
Python 3.12. The next call then waits forever.

This module imports nothing of sdim, so any module can use it.
"""
from _thread import RLock, get_ident
from time import monotonic, sleep

# Held while `sdim._dem_event_first` loads the module that its later calls share.
LOADING = RLock()


def release_after_fork() -> None:
    """Gives LOADING back to where it was before the fork."""
    try:
        LOADING.release()
    except RuntimeError:    # a signal handler raised before the lock was taken
        pass


# For a call that draws while this thread is already in one: a signal handler or a finalizer made it. An RLock would let
# it in, and then both calls get wrong rows.
IN_A_CALL = ("the sampler is in the middle of another call of this thread, so a signal handler or finalizer can't draw "
             "from it")


# The idents of the threads that prepare a fork. `sdim.circuit._before_fork` looks through the frames of the other
# threads for the locks that the child has to release. A call that took a lock after that look and before the fork
# would leave it held in the child, so each function that takes one looks here first and waits. A call that has
# passed this point already has its frame, where the look finds the lock.
FORKING = []


def let_fork() -> None:
    """Waits while another thread prepares a fork, which takes about a millisecond."""
    until = monotonic() + 1.0
    while FORKING and get_ident() not in FORKING:
        if monotonic() > until:
            # A fork handler of other code waits, maybe for this thread. Or Ctrl+C has ended the handler that clears this.
            FORKING.clear()
            return
        sleep(0.0002)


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
