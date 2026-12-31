"""
Holds a lock around a call in the one form that always gives it back.

`with lock:` can leave the lock held: a signal handler that raises (Ctrl+C) can run between `__enter__`
and the block from Python 3.14 on, and there may be no memory for the arguments of `__exit__` before
Python 3.12. The next call then waits forever.

This module imports nothing of sdim, so any module can use it.
"""

import os
import threading

# Held while a call loads a module that later calls share. A fork waits for it: the child does not have the thread that was
# loading the module, and would wait forever for the import lock of that thread.
LOADING = threading.RLock()


def _after_fork() -> None:
    try:
        LOADING.release()
    except RuntimeError:    # a signal handler raised before the lock was taken
        pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=LOADING.acquire, after_in_parent=_after_fork, after_in_child=_after_fork)


# For a call that draws while this thread is already in one: a signal handler or a finalizer made it. An RLock would let
# it in, and then both calls get wrong rows.
IN_A_CALL = ("the sampler is in the middle of another call of this thread, so a signal handler or finalizer can't draw "
             "from it")


def under_lock(lock, call, *args):
    """`call(*args)` while this thread holds `lock`, which must be an RLock."""
    outer = lock._is_owned()        # a call inside a call: the outer one gives the lock back
    try:
        if not outer:
            lock.acquire()          # in the `try`, for a signal handler that raises right after it
        return call(*args)
    finally:
        if not outer:
            try:
                lock.release()      # needs no memory
            except RuntimeError:    # the lock was not taken, since `acquire` was interrupted
                pass


def alone_under_lock(lock, call, *args):
    """`under_lock` for a call that draws rows: RuntimeError when this thread already holds the lock."""
    if lock._is_owned():
        raise RuntimeError(IN_A_CALL)
    try:
        lock.acquire()
        return call(*args)
    finally:
        try:
            lock.release()
        except RuntimeError:
            pass
