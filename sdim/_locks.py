"""
Holds a lock around a call in the one form that always gives it back.

`with lock:` can leave the lock held: a signal handler that raises (Ctrl+C) can run between `__enter__`
and the block from Python 3.14 on, and there may be no memory for the arguments of `__exit__` before
Python 3.12. The next call then waits forever.

This module imports nothing of sdim, so any module can use it.
"""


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
