"""The pause of the garbage collector that sdim and shepherd share."""

import gc
import os
from _thread import get_ident

# The idents of all threads whose pause has switched the collector off and will switch it on. Each thread writes only its
# own, so no pause can overwrite what another one has noted.
_paused = {}


def while_paused(work, *args):
    """
    `work(*args)` with Python's cyclic garbage collector switched off.

    Building a model or a circuit creates many small objects and no reference cycles, and every full collection that
    this allocation triggers walks the whole heap. The pause changes nothing but the time taken.

    The switch is one for the whole process. Pauses may nest and may overlap in threads. A pause that finds the
    collector on switches it off and later on again, so the rest of a pause that began earlier or later may run with the
    collector on. A pause that finds it off changes nothing. So no order of the threads leaves it off, without a lock.

    This is a function that takes the work, not a context manager. A signal handler that raises (Ctrl+C) can run before
    the first step of an `__exit__` that is written in Python, and from Python 3.14 on also between `__enter__` and the
    block. Here all of it is inside one `try`, and Python runs no handler between the start of the `finally` and
    `gc.enable`, which is written in C.
    """
    me, mine = get_ident(), False
    try:
        if gc.isenabled():
            mine = True
            _paused[me] = None      # before the switch, for a fork between the two
            gc.disable()
        result = work(*args)        # keep the instruction after the call inside the `try` too
    finally:
        if mine:
            try:
                gc.enable()
            finally:                # also after a signal handler that raises right after `enable`
                _paused.pop(me, None)
    return result


def collect_what_is_due():
    """
    For the end of a paused call that others usually follow, such as reading a circuit. A collection that came due in the
    pause, mostly for what the imports made, would otherwise run at the first step of the next call, such as the first
    error model of a process. Python runs it here for a new object, if the collector is on. A set, since Python takes a
    list, dict or tuple from its spare ones, which starts no collection.
    """
    set()


def _after_fork_in_child():
    """A child has only the thread that forked, so the pauses of the other threads end here."""
    for other in _paused.keys() - {get_ident()}:
        gc.enable()         # first, for the second run of this function
        del _paused[other]


if hasattr(os, "register_at_fork"):
    # Twice, since Python drops what a signal handler raises in there and goes on with the next function. The second run
    # finds nothing to do, unless Ctrl+C has ended the first one.
    os.register_at_fork(after_in_child=_after_fork_in_child)
    os.register_at_fork(after_in_child=_after_fork_in_child)
