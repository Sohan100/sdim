"""The pause of the garbage collector that sdim and shepherd share."""

import gc
import os
from _thread import RLock, get_ident

from ._locks import under_lock

# The collector's switch is one for the whole process. The lock makes "read the state and switch it
# off" one step for all pauses. Without it a pause that begins while another ends could read "off",
# switch the collector off after the other had switched it on, and leave it off for good.
_lock = RLock()
_paused_by = None       # the thread whose pause switched the collector off and will switch it on
# The same for `while_paused`: the idents of all threads with such a pause. Each thread writes only its own, so no pause
# can overwrite what another one has noted.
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


class _gc_paused:
    """
    The pause as a context manager, for the callers that do not use `while_paused` yet. New code must not use it: Ctrl+C
    at the start of `__exit__` leaves the collector off.
    """
    __slots__ = ("was_enabled",)

    def __enter__(self):
        self.was_enabled = False
        try:
            under_lock(_lock, self._off)
        except BaseException:       # Ctrl-C while switching: the block does not run, nor its __exit__
            self.__exit__()
            raise

    def _off(self):
        global _paused_by
        self.was_enabled = gc.isenabled()
        if self.was_enabled:
            _paused_by = get_ident()
            gc.disable()        # only if it was on, since the pause of `while_paused` may have ended after the look

    def _on(self, only_mine=False):
        global _paused_by
        gc.enable()
        if not only_mine or _paused_by == get_ident():
            _paused_by = None

    def __exit__(self, *exc):
        if self.was_enabled:
            # Switch the collector on first. A fork between the two steps then still finds who
            # paused it, and its child switches it on.
            try:
                under_lock(_lock, self._on)
            except BaseException:
                under_lock(_lock, self._on, True)
                raise
        return False


def _after_fork_in_child():
    """A child has only the thread that forked, so a pause or a lock of another thread ends here."""
    global _lock, _paused_by
    _lock = RLock()
    # Switch the collector on first, for the second run of this function.
    if _paused_by is not None and _paused_by != get_ident():
        gc.enable()
        _paused_by = None
    for other in _paused.keys() - {get_ident()}:
        gc.enable()
        del _paused[other]


if hasattr(os, "register_at_fork"):
    # Twice, since Python drops what a signal handler raises in there and goes on with the next function. The second run
    # finds nothing to do, unless Ctrl+C has ended the first one.
    os.register_at_fork(after_in_child=_after_fork_in_child)
    os.register_at_fork(after_in_child=_after_fork_in_child)
