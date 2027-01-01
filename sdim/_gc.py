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


class _gc_paused:
    """
    Pauses Python's cyclic garbage collector (a context manager).

    Building a model or a circuit creates many small objects and no reference
    cycles, and every full collection that this allocation triggers walks the
    whole heap. Pausing the collector changes nothing but the time taken.
    The switch is process-wide. Pauses may nest and may overlap in threads:
    the collector is on again when the pause that switched it off ends, so the
    rest of a pause that began later may run with the collector on.
    A class and not a generator function: entering it costs a model of a small
    circuit a measurable part of its build.
    """
    __slots__ = ("was_enabled", "_previous_owner")

    def call(self, function, *args):
        """Call function(*args) with collection paused, restoring it even on an interrupted exit."""
        self.was_enabled = False
        try:
            try:
                under_lock(_lock, self._off)
                result = function(*args)
            finally:
                if self.was_enabled:
                    under_lock(_lock, self._on)
        except BaseException:
            # A signal can interrupt the cleanup itself. Retry only our own switch,
            # checking again inside the lock in case another pause has started.
            if self.was_enabled and _paused_by == get_ident():
                under_lock(_lock, self._on)
            raise
        return result

    def __enter__(self):
        self.was_enabled = False
        try:
            under_lock(_lock, self._off)
        except BaseException:       # Ctrl-C while switching: the block does not run, nor its __exit__
            self.__exit__()
            raise

    def _off(self):
        global _paused_by
        # A signal handler may pause again between recording the owner and disabling collection.
        self._previous_owner = _paused_by
        self.was_enabled = gc.isenabled()
        if self.was_enabled:
            _paused_by = get_ident()
        gc.disable()

    def _on(self):
        global _paused_by
        # An interrupted entry may have released the lock before it switched off.
        # A later pause can now own the switch.
        if _paused_by == get_ident():
            gc.enable()
            # Keep a surrounding pause of this thread. A different thread may have finished.
            if self._previous_owner != _paused_by:
                _paused_by = None

    def __exit__(self, *exc):
        if self.was_enabled:
            # Switch the collector on first. A fork between the two steps then still finds who
            # paused it, and its child switches it on.
            try:
                under_lock(_lock, self._on)
            except BaseException:
                under_lock(_lock, self._on)
                raise
        return False


def _after_fork_in_child():
    """A child has only the thread that forked, so a pause or a lock of another thread ends here."""
    global _lock, _paused_by
    _lock = RLock()
    if _paused_by is not None and _paused_by != get_ident():
        _paused_by = None
        gc.enable()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
