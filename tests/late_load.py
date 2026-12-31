"""Checks the rule of `sdim._dem_event_first._rest`: no thread holds another lock of sdim while it loads the event sampler."""

import gc
import sys
import traceback
from _thread import RLock

from sdim import _dem_event_first
from sdim._locks import LOADING

_LOADERS = ("importlib", "_frozen_importlib")
_load = _dem_event_first._load


def held_locks() -> list:
    """The RLocks that this thread holds, but LOADING and those of an import that is under way."""
    # `type`, since `isinstance` raises for a weak proxy whose object is gone.
    return [lock for lock in gc.get_objects() if issubclass(type(lock), RLock) and lock is not LOADING and lock._is_owned()
            and not any(type(owner).__module__.startswith(_LOADERS) or type(owner) is dict and "_blocking_on" in owner
                        for owner in gc.get_referrers(lock))]


def forget(monkeypatch) -> list:
    """
    Makes the next call that needs the event sampler load it again, as the first one of a process does. Gives a list that gets
    one entry for each load: "" if this thread held no other lock of sdim, and the stack if it did.
    """
    loads = []

    def load():
        loads.append("".join(traceback.format_stack(sys._getframe(1))) if held_locks() else "")
        return _load()

    for name in vars(_dem_event_first._rest()._Rest):
        if not name.startswith("__"):
            later = _dem_event_first._Later()
            later.name = name
            setattr(_dem_event_first.EventDemSampler, name, later)
    monkeypatch.setattr(_dem_event_first, "_load", load)
    _dem_event_first._whole = None
    return loads
