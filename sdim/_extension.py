"""
Loads the optional C++ extension `sdim._native` for the three places that use it: sdim._backend for the
kernels, sdim.circuit for its store and sdim.gatedata for the copies of the gate table.  sdim.program and sdim.stim_io
load it when they are imported, so that the first call doesn't have to.

Only two answers are for good: the extension was not built, or SDIM_NO_NATIVE switches it off.  Any other
error can pass, for example when the process has no file descriptor left at that moment.  The results are the
same without the extension, so nothing would show that a whole run is slower.
"""

import os
import sys

from ._signals import raised_by_signal_handler

_TRUE = ("1", "true", "yes", "on")

# After an error the import is tried again at the 2nd, 4th, 8th, ... question after it, at most this many times.
_MAX_TRIES = 16

# The extension, None before it has been loaded, False when it is missing or all tries have failed.
_module = None
# The extension once `loaded` has given it to a call. From then on SDIM_NO_NATIVE changes nothing.
_used = None
_tries = _asked = 0
# Why there is none.
error = None


def switched_off() -> bool:
    if _module and not _module.variable_is_set("SDIM_NO_NATIVE"):
        return False
    return os.environ.get("SDIM_NO_NATIVE", "").strip().lower() in _TRUE


def absent() -> bool:
    """Whether this process runs without the extension, as far as can be told without loading it."""
    if switched_off():
        return True
    path = sys.modules[__package__].__path__
    try:
        return all(getattr(finder, "find_spec", lambda *_: None)(f"{__package__}._native", path) is None
                   for finder in list(sys.meta_path))
    except (ImportError, OSError) as caught:
        if raised_by_signal_handler(caught):
            raise
        return False


def loaded():
    """`load()` for a call that has little time: None if the extension isn't there yet or SDIM_NO_NATIVE has to be read."""
    global _used
    if _used is None and _module and not _module.variable_is_set("SDIM_NO_NATIVE"):
        _used = _module
    return _used


def load():
    """`sdim._native`, False if it is not to be asked for again, or None if a later call can get it."""
    global _module, _tries, _asked, error
    if _used is not None:
        return _used
    if switched_off():
        error = "SDIM_NO_NATIVE is set"
        return False
    if _module is not None:
        return _module
    _asked += 1
    if _asked < 1 << _tries:
        return None
    _tries += 1
    from importlib import import_module
    try:
        _module = import_module("._native", __package__)
        error = None
    except (ImportError, OSError, MemoryError) as caught:
        if raised_by_signal_handler(caught):
            raise
        error = f"{type(caught).__name__}: {caught}"
        if isinstance(caught, ModuleNotFoundError) or _tries >= _MAX_TRIES:
            _module = False
    return _module
