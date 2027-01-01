"""Load PyMatching's compiled graph for a first decode, leaving its Python dependencies for a public import."""
from __future__ import annotations

import importlib.machinery as machinery
import importlib.util as util
import sys
from _thread import get_ident
from time import monotonic, sleep

from sdim._locks import load_first
from sdim._signals import raised_by_signal_handler

_PACKAGE = "pymatching"
_NAME = "pymatching._cpp_pymatching"
_core = None
_owner = None


class _Reuse:
    """Let the normal import of the package put this same child on its parent.

    Keeping the module in sys.modules before its parent exists would leave
    pymatching._cpp_pymatching missing as an attribute of the package.
    """
    def __init__(self, module, spec):
        self.module = module
        self.spec = spec

    def find_spec(self, fullname, path, target=None):
        if fullname != _NAME or not path:
            return None
        found = machinery.PathFinder.find_spec(fullname, path)
        if found is None or found.origin != self.spec.origin:
            return None
        found.loader = self
        return found

    def create_module(self, spec):
        return self.module

    def exec_module(self, module):
        # The extension has already run. Let importlib finish publishing
        # it, including the attribute on the package.
        module.__spec__ = self.spec
        module.__loader__ = self.spec.loader
        if self in sys.meta_path:
            # If importlib sees exec_module raise, it will discard the
            # child. A retry must reuse the original graph module.
            try:
                sys.meta_path.remove(self)
            except BaseException:
                if self not in sys.meta_path:
                    sys.meta_path.insert(sys.meta_path.index(machinery.PathFinder), self)
                raise


def _previous(spec):
    # Keep the loop outside the frame that must release the lock. On
    # CPython a signal at the jump back can skip that frame's finally.
    for finder in sys.meta_path:
        if type(finder) is _Reuse and finder.spec.origin == spec.origin:
            return finder.module
    return None


def _can_lock(imp, me):
    # A second decoder must wait for the first, even on a slow filesystem.
    # A public import in parallel can leave a module lock held after fork.
    # Give an unmarked holder a moment to finish or publish its identity.
    # It could also be our caller, so never release an unmarked lock.
    if not imp.lock_held():
        return True
    until = monotonic() + 0.01
    while imp.lock_held():
        owner = _owner
        if owner is not None:
            return owner != me
        if monotonic() >= until:
            return False
        sleep(0.0002)
    return True


def _package_spec():
    # The caller already holds the import lock. util.find_spec takes it
    # again in a context manager which can leak a level on interruption.
    # Ask the same finders in order, leaving legacy hooks to importlib.
    for finder in sys.meta_path:
        find = getattr(finder, "find_spec", None)
        if find is None:
            return None
        spec = find(_PACKAGE, None, None)
        if spec is not None:
            return spec
    return None


def _load():
    global _core, _owner
    # CPython takes the import lock before a fork. Unlike a module lock
    # it won't be orphaned in the child if the fork interrupts this load.
    bootstrap = sys.modules.get("_frozen_importlib")
    imp = sys.modules.get("_imp")
    locks = getattr(bootstrap, "_module_locks", None)
    if imp is None or locks is None or sys.implementation.name != "cpython":
        return
    # As in sdim._locks.under_lock, include acquisition in the try.
    # A signal can raise just after acquire_lock, even inside __enter__.
    # Never risk releasing an import lock taken by our caller.
    me = get_ident()
    if not _can_lock(imp, me):
        return
    try:
        imp.acquire_lock()
        _owner = me
        # Look up both specs after marking the owner. Finding the package
        # also takes the import lock and can block in a filesystem lookup.
        if _core is not None or _PACKAGE in sys.modules or _NAME in sys.modules:
            return
        package = _package_spec()
        if (package is None or type(package.loader) is not machinery.SourceFileLoader
                or not package.submodule_search_locations or machinery.PathFinder not in sys.meta_path):
            return
        spec = machinery.PathFinder.find_spec(_NAME, package.submodule_search_locations)
        if spec is None or type(spec.loader) is not machinery.ExtensionFileLoader:
            return
        # An import that already found the package can still publish
        # it while we hold the global lock. If a module lock for either
        # name exists, leave that import to finish on the regular path.
        # CPython takes the global lock to look up a new module lock.
        if (_PACKAGE in locks or _NAME in locks or _PACKAGE in sys.modules
                or _NAME in sys.modules or _core is not None):
            return
        # A signal could have interrupted the preceding attempt just
        # after the finder was installed. Reuse its module too.
        previous = _previous(spec)
        if previous is not None:
            _core = previous
            return
        module = None
        try:
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)
            reuse = _Reuse(module, spec)
            sys.meta_path.insert(sys.meta_path.index(machinery.PathFinder), reuse)
            # Single-phase initializers publish the extension themselves.
            # Remove it before exposing the private reference. A signal
            # during this step has the same cleanup as a failed load.
            if sys.modules.get(_NAME) is module and _PACKAGE not in sys.modules:
                del sys.modules[_NAME]
            _core = module
        except BaseException:
            # A signal can also arrive after creation but before assignment.
            published = sys.modules.get(_NAME)
            if published is not None and _PACKAGE not in sys.modules and (
                    published is module or module is None and getattr(published, "__file__", None) == spec.origin):
                del sys.modules[_NAME]
            raise
    finally:
        if _owner == me:
            _owner = None
        try:
            imp.release_lock()
        except RuntimeError as error:  # interrupted before acquire_lock
            if raised_by_signal_handler(error):
                raise


def graph_module():
    """None for the ordinary loader, including for missing or broken installations."""
    if _core is None:
        try:
            load_first(_load)
        except Exception as error:
            if raised_by_signal_handler(error) or isinstance(error, MemoryError):
                raise
            return None
    return None if _PACKAGE in sys.modules else _core
