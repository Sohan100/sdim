"""Load PyMatching's compiled graph for a first decode, leaving its Python dependencies for a public import."""
from __future__ import annotations

import importlib.machinery as machinery
import importlib.util as util
import sys

from sdim._locks import load_first
from sdim._signals import raised_by_signal_handler

_PACKAGE = "pymatching"
_NAME = "pymatching._cpp_pymatching"
_core = None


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
            sys.meta_path.remove(self)


def _load():
    global _core
    # CPython takes the import lock before a fork. Unlike a module lock
    # it won't be orphaned in the child if the fork interrupts this load.
    bootstrap = sys.modules.get("_frozen_importlib")
    context = getattr(bootstrap, "_ImportLockContext", None)
    locks = getattr(bootstrap, "_module_locks", None)
    if context is None or locks is None or sys.implementation.name != "cpython":
        return
    package = util.find_spec(_PACKAGE)
    if (package is None or type(package.loader) is not machinery.SourceFileLoader
            or not package.submodule_search_locations or machinery.PathFinder not in sys.meta_path):
        return
    spec = machinery.PathFinder.find_spec(_NAME, package.submodule_search_locations)
    if spec is None or type(spec.loader) is not machinery.ExtensionFileLoader:
        return
    with context():
        # An import that already found the package can still publish
        # it while we hold the global lock. If a module lock for either
        # name exists, leave that import to finish on the regular path.
        # CPython takes the global lock to look up a new module lock.
        if (_PACKAGE in locks or _NAME in locks or _PACKAGE in sys.modules
                or _NAME in sys.modules or _core is not None):
            return
        # A signal could have interrupted the preceding attempt just
        # after the finder was installed. Reuse its module too.
        for finder in sys.meta_path:
            if type(finder) is _Reuse and finder.spec.origin == spec.origin:
                _core = finder.module
                return
        module = None
        try:
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)
            reuse = _Reuse(module, spec)
            sys.meta_path.insert(sys.meta_path.index(machinery.PathFinder), reuse)
            _core = module
        finally:
            # Single-phase extension initializers also publish their module themselves.
            # A signal can arrive after creation and before the assignment.
            published = sys.modules.get(_NAME)
            if published is not None and _PACKAGE not in sys.modules and (
                    published is module or module is None and getattr(published, "__file__", None) == spec.origin):
                del sys.modules[_NAME]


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
