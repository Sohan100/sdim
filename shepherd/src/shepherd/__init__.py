"""
shepherd -- simulating and benchmarking qudit (q > 2) stabilizer circuits on top of sdim.

The main names can be imported from the package directly; each loads its module on first use,
so `import shepherd` itself is instant (sdim is only imported when something needs it):

    from shepherd import Study, run_study, NoiseModel, CSSCode, surface_code

See README.md, or `python -m shepherd --help`.
"""

from __future__ import annotations

import importlib
import os as _os
import sys
import types

# public name -> module that defines it
_EXPORTS = {
    "Task": "shepherd.task",
    "collect": "shepherd.collect",
    "TaskStats": "shepherd.stats",
    "read_stats_file": "shepherd.stats",
    "Study": "shepherd.study",
    "run_study": "shepherd.study",
    "NoiseModel": "shepherd.noise_model",
    "QECC": "shepherd.qecc",
    "PauliString": "shepherd.qecc",
    "CSSCode": "shepherd.codes.css",
    "hgp": "shepherd.codes.css",
    "repetition_code": "shepherd.codes.css",
    "surface_code": "shepherd.codes.css",
    "lacross_code": "shepherd.codes.css",
    "Decoder": "shepherd.decoder",
    "CompiledDecoder": "shepherd.decoder",
    "Experiment": "shepherd.experiment",
}

__all__ = sorted(_EXPORTS) + ["__version__"]

# The release, part of the mark under which sdim saves shepherd's numba kernels. Reading it from the
# package metadata would slow the first kernel call. It is that of pyproject.toml.
_CACHE_MARK = "0.1.0"


def _snapshot(folder):
    """
    (path, size, modification time, change time) of every Python file below `folder`. None where
    `folder` is not a folder on disk, as in a zip, and False where a file cannot be looked at.

    An edit that keeps a file's size and its time in seconds is not seen by Python's own check of
    a .pyc, so the old code may run and be saved under the new contents.
    """
    if not _os.path.isdir(folder):
        return None
    found, folders = [], [folder]
    try:
        while folders:
            try:
                with _os.scandir(folders.pop()) as entries:
                    for entry in entries:
                        try:
                            if entry.is_dir():
                                if entry.name != "__pycache__":
                                    folders.append(entry.path)
                            elif entry.name.endswith(".py"):
                                status = entry.stat()
                                found.append((entry.path, status.st_size, status.st_mtime_ns, status.st_ctime_ns))
                        except FileNotFoundError:    # a link without target, or removed meanwhile
                            pass                     # Python cannot import it either
            except FileNotFoundError:
                pass
    except OSError as caught:
        from sdim._signals import raised_by_signal_handler

        if raised_by_signal_handler(caught):
            raise
        return False
    return sorted(found)


# The source files as this process found them, before it read a module with a kernel: sdim caches
# shepherd's kernels under a digest of their contents only while they are still these.
_SOURCES = _snapshot(_os.path.dirname(__file__))


def _package_version() -> str:
    # importlib.metadata takes about 40 ms to import, so __version__ is read on first access.
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("shepherd")
    except PackageNotFoundError:        # running from a source tree that is not installed
        return "0.0.0+unknown"


def __getattr__(name: str):
    if name == "__version__":
        value = _package_version()
    else:
        module = _EXPORTS.get(name)
        if module is None:
            raise AttributeError(f"module 'shepherd' has no attribute {name!r}")
        value = getattr(importlib.import_module(module), name)
    globals()[name] = value             # later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


class _Package(types.ModuleType):
    """
    The package, in which `collect` is the function whatever was imported before.

    Python puts a submodule under its name in the package once it is imported, here by
    `shepherd.study` for one. `from shepherd import collect` then gave the module.
    """

    def __setattr__(self, name: str, value) -> None:
        if name == "collect" and isinstance(value, types.ModuleType):
            value = value.collect
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package
