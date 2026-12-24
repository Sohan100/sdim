"""
The marks of each saved numba kernel (`sdim._jit._cache_marks`): the release, and the state of the sources.

numba reads a saved kernel as current from the kernel's own source file alone: its time and size
before numba 0.68, its contents from 0.68 on. A function of another file is compiled into the
kernel, and two sdim releases can differ in that function only.
"""

import importlib
import os
import re
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import numba
import pytest

import sdim

HELPER = """from sdim._jit import _kernel


@_kernel
def step(x):
    return x + {step}
"""

KERNEL = """from sdim._jit import _kernel
from helper import step


@_kernel
def answer(x):
    return step(x)
"""

SCRIPT = """import sys
import sdim._jit
if len(sys.argv) > 1:
    sdim._jit._CACHE_MARK = sys.argv[1]
import marked
print(marked.answer(0), sum(marked.answer.stats.cache_hits.values()))
"""


def _python(folder, *args, package=None):
    """Python with the modules of `folder`, their kernels cached below it, and sdim from `package`."""
    package = package or Path(sdim.__file__).resolve().parent.parent
    path = os.pathsep.join([str(folder), str(package)] + [p for p in [os.environ.get("PYTHONPATH")] if p])
    env = dict(os.environ, NUMBA_CACHE_DIR=str(folder / "cache"), PYTHONPATH=path, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, *args], env=env, cwd=folder, capture_output=True, text=True, timeout=300)


def _run(folder, *mark) -> str:
    """`answer(0)` of the module in `folder` and its cache hits, under this release's mark or `mark`."""
    done = _python(folder, "-c", SCRIPT, *mark)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


needs_saved_kernels = pytest.mark.skipif(bool(numba.config.DISABLE_JIT), reason="no kernel is saved without the JIT")


@needs_saved_kernels
def test_a_kernel_saved_under_an_older_mark_is_not_loaded(tmp_path):
    """A kernel's file keeps its time, size and contents while a helper compiled into it changes."""
    helper = tmp_path / "helper.py"
    helper.write_text(HELPER.format(step=1))
    (tmp_path / "marked.py").write_text(KERNEL)
    assert _run(tmp_path, "0.0.0") == "1 0"
    assert _run(tmp_path, "0.0.0") == "1 1", "the kernel was not saved"

    helper.write_text(HELPER.format(step=2))
    assert _run(tmp_path, "0.0.0") == "1 1", "numba alone sees the helper's change"

    assert _run(tmp_path) == "2 0"
    assert _run(tmp_path) == "2 1"


def _old_and_new(folder):
    """A kernel saved by release 0.0.0 with a helper that adds 1; the helper then adds 2."""
    helper = folder / "helper.py"
    helper.write_text(HELPER.format(step=1))
    (folder / "marked.py").write_text(KERNEL)
    assert _run(folder, "0.0.0") == "1 0"
    helper.write_text(HELPER.format(step=2))


# Runs in place of numba's write of the data file of `answer`, which follows that of its index.
AT_THE_DATA_FILE = """import os, subprocess, sys
from numba.core.caching import IndexDataCacheFile
save = IndexDataCacheFile._save_data


def at_the_data_file(self, name, data):
    if name.startswith("marked.answer"):
        {what}
    save(self, name, data)


IndexDataCacheFile._save_data = at_the_data_file
import marked
marked.answer(0)
"""

SECOND_PROCESS = ('print(subprocess.run([sys.executable, "-c", "import marked; print(marked.answer(0))"],'
                  ' capture_output=True, text=True).stdout.strip())')


@needs_saved_kernels
@pytest.mark.parametrize("what", [SECOND_PROCESS, "os._exit(3)", "raise OSError(28, 'No space left on device')"],
                         ids=["second process", "killed", "disk full"])
def test_the_new_index_never_names_an_old_data_file(tmp_path, what):
    """Between the write of the index and that of the data file, and for good if the second never happens."""
    _old_and_new(tmp_path)
    done = _python(tmp_path, "-c", AT_THE_DATA_FILE.format(what=what))
    if what == SECOND_PROCESS:
        assert done.returncode == 0, done.stderr
        assert done.stdout.split() == ["2"]
    else:
        assert done.returncode != 0
    assert _run(tmp_path).split()[0] == "2"


@needs_saved_kernels
def test_a_change_of_an_sdim_source_file_is_a_new_state(tmp_path):
    """The same version number: a checkout or a branch install with another helper."""
    helper = tmp_path / "helper.py"
    helper.write_text(HELPER.format(step=1))
    (tmp_path / "marked.py").write_text(KERNEL)
    assert _run(tmp_path) == "1 0"
    helper.write_text(HELPER.format(step=2))
    assert _run(tmp_path) == "1 1", "numba alone sees the helper's change"
    changed = ("import sys, sdim._jit\n"
               "sdim._jit._source_digest = lambda package: 'changed'\n"
               "import marked\n"
               "print(marked.answer(0))\n")
    assert _python(tmp_path, "-c", changed).stdout.split() == ["2"]
    # The data files of the other state are removed.
    assert len(list((tmp_path / "cache").rglob("marked.answer*.nbc"))) == 1


@needs_saved_kernels
@pytest.mark.parametrize("change", ["del cache_file._data_name_pattern",
                                    "cache_file._data_name_pattern = 'x.{number}.bin'",
                                    "cache_file._data_name = lambda number: 'x.1.nbc'",
                                    "del cache_file._source_stamp"])
def test_a_cache_file_of_another_shape_is_not_used(tmp_path, change):
    """A numba whose cache file is not as expected: the kernel compiles, and nothing is read or written."""
    _old_and_new(tmp_path)
    before = {path: path.read_bytes() for path in (tmp_path / "cache").rglob("*") if path.is_file()}
    script = ("import marked\n"
              "for kernel in (marked.answer, marked.step):\n"
              "    cache_file = kernel._cache._cache_file\n"
              f"    {change}\n"
              "print(marked.answer(0), sum(marked.answer.stats.cache_hits.values()))\n")
    done = _python(tmp_path, "-c", script)
    assert done.stdout.split() == ["2", "0"], done.stderr
    assert {path: path.read_bytes() for path in (tmp_path / "cache").rglob("*") if path.is_file()} == before


# Imports a copy of sdim, writes one of its source files, then compiles its first kernel.
WRITTEN_AFTER_IMPORT = """import os, time
import sdim._jit
time.sleep(0.2)
with open(os.path.join(os.path.dirname(sdim.__file__), "_primes.py"), "a") as source:
    source.write("# written after the import\\n")
import marked
print(marked.answer(0))
"""


@needs_saved_kernels
def test_no_kernel_is_cached_after_a_source_file_is_written(tmp_path):
    """The modules in memory may then be older than the files, whose mark they must not be saved under."""
    copy = tmp_path / "copy"
    shutil.copytree(Path(sdim.__file__).resolve().parent, copy / "sdim",
                    ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyd"))
    (tmp_path / "helper.py").write_text(HELPER.format(step=1))
    (tmp_path / "marked.py").write_text(KERNEL)
    time.sleep(0.2)    # the copy is older than the import
    done = _python(tmp_path, "-c", WRITTEN_AFTER_IMPORT, package=copy)
    assert done.stdout.split() == ["1"], done.stderr
    assert not list((tmp_path / "cache").rglob("*.nb?"))
    # A process that imports the written files caches as usual.
    assert _python(tmp_path, "-c", "import marked; marked.answer(0)", package=copy).returncode == 0
    assert list((tmp_path / "cache").rglob("marked.answer*.nbc"))


def test_the_source_digest_follows_names_sizes_and_times(tmp_path, monkeypatch):
    package = tmp_path / "digested"
    package.mkdir()
    (package / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module("digested")
    monkeypatch.setattr(sdim, "_IMPORTED_NS", 2 ** 63)    # the files below are written after the import
    digest = sdim._jit._source_digest.__wrapped__
    seen = {digest("digested")}
    (package / "a.py").write_text("x = 1\n")
    seen.add(digest("digested"))
    os.utime(package / "a.py", ns=(1, 1))
    seen.add(digest("digested"))
    (package / "a.py").write_text("x = 10\n")
    os.utime(package / "a.py", ns=(1, 1))
    seen.add(digest("digested"))
    assert len(seen) == 4
    assert digest("sys") == ""


def test_shepherd_kernels_hold_shepherds_release(monkeypatch):
    monkeypatch.setitem(sys.modules, "shepherd", types.SimpleNamespace(_CACHE_MARK="9.9", __path__=[]))
    assert sdim._jit._cache_marks("sdim.dem") == (sdim._jit._CACHE_MARK, sdim._jit._source_digest("sdim"))
    assert sdim._jit._cache_marks("shepherd.decoders.union_find")[2] == "9.9"


def test_the_mark_is_the_release():
    """The marks of this checkout are the versions of its two pyproject.toml files."""
    root = Path(__file__).resolve().parent.parent

    def version(path):
        return re.search(r'^version = "([^"]+)"', path.read_text(encoding="utf-8"), re.M).group(1)

    assert sdim._jit._CACHE_MARK == version(root / "pyproject.toml")
    shepherd = root / "shepherd"
    mark = re.search(r'^_CACHE_MARK = "([^"]+)"', (shepherd / "src/shepherd/__init__.py").read_text(encoding="utf-8"), re.M)
    assert mark.group(1) == version(shepherd / "pyproject.toml")
