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


# A helper of a copy of sdim, and a kernel of another file that compiles it in. Neither loads
# sdim._jit at its import, so the edits below fall between the import and the first kernel.
PROBE = """from sdim._lazy_jit import _kernel


@_kernel
def step(x):
    return x + {step}
"""

LAZY_KERNEL = """from sdim._lazy_jit import _kernel
from sdim._probe import step


@_kernel
def answer(x):
    return step(x)


@_kernel
def later(x):
    return step(x)
"""

EDIT_AFTER_IMPORT = """import os, sys
import marked
assert "sdim._jit" not in sys.modules
path = os.path.join(os.path.dirname(sys.modules["sdim"].__file__), "_probe.py")
with open(path) as source:
    new = source.read().replace("x + 1", "x + 2")
with open(path, "w") as source:
    source.write(new)
{times}
print(marked.answer(0))
"""

EDIT_AFTER_FIRST_USE = """import os, sys
import marked
print(marked.answer(0))
path = os.path.join(os.path.dirname(sys.modules["sdim"].__file__), "_probe.py")
with open(path, "a") as source:
    source.write("# changed")
marked.later(0)
"""

HIT = "import marked; print(marked.answer(0), sum(marked.answer.stats.cache_hits.values()))"


def _copy_of_sdim(folder):
    """A copy of sdim with the helper `_probe`, and the module `marked` that compiles it in."""
    copy = folder / "copy"
    shutil.copytree(Path(sdim.__file__).resolve().parent, copy / "sdim",
                    ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyd"))
    (copy / "sdim" / "_probe.py").write_text(PROBE.format(step=1))
    (folder / "marked.py").write_text(LAZY_KERNEL)
    return copy


@needs_saved_kernels
@pytest.mark.parametrize("times", ["", "os.utime(path, ns=(10 ** 18, 10 ** 18))"], ids=["new time", "old time"])
def test_a_source_file_changed_after_the_import_is_not_cached(tmp_path, times):
    """The process runs the code from before the change, which the next process must not load."""
    copy = _copy_of_sdim(tmp_path)
    done = _python(tmp_path, "-c", EDIT_AFTER_IMPORT.format(times=times), package=copy)
    assert done.stdout.split() == ["1"], done.stderr
    assert not list((tmp_path / "cache").rglob("*.nb?"))
    assert _python(tmp_path, "-c", HIT, package=copy).stdout.split() == ["2", "0"]
    assert _python(tmp_path, "-c", HIT, package=copy).stdout.split() == ["2", "1"]


@needs_saved_kernels
def test_no_kernel_is_saved_after_a_later_change(tmp_path):
    copy = _copy_of_sdim(tmp_path)
    assert _python(tmp_path, "-c", EDIT_AFTER_FIRST_USE, package=copy).stdout.split() == ["1"]
    assert list((tmp_path / "cache").rglob("marked.answer*.nbc"))
    assert not list((tmp_path / "cache").rglob("marked.later*.nbc"))


@needs_saved_kernels
def test_the_same_files_with_new_times_keep_their_kernels(tmp_path):
    if tuple(int(part) for part in numba.__version__.split(".")[:2]) < (0, 68):
        pytest.skip("this numba compares the time of a kernel's own file")
    copy = _copy_of_sdim(tmp_path)
    assert _python(tmp_path, "-c", HIT, package=copy).stdout.split() == ["1", "0"]
    for path in [tmp_path / "marked.py", *copy.rglob("*.py")]:
        os.utime(path, ns=(10 ** 18, 10 ** 18))
    assert _python(tmp_path, "-c", HIT, package=copy).stdout.split() == ["1", "1"]


@needs_saved_kernels
def test_sdim_in_a_zip_keeps_its_kernels(tmp_path):
    from numba.core import caching

    kept = "1" if hasattr(caching, "ZipCacheLocator") or hasattr(caching, "_ZipCacheLocator") else "0"     # numba 0.59 has none
    copy = _copy_of_sdim(tmp_path)
    archive = shutil.make_archive(str(tmp_path / "sdim"), "zip", copy)
    script = "from sdim._probe import step; print(step(0), sum(step.stats.cache_hits.values()))"
    assert _python(tmp_path, "-c", script, package=archive).stdout.split() == ["1", "0"]
    assert _python(tmp_path, "-c", script, package=archive).stdout.split() == ["1", kept]


def test_the_digest_follows_names_and_contents_and_not_times(tmp_path, monkeypatch):
    package = tmp_path / "digested"
    package.mkdir()
    (package / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("digested")
    module._snapshot = sdim._snapshot
    digest = sdim._jit._source_digest.__wrapped__

    def now():
        module._SOURCES = sdim._snapshot(str(package))    # as a new process would find them
        return digest("digested")

    first = now()
    os.utime(package / "__init__.py", ns=(1, 1))
    assert digest("digested") is None, "a file changed since the import"
    assert now() == first
    (package / "a.py").write_text("x = 1\n")
    second = now()
    (package / "a.py").write_text("x = 2\n")
    assert len({first, second, now()}) == 3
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


def _link(target, path):
    try:
        os.symlink(target, path)
    except (OSError, NotImplementedError):
        pytest.skip("cannot make a symbolic link here")


def _package(name):
    """The package. Without an installed shepherd, the folder shepherd/ of the checkout can be imported as an empty one."""
    if name == "shepherd":
        pytest.importorskip("shepherd.decoders")
    return importlib.import_module(name)


def _package_snapshot(package):
    return _package(package)._snapshot


@pytest.mark.parametrize("package", ["sdim", "shepherd"])
def test_a_link_without_target_is_left_out_and_other_errors_stop_the_cache(tmp_path, package):
    snapshot = _package_snapshot(package)
    (tmp_path / "a.py").write_text("")
    _link("me@host.123:456", tmp_path / ".#a.py")    # what Emacs makes for an unsaved buffer
    assert [os.path.basename(path) for path, *_ in snapshot(str(tmp_path))] == ["a.py"]
    _link("loop.py", tmp_path / "loop.py")
    assert snapshot(str(tmp_path)) is False
    assert snapshot(str(tmp_path / "a.zip" / "package")) is None


@needs_saved_kernels
def test_a_link_without_target_does_not_hide_a_change(tmp_path):
    copy = _copy_of_sdim(tmp_path)
    _link("me@host.123:456", copy / "sdim" / ".#circuit.py")
    assert _python(tmp_path, "-c", HIT, package=copy).stdout.split() == ["1", "0"]
    assert _python(tmp_path, "-c", HIT, package=copy).stdout.split() == ["1", "1"]
    (copy / "sdim" / "_probe.py").write_text(PROBE.format(step=22))
    assert _python(tmp_path, "-c", HIT, package=copy).stdout.split() == ["22", "0"]


# Runs a kernel, which opens the cache, then changes the helper and only then imports it.
EDIT_BEFORE_MODULE = """import os, sys
from sdim._other import other
other(0)
path = os.path.join(os.path.dirname(sys.modules["sdim"].__file__), "_probe.py")
with open(path) as source:
    new = source.read().replace("x + 1", "x + 22")
with open(path, "w") as source:
    source.write(new)
import marked
print(marked.answer(0), sum(marked.answer.stats.cache_hits.values()))
"""


@needs_saved_kernels
def test_a_module_read_after_a_change_loads_nothing(tmp_path):
    """The warm cache holds the old helper inside `answer`; this process imports the new one."""
    copy = _copy_of_sdim(tmp_path)
    (copy / "sdim" / "_other.py").write_text(PROBE.format(step=1).replace("def step", "def other"))
    assert _python(tmp_path, "-c", HIT, package=copy).stdout.split() == ["1", "0"]
    done = _python(tmp_path, "-c", EDIT_BEFORE_MODULE, package=copy)
    assert done.stdout.split() == ["22", "0"], done.stderr


@pytest.mark.parametrize("package", ["sdim", "shepherd"])
def test_a_first_kernel_of_a_changed_file_stops_the_cache(monkeypatch, package):
    module = _package(package)
    monkeypatch.setattr(sdim._lazy_jit, "_checked_modules", set())
    name = {"sdim": "sdim._geometric", "shepherd": "shepherd.decoders._jit"}[package]
    path = importlib.import_module(name).__file__
    status = os.stat(path)
    entry = (path, status.st_size, status.st_mtime_ns, status.st_ctime_ns)
    monkeypatch.setattr(module, "_SOURCES", [entry])
    sdim._lazy_jit._check_source(name)
    assert module._SOURCES == [entry]
    sdim._lazy_jit._checked_modules.clear()
    module._SOURCES = [(path, status.st_size + 1, status.st_mtime_ns, status.st_ctime_ns)]
    sdim._lazy_jit._check_source(name)
    assert module._SOURCES is False
