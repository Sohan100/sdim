"""
The sdim release in the index of each saved numba kernel (`sdim._jit._CACHE_MARK`).

numba reads a saved kernel as current from the kernel's own source file alone: its time and size
before numba 0.68, its contents from 0.68 on. A function of another file is compiled into the
kernel, and two sdim releases can differ in that function only.
"""

import os
import re
import subprocess
import sys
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


def _run(folder, *mark) -> str:
    """`answer(0)` of the module in `folder` and its cache hits, under this release's mark or `mark`."""
    package = Path(sdim.__file__).resolve().parent
    path = os.pathsep.join([str(folder), str(package.parent)] + [p for p in [os.environ.get("PYTHONPATH")] if p])
    env = dict(os.environ, NUMBA_CACHE_DIR=str(folder / "cache"), PYTHONPATH=path, PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-c", SCRIPT, *mark], env=env, cwd=folder, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.mark.skipif(bool(numba.config.DISABLE_JIT), reason="no kernel is saved without the JIT")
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


def test_the_mark_is_the_release():
    """The mark of this checkout is the version of its pyproject.toml."""
    root = Path(__file__).resolve().parent.parent
    version = re.search(r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    assert sdim._jit._CACHE_MARK == version.group(1)
