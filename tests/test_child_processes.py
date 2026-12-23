"""Child processes of the tests import the installed sdim (see conftest.py)."""

import os
import subprocess
import sys

import sdim


def test_a_child_started_in_the_repository_root_imports_the_same_sdim():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    child = subprocess.run([sys.executable, "-c", "import sdim; print(sdim.__file__)"], cwd=root, capture_output=True,
                           text=True, check=True, timeout=300)
    assert child.stdout.strip() == sdim.__file__
