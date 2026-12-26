"""A test that hangs ends the run with the stacks of all threads (conftest.py)."""

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

_TESTS = {
    "test": "def test_it():\n    wait_for_ever()\n",
    "fixture": "@pytest.fixture\ndef slow():\n    wait_for_ever()\n\n\ndef test_it(slow):\n    pass\n",
    # The run goes on for longer than the limit after its tests.
    "quick": "import atexit\natexit.register(time.sleep, 2)\n\n\ndef test_it():\n    pass\n",
    "off": "def test_it():\n    time.sleep(2)\n",
}


@pytest.mark.parametrize("name", _TESTS)
def test_a_test_that_hangs_ends_the_run_with_its_stack(name, tmp_path):
    shutil.copy(pathlib.Path(__file__).with_name("conftest.py"), tmp_path)
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_child.py").write_text(
        "import time\n\nimport pytest\n\n\ndef wait_for_ever():\n    time.sleep(600)\n\n\n" + _TESTS[name])
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_child.py"], cwd=tmp_path,
                         env={**os.environ, "SDIM_TEST_SECONDS": "0" if name == "off" else "1"}, capture_output=True, text=True,
                         timeout=300)
    if name in ("test", "fixture"):
        assert run.returncode != 0
        assert "Timeout" in run.stderr and "in wait_for_ever" in run.stderr and "test_child.py" in run.stderr, run.stderr
        assert "1 passed" not in run.stdout
    else:
        assert run.returncode == 0 and "1 passed" in run.stdout, run.stdout + run.stderr
        assert "Timeout" not in run.stderr
