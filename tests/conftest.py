"""A child process that a test starts imports the sdim that the test run imports."""

import os

import sdim

_SDIM_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))

# Without PYTHONSAFEPATH, `python -c` and `python -m` put the current folder first on the path, so a child
# started in the repository root imports the source tree instead of an installed sdim.
os.environ["PYTHONSAFEPATH"] = "1"
os.environ["PYTHONPATH"] = os.pathsep.join(
    [_SDIM_FOLDER] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != _SDIM_FOLDER])
