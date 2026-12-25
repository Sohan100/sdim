"""A child process that a test starts imports the sdim that the test run imports."""

import os

import pytest

import sdim
import sdim.circuit
from sdim import _streams

_SDIM_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))

# Without PYTHONSAFEPATH, `python -c` and `python -m` put the current folder first on the path, so a child
# started in the repository root imports the source tree instead of an installed sdim.
os.environ["PYTHONSAFEPATH"] = "1"
os.environ["PYTHONPATH"] = os.pathsep.join(
    [_SDIM_FOLDER] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != _SDIM_FOLDER])


@pytest.fixture(autouse=True)
def no_lock_left():
    """Fails a test that leaves this thread with a lock of all circuits, which a later test's threads would wait for."""
    yield
    held = 0
    for lock in sdim.circuit._FORK_MODULE_LOCKS:
        while lock._is_owned():
            lock.release()
            held += 1
    assert not held, "the test has left a lock of sdim.circuit._FORK_MODULE_LOCKS held"


@pytest.fixture
def streams_of_2_0(monkeypatch):
    """The samplers of sdim 2.0, for tests of their caches, kernels and stored rows. No other test may depend on them."""
    monkeypatch.setattr(_streams, "EVENTS", False)
    monkeypatch.setattr(_streams, "COMPOSITE", False)


@pytest.fixture(params=(True, False), ids=("events", "2.0"))
def both_streams(request, monkeypatch):
    """The test on the default samplers and on those of sdim 2.0."""
    monkeypatch.setattr(_streams, "EVENTS", request.param)
    monkeypatch.setattr(_streams, "COMPOSITE", request.param)
