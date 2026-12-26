"""A child process that a test starts imports the sdim that the test run imports."""

import contextlib
import faulthandler
import os
import sys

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
    for name in ("EVENTS", "COMPOSITE", "FRAMES"):
        monkeypatch.setattr(_streams, name, False)


@pytest.fixture(params=(True, False), ids=("events", "2.0"))
def both_streams(request, monkeypatch):
    """The test on the default samplers and on those of sdim 2.0."""
    for name in ("EVENTS", "COMPOSITE", "FRAMES"):
        monkeypatch.setattr(_streams, name, request.param)


# --- a test that hangs ------------------------------------------------------------------------------

def _seconds(config) -> float:
    """After how many seconds a test ends the run, 0 for never. The longest test takes a few minutes."""
    if config.getoption("usepdb", False) or config.getoption("trace", False):
        return 0.0
    return float(os.environ.get("SDIM_TEST_SECONDS") or 2700)


def pytest_configure(config):
    """Keeps the real stderr, since pytest captures the one that a test sees."""
    global _stderr
    capture = config.pluginmanager.getplugin("capturemanager")
    with capture.global_and_fixture_disabled() if capture else contextlib.nullcontext():
        try:
            _stderr = os.dup(sys.stderr.fileno())
        except (AttributeError, OSError, ValueError):
            _stderr = os.dup(sys.__stderr__.fileno())


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item):
    """
    A test that hangs, its fixtures included, ends the run with the stacks of all threads. The timer is a thread in C, so it
    also ends a test that never gives the GIL back.
    """
    seconds = _seconds(item.config)
    if seconds > 0:
        faulthandler.dump_traceback_later(seconds, file=_stderr, exit=True)
    try:
        yield
    finally:
        if seconds > 0:
            faulthandler.cancel_dump_traceback_later()


def pytest_enter_pdb():
    """No limit from a breakpoint() on."""
    faulthandler.cancel_dump_traceback_later()
