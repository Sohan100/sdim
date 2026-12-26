"""As in tests/conftest.py of sdim, which shepherd's tests run without."""

import contextlib
import faulthandler
import os
import sys

import pytest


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
