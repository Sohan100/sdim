"""No call leaves a lock held, however it ends: by a signal handler that raises or by a failed allocation."""

import gc
import signal
import subprocess
import sys
import threading

import pytest

import sdim._gc
from sdim._gc import _gc_paused


class _LockWithoutMemory:
    """An RLock whose `with` statements have no memory for the arguments of `__exit__` and so leave it held."""

    def __init__(self):
        self.lock = threading.RLock()
        self.acquire, self.release, self._is_owned = self.lock.acquire, self.lock.release, self.lock._is_owned

    def __enter__(self):
        return self.lock.__enter__()

    def __exit__(self, *error):
        raise MemoryError


def test_the_pause_of_the_collector_uses_no_with_statement(monkeypatch):
    lock = _LockWithoutMemory()
    monkeypatch.setattr(sdim._gc, "_lock", lock)
    on = gc.isenabled()
    with _gc_paused():
        with _gc_paused():
            pass
    assert not lock._is_owned() and gc.isenabled() is on


# A signal handler that raises at a random time in pauses, one after the other.
_GC_STORM = """
import gc, random, signal, time
import sdim._gc
from sdim._gc import _gc_paused

class Hit(BaseException):
    pass

def handler(*_):
    raise Hit

signal.signal(signal.SIGALRM, handler)
hits, until = 0, time.monotonic() + 3
while time.monotonic() < until:
    try:
        signal.setitimer(signal.ITIMER_REAL, random.uniform(5e-6, 3e-5))
        while True:
            with _gc_paused():
                pass
    except Hit:
        hits += 1
    assert not sdim._gc._lock._is_owned(), f"held after {hits} interrupts"
    gc.enable()         # an interrupt between a pause and its block leaves the collector off
    sdim._gc._paused_by = None
assert hits > 100, hits
"""


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
def test_the_pause_of_the_collector_gives_its_lock_back_after_an_interrupt():
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", _GC_STORM], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]


# One allocation in the call fails, each of them in turn.
_GC_WITHOUT_MEMORY = """
import gc, _testcapi
import sdim._gc
from sdim._gc import _gc_paused

pause = _gc_paused()
for k in range(1, 80):
    failed = False
    spare = [(k, k, k) for _ in range(5000)]     # none left for the arguments of an `__exit__`
    _testcapi.set_nomemory(k, k + 1)
    try:
        with pause:
            pass
    except MemoryError:
        failed = True
    _testcapi.remove_mem_hooks()
    assert not sdim._gc._lock._is_owned(), f"held after allocation {k} failed"
    gc.enable()
"""


def test_the_pause_of_the_collector_gives_its_lock_back_without_memory():
    pytest.importorskip("_testcapi")
    done = subprocess.run([sys.executable, "-c", _GC_WITHOUT_MEMORY], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
