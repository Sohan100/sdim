"""No call leaves a lock held, however it ends: by a signal handler that raises or by a failed allocation."""

import gc
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

import sdim._gc
from sdim._gc import _gc_paused
from sdim.dem import DetectorErrorModel, ErrorMechanism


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
        for _ in range(1000):       # not for ever: Python drops what a handler raises inside some callbacks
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


def _surface_like(rounds=20):
    """A model of a repetition ring, small enough to draw in microseconds."""
    lines = []
    for t in range(rounds):
        for x in range(6):
            a, b = t * 6 + x, t * 6 + (x + 1) % 6
            lines.append((0.02, {a: 1, b: 2, **({} if x else {rounds * 6: 1})}))
            if t + 1 < rounds:
                lines.append((0.014, {a: 1, a + 6: 2}))
    return DetectorErrorModel(3, rounds * 6, 1, [ErrorMechanism(p, [targets]) for p, targets in lines])


_DEM_CALLS = {
    "one": lambda sampler: sampler.sample(1),
    "few": lambda sampler: sampler.sample(100),
    "blocks": lambda sampler: sampler.sample(700),
    "fired": lambda sampler: sampler.sample(100, return_fired=True),
    "sparse": lambda sampler: sampler.sample_sparse(100),
}


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
@pytest.mark.parametrize("name", _DEM_CALLS)
def test_a_dem_sampler_answers_another_thread_after_every_interrupt(name):
    """2,000 calls, each stopped by a signal handler that raises wherever the call is by then."""
    sampler = _surface_like().compile_sampler(seed=3)
    call = _DEM_CALLS[name]
    call(sampler)
    start = time.perf_counter()
    for _ in range(20):
        call(sampler)
    span = (time.perf_counter() - start) / 20

    def interrupt(*_):
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGALRM, interrupt)
    try:
        for k in range(2000):
            try:
                signal.setitimer(signal.ITIMER_REAL, 1e-6 + span * (k % 97) / 97)
                for _ in range(200):        # not for ever: Python drops what a handler raises inside some callbacks
                    call(sampler)
            except KeyboardInterrupt:
                pass
            other = threading.Thread(target=call, args=(sampler,), daemon=True)
            other.start()
            other.join(30)
            assert not other.is_alive(), f"waits forever after interrupt {k}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# One allocation in the call fails, each of them in turn, in a child process of its own.
_DEM_WITHOUT_MEMORY = """
import os, sys, _testcapi
sys.path.insert(0, sys.argv[1])
from test_locks import _DEM_CALLS, _surface_like

model = _surface_like()
model.compile_sampler(seed=4).sample(5000)
call = _DEM_CALLS[sys.argv[2]]
for k in range(1, 300):
    if os.fork() == 0:
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
        sampler = model.compile_sampler(seed=4)
        spare = [(i, i, i) for i in range(5000)]      # none left for the arguments of an `__exit__`
        _testcapi.set_nomemory(k, k + 1)
        try:
            call(sampler)
        except BaseException:
            pass
        _testcapi.remove_mem_hooks()
        if sampler._lock._is_owned() or sampler._made_lock._is_owned():
            print("held after allocation", k, "failed", flush=True)
        os._exit(0)
    os.wait()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("name", _DEM_CALLS)
def test_a_dem_sampler_gives_its_lock_back_without_memory(name):
    pytest.importorskip("_testcapi")
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", _DEM_WITHOUT_MEMORY, os.path.dirname(__file__), name],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and not done.stdout, done.stdout[-2000:] + done.stderr[-2000:]
