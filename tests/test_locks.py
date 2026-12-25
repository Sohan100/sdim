"""No call leaves a lock held, however it ends: by a signal handler that raises or by a failed allocation."""

import ast
import gc
import os
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import sdim._gc
import sdim.dem
from sdim._gc import _gc_paused
from sdim.circuit import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism
from sdim.wide import compile_sampler as compile_wide_sampler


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
    "fault_count": lambda sampler: sampler.sample_with_fault_count(100, 3),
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


# One allocation in the call fails, each of them in turn, in a child process of its own. Another thread looks at the
# locks, which works for a Lock and an RLock.
_DEM_WITHOUT_MEMORY = """
import os, sys, threading, _testcapi
sys.path.insert(0, sys.argv[1])
from test_locks import _DEM_CALLS, _held, _surface_like

model = _surface_like()
model.compile_sampler(seed=4).sample(5000)
call = _DEM_CALLS[sys.argv[2]]
for k in range(1, 300):
    if os.fork() == 0:
        quiet = os.dup(2)
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
        sampler = model.compile_sampler(seed=4)
        spare = [(i, i, i) for i in range(5000)]      # none left for the arguments of an `__exit__`
        _testcapi.set_nomemory(k, k + 1)
        try:
            call(sampler)
        except BaseException:
            pass
        _testcapi.remove_mem_hooks()
        os.dup2(quiet, 2)
        draws = sampler._fault_count_made
        locks = [sampler._lock, sampler._made_lock] + ([draws._lock, draws._scratch_lock] if draws else [])
        if any(map(_held, locks)):
            print("held after allocation", k, "failed", flush=True)
        os._exit(0)
    if os.wait()[1]:
        print("the child of allocation", k, "did not end well", flush=True)
"""


def _held(lock):
    """Whether a thread holds `lock`."""
    free = []
    other = threading.Thread(target=lambda: free.append(lock.acquire(False) and (lock.release() or True)))
    other.start()
    other.join()
    return free != [True]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("name", _DEM_CALLS)
def test_a_dem_sampler_gives_its_lock_back_without_memory(name):
    pytest.importorskip("_testcapi")
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", _DEM_WITHOUT_MEMORY, os.path.dirname(__file__), name],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and not done.stdout, done.stdout[-2000:] + done.stderr[-2000:]


# The files that may still take a lock with a `with` statement, and why.
_WITH_A_LOCK = {
    # Samplers and programs that don't use `under_lock` yet.
    "_circuit_core.py", "_dem_chain_sampler.py", "_dem_event_sampler.py", "_frame_forward.py",
    "_measurement_records.py", "_poisson_kernel.py", "_sparse_events.py", "circuit.py", "program.py",
    # The same locks of a Circuit, taken while it is read or lowered.
    "_folded_reference.py", "_loop_text.py", "_observable_sums.py", "_repeat.py", "circuit_io.py",
    # The locks around compiling a numba kernel, the first of them numba's own.
    "_jit.py", "_lazy_jit.py",
}


def test_no_other_call_takes_a_lock_with_a_with_statement():
    """Such a statement can leave its lock held, see `sdim._locks`."""
    root = pathlib.Path(__file__).parent.parent
    found = {}
    for path in [*(root / "sdim").rglob("*.py"), *(root / "shepherd" / "src").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if re.search(r"(?<!b)lock", ast.unparse(item.context_expr), re.IGNORECASE):
                        found.setdefault(path.name, []).append(node.lineno)
    assert set(found) == _WITH_A_LOCK, {name: found.get(name) for name in set(found) ^ _WITH_A_LOCK}


def _wide_sampler():
    circuit = Circuit(2, dimension=7)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    return compile_wide_sampler(circuit, dimension=7, seed=1)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
def test_a_wide_sampler_answers_another_thread_after_every_interrupt():
    sampler = _wide_sampler()

    def interrupt(*_):
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGALRM, interrupt)
    try:
        for k in range(1000):
            try:
                signal.setitimer(signal.ITIMER_REAL, 1e-6 + (k % 97) * 2e-6)
                for _ in range(200):
                    sampler.sample(5)
                    list(sampler.iter_sparse(2))
            except KeyboardInterrupt:
                pass
            signal.setitimer(signal.ITIMER_REAL, 0)
            other = threading.Thread(target=sampler.sample, args=(1,), daemon=True)
            other.start()
            other.join(30)
            assert not other.is_alive(), f"waits forever after interrupt {k}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def test_a_stopped_call_of_a_wide_sampler_loses_no_rows(monkeypatch):
    sampler, twin = _wide_sampler(), _wide_sampler()
    rows = sampler._rows

    def stopped(shots):
        for i, row in enumerate(rows(shots)):
            if i == 3:
                raise KeyboardInterrupt
            yield row

    with monkeypatch.context() as patch:
        patch.setattr(sampler, "_rows", stopped)
        with pytest.raises(KeyboardInterrupt):
            sampler.sample(10)
    for got, want in zip(sampler.sample(50), twin.sample(50)):
        np.testing.assert_array_equal(got, want)


def test_an_interrupt_while_a_few_rows_are_drawn_keeps_the_rest_of_their_block(monkeypatch):
    sampler, twin = _surface_like().compile_sampler(seed=5), _surface_like().compile_sampler(seed=5)

    def stop(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(sdim.dem, "_Undrawn", stop)
        with pytest.raises(KeyboardInterrupt):
            sampler.sample(1)
    for got, want in zip(sampler.sample(600), twin.sample(600)):
        np.testing.assert_array_equal(got, want)
