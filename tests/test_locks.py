"""No call leaves a lock held, however it ends: by a signal handler that raises or by a failed allocation."""

import ast
import contextlib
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

import sdim._dem_chain_sampler
import sdim._dem_event_sampler
import sdim._gc
import sdim._magic_decisions
import sdim._magic_engine
import sdim._magic_loop
import sdim._streams
import sdim.dem
from sdim._born_decisions import DrawnSampler
from sdim._frame_forward import ForwardShots
from sdim._gc import _gc_paused
from sdim._magic_decisions import compile_decision_sampler
from sdim._magic_loop import compile_loop
from sdim._measurement_records import RecordShots
from sdim._poisson_fired import FiredLists
from sdim._poisson_kernel import EventStream
from sdim._sparse_events import SparseEventStream
from sdim.circuit import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism
from sdim.magic import carried_model, compile_sampler as compile_magic_sampler
from sdim.magic import compile_sampler_from_carried_state, input_state_of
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
    "_measurement_records.py", "circuit.py", "program.py",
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


def _decisions(q):
    """A sampler of decisions: a coin tied to the axis of a T gate."""
    circuit = Circuit(3, q)
    for name, *qudits in [("H", 0), ("H", 1), ("CNOT", 0, 1), ("T", 0), ("H", 2), ("CZ", 2, 0), ("T_INV", 0),
                          ("M_X", 2), ("M_X", 1), ("CNOT", 0, 1), ("M", 1), ("M_X", 0)]:
        circuit.add_gate(name, *qudits)
    circuit.add_gate("N1", 0, prob=0.2)
    circuit.add_gate("M_X", 0)
    return compile_decision_sampler(circuit, [1, 2], seed=11)


def _t_gate_sampler():
    return compile_magic_sampler(_t_gate_circuit(), seed=1)


def _t_gate_circuit():
    circuit = Circuit(2, 3)
    for name, *qudits in [("H", 0), ("T", 0), ("T_INV", 0), ("M_X", 0)]:
        circuit.add_gate(name, *qudits)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    return circuit


def _noncommuting(q=3):
    """A circuit whose T gates do not commute, so the state engine draws its shots."""
    circuit = Circuit(2, q)
    for name, *qudits in [("H", 0), ("T", 0), ("H", 0), ("T", 0), ("CNOT", 0, 1), ("M", 0), ("M", 1)]:
        circuit.add_gate(name, *qudits)
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] - rec[-2]")
    return circuit


def _state_decisions(q=3):
    return compile_decision_sampler(_noncommuting(q), [0, 1], seed=4, _state=True)


_FRAMES = np.tile([[0, 0], [1, 0], [0, 1], [2, 1]], (10, 1))


def _ported(q=3, *, gates=("T_INV", "H", "T", "M"), noise=0.) -> tuple:
    """(consumer, state that the producer leaves on its qudit)"""
    producer, consumer = Circuit(1, q), Circuit(1, q)
    for name in ("H", "T"):
        producer.add_gate(name, 0)
    for name in gates:
        if name == "M" and noise:
            consumer.add_gate("N1", 0, prob=noise)
        consumer.add_gate(name, 0)
    consumer.add_gate("DETECTOR", expr="rec[-1] - rec[-1]")
    consumer.add_gate("DECISION", index=0, rec=-1)
    return consumer, input_state_of(producer, [0])


def _joined():
    """The sampler of a circuit that no model serves, joined at a port."""
    sampler = compile_sampler_from_carried_state(*_ported(gates=("H", "T", "M")), [0], seed=2)
    assert type(sampler) is DrawnSampler
    return sampler


def _framed_sampler(q=3):
    """A sampler with a model for a shot without a frame. No model serves the frames with an X at the port."""
    return carried_model(*_ported(q), [0]).compile_sampler(seed=6)


@contextlib.contextmanager
def _on(stream):
    """Error models give samplers on the walk of 2.0, on the noise events or on the chain walk."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sdim._streams, "EVENTS", stream == "events")
        patch.setattr(sdim.dem, "_CHAIN_STREAM", stream == "chain")
        yield


def _dem_sampler(stream, seed=3):
    with _on(stream):
        sampler = _surface_like().compile_sampler(seed=seed)
    kinds = {"walk": sdim.dem.CompiledDemSampler, "events": sdim._dem_event_sampler.EventDemSampler,
             "chain": sdim._dem_chain_sampler.ChainDemSampler}
    assert type(sampler) is kinds[stream]
    return sampler


def _sources():
    """What gives the calls their places in the stream, for the detectors and for the records of a circuit."""
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 1, prob=0.2)
    circuit.add_gate("M", 0)
    circuit.add_gate("M", 1)
    yield ForwardShots(sdim._frame_forward.plan_of([circuit], 2, 3, records=True), 3, 100)
    yield RecordShots(sdim._measurement_records.plan_of([circuit], 2, 3), (1, 3), 100)


_REFUSING = {
    **{f"{stream} {name}": (lambda stream=stream: _dem_sampler(stream), call)
       for stream in ("walk", "events", "chain") for name, call in _DEM_CALLS.items() if name != "fault_count"},
    "event stream": (lambda: EventStream(_surface_like(), 3), lambda s: s.sample(5)),
    "event stream rows": (lambda: EventStream(_surface_like(), 3), lambda s: s.packed(700)),
    "event stream fired": (lambda: EventStream(_surface_like(), 3),
                           lambda s: s.sample_fired(5, FiredLists(_surface_like(), s.plan))[:2]),
    "sparse event stream": (lambda: SparseEventStream(_surface_like(), 3), lambda s: s.sample_sparse(5)),
    "sparse event stream blocks": (lambda: SparseEventStream(_surface_like(), 3), lambda s: s.sample_sparse(700)),
    "dem few": (lambda: _surface_like().compile_sampler(seed=3), lambda s: s.sample(5)),
    "dem blocks": (lambda: _surface_like().compile_sampler(seed=3), lambda s: s.sample(700)),
    "dem fired": (lambda: _surface_like().compile_sampler(seed=3), lambda s: s.sample(5, return_fired=True)),
    "dem sparse": (lambda: _surface_like().compile_sampler(seed=3), lambda s: s.sample_sparse(5)),
    "fault count": (lambda: _surface_like().compile_sampler(seed=3), lambda s: s.sample_with_fault_count(5, 2)),
    "wide": (lambda: _wide_sampler(), lambda s: s.sample(5)),
    "wide rows": (lambda: _wide_sampler(), lambda s: list(s.iter_sparse(2))),
    "T gates": (lambda: _t_gate_sampler(), lambda s: s.sample(5)),
    "decisions": (lambda: _decisions(3), lambda s: s.sample(5)),
    "states": (lambda: compile_magic_sampler(_noncommuting(), seed=1, _state=True), lambda s: s.sample(5)),
    "state blocks": (lambda: compile_magic_sampler(_noncommuting(), seed=1, _state=True), lambda s: s.sample(512)),
    "state decisions": (lambda: _state_decisions(), lambda s: s.sample(256)),
    "joined states": (lambda: _joined(), lambda s: s.sample(256)),
    "joined states with frames": (lambda: _joined(), lambda s: s.sample(3, input_frame=_FRAMES[:3])),
    "frames without a model": (lambda: _framed_sampler(), lambda s: s.sample(40, input_frame=_FRAMES)),
}


def _lock_of(sampler, name):
    """The lock that the call `name` of `_REFUSING` holds while it draws."""
    if name == "fault count":
        return sampler._fault_count._lock
    if type(sampler) is SparseEventStream:
        return sampler.stream._lock
    return sampler._sampler._lock if type(sampler) is DrawnSampler else sampler._lock


@pytest.mark.parametrize("name", _REFUSING)
def test_a_call_from_inside_a_call_of_the_same_thread_is_refused(name):
    """A signal handler or a finalizer that drew from the sampler it interrupted would get rows twice or lose some."""
    make, call = _REFUSING[name]
    sampler, twin = make(), make()
    with _lock_of(sampler, name):       # as the outer call holds it
        with pytest.raises(RuntimeError, match="middle of another call"):
            call(sampler)
    assert repr(call(sampler)) == repr(call(twin))


def test_a_place_in_a_stream_of_a_circuit_is_given_once():
    """A handler between the read of the place and its step would get the shots of the call that it interrupted."""
    for source in _sources():
        assert source.next(5) == (0, 5)
        with source._lock:
            with pytest.raises(RuntimeError, match="middle of another call"):
                source.next(5)
        assert source.next(7) == (5, 7)


@pytest.mark.parametrize("q", [3, 5])
def test_a_stopped_call_of_a_decision_sampler_loses_no_rows(monkeypatch, q):
    sampler, twin = _decisions(q), _decisions(q)
    sampler.sample(100), twin.sample(100)

    def stop(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(sdim._magic_decisions, "_add_rotations", stop)      # after the faults are drawn
        with pytest.raises(KeyboardInterrupt):
            sampler.sample(300)
    for got, want in zip(sampler.sample(500), twin.sample(500)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("before", [0, 3, 300])
@pytest.mark.parametrize("stream", ["walk", "events", "chain"])
def test_a_stopped_call_loses_no_faults_of_a_carried_state(monkeypatch, stream, before):
    """The faults come from the sampler of an error model, which goes back as well."""
    with _on(stream):
        sampler, twin = (carried_model(*_ported(noise=0.3), [0]).compile_sampler(seed=6) for _ in range(2))
        assert type(sampler._walk) is type(_dem_sampler(stream))
        sampler.sample(before), twin.sample(before)

        def stop(*_):
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(sdim._magic_decisions, "_add_rotations", stop)      # after the faults are drawn
            with pytest.raises(KeyboardInterrupt):
                sampler.sample(300)
        for got, want in zip(sampler.sample(500), twin.sample(500)):
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("before", [0, 1])
def test_a_stopped_call_loses_no_rows_of_the_frames_without_a_model(monkeypatch, before):
    """The state vector that draws these frames has a stream of its own, which goes back too."""
    sampler, twin = _framed_sampler(), _framed_sampler()
    for _ in range(before):
        sampler.sample(40, _FRAMES), twin.sample(40, _FRAMES)
    draw = DrawnSampler.sample

    def stop(*args, **options):
        draw(*args, **options)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(DrawnSampler, "sample", stop)
        with pytest.raises(KeyboardInterrupt):
            sampler.sample(40, _FRAMES)
    for _ in range(10):
        for got, want in zip(sampler.sample(40, _FRAMES), twin.sample(40, _FRAMES)):
            np.testing.assert_array_equal(got, want)


def test_threads_that_share_a_decision_sampler_get_each_row_once():
    sampler, twin = _decisions(3), _decisions(3)
    drawn = []
    threads = [threading.Thread(target=lambda: drawn.extend(sampler.sample(200) for _ in range(20))) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    expected = [twin.sample(200) for _ in range(80)]
    assert sorted(b"".join(a.tobytes() for a in part) for part in drawn) == \
        sorted(b"".join(a.tobytes() for a in part) for part in expected)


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
    sampler, twin = _dem_sampler("walk", 5), _dem_sampler("walk", 5)

    def stop(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(sdim.dem, "_Undrawn", stop)
        with pytest.raises(KeyboardInterrupt):
            sampler.sample(1)
    for got, want in zip(sampler.sample(600), twin.sample(600)):
        np.testing.assert_array_equal(got, want)


def _from_inside(monkeypatch, owner, name, sampler, call):
    """Makes `owner.name` call `call(sampler)` first, as a signal handler or finalizer there would, and notes the error."""
    original, refused = getattr(owner, name), []

    def inside(*args):
        monkeypatch.setattr(owner, name, original)
        with pytest.raises(RuntimeError, match="middle of another call") as caught:
            call(sampler)
        refused.append(caught.value)
        return original(*args)

    monkeypatch.setattr(owner, name, inside)
    return refused


@pytest.mark.parametrize("make, owner, name", [
    (lambda: _dem_sampler("walk"), sdim.dem.CompiledDemSampler, "_fill_rows"),
    (lambda: _dem_sampler("walk"), sdim.dem.CompiledDemSampler, "_first_rows_of_core"),
    (lambda: _dem_sampler("events"), EventStream, "_check"),
    (lambda: _dem_sampler("chain"), sdim._dem_chain_sampler.ChainDemSampler, "_kept"),
    (lambda: _decisions(3), sdim._magic_decisions, "_add_rotations"),
    (lambda: _decisions(5), sdim._magic_decisions, "_add_rotations"),
    (lambda: compile_loop(_t_gate_circuit(), seed=1), sdim._magic_loop.MagicLoop, "_status"),
    (lambda: _state_decisions(), sdim._magic_engine.StateSampler, "_fill"),
    (lambda: _state_decisions(), sdim._magic_engine.StateSampler, "_draw_short")],
    ids=["dem", "dem few", "dem events", "dem chain", "decisions", "split decisions", "loop", "states", "state blocks"])
def test_the_outer_call_goes_on_with_its_own_rows(monkeypatch, make, owner, name):
    sampler, twin = make(), make()
    shots = {"_first_rows_of_core": 5, "_draw_short": 256}.get(name, 700)
    refused = _from_inside(monkeypatch, owner, name, sampler, lambda s: s.sample(shots))
    for _ in range(2):
        got, want = sampler.sample(shots), twin.sample(shots)
        for a, b in zip(got[:2], want[:2]):
            np.testing.assert_array_equal(a, b)
    if name in ("_first_rows_of_core", "_draw_short") and not refused:
        pytest.skip("rows are drawn so only with the extension")
    assert len(refused) == 1


_FORK_IN_LOOP = r"""
import os, sys, threading, warnings
sys.path.insert(0, sys.argv[1])
from sdim._magic_loop import MagicLoop, compile_loop
from test_locks import _t_gate_circuit

warnings.simplefilter("ignore", DeprecationWarning)     # a fork with threads, which is the point here
loop = compile_loop(_t_gate_circuit(), seed=1)
loop.sample(10)
inside, done, status = threading.Event(), threading.Event(), MagicLoop._status

def held(*args):
    MagicLoop._status = status
    inside.set()
    done.wait()
    return status(*args)

MagicLoop._status = held
other = threading.Thread(target=loop.sample, args=(10,))
other.start()
inside.wait()
if os.fork() == 0:
    errors = []
    def draw():
        try:
            loop.sample(10)
        except RuntimeError as error:
            errors.append(error)
    for _ in range(4):          # new threads of the child, which may get the identity of the lost one
        thread = threading.Thread(target=draw)
        thread.start()
        thread.join()
    os._exit(1 if errors else 0)
code = os.waitstatus_to_exitcode(os.wait()[1])
done.set()
other.join()
sys.exit(code)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_can_draw_from_a_loop_that_another_thread_was_in():
    here = str(pathlib.Path(__file__).parent)
    subprocess.run([sys.executable, "-c", _FORK_IN_LOOP, here], check=True, timeout=600)
