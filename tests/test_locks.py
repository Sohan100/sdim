"""No call leaves a lock held, however it ends: by a signal handler that raises or by a failed allocation."""

import ast
import contextlib
import copy
import faulthandler
import functools
import linecache
import os
import pathlib
import pickle
import re
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import sdim._backend
import sdim._dem_chain_sampler
import sdim._dem_event_sampler
import sdim._gc
import sdim._locks
import sdim._magic_decisions
import sdim._magic_engine
import sdim._magic_loop
import sdim._streams
import sdim.dem
from sdim._born_decisions import DrawnSampler
from sdim._frame_forward import ForwardShots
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


def test_circuit_parts_have_no_exit_that_can_fail(monkeypatch):
    from sdim._circuit_core import _Part, HeldCircuit

    class Core:
        dimension = 3

        def rows(self):
            return 0

        def copy(self):
            return self

        def append_row(self, *args):
            assert held.lock._is_owned()

        def join_rows(self, *args):
            assert held.lock._is_owned()

    held = HeldCircuit(Core())
    held.lock = _LockWithoutMemory()
    part = _Part()
    monkeypatch.setattr(_Part, "_lock", _LockWithoutMemory())
    name = held.gate_data.get_gate_name(5)
    assert held.append(([0], None, 5, 1, {}, held.gate_data, name, name))
    held.nodes.append(part)
    assert held.share() == (part,)
    assert held.copy().nodes == [part]
    held.join(held)
    part.made = []
    assert held.instructions() == []
    assert not held.lock._is_owned() and not part._lock._is_owned()


@pytest.mark.parametrize("method", ["change", "read", "append", "shared", "list", "open"])
def test_circuit_updates_need_no_exit_allocation(method, monkeypatch):
    import sdim.circuit as module

    circuit = Circuit(2, 3)
    store = circuit.__dict__["operations"]
    lock = _LockWithoutMemory()
    store.lock = lock

    def read():
        assert store.readers == 1 and lock._is_owned()
        return store.held(lambda: store.readers)

    if method == "change":
        assert store._change(lambda seen: read()) == 2
    elif method == "read":
        assert store.held(read) == 2
    elif method == "append":
        store.append(([0], None, 5, 1, {}, circuit.gate_data, "H", "H"))
        assert store.count() == 1
    elif method == "shared":
        monkeypatch.setattr(module, "_SHARED_LOCK", lock)
        assert module._Shared(store).instructions() == []
    elif method == "list":
        circuit.operations = []
        circuit._run_lock = lock
        circuit.add_gate("H", 0)
        circuit.add_gate("M", [0, 1])
        assert len(circuit.operations) == 3
    elif method == "open":
        store._read_in()
    assert not lock._is_owned() and not store.readers


def test_reading_a_snapshot_needs_no_exit_allocation():
    from sdim.circuit_io import Snapshot

    source = Circuit(1, 3)
    source.add_gate("H", 0)
    snapshot = Snapshot(source)
    parts = snapshot._parts
    lock = parts.lock = _LockWithoutMemory()
    made = snapshot.circuit()
    assert made.__dict__["operations"] is parts
    assert snapshot.circuit() is made and not lock._is_owned()


def test_combining_observables_needs_no_exit_allocation():
    from sdim._observable_sums import added_up
    from sdim.stim_io import from_stim

    circuit = from_stim("M 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    store = circuit.__dict__["operations"]
    lock = store.lock = _LockWithoutMemory()
    first, last = added_up([circuit, circuit])
    assert first is not circuit and last is not circuit
    assert not lock._is_owned()


@pytest.mark.parametrize("where", ["observables", "forms", "feedback", "copy", "noise", "no MUL", "records"])
def test_reading_stored_rows_needs_no_exit_allocation(where, monkeypatch):
    from sdim import _feedback_rewrite, _form_shots, _measurement_records, _observables, circuit

    source = Circuit(1, 3)
    source.add_gate("H", 0)
    store = source.__dict__["operations"]
    lock = store.lock = _LockWithoutMemory()
    monkeypatch.setattr(circuit, "_load_store", lambda: False)
    if where == "observables":
        assert not _observables.has_parts(source)
    elif where == "forms":
        marker = object()
        monkeypatch.setattr(_form_shots.records, "is_tangled", lambda *args: False)
        monkeypatch.setattr(_form_shots.records, "plan_of", lambda *args, **kwargs: marker)
        assert _form_shots.first_plan([source], 1, 3) is marker
    elif where == "feedback":
        class Native:
            def feedback_rewrite(self, *args):
                assert lock._is_owned()
                return None
        monkeypatch.setattr(_feedback_rewrite._backend, "_native", Native)
        monkeypatch.setattr(circuit._OperationStore, "block_arrays",
                            lambda self: (None, np.array([5]), None, None, 1, [0], [0], None))
        assert _feedback_rewrite._rewrite_store(source, store) is None
    elif where == "noise":
        assert not _measurement_records.has_noise(source)
    elif where == "no MUL":
        assert _measurement_records._has_no_mul(store)
    elif where == "records":
        class Reader:
            def __init__(self, *_):
                assert lock._is_owned() and store.readers == 1

            def read_plain(self, *_):
                return 1
        native = SimpleNamespace(FrameForward=Reader)
        assert type(_measurement_records._read_store(native, source, 1, 3)[0]) is Reader
    else:
        store._pack()
        assert _feedback_rewrite._copy_store(store).rows == store.rows
    assert not lock._is_owned() and store.readers == 0


@pytest.mark.parametrize("where", ["copy", "walk", "block", "instruction", "text", "reference"])
def test_reading_a_loop_needs_no_exit_allocation(where, monkeypatch):
    from sdim import _folded_reference, _loop_text, _repeat, circuit, stim_io

    source = Circuit(1, 2)
    source.add_gate("H", 0)
    store = source.__dict__["operations"]
    lock = store.lock = _LockWithoutMemory()
    monkeypatch.setattr(circuit, "_load_store", lambda: False)
    if where == "copy":
        assert _repeat._copy_circuit(source).num_qudits == 1
    elif where == "walk":
        assert len(list(_repeat.walk(source))) == 1
    elif where == "block":
        _repeat.append(source, _repeat.CircuitRepeatBlock(2, Circuit(1, 2)))
    elif where == "instruction":
        _repeat.append(source, circuit.CircuitInstruction(source.gate_data, "H", 0))
        assert store.count() == 2
    elif where == "text":
        monkeypatch.setattr(stim_io, "_to_stim_native", lambda *args, **kwargs: None)
        assert _loop_text.to_stim_loops(source).strip() == "H 0"
    else:
        monkeypatch.setattr(_folded_reference, "_parts", lambda *args: None)
        assert _folded_reference.folded_reference(source) is None
    assert not lock._is_owned() and store.readers == 0


@pytest.mark.parametrize("where", ["tableau", "results", "initial", "append", "simulate", "detectors", "records",
                                   "iterate detectors", "iterate records"])
def test_program_calls_need_no_exit_allocation(where):
    from sdim import Program

    source = Circuit(1, 3)
    source.add_gate("M", 0)
    source.add_gate("DETECTOR", expr="rec[-1]")
    program = Program(source)
    lock = program._lock = _LockWithoutMemory()
    if where == "tableau":
        program.stabilizer_tableau = program.stabilizer_tableau
    elif where == "results":
        program.measurement_results = program.measurement_results
    elif where == "initial":
        program.initial_tableau = program.initial_tableau
    elif where == "append":
        program.append_circuit(circuit=Circuit(1, 3))
        assert len(program.circuits) == 2
    elif where == "simulate":
        assert program.simulate()[0].measurement_value == 0
    elif where == "detectors":
        assert program.sample_detectors(1)[0].tolist() == [[0]]
    elif where == "records":
        assert program.sample_measurements(1, method="tableau").tolist() == [[0]]
    elif where == "iterate detectors":
        assert next(program.iter_detectors(1, chunk_size=1))[0].tolist() == [[0]]
    elif where == "iterate records":
        assert next(program.iter_measurements(1, chunk_size=1)).tolist() == [[0]]
    assert not lock._is_owned()


def test_building_a_forward_table_needs_no_exit_allocation():
    from sdim._frame_forward import ForwardPlan

    class Native:
        def gate_count(self):
            return 1

        def make_table(self, *limits):
            assert lock._is_owned()
            return True

    plan = ForwardPlan.of_prepared(1, 3, Native(), 0.0)
    lock = plan._lock = _LockWithoutMemory()
    assert plan.make_table()
    assert plan.make_table() and not lock._is_owned()


def test_drawing_a_seed_needs_no_python_exit(monkeypatch):
    from sdim import _frame_forward

    class Generator:
        lock = _LockWithoutMemory()
        capsule = object()

    class Native:
        def next_uint64(self, capsule):
            return 77

    monkeypatch.setattr(_frame_forward._backend, "_native", Native)
    monkeypatch.setattr(np.random, "get_bit_generator", Generator, raising=False)
    monkeypatch.setattr(_frame_forward, "_next_seed", None)
    monkeypatch.setattr(_frame_forward, "draw_seed", lambda: 77)
    assert _frame_forward._draw_seed() == 77
    assert not Generator.lock._is_owned()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
def test_resolving_a_kernel_needs_no_exit_allocation(enabled, interrupted, monkeypatch):
    from sdim import _jit, _lazy_jit

    class Compiler:
        _lock = threading.RLock()

        def __enter__(self):
            self._lock.acquire()

        def __exit__(self, *error):
            raise MemoryError

    compiler, events = Compiler(), []
    if enabled:
        from numba.core import event
        lock = compiler._lock
        monkeypatch.setattr(event, "start_event", lambda name: events.append((name, "start", lock._is_owned())))
        monkeypatch.setattr(event, "end_event", lambda name: events.append((name, "end", lock._is_owned())))
        monkeypatch.setattr(_jit, "global_compiler_lock", compiler)
        monkeypatch.setattr(_jit, "_TESTED", True)
        monkeypatch.setattr(_lazy_jit, "_resolution_lock", lambda jit: compiler)
    else:
        lock = _LockWithoutMemory()
        monkeypatch.setattr(_jit.numba.config, "DISABLE_JIT", 1)
        monkeypatch.setattr(_lazy_jit, "_no_jit_lock", lock)

    def build(func):
        assert lock._is_owned()
        if interrupted:
            raise KeyboardInterrupt
        return func

    monkeypatch.setattr(_jit, "_kernel", build)
    kernel = _lazy_jit._Kernel(lambda: 7, {}, True)
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            kernel.resolve()
        assert kernel._dispatcher is None
    else:
        assert kernel() == 7 and kernel() == 7
    assert not lock._is_owned()
    if enabled:
        assert events == [("numba:compiler_lock", action, False) for action in ("start", "end")]


@pytest.mark.parametrize("append", [False, True])
@pytest.mark.parametrize("error", [KeyboardInterrupt, MemoryError])
def test_a_stopped_loop_keeps_its_rows_and_counts(monkeypatch, append, error):
    circuit = Circuit(1, 3)
    for gate in ("H", "T", "T_INV"):
        circuit.add_gate(gate, 0)
    circuit.add_gate("N1", 0, prob=0.4)
    circuit.add_gate("M_X", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    loop, twin = [compile_loop(circuit, seed=19) for _ in range(2)]
    for one in (loop, twin):
        one.sample(7)
    before = loop.counters()

    def stop(*args, **kwargs):
        raise error

    with monkeypatch.context() as patch:
        status = loop._status

        def stopped(*args):
            made = status(*args)
            if not append:
                raise error
            patch.setattr(np, "concatenate", stop)
            return made

        patch.setattr(loop, "_status", stopped)
        with pytest.raises(error):
            loop.sample(41, postselect=[0], counts=True, append_observables=append)
    after = loop.counters()
    got, want = loop.sample(60), twin.sample(60)
    for a, b in zip(got[:2], want[:2]):
        np.testing.assert_array_equal(a, b)
    assert before == after and loop.counters() == twin.counters()


def _partition(state):
    from sdim.magic import BranchedCircuit, compile_partitioned_sampler

    base, extra = Circuit(1, 3), Circuit(1, 3)
    base.add_gate("H", 0)
    if state:
        base.add_gate("T", 0)
    base.add_gate("M_X" if state else "M", 0)
    base.add_gate("DECISION", index=0, rec=-1)
    extra.add_gate("X", 0)
    circuit = BranchedCircuit(1, 3, num_inputs=1)
    circuit.add(base)
    circuit.add_if(0, extra)
    return compile_partitioned_sampler(circuit, seed=47)


@pytest.mark.parametrize("state", [False, True])
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("after", [False, True])
def test_a_stopped_partition_keeps_every_pattern(monkeypatch, state, started, after):
    sampler, twin = _partition(state), _partition(state)
    inputs = np.array([[0], [1], [0]] * 19)
    if started:
        sampler.sample(inputs)
        twin.sample(inputs)
    first = sampler.sampler_for_pattern([0])
    assert isinstance(first, DrawnSampler) == state
    before = sampler._shots.copy()
    original = sampler.sampler_for_pattern

    def no_space(*args):
        raise MemoryError

    def stop(pattern):
        if pattern[0] == 1:
            if not after:
                raise KeyboardInterrupt
            # The second group has drawn too by the time its rows are put in place.
            patch.setattr(np, "ix_", no_space)
        return original(pattern)

    with monkeypatch.context() as patch:
        patch.setattr(sampler, "sampler_for_pattern", stop)
        with pytest.raises(MemoryError if after else KeyboardInterrupt):
            sampler.sample(inputs)
    after = sampler._shots.copy()
    assert sampler.sampler_for_pattern([0]) is first
    for got, want in zip(sampler.sample(inputs), twin.sample(inputs)):
        np.testing.assert_array_equal(got, want)
    assert before == after and sampler._shots == twin._shots
    for got, want in zip(first.sample(5), twin.sampler_for_pattern([0]).sample(5)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("state", [False, True])
def test_a_pattern_cannot_draw_inside_its_group(monkeypatch, state):
    sampler = _partition(state)
    first = sampler.sampler_for_pattern([0])
    original = sampler.sampler_for_pattern

    def check(pattern):
        with pytest.raises(RuntimeError, match="middle of another call"):
            first.sample(1)
        return original(pattern)

    monkeypatch.setattr(sampler, "sampler_for_pattern", check)
    sampler.sample(np.array([[0], [1], [0]]))


def test_pending_detector_entries_need_no_exit_allocation(monkeypatch):
    from sdim import program

    lock = _LockWithoutMemory()
    monkeypatch.setattr(program, "_PENDING_ENTRIES_LOCK", lock)

    def make():
        assert lock._is_owned()
        return [(0, "label", [1], False)]

    data = program.DetectorData(program._PendingEntries((make,)))
    entries = data.detector_data
    assert data.detector_data is entries and entries == [(0, "label", [1], False)]
    assert not lock._is_owned()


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


def _raises_once(armed):
    """
    A signal handler that raises where `armed` holds True, and then sets it to False. A signal can come late, after the
    calls or with the next one, and what it raises outside of the `try` would end the whole run of the tests.
    """
    def interrupt(*_):
        if armed[0]:
            armed[0] = False
            raise KeyboardInterrupt
    return interrupt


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

    armed, stopped = [False], 0
    old = signal.signal(signal.SIGALRM, _raises_once(armed))
    try:
        for k in range(2000):
            try:
                armed[0] = True
                signal.setitimer(signal.ITIMER_REAL, 1e-6 + span * (k % 97) / 97)
                for _ in range(200):        # not for ever: Python drops what a handler raises inside some callbacks
                    call(sampler)
                armed[0] = False
            except KeyboardInterrupt:
                stopped += 1
            other = threading.Thread(target=call, args=(sampler,), daemon=True)
            other.start()
            other.join(30)
            assert not other.is_alive(), f"waits forever after interrupt {k}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert stopped


def test_the_thread_count_takes_no_lock_of_numba():
    """
    numba.get_num_threads() takes a lock of the process, which a stopped call can leave held.

    Another thread that asks for the thread count must get it while the lock is held.
    """
    numba = pytest.importorskip("numba")
    from numba.np.ufunc import parallel
    from sdim._lazy_jit import thread_count

    numba.get_num_threads()     # starts the pool
    got = []
    with parallel._backend_init_process_lock, parallel._backend_init_thread_lock:
        other = threading.Thread(target=lambda: got.append(thread_count()), daemon=True)
        other.start()
        other.join(30)
        assert len(got) == 1, "waits for the lock"


def test_the_thread_count_of_a_numba_without_the_private_name(monkeypatch):
    numba = pytest.importorskip("numba")
    from numba.np.ufunc import parallel
    from sdim._lazy_jit import thread_count

    count = numba.get_num_threads()         # starts the pool
    monkeypatch.delattr(parallel, "_get_num_threads")
    monkeypatch.setattr(numba, "get_num_threads", lambda: count + 1)
    assert thread_count() == count + 1


# Allocations in the call fail, from each of them on in turn, in a child process of its own. Another thread looks at the
# locks, which works for a Lock and an RLock.
_DEM_WITHOUT_MEMORY = """
import faulthandler, os, sys, tempfile, _testcapi
sys.path.insert(0, sys.argv[1])
from test_locks import _DEM_CALLS, _dem_locks, _dem_sampler, _died_outside_of_sdim, _held

call, stream, fails = _DEM_CALLS[sys.argv[2]], sys.argv[3], int(sys.argv[4])
_dem_sampler(stream).sample(5000)
outside = whole = 0
for k in range(1, 300):
    with tempfile.TemporaryFile("w+") as said:
        if os.fork() == 0:
            quiet = os.dup(2)
            os.dup2(said.fileno(), 2)
            faulthandler.enable()
            sampler = _dem_sampler(stream)
            spare = [(i, i, i) for i in range(5000)]      # none left for the arguments of an `__exit__`
            failed = False
            _testcapi.set_nomemory(k, k + fails)
            try:
                call(sampler)
            except BaseException:
                failed = True
            _testcapi.remove_mem_hooks()
            os.dup2(quiet, 2)
            held = [name for name, lock in _dem_locks(sampler).items() if _held(lock)]
            if held:
                print("held after allocation", k, "failed:", *held, flush=True)
            os._exit(3 if failed else 0)
        ended = os.waitstatus_to_exitcode(os.wait()[1])
        said.seek(0)
        words = said.read()
    if ended not in (0, 3):
        if _died_outside_of_sdim(ended, words):
            outside += 1
        else:
            print("the child of allocation", k, "ended with", ended, words[:1500], flush=True)
    whole = whole + 1 if ended == 0 else 0
    if whole == 40:             # the call has no more allocations
        break
print("children that died in nanobind or NumPy 1:", outside, file=sys.stderr)
"""


def _dem_locks(sampler) -> dict:
    """Every lock that a call of the sampler takes, by name. An attribute that is not there is an error of this test."""
    kind = type(sampler).__name__
    locks = {f"{kind}._lock": sampler._lock, f"{kind}._made_lock": sampler._made_lock}
    if isinstance(sampler, sdim._dem_event_sampler.EventDemSampler):
        locks["events._lock"] = sampler._events._lock
        if sampler._lists_made is not None:
            locks["lists._lock"] = sampler._lists_made[1]._lock
        if sampler._default_made is not None:
            locks.update(_dem_locks(sampler._default_made))
    elif sampler._fault_count_made is not None:
        locks["fault_count._lock"] = sampler._fault_count_made._lock
        locks["fault_count._scratch_lock"] = sampler._fault_count_made._scratch_lock
    return locks


# nanobind 3.1 ends the process at two places when there is no memory, and sdim can't catch that:
#   - a call of a C++ function aborts, with a message of its own,
#   - the lookup of a method of a C++ object reads the null pointer of the bound method that it could not allocate.
# NumPy 1 has such places too: np.sum and np.cumsum of 1.23 read a null pointer without memory. The innermost Python frame
# is then in numpy/core/, where only NumPy 1 has its code. An index with two arrays, as in `_sparsify`, dies in the same
# function of NumPy but has no frame of its own. `a[rows, cols]` without memory dies there without sdim too.
# Such a child says nothing about the locks, so it is counted apart. Every other death is a failure.
def _died_outside_of_sdim(ended: int, words: str) -> bool:
    """Whether a child that ended with `ended` and wrote `words` died at one of these places."""
    if ended == -signal.SIGABRT:
        return re.match(r"\s*Critical nanobind error: (scoped_pymalloc|PyMem_Malloc)\(\): (could not allocate|out of memory)",
                        words) is not None
    where = re.search(r'File "(.+)", line (\d+) in (.+)', words)       # the first frame is the one that died
    if ended != -signal.SIGSEGV or where is None:
        return False
    if where[1].startswith(os.path.join(os.path.dirname(np.__file__), "core", "")):
        return True
    if np.__version__.startswith("1.") and where[1] == sdim.dem.__file__ and where[3] == "_sparsify":
        return True
    if not _lookup_without_memory_dies():
        return False
    line = linecache.getline(where[1], int(where[2]))
    return any(name in _native_methods() for name in re.findall(r"\.(\w+)\(", line))


@functools.lru_cache(None)
def _native_methods() -> frozenset:
    """The names of the methods of the C++ classes of sdim."""
    native = sdim._backend._native() if sdim._backend.native_available() else None
    classes = [value for value in vars(native).values() if isinstance(value, type)] if native else []
    return frozenset(name for cls in classes for name, value in vars(cls).items() if type(value).__name__ == "nb_method")


@functools.lru_cache(None)
def _lookup_without_memory_dies() -> bool:
    """Whether this nanobind still ends the process when it can't allocate a bound method."""
    import _testcapi

    rows = _dem_sampler("events")._events._rows
    if type(rows).__module__ != "sdim._native":
        return False
    child = os.fork()
    if child == 0:
        faulthandler.disable()
        _testcapi.set_nomemory(0, 0)
        try:
            rows.sample
        except MemoryError:
            pass
        os._exit(0)
    return os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == -signal.SIGSEGV


def _held(lock):
    """Whether a thread holds `lock`."""
    free = []
    other = threading.Thread(target=lambda: free.append(lock.acquire(False) and (lock.release() or True)))
    other.start()
    other.join()
    return free != [True]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("fails", [1, 12])
@pytest.mark.parametrize("stream", ["events", "walk"])
@pytest.mark.parametrize("name", _DEM_CALLS)
def test_a_dem_sampler_gives_its_lock_back_without_memory(name, stream, fails):
    pytest.importorskip("_testcapi")
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", _DEM_WITHOUT_MEMORY, os.path.dirname(__file__), name, stream,
                           str(fails)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and not done.stdout, done.stdout[-3000:] + done.stderr[-2000:]


# The files that may still take a lock with a `with` statement, and why.
_WITH_A_LOCK = {
    # Only compatibility paths: an unknown numba compiler lock, or shepherd with an older sdim.
    "_jit.py",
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
    armed, stopped = [False], 0
    old = signal.signal(signal.SIGALRM, _raises_once(armed))
    try:
        for k in range(1000):
            try:
                armed[0] = True
                signal.setitimer(signal.ITIMER_REAL, 1e-6 + (k % 97) * 2e-6)
                for _ in range(200):
                    sampler.sample(5)
                    list(sampler.iter_sparse(2))
                armed[0] = False
            except KeyboardInterrupt:
                stopped += 1
            signal.setitimer(signal.ITIMER_REAL, 0)
            other = threading.Thread(target=sampler.sample, args=(1,), daemon=True)
            other.start()
            other.join(30)
            assert not other.is_alive(), f"waits forever after interrupt {k}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert stopped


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


def _whole_stream():
    """A sampler whose stream has all its methods, as after a large call."""
    sampler = _dem_sampler("events")
    assert sampler._events.plan is not None
    return sampler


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
    (lambda: _whole_stream(), EventStream, "_check"),
    (lambda: _dem_sampler("events"), sdim._poisson_plan, "tile_ns"),
    (lambda: _dem_sampler("chain"), sdim._dem_chain_sampler.ChainDemSampler, "_kept"),
    (lambda: _decisions(3), sdim._magic_decisions, "_add_rotations"),
    (lambda: _decisions(5), sdim._magic_decisions, "_add_rotations"),
    (lambda: compile_loop(_t_gate_circuit(), seed=1), sdim._magic_loop.MagicLoop, "_status"),
    (lambda: _state_decisions(), sdim._magic_engine.StateSampler, "_fill"),
    (lambda: _state_decisions(), sdim._magic_engine.StateSampler, "_draw_short")],
    ids=["dem", "dem few", "dem events", "dem first events", "dem chain", "decisions", "split decisions", "loop", "states", "state blocks"])
def test_the_outer_call_goes_on_with_its_own_rows(monkeypatch, make, owner, name):
    sampler, twin = make(), make()
    shots = {"_first_rows_of_core": 5, "_draw_short": 256, "_fill": 64 * 256 + 1}.get(name, 700)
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


_FORK_IN_SAMPLER = r"""
import os, sys, threading, warnings
from sdim import _backend
from sdim._locks import alone_under_lock, under_lock
from sdim.dem import CompiledDemSampler
from sdim.magic import MagicSampler

warnings.simplefilter("ignore", DeprecationWarning)
inside, done = threading.Event(), threading.Event()
other, mine, made, draw = [threading.RLock() for _ in range(4)]

class Paused(CompiledDemSampler):
    def _block_rows(self, *args):
        inside.set()
        done.wait()
        raise StopIteration

# Reach each of the four ways a sampler takes its lock, without a compile in either process.
_backend._native = object
dem = object.__new__(Paused)
dem._lock, dem._rest, dem._next_block, dem._spare = threading.RLock(), None, 0, []
magic = object.__new__(MagicSampler)
magic._lock, magic._next_block, magic._rest, magic._rest_fired = threading.RLock(), 0, None, None

def hold():
    with other:
        try:
            under_lock(made, alone_under_lock, draw, magic._or_go_back, dem._next_rows, 255, None)
        except StopIteration:
            pass

worker = threading.Thread(target=hold)
worker.start()
try:
    assert inside.wait(10)
    with mine:
        child = os.fork()
        if not child:
            for i, lock in enumerate((made, draw, dem._lock, magic._lock)):
                if not lock.acquire(False):
                    os._exit(1 + i)
                lock.release()
            os._exit(5 if other.acquire(False) or not mine._is_owned() else 0)
        code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
finally:
    done.set()
    worker.join()
sys.exit(code)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_fork_resets_only_the_sampler_locks_of_other_threads():
    subprocess.run([sys.executable, "-c", _FORK_IN_SAMPLER], check=True, timeout=60)


# A thread in a call on a store also counts itself in `readers`, which sends calls in C++ through Python meanwhile. A child
# doesn't have that thread, so nothing there may be counted, while the calls of the thread that forks go on in the child.
FORK_DURING_A_READ = """
import os, sys, threading
from sdim import Circuit, Program, _backend, program
from sdim.circuit import _OperationStore, operations_of

def circuit():
    made = Circuit(1, 3)
    made.add_gate("H", 0)
    made.add_gate("M", 0)
    assert type(operations_of(made)) is _OperationStore
    return made

def main():
    circuits = [circuit() for _ in range(150)]
    stores = [operations_of(one) for one in circuits]
    alone = circuit()
    read, ran = [operations_of(alone)], Program(alone)
    ways = [(stores[:1], lambda: stores[0].held(stay)), (stores[:1], lambda: stores[0]._change(stay)),
            (read, lambda: program._under_program(ran, stay)),
            (stores, lambda: program._under_circuits(circuits, stay))]
    for way, (used, call) in enumerate(ways):
        inside, go = threading.Event(), threading.Event()
        def stay(*_):
            inside.set()
            go.wait(60)
        other = threading.Thread(target=call, daemon=True)
        other.start()
        assert inside.wait(60)
        # Without the extension there are no appends in C++, so a Program takes the locks alone.
        assert all(store.readers == 1 for store in used) or way > 1 and _backend._native() is None
        def fork():
            pid = os.fork()
            if pid == 0:
                os._exit(0 if mine.readers == 1 and all(store.readers == 0 for store in used) else 3)
            return pid
        mine = operations_of(circuit())
        pid = mine.held(fork)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0, way
        go.set()
        other.join()
        assert all(store.readers == 0 for store in used)

main()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_counts_no_reader_of_another_thread():
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", FORK_DURING_A_READ], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]


_CALLS_AS_A_FORK_STARTS = r"""
import os, sys, threading, time, warnings
warnings.simplefilter("ignore", DeprecationWarning)

# Handlers run before a fork in the reverse order of their registration, so this one runs after sdim's.
# It lets the other threads run, as one that waits for a lock does.
go = threading.Event()
os.register_at_fork(before=lambda: (go.set(), time.sleep(.2)))

from sdim import Circuit, Program, _backend, program
from sdim._locks import FORKING, alone_under_lock, under_lock
from sdim.dem import CompiledDemSampler, DetectorErrorModel, ErrorMechanism
from sdim.magic import MagicSampler

inside, done, late = [], threading.Event(), set()

def stay(*_):
    inside.append(1)
    done.wait(20)

def circuit():
    made = Circuit(1, 3)
    made.add_gate("H", 0)
    made.add_gate("M", 0)
    return made

class Slow(Program):
    held = program._serialized(stay)
    seen = program._serialized_read(stay)
    noted = program._serialized_write(stay)
    _one_shot_row_now = stay

class Paused(CompiledDemSampler):
    def _block_rows(self, *args):
        stay()
        raise StopIteration

def drawn(sampler):
    try:
        sampler._next_rows(255, None)
    except StopIteration:
        pass

# The seed that the extension asks for while it holds the lock of a program.
seed = Program._reference_seed
def slow_seed():
    if threading.get_ident() in late:
        stay()
    return seed()

# In a function, since the look before a fork also reads the globals of each module that runs and would find these there.
def main():
    store, change = [circuit().__dict__["operations"] for _ in range(2)]
    many, ran = [circuit(), circuit()], Program(circuit())
    one, two, three, shot = [Slow(circuit()) for _ in range(4)]
    first, second = threading.RLock(), threading.RLock()
    magic = object.__new__(MagicSampler)
    magic._lock, magic._next_block, magic._rest, magic._rest_fired = threading.RLock(), 0, None, None
    model = DetectorErrorModel(3, 1, 0, [ErrorMechanism(.1, [{0: 1}])])
    calls = [(first, lambda: under_lock(first, stay)), (second, lambda: alone_under_lock(second, stay)),
             (store.lock, lambda: store.held(stay)), (change.lock, lambda: change._change(stay)),
             (magic._lock, lambda: magic._or_go_back(stay)),
             (many[0].__dict__["operations"].lock, lambda: program._under_circuits(many, stay)),
             (ran._lock, lambda: program._under_program(ran, stay)), (one._lock, one.held),
             (two._lock, lambda: two.seen()), (three._lock, lambda: three.noted(1))]
    if _backend._native() is not None:
        # Without the extension a small circuit keeps a list, which this way of a shot does not take.
        calls.append((shot._lock, lambda: shot.sample_measurements(1, method="tableau")))
        dem = object.__new__(Paused)
        dem._lock, dem._rest, dem._next_block, dem._spare = threading.RLock(), None, 0, []
        calls.append((dem._lock, lambda: drawn(dem)))
        row = Program(circuit())
        for _ in range(5):
            row.sample_measurements(1)
        if program._RECORD_CALLS is not None:
            Program._reference_seed = staticmethod(slow_seed)
            calls.append((row._lock, lambda: row.sample_measurements(1)))

    def start(call):
        late.add(threading.get_ident())
        go.wait()
        call()
    threads = [threading.Thread(target=start, args=(call,)) for _, call in calls]
    for thread in threads:
        thread.start()
    child = os.fork()
    if not child:
        for number, (lock, _) in enumerate(calls):
            if not lock.acquire(False):
                os._exit(1 + number)
            lock.release()
        os._exit(100 if FORKING else 0)
    code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    until = time.monotonic() + 10
    while len(inside) < len(calls) and time.monotonic() < until:
        time.sleep(.01)
    done.set()
    for thread in threads:
        thread.join(20)
    assert code == 0, code
    assert len(inside) == len(calls) and not FORKING, (len(inside), len(calls))
    print(len(calls))

main()
"""


@pytest.mark.skipif(not hasattr(os, "register_at_fork"), reason="needs os.fork")
def test_a_call_that_starts_as_another_thread_forks_waits_for_the_fork():
    subprocess.run([sys.executable, "-c", _CALLS_AS_A_FORK_STARTS], check=True, timeout=60)


_LEAVES_A_GENERATOR = r"""
import os, sys, threading, warnings
warnings.simplefilter("ignore", DeprecationWarning)
from sdim import circuit
from sdim._locks import under_lock

# The other thread leaves its generator between two steps of the look before the fork.
reached, leave, left, done = [threading.Event() for _ in range(4)]

def steps():
    reached.set()
    leave.wait(20)
    yield 1

def work():
    for _ in steps():
        left.set()
        done.wait(20)

frames_of = circuit._frames_of
def slowly(ident, frame):
    while frame is not None and frame.f_code is not steps.__code__:
        frame = frame.f_back
    if frame is not None:
        leave.set()
        assert left.wait(20)
        assert frame.f_back is None
        return frames_of(ident, frame)
    return []
circuit._frames_of = slowly

def main():
    lock = threading.RLock()
    thread = threading.Thread(target=under_lock, args=(lock, work))
    thread.start()
    assert reached.wait(20)
    child = os.fork()
    if not child:
        os._exit(0 if lock.acquire(False) else 1)
    code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    done.set()
    thread.join(20)
    assert left.is_set() and code == 0

main()
"""


@pytest.mark.skipif(not hasattr(os, "register_at_fork"), reason="needs os.fork")
def test_a_fork_finds_the_lock_of_a_thread_that_leaves_a_generator_meanwhile():
    subprocess.run([sys.executable, "-c", _LEAVES_A_GENERATOR], check=True, timeout=60)


def test_a_fork_whose_handler_never_ends_holds_no_call_for_long():
    from sdim import _locks

    _locks.FORKING.append(-1)       # as after Ctrl+C in the handler that takes it out
    start = time.monotonic()
    try:
        assert _locks.under_lock(threading.RLock(), int) == 0
        assert not _locks.FORKING and time.monotonic() - start < 10
    finally:
        _locks.FORKING.clear()


@pytest.mark.parametrize("state", [False, True])
def test_a_partitioned_sampler_that_has_not_drawn_can_be_copied_and_pickled(state):
    inputs = np.array([[0], [1], [2], [1]])
    sampler = _partition(state)
    want = _partition(state).sample(inputs)
    shared = copy.copy(sampler)
    assert shared._lock is sampler._lock        # they share the samplers of the patterns
    earlier = pickle.loads(pickle.dumps(sampler))
    state = dict(vars(earlier))
    del state["_lock"]                          # as in a pickle of an earlier version
    old = object.__new__(type(sampler))
    old.__setstate__(state)
    for one in (copy.deepcopy(sampler), pickle.loads(pickle.dumps(sampler)), old):
        assert one._lock is not sampler._lock
        assert all(map(np.array_equal, one.sample(inputs), want))


_FORK_IN_NATIVE_LOCK = r"""
import os, signal, threading, time, warnings
from sdim._poisson_kernel import EventStream
from sdim.dem import DetectorErrorModel, ErrorMechanism

# The first draw of a plan writes parts of it under a lock of the extension, on several threads and without the GIL.
warnings.simplefilter("ignore", DeprecationWarning)
model = DetectorErrorModel(3, 1000, 0, [ErrorMechanism(.001 * (1 + k % 7), [{k: 1, (k * 7 + 1) % 1000: 2}])
                                        for k in range(1000)])
for turn in range(60):
    stream, started = EventStream(model, turn), threading.Event()

    def draw():
        started.set()
        stream.sample(5000, threads=4)
    other = threading.Thread(target=draw)
    other.start()
    started.wait()
    time.sleep(5e-5 * (turn % 10))
    child = os.fork()
    if not child:
        signal.alarm(20)
        stream.sample(5000, threads=4)
        os._exit(0)
    code = os.waitpid(child, 0)[1]
    other.join()
    assert code == 0, (turn, code)
"""


def test_an_interrupt_that_numba_wraps_leaves_a_loop_call_as_itself(monkeypatch):
    loop, twin = [compile_loop(_t_gate_circuit(), seed=5) for _ in range(2)]

    def wrapped(*_):
        raise SystemError("a result with an exception set") from KeyboardInterrupt()
    with monkeypatch.context() as patch:
        patch.setattr(loop, "_status", wrapped)
        with pytest.raises(KeyboardInterrupt):
            loop.sample(9)
    assert np.array_equal(loop.sample(9)[0], twin.sample(9)[0]) and loop.counters() == twin.counters()


@pytest.mark.skipif(not hasattr(os, "fork") or sdim._backend._native() is None, reason="needs os.fork and sdim._native")
def test_a_fork_leaves_no_lock_of_the_extension_held():
    subprocess.run([sys.executable, "-c", _FORK_IN_NATIVE_LOCK], check=True, timeout=300)


_FORK_IN_PAULI_LOOKUP = r"""
import os, signal, threading, time, warnings
import numpy as np
from sdim import Circuit, Program

# The first long call makes the lookup of short Paulis under a lock of the extension and without the GIL. With this many
# places of noise that takes long enough for some of the forks to come meanwhile.
warnings.simplefilter("ignore", DeprecationWarning)
turns, shots = 240, 17000


def new_program():      # of a circuit of its own, since programs of one circuit share the lookup
    circuit = Circuit(600, 2)
    circuit.add_gates("N1", [k % 600 for k in range(60000)], prob=.003, noise_channel="d")
    circuit.add_gates("M", list(range(600)))
    for k in range(600):
        circuit.add_gate("DETECTOR", expr=f"rec[{k - 600}] + rec[{(k + 1) % 600 - 600}]")
    program = Program(circuit)
    program.sample_detectors(300, bit_packed=True)      # makes the table that the lookup reads
    return program


def draw(program):
    np.random.seed(5)
    return program.sample_detectors(shots, bit_packed=True)


# This also loads all modules. A child can't import one that a thread was loading at the fork.
want, times = draw(new_program()), []
for _ in range(5):
    program, start = new_program(), time.perf_counter()
    draw(program)
    times.append(time.perf_counter() - start)
for turn in range(turns):
    program, started = new_program(), threading.Event()

    def first():
        started.set()
        draw(program)
    other = threading.Thread(target=first)
    other.start()
    started.wait()
    time.sleep(sorted(times)[2] * turn / turns)
    child = os.fork()
    if not child:
        signal.alarm(20)
        os._exit(not all(map(np.array_equal, draw(program), want)))
    code = os.waitpid(child, 0)[1]
    other.join()
    assert code == 0, (turn, code)
"""


@pytest.mark.skipif(not hasattr(os, "fork") or sdim._backend._native() is None, reason="needs os.fork and sdim._native")
def test_a_fork_while_a_thread_makes_the_lookup_of_short_paulis():
    subprocess.run([sys.executable, "-c", _FORK_IN_PAULI_LOOKUP], check=True, timeout=300)


_FORK_IN_A_LOAD = """
import os, signal, sys, threading, time, warnings
import numpy as np
from sdim import Circuit, Program
from sdim.stim_io import from_stim

warnings.simplefilter("ignore")
circuit = Circuit(2, 3)
circuit.add_gate("N1", 0, prob=0.1, noise_channel="d")
circuit.add_gate("M", 0)
circuit.add_gate("DETECTOR", expr="rec[-1]")
loading = threading.Event()

class Slow:         # the first module of the load takes a while, and other threads run meanwhile
    def find_spec(self, name, path=None, target=None):
        if name in ("secrets", "sdim._circuit_core", "sdim._jit", "sdim._composite_shot") and not loading.is_set():
            loading.set()
            time.sleep(0.2)

noisy = "H 0\\nDEPOLARIZE1(0.1) 0 1\\nREPEAT 3 {\\nMR 1\\n}\\nM 0 1\\n"
composite = Circuit(2, 6)
composite.add_gate("H", 0)
composite.add_gate("M", 0)

def program(circuit=circuit):
    return Program(circuit).sample_detectors(2)

def shot(text, simulate, q=2):
    p = Program(from_stim(text, q) if text else composite)
    return p.simulate(1) if simulate else p.sample_measurements(1, method="tableau")

call = {"program": program, "tableau": lambda: shot(noisy, False), "simulate": lambda: shot(noisy, True),
        "composite": lambda: shot("", True), "detectors": lambda: program(from_stim(noisy + "DETECTOR rec[-1]\\n"))}[sys.argv[1]]
early = "secrets" in sys.modules      # NumPy before 2 loads numpy.random, and with it this one, when it is imported
sys.meta_path.insert(0, Slow())
thread = threading.Thread(target=call)
thread.start()
while thread.is_alive() and not loading.wait(0.01):
    pass
if loading.is_set():
    child = os.fork()
    if not child:
        signal.alarm(20)
        call()
        os._exit(0)
    assert os.waitpid(child, 0)[1] == 0, "the child hangs"
thread.join()
print("forked" if loading.is_set() else "secrets loaded before" if early else "loaded before")
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("call", ["program", "tableau", "simulate", "composite", "detectors"])
def test_a_fork_waits_for_the_modules_that_a_call_loads(call):
    if sdim._backend._native() is None and call != "composite":
        pytest.skip("numba loads and compiles in these calls, and a fork doesn't wait for that")
    done = subprocess.run([sys.executable, "-c", _FORK_IN_A_LOAD, call], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() in ("forked", "secrets loaded before", "loaded before"), done.stderr[-2000:]
    if sdim._backend._native() is not None and call != "program":
        # The shots of a tableau load nothing else.
        assert done.stdout.strip() == "forked" or call in ("tableau", "simulate") and done.stdout.strip() == "secrets loaded before"


_NOTHING_LOADS_UNDER_A_LOCK = """
import sys, threading
import numpy as np
from sdim import Circuit, Program, _locks
from sdim.stim_io import from_stim

noise = "DEPOLARIZE1(0.1) 0 1\\n"
text = "H 0\\nCX 0 1\\n" + noise * (sys.argv[2] == "noise") + "REPEAT 3 {\\nMR 1\\n}\\nM 0 1\\nDETECTOR rec[-1]\\n"
built = Circuit(2, 6)
for name, *qudits in [("H", 0), ("CNOT", 0, 1), ("M", 0), ("M", 1)]:
    built.add_gate(name, *qudits)
if sys.argv[2] == "noise":
    built.add_gate("N1", 0, prob=.1, noise_channel="d")
    built.add_gate("M", 0)
program = Program(built if sys.argv[1] == "6" else from_stim(text, int(sys.argv[1])))
found = []

class Look:
    def find_spec(self, name, path=None, target=None):
        frame, held = sys._getframe(), False
        while frame is not None:
            held |= frame.f_code.co_name in ("under_lock", "alone_under_lock", "held")
            frame = frame.f_back
        if name.startswith(("sdim", "numpy")) and (held or threading.get_ident() not in _locks.LOADING):
            found.append(name)

sys.meta_path.insert(0, Look())
eval("program." + sys.argv[3])
assert not found, found
"""


@pytest.mark.skipif(sdim._backend._native() is None, reason="without the extension Numba loads modules of its own as it compiles")
@pytest.mark.parametrize("noise", ["noise", "quiet"])
@pytest.mark.parametrize("q", ["2", "3", "6"])
def test_a_first_call_loads_no_module_under_a_lock(q, noise):
    calls = ["simulate(1)", "simulate(3)", "simulate(3, force_tableau=True)", "sample_measurements(1)", "sample_measurements(3, method='tableau')",
             "sample_detectors(1)", "sample_detectors(5000)"]
    if noise == "quiet":        # with noise Numba runs, which loads modules of its own as it compiles
        calls.append("simulate(1, record_tableau=True)")
    running = [subprocess.Popen([sys.executable, "-c", _NOTHING_LOADS_UNDER_A_LOCK, q, noise, call], stderr=subprocess.PIPE, text=True)
               for call in calls]
    for call, process in zip(calls, running):
        error = process.communicate(timeout=120)[1]
        assert process.returncode == 0, (call, error[-1000:])


def test_a_fork_and_a_load_wait_for_each_other_and_not_forever(monkeypatch):
    inside, leave, seen = threading.Event(), threading.Event(), []

    def load():
        inside.set()
        leave.wait(20)
        seen.append("loaded")

    def before_a_fork():
        sdim.circuit._before_fork()
        sdim.circuit._after_fork_in_parent()

    thread = threading.Thread(target=sdim._locks.load_first, args=(load,))
    thread.start()
    assert inside.wait(20) and sdim._locks.LOADING == [thread.ident]
    timer = threading.Timer(0.1, leave.set)
    timer.start()
    before_a_fork()             # the thread is between two imports of its load
    assert seen == ["loaded"]
    thread.join()
    timer.join()

    sdim._locks.FORKING.append(-1)           # another thread forks: the load comes after it
    thread = threading.Thread(target=sdim._locks.load_first, args=(lambda: seen.append(list(sdim._locks.FORKING)),))
    thread.start()
    time.sleep(0.05)
    assert len(seen) == 1
    sdim._locks.FORKING.clear()
    thread.join()
    assert seen[1:] == [[]] and not sdim._locks.LOADING

    leave.clear()               # a load that doesn't end
    monkeypatch.setattr(sdim.circuit, "_LOAD_SECONDS", 0.2)
    thread = threading.Thread(target=sdim._locks.load_first, args=(load,))
    thread.start()
    before = time.monotonic()
    before_a_fork()
    assert 0.1 < time.monotonic() - before < 10 and sdim._locks.LOADING == [thread.ident]
    leave.set()
    thread.join()

    with pytest.raises(KeyError):       # a load that fails, inside a load of the same thread
        sdim._locks.load_first(lambda: sdim._locks.load_first(lambda: {}["x"]))
    assert not sdim._locks.LOADING
    sdim._locks.load_first(before_a_fork)       # a fork doesn't wait for its own load
    assert not sdim._locks.LOADING and not sdim._locks.FORKING


_PLAIN_THEN_LOOPS = r"""
import random
import sys
import threading

import numpy as np

from sdim import Circuit, Program, _locks
from sdim.circuit import operations_of

q, shots, packed, decline = map(int, sys.argv[1:])
c = Circuit(2, q)
c.add_gate("N1", 0, prob=.01, noise_channel="d")
c.add_gate("M", 0)
c.add_gate("DETECTOR", expr="rec[-1]")
p = Program(c)
seen, workers = [], []

class Look:
    def find_spec(self, name, path=None, target=None):
        if name in ("sdim._circuit_core", "sdim._tasks", "sdim._workers"):
            assert not p._lock._is_owned()
            assert threading.get_ident() in _locks.LOADING
            frame = sys._getframe()
            while frame:
                assert frame.f_code.co_name not in ("under_lock", "alone_under_lock", "held")
                frame = frame.f_back
            (seen if name == "sdim._circuit_core" else workers).append(name)

def run(program, **kwargs):
    random.seed(831)
    np.random.seed(82)
    result = program.sample_detectors(shots, dtype="auto", bit_packed=bool(packed), **kwargs)
    return result, (random.random(), np.random.bytes(31))

sys.meta_path.insert(0, Look())
if q == 3 and shots == 5000 and not decline:
    random.seed(831)
    np.random.seed(82)
    before = random.getstate()
    numbers = np.random.get_state()
    try:
        p.sample_detectors(shots, dtype="auto", bit_packed=True)
    except ValueError as exc:
        assert "bit_packed=True needs qubits (dimension 2)" in str(exc)
    else:
        raise AssertionError("only binary detectors can be packed")
    assert random.getstate() == before
    np.testing.assert_equal(np.random.get_state(), numbers)
    assert not seen and p._pending_reference is None
if shots == 8192:
    from sdim import _frame_forward, _lazy_jit
    _frame_forward._THREAD_NS = 1
    _lazy_jit.thread_count = lambda: 2
    splits = []
    def watch(frame, event, arg):
        if event == "call" and frame.f_code.co_name == "_run_tasks" and frame.f_globals.get("__name__") == "sdim._tasks":
            splits.append((frame.f_locals["n_tasks"], frame.f_locals["n_threads"]))
    sys.setprofile(watch)
if decline:
    original = Program._forward_sampler
    refused = []
    def decline_once(program, *args, **kwargs):
        if not refused:
            assert not seen
            refused.append(True)
            return None
        return original(program, *args, **kwargs)
    Program._forward_sampler = decline_once

arrays, after = run(p)
if decline:
    assert refused and seen == ["sdim._circuit_core"]
elif q == 2 and shots == 1 and not hasattr(np.random, "get_bit_generator"):
    # NumPy before 1.24 needs the general sampler for the first short call.
    assert seen == ["sdim._circuit_core"]
else:
    assert "sdim._circuit_core" not in sys.modules and not seen
assert p._pending_reference is not None
if shots == 8192:
    sys.setprofile(None)
    assert "sdim._tasks" in workers and "sdim._workers" in workers
    assert splits and all(tasks >= threads == 2 for tasks, threads in splits)
if q in (4, 6, 2147483646):
    assert p.measurement_results[0] and p.stabilizer_tableau.dimension == q
    assert not seen
if packed or q in (4, 6, 2147483646):
    other = c * 8
    assert operations_of(other).folded
else:
    from sdim.stim_io import from_stim
    other = from_stim("H 0\nM 0\nDETECTOR rec[-1]\n" * 100, dimension=q)
    assert operations_of(other).unread is not None
assert Program(other).sample_detectors(shots)[0].shape[0] == shots
assert seen == ["sdim._circuit_core"]
other_program = Program(c)
reference, later = run(other_program, chunk_size=1024)
if q in (4, 6, 2147483646):
    assert p.measurement_results == other_program.measurement_results
    for name in ("phase_vector", "x_block", "z_block"):
        np.testing.assert_array_equal(getattr(p.stabilizer_tableau, name), getattr(other_program.stabilizer_tableau, name))
assert after == later
for expected, actual in zip(reference, arrays):
    assert expected.dtype == actual.dtype
    np.testing.assert_array_equal(expected, actual)
"""


@pytest.mark.skipif(sdim._backend._native() is None, reason="requires native detector sampling")
@pytest.mark.parametrize("q,shots,packed,decline", [
    (2, 1, 1, 0), (2, 1024, 1, 0), (3, 5000, 0, 0), (3, 5000, 0, 1), (257, 1024, 0, 0),
    (3, 8192, 0, 0), (6, 1, 0, 0), (4, 1024, 0, 0), (6, 4096, 0, 0),
    (65537, 4096, 0, 0), (2147483646, 1024, 0, 0), (2147483647, 1000, 0, 0),
])
def test_plain_detectors_before_a_loop_or_text(q, shots, packed, decline):
    subprocess.run([sys.executable, "-P", "-c", _PLAIN_THEN_LOOPS, str(q), str(shots), str(packed), str(decline)],
                   check=True, timeout=120)


@pytest.mark.skipif(sdim._backend._native() is None, reason="requires native detector sampling")
@pytest.mark.parametrize("limit", [7, 8])
def test_bulk_gate_can_exceed_the_plain_detector_limit(limit):
    code = """
import random
import sys
import numpy as np
from sdim import Circuit, Program, _circuit_object
c = Circuit(6, 3)
c.add_gates("H", list(range(6)))
c.add_gate("M", 0)
c.add_gate("DETECTOR", expr="rec[-1]")
limit = _circuit_object._MOST_WRITTEN = int(sys.argv[1])

def sample(**kwargs):
    np.random.seed(720)
    random.seed(17)
    arrays = Program(c).sample_detectors(1000, **kwargs)
    return arrays, (np.random.bytes(16), random.random())

assert "sdim._circuit_core" not in sys.modules
out, after = sample()
assert out[0].shape == (1000, 1)
assert ("sdim._circuit_core" in sys.modules) == (limit < 8)
reference, later = sample(chunk_size=1024)
assert after == later
for actual, expected in zip(out, reference, strict=True):
    np.testing.assert_array_equal(actual, expected)
"""
    subprocess.run([sys.executable, "-P", "-c", code, str(limit)], check=True, timeout=120)




_PLAIN_LIMITS = r"""
import random
import sys

import numpy as np
from sdim import Circuit, Program, _frame_forward

q = int(sys.argv[1])
packed = q == 2
native = _frame_forward._small_calls()
seen = []

class Calls:
    def __getattr__(self, name):
        return getattr(native, name)

    def again(self, plan, shots, *args):
        seen.append(shots)
        return native.again(plan, shots, *args)

if native is not None:  # NumPy before 1.24 has no global bit generator accessor
    calls = Calls()
    _frame_forward._small_calls = lambda: calls

def draw(circuit, shots, chunk=None):
    random.seed(7329)
    np.random.seed(947)
    p = Program(circuit)
    rows = [p.sample_detectors(shots, dtype="auto", bit_packed=packed, chunk_size=chunk) for _ in range(2)]
    return rows, (random.random(), np.random.bytes(31))

# One logical observable has its own partial byte when packed.
limit = 2040 if packed else 256 // np.min_scalar_type(q - 1).itemsize - 1
checks = []
for n, shots in [(limit, 4096), (limit + 1, 4096), (9, 512), (9, 513), (9, 4097)]:
    c = Circuit(1, q)
    c.add_gate("N1", 0, prob=.03, noise_channel="f")
    c.add_gate("M", 0)
    for _ in range(n):
        c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    seen.clear()
    rows, after = draw(c, shots)
    if native is not None and shots > 512:
        assert seen == ([shots, shots] if n <= limit and shots <= 4096 else []), (q, n, shots, seen)
    checks.append((c, shots, rows, after))

for c, shots, rows, after in checks:
    reference, later = draw(c, shots, 1024)
    assert after == later
    for actual, expected in zip(rows, reference, strict=True):
        for a, b in zip(actual, expected, strict=True):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)
"""


@pytest.mark.skipif(sdim._backend._native() is None, reason="requires native detector sampling")
@pytest.mark.parametrize("q", [2, 3, 127, 257, 65537, 2147483646, 2147483647])
def test_plain_detector_limits(q):
    """First and cached draws agree with the general sampler across the shot and output limits."""
    subprocess.run([sys.executable, "-P", "-c", _PLAIN_LIMITS, str(q)], check=True, timeout=120)


_FIRST_LARGE_CALL = r"""
import random
import sys

import numpy as np
from sdim import Circuit, Program, _lazy_jit
from sdim.stim_io import from_stim

_lazy_jit.thread_count = lambda: 2
q, form, method = int(sys.argv[1]), sys.argv[2], sys.argv[3]
block = "X_ERROR(0.1) 0 1 2 3 4 5 6 7\nM 0 1 2 3 4 5 6 7\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n"
if form == "calls":
    c = Circuit(8, q)
    for _ in range(40):
        c.add_gates("N1", list(range(8)), noise_channel="f", prob=0.1)
        c.add_gates("M", list(range(8)))
        c.add_gate("DETECTOR", expr="rec[-1]")
elif form in ("joined", "two"):       # an observable in several parts
    c = from_stim((block + "OBSERVABLE_INCLUDE(0) rec[-1]\n") * 20, dimension=q)
    c = c + c if form == "joined" else c
else:
    c = from_stim(block * 40 if form == "text" else block + "REPEAT 300 {\n" + block + "}\n", dimension=q)

def make():
    made = Program(c)
    if form == "two":
        made.append_circuit(c)
    return made

p = make()
held, loaded = [], []

class Look:
    def find_spec(self, name, path=None, target=None):
        if name.startswith("sdim."):
            loaded.append(name)
            if p._lock._is_owned():
                held.append(name)

def rows(program, shots, **kwargs):
    np.random.seed(91)
    random.seed(17)
    made = getattr(program, method)(shots, **kwargs)
    if method.startswith("iter"):
        made = [part if type(part) is tuple else (part,) for part in made]
        made = [np.concatenate(parts) for parts in zip(*made)]
    return made if type(made) in (tuple, list) else (made,), (np.random.bytes(16), random.random())

sys.meta_path.insert(0, Look())
if sys.argv[4] == "later":
    rows(p, 600)            # 600 shots have no use for a second thread at q = 2
first = rows(p, int(sys.argv[5]))
assert not held, held
assert "sdim._tasks" in sys.modules and "sdim.dem" not in loaded
one = rows(make(), int(sys.argv[5]), chunk_size=500)
assert first[1] == one[1]
for a, b in zip(first[0], one[0], strict=True):
    np.testing.assert_array_equal(a, b)
"""


@pytest.mark.skipif(sdim._backend._native() is None, reason="requires native sampling")
@pytest.mark.parametrize("method", ["sample_detectors", "iter_detectors"])
@pytest.mark.parametrize("q,form,before,shots", [
    (2, "text", "first", 65536), (2, "loop", "later", 65536), (3, "text", "first", 4000), (3, "calls", "first", 20000),
    (3, "loop", "later", 20000), (6, "text", "first", 20000), (2147483647, "text", "later", 4000), (2147483646, "loop", "first", 4000),
    (2, "joined", "first", 65536), (3, "joined", "later", 20000), (3, "two", "first", 5000), (2147483647, "two", "later", 5000),
])
def test_threads_load_before_a_call_takes_its_locks(method, q, form, before, shots):
    subprocess.run([sys.executable, "-P", "-c", _FIRST_LARGE_CALL, str(q), form, method, before, str(shots)], check=True, timeout=120)
