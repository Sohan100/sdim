"""
No thread holds a lock of sdim while `sdim._dem_event_first` loads the rest of the event sampler, and a fork holds nothing either.

Otherwise a signal handler in the thread that loads could wait for that lock, and its holder for the load.
"""

import ast
import inspect
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import sdim
from sdim import Circuit, Program, _backend, _dem_event_first
from sdim._locks import LOADING, under_lock
from sdim.dem import DetectorErrorModel, ErrorMechanism
from sdim.magic import BranchedCircuit, compile_decision_sampler, compile_partitioned_sampler

from .late_load import forget, held_locks

needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
native_only = pytest.mark.skipif(_backend._native() is None, reason="needs the extension")


def _model(q=2):
    return DetectorErrorModel(q, 20, 2, [ErrorMechanism(0.05, [{i: 1}]) for i in range(20)])


def _sampler():
    return _model().compile_sampler(5)


def _program():
    circuit = Circuit(2, 3)
    circuit.add_gate("N1", 0, noise_channel="d", prob=0.1)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    return Program(circuit)


def _decisions():
    circuit = Circuit(3, 3)
    for name, *qudits in [("H", 0), ("H", 1), ("CNOT", 0, 1), ("T", 0), ("N1", 0), ("T_INV", 0), ("N1", 1), ("M_X", 1), ("M_X", 0)]:
        circuit.add_gate(name, *qudits, **({"prob": 0.1} if name == "N1" else {}))
    return compile_decision_sampler(circuit, ["rec[0]", "rec[1]"], seed=3)


def _patterns():
    def block(*names):
        circuit = Circuit(1, 3)
        for name in names:
            circuit.add_gate(name, 0, **({"prob": 0.2} if name == "N1" else {}))
        return circuit

    last = block("T_INV", "N1", "M_X")
    circuit = BranchedCircuit(1, 3, 1)
    circuit.add(block("H", "T"))
    circuit.add_if(0, block("Z"))
    circuit.add(last)
    return compile_partitioned_sampler(circuit, ["rec[-1]"], seed=7)


def _task():
    pytest.importorskip("shepherd.decoder")
    from shepherd.task import Task

    circuit = Circuit(2, 2)
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.1)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return Task(circuit=circuit, decoder="none", json_metadata={"d": 1})


def _collect(task):
    from shepherd.collect import collect

    collect(tasks=[task], num_workers=0, max_shots=1000)


def _batch(decoder):
    pytest.importorskip("shepherd.decoder")
    from shepherd import worker

    dem = _model()
    return worker.WorkerState({"t": worker.WorkerTask("t", dem.dimension, dem, decoder, ())}, {})


def _run_batch(state):
    from shepherd import worker

    worker.run_batch("t", 1000, state)


# What makes the object, and the call that can be the first late one of a process.
CALLS = {
    "sample": (_sampler, lambda s: s.sample(3_000_000)),
    "sample none": (_sampler, lambda s: s.sample(0)),
    "sample_sparse": (_sampler, lambda s: s.sample_sparse(5)),
    "return_fired": (_sampler, lambda s: s.sample(5, return_fired=True)),
    "postselect": (_sampler, lambda s: s.sample(5, postselect=[0])),
    "iter_sample": (_sampler, lambda s: list(s.iter_sample(9, 3, return_fired=True))),
    "sample_with_fault_count": (_sampler, lambda s: s.sample_with_fault_count(1, 5)),
    "model sample": (_model, lambda m: m.sample(5, 3)),
    "model sample composite": (lambda: _model(6), lambda m: m.compile_sampler(5).sample_sparse(5)),
    "sample_detectors": (_program, lambda p: p.sample_detectors(5, method="dem")),
    "iter_detectors": (_program, lambda p: list(p.iter_detectors(5, method="dem"))),
    "decisions": (_decisions, lambda s: s.sample(5)),
    "decisions with faults": (_decisions, lambda s: s.sample(5, return_fired=True)),
    "patterns": (_patterns, lambda s: s.sample(np.array([[0], [1]] * 5))),
    "one pattern": (_patterns, lambda s: s.sampler_for_pattern([1]).sample(5)),
    "run_batch": (lambda: _batch("none"), _run_batch),
    "run_batch with count_errors": (lambda: _batch("union_find"), _run_batch),
    "collect": (_task, _collect),
}


@pytest.mark.parametrize("name", CALLS)
def test_a_first_late_call_loads_before_it_takes_a_lock(monkeypatch, name):
    make, call = CALLS[name]
    loads = forget(monkeypatch)
    call(make())        # without the extension `compile_sampler` is the call that loads
    assert loads and not any(loads), next(filter(None, loads), "no load")
    assert not LOADING._is_owned()


def test_the_check_finds_a_lock(monkeypatch):
    assert not held_locks()
    for lock in (_sampler()._lock, _program()._lock, _program().circuits[0]._run_lock, _decisions()._lock, _patterns()._lock):
        loads = forget(monkeypatch)
        under_lock(lock, _dem_event_first._rest)
        assert len(loads) == 1 and "test_the_check_finds_a_lock" in loads[0]


def test_every_place_that_can_load_is_known():
    # Add a new one here with a call of it to CALLS above. No lock of sdim may be held at that place.
    known = {("dem.py", "sample"), ("program.py", "_load_for"), ("program.py", "_new_dem_cache"),
             ("_magic_decisions.py", "sample"), ("_magic_branches.py", "sample"), ("_dem_event_first.py", "__getattr__"),
             ("_dem_event_first.py", "__get__"), ("_dem_event_first.py", "start"), ("_dem_event_first.py", "sample"),
             ("_dem_event_first.py", "")}
    found = set()

    def look(node, file, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if (isinstance(node, ast.Name) and node.id == "_rest"
                or isinstance(node, ast.Attribute) and node.attr == "_rest" and getattr(node.value, "id", "") == "_dem_event_first"):
            found.add((file, function))
        if isinstance(node, ast.ImportFrom) and function != "_load":
            assert "_dem_event_sampler" not in (node.module or "", *(alias.name for alias in node.names)), (file, node.lineno)
        for child in ast.iter_child_nodes(node):
            look(child, file, function)

    for path in pathlib.Path(sdim.__file__).parent.glob("*.py"):
        look(ast.parse(path.read_text(encoding="utf-8")), path.name, "")
    assert found == known



# The lock is one of a user, whose hooks are older than those of sdim.
_IMPORTS = """
import faulthandler, os, signal, sys, threading, time, warnings
warnings.simplefilter("ignore")
mine = threading.Lock()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=mine.acquire, after_in_parent=mine.release, after_in_child=mine.release)
import numpy as np
from sdim import Circuit, Program, _dem_event_first
from sdim._locks import LOADING
from sdim.dem import DetectorErrorModel, ErrorMechanism
from sdim.magic import BranchedCircuit, compile_decision_sampler, compile_partitioned_sampler
"""


def _new_process(code):
    parts = [inspect.getsource(function) for function in (_model, _sampler, _program, _decisions, _patterns)]
    subprocess.run([sys.executable, "-c", _IMPORTS + "\n".join(parts) + code], check=True, timeout=120)


_HANDLER_CODE = """
class Loading:
    def find_spec(self, name, path=None, target=None):
        if name == "sdim._poisson_kernel" and not threads:
            threads.append(threading.Thread(target=lambda: CALL))
            threads[0].start()
            time.sleep(0.3)             # now the thread waits for this load
            signal.raise_signal(signal.SIGINT)

thing, threads, drawn = MAKE(), [], []
sampler = _sampler()
signal.signal(signal.SIGINT, lambda *_: drawn.append(HANDLER))
assert "sdim._dem_event_sampler" not in sys.modules
sys.meta_path.insert(0, Loading())
faulthandler.dump_traceback_later(60, exit=True)
sampler.sample_sparse(5)
threads[0].join()
assert len(drawn) == 1
"""


@native_only
@pytest.mark.parametrize("make, call, handler", [
    ("_program", 'thing.sample_detectors(4, method="dem")', "thing.simulate(shots=2)"),
    ("_program", 'thing.sample_detectors(4, method="dem")', "str(thing)"),
    ("_program", 'thing.sample_detectors(4, method="dem")', "Program(thing.circuits[0]).simulate(shots=2)"),
    ("_program", 'list(thing.iter_detectors(4, method="dem"))', 'thing.sample_detectors(4, method="dem")'),
    ("_decisions", "thing.sample(5)", "thing.sample(2)"),
    ("_patterns", "thing.sample(np.array([[0], [1]]))", "thing.sample(np.array([[1]]))"),
])
def test_a_handler_uses_an_object_while_another_thread_needs_the_module_for_it(make, call, handler):
    _new_process(_HANDLER_CODE.replace("MAKE", make).replace("CALL", call).replace("HANDLER", handler))


@needs_fork
def test_a_fork_does_not_keep_the_load_from_a_thread_that_another_hook_waits_for():
    code = """
held = threading.Event()

def work():
    with mine:
        held.set()
        time.sleep(0.3)
        sampler.sample_sparse(5)

sampler = _sampler()
thread = threading.Thread(target=work)
faulthandler.dump_traceback_later(60, exit=True)
thread.start()
held.wait()
pid = os.fork()
if not pid:
    signal.alarm(60)
    sampler.sample_sparse(5)
    os._exit(0)
assert os.waitpid(pid, 0)[1] == 0
thread.join()
"""
    _new_process(code)


@needs_fork
def test_the_hook_of_a_fork_loads_the_module_and_holds_nothing():
    code = """
sampler = _sampler()
pid = os.fork()
if not pid:
    os._exit(0 if _dem_event_first._whole is not None and LOADING.acquire(False) else 3)
assert os.waitpid(pid, 0)[1] == 0
assert _dem_event_first._whole is not None and not LOADING._is_owned()
"""
    _new_process(code)
