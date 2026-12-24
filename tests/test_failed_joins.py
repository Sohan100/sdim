"""Joins and appends that run out of memory: each allocation fails in turn, and the circuit is as it was."""
import collections
import gc
import os
import signal
import warnings

import pytest

from sdim import Circuit
from sdim.circuit import _OperationStore, _Shared
from sdim.stim_io import from_stim

_testcapi = pytest.importorskip("_testcapi")

SLOTS = [name for name in _OperationStore.__slots__ if name not in ("lock", "behind")]


def _long(q=3):
    """More rows than a circuit that sdim keeps as a list, with a detector and noise."""
    c = Circuit(3, q)
    for k in range(12):
        c.add_gate("H", k % 3)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("N1", 1, prob=0.25)
    return c


def _other(q=3, qudits=5):
    c = Circuit(qudits, q)
    for k in range(11):
        c.add_gate("CNOT", k % 3, (k + 1) % 3)
    c.add_gate("N1", 2, prob=0.125)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-1]")
    return c


def _text():
    return from_stim("H 0\nCX 0 1\nREPEAT 5 {\nH 0\nM 0\nDETECTOR rec[-1]\n}\n" + "H 1\n" * 12, 2)


def _fields(circuit):
    """All that the circuit and its store hold, with the objects that nodes and dicts refer to by identity."""
    def told(value):
        if isinstance(value, _Shared):
            return id(value)
        if isinstance(value, (list, tuple)):
            return type(value)(map(told, value))
        if isinstance(value, dict):
            return {key: told(value[key]) for key in value}
        return bytes(value) if isinstance(value, bytearray) else value if isinstance(value, (int, str, bytes, float)) else id(value)
    store = circuit.__dict__["operations"]
    if type(store) is not _OperationStore:
        return circuit.num_qudits, [id(op) for op in store]
    rows = len(store.rows) >> 5
    # What the arrays hold past the last row counts for nothing, nor do heads and params that no row names, nor versions
    # and what is kept to answer sooner.
    kept = {name: told(getattr(store, name)) for name in SLOTS if hasattr(store, name)
            and name not in ("version", "layout", "qudits", "targets", "heads", "params", "terms", "term_ends", "item_size",
                             "_known_heads", "_head_table", "_cache", "_bare", "_derived", "_checked", "kept_core")}
    return circuit.num_qudits, rows, kept


JOINS = {
    "long += long": lambda: (_long(), _other()),
    "long += again": lambda: (lambda b: (_long() + b, b))(_other()),
    "text += long": lambda: (_text(), _other(2)),
    "sum += loop of itself": lambda: (lambda a: (a + a.copy() * 2, a))(_long()),
    "long += a sum": lambda: (_long(), _other() + _long() * 3 + _other()),
}


STEPS = {"+=": lambda a, b: a.__iadd__(b), "*=": lambda a, b: a.__imul__(3), "copy": lambda a, b: a.copy()}
RIGHT, REFUSED, CHANGED, WRONG, LATER = range(5)


def _in_a_child(name, step, number, starts) -> int:
    """
    What becomes of the circuit when allocation `number` of the step fails, or RIGHT + 100 past the last one.  Endless
    loops end with SIGALRM.
    """
    signal.alarm(5)
    a, b = JOINS[name]()
    a.copy(), b.copy()                  # so that the step has nothing left to work out for the first time
    before, (start, want, more) = _fields(a), starts
    gc.collect()                        # which also gives back the memory that is kept for the next tuples and dicts
    failed = False
    _testcapi.set_nomemory(number, number + 1)
    try:
        STEPS[step](a, b)
    except Exception:                   # mostly a MemoryError, but numpy and RLock have others for it
        failed = True
    finally:
        _testcapi.remove_mem_hooks()
    now = _fields(a)
    text = str(a.copy())
    if failed and text == start and now != before:
        return CHANGED
    # Giving the lock back can fail as well, when all is done.
    if text not in ((start, want) if failed else (want,)):
        return WRONG
    for k in range(2):
        a += b
        if str(a.copy()) != more[text == want][k]:
            return LATER
    return REFUSED if failed else RIGHT


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("name", JOINS)
def test_a_step_without_memory_leaves_the_circuit_as_it_was(name, step):
    a, b = JOINS[name]()
    start, more = str(a.copy()), []
    for done in (False, True):
        a, b = JOINS[name]()
        if done:
            STEPS[step](a, b)
            want = str(a.copy())
        more.append([])
        for _ in range(2):
            a += b
            more[-1].append(str(a.copy()))
    results, quiet = collections.Counter(), 0
    gc.collect()
    gc.freeze()                         # so that a collection in the child is short
    for number in range(1000):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            child = os.fork()
        if not child:
            code = 99
            try:
                code = _in_a_child(name, step, number, (start, want, more))
            finally:
                os._exit(code)
        status = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
        results[status] += 1
        quiet = quiet + 1 if status == RIGHT else 0
        if quiet == 25:                 # past the last allocation
            break
    gc.unfreeze()
    # CPython itself crashes when it has no memory for the function of a `def` or a lambda.
    results.pop(-signal.SIGSEGV, None)
    assert set(results) <= {RIGHT, REFUSED} and results[RIGHT], results
