"""Loops of a circuit are written out or copied while a signal handler or another thread uses the circuit."""
import linecache
import random
import signal
import sys
import threading

import pytest

import sdim.circuit as module
from sdim import Circuit, _ancilla
from sdim.circuit import _OperationStore
from sdim.stim_io import from_stim

# The first append stores the extension in the list that a test here replaces.
Circuit(1, 2).add_gate("H", 0)


@pytest.fixture(params=["native", "python"])
def mode(request, monkeypatch):
    if request.param == "native" and module._NATIVE_STORE[0] is None:
        pytest.skip("needs the C++ extension")
    if request.param == "python":
        monkeypatch.setattr(module, "_NATIVE_STORE", [None])
    monkeypatch.setattr(module, "_SMALL_CALLS", -1)
    return request.param


def _piece(k):
    """Calls of every kind of row: plain, with params, with a sum of records and one kept as a tuple."""
    circuit = Circuit(3, 3)
    for j in range(6):
        if j % 3 == 2:
            circuit.add_gate("N1", j % 3, prob=0.001 * (10 * k + j + 1), noise_channel="d")
        else:
            circuit.add_gate("HPX"[(k + j) % 3], (k + j) % 3)
    circuit.add_gate("X", 2 ** 70)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] + 2*rec[-2]")
    head = (circuit.gate_data, 19, "DETECTOR", "DETECTOR", ("expr",), (None,))
    circuit.__dict__["operations"]._append_sums(head, [-2], [1], [2], 3, 5)
    return circuit


def _looped(pieces=2):
    circuit = Circuit(3, 3)
    for k in range(pieces):
        circuit += _piece(k)
    circuit = circuit * 3
    circuit += _piece(7)
    return circuit


def _calls(circuit):
    """The calls of a circuit, read from a store made of them, so that `circuit` stays without a list."""
    store = _OperationStore(circuit.__dict__["operations"]._tuples())
    return [(op.gate_name, op.qudit_index, op.target_index, op.params) for op in store.instructions()]


def _at_line(number, act, work, files=(module.__file__,)):
    """Runs work() with act() before the line `number` that circuit.py (or one of `files`) runs in it.  The line, or None after the last."""
    seen, line = [0], [None]

    def trace(frame, event, _):
        if frame.f_code.co_filename not in files:
            return None
        if event == "line":
            seen[0] += 1
            if seen[0] == number:
                line[0] = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
                sys.settrace(None)
                act()
        return trace
    old = sys.gettrace()
    sys.settrace(trace)
    try:
        work()
    finally:
        sys.settrace(old)
    return line[0]


USES = {"count": lambda circuit: circuit.__dict__["operations"].count(), "copy": lambda circuit: circuit.copy(),
        "sum": lambda circuit: circuit + _piece(8), "product": lambda circuit: circuit * 2}


def _expected(use, want):
    return {"copy": want, "sum": want + _calls(_piece(8)), "product": 2 * want}.get(use)


@pytest.mark.parametrize("use", USES)
def test_a_read_at_every_line(mode, use):
    want, end, number = _calls(_looped()), _calls(_piece(9)), 0
    assert len(want) == 7 * 11
    while True:
        number += 1
        circuit, made = _looped(), []
        store = circuit.__dict__["operations"]
        assert store.folded
        if _at_line(number, lambda: str(store), lambda: made.append(USES[use](circuit))) is None:
            break
        assert use == "count" or _calls(made[0]) == _expected(use, want), number
        circuit += _piece(9)
        assert _calls(circuit * 2) == 2 * (want + end) and _calls(circuit) == want + end, number
    assert number > 10


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
@pytest.mark.parametrize("use", USES)
def test_a_signal_handler_reads_the_circuit(mode, use):
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signals reach the main thread only")
    want, end, rng = _calls(_looped()), _calls(_piece(9)), random.Random(5)
    store, ran = [None], []

    def handler(number, frame):
        if store[0] is not None:
            ran.append(str(store[0]))
    old = signal.signal(signal.SIGALRM, handler)
    try:
        for _ in range(300):
            circuit = _looped()
            store[0] = circuit.__dict__["operations"]
            signal.setitimer(signal.ITIMER_REAL, rng.random() * 2e-4 + 1e-6)
            made = USES[use](circuit)
            signal.setitimer(signal.ITIMER_REAL, 0)
            store[0] = None
            assert use == "count" or _calls(made) == _expected(use, want)
            circuit += _piece(9)
            assert _calls(circuit * 2) == 2 * (want + end)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert len(set(ran)) <= 1


def test_a_row_gets_its_dict(mode, monkeypatch):
    def looped():
        circuit = Circuit(3, 3)
        for k in range(9):
            circuit.add_gate("N1", k % 3, prob=0.01 * k, noise_channel="d")
        return circuit * 3
    circuit, listed = looped(), _calls(looped())
    store, written_out = circuit.__dict__["operations"], _OperationStore._written_out

    def late(self, *args):
        monkeypatch.setattr(_OperationStore, "_written_out", written_out)
        for row in (8, 6, 3, 1):
            self._params(row)               # as another thread does
        written_out(self, *args)
    monkeypatch.setattr(_OperationStore, "_written_out", late)
    store.count()
    assert _OperationStore._written_out is written_out
    slots = [row[3] for row in list(module._ROW.iter_unpack(bytes(store.short[0])))[1:]]
    assert max(slots) < len(store.params)
    copy = circuit.copy()
    assert _calls(copy) == listed and _calls(circuit) == listed


def _with_ancilla():
    """A circuit with loops, whose last qudit is the ancilla of from_stim."""
    circuit = from_stim("REPEAT 5 {\nH 0\nMPP X0*X1\nM(0.1) 1\nDETECTOR rec[-1] rec[-2]\n}\nM 0\n")
    assert circuit._ancilla == 2
    return circuit


def _marked(circuit):
    return ([(op.gate_name, op.qudit_index, op.target_index, op.params) for op in circuit.operations],
            circuit.num_qudits, circuit.__dict__.get("_ancilla"), (circuit.__dict__.get("_ancilla_uses") or (None,))[0])


WIDE = "M 2 3\nREPEAT 3 {\nX 2\nMZZ 1 2\n}\n"
JOINS = {"copy": lambda circuit: circuit.copy(), "product": lambda circuit: circuit * 2,
         "sum": lambda circuit: circuit + from_stim(WIDE), "sum of itself": lambda circuit: circuit + circuit,
         "in place": lambda circuit: _in_place(circuit.copy(), from_stim(WIDE))}


def _in_place(circuit, other):
    circuit += other
    circuit *= 2
    return circuit


@pytest.mark.parametrize("use", JOINS)
def test_a_read_leaves_the_ancilla_with_its_calls(use):
    """The mark of from_stim's ancilla and the calls belong together, whenever a signal handler reads the circuit."""
    want, before, number = _marked(JOINS[use](_with_ancilla())), _marked(_with_ancilla()), 0
    assert want[2] is not None
    while True:
        number += 1
        circuit, made = _with_ancilla(), []

        def read():
            circuit.copy()
            _marked(circuit)
        if _at_line(number, read, lambda: made.append(JOINS[use](circuit)), (module.__file__, _ancilla.__file__)) is None:
            break
        assert _marked(made[0]) == want and _marked(circuit) == before, number
    assert number > 3
