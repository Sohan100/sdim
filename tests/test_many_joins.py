"""Joining many circuits with `+` and `+=`: the work per join, and the same objects as joined lists hold."""
import linecache
import random
import signal
import sys
import threading

import numpy as np
import pytest

import sdim.circuit as module
from sdim import Circuit, Program, _backend
from sdim.circuit import _OperationStore, operations_of
from . import signals_in_joins

# The first add_gate of a process loads the C++ store into module._NATIVE_STORE, which some tests here replace.
# Loaded in one of those tests it would be lost for all later tests of the process.
Circuit(1, 2).add_gate("H", 0)

NATIVE = _backend._native() is not None
needs_native = pytest.mark.skipif(not NATIVE, reason="needs the native extension")


@pytest.fixture(params=[pytest.param("native", marks=needs_native), "python"])
def mode(request, monkeypatch):
    monkeypatch.setattr(module, "_SMALL_CALLS", -1)
    if request.param == "python":
        monkeypatch.setattr(module, "_NATIVE_STORE", [None])
    return request.param


def _piece(rng=None, d=3, gate_data=None):
    circuit = Circuit(3, d, None, gate_data)
    if rng is None:
        circuit.add_gate("H", 0)
        circuit.add_gate("M", 0)
        return circuit
    for _ in range(rng.randint(1, 4)):
        kind = rng.randrange(7)
        if kind == 0:
            circuit.add_gate("CNOT", *rng.sample(range(3), 2))
        elif kind == 1:
            circuit.add_gate("N1", [0, 1], prob=rng.choice([0.1, 0.2]), noise_channel="d")
        elif kind == 2:
            circuit.add_gate("M", rng.randrange(3))
        elif kind == 3:
            circuit.add_gate("DETECTOR", expr="rec[-1]")
        elif kind == 4:
            circuit.add_gate("X", 2 ** 70)          # a call that the arrays don't hold
        elif kind == 5:
            head = (circuit.gate_data, 19, "DETECTOR", "DETECTOR", ("expr",), (None,))
            circuit.add_gate("M", 0)            # the record that the sum reads
            circuit.__dict__["operations"]._append_sums(head, [-1], [1], [2], d, 1)
        else:
            circuit.add_gate(rng.choice(["H", "h", "R", "X"]), rng.randrange(3))
    return circuit


@needs_native
@pytest.mark.parametrize("shared", [False, True])
def test_a_join_compares_a_head_with_equal_ones_only(shared, monkeypatch):
    monkeypatch.setattr(module, "_SMALL_CALLS", -1)
    count = 2000
    table = Circuit(1, 3).gate_data
    pieces = [_piece(gate_data=table if shared else None) for _ in range(count)]
    before = module._NATIVE_STORE[0].store_heads_compared()
    joined = Circuit(3, 3)
    for piece in pieces:
        joined += piece
    compared = module._NATIVE_STORE[0].store_heads_compared() - before
    # The two heads of a piece: found when all pieces have one gate table, else new.
    assert compared <= 2 * count + 100
    store = joined.__dict__["operations"]
    assert type(store) is _OperationStore and len(store.nodes) == count
    assert len(store.heads) == (2 if shared else 2 * count)


def test_a_join_in_python_reads_each_head_once(monkeypatch):
    monkeypatch.setattr(module, "_SMALL_CALLS", -1)
    monkeypatch.setattr(module, "_NATIVE_STORE", [None])
    keys = []
    key = module._head_key
    monkeypatch.setattr(module, "_head_key", lambda head: (keys.append(1), key(head))[1])
    joined = Circuit(3, 3)
    for _ in range(300):
        joined += _piece()
    assert len(keys) <= 2 * 2 * 300


def test_gates_between_the_joins(mode):
    """The node of the gates added since the last join has the heads of its own rows only."""
    joined = Circuit(3, 3)
    for k in range(50):
        joined += _piece()
        joined.add_gate("X", k % 3)
    joined += _piece()
    leaves = joined.__dict__["operations"].nodes
    assert len(leaves) == 101
    assert max(len(leaf.store.heads) for leaf in leaves) <= 2


def test_a_sum_does_not_join_the_first_circuit_again(mode, monkeypatch):
    puts = []
    put = _OperationStore._put
    monkeypatch.setattr(_OperationStore, "_put", lambda self, *a: (puts.append(1), put(self, *a))[1])
    joined = _piece() + _piece()
    for _ in range(100):
        joined = joined + _piece()
    copied = joined.copy()
    assert type(copied.__dict__["operations"]) is _OperationStore
    assert len(puts) <= 2 * 102


def _joined(seed, reference):
    """Circuits joined in many ways and the pieces they are made of, read in a random order."""
    rng = random.Random(seed)
    table = Circuit(1, 3).gate_data
    pieces = [_piece(rng, gate_data=table if rng.random() < 0.3 else None) for _ in range(12)]
    circuits = [Circuit(3, 3), _piece(rng)]
    sizes = {id(c): len(operations_of(c)) for c in pieces + circuits}

    def made_of(operations, gate_data=None):
        out = Circuit(3, 3, None, gate_data)
        out.operations = operations
        return out

    def new(circuit, size):
        circuits.append(circuit)
        sizes[id(circuit)] = size

    for _ in range(60):
        at, other = rng.choice(circuits), rng.choice(pieces + circuits)
        kind, times = rng.random(), rng.randint(1, 3)
        if sizes[id(at)] * times + sizes[id(other)] > 1500:
            continue
        if kind < 0.35:
            if reference:
                at.operations.extend(list(other.operations))
            else:
                at += other
            sizes[id(at)] += sizes[id(other)]
        elif kind < 0.65:
            new(made_of(at.operations + other.operations) if reference else at + other, sizes[id(at)] + sizes[id(other)])
        elif kind < 0.72:
            new(made_of(list(at.operations), at.gate_data) if reference else at.copy(), sizes[id(at)])
        elif kind < 0.79:
            new(made_of(at.operations * times, at.gate_data) if reference else at * times, times * sizes[id(at)])
        elif kind < 0.82:
            if reference:
                at.operations *= times
            else:
                at *= times
            sizes[id(at)] *= times
        elif kind < 0.97:
            changed = other if rng.random() < 0.3 else at
            changed.add_gate("Z", rng.randrange(3))
            sizes[id(changed)] += 1
        elif kind < 0.985:
            other.operations
        else:
            assert len(operations_of(other)) == sizes[id(other)]
    order = pieces + circuits
    rng.shuffle(order)
    return [circuit.operations for circuit in order], [circuit.gate_data for circuit in order]


@pytest.mark.parametrize("seed", range(60))
def test_the_same_instructions_as_joined_lists(mode, seed):
    results = []
    for reference in (False, True):
        lists, tables = _joined(seed, reference)
        # Which entries are one object, and which circuit's gate table each has.
        number, table_of = {}, {id(table): k for k, table in reversed(list(enumerate(tables)))}
        results.append([[(number.setdefault(id(op), len(number)), str(op), op.gate_name, op.name, op.params,
                          table_of.get(id(op.gate_data))) for op in ops] for ops in lists])
    assert results[0] == results[1]


@needs_native
def test_an_array_that_something_views(monkeypatch):
    monkeypatch.setattr(module, "_SMALL_CALLS", -1)
    first, second = _piece(), _piece()
    joined = first + second
    view = memoryview(joined.__dict__["operations"].rows)
    held = bytes(view)
    joined += _piece()
    assert bytes(view) == held and len(joined.operations) == 6


def test_a_program_of_many_pieces(mode):
    rng = random.Random(4)
    joined, listed = Circuit(3, 3), Circuit(3, 3)
    joined.add_gate("M", 0)
    listed.add_gate("M", 0)
    for _ in range(60):
        piece = Circuit(3, 3)
        for _ in range(3):
            piece.add_gate(rng.choice(["H", "X"]), rng.randrange(3))
        piece.add_gate("N1", [0, 1, 2], prob=0.1, noise_channel="d")
        piece.add_gate("M", rng.randrange(3))
        piece.add_gate("DETECTOR", expr="rec[-1] + 2*rec[-2]")
        joined += piece
        for op in piece.copy().operations:
            listed.add_gate(op.gate_name, op.qudit_index, op.target_index, **(op.params or {}))
    out = []
    for circuit in (joined, listed):
        random.seed(1)
        np.random.seed(2)
        out.append([some.tolist() for some in Program(circuit).sample_detectors(20)])
    assert out[0] == out[1]


def _calls(circuit):
    return [(op.gate_name, op.qudit_index, op.target_index, op.params) for op in circuit.operations]


def _of_many(count, seed=0):
    """A circuit of `count` pieces and the list of its calls, read from others than those it is made of."""
    circuit, listed = Circuit(3, 3), []
    for k in range(count):
        circuit += _piece(random.Random(100 * seed + k))
        listed += _calls(_piece(random.Random(100 * seed + k)))
    return circuit, listed


def test_sums_of_a_sum(mode):
    circuit, listed = _of_many(20)
    piece = _piece()
    circuit, listed = circuit + piece, listed + _calls(_piece())
    first = circuit + piece
    total = first
    for _ in range(50):
        total = total + piece
    copy, double = total.copy(), circuit * 2
    assert _calls(total) == listed + 51 * _calls(piece) and _calls(first) == listed + _calls(piece)
    assert _calls(double) == 2 * listed and _calls(copy) == _calls(total) and _calls(circuit) == listed


@pytest.mark.parametrize("change", ["copy", "sum", "gate after a sum", "piece after a sum"])
def test_a_new_circuit_is_changed_next(mode, change):
    circuit, listed = _of_many(20)
    piece, end = _piece(), _calls(_piece())
    if change == "copy":
        made, want = circuit.copy(), listed
    else:
        made, want = circuit + piece, listed + end
    if change == "gate after a sum":
        made.add_gate("X", 0)
        one = Circuit(3, 3)
        one.add_gate("X", 0)
        made, want = made + piece, want + _calls(one) + end
    elif change == "piece after a sum":
        made += _piece(random.Random(9))
        made, want = made + piece, want + _calls(_piece(random.Random(9))) + end
    assert _calls(made) == want and _calls(circuit) == listed


@pytest.mark.parametrize("many", [False, True])
def test_a_product_reads_as_the_list(mode, many):
    def make():
        circuit = Circuit(3, 3)
        for k in range(30):
            circuit.add_gate("HPX"[k % 3], k % 3)
        if many:
            circuit += _piece()
        return circuit
    circuit, listed = make(), _calls(make())
    kept = circuit * 4
    assert len(kept.__dict__["operations"].rows) == 32 * (len(listed) + 1)          # with the row of the loop
    assert _calls(circuit * 3) == 3 * listed and _calls(circuit) == listed and _calls(kept) == 4 * listed


def test_two_sums_of_one_circuit_go_on_apart(mode):
    circuit, listed = _of_many(20)
    a, b, c = (_piece(random.Random(k)) for k in range(3))
    start = circuit + a
    left, right = start + b, start + c
    right = right + a
    assert _calls(left) == listed + _calls(a) + _calls(b)
    assert _calls(right) == listed + _calls(a) + _calls(c) + _calls(a) and _calls(start) == listed + _calls(a)


@pytest.mark.parametrize("change", ["round", "gate", "repeat", "piece"])
def test_a_sum_after_its_first_circuit_has_changed(mode, change):
    circuit, listed = _of_many(20)
    piece = _piece()
    circuit += piece
    circuit += piece
    listed += 2 * _calls(_piece())
    before = circuit + piece        # kept, and with it the copy that it starts with
    end = _calls(_piece())
    if change == "round":
        circuit += piece            # as many rows and nodes as before
        now = listed + end
    elif change == "gate":
        circuit.add_gate("X", 0)
        one = Circuit(3, 3)
        one.add_gate("X", 0)
        now = listed + _calls(one)
    elif change == "repeat":
        circuit *= 2
        now = 2 * listed
    else:
        circuit += _piece(random.Random(9))
        now = listed + _calls(_piece(random.Random(9)))
    after = circuit + piece
    assert _calls(after) == now + end and _calls(before) == listed + end and _calls(circuit) == now


def test_threads_that_read_one_sum(mode):
    for seed in range(15):
        circuit, listed = _of_many(12, seed)
        piece = _piece()
        total = circuit + piece
        start, good = threading.Barrier(6), []

        def work(k):
            start.wait()
            if k % 3 == 0:
                good.append(_calls(total + piece) == listed + 2 * _calls(piece))
            elif k % 3 == 1:
                good.append(_calls(total) == listed + _calls(piece))
            else:
                good.append(len(operations_of(total.copy())) == len(listed) + 2)
        threads = [threading.Thread(target=work, args=(k,)) for k in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert good == [True] * 6


@pytest.mark.parametrize("use", ["product", "rows", "sum", "gate"])
def test_threads_that_ask_first(mode, use):
    interval = sys.getswitchinterval()
    pieces = []
    for calls, seed in ((40, 1), (20, 2), (3, 3)):
        rng, piece = random.Random(seed), Circuit(3, 3)
        for _ in range(calls):
            piece.add_gate(rng.choice("HPX"), rng.randrange(3))
        pieces.append(piece)
    errors = []
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(150):
            total = pieces[0] + pieces[1]
            total = total + pieces[2]
            start = threading.Barrier(6)

            def work():
                start.wait()
                try:
                    if use == "product":
                        total * 2
                    elif use == "sum":
                        total + pieces[1]
                    elif use == "gate":
                        total.add_gate("X", 0)
                    else:
                        total.__dict__["operations"].rows
                except Exception as error:
                    errors.append(error)
            threads = [threading.Thread(target=work) for _ in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert len(operations_of(total)) == (69 if use == "gate" else 63)
    finally:
        sys.setswitchinterval(interval)
    assert not errors


def test_the_lock_is_released_without_new_memory():
    # The arguments of a function with *args are a new tuple, and without memory for it the lock stayed held.  What
    # `with` calls is a C function, which tests/test_store_locks.py sees.
    assert not hasattr(_OperationStore().__exit__, "__code__")


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
@pytest.mark.parametrize("case", signals_in_joins.CASES)
def test_signals_during_reads_and_joins(mode, case):
    rounds, ran, wrong = signals_in_joins.run(case, 1.0)
    assert rounds and ran and not wrong


def free_module_locks(line):
    """
    Gives back a lock of sdim.circuit that an exception of a trace function has left held on the way out of its
    `with`, where no signal handler runs.  This thread would not notice, and those of a later test would wait forever.
    """
    for lock in module._FORK_MODULE_LOCKS:
        while lock._is_owned():
            assert line.startswith("with ") or " with " in line, line
            lock.release()


def _at_line(number, act, work):
    """Runs work() with act() before the line `number` that circuit.py runs in it.  The line, or None after the last."""
    seen, line = [0], [None]

    def trace(frame, event, _):
        if frame.f_code.co_filename != module.__file__:
            return None
        if event == "line":
            seen[0] += 1
            if seen[0] == number:
                line[0] = linecache.getline(module.__file__, frame.f_lineno).strip()
                sys.settrace(None)
                act()
        return trace
    old = sys.gettrace()
    sys.settrace(trace)
    try:
        work()
    except KeyboardInterrupt:
        pass
    finally:
        sys.settrace(old)
        free_module_locks(line[0] or "")
    return line[0]


def _stop():
    raise KeyboardInterrupt


@pytest.mark.parametrize("use", ["sum", "copy", "product", "round", "piece"])
@pytest.mark.parametrize("happens", ["error", "read"])
def test_an_error_or_a_read_at_every_line_of_a_join(mode, happens, use):
    """What is joined stays as it is, and the new circuit is right.  The read is of the first circuit."""
    piece, more, number, lines = _piece(random.Random(3)), _calls(_piece(random.Random(3))), 0, []
    listed = _of_many(6)[1]
    while True:
        number += 1
        first = _of_many(6)[0]
        if use == "round":
            first += piece
        want = listed + more if use == "round" else listed
        store, made, got = first.__dict__["operations"], [], []
        work = {"copy": first.copy, "product": lambda: first * 3}.get(use, lambda: first + piece)
        line = _at_line(number, _stop if happens == "error" else lambda: got.append(str(store)), lambda: made.append(work()))
        if line is None:
            break
        lines.append(line)
        if store.lock._is_owned():
            # An error where the lock is taken or given back leaves it held.  At a `with`, `try` or a plain count only a
            # trace function can raise.  A signal handler runs at none of them.
            assert happens == "error" and line.startswith(("with ", "try:", "self.readers ", "self.lock.release()"))
            store.lock.release()
        assert happens == "error" or made and got == [str(store)]
        right = {"copy": want, "product": 3 * want}.get(use, want + more)
        assert all([_calls_of(circuit) == right for circuit in made]) and _calls_of(first) == want
        assert _calls_of(first + piece) == want + more and _calls_of(first * 2) == 2 * want
    assert len(lines) > 20


def _calls_of(circuit):
    """_calls of a copy that shares nothing, so that `circuit` stays without a list."""
    store = _OperationStore(circuit.__dict__["operations"]._tuples())
    return [(op.gate_name, op.qudit_index, op.target_index, op.params) for op in store.instructions()]


@pytest.mark.parametrize("use", ["count", "copy"])
def test_a_read_at_every_line_while_loops_are_written_out(mode, use):
    listed, number = _of_many(5)[1], 0
    end = _calls(_piece())
    while True:
        number += 1
        circuit = _of_many(5)[0] * 3
        circuit += _piece()
        store, made = circuit.__dict__["operations"], []
        assert store.folded
        line = _at_line(number, lambda: str(store),
                        store.count if use == "count" else lambda: made.append(circuit.copy()))
        if line is None:
            break
        circuit += _piece()
        want = 3 * listed + end
        assert all([_calls_of(copy) == want for copy in made]) and _calls_of(circuit * 2) == 2 * (want + end)
    assert number > 10


def test_a_row_gets_its_dict_while_loops_are_written_out(mode, monkeypatch):
    circuit, listed = Circuit(3, 3), []
    for k in range(9):
        circuit.add_gate("N1", k % 3, prob=0.01 * k, noise_channel="d")
    listed = [(op.gate_name, op.qudit_index, op.target_index, op.params) for op in circuit.copy().operations]
    circuit = Circuit(3, 3)
    for k in range(9):
        circuit.add_gate("N1", k % 3, prob=0.01 * k, noise_channel="d")
    circuit *= 3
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
    assert _calls(copy) == 3 * listed and _calls(circuit) == 3 * listed


def test_the_calls_of_a_piece_stay_as_they_are_when_its_instructions_are_made(mode):
    def piece(k):
        circuit = Circuit(3, 3)
        for j in range(4):
            circuit.add_gate("N1", j % 3, prob=0.001 * (10 * k + j + 1), noise_channel="d")
        return circuit
    pieces, circuit = [piece(k) for k in range(14)], Circuit(3, 3)
    for some in pieces:
        circuit += some
    leaf = pieces[3].__dict__["operations"].share()[0]
    store = leaf.store                      # as another thread has it that is about to join it
    rows, count = bytes(store.rows), len(store.params)
    made = pieces[3].operations
    assert [op.params["prob"] for op in made] == [0.001 * (31 + j) for j in range(4)]
    assert bytes(store.rows) == rows and len(store.params) == count and leaf.store is None
    assert circuit.operations[12:16] == made and all(a is b for a, b in zip(circuit.operations[12:16], made))


@pytest.mark.parametrize("use", ["sum", "copy", "product"])
def test_instructions_made_while_a_circuit_is_copied(mode, use, monkeypatch):
    pieces = [_piece(random.Random(k)) for k in range(12)]
    circuit = Circuit(3, 3)
    for piece in pieces:
        circuit += piece
    circuit = circuit + pieces[0]                       # its next sum starts with a copy
    listed = [call for k in [*range(12), 0] for call in _calls(_piece(random.Random(k)))]
    folded, asked = _OperationStore._folded, []

    def asking(self):
        if self is circuit.__dict__.get("operations") and not asked:
            asked.append(pieces[5].operations)          # as another thread does
        return folded(self)
    monkeypatch.setattr(_OperationStore, "_folded", asking)
    if use == "sum":
        made, want = circuit + pieces[1], listed + _calls(_piece(random.Random(1)))
    elif use == "copy":
        made, want = circuit.copy(), listed
    else:
        made, want = circuit * 2, 2 * listed
    assert asked and _calls(made) == want


@pytest.mark.parametrize("fails_at", [0, 1, 2])
def test_a_join_that_runs_out_of_memory_changes_nothing(mode, monkeypatch, fails_at):
    def pair():
        rng = random.Random(5)
        a, b = _piece(rng) * 2 + _piece(rng), _piece(rng) + _piece(rng) * 3 + _piece(rng)
        a.add_gate("X", 2 ** 70)
        b.add_gate("X", 2 ** 70)
        return a, b

    (a, b), (c, d) = pair(), pair()
    left = [fails_at]
    put = _OperationStore._put

    def failing(self, node, stores, scope):
        put(self, node, stores, scope)
        if scope == 0:
            left[0] -= 1
            if left[0] < 0:
                raise MemoryError

    a.copy(), b.copy()          # so that each holds nodes, and only the join puts any
    store = operations_of(a)
    before = (bytes(store.rows), list(store.nodes), list(store.starts), dict(store.odd), store.covered, store.folded)
    with monkeypatch.context() as patch:
        patch.setattr(_OperationStore, "_put", failing)
        with pytest.raises(MemoryError):
            a += b
    after = (bytes(store.rows), list(store.nodes), list(store.starts), dict(store.odd), store.covered, store.folded)
    assert after == before
    a += b
    assert _calls(a) == _calls(c) + _calls(d) and _calls(b) == _calls(d)


@pytest.mark.parametrize("name, hidden", [
    ("circuit", "struct"), ("dem", "numpy os ModelStore"), ("fault_count", "numpy ModelStore"), ("gatedata", "sys"),
    ("pauli_channel", "sys"), ("program", "numpy os sys")])
def test_imports_are_no_public_names(name, hidden):
    import importlib
    assert not set(hidden.split()) & set(vars(importlib.import_module("sdim." + name)))
