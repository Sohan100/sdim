"""Joining many circuits with `+` and `+=`: the work per join, and the same objects as joined lists hold."""
import random

import numpy as np
import pytest

import sdim.circuit as module
from sdim import Circuit, Program, _backend
from sdim.circuit import _OperationStore, operations_of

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

    def add(a, b, gate_data=None):
        out = Circuit(3, 3, None, gate_data)
        out.operations = list(a.operations) + list(b.operations)
        return out
    for _ in range(40):
        at, other = rng.randrange(len(circuits)), rng.choice(pieces + circuits)
        kind = rng.random()
        if kind < 0.6:
            if reference:
                circuits[at].operations.extend(list(other.operations))
            else:
                circuits[at] += other
        elif kind < 0.75:
            made = add(circuits[at], other) if reference else circuits[at] + other
            circuits.append(made)
        elif kind < 0.8:
            made = add(circuits[at], Circuit(3, 3), circuits[at].gate_data) if reference else circuits[at].copy()
            circuits.append(made)
        elif kind < 0.97:
            (other if rng.random() < 0.3 else circuits[at]).add_gate("Z", rng.randrange(3))
        else:
            other.operations
        if sum(map(len, (c.operations if reference else operations_of(c) for c in circuits))) > 4000:
            break
    order = pieces + circuits
    rng.shuffle(order)
    return [circuit.operations for circuit in order], [circuit.gate_data for circuit in order]


@pytest.mark.parametrize("seed", range(80))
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
