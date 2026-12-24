"""Copies, products and sums of small circuits keep arrays, so a long loop that is joined to one stays a loop."""
import pytest

from sdim import Circuit, Program, _backend
from sdim import circuit as module
from sdim.circuit import _OperationStore, operations_of

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")

ROUNDS = 2 ** 40            # far more than could be written out


def _body(width=2, gates=2):
    circuit = Circuit(width, 3)
    for i in range(gates):
        circuit.add_gate("H" if i % 2 else "X", i % width)
    circuit.add_gate("N1", 0, noise_channel="d", prob=0.25)
    circuit.add_gate("M", width - 1)
    return circuit


def _twice_copied():
    circuit = _body()
    circuit.copy()
    return circuit.copy()


SMALL = {
    "copy": lambda: _body().copy(),
    "copy of a copy": lambda: _body().copy().copy(),
    "second copy": _twice_copied,
    "product": lambda: _body() * 3,
    "sum": lambda: _body() + _body(),
    "sum with itself": lambda: (lambda c: c + c)(_body()),
    "sum with a wider one": lambda: _body(1) + _body(3),
    "copy with one more gate": lambda: (lambda c: (c.add_gate("X", 0), c)[1])(_body().copy()),
}


def _text(circuit):
    """The calls, from a copy of their objects' values."""
    return [(op.name, op.qudit_index, op.target_index, op.params) for op in circuit.operations]


@pytest.mark.parametrize("join", ["small + long", "small += long", "long + small", "long += small"])
@pytest.mark.parametrize("name", SMALL)
def test_a_long_loop_stays_a_loop(name, join):
    def joined(rounds):
        small, long = SMALL[name](), _body(gates=5) * rounds
        first, second = (small, long) if join.startswith("small") else (long, small)
        if "+=" in join:
            first += second
            return first
        return first + second
    circuit = joined(ROUNDS)
    store = operations_of(circuit)
    assert type(store) is _OperationStore and store.folded and len(store.rows) >> 5 < 40
    small, long = SMALL[name](), _body(gates=5)
    few = joined(4)
    assert circuit.num_qudits == few.num_qudits == max(small.num_qudits, 2)
    parts = (_text(small), _text(long) * 4)
    assert _text(few) == [op for part in (parts if join.startswith("small") else parts[::-1]) for op in part]


@pytest.mark.parametrize("make", [lambda c: c.copy(), lambda c: c * 3, lambda c: c + _body(), lambda c: _body() + c])
@pytest.mark.parametrize("read_first", ["circuit", "result"])
def test_the_instructions_are_shared(make, read_first):
    circuit = _body()
    made = make(circuit)
    lists = [c.operations for c in ((circuit, made) if read_first == "circuit" else (made, circuit))]
    own, theirs = lists if read_first == "circuit" else lists[::-1]
    assert all(any(op is other for other in theirs) for op in own)
    own[2].params["prob"] = 0.5
    assert any(op.params and op.params.get("prob") == 0.5 for op in made.operations)
    count = len(theirs)
    del own[:]
    assert len(made.operations) == count


def test_a_changed_instruction_reaches_the_joined_loop():
    """The list of the first circuit is read, and one of its instructions changed, after its copy got a loop."""
    circuit = Circuit(1, 3)
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    copy, idle = circuit.copy(), Circuit(1, 3)
    idle.add_gate("I", 0)
    copy += idle * 5
    circuit.operations[0].gate_id = circuit.gate_data.get_gate_id("I")
    circuit.operations[0].name = circuit.operations[0].gate_name = "I"
    assert Program(copy).sample_measurements(3).max() == 0


@pytest.mark.parametrize("operation", [lambda c: c.copy(), lambda c: c * 2, lambda c: c + _body()])
def test_a_small_join_makes_no_instruction(operation, monkeypatch):
    circuit = _body()
    monkeypatch.setattr(module, "CircuitInstruction", None)
    made = operation(circuit)
    assert type(operations_of(circuit)) is type(operations_of(made)) is _OperationStore


def test_a_list_that_was_read_stays_the_list_of_the_circuit():
    circuit = _body()
    held = circuit.operations
    circuit += _body() * 3
    assert circuit.operations is held and len(held) == 16


def test_a_refused_join_leaves_the_width():
    """circuit_again sets the width before the calls, and puts it back where it does not join them."""
    narrow, wide = _body(1), _body(3)
    wide.operations
    again = module._NATIVE_STORE[0].circuit_again
    assert not again(narrow.__dict__, wide.__dict__, module._SHARED_MADE[0], module._Shared) and narrow.num_qudits == 1
    wide = _body(3) * 5         # with a loop, which Python joins
    before = str(narrow)
    assert not again(narrow.__dict__, wide.__dict__, module._SHARED_MADE[0], module._Shared)
    assert narrow.num_qudits == 1 and str(narrow) == before
    assert again(narrow.__dict__, _body(3).__dict__, module._SHARED_MADE[0], module._Shared) and narrow.num_qudits == 3


def _counting():
    """Adds one to qudit 0 and measures it, so record k of the rounds in a row is k + 1 modulo 3."""
    circuit = Circuit(2, 3)
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    return circuit


def test_a_sum_put_in_place_of_the_circuit_has_every_round():
    circuit, records = _counting().copy(), 1
    for k in range(4):
        circuit = circuit + _counting() * (k + 1)
        records += k + 1
        assert Program(circuit).sample_measurements(1).tolist() == [[(i + 1) % 3 for i in range(records)]]
