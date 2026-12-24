"""The mark of from_stim's ancilla in a loop of `+=`, with edits of the list in between."""
import copy
import pickle
import random

import pytest

from sdim import Circuit, Program, _ancilla
from sdim.stim_io import from_stim


def _text(circuit):
    return [(op.name, op.qudit_index, op.target_index, op.params) for op in circuit.operations], circuit.num_qudits


def _on_ancilla(circuit):
    ancilla = circuit.__dict__.get("_ancilla")
    return [op for op in circuit.operations if ancilla is not None and ancilla in (op.qudit_index, op.target_index)]


class _Book:
    """What acted on the ancilla of each circuit after its last join, and a mark taken off by hand where it changed."""

    def __init__(self, circuits):
        self.objects = {}
        for circuit in circuits:
            self.note(circuit)

    def note(self, circuit):
        self.objects[id(circuit)] = _on_ancilla(circuit)

    def holds(self, circuit):
        then, now = self.objects[id(circuit)], _on_ancilla(circuit)
        return len(then) == len(now) and all(a is b for a, b in zip(then, now))

    def check(self, circuit):
        if "_ancilla" in circuit.__dict__:
            if self.holds(circuit):
                circuit._ancilla_uses = (len(self.objects[id(circuit)]), None)
            else:
                _ancilla.unmark(circuit)

    def fresh(self, circuit):
        """The circuit, or one without a mark if its ancilla is data."""
        if "_ancilla" not in circuit.__dict__ or self.holds(circuit):
            return circuit
        return Circuit(circuit.num_qudits, circuit.dimension, [*circuit.operations])


def _length(circuit):
    """The number of operations, without the read of the list that a caller makes."""
    return len(_ancilla.list_of(circuit))


def _gate(circuit, name, qudit):
    other = Circuit(circuit.num_qudits, circuit.dimension)
    other.add_gate(name, qudit)
    return other.operations[0]


def _replace_middle(c):
    c.operations[len(c.operations) // 2] = _gate(c, "X", 1)


def _swap_ends(c):
    c.operations[0], c.operations[-1] = c.operations[-1], c.operations[0]


def _pop_and_add(c):
    c.operations.pop()
    c.add_gate("X", 1)


def _pop_first_and_add(c):
    del c.operations[0]
    c.add_gate("X", 1)


def _new_list(c):
    c.operations = [*c.operations[1:], _gate(c, "X", 1)]


EDITS = [_pop_and_add, _pop_first_and_add, _replace_middle, _swap_ends, _new_list]


@pytest.mark.parametrize("edit", EDITS)
@pytest.mark.parametrize("q", [2, 3])
def test_an_edit_of_the_same_length_is_seen(edit, q):
    made = []
    for told in (False, True):
        c = from_stim("M 0\nM(0.1) 0", q)
        c += from_stim("M 0", q)
        length = len(c.operations)
        book = _Book([c])
        edit(c)
        assert len(c.operations) == length
        if told:
            book.check(c)
        c += from_stim("M(0.1) 0", q)
        made.append(_text(c))
    assert made[0] == made[1]


def test_a_gate_after_a_pop_makes_the_qudit_data():
    c = from_stim("M 0\nM(0.1) 0", 2)
    c += from_stim("M 0", 2)
    c.operations.pop()
    c.add_gate("X", 1)
    c += from_stim("M(0.1) 0", 2)
    assert c.num_qudits == 3
    assert [op.name for op in c.operations if 1 in (op.qudit_index, op.target_index)] == ["RESET", "CNOT", "N1", "M", "X"]


PIECES = ("M(0.1) 0", "M 0", "H 0\nMPP X0*X1", "M 2", "M(0.2) 3\nX 1", "TICK")


@pytest.mark.parametrize("seed", range(200))
def test_as_a_circuit_that_is_told_of_each_edit(seed):
    """Joins, copies, products and edits at random.  The copies share the list that is noted with the mark."""
    rng, results = random.Random(seed), []
    kinds = rng.choice(([*range(8)], [0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 8, 8, 9]))       # with edits or almost without
    steps = [(rng.choice(kinds), rng.randrange(2 ** 30)) for _ in range(40)]
    for told in (False, True):
        circuits = [from_stim("M 0\nM(0.1) 0", 2), from_stim("H 1", 2)]
        book = _Book(circuits) if told else None
        for kind, number in steps:
            draw = random.Random(number)
            k = draw.randrange(len(circuits))
            c = circuits[k]
            if kind < 3 or kind == 5 and _length(c) < 300:
                other = from_stim(draw.choice(PIECES), 2) if kind < 3 else draw.choice(circuits)
                if told:
                    other = other if kind < 3 or other is c else book.fresh(other)
                    book.check(c)
                c += other
                if told:
                    book.note(c)
            elif kind == 3 and len(circuits) < 4:
                circuits.append(c.copy())
                if told:
                    book.objects[id(circuits[-1])] = book.objects[id(c)]
            elif kind == 4 and _length(c) < 300:
                if told:
                    book.check(c)
                c *= 2
                if told:
                    book.note(c)
            elif kind == 8:
                c.add_gate("X", draw.randrange(c.num_qudits))
            elif kind == 9 and draw.randrange(4):
                pass
            elif c.operations:
                at = draw.randrange(len(c.operations))
                if kind == 6:
                    del c.operations[at]
                    c.add_gate("X", draw.randrange(c.num_qudits))
                else:
                    c.operations[at] = draw.choice(c.operations)
        if told:
            for c in circuits:
                book.check(c)
        results.append([(_text(c), _ancilla.ancilla_of(c)) for c in circuits])
    assert results[0] == results[1]


def _joined(c, pieces):
    for text in pieces:
        c += from_stim(text, 2)
    return c


@pytest.mark.parametrize("make", [
    lambda: from_stim("M(0.1) 0", 2), lambda: Circuit(1, 2),
    lambda: _joined(from_stim("M(0.1) 0", 2), ["M 0"]).copy(), lambda: _joined(from_stim("M(0.1) 0", 2), ["M 0"]) * 2,
    lambda: _joined(from_stim("M(0.1) 0", 2), ["M 0"]) + from_stim("M 0", 2)])
def test_a_list_that_nobody_has_read_needs_no_second_one(make):
    c = _joined(make(), ["M(0.1) 0"] * 2)
    for _ in range(5):
        c += from_stim("M(0.1) 0", 2)
        c.add_gate("H", 0)
        c.add_gates("X", [0, 0])
        c.add_gate("P", [0, 0])
        assert c._ancilla_uses[1][1] is None and c._unread


READS = [lambda c: c.operations, lambda c: vars(type(c))["operations"].fget(c), lambda c: getattr(c, "operations")]


@pytest.mark.parametrize("read", READS)
@pytest.mark.parametrize("through", [lambda c: c, lambda c: c.copy(), lambda c: c + Circuit(2, 2), lambda c: c * 1])
def test_a_read_at_any_time_is_known(read, through):
    """Before the mark, after it, and in the circuit that a copy was made of."""
    for when in range(3):
        c, held = Circuit(2, 2), None
        c.add_gate("H", 0)
        for k in range(3):
            if k == when:
                held = read(c)
            c += from_stim("M(0.1) 0", 2) if k else from_stim("M 0\nM(0.1) 1", 2)
        assert held.pop(0).name == "H"            # not one on the ancilla, whose number is what counts
        held.append(_gate(c, "X", c._ancilla))
        made = through(c)
        width = made.num_qudits
        made += from_stim("M(0.1) 0\nM(0.1) 1", 2)
        assert made.num_qudits == width + 1


class _Named(Circuit):
    """A subclass, whose `operations` may be a property of its own."""
    reads = 0

    @property
    def operations(self):
        type(self).reads += 1
        return super().operations

    @operations.setter
    def operations(self, value):
        Circuit.operations.fset(self, value)


class _Plain(Circuit):
    pass


@pytest.mark.parametrize("kind", [_Plain, _Named])
def test_a_subclass(kind):
    c = kind(2, 2)
    c.add_gate("H", 0)
    assert [op.name for op in c.operations] == ["H"]
    c += from_stim("M(0.1) 0", 2)
    c += from_stim("M(0.1) 0", 2)
    assert c.num_qudits == 3 and _ancilla.ancilla_of(c) == 2
    c.operations.pop()
    c.add_gate("X", 2)
    c += from_stim("M(0.1) 0", 2)
    assert c.num_qudits == 4


def test_a_read_during_the_join_is_known(monkeypatch):
    """As by a signal handler or another thread."""
    for k in range(6):
        c = from_stim("H 0\nM(0.1) 0", 2)
        c += from_stim("M(0.1) 0", 2)
        at, held, uses = [0], [], _ancilla._acting

        def read(ops, *rest):
            at[0] += 1
            if at[0] == k + 1:
                held.append(c.operations)
            return uses(ops, *rest)
        with monkeypatch.context() as patch:
            patch.setattr(_ancilla, "_acting", read)
            c += from_stim("M(0.1) 0", 2)
        if held:
            held[0].pop(0)
            c.add_gate("X", 1)
            c += from_stim("M(0.1) 0", 2)
            assert c.num_qudits == 3


def test_a_circuit_without_the_slot():
    """One that object.__new__ has made, as pickle does."""
    c = object.__new__(Circuit)
    first = _joined(from_stim("M(0.1) 0", 2), ["M 0"])
    c.__dict__.update(first.__dict__)
    c *= 2
    c += from_stim("M 0", 2)
    assert c.num_qudits == 2 and c._ancilla_uses[0] == _ancilla.uses(c.operations, 1, 2, 2)


def test_copies_that_grow_apart():
    first = from_stim("M(0.1) 0", 2)
    first += from_stim("M 0", 2)
    second = first.copy()
    for c, text in ((first, "M(0.1) 0"), (second, "M(0.1) 0\nM 0"), (first, "M(0.1) 0"), (second, "H 0")):
        c += from_stim(text, 2)
    assert _text(first) == _text(from_stim("M(0.1) 0\nM 0\nM(0.1) 0\nM(0.1) 0", 2))
    assert _text(second) == _text(from_stim("M(0.1) 0\nM 0\nM(0.1) 0\nM 0\nH 0", 2))


def test_a_loop_of_joins_counts_only_what_is_added(monkeypatch):
    counted, uses = [], _ancilla._acting
    monkeypatch.setattr(_ancilla, "_acting", lambda ops, *a: counted.append(len(ops)) or uses(ops, *a))
    c, piece = from_stim("M(0.1) 0", 2) * 200, from_stim("M(0.1) 0", 2)
    c += piece
    counted.clear()
    for _ in range(20):
        c += piece
    assert max(counted) == len(piece.operations)
    assert c._unread
    c.operations.reverse()
    c += piece
    assert c.num_qudits == 3


@pytest.mark.parametrize("copied", [copy.deepcopy, lambda c: pickle.loads(pickle.dumps(c))])
def test_the_noted_list_is_not_pickled(copied):
    c = from_stim("M(0.1) 0", 2)
    c.operations
    c += from_stim("M 0", 2)
    assert type(c._ancilla_uses[1][1]) is list
    assert c.__getstate__()["_ancilla_uses"] == (c._ancilla_uses[0], len(c.operations))
    made = copied(c)
    assert made._ancilla_uses == (c._ancilla_uses[0], (len(c.operations), made.operations))
    for each in (c, made):
        each += from_stim("M(0.1) 0", 2)
    assert _text(made) == _text(c) and made.num_qudits == 2


def test_a_join_without_memory_leaves_a_mark_that_holds():
    """The noted list may have grown when the join itself did not."""
    c = from_stim("M(0.1) 0", 2)
    c.operations
    c += from_stim("M 0", 2)
    count, (length, held) = c._ancilla_uses
    held += from_stim("M(0.1) 0", 2).operations
    assert length == len(c.operations) and _ancilla.as_noted(c._ancilla_uses, c.operations, False)
    c += from_stim("M(0.1) 0", 2)
    assert c._ancilla_uses[0] == _ancilla.uses(c.operations, 1, 2, 2) and c.num_qudits == 2


def _exchange_last(c):
    c.operations.pop()
    c.add_gate("X", 1)


def _exchange_in_place(c):
    c.operations[-1] = _gate(c, "X", 1)


def _exchange_first(c):
    at = next(k for k, op in enumerate(c.operations) if op.qudit_index == 1)
    c.operations[at] = _gate(c, "X", 1)


def _exchange_order(c):
    at = [k for k, op in enumerate(c.operations) if 1 in (op.qudit_index, op.target_index)][:2]
    c.operations[at[0]], c.operations[at[1]] = c.operations[at[1]], c.operations[at[0]]


def _exchange_list(c):
    c.operations = [*c.operations[:-1], _gate(c, "X", 1)]


def _exchange_list_unread(c):
    c.operations = [*c.copy().operations[:-1], _gate(c, "X", 1)]


EXCHANGES = [_exchange_last, _exchange_in_place, _exchange_first, _exchange_order, _exchange_list, _exchange_list_unread]
PIECE = "M(0.1) 0"


def _iadd(c):
    c += from_stim(PIECE, 2)
    return c


def _imul(c):
    c *= 2
    return _iadd(c)


def _program(c):
    program = Program(c)
    program.append_circuit(from_stim(PIECE, 2))
    return program.circuits[0] + program.circuits[1]


NEXT = {
    "+=": _iadd, "*=": _imul, "+": lambda c: c + from_stim(PIECE, 2), "*": lambda c: _iadd(c * 2), "* 1": lambda c: _iadd(c * 1),
    "added to": lambda c: from_stim(PIECE, 2) + c, "copy": lambda c: _iadd(c.copy()), "two copies": lambda c: _iadd(c.copy().copy()),
    "copy *": lambda c: _iadd(c.copy() * 2), "copy.copy": lambda c: _iadd(copy.copy(c)), "deepcopy": lambda c: _iadd(copy.deepcopy(c)),
    "pickle": lambda c: _iadd(pickle.loads(pickle.dumps(c))), "pickle twice": lambda c: _iadd(
        pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(c))))),
    "+= twice": lambda c: _iadd(_iadd(c)), "plain": lambda c: _iadd(c + Circuit(1, 2)), "Program": _program}
STARTS = {
    "read": lambda: from_stim("H 0\nM 0\nM(0.1) 0", 2), "joined": lambda: _iadd(from_stim("H 0\nM(0.1) 0", 2)),
    "product": lambda: from_stim("H 0\nM(0.1) 0", 2) * 2, "copy": lambda: _iadd(from_stim("M(0.1) 0", 2)).copy(),
    "pickle": lambda: pickle.loads(pickle.dumps(from_stim("M(0.1) 0", 2)))}


@pytest.mark.parametrize("following", NEXT)
@pytest.mark.parametrize("exchange", EXCHANGES)
@pytest.mark.parametrize("start", STARTS)
def test_an_exchange_on_the_ancilla_makes_it_data(start, exchange, following):
    """One operation on the ancilla off and one of the caller's on, which leaves their number as it was."""
    c = STARTS[start]()
    exchange(c)
    plain = Circuit(2, 2, [*c.operations])      # where qudit 1 was data from the start
    assert _ancilla.uses(c.operations, 1, 2, 2) == c._ancilla_uses[0]
    made, want = NEXT[following](c), NEXT[following](plain)
    assert _text(made) == _text(want) and made.num_qudits == 3


@pytest.mark.parametrize("following", NEXT)
@pytest.mark.parametrize("start", STARTS)
def test_a_read_alone_keeps_the_ancilla(start, following):
    """And so does an exchange on another qudit."""
    made = []
    for edit in (lambda c: None, lambda c: c.operations, lambda c: c.operations.append(_gate(c, "H", 0))):
        c = STARTS[start]()
        edit(c)
        made.append(NEXT[following](c))
        assert made[-1].num_qudits == 2 and "_ancilla" in made[-1].__dict__
    assert _text(made[0]) == _text(made[1])


@pytest.mark.parametrize("exchange", EXCHANGES)
def test_to_stim_after_an_exchange(exchange):
    """The ancilla is written as a qubit of its own then."""
    from sdim.stim_io import to_stim
    c = from_stim("H 0\nM(0.1) 0", 2)
    exchange(c)
    assert to_stim(c) == to_stim(Circuit(2, 2, [*c.operations]))
