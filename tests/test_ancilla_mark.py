"""The mark of from_stim's ancilla in a loop of `+=`, with edits of the list in between."""
import copy
import pickle
import random

import pytest

from sdim import Circuit, _ancilla
from sdim.stim_io import from_stim


def _text(circuit):
    return [(op.name, op.qudit_index, op.target_index, op.params) for op in circuit.operations], circuit.num_qudits


def _forget(circuit):
    """Has the uses of the ancilla counted anew at the next join."""
    if "_ancilla_uses" in circuit.__dict__:
        circuit._ancilla_uses = (circuit._ancilla_uses[0], None)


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
    for forget in (False, True):
        c = from_stim("M 0\nM(0.1) 0", q)
        c += from_stim("M 0", q)
        length = len(c.operations)
        edit(c)
        assert len(c.operations) == length
        if forget:
            _forget(c)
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
def test_as_a_circuit_whose_mark_is_always_counted(seed):
    """Joins, copies, products and edits at random.  The copies share the list that is noted with the mark."""
    rng, results = random.Random(seed), []
    kinds = rng.choice(([*range(8)], [0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 8, 8, 9]))       # with edits or almost without
    steps = [(rng.choice(kinds), rng.randrange(2 ** 30)) for _ in range(40)]
    for forget in (False, True):
        circuits = [from_stim("M 0\nM(0.1) 0", 2), from_stim("H 1", 2)]
        for kind, number in steps:
            draw = random.Random(number)
            k = draw.randrange(len(circuits))
            c = circuits[k]
            if forget:
                for each in circuits:
                    _forget(each)
            if kind < 3:
                c += from_stim(draw.choice(PIECES), 2)
            elif kind == 3 and len(circuits) < 4:
                circuits.append(c.copy())
            elif kind == 4 and _length(c) < 300:
                c *= draw.randrange(1, 3)
            elif kind == 5 and _length(c) < 300:
                c += draw.choice(circuits)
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
        results.append([(_text(c), c.__dict__.get("_ancilla"), c.__dict__.get("_ancilla_uses", (0,))[0]) for c in circuits])
    assert results[0] == results[1]


def _joined(c, pieces):
    for text in pieces:
        c += from_stim(text, 2)
    return c


@pytest.mark.parametrize("make", [
    lambda: from_stim("M(0.1) 0", 2), lambda: Circuit(1, 2),
    lambda: _joined(from_stim("M(0.1) 0", 2), ["M 0"]).copy(), lambda: _joined(from_stim("M(0.1) 0", 2), ["M 0"]) * 2,
    lambda: _joined(from_stim("M(0.1) 0", 2), ["M 0"]) + from_stim("M 0", 2)])
def test_a_list_that_nobody_has_read_needs_no_second_one(make, monkeypatch):
    c, counted, uses = make(), [], _ancilla.uses
    c = _joined(c, ["M(0.1) 0"] * 2)
    monkeypatch.setattr(_ancilla, "uses", lambda ops, *a: counted.append(len(ops)) or uses(ops, *a))
    for _ in range(5):
        c += from_stim("M(0.1) 0", 2)
        c.add_gate("H", 0)
        c.add_gates("X", [0, 0])
        c.add_gate("P", [0, 0])
        assert c._ancilla_uses[1][1] is None and c._unread
    assert max(counted) == 5 or c._ancilla_uses[0] == uses(_ancilla.list_of(c), 1, c.num_qudits, 2)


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


def test_a_read_during_the_join_is_known(monkeypatch):
    """As by a signal handler or another thread."""
    for k in range(6):
        c = from_stim("H 0\nM(0.1) 0", 2)
        c += from_stim("M(0.1) 0", 2)
        at, held, uses = [0], [], _ancilla.uses

        def read(ops, *rest):
            at[0] += 1
            if at[0] == k + 1:
                held.append(c.operations)
            return uses(ops, *rest)
        with monkeypatch.context() as patch:
            patch.setattr(_ancilla, "uses", read)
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
    counted, uses = [], _ancilla.uses
    monkeypatch.setattr(_ancilla, "uses", lambda ops, *a: counted.append(len(ops)) or uses(ops, *a))
    c, piece = from_stim("M(0.1) 0", 2) * 200, from_stim("M(0.1) 0", 2)
    c += piece
    counted.clear()
    for _ in range(20):
        c += piece
    assert max(counted) == len(piece.operations)
    c.operations.reverse()
    c += piece
    assert max(counted) >= 200 * len(piece.operations)


@pytest.mark.parametrize("copied", [copy.deepcopy, lambda c: pickle.loads(pickle.dumps(c))])
def test_the_noted_list_is_not_pickled(copied):
    c = from_stim("M(0.1) 0", 2)
    c.operations
    c += from_stim("M 0", 2)
    assert type(c._ancilla_uses[1][1]) is list
    made = copied(c)
    assert made._ancilla_uses == (c._ancilla_uses[0], len(c.operations))
    for each in (c, made):
        each += from_stim("M(0.1) 0", 2)
    assert _text(made) == _text(c) and made.num_qudits == 2


def test_a_join_without_memory_leaves_a_mark_that_is_counted_anew():
    """The noted list may have grown when the join itself did not."""
    c = from_stim("M(0.1) 0", 2)
    c.operations
    c += from_stim("M 0", 2)
    count, (length, held) = c._ancilla_uses
    held += from_stim("M 0", 2).operations
    assert not _ancilla.as_noted(c._ancilla_uses, c.operations, False) and length == len(c.operations)
    c += from_stim("M(0.1) 0", 2)
    assert c._ancilla_uses[0] == _ancilla.uses(c.operations, 1, 2, 2) and c.num_qudits == 2
