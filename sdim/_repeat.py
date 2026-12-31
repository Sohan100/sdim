"""
Loops of a circuit as objects, like Stim's `CircuitRepeatBlock`. Private for now.

A circuit keeps a `REPEAT` block of Stim text, `c * n` and an appended block as one stored body with a count
(see native/circuit-store.md). `walk` yields these loops without unrolling them, `CircuitRepeatBlock` is one
of them, and `append_repeat` adds one. Circuits of every dimension have them.

A circuit keeps its loops until its list of instructions is made, which reading `Circuit.operations` does.
From then on the circuit is that list, and `walk` yields its instructions one by one. So do the circuits that
share its instructions (`copy()`, `+`), for every loop but those that `c * n` and `c += b` made.
"""
from __future__ import annotations

import operator
import sys
from copy import deepcopy

import numpy as np

from . import _ancilla
from .circuit import (_LOOP_GATE, _MAX_ROWS, _OWN_LISTS, _OWN_VALUES, _ROW, _ROW_TYPE, _SHARED_ROUNDS, _AGAIN,
                      Circuit, CircuitInstruction, _OperationStore, _Shared)
from .program import _under_circuit


# The attribute of an instruction of a walk that acts on the ancilla of its circuit (see sdim._ancilla): the index of
# that qudit.  `append` reads it.
_MARK = "_ancilla"
# The attribute of an observable of Stim text: its index (see sdim._observable_sums). `==` of circuits does not read it.
_INDEX = "_stim_index"


def _same_value(a, b) -> bool:
    """a == b for parameter values, of which some are arrays."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if type(a) is dict and type(b) is dict:
        return a.keys() == b.keys() and all(_same_value(a[key], b[key]) for key in a)
    if type(a) in (list, tuple) and type(b) is type(a):
        return len(a) == len(b) and all(map(_same_value, a, b))
    return a is b or a == b


def _same_item(a, b) -> bool:
    """a == b for two items of a walk."""
    if type(a) is CircuitInstruction and type(b) is CircuitInstruction:
        x, y = a.__dict__, b.__dict__
        keys = x.keys() - {_MARK, _INDEX}
        return keys == y.keys() - {_MARK, _INDEX} and all(_same_value(x[key], y[key]) for key in keys)
    return a == b


# What cannot change in place.
_FIXED = (int, float, complex, str, bytes, bool, type(None))


def _own(value):
    """A copy of a parameter value, so that a change of one circuit's params does not reach another."""
    if type(value) in _FIXED:
        return value
    if type(value) is dict:
        return {key: _own(v) for key, v in value.items()}
    if type(value) is list:
        return [_own(v) for v in value]
    if type(value) is tuple:
        return tuple(_own(v) for v in value)
    return deepcopy(value)


def _copy_instruction(op) -> CircuitInstruction:
    made = object.__new__(type(op))
    made.__dict__.update(op.__dict__)
    made.params = _own(op.params)
    return made


def _private_params(view: _OperationStore) -> None:
    """Gives a store that only this module reads params and lists of its own."""
    view.params = [_own(value) for value in view.params]
    view.odd = {row: tuple(_own(x) if type(x) in (list, dict) else x for x in block)
                for row, block in view.odd.items()}


def _totals(store: _OperationStore) -> tuple:
    """(rows, records) of a store with its loops written out, which this does not do."""
    rows, records, ends = 0, 0, 0
    stack = []          # per open loop: its last row, its count, and the totals before it
    for row, (gate, _, end, times, _, body) in enumerate(_ROW.iter_unpack(bytes(store.rows))):
        if gate == _LOOP_GATE:
            stack.append((row + body, times, rows, records))
        else:
            block = store.odd.get(row)
            rows += 1
            if (gate if block is None else block[2]) in (14, 15):
                records += end - ends if block is None else len(block[0])
        ends = end
        while stack and row >= stack[-1][0]:
            _, times, rows_before, records_before = stack.pop()
            rows = rows_before + times * (rows - rows_before)
            records = records_before + times * (records - records_before)
    return rows, records


def _append_store(store: _OperationStore, source: _OperationStore, fields: dict, width: int, count) -> bool:
    """
    Appends the rows of `source`, as a loop of `count` rounds unless `count` is None, and raises
    fields["num_qudits"] to `width`, all in one step.  False, with no change, if the list of `store` is made.
    """
    def work(seen):
        if store.closed or store.made is not None:
            return False
        if store.pending:
            store._pack()
        tail = store._tail()
        at = len(tail.rows) >> 5
        size = len(source.rows) >> 5
        if len(store.rows) >> 5 >= _MAX_ROWS - size:
            raise OverflowError("a circuit holds at most 2**31 - 1 add_gate calls and loops")
        if count is not None:
            end = _ROW.unpack_from(tail.rows, 32 * at - 32)[2] if at else 0
            tail.folded = True
            tail._extend("rows", 32 * at, _ROW.pack(_LOOP_GATE, 0, end, count, 0, size))
        tail._put_calls(source, None)
        wide = max(fields["num_qudits"], width)
        return True if store._take_behind(tail, fields=fields, wide=wide) else _AGAIN
    return store._change(work)


def _tuple_of(op) -> tuple:
    """The tuple that a store keeps for one instruction (see _OperationStore.blocks)."""
    q, t = op.qudit_index, op.target_index
    return ([q] if q is not None else (None,), None if t is None else [t], op.gate_id,
            (q is not None) | (t is not None) << 1,
            {} if op.params is None else _own(op.params), op.gate_data, op.gate_name, op.name)


def _put(store: _OperationStore, op, fields: dict, width: int) -> bool:
    """Appends one instruction, an observable with its index, as _append_store does."""
    index = op.__dict__.get(_INDEX)
    if index is None:
        store.append(_tuple_of(op))
        fields["num_qudits"] = width
        return True
    line = _OperationStore()
    line.append(_tuple_of(op))
    line._packed()
    line._number({0: index + 1})
    return _append_store(store, line, fields, width, None)


def _fill(circuit: Circuit, items) -> None:
    """Appends instructions and blocks to a circuit whose list is not made."""
    store = circuit.__dict__["operations"]
    for item in items:
        if type(item) is CircuitRepeatBlock:
            body = item._body
            _append_store(store, _snapshot(body), circuit.__dict__, body.num_qudits, item.repeat_count)
        else:
            _put(store, item, circuit.__dict__, circuit.num_qudits)


def _holds_list(value) -> bool:
    """Whether a slot of params (see _OperationStore.params) is a list or array, or has one among its values."""
    if type(value) is dict:
        value = tuple(value.values())
    return any(isinstance(x, (list, np.ndarray)) for x in (value if type(value) is tuple else (value,)))


def _give_own_lists(view: _OperationStore) -> None:
    """
    Has each gate of a store that will be the body of a loop get its own copy of the lists in its params
    (kind bit _OWN_LISTS), so that the rounds do not share a prob_dist.  An odd row says so in its tuple.
    """
    slots = [slot for slot, value in enumerate(view.params) if _holds_list(value)]
    if slots:
        rows = np.frombuffer(bytes(view.rows), dtype=_ROW_TYPE).copy()
        calls = (rows["gate"] != _LOOP_GATE) & np.isin(rows["param"], slots)
        rows["kind"][calls] |= _OWN_VALUES | _OWN_LISTS
        view.rows = bytearray(rows.tobytes())
    for row, block in view.odd.items():
        if _holds_list(block[4]):
            view.odd[row] = (*block[:3], block[3] | _OWN_VALUES | _OWN_LISTS, *block[4:])


def _snapshot(private: Circuit) -> _OperationStore:
    """The rows of a private body with their loops, with params of their own, to be repeated."""
    view = private.__dict__["operations"].folded_store()
    _private_params(view)
    _give_own_lists(view)
    return view


def _hold(circuit: Circuit, store: _OperationStore) -> None:
    """Gives an empty circuit of this module a store that no other code has, without copying it."""
    _private_params(store)
    circuit.__dict__["operations"] = store
    circuit._run_lock = store.lock


def _new_circuit(num_qudits: int, dimension: int, gate_data) -> Circuit:
    return Circuit(num_qudits, dimension, None, gate_data)


def _copy_circuit(circuit: Circuit) -> Circuit:
    """A circuit with the same instructions and loops and nothing in common with `circuit`."""
    return _under_circuit(circuit, _copy_locked, circuit)


def _copy_locked(circuit):
    source = circuit.__dict__.get("operations")
    made = _new_circuit(circuit.num_qudits, circuit.dimension, circuit.gate_data)
    if type(source) is _OperationStore and not source.closed and not (source.nodes and source.exposed()):
        view = source.folded_store()
        _private_params(view)
        _append_store(made.__dict__["operations"], view, made.__dict__, circuit.num_qudits, None)
    else:
        _fill(made, _walk(circuit))
    index = _mark_of(circuit)
    if index is not None:
        made.__dict__.update(_ancilla=index, _ancilla_uses=(circuit._ancilla_uses[0], None))
    return made


def _same_items(a: list, b: list) -> bool:
    return len(a) == len(b) and all(map(_same_item, a, b))


class CircuitRepeatBlock:
    """
    A loop of a circuit: `body` run `repeat_count` times, as Stim's `CircuitRepeatBlock`.

    The block holds a copy of the body, loops included. It never changes.

    Args:
        repeat_count (int): The number of rounds, at least 1 and less than 2**63.
        body (Circuit): The circuit of one round.
        tag (str): A tag, as of Stim's `REPEAT[tag]`. A circuit has no place for it yet (see `append_repeat`).
    """
    __slots__ = ("_count", "_body", "_tag")
    name = "REPEAT"

    def __init__(self, repeat_count: int, body: Circuit, tag: str = "") -> None:
        if isinstance(repeat_count, bool):
            raise TypeError("repeat_count must be an integer, not a bool")
        count = operator.index(repeat_count)
        if not 1 <= count <= sys.maxsize:
            raise ValueError(f"a block repeats at least once and less than 2**63 times, not {count}")
        if not isinstance(body, Circuit):
            raise TypeError(f"the body of a block is a Circuit, not {type(body).__name__}")
        if not isinstance(tag, str):
            raise TypeError(f"a tag is a str, not {type(tag).__name__}")
        self._count, self._body, self._tag = count, _copy_circuit(body), tag

    @classmethod
    def _holding(cls, count: int, body: Circuit, tag: str = "") -> CircuitRepeatBlock:
        """A block of a body that no other code has, which is not copied."""
        block = object.__new__(cls)
        block._count, block._body, block._tag = count, body, tag
        return block

    @property
    def repeat_count(self) -> int:
        return self._count

    @property
    def tag(self) -> str:
        return self._tag

    def body_copy(self) -> Circuit:
        """A new circuit of one round, with the loops inside it."""
        return _copy_circuit(self._body)

    @property
    def num_measurements(self) -> int:
        """The number of measurement records of all rounds together."""
        return self._count * _totals(self._body.__dict__["operations"].folded_store())[1]

    def _items(self) -> list:
        return list(_walk(self._body))

    def __eq__(self, other):
        if type(other) is not CircuitRepeatBlock:
            return NotImplemented
        a, b = self._body, other._body
        return ((self._count, self._tag, a.num_qudits, a.dimension)
                == (other._count, other._tag, b.num_qudits, b.dimension) and _same_items(self._items(), other._items()))

    __hash__ = None

    def __repr__(self) -> str:
        body = ", ".join(repr(item) if type(item) is CircuitRepeatBlock else _short(item) for item in self._items())
        return (f"CircuitRepeatBlock(repeat_count={self._count}, num_qudits={self._body.num_qudits}, "
                f"dimension={self._body.dimension}, body=[{body}], tag={self._tag!r})")

    def __reduce__(self):
        # The body as its items: pickling the circuit would make its list, which writes the loops out.
        body = self._body
        return _rebuild, (self._count, body.num_qudits, body.dimension, self._items(), self._tag,
                          {name: body.__dict__[name] for name in ("_ancilla", "_ancilla_uses") if name in body.__dict__})


def _rebuild(count, num_qudits, dimension, items, tag, marks) -> CircuitRepeatBlock:
    body = _new_circuit(num_qudits, dimension, None)
    _fill(body, items)
    body.__dict__.update(marks)
    return CircuitRepeatBlock._holding(count, body, tag)


def _short(op) -> str:
    """An instruction on one line, for the repr of a block."""
    words = [op.name, *(str(q) for q in (op.qudit_index, op.target_index) if q is not None)]
    if op.params:
        words.append(repr(op.params))
    return " ".join(words)


class _Walk:
    """What the blocks of one circuit have in common."""

    def __init__(self, circuit, ancilla):
        self.num_qudits, self.dimension, self.gate_data = circuit.num_qudits, circuit.dimension, circuit.gate_data
        self.ancilla = ancilla

    def marked(self, op: CircuitInstruction) -> CircuitInstruction:
        """`op`, a copy that the walk yields, with its mark if it acts on the ancilla."""
        if self.ancilla is not None and _ancilla.uses((op,), self.ancilla, self.num_qudits, self.dimension):
            op.__dict__[_MARK] = self.ancilla
        return op

    def block(self, count: int, fill) -> CircuitRepeatBlock:
        """A block of the body that `fill` puts in a new circuit."""
        body = _new_circuit(self.num_qudits, self.dimension, self.gate_data)
        fill(body)
        if self.ancilla is not None:
            # A body that measures through the ancilla has its mark, so that it can move when it is joined.
            uses = _uses_of(body, self.ancilla)
            if uses:
                body._ancilla, body._ancilla_uses = self.ancilla, (uses, None)
        return CircuitRepeatBlock._holding(count, body)

    def rows(self, view: _OperationStore, start: int, stop: int):
        """The instructions and blocks of the rows start to stop of a store that no later change reaches."""
        at = start
        while at < stop:
            gate, _, _, times, kind, size = _ROW.unpack_from(view.rows, 32 * at)
            if gate == _LOOP_GATE:
                after = at + 1 + size
                if times == 1 and kind & _SHARED_ROUNDS:
                    # Around a circuit that was joined to others (see _OperationStore._put): no loop of the circuit.
                    yield from self.rows(view, at + 1, after)
                elif times:
                    def fill(body, at=at + 1, after=after):
                        _hold(body, view._slice(at, after))
                    yield self.block(times, fill)
                at = after
                continue
            after = at + 1
            while after < stop and after - at < 256 and _ROW.unpack_from(view.rows, 32 * after)[0] != _LOOP_GATE:
                after += 1
            part = view._slice(at, after)
            _private_params(part)
            yield from map(self.marked, part.instructions())
            at = after

    def nodes(self, nodes):
        """
        The same for the nodes of a store (see _OperationStore.nodes), for one whose instructions another
        circuit has made: these are the objects the circuit shares, and may have been changed.
        """
        for node in nodes:
            if type(node) is _Shared:
                store = node.store
                if node.made is None and store is not None:
                    view = store.folded_store()
                    yield from self.rows(view, 0, len(view.rows) >> 5)
                else:
                    for op in node.instructions():
                        yield self.marked(_copy_instruction(op))
            else:
                children, times = node
                yield self.block(times, lambda body, children=children: _fill(body, self.nodes(children)))


def _uses_of(circuit: Circuit, index: int) -> int:
    """How many operations of a circuit act on qudit `index`, which leaves its loops."""
    if index >= circuit.num_qudits:
        return 0            # sdim._ancilla.uses would count a qudit from the end
    store = circuit.__dict__.get("operations")
    if type(store) is _OperationStore and not store.closed and not (store.nodes and store.exposed()):
        count = _ancilla._uses_in_rows(circuit, index)
        if count is not None:
            return count
    return _uses_in_items(_walk(circuit, mark=False), index, circuit.num_qudits, circuit.dimension)


def _uses_in_items(items, index: int, num_qudits: int, q: int) -> int:
    count = 0
    for item in items:
        if type(item) is CircuitRepeatBlock:
            count += item.repeat_count * _uses_in_items(_walk(item._body, mark=False), index, num_qudits, q)
        else:
            count += _ancilla.uses((item,), index, num_qudits, q)
    return count


def _mark_of(circuit: Circuit):
    """The ancilla of a circuit, or None if it has none or other operations act on that qudit."""
    index = circuit.__dict__.get("_ancilla")
    if index is None:
        return None
    if type(circuit.__dict__.get("operations")) is not _OperationStore:
        return _ancilla.ancilla_of(circuit)     # the same instructions as when the mark was set
    if _uses_of(circuit, index) != circuit._ancilla_uses[0]:
        return None
    return index


def _walk(circuit: Circuit, mark: bool = True):
    # All that a later change in place can reach is copied here, before the first item is asked for.
    return _under_circuit(circuit, _walk_locked, circuit, mark)


def _walk_locked(circuit, mark):
    walker = _Walk(circuit, _mark_of(circuit) if mark else None)
    source = circuit.__dict__.get("operations")
    if type(source) is _OperationStore and not source.closed:
        view = source.folded_store()
        _private_params(view)
        if not (source.nodes and source.exposed()):
            return walker.rows(view, 0, len(view.rows) >> 5)
        # The instructions that are shared can change at any time, so their items are made now.
        return iter([*walker.nodes(tuple(view.nodes)), *walker.rows(view, view.covered, len(view.rows) >> 5)])
    return iter([walker.marked(_copy_instruction(op)) for op in _ancilla.list_of(circuit)])


def walk(circuit: Circuit):
    """
    The `CircuitInstruction`s and `CircuitRepeatBlock`s of a circuit, in order, without unrolling its loops.

    It yields copies: changing one leaves the circuit as it is. Its loops are those the circuit still keeps,
    and written out it is `circuit.operations`, item by item.

    Reading `circuit.operations` ends the loops of the circuit: it is that list from then on. It also ends
    them for a circuit that shares the instructions (`copy()`, `+`), except the loops of `c * n` and
    `c += b`, so `copy()` does not keep the loops of Stim text or of appended blocks. `copy.copy` reads
    the list immediately so both circuits can edit it. `repr`, `==`, `copy()`, `+`, `*`, `without_noise`,
    `to_stim` and `write_circuit` leave the loops intact. Sampling, error models,
    `pickle` and `copy.deepcopy` leave them for a circuit of many operations and read the list of a small one;
    without the extension sampling and error models read the list of every circuit. To keep the loops, take
    `CircuitRepeatBlock(1, circuit)` first: the block holds a copy that shares nothing, and `body_copy()`
    gives the circuit back with its loops.
    """
    if not isinstance(circuit, Circuit):
        raise TypeError(f"walk takes a Circuit, not {type(circuit).__name__}")
    return _walk(circuit)


def _unrolled(block: CircuitRepeatBlock) -> list:
    """One round of a block as instructions."""
    out = []
    for item in block._items():
        if type(item) is CircuitRepeatBlock:
            for _ in range(item.repeat_count):
                out += _unrolled(item)
        else:
            item.__dict__.pop(_MARK, None)
            out.append(item)
    return out


def _renamed(items, num_qudits: int, ancilla: int, place: int, width, wide: int) -> list:
    """
    The items with the gates on qudit `ancilla` moved to `place`, as `+=` moves them (see sdim._ancilla._moved), in
    bodies of `wide` qudits.
    """
    out = []
    for item in items:
        if type(item) is not CircuitRepeatBlock:
            out.append(_ancilla._moved((item,), ancilla, place, width).get(0, item))
            continue
        old = item._body
        body = _new_circuit(wide, old.dimension, old.gate_data)
        _fill(body, _renamed(_walk(old, mark=False), old.num_qudits, ancilla, place, width, wide))
        if old.__dict__.get("_ancilla") is not None:
            body._ancilla = place if old._ancilla == ancilla else old._ancilla
            body._ancilla_uses = old._ancilla_uses
        out.append(CircuitRepeatBlock._holding(item.repeat_count, body, item.tag))
    return out


# The last circuit whose mark `append` has found to hold: (its _ancilla_uses, the id of its store, what the store held).
# While the three are the same, only `append` has added to it, so that appending a walk does not read it at each item.
# The version of a store is not enough for what it held: the C++ append of add_gate adds a row without raising it.
_HELD = (None, None, None)


def _noted(circuit: Circuit) -> bool:
    """Whether the mark of `circuit` is as `append` left it."""
    uses, at, held = _HELD
    store = circuit.__dict__.get("operations")
    return (type(store) is _OperationStore and uses is not None and uses is circuit.__dict__.get("_ancilla_uses")
            and at == id(store) and held == (store.version, len(store.rows), len(store.pending)))


def _note(circuit: Circuit) -> None:
    global _HELD
    store = circuit.__dict__.get("operations")
    if type(store) is _OperationStore:
        _HELD = (circuit.__dict__.get("_ancilla_uses"), id(store), (store.version, len(store.rows), len(store.pending)))


def _held_mark(circuit: Circuit):
    """
    `_mark_of` of a circuit that is being appended to.  Where its list is made, a circuit whose length is still the one
    noted with its mark is not read again, as for `+=` (see sdim._ancilla.ancilla_of).
    """
    if type(circuit.__dict__.get("operations")) is _OperationStore:
        return circuit._ancilla if _noted(circuit) else _mark_of(circuit)
    return _ancilla.ancilla_of(circuit, grown=True)


def _join_ancilla(circuit: Circuit, item, width: int, theirs, uses: int):
    """
    Where the ancilla goes when `item` is appended to `circuit`, as with `+=`: (item, num_qudits, marks), moving the
    gates of `circuit` in place if its own ancilla has to move.  `theirs` is the ancilla of the item, which `uses` of
    its operations act on, and `width` its number of qudits.  A qudit is free for an ancilla where no other gate acts
    on it, so that the items of a walk appended one by one to a new circuit give the circuit that was walked.
    """
    q, fields = circuit.dimension, circuit.__dict__
    mine, wide = fields.get("_ancilla"), max(circuit.num_qudits, width)
    if mine is None and theirs is None:
        return item, wide, {}

    def in_item(index):
        return _uses_in_items((item,), index, wide, q)

    # A gate of the caller's own on the ancilla makes the qudit data, as add_gate does.
    if theirs is None and (type(item) is not CircuitRepeatBlock or not in_item(mine)):
        return item, wide, {}
    if mine is not None:
        mine = _held_mark(circuit)              # None where a gate of the caller's has made the qudit data
    if theirs is None and mine is None:
        return item, wide, {}
    # A negative index counts from the end, so in a wider circuit it can be another qudit, the ancilla's too.
    same, narrow = theirs == mine, wide == circuit.num_qudits
    if same and narrow and wide == width:
        return item, wide, {"_ancilla": mine, "_ancilla_uses": (circuit._ancilla_uses[0] + uses, None)}
    index = max(x for x in (mine, theirs) if x is not None)
    if mine == index and narrow:
        free = True
    else:
        there = _uses_of(circuit, index) if narrow else _uses_in_items(_walk(circuit, mark=False), index, wide, q)
        free = there == (circuit._ancilla_uses[0] if mine == index else 0)
    if free and not (theirs == index and wide == width):
        free = in_item(index) == (uses if theirs == index else 0)
    total = None
    if not free:
        index = total = wide
        wide += 1
    count = uses
    if mine is not None:
        count += circuit._ancilla_uses[0]
    # On a new qudit the gates of both sides keep their qudits: a negative index is first counted among the others.
    if total is not None or mine not in (None, index):
        operations = _ancilla.list_of(circuit)
        for at, op in _ancilla._moved(operations, mine, index, total).items():
            operations[at] = op
    if total is not None or theirs not in (None, index):
        item, = _renamed((item,), width, theirs, index, total, wide)
    return item, wide, {"_ancilla": index, "_ancilla_uses": (count, None)}


def append(circuit: Circuit, item) -> None:
    """
    Appends one item of a walk, a `CircuitInstruction` or a `CircuitRepeatBlock`, to a circuit, so that

        for item in walk(circuit): append(new, item)

    gives the same circuit: instructions, loops and the ancilla of a circuit read from Stim text. A block stays one
    loop, and a circuit whose list has been made already gets the rounds written into it. Every round has
    instructions of its own there, and whether the qudits of one `add_gate` call of the body share their params
    dict depends on how the body was built. A record rec[-k] of a body may reach back before the loop, as in Stim.

    An ancilla moves as with `+=` where the qudit is used otherwise. A block that does not act on the qudit
    leaves it there, also where `+=` moves it because the other circuit is only wider: every block of a walk is
    as wide as its circuit. Moving the ancilla that `circuit` itself has
    writes its loops out, as `+=` does. An instruction without a mark, such as one of a circuit that uses the
    qudit as data, moves nothing: the qudit is data from then on, as after `add_gate`. So appending the items of
    another circuit's walk is not always `+=`.

    A block with a tag is refused, although Stim takes a tag on REPEAT: the row of a loop in the circuit's
    store has no field for it (see native/circuit-store.md), so it would be lost without a word.

    Raises:
        TypeError: If the arguments are not a Circuit and an item of a walk.
        ValueError: For a body of another dimension and a block with a tag.
        OverflowError: If the list has been made and the rounds would be more than 2**31 - 1 instructions.
    """
    if not isinstance(circuit, Circuit) or not isinstance(item, (CircuitInstruction, CircuitRepeatBlock)):
        raise TypeError("append takes a Circuit and a CircuitInstruction or CircuitRepeatBlock")
    if type(item) is CircuitRepeatBlock:
        body = item._body
        if body.dimension != circuit.dimension:
            raise ValueError(f"a block of dimension {body.dimension} does not fit a circuit of dimension "
                             f"{circuit.dimension}")
        if item.tag:
            raise ValueError("a circuit has no place for the tag of a loop yet")
        return _under_circuit(circuit, _append_loop, circuit, item, body)
    theirs = item.__dict__.get(_MARK)
    _under_circuit(circuit, _append_instruction, circuit, item, theirs)


def _append_loop(circuit, item, body):
    theirs = _mark_of(body)
    uses = 0 if theirs is None else item.repeat_count * body._ancilla_uses[0]
    held = _noted(circuit)          # a block that uses the qudit gives new marks
    item, wide, marks = _join_ancilla(circuit, item, body.num_qudits, theirs, uses)
    _append_block(circuit, item, wide, marks, held)


def _append_instruction(circuit, item, theirs):
    width = 1 + max((x for x in (item.qudit_index, item.target_index) if x is not None), default=0)
    item = _copy_instruction(item)
    item.__dict__.pop(_MARK, None)
    held = _noted(circuit)
    item, wide, marks = _join_ancilla(circuit, item, width, theirs, int(theirs is not None))
    if held and not marks:
        held = not _ancilla.uses((item,), circuit._ancilla, wide, circuit.dimension)
    store = circuit.__dict__.get("operations")
    if type(store) is _OperationStore and _put(store, item, circuit.__dict__, wide):
        _set_marks(circuit, marks, held)
    else:
        _extend_list(circuit, [item], wide, marks)


def _set_marks(circuit: Circuit, marks: dict, held: bool) -> None:
    """
    Writes the mark after an append to a circuit whose list is not made. `held` says that the mark held before, and
    that what was appended does not act on its qudit.
    """
    if marks:
        circuit.__dict__.update(marks)
    if marks or held:
        _note(circuit)


def _extend_list(circuit: Circuit, more: list, wide: int, marks: dict) -> None:
    """Appends instructions to a circuit whose list is made, and notes the same objects with its mark, as `+=` does."""
    operations = _ancilla.list_of(circuit)
    if marks:
        length = len(operations) + len(more)
        noted = None if _ancilla.is_unread(circuit) else [*operations, *more]
        marks["_ancilla_uses"] = (marks["_ancilla_uses"][0], (length, noted))
    # The instructions and the mark in one line, so that nothing comes between them.
    operations += more; circuit.num_qudits = wide; circuit.__dict__.update(marks)      # noqa: E702


def _append_block(circuit: Circuit, block: CircuitRepeatBlock, wide: int, marks: dict, held: bool) -> None:
    body = block._body
    source = _snapshot(body)
    store = circuit.__dict__.get("operations")
    if type(store) is _OperationStore and _append_store(store, source, circuit.__dict__, wide, block.repeat_count):
        _set_marks(circuit, marks, held)
        return
    rows = _totals(source)[0]
    if rows and block.repeat_count > _MAX_ROWS // rows:
        raise OverflowError("the rounds of the block are too many to write into the list of instructions")
    made = []
    if rows:
        for _ in range(block.repeat_count):
            made += _unrolled(block)
    _extend_list(circuit, made, max(circuit.num_qudits, wide), marks)


def append_repeat(circuit: Circuit, block: CircuitRepeatBlock) -> None:
    """`append` of a block."""
    if type(block) is not CircuitRepeatBlock:
        raise TypeError("append_repeat takes a Circuit and a CircuitRepeatBlock")
    append(circuit, block)


def _store_of_list(ops: list, gate_data) -> _OperationStore:
    """
    The rows of a list of instructions. Instructions that share their params dict share it in the rows too, also where others
    stand between them, and so they do in each round of a loop of these rows once it is written out. They get `gate_data`.
    """
    calls, slots, dicts, last = [], [], [], None
    known: dict[int, int] = {}
    for op in ops:
        params = {} if op.params is None else op.params
        q, t = op.qudit_index, op.target_index
        slot = known.setdefault(id(params), len(dicts))
        if slot == len(dicts):
            dicts.append(params)        # which also keeps the id from being used again
        key = (slot, op.gate_id, op.name, op.gate_name, q is None, t is None)
        if key == last and q is not None:
            calls[-1][0].append(q)
            if t is not None:
                calls[-1][1].append(t)
            continue
        last = key
        slots.append(slot)
        calls.append(([q] if q is not None else (None,), None if t is None else [t], op.gate_id,
                      (q is not None) | (t is not None) << 1, params, gate_data, op.gate_name, op.name))
    store = _OperationStore()
    for call in calls:
        store.append(call)
    store._packed()
    if store.odd:
        return store        # rows that are kept as tuples have the dicts themselves
    rows = np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE).copy()
    slots = np.array(slots, dtype=np.int64)
    texts = rows["param"] <= -2         # sums over records, which are numbers here
    rows["param"] = np.where(texts, rows["param"], slots)
    # The head of a row says which params are not in a dict, which is none of them now.
    rows["head"] = np.where(texts, rows["head"], np.array([store._head(call) for call in calls], dtype=np.int64))
    store.rows, store.params = bytearray(rows.tobytes()), dicts
    return store


def of_lists(num_qudits: int, dimension: int, parts: list) -> Circuit | None:
    """
    The circuit of `parts`, pairs (count, items), where the items are instructions or such pairs again, with a loop for each
    part whose count is above 1. Written out it is the list that has every part `count` times, each round with params of its own
    and what is shared inside a round shared as in the items. No other code may have the instructions, which are of circuits with
    the gate data of every new circuit. None if a round has lists or
    arrays among its params, whose gates would not share their params.
    """
    circuit = _new_circuit(num_qudits, dimension, None)
    store = _store_of_parts(circuit, parts)
    if store is None:
        return None
    _append_store(circuit.__dict__["operations"], store, circuit.__dict__, num_qudits, None)
    return circuit


def _store_of_parts(circuit: Circuit, parts: list) -> _OperationStore | None:
    out = _OperationStore()
    fields = {"num_qudits": circuit.num_qudits}
    for count, items in parts:
        if not items or not count:
            continue
        store = _store_of_parts(circuit, items) if type(items[0]) is tuple else _store_of_list(items, circuit.gate_data)
        if store is None or count > 1 and (any(map(_holds_list, store.params)) or store.odd):
            return None
        _append_store(out, store, fields, circuit.num_qudits, None if count == 1 else count)
    return out.folded_store()


# For Circuit.__repr__ of a circuit with loops, which shows its instructions without making its list.

def _written_out(items: list) -> list:
    """The instructions of items, those of a block's body listed once per round as the same objects."""
    out = []
    for item in items:
        if type(item) is CircuitRepeatBlock:
            out += _written_out(item._items()) * item.repeat_count
        else:
            out.append(item)
    return out


def _listed(circuit: Circuit) -> Circuit:
    """A circuit that shows what `circuit`, one with loops, does, with a list."""
    return Circuit(circuit.num_qudits, circuit.dimension, _written_out(list(_walk(circuit))), circuit.gate_data)
