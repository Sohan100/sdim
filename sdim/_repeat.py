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

from . import _ancilla
from ._magic_tools import _NOISE, without_noise
from .circuit import (_LOOP_GATE, _MAX_ROWS, _ROW, _SHARED_ROUNDS, _AGAIN, Circuit, CircuitInstruction,
                      _OperationStore, _Shared, _has_loops)
from .program import _circuit_lock


def _own(value):
    """A copy of a parameter value, so that a change of one circuit's params does not reach another."""
    if type(value) is dict:
        return {key: _own(v) for key, v in value.items()}
    if type(value) is list:
        return [_own(v) for v in value]
    if type(value) is tuple:
        return tuple(_own(v) for v in value)
    return value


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


def _fill(circuit: Circuit, items) -> None:
    """Appends instructions and blocks to a circuit whose list is not made."""
    store = circuit.__dict__["operations"]
    for item in items:
        if type(item) is CircuitRepeatBlock:
            body = item._body
            _append_store(store, _snapshot(body), circuit.__dict__, body.num_qudits, item.repeat_count)
        else:
            store.append(_tuple_of(item))


def _snapshot(private: Circuit) -> _OperationStore:
    """The rows of a private body with their loops, with params of their own."""
    view = private.__dict__["operations"].folded_store()
    _private_params(view)
    return view


def _new_circuit(num_qudits: int, dimension: int, gate_data) -> Circuit:
    return Circuit(num_qudits, dimension, None, gate_data)


def _copy_circuit(circuit: Circuit) -> Circuit:
    """A circuit with the same instructions and loops and nothing in common with `circuit`."""
    with _circuit_lock(circuit):
        source = circuit.__dict__.get("operations")
        made = _new_circuit(circuit.num_qudits, circuit.dimension, circuit.gate_data)
        if type(source) is _OperationStore and not source.closed and not (source.nodes and source.exposed()):
            view = source.folded_store()
            _private_params(view)
            _append_store(made.__dict__["operations"], view, made.__dict__, circuit.num_qudits, None)
        else:
            _fill(made, _walk(circuit))
        for name in ("_ancilla", "_ancilla_uses"):
            if name in circuit.__dict__:
                made.__dict__[name] = circuit.__dict__[name]
    return made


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
                == (other._count, other._tag, b.num_qudits, b.dimension) and self._items() == other._items())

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

    def __init__(self, circuit):
        self.num_qudits, self.dimension, self.gate_data = circuit.num_qudits, circuit.dimension, circuit.gate_data
        self.ancilla = circuit.__dict__.get("_ancilla")

    def block(self, count: int, fill) -> CircuitRepeatBlock:
        """A block of the body that `fill` puts in a new circuit."""
        body = _new_circuit(self.num_qudits, self.dimension, self.gate_data)
        fill(body)
        if self.ancilla is not None:
            # A body that measures through the ancilla has its mark, so that it can move when it is joined.
            uses = _ancilla._uses_in_rows(body, self.ancilla)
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
                        part = view._slice(at, after)
                        _private_params(part)
                        _append_store(body.__dict__["operations"], part, body.__dict__, self.num_qudits, None)
                    yield self.block(times, fill)
                at = after
                continue
            after = at + 1
            while after < stop and after - at < 256 and _ROW.unpack_from(view.rows, 32 * after)[0] != _LOOP_GATE:
                after += 1
            part = view._slice(at, after)
            _private_params(part)
            yield from part.instructions()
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
                        yield _copy_instruction(op)
            else:
                children, times = node
                yield self.block(times, lambda body, children=children: _fill(body, self.nodes(children)))


def _walk(circuit: Circuit):
    with _circuit_lock(circuit):
        source = circuit.__dict__.get("operations")
        walker = _Walk(circuit)
        if type(source) is _OperationStore and not source.closed:
            view = source.folded_store()
            if not (source.nodes and source.exposed()):
                return walker.rows(view, 0, len(view.rows) >> 5)

            def shared(nodes=tuple(view.nodes), covered=view.covered):
                yield from walker.nodes(nodes)
                yield from walker.rows(view, covered, len(view.rows) >> 5)
            return shared()
        return map(_copy_instruction, list(circuit.operations))


def walk(circuit: Circuit):
    """
    The `CircuitInstruction`s and `CircuitRepeatBlock`s of a circuit, in order, without unrolling its loops.

    It yields copies: changing one leaves the circuit as it is. Its loops are those the circuit still keeps,
    and written out it is `circuit.operations`, item by item.

    Reading `circuit.operations` ends the loops of the circuit: it is that list from then on. It also ends
    them for a circuit that shares the instructions (`copy()`, `+`), except the loops of `c * n` and
    `c += b`, so `copy()` does not keep the loops of Stim text or of appended blocks. `repr`, `==`, `copy()`,
    `+`, `*`, `without_noise`, sampling and error models leave them. `pickle`, `copy.copy`, `copy.deepcopy`,
    `to_stim` and `write_circuit` read the list. To keep the loops through any of these, take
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
            out.append(item)
    return out


def _ancilla_marks(circuit: Circuit, block: CircuitRepeatBlock):
    """
    The mark of the ancilla (see sdim._ancilla) that `circuit` has with the block appended, or None.  An
    ancilla of the one that is a data qudit of the other is refused.
    """
    body = block._body
    mine, theirs = circuit.__dict__.get("_ancilla"), body.__dict__.get("_ancilla")
    if mine is None and theirs is None:
        return None
    refused = ValueError("the ancilla of one circuit is a data qudit of the other; join them with += instead")
    if mine is not None and theirs is not None and mine != theirs:
        raise refused
    index = theirs if mine is None else mine
    total = 0
    for part, marked, times in ((circuit, mine, 1), (body, theirs, block.repeat_count)):
        if marked is not None:
            total += times * part._ancilla_uses[0]
        elif part.num_qudits > index and _ancilla._uses_in_rows(part, index) != 0:
            raise refused
    return {"_ancilla": index, "_ancilla_uses": (total, None)}


def append_repeat(circuit: Circuit, block: CircuitRepeatBlock) -> None:
    """
    Appends a block to a circuit, which keeps it as one loop.

    The circuit's list of instructions holds every round, each with instructions of its own. A circuit
    whose list has been made already gets the rounds written into it. A record rec[-k] of the body may
    reach back before the loop, as in Stim.

    Raises:
        TypeError: If the arguments are not a Circuit and a CircuitRepeatBlock.
        ValueError: For a body of another dimension, a block with a tag, which a circuit has no place
            for yet, and an ancilla of one of the two that is a data qudit of the other.
        OverflowError: If the list has been made and the rounds would be more than 2**31 - 1 instructions.
    """
    if not isinstance(circuit, Circuit) or type(block) is not CircuitRepeatBlock:
        raise TypeError("append_repeat takes a Circuit and a CircuitRepeatBlock")
    body = block._body
    if body.dimension != circuit.dimension:
        raise ValueError(f"a block of dimension {body.dimension} does not fit a circuit of dimension "
                         f"{circuit.dimension}")
    if block.tag:
        raise ValueError("a circuit has no place for the tag of a loop yet")
    source = _snapshot(body)
    with _circuit_lock(circuit):
        marks = _ancilla_marks(circuit, block)
        store = circuit.__dict__.get("operations")
        if not (type(store) is _OperationStore
                and _append_store(store, source, circuit.__dict__, body.num_qudits, block.repeat_count)):
            rows = _totals(source)[0]
            if rows and block.repeat_count > _MAX_ROWS // rows:
                raise OverflowError("the rounds of the block are too many to write into the list of instructions")
            made = []
            if rows:
                for _ in range(block.repeat_count):
                    made += _unrolled(block)
            operations = circuit.operations
            wide = max(circuit.num_qudits, body.num_qudits)
            operations += made
            circuit.num_qudits = wide
        if marks is not None:
            circuit.__dict__.update(marks)


# For Circuit.__repr__, __eq__ and without_noise of a circuit with loops, which go through the loops.

def _items_of(circuit: Circuit) -> list:
    """The instructions and blocks of a circuit with loops, else its list."""
    return list(_walk(circuit)) if _has_loops(circuit) else circuit.operations


def _written_out(items: list) -> list:
    """The instructions of items, those of a block's body listed once per round as the same objects."""
    out = []
    for item in items:
        if type(item) is CircuitRepeatBlock:
            out += _written_out(item._items()) * item.repeat_count
        else:
            out.append(item)
    return out


def _length(items: list) -> int:
    """len(_written_out(items)), without doing that."""
    return sum(item.repeat_count * _length(item._items()) if type(item) is CircuitRepeatBlock else 1 for item in items)


def _listed(circuit: Circuit) -> Circuit:
    """A circuit that shows what `circuit` does, with a list, for repr."""
    return Circuit(circuit.num_qudits, circuit.dimension, _written_out(_items_of(circuit)), circuit.gate_data)


def _same(a: list, b: list):
    """
    Whether two lists of items are the same instructions, comparing the body of a block once.  None where their loops
    differ, and they have to be written out.
    """
    for x, y in zip(a, b):
        if type(x) is CircuitRepeatBlock and type(y) is CircuitRepeatBlock:
            if x.repeat_count != y.repeat_count:
                return None
            same = _same(x._items(), y._items())
            if not same:
                return same
        elif type(x) is CircuitRepeatBlock or type(y) is CircuitRepeatBlock:
            return None
        elif x != y:
            return False
    return True if len(a) == len(b) else None


def _equal(a: Circuit, b: Circuit) -> bool:
    if a is b:
        return True
    if a.num_qudits != b.num_qudits or a.dimension != b.dimension:
        return False
    mine, theirs = _items_of(a), _items_of(b)
    same = _same(mine, theirs)
    if same is None:
        same = _length(mine) == _length(theirs) and _written_out(mine) == _written_out(theirs)
    return same and a.gate_data == b.gate_data


def _without_noise(circuit: Circuit) -> Circuit:
    """`circuit.without_noise()` with the loops of the circuit."""
    if "_ancilla" in circuit.__dict__:
        # Where the ancilla goes is worked out from the list.
        listed = _listed(circuit)
        listed._ancilla, listed._ancilla_uses = circuit._ancilla, (circuit._ancilla_uses[0], None)
        return without_noise(listed)
    return _quiet(_walk(circuit), circuit.num_qudits, circuit.dimension)


def _quiet(items, num_qudits: int, dimension: int) -> Circuit:
    out = Circuit(num_qudits, dimension)
    for item in items:
        if type(item) is CircuitRepeatBlock:
            body = item._body
            quiet = _quiet(item._items(), body.num_qudits, body.dimension)
            append_repeat(out, CircuitRepeatBlock._holding(item.repeat_count, quiet))
        elif item.name not in _NOISE:
            operands = [x for x in (item.qudit_index, item.target_index) if x is not None]
            out.add_gate(item.name, *operands, **dict(item.params or {}))
    return out
