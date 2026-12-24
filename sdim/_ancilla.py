"""
The ancilla of a circuit that sdim.stim_io.from_stim read, and where it goes when circuits are joined.

`from_stim` measures through one ancilla qudit, the qudit after the last one of its text. In a circuit
that is joined to a wider one this index can be a data qudit. So such a circuit carries two private
attributes, which no other circuit has:

- `_ancilla`, the index of the ancilla.
- `_ancilla_uses`, a tuple (uses, seen): how many operations acted on it when the mark was set, and a pair
  (length, list), or None.

The list of `operations` can only grow until `Circuit.operations` gives it to other code, so until then the
number of uses says whether the mark holds, and at a length noted with it nothing has to be counted.  That
first read notes a list of the same instructions in `seen`.  From then on the mark holds only while the
operations on the ancilla are the same objects as in that list, in the same order (see _holds).  `length` is
that of `operations` when they were counted, or None.  Circuits can share the noted list, which only grows,
so only its first `length` entries are this circuit's.

An operation that a user adds on the qudit, takes away from it or exchanges makes it data.  It never moves
from then on, and the next join takes a new ancilla.  Every use that `from_stim` writes starts with a RESET
of the ancilla, so joined circuits can share one.
"""
from __future__ import annotations

from operator import is_
from types import SimpleNamespace

from . import circuit as _circuit       # which imports this module first, so its names are read at the calls

# The gates that name qudits in their parameters: in "qudits", or in the Pauli product "pauli".
_LISTING_GATES = frozenset(("CCZ", "OUTPUT_QUBITS", "I_ERROR", "II_ERROR"))
_PRODUCT_GATES = frozenset(("TPP", "TPP_INV", "SPP", "SPP_INV", "LOGICAL_OBSERVABLE_PART", "PAULI_EXPECTATION"))
_NAMING_GATES = _LISTING_GATES | _PRODUCT_GATES


def _named_qudits(op, q: int) -> tuple:
    """The qudits that an instruction names in its parameters."""
    params = op.params
    if not params:
        return ()
    if op.name in _LISTING_GATES:
        return tuple(params["qudits"])
    if op.name in _PRODUCT_GATES and "pauli" in params:
        from .gatedata import parse_pauli_product
        return tuple(qudit for qudit, _, _ in parse_pauli_product(params["pauli"], q)[0])
    return ()


def uses(operations, index: int, num_qudits: int, q: int) -> int:
    """How many operations act on qudit `index` of a circuit of num_qudits qudits (or name it)."""
    return len(_acting(operations, index, num_qudits, q))


def _acting(operations, index: int, num_qudits: int, q: int) -> list:
    """The operations that `uses` counts."""
    places = (index, index - num_qudits)        # the same qudit, counted from the end
    return [op for op in operations if op.qudit_index in places or op.target_index in places
            or op.qudit_index is None and op.params and any(k in places for k in _named_qudits(op, q))]


def _uses_in_rows(circuit, index: int) -> int | None:
    """
    `uses` of a circuit whose instructions have not been made, from the rows of its store: a row in a loop counts once
    per round.  None where the instructions have to be looked at.
    """
    from .circuit import _LOOP_GATE, _ROW_TYPE, _OperationStore
    store = circuit.__dict__.get("operations")
    if type(store) is not _OperationStore or store.closed or store.exposed():
        return None
    from ._tls import np
    store = store.folded_store()
    if store.odd or store.open_loops:
        return None
    rows = np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE)
    if not len(rows):
        return 0
    times = np.ones(len(rows))
    for row in np.flatnonzero(rows["gate"] == _LOOP_GATE).tolist():
        times[row + 1:row + 1 + int(rows["body"][row])] *= float(rows["param"][row])
    size = int(rows["end"][-1])
    row_of = np.repeat(np.arange(len(rows)), np.diff(rows["end"], prepend=0))
    hit = np.zeros(size, dtype=bool)
    for values, bit in ((store.qudits, 1), (store.targets, 2)):
        values = np.frombuffer(values, dtype=np.int64, count=size)
        hit |= ((values == index) | (values == index - circuit.num_qudits)) & ((rows["kind"][row_of] & bit) != 0)
    # The gates that name their qudits in their parameters have no others.
    naming = [i for i, head in enumerate(store.heads) if head[2] in _NAMING_GATES]
    places = (index, index - circuit.num_qudits)
    for row in np.flatnonzero(np.isin(rows["head"], naming) & (rows["gate"] >= 0)).tolist() if naming else ():
        named = SimpleNamespace(name=store.heads[int(rows["head"][row])][2], params=store._params(row))
        if any(k in places for k in _named_qudits(named, circuit.dimension)):
            hit[int(rows["end"][row]) - 1] = True
    count = float(times[row_of[hit]].sum())
    return int(count) if count < 2 ** 53 else None


def list_of(circuit) -> list:
    """`circuit.operations` for sdim's own use (see sdim.circuit._list_of)."""
    return _circuit._list_of(circuit)


def is_unread(circuit) -> bool:
    """Whether no code outside sdim can hold the circuit's list."""
    try:
        return circuit._unread
    except AttributeError:      # an object that object.__new__ made
        circuit._unread = False
        return False


def hand_out(circuit, operations) -> None:
    """Notes the instructions of a circuit with a mark, whose list other code is about to get for the first time."""
    fields = circuit.__dict__
    while circuit._unread:
        known = fields.get("_ancilla_uses")
        if known is None:
            if "_ancilla_uses" not in fields: circuit._unread = False      # noqa: E701
            continue
        count, seen = known
        length = None
        if type(seen) is tuple:
            length, held = seen
            if held is not None:        # a copy of a circuit that was read
                circuit._unread = False
                return
        held = [*operations]
        noted = count, (length if length == len(held) else None, held)
        # In one line without a call, so that what a signal handler or another thread does to the list comes after it.
        if circuit._unread and "_ancilla_uses" in fields and fields["_ancilla_uses"] is known: fields["_ancilla_uses"] = noted; circuit._unread = False      # noqa: E701, E702


def as_noted(known, operations, unread: bool) -> bool:
    """
    Whether `operations` holds the very instructions that were counted for `known`, the `_ancilla_uses` of its circuit
    or None, so that the uses need not be counted again.  While no other code has read the list (`unread`), its length
    says so.  Else all are compared by identity, which takes about 0.5 ns for each (12 without the extension) and sees a gate that the caller has
    added, taken away or exchanged anywhere, but not a field that was set in an instruction.
    """
    if known is None or type(known[1]) is not tuple:        # an int in circuits pickled by sdim 2.0
        return False
    length, held = known[1]
    if length != len(operations):
        return False
    if held is None:
        return unread
    if type(operations) is list:
        from . import _backend
        same = getattr(_backend._native(), "same_objects", None)
        if same is not None:
            return same(held, operations, length)
    return len(held) >= length and all(map(is_, held, operations))


def _holds(circuit, index: int, known, operations) -> bool:
    """Whether the operations on qudit `index` are those that were there when the mark `known` was set."""
    count, seen = known
    size = circuit.num_qudits, circuit.dimension
    if type(seen) is not tuple or seen[1] is None:          # the list has only grown
        return len(_acting(operations, index, *size)) == count
    length, held = seen
    then, now = _acting(held[:length], index, *size), _acting(operations, index, *size)
    return len(then) == len(now) == count and all(map(is_, then, now))


def mark(circuit, index: int, count: int | None = None) -> None:
    """Marks qudit `index` as the ancilla, with the operations that act on it now as its uses."""
    seen = None
    if count is None:
        # From the rows, where the instructions have not been made.
        count = _uses_in_rows(circuit, index)
    if count is None:
        operations = [*list_of(circuit)]
        count = uses(operations, index, circuit.num_qudits, circuit.dimension)
        seen = len(operations), None if is_unread(circuit) else operations
    elif type(circuit.__dict__["operations"]) is list and not is_unread(circuit):
        operations = [*circuit.__dict__["operations"]]
        seen = len(operations), operations
    circuit._ancilla, circuit._ancilla_uses = index, (count, seen)


def unmark(circuit) -> None:
    circuit.__dict__.pop("_ancilla", None)
    circuit.__dict__.pop("_ancilla_uses", None)


def ancilla_of(circuit, grown: bool = False):
    """
    The index of the circuit's ancilla, or None if it has none or the user has changed the operations on it.

    With `grown`, a circuit that still holds the instructions noted with its mark is not counted again,
    which keeps a loop of `+=` fast (see as_noted).
    """
    fields = getattr(circuit, "__dict__", {})
    index, known = fields.get("_ancilla"), fields.get("_ancilla_uses")
    if index is None or known is None:          # a signal handler can take the mark away between the two
        return None
    if not grown or type(known[1]) is not tuple or known[1][0] is None:
        # From the rows, where the instructions have not been made.
        found = _uses_in_rows(circuit, index)
        if found is not None:
            return index if found == known[0] else None
    operations = _circuit._list_of(circuit)
    if grown and as_noted(known, operations, getattr(circuit, "_unread", False)):
        return index
    return index if _holds(circuit, index, known, operations) else None


def repeat(circuit, times: int, in_place: bool):
    """
    `circuit` repeated `times` >= 1 times as a loop of its store, itself or a new circuit, with the mark as it has to
    be then.  None, with no change, where the lists have to be repeated.  All copies use the same ancilla.
    """
    from .circuit import _copy_of, _OperationStore
    made = circuit if in_place else _copy_of(circuit, circuit.gate_data)
    if made is None:
        return None
    fields = made.__dict__
    while True:
        store, marks = fields["operations"], None
        if type(store) is not _OperationStore:
            return None
        # The store as it is now.  Whatever a signal handler or another thread adds from here on starts this again.
        since = store.version, len(store.rows)
        index, known = fields.get("_ancilla"), fields.get("_ancilla_uses")
        if index is not None:
            count = _uses_in_rows(made, index)
            if not count:
                return None
            rows = len(store.rows)
            if (store.version, rows) != since:
                continue
            if count != known[0]:
                del fields["_ancilla"], fields["_ancilla_uses"]         # it is a data qudit already
                continue
            marks = {"_ancilla_uses": (count * times, None)}
        done = store.repeat(times, fields, marks, since)
        if done is not None:
            return made if done else None


def noted_after(circuit, count: int) -> dict:
    """The mark of a circuit whose ancilla stays where it is and has `count` uses now, after code of sdim has added to it."""
    fields = circuit.__dict__
    operations = fields["operations"]
    if type(operations) is not list:
        return {"_ancilla_uses": (count, None)}
    if is_unread(circuit):
        return {"_ancilla_uses": (count, (len(operations), None))}
    known = fields.get("_ancilla_uses")
    length, held = known[1] if known is not None and type(known[1]) is tuple else (None, None)
    # The list noted before grows if it holds the same instructions, so that adding one by one does not copy all.
    if held is not None and len(held) == length <= len(operations) and as_noted(known, operations[:length], False):
        held += operations[length:]
    else:
        held = [*operations]
    return {"_ancilla_uses": (count, (len(operations), held))}


def carry(source, target) -> None:
    """Marks the ancilla of `target`, a copy of `source` with other noise, if `source` has one."""
    index = ancilla_of(source)
    if index is not None:
        mark(target, index)


def _moved(operations, ancilla, place, width) -> dict:
    """
    {position: instruction} for the operations that change: those on `ancilla` move to `place`, and
    with `width` a negative index becomes the qudit it means among `width` qudits.
    """
    from .circuit import CircuitInstruction, _own_index

    def new_index(index, takes_width):
        if index is None:
            return None
        if index == ancilla:
            return place
        return _own_index(index, width) if index < 0 and takes_width else index

    moved, made = {}, {}
    for at, op in enumerate(operations):
        q, t = op.qudit_index, op.target_index
        new_q, new_t = new_index(q, width is not None), new_index(t, width is not None)
        if new_q != q or new_t != t:
            # An instruction that a repeated circuit holds many times stays one instruction.
            new = made.get(id(op))
            if new is None:
                new = made[id(op)] = CircuitInstruction(op.gate_data, op.gate_name, new_q, new_t, params=op.params)
            moved[at] = new
    return moved


def place(circuits, strict: int, width: int = 0, grown: bool = False):
    """
    Where the ancilla goes when the circuits run one after another on the same qudits.

    The largest ancilla index of the circuits is kept if it is free, and all ancillas move there.
    Otherwise all move to a new last qudit. The index is not free if an operation of a circuit acts on
    it, other than on its own ancilla, or if a circuit has it among its data qudits: a circuit without
    an ancilla of its own there with more qudits, or with just as many for the first `strict`
    circuits, to which the others are added.

    Args:
        circuits: The circuits.
        strict (int): See above.
        width (int): A number of qudits that the joined circuit has at least.
        grown (bool): The first circuit has a mark and is as_noted, so it need not be counted.

    Returns:
        (index, uses, num_qudits, moved), with a dict {position: new instruction} per circuit in
        moved, or None if no circuit has an ancilla.
    """
    if True not in ["_ancilla" in getattr(c, "__dict__", ()) for c in circuits]:
        return None
    # Read once, as a signal handler can take a mark away.
    noted = [getattr(c, "__dict__", {}).get("_ancilla_uses") or (0, None) for c in circuits]
    marks = [c.__dict__.get("_ancilla") if grown and i == 0 else ancilla_of(c) for i, c in enumerate(circuits)]
    held = [m for m in marks if m is not None]
    if not held:
        return None
    index, total = max(held), max([width, *[c.num_qudits for c in circuits]])
    count, free = 0, True
    for i, (c, m) in enumerate(zip(circuits, marks)):
        known = 0 if m is None else noted[i][0]
        count += known
        if m != index and c.num_qudits > index + (i >= strict):
            free = False
        elif m != index or total != c.num_qudits or c.__dict__.get("_ancilla_uses") is not noted[i]:
            free = uses(list_of(c), index, total, c.dimension) == (known if m == index else 0)
        if not free:
            break
    if free:
        moved = [_moved(list_of(c), m, index, None) if m is not None and m != index else {}
                 for c, m in zip(circuits, marks)]
    else:
        count = sum(uses[0] for uses, m in zip(noted, marks) if m is not None)
        # The new qudit is no longer among those that a negative index counts.
        moved = [_moved(list_of(c), m, total, total) for c, m in zip(circuits, marks)]
        index, total = total, total + 1
    return index, count, total, moved


def add(circuit, other) -> None:
    """`circuit += other` where one of the two has an ancilla.  An exception leaves the circuit as it was."""
    fields = circuit.__dict__
    while True:
        operations, theirs = _circuit._list_of(circuit), _circuit._list_of(other)
        start, stop = len(operations), len(theirs)
        # The instructions that are counted, before they are, so that whatever changes from here on is seen next time.
        known, unread = fields.get("_ancilla_uses"), is_unread(circuit)
        grown = as_noted(known, operations, unread)
        held = known[1][1] if grown and not unread else None
        if unread:
            held = []
        elif held is None or held[start:]:      # not known, or another circuit has added to it
            held = [*operations]
        since = len(held)
        placed, more = place((circuit, other), strict=1, grown=grown), list(theirs)
        wide, marks, whole = max(circuit.num_qudits, other.num_qudits), {}, None
        if placed is not None:
            index, count, wide, moved = placed
            for at, op in moved[1].items():
                more[at] = op
            if moved[0]:
                whole = operations + more
                for at, op in moved[0].items():
                    whole[at] = op
                held = [*whole]
            # Without the list where it is `unread`.  If other code reads it before the change, all starts again.
            marks = {"_ancilla": index, "_ancilla_uses": (count, (start + len(more), None if unread else held))}
        if theirs[stop:]:
            continue
        # The change in one line without a call, where no signal handler runs, and only if none has added calls.  `held`
        # first: if there is no memory for the rest, it is longer than the length noted before.
        if whole is None:
            if fields["operations"] is operations and circuit._unread is unread and not operations[start:] and not held[since:]: held += more; operations += more; circuit.num_qudits = wide; fields |= marks; break      # noqa: E701, E702
        elif fields["operations"] is operations and circuit._unread is unread and not operations[start:]: operations[:] = whole; circuit.num_qudits = wide; fields |= marks; break      # noqa: E701, E702
    if placed is None:
        unmark(circuit)


def replaced(circuit, placed, k: int):
    """Circuit k of `place` with its moved instructions, a marked copy, or the circuit itself without any."""
    index, _, num_qudits, moved = placed
    if not moved[k]:
        return circuit
    from .circuit import Circuit
    operations = [*list_of(circuit)]
    for at, op in moved[k].items():
        operations[at] = op
    marked = ancilla_of(circuit) is not None
    # Without an ancilla only negative indices have changed, and the new last qudit is not the circuit's.
    new = Circuit(num_qudits if marked else num_qudits - 1, circuit.dimension, operations, circuit.gate_data)
    if marked:
        new._unread = True
        mark(new, index, circuit._ancilla_uses[0])
    return new
