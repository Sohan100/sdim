"""
The ancilla of a circuit that sdim.stim_io.from_stim read, and where it goes when circuits are joined.

`from_stim` measures through one ancilla qudit, the qudit after the last one of its text. In a circuit
that is joined to a wider one this index can be a data qudit. So such a circuit carries two private
attributes, which no other circuit has:

- `_ancilla`, the index of the ancilla.
- `_ancilla_uses`, a tuple (uses, length): how many operations acted on it when the mark was set, and the
  length of `operations` then, or None where that is not known.

An operation that a user adds on the qudit, or takes away from it, changes the number of uses. The qudit
is data from then on and never moves. Every use that `from_stim` writes starts with a RESET of the
ancilla, so joined circuits can share one.
"""
from __future__ import annotations

from types import SimpleNamespace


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
    places = (index, index - num_qudits)        # the same qudit, counted from the end
    count = 0
    for op in operations:
        if op.qudit_index in places or op.target_index in places:
            count += 1
        elif op.qudit_index is None and op.params and any(k in places for k in _named_qudits(op, q)):
            count += 1
    return count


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


def mark(circuit, index: int, count: int | None = None) -> None:
    """Marks qudit `index` as the ancilla, with the operations that act on it now as its uses."""
    length = None
    if count is None:
        operations = circuit.operations
        count, length = uses(operations, index, circuit.num_qudits, circuit.dimension), len(operations)
    circuit._ancilla, circuit._ancilla_uses = index, (count, length)


def unmark(circuit) -> None:
    circuit.__dict__.pop("_ancilla", None)
    circuit.__dict__.pop("_ancilla_uses", None)


def ancilla_of(circuit, grown: bool = False):
    """
    The index of the circuit's ancilla, or None if it has none or a user's operation acts on it.

    With `grown`, a circuit whose length is still the one noted with its mark is not read again, so
    that a loop of `+=` stays linear. An instruction that was exchanged for another one in
    between is then not noticed.
    """
    fields = getattr(circuit, "__dict__", {})
    index, known = fields.get("_ancilla"), fields.get("_ancilla_uses")
    if index is None or known is None:          # a signal handler can take the mark away between the two
        return None
    count, length = known
    if not grown or length is None:
        # From the rows, where the instructions have not been made.
        found = _uses_in_rows(circuit, index)
        if found is not None:
            return index if found == count else None
    operations = circuit.operations
    if grown and length == len(operations):
        return index
    return index if uses(operations, index, circuit.num_qudits, circuit.dimension) == count else None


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
        grown (bool): The first circuit is the target of a `+=` (see `ancilla_of`).

    Returns:
        (index, uses, num_qudits, moved), with a dict {position: new instruction} per circuit in
        moved, or None if no circuit has an ancilla.
    """
    if not any("_ancilla" in getattr(c, "__dict__", ()) for c in circuits):
        return None
    # Read once, as a signal handler can take a mark away.
    noted = [getattr(c, "__dict__", {}).get("_ancilla_uses") or (0, None) for c in circuits]
    marks = [ancilla_of(c, grown and i == 0) for i, c in enumerate(circuits)]
    if all(m is None for m in marks):
        return None
    total = max(width, *(c.num_qudits for c in circuits))
    index = max(m for m in marks if m is not None)
    count, free = 0, True
    for i, (c, m) in enumerate(zip(circuits, marks)):
        known = 0 if m is None else noted[i][0]
        count += known
        if m != index and c.num_qudits > index + (i >= strict):
            free = False
        elif not (grown and i == 0 and m == index and total == c.num_qudits
                  and noted[i][1] == len(c.operations)):
            free = uses(c.operations, index, total, c.dimension) == (known if m == index else 0)
        if not free:
            break
    if free:
        moved = [_moved(c.operations, m, index, None) if m is not None and m != index else {}
                 for c, m in zip(circuits, marks)]
    else:
        count = sum(uses[0] for uses, m in zip(noted, marks) if m is not None)
        # The new qudit is no longer among those that a negative index counts.
        moved = [_moved(c.operations, m, total, total) for c, m in zip(circuits, marks)]
        index, total = total, total + 1
    return index, count, total, moved


def add(circuit, other) -> None:
    """`circuit += other` where one of the two has an ancilla.  An exception leaves the circuit as it was."""
    fields = circuit.__dict__
    while True:
        operations, theirs = circuit.operations, other.operations
        start, stop = len(operations), len(theirs)
        placed, more = place((circuit, other), strict=1, grown=True), list(theirs)
        wide, marks, whole = max(circuit.num_qudits, other.num_qudits), {}, None
        if placed is not None:
            index, count, wide, moved = placed
            for at, op in moved[1].items():
                more[at] = op
            if moved[0]:
                whole = operations + more
                for at, op in moved[0].items():
                    whole[at] = op
            marks = {"_ancilla": index, "_ancilla_uses": (count, start + len(more))}
        if theirs[stop:]:
            continue
        # The change in one line without a call, where no signal handler runs, and only if none has added calls.
        if whole is None:
            if fields["operations"] is operations and not operations[start:]: operations += more; circuit.num_qudits = wide; fields |= marks; break      # noqa: E701, E702
        elif fields["operations"] is operations and not operations[start:]: operations[:] = whole; circuit.num_qudits = wide; fields |= marks; break      # noqa: E701, E702
    if placed is None:
        unmark(circuit)


def replaced(circuit, placed, k: int):
    """Circuit k of `place` with its moved instructions, a marked copy, or the circuit itself without any."""
    index, _, num_qudits, moved = placed
    if not moved[k]:
        return circuit
    from .circuit import Circuit
    operations = list(circuit.operations)
    for at, op in moved[k].items():
        operations[at] = op
    marked = ancilla_of(circuit) is not None
    # Without an ancilla only negative indices have changed, and the new last qudit is not the circuit's.
    new = Circuit(num_qudits if marked else num_qudits - 1, circuit.dimension, operations, circuit.gate_data)
    if marked:
        mark(new, index, circuit._ancilla_uses[0])
    return new
