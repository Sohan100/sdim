"""
Observables of circuits from sdim.stim_io.from_stim that are joined or repeated.

`from_stim` writes observable k of its text as the LOGICAL_OBSERVABLE number k at the end of the circuit, also
those that the text leaves out, and notes k with each: in the last field of its row (see
native/circuit-store.md) and, once the instructions are made, as the private attribute `_stim_index`.  A join
keeps the lines and their indices as they are.  The lines with one index are one observable, the sum of all of
them.  A line without an index, as add_gate makes it, is always an observable of its own.  The observables are
numbered in the order in which they were first written (see `_order`).

Whoever reads a circuit gives it to `added_up` first, which is the circuit itself unless an index occurs more
than once in it.  Then it is a copy with one line per observable, all at the end, since an observable has to
stand behind its records.  Loops stay loops.  Code that compiles a circuit calls `refuse`, so that a reader
that does not know of the indices raises an error and never gives a column per line.
"""
from __future__ import annotations

from bisect import bisect_left

from . import _ancilla
from . import circuit as _circuit
from ._locks import under_lock
from .gatedata import ObservablePartsError
from .pauli_channel import _LazyPattern

_M, _M_X, _OBSERVABLE, _TICK = 14, 15, 20, 21
_LOOKBACK = _LazyPattern(globals(), "_LOOKBACK", r"\brec\s*\[\s*-\s*(\d+)\s*\]")
_TERM = r"(?:([0-9]+)\*)?rec\[-([1-9][0-9]*)\]"
_SUM = _LazyPattern(globals(), "_SUM", rf"{_TERM}(?: \+ {_TERM})*")
_ONE_TERM = _LazyPattern(globals(), "_ONE_TERM", _TERM)


# Which lines have an index.

def repeat(circuits: list) -> bool:
    """Whether circuits that run one after another have an index more than once."""
    if len(circuits) == 1:
        store = getattr(circuits[0], "__dict__", {}).get("operations")
        if type(store) is _circuit._OperationStore and store.unread is not None:
            return False        # as indices_repeat says of a text by itself, which needs no arrays of it
    native = _circuit._native_store()
    found = None if native is None else native.indices_repeat(circuits)
    if found is None:
        seen: set = set()
        for circuit in circuits:
            if _repeats(circuit, seen):
                return True
        return False
    return found


def _repeats(circuit, seen: set) -> bool:
    operations = getattr(circuit, "__dict__", {}).get("operations")
    if type(operations) is not _circuit._OperationStore:
        for op in getattr(circuit, "operations", None) or ():
            if getattr(op, "gate_id", None) == _OBSERVABLE:
                index = getattr(op, "_stim_index", None)
                if index is not None:
                    if index in seen:
                        return True
                    seen.add(index)
        return False
    if not operations.rows or not operations.odd and all([head[1] != _OBSERVABLE for head in operations.heads]):
        return False
    from ._tls import np
    rows = np.frombuffer(bytes(operations.rows), dtype=_circuit._ROW_TYPE)
    until = skipped = -1
    for row in np.flatnonzero(rows["body"]).tolist():
        if row <= skipped:
            continue
        gate, _, _, times, _, number = rows[row].tolist()
        if gate == _circuit._LOOP_GATE:
            if times == 0:
                skipped = row + number
            elif times > 1:
                until = max(until, row + number)
            continue
        if row <= until or number - 1 in seen:
            return True
        seen.add(number - 1)
    return False


def give(circuit, indices) -> None:
    """Notes these indices, None for no index, with the observables of a new circuit, in their order."""
    operations = circuit.__dict__["operations"]
    if type(operations) is _circuit._OperationStore:
        from ._tls import np
        operations._packed()
        rows = np.frombuffer(bytes(operations.rows), dtype=_circuit._ROW_TYPE)
        found = [row for row in np.flatnonzero((rows["gate"] == _OBSERVABLE) | (rows["gate"] < 0)).tolist()
                 if row not in operations.odd or operations.odd[row][2] == _OBSERVABLE]
        operations._number({row: k + 1 for row, k in zip(found, indices) if k is not None})
    else:
        for op, k in zip([op for op in operations if op.gate_id == _OBSERVABLE], indices):
            if k is not None:
                op._stim_index = k


def apart(circuit):
    """The circuit as a part of a larger one that keeps the observables of its parts apart: without indices."""
    circuit = one_added_up(circuit)
    operations = circuit.operations
    if not any([op.gate_id == _OBSERVABLE and hasattr(op, "_stim_index") for op in operations]):
        return circuit
    made = _circuit.Circuit(circuit.num_qudits, circuit.dimension, None, circuit.gate_data)
    made.operations = [_circuit.CircuitInstruction(op.gate_data, op.gate_name, params=op.params)
                       if op.gate_id == _OBSERVABLE else op for op in operations]
    _ancilla.carry(circuit, made)
    return made


def carry(source, target) -> None:
    """Gives the indices of a circuit to `target`, a new copy of it with other noise."""
    found = [getattr(op, "_stim_index", None) for op in _circuit._instructions_of(source) if op.gate_id == _OBSERVABLE]
    if any([k is not None for k in found]):
        give(target, found)


def carry_from_store(store, source, target) -> None:
    """
    carry() for the store that has the operations of `source`, which is read as arrays unless an observable is in a loop.
    """
    from ._tls import np
    rows = np.frombuffer(bytes(store.rows), dtype=_circuit._ROW_TYPE)
    gates = rows["gate"]
    lines = np.flatnonzero(gates == _OBSERVABLE)
    if not rows["body"][lines].any():
        return
    for loop in np.flatnonzero(gates == _circuit._LOOP_GATE).tolist():
        first, end = np.searchsorted(lines, (loop + 1, loop + 1 + int(rows["body"][loop])))
        if first < end:
            carry(source, target)
            return
    size = np.diff(rows["end"], prepend=0)[lines]
    give(target, [None if number == 0 else number - 1 for number in np.repeat(rows["body"][lines], size).tolist()])


def refuse(circuits: list, where: str) -> None:
    """Raises the error of code that would read each line of an observable as an observable."""
    if repeat(circuits):
        raise ObservablePartsError(f"{where} does not support joined circuits from from_stim that have an observable in "
                                   "common.")


# The sums.  A part is one line of an observable: ("sum", base, records, coefficients), arrays with the records
# counted from `base`, or ("text", position, params) for a line behind `position` records.  A column is one
# observable, [index or None, parts], and a block (records, columns).

def _moved(part, base: int):
    if part[0] == "sum":
        return "sum", part[1] + base, part[2], part[3]
    return "text", part[1] + base, part[2]


def _check_size(count: int) -> None:
    if count > _circuit._MAX_ROWS:
        raise OverflowError("the observables of the joined circuit have too many records")


class _Columns:
    """The columns of what has been read so far, in the order of their first lines."""

    def __init__(self):
        self.columns, self.at = [], {}

    def line(self, index, part) -> None:
        if index is None:
            self.columns.append([None, [part]])
        elif index in self.at:
            self.at[index].append(part)
        else:
            self.at[index] = [part]
            self.columns.append([index, self.at[index]])

    def block(self, columns, base: int, records: int = 0, times: int = 1) -> None:
        """`times` rounds of a block of `records` records each, the first behind `base` records."""
        if times > 1:
            _check_size(times * sum([len(part[2]) if part[0] == "sum" else 1 for _, parts in columns for part in parts]))
        for index, parts in columns:
            if index is None or times == 1:
                for part in parts:
                    self.line(index, _moved(part, base))
                continue
            for part in parts:
                if part[0] == "sum":
                    self.line(index, _tiled(part, base, records, times))
                else:
                    for k in range(times):
                        self.line(index, _moved(part, base + k * records))
        own = [part for index, parts in columns if index is None for part in parts] if times > 1 else ()
        if own:
            for k in range(1, times):
                for part in own:
                    self.line(None, _moved(part, base + k * records))


def _tiled(part, base: int, records: int, times: int):
    from ._tls import np
    _, own, held, coefficients = part
    if not len(held):
        return "sum", base, held, coefficients
    rounds = np.arange(times, dtype=np.int64)[:, None] * records
    return "sum", base + own, (rounds + held).reshape(-1), np.tile(coefficients, times)


def _order(columns: list) -> list:
    """The columns by number.  The rule is the order of their first lines, which is the one they have."""
    return columns


def _store_block(store) -> tuple:
    """(records, columns) of a store, with its loops read once."""
    from ._tls import np
    rows, gates, sizes = _rows(store)
    measured = np.concatenate(([0], np.cumsum(sizes * ((gates == _M) | (gates == _M_X)))))
    loops = np.flatnonzero(gates == _circuit._LOOP_GATE).tolist()
    found = np.flatnonzero(gates == _OBSERVABLE)
    before, params, numbers = measured[found].tolist(), rows["param"][found].tolist(), rows["body"][found].tolist()
    found = found.tolist()
    ends = np.frombuffer(bytes(store.term_ends), dtype=np.int64).tolist()
    terms = np.frombuffer(bytes(store.terms), dtype=np.int64)[:2 * ends[-1] if ends else 0].reshape(-1, 2)
    records_of, coefficients = terms[:, 0], terms[:, 1]

    def walk(start, stop):
        records, made = 0, _Columns()
        while True:
            at = bisect_left(loops, start)
            loop = loops[at] if at < len(loops) and loops[at] < stop else stop
            base = records - int(measured[start])
            for k in range(bisect_left(found, start), bisect_left(found, loop)):
                row, param = found[k], params[k]
                if row in store.odd:
                    part = "text", base + before[k], store.odd[row][4]
                elif param <= -2:
                    block = -2 - param
                    terms_of = slice(ends[block - 1] if block else 0, ends[block])
                    part = "sum", base + before[k], records_of[terms_of], coefficients[terms_of]
                else:
                    part = "text", base + before[k], store._params(row)
                made.line(numbers[k] - 1 if numbers[k] else None, part)
            records += int(measured[loop] - measured[start])
            if loop == stop:
                return records, made.columns
            start = loop + 1 + int(rows["body"][loop])
            times = int(rows["param"][loop])
            if times:
                inner, columns = walk(loop + 1, start)
                made.block(columns, records, inner, times)
                records += inner * times

    return walk(0, len(rows))


def _rows(store):
    """The rows of a store as an array, its gate ids and the number of operations per row."""
    from ._tls import np
    rows = np.frombuffer(bytes(store.rows), dtype=_circuit._ROW_TYPE)
    gates = rows["gate"].astype(np.int64)
    sizes = np.diff(rows["end"], prepend=0)
    for row, call in store.odd.items():
        gates[row], sizes[row] = call[2], len(call[0])
    return rows, gates, sizes


def _list_block(operations: list) -> tuple:
    records, made = 0, _Columns()
    for op in operations:
        gate = op.gate_id
        if gate == _OBSERVABLE:
            made.line(getattr(op, "_stim_index", None), ("text", records, op.params or {}))
        elif gate == _M or gate == _M_X:
            records += 1
    return records, made.columns


def _as_sum(part):
    """A text that is a plain sum of lookbacks, as `from_stim` writes it, as a sum.  Others as they are."""
    if part[0] == "sum":
        return part
    from ._tls import np
    _, position, params = part
    text = params.get("expr", "0")
    if text == "0":
        return "sum", 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if type(text) is not str or _SUM.fullmatch(text) is None:
        return part
    terms = [(-int(k), int(c or 1)) for c, k in _ONE_TERM.findall(text)]
    if any([position + k < 0 or c >= 2 ** 31 for k, c in terms]):
        return part
    return ("sum", position, *np.array(terms, dtype=np.int64).T)


def _text(part, records: int, q: int) -> str:
    """The expression of a part that stands behind `records` records."""
    if part[0] == "text":
        _, position, params = part
        text, passed = params.get("expr", "0"), records - position
        if passed and isinstance(text, str):
            # rec[-0] is record 0 and stays.
            text = _LOOKBACK.sub(lambda m: f"rec[-{int(m[1]) + passed}]" if int(m[1]) else m[0], text)
        return text
    terms: dict = {}
    for k, c in zip((part[2] + (part[1] - records)).tolist(), part[3].tolist()):
        terms[k] = (terms.get(k, 0) + c) % q
    return " + ".join([f"rec[{k}]" if c == 1 else f"{c}*rec[{k}]" for k, c in sorted(terms.items()) if c]) or "0"


def _sum_of(parts: list, records: int, first: int, q: int):
    """
    One line behind `records` records for the parts of an observable: a sum, or params.  A sum cannot look back
    past record `first`, where the circuit that holds the line starts, but a text can.
    """
    from ._tls import np
    others: dict = {}
    for part in parts:
        if part[0] == "text":
            for key, value in part[2].items():
                if key != "expr" and not others.get(key):
                    others[key] = value
    if len(parts) > 1:
        parts = [_as_sum(part) for part in parts]
    sums = [part for part in parts if part[0] == "sum"]
    if sums:
        held = np.concatenate([part[2] for part in sums])
        held = held + np.repeat([part[1] for part in sums], [len(part[2]) for part in sums])
        whole = "sum", 0, held, np.concatenate([part[3] for part in sums])
        if len(sums) == len(parts) and not others and not (held < first).any():
            return whole
        parts = [whole] + [part for part in parts if part[0] == "text"]
    if len(parts) == 1:
        return {"expr": _text(parts[0], records, q), **others}
    # Someone has changed the text of one of them.
    texts = [text for text in [_text(part, records, q) for part in parts] if text != "0"]
    return {"expr": " + ".join([f"({text})" for text in texts]) or "0", **others}


# The circuits.

def _block_and_copy(operations, circuit, places):
    if operations.closed:
        return None, None
    store = operations.folded_store()
    return _store_block(store), _without_lines(store, circuit.gate_data, places)


def added_up(circuits: list, places: bool = True, dimension: int | None = None) -> list:
    """
    Circuits that run one after another, with one line per observable: `circuits` itself unless an index occurs
    more than once.  Else new ones, the last of which has all observables at its end.

    Args:
        circuits (list): The circuits.
        places (bool): Whether a TICK, which acts on nothing, stands in the place of each line, so that the other
            instructions keep their places.  Without it the lines are left out.
        dimension (int, optional): The dimension at which the sums are read, if it is not that of the circuits.
    """
    if not repeat(circuits):
        return circuits
    made, records, first, blocks = [], 0, 0, _Columns()
    for circuit in circuits:
        first = records
        operations = _circuit.operations_of(circuit) if type(circuit) is _circuit.Circuit else circuit.operations
        block = None
        if type(operations) is _circuit._OperationStore:
            block, new = under_lock(operations.lock, _block_and_copy, operations, circuit, places)
            if block is None:
                operations = circuit.operations
        if block is None:
            block = _list_block(operations)
            new = []
            for op in operations:
                if op.gate_id != _OBSERVABLE:
                    new.append(op)
                elif places:
                    new.append(_circuit.CircuitInstruction(op.gate_data, "TICK", params={}))
        blocks.block(block[1], records)
        records += block[0]
        copy = _circuit.Circuit(circuit.num_qudits, circuit.dimension, None, circuit.gate_data)
        if type(new) is list:
            copy.operations = new
        else:
            _circuit._fill(copy.__dict__["operations"], new)
        if "_ancilla" in circuit.__dict__:
            _ancilla.carry(circuit, copy)
        made.append(copy)
    q = circuits[-1].dimension if dimension is None else dimension
    # Any text fits where a sum of int64 does not.
    first = first if dimension is None else records
    lines = [_sum_of(parts, records, first, q) for _, parts in _order(blocks.columns)]
    _write(made[-1], lines, records)
    return made


def one_added_up(circuit, places: bool = True, dimension: int | None = None):
    """`added_up` for one circuit.  Anything else comes back unread, for the caller's own check of the type."""
    if not isinstance(circuit, _circuit.Circuit):
        return circuit
    circuits = [circuit]
    made = added_up(circuits, places, dimension)
    return circuit if made is circuits else made[0]


def _without_lines(store, gate_data, places: bool):
    """A copy of a store with a TICK in the place of each observable, or without them."""
    from ._tls import np
    rows, gates, _ = _rows(store)
    lines = gates == _OBSERVABLE
    made = store._slice(0, len(rows))
    rows = np.frombuffer(bytes(made.rows), dtype=_circuit._ROW_TYPE).copy()
    if places:
        head = made._head_at((gate_data, _TICK, gate_data.get_gate_name(_TICK), "TICK", (), ()))
        for name, value in (("gate", _TICK), ("head", head), ("param", _circuit._NO_PARAMS), ("kind", 0), ("body", 0)):
            rows[name][lines] = value
        made.rows = bytearray(rows.tobytes())
        made.odd = {row: call for row, call in store.odd.items() if not lines[row]}
        return made
    keep = ~lines
    entries = np.repeat(keep, np.diff(rows["end"], prepend=0))
    kept = np.concatenate(([0], np.cumsum(keep)))
    loops = np.flatnonzero(gates == _circuit._LOOP_GATE)
    rows["end"] = np.concatenate(([0], np.cumsum(entries)))[rows["end"]]
    rows["body"][loops] = kept[loops + 1 + rows["body"][loops]] - kept[loops + 1]
    made.rows = bytearray(rows[keep].tobytes())
    for name in ("qudits", "targets"):
        held = np.frombuffer(bytes(getattr(store, name)), dtype=np.int64)[:len(entries)]
        setattr(made, name, bytearray(held[entries].tobytes()))
    made.odd = {int(kept[row]): call for row, call in store.odd.items() if keep[row]}
    return made


def _write(circuit, lines: list, records: int) -> None:
    """Appends observables to a new circuit, behind `records` records of it and those before it."""
    from ._tls import np
    store, q, gates = circuit.__dict__["operations"], circuit.dimension, circuit.gate_data
    if type(store) is not _circuit._OperationStore:
        for line in lines:
            params = line if type(line) is dict else {"expr": _text(line, records, q)}
            store.append(_circuit.CircuitInstruction(gates, "LOGICAL_OBSERVABLE", params=params))
        return
    head = (gates, _OBSERVABLE, gates.get_gate_name(_OBSERVABLE), "LOGICAL_OBSERVABLE", ("expr",), (None,))
    at = 0
    while at < len(lines):
        stop = at
        while stop < len(lines) and type(lines[stop]) is tuple:
            stop += 1
        if stop > at:
            sums = lines[at:stop]
            store._append_sums(head, np.concatenate([x[2] for x in sums]) - records, np.cumsum([len(x[2]) for x in sums]),
                               np.concatenate([x[3] for x in sums]), q, records)
            at = stop
        else:
            circuit.add_gate("LOGICAL_OBSERVABLE", **lines[at])
            at += 1


# Programs.

def run(program, method: str, args: tuple, options: dict):
    """
    A sampling method of a Program that has an index more than once, on the circuits of `added_up`.  They are kept
    with the Program, and made again when its circuits have changed.
    """
    from .program import Program
    fields = program.__dict__
    circuits = fields["circuits"]
    kept = fields.get("_added_up")
    if kept is None or not _same(circuits, kept[0]):
        kept = _state(circuits), added_up(circuits)
    # The same Program with other circuits.  What it learns from the call, and the state it leaves, is the
    # Program's.
    view = object.__new__(type(program))
    view._lock = program._lock
    view.__dict__.update(fields)
    view.__dict__["circuits"] = kept[1]
    outermost = "_runs_for_another" not in fields
    view.__dict__["_runs_for_another"] = True
    try:
        return getattr(Program, method)(view, *args, **options)
    finally:
        learned = dict(view.__dict__)
        learned["circuits"], learned["_added_up"] = circuits, kept
        if outermost:
            learned.pop("_runs_for_another", None)
        for key in [key for key in fields if key not in learned]:
            del fields[key]
        fields.update(learned)


def _state(circuits: list):
    """What tells later whether the circuits are still the same, see _same."""
    state = []
    for circuit in circuits:
        store = _circuit.operations_of(circuit) if type(circuit) is _circuit.Circuit else None
        if type(store) is not _circuit._OperationStore or store.closed:
            return None         # a list, whose items anyone can change
        state.append((store, store.version, len(store.rows), len(store.pending), circuit.num_qudits, circuit.dimension))
    return state


def _same(circuits: list, state) -> bool:
    if state is None or len(state) != len(circuits):
        return False
    now = _state(circuits)
    return now is not None and all([a[0] is b[0] and a[1:] == b[1:] for a, b in zip(now, state)])
