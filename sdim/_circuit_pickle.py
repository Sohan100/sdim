"""
The form in which a pickle holds a large circuit: the arrays of its store with the loops, instead of a list with an
instruction per operation (see native/circuit-store.md, "In a pickle").

What a file holds is not trusted. `store_of` checks every array before a store is made of them, so that no code reads
outside of them later, and raises a ValueError for what does not fit together.
"""
from __future__ import annotations

import sys

from .circuit import (_LOOP_GATE, _MAX_ROWS, _NO_PARAMS, _OWN_LISTS, _OWN_VALUES, _RECORD_TERMS, _ROW_TYPE, _SHARED_ROUNDS, _Shared,
                      _OperationStore)
from ._circuit_noise import _rounds
from ._observable_sums import _OBSERVABLE
from .gatedata import GateData

FORM = 1
# Fewer operations than this are pickled as the list of instructions, which every version of sdim reads.
LEAST = 65536
# Loops and nodes nested deeper than this are not read, since some code goes into them by recursion.
MOST_DEEP = 256
# More rows or operations than any loop may run.
_MOST = 2 ** 62


def _refuse(why: str):
    raise ValueError(f"the pickle of a circuit is damaged: {why}")


def _packed_numbers(values) -> tuple:
    """(bytes per number, the little-endian bytes) of int64 numbers, in the fewest bytes that hold all of them."""
    from ._tls import np
    low, high = (int(values.min()), int(values.max())) if len(values) else (0, 0)
    width = next(w for w in (1, 2, 4, 8) if -(1 << (8 * w - 1)) <= low and high < 1 << (8 * w - 1))
    return width, values.astype(np.dtype(f"<i{width}")).tobytes()


def _numbers(packed, what: str):
    from ._tls import np
    if type(packed) is not tuple or len(packed) != 2 or packed[0] not in (1, 2, 4, 8) or type(packed[1]) is not bytes:
        _refuse(f"no numbers for the {what}")
    width, data = packed
    if len(data) % width:
        _refuse(f"half a number in the {what}")
    return np.frombuffer(data, dtype=np.dtype(f"<i{width}")).astype(np.int64)


def _compact(rows, column: str, chosen, first: int):
    """Numbers the entries that the chosen rows use anew, and gives the old numbers of them. first: 0 or -2."""
    from ._tls import np
    values = rows[column][chosen] if first == 0 else first - rows[column][chosen]
    used, at = np.unique(values, return_inverse=True)
    rows[column][chosen] = at.reshape(-1) if first == 0 else first - at.reshape(-1)
    return used


def form_of(store) -> tuple | None:
    """The form of the calls of a store as they are now, or None for one that is pickled as a list."""
    from ._tls import np
    store = store.folded_store()
    if store.odd or store.open_loops or store.pending or store.exposed():
        return None
    rows = np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE).copy()
    if _operations(rows) < LEAST:
        return None
    nodes = _nodes_form(store.nodes, rows, store.covered)
    if nodes is None:
        return None
    end = int(rows["end"][-1]) if len(rows) else 0
    calls = rows["gate"] != _LOOP_GATE
    # Only the parameters that a row names: a store keeps the values of rows that have got a dict since.
    slots = _compact(rows, "param", calls & (rows["param"] >= 0), 0)
    blocks = _compact(rows, "param", calls & (rows["param"] <= -2), -2)
    ends = np.frombuffer(bytes(store.term_ends), dtype=np.int64)
    terms = np.frombuffer(bytes(store.terms), dtype=np.int64)
    starts = np.concatenate(([0], ends))[blocks] if len(blocks) else blocks
    sizes = ends[blocks] - starts if len(blocks) else blocks
    new_ends = np.cumsum(sizes)
    pairs = np.arange(int(new_ends[-1]) if len(blocks) else 0) + np.repeat(starts - (new_ends - sizes), sizes)
    terms = terms.reshape(-1, 2)[pairs].reshape(-1)
    params = store.params
    return (FORM, rows.astype(np.dtype(_ROW_TYPE).newbyteorder("<")).tobytes(),
            _packed_numbers(np.frombuffer(memoryview(store.qudits)[:8 * end], dtype=np.int64)),
            _packed_numbers(np.frombuffer(memoryview(store.targets)[:8 * end], dtype=np.int64)),
            store.heads[:], [params[slot] for slot in slots.tolist()], _packed_numbers(terms), _packed_numbers(new_ends),
            _packed_numbers(np.array(nodes, dtype=np.int64)))


def _operations(rows) -> float:
    """The number of operations of all rounds."""
    from ._tls import np
    times = _rounds(rows, rows["gate"] == _LOOP_GATE)
    return float((np.diff(rows["end"], prepend=0) * times).sum())


def _nodes_form(nodes, rows, covered):
    """
    The nodes of a store (see _OperationStore) as a flat list, each before its children: 0, the number of a _Shared,
    its first row and its number of rows, or 1, the repetitions, the row of the loop and the number of children.  None
    if they do not lie on the rows as expected.
    """
    found, known, row = [], {}, 0
    waiting = [(list(nodes)[::-1], None)]
    while waiting:
        left, end = waiting[-1]
        if not left:
            if end is not None and row != end:
                return None
            waiting.pop()
            continue
        node = left.pop()
        if type(node) is _Shared:
            store = node.store
            if store is None or len(waiting) > MOST_DEEP:
                return None
            size = len(store._folded().rows) >> 5
            if row < len(rows) and _wraps(rows[row], size):
                row += 1
            found += (0, known.setdefault(id(node), len(known)), row, size)
            row += size
        else:
            if row >= len(rows) or rows["gate"][row] != _LOOP_GATE or rows["param"][row] != node[1]:
                return None
            found += (1, node[1], row, len(node[0]))
            waiting.append((list(node[0])[::-1], row + 1 + int(rows["body"][row])))
            row += 1
        if row > len(rows):
            return None
    return found if row == covered else None


def _wraps(row, size: int) -> bool:
    """Whether a row is the loop of 1 repetition that a joined store puts around the `size` rows of a _Shared."""
    return row["gate"] == _LOOP_GATE and row["param"] == 1 and row["body"] == size and row["kind"] == _SHARED_ROUNDS


def check_circuit(state) -> None:
    """The fields of a circuit that __post_init__ checks, which C++ reads too."""
    num_qudits, dimension = state.get("num_qudits"), state.get("dimension")
    if (type(num_qudits) is not int or num_qudits < 1 or type(dimension) is not int or not 2 <= dimension < 2 ** 31
            or not isinstance(state.get("gate_data"), GateData)):
        _refuse("a circuit without its size or gates")


def store_of(form, dimension: int) -> _OperationStore:
    """The store of a form.  Raises a ValueError for a form that is not whole."""
    try:
        return _store_of(form, dimension)
    except (TypeError, IndexError, KeyError, OverflowError, AttributeError) as error:
        raise ValueError(f"the pickle of a circuit is damaged: {error}") from error


def _store_of(form, dimension):
    from ._tls import np
    if type(form) is not tuple or not form or type(form[0]) is not int:
        _refuse("no operations")
    if form[0] != FORM:
        raise ValueError(f"the pickle of a circuit has the form {form[0]}, which this version of sdim does not read. "
                         "A newer version of sdim wrote it.")
    if len(form) != 9:
        _refuse("a part is missing")
    _, row_bytes, qudits, targets, heads, params, terms, ends, nodes = form
    if type(row_bytes) is not bytes or len(row_bytes) % 32 or len(row_bytes) // 32 > _MAX_ROWS:
        _refuse("no rows")
    rows = np.frombuffer(row_bytes, dtype=np.dtype(_ROW_TYPE).newbyteorder("<")).astype(_ROW_TYPE)
    qudits, targets = _numbers(qudits, "qudits"), _numbers(targets, "targets")
    terms, ends, nodes = _numbers(terms, "terms"), _numbers(ends, "ends of the terms"), _numbers(nodes, "nodes")
    if type(params) is not list:
        _refuse("no parameters")
    heads = _checked_heads(heads)
    _check_rows(rows, len(qudits), len(targets), len(heads), len(params), len(ends))
    _check_params(rows, heads, params)
    _check_terms(rows, heads, terms, ends, dimension)
    _check_loops(rows, heads, terms, ends)

    store = _OperationStore()
    store.rows, store.qudits, store.targets = bytearray(rows.tobytes()), bytearray(qudits.tobytes()), bytearray(targets.tobytes())
    store.heads, store.params = heads, params
    store.terms, store.term_ends = bytearray(terms.tobytes()), bytearray(ends.tobytes())
    store.folded = bool((rows["gate"] == _LOOP_GATE).any())
    store.nodes, store.starts, store.covered = _made_nodes(store, nodes.tolist(), rows)
    store.leaves = _leaves(store.nodes)
    return store


def _checked_heads(heads) -> list:
    if type(heads) is not list:
        _refuse("no gates")
    made = []
    for head in heads:
        if type(head) is not tuple or len(head) != 6:
            _refuse("a gate without its parts")
        gate_data, gate_id, name, gate_name, keys, fixed = head
        if (not isinstance(gate_data, GateData) or type(gate_id) is not int or not 0 <= gate_id < 2 ** 31
                or type(name) is not str or type(gate_name) is not str or type(keys) is not tuple
                or gate_data.gateMap.get(name) is None or gate_data.gateMap[name].gate_id != gate_id
                or not all([type(key) is str for key in keys]) or len({*keys}) != len(keys) or type(fixed) is not tuple
                or fixed and len(fixed) != len(keys)):
            _refuse("a gate of another kind")
        # The store tells names apart as interned strings.
        made.append((gate_data, gate_id, sys.intern(name), sys.intern(gate_name), tuple([sys.intern(key) for key in keys]),
                     fixed))
    return made


def _check_rows(rows, num_qudits, num_targets, num_heads, num_params, num_blocks):
    from ._tls import np
    loops, calls = rows["gate"] == _LOOP_GATE, rows["gate"] >= 0
    if not (loops | calls).all():
        _refuse("a row that is neither a gate nor a loop")
    end, param, kind, body, head = rows["end"], rows["param"], rows["kind"], rows["body"], rows["head"]
    before = np.concatenate(([0], end[:-1])) if len(end) else end
    # No difference of two ends can overflow once all of them are in range.
    if len(end) and (int(end.min()) < 0 or int(end[-1]) != num_qudits) or num_qudits != num_targets:
        _refuse("rows and qudits of different lengths")
    if (end < before).any() or not len(end) and num_qudits:
        _refuse("a row that ends before it starts")
    size = end - before
    if (size[loops] != 0).any() or (kind[loops] & ~_SHARED_ROUNDS).any() or (param[loops] < 0).any() or (body[loops] < 0).any():
        _refuse("a loop of another kind")
    indexed = calls & (body != 0)       # an observable of from_stim has 1 + its index there
    if (body[indexed] < 0).any() or (rows["gate"][indexed] != _OBSERVABLE).any() or (size[indexed] != 1).any():
        _refuse("an index of another gate")
    if (size[calls] < 1).any() or (kind[calls] & ~(3 | _RECORD_TERMS | _OWN_VALUES | _OWN_LISTS)).any() \
            or (kind[calls] & (_OWN_VALUES | _OWN_LISTS) == _OWN_LISTS).any():
        _refuse("a gate row of another kind")
    if (size[calls & (kind & 1 == 0)] != 1).any() or (kind[calls] & 3 == 2).any():
        _refuse("a gate without its qudits")
    if (head < 0).any() or (head[calls] >= num_heads).any() or (head[loops] != 0).any():
        _refuse("a row without its gate")
    if (param[calls] >= num_params).any() or (param[calls] < -1 - num_blocks).any():
        _refuse("a row without its parameters")
    if ((kind[calls] & _RECORD_TERMS != 0) & (param[calls] == _NO_PARAMS)).any() \
            or ((kind[calls] & _RECORD_TERMS == 0) & (param[calls] <= -2)).any():
        _refuse("a row whose terms are of another kind")


def _pairs(heads, others, count):
    """The different pairs of a head and a number below `count`."""
    from ._tls import np
    pairs = np.unique(heads.astype(np.int64) * count + others)
    return zip((pairs // max(count, 1)).tolist(), (pairs % max(count, 1)).tolist())


def _check_params(rows, heads, params):
    """The rows of a gate have its id, and values for its parameter names."""
    from ._tls import np
    calls = rows["gate"] >= 0
    head, param = rows["head"][calls], rows["param"][calls]
    if not len(head):
        return
    ids = np.array([entry[1] for entry in heads], dtype=np.int64)
    if (ids[head] != rows["gate"][calls]).any():
        _refuse("a row of another gate")
    names = np.array([len(entry[4]) for entry in heads], dtype=np.int64)
    if (names[head[param == _NO_PARAMS]] != 0).any():
        _refuse("a gate without its parameters")
    given = param >= 0
    kinds = [type(value) for value in params]
    names = names.tolist()
    for number, slot in _pairs(head[given], param[given], len(params)):
        if kinds[slot] is dict:
            if not all([type(key) is str for key in params[slot]]):
                _refuse("a parameter without a name")
        elif names[number] != (len(params[slot]) if kinds[slot] is tuple else 1):
            _refuse("parameters that do not fit their names")


def _check_terms(rows, heads, terms, ends, dimension):
    from ._tls import np
    size = len(terms)
    before = np.concatenate(([0], ends[:-1])) if len(ends) else ends
    if size % 2 or (int(ends[-1]) * 2 if len(ends) else 0) != size or len(ends) and int(ends.min()) < 0 or (ends < before).any():
        _refuse("terms and their ends of different lengths")
    records, coefficients = terms[::2], terms[1::2]
    if (records >= 0).any() or (records <= -_MOST).any() or (coefficients < 1).any() or (coefficients >= dimension).any():
        _refuse("terms out of range")
    first = np.zeros(size // 2, dtype=bool)
    first[before[ends > before]] = True
    if (records[1:] <= records[:-1])[~first[1:]].any():
        _refuse("terms out of order")
    used = rows["gate"] >= 0
    used &= rows["param"] <= -2
    for number, block in _pairs(rows["head"][used], -2 - rows["param"][used], len(ends)):
        keys, fixed = heads[number][4:]
        if len(fixed) != len(keys) or None not in fixed:
            _refuse("terms of a gate that takes none")
        if ends[block] == before[block] and any([value is None and key != "expr" for key, value in zip(keys, fixed)]):
            _refuse("a gate without its record")


def _check_loops(rows, heads, terms, ends):
    """
    The loops lie inside each other, do not run too often, and no lookback goes past the first record that it can
    see: the first one of the circuit, or of a round whose instructions are those of the other rounds.
    """
    from ._tls import np
    count = len(rows)
    calls = rows["gate"] >= 0
    measured = np.array([entry[2] in ("M", "M_X") for entry in heads] or [False])
    size = np.diff(rows["end"], prepend=0)
    records = np.concatenate(([0], np.cumsum(np.where(calls & measured[np.where(calls, rows["head"], 0)], size, 0)))).tolist()
    entries = np.concatenate(([0], np.cumsum(size))).tolist()
    # From a row on: the records that the loops before it leave beyond their first rounds, and the first record that
    # a lookback can see.
    at, more, first = [0], [0], [0]
    more_records = more_entries = 0
    open_loops = []

    def close():
        nonlocal more_records, more_entries
        end, times, first_record, first_entry, outer = open_loops.pop()
        more_records += (times - 1) * (records[end] + more_records - first_record)
        more_entries += (times - 1) * (entries[end] + more_entries - first_entry)
        if more_records >= _MOST or more_entries >= _MOST:
            _refuse("loops that run too often")
        at.append(end)
        more.append(more_records)
        first.append(outer)

    loops = np.flatnonzero(~calls)
    columns = zip(loops.tolist(), rows["param"][loops].tolist(), rows["body"][loops].tolist(), rows["kind"][loops].tolist())
    for row, times, body, kind in columns:
        while open_loops and open_loops[-1][0] <= row:
            close()
        end = row + 1 + body
        if end > (open_loops[-1][0] if open_loops else count):
            _refuse("a loop that ends outside of the one around it")
        if len(open_loops) >= MOST_DEEP:
            _refuse(f"more than {MOST_DEEP} loops inside each other")
        now = records[row] + more_records
        open_loops.append((end, times, now, entries[row] + more_entries, first[-1]))
        if kind & _SHARED_ROUNDS:
            at.append(row + 1)
            more.append(more_records)
            first.append(now)
    while open_loops:
        close()

    looking = np.flatnonzero(calls & (rows["param"] <= -2))
    block = -2 - rows["param"][looking]
    before = np.concatenate(([0], ends))[block]
    some = ends[block] > before if len(block) else np.zeros(0, dtype=bool)
    looking, before = looking[some], before[some]
    place = np.searchsorted(np.array(at), looking, side="right") - 1
    seen = np.array(records)[looking] + np.array(more)[place] - np.array(first)[place]
    if (-terms[2 * before] > seen).any():
        _refuse("a record before the first one")


def _made_nodes(store, nodes, rows) -> tuple:
    """(nodes, starts, covered) of a store from the flat list of _nodes_form."""
    if len(nodes) % 4:
        _refuse("half a node")
    shared, places, row = [], [], 0
    top, starts = [], []
    waiting = [(top, None, None, None)]     # the list that nodes go to, how many are missing, the end and the repetitions
    for i in range(0, len(nodes), 4):
        kind, number, first, size = nodes[i:i + 4]
        if len(waiting) == 1:
            starts.append(row)
        if kind == 0:
            if first == row + 1 and row < len(rows) and _wraps(rows[row], size):
                row += 1
            if first != row or size < 1 or row + size > len(rows) or not 0 <= number <= len(shared):
                _refuse("a node outside of the rows")
            if number == len(shared):
                shared.append(_Shared(_whole_slice(store, rows, row, size)))
                places.append(row)
            elif not _same_rows(store, rows, places[number], row, size):
                _refuse("a node with other rows")
            waiting[-1][0].append(shared[number])
            row += size
        elif kind == 1:
            if (first != row or row >= len(rows) or rows["gate"][row] != _LOOP_GATE or rows["param"][row] != number
                    or not rows["kind"][row] & _SHARED_ROUNDS or number < 1 or size < 1 or len(waiting) > MOST_DEEP):
                _refuse("a node without its loop")
            waiting.append(([], size, row + 1 + int(rows["body"][row]), number))
            row += 1
            continue
        else:
            _refuse("a node of another kind")
        # Whatever is complete now goes to the node around it.
        while len(waiting) > 1 and len(waiting[-1][0]) == waiting[-1][1]:
            children, _, end, times = waiting.pop()
            if row != end:
                _refuse("a node that ends elsewhere")
            waiting[-1][0].append((tuple(children), times))
    if len(waiting) != 1:
        _refuse("a node without its parts")
    return top, starts, row


def _whole_slice(store, rows, first, size):
    """The store of these rows. No loop goes past their end."""
    inside = rows[first:first + size]
    loops = inside["gate"] == _LOOP_GATE
    if (loops.nonzero()[0] + inside["body"][loops] >= size).any():
        _refuse("a node that cuts a loop")
    return store._slice(first, first + size)


def _same_rows(store, rows, a, b, size) -> bool:
    x, y = rows[a:a + size], rows[b:b + size]
    if len(x) != len(y) or any([(x[name] != y[name]).any() for name in ("gate", "head", "kind", "body")]):
        return False
    from_x, from_y = (int(rows["end"][start - 1]) if start else 0 for start in (a, b))
    if (x["end"] - from_x != y["end"] - from_y).any():
        return False
    entries = int(x["end"][-1]) - from_x
    return all([data[8 * from_x:8 * (from_x + entries)] == data[8 * from_y:8 * (from_y + entries)]
                for data in (store.qudits, store.targets)])


def _leaves(nodes) -> dict:
    found, waiting = {}, [nodes]
    while waiting:
        for node in waiting.pop():
            if type(node) is _Shared:
                found[id(node)] = node
            else:
                waiting.append(node[0])
    return found
