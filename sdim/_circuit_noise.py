"""`Circuit.without_noise` and `sdim.magic.scale_noise` of a circuit whose instructions have not been made, from its arrays."""
from __future__ import annotations

import sys

from ._signals import raised_by_signal_handler
from . import circuit as circuit_module
from .circuit import (_LOOP_GATE, _NO_PARAMS, _OWN_LISTS, _OWN_VALUES, _RECORD_TERMS, _ROW, _ROW_TYPE, Circuit, _is_large,
                      _open_store, _terms_params)


def rebuilt(circuit, noise: tuple, scaled):
    """
    What sdim._magic_tools._rebuild makes: a new circuit with every gate added again, those in `noise` with the params
    scaled(params), or without them if `scaled` is None.  The loops stay loops, and `circuit` is left as it is.  None
    where the instructions have to be read, also for a gate that add_gate refuses now.
    """
    from ._tls import np
    store = _open_store(circuit) if type(circuit) is Circuit else None
    if not _is_large(store):
        return None
    store = store.folded_store()
    if store.odd or store.pending or store.open_loops:
        return None
    if store.folded and len(store.qudits) < 8 * circuit_module._FEW_CALLS and len(store.rows) < 32 * circuit_module._FEW_CALLS:
        out = _rebuilt_from_few(circuit, store, noise, scaled)
        if out is not None:
            return out
    rows = np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE).copy()
    loops = rows["gate"] == _LOOP_GATE
    if (rows["param"][loops] == 0).any():
        return None
    size = np.diff(rows["end"], prepend=0)
    quiet = np.array([head[2] in noise for head in store.heads] or [False]) if scaled is None else np.zeros(max(len(store.heads), 1), bool)
    kept = loops | ~quiet[np.where(loops, 0, rows["head"])]
    calls = np.flatnonzero(kept & ~loops)
    terms = rows["param"][calls] <= -2
    if (size[calls][terms] > 1).any():
        return None

    # In a call of its own each gate has a dict of its own, and a table in it stays one table for all of them.
    out = Circuit(circuit.num_qudits, circuit.dimension)
    probe = Circuit(2, circuit.dimension, None, out.gate_data)
    # Calls with the same head and params are added once, and rows of terms once for each head.
    wide = len(store.params) + 2
    pairs = (rows["head"][calls].astype(np.int64) * wide + np.where(terms, -2, rows["param"][calls]) + 2) * 4 + (rows["kind"][calls] & 3)
    pairs, first, number = np.unique(pairs, return_index=True, return_inverse=True)
    pairs = np.stack([pairs // 4 // wide, pairs // 4 % wide - 2, pairs % 4])
    number = number.reshape(-1)
    given = []
    for head, param, kind, row in zip(*pairs.tolist(), rows["param"][calls][first].tolist()):
        head = store.heads[head]
        if param <= -2:
            params = _terms_params(head, _pairs_of(store, -2 - row))
        elif param == _NO_PARAMS:
            params = {}
        else:
            params = store.params[param]
            params = {**params} if type(params) is dict else dict(zip(head[4], params if type(params) is tuple else (params,)))
        before = params if param <= -2 else None
        if head[2] in noise:
            params = scaled(params)
            fresh = [value for value in params.values() if type(value) is list]
        else:
            fresh = []
        given.append(({**params}, fresh))
        try:
            probe.add_gate(head[2], *(0, 1)[:(0, 1, 1, 2)[kind]], **params)
        except Exception as caught:  # noqa: BLE001     # the instructions give the error, for the first gate that has one
            if raised_by_signal_handler(caught):
                raise
            return None
        if before is not None and params != before:
            return None
    made = probe.__dict__["operations"]
    if type(made) is not type(store):
        return None
    made = made.folded_store()
    added = np.frombuffer(bytes(made.rows), dtype=_ROW_TYPE)
    if len(added) != pairs.shape[1] or made.odd or (added["kind"] != pairs[2]).any() or (added["gate"] < 0).any():
        return None
    uses = np.bincount(number, weights=(_rounds(rows, loops) * size)[calls], minlength=len(added)) if len(calls) else []
    # The params as values with their names in the head, so that each gate gets a dict of its own.
    heads, slots, known = [], [], {}
    lists = np.zeros(len(added), dtype=bool)        # each gate gets copies of the lists in its params
    new_head, new_param = np.zeros(len(added), dtype=np.int64), np.full(len(added), _NO_PARAMS, dtype=np.int64)
    for at, (old, param) in enumerate(zip(pairs[0].tolist(), pairs[1].tolist())):
        table = made.heads[int(added["head"][at])][:4]
        if param <= -2:
            names, fixed = store.heads[old][4:]
        else:
            params = {**made._params(at)}
            for name in params:
                value, (before, fresh) = params[name], given[at]
                if type(value) not in (dict, list) or (value is before.get(name) and not any([value is own for own in fresh])):
                    continue
                if type(value) is dict and value == before.get(name):
                    # The store holds equal tables once, but two tables stay two.
                    params[name] = before[name]
                else:
                    params[name] = type(value)(value)
                    lists[at] |= type(value) is list and uses[at] > 1
            if lists[at] and any([type(value) is list and not any([value is own for own in fresh]) for value in given[at][0].values()]):
                return None         # one list that all gates share next to one that each gate has for itself
            names, fixed = tuple(map(sys.intern, params)), ()
            if names:
                value = tuple(params.values())
                new_param[at] = len(slots)
                slots.append(value[0] if len(value) == 1 and type(value[0]) not in (tuple, dict) else value)
        key = (table[1:], names, repr(fixed))
        new_head[at] = known.setdefault(key, len(heads))
        if new_head[at] == len(heads):
            heads.append((*table, names, fixed))
    tables = np.array([param >= 0 and _holds_table(slots[param]) for param in new_param.tolist()] or [False])
    copies = np.ones(len(rows), dtype=np.int64)
    # A row of the Stim reader gives each gate a copy of the table, also when it has only one gate.
    own = (rows["kind"][calls] & _OWN_VALUES != 0) | lists[number]
    copies[calls] = np.where(tables[number] & ~own, size[calls], 1) if len(calls) else 1
    rows["head"][calls] = new_head[number]
    rows["gate"][calls] = added["gate"][number]
    rows["param"][calls] = np.where(terms, rows["param"][calls], new_param[number])
    # Each operation is a gate added by itself, with params of its own.
    rows["kind"][loops] = 0
    rows["kind"][calls] = (rows["kind"][calls] & (3 | _RECORD_TERMS)) | np.where(own | (size[calls] > 1) & (copies[calls] == 1), _OWN_VALUES, 0) | np.where(lists[number], _OWN_LISTS, 0)
    before = np.concatenate(([0], np.cumsum(np.where(kept, copies, 0))))
    places = np.flatnonzero(loops)
    rows["body"][loops] = before[places + 1 + rows["body"][loops]] - before[places + 1]
    operands = np.repeat(kept, size)
    rows = np.repeat(rows[kept], copies[kept])
    rows["end"] = np.cumsum(np.repeat(size[kept] // copies[kept], copies[kept]))
    result = out.__dict__["operations"]
    end = int(size.sum())
    result.heads, result.params = heads, slots
    result.qudits = bytearray(np.frombuffer(bytes(memoryview(store.qudits)[:8 * end]), dtype=np.int64)[operands].tobytes())
    result.targets = bytearray(np.frombuffer(bytes(memoryview(store.targets)[:8 * end]), dtype=np.int64)[operands].tobytes())
    result.terms, result.term_ends = bytearray(store.terms), bytearray(store.term_ends)
    result.rows, result.folded = bytearray(rows.tobytes()), bool(loops.any())
    return out


def _rebuilt_from_few(circuit, store, noise, scaled):
    """rebuilt() for loops with few gates in their bodies: each gate is added by itself, once for all of its rounds."""
    rows = [*_ROW.iter_unpack(bytes(store.rows))]
    if any([row[0] == _LOOP_GATE and row[3] == 0 for row in rows]):
        return None
    flat = store._clone()
    flat.rows, flat.folded = bytearray(b"".join([_ROW.pack(*row) for row in rows if row[0] != _LOOP_GATE])), False
    gates = flat.instructions()
    out = Circuit(circuit.num_qudits, circuit.dimension)
    # The number of rows of `out` before each row, its loops not counted, and for each gate the bits of `kind` that it gets
    # and the `body` of its row, which has the Stim index of an observable.
    places, bits, before = [], [], 0
    for gate, _, end, _, kind, body in rows:
        places.append(len(bits))
        if gate == _LOOP_GATE:
            continue
        for op in gates[before:end]:
            params, own = {**(op.params or {})}, kind & _OWN_VALUES
            if op.name in noise:
                if scaled is None:
                    continue
                params = scaled(params)
                if list in map(type, params.values()):
                    own = _OWN_VALUES | _OWN_LISTS
            out.add_gate(op.name, *[qudit for qudit in (op.qudit_index, op.target_index) if qudit is not None], **params)
            bits.append((own, body))
        before = end
    places.append(len(bits))
    made = out.__dict__["operations"]
    if type(made) is not type(store):
        return None
    view = made.folded_store()
    added = [*_ROW.iter_unpack(bytes(view.rows))]
    if len(added) != len(bits) or view.odd or view.folded:
        return None
    # The rows of a body are its gates and the loops in it.
    loops = [row[0] == _LOOP_GATE for row in rows]
    written = []
    for at, row in enumerate(rows):
        first, last = places[at], places[at + 1]
        if loops[at]:
            stop = at + 1 + row[5]
            end = added[first - 1][2] if first else 0
            written.append(_ROW.pack(_LOOP_GATE, 0, end, row[3], 0, places[stop] - first + sum(loops[at + 1:stop])))
        else:
            written += [_ROW.pack(*new[:4], new[4] | own, body) for new, (own, body) in zip(added[first:last], bits[first:last])]
    made.rows, made.folded = bytearray(b"".join(written)), True
    return out


def _rounds(rows, loops):
    """How often each row runs."""
    from ._tls import np
    times = np.ones(len(rows))
    for row in np.flatnonzero(loops).tolist():
        times[row + 1:row + 1 + int(rows["body"][row])] *= float(rows["param"][row])
    return times


def _holds_table(value) -> bool:
    """Whether the params of a slot (see _OperationStore.params) hold a dict."""
    if type(value) is dict:
        value = tuple([value[name] for name in value])
    return any([type(item) is dict for item in value]) if type(value) is tuple else type(value) is dict


def _pairs_of(store, block):
    from ._tls import np
    ends = np.frombuffer(bytes(memoryview(store.term_ends)[8 * max(block - 1, 0):8 * block + 8]), dtype=np.int64)
    start, end = (int(ends[0]), int(ends[1])) if block else (0, int(ends[0]))
    return np.frombuffer(bytes(memoryview(store.terms)[16 * start:16 * end]), dtype=np.int64).tolist()
