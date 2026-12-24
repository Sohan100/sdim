"""
`==` of two circuits whose instructions have not been made, from their arrays.  Loops stay loops: a part that both
circuits repeat is compared once, however the two cut it into loops, and no instruction is made.
"""
from __future__ import annotations

import sys
from math import gcd

from ._signals import raised_by_signal_handler
from .circuit import _LOOP_GATE, _NO_PARAMS, _ROW_TYPE, _terms_params

# A part of at most so many operations is written out and compared as arrays.
_PIECE = 1 << 16


class _Unknown(Exception):
    """A parameter that has no key to compare it by."""


def _key(value):
    """Something that is equal for two values of parameters if `==` in a dict or a list says so of the values."""
    kind = type(value)
    if kind in (str, int, float, bool, type(None), complex):
        return value
    if kind is dict:
        return dict, frozenset([(_key(name), _key(value[name])) for name in value])
    if kind is list or kind is tuple:
        return kind, tuple([_key(item) for item in value])
    raise _Unknown


class _Calls:
    """The calls of a store: the numbers that two stores compare, and where its loops are."""

    def __init__(self, store, keys, tables):
        from ._tls import np
        rows = self.rows = np.frombuffer(bytes(store.rows), dtype=_ROW_TYPE)
        end = int(rows["end"][-1]) if len(rows) else 0
        self.qudits = np.frombuffer(bytes(memoryview(store.qudits)[:8 * end]), dtype=np.int64)
        self.targets = np.frombuffer(bytes(memoryview(store.targets)[:8 * end]), dtype=np.int64)
        self.ends = np.concatenate(([0], rows["end"]))
        self.keys = np.repeat(self._row_keys(store, keys, tables), np.diff(self.ends))
        self.loops = np.flatnonzero(rows["gate"] == _LOOP_GATE)
        # The operations up to each loop with the rounds of the loops before it, for lengths of parts.
        self.lengths, self.made = {}, {}

    def _row_keys(self, store, keys, tables):
        """The number in `keys` of what the operations of each row have in common, 0 for a loop."""
        from ._tls import np
        rows, found = self.rows, np.zeros(len(self.rows), dtype=np.int64)
        calls = np.flatnonzero(rows["gate"] != _LOOP_GATE)
        if not len(calls):
            return found
        chosen = rows[calls]
        columns = np.stack([chosen["head"].astype(np.int64), chosen["param"], (chosen["kind"] & 3).astype(np.int64)])
        order = np.lexsort(columns)
        sorted_columns = columns[:, order]
        new = np.concatenate(([True], (sorted_columns[:, 1:] != sorted_columns[:, :-1]).any(axis=0)))
        ends = np.frombuffer(bytes(store.term_ends), dtype=np.int64).tolist()
        terms, heads, params = bytes(store.terms), [], store.params
        for gate_data, gate_id, name, gate_name, names, fixed in store.heads:
            for table, known in enumerate(tables):
                if known is gate_data or known == gate_data:
                    break
            else:
                table = len(tables)
                tables.append(gate_data)
            heads.append((table, gate_id, name, gate_name))
        numbers, sums = [], {}
        for head, param, kind in sorted_columns[:, new].T.tolist():
            if param == _NO_PARAMS:
                key = _key({})
            elif param <= -2:
                pairs = terms[16 * (ends[-3 - param] if param < -2 else 0):16 * ends[-2 - param]]
                # The same sum in calls of one kind has one text.
                key = sums.get((head, pairs))
                if key is None:
                    key = sums[head, pairs] = _key(_terms_params(store.heads[head], np.frombuffer(pairs, dtype=np.int64).tolist()))
            else:
                value = params[param]
                if type(value) is not dict:
                    names = store.heads[head][4]
                    value = dict(zip(names, value if type(value) is tuple else (value,)))
                key = _key(value)
            numbers.append(keys.setdefault((heads[head], kind, key), len(keys) + 1))
        found[calls[order]] = np.array(numbers, dtype=np.int64)[np.cumsum(new) - 1]
        return found

    def length(self, start, stop) -> int:
        """The number of operations of the rows start to stop, all rounds included."""
        known = self.lengths.get((start, stop))
        if known is None:
            known, row = 0, start
            while row < stop:
                loop = self.next_loop(row, stop)
                known += int(self.ends[loop] - self.ends[row])
                if loop < stop:
                    after = loop + 1 + int(self.rows["body"][loop])
                    times = int(self.rows["param"][loop])
                    known += times * self.length(loop + 1, after) if times else 0
                    loop = after
                row = loop
            self.lengths[start, stop] = known
        return known

    def next_loop(self, row, stop) -> int:
        """The first loop from a row on, or stop."""
        at = int(self.loops.searchsorted(row))
        return min(int(self.loops[at]), stop) if at < len(self.loops) else stop

    def arrays(self, start, stop, times=1):
        """The keys, qudits and targets of the operations of some rows, that often one after the other."""
        from ._tls import np
        made = self.made.get((start, stop))
        if made is None:
            parts, row = [], start
            while row < stop:
                loop = self.next_loop(row, stop)
                if loop > row:
                    first, last = int(self.ends[row]), int(self.ends[loop])
                    parts.append((self.keys[first:last], self.qudits[first:last], self.targets[first:last]))
                if loop < stop:
                    after = loop + 1 + int(self.rows["body"][loop])
                    if self.rows["param"][loop]:
                        parts.append(self.arrays(loop + 1, after, int(self.rows["param"][loop])))
                    loop = after
                row = loop
            made = parts[0] if len(parts) == 1 else tuple([np.concatenate([part[i] for part in parts] or [self.keys[:0]])
                                                           for i in range(3)])
            self.made[start, stop] = made
        return made if times == 1 else tuple([np.tile(part, times) for part in made])


class _Place:
    """A place in the operations of a store. `parts` lists what comes from there on, as [start, stop, times, skipped]."""

    def __init__(self, calls, parts):
        self.calls, self.parts = calls, parts

    def copy(self):
        return _Place(self.calls, [[*part] for part in self.parts])

    def first(self):
        """The part that comes next: (operations of a round, rounds, operations of the first round that are behind), or None."""
        parts = self.parts
        while parts:
            start, stop, times, skipped = parts[-1]
            size = self.calls.length(start, stop)
            if not size or not times:
                parts.pop()
                continue
            return size, times, skipped
        return None

    def skip(self, count):
        """Goes on by that many operations of the next part, which has at least as many."""
        part = self.parts[-1]
        size = self.calls.length(part[0], part[1])
        rounds, part[3] = divmod(part[3] + count, size)
        part[2] -= rounds

    def piece(self):
        """Arrays of the next operations, none of them past the next part.  At least one, unless this is the end."""
        while self.first() is not None:
            start, stop, times, skipped = part = self.parts[-1]
            size = self.calls.length(start, stop)
            if size <= _PIECE:
                made = self.calls.arrays(start, stop, min(times, _PIECE // size))
                return made if not skipped else tuple([column[skipped:] for column in made])
            if times > 1:
                # One round for itself, and the others behind it.
                part[2], part[3] = times - 1, 0
                self.parts.append([start, stop, 1, skipped])
                continue
            self.parts.pop()
            loop = self.calls.next_loop(start, stop)
            if loop > start:
                own = int(self.calls.ends[loop] - self.calls.ends[start])
                if skipped < own:
                    first = int(self.calls.ends[start]) + skipped
                    last = min(first + _PIECE, int(self.calls.ends[loop]))
                    if loop == stop:        # rows without loops: they stay one part, of which this is some
                        self.parts.append([start, stop, 1, skipped])
                    else:
                        self.parts += [[loop, stop, 1, 0], [start, loop, 1, skipped]]
                    return self.calls.keys[first:last], self.calls.qudits[first:last], self.calls.targets[first:last]
                self.parts.append([loop, stop, 1, skipped - own])
                continue
            after = loop + 1 + int(self.calls.rows["body"][loop])
            rounds, body = int(self.calls.rows["param"][loop]), self.calls.length(loop + 1, after)
            if skipped < rounds * body:
                self.parts += [[after, stop, 1, 0], [loop + 1, after, rounds - skipped // body, skipped % body]]
            else:
                self.parts.append([after, stop, 1, skipped - rounds * body])
        return None


def _loop_first(place):
    """Opens the next part until it repeats, or is small, or starts with rows of its own.  Gives what first() does."""
    while True:
        found = place.first()
        if found is None:
            return None
        size, times, skipped = found
        if times > 1 or size <= _PIECE or skipped:
            return found
        start, stop, _, _ = place.parts[-1]
        loop = place.calls.next_loop(start, stop)
        if loop > start:
            return found
        place.parts.pop()
        after = loop + 1 + int(place.calls.rows["body"][loop])
        place.parts += [[after, stop, 1, 0], [loop + 1, after, int(place.calls.rows["param"][loop]), 0]]


def _same(a, b, count) -> bool:
    """Whether the next `count` operations at two places are equal.  Moves both on by them."""
    while count:
        x, y = _loop_first(a), _loop_first(b)
        if x[1] > 1 and y[1] > 1:
            both = min(x[0] * x[1] - x[2], y[0] * y[1] - y[2], count)
            # Two sequences that repeat after m and n operations are the same if they agree on the first m + n - gcd(m, n),
            # and a loop repeats so from any place in a round on.
            enough = x[0] if x[0] == y[0] else x[0] + y[0] - gcd(x[0], y[0])
            if enough < both and both > _PIECE:
                if not _same(_Place(a.calls, [[*a.parts[-1]]]), _Place(b.calls, [[*b.parts[-1]]]), enough):
                    return False
                a.skip(both)
                b.skip(both)
                count -= both
                continue
        left, right = a.piece(), b.piece()
        size = min(len(left[0]), len(right[0]), count)
        for p, q in zip(left, right):
            if (p[:size] != q[:size]).any():
                return False
        a.skip(size)
        b.skip(size)
        count -= size
    return True


def _same_arrays(one, other) -> bool:
    """Whether two stores hold the same arrays.  If not, their operations can still be equal."""
    if any([getattr(one, name) != getattr(other, name) for name in ("rows", "terms", "term_ends")]):
        return False
    end = int.from_bytes(one.rows[-24:-16], sys.byteorder) * 8 if one.rows else 0
    try:
        return (all([memoryview(getattr(one, name))[:end] == memoryview(getattr(other, name))[:end] for name in ("qudits", "targets")])
                and one.heads == other.heads and one.params == other.params)
    except Exception as caught:  # noqa: BLE001     # parameters that do not compare to True or False, as in _key
        if raised_by_signal_handler(caught):
            raise
        return False


def equal_calls(one, other):
    """
    Whether two stores (see _OperationStore.folded_store) give equal lists of instructions, or None where only the
    lists can tell: with a call the arrays do not hold, or a parameter of another type.
    """
    for store in (one, other):
        if store.odd or store.pending or store.open_loops:
            return None
    if _same_arrays(one, other):
        return True
    keys, tables = {}, []
    try:
        x, y = _Calls(one, keys, tables), _Calls(other, keys, tables)
    except _Unknown:
        return None
    count = x.length(0, len(x.rows))
    if count != y.length(0, len(y.rows)):
        return False
    return _same(_Place(x, [[0, len(x.rows), 1, 0]]), _Place(y, [[0, len(y.rows), 1, 0]]), count)
