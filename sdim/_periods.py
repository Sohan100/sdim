"""
Finds loops in a circuit that was written without them.

`find_periods(circuit)` returns the stretches of rows that are one body written `count` times, so
that the caller can keep the body once.  A row is one add_gate call of the circuit's arrays (see
native/circuit-store.md), or one instruction where the circuit holds a list.  Two rows are equal
when they have the same gate, qudits, targets and parameters, with measurement records read as
lookbacks from the row: rec[7] after 8 records equals rec[15] after 16.  A parameter "coords" (a
sequence of numbers) of a detector may move by one vector per round, the same vector for every
detector of the loop.

The search has two steps.  The first is a filter on one 64-bit number per row (gate, operand count,
first qudit, first target).  A loop that leaves out at least `need` rows (need = max(min_saved,
n // 8) for n rows) has `need` rows in a row that equal the row one period later, so one of a
bounded number of probes falls inside it.  Each probe lists the rows like it and measures how far
each distance holds.  Without a loop this is a fixed number of array passes.  The second step
compares every row of a candidate with the body it would come from.  Only what passes it is
returned, so a filter mistake costs time and never gives a wrong loop.  A loop can be missed: one
that leaves out fewer than `need` rows, and one that the probes do not reach.

A LOGICAL_OBSERVABLE is never in a body.  The rows before and after it are searched on their own.

With sdim._native, native/src/periods.cpp first says whether there can be a loop at all, in one pass.
A circuit without a repeat stops there.  Below a number of rows nothing is searched.
"""

from __future__ import annotations

from array import array
from typing import NamedTuple

from .circuit import _NATIVE_STORE, _ROW_TYPE, _OperationStore, _terms_params, operations_of
from .gatedata import GateData
from .program import _record_template, _resolve_record_references
from ._tls import np

__all__: list = []


class Period(NamedTuple):
    """
    Rows start to start + length * count of a circuit, the same `length` rows `count` times.

    Attributes:
        start (int): The first row, counted from the start of the circuit, or from the start of the
            body that holds the loop for a loop in `body`.
        length (int): Rows of the body.
        count (int): Rounds, at least 2.
        shift (tuple): What each round adds to the "coords" of the one before, () without coords.  Only
            the coords of detectors move: those of round k are those of round 0 plus k times the shift,
            computed in one step.
        body (tuple): The loops found inside the body, as Periods counted from the body's start.
    """
    start: int
    length: int
    count: int
    shift: tuple = ()
    body: tuple = ()


_DETECTOR, _OBSERVABLE, _MEASURE = 19, 20, (14, 15)
_FEEDBACK, _DECISION = GateData().get_gate_id("FEEDBACK"), GateData().get_gate_id("DECISION")
_EXPECTATION = GateData().get_gate_id("PAULI_EXPECTATION")    # declared once per index, so no two rows are equal
_RECORD_GATES = (_DETECTOR, _FEEDBACK, _DECISION, _EXPECTATION)      # their parameters name records
_UNKNOWN = -2 ** 63
_PEEK = 256             # rows from the end of a chunk searched for a noise row that differs
_WINDOW = 8             # rows a probe compares before it takes a distance as a candidate
_CANDIDATES = 8         # distances tried per probe
_MULTIPLES = 2          # p, 2p, ... tried where the rows at distance p differ in their parameters
_LOOK = 2048            # the most rows of a window in which hopeless looks for a noise row that differs
_DEPTH = 8              # loops inside loops
_FRACTION = 8            # a loop must also leave out this part of the rows around it
# Below this many rows nothing is searched, since keeping a loop could not pay.  A folded error model
# takes the same time for any number of rounds: 0.14 to 0.5 ms in C++ (repetition d = 9, surface d = 3
# and 5) and 3 to 27 ms as a Python prototype.  The model of 1,000 rows written out takes 0.2 to 0.4 ms
# natively.  The limit is the same with and without sdim._native, so that both find the same loops.
# Without it the search of 1,000 rows with no loop costs up to about 13 % of the error model.
_MIN_ROWS = 1000


def _value_key(value, arrays: dict):
    """A hashable value that is equal for two parameter values only when every simulator reads them alike."""
    kind = type(value)
    if kind in (int, str, bool, type(None)):
        return kind, value
    if kind is float:
        return kind, value.hex()
    if kind in (tuple, list):
        return kind, tuple(_value_key(v, arrays) for v in value)
    if kind is dict:
        return kind, tuple((k, _value_key(v, arrays)) for k, v in value.items())
    if isinstance(value, np.ndarray) and value.dtype != object:
        key = arrays.get(id(value))
        if key is None:
            key = arrays[id(value)] = (kind, value.dtype.str, value.shape, value.tobytes())
        return key
    if isinstance(value, np.generic):
        return kind, value.tobytes()
    return "object", id(value)


def _exact_coords(value) -> tuple | None:
    """The coords as floats, None unless they are numbers that floats hold exactly."""
    if not isinstance(value, (tuple, list, np.ndarray)):
        return None
    out = []
    for v in value:
        if isinstance(v, (int, np.integer)):
            if not -2 ** 53 <= v <= 2 ** 53:
                return None
        elif not (isinstance(v, (float, np.floating)) and np.asarray(v).itemsize <= 8):
            return None
        out.append(float(v))
    return tuple(out)


def _first_rows(slots, rows, known):
    """The slots that `known` has no number for, with one row of each (slot -1 is known[-1])."""
    wanted = known[slots] == _UNKNOWN
    slots, at = np.unique(slots[wanted], return_index=True)
    return slots, rows[wanted][at]


class _Rows:
    """
    The rows of a circuit.  `sig` is the filter's number per row, made for every circuit.  The
    columns of the exact comparison are made by `columns`, only once the filter has found a
    candidate.  `equal(rows, p)` is that comparison, apart from coords, which `coords_rounds` checks.
    """

    def __init__(self, sig, make_columns):
        self.n = len(sig)
        self.sig = sig
        self._make_columns = make_columns
        self.gates = None
        self._records = None
        self._pid = None
        self._coords = {}
        self._keys = {}
        self._arrays = {}
        self.noise = None           # row -> its parameters where they can be had without the columns

    def columns(self):
        if self.gates is not None:
            return
        gates, heads, kinds, ends, qudits, targets, params_of, slots, slot_count = self._make_columns()
        self.gates, self.heads, self.kinds = gates, heads, kinds
        self.starts = np.concatenate(([0], ends[:-1])) if len(ends) else ends
        self.counts = ends - self.starts
        self.qudits, self.targets = qudits, targets
        self.params_of = params_of                  # row -> (params dict or None, extra key)
        # Rows with one slot have one parameter value, so rows that read no record share its number:
        # one entry per slot, and the last one for -1, the rows without parameters.  The slots below
        # it (sums kept as numbers) belong to detectors, which are read row by row.
        self.slots = slots
        self._slot_ids = None if slots is None else np.full(slot_count + 1, _UNKNOWN)

    def hopeless(self, a: int, b: int, p: int, need: int) -> bool:
        """
        Whether [a, b) holds no `need` rows in a row that each equal the row p later, nor the row 2p
        later, as told from the noise rows without the columns.  Windows are placed so that any `need`
        rows in a row hold a whole one, and each must hold a noise row that differs at both distances.
        So True never hides a loop, and the loops found are those found without this check.
        """
        if self.noise is None or self.gates is not None:
            return False
        window = min(need // 2, _LOOK)
        if not window:
            return False
        # The last window ends by b: a later start is past the one that the last `need` rows need.
        for at in range(a, b - window + 1, need - window + 1):
            for row in range(at, at + window):
                params = self.noise(row)
                if not params:
                    continue
                key = _value_key(params, self._arrays)
                for later in (row + p, row + 2 * p):
                    other = self.noise(later) if later < self.n else None
                    if other is not None and _value_key(other, self._arrays) == key:
                        break
                else:
                    break
            else:
                return False
        return True

    # -- the exact comparison ----------------------------------------------------------------
    def records_before(self):
        if self._records is None:
            measured = np.where((self.gates == _MEASURE[0]) | (self.gates == _MEASURE[1]), self.counts, 0)
            self._records = np.cumsum(measured) - measured
        return self._records

    def _param_id(self, row: int) -> int:
        """A number equal for rows with equal parameters; -1 - row for one that equals nothing."""
        params, extra = self.params_of(row)
        if self.gates[row] == _EXPECTATION:
            return -1 - row
        if not params:
            key = extra
        else:
            gate = int(self.gates[row])
            items = []
            for name, value in params.items():
                if name == "coords" and gate == _DETECTOR:
                    coords = _exact_coords(value)
                    if coords is None:
                        return -1 - row
                    self._coords[row] = coords
                    items.append((name, len(self._coords[row])))
                elif name == "expr" and gate in (_DETECTOR, _OBSERVABLE):
                    found = self._expression(str(value), int(self.records_before()[row]))
                    if found is None:
                        return -1 - row
                    items.append((name, found))
                elif name == "rec" and gate in (_FEEDBACK, _DECISION):
                    if type(value) is not int:
                        return -1 - row
                    records = int(self.records_before()[row])
                    lookback = value - records if value >= 0 else value
                    if not -records <= lookback < 0:
                        return -1 - row
                    items.append((name, lookback))
                else:
                    items.append((name, _value_key(value, self._arrays)))
            key = (extra, tuple(items))
        found = self._keys.get(key)
        if found is None:
            found = self._keys[key] = len(self._keys)
        return found

    @staticmethod
    def _expression(source: str, records: int):
        """
        The lookbacks of a sum of records, or (expression with its records numbered in order of use,
        their lookbacks) for any other expression, or None where a record does not exist.
        """
        lookbacks = []
        for part in source.split(" + "):
            digits = part[4:-1]
            if not (part[:4] == "rec[" and part[-1:] == "]" and digits.isascii()
                    and (digits.isdigit() or digits[:1] == "-" and digits[1:].isdigit())):
                break
            k = int(digits)
            if not -records <= k < records:
                return None
            lookbacks.append(k if k < 0 else k - records)     # rec[-0] is record 0
        else:
            return tuple(lookbacks)
        template = _record_template(source)
        if template is not None and records >= template[2]:
            text, arguments, needed, shift = template
            base = needed if shift else records
            return text, tuple(a - base for a in arguments)
        try:
            text, arguments = _resolve_record_references(source, records, "DETECTOR")
        except ValueError:
            return None
        return text, tuple(a - records for a in arguments)

    def param_ids(self, rows):
        """The parameter numbers of the rows (an index array), worked out when first asked."""
        if self._pid is None:
            self._pid = np.full(self.n, _UNKNOWN)
        pid = self._pid
        unknown = rows[pid[rows] == _UNKNOWN]
        if self.slots is not None and len(unknown):
            gates = self.gates[unknown]
            shared = ~((gates == _DETECTOR) | (gates == _OBSERVABLE) | (gates == _FEEDBACK) | (gates == _DECISION)
                       | (gates == _EXPECTATION))
            plain = unknown[shared]
            slots = self.slots[plain]
            by_slot = self._slot_ids
            for slot, row in zip(*(x.tolist() for x in _first_rows(slots, plain, by_slot))):
                by_slot[slot] = self._param_id(row)
            pid[plain] = by_slot[slots]
            unknown = unknown[~shared]
        for row in unknown.tolist():
            pid[row] = self._param_id(row)
        return pid[rows]

    def static_equal(self, rows, p: int):
        """Whether each of the rows has the gate and operands of the row p before it."""
        other = rows - p
        same = ((self.gates[rows] == self.gates[other]) & (self.heads[rows] == self.heads[other])
                & (self.kinds[rows] == self.kinds[other]) & (self.counts[rows] == self.counts[other]))
        at = np.flatnonzero(same)
        counts = self.counts[rows[at]]
        if not len(at):
            return same
        ends = np.cumsum(counts)
        entries = np.repeat(self.starts[rows[at]] - (ends - counts), counts) + np.arange(ends[-1])
        gap = np.repeat(self.starts[rows[at]] - self.starts[other[at]], counts)
        differs = ((self.qudits[entries] != self.qudits[entries - gap])
                   | (self.targets[entries] != self.targets[entries - gap]))
        if differs.any():
            same[at[np.searchsorted(ends, np.flatnonzero(differs), side="right")]] = False
        return same

    def equal(self, lo: int, hi: int, p: int):
        """Whether row i equals row i - p, for i in [lo, hi)."""
        rows = np.arange(lo, hi)
        same = self.static_equal(rows, p)
        at = rows[same]
        same[same] = self.param_ids(at) == self.param_ids(at - p)
        return same

    def mismatch(self, lo: int, hi: int, p: int) -> int:
        """
        A row in [lo, hi) that differs from row i - p, or -1 if none does.  The last few noise rows
        are tried on their own first, so that rounds that differ in a probability are told apart
        without reading the rest of the rows.
        """
        if self.slots is not None:
            rows = np.arange(max(lo, hi - _PEEK), hi)
            gates = self.gates[rows]
            noise = rows[(self.slots[rows] >= 0) & (gates != _DETECTOR) & (gates != _OBSERVABLE)
                         & (gates != _FEEDBACK) & (gates != _DECISION) & (gates != _EXPECTATION) & (self.gates[rows - p] == gates)]
            for row in noise[:-3:-1].tolist():
                if self._param(row) != self._param(row - p):
                    return row
        miss = np.flatnonzero(~self.equal(lo, hi, p))
        return lo + int(miss[-1]) if len(miss) else -1

    def _param(self, row: int) -> int:
        """param_ids for one row."""
        if self._pid is None:
            self._pid = np.full(self.n, _UNKNOWN)
        found = self._pid[row]
        if found == _UNKNOWN:
            found = self._pid[row] = self._param_id(row)
        return found

    def exact_runs(self, lo: int, hi: int, p: int, need: int) -> list:
        """
        The maximal stretches [a, b) of [lo, hi), b - a >= need, where row i equals row i - p.  A
        stretch is looked for from the end of the next `need` rows backwards, so that rows before a
        difference are not compared.
        """
        runs = []
        position = lo
        while position + need <= hi:
            top = position + need
            bad = -1
            step = 256
            while top > position and bad < 0:
                bottom = max(position, top - step)
                bad = self.mismatch(bottom, top, p)
                top, step = bottom, step * 4
            if bad >= 0:
                position = bad + 1
                continue
            end = position + need
            step = 64
            while end < hi:
                top = min(hi, end + step)
                miss = np.flatnonzero(~self.equal(end, top, p))
                if len(miss):
                    end += int(miss[0])
                    break
                end, step = top, step * 4
            runs.append((position, end))
            position = end + 1
        return runs

    def coords_rounds(self, start: int, p: int, count: int):
        """
        (rounds, shift): how many of the `count` rounds from `start` have the coords of the first
        round plus their number times `shift`.
        """
        if not self._coords:
            return count, ()
        rows = [row for row in range(start, start + p) if row in self._coords]
        if not rows:
            return count, ()
        base = [self._coords[row] for row in rows]
        shift = tuple(b - a for a, b in zip(base[0], self._coords[rows[0] + p]))
        for k in range(1, count):
            for row, first in zip(rows, base):
                got, want = self._coords[row + k * p], tuple(v + k * s for v, s in zip(first, shift))
                # 0.0 == -0.0, but the two print differently.
                if got != want or 0.0 in got and tuple(map(repr, got)) != tuple(map(repr, want)):
                    return k, shift
        return count, shift

    # -- the filter ---------------------------------------------------------------------------
    def sig_extent(self, i: int, p: int, lo: int, hi: int):
        """The maximal [a, b) around i with sig[k] == sig[k + p] for k in it, lo <= k < hi - p."""
        sig = self.sig
        end, step = i, 64
        while end < hi - p:
            top = min(hi - p, end + step)
            miss = sig[end:top] != sig[end + p:top + p]
            first = miss.argmax()
            if miss[first]:
                end += int(first)
                break
            end, step = top, step * 4
        start, step = i, 64
        while start > lo:
            bottom = max(lo, start - step)
            miss = sig[bottom:start] != sig[bottom + p:start + p]
            last = miss[::-1].argmax()
            if miss[len(miss) - 1 - last]:
                start -= int(last)
                break
            start, step = bottom, step * 4
        return start, end

    def candidates(self, lo: int, hi: int, need: int) -> list:
        """The loops of rows [lo, hi) that the probes find, checked, as (saved, p, start, count, shift)."""
        sig = self.sig
        window = max(1, min(_WINDOW, need // 2))
        found, tried = [], {}
        for i in range(lo, hi - window, need - window + 1):
            later = np.flatnonzero(sig[i + 1:hi - window + 1] == sig[i]) + i + 1
            for k in range(1, window):
                if not len(later):
                    break
                later = later[sig[later + k] == sig[i + k]]
            at = 0
            for _ in range(_CANDIDATES):
                if at >= len(later):
                    break
                p = int(later[at]) - i
                spans = tried.setdefault(p, [])
                span = next((s for s in spans if s[0] <= i < s[1]), None)
                if span is None:
                    a, b = self.sig_extent(i, p, lo, hi)
                    spans.append((a, max(b, i + 1)))
                    if b - a >= max(need, p) and not self.hopeless(a, b, p, need):
                        self._check(a, b, p, hi, need, found)
                else:
                    a, b = span
                # The distances whose rows lie in this stretch are multiples of p: go past them.
                at = int(np.searchsorted(later, b + p - window, side="right")) if b - a >= p else at + 1
                if at < len(later) and int(later[at]) - i <= p:
                    at = int(np.searchsorted(later, i + p, side="right"))
        return found

    def _check(self, a: int, b: int, p: int, hi: int, need: int, found: list) -> None:
        """Adds to `found` the exact loops at distance p (or a multiple) in the stretch [a, b + p)."""
        end = min(hi, b + p)
        self.columns()
        for multiple in range(1, _MULTIPLES + 1):
            q = multiple * p
            if a + q + max(need, q) > end:
                return
            runs = self.exact_runs(a + q, end, q, max(need, q))
            added = False
            for first, last in runs:
                start = first - q
                count, shift = self.coords_rounds(start, q, (last - first) // q + 1)
                if (count - 1) * q >= need and count >= 2:
                    found.append(((count - 1) * q, q, start, count, shift))
                    added = True
            if added:
                return

    def loops(self, lo: int, hi: int, min_saved: int, depth: int = 0) -> list:
        """The Periods of rows [lo, hi), in order and not overlapping, counted from lo."""
        need = max(min_saved, (hi - lo) // _FRACTION)
        if hi - lo < 2 * need or depth >= _DEPTH:
            return []
        found = self.candidates(lo, hi, need)
        if not found:
            return []
        found.sort(key=lambda c: (-c[0], c[1], c[2]))
        chosen = []                     # (start, end, p, count, shift), not overlapping
        for _, p, start, count, shift in found:
            end = start + p * count
            # What the loops chosen before leave of it.  The stretch is periodic, so any row of it
            # can start the body.
            free = [(start, end)]
            for s, e, *_ in chosen:
                free = [piece for x, y in free for piece in ((x, min(y, s)), (max(x, e), y)) if piece[1] > piece[0]]
            for x, y in free:
                rounds, moved = (y - x) // p, shift
                if x != start and rounds >= 2:
                    # The coords were checked from `start`; from x the sums may differ in the last bit.
                    rounds, moved = self.coords_rounds(x, p, rounds)
                if rounds >= 2 and (rounds - 1) * p >= need:
                    chosen.append((x, x + rounds * p, p, rounds, moved))
        chosen.sort()
        result = []
        previous = lo
        for start, end, p, count, shift in chosen:
            result += self._shifted(previous, start, lo, min_saved, depth)
            body = tuple(self.loops(start, start + p, min_saved, depth + 1))
            result.append(Period(start - lo, p, count, shift, body))
            previous = end
        if chosen:
            result += self._shifted(previous, hi, lo, min_saved, depth)
        return result

    def _shifted(self, lo: int, hi: int, base: int, min_saved: int, depth: int) -> list:
        """The loops of a stretch between loops, counted from base."""
        return [loop._replace(start=loop.start + lo - base) for loop in self.loops(lo, hi, min_saved, depth + 1)]


def _signature(gates, last_operands):
    """The filter's number of each row, from its gate and its last qudit (0 for a row without one)."""
    sig = last_operands.astype(np.int64)
    sig &= 0x3FFFFF
    sig <<= 40
    sig ^= gates
    return sig


def _from_arrays(store) -> _Rows:
    """The rows of a store whose calls are all in its arrays."""
    count = len(store.rows) >> 5
    # A row is four int64: (gate, head), end, slot of params, (kind, body).  The filter reads the
    # buffers in place; the copies are made for a candidate only.
    words = np.frombuffer(store.rows, dtype=np.int64, count=4 * count).reshape(-1, 4)
    ends = words[:, 1]
    size = int(ends[-1]) if count else 0
    operands = np.frombuffer(store.qudits, dtype=np.int64, count=size)
    gates = words[:, 0] & 0xFFFFFFFF            # the high half is the head
    if size:
        last = operands[ends - 1]
        last[np.diff(ends, prepend=0) == 0] = 0
        sig = _signature(gates, last)
    else:
        sig = gates
    del words, ends, operands           # a viewed buffer cannot grow

    def columns():
        rows = np.frombuffer(bytes(store.rows[:32 * count]), dtype=_ROW_TYPE)
        qudits = np.frombuffer(bytes(store.qudits[:8 * size]), dtype=np.int64)
        targets = np.frombuffer(bytes(store.targets[:8 * size]), dtype=np.int64)
        # Heads that hold the same are one.
        made, canon = {}, []
        for head in store.heads:
            gate_data, _, name, gate_name, _, _ = head
            key = (id(gate_data), gate_name.upper(), name)
            canon.append(made.setdefault(key, len(made)))
        heads = np.array(canon or [0], dtype=np.int64)[rows["head"]]
        head_list, slots, params = rows["head"], rows["param"], store.params
        terms, term_ends = store.terms, store.term_ends

        def params_of(row):
            slot = int(slots[row])
            if slot == -1:
                return None, None
            head = store.heads[head_list[row]]
            keys = head[4]
            if slot >= 0:
                value = params[slot]
                if type(value) is dict:
                    return value, None
                return dict(zip(keys, value)) if type(value) is tuple else {keys[0]: value}, None
            # A sum of records kept as numbers (see _OperationStore._append_terms).
            block = -2 - slot
            first = int.from_bytes(term_ends[8 * block - 8:8 * block], "little", signed=True) if block else 0
            last = int.from_bytes(term_ends[8 * block:8 * block + 8], "little", signed=True)
            pairs = np.frombuffer(bytes(terms[16 * first:16 * last]), dtype=np.int64)
            return _terms_params(head, array("q", pairs.tolist())), None

        return (rows["gate"].astype(np.int64), heads, (rows["kind"] & 3).astype(np.int64), rows["end"].astype(np.int64),
                qudits, targets, params_of, slots, len(params))

    found = _Rows(sig, columns)
    return found


def _from_tuples(blocks) -> _Rows:
    """
    The rows of calls given as (qudits, targets, gate id, kind, params, gate_data, gate name, table
    name).  The columns are made only for a candidate, and raise OverflowError or TypeError for
    indices that do not fit in int64.
    """
    count = len(blocks)
    sig = _signature(np.fromiter((block[2] for block in blocks), np.int64, count),
                     np.fromiter((block[0][-1] & 0x3FFFFF if block[3] & 1 and block[0] else 0 for block in blocks),
                                 np.int64, count))

    def columns():
        made = {}
        gates, heads, kinds, ends, qudits, targets = [], [], [], [], [], []
        end = 0
        for controls, block_targets, gate_id, kind, _, gate_data, gate_name, name in blocks:
            n = len(controls) if kind & 1 else 1
            qudits += controls if kind & 1 else [0] * n
            targets += block_targets if kind & 2 else [0] * n
            end += n
            ends.append(end)
            gates.append(gate_id)
            kinds.append(kind)
            heads.append(made.setdefault((id(gate_data), gate_name, name), len(made)))
        exact = [np.array(x, dtype=np.int64) for x in (gates, heads, kinds, ends, qudits, targets)]
        return (*exact, lambda row: (blocks[row][4], None), None, 0)

    def noise(row):
        block = blocks[row]
        return None if block[2] in _RECORD_GATES or block[2] == _OBSERVABLE else block[4]

    found = _Rows(sig, columns)
    found.noise = noise
    return found


def _from_list(operations) -> _Rows:
    """The rows of a list of instructions, one each; qudit and target are None where the gate has none."""
    return _from_tuples([([op.qudit_index], None if op.target_index is None else [op.target_index], op.gate_id,
                          (op.qudit_index is not None) + 2 * (op.target_index is not None), op.params, op.gate_data,
                          op.gate_name, op.name) for op in operations])


def _search(rows: _Rows, min_saved: int) -> tuple:
    """The loops of all rows, none across a LOGICAL_OBSERVABLE."""
    barriers = np.flatnonzero((rows.sig & 0xFFFFFFFF) == _OBSERVABLE)   # the gate is the low half
    edges = np.concatenate(([-1], barriers, [rows.n]))
    lows, highs = edges[:-1] + 1, edges[1:]
    long = highs - lows >= 2 * min_saved
    return tuple(loop._replace(start=loop.start + lo)
                 for lo, hi in zip(lows[long].tolist(), highs[long].tolist())
                 for loop in rows.loops(lo, hi, min_saved))


def _search_tuples(make, calls, min_saved: int) -> tuple:
    """_search on rows made from tuples, () for indices that do not fit in int64."""
    try:
        return _search(make(calls), min_saved)
    except (OverflowError, TypeError):
        return ()


def find_periods(circuit, min_saved: int = 8, min_rows: int | None = None) -> tuple:
    """
    The loops of a circuit written without loops.

    Args:
        circuit (Circuit): The circuit, which is not changed.
        min_saved (int): The fewest rows a loop must leave out, length * (count - 1).  In a long
            circuit a loop must also leave out an eighth of the rows around it.
        min_rows (int, optional): A circuit of fewer rows is not searched. Defaults to 1,000.

    Returns:
        tuple: Periods in order of their start, not overlapping (see the module docstring for the
            unit and for what equal rows are).  Empty for a circuit that already holds loops.
    """
    operations = operations_of(circuit)
    min_saved = max(1, min_saved)
    native = _NATIVE_STORE[0]
    if min_rows is None:
        min_rows = _MIN_ROWS
    if type(operations) is not _OperationStore:
        return () if len(operations) < min_rows else _search_tuples(_from_list, operations, min_saved)
    # The lock is held for the whole search: the exact columns are read from the store when needed.
    with operations:
        if operations.folded or (len(operations.rows) >> 5) + len(operations.pending) < min_rows:
            return ()
        if native is None:
            # The calls are read as they are: packing them would cost more than the search.
            return _search_tuples(_from_tuples, operations._tuples(), min_saved)
        if operations.pending:
            operations._pack()          # appended before the extension was loaded
        if operations.odd:
            return _search_tuples(_from_tuples, operations._tuples(), min_saved)
        if not native.periods_maybe(operations, min_saved, _OBSERVABLE, _RECORD_GATES):
            return ()
        return _search(_from_arrays(operations), min_saved)
