"""
The numba twin of native/src/record_relations.cpp and native/src/record_rows.cpp, for installs without the extension.

The search for relations goes through the steps of the one in C++ in the same order and ends at the same relations, so both
leave the same circuits to the sampler with a reference shot.
"""

from __future__ import annotations

import numpy as np

from . import _frame_draws as rules
from . import _poisson_plan as events
from . import frame_packed
from ._lazy_jit import _kernel
from ._poisson_kernel import _fill_words, _high, _seed_lanes

_LANES = events.LANES
_FILL_BLOCK = rules.FILL_BLOCK
# Word 0 of the pairs of the domain D = 2, which circuits with T gates have too. A call never uses it for both.
_STREAM = 4 + events.MAGIC_STREAM << 61
# The entries that a kernel of the search writes at most in one call. Python handles signals between the calls.
_AT_ONCE = 1 << 25
# The shots that go through the records at a time.
_RUN_SHOTS = 512


# --------------------------------------------------------------------------
# Relations


@_kernel(nogil=True)
def _transposed_gates(rows, gates, begin, end, factors, q):
    """Takes the rows of all sums (the X parts, then the Z parts) back through the gates end - 1 .. begin."""
    n = rows.shape[0] // 2
    width = rows.shape[1]
    for i in range(end - 1, begin - 1, -1):
        g = gates[i, 0]
        a = gates[i, 1]
        b = gates[i, 2]
        if g == 5 or g == 6:            # H and its inverse
            for s in range(width):
                x = rows[a, s]
                z = rows[n + a, s]
                if g == 5:
                    rows[a, s] = z
                    rows[n + a, s] = q - x if x else 0
                else:
                    rows[a, s] = q - z if z else 0
                    rows[n + a, s] = x
        elif g == 7 or g == 8:          # P and its inverse
            c = 1 if g == 7 else q - 1
            for s in range(width):
                rows[a, s] = (rows[a, s] + c * rows[n + a, s]) % q
        elif g == 9 or g == 10:         # CNOT and its inverse
            c = 1 if g == 9 else q - 1
            for s in range(width):
                rows[a, s] = (rows[a, s] + c * rows[b, s]) % q
                rows[n + b, s] = (rows[n + b, s] + (q - c) * rows[n + a, s]) % q
        elif g == 11 or g == 12:        # CZ and its inverse
            c = 1 if g == 11 else q - 1
            for s in range(width):
                rows[a, s] = (rows[a, s] + c * rows[n + b, s]) % q
                rows[b, s] = (rows[b, s] + c * rows[n + a, s]) % q
        elif g == 13:
            for s in range(width):
                rows[a, s], rows[b, s] = rows[b, s], rows[a, s]
                rows[n + a, s], rows[n + b, s] = rows[n + b, s], rows[n + a, s]
        elif g == 22:
            for s in range(width):
                rows[a, s] = rows[a, s] * factors[2 * b] % q
                rows[n + a, s] = rows[n + a, s] * factors[2 * b + 1] % q


@_kernel(nogil=True)
def _add_column(rows, p, factors, q):
    """Adds factors[s] times column p to each column s."""
    for r in range(rows.shape[0]):
        c = rows[r, p]
        if c:
            for s in range(rows.shape[1]):
                if factors[s]:
                    rows[r, s] = (rows[r, s] + c * factors[s]) % q


@_kernel(nogil=True)
def _reduce(work, high, q, inverse, solved, pivot, begin, end):
    """
    Marks the rows begin .. end - 1 of work whose first `high` entries are a combination of earlier rows, and reduces them.
    pivot has the column of each row before them, or -1.
    """
    for i in range(begin, end):
        for k in range(i):
            if pivot[k] >= 0:
                c = work[i, pivot[k]]
                if c:
                    for t in range(work.shape[1]):
                        work[i, t] = (work[i, t] + (q - c) * work[k, t]) % q
        for t in range(high):
            if work[i, t]:
                pivot[i] = t
                break
        if pivot[i] < 0:
            solved[i] = True
            continue
        # c**(q - 2) is the inverse of c.
        c = work[i, pivot[i]]
        back = 1
        e = inverse
        while e:
            if e & 1:
                back = back * c % q
            c = c * c % q
            e >>= 1
        if back != 1:
            for t in range(work.shape[1]):
                work[i, t] = work[i, t] * back % q


_ANY_CLEARING = 2 ** 63 - 1
_FULL, _SURE = 16, 32       # kFull and kSure of record_relations.cpp


class _Search:
    """The sums of records of record_relations.cpp, with a dict of factors for each. The last record of a sum leads it."""

    def __init__(self, n: int, q: int, most_solving: int, most_clearing: int = _ANY_CLEARING):
        self.n, self.q, self.most_solving = n, q, most_solving
        self.rows = np.zeros((2 * n, 64), dtype=np.int64)
        self.terms: list = [None] * 64
        self.dirty: set = set()
        self.done: list = []
        self.fresh: dict = {}       # the newest sum of a qudit, if it was made since the last gate
        self.most_clearing = most_clearing
        self.most, self.full = _ANY_CLEARING, False      # the limit for the last step, and whether that was left out
        self.added = self.size = self.clearing = self.reached = 0

    def used(self) -> list:
        """The sums by their leading record."""
        return sorted((s for s, terms in enumerate(self.terms) if terms), key=lambda s: max(self.terms[s]))

    def add(self, to: dict, terms: dict, c: int) -> None:
        for record, factor in terms.items():
            value = (to.get(record, 0) + c * factor) % self.q
            if value:
                to[record] = value
            else:
                to.pop(record, None)        # mod a prime power a product of two factors can be 0

    def finish(self, s: int) -> None:
        terms = self.terms[s]
        back = pow(terms[max(terms)], -1, self.q)
        self.done.append(sorted((record, factor * back % self.q) for record, factor in terms.items()))
        self.size += len(terms)
        self.rows[:, s] = 0
        self.terms[s] = None
        self.dirty.discard(s)

    def clear_fill(self, row: int) -> None:
        q = self.q
        hit = np.flatnonzero(self.rows[row]).tolist()
        if not hit:
            return
        p = min(hit, key=lambda s: max(self.terms[s]))
        back = pow(int(self.rows[row, p]), -1, q)
        factors = np.zeros(self.rows.shape[1], dtype=np.int64)
        for s in hit:
            if s != p:
                factors[s] = c = -int(self.rows[row, s]) * back % q
                self.add(self.terms[s], self.terms[p], c)
                self.dirty.add(s)
        self.clearing += (len(hit) - 1) * int(np.count_nonzero(self.rows[:, p]))
        _add_column(self.rows, p, factors, q)
        self.rows[:, p] = 0
        self.terms[p] = None
        self.dirty.discard(p)

    def measure(self, gate: int, a: int, record: int) -> None:
        read, filled = (self.n + a, a) if gate == 15 else (a, self.n + a)
        quiet = not self.rows[filled].any()
        self.clear_fill(filled)
        if gate != 16:
            hit = np.flatnonzero(self.rows[read]).tolist()
            self.reached += quiet * len(hit)     # see Search::probe
            for s in hit:
                self.add(self.terms[s], {record: 1}, -int(self.rows[read, s]))
                if gate == 14 and self.fresh.get(a) == s:
                    self.finish(s)
        self.rows[read] = 0
        if None not in self.terms:
            self.rows = np.concatenate((self.rows, np.zeros_like(self.rows)), axis=1)
            self.terms += [None] * len(self.terms)
        s = self.terms.index(None)
        self.terms[s] = {record: 1}
        self.rows[read, s] = 1
        self.fresh[a] = None if gate == 15 else s
        self.added += 1

    def back(self, gates: np.ndarray, begin: int, end: int, factors: np.ndarray) -> None:
        """Takes the sums back through the gates end - 1 .. begin."""
        step = _AT_ONCE // self.rows.shape[1] + 1
        for last in range(end, begin, -step):
            _transposed_gates(self.rows, gates, max(begin, last - step), last, factors, self.q)

    def pause(self) -> None:
        """What comes between a run of measurements and the gates before it."""
        self.fresh.clear()
        if 4 * self.added >= max(sum(1 for terms in self.terms if terms) + 32, 192):
            self.settle()

    def settle(self) -> None:
        """Finishes the sums that nothing reaches, and those that the same parts reach as an earlier sum."""
        self.added = 0
        last: dict = {}
        ready = []
        for s in self.used():
            column = self.rows[:, s]
            if not column.any():
                ready.append((s, None))
                continue
            key = column.tobytes()
            if key in last:
                ready.append((s, last[key]))
            last[key] = s
        for s, other in reversed(ready):
            if other is not None:
                self.add(self.terms[s], self.terms[other], -1)
        for s, _ in ready:
            self.finish(s)
        if self.dirty:
            self.solve(0)

    def end(self) -> None:
        self.settle()
        self.solve(self.n)

    def fills_up(self, order: list) -> bool:
        """Whether the last step would leave more than `most` terms, by the rule of record_relations.cpp."""
        m, entries = len(order), self.rows[self.n:, order] != 0
        reached = int(np.count_nonzero(entries.any(axis=1)))
        whole = max(m - reached, 0) * reached
        terms, entries = whole - whole // self.q, int(np.count_nonzero(entries))
        if entries > _FULL * m:
            return terms > self.most + self.most // 2
        return entries > self.most and terms // _SURE > self.most

    def solve(self, begin: int) -> None:
        """Finishes the sums that are combinations of sums with earlier leading records, by the rows from `begin` on."""
        order = self.used()
        m, high = len(order), 2 * self.n - begin
        self.dirty.clear()
        if not begin:
            work = m * m // 2 * (high + m)
            if work > self.most_solving:
                return
            self.most_solving -= work
        if begin and self.fills_up(order):
            self.full = True
            return
        work = np.ascontiguousarray(np.concatenate((self.rows[begin:, order].T, np.eye(m, dtype=np.int64)), axis=1))
        solved = np.zeros(m, dtype=np.bool_)
        pivot = np.full(m, -1, dtype=np.int64)
        step = max(1, _AT_ONCE // (m * (high + m) + 1))
        for i in range(0, m, step):
            _reduce(work, high, self.q, self.q - 2, solved, pivot, i, min(m, i + step))
        for i in np.flatnonzero(solved).tolist():
            for k in np.flatnonzero(work[i, high:]).tolist():
                if k != i:
                    self.add(self.terms[order[i]], self.terms[order[k]], int(work[i, high + k]))
        for i in np.flatnonzero(solved).tolist():
            self.finish(order[i])


def record_relations(n: int, q: int, gates: np.ndarray, factors: np.ndarray, most: int, most_solving: int,
                     most_clearing: int = _ANY_CLEARING):
    """
    What sdim._native.record_relations gives: columns (ends, records, factors), None with more than `most` terms, or () if
    the fills clear more than `most_clearing` entries.
    """
    return _relations(_Search(n, q, most_solving, most_clearing), gates, factors, most)


def _relations(search: _Search, gates: np.ndarray, factors: np.ndarray, most: int):
    n = search.n
    gates = gates.reshape(-1, 3)
    measured = np.flatnonzero((gates[:, 0] >= 14) & (gates[:, 0] <= 16))
    end = len(gates)
    for record in range(len(measured) - 1, -1, -1):
        at = int(measured[record])
        if at + 1 < end:
            search.pause()
            if search.size > most:
                return None
            search.back(gates, at + 1, end, factors)
        search.measure(int(gates[at, 0]), int(gates[at, 1]), record)
        if search.clearing > search.most_clearing:
            return ()
        if search.size > most:
            return None
        end = at
    if end:
        search.pause()
    search.back(gates, 0, end, factors)
    # The X parts start at 0, and the Z parts with fills.
    search.rows[:n] = 0
    search.most = most
    search.end()
    if search.full or search.size > most:
        return None
    done = sorted(search.done, key=lambda relation: relation[-1][0])
    terms = np.array([term for relation in done for term in relation], dtype=np.int64).reshape(-1, 2)
    ends = np.cumsum([0] + [len(relation) for relation in done], dtype=np.int64)
    return ends, terms[:, 0].copy(), terms[:, 1].copy()


@_kernel(nogil=True)
def _take_off(own, basis, at, powers, high, q, p, c):
    """Takes multiples of the basis off a row from column c on. Returns the first column where that does not work, or `high`."""
    while c < high:
        v = own[c]
        if v:
            if at[c] < 0:
                break
            lead = p ** powers[c]
            if v % lead:
                break
            f = q - v // lead
            row = basis[at[c]]
            for t in range(len(own)):
                own[t] = (own[t] + f * row[t]) % q
        c += 1
    return c


class _PowerSearch(_Search):
    """The search of power_relations.cpp mod q = p**e. A sum leads with p**power."""

    def __init__(self, n: int, p: int, e: int, most_solving: int):
        super().__init__(n, p ** e, most_solving)
        self.p, self.e = p, e
        self.power = {}

    def split(self, v: int) -> tuple:
        k = 0
        while v % self.p == 0:
            v //= self.p
            k += 1
        return k, v

    def finish(self, s: int) -> None:
        self.done.append(sorted(self.terms[s].items()))
        self.size += len(self.terms[s])
        self.drop(s)

    def drop(self, s: int) -> None:
        self.rows[:, s] = 0
        self.terms[s] = None
        self.dirty.discard(s)
        self.power.pop(s, None)

    def clear_fill(self, row: int) -> None:
        q = self.q
        pivots, gone = [], []
        for s in sorted(np.flatnonzero(self.rows[row]).tolist(), key=lambda s: max(self.terms[s])):
            v = int(self.rows[row, s])
            k, unit = self.split(v)
            self.dirty.add(s)
            if pivots and k >= pivots[-1][0]:
                power, back, _, _, factors = pivots[-1]
                factors[s] = -(v // self.p ** power) * back % q
                continue
            missing = (pivots[-1][0] if pivots else self.e) - k
            own = (k, pow(unit, -1, q), dict(self.terms[s]), s, {})
            if self.power.get(s, 0) + missing >= self.e:
                gone.append(s)
            else:
                self.power[s] = self.power.get(s, 0) + missing
                scale = self.p ** missing
                self.terms[s] = {r: f * scale % q for r, f in self.terms[s].items() if f * scale % q}
                own[4][s] = scale - 1
                if pivots:
                    pivots[-1][4][s] = -unit * pivots[-1][1] % q
            pivots.append(own)
        columns = [self.rows[:, s].copy() for _, _, _, s, _ in pivots]
        for (_, _, terms, own, factors), column in zip(pivots, columns):
            for s, c in factors.items():
                if s != own:
                    self.add(self.terms[s], terms, c)
            hit = np.flatnonzero(column)
            if factors:
                slots = np.array(list(factors))
                change = column[hit, None] * np.array(list(factors.values()), dtype=np.int64) % q
                self.rows[np.ix_(hit, slots)] = (self.rows[np.ix_(hit, slots)] + change) % q
        for s in gone:
            self.drop(s)

    def end(self) -> None:
        self.settle()
        for a in range(self.n):
            self.clear_fill(self.n + a)
        self.settle()

    def solve(self, begin: int) -> None:
        order = self.used()
        m, high, q = len(order), 2 * self.n, self.q
        self.dirty.clear()
        work = m * m // 2 * (high + m)
        if work > self.most_solving:
            return
        self.most_solving -= work
        basis: list = []
        at = np.full(high, -1, dtype=np.int64)
        powers = np.zeros(high, dtype=np.int64)
        rows = np.empty((16, high + m), dtype=np.int64)
        solved = []
        for i, s in enumerate(order):
            own = np.zeros(high + m, dtype=np.int64)
            own[:high] = self.rows[:, s]
            own[high + i] = 1
            c = _take_off(own, rows, at, powers, high, q, self.p, 0)
            if c == high:
                solved.append((i, own[high:]))
                continue
            todo = [(c, own)]
            while todo:
                c, own = todo.pop()
                c = _take_off(own, rows, at, powers, high, q, self.p, c)
                if c == high:
                    continue
                k, unit = self.split(int(own[c]))
                own = own * pow(unit, -1, q) % q
                if at[c] >= 0:
                    old = rows[at[c]]
                    todo.append((c + 1, (old + own * (q - self.p ** (int(powers[c]) - k))) % q))
                else:
                    if len(basis) == len(rows):
                        rows = np.concatenate((rows, np.empty_like(rows)))
                    at[c] = len(basis)
                    basis.append(c)
                if k:
                    todo.append((c + 1, own * self.p ** (self.e - k) % q))
                rows[at[c]] = own
                powers[c] = k
        for i, parts in solved:
            for k in np.flatnonzero(parts[:i]).tolist():
                self.add(self.terms[order[i]], self.terms[order[k]], int(parts[k]))
        for i, _ in solved:
            self.finish(order[i])


def power_relations(n: int, p: int, e: int, gates: np.ndarray, factors: np.ndarray, most: int, most_solving: int):
    """What sdim._native.power_relations gives: columns (ends, records, factors), or None with more than `most` terms."""
    return _relations(_PowerSearch(n, p, e, most_solving), gates, factors, most)


def tangled_records(n: int, q: int, gates: np.ndarray, factors: np.ndarray, most: int, each: int, records: int) -> bool:
    """What sdim._native.tangled_records gives."""
    gates = gates.reshape(-1, 3)
    search = _Search(n, q, 0, 0)
    measured = np.flatnonzero((gates[:, 0] >= 14) & (gates[:, 0] <= 16))
    end = len(gates)
    for seen, record in enumerate(range(len(measured) - 1, max(-1, len(measured) - 1 - records), -1), 1):
        at = int(measured[record])
        if at + 1 < end:
            search.pause()
            search.back(gates, at + 1, end, factors)
        search.measure(int(gates[at, 0]), int(gates[at, 1]), record)
        if search.reached > most + each * seen:
            return True
        end = at
    return False


# --------------------------------------------------------------------------
# Rows


@_kernel(nogil=True)
def _fills(start, gamma, group, radix, width, q, out):
    """
    out[f] has the values of fill f, from the 64 shots of `group` on, or at q = 2 a word for each 64 shots. They are below
    radix[f], which is q or a divisor.
    """
    fills = len(radix)
    state = np.empty((4, _LANES), dtype=np.uint64)
    blocks = (fills + _FILL_BLOCK - 1) // _FILL_BLOCK
    words = np.empty(_FILL_BLOCK * width + _LANES, dtype=np.uint64)
    for g in range(out.shape[1] if q == 2 else out.shape[1] // 64):
        for b in range(blocks):
            n = min(_FILL_BLOCK, fills - b * _FILL_BLOCK)
            pair = np.uint64((group + g) * blocks + b)
            _seed_lanes(state, start, gamma, np.uint64(_STREAM) + np.uint64(32) * pair, 0, _LANES)
            _fill_words(state, words, (n * width + _LANES - 1) // _LANES, _LANES)
            for f in range(n):
                if q == 2:
                    out[b * _FILL_BLOCK + f, g] = words[f]
                else:
                    qu = np.uint64(radix[b * _FILL_BLOCK + f])
                    for w in range(width):
                        x = words[f * width + w]
                        for s in range(w, 64, width):
                            out[b * _FILL_BLOCK + f, 64 * g + s] = np.int64(_high(x, qu))
                            x = x * qu


@_kernel(nogil=True)
def _detector_words(det, count, out, block):
    """The bits of the first `count` packed rows as a row of words for each detector."""
    for g in range(out.shape[1]):
        for c0 in range(0, out.shape[0], 64):
            for i in range(64):
                word = np.uint64(0)
                if 64 * g + i < count:
                    for k in range(min(8, det.shape[1] - c0 // 8)):
                        word |= np.uint64(det[64 * g + i, c0 // 8 + k]) << np.uint64(8 * k)
                block[i] = word
            frame_packed._transpose64(block)
            for c in range(c0, min(c0 + 64, out.shape[0])):
                out[c, g] = block[c - c0]


@_kernel(nogil=True)
def _bit_records(fixed, left_out, ends, rows, constants, fills, det, out):
    f = 0
    d = 0
    for r in range(out.shape[0]):
        if left_out[r]:
            continue
        if not fixed[r]:
            for w in range(out.shape[1]):
                out[r, w] = fills[f, w]
            f += 1
            continue
        flip = np.uint64(0) - np.uint64(constants[d])
        for w in range(out.shape[1]):
            out[r, w] = det[d, w] ^ flip
        for t in range(ends[d], ends[d + 1] - 1):
            for w in range(out.shape[1]):
                out[r, w] ^= out[rows[t], w]
        d += 1


@_kernel(nogil=True)
def _value_records(radix, left_out, ends, rows, coefs, constants, fills, det, noisy, q, out):
    f = 0
    d = 0
    for r in range(out.shape[0]):
        if left_out[r]:
            continue
        if radix[r] == q:
            for s in range(out.shape[1]):
                out[r, s] = fills[f, s]
            f += 1
            continue
        for s in range(out.shape[1]):
            out[r, s] = (constants[d] + (np.int64(det[s, d]) if noisy else 0)) % q
        for t in range(ends[d], ends[d + 1] - 1):
            c = q - coefs[t]
            k = rows[t]
            for s in range(out.shape[1]):
                out[r, s] = (out[r, s] + c * out[k, s]) % q
        d += 1
        t = radix[r]
        if t > 1:           # t times the record is known
            for s in range(out.shape[1]):
                out[r, s] = out[r, s] // t + q // t * fills[f, s]
            f += 1


@_kernel
def _measured(resets, ends, rows, coefs, terms, stays, slots):
    n = len(resets)
    fixed = np.zeros(n, dtype=np.bool_)
    read = np.zeros(n, dtype=np.bool_)
    for i in range(len(ends) - 2, -1, -1):
        lead = rows[ends[i + 1] - 1]
        fixed[lead] = coefs[ends[i + 1] - 1] == 1       # else it has a fill, and is a random one without its relation
        stays[i] = read[lead] or not resets[lead]
        terms[ends[i]:ends[i + 1]] = stays[i]
        if stays[i]:
            for t in range(ends[i], ends[i + 1] - 1):
                read[rows[t]] = True
    column = 0
    for r in range(n):
        if not resets[r]:
            slots[r] = column
            column += 1
    slot = column
    for r in range(n):
        if resets[r]:
            slots[r] = slot if read[r] else -2 if fixed[r] else -1
            slot += read[r]
    return column


def measured_relations(gates, ends, rows, coefs) -> tuple:
    """What native measured_relations gives: masks of the terms and of the relations that stay, the slots and the columns."""
    codes = gates.reshape(-1, 3)[:, 0]
    resets = codes[(codes >= 14) & (codes <= 16)] == 16
    terms, stays = np.empty(len(rows), dtype=np.bool_), np.empty(len(ends) - 1, dtype=np.bool_)
    slots = np.empty(len(resets), dtype=np.int64)
    return terms, stays, slots, int(_measured(resets, ends, rows, coefs, terms, stays, slots))


def record_rows(plan, key: tuple, first: int, det, out, packed: bool) -> None:
    """What RecordRows.sample writes, for a plan of sdim._measurement_records."""
    q, n = plan.q, plan.records
    ends, rows, coefs, constants = plan.relations
    fixed = plan.radix == 1
    radix = plan.radix[plan.random]
    slots, columns = np.arange(n) if plan.slots is None else plan.slots, plan.columns
    left_out = slots == -2
    shown = np.flatnonzero((slots >= 0) & (slots < columns))
    start, gamma = map(np.uint64, key)
    n_fills = len(radix)
    for lo in range(0, len(out), _RUN_SHOTS):
        part = out[lo:lo + _RUN_SHOTS]
        count = len(part)
        groups = -(-count // 64)
        size = groups if q == 2 else 64 * groups
        kind = np.uint64 if q == 2 else np.int64
        fills = np.empty((n_fills, size), dtype=kind)
        _fills(start, gamma, first // 64 + lo // 64, radix, plan.noise.fill_width, q, fills)
        if q == 2:
            found = np.zeros((len(constants), size), dtype=np.uint64)
            if det is not None:
                _detector_words(det[lo:lo + count], count, found, np.empty(64, dtype=np.uint64))
            made = np.empty((n, size), dtype=np.uint64)
            _bit_records(fixed, left_out, ends, rows, constants, fills, found, made)
            if columns:
                made = made if columns == n else made[shown]
                frame_packed.write(made, made, 2, np.zeros(columns, dtype=np.int64), count, part, packed)
            continue
        made = np.empty((n, count), dtype=np.int64)
        own = np.zeros((0, 0), dtype=np.uint8) if det is None else det[lo:lo + count]
        _value_records(plan.radix, left_out, ends, rows, coefs, constants, fills, own, det is not None, q, made)
        part[...] = made[shown].T
