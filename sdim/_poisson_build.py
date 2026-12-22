"""
From a detector error model to the arrays that the kernels of the event sampler read.

`build_plan` gives the sources of `_poisson_rates.event_sources`, sorted into the blocks of
`docs/noise-events.md`, with their tables. At prime q the work on each mechanism is in numba. The
arithmetic is on integers throughout, so the arrays are the same everywhere.

A rate is held as three uint64 limbs, lowest first, in units of 2**-RATE_BITS.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import _poisson_plan as rules
from ._lazy_jit import _kernel, njit
from ._poisson_rates import (FIXED, LINE, MAX_RATE, ONCE, QUBIT_SPAN_ROWS, RATE_BITS, SPAN, event_sources, once_rate,
                             subgroup_rate, table_choices, table_rates)
from ._poisson_tables import MAX_MEAN, CountTable, choice_table, count_table
from ._primes import isprime

_LIMB = (1 << 64) - 1
# The count of a block is looked up from the top GUIDE_BITS bits of its word, then by stepping. This is
# a matter of speed only.
GUIDE_BITS = 10
_NEAR = 16
# The columns of EventPlan.blocks.
(B_KIND, B_EVERY, B_VALUES, B_FIRST, B_BITS, B_CELL, B_COUNT, B_THRESHOLD, B_ROOM, B_RANK, B_ROW, B_WIDTH,
 B_ENTRY) = range(13)
BLOCK_FIELDS = 13
# The columns of EventPlan.choices.
(C_BITS, C_CELL, C_FACTOR, C_WIDTH) = range(4)


class EventPlan(NamedTuple):
    """
    What a kernel needs to draw the events of a model.

    Attributes:
        dimension (int): The dimension q.
        width (int): Detectors and observables, the values of a row.
        shots (int): Shots of a tile.
        blocks (np.ndarray): int64, one row for each block: kind, whether every shot has one event,
            value steps, first source, bits of its choice table, its first cell, smallest count, first count
            threshold, the largest number of events that the count table can give, rows of a source, first
            row, entries of a source if all have the same number of at most 4 (else 0), and first entry.
        cells (np.ndarray): uint64, threshold and alias of each cell, side by side: the choice tables of
            all blocks, then those of all first-event sources.
        counts (np.ndarray): uint64, the count thresholds of all blocks.
        guide (np.ndarray): int32, 2**GUIDE_BITS for each block: the number of thresholds that are at most
            the smallest word with these top bits.
        entries (np.ndarray): int64, the first entry of each row, and the number of entries.
        entry (np.ndarray): The entries of all rows: the target as uint32 at q = 2. Otherwise uint64, with the
            target in the low half and the value in the high half, times 2**32 mod q at odd q.
        choice (np.ndarray): int64, for a first-event source the row of `choices` with its table, else -1.
        choices (np.ndarray): int64: bits, first cell, first factor and number of rows of each table.
        factors (np.ndarray): uint64, the coefficients of the rows, choice by choice.
    """

    dimension: int
    width: int
    shots: int
    blocks: np.ndarray
    cells: np.ndarray
    counts: np.ndarray
    guide: np.ndarray
    entries: np.ndarray
    entry: np.ndarray
    choice: np.ndarray
    choices: np.ndarray
    factors: np.ndarray


class _Sources(NamedTuple):
    """Sources in the order of the model. `sets` holds the (choices, weights) of each first-event table."""

    kind: np.ndarray
    every: np.ndarray
    rate: np.ndarray
    rows: np.ndarray
    entries: np.ndarray
    target: np.ndarray
    value: np.ndarray
    choice: np.ndarray
    sets: list


def _limbs(rate: int) -> tuple:
    return rate & _LIMB, rate >> 64 & _LIMB, rate >> 128


def _from_limbs(limbs) -> int:
    low, middle, high = limbs
    return low | middle << 64 | high << 128


@_kernel(nogil=True)
def _reduce_mechanisms(n_gens, sizes, tgt, val, tabled, q, rank, col_ptr, cols, mat_ptr, mat, coord_ptr, coord, order,
                       work, original):
    """
    The reduced row echelon form of the generators of each mechanism, over the prime q.

    cols[col_ptr[m]:col_ptr[m + 1]] are the targets of mechanism m, increasing, and mat has its rank[m] rows over
    them. For a table mechanism, coord has the response of each generator in terms of these rows.
    """
    gen = 0
    ent = 0
    nc = 0
    nm = 0
    nk = 0
    for m in range(n_gens.shape[0]):
        r = n_gens[m]
        n = 0
        for g in range(gen, gen + r):
            n += sizes[g]
        # The distinct targets, by insertion while they are few.
        if n <= 24:
            w = 0
            for e in range(ent, ent + n):
                t = tgt[e]
                if val[e] == 0:
                    continue
                i = w
                while i > 0 and order[i - 1] > t:
                    i -= 1
                if i > 0 and order[i - 1] == t:
                    continue
                for j in range(w, i, -1):
                    order[j] = order[j - 1]
                order[i] = t
                w += 1
        else:
            k = 0
            for e in range(ent, ent + n):
                if val[e] != 0:
                    order[k] = tgt[e]
                    k += 1
            order[:k].sort()
            w = 0
            for i in range(k):
                if i == 0 or order[i] != order[i - 1]:
                    order[w] = order[i]
                    w += 1
        for i in range(r * w):
            work[i] = 0
        e = ent
        for g in range(r):
            for _ in range(sizes[gen + g]):
                if val[e] != 0:
                    lo = 0
                    hi = w
                    while hi - lo > 1:
                        mid = (lo + hi) >> 1
                        if order[mid] <= tgt[e]:
                            lo = mid
                        else:
                            hi = mid
                    work[g * w + lo] = val[e]
                e += 1
        if tabled[m]:
            for i in range(r * w):
                original[i] = work[i]
        done = 0
        first_coord = nk
        for c in range(w):
            if done == r:
                break
            p = done
            while p < r and work[p * w + c] == 0:
                p += 1
            if p == r:
                continue
            if p != done:
                for i in range(w):
                    work[p * w + i], work[done * w + i] = work[done * w + i], work[p * w + i]
            a = work[done * w + c]
            if a != 1:
                inverse = 1
                power = a
                b = q - 2
                while b > 0:
                    if b & 1:
                        inverse = inverse * power % q
                    power = power * power % q
                    b >>= 1
                for i in range(c, w):
                    work[done * w + i] = work[done * w + i] * inverse % q
            for p in range(r):
                a = work[p * w + c]
                if p != done and a != 0:
                    for i in range(c, w):
                        work[p * w + i] = (work[p * w + i] + (q - a) * work[done * w + i]) % q
            if tabled[m]:
                for g in range(r):
                    coord[first_coord + g * r + done] = original[g * w + c]
            done += 1
        if tabled[m]:
            for g in range(r):
                for i in range(done, r):
                    coord[first_coord + g * r + i] = 0
            nk += r * r
        rank[m] = done
        for i in range(w):
            cols[nc + i] = order[i]
        nc += w
        for i in range(done * w):
            mat[nm + i] = work[i]
        nm += done * w
        col_ptr[m + 1] = nc
        mat_ptr[m + 1] = nm
        coord_ptr[m + 1] = nk
        gen += r
        ent += n


@_kernel(nogil=True)
def _emit_sources(recipe, rank, col_ptr, cols, mat_ptr, mat, rec_ptr, rec_kind, rec_element, rec_rate, rec_every,
                  rec_choice, limit, width, slots, kind, every, rate, rows, entries, target, value, choice, size):
    """
    The sources of all mechanisms in order, with equal ones merged. Entry x of the recipe of a mechanism says
    what it adds: the sum of the rows in the bits of rec_element[x] for a FIXED source, else all rows.
    size returns the numbers of sources, rows and entries.

    `slots` is a hash table with open addressing. Equal sources are mostly close in the model and have the same
    first target, so a source is first looked up in _NEAR slots that belong to this target, which are in the
    cache. Only then come the slots after a place that depends on the whole source.
    """
    mask = np.uint64(slots.shape[0] - 1)
    share = np.uint64(1)
    while np.int64(share) * 2 * width <= slots.shape[0]:
        share = share * np.uint64(2)
    ns = 0
    nr = 0
    ne = 0
    for m in range(recipe.shape[0]):
        if recipe[m] < 0:
            continue
        r = rank[m]
        c0 = col_ptr[m]
        w = col_ptr[m + 1] - c0
        a0 = mat_ptr[m]
        for x in range(rec_ptr[recipe[m]], rec_ptr[recipe[m] + 1]):
            k = rec_kind[x]
            # Write the source behind the last one, and keep it if it is new.
            e = ne
            if k == FIXED:
                element = rec_element[x]
                # Without a branch on the bits, which follow no pattern. There is room for all w entries.
                for c in range(w):
                    v = np.int64(0)
                    for p in range(r):
                        v ^= mat[a0 + p * w + c] & (element >> p)
                    target[e] = cols[c0 + c]
                    value[e] = 1
                    e += v & 1
                n_rows = 1
                entries[nr + 1] = e
            else:
                for p in range(r):
                    for c in range(w):
                        v = mat[a0 + p * w + c]
                        if v:
                            target[e] = cols[c0 + c]
                            value[e] = v
                            e += 1
                    entries[nr + p + 1] = e
                n_rows = r
            merge = k != ONCE and not rec_every[x]
            if merge:
                h = np.uint64(k * 8 + n_rows)
                for i in range(ne, e):
                    h = (h ^ np.uint64(target[i])) * np.uint64(0x9E3779B97F4A7C15)
                    h = (h ^ (h >> np.uint64(29)) ^ np.uint64(value[i])) * np.uint64(0xBF58476D1CE4E5B9)
                h ^= h >> np.uint64(32)
                near = np.uint64(target[ne]) * share
                step = np.uint64(0)
                slot = (near + (h & (share - np.uint64(1)))) & mask
                found = False
                while slots[slot] >= 0:
                    s = slots[slot]
                    # Equal kinds, numbers of rows and entries, row by row.
                    if kind[s] == k and rows[s + 1] - rows[s] == n_rows:
                        r0 = rows[s]
                        same = True
                        for p in range(n_rows + 1):
                            if entries[r0 + p] - entries[r0] != entries[nr + p] - ne:
                                same = False
                                break
                        if same:
                            e0 = entries[r0]
                            for i in range(e - ne):
                                if target[e0 + i] != target[ne + i] or value[e0 + i] != value[ne + i]:
                                    same = False
                                    break
                        if same:
                            found = True
                            break
                    step += np.uint64(1)
                    slot = (slot + np.uint64(1) if step != np.uint64(_NEAR) else h >> np.uint64(20)) & mask
                if found:
                    low = rate[s, 0] + rec_rate[x, 0]
                    carry = np.uint64(1) if low < rate[s, 0] else np.uint64(0)
                    middle = rate[s, 1] + rec_rate[x, 1]
                    over = np.uint64(1) if middle < rate[s, 1] else np.uint64(0)
                    middle += carry
                    if middle < carry:
                        over += np.uint64(1)
                    high = rate[s, 2] + rec_rate[x, 2] + over
                    if high < limit or (high == limit and middle == 0 and low == 0):
                        rate[s, 0] = low
                        rate[s, 1] = middle
                        rate[s, 2] = high
                        continue
                slots[slot] = ns
            kind[ns] = k
            every[ns] = rec_every[x]
            choice[ns] = rec_choice[x]
            for i in range(3):
                rate[ns, i] = rec_rate[x, i]
            ns += 1
            nr += n_rows
            ne = e
            rows[ns] = nr
    size[0] = ns
    size[1] = nr
    size[2] = ne


def _recipes(dem, mech_prob, rank, table_of, tables, coord_ptr, coord, q: int) -> tuple:
    """
    The recipe of each mechanism (-1 for none) and the recipes as arrays. There is one for each distinct
    pair of a probability and a rank, and of a table and the responses of its generators.
    """
    recipe = np.full(len(rank), -1, dtype=np.int64)
    ptr, kinds, elements, rates, every, choice, sets = [0], [], [], [], [], [], []

    def add(kind, element, rate, table=-1):
        kinds.append(kind)
        elements.append(element)
        every.append(rate is None)
        rates.append(_limbs(rate or 0))
        choice.append(table)

    plain = np.flatnonzero((table_of < 0) & (rank > 0) & (mech_prob != 0.0))
    if len(plain):
        probabilities, which = np.unique(mech_prob[plain], return_inverse=True)
        span = int(rank.max()) + 1
        pairs, which = np.unique(which.reshape(-1) * span + rank[plain], return_inverse=True)
        recipe[plain] = which.reshape(-1)
        known = [subgroup_rate(p) for p in probabilities.tolist()]
        for pair in pairs.tolist():
            rate, r = known[pair // span], pair % span
            if rate is None:
                add(SPAN, 0, None)
            elif q == 2 and r <= QUBIT_SPAN_ROWS:
                for element in range(1, 1 << r) if rate >> r else ():
                    add(FIXED, element, rate >> r)
            elif r == 1:
                if rate * (q - 1) // q:
                    add(LINE, 0, rate * (q - 1) // q)
            elif rate:
                add(SPAN, 0, rate)
            ptr.append(len(kinds))
    seen: dict = {}
    for m in np.flatnonzero((table_of >= 0) & (rank > 0)).tolist():
        r, n = int(rank[m]), dem.mechanisms[m].rank
        block = coord[coord_ptr[m]:coord_ptr[m + 1]]
        key = (int(table_of[m]), r, block.tobytes())
        known = seen.get(key)
        if known is None:
            known = seen[key] = len(ptr) - 1
            coordinates = [tuple(row[:r]) for row in block.reshape(n, n).tolist()]
            choices = table_choices(tables[key[0]], coordinates, q)
            rates_of = table_rates(choices, q)
            if rates_of is not None:
                for element, rate in enumerate(rates_of):
                    if rate:
                        add(FIXED, element, rate)
            elif choices:
                rate, weights = once_rate(choices)
                if rate != 0:
                    add(ONCE, 0, rate, len(sets))
                    sets.append((tuple(choices), weights))
            ptr.append(len(kinds))
        recipe[m] = known
    arrays = (np.array(ptr, dtype=np.int64), np.array(kinds, dtype=np.int64), np.array(elements, dtype=np.int64),
              np.array(rates, dtype=np.uint64).reshape(-1, 3), np.array(every, dtype=np.bool_),
              np.array(choice, dtype=np.int64))
    return recipe, arrays, sets


def _prime_sources(dem, q: int) -> _Sources:
    """`event_sources` at a prime q, as arrays."""
    mech_prob, n_gens, sizes, tgt, val = dem._flatten()
    n = len(n_gens)
    table_of = np.full(n, -1, dtype=np.int64)
    tables: dict = {}
    for m, mechanism in enumerate(dem.mechanisms):
        if mechanism.table is not None:
            table_of[m] = tables.setdefault(mechanism.table, len(tables))
    gen_ptr = np.concatenate(([0], np.cumsum(n_gens)))
    ent_ptr = np.concatenate(([0], np.cumsum(sizes)))
    mech_ent = ent_ptr[gen_ptr[1:]] - ent_ptr[gen_ptr[:-1]]
    tabled = table_of >= 0
    cells = n_gens * mech_ent
    most = int(cells.max(initial=0))
    rank = np.empty(n, dtype=np.int64)
    col_ptr, mat_ptr, coord_ptr = (np.zeros(n + 1, dtype=np.int64) for _ in range(3))
    cols = np.empty(int(mech_ent.sum()), dtype=np.int64)
    mat = np.empty(int(cells.sum()), dtype=np.int64)
    coord = np.empty(int((n_gens[tabled] ** 2).sum()), dtype=np.int64)
    _reduce_mechanisms(n_gens, sizes, tgt, val, tabled, q, rank, col_ptr, cols, mat_ptr, mat, coord_ptr, coord,
                       np.empty(int(mech_ent.max(initial=0)) + 1, dtype=np.int64), np.empty(most, dtype=np.int64),
                       np.empty(most, dtype=np.int64))
    recipe, arrays, sets = _recipes(dem, mech_prob, rank, table_of, list(tables), coord_ptr, coord, q)
    rec_ptr, rec_kind = arrays[:2]
    # Room for every source, as if none were merged.
    fixed = np.concatenate(([0], np.cumsum(rec_kind == FIXED)))[rec_ptr]
    fixed = np.diff(fixed)
    other = np.diff(rec_ptr) - fixed
    live = recipe[recipe >= 0]
    used = recipe >= 0
    room = int(fixed[live].sum() + other[live].sum())
    room_rows = int(fixed[live].sum() + (other[live] * rank[used]).sum())
    width = np.diff(col_ptr)[used]
    room_entries = int((fixed[live] * width).sum() + (other[live] * rank[used] * width).sum())
    # A source is written behind the last one before it is known to be new.
    target_type = np.int32 if dem.num_detectors + dem.num_observables <= 1 << 31 else np.int64
    out = (np.empty(room, dtype=np.int64), np.empty(room, dtype=np.bool_), np.empty((room, 3), dtype=np.uint64),
           np.zeros(room + 1, dtype=np.int64), np.zeros(room_rows + 1, dtype=np.int64),
           np.empty(room_entries, dtype=target_type), np.empty(room_entries, dtype=np.uint64),
           np.empty(room, dtype=np.int64))
    size = np.zeros(3, dtype=np.int64)
    slots = np.full(1 << max(4, (2 * room).bit_length()), -1, dtype=np.int64)
    _emit_sources(recipe, rank, col_ptr, cols, mat_ptr, mat, *arrays, np.uint64(MAX_RATE >> 128),
                  max(1, dem.num_detectors + dem.num_observables), slots, *out, size)
    ns, nr, ne = size.tolist()
    kind, every, rate, rows, entries, target, value, choice = out
    return _Sources(kind[:ns], every[:ns], rate[:ns], rows[:ns + 1], entries[:nr + 1], target[:ne], value[:ne],
                    choice[:ns], sets)


def _listed_sources(sources: list, width: int) -> _Sources:
    """The arrays of a list of `Source`s."""
    rows = [row for s in sources for row in s.rows]
    pairs = [pair for row in rows for pair in row]
    sets: dict = {}
    choice = [sets.setdefault((s.choices, s.weights), len(sets)) if s.kind == ONCE else -1 for s in sources]
    return _Sources(np.array([s.kind for s in sources], dtype=np.int64),
                    np.array([s.rate is None for s in sources], dtype=np.bool_),
                    np.array([_limbs(s.rate or 0) for s in sources], dtype=np.uint64).reshape(-1, 3),
                    np.cumsum([0] + [len(s.rows) for s in sources], dtype=np.int64),
                    np.cumsum([0] + [len(row) for row in rows], dtype=np.int64),
                    np.array([t for t, _ in pairs], dtype=np.int32 if width <= 1 << 31 else np.int64),
                    np.array([v for _, v in pairs], dtype=np.uint64), np.array(choice, dtype=np.int64), list(sets))


@_kernel(nogil=True)
def _source_keys(kind, every, rows, entries, target, keys, targets):
    """Keys 1 to 4 of the order of the sources, as one number, and key 5."""
    for s in range(kind.shape[0]):
        first = entries[rows[s]]
        last = entries[rows[s + 1]]
        n = last - first
        size = n
        if n > 4:
            size = 5
            room = 8
            while room < n:
                room *= 2
                size += 1
        rank = rows[s + 1] - rows[s] if kind[s] == SPAN or kind[s] == ONCE else 0
        keys[s] = ((np.int64(every[s]) << 2 | kind[s]) << 48) | rank << 8 | size
        least = np.int64(target[first])
        for r in range(rows[s] + 1, rows[s + 1]):
            least = min(least, np.int64(target[entries[r]]))
        targets[s] = least


@_kernel(nogil=True)
def _sorted_order(keys, targets, width):
    """The stable order by key, then target, for targets below `width`: a counting sort by target, then by key."""
    n = keys.shape[0]
    start = np.zeros(width + 1, dtype=np.int64)
    for s in range(n):
        start[targets[s] + 1] += 1
    for t in range(width):
        start[t + 1] += start[t]
    by_target = np.empty(n, dtype=np.int64)
    for s in range(n):
        by_target[start[targets[s]]] = s
        start[targets[s]] += 1
    # There are few distinct keys, and most are like the one before.
    seen = set()
    last = np.int64(-1)
    for i in range(n):
        if keys[i] != last:
            last = keys[i]
            seen.add(last)
    distinct = np.sort(np.array(list(seen), dtype=np.int64))
    place = np.empty(n, dtype=np.int64)
    ends = np.zeros(distinct.shape[0] + 1, dtype=np.int64)
    last = np.int64(-1)
    k = 0
    for i in range(n):
        key = keys[by_target[i]]
        if key != last:
            k = np.searchsorted(distinct, key)
            last = key
        place[i] = k
        ends[k + 1] += 1
    for k in range(distinct.shape[0]):
        ends[k + 1] += ends[k]
    order = np.empty(n, dtype=np.int64)
    for i in range(n):
        order[ends[place[i]]] = by_target[i]
        ends[place[i]] += 1
    return order


@_kernel(nogil=True)
def _cut_blocks(order, keys, every, rate, most, limit, first, mean):
    """Where the blocks start in the order, and the sum of the rates of each. Returns the number of blocks."""
    nb = 0
    n = 0
    last = np.int64(-1)
    zero = np.uint64(0)
    one = np.uint64(1)
    a = b = c = zero
    for i in range(order.shape[0]):
        s = order[i]
        low = a + rate[s, 0]
        carry = one if low < a else zero
        middle = b + rate[s, 1]
        over = one if middle < b else zero
        middle += carry
        if middle < carry:
            over += one
        high = c + rate[s, 2] + over
        full = high > limit or (high == limit and (middle > zero or low > zero))
        if keys[s] != last or every[s] or n == most or full:
            first[nb] = i
            nb += 1
            n = 0
            low = rate[s, 0]
            middle = rate[s, 1]
            high = rate[s, 2]
        a = low
        b = middle
        c = high
        mean[nb - 1, 0] = a
        mean[nb - 1, 1] = b
        mean[nb - 1, 2] = c
        n += 1
        last = keys[s]
    first[nb] = order.shape[0]
    return nb


@_kernel(nogil=True)
def _fill_choices(order, rate, first, mean, bits, cell, table, left, small, large):
    """
    `choice_table` of the rates of each block, in fixed-width integers.

    floor(2**64 S / L), for the partial sum S and the sum L, comes from long division with two digits of 32
    bits. Each digit is guessed in floating point, within 1 of the right one, and corrected exactly.
    """
    word = np.int64(0xFFFFFFFF)
    part = np.zeros(6, dtype=np.int64)      # S, then the remainder, in digits of 32 bits
    whole = np.zeros(6, dtype=np.int64)
    rest = np.zeros(7, dtype=np.int64)
    for b in range(bits.shape[0]):
        if bits[b] == 0:
            continue
        k = first[b + 1] - first[b]
        cells = np.int64(1) << bits[b]
        c0 = cell[b]
        room = np.uint64(1) << np.uint64(64 - bits[b])
        for i in range(3):
            whole[2 * i] = np.int64(mean[b, i] & np.uint64(0xFFFFFFFF))
            whole[2 * i + 1] = np.int64(mean[b, i] >> np.uint64(32))
        scale = 0.0
        for i in range(5, -1, -1):
            scale = scale * 4294967296.0 + whole[i]
        for i in range(6):
            part[i] = 0
        reached = np.uint64(0)
        for x in range(k):
            before = reached
            if x == k - 1:
                reached = np.uint64(0)      # 2**64
            else:
                s = order[first[b] + x]
                carry = np.int64(0)
                for i in range(3):
                    v = rate[s, i]
                    t = part[2 * i] + np.int64(v & np.uint64(0xFFFFFFFF)) + carry
                    part[2 * i] = t & word
                    t = part[2 * i + 1] + np.int64(v >> np.uint64(32)) + (t >> 32)
                    part[2 * i + 1] = t & word
                    carry = t >> 32
                for i in range(6):
                    rest[i] = part[i]
                reached = np.uint64(0)
                for _ in range(2):
                    for i in range(6, 0, -1):
                        rest[i] = rest[i - 1]
                    rest[0] = 0
                    size = 0.0
                    for i in range(6, -1, -1):
                        size = size * 4294967296.0 + rest[i]
                    digit = min(np.int64(size / scale), word)
                    # rest -= digit * whole. A product has 64 bits, so its halves are taken apart.
                    borrow = np.int64(0)
                    for i in range(7):
                        if i < 6:
                            product = np.uint64(digit) * np.uint64(whole[i])
                            low = np.int64(product & np.uint64(0xFFFFFFFF))
                            high = np.int64(product >> np.uint64(32))
                        else:
                            low = high = np.int64(0)
                        t = rest[i] - low + borrow
                        rest[i] = t & word
                        borrow = (t >> 32) - high
                    while borrow < 0:
                        digit -= 1
                        carry = np.int64(0)
                        for i in range(7):
                            t = rest[i] + (whole[i] if i < 6 else 0) + carry
                            rest[i] = t & word
                            carry = t >> 32
                        borrow += carry
                    while True:
                        less = rest[6] == 0
                        if less:
                            for i in range(5, -1, -1):
                                if rest[i] != whole[i]:
                                    less = rest[i] < whole[i]
                                    break
                            else:
                                less = False
                        if less:
                            break
                        digit += 1
                        t = np.int64(0)
                        for i in range(7):
                            t = rest[i] - (whole[i] if i < 6 else 0) + (t >> 32)
                            rest[i] = t & word
                    reached = reached << np.uint64(32) | np.uint64(digit)
            left[x] = reached - before
        if left[k - 1] == 0 and before == 0:
            # The last source has the whole weight 2**64, which does not fit.
            for x in range(cells):
                table[c0 + x, 0] = 0
                table[c0 + x, 1] = k - 1
            continue
        for x in range(k, cells):
            left[x] = 0
        ns = 0
        nl = 0
        for x in range(cells):
            table[c0 + x, 0] = 0
            table[c0 + x, 1] = x
            if left[x] < room:
                small[ns] = x
                ns += 1
            else:
                large[nl] = x
                nl += 1
        while ns > 0:
            ns -= 1
            x = small[ns]
            g = large[nl - 1]
            table[c0 + x, 0] = left[x]
            table[c0 + x, 1] = g
            left[g] -= room - left[x]
            if left[g] < room:
                nl -= 1
                small[ns] = g
                ns += 1


@_kernel(nogil=True)
def _sorted_entries(order, rows, entries, target, value, q, new_rows, new_entries, entry):
    """The rows and packed entries of the sources, in the order of the blocks."""
    nr = 0
    ne = 0
    shift = np.uint64(32)
    for i in range(order.shape[0]):
        s = order[i]
        for r in range(rows[s], rows[s + 1]):
            for e in range(entries[r], entries[r + 1]):
                if q == 2:
                    entry[ne] = target[e]
                else:
                    v = value[e]
                    if q % 2:
                        v = (v << shift) % np.uint64(q)
                    entry[ne] = v << shift | np.uint64(target[e])
                ne += 1
            nr += 1
            new_entries[nr] = ne
        new_rows[i + 1] = nr


@njit(inline="always")
def _high_word(x, y):
    """floor(x * y / 2**64) for two words."""
    mask = np.uint64(0xFFFFFFFF)
    shift = np.uint64(32)
    x0 = x & mask
    x1 = x >> shift
    y0 = y & mask
    y1 = y >> shift
    t = x1 * y0 + (x0 * y0 >> shift)
    return x1 * y1 + (t >> shift) + ((x0 * y1 + (t & mask)) >> shift)


@njit(inline="always")
def _high_pair(xh, xl, yh, yl):
    """floor(x * y / 2**128) for two numbers of two words each, as (high, low)."""
    one = np.uint64(1)
    zero = np.uint64(0)
    a = xh * yl
    b = xl * yh
    # The sum of the parts that count 2**64: only its carries matter.
    t = _high_word(xl, yl) + a
    carry = one if t < a else zero
    t += b
    if t < b:
        carry += one
    low = xh * yh + carry
    high = _high_word(xh, yh) + (one if low < carry else zero)
    for part in (_high_word(xh, yl), _high_word(xl, yh)):
        low += part
        if low < part:
            high += one
    return high, low


@_kernel(nogil=True)
def _count_terms(middle, inverse_high, inverse_low, digits, down, up):
    """
    The terms P(N = n) / P(N = middle) in units of 2**-112, as pairs of words, rounded down.

    Row k of `down` is for n = middle - 1 - k, and row k of `up` for n = middle + k. `inverse` is 1 / mean in
    units of 2**-128, and `digits` has the mean in these units, 32 bits each. Returns the numbers of terms above 0,
    or -1 if there is no room for them.
    """
    shift = np.uint64(32)
    zero = np.uint64(0)
    high = np.uint64(1) << np.uint64(48)
    low = zero
    up[0, 0] = high
    up[0, 1] = low
    nd = 0
    for n in range(middle, 0, -1):
        # The factor n / mean < 1.
        k = np.uint64(n)
        high, low = _high_pair(high, low, inverse_high * k + _high_word(inverse_low, k), inverse_low * k)
        if high == zero and low == zero:
            break
        if nd == down.shape[0]:
            return -1, -1
        down[nd, 0] = high
        down[nd, 1] = low
        nd += 1
    high = up[0, 0]
    low = up[0, 1]
    nu = 1
    n = np.uint64(middle)
    while True:
        n += np.uint64(1)
        # The factor mean / n < 1, by long division. The first digits of the quotient are 0.
        rest = digits[4] % n
        fh = zero
        fl = zero
        for i in range(3, -1, -1):
            rest = rest << shift | digits[i]
            fh = fh << shift | fl >> shift
            fl = fl << shift | rest // n
            rest %= n
        high, low = _high_pair(high, low, fh, fl)
        if high == zero and low == zero:
            return nd, nu
        if nu == up.shape[0]:
            return -1, -1
        up[nu, 0] = high
        up[nu, 1] = low
        nu += 1


@_kernel(nogil=True)
def _sum_terms(terms, total):
    """The partial sums of the terms, in place, and the last one also in `total`."""
    high = np.uint64(0)
    low = np.uint64(0)
    for k in range(terms.shape[0]):
        low += terms[k, 1]
        high += terms[k, 0] + (np.uint64(1) if low < terms[k, 1] else np.uint64(0))
        terms[k, 0] = high
        terms[k, 1] = low
    total[0] = high
    total[1] = low


@_kernel(nogil=True)
def _count_floors(sums, error, below, below_shift, above, above_shift, out):
    """
    Lower bounds of floor(2**64 * sums / (total + error)), and whether each equals an upper bound of
    floor(2**64 * (sums + error) / total), so that it is the floor in between. Returns the number of them up to the
    first 2**64 - 1, or -1 if two bounds differ or none is 2**64 - 1.

    below / 2**127 and above / 2**127 bound the inverses of the two divisors, shifted left until they have 128 bits.
    """
    one = np.uint64(1)
    zero = np.uint64(0)
    word = np.uint64(64)
    ones = ~zero
    top = np.uint64(63)
    for k in range(sums.shape[0]):
        h = sums[k, 0]
        v = sums[k, 1]
        a, b = _high_pair(h << below_shift | v >> (word - below_shift), v << below_shift, below[0], below[1])
        low = a << one | b >> top
        v += error
        if v < error:
            h += one
        if h >> (word - above_shift):
            high = ones
        else:
            a, b = _high_pair(h << above_shift | v >> (word - above_shift), v << above_shift, above[0], above[1])
            b += one
            if b == zero:
                a += one
            high = ones if a >> top else a << one | b >> top
        if low != high:
            return -1
        out[k] = low
        if low == ones:
            return k + 1
    return -1


def _fast_count_table(mean: int) -> CountTable:
    """
    `count_table`, in words of 64 bits. It has the same bytes, since each floor is known from two bounds. If they
    differ for one floor, `count_table` itself makes the table.
    """
    if not 0 < mean <= MAX_MEAN << RATE_BITS:
        return count_table(mean)
    middle = mean >> RATE_BITS
    room = 144 + 13 * math.isqrt(middle + 1)
    down, up = np.empty((min(room, middle), 2), dtype=np.uint64), np.empty((room, 2), dtype=np.uint64)
    # Rounded so that inverse * n < 2**128 for every n <= mean. It is at most 2 too small if mean >= 1.
    inverse = (_LIMB << 64 | _LIMB) * (1 << RATE_BITS) // mean if middle else 0
    digits = np.array([mean >> 32 * i & 0xFFFFFFFF for i in range(5)], dtype=np.uint64)
    n_down, n_up = _count_terms(middle, np.uint64(inverse >> 64), np.uint64(inverse & _LIMB), digits, down, up)
    if n_down < 0:
        return count_table(mean)
    # Every factor is at most 1 and at most 2**-111 too small, on a term of at most 2**112 units, and
    # the product is rounded down. So the k-th step away from the middle makes a term at most 3 k units too small.
    # The terms that are not listed are bounded as in _poisson_tables._count_table, with 3 units for each step.
    first, n = middle - n_down, middle + n_up
    error = n_up * ((n + 1 << RATE_BITS) // ((n + 1 << RATE_BITS) - mean) + 1)
    if first:
        error += (n_down + 1) * min(first, mean // (mean - (first << RATE_BITS)) + 1)
    error = 3 * (error + n_down * (n_down + 1) // 2 + n_up * (n_up + 1) // 2)
    sums = np.concatenate((down[:n_down][::-1], up[:n_up]))
    total = np.empty(2, dtype=np.uint64)
    _sum_terms(sums, total)
    total = int(total[0]) << 64 | int(total[1])
    more, less = (total + error).bit_length(), total.bit_length()
    below = min((1 << more + 127) // (total + error), (1 << 128) - 1)
    above = (1 << less + 127) // total + 1
    if above >> 128:
        return count_table(mean)
    out = np.empty(len(sums), dtype=np.uint64)
    stop = _count_floors(sums, np.uint64(error), np.array([below >> 64, below & _LIMB], dtype=np.uint64),
                         np.uint64(128 - more), np.array([above >> 64, above & _LIMB], dtype=np.uint64),
                         np.uint64(128 - less), out)
    skip = int(np.count_nonzero(out[:stop] == 0)) if stop > 0 else 0
    if stop < 0 or (skip == 0 and first > 0):
        return count_table(mean)
    return CountTable(first + skip, out[skip:stop].copy())


def _value_steps(kind: int, rank: int, q: int) -> int:
    if kind == SPAN:
        return -(-rank // rules.values_per_word(q))
    return 0 if kind == FIXED else 1


def build_plan(dem) -> EventPlan:
    """
    The plan of the event sampler for a model.

    Args:
        dem (sdim.dem.DetectorErrorModel): An exact model.

    Returns:
        EventPlan: Its arrays. They depend on the model alone.

    Raises:
        ValueError: As `_poisson_rates.event_sources`, for a target outside the model, or for a model with more
            than 2**32 detectors and observables.
    """
    q = int(dem.dimension)
    width = int(dem.num_detectors) + int(dem.num_observables)
    if width > 1 << 32:
        raise ValueError("the event sampler takes at most 2**32 detectors and observables")
    source = _prime_sources(dem, q) if isprime(q) else _listed_sources(event_sources(dem), width)
    shots = rules.tile_shots(width, q)
    n = len(source.kind)
    keys, targets = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    _source_keys(source.kind, source.every, source.rows, source.entries, source.target, keys, targets)
    order = _sorted_order(keys, targets, width) if width <= 16 * n else np.lexsort((targets, keys))
    first = np.empty(n + 1, dtype=np.int64)
    mean = np.zeros((n, 3), dtype=np.uint64)
    limit = (rules.MAX_BLOCK_EVENTS << RATE_BITS) // shots
    nb = _cut_blocks(order, keys, source.every, source.rate, rules.MAX_BLOCK_WORK // shots, np.uint64(limit >> 128),
                     first, mean)
    first, mean = first[:nb + 1], mean[:nb]

    lead = order[first[:-1]]
    every = source.every[lead]
    kinds = source.kind[lead].tolist()
    ranks = (source.rows[lead + 1] - source.rows[lead]).tolist()
    blocks = np.zeros((nb, BLOCK_FIELDS), dtype=np.int64)
    blocks[:, B_KIND] = kinds
    blocks[:, B_EVERY] = every
    blocks[:, B_VALUES] = [_value_steps(k, r, q) for k, r in zip(kinds, ranks)]
    blocks[:, B_FIRST] = first[:-1]
    bits = np.array([0 if e else max(1, (k - 1).bit_length()) for e, k in zip(every.tolist(), np.diff(first).tolist())],
                    dtype=np.int64)
    sizes = np.where(bits > 0, np.int64(1) << bits, 0)
    cell = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    blocks[:, B_BITS] = bits
    blocks[:, B_CELL] = cell[:-1]
    sets = [choice_table(weights) for _, weights in source.sets]
    set_cells = np.cumsum([int(cell[-1])] + [len(t.alias) for t in sets], dtype=np.int64)
    cells = np.empty((int(set_cells[-1]), 2), dtype=np.uint64)
    most = int(sizes.max(initial=0))
    _fill_choices(order, source.rate, first, mean, bits, cell, cells, np.empty(most, dtype=np.uint64),
                  np.empty(most, dtype=np.int64), np.empty(most, dtype=np.int64))

    choices = np.zeros((len(sets), 4), dtype=np.int64)
    factors = [np.zeros(0, dtype=np.uint64)]
    at = 0
    for i, ((listed, _), table) in enumerate(zip(source.sets, sets)):
        choices[i] = (table.bits, set_cells[i], at, len(listed[0]))
        cells[set_cells[i]:set_cells[i + 1], 0] = table.threshold
        cells[set_cells[i]:set_cells[i + 1], 1] = table.alias
        factors.append(np.array(listed, dtype=np.uint64).reshape(-1))
        at += len(factors[-1])

    counts, guide, start, known = [], np.zeros((nb, 1 << GUIDE_BITS), dtype=np.int32), 0, {}
    marks = np.arange(1 << GUIDE_BITS, dtype=np.uint64) << np.uint64(64 - GUIDE_BITS)
    for b, limbs in enumerate(mean.tolist()):
        blocks[b, B_THRESHOLD] = start
        if every[b]:
            blocks[b, B_ROOM] = shots
            continue
        total = shots * _from_limbs(limbs)
        made = known.get(total)
        if made is None:
            table = _fast_count_table(total)
            made = known[total] = (table, np.searchsorted(table.thresholds, marks, side="right"))
        table, guide[b] = made
        blocks[b, B_COUNT] = table.first
        blocks[b, B_ROOM] = table.first + len(table.thresholds)
        counts.append(table.thresholds)
        start += len(table.thresholds)

    rows = np.zeros(n + 1, dtype=np.int64)
    entries = np.zeros(len(source.entries), dtype=np.int64)
    entry = np.empty(len(source.target), dtype=np.uint32 if q == 2 else np.uint64)
    _sorted_entries(order, source.rows, source.entries, source.target, source.value, q, rows, entries, entry)
    size = keys[lead] & 0xFF
    blocks[:, B_RANK] = ranks
    blocks[:, B_ROW] = rows[first[:-1]]
    blocks[:, B_WIDTH] = np.where((size <= 4) & (np.array(ranks, dtype=np.int64) == 1), size, 0)
    blocks[:, B_ENTRY] = entries[rows[first[:-1]]]
    thresholds = np.concatenate(counts) if counts else np.zeros(0, dtype=np.uint64)
    return EventPlan(q, width, shots, blocks, cells, thresholds, guide.reshape(-1), entries, entry,
                     source.choice[order], choices, np.concatenate(factors))
