"""
From a detector error model to the arrays that the kernels of the event sampler read.

`build_plan` gives the sources of `_poisson_rates.event_sources`, sorted into the blocks of
`docs/design/noise-events.md`, with their tables. native/src/poisson_build.cpp makes the arrays, and numba those of a model
that it leaves to Python and without the extension. All of it is exact, so the arrays are the same everywhere.

A rate is held as three uint64 limbs, lowest first, in units of 2**-RATE_BITS.
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import NamedTuple

import numpy as np

from . import _backend
from . import _poisson_plan as rules
from ._lazy_jit import _kernel, njit
from ._model_store import ModelStore
from ._poisson_rates import (FIXED, LINE, ONCE, RATE_BITS, SPAN, event_sources, subgroup_rate,
                             subgroup_rates, table_parts)
from ._poisson_tables import CountTable, choice_table, count_table
from ._primes import isprime
from ._signals import whole_tuple

_LIMB = (1 << 64) - 1
# The count of a block is looked up from the top GUIDE_BITS bits of its word, then by stepping. This is
# a matter of speed only.
GUIDE_BITS = 10
# At q = 2 the low bits of an entry are a mask of the rows of its source that have the target.
MASK_BITS = rules.FIELD_ROWS
# The columns of EventPlan.blocks.
(B_KIND, B_EVERY, B_VALUES, B_FIRST, B_MANY, B_CELL, B_COUNT, B_THRESHOLD, B_ROOM, B_RANK, B_ROW, B_WIDTH,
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
            value steps, first source, number of sources plus 2**32 times the cells of its table of classes, first word
            in `cells` or -1 if every candidate stays, smallest count, first count threshold, the largest number of events that the count table can give, rows of a source, first
            row, entries of a source if all have the same number (else 0), and first entry.
        cells (np.ndarray): uint64, two words in a row. For each block with a first word: the largest rest of a word with
            which a candidate for each source stays, then for each cell of its table of classes the first source of the
            class plus 2**32 times the number of its sources. Both are filled up with 0 to an even number of words. After
            all blocks threshold and alias of each cell in the choice tables of the first-event sources.
        counts (np.ndarray): uint64, the count thresholds of all blocks.
        guide (np.ndarray): int32, 2**GUIDE_BITS for each block: the number of thresholds that are at most
            the smallest word with these top bits.
        entries (np.ndarray): int64, the first entry of each row, and the end of the last one. At q = 2 only the
            blocks without a number of entries have rows here.
        entry (np.ndarray): The entries of all sources. At q = 2 the target times 16, plus the mask of the rows of
            the source that have it, or 1 where the block has a list of rows. A source with fewer entries than
            its block says has zeros at the end. Otherwise uint64, with the target in the low half and the value
            in the high half, times 2**32 mod q at odd q.
        choice (np.ndarray): int64, for a first-event source the row of `choices` with its table, else -1. Empty if
            the model has no such source.
        choices (np.ndarray): int64: bits, first cell, first factor and number of rows of each table.
        factors (np.ndarray): uint64, the coefficients of the rows, choice by choice.
        mean (np.ndarray): uint64, three limbs for each block, the lowest first: the rate of its candidates.

    With `counts` and `guide` empty, the count tables are not made yet, and the columns of `blocks` for them are 0.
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
    mean: np.ndarray


class _Sources(NamedTuple):
    """
    Sources in the order of the model. `sets` holds the (choices, weights) of each first-event table.

    At q = 2 a source with its coefficients in the field of the shot has its entries in `mask_entry` from
    mask_ptr[s] to mask_ptr[s + 1], as in EventPlan. The other sources have none there. If every source is of
    this kind, there may be no list of rows. Source s belongs to mechanism origin[s], and element[s] is the element that a
    fixed row of a table adds, 0 for other sources.
    """

    kind: np.ndarray
    every: np.ndarray
    rate: np.ndarray
    rank: np.ndarray
    choice: np.ndarray
    sets: list
    rows: np.ndarray | None = None
    entries: np.ndarray | None = None
    target: np.ndarray | None = None
    value: np.ndarray | None = None
    mask_ptr: np.ndarray | None = None
    mask_entry: np.ndarray | None = None
    origin: np.ndarray | None = None
    element: np.ndarray | None = None


def _limbs(rate: int) -> tuple:
    return rate & _LIMB, rate >> 64 & _LIMB, rate >> 128


def _from_limbs(limbs) -> int:
    low, middle, high = limbs
    return low | middle << 64 | high << 128


@_kernel(nogil=True)
def _reduce_mechanisms(n_gens, sizes, tgt, val, tabled, q, rank, col_ptr, cols, mat_ptr, mat, coord_ptr, coord, order,
                       work, original):
    """
    The reduced row echelon form of the generators of each mechanism, over the prime q. At q = 2 a mechanism
    without a table keeps its first independent generators instead.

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
        if q == 2 and not tabled[m]:
            # original gets the generators in echelon form, with their pivots in order[w:]. work keeps the
            # generators themselves.
            for g in range(r):
                for i in range(w):
                    original[done * w + i] = work[g * w + i]
                for p in range(done):
                    if original[done * w + order[w + p]]:
                        for i in range(w):
                            original[done * w + i] ^= original[p * w + i]
                for i in range(w):
                    if original[done * w + i]:
                        order[w + done] = i
                        for c in range(w):
                            work[done * w + c] = work[g * w + c]
                        done += 1
                        break
        first_coord = nk
        for c in range(w if q != 2 or tabled[m] else 0):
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
                  rec_choice, kind, every, rate, ranks, choice, origin, elements, rows, entries, target, value, size):
    """
    The sources of all mechanisms in order. Entry x of the recipe of a mechanism says what it adds: the sum of the
    rows in the bits of rec_element[x] for a FIXED source, else all rows. size returns the numbers of sources,
    rows and entries.
    """
    ns = 0
    nr = 0
    e = 0
    for m in range(recipe.shape[0]):
        if recipe[m] < 0:
            continue
        r = rank[m]
        c0 = col_ptr[m]
        w = col_ptr[m + 1] - c0
        a0 = mat_ptr[m]
        for x in range(rec_ptr[recipe[m]], rec_ptr[recipe[m] + 1]):
            kind[ns] = rec_kind[x]
            every[ns] = rec_every[x]
            choice[ns] = rec_choice[x]
            origin[ns] = m
            elements[ns] = rec_element[x] if rec_kind[x] == FIXED else 0
            for i in range(3):
                rate[ns, i] = rec_rate[x, i]
            if rec_kind[x] == FIXED:
                element = rec_element[x]
                for c in range(w):
                    v = np.int64(0)
                    for p in range(r):
                        v ^= mat[a0 + p * w + c] & (element >> p)
                    if v & 1:
                        target[e] = cols[c0 + c]
                        value[e] = 1
                        e += 1
                nr += 1
                entries[nr] = e
                ranks[ns] = 1
            else:
                for p in range(r):
                    for c in range(w):
                        v = mat[a0 + p * w + c]
                        if v:
                            target[e] = cols[c0 + c]
                            value[e] = v
                            e += 1
                    nr += 1
                    entries[nr] = e
                ranks[ns] = r
            ns += 1
            rows[ns] = nr
    size[0] = ns
    size[1] = nr
    size[2] = e


@_kernel(nogil=True)
def _qubit_mechanisms(n_gens, sizes, tgt, val, least_rank, width, origin, rank, ptr, entry):
    """
    The sources of mechanisms with at most FIELD_ROWS generators at q = 2, in one pass, with the masks of
    EventPlan.entry: one source for each mechanism m of rank at least least_rank[m] > 0. Returns the number of them.
    """
    seen = np.full(width, -1, dtype=np.int64)       # the last mechanism with the target
    place = np.empty(width, dtype=np.int64)         # and the entry it has there
    basis = np.empty(MASK_BITS, dtype=np.int64)
    every_row = (1 << MASK_BITS) - 1
    gen = 0
    e = 0
    ns = 0
    end = 0
    for m in range(n_gens.shape[0]):
        r = n_gens[m]
        begin = end
        for g in range(r):
            for _ in range(sizes[gen + g]):
                t = tgt[e]
                if val[e] & 1:
                    if seen[t] != m:
                        seen[t] = m
                        place[t] = end
                        entry[end] = t << MASK_BITS
                        end += 1
                    entry[place[t]] ^= 1 << g
                e += 1
        gen += r
        # The masks are the columns of the generators. In echelon form their lowest bits are the first
        # independent generators.
        kept = 0
        for p in range(r):
            basis[p] = 0
        for i in range(begin, end):
            x = np.int64(entry[i]) & every_row
            p = 0
            while x:
                while not x >> p & 1:
                    p += 1
                if basis[p] == 0:
                    basis[p] = x
                    kept += 1
                    break
                x ^= basis[p]
        if kept < least_rank[m]:
            end = begin
            continue
        if kept < r:
            for i in range(begin, end):
                x = np.int64(entry[i])
                y = 0
                k = 0
                for p in range(r):
                    if basis[p]:
                        y |= (x >> p & 1) << k
                        k += 1
                entry[i] = x >> MASK_BITS << MASK_BITS | y
        origin[ns] = m
        rank[ns] = kept
        ns += 1
        ptr[ns] = end
    return ns


@_kernel(nogil=True)
def _row_masks(kind, rows, entries, target, width, ptr, entry):
    """Sets the masks of EventPlan.entry of the sources that have them, from lists of rows."""
    seen = np.full(width, -1, dtype=np.int64)
    place = np.empty(width, dtype=np.int64)
    end = 0
    for s in range(kind.shape[0]):
        n = rows[s + 1] - rows[s]
        if kind[s] == FIXED or (kind[s] == SPAN and n <= MASK_BITS):
            for g in range(n):
                for e in range(entries[rows[s] + g], entries[rows[s] + g + 1]):
                    t = np.int64(target[e])
                    if seen[t] != s:
                        seen[t] = s
                        place[t] = end
                        entry[end] = t << MASK_BITS
                        end += 1
                    entry[place[t]] ^= 1 << g
        ptr[s + 1] = end
    return end


def _table_parts(table, responses: list, q: int, sets: list) -> list:
    """
    The sources of a mechanism with a table, as tuples of a kind, the element of a FIXED source, a rate, and the set of
    choices in `sets`, which gets the new one, or -1. `responses` has those of the generators in terms of the rows.
    """
    rates, rate, choices, weights = table_parts(table, responses, q)
    if rates is not None:
        return [(FIXED, element, rate, -1) for element, rate in enumerate(rates) if rate]
    if rate == 0:
        return []
    sets.append((choices, weights))
    return [(ONCE, 0, rate, len(sets) - 1)]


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
        known = subgroup_rates(probabilities)
        for pair in pairs.tolist():
            rate, r = known[pair // span], pair % span
            if rate is None:
                add(SPAN, 0, None)
            elif r == 1:
                if rate * (q - 1) // q:
                    add(FIXED if q == 2 else LINE, 1, rate * (q - 1) // q)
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
            for part in _table_parts(tables[key[0]], coordinates, q, sets):
                add(*part)
            ptr.append(len(kinds))
        recipe[m] = known
    arrays = (np.array(ptr, dtype=np.int64), np.array(kinds, dtype=np.int64), np.array(elements, dtype=np.int64),
              np.array(rates, dtype=np.uint64).reshape(-1, 3), np.array(every, dtype=np.bool_),
              np.array(choice, dtype=np.int64))
    return recipe, arrays, sets


# Up to this many cells a matrix with a column for each entry of a mechanism is no cost.
_MANY_CELLS = 1 << 16


def _distinct_targets(sizes: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The number of different targets of each mechanism, whose entries are the next sizes[m] of `targets`."""
    owner = np.repeat(np.arange(len(sizes)), sizes)
    order = np.lexsort((targets, owner))
    owner, targets = owner[order], targets[order]
    new = np.ones(len(owner), dtype=np.bool_)
    new[1:] = (owner[1:] != owner[:-1]) | (targets[1:] != targets[:-1])
    return np.bincount(owner[new], minlength=len(sizes))


def _prime_sources(dem, q: int, flat=None) -> _Sources:
    """`event_sources` at a prime q, as arrays. `flat` is `dem._flatten()` if it's at hand."""
    mech_prob, n_gens, sizes, tgt, val = dem._flatten() if flat is None else flat
    if not ((mech_prob >= 0.0) & (mech_prob <= 1.0)).all():     # also of a mechanism without a visible row
        raise ValueError("a probability must be in [0, 1]")
    n = len(n_gens)
    width = dem.num_detectors + dem.num_observables
    listed = [] if type(dem.__dict__.get("mechanisms")) is ModelStore else dem.mechanisms
    if q == 2 and n and n_gens.max() <= rules.FIELD_ROWS and all(m.table is None for m in listed):
        return _qubit_sources(mech_prob, n_gens, sizes, tgt, val, width)
    table_of = np.full(n, -1, dtype=np.int64)
    tables: dict = {}
    for m, mechanism in enumerate(listed):
        if mechanism.table is not None:
            table_of[m] = tables.setdefault(mechanism.table, len(tables))
    gen_ptr = np.concatenate(([0], np.cumsum(n_gens)))
    ent_ptr = np.concatenate(([0], np.cumsum(sizes)))
    mech_ent = ent_ptr[gen_ptr[1:]] - ent_ptr[gen_ptr[:-1]]
    tabled = table_of >= 0
    cells = n_gens * mech_ent
    if cells.max(initial=0) > _MANY_CELLS:
        cells = n_gens * _distinct_targets(mech_ent, tgt)
    most = int(cells.max(initial=0))
    rank = np.empty(n, dtype=np.int64)
    col_ptr, mat_ptr, coord_ptr = (np.zeros(n + 1, dtype=np.int64) for _ in range(3))
    cols = np.empty(int(mech_ent.sum()), dtype=np.int64)
    mat = np.empty(int(cells.sum()), dtype=np.int64)
    coord = np.empty(int((n_gens[tabled] ** 2).sum()), dtype=np.int64)
    _reduce_mechanisms(n_gens, sizes, tgt, val, tabled, q, rank, col_ptr, cols, mat_ptr, mat, coord_ptr, coord,
                       np.empty(int((mech_ent + n_gens).max(initial=0)) + 1, dtype=np.int64),
                       np.empty(most, dtype=np.int64), np.empty(most, dtype=np.int64))
    recipe, arrays, sets = _recipes(dem, mech_prob, rank, table_of, list(tables), coord_ptr, coord, q)
    rec_ptr, rec_kind = arrays[:2]
    fixed = np.concatenate(([0], np.cumsum(rec_kind == FIXED)))[rec_ptr]
    fixed = np.diff(fixed)
    other = np.diff(rec_ptr) - fixed
    live = recipe[recipe >= 0]
    used = recipe >= 0
    room = int(fixed[live].sum() + other[live].sum())
    room_rows = int(fixed[live].sum() + (other[live] * rank[used]).sum())
    columns = np.diff(col_ptr)[used]
    room_entries = int((fixed[live] * columns).sum() + (other[live] * rank[used] * columns).sum())
    target_type = np.int32 if width <= 1 << 31 else np.int64
    each = (np.empty(room, dtype=np.int64), np.empty(room, dtype=np.bool_), np.empty((room, 3), dtype=np.uint64),
            np.empty(room, dtype=np.int64), np.empty(room, dtype=np.int64))
    origin, element = np.empty(room, dtype=np.int64), np.empty(room, dtype=np.int64)
    lists = (np.zeros(room + 1, dtype=np.int64), np.zeros(room_rows + 1, dtype=np.int64),
             np.empty(room_entries, dtype=target_type), np.empty(room_entries, dtype=np.uint64))
    size = np.zeros(3, dtype=np.int64)
    _emit_sources(recipe, rank, col_ptr, cols, mat_ptr, mat, *arrays, *each, origin, element, *lists, size)
    ns, nr, ne = size.tolist()
    rows, entries, target, value = lists
    return _with_masks(_Sources(*(a[:ns] for a in each), sets, rows[:ns + 1], entries[:nr + 1], target[:ne],
                                value[:ne], origin=origin[:ns], element=element[:ns]), q, width)


def _mask_type(width: int):
    return np.uint32 if width <= 1 << 32 - MASK_BITS else np.uint64


def _with_masks(source: _Sources, q: int, width: int) -> _Sources:
    if q != 2:
        return source
    ptr = np.zeros(len(source.kind) + 1, dtype=np.int64)
    entry = np.empty(len(source.target), dtype=_mask_type(width))
    end = _row_masks(source.kind, source.rows, source.entries, source.target, width, ptr, entry)
    return source._replace(mask_ptr=ptr, mask_entry=entry[:end])


def _qubit_sources(mech_prob, n_gens, sizes, tgt, val, width: int) -> _Sources:
    """The sources of a model at q = 2 without tables and without a mechanism of more than FIELD_ROWS generators."""
    n = len(n_gens)
    origin, rank, ptr = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64), np.zeros(n + 1, dtype=np.int64)
    entry = np.empty(len(tgt), dtype=_mask_type(width))
    probabilities, which = np.unique(mech_prob, return_inverse=True)
    rates = subgroup_rates(probabilities)
    # A rate of 0 gives no source. Half of a rate of 1 is 0.
    least = np.array([1 if r is None or r > 1 else 2 if r else MASK_BITS + 1 for r in rates], dtype=np.int64)[which]
    ns = _qubit_mechanisms(n_gens, sizes, tgt, val, least, width, origin, rank, ptr, entry)
    which, rank = which[origin[:ns]], rank[:ns]
    # A source of one row leaves out the events that add zero, except where every shot has one.
    fixed = np.array([r is not None for r in rates], dtype=np.bool_)[which] & (rank == 1)
    limbs = np.array([_limbs(r or 0) + _limbs((r or 0) >> 1) for r in rates], dtype=np.uint64).reshape(-1, 2, 3)
    return _Sources(np.where(fixed, FIXED, SPAN), ~fixed & np.array([r is None for r in rates], dtype=np.bool_)[which],
                    limbs[which, fixed.astype(np.int64)], rank, np.full(ns, -1, dtype=np.int64), [],
                    mask_ptr=ptr[:ns + 1], mask_entry=entry[:ptr[ns]], origin=origin[:ns],
                    element=np.zeros(ns, dtype=np.int64))


def _listed_sources(sources: list, q: int, width: int) -> _Sources:
    """The arrays of a list of `Source`s."""
    rows = [row for s in sources for row in s.rows]
    pairs = [pair for row in rows for pair in row]
    sets: dict = {}
    choice = [sets.setdefault((s.choices, s.weights), len(sets)) if s.kind == ONCE else -1 for s in sources]
    listed = _Sources(np.array([s.kind for s in sources], dtype=np.int64),
                      np.array([s.rate is None for s in sources], dtype=np.bool_),
                      np.array([_limbs(s.rate or 0) for s in sources], dtype=np.uint64).reshape(-1, 3),
                      np.array([len(s.rows) for s in sources], dtype=np.int64), np.array(choice, dtype=np.int64),
                      list(sets), np.cumsum([0] + [len(s.rows) for s in sources], dtype=np.int64),
                      np.cumsum([0] + [len(row) for row in rows], dtype=np.int64),
                      np.array([t for t, _ in pairs], dtype=np.int32 if width <= 1 << 31 else np.int64),
                      np.array([v for _, v in pairs], dtype=np.uint64))
    return _with_masks(listed, q, width)


@_kernel(nogil=True)
def _source_keys(kind, every, rank, ptr, lists, keys):
    """
    Keys 1 to 4 of the order of the sources, as one number. Source s has the entries ptr[s] .. ptr[s + 1] - 1, and one
    without any is left alone. At q > 2 every span has a list of rows, and `lists` is set.
    """
    for s in range(kind.shape[0]):
        n = ptr[s + 1] - ptr[s]
        if n == 0:
            continue
        # rules.size_class, with 9, 10, ... for 16, 32, ...
        size = n + (n & 1 if n > 1 else 0)
        if n > 8:
            size = 9
            room = 16
            while room < n:
                room *= 2
                size += 1
        listed = kind[s] == ONCE or (kind[s] == SPAN and (lists or rank[s] > MASK_BITS))
        keys[s] = ((np.int64(every[s]) << 2 | kind[s]) << 48) | (rank[s] if listed else 0) << 8 | size


@_kernel(nogil=True)
def _rate_bits(every, rate, out):
    """The e with 2**(e - 1) < rate <= 2**e of each source, and 0 for one with an event in every shot."""
    one = np.uint64(1)
    zero = np.uint64(0)
    for s in range(every.shape[0]):
        out[s] = 0
        if every[s]:
            continue
        # The bits of rate - 1.
        low, middle, high = rate[s, 0], rate[s, 1], rate[s, 2]
        if low == zero:
            if middle == zero:
                high -= one
            middle -= one
        low -= one
        word, bits = (high, 128) if high else (middle, 64) if middle else (low, 0)
        for k in (32, 16, 8, 4, 2, 1):
            if word >> np.uint64(k):
                word >>= np.uint64(k)
                bits += k
        out[s] = bits + np.int64(word)


@_kernel(nogil=True)
def _class_sizes(class_of, rate, many, largest):
    """The number of sources of each class, and its largest rate."""
    for s in range(class_of.shape[0]):
        c = class_of[s]
        many[c] += 1
        for i in range(2, -1, -1):
            if rate[s, i] != largest[c, i]:
                if rate[s, i] > largest[c, i]:
                    for j in range(3):
                        largest[c, j] = rate[s, j]
                break


def _cut_blocks(classes, shots: int) -> list:
    """
    The blocks of the rule, as (every, mean, cell, parts), in order. A part is (class, sources, cells, largest rate). `cell`
    is the rate of a cell in a block of several classes, and 0 with one class.

    Args:
        classes (list): (keys 1 to 4, whether every shot has one event, e, number of sources, largest rate) of each class.
        shots (int): The shots of a tile.

    Returns:
        list: The blocks. The sources of a class follow each other, and the classes are in the order of the parts.
    """
    events = (rules.MAX_BLOCK_EVENTS << RATE_BITS) // shots
    most = rules.MAX_BLOCK_WORK // shots
    out = []

    def close(parts, load):
        if len(parts) == 1:
            out.append((False, load, 0, parts))
        elif parts:
            cell = max(1, load // (rules.CLASS_CELLS * len(parts)))
            parts = [(c, n, -(-n * top // cell), top) for c, n, _, top in parts]
            out.append((False, cell * sum(cells for _, _, cells, _ in parts), cell, parts))

    order = sorted(range(len(classes)), key=lambda c: (classes[c][0], -classes[c][2]))
    for group, members in itertools.groupby(order, key=lambda c: classes[c][0]):
        members = list(members)
        shared = []
        for c in members:
            _, every, _, n, top = classes[c]
            if every:
                out += [(True, 0, 0, [(c, 1, 0, 0)])] * n
            elif n * top > events or n > most:
                step = max(1, min(most, events // top))
                for at in range(0, n, step):
                    k = min(step, n - at)
                    out.append((False, k * top, 0, [(c, k, 0, top)]))
            else:
                shared.append((c, n, 0, top))
        parts, load, total = [], 0, 0
        for part in shared:
            _, n, _, top = part
            if parts and (load + n * top > events or total + n > most or top << rules.RATE_SPAN_BITS < load):
                close(parts, load)
                parts, load, total = [], 0, 0
            parts.append(part)
            load += n * top
            total += n
        close(parts, load)
    return out


@_kernel(nogil=True)
def _keep_bounds(order, rate, bits, scale, whole, top, out):
    """
    The largest rest of a word with which a candidate stays, for the sources in `order` of a class whose largest rate `top`
    has `bits` bits. With `whole` one of that rate always stays. Returns whether some candidate does not stay.
    """
    one = np.uint64(1)
    drops = False
    down = bits - 64
    limb = down >> 6
    right = np.uint64(down & 63)
    for i in range(order.shape[0]):
        s = order[i]
        if whole and rate[s, 0] == top[0] and rate[s, 1] == top[1] and rate[s, 2] == top[2]:
            out[i] = ~np.uint64(0)
            continue
        drops = True
        if down <= 0:
            r = rate[s, 0] << np.uint64(-down)
        else:
            r = rate[s, limb] >> right
            if limb < 2 and right:
                r |= rate[s, limb + 1] << (np.uint64(64) - right)
        high = _high_word(r, scale)
        if high >> np.uint64(63):
            bound = ~np.uint64(0)
        else:
            bound = high << one | (r * scale) >> np.uint64(63)
        out[i] = bound - one if bound else bound
    return drops


def _fill_cells(blocks, cut: list, first, order, rate) -> np.ndarray:
    """EventPlan.cells of the blocks. Sets the columns B_MANY and B_CELL of `blocks`."""
    parts, at = [], 0
    for b, (every, _, cell, members) in enumerate(cut):
        blocks[b, B_CELL] = -1
        if every:
            continue
        k = int(first[b + 1] - first[b])
        in_table = sum(cells for _, _, cells, _ in members)
        blocks[b, B_MANY] = k | in_table << 32
        words = np.zeros(k + (k & 1) + in_table + (in_table & 1), dtype=np.uint64)
        i, before, drops = 0, k + (k & 1), False
        for _, n, cells, top in members:
            bits = top.bit_length()
            scale = min(_LIMB, (n << 63 + bits) // (cells * cell) if cell else (1 << 63 + bits) // top)
            lo = int(first[b]) + i
            drops |= _keep_bounds(order[lo:lo + n], rate, bits, np.uint64(scale), cell == 0,
                                  np.array(_limbs(top), dtype=np.uint64), words[i:i + n])
            words[before:before + cells] = n << 32 | i
            before += cells
            i += n
        if cell or drops:
            blocks[b, B_CELL] = at
            at += len(words)
            parts.append(words)
    return (np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64)).reshape(-1, 2)


@_kernel(nogil=True)
def _lay_masks(order, ptr, entry, first, width, start, out):
    """
    The entries of the blocks b with width[b] > 0 in EventPlan.entry at q = 2, from start[b] on. Block b has the
    sources first[b] .. first[b + 1] - 1 of the order.
    """
    for b in range(width.shape[0]):
        at = start[b]
        for i in range(first[b], first[b + 1] if width[b] else first[b]):
            s = order[i]
            n = ptr[s + 1] - ptr[s]
            for k in range(n):
                out[at + k] = entry[ptr[s] + k]
            for k in range(n, width[b]):
                out[at + k] = 0
            at += width[b]


@_kernel(nogil=True)
def _lay_rows(order, rows, entries, target, value, q, block_of, width, ne, block_row, block_entry, new_entries, entry):
    """
    The rows and entries of the blocks without masks, in the order of the sources, from entry ne on. Returns the
    numbers of rows and entries. block_row and block_entry get the first row and entry of each block. A source has
    width[b] entries in a block b with width[b] > 0, with zeros at the end.
    """
    nr = 0
    shift = np.uint64(32)
    last = -1
    new_entries[0] = ne
    for i in range(order.shape[0]):
        b = block_of[i]
        if q == 2 and width[b]:
            continue
        if b != last:
            block_row[b] = nr
            block_entry[b] = ne
            last = b
        s = order[i]
        for r in range(rows[s], rows[s + 1]):
            for e in range(entries[r], entries[r + 1]):
                if q == 2:
                    entry[ne] = np.int64(target[e]) << MASK_BITS | 1
                else:
                    v = value[e]
                    if q % 2:
                        v = (v << shift) % np.uint64(q)
                    entry[ne] = v << shift | np.uint64(target[e])
                ne += 1
            if width[b]:
                for _ in range(entries[r + 1] - entries[r], width[b]):
                    entry[ne] = 0
                    ne += 1
            nr += 1
            new_entries[nr] = ne
    return nr, ne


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
    if not 0 < mean <= 1 << 16 + RATE_BITS:     # the error bound below needs it
        return count_table(mean)
    middle = mean >> RATE_BITS
    room = 144 + 13 * math.isqrt(middle + 1)
    down, up = np.empty((min(room, middle), 2), dtype=np.uint64), np.empty((room, 2), dtype=np.uint64)
    # Rounded so that inverse * n < 2**128 for every n <= mean. It is at most 2 too small if mean >= 1.
    inverse = (_LIMB << 64 | _LIMB) * (1 << RATE_BITS) // mean if middle else 0
    digits = np.array([mean >> 32 * i & 0xFFFFFFFF for i in range(5)], dtype=np.uint64)
    n_down, n_up = whole_tuple(_count_terms(middle, np.uint64(inverse >> 64), np.uint64(inverse & _LIMB), digits, down,
                                            up))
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
        return 0 if q == 2 and rank <= rules.FIELD_ROWS else -(-rank // rules.values_per_word(q))
    return 0 if kind == FIXED else 1


@functools.lru_cache(maxsize=4096)
def _rate_words(probability: float, q: int) -> tuple:
    """
    `subgroup_rate` for the native builder: whether it is None, its limbs, and those of a source of one row.

    The builder computes the same integers itself and asks here for probability 1 and where its precision does not settle
    the last bit.
    """
    rate = subgroup_rate(probability)
    return (rate is None, *_limbs(rate or 0), *_limbs((rate or 0) * (q - 1) // q))


def _slow_counts(low: int, middle: int, high: int) -> tuple:
    """`count_table` for the native builder."""
    table = count_table(_from_limbs((low, middle, high)))
    return table.first, table.thresholds.tolist()


# `_choice_sets` of a model without first-event tables.
_NO_SETS = (np.zeros((0, 2), dtype=np.uint64), np.zeros((0, 4), dtype=np.int64), np.zeros(0, dtype=np.uint64))


def _choice_sets(sets: list, first_cell: int) -> tuple:
    """The cells of the first-event tables, EventPlan.choices, whose cells start at first_cell, and EventPlan.factors."""
    if not sets:
        return _NO_SETS
    choices = np.zeros((len(sets), 4), dtype=np.int64)
    cells, factors = [np.zeros((0, 2), dtype=np.uint64)], [np.zeros(0, dtype=np.uint64)]
    at = 0
    for i, (listed, weights) in enumerate(sets):
        table = choice_table(weights)
        choices[i] = (table.bits, first_cell, at, len(listed[0]))
        cells.append(np.stack((table.threshold, table.alias.astype(np.uint64)), axis=1))
        factors.append(np.array(listed, dtype=np.uint64).reshape(-1))
        first_cell += len(table.alias)
        at += len(factors[-1])
    return np.concatenate(cells), choices, np.concatenate(factors)


@functools.lru_cache(maxsize=1)
def _error_mechanism() -> type:
    # sdim.dem is large, and a program without models does not import it.
    from .dem import ErrorMechanism

    return ErrorMechanism


@functools.lru_cache(maxsize=64)
def _plan_rules(q: int, shots: int) -> tuple:
    """The constants of the blocks, as in EventRules in native/src/poisson_rows.hpp."""
    limit = (rules.MAX_BLOCK_EVENTS << RATE_BITS) // shots
    return (rules.MAX_BLOCK_WORK // shots, limit >> 128, rules.RATE_SPAN_BITS, rules.CLASS_CELLS,
            rules.values_per_word(q))


class _Tables:
    """What the native builder asks about the tables of a model."""

    def __init__(self, q: int):
        self.q = q
        self.numbers: dict = {}
        self.sets: list = []
        # At composite q sources with equal choices share a set, as in `_listed_sources`.
        self.shared: dict | None = None if isprime(q) else {}

    def index(self, table) -> int:
        return self.numbers.setdefault(table, len(self.numbers))

    def parts(self, number: int, rank: int, responses: list) -> list:
        parts = [(kind, rate is None, element, *_limbs(rate or 0), chosen) for kind, element, rate, chosen
                 in _table_parts(list(self.numbers)[number], responses, self.q, self.sets)]
        if self.shared is None or not parts:
            return parts
        new = len(self.sets) - 1    # of the only source
        chosen = self.shared.setdefault(tuple(map(tuple, self.sets[new])), new)
        if chosen != new:
            self.sets.pop()
        return [(*parts[0][:-1], chosen)]


def _native_plan(mechanisms, q: int, width: int, shots: int, counts: bool = True) -> EventPlan | None:
    """`build_plan` from sdim._native, or None without it and for a model that it leaves to Python."""
    native = _backend._native()
    if native is None:
        return None
    tables = _Tables(q)
    made = native.poisson_plan(mechanisms, _error_mechanism(), q, width, shots, *_plan_rules(q, shots), _rate_words,
                               _slow_counts, tables.index, tables.parts, counts)
    if made is None:
        return None
    blocks, cells, thresholds, guide, entries, entry, choice, mean = made
    set_cells, choices, factors = _choice_sets(tables.sets, len(cells))
    if tables.sets:
        cells = np.concatenate((cells, set_cells))
    return EventPlan(q, width, shots, blocks, cells, thresholds, guide, entries, entry, choice, choices, factors, mean)


@functools.lru_cache(maxsize=64)
def _row_rules(q: int, width: int) -> tuple | None:
    """What the native EventRows of a model needs besides its mechanisms and its seed, or None for a size without one."""
    if not 0 < width <= 1 << 32 or not 1 < q < 1 << 31:
        return None
    shots = rules.tile_shots(width, q)
    return shots, _plan_rules(q, shots), rules.row_bytes(width, q), -pow(q, -1, 1 << 32) % (1 << 32) if q % 2 else 0


def native_rows(dem, start: int, gamma: int, stream: int):
    """
    (q, width, shots, rows, copy): `rows` is the native EventRows of `build_plan(dem, False)`, made without the arrays of
    an EventPlan. For a model that holds a list, `copy` is what `unpacked_columns` of sdim._native makes the columns of
    a ModelStore from. It is None for one that holds a ModelStore. None for a model that `build_plan` refuses, and for a
    list with a table or with anything else than plain floats and ints.
    """
    held = dem.__dict__.get("mechanisms")
    native = _backend._native()
    if native is None or type(held) is not ModelStore and type(held) is not list:
        return None
    q = dem.dimension
    width = dem.num_detectors + dem.num_observables
    made = _row_rules(q, width)
    if made is None:
        return None
    shots, limits, stride, nprime = made
    rest = q, width, shots, *limits, _rate_words, _slow_counts, stride, start, gamma, stream, nprime
    if type(held) is ModelStore:
        rows, copy = native.event_rows_of_model(held.columns(), *rest), None
    else:
        rows, copy = native.event_rows_of_list(held, _error_mechanism(), *rest) or (None, None)
    return None if rows is None else (q, width, shots, rows, copy)


def _class_order(keys, every, rate, shots: int) -> tuple:
    """
    The blocks of `_cut_blocks` for sources with these keys 1 to 4 and rates, the first place of each block in the order
    of the sources and the end of the last one, and that order.
    """
    bits = np.empty(len(keys), dtype=np.int64)
    _rate_bits(every, rate, bits)
    distinct, class_of = np.unique(keys << 8 | bits, return_inverse=True)
    many = np.zeros(len(distinct), dtype=np.int64)
    largest = np.zeros((len(distinct), 3), dtype=np.uint64)
    _class_sizes(class_of, rate, many, largest)
    cut = _cut_blocks([(key >> 8, bool(key >> 58), key & 0xFF, size, _from_limbs(top)) for key, size, top
                       in zip(distinct.tolist(), many.tolist(), largest.tolist())], shots)
    first = np.zeros(len(cut) + 1, dtype=np.int64)
    np.cumsum([sum(size for _, size, _, _ in parts) for _, _, _, parts in cut], out=first[1:])
    place = np.empty(len(distinct), dtype=np.int64)
    # A class has its place from its first block. The blocks of one class follow each other.
    place[list(dict.fromkeys(part[0] for block in cut for part in block[3]))] = np.arange(len(distinct))
    return cut, first, np.argsort(place[class_of], kind="stable")


def _source_order(source: _Sources, q: int, shots: int) -> tuple:
    """Keys 1 to 4 of each source, and `_class_order` of the sources."""
    keys = np.empty(len(source.kind), dtype=np.int64)
    if source.rows is not None:
        _source_keys(source.kind, source.every, source.rank, source.entries[source.rows], q != 2, keys)
    if q == 2:
        # After the lists: the number of targets of a source counts, not that of its entries.
        _source_keys(source.kind, source.every, source.rank, source.mask_ptr, False, keys)
    return keys, *_class_order(keys, source.every, source.rate, shots)


def _set_counts(blocks, mean, shots: int) -> tuple:
    """EventPlan.counts and EventPlan.guide for blocks with these mean rates. Sets the columns of `blocks` for them."""
    nb = len(blocks)
    parts, guide, start, known = [], np.zeros((nb, 1 << GUIDE_BITS), dtype=np.int32), 0, {}
    marks = np.arange(1 << GUIDE_BITS, dtype=np.uint64) << np.uint64(64 - GUIDE_BITS)
    for b, limbs in enumerate(mean.tolist()):
        blocks[b, B_THRESHOLD] = start
        if blocks[b, B_EVERY]:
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
        parts.append(table.thresholds)
        start += len(table.thresholds)
    thresholds = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64)
    return thresholds, guide.reshape(-1)


def build_plan(dem, counts: bool = True) -> EventPlan:
    """
    The plan of the event sampler for a model.

    Args:
        dem (sdim.dem.DetectorErrorModel): An exact model.
        counts (bool): Whether the plan needs count tables. Without them the native builder leaves them out.

    Returns:
        EventPlan: Its arrays. They depend on the model alone.

    Raises:
        ValueError: As `_poisson_rates.event_sources`, for a target outside the model, for a dimension that is not
            between 1 and 2**31 - 1, or for a model with more than 2**32 detectors and observables.
    """
    q = int(dem.dimension)
    if not 1 <= q < 1 << 31:
        raise ValueError(f"the event sampler needs a dimension between 1 and 2**31 - 1, not {q}")
    width = int(dem.num_detectors) + int(dem.num_observables)
    if width > 1 << 32:
        raise ValueError("the event sampler takes at most 2**32 detectors and observables")
    shots = rules.tile_shots(width, q)
    prime = isprime(q)
    held = dem.__dict__.get("mechanisms")
    # The arrays of a model that has them, without its list of mechanisms. Such a model has no tables.
    mechanisms = (*held.columns(), None, []) if type(held) is ModelStore else dem.mechanisms
    plan = _native_plan(mechanisms, q, width, shots, counts)
    if plan is not None:
        return plan
    if prime:
        source = _prime_sources(dem, q)
    else:
        dem._flatten()      # refuses the targets and coefficients that it refuses at a prime q
        source = _listed_sources(event_sources(dem), q, width)
    keys, cut, first, order = _source_order(source, q, shots)
    nb = len(cut)
    mean = np.array([_limbs(block[1]) for block in cut], dtype=np.uint64).reshape(-1, 3)

    lead = order[first[:-1]]
    every = source.every[lead]
    kinds = source.kind[lead].tolist()
    ranks = source.rank[lead].tolist()
    blocks = np.zeros((nb, BLOCK_FIELDS), dtype=np.int64)
    blocks[:, B_KIND] = kinds
    blocks[:, B_EVERY] = every
    blocks[:, B_VALUES] = [_value_steps(k, r, q) for k, r in zip(kinds, ranks)]
    blocks[:, B_FIRST] = first[:-1]
    cells = _fill_cells(blocks, cut, first, order, source.rate)
    set_cells, choices, factors = _choice_sets(source.sets, len(cells))
    if source.sets:
        cells = np.concatenate((cells, set_cells))

    thresholds, guide = _set_counts(blocks, mean, shots)

    # The number of entries of each source of a block, if it is the same for all.
    size = keys[lead] & 0xFF
    masks = np.array([k == FIXED or (k == SPAN and r <= MASK_BITS) for k, r in zip(kinds, ranks)], dtype=np.bool_)
    if q == 2:
        size = np.where(masks, np.where(size <= 8, size, np.int64(8) << np.maximum(size - 8, 0)), 0)
        ends = np.concatenate(([0], np.cumsum(size * np.diff(first)))).astype(np.int64)
        blocks[:, B_ENTRY] = ends[:-1]
        listed = 0 if source.rows is None else len(source.target)
        entry = np.empty(int(ends[-1]) + listed, dtype=source.mask_entry.dtype)
        _lay_masks(order, source.mask_ptr, source.mask_entry, first, size, ends[:-1], entry)
        ne = int(ends[-1])
    else:
        size = np.where((size <= 8) & (np.array(ranks, dtype=np.int64) == 1), size, 0)
        entry = np.empty(len(source.target) + int((size * np.diff(first)).sum()), dtype=np.uint64)
        ne = 0
    blocks[:, B_RANK] = ranks
    blocks[:, B_WIDTH] = size
    entries = np.zeros(1, dtype=np.int64)
    if source.rows is not None and not (q == 2 and masks.all()):
        block_row, block_entry = np.zeros(nb, dtype=np.int64), np.zeros(nb, dtype=np.int64)
        entries = np.zeros(len(source.entries), dtype=np.int64)
        nr, ne = whole_tuple(_lay_rows(order, source.rows, source.entries, source.target, source.value, q,
                                       np.repeat(np.arange(nb), np.diff(first)), size, ne, block_row, block_entry,
                                       entries, entry))
        entries = entries[:nr + 1]
        blocks[:, B_ROW] = block_row
        if q != 2:
            blocks[:, B_ENTRY] = block_entry
    entry = entry[:ne]
    return EventPlan(q, width, shots, blocks, cells, thresholds, guide, entries, entry,
                     source.choice[order] if source.sets else np.zeros(0, dtype=np.int64), choices, factors, mean)
