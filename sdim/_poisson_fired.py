"""
The mechanisms that fired behind the rows of the event sampler, and what each of them drew.

`docs/design/noise-events.md` has the law and the draws. The rows come from the events of `sdim._poisson_kernel`. `FiredLists`
reads the same events again and draws the rest from a stream of its own, so a row is the same with and without lists.
`sdim._dem_event_sampler` uses it for the calls with `return_fired`.
"""

from __future__ import annotations

from fractions import Fraction
from typing import NamedTuple

import numpy as np

from . import _backend
from . import _poisson_plan as rules
from ._lazy_jit import _kernel, njit, thread_count
from ._model_store import ModelStore, TableStore
from ._poisson_build import (B_CELL, B_COUNT, B_EVERY, B_FIRST, B_KIND, B_MANY, B_ROOM, B_THRESHOLD, B_VALUES,
                             BLOCK_FIELDS, C_BITS, C_CELL, GUIDE_BITS, _class_order, _error_mechanism, _fill_cells,
                             _limbs, _listed_sources, _plan_rules, _prime_sources, _rate_words, _reduce_mechanisms,
                             _set_counts, _slow_counts, _source_order)
from ._poisson_kept import KeptLists
from ._poisson_draw import _fill_words, _high, _seed_lanes
from ._poisson_rates import (FIXED, LINE, ONCE, event_sources, neg_log_ratio, subgroup_rates, table_choices,
                             table_rates)
from ._poisson_tables import choice_table
from ._primes import isprime
from ._signals import whole_tuple

_LANES = rules.LANES
_BATCHES = rules.BATCHES
_COEFFICIENT_BIT = rules.COEFFICIENT_BIT
# Words are made this many groups of batches at a time.
_GROUPS = 16
# The columns of FiredPlan.forms and FiredPlan.effects.
(F_GENS, F_RANK, F_FREE, F_FIRST) = range(4)
(E_BITS, E_CELL, E_ROW) = range(3)
# What a record of a table is: an element that a fixed row added, the one choice of a first event, or a zero event.
_ELEMENT, _CHOICE, _ZERO = range(3)
# The bits of a digit in the sort of the records by mechanism.
_DIGIT = 11
# About the time that the list of an event takes, for the number of threads.
_EVENT_NS = 25
# A call for at most this many tiles goes without count tables, as `EventStream` does.
_FEW_TILES = 4


class FiredPlan(NamedTuple):
    """
    What the lists need on top of an `EventPlan`.

    Attributes:
        steps (np.ndarray): int64, the value steps of the marks of each block of the first draw.
        origin (np.ndarray): int32, the mechanism of each source, in the order of the blocks.
        element (np.ndarray): int32, the element of Z_2^rank that a fixed row of a table adds. Empty without tables.
        form (np.ndarray): int32, for each mechanism its row of `forms`, or -1 - t for the table t of `effect_ptr`.
        forms (np.ndarray): int64: generators, rank, free generators, and first number in `matrix`.
        matrix (np.ndarray): uint32. A form has a row of coefficients for each row of the sources (what adds
            it), and then one for each free generator (a combination that adds nothing).
        effect_ptr (np.ndarray): int64, the first row of `effects` of each table. Row 0 of a table is for the rows
            without effect, and row c for those with the element or the choice c - 1.
        effects (np.ndarray): int64: bits and first cell of the choice among the table rows with this effect, and the
            first of them in `effect_rows`. With one row there is no choice, and bits is 0.
        effect_rows (np.ndarray): int64, rows of the tables.
        effect_cells (np.ndarray): uint64, threshold and alias, as EventPlan.cells.
        zeros (np.ndarray): int64, the blocks of zero events, with the columns of EventPlan.blocks.
        zero_origin (np.ndarray): int32, the mechanism of each of their sources.
        zero_cells, zero_counts, zero_guide (np.ndarray): As in EventPlan.
        numbers (np.ndarray): int64, how many numbers each mechanism has in a list.
    """

    steps: np.ndarray
    origin: np.ndarray
    element: np.ndarray
    form: np.ndarray
    forms: np.ndarray
    matrix: np.ndarray
    effect_ptr: np.ndarray
    effects: np.ndarray
    effect_rows: np.ndarray
    effect_cells: np.ndarray
    zeros: np.ndarray
    zero_origin: np.ndarray
    zero_cells: np.ndarray
    zero_counts: np.ndarray
    zero_guide: np.ndarray
    numbers: np.ndarray


@_kernel(nogil=True)
def _solutions(n_gens, rank, coord_ptr, coord, own_rows, q, form, forms, matrix, plain):
    """
    The forms of the mechanisms with plain[m], each once. `coord` has the generators in terms of `rank` rows. The rows of
    the sources are these rows, or with own_rows the first independent generators. Returns the numbers of forms and of
    matrix entries.
    """
    most = 1
    for m in range(n_gens.shape[0]):
        most = max(most, n_gens[m])
    # Row p of `left` is the unit row p of the coordinates once all generators are read, and `made` how to make it.
    left = np.zeros((most, most), dtype=np.int64)
    made = np.zeros((most, most), dtype=np.int64)
    row = np.zeros(most, dtype=np.int64)
    how = np.zeros(most, dtype=np.int64)
    have = np.zeros(most, dtype=np.bool_)
    slots = np.full(64, -1, dtype=np.int64)
    nf = 0
    end = 0
    for m in range(n_gens.shape[0]):
        if not plain[m]:
            continue
        n = n_gens[m]
        r = rank[m]
        c0 = coord_ptr[m]
        have[:r] = False
        basic = 0
        free = end + r * n
        for g in range(n):
            for p in range(r):
                row[p] = coord[c0 + g * n + p]
            for i in range(n):
                how[i] = 0
            how[g] = 1
            for p in range(r):
                a = row[p]
                if a and have[p]:
                    for i in range(r):
                        row[i] = (row[i] + (q - a) * left[p, i]) % q
                    for i in range(n):
                        how[i] = (how[i] + (q - a) * made[p, i]) % q
            pivot = 0
            while pivot < r and row[pivot] == 0:
                pivot += 1
            if pivot == r:
                for i in range(n):
                    matrix[free + i] = how[i]
                free += n
                continue
            inverse = np.int64(1)
            power = row[pivot]
            if power != 1:
                b = q - 2
                while b > 0:
                    if b & 1:
                        inverse = inverse * power % q
                    power = power * power % q
                    b >>= 1
            for i in range(r):
                row[i] = row[i] * inverse % q
                left[pivot, i] = row[i]
            for i in range(n):
                how[i] = how[i] * inverse % q
                made[pivot, i] = how[i]
            have[pivot] = True
            for p in range(r):
                a = left[p, pivot]
                if p != pivot and have[p] and a:
                    for i in range(r):
                        left[p, i] = (left[p, i] + (q - a) * row[i]) % q
                    for i in range(n):
                        made[p, i] = (made[p, i] + (q - a) * how[i]) % q
            if own_rows:
                for i in range(n):
                    matrix[end + basic * n + i] = 1 if i == g else 0
            basic += 1
        if not own_rows:
            for p in range(r):
                for i in range(n):
                    matrix[end + p * n + i] = made[p, i]
        # The number of an equal form, from a hash table with open addressing.
        size = n * n
        if 2 * (nf + 1) > slots.shape[0]:
            slots = np.full(2 * slots.shape[0], -1, dtype=np.int64)
            for f in range(nf):
                at = _form_hash(forms[f, 0], forms[f, 1], matrix, forms[f, 3]) & (slots.shape[0] - 1)
                while slots[at] >= 0:
                    at = (at + 1) & (slots.shape[0] - 1)
                slots[at] = f
        at = _form_hash(n, r, matrix, end) & (slots.shape[0] - 1)
        while slots[at] >= 0:
            f = slots[at]
            if forms[f, 0] == n and forms[f, 1] == r:
                k = 0
                while k < size and matrix[forms[f, 3] + k] == matrix[end + k]:
                    k += 1
                if k == size:
                    break
            at = (at + 1) & (slots.shape[0] - 1)
        if slots[at] < 0:
            slots[at] = nf
            forms[nf, 0] = n
            forms[nf, 1] = r
            forms[nf, 2] = n - r
            forms[nf, 3] = end
            nf += 1
            end += size
        form[m] = slots[at]
    return nf, end


@njit(inline="always")
def _form_hash(n, r, matrix, first):
    h = np.uint64(n * 64 + r)
    for k in range(n * n):
        h = (h ^ np.uint64(matrix[first + k])) * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(29)
    return np.int64(h >> np.uint64(2))


class _Effects:
    """The rows of tables by effect, once for each pair of a table and the responses of its generators."""

    def __init__(self, q: int):
        self.q = q
        self.ptr, self.effects, self.rows, self.cells, self.at = [0], [], [], [], 0
        self.zero, self.steps, self.zero_steps = [], [], []

    def add(self, table, responses: list) -> None:
        q = self.q
        choices = table_choices(table, responses, q)
        rates = table_rates(choices, q)
        if rates is None:
            code = {response: 1 + k for k, response in enumerate(choices)}
        else:
            code = {response: 1 + sum(1 << j for j, bit in enumerate(response) if bit) for response in choices}
        lists: list = [[] for _ in range(1 + (len(choices) if rates is None else len(rates)))]
        for k, (row, p) in enumerate(zip(table.coefficients.tolist(), table.probabilities.tolist())):
            if p > 0.0:
                response = tuple(sum(c * v for c, v in zip(row, column)) % q for column in zip(*responses))
                lists[code.get(response, 0)].append((k, Fraction(p)))
        # Rates that are rounded can make an effect that no row has, with a probability of about 2**-128. Any row will do.
        spare = next((rows for rows in lists if rows), [])
        for rows in lists[:1] + [rows or spare for rows in lists[1:]]:
            bits = 0
            if len(rows) > 1:
                scale = max(p.denominator for _, p in rows)
                made = choice_table([p.numerator * (scale // p.denominator) for _, p in rows])
                bits = made.bits
                self.cells.append(np.stack((made.threshold, made.alias.astype(np.uint64)), axis=1))
            self.effects.append((bits, self.at, len(self.rows)))
            self.at += 1 << bits if bits else 0
            self.rows += [k for k, _ in rows]
        self.ptr.append(len(self.effects))
        zero, rest = sum((p for _, p in lists[0]), Fraction(0)), 1 - sum(choices.values(), Fraction(0))
        if zero >= rest > 0:
            self.zero.append(None)
        else:
            left = rest - zero
            self.zero.append(neg_log_ratio(left.numerator * rest.denominator, rest.numerator * left.denominator)
                             if zero else 0)
        self.zero_steps.append(int(len(lists[0]) > 1))
        self.steps.append(int(any(len(rows) > 1 for rows in lists[1:])))


def _coordinates(flat, q: int, prime: bool) -> tuple:
    """Entries and generators of each mechanism, its rank, and its generators in terms of `rank` rows."""
    _, n_gens, sizes, tgt, val = flat
    n = len(n_gens)
    gen_ptr, ent_ptr = np.concatenate(([0], np.cumsum(n_gens))), np.concatenate(([0], np.cumsum(sizes)))
    mech_ent = ent_ptr[gen_ptr[1:]] - ent_ptr[gen_ptr[:-1]]
    coord_ptr = np.concatenate(([0], np.cumsum(n_gens ** 2))).astype(np.int64)
    if not prime:
        # The rows are the generators that aren't empty.
        filled = np.zeros(len(sizes) + 1, dtype=np.int64)
        np.add.at(filled, np.repeat(np.arange(len(sizes)), sizes), val != 0)
        filled = filled[:-1] > 0
        before = np.concatenate(([0], np.cumsum(filled)))
        coord = np.zeros(int(coord_ptr[-1]), dtype=np.int64)
        owner = np.repeat(np.arange(n), n_gens)
        place = coord_ptr[owner] + (np.arange(len(sizes)) - gen_ptr[owner]) * n_gens[owner]
        place += before[:-1] - before[gen_ptr[owner]]
        coord[place[filled]] = 1
        return mech_ent, n_gens, before[gen_ptr[1:]] - before[gen_ptr[:-1]], coord_ptr, coord
    cells = n_gens * mech_ent
    most = int(cells.max(initial=0))
    rank = np.empty(n, dtype=np.int64)
    col_ptr, mat_ptr = np.zeros(n + 1, dtype=np.int64), np.zeros(n + 1, dtype=np.int64)
    coord = np.empty(int(coord_ptr[-1]), dtype=np.int64)
    _reduce_mechanisms(n_gens, sizes, tgt, val, np.ones(n, dtype=np.bool_), q, rank, col_ptr,
                       np.empty(int(mech_ent.sum()), dtype=np.int64), mat_ptr,
                       np.empty(int(cells.sum()), dtype=np.int64), coord_ptr, coord,
                       np.empty(int((mech_ent + n_gens).max(initial=0)) + 1, dtype=np.int64),
                       np.empty(most, dtype=np.int64), np.empty(most, dtype=np.int64))
    return mech_ent, n_gens, rank, coord_ptr, coord


def _ordered_origin(dem, flat, q: int, width: int, shots: int, prime: bool) -> tuple:
    """The mechanism and the element of each source, in the order of `build_plan`."""
    if prime:
        source = _prime_sources(dem, q, flat)
        origin, element = source.origin, source.element
    else:
        each = [event_sources(_One(q, (m,))) for m in dem.mechanisms]
        source = _listed_sources([s for sources in each for s in sources], q, width)
        origin = np.repeat(np.arange(len(each)), [len(sources) for sources in each])
        element = np.zeros(len(origin), dtype=np.int64)
    order = _source_order(source, q, shots)[-1]
    return origin[order].astype(np.int32), element[order].astype(np.int32)


class _One(NamedTuple):
    dimension: int
    mechanisms: tuple


def build_fired_plan(dem, plan) -> FiredPlan:
    """
    The plan of the lists for a model and its `EventPlan`.

    Raises:
        ValueError: For a dimension above 2**31 - 1.
    """
    q, width, shots = plan.dimension, plan.width, plan.shots
    if not 1 < q < 1 << 31:
        raise ValueError(f"lists of fired mechanisms need a dimension between 2 and 2**31 - 1, not {q}")
    prime = isprime(q)
    made = _native_fired_plan(dem, q, width, shots) if prime else None
    if made is not None:
        return made
    flat = dem._flatten()
    n = len(flat[0])
    # A model that holds a ModelStore has no tables, and it doesn't need its list of mechanisms for this.
    mechanisms = None if type(dem.__dict__.get("mechanisms")) is ModelStore else dem.mechanisms
    entries, n_gens, rank, coord_ptr, coord = _coordinates(flat, q, prime)
    tabled = np.zeros(n, dtype=np.bool_)
    if mechanisms is not None:
        tabled[:] = [m.table is not None for m in mechanisms]
    form = np.zeros(n, dtype=np.int32)
    sizes = n_gens[~tabled] ** 2
    forms = np.empty((int((~tabled).sum()), 4), dtype=np.int64)
    matrix = np.empty(int(sizes.sum()) + 1, dtype=np.uint32)
    nf, size = whole_tuple(_solutions(n_gens, rank, coord_ptr, coord, q == 2, q, form, forms, matrix, ~tabled))
    forms, matrix = forms[:nf].copy(), matrix[:size].copy()

    effects, seen = _Effects(q), {}
    for m in np.flatnonzero(tabled).tolist():
        table, r, k = mechanisms[m].table, int(rank[m]), int(n_gens[m])
        block = coord[coord_ptr[m]:coord_ptr[m + 1]].reshape(k, k)[:, :r]
        key = (table, r, block.tobytes())
        if key not in seen:
            seen[key] = len(seen)
            effects.add(table, [tuple(row) for row in block.tolist()])
        form[m] = -1 - seen[key]

    # The value steps of an event of each mechanism, and those of a zero event with its rate.
    per_word = rules.values_per_word(q)
    steps, zero_steps = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    steps[~tabled] = zero_steps[~tabled] = -(-(n_gens - rank)[~tabled] // per_word)
    steps[tabled] = np.array(effects.steps, dtype=np.int64)[-1 - form[tabled]]
    zero_steps[tabled] = np.array(effects.zero_steps, dtype=np.int64)[-1 - form[tabled]]
    probability = flat[0]
    zero_rate = np.zeros((n, 3), dtype=np.uint64)
    every = np.zeros(n, dtype=np.bool_)
    listed = entries > 0
    for low in (0, 1):
        mine = np.flatnonzero(listed & ~tabled & (rank == low) & (probability > 0))
        values, which = np.unique(probability[mine], return_inverse=True)
        rates = subgroup_rates(values)
        every[mine] = np.array([r is None and low == 0 for r in rates], dtype=np.bool_)[which]
        zero_rate[mine] = np.array([_limbs((r or 0) // q ** low) for r in rates], dtype=np.uint64).reshape(-1, 3)[which]
    mine = np.flatnonzero(listed & tabled)
    which = -1 - form[mine]
    every[mine] = np.array([r is None for r in effects.zero], dtype=np.bool_)[which]
    zero_rate[mine] = np.array([_limbs(r or 0) for r in effects.zero], dtype=np.uint64).reshape(-1, 3)[which]

    origin, element = _ordered_origin(dem, flat, q, width, shots, prime)
    ends = np.concatenate((plan.blocks[:, B_FIRST], [len(origin)]))
    # Both kernels index origin at B_FIRST + the source within a block.
    # An every-shot block has one source, other blocks put the source count
    # in the low 32 bits of B_MANY and table information above them.
    sizes = np.diff(ends)
    required = np.where(plan.blocks[:, B_EVERY], 1, plan.blocks[:, B_MANY] & 0xFFFFFFFF)
    if ends[0] != 0 or not np.array_equal(sizes, required):
        raise ValueError("fired mechanism sources do not match the event plan")
    marks = np.zeros(len(plan.blocks), dtype=np.int64)
    np.maximum.at(marks, np.repeat(np.arange(len(marks)), sizes), steps[origin])
    effect_cells = np.concatenate([np.zeros((0, 2), dtype=np.uint64), *effects.cells])
    zeros = _zero_blocks(zero_rate, every, tabled, zero_steps, shots)
    return FiredPlan(marks, origin, element if tabled.any() else element[:0], form, forms, matrix,
                     np.array(effects.ptr, dtype=np.int64), np.array(effects.effects, dtype=np.int64).reshape(-1, 3),
                     np.array(effects.rows, dtype=np.int64), effect_cells, *zeros,
                     np.where(tabled, 1, n_gens).astype(np.int64))


# The arrays of a FiredPlan for tables, for a model without any.
_NO_ELEMENT = np.zeros(0, dtype=np.int32)
_NO_TABLES = (np.zeros(1, dtype=np.int64), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64),
              np.zeros((0, 2), dtype=np.uint64))


def _native_fired_plan(dem, q: int, width: int, shots: int) -> FiredPlan | None:
    """`build_fired_plan` from sdim._native, or None without it and for a model that it leaves to Python."""
    native = _backend._native()
    if native is None:
        return None
    held = dem.__dict__.get("mechanisms")
    if type(held) is TableStore and held.q == q:
        model = held.columns(), held.table_arrays()
    else:
        model = held.columns() if type(held) is ModelStore else dem.mechanisms
    made = native.fired_plan(model, _error_mechanism(), q, width, shots, *_plan_rules(q, shots), _rate_words, _slow_counts)
    if made is None:
        return None
    marks, origin, form, forms, matrix, *zeros, numbers = made[:11]
    element, *tables = made[11:] or (_NO_ELEMENT, *_NO_TABLES)
    return FiredPlan(marks, origin, element, form, forms, matrix, *tables, *zeros, numbers)


def _zero_blocks(rate, every, tabled, steps, shots: int) -> tuple:
    """The blocks of zero events, the mechanisms of their sources, and their tables."""
    mine = np.flatnonzero(every | rate.any(axis=1))
    # Keys as those of the first draw, with whether every shot has one event in the same bit.
    keys = every[mine].astype(np.int64) << 50 | tabled[mine].astype(np.int64) << 40 | steps[mine]
    cut, first, order = _class_order(keys, every[mine], rate[mine], shots)
    order = mine[order]
    lead = order[first[:-1]]
    blocks = np.zeros((len(cut), BLOCK_FIELDS), dtype=np.int64)
    blocks[:, B_EVERY] = every[lead]
    blocks[:, B_VALUES] = steps[lead]
    blocks[:, B_FIRST] = first[:-1]
    cells = _fill_cells(blocks, cut, first, order, rate)
    mean = np.array([_limbs(block[1]) for block in cut], dtype=np.uint64).reshape(-1, 3)
    counts, guide = _set_counts(blocks, mean, shots)
    return blocks, order.astype(np.int32), cells, counts, guide


@njit(inline="always")
def _open_block(state, words, start, gamma, first, b, blocks, counts, guide, shots):
    """The number of events of block b, with the lanes of its generator after step 0."""
    _seed_lanes(state, start, gamma, first, 0, 1)
    if blocks[b, B_EVERY]:
        n = shots
    else:
        _fill_words(state, words, 1, 1)
        u = words[0]
        k = np.int64(guide[(b << GUIDE_BITS) + np.int64(u >> np.uint64(64 - GUIDE_BITS))])
        c0 = blocks[b, B_THRESHOLD]
        last = blocks[b, B_ROOM] - blocks[b, B_COUNT]
        while k < last and counts[c0 + k] <= u:
            k += 1
        n = blocks[b, B_COUNT] + k
    if n:
        _seed_lanes(state, start, gamma, first, 0, min(n, _LANES))
        _fill_words(state, words, 1, min(n, _LANES))
    return n


@njit(inline="always")
def _locate(cells, cell, many, x):
    """
    The source that the word x of a candidate chooses in its block, or -1 if the candidate doesn't stay. `cell` and `many`
    are the columns B_CELL and B_MANY of the block.
    """
    if cell < 0:
        return np.int64(_high(x, np.uint64(many)))
    size = np.uint64(many & 0xFFFFFFFF)
    in_table = np.uint64(many >> 32)
    before = np.uint64(0)
    if in_table:
        found = _word(cells, np.uint64(cell) + size + (size & np.uint64(1)) + _high(x, in_table))
        x *= in_table
        size = found >> np.uint64(32)
        before = found & np.uint64(0xFFFFFFFF)
    source = before + _high(x, size)
    return np.int64(source) if x * size <= _word(cells, np.uint64(cell) + source) else np.int64(-1)


@njit(inline="always")
def _word(cells, at):
    return cells[at >> np.uint64(1), at & np.uint64(1)]


@njit(inline="always")
def _pick(cells, cell0, bits, x):
    """The choice of the word x from a table with 2**bits cells."""
    rest = np.uint64(64 - bits)
    cell = x >> rest
    at = cell0 + np.int64(cell)
    return np.int64(cell) if x & ((np.uint64(1) << rest) - np.uint64(1)) < cells[at, 0] else np.int64(cells[at, 1])


@njit(inline="always")
def _add_free(numbers, at, matrix, first, n, free, words, w0, per_word, q):
    """Adds a uniform combination of the free rows of a form, from the words of an event, 8 apart from w0 on."""
    qu = np.uint64(q)
    x = np.uint64(0)
    for f in range(free):
        if f % per_word == 0:
            x = words[w0 + 8 * (f // per_word)]
        c = np.int64(_high(x, qu))
        x = x * qu
        if c:
            for i in range(n):
                numbers[at + i] = (numbers[at + i] + c * np.int64(matrix[first + f * n + i])) % q


@_kernel(nogil=True)
def _grown(old, size):
    new = np.empty(max(size, 2 * old.shape[0]), dtype=old.dtype)
    new[:old.shape[0]] = old
    return new


@_kernel(nogil=True)
def _draw_lists(first_tile, n_tiles, shot_lo, shot_hi, start, gamma, stream, q, shots, per_word, blocks, cells, counts,
                guide, choice, choices, steps, origin, element, form, forms, matrix, effect_ptr, effects, effect_rows,
                effect_cells, zeros, zero_origin, zero_cells, zero_counts, zero_guide, fired):
    """
    The lists of shots shot_lo .. shot_hi - 1 of the stream, which are in these tiles.

    fired[s] gets the number of mechanisms that fired in shot shot_lo + s. Returns the mechanisms and their numbers.
    """
    nb = blocks.shape[0]
    nz = zeros.shape[0]
    longest = 1
    for b in range(nb):
        longest = max(longest, blocks[b, B_VALUES], steps[b])
    for b in range(nz):
        longest = max(longest, zeros[b, B_VALUES])
    words = np.empty(_LANES * _GROUPS * (1 + _BATCHES * (1 + longest)), dtype=np.uint64)
    marks = np.empty(_LANES * _GROUPS * _BATCHES * longest, dtype=np.uint64)
    state = np.empty((4, _LANES), dtype=np.uint64)
    mark_state = np.empty((4, _LANES), dtype=np.uint64)
    one = np.uint64(1)
    shot_mask = np.uint64(shots - 1)
    # A record has its shot and mechanism in `keys` and the place of its numbers in `places`.
    keys = np.empty(1024, dtype=np.uint64)
    places = np.empty(1024, dtype=np.int64)
    numbers = np.empty(4096, dtype=np.uint32)
    other_keys = np.empty(1024, dtype=np.uint64)
    other_places = np.empty(1024, dtype=np.int64)
    out_index = np.empty(1024, dtype=np.int64)
    out_numbers = np.empty(4096, dtype=np.int64)
    digits = np.empty((1 << _DIGIT) + 1, dtype=np.int64)
    nm = form.shape[0]
    n_out = 0
    e_out = 0
    for j in range(first_tile, first_tile + n_tiles):
        lo = max(shot_lo - j * shots, 0)
        hi = min(shot_hi - j * shots, shots)
        nr = 0
        used = 0
        for b in range(nb + nz):
            # A block of the first draw with its marks, or one of zero events.
            zero = b >= nb
            mark_first = (np.uint64(4) + np.uint64(rules.FIRED_STREAM)) * (one << np.uint64(61))
            mark_first += np.uint64(32) * (np.uint64(j) * np.uint64(nb + nz) + np.uint64(b))
            if zero:
                k = b - nb
                n = _open_block(state, words, start, gamma, mark_first, k, zeros, zero_counts, zero_guide, shots)
                every = zeros[k, B_EVERY] != 0
                source0 = zeros[k, B_FIRST]
                many = zeros[k, B_MANY]
                cell0 = zeros[k, B_CELL]
                values = zeros[k, B_VALUES]
                more = 0
                kind = -1
            else:
                first = (np.uint64(4) + np.uint64(stream)) * (one << np.uint64(61))
                first += np.uint64(32) * (np.uint64(j) * np.uint64(nb) + np.uint64(b))
                n = _open_block(state, words, start, gamma, first, b, blocks, counts, guide, shots)
                every = blocks[b, B_EVERY] != 0
                source0 = blocks[b, B_FIRST]
                many = blocks[b, B_MANY]
                cell0 = blocks[b, B_CELL]
                values = blocks[b, B_VALUES]
                more = steps[b]
                kind = blocks[b, B_KIND]
                if n and more:
                    _seed_lanes(mark_state, start, gamma, mark_first, 0, min(n, _LANES))
            if n == 0:
                continue
            if nr + n > keys.shape[0]:
                keys = _grown(keys, nr + n)
                places = _grown(places, nr + n)
            lanes = min(n, _LANES)
            group = 1 + _BATCHES * (1 + values)
            done = 0
            while done < n:
                now = min(n - done, _GROUPS * _BATCHES * _LANES)
                _fill_words(state, words, (now + _BATCHES * _LANES - 1) // (_BATCHES * _LANES) * group, lanes)
                if more:
                    _fill_words(mark_state, marks, (now + _LANES - 1) // _LANES * more, lanes)
                for i in range(now):
                    lane = i & 7
                    batch = i >> 3
                    at = 8 * (batch >> 2) * group + lane
                    field = words[at] >> np.uint64(16 * (batch & 3))
                    shot = done + i if every else np.int64(field & shot_mask)
                    if shot < lo or shot >= hi:
                        continue
                    at += 8 * (1 + (batch & 3) * (1 + values))
                    s = source0
                    if not every:
                        k = _locate(zero_cells if zero else cells, cell0, many, words[at])
                        if k < 0:
                            continue
                        s += k
                    at += 8
                    m = np.int64(zero_origin[s] if zero else origin[s])
                    keys[nr] = np.uint64(shot) << np.uint64(32) | np.uint64(m)
                    places[nr] = used
                    nr += 1
                    f = np.int64(form[m])
                    if f < 0:
                        # What it is, the row of the effect in its table, and the word that picks a row.
                        if used + 4 > numbers.shape[0]:
                            numbers = _grown(numbers, used + 4)
                        x = np.uint64(0)
                        if zero:
                            if values:
                                x = words[at]
                            numbers[used] = _ZERO
                            numbers[used + 1] = 0
                        else:
                            if more:
                                x = marks[8 * batch * more + lane]
                            if kind == ONCE:
                                t = choice[s]
                                numbers[used] = _CHOICE
                                numbers[used + 1] = 1 + _pick(cells, choices[t, C_CELL], choices[t, C_BITS], words[at])
                            else:
                                numbers[used] = _ELEMENT
                                numbers[used + 1] = element[s]
                        numbers[used + 2] = np.uint32(x & np.uint64(0xFFFFFFFF))
                        numbers[used + 3] = np.uint32(x >> np.uint64(32))
                        used += 4
                        continue
                    g = forms[f, F_GENS]
                    if used + g > numbers.shape[0]:
                        numbers = _grown(numbers, used + g)
                    for c in range(g):
                        numbers[used + c] = 0
                    first_row = forms[f, F_FIRST]
                    x = np.uint64(0)
                    # A block of spans at q = 2 has sources of different rank.
                    for p in range(0 if zero else forms[f, F_RANK]):
                        if kind == FIXED:
                            a = np.int64(1)
                        elif kind == LINE:
                            a = np.int64(one + _high(words[at], np.uint64(q - 1)))
                        elif values == 0:
                            a = np.int64(field >> np.uint64(_COEFFICIENT_BIT + p) & one)
                        else:
                            if p % per_word == 0:
                                x = words[at + 8 * (p // per_word)]
                            a = np.int64(_high(x, np.uint64(q)))
                            x = x * np.uint64(q)
                        if a:
                            for c in range(g):
                                numbers[used + c] = (numbers[used + c]
                                                     + a * np.int64(matrix[first_row + p * g + c])) % q
                    free = forms[f, F_FREE]
                    if free:
                        first_row += forms[f, F_RANK] * g
                        if zero:
                            _add_free(numbers, used, matrix, first_row, g, free, words, at, per_word, q)
                        else:
                            _add_free(numbers, used, matrix, first_row, g, free, marks, 8 * batch * more + lane,
                                      per_word, q)
                    used += g
                done += now

        # The records by shot, then mechanism, then the order of the draws.
        if other_keys.shape[0] < keys.shape[0]:
            other_keys = np.empty(keys.shape[0], dtype=np.uint64)
            other_places = np.empty(keys.shape[0], dtype=np.int64)
        shift = 0
        while True:
            by_shot = shift > 0 and nm - 1 >> shift == 0
            move = np.uint64(32 if by_shot else shift)
            digits[:] = 0
            for i in range(nr):
                digits[(np.int64(keys[i] >> move) & (1 << _DIGIT) - 1) + 1] += 1
            for k in range(1 << _DIGIT):
                digits[k + 1] += digits[k]
            for i in range(nr):
                k = np.int64(keys[i] >> move) & (1 << _DIGIT) - 1
                other_keys[digits[k]] = keys[i]
                other_places[digits[k]] = places[i]
                digits[k] += 1
            keys, other_keys = other_keys, keys
            places, other_places = other_places, places
            if by_shot:
                break
            shift += _DIGIT

        if n_out + nr > out_index.shape[0]:
            out_index = _grown(out_index, n_out + nr)
        if e_out + used > out_numbers.shape[0]:
            out_numbers = _grown(out_numbers, e_out + used)
        i = 0
        while i < nr:
            key = keys[i]
            end = i + 1
            while end < nr and keys[end] == key:
                end += 1
            m = np.int64(key & np.uint64(0xFFFFFFFF))
            f = np.int64(form[m])
            if f >= 0:
                g = forms[f, F_GENS]
                for c in range(g):
                    out_numbers[e_out + c] = numbers[places[i] + c]
                for k in range(i + 1, end):
                    for c in range(g):
                        a = out_numbers[e_out + c] + np.int64(numbers[places[k] + c])
                        out_numbers[e_out + c] = a - q if a >= q else a
                e_out += g
            else:
                what = numbers[places[i]]
                effect = np.int64(0)
                k = i
                if what == _CHOICE:
                    effect = np.int64(numbers[places[i] + 1])
                elif what == _ELEMENT:
                    while k < end and numbers[places[k]] == _ELEMENT:
                        effect ^= np.int64(numbers[places[k] + 1])
                        k += 1
                    if effect:
                        effect += 1
                        k = i
                    elif k == end:
                        i = end
                        continue
                e = effect_ptr[-1 - f] + effect
                x = np.uint64(numbers[places[k] + 2]) | np.uint64(numbers[places[k] + 3]) << np.uint64(32)
                pick = _pick(effect_cells, effects[e, E_CELL], effects[e, E_BITS], x) if effects[e, E_BITS] else 0
                out_numbers[e_out] = effect_rows[effects[e, E_ROW] + pick]
                e_out += 1
            out_index[n_out] = m
            n_out += 1
            fired[j * shots + np.int64(key >> np.uint64(32)) - shot_lo] += 1
            i = end
    return out_index[:n_out].copy(), out_numbers[:e_out].copy()


class FiredLists:
    """
    The lists of a model for an `EventStream` of the same model. Internal, as `EventStream`.

    Args:
        dem (sdim.dem.DetectorErrorModel): The model.
        plan (sdim._poisson_build.EventPlan): Its plan.
    """

    def __init__(self, dem, plan):
        native = _backend._native()
        self.plan = p = build_fired_plan(dem, plan)
        # A tile has a pair of numbers for each block of marks and of zero events.
        self._pairs = len(plan.blocks) + len(p.zeros)
        self._counts = None
        self._kept = KeptLists(plan.shots)
        self._rows = None
        if native is not None:
            self._rows = native.FiredRows(plan.dimension, plan.shots, rules.values_per_word(plan.dimension), *p[:-1])

    def _counted(self, plan) -> tuple:
        """The blocks of the first draw with their count tables, which the plan of a native kernel leaves out."""
        if len(plan.guide) or not len(plan.blocks):
            return plan.blocks, plan.counts, plan.guide
        if self._counts is None:
            blocks = plan.blocks.copy()
            self._counts = (blocks, *_set_counts(blocks, plan.mean, plan.shots))
        return self._counts

    def draw(self, stream, first: int, shots: int, threads: int | None = None):
        """The lists of shots first .. first + shots - 1 of the stream, as a `FiredMechanisms`."""
        return self._kept.lists(lambda *part: self._draw(stream, *part), (stream._start, stream._gamma, stream._stream),
                                first, shots, threads)

    def _draw(self, stream, first: int, shots: int, threads: int | None = None):
        """`draw`, without the lists that are kept."""
        from .dem import FiredMechanisms, _fired_from_counts, _no_fired

        plan = stream.plan
        size = plan.shots
        begin, end = first // size, -(-(first + shots) // size)
        if end * max(1, self._pairs) > rules.MAX_PAIRS:
            raise ValueError("the stream of this seed has no more shots")
        if not shots or not self._pairs:
            return _no_fired(shots)
        fired, parts = np.zeros(shots, dtype=np.int64), {}
        rows = self._rows if stream._rows is not None else None
        few = rows is not None and end - begin <= _FEW_TILES and self._counts is None
        blocks, counts, guide = (plan.blocks, plan.counts, plan.guide) if few else self._counted(plan)

        def task(lo, hi):
            a, b = max(first, (begin + lo) * size), min(first + shots, (begin + hi) * size)
            to = fired[a - first:b - first]
            if rows is None:
                parts[lo] = self._tiles(stream, (blocks, counts, guide), begin + lo, hi - lo, a, b, to)
                return
            tables = blocks, plan.cells, counts, guide
            while True:
                parts[lo] = rows.draw(*tables, plan.mean, plan.choice, plan.choices, int(stream._start),
                                      int(stream._gamma), stream._stream, a, to, stream._isa)
                if parts[lo] is not None:
                    return
                made = self._counted(plan)
                tables = made[0], plan.cells, made[1], made[2]

        events = size * float(plan.mean[:, 2].sum() + plan.mean[:, 1].sum(dtype=float) / 2 ** 64)
        stream._share(task, end - begin, _EVENT_NS * events, threads)
        parts = [parts[lo] for lo in sorted(parts)]
        if rows is None:
            index, numbers = (x[0] if len(x) == 1 else np.concatenate(x) for x in zip(*parts))
            return _fired_from_counts(fired, index, numbers, self.plan.numbers)
        offsets = np.zeros(shots + 1, dtype=np.int64)
        np.cumsum(fired, out=offsets[1:])
        sizes = np.array([part.sizes for part in parts], dtype=np.int64)
        at = np.concatenate((np.zeros((1, 2), dtype=np.int64), np.cumsum(sizes, axis=0)))
        index, numbers = (_backend.output_empty(n, np.int64) for n in at[-1].tolist())
        ends = _backend.output_empty(len(index) + 1, np.int64)
        ends[0] = 0

        def write(k):
            (i, c), (j, d) = at[k:k + 2].tolist()
            rows.write(parts[k], index[i:j], ends[i + 1:j + 1], numbers[c:d], c)

        _run_all(write, len(parts), threads)
        return FiredMechanisms(offsets, index, ends, numbers)

    def _tiles(self, stream, counted: tuple, tile: int, n_tiles: int, lo: int, hi: int, fired) -> tuple:
        p, f = stream.plan, self.plan
        blocks, counts, guide = counted
        return whole_tuple(_draw_lists(tile, n_tiles, lo, hi, np.uint64(stream._start), np.uint64(stream._gamma),
                                       stream._stream,
                                       p.dimension, p.shots, rules.values_per_word(p.dimension), blocks, p.cells,
                                       counts, guide,
                                       p.choice, p.choices, f.steps, f.origin, f.element, f.form, f.forms, f.matrix,
                                       f.effect_ptr,
                                       f.effects, f.effect_rows, f.effect_cells, f.zeros, f.zero_origin, f.zero_cells,
                                       f.zero_counts, f.zero_guide, fired))


def _run_all(task, n: int, threads: int | None) -> None:
    """task(k) for k below n, on as many threads as the parts were drawn with."""
    from .dem import _run_tasks

    _run_tasks(task, n, min(n, thread_count() if threads is None else threads))
