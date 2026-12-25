"""
The numba twin of native/src/frame_forward.cpp: the same rows, for installs without the extension.

`write_rows` runs a few tiles at a time. They go through the gates (`_run_bits` with 64 shots to a word at q = 2, `_run_values`
with one int64 for each value at other q), or through the table of what each noise gate reaches (`_sweep`, then `_scatter_bits`
or `_scatter_values`). There are no rows of bits for the sets of dense circuits here.
"""

from __future__ import annotations

import sys

import numpy as np

from . import _frame_draws as rules
from . import _poisson_plan as events
from ._frame_forward import _counts
from ._lazy_jit import _kernel
from ._poisson_kernel import _fill_words, _first_event, _high, _seed_lanes
from ._signals import whole_tuple

_LANES = events.LANES
_BATCHES = events.BATCHES
_COEFFICIENT_BIT = events.COEFFICIENT_BIT
_FILL_BLOCK = rules.FILL_BLOCK
_FIRST, _PHASE, _ONE = rules.FIRST, rules.PHASE, rules.ONE
# word 0 of the pairs of the frame stream
_STREAM = 4 + events.FRAME_STREAM << 61


# A run through the gates has at most this many shots, or one tile. The rows that the table fills at a time have at most
# _TABLE_BYTES, or one tile.
_RUN_SHOTS = 1024
_TABLE_BYTES = 1 << 19


@_kernel(nogil=True)
def _first_words(start, gamma, first_tile, pairs, out):
    """The first word of each block (columns) of the tiles from first_tile on (rows)."""
    state = np.empty((4, _LANES), dtype=np.uint64)
    words = np.empty(_LANES, dtype=np.uint64)
    for t in range(out.shape[0]):
        for b in range(out.shape[1]):
            _seed_lanes(state, start, gamma, np.uint64(_STREAM) + np.uint64(32) * np.uint64((first_tile + t) * pairs + b), 0, 1)
            _fill_words(state, words, 1, 1)
            out[t, b] = words[0]


@_kernel(nogil=True)
def _draw_events(start, gamma, first_tile, pairs, begin, end, q, shots, per_word, counts, blocks, kinds, keep, cells, choices, sites,
                 out):
    """
    The events of tiles as rows of `out`: place, a, b, shot and four exponents. Returns the number of them.

    counts has a row for each tile. The shots count from the first one of the first tile, and events outside begin .. end - 1
    are left out.
    """
    one = np.uint64(1)
    qu = np.uint64(q)
    state = np.empty((4, _LANES), dtype=np.uint64)
    most = 1
    longest = 0
    for b in range(blocks.shape[0]):
        for tile in range(counts.shape[0]):
            most = max(most, counts[tile, b])
        longest = max(longest, blocks[b, 1])
    slots = 16
    while slots < 2 * most:
        slots *= 2
    table = np.empty(slots, dtype=np.int64)
    marks = np.zeros(slots, dtype=np.int64)
    words = np.empty(_LANES * (1 + _BATCHES * (1 + longest)), dtype=np.uint64)
    v = np.zeros(4, dtype=np.int64)
    n_out = 0
    for tile in range(counts.shape[0]):
        for b in range(blocks.shape[0]):
            n = counts[tile, b]
            if n == 0:
                continue
            form, steps, source0, size, every = blocks[b]
            _seed_lanes(state, start, gamma, np.uint64(_STREAM) + np.uint64(32) * np.uint64((first_tile + tile) * pairs + b), 0, _LANES)
            _fill_words(state, words, 1, _LANES)
            for i in range(n):
                if i % (_BATCHES * _LANES) == 0:
                    _fill_words(state, words, 1 + _BATCHES * (1 + steps), _LANES)
                lane = i % _LANES
                batch = i // _LANES % _BATCHES
                field = np.int64(words[lane] >> np.uint64(16 * batch) & np.uint64(0xFFFF))
                shot = i if every else field & (shots - 1)
                whole = tile * shots + shot
                if whole < begin or whole >= end:
                    continue
                at = _LANES * (1 + batch * (1 + steps)) + lane
                pick = np.int64(_high(words[at], np.uint64(size)))
                s = source0 + pick
                k = sites[s, 3]
                if not kinds[k, 0] and words[at] * np.uint64(size) >= keep[k]:
                    continue
                if form >= _FIRST and not every and not _first_event(table, marks, tile * blocks.shape[0] + b + 1, pick, shot, shots):
                    continue
                w = at + _LANES
                v[:] = 0
                if form < _FIRST:
                    rank = 1 if form < _ONE else 2 if form == _ONE else 4
                    to = 1 if form == _PHASE else 0
                    if q == 2:
                        for t in range(rank):
                            v[to + t] = field >> (_COEFFICIENT_BIT + t) & 1
                        if rank == 1 and not every:
                            v[to] = 1
                    elif rank == 1:
                        v[to] = np.int64(_high(words[w], qu)) if every else 1 + np.int64(_high(words[w], qu - one))
                    else:
                        x = np.uint64(0)
                        for t in range(rank):
                            if t % per_word == 0:
                                x = words[w + _LANES * (t // per_word)]
                            v[t] = np.int64(_high(x, qu))
                            x = x * qu
                elif kinds[k, 1]:
                    rank = kinds[k, 1]
                    to = kinds[k, 2]
                    t = 0
                    while t < rank - 1 and words[w] >= cells[kinds[k, 5] + t]:
                        t += 1
                    v[to + t] = 1 + np.int64(_high(words[w + _LANES * (1 + t)], qu - one))
                    for c in range(t + 1, rank):
                        v[to + c] = np.int64(_high(words[w + _LANES * (1 + c)], qu))
                else:
                    rest = np.uint64(64 - kinds[k, 4])
                    cell = np.int64(words[w] >> rest)
                    if (words[w] & ((one << rest) - one)) >= cells[kinds[k, 5] + 2 * cell]:
                        cell = np.int64(cells[kinds[k, 5] + 2 * cell + 1])
                    star = 0
                    for c in range(4):
                        v[c] = choices[4 * (kinds[k, 6] + cell) + c]
                        if kinds[k, 3] and v[c]:
                            star += 1
                            v[c] = 1 + np.int64(_high(words[w + _LANES * star], qu - one))
                out[n_out, 0] = sites[s, 0]
                out[n_out, 1] = sites[s, 1]
                out[n_out, 2] = sites[s, 2]
                out[n_out, 3] = whole
                for c in range(4):
                    out[n_out, 4 + c] = v[c]
                n_out += 1
    return n_out


@_kernel(nogil=True)
def _fill_bits(start, gamma, pair, last, span, out):
    """Fills 0 .. last - 1 of a fill block at q = 2: the words span[0] .. span[1] - 1 of a tile, to column span[2] on."""
    state = np.empty((4, _LANES), dtype=np.uint64)
    _seed_lanes(state, start, gamma, np.uint64(_STREAM) + np.uint64(32) * np.uint64(pair), 0, _LANES)
    words = np.empty(_FILL_BLOCK, dtype=np.uint64)
    for u in range(span[1]):
        _fill_words(state, words, _FILL_BLOCK // _LANES, _LANES)
        if u >= span[0]:
            for f in range(last):
                out[f, span[2] + u - span[0]] = words[f]


@_kernel(nogil=True)
def _fill_values(start, gamma, pair, last, span, q, width, out):
    """The same at q > 2, with one value for each shot. If span[3] < span[4], only those shots of each word get one."""
    state = np.empty((4, _LANES), dtype=np.uint64)
    _seed_lanes(state, start, gamma, np.uint64(_STREAM) + np.uint64(32) * np.uint64(pair), 0, _LANES)
    words = np.empty(_FILL_BLOCK * width, dtype=np.uint64)
    qu = np.uint64(q)
    for u in range(span[1]):
        _fill_words(state, words, _FILL_BLOCK * width // _LANES, _LANES)
        if u < span[0]:
            continue
        to = 64 * (span[2] + u - span[0])
        for f in range(last):
            if span[3] < span[4]:
                for s in range(span[3], span[4]):
                    x = words[f * width + s % width]
                    for _ in range(s // width):
                        x = x * qu
                    out[f, to + s] = np.int64(_high(x, qu))
                continue
            for i in range(width):
                x = words[f * width + i]
                for s in range(i, 64, width):
                    out[f, to + s] = np.int64(_high(x, qu))
                    x = x * qu


@_kernel(nogil=True)
def _run_bits(start, gamma, first_tile, tiles, pairs, first_fill, n, low, tile_words, n_records, gates, found, order, ends, rows,
              places, out):
    """
    Takes the words low .. low + tile_words - 1 of tiles at q = 2 through the gates and writes the bits of their detectors and
    observables. Row s of `out` has those of shot s, and column c is its bit places[c].
    """
    wide = tiles * tile_words
    x = np.zeros((n, wide), dtype=np.uint64)
    z = np.empty((n, wide), dtype=np.uint64)
    records = np.empty((n_records, wide), dtype=np.uint64)
    fills = np.empty((_FILL_BLOCK, wide), dtype=np.uint64)
    span = np.zeros(5, dtype=np.int64)
    total = n + n_records
    e = 0
    record = 0
    for f in range(n):
        if f % _FILL_BLOCK == 0:
            for t in range(tiles):
                span[0] = low
                span[1] = low + tile_words
                span[2] = t * tile_words
                _fill_bits(start, gamma, (first_tile + t) * pairs + first_fill + f // _FILL_BLOCK, min(_FILL_BLOCK, total - f), span,
                           fills)
        z[f] = fills[f % _FILL_BLOCK]
    for at in range(gates.shape[0] + 1):
        while e < order.shape[0] and found[order[e], 0] == at:
            row = found[order[e]]
            a, b, s = row[1], row[2], row[3]
            shift = np.uint64(s & 63)
            x[a, s >> 6] ^= np.uint64(row[4]) << shift
            z[a, s >> 6] ^= np.uint64(row[5]) << shift
            x[b, s >> 6] ^= np.uint64(row[6]) << shift
            z[b, s >> 6] ^= np.uint64(row[7]) << shift
            e += 1
        if at == gates.shape[0]:
            break
        g, a, b = gates[at]
        if g == 5 or g == 6:
            for w in range(wide):
                x[a, w], z[a, w] = z[a, w], x[a, w]
        elif g == 7 or g == 8:
            for w in range(wide):
                z[a, w] ^= x[a, w]
        elif g == 9 or g == 10:
            for w in range(wide):
                x[b, w] ^= x[a, w]
                z[a, w] ^= z[b, w]
        elif g == 11 or g == 12:
            for w in range(wide):
                z[b, w] ^= x[a, w]
                z[a, w] ^= x[b, w]
        elif g == 13:
            for w in range(wide):
                x[a, w], x[b, w] = x[b, w], x[a, w]
                z[a, w], z[b, w] = z[b, w], z[a, w]
        elif 14 <= g <= 16:
            f = n + record
            if f % _FILL_BLOCK == 0:
                for t in range(tiles):
                    span[0] = low
                    span[1] = low + tile_words
                    span[2] = t * tile_words
                    _fill_bits(start, gamma, (first_tile + t) * pairs + first_fill + f // _FILL_BLOCK, min(_FILL_BLOCK, total - f),
                               span, fills)
            fill = f % _FILL_BLOCK
            for w in range(wide):
                records[record, w] = z[a, w] if g == 15 else x[a, w]
                if g == 15:
                    x[a, w] = fills[fill, w]
                else:
                    z[a, w] = fills[fill, w]
                    if g == 16:
                        x[a, w] = np.uint64(0)
            record += 1
    # Squares of 64 columns by 64 shots.
    square = np.empty(64, dtype=np.uint64)
    out[:] = np.uint64(0)
    columns = ends.shape[0] - 1
    c0 = 0
    while c0 < columns:
        c1 = c0 + 1
        while c1 < columns and places[c1] >> 6 == places[c0] >> 6:
            c1 += 1
        for w in range(wide):
            square[:] = np.uint64(0)
            for c in range(c0, c1):
                v = np.uint64(0)
                for t in range(ends[c], ends[c + 1]):
                    v ^= records[rows[t], w]
                square[places[c] & 63] = v
            j = 32
            mask = np.uint64(0xFFFFFFFF)
            while j:
                k = 0
                shift = np.uint64(j)
                while k < 64:
                    t1 = (square[k] >> shift ^ square[k + j]) & mask
                    square[k] ^= t1 << shift
                    square[k + j] ^= t1
                    k = (k + j + 1) & ~j
                j >>= 1
                mask ^= mask << np.uint64(j)
            for s in range(64):
                out[64 * w + s, places[c0] >> 6] = square[s]
        c0 = c1


@_kernel(nogil=True)
def _run_values(start, gamma, first_tile, tiles, pairs, first_fill, q, n, low, tile_words, few, width, n_records, gates, factors, found, order,
                ends, rows, coefs, out):
    """
    The same at q > 2, where `out` has a value for each column. If few[0] < few[1], only those shots of each word matter.
    """
    shots = 64 * tiles * tile_words
    x = np.zeros((n, shots), dtype=np.int64)
    z = np.empty((n, shots), dtype=np.int64)
    records = np.empty((n_records, shots), dtype=np.int64)
    fills = np.zeros((_FILL_BLOCK, shots), dtype=np.int64)
    span = np.zeros(5, dtype=np.int64)
    span[3:] = few
    total = n + n_records
    e = 0
    record = 0
    for f in range(n):
        if f % _FILL_BLOCK == 0:
            for t in range(tiles):
                span[0] = low
                span[1] = low + tile_words
                span[2] = t * tile_words
                _fill_values(start, gamma, (first_tile + t) * pairs + first_fill + f // _FILL_BLOCK, min(_FILL_BLOCK, total - f), span,
                             q, width, fills)
        z[f] = fills[f % _FILL_BLOCK]
    # A sum of two values is brought back below q without a division.
    for at in range(gates.shape[0] + 1):
        while e < order.shape[0] and found[order[e], 0] == at:
            row = found[order[e]]
            a, b, s = row[1], row[2], row[3]
            x[a, s] = (x[a, s] + row[4]) % q
            z[a, s] = (z[a, s] + row[5]) % q
            x[b, s] = (x[b, s] + row[6]) % q
            z[b, s] = (z[b, s] + row[7]) % q
            e += 1
        if at == gates.shape[0]:
            break
        g, a, b = gates[at]
        if g == 5 or g == 6:
            for s in range(shots):
                v = x[a, s]
                w = z[a, s]
                x[a, s] = (q - w) * (w > 0) if g == 5 else w
                z[a, s] = v if g == 5 else (q - v) * (v > 0)
        elif g == 7:
            for s in range(shots):
                v = z[a, s] + x[a, s]
                z[a, s] = v - q * (v >= q)
        elif g == 8:
            for s in range(shots):
                v = z[a, s] - x[a, s]
                z[a, s] = v + q * (v < 0)
        elif g == 9:
            for s in range(shots):
                v = x[b, s] + x[a, s]
                x[b, s] = v - q * (v >= q)
                v = z[a, s] - z[b, s]
                z[a, s] = v + q * (v < 0)
        elif g == 10:
            for s in range(shots):
                v = x[b, s] - x[a, s]
                x[b, s] = v + q * (v < 0)
                v = z[a, s] + z[b, s]
                z[a, s] = v - q * (v >= q)
        elif g == 11:
            for s in range(shots):
                v = z[b, s] + x[a, s]
                z[b, s] = v - q * (v >= q)
                v = z[a, s] + x[b, s]
                z[a, s] = v - q * (v >= q)
        elif g == 12:
            for s in range(shots):
                v = z[b, s] - x[a, s]
                z[b, s] = v + q * (v < 0)
                v = z[a, s] - x[b, s]
                z[a, s] = v + q * (v < 0)
        elif g == 13:
            for s in range(shots):
                x[a, s], x[b, s] = x[b, s], x[a, s]
                z[a, s], z[b, s] = z[b, s], z[a, s]
        elif g == 22:
            for s in range(shots):
                x[a, s] = x[a, s] * factors[2 * b] % q
                z[a, s] = z[a, s] * factors[2 * b + 1] % q
        elif 14 <= g <= 16:
            f = n + record
            if f % _FILL_BLOCK == 0:
                for t in range(tiles):
                    span[0] = low
                    span[1] = low + tile_words
                    span[2] = t * tile_words
                    _fill_values(start, gamma, (first_tile + t) * pairs + first_fill + f // _FILL_BLOCK, min(_FILL_BLOCK, total - f),
                                 span, q, width, fills)
            records[record] = z[a] if g == 15 else x[a]
            if g == 16:
                x[a] = 0
            if g == 15:
                x[a] = fills[f % _FILL_BLOCK]
            else:
                z[a] = fills[f % _FILL_BLOCK]
            record += 1
    total_of = np.empty(shots, dtype=np.int64)
    for c in range(ends.shape[0] - 1):
        total_of[:] = 0
        for t in range(ends[c], ends[c + 1]):
            factor = coefs[t]
            for s in range(shots):
                if factor == 1:
                    v = total_of[s] + records[rows[t], s]
                    total_of[s] = v - q * (v >= q)
                elif factor == q - 1:
                    v = total_of[s] - records[rows[t], s]
                    total_of[s] = v + q * (v < 0)
                else:
                    total_of[s] = (total_of[s] + factor * records[rows[t], s]) % q
        for s in range(shots):
            out[s, c] = total_of[s]


@_kernel(nogil=True)
def _sum(q, set_a, scale_a, set_b, scale_b, count, set_ends, places, coefs):
    """
    A set that is scale_a times one set plus scale_b times another, where set 0 is empty. A new one is written after the last.

    Returns (set, scale, number of sets, set_ends, places, coefs), with longer arrays if there was no room.
    """
    if set_b == 0:
        return set_a, scale_a, count, set_ends, places, coefs
    if set_a == 0:
        return set_b, scale_b, count, set_ends, places, coefs
    if set_a == set_b:
        s = (scale_a + scale_b) % q
        if s == 0:
            return 0, 1, count, set_ends, places, coefs
        # The multiple of a set can be 0 in part when q is not a prime, and is made below.
        u, v = q, s
        while v:
            u, v = v, u % v
        if u == 1:
            return set_a, s, count, set_ends, places, coefs
    old = set_ends[count]
    i, j = set_ends[set_a], set_ends[set_b]
    i1, j1 = set_ends[set_a + 1], set_ends[set_b + 1]
    most = old + (i1 - i) + (j1 - j)
    if most > places.shape[0]:
        longer = np.empty(2 * most, dtype=places.dtype)
        longer[:old] = places[:old]
        places = longer
        longer = np.empty(2 * most, dtype=coefs.dtype)
        longer[:old] = coefs[:old]
        coefs = longer
    if count + 2 > set_ends.shape[0]:
        more = np.empty(2 * count + 4, dtype=np.int64)
        more[:count + 1] = set_ends[:count + 1]
        set_ends = more
    k = old
    while i < i1 or j < j1:
        u = np.int64(places[i]) if i < i1 else 1 << 62
        v = np.int64(places[j]) if j < j1 else 1 << 62
        value = 0
        if u <= v:
            value += scale_a * coefs[i] % q
            i += 1
        if v <= u:
            value += scale_b * coefs[j] % q
            j += 1
        value %= q
        places[k] = min(u, v)
        coefs[k] = value
        k += value != 0
    if k == old:
        return 0, 1, count, set_ends, places, coefs
    set_ends[count + 1] = k
    return count, 1, count + 1, set_ends, places, coefs


@_kernel(nogil=True)
def _sweep(q, n, n_records, gates, factors, sites, ends, rows, coefs, column_places, most, most_fills, mean):
    """
    Goes backwards through the gates once and finds what the X and Z of the qudits of each site reach.

    Set 0 is empty, set 1 + r is what record r is in, and set i has the places set_ends[i] .. set_ends[i + 1] - 1.

    Returns:
        (whether it stayed within the limits of ForwardPlan.make_table, set_ends, places, coefs, the set and the scale of X
        and Z of the first and the second qudit of each site, (index, set, scale) of each fill that reaches a column)
    """
    count = n_records + 1
    set_ends = np.zeros(2 * count + 16, dtype=np.int64)
    for t in range(rows.shape[0]):
        set_ends[rows[t] + 2] += 1
    for i in range(count):
        set_ends[i + 1] += set_ends[i]
    at_next = set_ends[1:count + 1].copy()
    room = max(16, 4 * rows.shape[0])
    places = np.empty(room, dtype=np.int32)
    values = np.empty(room, dtype=np.int64)
    for c in range(ends.shape[0] - 1):
        for t in range(ends[c], ends[c + 1]):
            k = at_next[rows[t]]
            at_next[rows[t]] += 1
            places[k] = column_places[c]
            values[k] = coefs[t]
    # Of X and Z of qudit a at 2 a and 2 a + 1, before the gates that are done.
    of = np.zeros(2 * n, dtype=np.int64)
    scale = np.ones(2 * n, dtype=np.int64)
    source_sets = np.zeros((sites.shape[0], 4), dtype=np.int32)
    source_scales = np.ones((sites.shape[0], 4), dtype=np.int64)
    fills = np.empty((n + n_records, 3), dtype=np.int64)
    n_fills = 0
    fill_places = 0
    good = True
    record = n_records
    s = sites.shape[0]
    for at in range(gates.shape[0], -1, -1):
        while s and sites[s - 1, 0] == at:
            s -= 1
            for k in range(4):
                f = 2 * sites[s, 1 + (k >> 1)] + (k & 1)
                source_sets[s, k] = of[f]
                source_scales[s, k] = scale[f]
        if at == 0 or not good:
            break
        g, a, b = gates[at - 1]
        xa, za, xb, zb = 2 * a, 2 * a + 1, 2 * b, 2 * b + 1
        # Up to two sums: `to` gets `to` plus or minus `add`.
        sums = 0
        to0, add0, minus0, to1, add1, minus1 = 0, 0, False, 0, 0, False
        if g == 5 or g == 6:
            of[xa], of[za] = of[za], of[xa]
            scale[xa], scale[za] = scale[za], scale[xa]
            f = za if g == 5 else xa
            scale[f] = q - scale[f]
        elif g == 7 or g == 8:
            sums, to0, add0, minus0 = 1, xa, za, g == 8
        elif g == 9 or g == 10:
            sums, to0, add0, minus0, to1, add1, minus1 = 2, xa, xb, g == 10, zb, za, g == 9
        elif g == 11 or g == 12:
            sums, to0, add0, minus0, to1, add1, minus1 = 2, xa, zb, g == 12, xb, za, g == 12
        elif g == 13:
            of[xa], of[xb] = of[xb], of[xa]
            of[za], of[zb] = of[zb], of[za]
            scale[xa], scale[xb] = scale[xb], scale[xa]
            scale[za], scale[zb] = scale[zb], scale[za]
        elif g == 22:
            scale[xa] = scale[xa] * factors[2 * b] % q
            scale[za] = scale[za] * factors[2 * b + 1] % q
        elif 14 <= g <= 16:
            record -= 1
            f = xa if g == 15 else za
            if of[f]:
                fills[n_fills, 0] = n + record
                fills[n_fills, 1] = of[f]
                fills[n_fills, 2] = scale[f]
                n_fills += 1
                fill_places += set_ends[of[f] + 1] - set_ends[of[f]]
            of[f] = 0
            scale[f] = 1
            other = za if g == 15 else xa
            own = record + 1 if set_ends[record + 2] > set_ends[record + 1] else 0
            if g == 16:
                of[other] = own
                scale[other] = 1
            else:
                r = _sum(q, of[other], scale[other], own, 1, count, set_ends, places, values)
                of[other], scale[other], count, set_ends, places, values = r
        if sums:
            r = _sum(q, of[to0], scale[to0], of[add0], q - scale[add0] if minus0 else scale[add0], count, set_ends, places, values)
            of[to0], scale[to0], count, set_ends, places, values = r
        if sums == 2:
            r = _sum(q, of[to1], scale[to1], of[add1], q - scale[add1] if minus1 else scale[add1], count, set_ends, places, values)
            of[to1], scale[to1], count, set_ends, places, values = r
        size = set_ends[count]
        good = fill_places <= most_fills and size <= most and size <= 4096 + mean * (count + 1)
    if good:
        for a in range(n - 1, -1, -1):
            f = 2 * a + 1
            if of[f]:
                fills[n_fills, 0] = a
                fills[n_fills, 1] = of[f]
                fills[n_fills, 2] = scale[f]
                n_fills += 1
                fill_places += set_ends[of[f] + 1] - set_ends[of[f]]
        good = fill_places <= most_fills
    size = set_ends[count]
    return (good, set_ends[:count + 1].copy(), places[:size].copy(), values[:size].copy(), source_sets, source_scales,
            fills[:n_fills][::-1].copy())


@_kernel(nogil=True)
def _scatter_bits(found, set_ends, places, source_sets, out):
    """Adds the events at q = 2 to the bits of the rows of their shots. Column 0 of found is the site."""
    one = np.uint64(1)
    for i in range(found.shape[0]):
        s = found[i, 0]
        shot = found[i, 3]
        for k in range(4):
            if found[i, 4 + k]:
                r = source_sets[s, k]
                for t in range(set_ends[r], set_ends[r + 1]):
                    p = places[t]
                    out[shot, p >> 6] ^= one << np.uint64(p & 63)


@_kernel(nogil=True)
def _scatter_values(found, q, set_ends, places, coefs, source_sets, source_scales, out):
    """The same at q > 2, with one value for each column."""
    for i in range(found.shape[0]):
        s = found[i, 0]
        shot = found[i, 3]
        for k in range(4):
            v = found[i, 4 + k]
            if v == 0:
                continue
            r = source_sets[s, k]
            v = v * source_scales[s, k] % q
            for t in range(set_ends[r], set_ends[r + 1]):
                p = places[t]
                w = np.int64(out[shot, p]) + v * coefs[t] % q
                out[shot, p] = w - q if w >= q else w


@_kernel(nogil=True)
def _scatter_fills(start, gamma, first_tile, tiles, pairs, first_fill, n_fills, q, tile_words, width, fills, set_ends, places, coefs, out):
    """Adds the fills that reach a column. Rows of bits at q = 2, values otherwise."""
    span = np.zeros(5, dtype=np.int64)
    span[0] = span[2] = 0
    span[1] = tile_words
    values = np.empty((_FILL_BLOCK, 64 * tile_words), dtype=np.int64)
    bits = np.empty((_FILL_BLOCK, tile_words), dtype=np.uint64)
    one = np.uint64(1)
    for tile in range(tiles):
        block = -1
        for i in range(fills.shape[0]):
            f, r, scale = fills[i]
            if f // _FILL_BLOCK != block:
                block = f // _FILL_BLOCK
                pair = (first_tile + tile) * pairs + first_fill + block
                last = min(_FILL_BLOCK, n_fills - block * _FILL_BLOCK)
                if q == 2:
                    _fill_bits(start, gamma, pair, last, span, bits)
                else:
                    _fill_values(start, gamma, pair, last, span, q, width, values)
            for s in range(64 * tile_words):
                shot = 64 * tile_words * tile + s
                if q == 2:
                    if bits[f % _FILL_BLOCK, s >> 6] >> np.uint64(s & 63) & one:
                        for t in range(set_ends[r], set_ends[r + 1]):
                            p = places[t]
                            out[shot, p >> 6] ^= out.dtype.type(1) << out.dtype.type(p & 63)
                    continue
                v = values[f % _FILL_BLOCK, s] * scale % q
                if v:
                    for t in range(set_ends[r], set_ends[r + 1]):
                        p = places[t]
                        w = np.int64(out[shot, p]) + v * coefs[t] % q
                        out[shot, p] = w - q if w >= q else w


class Arrays:
    """The arrays of a ForwardPlan as the kernels take them, and its table once there is one."""

    def __init__(self, plan):
        gates, self.factors, raw_sites, self.ends, self.columns, self.coefs, self.detectors = plan.arrays
        self.gates = np.ascontiguousarray(gates.reshape(-1, 3))
        sites = raw_sites.reshape(-1, 5)
        order = np.argsort(sites[:, 0], kind="stable")
        begins = np.searchsorted(sites[order, 0], np.arange(sites[:, 0].max(initial=0) + 2))
        # form, value words, first site, sites and whether every shot has an event, for each block
        self.blocks = np.array([(form, words, begins[group] + i, size, every)
                                for form, words, group, i, size, every, _, _ in plan.blocks], dtype=np.int64).reshape(-1, 5)
        self.kinds = np.array([(limit is None, *row) for limit, *row in plan.kinds], dtype=np.int64).reshape(-1, 7)
        self.keep = np.array([limit or 0 for limit, *_ in plan.kinds], dtype=np.uint64)
        self.sites = np.ascontiguousarray(sites[order, 1:])
        # The bit or the value of each column in a row. At q = 2 the observables start at a new word.
        self.places = np.arange(len(self.ends) - 1, dtype=np.int64)
        self.words = 0
        if plan.q == 2:
            wide = (self.detectors + 63) // 64
            self.places[self.detectors:] += 64 * wide - self.detectors
            self.words = wide + (len(self.places) - self.detectors + 63) // 64
        self.table = None

    def make_table(self, plan, most: int, most_fills: int, mean: int) -> bool:
        """Finds what each site reaches, unless that breaks a limit."""
        order = np.argsort(self.sites[:, 0], kind="stable")
        good, *table, sets, scales, fills = whole_tuple(_sweep(plan.q, plan.n, plan.records, self.gates, self.factors,
                                                               self.sites[order],
                                                               self.ends, self.columns, self.coefs, self.places, most,
                                                               most_fills, mean))
        if not good:
            self.table = None
            return False
        # Back to the order of the sites in the blocks. An event then gives the number of its site as its place.
        back = np.empty_like(order)
        back[order] = np.arange(len(order))
        numbers = self.sites.copy()
        numbers[:, 0] = np.arange(len(numbers))
        self.table = (*table, sets[back], scales[back], fills, numbers)
        return True


def write_rows(plan, key: tuple, first: int, count: int, det, obs, packed: bool, from_table: bool) -> None:
    """Writes the detectors and observables of the shots first .. first + count - 1 to the first rows of det and obs."""
    start, gamma = map(np.uint64, key)
    a = plan.kernel_arrays()
    q, shots, tile_words = plan.q, plan.shots, plan.shots // 64
    n_blocks, pairs = len(a.blocks), plan.pairs
    columns, detectors = len(a.ends) - 1, a.detectors
    tables = [None if block[5] else _counts(mean) for block, mean in zip(plan.blocks, plan.means)]
    kind = np.uint64 if q == 2 else np.uint8 if q <= 128 else np.int64
    wide = a.words if q == 2 else columns
    most = _RUN_SHOTS // shots
    if from_table:
        most = _TABLE_BYTES // (shots * np.dtype(kind).itemsize * max(1, wide))
    most = max(1, min(most, -(-(first % shots + count) // shots)))
    rows = np.empty((most * shots, wide), dtype=kind)
    done = 0
    while done < count:
        tile, skip = divmod(first + done, shots)
        tiles = min(most, -(-(skip + count - done) // shots))
        now = min(count - done, tiles * shots - skip)
        words = np.empty((tiles, n_blocks), dtype=np.uint64)
        _first_words(start, gamma, tile, pairs, words)
        counts = np.empty((tiles, n_blocks), dtype=np.int64)
        for b, table in enumerate(tables):
            counts[:, b] = shots if table is None else table.first + np.searchsorted(table.thresholds, words[:, b], side="right")
        sites = a.table[-1] if from_table else a.sites
        found = np.empty((int(counts.sum()), 8), dtype=np.int64)
        found = found[:_draw_events(start, gamma, tile, pairs, skip, skip + now, q, shots, plan.per_word, counts, a.blocks, a.kinds,
                                    a.keep, plan.cells, plan.choices, sites, found)]
        if from_table:
            set_ends, places, coefs, sets, scales, fills, _ = a.table
            rows[:tiles * shots] = 0
            if q == 2:
                _scatter_bits(found, set_ends, places, sets, rows)
            else:
                _scatter_values(found, q, set_ends, places, coefs, sets, scales, rows)
            if len(fills):
                _scatter_fills(start, gamma, tile, tiles, pairs, n_blocks, plan.n + plan.records, q, tile_words, plan.fill_width,
                               fills, set_ends, places, coefs, rows)
        else:
            # A few shots of one tile need only the words that hold them.
            low, run_words = 0, tile_words
            if tiles == 1:
                low = skip // 64
                run_words = (skip + now + 63) // 64 - low
                found[:, 3] -= 64 * low
                skip -= 64 * low
            order = np.argsort(found[:, 0], kind="stable")
            if q == 2:
                _run_bits(start, gamma, tile, tiles, pairs, n_blocks, plan.n, low, run_words, plan.records, a.gates, found, order,
                          a.ends, a.columns, a.places, rows)
            else:
                # A fill for a few shots of one word is drawn for each of them alone.
                few = np.array((skip, skip + now) if tiles == run_words == 1 and now <= 8 else (0, 0), dtype=np.int64)
                _run_values(start, gamma, tile, tiles, pairs, n_blocks, q, plan.n, low, run_words, few, plan.fill_width, plan.records,
                            a.gates, a.factors, found, order, a.ends, a.columns, a.coefs, rows)
        part = rows[skip:skip + now]
        if q > 2:
            det[done:done + now] = part[:, :detectors]
            obs[done:done + now] = part[:, detectors:]
        else:
            part = (part if sys.byteorder == "little" else part.byteswap()).view(np.uint8)
            for out, at, width in ((det, 0, detectors), (obs, (detectors + 63) // 64 * 8, columns - detectors)):
                own = part[:, at:at + (width + 7) // 8]
                if width:
                    out[done:done + now] = own if packed else np.unpackbits(own, axis=1, count=width, bitorder="little")
        done += now
