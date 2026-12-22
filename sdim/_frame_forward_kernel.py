"""
The numba twin of native/src/frame_forward.cpp: the same rows, one tile and one int64 for each value at a time.
"""

from __future__ import annotations

import numpy as np

from . import _frame_draws as rules
from . import _poisson_plan as events
from ._frame_forward import _counter
from ._lazy_jit import _kernel
from ._poisson_kernel import _fill_words, _first_event, _high, _seed_lanes

_LANES = events.LANES
_BATCHES = events.BATCHES
_COEFFICIENT_BIT = events.COEFFICIENT_BIT
_FILL_BLOCK = rules.FILL_BLOCK
_FIRST, _PHASE, _ONE = rules.FIRST, rules.PHASE, rules.ONE
# word 0 of the pairs of the frame stream
_STREAM = 4 + events.FRAME_STREAM << 61


@_kernel(nogil=True)
def _first_words(start, gamma, first_pair, out):
    """The first word of each of the pairs from first_pair on."""
    state = np.empty((4, _LANES), dtype=np.uint64)
    words = np.empty(_LANES, dtype=np.uint64)
    for b in range(out.shape[0]):
        _seed_lanes(state, start, gamma, np.uint64(_STREAM) + np.uint64(32) * np.uint64(first_pair + b), 0, 1)
        _fill_words(state, words, 1, 1)
        out[b] = words[0]


@_kernel(nogil=True)
def _draw_events(start, gamma, first_pair, q, shots, per_word, counts, blocks, kinds, keep, cells, choices, sites, out):
    """
    The events of a tile as rows of `out`: place, a, b, shot and four exponents. Returns the number of them.
    """
    one = np.uint64(1)
    qu = np.uint64(q)
    state = np.empty((4, _LANES), dtype=np.uint64)
    most = 1
    longest = 0
    for b in range(blocks.shape[0]):
        most = max(most, counts[b])
        longest = max(longest, blocks[b, 1])
    slots = 16
    while slots < 2 * most:
        slots *= 2
    table = np.empty(slots, dtype=np.int64)
    marks = np.zeros(slots, dtype=np.int64)
    words = np.empty(_LANES * (1 + _BATCHES * (1 + longest)), dtype=np.uint64)
    v = np.zeros(4, dtype=np.int64)
    n_out = 0
    for b in range(blocks.shape[0]):
        n = counts[b]
        if n == 0:
            continue
        form, steps, source0, size, every = blocks[b]
        _seed_lanes(state, start, gamma, np.uint64(_STREAM) + np.uint64(32) * np.uint64(first_pair + b), 0, _LANES)
        _fill_words(state, words, 1, _LANES)
        for i in range(n):
            if i % (_BATCHES * _LANES) == 0:
                _fill_words(state, words, 1 + _BATCHES * (1 + steps), _LANES)
            lane = i % _LANES
            batch = i // _LANES % _BATCHES
            field = np.int64(words[lane] >> np.uint64(16 * batch) & np.uint64(0xFFFF))
            shot = i if every else field & (shots - 1)
            at = _LANES * (1 + batch * (1 + steps)) + lane
            pick = np.int64(_high(words[at], np.uint64(size)))
            s = source0 + pick
            k = sites[s, 3]
            if not kinds[k, 0] and words[at] * np.uint64(size) >= keep[k]:
                continue
            if form >= _FIRST and not every and not _first_event(table, marks, b + 1, pick, shot, shots):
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
            out[n_out, 3] = shot
            for c in range(4):
                out[n_out, 4 + c] = v[c]
            n_out += 1
    return n_out


@_kernel(nogil=True)
def _fill_block(start, gamma, pair, q, shots, width, last, out):
    """Fills 0 .. last - 1 of a fill block for a tile."""
    state = np.empty((4, _LANES), dtype=np.uint64)
    _seed_lanes(state, start, gamma, np.uint64(_STREAM) + np.uint64(32) * np.uint64(pair), 0, _LANES)
    steps = _FILL_BLOCK // _LANES if q == 2 else _FILL_BLOCK * width // _LANES
    words = np.empty(steps * _LANES, dtype=np.uint64)
    qu = np.uint64(q)
    for u in range(shots // 64):
        _fill_words(state, words, steps, _LANES)
        for f in range(last):
            if q == 2:
                for s in range(64):
                    out[f, 64 * u + s] = np.int64(words[f] >> np.uint64(s) & np.uint64(1))
                continue
            for i in range(width):
                x = words[f * width + i]
                for s in range(i, 64, width):
                    out[f, 64 * u + s] = np.int64(_high(x, qu))
                    x = x * qu


@_kernel(nogil=True)
def _run_tile(start, gamma, fill_pair, q, n, shots, width, n_records, gates, factors, found, order, ends, rows, coefs, out):
    """Takes a tile through the gates and writes its detectors and observables, one row of `out` for each shot."""
    x = np.zeros((n, shots), dtype=np.int64)
    z = np.empty((n, shots), dtype=np.int64)
    records = np.empty((n_records, shots), dtype=np.int64)
    fills = np.empty((_FILL_BLOCK, shots), dtype=np.int64)
    total = n + n_records
    e = 0
    record = 0
    for f in range(n):
        if f % _FILL_BLOCK == 0:
            _fill_block(start, gamma, fill_pair + f // _FILL_BLOCK, q, shots, width, min(_FILL_BLOCK, total - f), fills)
        z[f] = fills[f % _FILL_BLOCK]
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
                x[a, s] = (q - w) % q if g == 5 else w
                z[a, s] = v if g == 5 else (q - v) % q
        elif g == 7 or g == 8:
            sign = 1 if g == 7 else q - 1
            for s in range(shots):
                z[a, s] = (z[a, s] + sign * x[a, s]) % q
        elif g == 9 or g == 10:
            plus = 1 if g == 9 else q - 1
            for s in range(shots):
                x[b, s] = (x[b, s] + plus * x[a, s]) % q
                z[a, s] = (z[a, s] + (q - plus) * z[b, s]) % q
        elif g == 11 or g == 12:
            plus = 1 if g == 11 else q - 1
            for s in range(shots):
                z[b, s] = (z[b, s] + plus * x[a, s]) % q
                z[a, s] = (z[a, s] + plus * x[b, s]) % q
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
            if f % _FILL_BLOCK == 0 or f == n and n == 0:
                _fill_block(start, gamma, fill_pair + f // _FILL_BLOCK, q, shots, width, min(_FILL_BLOCK, total - f), fills)
            records[record] = z[a] if g == 15 else x[a]
            if g == 16:
                x[a] = 0
            if g == 15:
                x[a] = fills[f % _FILL_BLOCK]
            else:
                z[a] = fills[f % _FILL_BLOCK]
            record += 1
    for c in range(ends.shape[0] - 1):
        for s in range(shots):
            v = np.int64(0)
            for t in range(ends[c], ends[c + 1]):
                v = (v + coefs[t] * records[rows[t], s]) % q
            out[s, c] = v


def rows(plan, key: tuple, first: int, count: int) -> tuple:
    """The detectors and observables of the shots first .. first + count - 1 of a ForwardPlan, as int64 residues."""
    start, gamma = map(np.uint64, key)
    gates, factors, raw_sites, ends, columns, coefs, detectors = plan.arrays
    shots, q, n = plan.shots, plan.q, plan.n
    if not hasattr(plan, "kernel_arrays"):
        sites = raw_sites.reshape(-1, 5)
        order = np.argsort(sites[:, 0], kind="stable")
        begins = np.searchsorted(sites[order, 0], np.arange(sites[:, 0].max(initial=0) + 2))
        # form, value words, first site, sites and whether every shot has an event, for each block
        blocks = np.array([(form, words, begins[group] + i, size, every)
                           for form, words, group, i, size, every, _, _ in plan.blocks], dtype=np.int64).reshape(-1, 5)
        kinds = np.array([(limit is None, *row) for limit, *row in plan.kinds], dtype=np.int64).reshape(-1, 7)
        keep = np.array([limit or 0 for limit, *_ in plan.kinds], dtype=np.uint64)
        plan.kernel_arrays = np.ascontiguousarray(sites[order, 1:]), blocks, kinds, keep
    sites, blocks, kinds, keep = plan.kernel_arrays
    count_of = _counter(plan.means)
    out = np.empty((count, len(ends) - 1), dtype=np.int64)
    tile_rows = np.empty((shots, len(ends) - 1), dtype=np.int64)
    words = np.empty(len(blocks), dtype=np.uint64)
    done = 0
    while done < count:
        tile, skip = divmod(first + done, shots)
        pair = tile * plan.pairs
        _first_words(start, gamma, pair, words)
        counts = np.array([shots if block[5] else count_of(b, int(words[b])) for b, block in enumerate(plan.blocks)],
                          dtype=np.int64)
        found = np.empty((int(counts.sum()), 8), dtype=np.int64)
        found = found[:_draw_events(start, gamma, pair, q, shots, plan.per_word, counts, blocks, kinds, keep, plan.cells,
                                    plan.choices, sites, found)]
        order = np.argsort(found[:, 0], kind="stable")
        _run_tile(start, gamma, pair + len(blocks), q, n, shots, plan.fill_width, plan.records, gates.reshape(-1, 3),
                  factors, found, order, ends, columns, coefs, tile_rows)
        now = min(count - done, shots - skip)
        out[done:done + now] = tile_rows[skip:skip + now]
        done += now
    return out[:, :detectors], out[:, detectors:]
