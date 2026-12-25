"""
The numba kernels of the event sampler, and the stream of rows that they draw. At prime q the native kernels draw the
same bytes: native/src/poisson_rows.cpp at q = 2 and native/src/poisson_rows_q.cpp above.

`docs/design/noise-events.md` has the rules that fix every bit. A tile of shots is drawn block by block into packed
rows: bits at q = 2, the smallest unsigned integers that hold a residue otherwise. Each pair of a tile and a
block has its own generator, so tiles can be drawn on any thread.
"""

from __future__ import annotations

import operator
import threading

import numpy as np

from . import _backend
from . import _poisson_plan as rules
from ._lazy_jit import _kernel, njit, thread_count
from ._locks import alone_under_lock
from ._poisson_build import (B_CELL, B_COUNT, B_ENTRY, B_EVERY, B_FIRST, B_KIND, B_MANY, B_RANK, B_ROOM, B_ROW,
                             B_THRESHOLD, B_VALUES, B_WIDTH, C_BITS, C_CELL, C_FACTOR, C_WIDTH, GUIDE_BITS, MASK_BITS,
                             _slow_counts, build_plan)
from ._poisson_rates import FIXED, LINE, ONCE

_LANES = rules.LANES
_BATCHES = rules.BATCHES
# Words are made this many groups of batches at a time.
_GROUPS = 16
_COEFFICIENT_BIT = rules.COEFFICIENT_BIT


@njit(inline="always")
def _mix(z):
    """The output function of SplitMix64."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(inline="always")
def _high(x, y):
    """floor(x * y / 2**64) for a word x and y < 2**32."""
    mask = np.uint64(0xFFFFFFFF)
    shift = np.uint64(32)
    return ((x >> shift) * y + ((x & mask) * y >> shift)) >> shift


@njit(inline="always")
def _seed_lanes(state, start, gamma, first, lo, hi):
    """The states of lanes lo .. hi - 1 of the generator whose words start at `first`."""
    for lane in range(lo, hi):
        for k in range(4):
            word = first + np.uint64(4 * lane + k + 1)
            state[k, lane] = _mix(start + word * gamma)


@njit(inline="always")
def _fill_words(state, out, steps, lanes):
    """`steps` steps of the first lanes of a generator: word `lane` of step r goes to out[8 r + lane]."""
    a = np.uint64(23)
    b = np.uint64(41)
    c = np.uint64(17)
    d = np.uint64(45)
    e = np.uint64(19)
    for lane in range(lanes):
        s0 = state[0, lane]
        s1 = state[1, lane]
        s2 = state[2, lane]
        s3 = state[3, lane]
        for r in range(steps):
            x = s0 + s3
            out[8 * r + lane] = ((x << a) | (x >> b)) + s0
            t = s1 << c
            s2 ^= s0
            s3 ^= s1
            s1 ^= s2
            s0 ^= s3
            s2 ^= t
            s3 = (s3 << d) | (s3 >> e)
        state[0, lane] = s0
        state[1, lane] = s1
        state[2, lane] = s2
        state[3, lane] = s3


@njit(inline="always")
def _first_event(table, marks, stamp, source, shot, shots):
    """
    Whether (source, shot) is new in this block. `table` is a hash table with open addressing, and an entry
    counts only while its mark is `stamp`.
    """
    key = source * shots + shot
    mask = np.uint64(table.shape[0] - 1)
    slot = (np.uint64(key) * np.uint64(0x9E3779B97F4A7C15) >> np.uint64(20)) & mask
    while marks[slot] == stamp:
        if table[slot] == key:
            return False
        slot = (slot + np.uint64(1)) & mask
    marks[slot] = stamp
    table[slot] = key
    return True


@njit(inline="always")
def _add_scaled(out, base, factor, first, last, entry, q, nprime):
    """out[base + target] += factor * value mod q for a run of entries. At odd q the values are in Montgomery form."""
    mask = np.uint64(0xFFFFFFFF)
    shift = np.uint64(32)
    start = np.uint64(first)
    for k in range(last - first):
        x = np.uint64(entry[start + np.uint64(k)])
        t = factor * (x >> shift)
        if nprime:
            t = (t + ((t & mask) * nprime & mask) * q) >> shift
            if t >= q:
                t -= q
        else:
            t %= q
        at = base + (x & mask)
        t += np.uint64(out[at])
        if t >= q:
            t -= q
        out[at] = t


@njit(inline="always")
def _flip(out, base, first, last, entry):
    """Flips the bits of a run of entries in the packed row that starts at byte `base`."""
    for e in range(first, last):
        t = np.uint64(entry[e]) >> np.uint64(MASK_BITS)
        out[base + (t >> np.uint64(3))] ^= np.uint8(1) << np.uint8(t & np.uint64(7))


@njit(inline="always")
def _flip_masks(out, entry, entry0, size, sources, bases, picks, n):
    """
    n events at q = 2. Source s has the entries entry0 + s * size + k for k < size. Event i flips the targets whose
    mask has an odd number of bits in common with picks[i], which is below 1 << MASK_BITS.
    """
    one = np.uint64(1)
    parity = np.uint64(0x6996)
    seven = np.uint64(7)
    start = np.uint64(entry0)
    wide = np.uint64(size)
    for i in range(n):
        first = start + sources[i] * wide
        pick = picks[i]
        base = bases[i]
        for k in range(size):
            x = np.uint64(entry[first + np.uint64(k)])
            bit = parity >> (x & pick) & one
            out[base + (x >> np.uint64(MASK_BITS + 3))] ^= np.uint8(bit << (x >> np.uint64(MASK_BITS) & seven))


@_kernel(nogil=True)
def _flip_block(out, entry, entry0, size, sources, bases, picks, n):
    """`_flip_masks` for any size. A kernel of its own, which is about 5 percent faster than inlining it."""
    # A loop of its own for each small size, so that the compiler can unroll it.
    if size == 1:
        _flip_masks(out, entry, entry0, 1, sources, bases, picks, n)
    elif size == 2:
        _flip_masks(out, entry, entry0, 2, sources, bases, picks, n)
    elif size == 4:
        _flip_masks(out, entry, entry0, 4, sources, bases, picks, n)
    elif size == 6:
        _flip_masks(out, entry, entry0, 6, sources, bases, picks, n)
    elif size == 8:
        _flip_masks(out, entry, entry0, 8, sources, bases, picks, n)
    else:
        _flip_masks(out, entry, entry0, size, sources, bases, picks, n)


@_kernel(nogil=True)
def _draw_tiles(first_tile, n_tiles, start, gamma, stream, q, shots, stride, per_word, nprime, blocks, cells, counts,
                guide, entries, entry, choice, choices, factors, out):
    """
    Writes the rows of tiles first_tile .. first_tile + n_tiles - 1 to `out`.

    Each tile is set to zero right before its events, so that it is in the cache when they land at random places.

    out is flat, with `stride` items to a row: bytes of 8 bits at q = 2, residues otherwise. `cells` is flat too.
    Returns the number of candidates.
    """
    nb = blocks.shape[0]
    one = np.uint64(1)
    qu = np.uint64(q)
    most = 1
    for b in range(nb):
        if blocks[b, B_KIND] == ONCE and not blocks[b, B_EVERY]:
            most = max(most, blocks[b, B_ROOM])
    slots = 4
    while slots < 2 * most:
        slots *= 2
    table = np.empty(slots, dtype=np.int64)
    marks = np.zeros(slots, dtype=np.int64)
    stamp = 0
    state = np.empty((4, _LANES), dtype=np.uint64)
    longest = 0
    for b in range(nb):
        longest = max(longest, blocks[b, B_VALUES])
    words = np.empty(_LANES * _GROUPS * (1 + _BATCHES * (1 + longest)), dtype=np.uint64)
    shot_mask = np.uint64(shots - 1)
    row_mask = np.uint64((1 << MASK_BITS) - 1)
    sources = np.empty(_GROUPS * _BATCHES * _LANES, dtype=np.uint64)
    bases = np.empty(_GROUPS * _BATCHES * _LANES, dtype=np.uint64)
    picks = np.empty(_GROUPS * _BATCHES * _LANES, dtype=np.uint64)
    which = np.empty(_GROUPS * _BATCHES * _LANES, dtype=np.int64)
    wide = np.uint64(stride)
    total = 0
    for j in range(n_tiles):
        tile_base = np.uint64(j) * np.uint64(shots) * np.uint64(stride)
        out[j * shots * stride:(j + 1) * shots * stride] = 0
        for b in range(nb):
            kind = blocks[b, B_KIND]
            every = blocks[b, B_EVERY] != 0
            pair = np.uint64(first_tile + j) * np.uint64(nb) + np.uint64(b)
            first = (np.uint64(4) + np.uint64(stream)) * (one << np.uint64(61)) + np.uint64(32) * pair
            _seed_lanes(state, start, gamma, first, 0, 1)
            _fill_words(state, words, 1, 1)
            if every:
                n = shots
            else:
                u = words[0]
                k = guide[(b << GUIDE_BITS) + np.int64(u >> np.uint64(64 - GUIDE_BITS))]
                c0 = blocks[b, B_THRESHOLD]
                last = blocks[b, B_ROOM] - blocks[b, B_COUNT]
                while k < last and counts[c0 + k] <= u:
                    k += 1
                n = blocks[b, B_COUNT] + k
                if n == 0:
                    continue
            total += n
            lanes = min(n, _LANES)
            if lanes > 1:
                _seed_lanes(state, start, gamma, first, 1, lanes)
                # Step 0 of the other lanes, which nobody reads.
                kept0 = state[0, 0]
                kept1 = state[1, 0]
                kept2 = state[2, 0]
                kept3 = state[3, 0]
                _fill_words(state, words, 1, lanes)
                state[0, 0] = kept0
                state[1, 0] = kept1
                state[2, 0] = kept2
                state[3, 0] = kept3
            steps = blocks[b, B_VALUES]
            group = 1 + _BATCHES * (1 + steps)
            group_words = np.uint64(8 * group)
            batch_words = np.uint64(8 * (1 + steps))
            source0 = blocks[b, B_FIRST]
            row0 = blocks[b, B_ROW]
            rank = blocks[b, B_RANK]
            size = blocks[b, B_WIDTH]
            entry0 = blocks[b, B_ENTRY]
            stays = blocks[b, B_CELL] < 0
            cell0 = np.uint64(0) if stays else np.uint64(blocks[b, B_CELL])
            block_many = np.uint64(blocks[b, B_MANY] & 0xFFFFFFFF)
            in_table = np.uint64(blocks[b, B_MANY] >> 32)
            table0 = cell0 + block_many + (block_many & one)
            # A fixed row is always taken.
            first_row = one if kind == FIXED else np.uint64(0)
            stamp += 1
            done = 0
            while done < n:
                now = min(n - done, _GROUPS * _BATCHES * _LANES)
                _fill_words(state, words, (now + _BATCHES * _LANES - 1) // (_BATCHES * _LANES) * group, lanes)
                # Which source of the block, where the row of the shot starts, and the coefficients in the field, for the
                # events that stay. Event i of them is number which[i] of the round.
                kept = now
                if every:
                    for i in range(now):
                        sources[i] = 0
                        bases[i] = tile_base + np.uint64(done + i) * wide
                        field = words[8 * (i >> 5) * group + (i & 7)] >> np.uint64(16 * ((i >> 3) & 3))
                        picks[i] = field >> np.uint64(_COEFFICIENT_BIT) & row_mask
                        which[i] = i
                else:
                    # With unsigned indices numba need not look for negative ones.
                    to = np.uint64(0)
                    for i in range(now):
                        event = np.uint64(i)
                        lane = event & np.uint64(7)
                        batch = (event >> np.uint64(3)) & np.uint64(3)
                        at = (event >> np.uint64(5)) * group_words + lane
                        field = words[at] >> (batch << np.uint64(4))
                        x = words[at + np.uint64(8) + batch * batch_words]
                        many = block_many
                        before = np.uint64(0)
                        if in_table:
                            found = cells[table0 + _high(x, in_table)]
                            x *= in_table
                            many = found >> np.uint64(32)
                            before = found & np.uint64(0xFFFFFFFF)
                        source = before + _high(x, many)
                        sources[to] = source
                        bases[to] = tile_base + (field & shot_mask) * wide
                        picks[to] = field >> np.uint64(_COEFFICIENT_BIT) & row_mask | first_row
                        which[to] = i
                        if stays or x * many <= cells[cell0 + source]:
                            to += one
                    kept = np.int64(to)
                if q == 2 and size:
                    _flip_block(out, entry, entry0, size, sources, bases, picks, kept)
                    done += now
                    continue
                for i in range(kept):
                    s = np.int64(sources[i])
                    base = bases[i]
                    event = np.uint64(which[i])
                    at = (event >> np.uint64(5)) * group_words + (event & np.uint64(7)) + np.uint64(16)
                    at += (event >> np.uint64(3) & np.uint64(3)) * batch_words
                    if kind == LINE:
                        a = one + _high(words[at], qu - one)
                        if size:
                            e = entry0 + s * size
                            _add_scaled(out, base, a, e, e + size, entry, qu, nprime)
                        else:
                            r = row0 + s
                            _add_scaled(out, base, a, entries[r], entries[r + 1], entry, qu, nprime)
                        continue
                    row = row0 + s * rank
                    f = 0
                    x = np.uint64(0)
                    if kind == ONCE:
                        if not every and not _first_event(table, marks, stamp, s, np.int64((base - tile_base) // wide),
                                                          shots):
                            continue
                        x = words[at]
                        t = choice[source0 + s]
                        bits = np.uint64(64 - choices[t, C_BITS])
                        cell = np.uint64(2) * (np.uint64(choices[t, C_CELL]) + (x >> bits))
                        pick = x >> bits if (x & ((one << bits) - one)) < cells[cell] else cells[cell + one]
                        f = choices[t, C_FACTOR] + np.int64(pick) * choices[t, C_WIDTH]
                    for p in range(rank):
                        if kind == ONCE:
                            a = factors[f + p]
                        else:
                            if p % per_word == 0:
                                x = words[at + np.uint64(8 * (p // per_word))]
                            a = _high(x, qu)
                            x = x * qu
                        if a == 0:
                            continue
                        if q == 2:
                            _flip(out, base, entries[row + p], entries[row + p + 1], entry)
                        else:
                            _add_scaled(out, base, a, entries[row + p], entries[row + p + 1], entry, qu, nprime)
                done += now
    return total


# A call with less than _SERIAL_NS ns of work runs on the calling thread: starting threads and handing them the ranges
# costs more than they save up to about 1 ms. Above that it uses one thread for each _THREAD_NS ns at most.
_SERIAL_NS = 1_000_000
_THREAD_NS = 300_000
# The time to write a byte of a dense sample.
_BYTE_NS = 0.05
# The rows of the numba kernel are written to the arrays of a call in pieces of about so many bytes.
_PIECE_BYTES = 4 << 20
# From this size on, the first array of a size has the ones of wide types written to its new pages, which are zero.
_POOL_BYTES = 512 << 20
# A call for so few shots and bytes of detectors goes straight to one native call, if it needs one tile or two cheap ones.
_SMALL_SHOTS, _SMALL_BYTES = 1024, 1 << 16
_BITS = np.dtype(np.uint8)
# The ways of the native kernel to write a sample (Write in native/src/poisson_rows.hpp).
_WRITE_ALL, _WRITE_STREAM, _WRITE_ONES = _backend.WRITE_ALL, _backend.WRITE_STREAM, _backend.WRITE_ONES


def _checked_shots(shots) -> int:
    """A number of shots as a Python integer, whose sums and products do not overflow."""
    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"Cannot sample a negative number of shots, {shots}.")
    return shots


class EventStream:
    """
    The rows of a model and a seed, drawn from noise events. Internal: `sdim._dem_event_sampler` uses it.

    A stream is one sequence of shots. `packed(shots)` returns the next ones, and the rows do not depend on how
    the shots are split over calls, on `threads` or on anything else than the model and the seed. Calls
    from several threads take turns.
    """

    def __init__(self, dem, seed=None, stream: int = rules.DEM_STREAM, plan=None, isa: str | None = None):
        from .dem import _stream_key

        native = _backend._native()
        if plan is None:
            # The native kernel makes count tables when it needs them.
            plan = build_plan(dem, native is None)
        self.plan = plan
        key = native.seed_stream_key(seed) if native is not None and type(seed) is int else None
        self._start, self._gamma = _stream_key(seed) if key is None else key
        self._stream = stream
        self._columns = (dem.num_detectors, dem.num_observables)
        self._next = 0
        # The last tile drawn, when a call ended inside it.
        self._kept = (-1, None)
        self._lock = threading.RLock()
        q = self.plan.dimension
        self._nprime = (-pow(q, -1, 1 << 32)) % (1 << 32) if q % 2 and q > 1 else 0
        self._stride = rules.row_bytes(self.plan.width, 2) if q == 2 else self.plan.width
        self._dtype = np.dtype(f"u{1 if q == 2 else rules.value_bytes(q)}")
        self._tile_ns = None
        # The native kernel and its instruction set.
        self._rows = None
        if native is not None and self._stride and q > 1:
            p = self.plan
            self._isa = _backend.native_isa() if isa is None else isa
            self._rows = native.EventRows(p.blocks, p.cells, p.counts, p.guide, p.entries, p.entry, p.choice, p.choices,
                                          p.factors, p.mean, _slow_counts, p.shots, self._stride * self._dtype.itemsize,
                                          int(self._start), int(self._gamma), stream, q, self._nprime,
                                          rules.values_per_word(q))

    def _draw(self, first: int, n_tiles: int, out) -> None:
        p = self.plan
        if self._rows is not None:
            self._rows.draw(first, n_tiles, out.view(np.uint8), self._isa)
            return
        _draw_tiles(first, n_tiles, np.uint64(self._start), np.uint64(self._gamma), self._stream, p.dimension, p.shots,
                    self._stride, rules.values_per_word(p.dimension) if p.dimension > 1 else 1,
                    np.uint64(self._nprime), p.blocks, p.cells.reshape(-1), p.counts, p.guide, p.entries,
                    p.entry, p.choice, p.choices, p.factors, out)

    def tiles(self, first: int, n_tiles: int, threads: int | None = None) -> np.ndarray:
        """
        The packed rows of tiles first .. first + n_tiles - 1.

        Raises:
            ValueError: If the stream has no such tiles, or a number is negative.
            TypeError: If one is not an integer.
        """
        first, n_tiles = operator.index(first), operator.index(n_tiles)
        if first < 0 or n_tiles < 0:
            raise ValueError(f"Cannot draw {n_tiles} tiles from tile {first} on.")
        size, blocks = self.plan.shots, len(self.plan.blocks)
        self._check(first + n_tiles)
        if not blocks or not self._stride:
            return np.zeros((n_tiles * size, self._stride), dtype=self._dtype)
        out = _backend.output_empty((n_tiles * size, self._stride), self._dtype)
        flat = out.reshape(-1)

        def task(lo, hi):
            self._draw(first + lo, hi - lo, flat[lo * size * self._stride:hi * size * self._stride])

        self._share(task, n_tiles, n_tiles * self._tile_cost(), threads)
        return out

    def _check(self, end: int) -> None:
        """Raises if the stream does not have the tiles before `end`."""
        if operator.index(end) * max(1, len(self.plan.blocks)) > rules.MAX_PAIRS:
            raise ValueError("the stream of this seed has no more shots")

    def _tile_cost(self) -> float:
        """About the time to draw a tile, in ns: 0.05 for each byte, 20 for each block and 6 for each event."""
        if self._tile_ns is None:
            p = self.plan
            events = p.shots * (float(p.mean[:, 2].sum()) + float(p.mean[:, 1].sum(dtype=float)) / 2 ** 64)
            self._tile_ns = 0.05 * p.shots * self._stride * self._dtype.itemsize + 20 * len(p.blocks) + 6 * events
        return self._tile_ns

    def _share(self, task, n_tiles: int, work: float, threads: int | None) -> None:
        """Runs task(lo, hi) for ranges of the tiles 0 .. n_tiles - 1, on as many threads as `work` ns are worth."""
        from .dem import _run_tasks

        threads = thread_count() if threads is None else threads
        threads = 1 if work < _SERIAL_NS else min(threads, int(work / _THREAD_NS))
        parts = min(n_tiles, 1 if threads <= 1 else 8 * threads)
        edges = [n_tiles * i // parts for i in range(parts + 1)] if parts else []
        _run_tasks(lambda i: task(edges[i], edges[i + 1]), parts, threads)

    def packed(self, shots: int, threads: int | None = None) -> np.ndarray:
        """The next `shots` rows: bits in little-endian order at q = 2, residues otherwise."""
        return alone_under_lock(self._lock, self._packed, shots, threads)

    def _packed(self, shots: int, threads: int | None) -> np.ndarray:
        """`packed` with the lock held."""
        shots, size = _checked_shots(shots), self.plan.shots
        first, stop = self._next, self._next + shots
        tile, end = first // size, -(-stop // size)
        number, kept = self._kept
        head = []
        if number == tile and shots:
            head.append(kept[first % size:first % size + shots])
            tile += 1
        drawn = self.tiles(tile, max(0, end - tile), threads)
        if stop % size and end > tile:
            # A copy, so that the rows of a large call can be freed.
            self._kept = (end - 1, drawn[-size:].copy() if len(drawn) > size else drawn)
        self._next = stop
        skip = 0 if head else first % size
        body = drawn[skip:skip + shots - sum(map(len, head))]
        return np.concatenate(head + [body]) if head else body

    def sample(self, shots: int, dtype=np.int64, bit_packed: bool = False, threads: int | None = None) -> tuple:
        """
        The next `shots` rows as two arrays, the detectors and the observables: residues of `dtype`, or at q = 2 and
        with `bit_packed` bits in little-endian order.
        """
        return alone_under_lock(self._lock, self._sample, shots, dtype, bit_packed, threads)

    def _sample(self, shots: int, dtype, bit_packed: bool, threads: int | None) -> tuple:
        """`sample` with the lock held."""
        shots = _checked_shots(shots)
        dtype = _BITS if bit_packed else np.dtype(dtype)
        nd, no = columns = self._columns
        q = self.plan.dimension
        if (self._rows is None or dtype.kind not in "biu" or not dtype.isnative
                or q > 2 and (bit_packed or dtype.kind == "b" or dtype.itemsize < self._dtype.itemsize)):
            return self._written(shots, dtype, bit_packed, threads)
        if bit_packed:
            nd, no = (nd + 7) // 8, (no + 7) // 8
        size, bytes_ = self.plan.shots, nd * dtype.itemsize
        if 0 < shots <= _SMALL_SHOTS and shots * bytes_ <= _SMALL_BYTES:
            # The usual small call costs little more than its two arrays. It makes them without the pool.
            det, obs = np.empty((shots, nd), dtype), np.empty((shots, no), dtype)
            first, stop = self._next, self._next + shots
            last = (stop - 1) // size
            # A call can go over the end of a tile where two tiles are not worth a thread.
            if first // size == last or shots <= size and 2 * self._tile_cost() < _SERIAL_NS:
                self._check(last + 1)
                self._rows.sample(first, 0, shots, det, obs, *columns, bit_packed, _WRITE_ALL, self._isa)
                self._next = stop
                return det, obs
        shape, obs_shape = (shots, nd), (shots, no)
        # Small arrays never come from the pool of buffers.
        if shots * bytes_ < _SMALL_BYTES:
            det, obs, write = np.empty(shape, dtype), np.empty(obs_shape, dtype), _WRITE_ALL
        else:
            det, warm, zeros = _backend.output_empty_pages(shape, dtype)
            if not warm and shots * bytes_ > _POOL_BYTES and q == 2 and dtype.itemsize >= 4:
                # New pages are zero before the first write to them, and to write only the ones pays for the wide types.
                det = det if zeros else np.zeros(shape, dtype)
                obs, write = np.zeros(obs_shape, dtype), _WRITE_ONES
            else:
                obs = _backend.output_empty(obs_shape, dtype)
                write = _backend.write_of(bytes_, shots * bytes_) if warm else _WRITE_ALL
        first, stop = self._next, self._next + shots
        self._check(-(-stop // size))
        # The tiles from the first shot on, with a part of a tile at each end.
        begin = first // size
        n_tiles = -(-stop // size) - begin
        if n_tiles == 1:
            self._rows.sample(first, 0, shots, det, obs, *columns, bit_packed, write, self._isa)
            self._next = stop
            return det, obs

        def task(lo, hi):
            self._rows.sample(first, max(0, (begin + lo) * size - first), min(shots, (begin + hi) * size - first),
                              det, obs, *columns, bit_packed, write, self._isa)

        # A tile that an earlier call began is kept, so only the other tiles are drawn.
        drawn = n_tiles - (first % size > 0)
        self._share(task, n_tiles, drawn * self._tile_cost() + _BYTE_NS * shots * bytes_, threads)
        self._next = stop
        return det, obs

    def sample_fired(self, shots: int, lists, dtype=np.int64, bit_packed: bool = False, threads: int | None = None) -> tuple:
        """
        `sample`, and the mechanisms that fired in these shots as a `FiredMechanisms`. The rows are those of `sample`.

        Args:
            shots (int): The number of shots.
            lists (sdim._poisson_fired.FiredLists): What the lists need, made from the same model.
            dtype, bit_packed, threads: As for `sample`.
        """
        first, (det, obs) = alone_under_lock(self._lock, lambda: (self._next, self._sample(shots, dtype, bit_packed, threads)))
        return det, obs, lists.draw(self, first, shots, threads)

    def _written(self, shots: int, dtype, bit_packed: bool, threads: int | None) -> tuple:
        """`_sample` without a native EventRows that takes the type."""
        det, obs = (_backend.output_empty((shots, (columns + 7) // 8 if bit_packed else columns), dtype)
                    for columns in self._columns)
        self._write(det, obs, bit_packed, threads)
        return det, obs

    def _write(self, det, obs, bit_packed: bool, threads: int | None = None) -> None:
        """The next len(det) shots in two arrays, a piece of `packed` rows at a time, so that a call needs little more memory."""
        shots, size, first = len(det), self.plan.shots, self._next
        self._check(-(-(first + shots) // size))
        q, width, (nd, no) = self.plan.dimension, self.plan.width, self._columns
        row_bytes = max(1, width if q == 2 and not bit_packed else self._stride * self._dtype.itemsize)
        tiles = max(thread_count() if threads is None else threads, _PIECE_BYTES // (row_bytes * size), 1)
        lo, hi = 0, min(shots, tiles * size - first % size)
        try:
            while lo < shots:
                rows = self._packed(hi - lo, threads)
                if q > 2 and bit_packed:
                    det[lo:hi] = np.packbits(rows[:, :nd], axis=1, bitorder="little")
                    obs[lo:hi] = np.packbits(rows[:, nd:], axis=1, bitorder="little")
                elif q > 2:
                    det[lo:hi], obs[lo:hi] = rows[:, :nd], rows[:, nd:]
                elif bit_packed:
                    whole, rest = divmod(nd, 8)
                    det[lo:hi] = rows[:, :det.shape[1]]
                    if rest:
                        det[lo:hi, whole] &= (1 << rest) - 1
                    last = np.unpackbits(rows[:, whole:], axis=1, count=rest + no, bitorder="little")
                    obs[lo:hi] = np.packbits(last[:, rest:], axis=1, bitorder="little")
                else:
                    rows = np.unpackbits(rows, axis=1, count=width, bitorder="little")
                    det[lo:hi], obs[lo:hi] = rows[:, :nd], rows[:, nd:]
                del rows
                lo, hi = hi, min(shots, hi + tiles * size)
        except BaseException:
            self._next = first
            raise

    def rows(self, shots: int, threads: int | None = None) -> np.ndarray:
        """The next `shots` rows as int64 residues, detectors first."""
        out = self.packed(shots, threads)
        if self.plan.dimension == 2:
            out = np.unpackbits(out, axis=1, count=self.plan.width, bitorder="little")
        return out.astype(np.int64)
