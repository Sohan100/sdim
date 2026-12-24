// The event sampler of docs/design/noise-events.md for a GPU: whole tiles of rows, as EventStream.tiles gives them.
//
// Pair number b * tiles + t is tile t of the call and block b, so that neighbours do the same work. A work item of
// `sdim_event_counts` is a pair, and one of the other kernels is a lane of the generator of a pair.
#include "device.hpp"

namespace sdim_gpu {

// The columns of a block and of a choice table, and the kinds of sources (sdim/_poisson_build.py, sdim/_poisson_rates.py).
enum { kKind, kEvery, kValues, kFirst, kMany, kCell, kCount, kThreshold, kRoom, kRank, kRow, kWidth, kEntry, kBlockFields };
enum { kChoiceBits, kChoiceCell, kChoiceFactor, kChoiceWidth };
enum { kFixed, kLine, kSpan, kOnce };
enum { kGuideBits = 10, kMaskBits = 4, kCoefficientBit = 12, kLanes = 8, kBatches = 4 };

// All fields have 8 bytes, as in sdim/_gpu_events.py.
struct EventArgs {
    u64 items;              // work items of this launch
    u64 first_block;        // of this launch
    const i64* blocks;      // the arrays of an EventPlan
    const u64* cells;
    const u64* counts;
    const i32* guide;
    const i64* entries;
    const void* entry;      // u32, or u64 with `wide`
    const i64* choice;
    const i64* choices;
    const u64* factors;
    u32* number;            // the candidates of each pair
    u64* seen;              // the tables of the first events
    const u64* seen_at;     // two numbers for each block: the first slot of its tables, and the slots of one of them
    u32* rows;
    u64 wide;
    u64 first_tile, tiles, all_blocks;
    u64 shots, stride;      // of a tile, and the bytes of a row
    u64 start, gamma, stream;
    u64 q, nprime, per_word, value_bytes;
};

SDIM_FN u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }

SDIM_FN u64 mix(u64 z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// One lane of the generator of a pair.
struct Lane {
    u64 s0, s1, s2, s3;
};

SDIM_FN Lane seeded(const EventArgs& a, u64 block, u64 tile, u64 lane) {
    const u64 pair = (a.first_tile + tile) * a.all_blocks + block;
    const u64 first = ((4 + a.stream) << 61) + 32 * pair + 4 * lane + 1;
    return {mix(a.start + first * a.gamma), mix(a.start + (first + 1) * a.gamma), mix(a.start + (first + 2) * a.gamma),
            mix(a.start + (first + 3) * a.gamma)};
}

SDIM_FN u64 step(Lane& l) {
    const u64 word = rotl(l.s0 + l.s3, 23) + l.s0, t = l.s1 << 17;
    l.s2 ^= l.s0;
    l.s3 ^= l.s1;
    l.s1 ^= l.s2;
    l.s0 ^= l.s3;
    l.s2 ^= t;
    l.s3 = rotl(l.s3, 45);
    return word;
}

SDIM_FN void sdim_event_counts_item(const EventArgs& a, u64 item) {
    const u64 b = a.first_block + item / a.tiles, t = item % a.tiles;
    const i64* f = a.blocks + b * kBlockFields;
    u64 n = a.shots;
    if (!f[kEvery]) {
        Lane l = seeded(a, b, t, 0);
        const u64 u = step(l);
        const u64* c = a.counts + f[kThreshold];
        const i64 last = f[kRoom] - f[kCount];
        i64 k = a.guide[(b << kGuideBits) + (u >> (64 - kGuideBits))];
        while (k < last && c[k] <= u) ++k;
        n = static_cast<u64>(f[kCount] + k);
    }
    a.number[b * a.tiles + t] = static_cast<u32>(n);
}

// A candidate that stays.
struct Event {
    u64 number, source, shot;
    u32 pick;
    u64 value;      // the first value word
};

// use(event, lane) for the candidates of a work item that stay, in their order. `use` can step the lane at most
// f[kValues] - 1 times, and says how often it did.
template <class Use>
SDIM_FN void each_event(const EventArgs& a, u64 item, Use use) {
    const u64 lane = item % kLanes, b = a.first_block + item / kLanes / a.tiles, t = item / kLanes % a.tiles;
    const u64 n = a.number[b * a.tiles + t];
    if (lane >= n) return;
    const i64* f = a.blocks + b * kBlockFields;
    const u64 in_table = static_cast<u64>(f[kMany]) >> 32, all = static_cast<u64>(f[kMany]) & 0xFFFFFFFFu;
    const u64* cells = f[kCell] < 0 ? nullptr : a.cells + f[kCell];
    const i64 values = f[kValues];
    Lane l = seeded(a, b, t, lane);
    step(l);
    u64 fields = 0;
    for (u64 i = lane; i < n; i += kLanes) {
        const u64 batch = i / kLanes % kBatches;
        if (batch == 0) fields = step(l);
        const u64 field = fields >> (16 * batch);
        u64 x = step(l);
        Event e{i, 0, i, static_cast<u32>(field >> kCoefficientBit) & 15, 0};
        bool stays = true;
        if (!f[kEvery]) {
            u64 many = all, before = 0;
            if (in_table) {
                const u64 of = cells[all + (all & 1) + high(x, in_table)];
                x *= in_table;
                many = of >> 32;
                before = of & 0xFFFFFFFFu;
            }
            e.source = before + high(x, many);
            e.shot = field & (a.shots - 1);
            stays = !cells || x * many <= cells[e.source];
        }
        i64 left = values;
        if (left) {
            e.value = step(l);
            --left;
        }
        if (stays) left -= use(e, l, f, b, t);
        for (; left > 0; --left) step(l);
    }
}

SDIM_FN u64 entry_at(const EventArgs& a, u64 i) {
    return a.wide ? static_cast<const u64*>(a.entry)[i] : static_cast<const u32*>(a.entry)[i];
}

SDIM_FN u64 row_of(const EventArgs& a, u64 tile, u64 shot) { return (tile * a.shots + shot) * a.stride; }

// Bit number `bit` of the row that starts at byte `row`.
SDIM_FN void flip_bit(const EventArgs& a, u64 row, u64 bit) {
    const u64 at = row * 8 + bit;
    flip(a.rows + (at >> 5), 1u << (at & 31));
}

// q = 2, sources whose entries are masks.
SDIM_FN void sdim_event_masks_item(const EventArgs& a, u64 item) {
    each_event(a, item, [&](const Event& e, Lane&, const i64* f, u64, u64 tile) {
        const u32 pick = f[kKind] == kFixed ? e.pick | 1 : e.pick;
        const u64 first = static_cast<u64>(f[kEntry]) + e.source * static_cast<u64>(f[kWidth]), row = row_of(a, tile, e.shot);
        for (i64 k = 0; k < f[kWidth]; ++k) {
            const u64 x = entry_at(a, first + static_cast<u64>(k));
            if (0x6996u >> (static_cast<u32>(x) & pick) & 1) flip_bit(a, row, x >> kMaskBits);
        }
        return i64{0};
    });
}

// The slot of a pair and a key, which is a source and a shot. The table is open addressing with the number of the first
// candidate in the low half of a slot, and ~0 in an empty one. It has at least twice as many slots as the pair has events.
struct Slots {
    u64* at;
    u64 mask;
};

SDIM_FN Slots slots_of(const EventArgs& a, u64 block, u64 tile) {
    const u64 size = a.seen_at[2 * block + 1];
    return {a.seen + a.seen_at[2 * block] + tile * size, size - 1};
}

SDIM_FN u64 first_slot(u64 key) { return (key * 0x9E3779B97F4A7C15ull) >> 20; }

// Writes the first candidate of every source and shot to the tables. The smallest number stays, whatever the order.
SDIM_FN void sdim_event_firsts_item(const EventArgs& a, u64 item) {
    each_event(a, item, [&](const Event& e, Lane&, const i64*, u64 block, u64 tile) {
        const Slots s = slots_of(a, block, tile);
        const u64 key = e.source * a.shots + e.shot, mine = key << 32 | e.number;
        for (u64 slot = first_slot(key);; ++slot) {
            u64* at = s.at + (slot & s.mask);
            u64 old = ~u64{0};
            if (swap(at, old, mine)) break;
            if (old >> 32 == key) {
                lower(at, mine);
                break;
            }
        }
        return i64{0};
    });
}

SDIM_FN bool is_first(const EventArgs& a, const Event& e, u64 block, u64 tile) {
    const Slots s = slots_of(a, block, tile);
    const u64 key = e.source * a.shots + e.shot;
    for (u64 slot = first_slot(key);; ++slot) {
        const u64 old = load(s.at + (slot & s.mask));
        if (old >> 32 == key) return (old & 0xFFFFFFFFu) == e.number;
    }
}

// Value number `target` of the row that starts at byte `row` gets `add` more, mod q. Both are below q < 2^31.
SDIM_FN void add_value(const EventArgs& a, u64 row, u64 target, u32 add) {
    const u64 at = row + target * a.value_bytes;
    u32* word = a.rows + (at >> 2);
    const u32 shift = static_cast<u32>(at & 3) * 8, q = static_cast<u32>(a.q);
    const u32 mask = ~u32{0} >> (32 - 8 * static_cast<u32>(a.value_bytes));
    u32 old = load(word);
    for (;;) {
        u32 sum = (old >> shift & mask) + add;
        if (sum >= q) sum -= q;
        if (swap(word, old, (old & ~(mask << shift)) | sum << shift)) return;
    }
}

SDIM_FN u32 times(const EventArgs& a, u64 factor, u64 value) {
    const u64 t = factor * value;
    if (!a.nprime) return static_cast<u32>(t % a.q);
    const u64 m = (t & 0xFFFFFFFFu) * a.nprime & 0xFFFFFFFFu;
    const u64 r = (t + m * a.q) >> 32;
    return static_cast<u32>(r >= a.q ? r - a.q : r);
}

// Every other block: lists of entries, at any q.
SDIM_FN void sdim_event_lists_item(const EventArgs& a, u64 item) {
    each_event(a, item, [&](const Event& e, Lane& l, const i64* f, u64 block, u64 tile) {
        const u64 row = row_of(a, tile, e.shot);
        const i64 rank = f[kRank];
        const u64* factor = nullptr;
        if (f[kKind] == kOnce) {
            if (!f[kEvery] && !is_first(a, e, block, tile)) return i64{0};
            const i64* c = a.choices + 4 * a.choice[static_cast<u64>(f[kFirst]) + e.source];
            const u64 rest = static_cast<u64>(64 - c[kChoiceBits]), cell = e.value >> rest;
            const u64* t = a.cells + 2 * (static_cast<u64>(c[kChoiceCell]) + cell);
            const u64 pick = (e.value & ((u64{1} << rest) - 1)) < t[0] ? cell : t[1];
            factor = a.factors + c[kChoiceFactor] + pick * static_cast<u64>(c[kChoiceWidth]);
        }
        u64 x = e.value;
        i64 steps = 0;
        for (i64 r = 0; r < rank; ++r) {
            u64 by = 1;
            if (factor) {
                by = factor[r];
            } else if (f[kKind] == kLine) {
                by = 1 + high(x, a.q - 1);
            } else if (f[kKind] == kSpan) {
                if (r && r % static_cast<i64>(a.per_word) == 0) {
                    x = step(l);
                    ++steps;
                }
                by = high(x, a.q);
                x *= a.q;
            }
            if (!by) continue;
            // A line whose sources all have as many entries has no list.
            i64 from, to;
            if (f[kWidth]) {
                from = f[kEntry] + static_cast<i64>(e.source) * f[kWidth];
                to = from + f[kWidth];
            } else {
                const i64* list = a.entries + f[kRow] + static_cast<i64>(e.source) * rank + r;
                from = list[0];
                to = list[1];
            }
            for (i64 k = from; k < to; ++k) {
                const u64 v = entry_at(a, static_cast<u64>(k));
                if (a.q == 2) {
                    flip_bit(a, row, v >> kMaskBits);
                } else if (const u32 add = times(a, by, v >> 32)) {
                    add_value(a, row, v & 0xFFFFFFFFu, add);
                }
            }
        }
        return steps;
    });
}

SDIM_KERNEL(sdim_event_counts, EventArgs)
SDIM_KERNEL(sdim_event_masks, EventArgs)
SDIM_KERNEL(sdim_event_firsts, EventArgs)
SDIM_KERNEL(sdim_event_lists, EventArgs)

}  // namespace sdim_gpu
