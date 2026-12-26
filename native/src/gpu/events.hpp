// What the kernels of the event samplers share: the arguments, the generator, the candidates and the sums in the rows.
//
// Pair number b * tiles + t is tile t of the call and block b, so that neighbours do the same work. A work item of
// `sdim_event_counts` is a pair, and one of the other kernels is a lane of the generator of a pair.
#pragma once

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
    u64 shots;              // of a tile
    // The rows are bits at q = 2 and bytes at the others. From a shot to the next one, and from a column to the next one, the
    // place moves by this many of them. So a launch can write whole rows or whole columns.
    u64 shot_step, column_step;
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

// Args has the key and the stream.
template <class Args>
SDIM_FN Lane seeded_pair(const Args& a, u64 pair, u64 lane) {
    const u64 first = ((4 + a.stream) << 61) + 32 * pair + 4 * lane + 1;
    return {mix(a.start + first * a.gamma), mix(a.start + (first + 1) * a.gamma), mix(a.start + (first + 2) * a.gamma),
            mix(a.start + (first + 3) * a.gamma)};
}

SDIM_FN Lane seeded(const EventArgs& a, u64 block, u64 tile, u64 lane) {
    return seeded_pair(a, (a.first_tile + tile) * a.all_blocks + block, lane);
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

// Where the columns of a shot start.
SDIM_FN u64 row_of(const EventArgs& a, u64 tile, u64 shot) { return (tile * a.shots + shot) * a.shot_step; }

// Column number `bit` of the row that starts at `row`.
SDIM_FN void flip_bit(const EventArgs& a, u64 row, u64 bit) {
    const u64 at = row + bit * a.column_step;
    flip(a.rows + (at >> 5), 1u << (at & 31));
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

SDIM_FN bool is_first(const EventArgs& a, const Event& e, u64 block, u64 tile) {
    const Slots s = slots_of(a, block, tile);
    const u64 key = e.source * a.shots + e.shot;
    for (u64 slot = first_slot(key);; ++slot) {
        const u64 old = load(s.at + (slot & s.mask));
        if (old >> 32 == key) return (old & 0xFFFFFFFFu) == e.number;
    }
}

// Column number `target` of the row that starts at `row` gets `add` more, mod q. Both are below q < 2^31.
SDIM_FN void add_value(const EventArgs& a, u64 row, u64 target, u32 add) {
    const u64 at = row + target * a.column_step;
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

// Adds `by` times the entries of row `list` of a.entries to a row.
SDIM_FN void add_list(const EventArgs& a, u64 row, i64 list, u64 by) {
    for (i64 k = a.entries[list]; k < a.entries[list + 1]; ++k) {
        const u64 v = entry_at(a, static_cast<u64>(k));
        if (a.q == 2) {
            flip_bit(a, row, v >> kMaskBits);
        } else if (const u32 add = times(a, by, v >> 32)) {
            add_value(a, row, v & 0xFFFFFFFFu, add);
        }
    }
}

}  // namespace sdim_gpu
