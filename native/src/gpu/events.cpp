// The event sampler of docs/design/noise-events.md for a GPU: whole tiles of rows, as EventStream.tiles gives them.
#include "events.hpp"

namespace sdim_gpu {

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

// q = 2, sources whose entries are masks.
SDIM_FN void sdim_event_masks_item(const EventArgs& a, u64 item) {
    each_event(a, item, [&](const Event& e, Lane&, const i64* f, u64 block, u64 tile) {
        const u32 pick = f[kKind] == kFixed ? e.pick | 1 : e.pick;
        const Place place = place_of(a, block, e.source);
        const u64 first = static_cast<u64>(f[kEntry]) + place.source * static_cast<u64>(f[kWidth]), row = row_of(a, tile, e.shot);
        for (i64 k = 0; k < f[kWidth]; ++k) {
            const u64 x = entry_at(a, first + static_cast<u64>(k));
            if (0x6996u >> (static_cast<u32>(x) & pick) & 1) flip_bit(a, row, column_of(a, x >> kMaskBits, place.moved));
        }
        return i64{0};
    });
}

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

// Every other block: lists of entries, at any q.
SDIM_FN void sdim_event_lists_item(const EventArgs& a, u64 item) {
    each_event(a, item, [&](const Event& e, Lane& l, const i64* f, u64 block, u64 tile) {
        const u64 row = row_of(a, tile, e.shot);
        const Place place = place_of(a, block, e.source);
        const i64 rank = f[kRank];
        const u64* factor = nullptr;
        if (f[kKind] == kOnce) {
            if (!f[kEvery] && !is_first(a, e, block, tile)) return i64{0};
            const i64* c = a.choices + 4 * choice_of(a, f, place);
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
                from = f[kEntry] + static_cast<i64>(place.source) * f[kWidth];
                to = from + f[kWidth];
            } else {
                const i64* list = a.entries + f[kRow] + static_cast<i64>(place.source) * rank + r;
                from = list[0];
                to = list[1];
            }
            for (i64 k = from; k < to; ++k) {
                const u64 v = entry_at(a, static_cast<u64>(k));
                if (a.q == 2) {
                    flip_bit(a, row, column_of(a, v >> kMaskBits, place.moved));
                } else if (const u32 add = times(a, by, v >> 32)) {
                    add_value(a, row, column_of(a, v & 0xFFFFFFFFu, place.moved), add);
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
