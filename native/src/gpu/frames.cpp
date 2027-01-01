// The rest of docs/design/frame-events.md for a GPU: first events of circuits, fills, and constants of the detectors. The other
// events of a circuit take the kernels of events.cpp, from the arrays that sdim/_gpu_frames.py makes.
#include "events.hpp"

namespace sdim_gpu {

// The columns of a kind of first events in EventArgs::choices. EventArgs::choice has the kind of each source, and
// EventArgs::factors the exponents (x1, z1, x2, z2) of the rows of the choice tables.
enum { kUniform, kPhase, kStars, kBits, kFirstCell, kFirstRow, kKindFields };
enum { kFillBlock = 1024 };

SDIM_FN void sdim_frame_events_item(const EventArgs& a, u64 item) {
    each_event(a, item, [&](const Event& e, Lane& l, const i64* f, u64 block, u64 tile) {
        if (!f[kEvery] && !is_first(a, e, block, tile)) return i64{0};
        const Place place = place_of(a, block, e.source);
        const i64* kind = a.choices + kKindFields * choice_of(a, f, place);
        const u64* cells = a.cells + kind[kFirstCell];
        const u64 row = row_of(a, tile, e.shot);
        const i64 list = f[kRow] + 4 * static_cast<i64>(place.source);
        i64 steps = 0;
        if (const i64 rank = kind[kUniform]) {
            i64 lead = 0;
            while (lead < rank - 1 && e.value >= cells[lead]) ++lead;
            for (; steps < rank; ++steps) {
                const u64 x = step(l);
                if (steps < lead) continue;
                if (const u64 v = steps == lead ? 1 + high(x, a.q - 1) : high(x, a.q)) add_list(a, row, list + kind[kPhase] + steps, v, place.moved);
            }
            return steps;
        }
        const u64 rest = static_cast<u64>(64 - kind[kBits]);
        u64 cell = e.value >> rest;
        if ((e.value & ((u64{1} << rest) - 1)) >= cells[2 * cell]) cell = cells[2 * cell + 1];
        const u64* exponents = a.factors + 4 * (static_cast<u64>(kind[kFirstRow]) + cell);
        for (i64 k = 0; k < 4; ++k) {
            u64 v = exponents[k];
            if (!v) continue;
            if (kind[kStars]) {
                v = 1 + high(step(l), a.q - 1);
                ++steps;
            }
            add_list(a, row, list + k, v, place.moved);
        }
        return steps;
    });
}

// EventArgs with other meanings: `blocks` has the numbers of the blocks of fills that reach a column, `number` is for each fill
// of these blocks 0 or 1 plus its row of `entries`, `first_block` the blocks of events, and `per_word` the words of a fill.
// An item is a lane of the generator of a tile and a block of fills.
SDIM_FN void sdim_frame_fills_item(const EventArgs& a, u64 item) {
    const u64 lane = item % kLanes, b = item / kLanes / a.tiles, t = item / kLanes % a.tiles;
    const u32* list = a.number + b * kFillBlock;
    Lane l = seeded(a, a.first_block + static_cast<u64>(a.blocks[b]), t, lane);
    for (u64 from = 0; from < a.shots; from += 64) {
        if (a.q == 2) {
            for (u64 fill = lane; fill < kFillBlock; fill += kLanes) {
                u64 x = step(l);
                if (!list[fill]) continue;
                for (u64 shot = from; x; ++shot, x >>= 1) {
                    if (x & 1) add_list(a, row_of(a, t, shot), list[fill] - 1, 1);
                }
            }
            continue;
        }
        for (u64 fill = 0; fill < kFillBlock; ++fill) {
            for (u64 word = lane; word < a.per_word; word += kLanes) {
                u64 x = step(l);
                if (!list[fill]) continue;
                for (u64 s = word; s < 64; s += a.per_word) {
                    const u64 v = high(x, a.q);
                    x *= a.q;
                    if (v) add_list(a, row_of(a, t, from + s), list[fill] - 1, v);
                }
            }
        }
    }
}

// Adds the last row of `entries`, number `first_block`, to every shot. An item is a shot.
SDIM_FN void sdim_frame_constants_item(const EventArgs& a, u64 item) {
    add_list(a, item * a.shot_step, static_cast<i64>(a.first_block), 1);
}

SDIM_KERNEL(sdim_frame_events, EventArgs)
SDIM_KERNEL(sdim_frame_fills, EventArgs)
SDIM_KERNEL(sdim_frame_constants, EventArgs)

}  // namespace sdim_gpu
