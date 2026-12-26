// Measurement records from relations (docs/design/measurement-records.md), for prime q. The kernels of events.cpp and
// frames.cpp write what the noise adds to each record that a relation gives. Those here write the fills to the random records and
// then add the terms of the relations. All of that is in columns: the values of a record for all shots of a piece lie together.
// The last kernel turns the columns into rows.
//
// The relations are sorted by levels. One of level k reads records of lower levels only, so a launch takes a whole level.
#include "events.hpp"

namespace sdim_gpu {

enum { kFillsOfBlock = 1024, kRowRecords = 32, kValueShots = 16 };
// A part of the sorted relations: its first one, the number of that one among those that are kept, the relations of a round, and
// how far the records move from a round to the next.
enum { kFrom, kKept, kRound, kStep, kPartFields };
enum : u32 { kMoves = u32{1} << 31 };       // in a term: its record moves too

// All fields have 8 bytes, as in sdim/_gpu_records.py.
struct RecordArgs {
    u64 items;
    const i64* parts;
    u64 many_parts;
    u64 first;                  // relation of this launch
    const i64* ends;            // where the terms of each relation start. This and the next four have the kept ones only.
    const u32* own;             // the record that a relation gives
    const u32* constants;
    const u32* terms;           // records
    const u32* factors;         // times 2^32 mod q. Not read at q = 2.
    const u32* random;          // the records that have a fill. For the fills of frames see sdim_record_frame_fills.
    u64 fills;
    u8* made;                   // the columns of the records
    u64 column;                 // bytes of a column
    u64 groups, first_group;    // of 64 shots
    u64 start, gamma, stream;
    u64 q, nprime, value_bytes, fill_words;
    u64 records;
    u8* rows;
    u64 stride;
    // Only for the fills of frames: the numbers of their blocks in a tile, the pairs of a tile, its groups, and the first tile.
    const i64* fill_blocks;
    u64 tile_pairs, tile_groups, first_tile;
};

SDIM_FN u32 value_of(const RecordArgs& a, const u8* at, u64 shot) {
    if (a.value_bytes == 1) return at[shot];
    if (a.value_bytes == 2) return reinterpret_cast<const u16*>(at)[shot];
    return reinterpret_cast<const u32*>(at)[shot];
}

SDIM_FN void put(const RecordArgs& a, u8* at, u64 i, u32 value) {
    if (a.value_bytes == 1) {
        at[i] = static_cast<u8>(value);
    } else if (a.value_bytes == 2) {
        reinterpret_cast<u16*>(at)[i] = static_cast<u16>(value);
    } else {
        reinterpret_cast<u32*>(at)[i] = value;
    }
}

// An item is a lane of the generator of 64 shots and a block of fills.
SDIM_FN void sdim_record_fills_item(const RecordArgs& a, u64 item) {
    const u64 lane = item % kLanes, g = item / kLanes % a.groups, b = item / kLanes / a.groups;
    const u64 blocks = (a.fills + kFillsOfBlock - 1) / kFillsOfBlock, first = b * kFillsOfBlock;
    const u64 n = a.fills - first < kFillsOfBlock ? a.fills - first : u64{kFillsOfBlock};
    Lane l = seeded_pair(a, (a.first_group + g) * blocks + b, lane);
    for (u64 at = lane; at < n * a.fill_words; at += kLanes) {
        u64 x = step(l);
        u8* column = a.made + a.random[first + at / a.fill_words] * a.column;
        if (a.q == 2) {
            reinterpret_cast<u64*>(column)[g] = x;
            continue;
        }
        for (u64 s = at % a.fill_words; s < 64; s += a.fill_words) {
            put(a, column, 64 * g + s, static_cast<u32>(high(x, a.q)));
            x *= a.q;
        }
    }
}

// The fills of frames, which a tile draws one group of 64 shots after the other. An item is a lane of the generator of a tile and
// a block of 1024 fills. Each of these has 0 in `random`, or 1 plus the column that it goes to.
SDIM_FN void sdim_record_frame_fills_item(const RecordArgs& a, u64 item) {
    const u64 tiles = a.groups / a.tile_groups, lane = item % kLanes, b = item / kLanes / tiles, t = item / kLanes % tiles;
    const u32* to = a.random + b * kFillsOfBlock;
    Lane l = seeded_pair(a, (a.first_tile + t) * a.tile_pairs + static_cast<u64>(a.fill_blocks[b]), lane);
    for (u64 g = t * a.tile_groups; g < (t + 1) * a.tile_groups; ++g) {
        if (a.q == 2) {
            for (u64 fill = lane; fill < kFillsOfBlock; fill += kLanes) {
                const u64 x = step(l);
                if (to[fill]) reinterpret_cast<u64*>(a.made + (to[fill] - 1) * a.column)[g] = x;
            }
            continue;
        }
        for (u64 fill = 0; fill < kFillsOfBlock; ++fill) {
            for (u64 word = lane; word < a.fill_words; word += kLanes) {
                u64 x = step(l);
                if (!to[fill]) continue;
                for (u64 s = word; s < 64; s += a.fill_words) {
                    put(a, a.made + (to[fill] - 1) * a.column, 64 * g + s, static_cast<u32>(high(x, a.q)));
                    x *= a.q;
                }
            }
        }
    }
}

// A kept relation, and how far the records are from its own.
struct Relation {
    u64 kept, moved;
};

SDIM_FN Relation relation_of(const RecordArgs& a, u64 number) {
    u64 lo = 0, hi = a.many_parts;
    while (hi - lo > 1) {
        const u64 mid = (lo + hi) / 2;
        (static_cast<u64>(a.parts[kPartFields * mid + kFrom]) <= number ? lo : hi) = mid;
    }
    const i64* part = a.parts + kPartFields * lo;
    const u32 from = static_cast<u32>(number - static_cast<u64>(part[kFrom])), size = static_cast<u32>(part[kRound]);
    const u32 round = from / size;
    return {static_cast<u64>(part[kKept]) + (from - round * size), round * static_cast<u64>(part[kStep])};
}

SDIM_FN u64 record_of(u32 term, u64 moved) { return (term & ~kMoves) + (term & kMoves ? moved : 0); }

// q = 2. An item is 64 shots of a relation.
SDIM_FN void sdim_record_bits_item(const RecordArgs& a, u64 item) {
    const u64 g = item % a.groups;
    const Relation r = relation_of(a, a.first + item / a.groups);
    u64* own = reinterpret_cast<u64*>(a.made + (a.own[r.kept] + r.moved) * a.column) + g;
    u64 x = *own ^ (u64{0} - a.constants[r.kept]);
    for (i64 t = a.ends[r.kept]; t < a.ends[r.kept + 1]; ++t) {
        x ^= reinterpret_cast<const u64*>(a.made + record_of(a.terms[t], r.moved) * a.column)[g];
    }
    *own = x;
}

// Odd q. An item is kValueShots shots of a relation.
SDIM_FN void sdim_record_values_item(const RecordArgs& a, u64 item) {
    const u64 most = a.q << 32, many = 64 / kValueShots * a.groups, shot = item % many * kValueShots;
    const Relation r = relation_of(a, a.first + item / many);
    u64 sum[kValueShots];       // each below 2^32 q, and a product is below q^2 < 2^31 q
    SDIM_UNROLL
    for (u32 i = 0; i < kValueShots; ++i) sum[i] = 0;
    for (i64 t = a.ends[r.kept]; t < a.ends[r.kept + 1]; ++t) {
        const u8* column = a.made + record_of(a.terms[t], r.moved) * a.column;
        const u64 factor = a.factors[t];
        SDIM_UNROLL
        for (u32 i = 0; i < kValueShots; ++i) {
            sum[i] += factor * value_of(a, column, shot + i);
            if (sum[i] >= most) sum[i] -= most;
        }
    }
    u8* own = a.made + (a.own[r.kept] + r.moved) * a.column;
    const u32 constant = a.constants[r.kept];
    SDIM_UNROLL
    for (u32 i = 0; i < kValueShots; ++i) {
        // sum / 2^32 mod q, with the two halves of the sum apart since the whole one could need 65 bits.
        const u32 low = static_cast<u32>(sum[i]), m = low * static_cast<u32>(a.nprime);
        u64 x = (sum[i] >> 32) + (u64{m} * a.q >> 32) + (low != 0);
        if (x >= a.q) x -= a.q;
        x += value_of(a, own, shot + i);
        if (x >= a.q) x -= a.q;
        x += constant;
        if (x >= a.q) x -= a.q;
        put(a, own, shot + i, static_cast<u32>(x));
    }
}

// Swaps bits i + J of word k with bits i of word k + J.
template <u32 J>
SDIM_FN void swap_bits(u32* x, u32 mask) {
    SDIM_UNROLL
    for (u32 i = 0; i < 16; ++i) {
        const u32 k = (i & ~(J - 1)) << 1 | (i & (J - 1));
        const u32 t = (x[k] >> J ^ x[k + J]) & mask;
        x[k + J] ^= t;
        x[k] ^= t << J;
    }
}

// q = 2. An item is 32 shots and 32 records.
SDIM_FN void sdim_record_bit_rows_item(const RecordArgs& a, u64 item) {
    const u64 many = 2 * a.groups, from = item % many, first = item / many * 32;
    u32 x[32];
    SDIM_UNROLL
    for (u32 i = 0; i < 32; ++i) {
        x[i] = first + i < a.records ? reinterpret_cast<const u32*>(a.made + (first + i) * a.column)[from] : 0;
    }
    swap_bits<16>(x, 0x0000FFFFu);
    swap_bits<8>(x, 0x00FF00FFu);
    swap_bits<4>(x, 0x0F0F0F0Fu);
    swap_bits<2>(x, 0x33333333u);
    swap_bits<1>(x, 0x55555555u);
    // Rows start at any byte.
    const u64 bytes = a.stride - first / 8;
    SDIM_UNROLL
    for (u32 i = 0; i < 32; ++i) {
        u8* row = a.rows + (32 * from + i) * a.stride + first / 8;
        SDIM_UNROLL
        for (u32 k = 0; k < 4; ++k) {
            if (k < bytes) row[k] = static_cast<u8>(x[i] >> (8 * k));
        }
    }
}

// Odd q. An item is a shot and up to kRowRecords records.
SDIM_FN void sdim_record_value_rows_item(const RecordArgs& a, u64 item) {
    const u64 many = 64 * a.groups, shot = item % many, first = item / many * kRowRecords;
    const u64 end = first + kRowRecords < a.records ? first + kRowRecords : a.records;
    for (u64 r = first; r < end; ++r) put(a, a.rows + shot * a.stride, r, value_of(a, a.made + r * a.column, shot));
}

SDIM_KERNEL(sdim_record_fills, RecordArgs)
SDIM_KERNEL(sdim_record_frame_fills, RecordArgs)
SDIM_KERNEL(sdim_record_bits, RecordArgs)
SDIM_KERNEL(sdim_record_values, RecordArgs)
SDIM_KERNEL(sdim_record_bit_rows, RecordArgs)
SDIM_KERNEL(sdim_record_value_rows, RecordArgs)

}  // namespace sdim_gpu
