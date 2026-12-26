// Measurement records from relations (docs/design/measurement-records.md), for prime q. The kernels of events.cpp and
// frames.cpp write the detectors of the relations, and those here the fills and the records, all of them as columns: the
// values of a record for all shots of a piece lie together. The last kernel turns the columns into rows.
#include "events.hpp"

namespace sdim_gpu {

enum { kFillsOfBlock = 1024, kRowRecords = 32 };
// A part of the relations that comes `kTimes` times: kFrom .. kTo - 1 of those that are kept, how far the numbers of the records
// and of the relations move from one time to the next, and the number of the first relation, which is also its detector.
enum { kFrom, kTo, kTimes, kRecordStep, kRelationStep, kNumber, kPartFields };
enum : u32 { kMoves = u32{1} << 31 };       // in a term: its record moves too

// All fields have 8 bytes, as in sdim/_gpu_records.py.
struct RecordArgs {
    u64 items;
    const i64* parts;
    u64 many_parts;
    const i64* ends;            // where the terms of each relation start
    const u32* own;             // the record that a relation gives
    const u32* constants;
    const u32* terms;           // records
    const u32* factors;         // times 2^32 mod q. Not read at q = 2.
    const u32* random;          // the records that have a fill
    u64 fills;
    u8* found;                  // the columns of the detectors, and of the records
    u8* made;
    u64 column;                 // bytes of a column
    u64 groups, first_group;    // of 64 shots
    u64 start, gamma, stream;
    u64 q, nprime, value_bytes, fill_words;
    u64 records;
    u8* rows;
    u64 stride;
};

SDIM_FN u32 value_at(const RecordArgs& a, const u8* columns, u64 c, u64 shot) {
    const u8* at = columns + c * a.column;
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

// use(relation, number of the relation, its record, how far the records of the terms move), in the order of the records.
template <class Use>
SDIM_FN void each_relation(const RecordArgs& a, Use use) {
    for (u64 p = 0; p < a.many_parts; ++p) {
        const i64* part = a.parts + p * kPartFields;
        for (i64 time = 0; time < part[kTimes]; ++time) {
            const u64 moved = static_cast<u64>(time * part[kRecordStep]);
            for (i64 r = part[kFrom]; r < part[kTo]; ++r) {
                use(r, static_cast<u64>(part[kNumber] + r - part[kFrom] + time * part[kRelationStep]), a.own[r] + moved, moved);
            }
        }
    }
}

SDIM_FN u64 record_of(u32 term, u64 moved) { return (term & ~kMoves) + (term & kMoves ? moved : 0); }

// q = 2. An item is 64 shots.
SDIM_FN void sdim_record_bits_item(const RecordArgs& a, u64 item) {
    each_relation(a, [&](i64 r, u64 number, u64 own, u64 moved) {
        u64 x = reinterpret_cast<const u64*>(a.found + number * a.column)[item] ^ (u64{0} - a.constants[r]);
        for (i64 t = a.ends[r]; t < a.ends[r + 1]; ++t) {
            x ^= reinterpret_cast<const u64*>(a.made + record_of(a.terms[t], moved) * a.column)[item];
        }
        reinterpret_cast<u64*>(a.made + own * a.column)[item] = x;
    });
}

// Odd q. An item is a shot.
SDIM_FN void sdim_record_values_item(const RecordArgs& a, u64 item) {
    const u64 most = a.q << 32;
    each_relation(a, [&](i64 r, u64 number, u64 own, u64 moved) {
        u64 sum = 0;            // below 2^32 q, and a product is below q^2 < 2^31 q
        for (i64 t = a.ends[r]; t < a.ends[r + 1]; ++t) {
            sum += static_cast<u64>(a.factors[t]) * value_at(a, a.made, record_of(a.terms[t], moved), item);
            if (sum >= most) sum -= most;
        }
        // sum / 2^32 mod q. The first sum of the last line could need 65 bits, so it goes by halves.
        const u64 m = (sum & 0xFFFFFFFFu) * a.nprime & 0xFFFFFFFFu;
        u64 x = (sum >> 32) + (m * a.q >> 32) + ((sum & 0xFFFFFFFFu) != 0);
        if (x >= a.q) x -= a.q;
        x += value_at(a, a.found, number, item);
        if (x >= a.q) x -= a.q;
        x += a.constants[r];
        if (x >= a.q) x -= a.q;
        put(a, a.made + own * a.column, item, static_cast<u32>(x));
    });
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
    for (u64 r = first; r < end; ++r) put(a, a.rows + shot * a.stride, r, value_at(a, a.made, r, shot));
}

SDIM_KERNEL(sdim_record_fills, RecordArgs)
SDIM_KERNEL(sdim_record_bits, RecordArgs)
SDIM_KERNEL(sdim_record_values, RecordArgs)
SDIM_KERNEL(sdim_record_bit_rows, RecordArgs)
SDIM_KERNEL(sdim_record_value_rows, RecordArgs)

}  // namespace sdim_gpu
