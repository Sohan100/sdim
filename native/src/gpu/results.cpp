// What a GPU makes of the rows that lie in its memory, so that only small arrays go to the host: how often each column is not
// zero, the observables with a mark for the shots that stay, and lists of the detectors that are not zero.
//
// A row is a string of bits, and a column has `unit` of them: 1 at q = 2, and otherwise 8 for each byte of a value.
#include "device.hpp"

namespace sdim_gpu {

enum { kGroup = 1023, kPlanes = 10 };      // the rows that share one counter, which has ten bits

// All fields have 8 bytes, as in sdim/_gpu_results.py.
struct ResultArgs {
    u64 items;
    const u32* rows;
    u64 stride, first, shots;       // the bytes of a row, and the rows that count
    u64 unit;
    u64 bits;                       // of a row that the kernel looks at, from its start
    u64 skip;                       // the bits before the observables
    const u32* chosen;              // pairs of a word of the row and the bits of it that drop a shot
    u64 many_chosen;
    u8* stays;                      // for each shot
    u8* observables;                // of each shot, from a new byte on
    u32* number;                    // of the columns that are not zero, for each shot
    u64* totals;                    // for each column
    const u64* offsets;             // where the list of each shot starts
    u32* column;
    u8* value;                      // of 1, 2 or 4 bytes. None at q = 2.
};

// Word k of a row. Rows start at any byte, so this can take parts of two words of the memory.
SDIM_FN u32 row_word(const ResultArgs& a, u64 row, u64 k) {
    const u64 at = row * a.stride + 4 * k, have = 4 - (at & 3), left = a.stride - 4 * k;
    const u32 shift = static_cast<u32>(at & 3) * 8;
    u32 word = load(a.rows + (at >> 2)) >> shift;
    if (left > have && shift) word |= load(a.rows + (at >> 2) + 1) << (32 - shift);
    return left < 4 ? word & ((1u << (8 * left)) - 1) : word;
}

// One bit for each column of a word that is not zero: the highest one of its bits. Only the first a.bits of the row count.
SDIM_FN u32 not_zero(const ResultArgs& a, u32 word, u64 k) {
    const u64 left = a.bits - 32 * k;
    if (left < 32) word &= (1u << left) - 1;
    if (a.unit == 1) return word;
    const u32 top = a.unit == 8 ? 0x80808080u : a.unit == 16 ? 0x80008000u : 0x80000000u;
    return (((word & ~top) + ~top) | word) & top;
}

SDIM_FN u64 words(const ResultArgs& a) { return (a.bits + 31) / 32; }

// An item is a word of the rows and a group of shots. It counts in columns of bits, so that it adds to memory only at the end.
SDIM_FN void sdim_row_totals_item(const ResultArgs& a, u64 item) {
    const u64 k = item % words(a), from = item / words(a) * kGroup, to = from + kGroup < a.shots ? from + kGroup : a.shots;
    u32 plane[kPlanes] = {};
    for (u64 s = from; s < to; ++s) {
        u32 carry = not_zero(a, row_word(a, a.first + s, k), k);
        SDIM_UNROLL
        for (int p = 0; p < kPlanes; ++p) {
            const u32 both = plane[p] & carry;
            plane[p] ^= carry;
            carry = both;
        }
    }
    u32 any = 0;
    SDIM_UNROLL
    for (int p = 0; p < kPlanes; ++p) any |= plane[p];
    for (; any; any &= any - 1) {
        const u32 bit = trailing_zeros(any);
        u64 n = 0;
        SDIM_UNROLL
        for (int p = 0; p < kPlanes; ++p) n |= static_cast<u64>(plane[p] >> bit & 1) << p;
        add(a.totals + (32 * k + bit) / a.unit, n);
    }
}

SDIM_FN u32 row_byte(const ResultArgs& a, u64 row, u64 k) {
    const u64 at = row * a.stride + k;
    return load(a.rows + (at >> 2)) >> (8 * (at & 3)) & 255;
}

// An item is a shot. a.bits are those of the observables.
SDIM_FN void sdim_row_observables_item(const ResultArgs& a, u64 item) {
    const u64 row = a.first + item, bytes = (a.bits + 7) / 8, from = a.skip / 8;
    const u32 shift = a.skip & 7;
    u32 hit = 0;
    for (u64 i = 0; i < a.many_chosen && !hit; ++i) hit = row_word(a, row, a.chosen[2 * i]) & a.chosen[2 * i + 1];
    a.stays[item] = !hit;
    for (u64 i = 0; i < bytes; ++i) {
        u32 x = row_byte(a, row, from + i) >> shift;
        if (shift && from + i + 1 < a.stride) x |= row_byte(a, row, from + i + 1) << (8 - shift);
        if (a.bits - 8 * i < 8) x &= (1u << (a.bits - 8 * i)) - 1;
        a.observables[item * bytes + i] = static_cast<u8>(x);
    }
}

// An item is a shot in the next two kernels.
SDIM_FN void sdim_row_sizes_item(const ResultArgs& a, u64 item) {
    u32 n = 0;
    for (u64 k = 0; k < words(a); ++k) n += ones(not_zero(a, row_word(a, a.first + item, k), k));
    a.number[item] = n;
}

SDIM_FN void sdim_row_lists_item(const ResultArgs& a, u64 item) {
    u64 at = a.offsets[item];
    for (u64 k = 0; k < words(a); ++k) {
        const u32 word = row_word(a, a.first + item, k);
        for (u32 left = not_zero(a, word, k); left; left &= left - 1) {
            const u32 bit = trailing_zeros(left), lane = bit / static_cast<u32>(a.unit);
            a.column[at] = static_cast<u32>(32 * k / a.unit) + lane;
            if (a.unit == 8) a.value[at] = static_cast<u8>(word >> (8 * lane));
            if (a.unit == 16) reinterpret_cast<u16*>(a.value)[at] = static_cast<u16>(word >> (16 * lane));
            if (a.unit == 32) reinterpret_cast<u32*>(a.value)[at] = word;
            ++at;
        }
    }
}

SDIM_KERNEL(sdim_row_totals, ResultArgs)
SDIM_KERNEL(sdim_row_observables, ResultArgs)
SDIM_KERNEL(sdim_row_sizes, ResultArgs)
SDIM_KERNEL(sdim_row_lists, ResultArgs)

}  // namespace sdim_gpu
