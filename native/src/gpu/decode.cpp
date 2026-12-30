// Binary union-find with one observable, for packed detector rows. See docs/design/gpu.md.
#include "device.hpp"

namespace sdim_gpu {

struct DecodeArgs {
    u64 items;
    const u8* rows;
    u64 stride, detectors;
    const u32* begin;
    const u16* adjacent;
    u64 capacity;
    u32* members;
    u16* lookup;
    u8* answer;
};

// A member stores its detector number, parent and potential relative to its parent. A root
// stores the XOR of its syndrome and the XOR of potentials of its fired vertices in its frame.
// Slot zero is the boundary, which is never active. The parent of a root is the root itself.
// Bit 31 holds an answer on a root and the potential to its parent on every other member.
enum : u32 {
    kDetector = 0x3fff, kParent = 0x1fff << 14, kOdd = 1u << 27, kAnswer = 1u << 31,
    kHalf = 1u << 28, kFull = 1u << 29, kRadius = kHalf | kFull, kChanged = 1u << 30,
};

// Each work item owns one column of the two scratch arrays.
struct Forest {
    u32* member;
    u16* lookup;
    u64 pitch;
    u32 capacity;
    u32 used;
};

SDIM_FN u32 parent(u32 word) { return (word & kParent) >> 14; }

// The original fired vertices occupy slots 1..fired in detector order. The second
// half of lookup stores an occupancy bitmap followed by the first slot of each
// nonempty group of 32 detector bits. A small caller-specified capacity can
// leave no room for the directory. The ordered member list suffices then.
SDIM_FN u32 group_begin(const Forest& f) { return f.capacity + ((f.capacity + 15) >> 4); }

SDIM_FN u32 fired_slot(const Forest& f, u32 fired, const u8* row, u32 t, u32 byte, bool indexed) {
    if (!indexed) {
        u32 lo = 1, hi = fired;
        while (lo < hi) {
            const u32 mid = (lo + hi) >> 1;
            if ((f.member[mid * f.pitch] & kDetector) < t)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }
    // Only read bytes strictly before this detector's byte, including in a short last group.
    const u32 k = t >> 3;
    u32 previous = byte & ((1u << (t & 7)) - 1);
    if (k & 1) previous |= static_cast<u32>(row[k - 1]) << 8;
    if (k & 2) {
        previous |= static_cast<u32>(row[k & ~3u]) << 16;
        previous |= static_cast<u32>(row[(k & ~3u) + 1]) << 24;
    }
    return f.lookup[(group_begin(f) + (t >> 5)) * f.pitch] + ones(previous);
}

// Newly discovered vertices alone use the hash table. At least one original
// detector fired, so at least one of its capacity slots must always be free.
// Only the occupancy words need clearing, and only after the first half step.
SDIM_FN u32 discover(Forest& f, u32 t, bool grow) {
    u32 h = t & (f.capacity - 1);
    for (;;) {
        u16& occupied = f.lookup[(f.capacity + (h >> 4)) * f.pitch];
        const u32 bit = 1u << (h & 15);
        if (!(occupied & bit)) {
            if (!grow) return 0;
            if (f.used == f.capacity) return f.capacity + 1;
            const u32 i = ++f.used;
            f.member[i * f.pitch] = t | (i << 14);
            f.lookup[h * f.pitch] = static_cast<u16>(i);
            occupied = static_cast<u16>(occupied | bit);
            return i;
        }
        const u32 i = f.lookup[h * f.pitch];
        if ((f.member[i * f.pitch] & kDetector) == t) return i;
        h = (h + 1) & (f.capacity - 1);
    }
}

// The base of a row may be unaligned. Do not read the observable or padding.
SDIM_FN u32 detector_word(const u8* row, u32 left) {
    u32 word = row[0];
    if (left > 8) word |= static_cast<u32>(row[1]) << 8;
    if (left > 16) word |= static_cast<u32>(row[2]) << 16;
    if (left > 24) word |= static_cast<u32>(row[3]) << 24;
    return left < 32 ? word & ((1u << left) - 1) : word;
}

// Links always point to a smaller index. Carry the XOR along the path to the root.
SDIM_FN u32 root_of(const Forest& f, u32 i, u32& parity) {
    for (;;) {
        const u32 word = f.member[i * f.pitch];
        if (parent(word) == i) return i;
        parity ^= word >> 31;
        i = parent(word);
    }
}

SDIM_FN bool join_edge(const Forest& f, u32 i, u32 j, u32 parity) {
    const u32 x = root_of(f, i, parity);
    const u32 y = root_of(f, j, parity);
    if (x == y) return parity == 0;
    const u32 a = x < y ? x : y;
    const u32 b = x < y ? y : x;
    const u32 child = f.member[b * f.pitch];
    // Moving a component changes its contribution only if it has odd charge.
    u32 change = child & (kOdd | kAnswer);
    if (parity && (child & kOdd)) change ^= kAnswer;
    f.member[a * f.pitch] ^= change;
    f.member[b * f.pitch] = (child & ~(kParent | kAnswer)) | (a << 14) | (parity << 31);
    return true;
}

// Freeze all advances before joining any edge. At the first half step each
// fired vertex is its own odd root, so exactly the edges between two fired
// vertices grow fully. Visit each such edge only at its lower numbered end.
SDIM_FN u8 predict(const DecodeArgs& a, u64 item, Forest& f) {
    const u8* row = a.rows + item * a.stride;
    const u32 detectors = static_cast<u32>(a.detectors);
    const bool indexed = group_begin(f) + ((detectors + 31) >> 5) <= 2 * f.capacity;
    for (u32 start = 0; start < detectors; start += 32) {
        u32 bits = detector_word(row + (start >> 3), detectors - start);
        if (bits && indexed) f.lookup[(group_begin(f) + (start >> 5)) * f.pitch] = static_cast<u16>(f.used + 1);
        while (bits) {
            if (f.used == f.capacity) return 3;
            const u32 t = start + trailing_zeros(bits);
            const u32 i = ++f.used;
            f.member[i * f.pitch] = t | (i << 14) | kOdd | kHalf;
            bits &= bits - 1;
        }
    }
    if (!f.used) return 0;
    const u32 fired = f.used;
    f.member[0] = 0;
    bool first = true;
    for (;;) {
        const u32 count = f.used;
        for (u32 i = 1; i <= count; ++i) {
            const u32 word = f.member[i * f.pitch];
            if (!first) {
                if (!(word & kChanged)) continue;
                f.member[i * f.pitch] = word ^ kChanged;
            }
            const u32 t = word & kDetector;
            const u32 end = a.begin[t + 1];
            for (u32 k = a.begin[t]; k < end; ++k) {
                const u32 edge = a.adjacent[k];
                const u32 next = edge & 0x7fff;
                if (first && next <= t + 1) continue;
                u32 j = 0;
                if (next) {
                    const u32 v = next - 1;
                    const u32 byte = row[v >> 3];
                    if ((byte >> (v & 7)) & 1) {
                        if (!first && i <= fired) continue;  // already joined in the first half step
                        j = fired_slot(f, fired, row, v, byte, indexed);
                    } else {
                        if (first) continue;
                        j = discover(f, v, (word & kFull) != 0);
                        if (!j) continue;
                        if (j > f.capacity) return 3;
                        const u32 other = f.member[j * f.pitch];
                        if (!(word & kFull) && !(other & kRadius)) continue;
                    }
                    // A fully processed endpoint has already visited every incident edge.
                    if (!first && (f.member[j * f.pitch] & (kFull | kChanged)) == kFull) continue;
                } else if (!(word & kFull)) {
                    continue;
                }
                if (!join_edge(f, i, j, edge >> 15)) return 2;
            }
        }

        bool advanced = false;
        u32 total = f.member[0];
        for (u32 i = 1; i <= f.used; ++i) {
            const u32 word = f.member[i * f.pitch];
            if (parent(word) == i && !(word & kOdd)) total ^= word;
            if (word & kFull) continue;
            u32 parity = 0;
            const u32 r = root_of(f, i, parity);
            if (r && (f.member[r * f.pitch] & kOdd)) {
                f.member[i * f.pitch] = (word + kHalf) | kChanged;
                advanced = true;
            }
        }
        if (!advanced) return static_cast<u8>((total & kAnswer) != 0);
        if (first) {
            for (u32 k = f.capacity; k < group_begin(f); ++k) f.lookup[k * f.pitch] = 0;
            first = false;
        }
    }
}

SDIM_FN void sdim_union_find_item(const DecodeArgs& a, u64 item) {
    Forest f{a.members + item, a.lookup + item, a.items, static_cast<u32>(a.capacity), 0};
    a.answer[item] = predict(a, item, f);
}
SDIM_KERNEL(sdim_union_find, DecodeArgs)

// Growth never crosses components other than through a boundary, where it stops.
// Ignore components without an observable edge. Keep the original rows for host retries.
struct SelectArgs {
    u64 items;
    const u8* rows;
    u64 stride;
    const u8* mask;
    u8* packed;
};

SDIM_FN void sdim_select_rows_item(const SelectArgs& a, u64 item) {
    const u32 i = static_cast<u32>(item);
    a.packed[i] = a.rows[i] & a.mask[i % static_cast<u32>(a.stride)];
}
SDIM_KERNEL(sdim_select_rows, SelectArgs)

// Copy just the flagged rows for the exact CPU decoder.
struct GatherArgs {
    u64 items;
    const u8* rows;
    u64 stride;
    const u32* index;
    u8* packed;
};

SDIM_FN void sdim_gather_rows_item(const GatherArgs& a, u64 item) {
    const u32 stride = static_cast<u32>(a.stride);
    const u32 row = static_cast<u32>(item) / stride;
    const u32 column = static_cast<u32>(item) - row * stride;
    a.packed[item] = a.rows[a.index[row] * a.stride + column];
}
SDIM_KERNEL(sdim_gather_rows, GatherArgs)

}  // namespace sdim_gpu
