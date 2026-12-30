// Union-find with one observable for resident rows. See docs/design/gpu.md.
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

// Odd prime fields use the same frontier and packed event index as binary
// growth. Only the charge, boundary condition and prediction differ.
struct PrimeEventsArgs {
    u64 items;
    const u8* rows;
    u64 stride, detectors, q;
    const u8* mask;
    u8* fired;
};

// The sampler stores unsigned little-endian values, including one last observable.
SDIM_FN u32 prime_value(const u8* row, u32 t, u32 q) {
    if (q <= 256) return row[t];
    if (q <= 65536) return static_cast<u32>(row[2 * t]) | (static_cast<u32>(row[2 * t + 1]) << 8);
    return static_cast<u32>(row[4 * t]) | (static_cast<u32>(row[4 * t + 1]) << 8) |
           (static_cast<u32>(row[4 * t + 2]) << 16) | (static_cast<u32>(row[4 * t + 3]) << 24);
}

SDIM_FN void sdim_prime_events_item(const PrimeEventsArgs& a, u64 item) {
    const u32 width = (static_cast<u32>(a.detectors) + 8) >> 3;
    const u32 shot = static_cast<u32>(item) / width;
    const u32 k = static_cast<u32>(item) - shot * width;
    const u32 keep = a.mask ? a.mask[k] : 255;
    u32 bits = 0;
    if (keep) {
        const u8* row = a.rows + shot * a.stride;
        SDIM_UNROLL
        for (u32 j = 0; j < 8; ++j) {
            const u32 t = 8 * k + j;
            if (t < a.detectors && prime_value(row, t, static_cast<u32>(a.q))) bits |= 1u << j;
        }
    }
    a.fired[item] = static_cast<u8>(bits & keep);
}
SDIM_KERNEL(sdim_prime_events, PrimeEventsArgs)

struct PrimeDecodeArgs {
    u64 items;
    const u8* rows;
    u64 stride, detectors;
    const u32* begin;
    const u16* adjacent;
    u64 capacity;
    u32* members;
    u16* lookup;
    u32* answer;
    u64 q;
    const u8* fired;
    const u32 *y, *z, *wall;
    u32* extra;
};

SDIM_FN u32 plus_mod(u32 x, u32 y, u32 q) {
    const u32 sum = x + y;
    return sum < q ? sum : sum - q;
}

SDIM_FN u32 times_mod(u32 x, u32 y, u32 q) {
    if (x == 0 || y == 0) return 0;
    if (y == 1) return x;
    if (y == q - 1) return q - x;
    return static_cast<u32>(static_cast<u64>(x) * y % q);
}

// For a detector t the potential is y[t] * (X + z[t]). Its value times
// the syndrome contributes to the observable. Each grown wall fixes X.
// Without a wall we can use the sum only when the coefficient of X is zero.
template <bool compact>
struct Prime {
    const PrimeDecodeArgs& a;
    u64 shot;
    u32 q;
};

// At most 4096 vertices. On small fields without offsets, encode a root's
// charge c as 8191-c in place of a parent. An unfired new root points to
// itself and has charge zero. Two bits suffice for an unset, zero or unit wall.
constexpr u32 kRootCode = 8191, kWall = kOdd, kOne = kAnswer;

template <bool compact>
SDIM_FN u32& field(const Prime<compact>& p, const Forest& f, u32 i, u32 j) {
    return p.a.extra[((f.capacity + 1) * j + i) * f.pitch + p.shot];
}

template <bool compact>
SDIM_FN bool prime_seed(const Prime<compact>& p, const Forest& f, u32 i, u32 t) {
    const u32 b = prime_value(p.a.rows + p.shot * p.a.stride, t, p.q);
    if (b >= p.q) return false;
    const u32 c = times_mod(b, p.a.y[t], p.q);
    f.member[i * f.pitch] = t | ((compact ? kRootCode - c : i) << 14) | kHalf;
    if constexpr (!compact) {
        field(p, f, i, 0) = c;
        field(p, f, i, 1) = times_mod(c, p.a.z[t], p.q);
    }
    return true;
}

template <bool compact>
SDIM_FN u32 prime_root(const Forest& f, u32 i) {
    for (;;) {
        const u32 next = parent(f.member[i * f.pitch]);
        if (next == i || (compact && next > 4096)) return i;
        i = next;
    }
}

template <bool compact>
SDIM_FN u32 charge(const Prime<compact>& p, const Forest& f, u32 i) {
    if constexpr (!compact) return field(p, f, i, 0);
    const u32 code = parent(f.member[i * f.pitch]);
    return code == i ? 0 : kRootCode - code;
}

template <bool compact>
SDIM_FN u32 wall_at(const Prime<compact>& p, const Forest& f, u32 i) {
    if constexpr (!compact) return field(p, f, i, 2);
    return f.member[i * f.pitch] >> 31;
}

template <bool compact>
SDIM_FN bool pin(const Prime<compact>& p, const Forest& f, u32 i, u32 x) {
    u32& root = f.member[i * f.pitch];
    if (root & kWall) return wall_at(p, f, i) == x;
    root |= kWall;
    if constexpr (compact) {
        if (x) root |= kOne;
    } else {
        field(p, f, i, 2) = x;
    }
    return true;
}

template <bool compact>
SDIM_FN bool prime_join(const Prime<compact>& p, const Forest& f, u32 i, u32 j, u32 k, u32 tag) {
    if (j && tag) return false;  // This internal edge violates the precomputed potentials.
    const u32 x = prime_root<compact>(f, i);
    if (!j) return pin(p, f, x, compact ? tag : p.a.wall[k]);
    const u32 y = prime_root<compact>(f, j);
    if (x == y) return true;
    const u32 a = x < y ? x : y;
    const u32 b = x < y ? y : x;
    u32& child = f.member[b * f.pitch];
    if ((child & kWall) && !pin(p, f, a, wall_at(p, f, b))) return false;
    const u32 c = plus_mod(charge(p, f, a), charge(p, f, b), p.q);
    if constexpr (compact) {
        u32& root = f.member[a * f.pitch];
        root = (root & ~kParent) | ((kRootCode - c) << 14);
    } else {
        field(p, f, a, 0) = c;
        field(p, f, a, 1) = plus_mod(field(p, f, a, 1), field(p, f, b, 1), p.q);
    }
    child = (child & ~(kParent | kOne | kWall)) | (a << 14);
    return true;
}

template <bool compact>
SDIM_FN u32 prime_answer(const Prime<compact>& p, const Forest& f) {
    u32 total = 0;
    for (u32 i = 1; i <= f.used; ++i) {
        const u32 word = f.member[i * f.pitch];
        if (parent(word) != i && !(compact && parent(word) > 4096)) continue;
        if constexpr (compact) {
            if (word & kOne) total = plus_mod(total, charge(p, f, i), p.q);
        } else {
            const u32 c = charge(p, f, i);
            if (!(word & kWall) && c) continue;  // CPU omits an unsolved cluster.
            total = plus_mod(total, field(p, f, i, 1), p.q);
            if (word & kWall) total = plus_mod(total, times_mod(c, wall_at(p, f, i), p.q), p.q);
        }
    }
    return total;
}

// Freeze all advances before joining any edge. At the first half step each
// fired vertex is its own odd root, so exactly the edges between two fired
// vertices grow fully. Visit each such edge only at its lower numbered end.
template <bool binary, bool compact = false>
SDIM_FN u32 predict(const DecodeArgs& a, u64 item, Forest& f, const Prime<compact>* p) {
    const u32 conflict = binary ? 2 : p->q;
    const u8* row = a.rows + item * a.stride;
    const u32 detectors = static_cast<u32>(a.detectors);
    const bool indexed = group_begin(f) + ((detectors + 31) >> 5) <= 2 * f.capacity;
    for (u32 start = 0; start < detectors; start += 32) {
        u32 bits = detector_word(row + (start >> 3), detectors - start);
        if (bits && indexed) f.lookup[(group_begin(f) + (start >> 5)) * f.pitch] = static_cast<u16>(f.used + 1);
        while (bits) {
            if (f.used == f.capacity) return conflict + 1;
            const u32 t = start + trailing_zeros(bits);
            const u32 i = ++f.used;
            if constexpr (binary)
                f.member[i * f.pitch] = t | (i << 14) | kOdd | kHalf;
            else if (!prime_seed(*p, f, i, t))
                return conflict;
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
                        const u32 before = f.used;
                        j = discover(f, v, (word & kFull) != 0);
                        if (!j) continue;
                        if (j > f.capacity) return conflict + 1;
                        if constexpr (!binary && !compact) {
                            if (j > before) {
                                field(*p, f, j, 0) = 0;
                                field(*p, f, j, 1) = 0;
                            }
                        }
                        const u32 other = f.member[j * f.pitch];
                        if (!(word & kFull) && !(other & kRadius)) continue;
                    }
                    // A fully processed endpoint has already visited every incident edge.
                    if (!first && (f.member[j * f.pitch] & (kFull | kChanged)) == kFull) continue;
                } else if (!(word & kFull)) {
                    continue;
                }
                if constexpr (binary) {
                    if (!join_edge(f, i, j, edge >> 15)) return conflict;
                } else {
                    if (!prime_join(*p, f, i, j, k, edge >> 15)) return conflict;
                }
            }
        }

        bool advanced = false;
        u32 total = f.member[0];
        for (u32 i = 1; i <= f.used; ++i) {
            const u32 word = f.member[i * f.pitch];
            if constexpr (binary) {
                if (parent(word) == i && !(word & kOdd)) total ^= word;
            }
            if (word & kFull) continue;
            bool active;
            if constexpr (binary) {
                u32 parity = 0;
                const u32 r = root_of(f, i, parity);
                active = r && (f.member[r * f.pitch] & kOdd);
            } else {
                const u32 r = prime_root<compact>(f, i);
                active = !(f.member[r * f.pitch] & kWall) && charge(*p, f, r) != 0;
            }
            if (active) {
                f.member[i * f.pitch] = (word + kHalf) | kChanged;
                advanced = true;
            }
        }
        if (!advanced) {
            if constexpr (binary) return (total & kAnswer) != 0;
            return prime_answer(*p, f);
        }
        if (first) {
            for (u32 k = f.capacity; k < group_begin(f); ++k) f.lookup[k * f.pitch] = 0;
            first = false;
        }
    }
}

SDIM_FN void sdim_union_find_item(const DecodeArgs& a, u64 item) {
    Forest f{a.members + item, a.lookup + item, a.items, static_cast<u32>(a.capacity), 0};
    a.answer[item] = static_cast<u8>(predict<true, false>(a, item, f, nullptr));
}
SDIM_KERNEL(sdim_union_find, DecodeArgs)

SDIM_FN void sdim_prime_growth_item(const PrimeDecodeArgs& a, u64 item) {
    Forest f{a.members + item, a.lookup + item, a.items, static_cast<u32>(a.capacity), 0};
    const DecodeArgs bits{a.items, a.fired, (a.detectors + 8) >> 3, a.detectors, a.begin, a.adjacent,
                          a.capacity, a.members, a.lookup, nullptr};
    if (a.extra) {
        const Prime<false> p{a, item, static_cast<u32>(a.q)};
        a.answer[item] = predict<false>(bits, item, f, &p);
    } else {
        const Prime<true> p{a, item, static_cast<u32>(a.q)};
        a.answer[item] = predict<false>(bits, item, f, &p);
    }
}
SDIM_KERNEL(sdim_prime_growth, PrimeDecodeArgs)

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

// One 64-bit word per 32 rows. The low half counts wrong predictions.
// A retry sets one distinct bit in the high half and contributes no error.
// Neither half can carry into the other. The CPU counts retries separately.
struct CountArgs {
    u64 items;
    const u8* rows;
    u64 stride, detectors, q;
    const u8* answer;
    u64* counts;
};

SDIM_FN void sdim_count_predictions_item(const CountArgs& a, u64 item) {
    const u32 q = static_cast<u32>(a.q);
    const u32 t = static_cast<u32>(a.detectors);
    const u8* row = a.rows + item * a.stride;
    const u32 prediction = q == 2 ? a.answer[item] : reinterpret_cast<const u32*>(a.answer)[item];
    const u32 actual = q == 2 ? (row[t >> 3] >> (t & 7)) & 1u : prime_value(row, t, q);
    if (prediction >= q || prediction != actual)
        add(&a.counts[item >> 5], prediction >= q ? static_cast<u64>(1) << (32 + (item & 31)) : 1);
}
SDIM_KERNEL(sdim_count_predictions, CountArgs)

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
