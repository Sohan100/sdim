// Sampling xDEM and qxDEM files on a GPU. docs/design/gpu.md describes the two streams.
// The rows of a file are bits. The rows of a qxDEM are residues, also at q = 2.
#include "device.hpp"

namespace sdim_gpu {

enum : u64 { kBlock = 256 };  // the shots of one random stream
constexpr u64 kNone = ~u64{0};

SDIM_FN u64 low(u64 x) {
    return __builtin_popcountll((x & (~x + 1)) - 1);
}

SDIM_FN u64 pivot(const u64* row, u64 words) {
    for (u64 w = 0; w < words; ++w)
        if (row[w]) return 64 * w + low(row[w]);
    return kNone;
}

SDIM_FN u64 bit(u64 i) { return u64{1} << (i & 63); }

SDIM_FN void toggle(u64* dst, const u64* src, u64 words) {
    for (u64 w = 0; w < words; ++w) dst[w] ^= src[w];
}

// Reduced echelon form over GF(2) in increasing pivot order. A row may carry extra
// words to the right of its columns. All row operations apply to those words too.
SDIM_FN u64 reduce(u64* rows, u64 n, u64 words, u64 stride) {
    for (u64 k = 0; k < n; ++k) {
        u64 first = kNone;
        u64* chosen = nullptr;
        for (u64 i = k; i < n; ++i) {
            u64* row = rows + i * stride;
            const u64 p = pivot(row, words);
            if (p < first) {
                first = p;
                chosen = row;
            }
        }
        if (first == kNone) return k;
        u64* next = rows + k * stride;
        if (chosen != next) {
            for (u64 w = 0; w < stride; ++w) {
                const u64 t = next[w];
                next[w] = chosen[w];
                chosen[w] = t;
            }
        }
        for (u64 i = 0; i < n; ++i) {
            u64* row = rows + i * stride;
            if (i != k && (row[first >> 6] & bit(first))) toggle(row, next, stride);
        }
    }
    return n;
}

// If K has the gauges of the odd terms as its rows, eliminate [K.T K | K.T].
// The rows with zero left part give a basis of im(K) intersect ker(K.T) after
// reduction. A pivot is flipped for half the weight of its row mod 2. This
// gives the same solution as _half_weight even if the first basis differs.
struct Radical {
    u64* matrix;
    u64 gauges, left, right;

    [[gnu::always_inline]] u64* row(u64 g) const { return matrix + g * (left + right); }

    [[gnu::always_inline]] u64 solve() const {
        const u64 rank = reduce(matrix, gauges, left, left + right);
        // Pack the right halves of the remaining rows in the front of the same memory.
        for (u64 j = 0; j < gauges - rank; ++j) {
            const u64* from = row(rank + j) + left;
            for (u64 w = 0; w < right; ++w) matrix[j * right + w] = from[w];
        }
        return reduce(matrix, gauges - rank, right, right);
    }

    [[gnu::always_inline]] u64 correction(u64 i) const {
        const u64* r = matrix + i * right;
        u32 weight = 0;
        for (u64 w = 0; w < right; ++w) weight += __builtin_popcountll(r[w]);
        return weight & 2 ? pivot(r, right) : kNone;
    }
};

// The line tables of XdemModel._kernel_tables. The lines of each shot occur in file order.
struct XdemArgs {
    u64 items, shots, words, axes, gauges, stride, first;
    const u64 *t_ptr, *t_idx, *e_ptr, *e_axis, *e_val, *x_ptr, *x_axis, *img, *gauge, *sign;
    const u64 *cuts, *lines, *states, *prefix;
    u64 *scratch, *rows;
};

// Per shot, zeroed before this launch: rank, one byte per axis, the coin
// matrix and the augmented Gram matrix. Only rank and the coins live on.
SDIM_FN u64* coins_of(const XdemArgs& a, u64 shot) {
    return a.scratch + shot * a.stride + 1 + (a.axes + 7) / 8;
}

SDIM_FN void sdim_xdem_file_item(const XdemArgs& a, u64 shot) {
    u64* row = a.rows + shot * a.words;
    u64* data = a.scratch + shot * a.stride;
    u8* state = reinterpret_cast<u8*>(data + 1);
    for (u64 j = a.cuts[shot]; j < a.cuts[shot + 1]; ++j) {
        const u64 line = a.lines[j];
        for (u64 i = a.t_ptr[line]; i < a.t_ptr[line + 1]; ++i) {
            const u64 t = a.t_idx[i];
            row[t >> 6] ^= bit(t);
        }
        if (!a.axes) continue;
        // Bits 0,1 are the exponent mod 4. Bit 2 is the X frame, which changes the sign of later exponents.
        for (u64 i = a.e_ptr[line]; i < a.e_ptr[line + 1]; ++i) {
            u8& s = state[a.e_axis[i]];
            const u64 e = a.e_val[i];
            s = static_cast<u8>((s & 4) | ((s + (s & 4 ? 4 - e : e)) & 3));
        }
        for (u64 i = a.x_ptr[line]; i < a.x_ptr[line + 1]; ++i) state[a.x_axis[i]] ^= 4;
    }
    if (!a.axes) return;
    u64* coins = coins_of(a, shot);
    const u64 left = (a.gauges + 63) / 64;
    const Radical radical{coins + a.gauges * a.words, a.gauges, left, (a.axes + 63) / 64};
    bool touched = false;
    for (u64 i = 0; i < a.axes; ++i) {
        const u64 e = state[i] & 3;
        if (!e) continue;
        const u64* image = a.img + i * a.words;
        if (pivot(image, a.words) == kNone) continue;
        if (e == 2 || (((4 - e) >> 1) ^ a.sign[i]) & 1) toggle(row, image, a.words);
        if (e == 2) continue;
        const u64* gauge = a.gauge + i * left;
        for (u64 w = 0; w < left; ++w) {
            for (u64 x = gauge[w]; x; x &= x - 1) {
                const u64 g = 64 * w + low(x);
                toggle(coins + g * a.words, image, a.words);
                toggle(radical.row(g), gauge, left);
                radical.row(g)[left + (i >> 6)] ^= bit(i);
                touched = true;
            }
        }
    }
    if (!touched) return;
    const u64 n = radical.solve();
    for (u64 j = 0; j < n; ++j) {
        const u64 i = radical.correction(j);
        if (i != kNone) toggle(row, a.img + i * a.words, a.words);
    }
    *data = reduce(coins, a.gauges, a.words, a.words);
}
SDIM_KERNEL(sdim_xdem_file, XdemArgs)

// Packed detector-only lines. Each firing belongs to one lane of its
// source. The device allocation ends on a whole u32, but the row need not.
// Even adjacent shots can share a word, so all updates use atomic XOR.
struct PackedLineArgs {
    u64 items, sources, lane_bits, detectors;
    const u64 *t_ptr, *t_idx, *first, *hits;
    u32* rows;
};

struct PackedReadoutArgs {
    u64 items, sources, lane_bits, detectors, observables;
    const u64 *t_ptr, *t_idx, *first, *hits;
    u32* rows;
};

// Observable rows begin right after the final detector byte. The two
// regions can share one word, so even their boundary uses atomic XOR.
template <class Args>
SDIM_FN void packed_lines(const Args& a, u64 item, u64 obs_bits) {
    const u64 lanes = u64{1} << a.lane_bits;
    const u64 row_bits = (a.detectors + 7) & ~u64{7};
    for (u64 pair = item; pair < a.sources * lanes; pair += a.items) {
        const u64 line = pair >> a.lane_bits;
        const u64 lane = pair & (lanes - 1);
        for (u64 j = a.first[line] + lane; j < a.first[line + 1]; j += lanes) {
            const u64 shot = a.hits[j];
            const u64 start = shot * row_bits;
            for (u64 i = a.t_ptr[line]; i < a.t_ptr[line + 1]; ++i) {
                const u64 t = a.t_idx[i];
                const u64 offset = obs_bits && t >= a.detectors
                    ? a.items * row_bits + shot * obs_bits + (t - a.detectors) : start + t;
                flip(a.rows + (offset >> 5), u32{1} << (offset & 31));
            }
        }
    }
}
SDIM_FN void sdim_xdem_packed_lines_item(const PackedLineArgs& a, u64 item) {
    packed_lines(a, item, 0);
}
SDIM_KERNEL(sdim_xdem_packed_lines, PackedLineArgs)

SDIM_FN void sdim_xdem_packed_readout_item(const PackedReadoutArgs& a, u64 item) {
    packed_lines(a, item, (a.observables + 7) & ~u64{7});
}
SDIM_KERNEL(sdim_xdem_packed_readout, PackedReadoutArgs)

// PCG64 of one block. NumPy consumes the high bit of each byte, low byte first.
// Ordinary seeds share one pool across the entire call.
struct Pcg {
    u64 lo, hi, inc_lo, inc_hi;

    [[gnu::always_inline]] void advance() {
        constexpr u64 a = 0x4385df649fccf645ULL, b = 0x2360ed051fc65da4ULL;
        const u64 t = lo * a + inc_lo;
        hi = hi * a + lo * b + static_cast<u64>((static_cast<unsigned __int128>(lo) * a) >> 64) + inc_hi + (t < inc_lo);
        lo = t;
    }

    [[gnu::always_inline]] u64 next() {
        advance();
        const u64 x = hi ^ lo, shift = hi >> 58;
        return (x >> shift) | (x << ((64 - shift) & 63));
    }
};

SDIM_FN Pcg coin_stream(const XdemArgs& a, u64 block) {
    if (!a.prefix) {
        const u64* state = a.states + 4 * block;
        return {state[0], state[1], state[2], state[3]};
    }
    // SeedSequence already mixed four entropy words, twelve cross-mixes and
    // four mixes of key 1. Complete key (1, block) as in xdem_coins.hpp.
    u32 h = 0x43b0d7e5u, pool[4];
    for (u32 i = 0; i < 20; ++i) h *= 0x931e8875u;
    SDIM_UNROLL
    for (u32 i = 0; i < 4; ++i) {
        u32 v = static_cast<u32>(a.first + block) ^ h;
        h *= 0x931e8875u;
        v *= h;
        const u32 r = 0xca01f9ddu * static_cast<u32>(a.prefix[i]) - 0x4973f715u * (v ^ (v >> 16));
        pool[i] = r ^ (r >> 16);
    }
    h = 0x8b51f9ddu;
    u64 seed[4] = {};
    SDIM_UNROLL
    for (u32 i = 0; i < 8; ++i) {
        u32 v = pool[i % 4] ^ h;
        h *= 0x58f38dedu;
        v *= h;
        seed[i / 2] |= static_cast<u64>(v ^ (v >> 16)) << (32 * (i % 2));
    }
    const u64 inc_lo = (seed[3] << 1) | 1, inc_hi = (seed[2] << 1) | (seed[3] >> 63);
    const u64 lo = seed[1] + inc_lo;
    Pcg rng{lo, seed[0] + inc_hi + (lo < inc_lo), inc_lo, inc_hi};
    rng.advance();
    return rng;
}

SDIM_FN void sdim_xdem_coins_item(const XdemArgs& a, u64 block) {
    Pcg rng = coin_stream(a, block);
    u64 random = 0;
    u32 held = 0;
    const u64 end = (block + 1) * kBlock;
    for (u64 shot = block * kBlock; shot < end && shot < a.shots; ++shot) {
        u64* row = a.rows + shot * a.words;
        const u64 rank = a.scratch[shot * a.stride];
        for (u64 j = 0; j < rank; ++j) {
            if (!held) {
                random = rng.next();
                held = 8;
            }
            const u64* coin = coins_of(a, shot) + j * a.words;
            const u64 p = pivot(coin, a.words);
            if (((row[p >> 6] >> (p & 63)) ^ (random >> 7)) & 1) toggle(row, coin, a.words);
            random >>= 8;
            --held;
        }
    }
}
SDIM_KERNEL(sdim_xdem_coins, XdemArgs)

// For qxDEM, the stream of MagicSampler is a walk of faults, with a gauge draw
// at its first use in a shot. The next shot starts where this one left off.
struct QxdemArgs {
    u64 items, shots, width, axes, gauges, stride, q, nprime, lam, thresh;
    u64 bins, fixed;
    const u64 *bin_ptr, *offset, *thin, *skip_ptr, *cuts, *always, *pack;
    const u64 *tables, *keep, *alias, *values;
    const u64 *ch_end, *run_of, *run_end, *prefix, *live, *phase;
    const u64 *img_ptr, *img_tgt, *img_val, *kap_ptr, *kap_col, *kap_val;
    const u64* states;
    u64* scratch;
    u32* rows;
};

struct Xoshiro {
    u64 x, y, z, w;

    [[gnu::always_inline]] u64 next() {
        const u64 t = y * 5;
        const u64 result = ((t << 7) | (t >> 57)) * 9;
        const u64 v = y << 17;
        z ^= x;
        w ^= y;
        y ^= z;
        x ^= w;
        z ^= v;
        w = (w << 45) | (w >> 19);
        return result;
    }

    // The high half of a fresh random word on each attempt.
    [[gnu::always_inline]] u64 bounded(u64 n, u64 thresh) {
        u64 t;
        do {
            t = (next() >> 32) * n;
        } while (static_cast<u32>(t) < thresh);
        return t >> 32;
    }
};

// The first k with skip <= k, capped beyond the last possible candidate.
// The high 53 bits are exactly those of dem._open_unit before rounding.
SDIM_FN u64 skip(const QxdemArgs& a, u64 b, u64 word) {
    const u64 first = a.skip_ptr[b];
    u64 lo = first, hi = a.skip_ptr[b + 1];
    while (lo < hi) {
        const u64 mid = (lo + hi) >> 1;
        if ((word >> 11) >= a.cuts[mid]) hi = mid;
        else lo = mid + 1;
    }
    return lo - first;
}

SDIM_FN u64 plus(u64 x, u64 y, u64 q) {
    const u64 v = x + y;
    return v < q ? v : v - q;
}

// One Montgomery product for odd q, with R = 2^32. Both factors are below
// q < 2^31, so product + m*q is below 3*2^62. Qubit factors are bits.
SDIM_FN u64 multiply(const QxdemArgs& a, u64 x, u64 y) {
    const u64 product = x * y;
    if (!a.nprime) return product;
    const u64 m = static_cast<u32>(product * a.nprime);
    const u64 v = (product + m * a.q) >> 32;
    return v < a.q ? v : v - a.q;
}

// A generator contains target, value pairs. For odd q each value already
// carries the factor 2^32, as in MagicSampler's packed rows.
SDIM_FN void fire(const QxdemArgs& a, Xoshiro& rng, u32* row, u64* totals, u64& count, u64 start, bool binned, u64 rs) {
    const u64* p = a.pack + start;
    u64 n = *p++;
    const u64* values = nullptr;
    if (n >> 63) {
        const u64* table = a.tables + 5 * (~n);
        u64 alt = 0;
        if (table[1] > 1) {
            alt = rng.bounded(table[1], table[4]);
            const u64 slot = table[0] + alt;
            if (rng.next() >= a.keep[slot]) alt = a.alias[slot];
        }
        n = table[3];
        values = a.values + table[2] + alt * n;
    }
    u64 low_half = kNone;
    for (u64 j = 0; j < n; ++j) {
        const u64 entries = *p++;
        u64 c;
        if (values) {
            c = values[j];
        } else if (a.q == 2 && binned && j < 11) {
            c = (rs >> j) & 1;
        } else {
            // In a subgroup, coefficients share each word high half first.
            for (;;) {
                u64 x;
                if (low_half == kNone) {
                    const u64 word = rng.next();
                    x = word >> 32;
                    low_half = static_cast<u32>(word);
                } else {
                    x = low_half;
                    low_half = kNone;
                }
                const u64 t = x * a.q;
                if (static_cast<u32>(t) >= a.thresh) {
                    c = t >> 32;
                    break;
                }
            }
        }
        if (c) {
            for (u64 e = 0; e < entries; ++e) {
                const u64 t = p[2 * e];
                const u64 inc = multiply(a, c, p[2 * e + 1]);
                if (t < a.width) {
                    row[t] = static_cast<u32>(plus(row[t], inc, a.q));
                } else {
                    u64& v = totals[t - a.width];
                    if (v == kNone) {
                        totals[a.axes + count++] = t - a.width;
                        v = inc;
                    } else {
                        v = plus(v, inc, a.q);
                    }
                }
            }
        }
        p += 2 * entries;
    }
}

SDIM_FN void add_image(const QxdemArgs& a, u32* row, u64 r, u64 coefficient) {
    for (u64 e = a.img_ptr[r]; e < a.img_ptr[r + 1]; ++e) {
        const u64 t = a.img_tgt[e];
        row[t] = static_cast<u32>(plus(row[t], multiply(a, coefficient, a.img_val[e]), a.q));
    }
}

// The host reserves one entry per axis for totals, followed by the same
// number for touched positions. Then come the gauge coins and, for
// qubits, the odd terms and the largest possible reduction matrix.
// The top nine bits of a coin are its shot number within a block, plus one.
// A qubit coin also stores its column in the smaller Gram matrix of this shot.
constexpr u64 kCoinMask = (u64{1} << 55) - 1;

SDIM_FN u64 column(const u64* coins, u64 g) { return (coins[g] & kCoinMask) >> 1; }

// At q = 2 the coordinates on the right are odd terms in their original
// order. Only the radical is needed here; the gauges have been drawn already.
SDIM_FN void correct(const QxdemArgs& a, u32* row, u64* odd, u64 n, const u64* coins, u64 active) {
    const u64 left = (active + 63) / 64;
    u64* matrix = odd + a.axes;
    const Radical radical{matrix, active, left, (n + 63) / 64};
    for (u64 j = 0; j < active * (left + radical.right); ++j) matrix[j] = 0;
    for (u64 i = 0; i < n; ++i) {
        const u64 r = odd[i];
        for (u64 j = a.kap_ptr[r]; j < a.kap_ptr[r + 1]; ++j) {
            u64* v = radical.row(column(coins, a.kap_col[j]));
            for (u64 k = a.kap_ptr[r]; k < a.kap_ptr[r + 1]; ++k) {
                const u64 g = column(coins, a.kap_col[k]);
                v[g >> 6] ^= bit(g);
            }
            v[left + (i >> 6)] ^= bit(i);
        }
    }
    const u64 rank = radical.solve();
    for (u64 i = 0; i < rank; ++i) {
        const u64 j = radical.correction(i);
        if (j != kNone) add_image(a, row, odd[j], 1);
    }
}

// A touched position splits a run even if its entries cancelled. The first
// nonzero piece of a run determines where its gauge columns are drawn.
SDIM_FN void rotate(const QxdemArgs& a, Xoshiro& rng, u32* row, u64* totals, u64 count, u64 tag) {
    u64* order = totals + a.axes;
    u64* coins = order + a.axes;
    u64* odd = coins + a.gauges;
    // Sort a short list where it lies. A dense scan caps the cost if many
    // positions were touched.
    if (count <= 16) {
        for (u64 i = 1; i < count; ++i) {
            const u64 pos = order[i];
            u64 j = i;
            while (j && order[j - 1] > pos) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = pos;
        }
    } else {
        u64 j = 0;
        for (u64 i = 0; i < a.axes; ++i)
            if (totals[i] != kNone) order[j++] = i;
    }
    u64 n = 0, active = 0, chain = 0, total = 0;
    bool shared = false;
    const u64 mod = a.q == 2 ? 4 : a.q;
    for (u64 k = 0; k < count; ++k) {
        u64 i = order[k];
        if (i >= chain) {
            total = 0;
            chain = a.ch_end[i];
        }
        total = plus(total, totals[i], a.q);
        totals[i] = kNone;
        if (!total) continue;
        const u64 stop = k + 1 < count && order[k + 1] < chain ? order[k + 1] : chain;
        while (i < stop) {
            const u64 r = a.run_of[i];
            const u64 last = a.run_end[r] < stop ? a.run_end[r] : stop;
            const u64 w = plus(a.prefix[last], mod - a.prefix[i], mod);
            i = last;
            if (!w || !a.live[r]) continue;
            u64 c = 1;
            if (a.q != 2 || (w & 1)) {
                u64 v = a.phase[r];
                for (u64 j = a.kap_ptr[r]; j < a.kap_ptr[r + 1]; ++j) {
                    u64& u = coins[a.kap_col[j]];
                    if ((u & ~kCoinMask) != tag) {
                        u = tag | rng.bounded(a.q, a.thresh);
                        if (a.q == 2) u |= active++ << 1;
                    } else {
                        shared = true;
                    }
                    const u64 draw = a.q == 2 ? (u & 1) : static_cast<u32>(u);
                    v = plus(v, multiply(a, draw, a.kap_val[j]), a.q);
                }
                if (a.q == 2) {
                    c = v ^ ((4 - w) >> 1);
                    odd[n++] = r;
                } else {
                    v = plus(v, (total + ((total & 1) ? a.q : 0)) >> 1, a.q);
                    // The host gave lam three factors of R, one per multiplication.
                    c = multiply(a, multiply(a, multiply(a, a.lam, w), total), v);
                }
            }
            if (c) add_image(a, row, r, c);
        }
    }
    if (n >= 2 && shared) correct(a, row, odd, n, coins, active);
}

SDIM_FN void sdim_qxdem_sparse_item(const QxdemArgs& a, u64 block) {
    const u64* state = a.states + 4 * block;
    Xoshiro rng{state[0], state[1], state[2], state[3]};
    u64* next = a.scratch + block * a.stride;
    u64* totals = next + a.bins;
    for (u64 i = 0; i < a.axes; ++i) totals[i] = kNone;
    for (u64 g = 0; g < a.gauges; ++g) totals[2 * a.axes + g] = 0;
    for (u64 b = 0; b < a.bins; ++b) next[b] = skip(a, b, rng.next());
    for (u64 s = 0; s < kBlock && block * kBlock + s < a.shots; ++s) {
        u32* row = a.rows + (block * kBlock + s) * a.width;
        u64 touched = 0;
        for (u64 j = 0; j < a.fixed; ++j) fire(a, rng, row, totals, touched, a.always[j], false, 0);
        for (u64 b = 0; b < a.bins; ++b) {
            const u64 first = a.bin_ptr[b], count = a.bin_ptr[b + 1] - first;
            const u64 begin = count * s, end = begin + count;
            u64 pos = next[b];
            while (pos < end) {
                const u64 k = first + pos - begin;
                const bool take = a.thin[k] == kNone || (rng.next() >> 11) < a.thin[k];
                const u64 rs = rng.next();
                pos += 1 + skip(a, b, rs);
                if (take) fire(a, rng, row, totals, touched, a.offset[k], true, rs);
            }
            next[b] = pos;
        }
        if (touched) rotate(a, rng, row, totals, touched, (s + 1) << 55);
    }
}
SDIM_KERNEL(sdim_qxdem_sparse, QxdemArgs)

}  // namespace sdim_gpu
