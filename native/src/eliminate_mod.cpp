// See eliminate_mod.hpp.
//
// A block takes 32 pivot columns. 32 rows that are independent there are found and multiplied by the inverse of their
// 32 x 32 part, and every other row then takes 32 multiples of them at once. The sum of 32 products is reduced once:
// below q = 8192 it fits in 31 bits, above it is kept in two halves of 32 bits. What the elimination would do to the
// pivot columns is known, so it only touches the columns after them.
#include "eliminate_mod.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#define SDIM_ELIMINATE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define SDIM_ELIMINATE_INLINE inline __attribute__((always_inline))
#else
#define SDIM_ELIMINATE_INLINE inline
#endif

namespace sdim_native {
namespace {

using U64 = std::uint64_t;
using I64 = std::int64_t;

constexpr I64 kBlock = 32;
constexpr U64 kLow = 0xFFFFFFFFu;
// 32 (q - 1)^2 + q - 1 < 2**31 up to here, and an entry fits in 16 bits.
constexpr I64 kSmall = 8191;

// A kernel K holds a row as entries K::Entry, in tiles of K::kWidth columns. pack() copies one tile of 32 rows to
// the order in which add() reads it, and add() adds the sum of coef[i] * row i to one tile of a row, mod q.

struct SmallScalar {
    using Entry = std::int16_t;
    using Coef = std::int32_t;
    static constexpr I64 kWidth = 16;
    std::int32_t q;
    explicit SmallScalar(I64 order) : q(static_cast<std::int32_t>(order)) {}
    void coefs(const U64* c, Coef* out) const {
        for (I64 i = 0; i < kBlock; ++i) out[i] = static_cast<Coef>(c[i]);
    }
    static void pack(const Entry* const* rows, I64 at, Entry* out) {
        for (I64 i = 0; i < kBlock; ++i) std::copy_n(rows[i] + at, kWidth, out + i * kWidth);
    }
    SDIM_ELIMINATE_INLINE void add(Entry* row, const Entry* tile, const Coef* c) const {
        std::int32_t sum[kWidth];
        for (I64 t = 0; t < kWidth; ++t) sum[t] = row[t];
        for (I64 i = 0; i < kBlock; ++i)
            for (I64 t = 0; t < kWidth; ++t) sum[t] += c[i] * tile[i * kWidth + t];
        for (I64 t = 0; t < kWidth; ++t) row[t] = static_cast<Entry>(sum[t] % q);
    }
};

struct LargeScalar {
    using Entry = U64;
    using Coef = U64;
    static constexpr I64 kWidth = 8;
    U64 q, half;
    explicit LargeScalar(I64 order) : q(static_cast<U64>(order)), half((U64{1} << 32) % q) {}
    void coefs(const U64* c, Coef* out) const { std::copy_n(c, kBlock, out); }
    static void pack(const Entry* const* rows, I64 at, Entry* out) {
        for (I64 i = 0; i < kBlock; ++i) std::copy_n(rows[i] + at, kWidth, out + i * kWidth);
    }
    SDIM_ELIMINATE_INLINE void add(Entry* row, const Entry* tile, const Coef* c) const {
        U64 low[kWidth] = {}, high[kWidth] = {};
        for (I64 i = 0; i < kBlock; i += 4)
            for (I64 t = 0; t < kWidth; ++t) {
                // Four products below 2**62.
                const U64* const x = tile + i * kWidth + t;
                const U64 p = c[i] * x[0] + c[i + 1] * x[kWidth] + c[i + 2] * x[2 * kWidth] + c[i + 3] * x[3 * kWidth];
                low[t] += p & kLow;
                high[t] += p >> 32;
            }
        for (I64 t = 0; t < kWidth; ++t) row[t] = ((high[t] % q) * half + low[t] + row[t]) % q;
    }
};

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

template <int N>
struct Lanes;
template <>
struct Lanes<16> {
    typedef U64 Words __attribute__((vector_size(16)));
};
template <>
struct Lanes<32> {
    typedef U64 Words __attribute__((vector_size(32)));
};
template <>
struct Lanes<64> {
    typedef U64 Words __attribute__((vector_size(64)));
};

// mul32: out = the products of the low halves of the 64-bit lanes. madd16: out = the sums of the products of
// neighbouring signed 16-bit lanes, in 32-bit lanes.
#if defined(__clang__)
// Clang makes the instructions of the plain expressions, and refuses vectors in assembly outside of a target function.
template <int N, class V>
SDIM_ELIMINATE_INLINE void mul32(V& out, const V& a, const V& b) {
    out = (a & kLow) * (b & kLow);
}
template <int N, class V>
SDIM_ELIMINATE_INLINE void madd16(V& out, const V& a, const V& b) {
    typedef std::int32_t Ints __attribute__((vector_size(N)));
    typedef std::uint32_t Bits __attribute__((vector_size(N)));
    const Ints x = reinterpret_cast<Ints>(a), y = reinterpret_cast<Ints>(b);
    const Ints low_x = reinterpret_cast<Ints>(reinterpret_cast<Bits>(a) << 16) >> 16, low_y = reinterpret_cast<Ints>(reinterpret_cast<Bits>(b) << 16) >> 16;
    out = reinterpret_cast<V>(low_x * low_y + (x >> 16) * (y >> 16));
}
#else
// In assembly, since GCC multiplies whole 64-bit lanes otherwise, and refuses the intrinsics in a function that is not
// compiled for one instruction set.
template <int N, class V>
SDIM_ELIMINATE_INLINE void mul32(V& out, const V& a, const V& b) {
    if constexpr (N == 16) {
        out = a;
        __asm__("pmuludq %1, %0" : "+x"(out) : "x"(b));
    } else {
        __asm__("vpmuludq %2, %1, %0" : "=v"(out) : "v"(a), "v"(b));
    }
}
template <int N, class V>
SDIM_ELIMINATE_INLINE void madd16(V& out, const V& a, const V& b) {
    if constexpr (N == 16) {
        out = a;
        __asm__("pmaddwd %1, %0" : "+x"(out) : "x"(b));
    } else {
        __asm__("vpmaddwd %2, %1, %0" : "=v"(out) : "v"(a), "v"(b));
    }
}
#endif

// Rows start anywhere, so vectors are read and written by copy.
template <class V, class T>
SDIM_ELIMINATE_INLINE void load(V& out, const T* from) {
    std::memcpy(&out, from, sizeof(V));
}
template <class V, class T>
SDIM_ELIMINATE_INLINE void store(T* to, const V& value) {
    std::memcpy(to, &value, sizeof(V));
}

template <class V>
SDIM_ELIMINATE_INLINE void fill(V& out, U64 value) {
    out = value - V{};
}

template <int N>
struct SmallVector {
    using Entry = std::int16_t;
    using Coef = U64;       // two coefficients, repeated in both halves
    using V = typename Lanes<N>::Words;
    static constexpr I64 kLanes = N / 4, kWidth = N / 2;
    U64 q, magic;
    int shift;
    // x / q = x * magic >> shift for x < 2**31, since 0 <= magic q - 2**shift < q <= 2**(shift - 31).
    explicit SmallVector(I64 order)
        : q(static_cast<U64>(order)), magic(((U64{1} << (31 + std::bit_width(q - 1))) + q - 1) / q), shift(31 + std::bit_width(q - 1)) {}
    void coefs(const U64* c, Coef* out) const {
        for (I64 i = 0; i < kBlock / 2; ++i) out[i] = (c[2 * i] | c[2 * i + 1] << 16) * ((U64{1} << 32) + 1);
    }
    // Rows 2 i and 2 i + 1 entry by entry in turn.
    static void pack(const Entry* const* rows, I64 at, Entry* out) {
        for (I64 i = 0; i < kBlock; i += 2)
            for (I64 t = 0; t < kWidth; ++t) {
                *out++ = rows[i][at + t];
                *out++ = rows[i + 1][at + t];
            }
    }
    SDIM_ELIMINATE_INLINE void reduce(V& x) const {
        V low, m, order, even = x, odd = x >> 32, part;
        fill(low, kLow);
        fill(m, magic);
        fill(order, q);
        even &= low;
        mul32<N>(part, even, m);
        part >>= shift;
        mul32<N>(part, part, order);
        even -= part;
        mul32<N>(part, odd, m);
        part >>= shift;
        mul32<N>(part, part, order);
        odd -= part;
        x = even | odd << 32;
    }
    SDIM_ELIMINATE_INLINE void add(Entry* row, const Entry* tile, const Coef* c) const {
        typedef std::int32_t Ints __attribute__((vector_size(N)));
        std::int32_t wide[kWidth];
        for (I64 t = 0; t < kWidth; ++t) wide[t] = row[t];
        Ints a, b;
        load(a, wide);
        load(b, wide + kLanes);
        for (I64 i = 0; i < kBlock / 2; ++i) {
            V both, x, part;
            fill(both, c[i]);
            load(x, tile + 2 * i * kWidth);
            madd16<N>(part, both, x);
            a += reinterpret_cast<Ints>(part);
            load(x, tile + (2 * i + 1) * kWidth);
            madd16<N>(part, both, x);
            b += reinterpret_cast<Ints>(part);
        }
        V low = reinterpret_cast<V>(a), high = reinterpret_cast<V>(b);
        reduce(low);
        reduce(high);
        store(wide, low);
        store(wide + kLanes, high);
        for (I64 t = 0; t < kWidth; ++t) row[t] = static_cast<Entry>(wide[t]);
    }
};

template <int N>
struct LargeVector {
    using Entry = U64;
    using Coef = U64;
    using V = typename Lanes<N>::Words;
    static constexpr I64 kLanes = N / 8, kWidth = 2 * kLanes;
    U64 q, inverse, once, twice;    // 1 / q mod 2**32, 2**32 mod q and 2**64 mod q
    explicit LargeVector(I64 order) : q(static_cast<U64>(order)), inverse(q), once((U64{1} << 32) % q), twice(once * once % q) {
        for (int i = 0; i < 4; ++i) inverse = inverse * (2 - q * inverse) & kLow;
    }
    // The coefficients times 2**32, which the reduction in add() takes away again.
    void coefs(const U64* c, Coef* out) const {
        for (I64 i = 0; i < kBlock; ++i) out[i] = c[i] * once % q;
    }
    static void pack(const Entry* const* rows, I64 at, Entry* out) {
        for (I64 i = 0; i < kBlock; ++i) std::copy_n(rows[i] + at, kWidth, out + i * kWidth);
    }
    // row += (2**32 high + low) / 2**32 mod q, for high and low below 2**35.
    SDIM_ELIMINATE_INLINE void finish(V& row, const V& high, const V& low) const {
        V mask, order, by, part, total, m;
        fill(mask, kLow);
        fill(order, q);
        fill(by, once);
        mul32<N>(total, high, by);
        fill(by, twice);
        const V top = high >> 32;
        mul32<N>(part, top, by);
        total += part + low;                    // below 2**32 q + 8 q + 2**35
        fill(by, inverse);
        mul32<N>(m, total, by);
        mul32<N>(part, m, order);               // the same low half as total
        V x = (total >> 32) - (part >> 32) + order + row;       // in [0, 3 q + 17), and q > 17
        V less = x - (order + order);
        x = less + ((order + order) & -(less >> 63));
        less = x - order;
        row = less + (order & -(less >> 63));
    }
    SDIM_ELIMINATE_INLINE void add(Entry* row, const Entry* tile, const Coef* c) const {
        V mask, low0{}, low1{}, high0{}, high1{};
        fill(mask, kLow);
        for (I64 i = 0; i < kBlock; i += 4) {
            V sum0{}, sum1{};
            for (I64 j = i; j < i + 4; ++j) {
                V by, x, part;
                fill(by, c[j]);
                load(x, tile + j * kWidth);
                mul32<N>(part, by, x);
                sum0 += part;
                load(x, tile + j * kWidth + kLanes);
                mul32<N>(part, by, x);
                sum1 += part;
            }
            low0 += sum0 & mask;
            high0 += sum0 >> 32;
            low1 += sum1 & mask;
            high1 += sum1 >> 32;
        }
        V y;
        load(y, row);
        finish(y, high0, low0);
        store(row, y);
        load(y, row + kLanes);
        finish(y, high1, low1);
        store(row + kLanes, y);
    }
};

#endif

U64 inverse_mod(U64 a, U64 q) {
    I64 t = 0, nt = 1, r = static_cast<I64>(q), nr = static_cast<I64>(a);
    while (nr != 0) {
        const I64 c = r / nr;
        t = std::exchange(nt, t - c * nt);
        r = std::exchange(nr, r - c * nr);
    }
    return static_cast<U64>(t < 0 ? t + static_cast<I64>(q) : t);
}

// The pivot rows of one block: finds `size` rows from row j on whose entries `part` in the block's columns are
// independent, puts their numbers in chosen, ascending, and the inverse of their entries in inverse[i][..size].
using Square = std::array<std::array<U64, kBlock>, kBlock>;

template <class Entry>
bool choose_rows(const Entry* a, I64 stride, I64 j, I64 m, I64 size, U64 q, I64* chosen, Square& inverse) {
    Square echelon;
    I64 lead[kBlock];
    I64 found = 0;
    for (I64 s = j; s < m && found < size; ++s) {
        std::array<U64, kBlock>& v = echelon[static_cast<std::size_t>(found)];
        for (I64 t = 0; t < size; ++t) v[t] = static_cast<U64>(a[s * stride + j + t]);
        for (I64 i = 0; i < found; ++i)
            if (const U64 c = v[lead[i]]; c != 0)
                for (I64 t = 0; t < size; ++t) v[t] = (v[t] + (q - c) * echelon[i][t]) % q;
        I64 at = 0;
        while (at < size && v[at] == 0) ++at;
        if (at == size) continue;
        const U64 scale = inverse_mod(v[at], q);
        for (I64 t = 0; t < size; ++t) v[t] = v[t] * scale % q;
        lead[found] = at;
        chosen[found++] = s;
    }
    if (found < size) return false;
    // The inverse by elimination of the chosen rows next to the identity.
    Square left;
    for (I64 i = 0; i < size; ++i)
        for (I64 t = 0; t < size; ++t) {
            left[i][t] = static_cast<U64>(a[chosen[i] * stride + j + t]);
            inverse[i][t] = i == t;
        }
    for (I64 c = 0; c < size; ++c) {
        I64 p = c;
        while (left[p][c] == 0) ++p;        // the rows are independent
        std::swap(left[p], left[c]);
        std::swap(inverse[p], inverse[c]);
        const U64 scale = inverse_mod(left[c][c], q);
        for (I64 t = 0; t < size; ++t) {
            left[c][t] = left[c][t] * scale % q;
            inverse[c][t] = inverse[c][t] * scale % q;
        }
        for (I64 i = 0; i < size; ++i) {
            const U64 by = left[i][c];
            if (i == c || by == 0) continue;
            for (I64 t = 0; t < size; ++t) {
                left[i][t] = (left[i][t] + (q - by) * left[c][t]) % q;
                inverse[i][t] = (inverse[i][t] + (q - by) * inverse[c][t]) % q;
            }
        }
    }
    return true;
}

template <class K>
SDIM_ELIMINATE_INLINE bool run(const I64* shots, I64 m, I64 g, const I64* pivots, I64 k, I64 order, I64* out) {
    using Entry = typename K::Entry;
    const K kernel(order);
    const U64 q = static_cast<U64>(order);
    // The pivot columns first and in order, then the others.
    std::vector<I64> columns(pivots, pivots + k);
    std::vector<unsigned char> taken(static_cast<std::size_t>(g));
    for (I64 j = 0; j < k; ++j)
        if (std::exchange(taken[static_cast<std::size_t>(pivots[j])], 1)) return false;
    for (I64 c = 0; c < g; ++c)
        if (!taken[static_cast<std::size_t>(c)]) columns.push_back(c);
    const I64 width = K::kWidth, stride = (g + width - 1) / width * width;
    std::vector<Entry> entries(static_cast<std::size_t>(m * stride)), packed(static_cast<std::size_t>(kBlock * stride));
    Entry* const a = entries.data();
    for (I64 s = 0; s < m; ++s)
        for (I64 c = 0; c < g; ++c) a[s * stride + c] = static_cast<Entry>(shots[s * g + columns[static_cast<std::size_t>(c)]]);
    const std::vector<Entry> zeros(static_cast<std::size_t>(stride));

    for (I64 j = 0; j < k; j += kBlock) {
        const I64 size = std::min(kBlock, k - j);
        I64 chosen[kBlock];
        Square inverse;
        if (!choose_rows(a, stride, j, m, size, q, chosen, inverse)) return false;
        for (I64 i = 0; i < size; ++i)
            if (chosen[i] != j + i) std::swap_ranges(a + (j + i) * stride, a + (j + i + 1) * stride, a + chosen[i] * stride);
        // Whole tiles, so the first may hold columns of this block too. Nothing reads those again.
        const I64 first = (j + size) / width * width;
        const Entry* rows[kBlock];
        for (I64 i = 0; i < kBlock; ++i) rows[i] = i < size ? a + (j + i) * stride : zeros.data();
        const auto pack = [&] {
            for (I64 at = first; at < stride; at += width) K::pack(rows, at, packed.data() + at * kBlock);
        };
        typename K::Coef coef[kBlock];
        U64 by[kBlock] = {};
        pack();
        for (I64 i = 0; i < size; ++i) {
            for (I64 t = 0; t < size; ++t) by[t] = inverse[i][t];
            kernel.coefs(by, coef);
            Entry* const row = a + (j + i) * stride;
            std::fill(row + first, row + stride, Entry{0});
            for (I64 at = first; at < stride; at += width) kernel.add(row + at, packed.data() + at * kBlock, coef);
        }
        pack();
        for (I64 s = 0; s < m; ++s) {
            if (s >= j && s < j + size) continue;
            Entry* const row = a + s * stride;
            U64 any = 0;
            for (I64 t = 0; t < size; ++t) {
                const U64 c = static_cast<U64>(row[j + t]);
                any |= c;
                by[t] = c ? q - c : 0;
            }
            if (!any) continue;
            kernel.coefs(by, coef);
            for (I64 at = first; at < stride; at += width) kernel.add(row + at, packed.data() + at * kBlock, coef);
        }
    }

    for (I64 s = k; s < m; ++s)
        for (I64 c = k; c < g; ++c)
            if (a[s * stride + c] != 0) return false;
    std::fill_n(out, k * g, I64{0});
    for (I64 j = 0; j < k; ++j) {
        out[j * g + pivots[j]] = 1;
        for (I64 c = k; c < g; ++c) out[j * g + columns[static_cast<std::size_t>(c)]] = static_cast<I64>(a[j * stride + c]);
    }
    return true;
}

template <class Small, class Large>
SDIM_ELIMINATE_INLINE bool run_either(const I64* shots, I64 m, I64 g, const I64* pivots, I64 k, I64 q, I64* out) {
    return q <= kSmall ? run<Small>(shots, m, g, pivots, k, q, out) : run<Large>(shots, m, g, pivots, k, q, out);
}

bool run_scalar(const I64* shots, I64 m, I64 g, const I64* pivots, I64 k, I64 q, I64* out) {
    return run_either<SmallScalar, LargeScalar>(shots, m, g, pivots, k, q, out);
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
bool run_sse2(const I64* shots, I64 m, I64 g, const I64* pivots, I64 k, I64 q, I64* out) {
    return run_either<SmallVector<16>, LargeVector<16>>(shots, m, g, pivots, k, q, out);
}
__attribute__((target("avx2")))
bool run_avx2(const I64* shots, I64 m, I64 g, const I64* pivots, I64 k, I64 q, I64* out) {
    return run_either<SmallVector<32>, LargeVector<32>>(shots, m, g, pivots, k, q, out);
}
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,prefer-vector-width=512")))
bool run_avx512(const I64* shots, I64 m, I64 g, const I64* pivots, I64 k, I64 q, I64* out) {
    return run_either<SmallVector<64>, LargeVector<64>>(shots, m, g, pivots, k, q, out);
}
#endif

}  // namespace

bool eliminate_mod(const I64* shots, I64 m, I64 g, const I64* pivots, I64 k, I64 q, Isa isa, I64* out) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (isa == Isa::avx512) return run_avx512(shots, m, g, pivots, k, q, out);
    if (isa == Isa::avx2) return run_avx2(shots, m, g, pivots, k, q, out);
    if (isa == Isa::sse2) return run_sse2(shots, m, g, pivots, k, q, out);
#endif
    (void)isa;
    return run_scalar(shots, m, g, pivots, k, q, out);
}

}  // namespace sdim_native
