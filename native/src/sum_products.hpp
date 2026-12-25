// Sums of factor * row modulo q for rows of values below q, with one reduction for many products (record_rows.cpp and
// frame_forward.cpp). A type T of 1 byte is for q <= 2**7, one of 2 bytes for q <= 2**15 and one of 4 bytes for q < 2**31, so that a
// sum of two values fits.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "cpu.hpp"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SDIM_SP_X86 1
#define SDIM_SP_AVX2 __attribute__((target("avx2")))
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_SP_INLINE inline __attribute__((always_inline))
#define SDIM_SP_LAMBDA __attribute__((always_inline))
#else
#define SDIM_SP_INLINE __forceinline
#define SDIM_SP_LAMBDA
#endif

namespace sdim_native {

template <class T>
using ProductSum = std::conditional_t<sizeof(T) == 1, uint16_t, std::conditional_t<sizeof(T) == 2, uint32_t, uint64_t>>;

// sum += the products of four rows. A loop over one row is so short that GCC writes it out without vectors.
template <int64_t L, class Sum, class T>
SDIM_SP_INLINE void add_four(Sum* __restrict sum, const T* const* rows, const T* factors) {
    const T* __restrict a = rows[0];
    const T* __restrict b = rows[1];
    const T* __restrict c = rows[2];
    const T* __restrict d = rows[3];
    const Sum fa = factors[0], fb = factors[1], fc = factors[2], fd = factors[3];
    for (int64_t k = 0; k < L; ++k) {
        sum[k] = static_cast<Sum>(sum[k] + static_cast<Sum>(fa * a[k]) + static_cast<Sum>(fb * b[k]) + static_cast<Sum>(fc * c[k]) +
                                  static_cast<Sum>(fd * d[k]));
    }
}

// The same with the low and high halves of the products apart, which has room for 2**31 rows at any q.
template <int64_t L>
SDIM_SP_INLINE void add_four_halves(uint64_t* __restrict low, uint64_t* __restrict high, const uint32_t* const* rows, const uint32_t* factors) {
    const uint32_t* __restrict a = rows[0];
    const uint32_t* __restrict b = rows[1];
    const uint32_t* __restrict c = rows[2];
    const uint32_t* __restrict d = rows[3];
    const uint64_t fa = factors[0], fb = factors[1], fc = factors[2], fd = factors[3];
    constexpr uint64_t kLow = 0xFFFFFFFF;
    for (int64_t k = 0; k < L; ++k) {
        const uint64_t x = fa * a[k] + fb * b[k], y = fc * c[k] + fd * d[k];     // each below 2**63
        low[k] += (x & kLow) + (y & kLow);
        high[k] += (x >> 32) + (y >> 32);
    }
}

// Sums of products of 4 bytes at odd q, which stay below top = q * 2**32 between two steps.
struct LongSums {
    uint32_t q, nprime, inverse, again;     // -1 / q mod 2**32, floor(2**32 / q) and 2**64 mod q
    bool each;                              // whether q is so large that every two products need a step

    explicit LongSums(uint64_t modulus) : q(static_cast<uint32_t>(modulus)), nprime(0), inverse(static_cast<uint32_t>((uint64_t{1} << 32) / modulus)),
                                          again(static_cast<uint32_t>((~uint64_t{0} % modulus + 1) % modulus)), each(modulus >> 29 != 0) {
        uint32_t x = q;         // 1 / q mod 2**32 by Newton's iteration, which doubles the bits that are right
        for (int i = 0; i < 5; ++i) x *= 2u - q * x;
        nprime = 0u - x;
    }
    // The products of four rows beside a sum below top, in groups of four.
    uint64_t room() const { return (~uint64_t{0} - (uint64_t{q} << 32)) / (uint64_t{q - 1} * (q - 1)) / 4; }
};

// add_four with a step after every two products, which are below top together
template <int64_t L>
SDIM_SP_INLINE void add_four_steps(uint64_t* __restrict sum, const uint32_t* const* rows, const uint32_t* factors, uint64_t top) {
    for (int j = 0; j < 4; j += 2) {
        const uint32_t* __restrict a = rows[j];
        const uint32_t* __restrict b = rows[j + 1];
        const uint32_t fa = factors[j], fb = factors[j + 1];
        for (int64_t k = 0; k < L; ++k) {
            const uint64_t x = sum[k] + uint64_t{fa} * a[k] + uint64_t{fb} * b[k];
            sum[k] = x >= top ? x - top : x;
        }
    }
}

// Any sum to one below top with the same residue
template <int64_t L>
SDIM_SP_INLINE void fold_sums(uint64_t* __restrict sum, const LongSums& m) {
    for (int64_t k = 0; k < L; ++k) {
        const auto high = static_cast<uint32_t>(sum[k] >> 32);
        const auto part = static_cast<uint32_t>(uint64_t{high} * m.inverse >> 32);     // the quotient, or one too small
        const uint32_t rest = high - part * m.q, less = rest - m.q;
        sum[k] = uint64_t{std::min(rest, less)} << 32 | static_cast<uint32_t>(sum[k]);
    }
}

// v = sum % q for sums below top. The first step divides by 2**32 mod q, and the second one by the same after 2**64.
template <int64_t L>
SDIM_SP_INLINE void finish_sums(uint32_t* __restrict v, const uint64_t* __restrict sum, const LongSums& m) {
    for (int64_t k = 0; k < L; ++k) {
        const uint32_t x = static_cast<uint32_t>(sum[k]) * m.nprime;
        const auto half = static_cast<uint32_t>((sum[k] + uint64_t{x} * m.q) >> 32);           // below 2 * q
        const uint64_t next = uint64_t{half} * m.again;                                      // below top
        const uint32_t y = static_cast<uint32_t>(next) * m.nprime;
        const auto rest = static_cast<uint32_t>((next + uint64_t{y} * m.q) >> 32);
        v[k] = std::min(rest, rest - m.q);
    }
}

// sum %= q
template <int64_t L, class Sum>
SDIM_SP_INLINE void reduce_sums(Sum* __restrict sum, uint64_t q) {
    if constexpr (sizeof(Sum) == 8) {
        for (int64_t k = 0; k < L; ++k) sum[k] %= q;
    } else {
        using Wide = std::conditional_t<sizeof(Sum) == 2, uint32_t, uint64_t>;
        constexpr int kBits = 8 * sizeof(Sum);
        const auto small = static_cast<Sum>(q);
        const auto inverse = static_cast<Wide>((uint64_t{1} << kBits) / q);
        for (int64_t k = 0; k < L; ++k) {
            // The quotient is right or one too small.
            const auto part = static_cast<Sum>(static_cast<Wide>(static_cast<Wide>(sum[k]) * inverse) >> kBits);
            const auto rest = static_cast<Sum>(sum[k] - static_cast<Sum>(part * small)), less = static_cast<Sum>(rest - small);
            sum[k] = std::min(rest, less);
        }
    }
}

#ifdef SDIM_SP_X86
// fold_sums and finish_sums for a multiple of 8 values. GCC moves the values between widths for the loops above, which takes two
// to four times as long.
SDIM_SP_AVX2 inline void close_sums_avx2(uint32_t* v, const uint64_t* sum, int64_t n, const LongSums& m) {
    const __m256i q = _mm256_set1_epi64x(m.q), nprime = _mm256_set1_epi64x(m.nprime), again = _mm256_set1_epi64x(m.again);
    const __m256i inverse = _mm256_set1_epi64x(m.inverse), q32 = _mm256_set1_epi32(static_cast<int>(m.q));
    for (int64_t k = 0; k < n; k += 8) {
        __m256i half[2];
        for (int j = 0; j < 2; ++j) {
            __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sum + k + 4 * j));
            if (!m.each) {
                const __m256i high = _mm256_srli_epi64(s, 32), part = _mm256_srli_epi64(_mm256_mul_epu32(high, inverse), 32);
                const __m256i rest = _mm256_sub_epi64(high, _mm256_mul_epu32(part, q));
                s = _mm256_blend_epi32(s, _mm256_slli_epi64(_mm256_min_epu32(rest, _mm256_sub_epi32(rest, q)), 32), 0xAA);
            }
            const __m256i x = _mm256_mul_epu32(_mm256_mul_epu32(s, nprime), q);
            s = _mm256_mul_epu32(_mm256_srli_epi64(_mm256_add_epi64(s, x), 32), again);
            half[j] = _mm256_add_epi64(s, _mm256_mul_epu32(_mm256_mul_epu32(s, nprime), q));
        }
        const __m256i both = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(half[0]), _mm256_castsi256_ps(half[1]), 0xDD));
        const __m256i rest = _mm256_permute4x64_epi64(both, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(v + k), _mm256_min_epu32(rest, _mm256_sub_epi32(rest, q32)));
    }
}
#endif

// v = (v + the sum of factor_of(t) * row_of(t) over the terms) % q for S values, a multiple of L. L values at a time go through
// all terms. `isa` is what the caller is compiled for.
template <int64_t L, class T, class Term, class RowOf, class FactorOf>
SDIM_SP_INLINE void sum_products(T* v, const Term* term, const Term* last, int64_t S, uint64_t q, const RowOf& row_of,
                                 const FactorOf& factor_of, [[maybe_unused]] Isa isa) {
    using Sum = ProductSum<T>;
    // add(rows, factors) for the terms in groups of four, at the values i, i + 1, ..
    const auto groups = [&](int64_t i, const auto& add) SDIM_SP_LAMBDA {
        for (const Term* t = term; t < last; t += 4) {
            const T* rows[4];
            T factors[4];
            for (int64_t j = 0; j < 4; ++j) {
                const Term& one = j < last - t ? t[j] : *t;
                rows[j] = row_of(one) + i;
                factors[j] = j < last - t ? static_cast<T>(factor_of(one)) : T{0};
            }
            add(rows, factors);
        }
    };
    if constexpr (sizeof(T) == 4) {
        if (q % 2) {
            const LongSums m(q);
            const uint64_t most = m.room(), top = q << 32;
            for (int64_t i = 0; i < S; i += L) {
                alignas(64) uint64_t sum[L];
                for (int64_t k = 0; k < L; ++k) sum[k] = v[i + k];
                if (m.each) {
                    groups(i, [&](const T* const* rows, const T* factors) SDIM_SP_LAMBDA { add_four_steps<L>(sum, rows, factors, top); });
                } else {
                    uint64_t left = most;
                    groups(i, [&](const T* const* rows, const T* factors) SDIM_SP_LAMBDA {
                        if (left-- == 0) {
                            fold_sums<L>(sum, m);
                            left = most - 1;
                        }
                        add_four<L>(sum, rows, factors);
                    });
                }
#ifdef SDIM_SP_X86
                if constexpr (L % 8 == 0) {
                    if (isa == Isa::avx2) {
                        close_sums_avx2(v + i, sum, L, m);
                        continue;
                    }
                }
#endif
                if (!m.each) fold_sums<L>(sum, m);
                finish_sums<L>(v + i, sum, m);
            }
            return;
        }
    }
    // The products that fit beside a value, in steps of four. There are at least four.
    const uint64_t most = (std::numeric_limits<Sum>::max() - (q - 1)) / ((q - 1) * (q - 1)) / 4;
    for (int64_t i = 0; i < S; i += L) {
        alignas(64) Sum sum[L];
        for (int64_t k = 0; k < L; ++k) sum[k] = v[i + k];
        alignas(64) uint64_t high[sizeof(T) == 4 ? L : 1] = {};
        const bool halves = sizeof(T) == 4 && most < 16;
        uint64_t left = most;
        groups(i, [&](const T* const* rows, const T* factors) SDIM_SP_LAMBDA {
            if constexpr (sizeof(T) == 4) {
                if (halves) return add_four_halves<L>(sum, high, rows, factors);
            }
            if (left-- == 0) {
                reduce_sums<L>(sum, q);
                left = most - 1;
            }
            add_four<L>(sum, rows, factors);
        });
        if constexpr (sizeof(T) == 4) {
            if (halves) {
                for (int64_t k = 0; k < L; ++k) sum[k] = ((((high[k] + (sum[k] >> 32)) % q) << 32) + (sum[k] & 0xFFFFFFFF)) % q;
            }
        }
        if (!halves) reduce_sums<L>(sum, q);
        for (int64_t k = 0; k < L; ++k) v[i + k] = static_cast<T>(sum[k]);
    }
}

// v = factor * v % q for n values and a factor below q
template <class T>
SDIM_SP_INLINE void scale_values(T* v, uint64_t factor, int64_t n, uint64_t q) {
    using Wide = std::conditional_t<sizeof(T) == 1, uint16_t, std::conditional_t<sizeof(T) == 2, uint32_t, uint64_t>>;
    constexpr int kBits = 8 * sizeof(T);
    const auto small = static_cast<T>(q), by = static_cast<T>(factor);
    const auto ratio = static_cast<Wide>((factor << kBits) / q);
    for (int64_t k = 0; k < n; ++k) {
        // The quotient is right or one too small, so the rest is below 2 * q and fits.
        const auto part = static_cast<T>(static_cast<Wide>(ratio * v[k]) >> kBits);
        const auto rest = static_cast<T>(static_cast<Wide>(by) * v[k] - static_cast<Wide>(part) * small), less = static_cast<T>(rest - small);
        v[k] = std::min(rest, less);
    }
}

}  // namespace sdim_native
