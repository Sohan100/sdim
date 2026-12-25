// Sums of factor * row modulo q for rows of values below q, with one reduction for many products (record_rows.cpp and
// frame_forward.cpp). A type T of 1 byte is for q <= 2**7, one of 2 bytes for q <= 2**15 and one of 4 bytes for q < 2**31, so that a
// sum of two values fits.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_SP_INLINE inline __attribute__((always_inline))
#else
#define SDIM_SP_INLINE __forceinline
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

// v = (v + the sum of factor_of(t) * row_of(t) over the terms) % q for S values, a multiple of L. L values at a time go through
// all terms.
template <int64_t L, class T, class Term, class RowOf, class FactorOf>
SDIM_SP_INLINE void sum_products(T* v, const Term* term, const Term* last, int64_t S, uint64_t q, const RowOf& row_of,
                                 const FactorOf& factor_of) {
    using Sum = ProductSum<T>;
    // The products that fit beside a value, in steps of four. There are at least four.
    const uint64_t most = (std::numeric_limits<Sum>::max() - (q - 1)) / ((q - 1) * (q - 1)) / 4;
    for (int64_t i = 0; i < S; i += L) {
        alignas(64) Sum sum[L];
        for (int64_t k = 0; k < L; ++k) sum[k] = v[i + k];
        alignas(64) uint64_t high[sizeof(T) == 4 ? L : 1] = {};
        const bool halves = sizeof(T) == 4 && most < 16;
        uint64_t left = most;
        for (const Term* t = term; t < last; t += 4) {
            const T* rows[4];
            T factors[4];
            for (int64_t j = 0; j < 4; ++j) {
                const Term& one = j < last - t ? t[j] : *t;
                rows[j] = row_of(one) + i;
                factors[j] = j < last - t ? static_cast<T>(factor_of(one)) : T{0};
            }
            if constexpr (sizeof(T) == 4) {
                if (halves) {
                    add_four_halves<L>(sum, high, rows, factors);
                    continue;
                }
            }
            if (left-- == 0) {
                reduce_sums<L>(sum, q);
                left = most - 1;
            }
            add_four<L>(sum, rows, factors);
        }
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
