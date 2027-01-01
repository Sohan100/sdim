// The numeric kernels and the data they share with frame_forward.cpp.
// Each frame_forward_*.cpp instantiates the sampler for one representation.
#pragma once

#include "circuit_store.hpp"
#include "cpu.hpp"
#include "first_call_place.hpp"
#include "fork_lock.hpp"
#include "frame_counts.hpp"
#include "gate_rounds.hpp"
#include "core_engines.hpp"
#include "noise_rates.hpp"
#include "record_plan.hpp"
#include "frame_small.hpp"
#include "long_rows.hpp"
#include "numpy_out.hpp"
#include "poisson_lanes.hpp"
#include "poisson_rows.hpp"
#include "repeat_rows.hpp"
#include "scratch_lease.hpp"
#include "sum_products.hpp"
#include "transpose_values.hpp"
#include "sum_texts.hpp"
#include "u128.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_FF_INLINE inline __attribute__((always_inline))
// GCC compiles a lambda without the target of the function around it, unless it is inlined there.
#define SDIM_FF_INLINE_LAMBDA __attribute__((always_inline))
// Asks for the cache line of p, to read it or to write it. A hint, so other compilers go without.
#define SDIM_FF_FETCH(p) __builtin_prefetch(p)
#define SDIM_FF_FETCH_TO(p) __builtin_prefetch(p, 1)
#if defined(__x86_64__)
#define SDIM_FF_X86 1
#define SDIM_FF_TARGET(x) __attribute__((target(x)))
// Clang discards the whole target attribute if it includes the GCC width preference.
#if defined(__clang__)
#define SDIM_FF_512 "avx512f,avx512bw,avx512dq,avx512vl,avx2,bmi,bmi2"
#else
#define SDIM_FF_512 "avx512f,avx512bw,avx512dq,avx512vl,avx2,bmi,bmi2,prefer-vector-width=512"
#endif
#endif
#else
#define SDIM_FF_INLINE __forceinline
#define SDIM_FF_INLINE_LAMBDA
#define SDIM_FF_FETCH(p) static_cast<void>(p)
#define SDIM_FF_FETCH_TO(p) static_cast<void>(p)
#endif

namespace sdim_native::frame_detail {
namespace nb = nanobind;

using sum_texts::mix;
using sum_texts::read_value;
using sum_texts::Term;
using sum_texts::Texts;

// The forms of a source (sdim._frame_draws), and the gate ids of sdim.
enum { kFlip, kPhase, kOne, kTwo, kFirstEvent };
enum { kH = 5, kHInv, kP, kPInv, kCnot, kCnotInv, kCz, kCzInv, kSwap, kM, kMX, kReset, kN1, kN2, kDetector, kObservable,
       kTick, kMul };
inline constexpr int kLanes = 8, kBatches = 4, kGroups = 8, kCoefficientBit = 12;
inline constexpr int kEvents = kGroups * kBatches * kLanes;    // of one round
inline constexpr int64_t kFillBlock = 1024;
inline constexpr int64_t kFillWords = 1024;    // so many words of fills are drawn and used at a time, above q = 2
inline constexpr int64_t kFewTiles = 8;    // up to here a call counts the events of a block without tables
inline constexpr int64_t kWindow = 4096;       // raw records that are written together, a multiple of 64
inline constexpr int64_t kFewShots = 8;     // up to here a fill is drawn for each shot alone
inline constexpr int64_t kMaxIndex = int64_t{1} << 29;
inline constexpr int64_t kFewTerms = 4;        // a sum of more terms adds up its products before it reduces them

inline uint64_t high(uint64_t x, uint64_t y) {      // floor(x * y / 2**64) for y < 2**32
    return ((x >> 32) * y + ((x & 0xFFFFFFFFu) * y >> 32)) >> 32;
}

SDIM_FF_INLINE uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

struct alignas(64) Lanes {
    uint64_t s[4][kLanes];

    static uint64_t offset(uint64_t pair) { return (uint64_t{5} << 61) + 32 * pair; }     // the stream D = 1

    SDIM_FF_INLINE void seed(uint64_t start, uint64_t gamma, uint64_t pair) {
        const uint64_t first = offset(pair);
        for (int k = 0; k < 4; ++k) {
            for (int lane = 0; lane < kLanes; ++lane) {
                s[k][lane] = mix(start + (first + static_cast<uint64_t>(4 * lane + k + 1)) * gamma);
            }
        }
    }

    // The same steps without their words.
    SDIM_FF_INLINE void skip(int64_t steps) {
#if defined(__GNUC__) || defined(__clang__)
        typedef uint64_t Eight __attribute__((vector_size(64)));
        Eight v[4];
        std::memcpy(v, s, sizeof v);
        Eight s0 = v[0], s1 = v[1], s2 = v[2], s3 = v[3];
        for (int64_t r = 0; r < steps; ++r) {
            const Eight t = s1 << 17;
            s2 ^= s0;
            s3 ^= s1;
            s1 ^= s2;
            s0 ^= s3;
            s2 ^= t;
            s3 = (s3 << 45) | (s3 >> 19);
        }
        v[0] = s0, v[1] = s1, v[2] = s2, v[3] = s3;
        std::memcpy(s, v, sizeof v);
#else
        for (; steps > 0; --steps) {
            for (int l = 0; l < kLanes; ++l) {
                const uint64_t t = s[1][l] << 17;
                s[2][l] ^= s[0][l];
                s[3][l] ^= s[1][l];
                s[1][l] ^= s[2][l];
                s[0][l] ^= s[3][l];
                s[2][l] ^= t;
                s[3][l] = rotl(s[3][l], 45);
            }
        }
#endif
    }

    // `steps` steps: word `lane` of step r goes to out[8 r + lane].
#if defined(__GNUC__) || defined(__clang__)
    // Keep all four words of each lane in registers. On AVX2 use two
    // four-lane vectors per step so the compiler need not split 512-bit shifts.
    template <int N = 1>
    SDIM_FF_INLINE void fill(uint64_t* out, int64_t steps) {
        typedef uint64_t Vec __attribute__((vector_size(64 / N)));
        Vec v[4][N];
        std::memcpy(v, s, sizeof v);
        for (int64_t r = 0; r < steps; ++r) {
            for (int i = 0; i < N; ++i) {
                Vec& s0 = v[0][i];
                Vec& s1 = v[1][i];
                Vec& s2 = v[2][i];
                Vec& s3 = v[3][i];
                const Vec x = s0 + s3, word = ((x << 23) | (x >> 41)) + s0, t = s1 << 17;
                std::memcpy(out + kLanes * r + i * (kLanes / N), &word, sizeof word);
                s2 ^= s0;
                s3 ^= s1;
                s1 ^= s2;
                s0 ^= s3;
                s2 ^= t;
                s3 = (s3 << 45) | (s3 >> 19);
            }
        }
        std::memcpy(s, v, sizeof v);
    }
#else
    template <int N = 1>
    void fill(uint64_t* out, int64_t steps) {
        for (int64_t r = 0; r < steps; ++r) {
            for (int l = 0; l < kLanes; ++l) {
                out[kLanes * r + l] = rotl(s[0][l] + s[3][l], 23) + s[0][l];
                const uint64_t t = s[1][l] << 17;
                s[2][l] ^= s[0][l];
                s[3][l] ^= s[1][l];
                s[1][l] ^= s[2][l];
                s[0][l] ^= s[3][l];
                s[2][l] ^= t;
                s[3][l] = rotl(s[3][l], 45);
            }
        }
    }
#endif
};

// The candidates of a group whose shot, a 16-bit field & mask, is one of from .. from + count - 1: candidate 8 b + k has field b
// of word k, and bit 8 b + k of the result. A wanted range that begins before the tile has a `from` below 0, modulo 2**64.
SDIM_FF_INLINE uint32_t wanted(const uint64_t* words, uint64_t mask, uint64_t from, uint64_t count) {
#if defined(__GNUC__) || defined(__clang__)
    typedef uint64_t Eight __attribute__((vector_size(64)));
    Eight w, found = {};
    std::memcpy(&w, words, sizeof w);
    Eight bit = {1, 2, 4, 8, 16, 32, 64, 128};
    for (int b = 0; b < kBatches; ++b, bit <<= 8) {
        found |= reinterpret_cast<Eight>(((w >> (16 * b)) & mask) - from < count) & bit;
    }
    uint64_t all = 0;
    for (int k = 0; k < kLanes; ++k) all |= found[k];
    return static_cast<uint32_t>(all);
#else
    uint32_t all = 0;
    for (int i = 0; i < kBatches * kLanes; ++i) {
        all |= static_cast<uint32_t>((words[i & 7] >> (16 * (i >> 3)) & mask) - from < count) << i;
    }
    return all;
#endif
}

// The digits of whole fills at q > 2, as draw() of the rings below gives them one fill at a time. A fill has `width` words, a multiple
// of 8, and digit s of a word is for shot width * s + (its place). With x = 2^32 h + l one step needs the products q h and q l
// alone, which give the digit and q x mod 2^64. `out` has a row of `stride` units for each fill, with a value for each shot, or at
// Trits two words of bits.
#ifdef SDIM_FF_X86
SDIM_FF_TARGET("avx512f,avx512bw,avx512dq,avx512vl,avx2")
SDIM_FF_INLINE __m512i next_digits(__m512i& x, __m512i q) {
    const __m512i low = _mm512_mul_epu32(x, q),
                  top = _mm512_add_epi64(_mm512_mul_epu32(_mm512_srli_epi64(x, 32), q), _mm512_srli_epi64(low, 32));
    x = _mm512_mask_shuffle_epi32(low, 0xAAAA, top, _MM_PERM_CCAA);
    return _mm512_srli_epi64(top, 32);
}

SDIM_FF_TARGET("avx2")
SDIM_FF_INLINE __m256i next_digits(__m256i& x, __m256i q) {
    const __m256i low = _mm256_mul_epu32(x, q),
                  top = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(x, 32), q), _mm256_srli_epi64(low, 32));
    x = _mm256_blend_epi32(low, _mm256_slli_epi64(top, 32), 0xAA);
    return _mm256_srli_epi64(top, 32);
}

// B groups of 8 words at once, so that the products of one don't wait for those of another.
template <int B, class T>
SDIM_FF_TARGET("avx512f,avx512bw,avx512dq,avx512vl,avx2")
SDIM_FF_INLINE void digit_groups(const uint64_t* words, int64_t width, uint64_t q, T* const* out) {
    const __m512i by = _mm512_set1_epi64(static_cast<int64_t>(q));
    __m512i x[B];
    for (int b = 0; b < B; ++b) x[b] = _mm512_loadu_si512(words + 8 * b);
    for (int64_t s = 0; s < 64; s += width) {
        for (int b = 0; b < B; ++b) {
            const __m512i d = next_digits(x[b], by);
            if constexpr (sizeof(T) == 1) {
                _mm_storel_epi64(reinterpret_cast<__m128i*>(out[b] + s), _mm512_cvtepi64_epi8(d));
            } else if constexpr (sizeof(T) == 2) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b] + s), _mm512_cvtepi64_epi16(d));
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b] + s), _mm512_cvtepi64_epi32(d));
            }
        }
    }
}

template <class T>
SDIM_FF_TARGET("avx512f,avx512bw,avx512dq,avx512vl,avx2")
void draw_fills_avx512(const uint64_t* words, int64_t fills, int64_t width, uint64_t q, T* out, int64_t stride) {
    const int64_t each = width / 8, groups = fills * each;
    T* to[4];
    int64_t g = 0;
    for (; g + 4 <= groups; g += 4) {
        for (int b = 0; b < 4; ++b) to[b] = out + (g + b) / each * stride + (g + b) % each * 8;
        digit_groups<4>(words + 8 * g, width, q, to);
    }
    for (; g < groups; ++g) {
        to[0] = out + g / each * stride + g % each * 8;
        digit_groups<1>(words + 8 * g, width, q, to);
    }
}

template <class T>
SDIM_FF_TARGET("avx2")
void draw_fills_avx2(const uint64_t* words, int64_t fills, int64_t width, uint64_t q, T* out, int64_t stride) {
    const __m256i by = _mm256_set1_epi64x(static_cast<int64_t>(q)), even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    for (int64_t f = 0; f < fills; ++f) {
        for (int64_t g = 0; g < width; g += 8) {
            T* const to = out + f * stride + g;
            __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(words + f * width + g)),
                    y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(words + f * width + g + 4));
            for (int64_t s = 0; s < 64; s += width) {
                const __m128i a = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(next_digits(x, by), even)),
                              b = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(next_digits(y, by), even));
                auto* const row = reinterpret_cast<__m128i*>(to + s);
                if constexpr (sizeof(T) == 1) {
                    const __m128i two = _mm_packus_epi32(a, b);
                    _mm_storel_epi64(row, _mm_packus_epi16(two, two));
                } else if constexpr (sizeof(T) == 2) {
                    _mm_storeu_si128(row, _mm_packus_epi32(a, b));
                } else {
                    _mm_storeu_si128(row, a);
                    _mm_storeu_si128(row + 1, b);
                }
            }
        }
    }
}

// At q = 3 a fill has 8 words. Byte s of `held` in a lane is digit s of its word.
SDIM_FF_TARGET("avx512f,avx512bw,avx512dq,avx512vl,avx2")
inline void draw_trits_avx512(const uint64_t* words, int64_t fills, uint64_t* out, int64_t stride) {
    const __m512i by = _mm512_set1_epi64(3), ones = _mm512_set1_epi8(1), place = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    for (int64_t k = 0; k < fills; k += 4) {
        const int now = static_cast<int>(std::min<int64_t>(4, fills - k));
        __m512i x[4], held[4];
        for (int b = 0; b < now; ++b) x[b] = _mm512_loadu_si512(words + 8 * (k + b)), held[b] = _mm512_setzero_si512();
        for (unsigned s = 0; s < 64; s += 8) {
            for (int b = 0; b < now; ++b) held[b] = _mm512_or_si512(held[b], _mm512_slli_epi64(next_digits(x[b], by), s));
        }
        for (int b = 0; b < now; ++b) {
            const __m512i one = _mm512_and_si512(held[b], ones), two = _mm512_and_si512(_mm512_srli_epi64(held[b], 1), ones);
            out[(k + b) * stride] = static_cast<uint64_t>(_mm512_reduce_or_epi64(_mm512_sllv_epi64(one, place)));
            out[(k + b) * stride + 1] = static_cast<uint64_t>(_mm512_reduce_or_epi64(_mm512_sllv_epi64(two, place)));
        }
    }
}

SDIM_FF_TARGET("avx2")
inline void draw_trits_avx2(const uint64_t* words, int64_t fills, uint64_t* out, int64_t stride) {
    const __m256i by = _mm256_set1_epi64x(3), ones = _mm256_set1_epi8(1);
    const __m256i place[2] = {_mm256_setr_epi64x(0, 1, 2, 3), _mm256_setr_epi64x(4, 5, 6, 7)};
    for (int64_t k = 0; k < fills; ++k) {
        __m256i x[2], held[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()}, one = held[0], two = held[0];
        for (int b = 0; b < 2; ++b) x[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(words + 8 * k + 4 * b));
        for (int s = 0; s < 64; s += 8) {
            for (int b = 0; b < 2; ++b) held[b] = _mm256_or_si256(held[b], _mm256_slli_epi64(next_digits(x[b], by), s));
        }
        for (int b = 0; b < 2; ++b) {
            one = _mm256_or_si256(one, _mm256_sllv_epi64(_mm256_and_si256(held[b], ones), place[b]));
            two = _mm256_or_si256(two, _mm256_sllv_epi64(_mm256_and_si256(_mm256_srli_epi64(held[b], 1), ones), place[b]));
        }
        alignas(32) uint64_t a[4], c[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(a), one);
        _mm256_store_si256(reinterpret_cast<__m256i*>(c), two);
        out[k * stride] = a[0] | a[1] | a[2] | a[3];
        out[k * stride + 1] = c[0] | c[1] | c[2] | c[3];
    }
}
#endif

// --------------------------------------------------------------------------
// Rows of W words of 64 shots each. `Unit` is what a row is made of, and kUnits their number for 64 shots.

struct Bits {
    using Unit = uint64_t;
    using Value = uint64_t;     // of a row of shots: 64 bits, and at q > 2 one value
    static constexpr int kUnits = 1;
    uint64_t q = 2;

    SDIM_FF_INLINE void add(Unit* a, const Unit* b, int n) const {
        for (int i = 0; i < n; ++i) a[i] ^= b[i];
    }
    SDIM_FF_INLINE void subtract(Unit* a, const Unit* b, int n) const { add(a, b, n); }
    SDIM_FF_INLINE void negate(Unit*, int) const {}
    SDIM_FF_INLINE void scale(Unit*, uint64_t, int) const {}
    SDIM_FF_INLINE void add_at(Unit* a, int64_t shot, uint64_t v) const { a[shot >> 6] ^= v << (shot & 63); }
    // The units of a fill for 64 shots from its words.
    SDIM_FF_INLINE void draw(const uint64_t* words, int, Unit* out) const { out[0] = words[0]; }
    static bool draw_all(const uint64_t*, int64_t, int64_t, Unit*, int64_t) { return false; }
    SDIM_FF_INLINE void add_constant(Unit* a, uint64_t v, int n) const {
        for (int i = 0; i < n; ++i) a[i] ^= ~(v - 1);
    }
    // The same with any values for the shots outside from .. to - 1.
    SDIM_FF_INLINE void draw_some(const uint64_t* words, int width, Unit* out, int, int) const { draw(words, width, out); }
    static uint64_t value(const Unit* a, int64_t shot) { return a[shot >> 6] >> (shot & 63) & 1; }
};

struct Trits {      // the first word has the shots with 1, the second those with 2
    using Unit = uint64_t;
    using Value = uint8_t;
    static constexpr int kUnits = 2;
    uint64_t q = 3;
    Isa isa = Isa::scalar;

    // The draw() of `fills` fills, whose rows are `stride` units apart. False if the instructions of `isa` have nothing better.
    bool draw_all(const uint64_t* words, int64_t fills, int64_t width, Unit* out, int64_t stride) const {
#ifdef SDIM_FF_X86
        if (width == 8 && isa == Isa::avx512) return draw_trits_avx512(words, fills, out, stride), true;
        if (width == 8 && isa == Isa::avx2) return draw_trits_avx2(words, fills, out, stride), true;
#endif
        (void)words, (void)fills, (void)width, (void)out, (void)stride;
        return false;
    }

    static SDIM_FF_INLINE void sum(uint64_t& a0, uint64_t& a1, uint64_t b0, uint64_t b1) {
        const uint64_t na = ~(a0 | a1), nb_ = ~(b0 | b1);
        const uint64_t r0 = (a0 & nb_) | (b0 & na) | (a1 & b1), r1 = (a1 & nb_) | (b1 & na) | (a0 & b0);
        a0 = r0;
        a1 = r1;
    }
    SDIM_FF_INLINE void add(Unit* a, const Unit* b, int n) const {
        for (int i = 0; i < n; i += 2) sum(a[i], a[i + 1], b[i], b[i + 1]);
    }
    SDIM_FF_INLINE void subtract(Unit* a, const Unit* b, int n) const {
        for (int i = 0; i < n; i += 2) sum(a[i], a[i + 1], b[i + 1], b[i]);
    }
    SDIM_FF_INLINE void add_constant(Unit* a, uint64_t v, int n) const {
        const uint64_t one = v == 1 ? ~uint64_t{0} : 0, two = v == 2 ? ~uint64_t{0} : 0;
        for (int i = 0; i < n; i += 2) sum(a[i], a[i + 1], one, two);
    }
    SDIM_FF_INLINE void negate(Unit* a, int n) const {
        for (int i = 0; i < n; i += 2) std::swap(a[i], a[i + 1]);
    }
    SDIM_FF_INLINE void scale(Unit* a, uint64_t v, int n) const {
        if (v == 2) negate(a, n);
    }
    SDIM_FF_INLINE void add_at(Unit* a, int64_t shot, uint64_t v) const {
        const uint64_t bit = uint64_t{1} << (shot & 63);
        Unit* w = a + 2 * (shot >> 6);
        sum(w[0], w[1], v == 1 ? bit : 0, v == 2 ? bit : 0);
    }
    SDIM_FF_INLINE void draw(const uint64_t* words, int width, Unit* out) const {
        uint64_t x[64], one = 0, two = 0;
        std::memcpy(x, words, 8 * static_cast<size_t>(width));
        for (int s = 0; s < 64; s += width) {
            for (int i = 0; i < width; ++i) {
                const uint64_t v = high(x[i], 3);
                x[i] *= 3;
                one |= (v & 1) << (s + i);
                two |= (v >> 1) << (s + i);
            }
        }
        out[0] = one;
        out[1] = two;
    }
    SDIM_FF_INLINE void draw_some(const uint64_t* words, int width, Unit* out, int from, int to) const {
        out[0] = out[1] = 0;
        for (int s = from; s < to; ++s) {
            uint64_t x = words[s % width];
            for (int k = s / width; k > 0; --k) x *= 3;
            const uint64_t v = high(x, 3);
            out[0] |= (v & 1) << s;
            out[1] |= (v >> 1) << s;
        }
    }
    static uint64_t value(const Unit* a, int64_t shot) {
        const Unit* w = a + 2 * (shot >> 6);
        return (w[0] >> (shot & 63) & 1) + 2 * (w[1] >> (shot & 63) & 1);
    }
    // The values of `words` words of shots.
    static SDIM_FF_INLINE void values(const Unit* a, int words, Value* out) {
        for (int w = 0; w < words; ++w) {
            const uint64_t one = a[2 * w], two = a[2 * w + 1];
            for (int k = 0; k < 64; k += 8) {
                if constexpr (std::endian::native == std::endian::little) {
                    const uint64_t bytes = bytes_of_bits(one >> k) + 2 * bytes_of_bits(two >> k);
                    std::memcpy(out + 64 * w + k, &bytes, 8);
                } else {
                    for (int i = k; i < k + 8; ++i) out[64 * w + i] = static_cast<Value>((one >> i & 1) + 2 * (two >> i & 1));
                }
            }
        }
    }
};

template <class T>
struct Residues {
    using Unit = T;
    using Value = T;
    static constexpr int kUnits = 64;
    uint64_t q;
    Isa isa = Isa::scalar;

    // As Trits::draw_all.
    bool draw_all(const uint64_t* words, int64_t fills, int64_t width, Unit* out, int64_t stride) const {
#ifdef SDIM_FF_X86
        if (width % 8 == 0 && isa == Isa::avx512) return draw_fills_avx512(words, fills, width, q, out, stride), true;
        if (width % 8 == 0 && isa == Isa::avx2) return draw_fills_avx2(words, fills, width, q, out, stride), true;
#endif
        (void)words, (void)fills, (void)width, (void)out, (void)stride;
        return false;
    }

    SDIM_FF_INLINE void add(Unit* a, const Unit* b, int n) const {
        const T m = static_cast<T>(q);
        for (int i = 0; i < n; ++i) {
            const T t = static_cast<T>(a[i] + b[i]);
            a[i] = std::min(t, static_cast<T>(t - m));      // t - m wraps to a large number if t < m
        }
    }
    SDIM_FF_INLINE void subtract(Unit* a, const Unit* b, int n) const {
        const T m = static_cast<T>(q);
        for (int i = 0; i < n; ++i) {
            const T t = static_cast<T>(a[i] - b[i]);
            a[i] = std::min(t, static_cast<T>(t + m));
        }
    }
    SDIM_FF_INLINE void add_constant(Unit* a, uint64_t v, int n) const {
        const T m = static_cast<T>(q), b = static_cast<T>(v);
        for (int i = 0; i < n; ++i) {
            const T t = static_cast<T>(a[i] + b);
            a[i] = std::min(t, static_cast<T>(t - m));
        }
    }
    SDIM_FF_INLINE void negate(Unit* a, int n) const {
        const T m = static_cast<T>(q);
        for (int i = 0; i < n; ++i) a[i] = a[i] ? static_cast<T>(m - a[i]) : T{0};
    }
    SDIM_FF_INLINE void scale(Unit* a, uint64_t v, int n) const {
        scale_values(a, v, n, q);
    }
    SDIM_FF_INLINE void add_at(Unit* a, int64_t shot, uint64_t v) const {
        const uint64_t t = a[shot] + v;
        a[shot] = static_cast<T>(t >= q ? t - q : t);
    }
    SDIM_FF_INLINE void draw(const uint64_t* words, int width, Unit* out) const {
        uint64_t x[64];
        std::memcpy(x, words, 8 * static_cast<size_t>(width));
        for (int s = 0; s < 64; s += width) {
            for (int i = 0; i < width; ++i) {
                out[s + i] = static_cast<T>(high(x[i], q));
                x[i] *= q;
            }
        }
    }
    SDIM_FF_INLINE void draw_some(const uint64_t* words, int width, Unit* out, int from, int to) const {
        std::memset(out, 0, kUnits * sizeof(Unit));
        for (int s = from; s < to; ++s) {
            uint64_t x = words[s % width];
            for (int k = s / width; k > 0; --k) x *= q;
            out[s] = static_cast<T>(high(x, q));
        }
    }
    static uint64_t value(const Unit* a, int64_t shot) { return a[shot]; }
    static SDIM_FF_INLINE void values(const Unit* a, int words, Value* out) {
        std::memcpy(out, a, 64 * static_cast<size_t>(words) * sizeof(Unit));
    }
};

// --------------------------------------------------------------------------
// The circuit.

// The noise gates of a form and rate class that can fire, in circuit order. Those of one row of the store share a run.
struct Group {
    struct Run {
        int64_t first;  // its first gate
        uint32_t at;    // the number of gates before it that are not noise
        uint32_t kind;  // index into the kinds of sdim._frame_forward
    };
    using Pair = GatePair;
    static constexpr int kGuide = 8;
    std::vector<Pair> pairs;
    std::vector<Run> runs;
    std::vector<uint32_t> guide;    // the run of every 2**kGuide-th gate

    // The rounds of a loop after the second one, which is pairs stored .. stored + size - 1 and runs runs_begin .. runs_end - 1.
    // They have the numbers from `first` on, and each has its gates `gates` later than the one before.
    struct Fold {
        int64_t first, size, times, gates;
        size_t stored, runs_begin, runs_end;
        int64_t before;     // the gates of all folds up to and with this one
    };
    std::vector<Fold> folds;

    int64_t size() const { return static_cast<int64_t>(pairs.size()) + (folds.empty() ? 0 : folds.back().before); }
    // Room for a new run of n > 0 gates.
    SDIM_FIRST_CALL Pair* add(int64_t n, uint32_t at, uint32_t kind, size_t hint = 0) {
        const size_t old = pairs.size(), end = old + static_cast<size_t>(n);
        if (runs.empty() || runs.back().at != at || runs.back().kind != kind) {
            runs.push_back({static_cast<int64_t>(old), at, kind});
        }
        if (pairs.capacity() < end) {
            const size_t next = std::max(end, 2 * old);
            if (old >= 1024 && hint > next) {
                // Only after a thousand actual sites have already entered this group. A cold
                // first shot otherwise copies and faults in several successive arrays.
                try {
                    pairs.reserve(hint);
                } catch (const std::bad_alloc&) {
                    pairs.reserve(next);
                }
            } else {
                pairs.reserve(next);
            }
        }
        pairs.resize(end);
        while (guide.size() << kGuide < end) guide.push_back(static_cast<uint32_t>(runs.size() - 1));
        return pairs.data() + old;
    }
    // The same without the qudits, behind `before` gates.
    void add_run(int64_t before, int64_t n, uint32_t kind) {
        if (runs.empty() || runs.back().kind != kind) runs.push_back({before, 0, kind});
        while (static_cast<int64_t>(guide.size()) << kGuide < before + n) guide.push_back(static_cast<uint32_t>(runs.size() - 1));
    }
    // Appends the gates from number `pairs_before` on and the runs from `runs_before` on `times` more, each time `gates` later.
    void repeat(size_t pairs_before, size_t runs_before, int64_t times, int64_t gates) {
        const auto size = static_cast<int64_t>(pairs.size() - pairs_before);
        if (size == 0) return;
        repeat_rows(pairs, pairs_before, times);
        repeat_rows(runs, runs_before, times, [&](const Run& r, int64_t k) {
            return Run{r.first + k * size, static_cast<uint32_t>(r.at + k * gates), r.kind};
        });
        add_guide(guide.empty() ? 0 : guide.back());
    }
    // For the gates that have none yet, from run r on.
    void add_guide(size_t r) {
        for (size_t i = guide.size() << kGuide; i < pairs.size(); i += size_t{1} << kGuide) {
            while (r + 1 < runs.size() && runs[r + 1].first <= static_cast<int64_t>(i)) ++r;
            guide.push_back(static_cast<uint32_t>(r));
        }
    }
    // The same as a fold.
    void fold(size_t pairs_before, size_t runs_before, int64_t times, int64_t gates) {
        const auto each = static_cast<int64_t>(pairs.size() - pairs_before);
        if (each == 0) return;
        folds.push_back({size(), each, times, gates, pairs_before, runs_before, runs.size(), size() - static_cast<int64_t>(pairs.size()) + each * times});
    }
    // With no folds.
    Group written() const {
        Group out;
        out.pairs.reserve(static_cast<size_t>(size()));
        size_t pair = 0, next = 0;
        const auto take = [&](size_t pairs_end, size_t runs_end) {
            const auto shift = static_cast<int64_t>(out.pairs.size() - pair);
            out.pairs.insert(out.pairs.end(), pairs.begin() + static_cast<std::ptrdiff_t>(pair), pairs.begin() + static_cast<std::ptrdiff_t>(pairs_end));
            for (; next < runs_end; ++next) out.runs.push_back({runs[next].first + shift, runs[next].at, runs[next].kind});
            pair = pairs_end;
        };
        for (const Fold& f : folds) {
            take(f.stored + static_cast<size_t>(f.size), f.runs_end);
            out.repeat(out.pairs.size() - static_cast<size_t>(f.size), out.runs.size() - (f.runs_end - f.runs_begin), f.times, f.gates);
        }
        take(pairs.size(), runs.size());
        out.guide.clear();
        out.add_guide(0);
        return out;
    }
    struct Site {
        uint32_t at, kind;
        size_t pair;
    };
    SDIM_FF_INLINE Site site(uint64_t i) const {
        if (folds.empty()) {
            const Run& r = run(i);
            return {r.at, r.kind, static_cast<size_t>(i)};
        }
        return folded_site(static_cast<int64_t>(i));
    }
    Site folded_site(int64_t i) const {
        const auto after = std::upper_bound(folds.begin(), folds.end(), i, [](int64_t v, const Fold& f) { return v < f.first; });
        int64_t later = 0;
        if (after != folds.begin()) {
            const Fold& f = after[-1];
            if (i < f.first + f.size * f.times) {
                later = ((i - f.first) / f.size + 1) * f.gates;
                i = static_cast<int64_t>(f.stored) + (i - f.first) % f.size;
            } else {
                i -= f.before;
            }
        }
        const Run& r = run(static_cast<uint64_t>(i));
        return {static_cast<uint32_t>(r.at + later), r.kind, static_cast<size_t>(i)};
    }
    SDIM_FF_INLINE const Run& run(uint64_t i) const {
        size_t r = guide[i >> kGuide];
        while (r + 1 < runs.size() && runs[r + 1].first <= static_cast<int64_t>(i)) ++r;
        return runs[r];
    }
};

struct Block {
    int32_t form, words;    // value words of an event
    int64_t group, first, count;
    bool every, equal;      // one event in every shot, all rates equal
    double mean;            // of the candidates in a tile
    size_t counts = 0;      // of Plan::counts once that is made, unless `every`
};

struct Kind {
    uint64_t keep = 0;      // a candidate is kept below this
    bool all = true;        // or always
    int32_t rank = 0;       // of a uniform first event: 1, 2 or 4 coefficients, and `phase` for Z^a
    bool phase = false, stars = false;
    int32_t bits = 0;       // of the choice table, with its cells from `cell` on and its rows from `row` on
    int64_t cell = 0, row = 0;
};

struct Event {
    uint32_t a, b;
    int32_t shot;           // in the run
    uint32_t v[4];
};

using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U64 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// The (channel, first event) keys that a block of first events has seen in a tile.
struct Seen {
    std::vector<uint64_t> key;
    std::vector<uint32_t> mark;
    uint32_t stamp = 0;
    std::vector<uint64_t> bits;

    void start(int64_t n) {
        size_t size = 16;
        while (size < 2 * static_cast<size_t>(n)) size *= 2;
        if (key.size() < size) {
            key.assign(size, 0);
            mark.assign(size, 0);
            stamp = 0;
        }
        if (++stamp == 0) {
            std::fill(mark.begin(), mark.end(), 0u);
            stamp = 1;
        }
    }
    bool add(uint64_t k) {
        const size_t mask = key.size() - 1;
        size_t slot = static_cast<size_t>(k * 0x9E3779B97F4A7C15ull >> 20) & mask;
        while (mark[slot] == stamp) {
            if (key[slot] == k) return false;
            slot = (slot + 1) & mask;
        }
        mark[slot] = stamp;
        key[slot] = k;
        return true;
    }
};

struct Circuit {
    int64_t n = 0, q = 2, records = 0;
    std::vector<Group::Pair> gates;             // the qudits, and for a MUL the number of its factor
    std::vector<GateRun> gate_runs;
    std::vector<GateRounds> rounds;             // of gate_runs, the last one first, if `loops`
    bool loops = false;                         // whether the loops of the circuit say all rounds of its gates
    std::vector<uint64_t> factors;              // a and its inverse for each MUL, whose b is its number
    std::vector<Group> groups;                  // by form and rate class
    std::vector<Term> terms;                    // of the detectors, then of the observables
    std::vector<int64_t> ends;
    int64_t detectors = 0;
    bool only_relations = false;                // each column is a constant without noise
    std::vector<Group> spare_groups;            // empty ones with room, see Room

    SDIM_FIRST_CALL void add_group() {
        if (spare_groups.empty()) {
            groups.emplace_back();
        } else {
            groups.push_back(std::move(spare_groups.back()));
            spare_groups.pop_back();
        }
    }

    // Empties it, but keeps the memory of its arrays.
    void clear() {
        n = records = detectors = 0;
        only_relations = false;
        q = 2;
        gates.clear();
        gate_runs.clear();
        rounds.clear();
        loops = false;
        factors.clear();
        terms.clear();
        ends.clear();
        while (!groups.empty()) {
            Group& g = groups.back();
            g.pairs.clear();
            g.runs.clear();
            g.guide.clear();
            g.folds.clear();
            spare_groups.push_back(std::move(g));
            groups.pop_back();
        }
    }
    size_t bytes() const {
        size_t all = gates.capacity() * sizeof(Group::Pair) + gate_runs.capacity() * sizeof(GateRun) + factors.capacity() * 8 +
                     terms.capacity() * sizeof(Term) + ends.capacity() * 8;
        for (const std::vector<Group>* some : {&groups, &spare_groups}) {
            for (const Group& g : *some) {
                all += g.pairs.capacity() * sizeof(Group::Pair) + g.runs.capacity() * sizeof(Group::Run) + g.guide.capacity() * 4;
            }
        }
        return all;
    }

    // Room for n gates of a code.
    SDIM_FIRST_CALL Group::Pair* add(uint32_t code, int64_t n) {
        const size_t old = gates.size();
        gates.resize(old + static_cast<size_t>(n));
        if (!gate_runs.empty() && gate_runs.back().code == code) {
            gate_runs.back().end = gates.size();
        } else {
            gate_runs.push_back({code, gates.size()});
        }
        return gates.data() + old;
    }
};

// --------------------------------------------------------------------------
// The run.

// The rest of a block of fills that no fill has, as one linear map of the state of a generator over GF(2). The map is a sum of a
// row for each group of 4 bits. A plan makes it when a tile first draws a second word of shots.
class FillJump {
public:
    void apply(Lanes& lanes, int64_t steps) {
        made_.call([&] { make(steps); });
        for (int lane = 0; lane < kLanes; ++lane) {
            uint64_t to[4] = {};
            const uint64_t* row = rows_.data();
            for (int k = 0; k < 4; ++k) {
                uint64_t word = lanes.s[k][lane];
                for (int i = 0; i < 16; ++i, row += 64, word >>= 4) {
                    const uint64_t* from = row + 4 * (word & 15);
                    for (int j = 0; j < 4; ++j) to[j] ^= from[j];
                }
            }
            for (int k = 0; k < 4; ++k) lanes.s[k][lane] = to[k];
        }
    }

private:
    void make(int64_t steps) {
        std::vector<uint64_t> rows(size_t{64} * 64);
        for (int bit = 0; bit < 256; bit += kLanes) {       // the states with one bit
            Lanes lanes{};
            for (int lane = 0; lane < kLanes; ++lane) lanes.s[bit / 64][lane] = uint64_t{1} << (bit + lane) % 64;
            lanes.skip(steps);
            for (int lane = 0; lane < kLanes; ++lane) {
                const int at = bit + lane;
                for (int value = 0; value < 16; ++value) {
                    if (!(value >> at % 4 & 1)) continue;
                    for (int k = 0; k < 4; ++k) rows[static_cast<size_t>(at / 4 * 64 + 4 * value + k)] ^= lanes.s[k][lane];
                }
            }
        }
        rows_ = std::move(rows);
    }

    sdim_native::Once<> made_;
    std::vector<uint64_t> rows_;
};
inline constexpr int64_t kJump = 512;      // steps from which the map is faster

struct Plan {
    Circuit circuit;
    std::vector<Block> blocks;
    std::vector<Kind> kinds;
    std::vector<uint64_t> cells;        // threshold and alias of each cell of the choice tables
    std::vector<uint32_t> choices;      // four exponents for each row
    std::vector<QuickCounts> counts;    // of the means of the blocks, see FrameForward::set_counts
    int64_t shots = 64;                 // of a tile
    int64_t fill_width = 1;             // words of a fill for 64 shots
    int64_t per_word = 1;               // coefficients from one word
    std::vector<std::array<uint64_t, 3>> means;     // of the blocks as integers in units of 2**-128, or empty
    // For a circuit object: the circuit above has only its sizes, and its groups have no gates.
    const CircuitCore* core = nullptr;
    CoreRuns runs;
    std::vector<int64_t> group_sizes;
    bool by_run = false;                // whether the groups have the kinds of their gates, in runs, which first events need
    std::vector<std::pair<int32_t, uint32_t>> noise;    // by kind of the circuit object: the group, or -1, and the kind here
    // From run `quiet` on, no gate brings a Z part to an X part and no measurement reads one. Those runs leave the Z parts out, and
    // the tile only draws the first `live_fills` fills, or all of them below 0. find_quiet sets both.
    int64_t quiet = std::numeric_limits<int64_t>::max(), live_fills = -1;
    std::shared_ptr<FillJump> fill_jump = std::make_shared<FillJump>();     // over the end of the last block of fills
};

// --------------------------------------------------------------------------
// What every source and fill adds to the columns, from one sweep backwards through the gates.

// A multiple of a set of columns.
struct Reach {
    uint32_t set = 0, scale = 1;        // set 0 is empty
};

struct Table {
    std::vector<uint32_t> ends{0, 0};   // set i has the places ends[i] .. ends[i + 1] - 1
    std::vector<uint32_t> places;       // of a column in a row: see `place`
    std::vector<uint32_t> coefs;        // of the places, at q > 2
    std::vector<uint64_t> bits;         // or set i is the row i of `words` words, at q = 2 for sets with many columns
    int64_t words = 0;                  // 0 for places
    std::unique_ptr<LongRows> long_rows;    // at q > 2, of the sets that noise or a fill uses and that reach many columns
    struct Sources {
        int rank = 0;                   // stored components per site
        int step = 1;                   // 2 if only X can reach any column
        std::vector<uint32_t> sets, scales;     // of X_a, Z_a, X_b, Z_b for each gate
        std::vector<uint64_t> signs;           // instead of scales when every multiplier is 1 or -1
        bool negative(size_t i) const { return (signs[i >> 6] >> (i & 63)) & 1; }
        void multiplier(size_t i, uint32_t value, uint64_t q) {
            if (!scales.empty()) {
                scales[i] = value;
            } else if (value + 1 == q) {
                if (signs.empty()) signs.resize((sets.size() + 63) >> 6);
                signs[i >> 6] |= uint64_t{1} << (i & 63);
            } else {
                scales.resize(sets.size(), 1);
                if (!signs.empty()) {
                    for (size_t j = 0; j < sets.size(); ++j) {
                        if (negative(j)) scales[j] = static_cast<uint32_t>(q - 1);
                    }
                    std::vector<uint64_t>().swap(signs);
                }
                scales[i] = value;
            }
        }
        std::vector<uint64_t> bounds;           // at q = 2, for gates of unequal rates: Kind::keep - 1, or 2^64 - 1 for `all`
        std::vector<uint32_t> kinds;            // at q = 2, the kinds of gates of first events with a choice table
        uint32_t active = 15;
        uint32_t common = UINT32_MAX;
    };
    std::vector<Sources> groups;
    std::vector<uint8_t> paulis;        // at q = 2, bit k is on if row i of Plan::choices has exponent k
    struct Fill {
        int64_t index;
        Reach reach;
    };
    std::vector<Fill> fills;            // those that reach a column
    int64_t fill_places = 0;            // the sum of their sizes

    // For many qubit shots, look up the places of a Pauli in one word. Its five low
    // 12-bit fields are places in the padded row, the top four bits their count.
    // A group uses the ordinary sets if any combination is longer.
    struct Combinations {
        std::unique_ptr<uint64_t[]> entries;
        int pairs = 0;  // 0 for complete masks, otherwise the number of X,Z pairs per gate.
    };
    bool frequent_paulis = false;
    uint64_t combine_once = 0, combine_total = 0;       // shots of one call or of all that make the lookup, see set_combine
    mutable std::atomic<uint64_t> eligible_shots{0};
    mutable sdim_native::ForkLock combine_lock;         // of the call that makes the lookup, which has no GIL
    mutable std::atomic<bool> combined{false};          // made, or given up. Set last, after the lookup itself.
    mutable std::unique_ptr<Combinations[]> combinations;
    mutable std::atomic<size_t> combination_bytes{0};

    bool combine(const Sources& s, uint64_t* out) const {
        constexpr uint64_t fields = (uint64_t{1} << 60) - 1;
        // The inputs share no places and their lengths sum to at most five.
        // The order is immaterial because scatter_short XORs every listed bit into the same shot.
        const auto join = [](uint64_t a, uint64_t b) {
            return (a + (b & ~fields)) | ((b & fields) << (12 * (a >> 60)));
        };
        // Symmetric difference of two sorted words, keeping the result sorted for the next merge.
        const auto merge = [](uint64_t a, uint64_t b, uint64_t& result) {
            unsigned left = static_cast<unsigned>(a >> 60), right = static_cast<unsigned>(b >> 60);
            a &= fields;
            b &= fields;
            uint64_t word = 0;
            unsigned n = 0;
            while (left && right) {
                const uint64_t x = a & 4095, y = b & 4095;
                if (x != y) {
                    if (n == 5) return false;
                    word |= std::min(x, y) << (12 * n++);
                }
                if (x <= y) { a >>= 12; --left; }
                if (y <= x) { b >>= 12; --right; }
            }
            if (n + left + right > 5) return false;
            result = word | ((a | b) << (12 * n)) | (uint64_t{n + left + right} << 60);
            return true;
        };
        const unsigned masks = 1u << s.rank;
        for (size_t i = 0; i < s.sets.size(); i += s.rank, out += masks) {
            out[0] = 0;
            // A shared place sets the same bit in both filters. A collision only costs a merge.
            uint64_t seen[2] = {};
            for (int k = 0; k < s.rank; ++k) {
                const auto set = s.sets[i + k];
                const auto lo = ends[set], hi = ends[set + 1];
                if (hi - lo > 5 || (hi != lo && places[hi - 1] >= 4096)) return false;
                uint64_t word = uint64_t{hi - lo} << 60;
                for (auto j = lo; j < hi; ++j) {
                    const uint64_t p = places[j];
                    word |= p << (12 * (j - lo));
                    seen[k & 1] |= uint64_t{1} << (p & 63);
                }
                out[1u << k] = word;
            }
            if (seen[0] & seen[1]) {
                for (unsigned bit = 2; bit < masks; bit *= 2) {
                    for (unsigned prev = 1; prev < bit; ++prev) {
                        if (!merge(out[prev], out[bit], out[bit + prev])) return false;
                    }
                }
            } else if (s.rank == 2) {
                if ((out[1] >> 60) + (out[2] >> 60) > 5) return false;
                out[3] = join(out[1], out[2]);
            } else {
                // X_a and X_b can cancel, as can Z_a and Z_b. No mixed pair can cancel.
                if (!merge(out[1], out[4], out[5]) || !merge(out[2], out[8], out[10])) return false;
                const auto x = std::max({out[1], out[4], out[5]}) >> 60;
                const auto z = std::max({out[2], out[8], out[10]}) >> 60;
                if (x + z > 5) return false;
                for (unsigned a : {1u, 4u, 5u}) {
                    out[a + 2] = join(out[a], out[2]);
                    out[a + 8] = join(out[a], out[8]);
                    out[a + 10] = join(out[a], out[10]);
                }
            }
        }
        return true;
    }

    // Each column of a Pauli generator in a memory circuit usually reaches
    // at most two places. Encode the length and both absolute 15-bit places.
    // Independent actions cancel by XOR, including X/Z overlaps and a
    // repeated destination on the two qubits of a gate.
    bool pair_columns(const Sources& s, uint64_t* out, int pairs) const {
        for (size_t i = 0; i < s.sets.size(); i += s.rank) {
            for (int j = 0; j < pairs; ++j) {
                uint64_t pair = 0;
                for (int k = 0; k < 2; ++k) {
                    const auto set = s.sets[i + 2 * j + k];
                    const auto lo = ends[set], hi = ends[set + 1];
                    if (hi - lo > 2 || (hi != lo && places[hi - 1] >= 32768)) return false;
                    uint32_t word = (hi - lo) << 30;
                    for (auto p = lo; p < hi; ++p) word |= places[p] << (15 * (p - lo));
                    pair |= static_cast<uint64_t>(word) << (32 * k);
                }
                *out++ = pair;
            }
        }
        return true;
    }

    // Making the lookup costs about as much as it saves on 2 to 12 events per
    // site. A call that has 12 makes it at once. Shorter calls add up until
    // the cost is a small part of the time they have taken. Both need 6144 shots.
    void set_combine(double events, double sites, int64_t tile) {
        constexpr double once = 12, total = 64;
        const double shots = events > 0 ? sites * static_cast<double>(tile) / events : 1e15;
        const auto whole = [](double x) { return static_cast<uint64_t>(std::clamp(x, 6144.0, 1e15)); };
        combine_once = whole(once * shots);
        combine_total = whole(total * shots);
    }

    const Combinations* short_paulis(int64_t first, int64_t count, int64_t tile, int64_t width) const {
        // Only complete tiles can use it. Count work independently of
        // `combined`, which publishes the finished lookup to all threads.
        if (eligible_shots.load(std::memory_order_relaxed) < combine_total) {
            const int64_t prefix = (tile - first % tile) % tile;
            const auto full = static_cast<uint64_t>((count - prefix) / tile * tile);
            // A call that makes it adds the whole total, so a later small call finds it too.
            const auto credit = full >= combine_once ? combine_total : full;
            if (!credit || eligible_shots.fetch_add(credit, std::memory_order_relaxed) < combine_total - credit)
                return nullptr;
        }
        if (!combined.load(std::memory_order_acquire)) make_combinations(width);
        return combinations.get();
    }

private:
    void make_combinations(int64_t width) const {
        const std::lock_guard<sdim_native::ForkLock> hold(combine_lock);
        if (combined.load(std::memory_order_relaxed)) return;       // another thread made it meanwhile
        combine_groups(width);
        combined.store(true, std::memory_order_release);
    }

    void combine_groups(int64_t width) const {
        constexpr size_t limit = 2 << 20;
        if (groups.empty() || groups.size() > 4096) return;
        try {
            auto all = std::make_unique<Combinations[]>(groups.size());
            size_t used = groups.size() * sizeof(Combinations);
            for (size_t i = 0; i < groups.size(); ++i) {
                const Sources& s = groups[i];
                if ((s.rank != 2 && s.rank != 4) || s.sets.empty()) continue;
                const size_t sources = s.sets.size() / s.rank, masks = size_t{1} << s.rank;
                const size_t room = (limit - used) / sizeof(uint64_t);
                // Use the original full-mask representation when it fits.
                if (s.kinds.empty() && sources <= room / masks) {
                    std::unique_ptr<uint64_t[]> entries(new uint64_t[sources * masks]);
                    if (combine(s, entries.get())) {
                        used += sources * masks * sizeof(uint64_t);
                        all[i].entries = std::move(entries);
                        continue;
                    }
                }
                if (width > 32768) continue;
                int pairs = s.rank / 2;
                if (!s.kinds.empty() && std::all_of(paulis.begin(), paulis.end(), [](uint8_t p) { return p < 4; }))
                    pairs = 1;
                if (sources > room / pairs) continue;
                std::unique_ptr<uint64_t[]> entries(new uint64_t[sources * pairs]);
                if (!pair_columns(s, entries.get(), pairs)) continue;
                used += sources * pairs * sizeof(uint64_t);
                all[i] = {std::move(entries), pairs};
            }
            if (used == groups.size() * sizeof(Combinations)) return;
            combinations = std::move(all);
            combination_bytes.store(used, std::memory_order_relaxed);
        } catch (const std::bad_alloc&) {
            // The original table alone suffices.
        }
    }
};

// For x < 2^64 and q > 2, inverse = floor((2^64 - 1) / q) underestimates
// 2^64 / q by at most one. The high word is at most one short of x / q.
SDIM_FF_INLINE uint64_t reduce_mod(uint64_t x, uint64_t q, uint64_t inverse) {
    const uint64_t rest = x - static_cast<uint64_t>((U128(x) * U128(inverse)) >> 64) * q;     // below 2 q
    return std::min(rest, rest - q);
}

SDIM_FF_INLINE uint64_t times_mod(uint64_t a, uint64_t b, uint64_t q, uint64_t inverse) {
    return reduce_mod(a * b, q, inverse);
}
inline uint64_t inverse_64(uint64_t q) { return q > 2 ? ~uint64_t{0} / q : 0; }

// The words of a row at q = 2.
inline int64_t row_words(const Circuit& c) {
    return (c.detectors + 63) / 64 + (static_cast<int64_t>(c.ends.size()) - 1 - c.detectors + 63) / 64;
}

// The place of a column in a row: a bit at q = 2, where the observables start at a new word, or a value.
inline uint32_t place(const Circuit& c, int64_t column) {
    if (c.q == 2 && column >= c.detectors) column += (c.detectors + 63) / 64 * 64 - c.detectors;
    return static_cast<uint32_t>(column);
}

struct Target {
    uint8_t* data[2];       // the row of the first wanted shot
    int64_t width[2];       // columns
    int item;
    Write how = Write::all;
    int most_words = 0;     // if not 0, at most this many words of shots together, but whole tiles
    bool raw = false;       // the columns are the M, M_X and RESET outcomes of a circuit object, all in data[0]
    const int64_t* reference = nullptr;     // with raw, values below q that are added to the columns, or null
    // At q = 2 without observables: in place of the rows, the columns of a block of 1 << column_shift shots, one after the other. A run
    // starts at bit 0 of word `word` of each.
    uint64_t* columns = nullptr;
    int column_shift = 0;
    int64_t word = 0;

    uint64_t* column(int64_t c) const { return columns + (c << (column_shift - 6)) + word; }
};

inline void put(uint8_t* out, int item, int64_t i, uint64_t v) {
    switch (item) {
        case 1: out[i] = static_cast<uint8_t>(v); break;
        case 2: reinterpret_cast<uint16_t*>(out)[i] = static_cast<uint16_t>(v); break;
        case 4: reinterpret_cast<uint32_t*>(out)[i] = static_cast<uint32_t>(v); break;
        default: reinterpret_cast<uint64_t*>(out)[i] = v; break;
    }
}

inline void transpose64(uint64_t* block);

// The values of `width` columns for the shots from .. to - 1 of a run of W words, a row of `stride` values of `item` bytes for each
// shot. column(c, units) gives a column.
template <class R, int W, class Column>
SDIM_FF_INLINE void write_values(const Column& column, int64_t width, int64_t from, int64_t to, uint8_t* data, int item, int64_t stride) {
    using Unit = typename R::Unit;
    using Value = typename R::Value;
    constexpr int64_t kShots = 64 * W, kTogether = 64 / sizeof(Value);
    const int64_t count = to - from;
    for (int64_t c0 = 0; c0 < width; c0 += kTogether) {
        const int64_t now = std::min(width - c0, kTogether);
        uint8_t* const first = data + c0 * item;
        if (count < 8) {
            Unit columns[kTogether][W * R::kUnits];
            for (int64_t k = 0; k < now; ++k) column(c0 + k, columns[k]);
            for (int64_t s = 0; s < count; ++s) {
                for (int64_t k = 0; k < now; ++k) put(first + s * stride * item, item, k, R::value(columns[k], from + s));
            }
            continue;
        }
        alignas(64) Value columns[kTogether * kShots];
        for (int64_t k = 0; k < now; ++k) {
            Unit units[W * R::kUnits];
            column(c0 + k, units);
            R::values(units, W, columns + k * kShots);
        }
        if (item == static_cast<int>(sizeof(Value))) {
            turn_rows(columns + from, kShots, now, count, reinterpret_cast<Value*>(first), stride);
            continue;
        }
        alignas(64) Value rows_of[kShots * kTogether];
        turn_rows(columns + from, kShots, now, count, rows_of, kTogether);
        const auto wider = [&](auto* to_rows) {
            for (int64_t s = 0; s < count; ++s) {
                for (int64_t k = 0; k < now; ++k) {
                    to_rows[s * stride + k] = static_cast<std::remove_pointer_t<decltype(to_rows)>>(rows_of[s * kTogether + k]);
                }
            }
        };
        switch (item) {
            case 1: wider(first); break;
            case 2: wider(reinterpret_cast<uint16_t*>(first)); break;
            case 4: wider(reinterpret_cast<uint32_t*>(first)); break;
            default: wider(reinterpret_cast<uint64_t*>(first)); break;
        }
    }
}


// The arrays that a run fills before it reads them. A thread keeps them for its next call, since the pages of new ones cost
// a small circuit more than its shots do.
template <class Unit>
struct Work {
    std::vector<Event> events;
    std::vector<uint64_t> order, spare, raw, words, targets, rows, shares;
    std::vector<std::vector<uint64_t>> sorted;      // of a circuit object, by group
    std::unique_ptr<Unit[]> records;
    size_t room = 0;
    std::vector<Unit> frame, fills, columns;
    Seen seen;

    void trim() {
        if (room * sizeof(Unit) > kKept) {
            records.reset();
            room = 0;
        }
        trim_vectors(kKept, events, order, spare, raw, words, targets, rows, shares, frame, fills, columns);
        if (sorted.size() > 64 || events.capacity() == 0) sorted.clear();
        if (seen.key.capacity() > kKept / 16) seen = Seen{};
    }

private:
    static constexpr size_t kKept = size_t{4} << 20;    // bytes
};

// The pair numbers of a tile.
inline uint64_t plan_pairs(const Plan& p) {
    const int64_t fills = p.circuit.n + p.circuit.records;
    return p.blocks.size() + static_cast<uint64_t>((fills + kFillBlock - 1) / kFillBlock);
}

template <class R>
class Run {
public:
    using Unit = typename R::Unit;

    Run(const Plan& plan, R ring, uint64_t start, uint64_t gamma, nb::handle slow_count, bool kept_counts, bool tables = true)
        : p_(plan), r_(ring), start_(start), gamma_(gamma), slow_count_(slow_count), kept_counts_(kept_counts), tables_(tables) {}

    const Table::Combinations* combinations = nullptr;

    // Takes W words of shots through the gates, whose detectors column() then gives. They are the tiles first .. first +
    // tiles - 1, or with tiles = 0 the words `low` .. low + W - 1 of the tile `first`. Only the events of the shots from ..
    // to - 1 are there, counted from the start of the first tile.
    // U counts the units we keep per qudit component. For the first shot alone
    // at q > 2, follow one residue through the same events, gates and sums.
    template <int W, int U = W * R::kUnits>
    SDIM_FF_INLINE void go(int64_t first, int64_t tiles, int64_t low, int64_t from, int64_t to) {
        const Circuit& c = p_.circuit;
        take(first, tiles, low, W);
        if (W == 1 && to - from <= kFewShots) {
            some_from_ = static_cast<int>(from - 64 * low);
            some_to_ = static_cast<int>(to - 64 * low);
        }
        collect(*this, first, low, from, to);
        const auto n = static_cast<size_t>(c.n);
        frame_.assign(2 * n * U, Unit{0});
        if (const size_t need = static_cast<size_t>(c.records) * U; need > room_) {
            records_.reset(new Unit[need]);     // not set, since every record is written
            room_ = need;
        }
        if (!c.only_relations) fills_.resize(static_cast<size_t>(kFillBlock) * U);
        Unit* f = frame_.data();        // X and Z of qudit a are rows 2 a and 2 a + 1
        for (size_t a = 0; a < (c.only_relations ? 0 : n); ++a) std::memcpy(f + (2 * a + 1) * U, fill(static_cast<int64_t>(a), U), U * sizeof(Unit));
        int64_t record = 0;
        size_t at = 0, r = 0;
        const size_t end = c.gates.size();
        for (size_t e = 0;; ++e) {
            const size_t stop = e < order_.size() ? static_cast<size_t>(order_[e] >> 32) : end;
            while (at < stop) {
                while (c.gate_runs[r].end <= at) ++r;
                const size_t to_gate = std::min<size_t>(stop, c.gate_runs[r].end);
                if (c.only_relations && (c.gate_runs[r].code == kM || c.gate_runs[r].code == kReset)) {
                    // Every fill is 0. A memory often has a run for each measurement and for each reset, so this is most of its runs.
                    const bool reset = c.gate_runs[r].code == kReset;
                    for (Unit* out = records_.get() + static_cast<size_t>(record) * U; at < to_gate; ++at, ++record, out += U) {
                        Unit* const x = f + size_t{2} * c.gates[at].a * U;
                        std::memcpy(out, x, U * sizeof(Unit));
                        // Each with a size that the compiler knows, or it calls memset for a word.
                        if (reset) std::memset(x, 0, 2 * U * sizeof(Unit));
                        else std::memset(x + U, 0, U * sizeof(Unit));
                    }
                    continue;
                }
                gates<U>(c.gate_runs[r].code, c.gates.data() + at, c.gates.data() + to_gate, f, record);
                at = to_gate;
            }
            if (e == order_.size()) break;
            const Event& v = events_[static_cast<size_t>(order_[e] & 0xFFFFFFFFu)];
            if (v.v[0]) r_.add_at(f + size_t{2} * v.a * U, v.shot, v.v[0]);
            if (v.v[1]) r_.add_at(f + (size_t{2} * v.a + 1) * U, v.shot, v.v[1]);
            if (v.v[2]) r_.add_at(f + size_t{2} * v.b * U, v.shot, v.v[2]);
            if (v.v[3]) r_.add_at(f + (size_t{2} * v.b + 1) * U, v.shot, v.v[3]);
        }
    }

    // The errors of shot 0, see FrameForward::core_events.
    void first_events(const CoreRuns& runs, std::vector<CoreRecords::Error>& out) {
        take(0, 1, 0, 1);
        events_.clear();
        shares_.clear();
        order_.clear();
        places_.assign(p_.circuit.groups.size(), Place{});
        std::vector<std::pair<uint64_t, uint64_t>> found;       // the group and source of each event
        const auto add = [&](const Block& block, uint64_t source, uint64_t share, const uint32_t* v) {
            found.push_back({static_cast<uint64_t>(block.group), source});
            events_.push_back({0, 0, 0, {v[0], v[1], v[2], v[3]}});
            shares_.push_back(share);
        };
        draw_events<true>(0, 1, 0, 1, [&](const Block& block, uint64_t source, uint64_t share, int64_t, const uint32_t* v) {
            add(block, source, share, v);
        }, [](const Block&, int64_t, int64_t, Lanes&) { return false; });
        out.clear();
        if (found.empty()) return;
        for (size_t e = 0; e < found.size(); ++e) order_.push_back(e);
        std::sort(order_.begin(), order_.end(), [&](uint64_t a, uint64_t b) { return found[a] < found[b]; });
        for (size_t i = order_.size(); i-- > 0;) places_[found[order_[i]].first].next = i;
        for (size_t g = 0; g < places_.size(); ++g) {
            Place& place = places_[g];
            if (found[order_[place.next]].first != g) place.next = order_.size();
        }
        int64_t gates = 0;
        size_t left = found.size();
        RunWalk walk(runs);
        while (const CoreRun* const now_run = walk.next()) {
            const CoreRun& run = *now_run;
            if (run.gate != kN1 && run.gate != kN2) continue;
            const auto [group, kind] = p_.noise[static_cast<size_t>(run.kind)];
            if (group >= 0) {
                Place& place = places_[static_cast<size_t>(group)];
                const uint64_t begin = place.source, stop = begin + static_cast<uint64_t>(run.count);
                place.source = stop;
                for (; place.next < order_.size(); ++place.next, --left) {
                    const uint64_t e = order_[place.next];
                    if (found[e].first != static_cast<uint64_t>(group) || found[e].second >= stop) break;
                    const Kind& own = p_.kinds[kind];
                    if (!own.all && shares_[e] >= own.keep) continue;
                    const uint32_t* v = events_[e].v;
                    const int64_t gate = gates + static_cast<int64_t>(found[e].second - begin);
                    if (out.empty() || out.back().gate != gate) out.push_back({gate, {}});
                    ShotError& error = out.back().error;
                    const auto sum = [&](uint32_t& to, uint32_t by) { to = static_cast<uint32_t>((uint64_t{to} + by) % r_.q); };
                    sum(error.x[0], v[0]), sum(error.z[0], v[1]), sum(error.x[1], v[2]), sum(error.z[1], v[3]);
                }
                if (left == 0) break;
            }
            gates += run.count;
        }
        std::erase_if(out, [](const CoreRecords::Error& e) { return !(e.error.x[0] | e.error.z[0] | e.error.x[1] | e.error.z[1]); });
    }

    // The same for a circuit object, whose columns are ready then, or with out.raw in `out`.
    template <int W>
    SDIM_FF_INLINE void go_core(int64_t first, int64_t tiles, int64_t low, int64_t from, int64_t to, const Target& out, Isa isa) {
        const Circuit& c = p_.circuit;
        const CircuitCore& core = *p_.core;
        constexpr int U = W * R::kUnits;
        take(first, tiles, low, W);
        if (W == 1 && to - from <= kFewShots) {
            some_from_ = static_cast<int>(from - 64 * low);
            some_to_ = static_cast<int>(to - 64 * low);
        }
        const int shift = collect(*this, first, low, from, to);
        const auto n = static_cast<size_t>(c.n);
        frame_.assign(2 * n * U, Unit{0});
        // Records stay as long as a lookback can reach them, and a run of measurements adds its own at the end.
        int64_t reach = 0, largest = 0;
        for (const CoreRun& run : p_.runs.runs) {
            if (run.gate == kM || run.gate == kMX || (run.gate == kMeasureReset && !out.raw)) {
                largest = std::max(largest, run.count);
            } else if ((run.gate == kDetector || run.gate == kObservable) && !out.raw) {
                for (int64_t row = run.row; row < run.row + run.count; ++row) {
                    const int step = core.kind(row).shape == CoreShape::records ? 1 : 2;
                    for (const int32_t *w = core.words() + core.start(row), *end = core.words() + core.end(row); w != end; w += step) {
                        reach = std::max(reach, -int64_t{*w});
                    }
                }
            }
        }
        const int64_t room = std::min(core.totals().measured, reach + std::max({largest, reach / 2, kWindow}));
        if (const size_t need = static_cast<size_t>(room) * U; need > room_) {
            records_.reset(new Unit[need]);
            room_ = need;
        }
        const int64_t width = out.raw ? out.width[0] : core.totals().detectors, observables = out.raw ? 0 : core.totals().observables,
                      window = std::min(width, kWindow);
        columns_.resize(static_cast<size_t>(window + observables) * U);
        fills_.resize(static_cast<size_t>(kFillBlock) * U);
        Unit* f = frame_.data();
        for (size_t a = 0; a < (p_.quiet ? n : 0); ++a) {
            std::memcpy(f + (2 * a + 1) * U, fill(static_cast<int64_t>(a), U), U * sizeof(Unit));
        }
        const CoreRun* const all_runs = p_.runs.runs.data();
        int64_t record = 0, measured = 0;       // the second counts those in records_
        // Up to kWindow detectors or raw records wait in columns_ for their place in the rows.
        int64_t written = 0, waiting = 0;
        const auto write = [&] {
            write_window<W>(0, columns_.data(), written, waiting, from - 64 * low, to - 64 * low, out, isa);
            written += waiting;
            waiting = 0;
        };
        const auto keep = [&](const Unit* row) {
            Unit* const to = columns_.data() + waiting * U;
            std::memcpy(to, row, U * sizeof(Unit));
            if (out.reference) r_.add_constant(to, static_cast<uint64_t>(out.reference[written + waiting]), U);
            if (++waiting == window) write();
        };
        Unit* logical = columns_.data() + window * U;
        const auto make_room = [&](int64_t count) {
            if (measured + count <= room) return;
            const int64_t kept = std::min(measured, reach);
            std::memmove(records_.get(), records_.get() + (measured - kept) * U, static_cast<size_t>(kept * U) * sizeof(Unit));
            measured = kept;
        };
        RunWalk walk(p_.runs);
        while (const CoreRun* const now_run = walk.next()) {
            const CoreRun& run = *now_run;
            const auto* words = reinterpret_cast<const uint32_t*>(run.at);
            const int32_t code = run.gate;
            const bool quiet = now_run - all_runs >= p_.quiet;
            if (code == kN1 || code == kN2) {
                const auto [group, kind] = p_.noise[static_cast<size_t>(run.kind)];
                if (group < 0) continue;
                Place& place = places_[static_cast<size_t>(group)];
                const uint64_t* order = sorted_[static_cast<size_t>(group)].data();
                const uint64_t begin = place.source, stop = begin + static_cast<uint64_t>(run.count);
                place.source = stop;
                const int step = code == kN2 ? 2 : 1;
                for (; order[place.next] >> shift < stop; ++place.next) {
                    const auto e = static_cast<size_t>(order[place.next] & ((uint64_t{1} << shift) - 1));
                    const Kind& own = p_.kinds[kind];
                    if (!own.all && shares_[e] >= own.keep) continue;
                    const Event& v = events_[e];
                    const uint32_t* at = words + step * ((order[place.next] >> shift) - begin);
                    if (v.v[0]) r_.add_at(f + size_t{2} * at[0] * U, v.shot, v.v[0]);
                    if (v.v[1]) r_.add_at(f + (size_t{2} * at[0] + 1) * U, v.shot, v.v[1]);
                    if (v.v[2]) r_.add_at(f + size_t{2} * at[step - 1] * U, v.shot, v.v[2]);
                    if (v.v[3]) r_.add_at(f + (size_t{2} * at[step - 1] + 1) * U, v.shot, v.v[3]);
                }
            } else if (code == kDetector || code == kObservable) {
                if (out.raw) continue;
                const Unit* now = records_.get() + measured * U;
                for (int64_t row = run.row; row < run.row + run.count; ++row) {
                    const int32_t *w = core.words() + core.start(row), *end = core.words() + core.end(row);
                    Unit sum[U] = {};
                    if (core.kind(row).shape == CoreShape::records) {
                        for (; w != end; ++w) r_.add(sum, now + int64_t{*w} * U, U);
                    } else {
                        for (; w != end; w += 2) add_times(sum, now + int64_t{w[0]} * U, static_cast<uint64_t>(w[1]), U);
                    }
                    if (code == kDetector) {
                        keep(sum);
                    } else {
                        std::memcpy(logical, sum, U * sizeof(Unit));
                        logical += U;
                    }
                }
            } else if (code >= kCnot && code <= kSwap) {
                const auto* g = reinterpret_cast<const Group::Pair*>(words);
                if (quiet) {
                    x_parts_of<W>(static_cast<uint32_t>(code), g, g + run.count, f);
                    continue;
                }
                gates_of<U>(static_cast<uint32_t>(code), g, g + run.count, f, record, measured);
            } else if (code == kMeasureReset) {
                if (!out.raw) make_room(run.count);
                Unit* to_record = out.raw ? nullptr : records_.get() + measured * U;
                for (int64_t k = 0; k < run.count; ++k) {
                    Unit* a = f + size_t{2} * words[k] * U;
                    if (out.raw) {
                        keep(a);
                        keep(a);
                    } else {
                        std::memcpy(to_record, a, U * sizeof(Unit));
                        to_record += U;
                    }
                    std::memset(a, 0, U * sizeof(Unit));
                    if (!quiet) std::memcpy(a + U, fill(c.n + record + 1, U), U * sizeof(Unit));
                    record += 2;
                }
                if (!out.raw) measured += run.count;
            } else if (code == kMul) {
                const CoreKind& kind = core.kinds()[static_cast<size_t>(run.kind)];
                for (int64_t k = 0; k < run.count; ++k) {
                    Unit* a = f + size_t{2} * words[k] * U;
                    r_.scale(a, kind.factor, U);
                    r_.scale(a + U, kind.inverse, U);
                }
            } else if (quiet) {
                if (code == kM && !out.raw) make_room(run.count);
                if (code != kM && code != kReset) continue;
                for (int64_t k = 0; k < run.count; ++k) {
                    Unit* const a = f + size_t{2} * words[k] * U;
                    if (out.raw) {
                        keep(a);
                    } else if (code == kM) {
                        std::memcpy(records_.get() + measured++ * U, a, U * sizeof(Unit));
                    }
                    if (code == kReset) std::memset(a, 0, U * sizeof(Unit));
                }
                record += run.count;
            } else {
                const auto* g = reinterpret_cast<const Single*>(words);
                if (out.raw) {
                    measured = 0;
                    if (code == kReset) {       // a qudit that comes twice is 0 the second time
                        for (int64_t k = 0; k < run.count; ++k) {
                            keep(f + size_t{2} * words[k] * U);
                            gates_of<U>(static_cast<uint32_t>(code), g + k, g + k + 1, f, record, measured);
                        }
                        continue;
                    }
                }
                if (code == kM || code == kMX) make_room(run.count);
                gates_of<U>(static_cast<uint32_t>(code), g, g + run.count, f, record, measured);
                if (out.raw) {
                    for (int64_t k = 0; k < measured; ++k) keep(records_.get() + k * U);
                }
            }
        }
        if (waiting) write();
        if (observables) write_window<W>(1, columns_.data() + window * U, 0, observables, from - 64 * low, to - 64 * low, out, isa);
    }

    // Rows of units as the columns first .. first + count - 1 of a part of the output, for the shots from .. to - 1.
    template <int W>
    SDIM_FF_INLINE void write_window(int part, const Unit* columns, int64_t first, int64_t count, int64_t from, int64_t to, const Target& out, Isa isa) {
        constexpr int U = W * R::kUnits;
        const int64_t bytes = out.item ? out.width[part] * out.item : (out.width[part] + 7) / 8;
        if constexpr (R::kUnits == 1) {
            if (out.columns) {
                for (int64_t c = 0; c < count; ++c) std::memcpy(out.column(first + c), columns + c * U, U * sizeof(Unit));
                return;
            }
            const int64_t stride = (count + 63) / 64;
            std::vector<uint64_t>& rows = work_->rows;
            rows.resize(static_cast<size_t>(stride * 64 * W));
            const bool few = W == 1 && to - from <= kFewShots;      // each bit alone, which takes less than to turn the squares around
            if (few) {
                std::fill(rows.begin() + from * stride, rows.begin() + to * stride, uint64_t{0});
                for (int64_t s = from; s < to; ++s) {
                    uint64_t* const row = rows.data() + s * stride;
                    for (int64_t c = 0; c < count; ++c) row[c / 64] |= (columns[c * U] >> s & 1) << (c & 63);
                }
            }
            for (int64_t c0 = few ? count : 0; c0 < count; c0 += 64) {
                const int64_t now = std::min<int64_t>(count - c0, 64);
                for (int64_t w = from / 64; w < (to + 63) / 64; ++w) {
                    uint64_t square[64] = {};
                    for (int64_t c = 0; c < now; ++c) square[c] = columns[(c0 + c) * U + w];
                    transpose64(square);
                    for (int64_t s = 0; s < 64; ++s) rows[static_cast<size_t>((64 * w + s) * stride + c0 / 64)] = square[s];
                }
            }
            for (int64_t s = from; s < to; ++s) {
                write_columns(reinterpret_cast<const uint8_t*>(rows.data() + s * stride), 8 * stride, 1, 0, count, out.item,
                              out.data[part] + (s - from) * bytes + (out.item ? first * out.item : first / 8), Write::all, isa);
            }
        } else {
            write_values<R, W>([&](int64_t c, Unit* column) { std::memcpy(column, columns + c * U, U * sizeof(Unit)); }, count, from, to,
                               out.data[part] + first * out.item, out.item, out.width[part]);
        }
    }

    // An event that scatter() has drawn and not yet added: the start of its shot's row, and the sets, scales and values of its
    // source.
    struct Waiting {
        int64_t at;
        const uint32_t *sets, *scales;
        uint32_t v[4];
    };
    static constexpr int kWaiting = 64;
    static constexpr int64_t kNearBytes = 1 << 20;     // of the rows of a call
    static constexpr int64_t kFarBytes = 1 << 20;      // of the rows of a tile, at q = 2

    // Adds the first `held` events of sources with `rank` values to their rows. Each step fetches what the next one reads, for
    // all events. The order of the events does not matter. Returns 0, the number that waits now.
    SDIM_FF_INLINE int add_waiting(const Table& table, const Waiting* waiting, int held, int rank, typename R::Value* rows) const {
        const uint32_t *ends = table.ends.data(), *places = table.places.data(), *coefs = table.coefs.data();
        const uint64_t q = r_.q, inverse = inverse_64(q);
        // The values that reach something, one after the other.
        typename R::Value* row[4 * kWaiting + 1];
        uint32_t set[4 * kWaiting + 1], by[4 * kWaiting + 1];
        int n = 0;
        for (int i = 0; i < held; ++i) {
            const Waiting& one = waiting[i];
            for (int k = 0; k < rank; ++k) {
                row[n] = rows + one.at;
                set[n] = one.sets[k];
                by[n] = one.scales ? static_cast<uint32_t>(times_mod(one.v[k], one.scales[k], q, inverse)) : one.v[k];
                SDIM_FF_FETCH(ends + set[n]);
                n += (one.v[k] != 0) & (set[n] != 0);
            }
        }
        for (int i = 0; i < n; ++i) {
            SDIM_FF_FETCH(places + ends[set[i]]);
            SDIM_FF_FETCH(coefs + ends[set[i]]);
        }
        for (int i = 0; i < n; ++i) {
            for (uint32_t k = ends[set[i]]; k < ends[set[i] + 1]; ++k) SDIM_FF_FETCH_TO(row[i] + places[k]);
        }
        for (int i = 0; i < n; ++i) {
            const uint64_t v = by[i];
            for (uint32_t k = ends[set[i]]; k < ends[set[i] + 1]; ++k) {
                const uint64_t t = row[i][places[k]] + times_mod(v, coefs[k], q, inverse);
                row[i][places[k]] = static_cast<typename R::Value>(std::min(t, t - q));
            }
        }
        return 0;
    }

    // The rows of the tiles first .. first + tiles - 1 from a table, `stride` words or values for each shot. rows is the
    // row of shot `from`.
    // With `apart` the rows stay as they are, and the additions wait in later() in any order, with the sets as their rows.
    // With a `shift`, at q = 2, `rows` is the word of the first tile in the first of the columns that Target describes, of 1 << shift bits.
    SDIM_FF_INLINE void scatter(const Table& table, int64_t first, int64_t tiles, int64_t from, int64_t to,
                                typename R::Value* rows, int64_t stride, [[maybe_unused]] Isa isa, [[maybe_unused]] bool apart = false,
                                [[maybe_unused]] int shift = 0) {
        const uint32_t *ends = table.ends.data(), *places = table.places.data(), *coefs = table.coefs.data();
        const uint64_t q = r_.q, inverse = inverse_64(q);
        [[maybe_unused]] const LongRows* const long_rows = table.long_rows.get();
        [[maybe_unused]] LongAdds& later = later_;
        [[maybe_unused]] const auto flush = [&] {
            later.flush(*long_rows, rows, stride, isa, [&](const LongAdd& a, typename R::Value* row) {
                const uint32_t set = long_rows->set(a.row);
                for (uint32_t k = ends[set]; k < ends[set + 1]; ++k) {
                    const uint64_t t = row[places[k]] + times_mod(a.factor, coefs[k], q, inverse);
                    row[places[k]] = static_cast<typename R::Value>(std::min(t, t - q));
                }
            });
        };
        const auto add = [&](int64_t shot, uint32_t set, uint64_t v) {
            if constexpr (R::kUnits != 1) {
                if (apart) return later.add(static_cast<uint64_t>(shot - from), set, v);
                if (long_rows && long_rows->number(set) >= 0) {
                    later.add(static_cast<uint64_t>(shot - from), long_rows->number(set), v);
                    if (later.full()) flush();
                    return;
                }
            }
            if constexpr (R::kUnits == 1) {
                if (shift) {
                    for (uint32_t k = ends[set]; k < ends[set + 1]; ++k) rows[(uint64_t{places[k]} << (shift - 6)) + static_cast<uint64_t>(shot / 64)] ^= uint64_t{1} << (shot & 63);
                    return;
                }
            }
            typename R::Value* row = rows + (shot - from) * stride;
            if constexpr (R::kUnits == 1) {
                if (table.words) {
                    const uint64_t* own = table.bits.data() + static_cast<size_t>(set) * static_cast<size_t>(stride);
                    for (int64_t w = 0; w < stride; ++w) row[w] ^= own[w];
                    return;
                }
            }
            for (uint32_t k = ends[set]; k < ends[set + 1]; ++k) {
                if constexpr (R::kUnits == 1) {
                    row[places[k] >> 6] ^= uint64_t{1} << (places[k] & 63);
                } else {
                    const uint64_t t = row[places[k]] + times_mod(v, coefs[k], q, inverse);
                    row[places[k]] = static_cast<typename R::Value>(std::min(t, t - q));
                }
            }
        };
        // Rows beyond the caches: the places of many events are fetched before the first is written.
        [[maybe_unused]] const bool ahead = !long_rows && !apart && (to - from) * stride * static_cast<int64_t>(sizeof(typename R::Value)) > kNearBytes;
        [[maybe_unused]] Waiting waiting[kWaiting];
        [[maybe_unused]] int held = 0, rank = 0;
        draw_events(first, tiles, from, to, [&](const Block& block, const Group::Site&, const Group::Pair&, uint64_t source,
                                                int64_t shot, const uint32_t* v) {
            const Table::Sources& s = table.groups[static_cast<size_t>(block.group)];
            const size_t at = source * static_cast<size_t>(s.rank);
            if constexpr (R::kUnits != 1) {
                if (ahead && s.rank <= 4) {
                    if (held == kWaiting || (held && s.rank != rank)) held = add_waiting(table, waiting, held, rank, rows);
                    rank = s.rank;
                    Waiting& one = waiting[held++];
                    one.at = (shot - from) * stride, one.sets = s.sets.data() + at;
                    one.scales = s.scales.empty() ? nullptr : s.scales.data() + at;
                    if (s.step == 2) {
                        one.v[0] = v[0];
                        if (rank == 2) one.v[1] = v[2];
                    } else {
                        for (int k = 0; k < rank; ++k) one.v[k] = v[k];
                    }
                    if (!s.signs.empty()) {
                        for (int k = 0; k < rank; ++k) {
                            if (s.negative(at + static_cast<size_t>(k)) && one.v[k])
                                one.v[k] = static_cast<uint32_t>(q - one.v[k]);
                        }
                    }
                    SDIM_FF_FETCH(one.sets);
                    if (one.scales) SDIM_FF_FETCH(one.scales);
                    return;
                }
            }
            for (int k = 0; k < s.rank; ++k) {
                const uint32_t set = s.sets[at + static_cast<size_t>(k)];
                const uint32_t value = v[R::kUnits == 1 ? k : k * s.step];
                if (!value || !set) continue;
                const size_t index = at + static_cast<size_t>(k);
                const uint64_t by = R::kUnits == 1 ? 1 :
                    (!s.scales.empty() ? times_mod(value, s.scales[index], q, inverse) :
                     !s.signs.empty() && s.negative(index) ? q - value : value);
                add(shot, set, by);
            }
        }, [&](const Block& block, int64_t base, int64_t events, Lanes& lanes) SDIM_FF_INLINE_LAMBDA {
            if constexpr (R::kUnits == 1) {
                const Table::Sources& s = table.groups[static_cast<size_t>(block.group)];
                uint64_t* const to = rows + (shift ? base / 64 : (base - from) * stride);
                if (block.form >= kFirstEvent) {
                    if (s.kinds.empty()) return false;
                    scatter_first(table, s, block, events, lanes, to, stride, shift);
                    return true;
                }
                scatter_bits(table, s.sets.data() + block.first * s.rank, block.equal ? nullptr : s.bounds.data() + block.first, s.rank, block, events, lanes, to, stride,
                             shift);
                return true;
            } else {
                return false;
            }
        });
        if constexpr (R::kUnits != 1) add_waiting(table, waiting, held, rank, rows);
        scatter_fills(table, first, tiles, from, to, add);
        if constexpr (R::kUnits != 1) {
            if (long_rows) flush();
        }
    }

    // Whether the rows of `count` shots are made a few at a time. That is faster for long rows with few additions, since the
    // rows of all shots would leave the L1 cache.
    bool takes_apart(const Table& table, int64_t count, int64_t stride) const {
        if (R::kUnits == 1 || table.long_rows || stride * static_cast<int64_t>(sizeof(typename R::Value)) < 1024) return false;
        double events = static_cast<double>(table.fills.size());    // of a shot
        for (const Block& b : p_.blocks) events += b.every ? 1 : b.mean / static_cast<double>(p_.shots);
        return events < 64 && events * static_cast<double>(count) < 1 << 16;
    }

    // Consume the pending additions a few rows at a time. The buffer holds
    // some rows, and write(shot, n) takes n of them starting at shot.
    template <class Write>
    SDIM_FF_INLINE void write_apart(const Table& table, int64_t count, typename R::Value* rows,
                                    int64_t stride, int64_t some, const Write& write) {
        const uint32_t *ends = table.ends.data(), *places = table.places.data(), *coefs = table.coefs.data();
        const uint64_t q = r_.q, inverse = inverse_64(q);
        later_.by_shot(static_cast<uint32_t>(count), [&](int64_t shot, const LongAdd* a, const LongAdd* last) SDIM_FF_INLINE_LAMBDA {
            const int64_t at = shot % some;
            if (at == 0) std::memset(rows, 0, static_cast<size_t>(std::min(some, count - shot) * stride) * sizeof(typename R::Value));
            typename R::Value* const row = rows + at * stride;
            for (; a != last; ++a) {
                for (uint32_t k = ends[a->row]; k < ends[a->row + 1]; ++k) {
                    const uint64_t t = row[places[k]] + times_mod(a->factor, coefs[k], q, inverse);
                    row[places[k]] = static_cast<typename R::Value>(std::min(t, t - q));
                }
            }
            if (at == some - 1 || shot == count - 1) write(shot - at, at + 1);
        });
    }

    // The same straight to the rows of the two outputs, for values of type T, which holds every residue. Clearing long rows takes
    // less time than writing them, since the memory is not read first.
    template <class T>
    SDIM_FF_INLINE void write_out(const Table& table, int64_t count, const Target& out) {
        const uint32_t *ends = table.ends.data(), *places = table.places.data(), *coefs = table.coefs.data();
        const uint64_t q = r_.q, inverse = inverse_64(q);
        const int64_t width = out.width[0], others = out.width[1];
        later_.by_shot(static_cast<uint32_t>(count), [&](int64_t shot, const LongAdd* a, const LongAdd* last) SDIM_FF_INLINE_LAMBDA {
            T *const det = reinterpret_cast<T*>(out.data[0]) + shot * width, *const obs = reinterpret_cast<T*>(out.data[1]) + shot * others;
            if (width) std::memset(det, 0, static_cast<size_t>(width) * sizeof(T));
            if (others) std::memset(obs, 0, static_cast<size_t>(others) * sizeof(T));
            for (; a != last; ++a) {
                for (uint32_t k = ends[a->row]; k < ends[a->row + 1]; ++k) {
                    T& value = places[k] < width ? det[places[k]] : obs[places[k] - width];
                    const uint64_t t = value + times_mod(a->factor, coefs[k], q, inverse);
                    value = static_cast<T>(std::min(t, t - q));
                }
            }
        });
    }

    // add(shot, set, value) for the fills of a table.
    template <class Add>
    SDIM_FF_INLINE void scatter_fills(const Table& table, int64_t first, int64_t tiles, int64_t from, int64_t to, const Add& add) {
        if (table.fills.empty()) return;
        const uint64_t q = r_.q;
        const int units = static_cast<int>(tiles * p_.shots / 64) * R::kUnits;
        fills_.resize(static_cast<size_t>(kFillBlock) * static_cast<size_t>(units));
        take(first, tiles, 0, 0);
        for (const Table::Fill& f : table.fills) {
            const Unit* values = fill(f.index, units);
            for (int64_t shot = from; shot < to; ++shot) {
                if (const uint64_t v = R::value(values, shot)) add(shot, f.reach.set, R::kUnits == 1 ? 1 : v * f.reach.scale % q);
            }
        }
    }

    // Column c of the detectors and observables, W words of shots.
    template <int W, int U = W * R::kUnits>
    SDIM_FF_INLINE void column(int64_t c, Unit* out) const {
        const Circuit& k = p_.circuit;
        const Term *term = k.terms.data() + k.ends[static_cast<size_t>(c)],
                   *end = k.terms.data() + k.ends[static_cast<size_t>(c) + 1];
        const Unit* records = records_.get();
        const R ring = r_;
        Unit sum[U] = {};
        if constexpr (R::kUnits == 64 && U >= 64) {
            if (end - term > kFewTerms ||
                std::any_of(term, end, [&](const Term& t) { return t.coef != 1 && static_cast<uint64_t>(t.coef) + 1 != ring.q; })) {
                sum_products<64>(sum, term, end, U, ring.q, [&](const Term& t) { return records + static_cast<size_t>(t.row) * U; },
                                 [](const Term& t) { return t.coef; }, ring.isa);
                term = end;
            }
        }
        for (; term != end; ++term) {
            const Unit* row = records + static_cast<size_t>(term->row) * U;
            const auto factor = static_cast<uint64_t>(term->coef);
            if (R::kUnits == 1 || factor == 1) {        // at q = 2 every coefficient is 1
                ring.add(sum, row, U);
            } else if (factor + 1 == ring.q) {
                ring.subtract(sum, row, U);
            } else {
                Unit scaled[U];
                std::memcpy(scaled, row, U * sizeof(Unit));
                ring.scale(scaled, factor, U);
                ring.add(sum, scaled, U);
            }
        }
        std::memcpy(out, sum, U * sizeof(Unit));
    }

    void first_row(const Target& out) {
        static_assert(R::kUnits == 1 || R::kUnits == 64);
        go<1, 1>(0, 0, 0, 0, 1);
        int64_t c = 0;
        for (int part = 0; part < 2; ++part) {
            // A bit column already has shot zero at its low end. Gather just those bits, without a transpose.
            uint8_t byte = 0;
            for (int64_t i = 0; i < out.width[part]; ++i) {
                Unit value;
                column<1, 1>(c++, &value);
                if constexpr (R::kUnits == 1) {
                    if (!out.item) {
                        byte |= static_cast<uint8_t>((value & 1) << (i & 7));
                        if ((i & 7) == 7 || i + 1 == out.width[part]) {
                            out.data[part][i >> 3] = byte;
                            byte = 0;
                        }
                        continue;
                    }
                }
                put(out.data[part], out.item, i, R::value(&value, 0));
            }
        }
    }

    static void make_plain(Run& run, int64_t block, int units) { run.make_fills(block, units); }
    static int collect_plain(Run& run, int64_t first, int64_t low, int64_t from, int64_t to) { return run.collect_events(first, low, from, to); }
#ifdef SDIM_FF_X86
    SDIM_FF_TARGET("avx2,bmi,bmi2")
    static void make_avx2(Run& run, int64_t block, int units) { run.template make_fills<2>(block, units); }
    SDIM_FF_TARGET("avx2,bmi,bmi2")
    static int collect_avx2(Run& run, int64_t first, int64_t low, int64_t from, int64_t to) { return run.collect_events(first, low, from, to); }
#if defined(__clang__)
    // Fail the build if Clang drops the target shared with run_avx512.
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wignored-attributes"
#endif
    SDIM_FF_TARGET(SDIM_FF_512)
    static void make_avx512(Run& run, int64_t block, int units) { run.make_fills(block, units); }
    SDIM_FF_TARGET(SDIM_FF_512)
    static int collect_avx512(Run& run, int64_t first, int64_t low, int64_t from, int64_t to) { return run.collect_events(first, low, from, to); }
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif
    void (*fill_block)(Run&, int64_t, int) = make_plain;
    int (*collect)(Run&, int64_t, int64_t, int64_t, int64_t) = collect_plain;

    std::vector<uint64_t>& rows() { return work_->rows; }

private:
    LongAdds later_;    // additions to rows of a table
    // sum += factor * row
    SDIM_FF_INLINE void add_times(Unit* sum, const Unit* row, uint64_t factor, int n) const {
        const R ring = r_;
        if (R::kUnits == 1 || factor == 1) {
            ring.add(sum, row, n);
        } else if (factor + 1 == ring.q) {
            ring.subtract(sum, row, n);
        } else {
            Unit scaled[16 * R::kUnits];
            std::memcpy(scaled, row, static_cast<size_t>(n) * sizeof(Unit));
            ring.scale(scaled, factor, n);
            ring.add(sum, scaled, n);
        }
    }

    // The words that fill() gives, see go().
    void take(int64_t first, int64_t tiles, int64_t low, int64_t words) {
        first_ = first;
        tiles_ = std::max<int64_t>(tiles, 1);
        low_ = tiles ? 0 : low;
        groups_ = tiles ? p_.shots / 64 : words;
        filled_ = -1;
        some_to_ = 0;
    }

    // Gates of one code.
    template <int U>
    SDIM_FF_INLINE void gates(uint32_t code, const Group::Pair* g, const Group::Pair* end, Unit* f, int64_t& record) {
        int64_t measured = record;
        gates_of<U>(code, g, end, f, record, measured);
    }

    // The same for gates that are pairs, or qudits alone. Record `measured` is kept for the next one, and RESET leaves none there
    // when the gates are qudits alone.
    struct Single {
        uint32_t a;
    };
    template <int U, class Gate>
    SDIM_FF_INLINE void gates_of(uint32_t code, const Gate* g, const Gate* end, Unit* f, int64_t& record, int64_t& measured) {
        constexpr bool kPairs = std::is_same_v<Gate, Group::Pair>;
        // Rows of X and Z of the first qudit, then of the second.
        const auto each = [&](auto&& act) {
            for (; g != end; ++g) {
                Unit* a = f + size_t{2} * g->a * U;
                act(a, a + U);
            }
        };
        const auto both = [&](auto&& act) {
            if constexpr (kPairs) {
                for (; g != end; ++g) {
                    Unit *a = f + size_t{2} * g->a * U, *b = f + size_t{2} * g->b * U;
                    act(a, a + U, b, b + U);
                }
            }
        };
        const auto exchange = [](Unit* a, Unit* b) {
            Unit t[U];
            std::memcpy(t, a, U * sizeof(Unit));
            std::memcpy(a, b, U * sizeof(Unit));
            std::memcpy(b, t, U * sizeof(Unit));
        };
        // Leaves row `from` of each qudit as a record and gives row `to` its fill. The other row is set to 0 at a reset.
        const auto measure = [&](int from, int to, bool reset) {
            while (g != end) {
                const int64_t i = p_.circuit.n + record;
                const Unit* v = fill(i, U);
                const int64_t now = std::min<int64_t>(end - g, kFillBlock - i % kFillBlock);
                const bool keep = kPairs || !reset;
                Unit* out = records_.get() + static_cast<size_t>(kPairs ? record : measured) * U;
                if (keep) measured += now;
                for (int64_t k = 0; k < now; ++k, ++g, v += U, out += U) {
                    Unit* a = f + size_t{2} * g->a * U;
                    if (keep) std::memcpy(out, a + from * U, U * sizeof(Unit));
                    std::memcpy(a + to * U, v, U * sizeof(Unit));
                    if (reset) std::memset(a + from * U, 0, U * sizeof(Unit));
                }
                record += now;
            }
        };
        const R ring = r_;
        switch (code) {
            case kH:        // (x, z) becomes (-z, x)
                each([&](Unit* x, Unit* z) { exchange(x, z), ring.negate(x, U); });
                break;
            case kHInv: each([&](Unit* x, Unit* z) { exchange(x, z), ring.negate(z, U); }); break;
            case kP: each([&](Unit* x, Unit* z) { ring.add(z, x, U); }); break;
            case kPInv: each([&](Unit* x, Unit* z) { ring.subtract(z, x, U); }); break;
            case kCnot:
                both([&](Unit* xa, Unit* za, Unit* xb, Unit* zb) { ring.add(xb, xa, U), ring.subtract(za, zb, U); });
                break;
            case kCnotInv:
                both([&](Unit* xa, Unit* za, Unit* xb, Unit* zb) { ring.subtract(xb, xa, U), ring.add(za, zb, U); });
                break;
            case kCz:
                both([&](Unit* xa, Unit* za, Unit* xb, Unit* zb) { ring.add(zb, xa, U), ring.add(za, xb, U); });
                break;
            case kCzInv:
                both([&](Unit* xa, Unit* za, Unit* xb, Unit* zb) { ring.subtract(zb, xa, U), ring.subtract(za, xb, U); });
                break;
            case kSwap:
                both([&](Unit* xa, Unit* za, Unit* xb, Unit* zb) { exchange(xa, xb), exchange(za, zb); });
                break;
            case kM: measure(0, 1, false); break;
            case kMX: measure(1, 0, false); break;
            case kReset: measure(0, 1, true); break;
            case kMul:
                if constexpr (kPairs) for (; g != end; ++g) {
                    Unit* a = f + size_t{2} * g->a * U;
                    ring.scale(a, p_.circuit.factors[2 * size_t{g->b}], U);
                    ring.scale(a + U, p_.circuit.factors[2 * size_t{g->b} + 1], U);
                }
                break;
            default: break;     // a Pauli moves the reference shot only
        }
    }

    // Gates on two qudits where nothing reads a Z part any more
    template <int W>
    SDIM_FF_INLINE void x_parts_of(uint32_t code, const Group::Pair* g, const Group::Pair* end, Unit* f) {
        constexpr int U = W * R::kUnits;
        const R ring = r_;
        const auto both = [&](auto&& act) {
            for (; g != end; ++g) act(f + size_t{2} * g->a * U, f + size_t{2} * g->b * U);
        };
        if (code == kCnot) both([&](Unit* a, Unit* b) { ring.add(b, a, U); });
        if (code == kCnotInv) both([&](Unit* a, Unit* b) { ring.subtract(b, a, U); });
        if (code == kSwap) both([&](Unit* a, Unit* b) { std::swap_ranges(a, a + U, b); });
    }

    // The values of fill i, U units. The fills are asked for in order, a block of them at a time. They are 0 if no column depends
    // on them. A block of fills has a generator of its own, so the rows are the same.
    SDIM_FF_INLINE const Unit* fill(int64_t i, int U) {
        if (p_.circuit.only_relations) {
            // The whole block, since callers step from one fill to the next.
            if (filled_ < 0) fills_.assign(static_cast<size_t>(kFillBlock) * static_cast<size_t>(U), Unit{0});
            filled_ = 0;
            return fills_.data();
        }
        const int64_t block = i / kFillBlock;
        if (block != filled_) {
            filled_ = block;
            fill_block(*this, block, U);
        }
        return fills_.data() + (i % kFillBlock) * U;
    }

    // The events do not depend on how many words a gate acts on.
    SDIM_FF_INLINE int collect_events(int64_t first, int64_t low, int64_t from, int64_t to) {
        if (!p_.core) {
            events_.clear();
            order_.clear();
            // Lists that grow as they are filled would touch twice as many new pages. A few more events than expected still fit.
            double expected = 0.0;
            for (const Block& block : p_.blocks) expected += block.every ? static_cast<double>(p_.shots) : block.mean;
            expected *= static_cast<double>(to - from) / static_cast<double>(p_.shots);
            if (const auto room = static_cast<size_t>(std::min(expected + 4.0 * std::sqrt(expected) + 16.0, 1e6)); room > events_.capacity()) {
                events_.reserve(room);
                order_.reserve(room);
            }
            draw_events(first, tiles_, from, to, [this, low](const Block&, const Group::Site& run, const Group::Pair& pair, uint64_t,
                                                       int64_t shot, const uint32_t* v) {
                order_.push_back(static_cast<uint64_t>(run.at) << 32 | events_.size());
                events_.push_back({pair.a, pair.b, static_cast<int32_t>(shot - 64 * low), {v[0], v[1], v[2], v[3]}});
            }, [](const Block&, int64_t, int64_t, Lanes&) { return false; });
            sort_events(order_, 32, p_.circuit.gates.size());
            return 0;
        }
        // The events of a group in the order of their sources: the source above the lowest bits, which number the event. The
        // largest group leaves 24 bits for the number, one with fewer than 2^32 gates 32.
        events_.clear();
        shares_.clear();
        const size_t groups = p_.group_sizes.size();
        if (sorted_.size() < groups) sorted_.resize(groups);
        for (size_t g = 0; g < groups; ++g) sorted_[g].clear();
        int64_t most = 0;
        for (const int64_t size : p_.group_sizes) most = std::max(most, size);
        const int shift = std::min(32, 64 - static_cast<int>(std::bit_width(static_cast<uint64_t>(most))));
        draw_events<true>(first, tiles_, from, to, [this, low, shift](const Block& block, uint64_t source, uint64_t share, int64_t shot,
                                                            const uint32_t* v) {
            sorted_[static_cast<size_t>(block.group)].push_back(source << shift | events_.size());
            events_.push_back({0, 0, static_cast<int32_t>(shot - 64 * low), {v[0], v[1], v[2], v[3]}});
            shares_.push_back(share);
        }, [](const Block&, int64_t, int64_t, Lanes&) { return false; });
        if (events_.size() >= uint64_t{1} << shift) throw std::length_error("too many events in a run");
        places_.assign(groups, Place{});
        for (size_t g = 0; g < groups; ++g) {
            sort_events(sorted_[g], shift, static_cast<uint64_t>(p_.group_sizes[g]));
            sorted_[g].push_back(~uint64_t{0});
        }
        return shift;
    }

    // One copy of the block generator per number type and instruction set.
    // Its callers still step through the fills at a compile-time stride.
    template <int N = 1>
    SDIM_FF_INLINE void make_fills(int64_t block, int U) {
        const int64_t all = p_.live_fills < 0 ? p_.circuit.n + p_.circuit.records : p_.live_fills;
        const int64_t last = std::min(kFillBlock, all - block * kFillBlock);
        const int64_t width = p_.fill_width;
        if constexpr (R::kUnits == 64) {
            if (U == 1) {
                // At shot zero only the leading digit of the first word is used.
                // Each fill consumes width / 8 steps, independently in each lane.
                static_assert(kLanes == lanes::kLanes);
                lanes::State st;
                const uint64_t pair = p_.blocks.size() + static_cast<uint64_t>(block);
                lanes::seed_lanes(st, start_, gamma_, Lanes::offset(pair), 0, 1);
                for (int64_t k = 0; k < last; ++k) {
                    fills_[static_cast<size_t>(k)] = static_cast<Unit>(high(lanes::step_lane(st, 0), r_.q));
                    for (int64_t w = kLanes; w < width; w += kLanes) lanes::step_lane(st, 0);
                }
                return;
            }
        }
        // At q = 2 a step has the fills of 8 numbers, otherwise a fill has whole steps.
        const bool bits = width == 1;
        const int64_t steps = bits ? (last + kLanes - 1) / kLanes : last * width / kLanes;
        const int64_t skip = (bits ? kFillBlock / kLanes : kFillBlock * width / kLanes) - steps;
        // The words of a few fills at a time, which stay in the L1 cache.
        const int64_t some = bits ? kFillBlock : std::max<int64_t>(8, kFillWords / width), pass = std::min(steps, some * width / kLanes);
        words_.resize(static_cast<size_t>((bits ? steps : pass) * kLanes));
        const uint64_t* const words = words_.data();
        for (int64_t t = 0; t < tiles_; ++t) {
            Lanes lanes;
            int64_t g = 0;
            const bool part = low_ + groups_ < p_.shots / 64 || low_;
            if (part && filling_.size() <= static_cast<size_t>(block)) filling_.resize(static_cast<size_t>(block) + 1);
            if (Filling* const now = part ? &filling_[static_cast<size_t>(block)] : nullptr;
                now && now->tile == first_ && now->group <= low_) {
                lanes = now->lanes;
                g = now->group;
            } else {
                lanes.seed(start_, gamma_, static_cast<uint64_t>(first_ + t) * pairs() + p_.blocks.size() +
                                                   static_cast<uint64_t>(block));
            }
            for (; g < low_ + groups_; ++g) {
                if (g && skip >= kJump) {       // only the last block has a rest
                    p_.fill_jump->apply(lanes, skip);
                } else if (g) {
                    lanes.skip(skip);
                }
                if (g < low_) {
                    lanes.skip(steps);
                    continue;
                }
                Unit* const base = fills_.data() + (t * groups_ + g - low_) * R::kUnits;
                if (bits) {
                    lanes.fill<N>(words_.data(), steps);
                    for (int64_t k = 0; k < last; ++k) r_.draw(words + k, 1, base + k * U);
                    continue;
                }
                for (int64_t k0 = 0; k0 < last; k0 += some) {
                    Unit* const out = base + k0 * U;
                    const int64_t now = std::min(some, last - k0);
                    lanes.fill<N>(words_.data(), now * width / kLanes);
                    if (some_to_) {
                        for (int64_t k = 0; k < now; ++k) {
                            r_.draw_some(words + k * width, static_cast<int>(width), out + k * U, some_from_, some_to_);
                        }
                    } else if (!r_.draw_all(words, now, width, out, U)) {
                        for (int64_t k = 0; k < now; ++k) r_.draw(words + k * width, static_cast<int>(width), out + k * U);
                    }
                }
            }
            if (part) filling_[static_cast<size_t>(block)] = {first_, g, lanes};
        }
    }

    uint64_t pairs() const { return plan_pairs(p_); }

    // The generator of a block of fills after the first `group` words of shots of a tile, for the next run on the same tile.
    struct Filling {
        int64_t tile = -1, group = 0;
        Lanes lanes;
    };
    std::vector<Filling> filling_;

    // Collect the places without a branch on the length. Only the first n are read.
    template <class Index, class Effect>
    SDIM_FF_INLINE void scatter_short(int now, const Index* at, const Effect& effect, uint64_t* rows) {
        alignas(64) Index targets[5 * kEvents];
        size_t n = 0;
        for (int i = 0; i < now; ++i) {
            const uint64_t word = effect(i);
            for (int k = 0; k < 5; ++k) targets[n + k] = at[i] + static_cast<Index>((word >> (12 * k)) & 4095);
            n += word >> 60;
        }
        for (size_t i = 0; i < n; ++i) rows[targets[i] >> 6] ^= uint64_t{1} << (targets[i] & 63);
    }

    template <int Pairs>
    SDIM_FF_INLINE void scatter_pairs(const uint64_t* entries, int rank, int now, const uint64_t* source,
                                     const uint64_t* at, const uint64_t* bits, uint64_t* rows) {
        alignas(64) uint64_t targets[4 * Pairs * kEvents];
        size_t n = 0;
        for (int i = 0; i < now; ++i) {
            const uint64_t gate = source[i] >> (rank == 4 ? 2 : 1);
            for (int j = 0; j < Pairs; ++j) {
                const uint64_t pair = entries[gate * Pairs + j];
                for (int k = 0; k < 2; ++k) {
                    const auto word = static_cast<uint32_t>(pair >> (k * 32));
                    targets[n] = at[i] + (word & 32767u);
                    targets[n + 1] = at[i] + ((word >> 15) & 32767u);
                    n += (word >> 30) * ((bits[i] >> (2 * j + k)) & 1);
                }
            }
        }
        for (size_t j = 0; j < n; ++j) rows[targets[j] >> 6] ^= uint64_t{1} << (targets[j] & 63);
    }

    SDIM_FF_INLINE bool try_pairs(const Block& block, int rank, int now, const uint64_t* source, const uint64_t* at,
                                  const uint64_t* bits, uint64_t* rows, int shift) {
        if (!combinations || shift) return false;
        const auto& group = combinations[block.group];
        if (!group.pairs || (2 * group.pairs < rank && block.form < kFirstEvent)) return false;
        const auto* entries = group.entries.get() + static_cast<size_t>(block.first) * group.pairs;
        if (group.pairs == 1) scatter_pairs<1>(entries, rank, now, source, at, bits, rows);
        else scatter_pairs<2>(entries, rank, now, source, at, bits, rows);
        return true;
    }

    // At equal rates the source and the Pauli give one index directly. Fetch
    // the responses independently before collecting their variable numbers of places.
    template <int Rank>
    SDIM_FF_INLINE void scatter_equal(const uint64_t* effects, int now, Lanes& lanes, uint64_t count,
                                     uint32_t mask, uint32_t row_bits, uint32_t fixed, uint64_t* rows) {
        constexpr int kBatch = kBatches * kLanes;
        const uint32_t some = fixed ? 0 : (1u << Rank) - 1;
        alignas(64) uint64_t words[kEvents];
        alignas(64) uint32_t at[kEvents];
        // Consume one group at a time. The last partial group still draws every lane.
        alignas(64) uint64_t raw[kLanes + kBatch];
        for (int start = 0; start < now; start += kBatch) {
            lanes.fill(raw, 1 + kBatches);
            for (int b = 0; b < kBatches; ++b) {
                const uint64_t* own = raw + kLanes + b * kLanes;
                const int to = start + b * kLanes;
                for (int k = 0; k < kLanes; ++k) {
                    const uint32_t field = static_cast<uint32_t>(raw[k] >> (16 * b));
                    const uint32_t pauli = fixed | (field >> kCoefficientBit & some);
                    const uint64_t site = static_cast<uint64_t>((U128(own[k]) * U128(count)) >> 64);
                    words[to + k] = effects[(site << Rank) | pauli];
                    at[to + k] = (field & mask) * row_bits;
                }
            }
        }
        scatter_short(now, at, [&](int i) { return words[i]; }, rows);
    }

    // A flip or phase at equal rates needs just one column. Gather all
    // columns first, then collect the destinations that will be written.
    SDIM_FF_INLINE void scatter_fixed(const uint64_t* entries, int64_t events, Lanes& lanes, uint64_t count,
                                     uint32_t shot_mask, uint32_t row_bits, unsigned which, uint64_t* rows) {
        constexpr int batch = kBatches * kLanes;
        alignas(64) uint64_t raw[kLanes + batch];
        alignas(64) uint32_t columns[kEvents], offsets[kEvents], targets[2 * kEvents];
        for (int64_t done = 0; done < events; done += kEvents) {
            const int now = static_cast<int>(std::min<int64_t>(events - done, kEvents));
            for (int base = 0; base < now; base += batch) {
                lanes.fill(raw, 1 + kBatches);
                for (int b = 0; b < kBatches; ++b) {
                    for (int k = 0; k < kLanes; ++k) {
                        const int i = base + b * kLanes + k;
                        const uint64_t gate = static_cast<uint64_t>((U128(raw[(1 + b) * kLanes + k]) * U128(count)) >> 64);
                        columns[i] = static_cast<uint32_t>(entries[gate] >> which);
                        const auto field = static_cast<uint32_t>(raw[k] >> (16 * b));
                        offsets[i] = (field & shot_mask) * row_bits;
                    }
                }
            }
            int n = 0;
            for (int i = 0; i < now; ++i) {
                const auto word = columns[i];
                targets[n] = offsets[i] + (word & 32767u);
                targets[n + 1] = offsets[i] + ((word >> 15) & 32767u);
                n += static_cast<int>(word >> 30);
            }
            for (int i = 0; i < n; ++i) rows[targets[i] >> 6] ^= uint64_t{1} << (targets[i] & 63);
        }
    }

    // The events of a block of uniform sources at q = 2, in steps without branches: the sources and shots, then the sets of the
    // Paulis that are there, then their places, then the bits. bounds is null if the rates are equal. A candidate that is not
    // kept has no Pauli.
    SDIM_FF_INLINE void scatter_bits(const Table& table, const uint32_t* sets, const uint64_t* bounds, int rank, const Block& block, int64_t events,
                                     Lanes& lanes, uint64_t* rows, int64_t stride, int shift) {
        constexpr int kBatch = kBatches * kLanes;
        const auto count = static_cast<uint64_t>(block.count), mask = static_cast<uint64_t>(p_.shots - 1);
        const uint64_t row_bits = shift ? 1 : static_cast<uint64_t>(stride) * 64;
        const bool one = block.form < kOne;
        const uint64_t fixed = one ? uint64_t{1} << (block.form == kPhase) : 0, some = one ? 0 : (uint64_t{1} << rank) - 1;
        if (one && rank == 2 && !bounds && !shift && combinations && combinations[block.group].pairs == 1 &&
            static_cast<uint64_t>(stride) * p_.shots <= (uint64_t{1} << 26)) {
            const auto* fixed_columns = combinations[block.group].entries.get() + block.first;
            return scatter_fixed(fixed_columns, events, lanes, count, static_cast<uint32_t>(mask),
                                 static_cast<uint32_t>(row_bits), block.form == kPhase ? 32 : 0, rows);
        }
        const uint64_t* effects = combinations && !shift && !combinations[block.group].pairs
                                  ? combinations[block.group].entries.get() : nullptr;
        if (effects) effects += static_cast<size_t>(block.first) << rank;
        // Offsets are bits within one tile, including the padding before observables.
        const bool narrow = effects && !bounds && (rank == 2 || (rank == 4 && !one)) &&
                            static_cast<uint64_t>(stride) * p_.shots <= (uint64_t{1} << 26);
        alignas(64) uint64_t raw[kGroups * (kLanes + kBatch)], source[kEvents], at[kEvents], bits[kEvents];
        for (int64_t done = 0; done < events; done += kEvents) {
            const int now = static_cast<int>(std::min<int64_t>(events - done, kEvents));
            if (narrow) {
                const auto shots_mask = static_cast<uint32_t>(mask), width = static_cast<uint32_t>(row_bits);
                if (rank == 4) scatter_equal<4>(effects, now, lanes, count, shots_mask, width, 0, rows);
                else scatter_equal<2>(effects, now, lanes, count, shots_mask, width, static_cast<uint32_t>(fixed), rows);
                continue;
            }
            const int groups = (now + kBatch - 1) / kBatch;
            lanes.fill(raw, groups * (1 + kBatches));
            for (int g = 0; g < groups; ++g) {
                const uint64_t* words = raw + g * (kLanes + kBatch);
                for (int b = 0; b < kBatches; ++b) {
                    const uint64_t* own = words + kLanes + b * kLanes;
                    const int to = g * kBatch + b * kLanes;
                    for (int k = 0; k < kLanes; ++k) {
                        const uint64_t field = words[k] >> (16 * b);
                        source[to + k] = high(own[k], count) * static_cast<uint64_t>(rank);
                        at[to + k] = (field & mask) * row_bits;
                        bits[to + k] = fixed | (field >> kCoefficientBit & some);
                    }
                    for (int k = 0; bounds && k < kLanes; ++k) {
                        const bool kept = own[k] * count <= bounds[high(own[k], count)];
                        bits[to + k] &= uint64_t{0} - static_cast<uint64_t>(kept);
                    }
                }
            }
            if (effects) scatter_short(now, at, [&](int i) { return effects[source[i] * rank + bits[i]]; }, rows);
            else if (!try_pairs(block, rank, now, source, at, bits, rows, shift))
                scatter_sets(table, sets, rank, now, source, at, bits, rows, stride, shift);
        }
    }

    // If all nontrivial alias cells have the same threshold, the two answers
    // for every possible index fit in one word. The choice still uses exactly
    // the original unsigned comparison and the high bits of the original draw.
    struct ShortChoices {
        uint64_t packed = 0, threshold = 0, mask = 0;
        int rest = 0;

        bool prepare(const Plan& plan, const Table& table, const Table::Sources& s) {
            if (s.common == UINT32_MAX) return false;
            const Kind& kind = plan.kinds[s.common];
            if (kind.bits < 1 || kind.bits > 3) return false;
            rest = 64 - kind.bits;
            mask = (uint64_t{1} << rest) - 1;
            const size_t slots = size_t{1} << kind.bits;
            if (kind.cell < 0 || kind.row < 0 || static_cast<size_t>(kind.cell) > plan.cells.size() ||
                2 * slots > plan.cells.size() - static_cast<size_t>(kind.cell) ||
                static_cast<size_t>(kind.row) > table.paulis.size() ||
                slots > table.paulis.size() - static_cast<size_t>(kind.row)) return false;
            const auto* cells = plan.cells.data() + kind.cell;
            const auto* paulis = table.paulis.data() + kind.row;
            for (int i = 0; i < (1 << kind.bits); ++i) {
                if (cells[2 * i + 1] >= slots) return false;
                const uint64_t cut = cells[2 * i];
                if (cut && cut <= mask) {
                    if (threshold && threshold != cut) return false;
                    threshold = cut;
                }
                const uint32_t primary = paulis[i] & s.active;
                const uint32_t other = cut > mask ? primary : paulis[cells[2 * i + 1]] & s.active;
                // Constant cells must give the same answer on both sides.
                packed |= uint64_t{other} << (4 * i);
                packed |= uint64_t{cut ? primary : other} << (32 + 4 * i);
            }
            return true;
        }
    };

    // For short runs of a wide block, keep a small filter and the actual
    // proposals. A false positive only means checking a bounded prefix.
    // A true duplicate, including a preceding invisible choice, never passes.
    static constexpr int kPrior = 2048;
    template <bool Filter, bool Single = false, bool Masks = false>
    SDIM_FF_INLINE void scatter_choices(const ShortChoices& choices, const Block& block, int64_t events, Lanes& lanes,
                                       uint64_t* rows, uint64_t row_bits, unsigned axis = 0, const Table* dense = nullptr) {
        static_assert(!Masks || !Filter);
        static_assert(!Single || Filter);
        static_assert(kPrior % kEvents == 0 && kEvents % (kBatches * kLanes) == 0);
        const auto visible = static_cast<uint32_t>(choices.packed >> (32 + axis));
        const auto count = static_cast<uint64_t>(block.count);
        const uint64_t* entries = Masks ? nullptr : combinations[block.group].entries.get() + block.first;
        const uint64_t packed = choices.packed, threshold = choices.threshold, mask = choices.mask;
        const int rest = choices.rest;
        constexpr int batch = kBatches * kLanes, words = 1 + kBatches * 2;
        alignas(64) uint32_t keys[kEvents], choices_of[kEvents];
        alignas(64) uint64_t raw[words * kLanes];
        alignas(64) uint32_t kept[kEvents], targets[4 * kEvents];
        constexpr uint32_t slots = 1024;
        alignas(64) uint32_t prior[Filter ? kPrior : 1];
        seen_.bits.assign(Filter ? slots : count, 0);
        uint64_t* const marked = seen_.bits.data();
        for (int64_t done = 0; done < events; done += kEvents) {
            const int now = static_cast<int>(std::min<int64_t>(events - done, kEvents));
            // Decode groups with a fixed stride. The last group is only
            // partly used, and unused lanes never enter the bitmap.
            for (int base = 0; base < now; base += batch) {
                lanes.fill(raw, words);
                for (int b = 0; b < kBatches; ++b) {
                    const uint64_t* own = raw + (1 + 2 * b) * kLanes;
                    for (int k = 0; k < kLanes; ++k) {
                        const int i = base + b * kLanes + k;
                        const uint64_t gate = static_cast<uint64_t>((U128(own[k]) * U128(count)) >> 64);
                        const uint64_t shot = (raw[k] >> (16 * b)) & 63;
                        const uint64_t w = own[kLanes + k];
                        const auto key = static_cast<uint32_t>((gate << 6) | shot);
                        if constexpr (Single) {
                            // Reuse the prior keys as scratch. The rounded-up batch fits
                            // because the filtered limit is a whole number of batches.
                            const auto hit = static_cast<uint32_t>((w & ((uint64_t{1} << 62) - 1)) < threshold);
                            prior[done + i] = (key << 1) | ((visible >> (4 * (w >> 62))) & hit);
                        } else {
                            const uint64_t pick = (w >> rest) + 8 * ((w & mask) < threshold);
                            keys[i] = key;
                            choices_of[i] = static_cast<uint32_t>((packed >> (4 * pick)) & 15);
                        }
                    }
                }
            }
            int n = 0;
            for (int i = 0; i < now; ++i) {
                const uint32_t key = Single ? prior[done + i] >> 1 : keys[i];
                const uint32_t choice = Single ? prior[done + i] & 1u : choices_of[i];
                const uint32_t slot = Filter ? (key >> 6) & (slots - 1) : key >> 6;
                const uint64_t was = marked[slot], bit = uint64_t{1} << (key & 63);
                marked[slot] = was | bit;
                kept[n] = (key << 4) | choice;
                if constexpr (Filter) {
                    const int index = static_cast<int>(done) + i;
                    if constexpr (!Single) prior[index] = key;
                    uint32_t duplicate = 0;
                    if ((was & bit) && choice) {
                        for (int j = 0; j < index; ++j)
                            duplicate |= static_cast<uint32_t>((prior[j] >> (Single ? 1 : 0)) == key);
                    }
                    n += static_cast<int>((duplicate == 0) & (choice != 0));
                } else {
                    n += static_cast<int>(((was & bit) == 0) & (choice != 0));
                }
            }
            if constexpr (Masks) {
                // A short bit table already has each entire generator mask.
                // XOR the live generators separately to retain cancellations.
                // The zero set is the initial all-zero row of the table.
                const auto* sets = dense->groups[block.group].sets.data() + 4 * block.first;
                const size_t stride = static_cast<size_t>(dense->words);
                for (int i = 0; i < n; ++i) {
                    const uint32_t item = kept[i];
                    const auto* active = sets + 4 * (item >> 10);
                    uint64_t* row = rows + ((item >> 4) & 63) * stride;
                    for (uint32_t bits = item & 15; bits; bits &= bits - 1) {
                        const size_t set = active[std::countr_zero(bits)];
                        const uint64_t* mask_row = dense->bits.data() + set * stride;
                        for (size_t w = 0; w < stride; ++w) row[w] ^= mask_row[w];
                    }
                }
                continue;
            }
            int writes = 0;
            for (int i = 0; i < n; ++i) {
                const uint32_t item = kept[i], at = ((item >> 4) & 63) * static_cast<uint32_t>(row_bits);
                const uint64_t pair = entries[item >> 10] >> (32 * axis);
                for (int k = 0; k < (Single ? 1 : 2); ++k) {
                    const uint32_t word = static_cast<uint32_t>(pair >> (k * 32));
                    targets[writes] = at + (word & 32767u);
                    targets[writes + 1] = at + ((word >> 15) & 32767u);
                    writes += static_cast<int>((word >> 30) * (Single ? 1u : (item >> k) & 1u));
                }
            }
            for (int i = 0; i < writes; ++i) rows[targets[i] >> 6] ^= uint64_t{1} << (targets[i] & 63);
        }
    }

    // The same for a block of first events with choice tables. A second event of a gate in a shot has no Pauli.
    SDIM_FF_INLINE void scatter_first(const Table& table, const Table::Sources& s, const Block& block, int64_t events, Lanes& lanes,
                                      uint64_t* rows, int64_t stride, int shift) {
        const auto count = static_cast<uint64_t>(block.count), shots = static_cast<uint64_t>(p_.shots);
        const uint64_t row_bits = shift ? 1 : static_cast<uint64_t>(stride) * 64;
        const auto rank = static_cast<uint64_t>(s.rank);
        const uint32_t* const kinds = s.kinds.data() + block.first;
        const uint64_t* const bounds = block.equal ? nullptr : s.bounds.data() + block.first;
        const uint64_t* const all_cells = p_.cells.data();
        const int64_t batch = kLanes * (1 + block.words), group = kLanes + kBatches * batch;
        constexpr int kGroup = kBatches * kLanes;
        raw_.resize(static_cast<size_t>(kGroups * group));
        // Most first-event tiles fit in a direct bitmap of at most 128 KiB.
        // For sparse blocks keep the hash table, which has no clearing pass.
        constexpr uint64_t limit = 1 << 20;
        const bool direct = count <= limit / shots && events >= 64 &&
                            static_cast<uint64_t>(events) >= (count * shots + 2047) / 2048;
        const bool masks = table.words > 0 && table.words <= 4 && table.words == stride;
        if (direct && block.equal && !shift && block.words == 1 && shots == 64 && rank == 4 && row_bits <= (uint64_t{1} << 26) &&
            (masks || (combinations && combinations[block.group].pairs == 1))) {
            ShortChoices choices;
            if (choices.prepare(p_, table, s)) {
                if (masks)
                    return scatter_choices<false, false, true>(choices, block, events, lanes, rows, row_bits, 0, &table);
                if (count >= 3072 && events <= kPrior) {
                    // Four alias cells, all invisible above the shared cut, and only
                    // one observable Pauli component below it. Check every answer.
                    const auto below = static_cast<uint32_t>(choices.packed >> 32);
                    if (choices.rest == 62 && static_cast<uint32_t>(choices.packed) == 0 && below &&
                        (!(below & ~0x1111u) || !(below & ~0x2222u))) {
                        return scatter_choices<true, true>(choices, block, events, lanes, rows, row_bits,
                                                           (below & 0x2222u) != 0);
                    }
                    return scatter_choices<true>(choices, block, events, lanes, rows, row_bits);
                }
                return scatter_choices<false>(choices, block, events, lanes, rows, row_bits);
            }
        }
        if (direct) seen_.bits.assign((count * shots + 63) / 64, 0);
        else seen_.start(events);
        alignas(64) uint64_t source[kEvents], at[kEvents], bits[kEvents];
        for (int64_t done = 0; done < events; done += kEvents) {
            const int now = static_cast<int>(std::min<int64_t>(events - done, kEvents));
            const int groups = (now + kGroup - 1) / kGroup;
            lanes.fill(raw_.data(), groups * group / kLanes);
            int n = 0;
            for (int i = 0; i < now; ++i) {
                const uint64_t* words = raw_.data() + i / kGroup * group;
                const int b = i % kGroup / kLanes, k = i % kLanes;
                const uint64_t shot = words[k] >> (16 * b) & (shots - 1);
                const uint64_t* own = words + kLanes + b * batch + k;
                const uint64_t gate = high(own[0], count), w = own[kLanes];
                const Kind& kind = p_.kinds[s.common == UINT32_MAX ? kinds[gate] : s.common];
                const int rest = 64 - kind.bits;
                const uint64_t* cells = all_cells + kind.cell;
                const uint64_t first = w >> rest;
                const uint64_t cell = (w & ((uint64_t{1} << rest) - 1)) >= cells[2 * first] ? cells[2 * first + 1] : first;
                bool kept = !bounds || own[0] * count <= bounds[gate];
                const uint64_t key = gate * shots + shot;
                if (direct) {
                    uint64_t& seen = seen_.bits[key >> 6];
                    const uint64_t bit = uint64_t{kept} << (key & 63);
                    kept &= !(seen & bit);
                    seen |= bit;
                } else {
                    kept = kept && seen_.add(key);
                }
                // Even an invisible first Pauli excludes later hits on the
                // same gate and shot. Filter only after marking the event.
                const uint32_t pauli = table.paulis[static_cast<size_t>(kind.row) + cell] & s.active;
                source[n] = gate * rank;
                at[n] = shot * row_bits;
                bits[n] = pauli;
                n += static_cast<int>(kept & (pauli != 0));
            }
            if (n && !try_pairs(block, s.rank, n, source, at, bits, rows, shift))
                scatter_sets(table, s.sets.data() + static_cast<uint64_t>(block.first) * rank, s.rank, n, source, at, bits, rows, stride, shift);
        }
    }

    // Adds events 0 .. now - 1 to the rows. bits says which of the `rank` sets from sets + source on an event has, and `at` is
    // the first bit of its shot.
    SDIM_FF_INLINE void scatter_sets(const Table& table, const uint32_t* sets, int rank, int now, const uint64_t* source, const uint64_t* at,
                                     const uint64_t* bits, uint64_t* rows, int64_t stride, int shift) {
        constexpr int kNear = 4;        // so many places are copied at once
        const bool whole = table.words && !shift;
        const uint32_t *ends = table.ends.data(), *places = table.places.data();
        alignas(64) uint64_t set_at[4 * kEvents + 4];
        alignas(64) uint32_t set[4 * kEvents + 4];
        size_t n = 0;
        for (int i = 0; i < now; ++i) {
            const uint32_t* own = sets + source[i];
            for (int k = 0; k < rank; ++k) {
                set[n] = own[k];
                set_at[n] = at[i];
                n += static_cast<size_t>((own[k] != 0) & (bits[i] >> k));
            }
        }
        // For rows or tables beyond the caches each step fetches what the next one reads, for all events.
        const bool ahead = !whole && (shift ? int64_t{1} << shift : p_.shots) * stride * 8 > kFarBytes;
        if (ahead) {
            for (size_t i = 0; i < n; ++i) SDIM_FF_FETCH(ends + set[i]);
            for (size_t i = 0; i < n; ++i) SDIM_FF_FETCH(places + ends[set[i]]);
        }
        if (whole) {
            for (size_t i = 0; i < n; ++i) {
                uint64_t* row = rows + (set_at[i] >> 6);
                const uint64_t* own = table.bits.data() + static_cast<size_t>(set[i]) * static_cast<size_t>(stride);
                for (int64_t w = 0; w < stride; ++w) row[w] ^= own[w];
            }
            return;
        }
        size_t m = 0, room = targets_.size();
        uint64_t* targets = targets_.data();
        for (size_t i = 0; i < n; ++i) {
            const uint32_t* from = places + ends[set[i]];
            const size_t size = ends[set[i] + 1] - ends[set[i]];
            if (room < m + size + kNear) {
                targets_.resize(room = 2 * (m + size) + 4096);
                targets = targets_.data();
            }
            uint64_t* to = targets + m;
            for (int k = 0; k < kNear; ++k) to[k] = set_at[i] + (uint64_t{from[k]} << shift);
            if (size > kNear) {
                for (size_t k = kNear; k < size; ++k) to[k] = set_at[i] + (uint64_t{from[k]} << shift);
            }
            m += size;
        }
        const uint64_t* const to = targets;
        if (ahead) {
            for (size_t i = 0; i < m; ++i) SDIM_FF_FETCH_TO(rows + (to[i] >> 6));
        }
        // Four at a time, since the speed of so short a loop depends on its place in the library.
        const auto flip = [rows](uint64_t at) SDIM_FF_INLINE_LAMBDA { rows[at >> 6] ^= uint64_t{1} << (at & 63); };
        size_t i = 0;
        for (; i + 4 <= m; i += 4) {
            flip(to[i]);
            flip(to[i + 1]);
            flip(to[i + 2]);
            flip(to[i + 3]);
        }
        for (; i < m; ++i) flip(to[i]);
    }

    // Calls emit(block, run, pair, source, shot, exponents) for the events of the tiles that land on shots from .. to - 1
    // of them.
    //
    // whole(block, base, events, lanes) can take over a block whose shots are all wanted, and returns whether it did. If it
    // did not, it left the lanes as they were.
    //
    // With kNamed the events name their source only: emit(block, source, share, shot, exponents), where a source whose kind has a
    // `keep` has the event if share < keep. With by_run that has been checked, and share is 0.
    template <bool kNamed = false, class Emit, class Whole>
    SDIM_FF_INLINE void draw_events(int64_t first, int64_t tiles, int64_t from, int64_t to, Emit&& emit, Whole&& whole) {
        const uint64_t mask = static_cast<uint64_t>(p_.shots - 1);
        const uint64_t q = r_.q;
        for (int64_t t = 0; t < tiles; ++t) {
            const int64_t base = t * p_.shots;
            for (size_t b = 0; b < p_.blocks.size(); ++b) {
                const Block& block = p_.blocks[b];
                Lanes lanes;
                alignas(64) uint64_t head[kLanes];
                lanes.seed(start_, gamma_, static_cast<uint64_t>(first + t) * pairs() + b);
                lanes.fill(head, 1);
                int64_t n = p_.shots;
                if (!block.every) {
                    n = kept_counts_ ? p_.counts[block.counts](head[0]) : KeptCounts::count(block.mean, head[0], tables_);
                    if (n < 0 && (p_.means.empty() || !exact_poisson_count(p_.means[b].data(), head[0], n))) {
                        nb::gil_scoped_acquire gil;
                        if (p_.means.empty()) {
                            n = nb::cast<int64_t>(slow_count_(b, head[0]));
                        } else {
                            const auto& mean = p_.means[b];
                            n = nb::cast<int64_t>(slow_count_(mean[0], mean[1], mean[2], head[0]));
                        }
                    }
                }
                if (n == 0) continue;
                if (!block.every && from <= base && base + p_.shots <= to &&
                    whole(block, base, n, lanes)) {
                    continue;
                }
                const Group& sites = p_.circuit.groups[static_cast<size_t>(block.group)];
                const auto begin = static_cast<uint64_t>(block.first);
                const auto count = static_cast<uint64_t>(block.count);
                const int64_t batch = kLanes * (1 + block.words), group = kLanes + kBatches * batch;
                raw_.resize(static_cast<size_t>(kGroups * group));
                if (block.form >= kFirstEvent && !block.every) seen_.start(n);
                const bool some = !block.every && (from > base || base + p_.shots > to);
                constexpr int kGroup = kBatches * kLanes;
                for (int64_t done = 0; done < n; done += kEvents) {
                    const int now = static_cast<int>(std::min<int64_t>(n - done, kEvents));
                    const int64_t groups = (now + kGroup - 1) / kGroup;
                    lanes.fill(raw_.data(), groups * group / kLanes);
                    uint32_t left = 0;      // of the group g, the candidates that are still to do
                    for (int g = -1;;) {
                        while (!left && ++g < groups) {
                            left = some ? wanted(raw_.data() + g * group, mask, static_cast<uint64_t>(from - base),
                                                 static_cast<uint64_t>(to - from))
                                        : ~uint32_t{0};
                            if (now - g * kGroup < kGroup) left &= (uint32_t{1} << (now - g * kGroup)) - 1;
                        }
                        if (!left) break;
                        const int i = std::countr_zero(left);
                        left &= left - 1;
                        const uint64_t* words = raw_.data() + g * group;
                        const uint64_t field = words[i & 7] >> (16 * (i >> 3));
                        const int64_t shot = base + (block.every ? done + g * kGroup + i : static_cast<int64_t>(field & mask));
                        if (shot < from || shot >= to) continue;
                        const uint64_t* own = words + kLanes + (i >> 3) * batch + (i & 7);
                        const uint64_t source = high(own[0], count);
                        if constexpr (kNamed) {
                            uint32_t v[4] = {0, 0, 0, 0};
                            uint64_t share = own[0] * count;
                            if (p_.by_run) {
                                const Kind& kind = p_.kinds[sites.run(begin + source).kind];
                                if (!block.equal && !kind.all && share >= kind.keep) continue;
                                if (block.form >= kFirstEvent && !block.every &&
                                    !seen_.add(source * static_cast<uint64_t>(p_.shots) + (field & mask))) {
                                    continue;
                                }
                                values(block, kind, field, own + kLanes, q, v);
                                share = 0;
                            } else {
                                values(block, Kind{}, field, own + kLanes, q, v);
                            }
                            if (v[0] | v[1] | v[2] | v[3]) emit(block, begin + source, share, shot, v);
                            continue;
                        } else {
                        const Group::Site run = sites.site(begin + source);
                        const Kind& kind = p_.kinds[run.kind];
                        if (!block.equal && !kind.all && own[0] * count >= kind.keep) continue;
                        if (block.form >= kFirstEvent && !block.every &&
                            !seen_.add(source * static_cast<uint64_t>(p_.shots) + (field & mask))) {
                            continue;
                        }
                        const Group::Pair& pair = sites.pairs[run.pair];
                        uint32_t v[4] = {0, 0, 0, 0};
                        values(block, kind, field, own + kLanes, q, v);
                        if (v[0] | v[1] | v[2] | v[3]) emit(block, run, pair, begin + source, shot, v);
                        }
                    }
                }
            }
        }
    }

    // The exponents of an event. Value word k is w[8 k].
    SDIM_FF_INLINE void values(const Block& block, const Kind& kind, uint64_t field, const uint64_t* w, uint64_t q,
                               uint32_t* v) const {
        if (block.form < kFirstEvent) {
            const int rank = block.form < kOne ? 1 : block.form == kOne ? 2 : 4;
            uint32_t* to = v + (block.form == kPhase);
            if (q == 2) {
                for (int t = 0; t < rank; ++t) to[t] = static_cast<uint32_t>(field >> (kCoefficientBit + t) & 1);
                if (rank == 1 && !block.every) to[0] = 1;
            } else if (rank == 1) {
                to[0] = static_cast<uint32_t>(block.every ? high(w[0], q) : 1 + high(w[0], q - 1));
            } else {
                uint64_t x = 0;
                for (int t = 0; t < rank; ++t) {
                    if (t % p_.per_word == 0) x = w[kLanes * (t / p_.per_word)];
                    to[t] = static_cast<uint32_t>(high(x, q));
                    x *= q;
                }
            }
        } else if (kind.rank) {
            uint32_t* to = v + kind.phase;
            const uint64_t* bounds = p_.cells.data() + kind.cell;
            int t = 0;
            while (t < kind.rank - 1 && w[0] >= bounds[t]) ++t;
            to[t] = static_cast<uint32_t>(1 + high(w[kLanes * (1 + t)], q - 1));
            for (int k = t + 1; k < kind.rank; ++k) to[k] = static_cast<uint32_t>(high(w[kLanes * (1 + k)], q));
        } else {
            const int rest = 64 - kind.bits;
            uint64_t cell = w[0] >> rest;
            const uint64_t* cells = p_.cells.data() + kind.cell;
            if ((w[0] & ((uint64_t{1} << rest) - 1)) >= cells[2 * cell]) cell = cells[2 * cell + 1];
            const uint32_t* row = p_.choices.data() + 4 * (kind.row + static_cast<int64_t>(cell));
            int star = 0;
            for (int k = 0; k < 4; ++k) {
                v[k] = row[k];
                if (kind.stars && row[k]) v[k] = static_cast<uint32_t>(1 + high(w[kLanes * ++star], q - 1));
            }
        }
    }

    // Sorts entries place << low | event, which come with rising events, for places up to `top`.
    SDIM_FIRST_CALL void sort_events(std::vector<uint64_t>& order, int low, uint64_t top) {
        const size_t n = order.size();
        if (n < 512) {
            std::sort(order.begin(), order.end());
            return;
        }
        constexpr int kDigit = 11;
        spare_.resize(n);
        for (int shift = low; shift == low || (shift < 64 && top >> (shift - low)); shift += kDigit) {
            uint32_t count[(1 << kDigit) + 1] = {};
            for (const uint64_t x : order) ++count[(x >> shift & ((1 << kDigit) - 1)) + 1];
            for (int k = 0; k < 1 << kDigit; ++k) count[k + 1] += count[k];
            for (const uint64_t x : order) spare_[count[x >> shift & ((1 << kDigit) - 1)]++] = x;
            order.swap(spare_);
        }
    }

    const Plan& p_;
    R r_;
    uint64_t start_, gamma_;
    nb::handle slow_count_;
    const bool kept_counts_;                // whether p_.counts is there
    const bool tables_;                     // whether the first count of a mean makes its table, see KeptCounts
    int64_t low_ = 0, groups_ = 0;
    int some_from_ = 0, some_to_ = 0;       // the wanted shots of a run of one word, or 0 for all of them
    int64_t first_ = 0, tiles_ = 1, filled_ = -1;
    ScratchLease<Work<Unit>> work_;
    std::vector<Event>& events_ = work_->events;
    std::vector<uint64_t>&order_ = work_->order, &spare_ = work_->spare, &raw_ = work_->raw, &words_ = work_->words,
        &targets_ = work_->targets;
    std::unique_ptr<Unit[]>& records_ = work_->records;
    size_t& room_ = work_->room;
    std::vector<Unit>&frame_ = work_->frame, &fills_ = work_->fills;
    Seen& seen_ = work_->seen;
    struct Place {      // in the sources of a group
        uint64_t source = 0;
        size_t next = 0;
    };
    // Of a circuit object.
    std::vector<uint64_t>& shares_ = work_->shares;
    std::vector<std::vector<uint64_t>>& sorted_ = work_->sorted;
    std::vector<Unit>& columns_ = work_->columns;
    std::vector<Place> places_;
};

inline void transpose64(uint64_t* block) {
    uint64_t m = 0x00000000FFFFFFFFull;
    for (int j = 32; j != 0; j >>= 1, m ^= m << j) {
        for (int k = 0; k < 64; k += 2 * j) {
            for (int i = k; i < k + j; ++i) {
                const uint64_t t = ((block[i] >> j) ^ block[i + j]) & m;
                block[i] ^= t << j;
                block[i + j] ^= t;
            }
        }
    }
}

// Where the rows of a run go: values of `item` bytes, or packed bits with item 0.
// Shots from .. to - 1 of a run of W words, one part (detectors or observables) after the other.
template <class R, int W>
SDIM_FF_INLINE void write_rows(const Run<R>& run, int64_t from, int64_t to, const Target& out, Isa isa,
                               std::vector<uint64_t>& rows) {
    using Unit = typename R::Unit;
    int64_t base = 0;
    for (int part = 0; part < 2; ++part) {
        const int64_t width = out.width[part];
        if constexpr (R::kUnits == 1) {
            const int64_t stride = (width + 63) / 64;
            if (W == 1 && to - from <= kFewShots) {     // each bit alone, which takes less than to turn the squares around
                rows.assign(static_cast<size_t>(stride * (to - from)), 0);
                for (int64_t c = 0; c < width; ++c) {
                    uint64_t column[W];
                    run.template column<W>(base + c, column);
                    for (int64_t s = from; s < to; ++s) {
                        rows[static_cast<size_t>((s - from) * stride + c / 64)] |= (column[0] >> s & 1) << (c & 63);
                    }
                }
                if (width) {
                    write_columns(reinterpret_cast<const uint8_t*>(rows.data()), 8 * stride, to - from, 0, width, out.item,
                                  out.data[part], out.how, isa);
                }
                base += width;
                continue;
            }
            // Only the requested rows need scratch space, including for
            // a short last word or a slice starting in the middle of one.
            rows.resize(static_cast<size_t>(stride * (to - from)));
            for (int64_t c0 = 0; c0 < width; c0 += 64) {
                uint64_t square[W][64] = {};
                for (int64_t c = c0; c < std::min(width, c0 + 64); ++c) {
                    uint64_t column[W];
                    run.template column<W>(base + c, column);
                    for (int w = 0; w < W; ++w) square[w][c - c0] = column[w];
                }
                for (int64_t w = from / 64; w < (to + 63) / 64; ++w) {
                    transpose64(square[w]);
                    const int64_t low = std::max<int64_t>(64 * w, from), high = std::min<int64_t>(64 * w + 64, to);
                    for (int64_t s = low; s < high; ++s) rows[static_cast<size_t>((s - from) * stride + c0 / 64)] = square[w][s - 64 * w];
                }
            }
            if (width) {
                write_columns(reinterpret_cast<const uint8_t*>(rows.data()), 8 * stride, to - from, 0, width,
                              out.item, out.data[part], out.how, isa);
            }
        } else {
            using Value = typename R::Value;
            constexpr int kSize = sizeof(Value);
            const auto column = [&](int64_t c, Unit* units) { run.template column<W>(base + c, units); };
            if (width * out.item >= kClearedRow && out.item > kSize) {
                // The squares go to small rows first. In long ones each square would touch as many pages as it has shots.
                rows.resize((static_cast<size_t>(width * (to - from)) * sizeof(Value) + 7) / 8);
                auto* const small = reinterpret_cast<uint8_t*>(rows.data());
                write_values<R, W>(column, width, from, to, small, kSize, width);
                write_residues(small, kSize, width * kSize, to - from, 0, width, out.item, out.data[part], out.how, isa);
            } else {
                write_values<R, W>(column, width, from, to, out.data[part], out.item, width);
            }
        }
        base += width;
    }
}

// Copies n >= 8 bytes. The last step overlaps the one before it, so that short rows need no loop over single bytes.
SDIM_FF_INLINE void copy_bytes(uint8_t* to, const uint8_t* from, size_t n) {
    if (n >= 256) {
        std::memcpy(to, from, n);
    } else if (n >= 16) {
        for (size_t at = 0; at + 16 < n; at += 16) std::memcpy(to + at, from + at, 16);
        std::memcpy(to + n - 16, from + n - 16, 16);
    } else {
        uint64_t first, last;
        std::memcpy(&first, from, 8);
        std::memcpy(&last, from + n - 8, 8);
        std::memcpy(to, &first, 8);
        std::memcpy(to + n - 8, &last, 8);
    }
}

// Rows of residues as values of type T. A row of N values, or of `width` with N = 0.
template <int N, class T, class Value>
SDIM_FF_INLINE void widen_rows(const Value* rows, int64_t stride, int64_t count, int64_t width, T* out) {
    const int64_t n = N ? N : width;
    for (int64_t s = 0; s < count; ++s) {
        const Value* row = rows + s * stride;
        T* to = out + s * n;
        if constexpr (N == 0 && sizeof(T) == sizeof(Value)) {       // at least 9 values, see widen()
            copy_bytes(reinterpret_cast<uint8_t*>(to), reinterpret_cast<const uint8_t*>(row), static_cast<size_t>(n) * sizeof(T));
        } else {
            for (int64_t c = 0; c < n; ++c) to[c] = static_cast<T>(row[c]);
        }
    }
}

// Short rows have a loop for their length, since most of their time is not in the values.
template <class T, class Value>
SDIM_FF_INLINE void widen(const Value* rows, int64_t stride, int64_t count, int64_t width, uint8_t* data) {
    T* out = reinterpret_cast<T*>(data);
    switch (width) {
        case 1: return widen_rows<1>(rows, stride, count, width, out);
        case 2: return widen_rows<2>(rows, stride, count, width, out);
        case 3: return widen_rows<3>(rows, stride, count, width, out);
        case 4: return widen_rows<4>(rows, stride, count, width, out);
        case 5: return widen_rows<5>(rows, stride, count, width, out);
        case 6: return widen_rows<6>(rows, stride, count, width, out);
        case 7: return widen_rows<7>(rows, stride, count, width, out);
        case 8: return widen_rows<8>(rows, stride, count, width, out);
        default: return widen_rows<0>(rows, stride, count, width, out);
    }
}

// The same from rows of a table.
template <class R>
SDIM_FF_INLINE void write_table_rows(const typename R::Value* rows, int64_t stride, int64_t count, const Target& out, Isa isa) {
    int64_t base = 0;
    for (int part = 0; part < 2; ++part) {
        const int64_t width = out.width[part];
        if (width == 0) continue;
        if constexpr (R::kUnits == 1) {
            // The whole rows and the first column, since write_columns may read to the end of the last row.
            write_columns(reinterpret_cast<const uint8_t*>(rows), 8 * stride, count, 64 * base, width, out.item,
                          out.data[part], out.how, isa);
            base += (width + 63) / 64;
        } else {
            uint8_t* to = out.data[part];
            constexpr int kSize = sizeof(typename R::Value);
            if ((out.how != Write::all || width * out.item >= kClearedRow) && out.item >= kSize) {
                write_residues(reinterpret_cast<const uint8_t*>(rows), kSize, stride * kSize, count, base, width, out.item, to, out.how, isa);
                base += width;
                continue;
            }
            switch (out.item) {
                case 1: widen<uint8_t>(rows + base, stride, count, width, to); break;
                case 2: widen<uint16_t>(rows + base, stride, count, width, to); break;
                case 4: widen<uint32_t>(rows + base, stride, count, width, to); break;
                default: widen<uint64_t>(rows + base, stride, count, width, to); break;
            }
            base += width;
        }
    }
}

// One run: the shots first .. first + count - 1 of the stream, which lie in W words of whole tiles, or of a part of one
// tile that starts at a multiple of W words.
template <class R, int W>
SDIM_FF_INLINE void run_shots(const Plan& p, Run<R>& run, int64_t first, int64_t count, const Target& out,
                              Isa isa, std::vector<uint64_t>& rows) {
    const int64_t tile = first / p.shots, from = first - tile * p.shots;
    const int64_t tiles = W * 64 / p.shots, low = tiles ? 0 : from / 64 / W * W;
    if (p.core) {
        run.template go_core<W>(tile, tiles, low, from, from + count, out, isa);
        return;
    } else {
        run.template go<W>(tile, tiles, low, from, from + count);
    }
    if constexpr (R::kUnits == 1) {
        if (out.columns) {
            for (int64_t c = 0; c < out.width[0]; ++c) run.template column<W>(c, out.column(c));
            return;
        }
    }
    write_rows<R, W>(run, from - 64 * low, from - 64 * low + count, out, isa, rows);
}

template <class R, bool kTable>
SDIM_FF_INLINE void run_width(const Plan& p, const Table* table, Run<R>& run, int words, int64_t first, int64_t count, const Target& out, Isa isa,
                              std::vector<uint64_t>& rows) {
    if constexpr (kTable) {
        const int64_t tile = first / p.shots, from = first - tile * p.shots;
        using Value = typename R::Value;
        const int64_t stride = R::kUnits == 1 ? (out.width[0] + 63) / 64 + (out.width[1] + 63) / 64 : out.width[0] + out.width[1];
        if constexpr (R::kUnits == 1) {
            if (out.columns) {
                run.scatter(*table, tile, words * 64 / p.shots, from, from + count, out.column(0), stride, isa, false, out.column_shift);
                return;
            }
        }
        // A sparse table can queue the additions without a scratch row.
        // Collect events once, before selecting a writer for the output type.
        const bool apart = run.takes_apart(*table, count, stride);
        Value* to = nullptr;
        if (!apart) {
            rows.assign((static_cast<size_t>(stride * count) * sizeof(Value) + 7) / 8, 0);
            to = reinterpret_cast<Value*>(rows.data());
        }
        run.scatter(*table, tile, words * 64 / p.shots, from, from + count, to, stride, isa, apart);
        if constexpr (R::kUnits != 1) {
            if (apart) {
                constexpr int item = sizeof(Value);
                const int64_t bytes = out.width[0] * out.item;
                if (out.how != Write::stream && out.item >= item &&
                    (bytes >= kClearedRow || (out.item == item && bytes >= 1024))) {
                    switch (out.item) {
                        case 1: return run.template write_out<uint8_t>(*table, count, out);
                        case 2: return run.template write_out<uint16_t>(*table, count, out);
                        case 4: return run.template write_out<uint32_t>(*table, count, out);
                        default: return run.template write_out<uint64_t>(*table, count, out);
                    }
                }
                const int64_t some = std::max<int64_t>(1, kBlock / (stride * item));
                rows.resize((static_cast<size_t>(stride * some) * item + 7) / 8);
                to = reinterpret_cast<Value*>(rows.data());
                run.write_apart(*table, count, to, stride, some, [&](int64_t shot, int64_t n) {
                    Target now = out;
                    for (int part = 0; part < 2; ++part) now.data[part] += shot * out.width[part] * out.item;
                    write_table_rows<R>(to, stride, n, now, isa);
                });
                return;
            }
        }
        write_table_rows<R>(to, stride, count, out, isa);
    } else {
        switch (words) {
            case 1: run_shots<R, 1>(p, run, first, count, out, isa, rows); break;
            case 2: run_shots<R, 2>(p, run, first, count, out, isa, rows); break;
            case 4: run_shots<R, 4>(p, run, first, count, out, isa, rows); break;
            case 8: run_shots<R, 8>(p, run, first, count, out, isa, rows); break;
            default: run_shots<R, 16>(p, run, first, count, out, isa, rows); break;
        }
    }
}

// A run from a table and one through the gates are functions of their own. In one function a change to the first
// cost the second up to 10 % of its speed.
template <class R, bool kTable>
void run_plain(const Plan& p, const Table* table, Run<R>& run, int words, int64_t first, int64_t count, const Target& out, Isa isa,
               std::vector<uint64_t>& rows) {
    run_width<R, kTable>(p, table, run, words, first, count, out, isa, rows);
}

#ifdef SDIM_FF_X86
template <class R, bool kTable>
SDIM_FF_TARGET("avx2,bmi,bmi2")
void run_avx2(const Plan& p, const Table* table, Run<R>& run, int words, int64_t first, int64_t count, const Target& out, Isa isa,
              std::vector<uint64_t>& rows) {
    run.fill_block = Run<R>::make_avx2;
    run.collect = Run<R>::collect_avx2;
    run_width<R, kTable>(p, table, run, words, first, count, out, isa, rows);
}

template <class R, bool kTable>
SDIM_FF_TARGET(SDIM_FF_512)
void run_avx512(const Plan& p, const Table* table, Run<R>& run, int words, int64_t first, int64_t count, const Target& out, Isa isa,
                std::vector<uint64_t>& rows) {
    run.fill_block = Run<R>::make_avx512;
    run.collect = Run<R>::collect_avx512;
    run_width<R, kTable>(p, table, run, words, first, count, out, isa, rows);
}
#endif

// The kernel for `isa` on a CPU with these words. The AVX2 one uses BMI1 and BMI2, which the avx2 level does not promise.
inline Isa kernel_of(Isa isa, const X86Words& words) {
#ifdef SDIM_FF_X86
    return x86_bmi_kernel(isa_name(isa), words);
#else
    (void)isa, (void)words;
    return Isa::scalar;
#endif
}

inline constexpr int64_t kTableBytes = 1 << 19, kFrameBytes = 1 << 19;

template <class R>
void sample_as(const Plan& p, const Table* table, R ring, uint64_t start, uint64_t gamma, nb::handle slow_count, bool kept_counts, int64_t first, int64_t count, Target out, Isa isa,
               const SmallFrame::ColumnReader* reader) {
    Run<R> run(p, ring, start, gamma, slow_count, kept_counts, reader == nullptr);
    if constexpr (R::kUnits == 1) {
        // Short bit tables already scatter whole rows. For the next few words
        // use combinations only at high proposal rates and after the usual
        // complete-tile budget. A core table may have dropped the circuit ends.
        if (table && !table->words && !out.columns && count >= p.shots &&
            (out.width[0] >= 512 ||
             (table->frequent_paulis && (out.width[0] + 63) / 64 + (out.width[1] + 63) / 64 > 4)))
            run.combinations = table->short_paulis(first, count, p.shots, out.width[0]);
    }
    std::vector<uint64_t>& rows = run.rows();
    [[maybe_unused]] const Isa kernel = kernel_of(isa, x86_words());
    int64_t usual = out.most_words ? std::min(out.most_words, 8) : 8;
    // The rows of a table are made in a block, which should stay in the L2 cache.
    if (table && R::kUnits > 1) {
        usual = std::min(usual, kTableBytes / 64 / static_cast<int64_t>(sizeof(typename R::Value)) / std::max<int64_t>(1, out.width[0] + out.width[1]));
    }
    const int least = static_cast<int>(p.shots / 64);
    int most = std::max(least, static_cast<int>(usual));
    // So should the frame of a run through the gates. Fewer shots together give the same rows.
    if (!table) {
        const int64_t bytes = 2 * p.circuit.n * R::kUnits * static_cast<int64_t>(sizeof(typename R::Unit));
        while (most > 1 && bytes * most > kFrameBytes) most /= 2;
    }
#ifdef SDIM_FF_X86
    // Short rows of a table are faster with 256 bits, up to 1.7 times at d = 3. The rows are the same.
    const bool narrow = table && out.width[0] + out.width[1] < 512 && kernel_of(Isa::avx2, x86_words()) == Isa::avx2;
#endif
    const auto draw = [&](auto from_table, int64_t count) {
        constexpr bool kTable = decltype(from_table)::value;
        while (count > 0) {
            const int64_t skip = first % p.shots;
            // Fewer words than a tile has are enough for a few shots in the gates.
            int words = table ? least : 1;
            const auto reach = [&] { return (skip / 64 / words + 1) * words * 64 - skip; };
            while (words < most && reach() < count) words *= 2;
            const int64_t now = std::min(count, reach());
#ifdef SDIM_FF_X86
            if (kernel == Isa::avx512 && !narrow) {
                run_avx512<R, kTable>(p, table, run, words, first, now, out, isa, rows);
            } else if (kernel == Isa::avx512 || kernel == Isa::avx2) {
                run_avx2<R, kTable>(p, table, run, words, first, now, out, isa, rows);
            } else
#endif
            {
                run_plain<R, kTable>(p, table, run, words, first, now, out, isa, rows);
            }
            out.word += now / 64;
            for (int part = 0; part < 2 && !out.columns; ++part) {
                out.data[part] += now * (out.item ? out.width[part] * out.item : (out.width[part] + 7) / 8);
            }
            first += now;
            count -= now;
        }
    };
    const auto draw_all = [&](int64_t count) { table ? draw(std::true_type{}, count) : draw(std::false_type{}, count); };
    if (!reader) return draw_all(count);
    const int64_t block = int64_t{1} << out.column_shift;
    const auto size = static_cast<size_t>(out.width[0] * (block / 64));
    for (int64_t done = 0; done < count; done += block) {
        const int64_t now = std::min(count - done, block);
        out.word = 0;
        if (table) std::memset(out.columns, 0, size * sizeof(uint64_t));
        draw_all(now);
        (*reader)(done, now);
    }
}

// Shot 0 of the stream alone. Only its events depend on the instruction set, and with strong noise they take most of the time.
template <class R>
void sample_one(const Plan& p, R ring, uint64_t start, uint64_t gamma, nb::handle slow_count, bool kept_counts, const Target& out, [[maybe_unused]] Isa isa) {
    Run<R> run(p, ring, start, gamma, slow_count, kept_counts);
#ifdef SDIM_FF_X86
    const Isa kernel = kernel_of(isa, x86_words());
    if (kernel == Isa::avx512) {
        run.fill_block = Run<R>::make_avx512;
        run.collect = Run<R>::collect_avx512;
    } else if (kernel == Isa::avx2) {
        run.fill_block = Run<R>::make_avx2;
        run.collect = Run<R>::collect_avx2;
    }
#endif
    run.first_row(out);
}

// Keep the instantiations out of the reader and bindings. A thread shares the
// scratch of runs with the same unit type across all of these translation units.
extern template void sample_one<Bits>(const Plan&, Bits, uint64_t, uint64_t, nb::handle, bool, const Target&, Isa);
extern template void sample_one<Residues<uint32_t>>(const Plan&, Residues<uint32_t>, uint64_t, uint64_t, nb::handle, bool, const Target&, Isa);
extern template void sample_as<Bits>(const Plan&, const Table*, Bits, uint64_t, uint64_t, nb::handle, bool,
                                     int64_t, int64_t, Target, Isa, const SmallFrame::ColumnReader*);
extern template void sample_as<Trits>(const Plan&, const Table*, Trits, uint64_t, uint64_t, nb::handle, bool,
                                      int64_t, int64_t, Target, Isa, const SmallFrame::ColumnReader*);
extern template void sample_as<Residues<uint8_t>>(const Plan&, const Table*, Residues<uint8_t>, uint64_t, uint64_t, nb::handle, bool,
                                                  int64_t, int64_t, Target, Isa, const SmallFrame::ColumnReader*);
extern template void sample_as<Residues<uint16_t>>(const Plan&, const Table*, Residues<uint16_t>, uint64_t, uint64_t, nb::handle, bool,
                                                   int64_t, int64_t, Target, Isa, const SmallFrame::ColumnReader*);
extern template void sample_as<Residues<uint32_t>>(const Plan&, const Table*, Residues<uint32_t>, uint64_t, uint64_t, nb::handle, bool,
                                                   int64_t, int64_t, Target, Isa, const SmallFrame::ColumnReader*);

}  // namespace sdim_native::frame_detail
