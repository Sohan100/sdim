// The frame sampler of docs/design/frame-events.md, forwards through the gates of a circuit.
//
// FrameForward reads the operations of a circuit once, from the flat arrays of its store or from the arrays that
// sdim._frame_forward makes of any circuit. It keeps a list of gates of 8 bytes each, the noise gates that can fire and
// the linear detectors, and looks at nothing backwards. A run draws the events of a few tiles, sorts them by their place
// in the list and takes 64 shots or more through the gates at a time.
//
// A row of the frame is held in one of three ways: a bit for each shot at q = 2, two bits at q = 3, and an integer of 1,
// 2 or 4 bytes otherwise. The kernel is the same for all of them.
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
#endif
#else
#define SDIM_FF_INLINE __forceinline
#define SDIM_FF_INLINE_LAMBDA
#define SDIM_FF_FETCH(p) static_cast<void>(p)
#define SDIM_FF_FETCH_TO(p) static_cast<void>(p)
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using sum_texts::mix;
using sum_texts::read_value;
using sum_texts::Term;
using sum_texts::Texts;

// The forms of a source (sdim._frame_draws), and the gate ids of sdim.
enum { kFlip, kPhase, kOne, kTwo, kFirstEvent };
enum { kH = 5, kHInv, kP, kPInv, kCnot, kCnotInv, kCz, kCzInv, kSwap, kM, kMX, kReset, kN1, kN2, kDetector, kObservable,
       kTick, kMul };
constexpr int kLanes = 8, kBatches = 4, kGroups = 8, kCoefficientBit = 12;
constexpr int kEvents = kGroups * kBatches * kLanes;    // of one round
constexpr int64_t kFillBlock = 1024;
constexpr int64_t kFillWords = 1024;    // so many words of fills are drawn and used at a time, above q = 2
constexpr int64_t kFewTiles = 8;    // up to here a call counts the events of a block without tables
constexpr int64_t kWindow = 4096;       // raw records that are written together, a multiple of 64
constexpr int64_t kFewShots = 8;     // up to here a fill is drawn for each shot alone
constexpr int64_t kMaxIndex = int64_t{1} << 29;
constexpr int64_t kFewTerms = 4;        // a sum of more terms adds up its products before it reduces them

inline uint64_t high(uint64_t x, uint64_t y) {      // floor(x * y / 2**64) for y < 2**32
    return ((x >> 32) * y + ((x & 0xFFFFFFFFu) * y >> 32)) >> 32;
}

SDIM_FF_INLINE uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

struct alignas(64) Lanes {
    uint64_t s[4][kLanes];

    SDIM_FF_INLINE void seed(uint64_t start, uint64_t gamma, uint64_t pair) {
        const uint64_t first = (uint64_t{5} << 61) + 32 * pair;     // the stream D = 1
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
    SDIM_FF_INLINE void fill(uint64_t* out, int64_t steps) {
        typedef uint64_t Eight __attribute__((vector_size(64)));
        Eight v[4];
        std::memcpy(v, s, sizeof v);
        Eight s0 = v[0], s1 = v[1], s2 = v[2], s3 = v[3];
        for (int64_t r = 0; r < steps; ++r) {
            const Eight x = s0 + s3, word = ((x << 23) | (x >> 41)) + s0, t = s1 << 17;
            std::memcpy(out + kLanes * r, &word, sizeof word);
            s2 ^= s0;
            s3 ^= s1;
            s1 ^= s2;
            s0 ^= s3;
            s2 ^= t;
            s3 = (s3 << 45) | (s3 >> 19);
        }
        v[0] = s0, v[1] = s1, v[2] = s2, v[3] = s3;
        std::memcpy(s, v, sizeof v);
    }
#else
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
    const int64_t each = width / 8, groups = fills * each;
    const __m256i by = _mm256_set1_epi64x(static_cast<int64_t>(q)), even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    for (int64_t g = 0; g < groups; ++g) {
        T* const to = out + g / each * stride + g % each * 8;
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(words + 8 * g)),
                y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(words + 8 * g + 4));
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

// At q = 3 a fill has 8 words. Byte s of `held` in a lane is digit s of its word.
SDIM_FF_TARGET("avx512f,avx512bw,avx512dq,avx512vl,avx2")
void draw_trits_avx512(const uint64_t* words, int64_t fills, uint64_t* out, int64_t stride) {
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
void draw_trits_avx2(const uint64_t* words, int64_t fills, uint64_t* out, int64_t stride) {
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

// The arrays of the last circuit that a thread has let go of, empty, for the next one. The first touch of a page of new memory
// takes longer than to write it, and that would be a fourth of the time to the first shot at distance 21.
class Room {
public:
    static void take(Circuit& c) {
        c = std::move(kept());
        kept() = Circuit{};
    }
    static void give(Circuit&& c) {
        if (c.bytes() > kMost || c.bytes() < kept().bytes()) return;
        try {
            c.clear();
        } catch (const std::bad_alloc&) {       // a destructor calls this, and the memory is only kept to save time
            return;
        }
        kept() = std::move(c);
    }

private:
    static constexpr size_t kMost = size_t{16} << 20;
    static Circuit& kept() {
        thread_local Circuit circuit;
        return circuit;
    }
};

// A number below 2**192, in units of 2**-128 for rates and means. (MSVC has no unsigned __int128.)
struct Big {
    uint64_t w[3] = {0, 0, 0};      // the low word first

    Big times(uint64_t m) const {      // for m < 2**32
        Big out;
        uint64_t carry = 0;
        for (int i = 0; i < 3; ++i) {
            out.w[i] = w[i] * m + carry;
            carry = high(w[i], m) + (out.w[i] < carry);
        }
        return out;
    }
    void add(const Big& other) {
        uint64_t carry = 0;
        for (int i = 0; i < 3; ++i) {
            const uint64_t t = other.w[i] + carry;
            carry = t < carry;
            w[i] += t;
            carry += w[i] < t;
        }
    }
    void subtract(const Big& other) {       // at most *this
        uint64_t borrow = 0;
        for (int i = 0; i < 3; ++i) {
            const uint64_t t = other.w[i] + borrow, own = w[i];
            borrow = (t < borrow) + (own < t);
            w[i] = own - t;
        }
    }
    bool operator<(const Big& other) const {
        return w[2] != other.w[2] ? w[2] < other.w[2] : w[1] != other.w[1] ? w[1] < other.w[1] : w[0] < other.w[0];
    }
    // The double nearest to it * 2**-128, half to even.
    double value() const {
        int at = 2;
        while (at >= 0 && !w[at]) --at;
        if (at < 0) return 0.0;
        const int shift = std::countl_zero(w[at]);
        uint64_t top = w[at] << shift, rest = 0;
        if (at > 0) {
            if (shift) top |= w[at - 1] >> (64 - shift);
            rest = w[at - 1] << shift;
        }
        if (at > 1) rest |= w[at - 2];
        // The last bit stands for all below it. It is far below the last bit of a double.
        return std::ldexp(static_cast<double>(top | (rest != 0)), 64 * (at - 2) - shift);
    }
};

// The kind of noise gates that apply a uniform Pauli, see sdim._frame_forward._plain_rate.
struct Plain {
    int32_t form, rate_class, rank;
    bool phase;
    int64_t group;
    Big rate;                   // below 2**127
    int64_t count = 0;          // of the gates
};

// What sdim._frame_forward._plain_rate says about a channel, 2 for two qudits, with the probability of these bits. rate_of is that
// function, for the few cases that uniform_rate leaves to it, and no other needs the GIL. A thread keeps the last answers, since
// each circuit asks for a few and most ask for the same.
struct PlainRate {
    enum Found : int32_t { none, some, other } found = none;
    Plain plain{};
};

SDIM_FIRST_CALL PlainRate plain_rate(nb::handle rate_of, char channel, uint64_t bits, int64_t q) {
    struct Kept {
        uint64_t bits = 0;
        int64_t q = 0;      // 0 for nothing
        char channel = 0;
        PlainRate rate;
    };
    thread_local std::array<Kept, 64> kept;
    Kept& own = kept[mix(bits ^ static_cast<uint64_t>(q) << 8 ^ static_cast<uint64_t>(channel)) >> 58];
    if (own.q == q && own.bits == bits && own.channel == channel) return own.rate;
    double p;
    std::memcpy(&p, &bits, 8);
    PlainRate rate;
    Plain& to = rate.plain;
    UniformRate found;
    switch (uniform_rate(channel, p, q, found)) {
        case RateFound::none: break;
        case RateFound::other: rate.found = PlainRate::other; break;
        case RateFound::some:
            rate.found = PlainRate::some;
            to.form = found.form;
            to.rate.w[0] = found.low;
            to.rate.w[1] = found.high;
            to.rate_class = found.rate_class;
            to.rank = found.rank;
            to.phase = found.phase;
            break;
        case RateFound::ask: {
            const nb::gil_scoped_acquire held;
            const nb::object made = rate_of(nb::str(&channel, 1), p, q);
            if (made.is(nb::handle(Py_False))) {
                rate.found = PlainRate::other;
            } else if (!made.is_none()) {
                rate.found = PlainRate::some;
                to.form = nb::cast<int32_t>(made[0]);
                to.rate.w[0] = nb::cast<uint64_t>(made[1]);
                to.rate.w[1] = nb::cast<uint64_t>(made[2]);
                to.rate_class = nb::cast<int32_t>(made[3]);
                to.rank = nb::cast<int32_t>(made[4]);
                to.phase = nb::cast<bool>(made[5]);
            }
        }
    }
    kept[mix(bits ^ static_cast<uint64_t>(q) << 8 ^ static_cast<uint64_t>(channel)) >> 58] = {bits, q, channel, rate};
    return rate;
}

// The same for a channel from Python, null for two qudits.
PlainRate plain_rate(nb::handle rate_of, PyObject* text, uint64_t bits, int64_t q) {
    if (text && (!PyUnicode_IS_ASCII(text) || PyUnicode_GET_LENGTH(text) != 1)) return {PlainRate::other, {}};
    const char channel = text ? static_cast<char>(*PyUnicode_1BYTE_DATA(text)) : '2';
    if (text && channel == '2') return {PlainRate::other, {}};
    return plain_rate(rate_of, channel, bits, q);
}

// Writes the entries from .. end - 1 of the qudits, with b, and returns whether all qudits are below n. The loops here and in
// take_pairs have no branches, so that compilers use vectors.
bool take_qudits(const StoreView& view, int64_t from, int64_t end, int64_t n, int64_t b, Group::Pair* to) {
    int64_t bad = 0;        // negative if a qudit is negative or above n - 1
    for (int64_t i = 0; i < end - from; ++i) {
        const int64_t a = view.qudits.at(from + i);
        bad |= a | (n - 1 - a);
        to[i] = {static_cast<uint32_t>(a), static_cast<uint32_t>(b)};
    }
    return bad >= 0;
}

// The same for the qudits and targets of gates on two qudits, which have to differ.
bool take_pairs(const StoreView& view, int64_t from, int64_t end, int64_t n, Group::Pair* to) {
    int64_t bad = 0;
    for (int64_t i = 0; i < end - from; ++i) {
        const int64_t a = view.qudits.at(from + i), b = view.targets.at(from + i);
        bad |= a | (n - 1 - a) | b | (n - 1 - b) | ((a ^ b) - 1);       // the last one is negative for a = b >= 0
        to[i] = {static_cast<uint32_t>(a), static_cast<uint32_t>(b)};
    }
    return bad >= 0;
}

// The working memory of read_store.
struct ReadRoom {
    struct Seen {       // a kind by the values of its parameters, for those that are a float, or a string and a float
        int32_t head;
        PyObject* text;
        uint64_t bits;
        int64_t group;
        uint32_t kind;
    };
    Texts texts;
    std::vector<int32_t> measured;
    std::vector<Term> obs_terms;
    std::vector<int64_t> obs_ends;
    std::vector<Seen> seen;

    void trim() {
        texts.trim();
        trim_vectors(size_t{1} << 20, measured, obs_terms, obs_ends, seen);
    }
};

// A flat store can spell out many identical rounds. After the first set of detectors, try one interval
// ending in detectors. The ordinary reader reads that interval, including validation of its operands
// and expressions. Only copy it when every row and operand matches and no Python call can be skipped.
struct FlatRounds {
    int64_t at = -1;
    int64_t first = -1, records = 0;
    size_t gates = 0, runs = 0, measures = 0, ends = 0, terms = 0;
    std::vector<std::pair<size_t, size_t>> groups;
    std::vector<int64_t> counts;

    static int64_t after(const StoreView& view, int64_t start) {
        const int64_t limit = std::min(view.count, start + 512);
        int64_t i = start;
        while (i < limit && view.rows[i].gate != kDetector) ++i;
        while (i < limit && view.rows[i].gate == kDetector) ++i;
        return i < limit ? i : -1;
    }

    // The template must use only rates that the ordinary read has already seen. No parameter
    // lookup in a dict, user-defined key, factor, or new rate can then move the store.
    bool begin(const StoreView& view, const Circuit& c, const ReadRoom& room, const std::vector<Plain>& plain,
               int64_t row, uint64_t last_key) {
        const int64_t stop = after(view, row);
        if (stop < 0 || view.count - row < 5 * (stop - row) || plain.empty() || plain.size() > 16) return false;
        int64_t before = view.start(row);
        if (before < 0 || view.qudits.size() > (1 << 20)) return false;
        int32_t expr = -1;
        bool noise = false;
        for (int64_t i = row; i < stop; ++i) {
            const StoreRow& r = view.rows[i];
            if (r.gate < kH || r.gate > kTick || r.gate == kObservable || (r.kind & kOddRow) ||
                r.end <= before || r.end > view.qudits.size() || r.end > view.targets.size()) return false;
            before = r.end;
            if (r.gate != kN1 && r.gate != kN2 && r.gate != kDetector) continue;
            if (r.head < 0 || r.head >= PyList_GET_SIZE(view.heads) || r.param < 0 || r.param >= PyList_GET_SIZE(view.params)) return false;
            PyObject* head = PyList_GET_ITEM(view.heads, r.head);
            if (!PyTuple_CheckExact(head) || PyTuple_GET_SIZE(head) < 5) return false;
            PyObject* keys = PyTuple_GET_ITEM(head, 4);
            PyObject* value = PyList_GET_ITEM(view.params, r.param);
            if (!PyTuple_CheckExact(keys) || PyDict_CheckExact(value)) return false;
            if (r.gate == kDetector) {
                if ((expr >= 0 && expr != r.head) || PyTuple_GET_SIZE(keys) != 1 ||
                    !PyUnicode_CheckExact(PyTuple_GET_ITEM(keys, 0)) ||
                    !PyUnicode_CheckExact(value) || !PyUnicode_IS_ASCII(value)) return false;
                expr = r.head;
                // Only lookbacks can be translated to the records of a later round.
                const auto* text = PyUnicode_1BYTE_DATA(value);
                for (Py_ssize_t j = 0; j < PyUnicode_GET_LENGTH(value); ++j) {
                    if (text[j] == '[' && (j + 1 == PyUnicode_GET_LENGTH(value) || text[j + 1] != '-')) return false;
                }
            } else {
                const uint64_t key = static_cast<uint64_t>(r.head) << 33 | static_cast<uint64_t>(r.param + 1);
                if (!noise && key == last_key) return false;
                noise = true;
                PyObject* text = nullptr;
                uint64_t bits = 0;
                if (!read_value(keys, value, text, bits)) return false;
                const auto same = [&](const ReadRoom::Seen& s) { return s.head == r.head && s.text == text && s.bits == bits; };
                if (std::none_of(room.seen.begin(), room.seen.end(), same)) return false;
            }
        }
        if (!noise || expr < 0) return false;
        // Snapshot only bounded metadata. On allocation failure keep reading the original rows.
        if (c.groups.size() > plain.size()) return false;
        try {
            groups.reserve(c.groups.size());
            counts.reserve(plain.size());
        } catch (const std::bad_alloc&) {
            return false;
        }
        first = row;
        at = stop;
        gates = c.gates.size();
        runs = c.gate_runs.size();
        measures = room.measured.size();
        records = c.records;
        ends = c.ends.size();
        terms = c.terms.size();
        for (const Group& g : c.groups) groups.emplace_back(g.pairs.size(), g.runs.size());
        for (const Plain& p : plain) counts.push_back(p.count);
        return true;
    }

    bool same(const StoreView& view, int64_t stop, int64_t start) const {
        const int64_t from = view.start(first), there = view.start(start), width = view.start(stop) - from;
        if (there > view.qudits.size() - width || there > view.targets.size() - width) return false;
        const int64_t delta = there - from;
        for (int64_t j = 0; j < stop - first; ++j) {
            const StoreRow& a = view.rows[first + j];
            const StoreRow& b = view.rows[start + j];
            if (a.gate != b.gate || a.head != b.head || a.kind != b.kind || a.body != b.body || a.end + delta != b.end) return false;
            if (a.param == b.param) continue;
            if (a.gate != kDetector || b.param < 0 || b.param >= PyList_GET_SIZE(view.params)) return false;
            PyObject* x = PyList_GET_ITEM(view.params, a.param);
            PyObject* y = PyList_GET_ITEM(view.params, b.param);
            if (!PyUnicode_CheckExact(y) || !PyUnicode_IS_ASCII(y) || PyUnicode_GET_LENGTH(x) != PyUnicode_GET_LENGTH(y) ||
                std::memcmp(PyUnicode_1BYTE_DATA(x), PyUnicode_1BYTE_DATA(y), static_cast<size_t>(PyUnicode_GET_LENGTH(x)))) return false;
        }
        const auto bytes = static_cast<size_t>(width) * 8;
        return !std::memcmp(view.qudits.data() + 8 * from, view.qudits.data() + 8 * there, bytes) &&
               !std::memcmp(view.targets.data() + 8 * from, view.targets.data() + 8 * there, bytes);
    }

    int64_t append(const StoreView& view, Circuit& c, std::vector<int32_t>& measured, std::vector<Plain>& plain, int64_t row) const {
        const size_t width = c.gates.size() - gates;
        const size_t m = measured.size() - measures;
        const int64_t record = c.records - records;
        const int64_t step = static_cast<int64_t>(c.terms.size() - terms);
        if (!width || !m || measures < m || c.groups.size() != groups.size() || plain.size() != counts.size() ||
            c.gate_runs.size() == runs || (runs && c.gate_runs[runs - 1].end != gates) ||
            c.gate_runs[runs].code == c.gate_runs.back().code || c.terms.size() - terms > 4 * (c.ends.size() - ends)) return row;
        // Lookbacks may reach the preceding round. Its measurements must have exactly the same
        // record spacing through resets, and no term may reach farther.
        for (size_t i = measures - m; i < measures; ++i) {
            if (measured[i] + record != measured[i + m]) return row;
        }
        for (size_t i = terms; i < c.terms.size(); ++i) {
            if (c.terms[i].row < measured[measures - m]) return row;
        }
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto [pairs, start] = groups[i];
            const Group& g = c.groups[i];
            if (pairs == g.pairs.size()) continue;
            if (g.runs.size() == start || g.runs[start].first != static_cast<int64_t>(pairs)) return row;
            // Group::add joins adjacent runs with the same kind and position. Preserve that
            // representation at the boundary between consecutive copies of the round.
            const auto& initial = g.runs[start];
            if (initial.at + width == g.runs.back().at && initial.kind == g.runs.back().kind) return row;
        }
        const int64_t length = row - first;
        int64_t next = row;
        while (next + length <= view.count && same(view, row, next)) next += length;
        const int64_t times = (next - row) / length;
        if (times < 4) return row;
        repeat_rows(c.gates, gates, times);
        repeat_rows(c.gate_runs, runs, times, [&](const GateRun& r, int64_t k) {
            return GateRun{r.code, r.end + static_cast<size_t>(k) * width};
        });
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto [pairs, start] = groups[i];
            Group& g = c.groups[i];
            if (pairs == g.pairs.size()) continue;
            // A uniform group has the same kind at every site, including every later copy.
            // Keep only the source period and let Group::site translate the position of a hit.
            if (times >= 64 && static_cast<size_t>(times) * (g.pairs.size() - pairs) >= 4096 &&
                std::all_of(g.runs.begin(), g.runs.end(), [&](const Group::Run& r) { return r.kind == g.runs.front().kind; })) {
                g.fold(pairs, start, times, static_cast<int64_t>(width));
                continue;
            }
            const auto extra = static_cast<size_t>(times + 1);
            try {
                g.pairs.reserve(g.pairs.size() + extra * (g.pairs.size() - pairs));
                g.runs.reserve(g.runs.size() + extra * (g.runs.size() - start));
            } catch (const std::bad_alloc&) {
                // Space for one extra round is a hint for the unrepeated tail.
            }
            g.repeat(pairs, start, times, static_cast<int64_t>(width));
        }
        for (size_t i = 0; i < counts.size(); ++i) plain[i].count += times * (plain[i].count - counts[i]);
        repeat_rows(measured, measures, times, [&](int32_t x, int64_t k) { return static_cast<int32_t>(x + k * record); });
        repeat_rows(c.terms, terms, times, [&](const Term& t, int64_t k) {
            return Term{static_cast<int32_t>(t.row + k * record), t.coef};
        });
        repeat_rows(c.ends, ends, times, [&](int64_t x, int64_t k) { return x + k * step; });
        c.records += times * record;
        return next;
    }
};

enum class Reading { left_to_python, done, needs_kinds };

// Reads the operations of a store. kind_of(head, value, gate id) gives (group, kind) of a noise gate, or None if it never
// fires, and factor_of(head, value) the factor of a MUL and its inverse. left_to_python stands for a circuit that Python
// reads, which also raises for what is not valid.
//
// With `plain`, kind_of is sdim._frame_forward._plain_rate instead. For the noise that it leaves out, for parameters of
// another form and for a MUL for which factor_of gives None, the result is needs_kinds.
//
// Without `sums` the detectors and observables are left out, whatever they are.
Reading read_store(nb::handle store, Circuit& c, nb::handle kind_of, nb::handle factor_of, std::vector<Plain>* plain,
                   bool sums = true) {
    constexpr Reading kNo = Reading::left_to_python;
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    const int64_t n = c.n, q = c.q;
    if (n >= kMaxIndex || view.qudits.size() >= kMaxIndex) return kNo;
    ScratchLease<ReadRoom> room;
    std::vector<int32_t>& measured = room->measured;
    std::vector<Term>& obs_terms = room->obs_terms;
    std::vector<int64_t>& obs_ends = room->obs_ends;
    std::vector<ReadRoom::Seen>& seen = room->seen;
    measured.clear();
    obs_terms.clear();
    obs_ends.clear();
    seen.clear();
    FlatRounds flat;
    // The validated terms already carry their coefficients modulo this circuit's dimension.
    // Copies translate record numbers only, including at composite dimensions.
    if (plain && plain->empty() && sums && !c.gates.capacity() && view.count >= 16384 &&
        view.count <= (1 << 18) && view.qudits.size() <= (1 << 20)) flat.at = FlatRounds::after(view, 0);
    // Keep the growth budget of all noise groups together below the number of operand slots.
    // Use a quarter at most for each of the first four groups, and only on a large cold read.
    const size_t noise_hint = plain && c.gates.capacity() == 0 && view.count >= 1024 &&
                              view.qudits.size() >= (1 << 16) && view.qudits.size() <= (1 << 21)
                                  ? static_cast<size_t>(view.qudits.size()) / 4
                                  : 0;
    c.gates.reserve(static_cast<size_t>(view.count ? view.rows[view.count - 1].end : 0) / 2 + 16);
    const auto rows = static_cast<size_t>(view.count);
    c.gate_runs.reserve(rows / 2 + 4);
    c.ends.reserve(rows / 2 + 4);
    if (noise_hint && n > 4) {
        // Final checks can add a term per wire to a near-full buffer. Allow at most
        // one extra 4 KiB page so the last few checks need no full-array copy.
        try {
            c.terms.reserve(rows + std::min(static_cast<size_t>(n), size_t{512}));
        } catch (const std::bad_alloc&) {
            c.terms.reserve(rows + 4);
        }
    } else {
        c.terms.reserve(rows + 4);
    }
    measured.reserve(rows + 16);
    c.ends.push_back(0);
    struct Made {
        int64_t group;
        uint32_t kind;
    };
    std::unordered_map<uint64_t, Made> known;       // by head and slot
    std::map<std::pair<int32_t, int32_t>, int64_t> plain_groups;    // by form and rate class, with `plain`
    Texts& texts = room->texts;
    texts.start(view.count / 2, q);
    int32_t expr_head = -1;     // the last head seen whose only key is "expr"
    uint64_t last_key = ~uint64_t{0};
    Made last{-1, 0};
    int64_t start = 0;
    for (int64_t row = 0; row < view.count; ++row) {
        if (row == flat.at) {
            flat.at = -1;
            if (flat.first < 0) {
                if (start == view.start(row)) flat.begin(view, c, *room, *plain, row, last_key);
            } else {
                row = flat.append(view, c, measured, *plain, row);
                if (row == view.count) break;
                start = view.start(row);
            }
        }
        const StoreRow r = view.rows[row];
        const int64_t from = start, end = r.end;
        start = end;
        if (r.gate < 0 || (r.kind & kOddRow)) return kNo;
        const int code = r.gate;
        const bool two = (code >= kCnot && code <= kSwap) || code == kN2;
        if (code == kDetector || code == kObservable) {
            if (!sums) continue;
#if defined(__GNUC__) || defined(__clang__)
            // The texts are strings all over the memory.
            constexpr int64_t kAhead = 12;
            if (row + kAhead < view.count && view.rows[row + kAhead].param >= 0) {
                const char* next = reinterpret_cast<const char*>(PyList_GET_ITEM(view.params, view.rows[row + kAhead].param));
                __builtin_prefetch(next);
                __builtin_prefetch(next + 64);
            }
#endif
            const bool logical = code == kObservable;
            std::vector<Term>& terms = logical ? obs_terms : c.terms;
            if (r.param <= -2) {
                const int64_t t = -2 - r.param;
                if (!(r.kind & kRecordTerms) || t >= view.term_blocks) return kNo;
                for (int64_t i = t ? view.term_ends[t - 1] : 0; i < view.term_ends[t]; ++i) {
                    // A record is stored as a lookback.
                    const int64_t record = view.terms[2 * i] + static_cast<int64_t>(measured.size());
                    const int64_t factor = view.terms[2 * i + 1];
                    if (record < 0 || record >= static_cast<int64_t>(measured.size())) return kNo;
                    const int64_t v = (factor % q + q) % q;
                    if (v) {
                        terms.push_back({measured[static_cast<size_t>(record)], static_cast<int32_t>(v)});
                    }
                }
                for (int64_t i = from; i < end; ++i) (logical ? obs_ends : c.ends).push_back(static_cast<int64_t>(terms.size()));
                if (end - from != 1) return kNo;
                continue;
            }
            if (r.param < 0) return kNo;
            PyObject* keys = PyTuple_GET_ITEM(PyList_GET_ITEM(view.heads, r.head), 4);
            PyObject* value = PyList_GET_ITEM(view.params, r.param);
            if (PyDict_CheckExact(value)) {     // the params of a row that somebody has read
                value = PyDict_GetItemWithError(value, PyTuple_GET_SIZE(keys) == 1 ? PyTuple_GET_ITEM(keys, 0) : Py_None);
                if (value == nullptr) {
                    PyErr_Clear();
                    return kNo;
                }
            }
            if (!PyUnicode_CheckExact(value) || !PyUnicode_IS_ASCII(value)) return kNo;
            if (r.head != expr_head) {
                if (PyTuple_GET_SIZE(keys) != 1 ||
                    PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(keys, 0), "expr") != 0) {
                    return kNo;
                }
                expr_head = r.head;
            }
            const char* text = reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(value));
            for (int64_t i = from; i < end; ++i) {
                if (!texts.read(text, PyUnicode_GET_LENGTH(value), q, measured, terms)) return kNo;
                (logical ? obs_ends : c.ends).push_back(static_cast<int64_t>(terms.size()));
            }
            continue;
        }
        // OUTPUT_QUBITS, DECISION, I_ERROR, II_ERROR and PAULI_EXPECTATION do nothing either (sdim/gatedata.py).
        if (code == 34 || code == 35 || code == 37 || code == 38 || code == 40) continue;
        if (code == kTick || code == 0) {
            if (code == 0) {
                for (int64_t i = from; i < end; ++i) {
                    if (view.qudits.at(i) < 0 || view.qudits.at(i) >= n) return kNo;
                }
            }
            continue;
        }
        if (code > kMul || !(r.kind & kHasQudits) || (two && !(r.kind & kHasTargets))) return kNo;
        if (code == kN1 || code == kN2) {
            const uint64_t key = static_cast<uint64_t>(r.head) << 33 | static_cast<uint64_t>(r.param + 1);
            if (key != last_key) {
                nb::handle value = r.param >= 0 ? nb::handle(PyList_GET_ITEM(view.params, r.param)) : nb::none();
                PyObject* text = nullptr;
                uint64_t bits = 0;
                const bool short_key = read_value(PyTuple_GET_ITEM(PyList_GET_ITEM(view.heads, r.head), 4), value.ptr(), text, bits);
                const ReadRoom::Seen* before = nullptr;
                if (short_key) {
                    for (const ReadRoom::Seen& s : seen) {
                        if (s.head == r.head && s.text == text && s.bits == bits) before = &s;
                    }
                }
                std::unordered_map<uint64_t, Made>::const_iterator found;
                if (before) {
                    last = Made{before->group, before->kind};
                } else if (!short_key && (found = known.find(key)) != known.end()) {
                    last = found->second;
                } else {
                    if (plain && !short_key) return Reading::needs_kinds;
                    if (plain) {
                        if (!text && !two) return Reading::needs_kinds;
                        const PlainRate rate = plain_rate(kind_of, two ? nullptr : text, bits, q);
                        last = Made{-1, 0};
                        if (rate.found == PlainRate::other) return Reading::needs_kinds;
                        if (rate.found == PlainRate::some) {
                            Plain now = rate.plain;
                            const auto [place, is_new] = plain_groups.try_emplace(
                                std::pair{now.form, now.rate_class}, static_cast<int64_t>(c.groups.size()));
                            now.group = place->second;
                            if (is_new) c.add_group();
                            last = Made{now.group, static_cast<uint32_t>(plain->size())};
                            plain->push_back(now);
                        }
                    } else {
                        const nb::object made = kind_of(nb::handle(PyList_GET_ITEM(view.heads, r.head)), value, code);
                        last = Made{-1, 0};
                        if (!made.is_none()) {
                            last.group = nb::cast<int64_t>(made[0]);
                            last.kind = nb::cast<uint32_t>(made[1]);
                        }
                    }
                    if (short_key && seen.size() < 32) {
                        seen.push_back({r.head, text, bits, last.group, last.kind});
                    } else if (!short_key) {
                        known.emplace(key, last);
                    }
                    // Python code has run, so the arrays can have moved.
                    const int64_t count = view.count;
                    if (!view.read(store.ptr())) throw nb::python_error();
                    if (view.count != count) return kNo;
                }
                last_key = key;
            }
            if (last.group < 0) {       // no noise, but its qudits have to be there
                std::vector<Group::Pair> unused(static_cast<size_t>(end - from));
                if (!(two ? take_pairs(view, from, end, n, unused.data()) : take_qudits(view, from, end, n, 0, unused.data()))) return kNo;
                continue;
            }
            while (c.groups.size() <= static_cast<size_t>(last.group)) c.add_group();
            if (end == from) continue;
            if (plain) (*plain)[last.kind].count += end - from;
            Group& group = c.groups[static_cast<size_t>(last.group)];
            // counts() can take the size of a uniform group directly. Write its repeated runs
            // out before adding a different kind from the irregular tail.
            if (!group.folds.empty() && group.runs.front().kind != last.kind) group = group.written();
            Group::Pair* to = group.add(end - from, static_cast<uint32_t>(c.gates.size()), last.kind,
                                        last.group < 4 ? noise_hint : 0);
            if (!(two ? take_pairs(view, from, end, n, to) : take_qudits(view, from, end, n, 0, to))) return kNo;
            continue;
        }
        int64_t factor = 0;
        if (code == kMul) {
            nb::handle value = r.param >= 0 ? nb::handle(PyList_GET_ITEM(view.params, r.param)) : nb::none();
            const nb::object made = factor_of(nb::handle(PyList_GET_ITEM(view.heads, r.head)), value);
            if (plain && made.is_none()) return Reading::needs_kinds;
            factor = static_cast<int64_t>(c.factors.size() / 2);
            c.factors.push_back(nb::cast<uint64_t>(made[0]));
            c.factors.push_back(nb::cast<uint64_t>(made[1]));
            const int64_t count = view.count;
            if (!view.read(store.ptr())) throw nb::python_error();
            if (view.count != count || factor >= kMaxIndex) return kNo;
        }
        Group::Pair* const gate = c.add(static_cast<uint32_t>(code), end - from);
        if (!(two ? take_pairs(view, from, end, n, gate) : take_qudits(view, from, end, n, factor, gate))) return kNo;
        if (code >= kM && code <= kReset) {
            if (code != kReset) {
                for (int64_t i = from; i < end; ++i) measured.push_back(static_cast<int32_t>(c.records + i - from));
            }
            c.records += end - from;
        }
    }
    c.detectors = static_cast<int64_t>(c.ends.size()) - 1;
    const auto base = static_cast<int64_t>(c.terms.size());
    c.terms.insert(c.terms.end(), obs_terms.begin(), obs_terms.end());
    for (const int64_t e : obs_ends) c.ends.push_back(base + e);
    return Reading::done;
}

// The detectors and observables of a list of operations, as (ends, rows, coefs) with the detectors first. at are their
// positions, seen the records before each of them (which never decrease), and measured the rows of all records. None if one
// is not a sum, as in read_store.
nb::object read_list_sums(nb::list operations, I64 at, I64 seen, I64 measured, int64_t observable, int64_t q) {
    const auto n = static_cast<int64_t>(at.shape(0)), records = static_cast<int64_t>(measured.shape(0));
    if (static_cast<int64_t>(seen.shape(0)) != n || q < 2 || q >= int64_t{1} << 31) {
        throw nb::value_error("read_list_sums: inconsistent arguments");
    }
    std::vector<int32_t> before;
    before.reserve(static_cast<size_t>(records));
    std::vector<Term> terms[2];
    std::vector<int64_t> ends[2];
    ScratchLease<ReadRoom> room;
    Texts& texts = room->texts;
    texts.start(n, q);
    const nb::str params_name("params"), expr("expr"), gate_name("gate_id");
    for (int64_t i = 0; i < n; ++i) {
        const int64_t position = at.data()[i], count = seen.data()[i];
        if (position < 0 || position >= static_cast<int64_t>(nb::len(operations)) || count > records ||
            count < static_cast<int64_t>(before.size())) {
            throw nb::value_error("read_list_sums: an index is out of range");
        }
        while (static_cast<int64_t>(before.size()) < count) {
            const int64_t row = measured.data()[before.size()];
            if (row < 0 || row >= kMaxIndex) return nb::none();
            before.push_back(static_cast<int32_t>(row));
        }
        const nb::object op = nb::borrow(PyList_GET_ITEM(operations.ptr(), position));
        const nb::object params = op.attr(params_name);
        if (!PyDict_CheckExact(params.ptr())) return nb::none();
        PyObject* text = PyDict_GetItemWithError(params.ptr(), expr.ptr());
        if (!text) {
            if (PyErr_Occurred()) throw nb::python_error();
            return nb::none();
        }
        if (!PyUnicode_CheckExact(text) || !PyUnicode_IS_ASCII(text)) return nb::none();
        const bool logical = nb::cast<int64_t>(op.attr(gate_name)) == observable;
        if (!texts.read(reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(text)), PyUnicode_GET_LENGTH(text), q, before,
                        terms[logical])) {
            return nb::none();
        }
        ends[logical].push_back(static_cast<int64_t>(terms[logical].size()));
    }
    std::vector<int64_t> all{0}, rows, coefs;
    for (int part = 0; part < 2; ++part) {
        const auto base = static_cast<int64_t>(rows.size());
        for (const int64_t e : ends[part]) all.push_back(base + e);
        for (const Term& t : terms[part]) {
            rows.push_back(t.row);
            coefs.push_back(t.coef);
        }
    }
    const auto detectors = static_cast<int64_t>(ends[0].size());
    return nb::make_tuple(numpy_array<int64_t>(std::move(all)), numpy_array<int64_t>(std::move(rows)),
                          numpy_array<int64_t>(std::move(coefs)), detectors);
}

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
constexpr int64_t kJump = 512;      // steps from which the map is faster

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

// Sets the last two for the runs of a plan. A loop counts as one run here.
SDIM_FIRST_CALL void find_quiet(Plan& p) {
    const std::vector<CoreRun>& runs = p.runs.runs;
    size_t quiet = 0;
    for (size_t i = 0, next; i < runs.size(); i = next) {
        next = i + 1 + (runs[i].gate == kRunLoop ? static_cast<size_t>(runs[i].row) : 0);
        for (size_t k = i; k < next; ++k) {
            const int32_t gate = runs[k].gate;
            if (gate == kH || gate == kHInv || gate == kMX) quiet = next;
        }
    }
    p.quiet = static_cast<int64_t>(quiet);
    p.live_fills = quiet ? p.circuit.n : 0;
    RunWalk walk(p.runs);
    while (const CoreRun* const run = walk.next()) {
        if (run - runs.data() >= p.quiet) break;
        if (run->gate == kM || run->gate == kMX || run->gate == kReset) p.live_fills += run->count;
        if (run->gate == kMeasureReset) p.live_fills += 2 * run->count;
    }
}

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
        int rank = 0;                   // 2 for noise on one qudit, 4 if a gate of the group can act on two
        std::vector<uint32_t> sets, scales;     // of X_a, Z_a, X_b, Z_b for each gate. No scales at q = 2.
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

// a * b mod q for factors below q < 2^31, with inverse = floor(2^64 / q). It has no branch and no division.
SDIM_FF_INLINE uint64_t times_mod(uint64_t a, uint64_t b, uint64_t q, uint64_t inverse) {
    const uint64_t x = a * b, rest = x - static_cast<uint64_t>((U128(x) * U128(inverse)) >> 64) * q;     // below 2 q
    return std::min(rest, rest - q);
}
inline uint64_t inverse_64(uint64_t q) { return q > 2 ? ~uint64_t{0} / q : 0; }     // not below floor(2^64 / q) - 1

// The words of a row at q = 2.
inline int64_t row_words(const Circuit& c) {
    return (c.detectors + 63) / 64 + (static_cast<int64_t>(c.ends.size()) - 1 - c.detectors + 63) / 64;
}

// The place of a column in a row: a bit at q = 2, where the observables start at a new word, or a value.
inline uint32_t place(const Circuit& c, int64_t column) {
    if (c.q == 2 && column >= c.detectors) column += (c.detectors + 63) / 64 * 64 - c.detectors;
    return static_cast<uint32_t>(column);
}

// The limits of a table: the numbers in it, those of its fills, and the mean number of places of a set.
struct Limits {
    size_t size;
    int64_t fills, mean;
};

// Makes a Table, or stops at a limit. The sets are places at q = 2 or above, or rows of bits.
enum class Sets { bits, places, values };
template <Sets kSets>
class Sweep {
    static constexpr bool kBits = kSets != Sets::values, kRows = kSets == Sets::bits;

public:
    // `groups` are those of the circuit with no folds.
    Sweep(const Plan& p, const std::vector<Group>& groups, Table& t, const Limits& most) : p_(p), c_(p.circuit), groups_(groups), t_(t), q_(static_cast<uint64_t>(p.circuit.q)), most_(most) {
        if (kRows) t.words = words_ = static_cast<size_t>(std::max<int64_t>(1, row_words(c_)));
    }

    bool run() {
        const auto n = static_cast<size_t>(c_.n);
        read_records();
        std::vector<Stop> stops;
        find_sources(stops);
        std::vector<Reach> f(2 * n);    // of X and Z of each qudit, before the gates that are done
        int64_t record = c_.records;
        std::vector<Table::Fill>& fills = t_.fills;
        const auto fill = [&](int64_t index, Reach& r) {
            if (r.set) {
                fills.push_back({index, r});
                const int64_t size = kRows ? static_cast<int64_t>(words_) : t_.ends[r.set + 1] - t_.ends[r.set];
                t_.fill_places += kBits ? size : LongRows::cost(q_, static_cast<int64_t>(c_.ends.size()) - 1, size);
            }
            r = {};
        };
        size_t next = stops.size();
        const auto take = [&](size_t at) {
            while (next && stops[next - 1].at >= at) keep(stops[--next], f.data());
        };
        size_t g = c_.gates.size();
        for (size_t r = c_.gate_runs.size(); r-- > 0;) {
            const uint32_t code = c_.gate_runs[r].code;
            const size_t begin = r ? c_.gate_runs[r - 1].end : 0;
            if (code < kH) {        // a Pauli changes nothing
                g = begin;
                continue;
            }
            while (g > begin) {
                if (next && stops[next - 1].at >= g) take(g);
                --g;
                const Group::Pair& pair = c_.gates[g];
                Reach *a = f.data() + size_t{2} * pair.a, &x = a[0], &z = a[1];
                Reach* b = f.data() + (code >= kCnot && code <= kSwap ? size_t{2} * pair.b : 0);
                switch (code) {
                    case kH: std::swap(x, z), negate(z); break;
                    case kHInv: std::swap(x, z), negate(x); break;
                    case kP: x = sum(x, z, false); break;
                    case kPInv: x = sum(x, z, true); break;
                    case kCnot: x = sum(x, b[0], false), b[1] = sum(b[1], z, true); break;
                    case kCnotInv: x = sum(x, b[0], true), b[1] = sum(b[1], z, false); break;
                    case kCz: x = sum(x, b[1], false), b[0] = sum(b[0], z, false); break;
                    case kCzInv: x = sum(x, b[1], true), b[0] = sum(b[0], z, true); break;
                    case kSwap: std::swap(x, b[0]), std::swap(z, b[1]); break;
                    case kM:
                        fill(c_.n + --record, z);
                        x = sum(x, of_record(record), false);
                        break;
                    case kMX:
                        fill(c_.n + --record, x);
                        z = sum(z, of_record(record), false);
                        break;
                    case kReset:
                        fill(c_.n + --record, z);
                        x = of_record(record);
                        break;
                    case kMul:
                        scale(x, c_.factors[2 * size_t{pair.b}]);
                        scale(z, c_.factors[2 * size_t{pair.b} + 1]);
                        break;
                    default: break;
                }
                if (too_large()) return false;
            }
        }
        take(0);
        for (size_t a = n; a-- > 0;) fill(static_cast<int64_t>(a), f[2 * a + 1]);
        if (too_large()) return false;
        std::reverse(fills.begin(), fills.end());
        if (!kRows) t_.places.resize(t_.places.size() + 4);     // a reader copies four places at once
        return true;
    }

private:
    struct Stop {       // a run of a group
        uint32_t at, group;
        int64_t first, end;
    };

    bool too_large() const {
        if (t_.fill_places > most_.fills) return true;
        if (kRows) return t_.bits.size() > most_.size;
        return t_.places.size() > most_.size ||
               static_cast<int64_t>(t_.places.size()) > 4096 + most_.mean * static_cast<int64_t>(t_.ends.size());
    }

    // The sets of the records, from the terms of the columns.
    void read_records() {
        const auto records = static_cast<size_t>(c_.records);
        if (kRows) {
            t_.bits.assign((records + 1) * words_, 0);
            for (size_t column = 0; column + 1 < c_.ends.size(); ++column) {
                const uint32_t to = place(c_, static_cast<int64_t>(column));
                for (int64_t i = c_.ends[column]; i < c_.ends[column + 1]; ++i) {
                    const auto row = static_cast<size_t>(c_.terms[static_cast<size_t>(i)].row) + 1;
                    t_.bits[row * words_ + (to >> 6)] ^= uint64_t{1} << (to & 63);
                }
            }
            return;
        }
        std::vector<uint32_t> at(records + 1, 0);
        for (const Term& term : c_.terms) ++at[static_cast<size_t>(term.row) + 1];
        for (size_t r = 0; r < records; ++r) at[r + 1] += at[r];
        std::vector<uint32_t> next(at.begin(), at.end() - 1);
        t_.places.resize(c_.terms.size());
        if (!kBits) t_.coefs.resize(c_.terms.size());
        bool twice = false;
        for (size_t column = 0; column + 1 < c_.ends.size(); ++column) {
            const uint32_t to = place(c_, static_cast<int64_t>(column));
            for (int64_t i = c_.ends[column]; i < c_.ends[column + 1]; ++i) {
                const Term& term = c_.terms[static_cast<size_t>(i)];
                const uint32_t k = next[static_cast<size_t>(term.row)]++;
                twice = twice || (k > at[static_cast<size_t>(term.row)] && t_.places[k - 1] == to);
                t_.places[k] = to;
                if (!kBits) t_.coefs[k] = static_cast<uint32_t>(term.coef);
            }
        }
        if (twice) join(at);
        // Set 1 + r is the one of record r. An empty one is never used.
        t_.ends.assign(1, 0);
        t_.ends.insert(t_.ends.end(), at.begin(), at.end());
    }
    // Adds up the entries of a record for the same place, which stand side by side, and leaves out the sums that are 0 mod q.
    // Set r begins at at[r].
    void join(std::vector<uint32_t>& at) {
        uint32_t out = 0;
        for (size_t r = 0; r + 1 < at.size(); ++r) {
            const uint32_t end = at[r + 1];
            uint32_t k = at[r];
            at[r] = out;
            while (k < end) {
                const uint32_t to = t_.places[k];
                uint64_t sum = 0;
                for (; k < end && t_.places[k] == to; ++k) sum += kBits ? 1 : t_.coefs[k];
                sum %= q_;
                if (sum == 0) continue;
                t_.places[out] = to;
                if (!kBits) t_.coefs[out] = static_cast<uint32_t>(sum);
                ++out;
            }
        }
        at.back() = out;
        t_.places.resize(out);
        if (!kBits) t_.coefs.resize(out);
    }
    Reach of_record(int64_t r) const {
        const auto set = static_cast<uint32_t>(1 + r);
        if (kRows) {
            const uint64_t* row = t_.bits.data() + set * words_;
            return {std::any_of(row, row + words_, [](uint64_t w) { return w != 0; }) ? set : 0, 1};
        }
        return {t_.ends[set] == t_.ends[set + 1] ? 0 : set, 1};
    }

    // The runs of all groups by their place.
    void find_sources(std::vector<Stop>& stops) {
        t_.groups.resize(groups_.size());
        for (const Block& b : p_.blocks) {
            t_.groups[static_cast<size_t>(b.group)].rank = b.form == kTwo || b.form >= kFirstEvent ? 4 : 2;
        }
        bool sorted = true;
        for (size_t i = 0; i < groups_.size(); ++i) {
            const Group& group = groups_[i];
            Table::Sources& s = t_.groups[i];
            if (!s.rank) continue;
            s.sets.resize(static_cast<size_t>(group.size() * s.rank));
            if (!kBits) s.scales.resize(s.sets.size());
            for (size_t r = 0; r < group.runs.size(); ++r) {
                const int64_t end = r + 1 < group.runs.size() ? group.runs[r + 1].first : group.size();
                sorted = sorted && (stops.empty() || stops.back().at <= group.runs[r].at);
                stops.push_back({group.runs[r].at, static_cast<uint32_t>(i), group.runs[r].first, end});
            }
        }
        if (!sorted) std::sort(stops.begin(), stops.end(), [](const Stop& a, const Stop& b) { return a.at < b.at; });
    }

    // Leaves what the gates of a run reach.
    void keep(const Stop& stop, const Reach* f) {
        Table::Sources& s = t_.groups[stop.group];
        const Group::Pair* pairs = groups_[stop.group].pairs.data();
        for (int64_t i = stop.first; i < stop.end; ++i) {
            const Reach* of[2] = {f + size_t{2} * pairs[i].a, f + size_t{2} * pairs[i].b};
            for (int k = 0; k < s.rank; ++k) {
                const Reach& r = of[k >> 1][k & 1];
                s.sets[static_cast<size_t>(i * s.rank + k)] = r.set;
                if (!kBits) s.scales[static_cast<size_t>(i * s.rank + k)] = r.scale;
            }
        }
    }

    void negate(Reach& r) const {
        if (!kBits) r.scale = static_cast<uint32_t>(q_ - r.scale);      // a scale is never 0
    }
    void scale(Reach& r, uint64_t factor) const {
        if (!kBits) r.scale = static_cast<uint32_t>(r.scale * factor % q_);     // the factor is a unit
    }

    // a + b, or a - b.
    Reach sum(const Reach& a, Reach b, bool minus) {
        if (!b.set) return a;
        if (minus) negate(b);
        if (!a.set) return b;
        if (a.set == b.set) {
            const uint64_t s = kBits ? 0 : (uint64_t{a.scale} + b.scale) % q_;
            // The multiple of a set can be 0 in part when q is not a prime, and is made below.
            if (s == 0) return {};
            if (std::gcd(s, q_) == 1) return {a.set, static_cast<uint32_t>(s)};
        }
        if (kRows) {
            const size_t end = t_.bits.size();
            if (t_.bits.capacity() < end + words_) t_.bits.reserve(2 * end + words_);
            t_.bits.resize(end + words_);
            uint64_t *to = t_.bits.data() + end, some = 0;
            const uint64_t *u = t_.bits.data() + a.set * words_, *v = t_.bits.data() + b.set * words_;
            for (size_t w = 0; w < words_; ++w) some |= to[w] = u[w] ^ v[w];
            if (!some) {
                t_.bits.resize(end);
                return {};
            }
            return {static_cast<uint32_t>(end / words_), 1};
        }
        const size_t old = t_.places.size();
        size_t i = t_.ends[a.set], j = t_.ends[b.set], k = old;
        const size_t i1 = t_.ends[a.set + 1], j1 = t_.ends[b.set + 1];
        t_.places.resize(old + (i1 - i) + (j1 - j));
        uint32_t* to = t_.places.data();
        if constexpr (kBits) {
            while (i < i1 && j < j1) {
                const uint32_t u = to[i], v = to[j];
                to[k] = std::min(u, v);
                k += u != v;
                i += u <= v;
                j += v <= u;
            }
            while (i < i1) to[k++] = to[i++];
            while (j < j1) to[k++] = to[j++];
        } else {
            t_.coefs.resize(t_.places.size());
            uint32_t* c = t_.coefs.data();
            while (i < i1 || j < j1) {
                const uint64_t u = i < i1 ? to[i] : ~uint64_t{0}, v = j < j1 ? to[j] : ~uint64_t{0};
                uint64_t value = 0;
                if (u <= v) value += uint64_t{a.scale} * c[i++] % q_;
                if (v <= u) value += uint64_t{b.scale} * c[j++] % q_;
                value %= q_;
                to[k] = static_cast<uint32_t>(std::min(u, v));
                c[k] = static_cast<uint32_t>(value);
                k += value != 0;
            }
            t_.coefs.resize(k);
        }
        t_.places.resize(k);
        if (k == old) return {};
        t_.ends.push_back(static_cast<uint32_t>(k));
        return {static_cast<uint32_t>(t_.ends.size() - 2), 1};
    }

    const Plan& p_;
    const Circuit& c_;
    const std::vector<Group>& groups_;
    Table& t_;
    uint64_t q_;
    Limits most_;
    size_t words_ = 1;
};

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

void transpose64(uint64_t* block);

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
uint64_t plan_pairs(const Plan& p) {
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
    template <int W>
    SDIM_FF_INLINE void go(int64_t first, int64_t tiles, int64_t low, int64_t from, int64_t to) {
        const Circuit& c = p_.circuit;
        constexpr int U = W * R::kUnits;
        take(first, tiles, low, W);
        if (W == 1 && to - from <= kFewShots) {
            some_from_ = static_cast<int>(from - 64 * low);
            some_to_ = static_cast<int>(to - 64 * low);
        }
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
                gates<W>(c.gate_runs[r].code, c.gates.data() + at, c.gates.data() + to_gate, f, record);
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
                gates_of<W>(static_cast<uint32_t>(code), g, g + run.count, f, record, measured);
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
                            gates_of<W>(static_cast<uint32_t>(code), g + k, g + k + 1, f, record, measured);
                        }
                        continue;
                    }
                }
                if (code == kM || code == kMX) make_room(run.count);
                gates_of<W>(static_cast<uint32_t>(code), g, g + run.count, f, record, measured);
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
                by[n] = static_cast<uint32_t>(times_mod(one.v[k], one.scales[k], q, inverse));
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
                    one.at = (shot - from) * stride, one.sets = s.sets.data() + at, one.scales = s.scales.data() + at;
                    for (int k = 0; k < rank; ++k) one.v[k] = v[k];
                    SDIM_FF_FETCH(one.sets);
                    SDIM_FF_FETCH(one.scales);
                    return;
                }
            }
            for (int k = 0; k < s.rank; ++k) {
                const uint32_t set = s.sets[at + static_cast<size_t>(k)];
                if (!v[k] || !set) continue;
                const uint64_t by = R::kUnits == 1 ? 1 : times_mod(v[k], s.scales[at + static_cast<size_t>(k)], q, inverse);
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

    // Shots from .. to - 1 of a table that way. `rows` has room for `some` rows, and write(shot, n) gets n of them from a shot on.
    template <class Write>
    SDIM_FF_INLINE void scatter_apart(const Table& table, int64_t first, int64_t tiles, int64_t from, int64_t to, typename R::Value* rows,
                                      int64_t stride, int64_t some, Isa isa, const Write& write) {
        scatter(table, first, tiles, from, to, rows, stride, isa, true);
        const uint32_t *ends = table.ends.data(), *places = table.places.data(), *coefs = table.coefs.data();
        const uint64_t q = r_.q, inverse = inverse_64(q);
        const int64_t count = to - from;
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
    SDIM_FF_INLINE void scatter_out(const Table& table, int64_t first, int64_t tiles, int64_t from, int64_t to, const Target& out, Isa isa) {
        scatter(table, first, tiles, from, to, nullptr, 0, isa, true);
        const uint32_t *ends = table.ends.data(), *places = table.places.data(), *coefs = table.coefs.data();
        const uint64_t q = r_.q, inverse = inverse_64(q);
        const int64_t width = out.width[0], others = out.width[1];
        later_.by_shot(static_cast<uint32_t>(to - from), [&](int64_t shot, const LongAdd* a, const LongAdd* last) SDIM_FF_INLINE_LAMBDA {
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
    template <int W>
    SDIM_FF_INLINE void column(int64_t c, Unit* out) const {
        constexpr int U = W * R::kUnits;
        const Circuit& k = p_.circuit;
        const Term *term = k.terms.data() + k.ends[static_cast<size_t>(c)],
                   *end = k.terms.data() + k.ends[static_cast<size_t>(c) + 1];
        const Unit* records = records_.get();
        const R ring = r_;
        Unit sum[U] = {};
        if constexpr (R::kUnits == 64) {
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
    template <int W>
    SDIM_FF_INLINE void gates(uint32_t code, const Group::Pair* g, const Group::Pair* end, Unit* f, int64_t& record) {
        int64_t measured = record;
        gates_of<W>(code, g, end, f, record, measured);
    }

    // The same for gates that are pairs, or qudits alone. Record `measured` is kept for the next one, and RESET leaves none there
    // when the gates are qudits alone.
    struct Single {
        uint32_t a;
    };
    template <int W, class Gate>
    SDIM_FF_INLINE void gates_of(uint32_t code, const Gate* g, const Gate* end, Unit* f, int64_t& record, int64_t& measured) {
        constexpr bool kPairs = std::is_same_v<Gate, Group::Pair>;
        constexpr int U = W * R::kUnits;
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
            const int64_t all = p_.live_fills < 0 ? p_.circuit.n + p_.circuit.records : p_.live_fills;
            const int64_t last = std::min(kFillBlock, all - block * kFillBlock);
            const int64_t width = p_.fill_width;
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
                    Unit* out = fills_.data() + (t * groups_ + g - low_) * R::kUnits;
                    if (bits) {
                        lanes.fill(words_.data(), steps);
                        for (int64_t k = 0; k < last; ++k) r_.draw(words + k, 1, out + k * U);
                        continue;
                    }
                    for (int64_t k0 = 0; k0 < last; k0 += some, out += some * U) {
                        const int64_t now = std::min(some, last - k0);
                        lanes.fill(words_.data(), now * width / kLanes);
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
        return fills_.data() + (i % kFillBlock) * U;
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

void transpose64(uint64_t* block) {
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
            rows.resize(static_cast<size_t>(stride * 64 * W));
            for (int64_t c0 = 0; c0 < width; c0 += 64) {
                uint64_t square[W][64] = {};
                for (int64_t c = c0; c < std::min(width, c0 + 64); ++c) {
                    uint64_t column[W];
                    run.template column<W>(base + c, column);
                    for (int w = 0; w < W; ++w) square[w][c - c0] = column[w];
                }
                for (int64_t w = from / 64; w < (to + 63) / 64; ++w) {
                    transpose64(square[w]);
                    for (int64_t s = 0; s < 64; ++s) rows[static_cast<size_t>((64 * w + s) * stride + c0 / 64)] = square[w][s];
                }
            }
            if (width) {
                write_columns(reinterpret_cast<const uint8_t*>(rows.data() + from * stride), 8 * stride, to - from, 0, width,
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

// Rows of residues as values of type T. A row of N values, or of `width` with N = 0.
template <int N, class T, class Value>
SDIM_FF_INLINE void widen_rows(const Value* rows, int64_t stride, int64_t count, int64_t width, T* out) {
    const int64_t n = N ? N : width;
    for (int64_t s = 0; s < count; ++s) {
        const Value* row = rows + s * stride;
        T* to = out + s * n;
        for (int64_t c = 0; c < n; ++c) to[c] = static_cast<T>(row[c]);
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
        const bool apart = run.takes_apart(*table, count, stride);
        const int64_t some = apart ? std::max<int64_t>(1, kBlock / (stride * static_cast<int64_t>(sizeof(Value)))) : count;
        rows.assign((static_cast<size_t>(stride * some) * sizeof(Value) + 7) / 8, 0);
        auto* to = reinterpret_cast<Value*>(rows.data());
        if constexpr (R::kUnits != 1) {
            if (apart && out.how != Write::stream && out.width[0] * out.item >= kClearedRow && out.item >= static_cast<int>(sizeof(Value))) {
                const int64_t tiles = words * 64 / p.shots;
                switch (out.item) {
                    case 1: return run.template scatter_out<uint8_t>(*table, tile, tiles, from, from + count, out, isa);
                    case 2: return run.template scatter_out<uint16_t>(*table, tile, tiles, from, from + count, out, isa);
                    case 4: return run.template scatter_out<uint32_t>(*table, tile, tiles, from, from + count, out, isa);
                    default: return run.template scatter_out<uint64_t>(*table, tile, tiles, from, from + count, out, isa);
                }
            }
            if (apart) {
                run.scatter_apart(*table, tile, words * 64 / p.shots, from, from + count, to, stride, some, isa, [&](int64_t shot, int64_t n) {
                    Target now = out;
                    for (int part = 0; part < 2; ++part) now.data[part] += shot * out.width[part] * out.item;
                    write_table_rows<R>(to, stride, n, now, isa);
                });
                return;
            }
        }
        run.scatter(*table, tile, words * 64 / p.shots, from, from + count, to, stride, isa);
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
    run_width<R, kTable>(p, table, run, words, first, count, out, isa, rows);
}

template <class R, bool kTable>
SDIM_FF_TARGET("avx512f,avx512bw,avx512dq,avx512vl,avx2,bmi,bmi2,prefer-vector-width=512")
void run_avx512(const Plan& p, const Table* table, Run<R>& run, int words, int64_t first, int64_t count, const Target& out, Isa isa,
                std::vector<uint64_t>& rows) {
    run_width<R, kTable>(p, table, run, words, first, count, out, isa, rows);
}
#endif

// The kernel for `isa` on a CPU with these words. The AVX2 one uses BMI1 and BMI2, which the avx2 level does not promise.
Isa kernel_of(Isa isa, const X86Words& words) {
#ifdef SDIM_FF_X86
    return x86_bmi_kernel(isa_name(isa), words);
#else
    (void)isa, (void)words;
    return Isa::scalar;
#endif
}

constexpr int64_t kTableBytes = 1 << 19, kFrameBytes = 1 << 19;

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

class FrameForward final : public SmallFrame, public RecordFrame {
public:
    SDIM_FIRST_CALL FrameForward(int64_t n, int64_t q) {
        if (n < 0 || q < 2 || q >= int64_t{1} << 31) throw nb::value_error("FrameForward: a size is out of range");
        Room::take(plan_.circuit);
        plan_.circuit.n = n;
        plan_.circuit.q = q;
    }

    ~FrameForward() override { Room::give(std::move(plan_.circuit)); }
    FrameForward(const FrameForward&) = delete;
    FrameForward& operator=(const FrameForward&) = delete;

    // Whether it could read the store, see read_store. finish() comes next.
    bool read(nb::handle store, nb::handle kind_of, nb::handle factor_of) {
        return read_store(store, plan_.circuit, kind_of, factor_of, nullptr, sums_) == Reading::done;
    }

    void leave_sums() { sums_ = false; }    // before read() or read_plain(), see read_store

    // The same for a circuit whose noise is all uniform Paulis. 1 if it could read the store, 0 if not, and 2 if the noise
    // needs read(), on a new object. prepare() comes next.
    int read_plain(nb::handle store, nb::handle rate_of, nb::handle factor_of) override {
        plain_.reserve(8);      // more than most circuits have
        return static_cast<int>(read_store(store, plan_.circuit, rate_of, factor_of, &plain_, sums_));
    }

    // The same for a circuit object, which has to stay as it is as long as this one. Whether it could, and prepare() comes next.
    // `what` is `frames`, or `noise` for the events alone.
    SDIM_FIRST_CALL bool read_core(const CircuitCore& core, CoreList what, nb::handle rate_of) {
        const int64_t q = core.dimension();
        Plan& p = plan_;
        p.core = &core;
        p.circuit.records = core.totals().records;
        p.circuit.detectors = core.totals().detectors;
        // A tile has blocks of fills for all of them.
        if (core.totals().records >= int64_t{1} << 40 || !list_runs(core, what, kMostRuns, p.runs, what != CoreList::noise)) return false;
        const std::vector<CoreKind>& kinds = core.kinds();
        p.noise.assign(kinds.size(), {-1, 0});
        std::vector<char> known(kinds.size(), 0);
        RunWalk walk(p.runs);
        while (const CoreRun* const now_run = walk.next()) {
            const CoreRun& run = *now_run;
            if (run.gate != kN1 && run.gate != kN2) continue;
            const auto k = static_cast<size_t>(run.kind);
            auto& [group, own] = p.noise[k];
            if (!known[k]) {
                known[k] = 1;
                const char channel = kinds[k].channel;
                if (channel == 't') return false;
                if (run.gate == kN1 && channel == '2') return false;
                uint64_t bits;
                std::memcpy(&bits, &kinds[k].p, 8);
                const PlainRate rate = plain_rate(rate_of, run.gate == kN1 ? channel : '2', bits, q);
                if (rate.found == PlainRate::other) return false;
                if (rate.found == PlainRate::some) {
                    Plain now = rate.plain;
                    now.group = static_cast<int64_t>(p.group_sizes.size());
                    for (const Plain& before : plain_) {
                        if (before.form == now.form && before.rate_class == now.rate_class) now.group = before.group;
                    }
                    if (now.group == static_cast<int64_t>(p.group_sizes.size())) {
                        p.circuit.add_group();
                        p.group_sizes.push_back(0);
                    }
                    group = static_cast<int32_t>(now.group);
                    own = static_cast<uint32_t>(plain_.size());
                    plain_.push_back(now);
                }
            }
            if (group < 0) continue;
            plain_[own].count += run.count;
            if ((p.group_sizes[static_cast<size_t>(group)] += run.count) >= int64_t{1} << 40) return false;
        }
        find_quiet(p);
        return true;
    }

    // The same for noise of any kind, with finish() to come next, from ForwardPlan. kind_of(gate, channel, p, slot) gives (group,
    // kind), or None for noise that never happens. This object holds the circuit from then on. False as in read_core.
    bool read_core_kinds(std::shared_ptr<const CircuitCore> held, CoreList what, nb::handle kind_of) {
        const CircuitCore& core = *held;
        Plan& p = plan_;
        if (ready_ || p.core || core.qudits() != p.circuit.n || core.dimension() != p.circuit.q ||
            core.totals().records >= int64_t{1} << 40 || !list_runs(core, what, kMostRuns, p.runs, what != CoreList::noise)) {
            return false;
        }
        p.circuit.records = core.totals().records;
        p.circuit.detectors = core.totals().detectors;
        p.noise.assign(core.kinds().size(), {-1, 0});
        std::vector<char> known(core.kinds().size(), 0);
        RunWalk walk(p.runs);
        while (const CoreRun* const now_run = walk.next()) {
            const CoreRun& run = *now_run;
            if (run.gate != kN1 && run.gate != kN2) continue;
            const auto k = static_cast<size_t>(run.kind);
            if (!known[k]) {
                known[k] = 1;
                const CoreKind& kind = core.kinds()[k];
                const nb::object made = kind_of(run.gate, std::string(kind.channel ? 1 : 0, kind.channel), kind.p, kind.slot);
                if (!made.is_none()) {
                    const auto group = nb::cast<int64_t>(made[0]);
                    if (group < 0 || group >= kMaxIndex) throw nb::value_error("FrameForward: a group is out of range");
                    p.noise[k] = {static_cast<int32_t>(group), nb::cast<uint32_t>(made[1])};
                    while (p.circuit.groups.size() <= static_cast<size_t>(group)) p.circuit.add_group();
                    p.group_sizes.resize(p.circuit.groups.size(), 0);
                }
            }
            const auto [group, kind] = p.noise[k];
            if (group < 0) continue;
            int64_t& size = p.group_sizes[static_cast<size_t>(group)];
            p.circuit.groups[static_cast<size_t>(group)].add_run(size, run.count, kind);
            if ((size += run.count) >= int64_t{1} << 40) return false;
        }
        p.by_run = true;
        find_quiet(p);
        held_core_ = std::move(held);
        p.core = held_core_.get();
        return true;
    }
    bool of_core(const CircuitCore& core) const { return ready_ && plan_.core == &core; }

    // The errors of shot 0, by the number of their noise gate in the circuit object.
    void core_events(uint64_t start, uint64_t gamma, std::vector<CoreRecords::Error>& out) const {
        if (!ready_ || !plan_.core) throw nb::value_error("FrameForward: there is no plan yet");
        if (plan_.circuit.q == 2) {
            Run<Bits>(plan_, Bits{}, start, gamma, slow_count_, false).first_events(plan_.runs, out);
        } else {
            const Residues<uint32_t> ring{static_cast<uint64_t>(plan_.circuit.q)};
            Run<Residues<uint32_t>>(plan_, ring, start, gamma, slow_count_, false).first_events(plan_.runs, out);
        }
    }
    const CoreRuns& runs() const { return plan_.runs; }
    uint64_t pairs() const { return plan_pairs(plan_); }
    CoreRuns take_runs() { return std::move(plan_.runs); }
    // What sdim._frame_forward.ForwardPlan does before finish(), for the kinds of read_plain. slow_count(three limbs of the
    // mean, word) is the number of candidates that quick_count leaves open. Returns the expected number of events in a shot.
    double prepare(int64_t per_word, int64_t fill_width, int64_t least_events, int64_t most_work, int64_t most_events,
                   nb::object slow_count) override {
        const double expected = make_ready(per_word, fill_width, least_events, most_work, most_events);
        slow_count_ = std::move(slow_count);
        return expected;
    }
    // The same without the GIL.
    SDIM_FIRST_CALL double make_ready(int64_t per_word, int64_t fill_width, int64_t least_events, int64_t most_work, int64_t most_events) {
        Plan& p = plan_;
        const int64_t q = p.circuit.q;
        if (per_word < 1 || fill_width < 1 || fill_width > 64 || (fill_width == 1) != (q == 2) || least_events != 256 ||
            most_work < 1 || most_work > int64_t{1} << 32 || most_events != int64_t{1} << 14 || ready_) {
            throw nb::value_error("FrameForward: the plan is not valid");
        }
        Big total;
        for (const Plain& k : plain_) total.add(k.rate.times(static_cast<uint64_t>(k.count)));
        // The fewest shots with 2**8 events: shots * total >= 2**136.
        p.shots = 64;
        while (p.shots < 1024 && total.times(static_cast<uint64_t>(p.shots)).w[2] < uint64_t{1} << 8) p.shots *= 2;
        p.per_word = per_word;
        p.fill_width = fill_width;
        p.kinds.resize(plain_.size());
        p.blocks.reserve(p.circuit.groups.size() + 4);
        p.means.reserve(p.circuit.groups.size() + 4);
        const auto size_of = [&](int64_t g) {
            return p.core ? p.group_sizes[static_cast<size_t>(g)] : p.circuit.groups[static_cast<size_t>(g)].size();
        };
        std::vector<int64_t> order;
        order.reserve(p.circuit.groups.size());
        for (int64_t g = 0; g < static_cast<int64_t>(p.circuit.groups.size()); ++g) {
            if (size_of(g)) order.push_back(g);
        }
        const auto key = [&](int64_t g) {
            for (const Plain& k : plain_) {
                if (k.group == g) return std::pair{k.form, -k.rate_class};
            }
            return std::pair{0, 0};
        };
        std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return key(a) < key(b); });
        for (const int64_t g : order) {
            Big largest;
            const Plain* first = nullptr;
            for (const Plain& k : plain_) {
                if (k.group != g || !k.count) continue;
                if (!first) first = &k;
                if (largest < k.rate) largest = k.rate;
            }
            bool equal = true;
            for (size_t i = 0; i < plain_.size(); ++i) {
                const Plain& k = plain_[i];
                p.kinds[i].phase = k.phase;
                if (k.group != g || !k.count || !(k.rate < largest)) continue;
                equal = false;
                uint64_t keep = 0;      // rate * 2**64 / largest
                Big rest = k.rate;
                for (int bit = 0; bit < 64; ++bit) {
                    rest = rest.times(2);
                    const bool one = !(rest < largest);
                    keep = keep << 1 | static_cast<uint64_t>(one);
                    if (one) rest.subtract(largest);
                }
                p.kinds[i].all = false;
                p.kinds[i].keep = keep;
            }
            // The most sources, at least one, with shots * sources * largest <= 2**142 and shots * sources <= most_work.
            const auto fits = [&](int64_t sources) {
                return !(Big{{0, 0, uint64_t{1} << 14}} < largest.times(static_cast<uint64_t>(p.shots * sources)));
            };
            int64_t step = std::max<int64_t>(most_work / p.shots, 1);
            if (!fits(step)) {
                int64_t low = 1, high = step;       // high does not fit
                while (high - low > 1) {
                    const int64_t middle = (low + high) / 2;
                    (fits(middle) ? low : high) = middle;
                }
                step = low;
            }
            const int64_t size = size_of(g);
            for (int64_t i = 0; i < size; i += step) {
                const int64_t count = std::min(step, size - i);
                const Big mean = largest.times(static_cast<uint64_t>(p.shots * count));
                Block made;
                made.form = first->form;
                made.words = q == 2 ? 0 : static_cast<int32_t>((first->rank + per_word - 1) / per_word);
                made.group = g;
                made.first = i;
                made.count = count;
                made.every = false;
                made.equal = equal;
                made.mean = mean.value();
                p.blocks.push_back(made);
                p.means.push_back({mean.w[0], mean.w[1], mean.w[2]});
            }
        }
        ready_ = true;
        return total.value();
    }

    // The blocks and kinds as finish() takes them, for tests.
    nb::tuple parts() const {
        nb::list blocks, kinds;
        for (const Block& b : plan_.blocks) {
            blocks.append(nb::make_tuple(b.form, b.words, b.group, b.first, b.count, b.every, b.equal, b.mean));
        }
        for (const Kind& k : plan_.kinds) {
            nb::object keep = nb::none();
            if (!k.all) keep = nb::int_(k.keep);
            kinds.append(nb::make_tuple(keep, k.rank, k.phase, k.stars, k.bits, k.cell, k.row));
        }
        return nb::make_tuple(blocks, kinds);
    }
    int64_t block_count() const { return static_cast<int64_t>(plan_.blocks.size()); }

    // The same from arrays: the gates as (code, a, b), the sites as (group, place, a, b, kind) and the columns.
    void load(I64 gates, I64 factors, I64 sites, I64 ends, I64 rows, I64 coefs, int64_t detectors) {
        Circuit& c = plan_.circuit;
        const int64_t n = c.n;
        const auto index = [](int64_t v, int64_t end) {
            if (v < 0 || v >= end) throw nb::value_error("FrameForward: an index is out of range");
            return v;
        };
        if (gates.shape(0) % 3 || sites.shape(0) % 5 || factors.shape(0) % 2 || n >= kMaxIndex || !ends.shape(0) ||
            rows.shape(0) != coefs.shape(0) || detectors < 0 || detectors >= static_cast<int64_t>(ends.shape(0))) {
            throw nb::value_error("FrameForward: inconsistent arrays");
        }
        for (size_t i = 0; i < factors.shape(0); ++i) c.factors.push_back(static_cast<uint64_t>(index(factors.data()[i], c.q)));
        for (size_t i = 0; i < gates.shape(0); i += 3) {
            const int64_t* g = gates.data() + i;
            const int64_t code = index(g[0], 64);
            const bool two = code >= kCnot && code <= kSwap;
            index(g[1], n);
            index(g[2], two ? n : code == kMul ? static_cast<int64_t>(factors.shape(0) / 2) : 1);
            if (two && g[1] == g[2]) throw nb::value_error("FrameForward: a gate acts on one qudit twice");
            *c.add(static_cast<uint32_t>(code), 1) = {static_cast<uint32_t>(g[1]), static_cast<uint32_t>(g[2])};
            c.records += code >= kM && code <= kReset;
        }
        for (size_t i = 0; i < sites.shape(0); i += 5) {
            const int64_t* s = sites.data() + i;
            const auto group = static_cast<size_t>(index(s[0], static_cast<int64_t>(sites.shape(0))));
            while (c.groups.size() <= group) c.add_group();
            const auto at = static_cast<uint32_t>(index(s[1], static_cast<int64_t>(c.gates.size()) + 1));
            const auto kind = static_cast<uint32_t>(index(s[4], int64_t{1} << 31));
            const Group::Pair pair{static_cast<uint32_t>(index(s[2], n)), static_cast<uint32_t>(index(s[3], n))};
            *c.groups[group].add(1, at, kind) = pair;
        }
        for (size_t i = 0; i < rows.shape(0); ++i) {
            c.terms.push_back({static_cast<int32_t>(index(rows.data()[i], c.records)),
                               static_cast<int32_t>(index(coefs.data()[i], c.q))});
        }
        for (size_t i = 0; i < ends.shape(0); ++i) {
            const int64_t e = ends.data()[i];
            if (e < (i ? c.ends.back() : 0) || e > static_cast<int64_t>(rows.shape(0))) {
                throw nb::value_error("FrameForward: the ends of the columns are not in order");
            }
            c.ends.push_back(e);
        }
        c.detectors = detectors;
    }

    // The gates in order, as (code, a, b) in runs of one code: code, then the lists of a and b.
    nb::list gates() const {
        nb::list out;
        const Circuit& c = plan_.circuit;
        size_t at = 0;
        for (const GateRun& run : c.gate_runs) {
            nb::list a, b;
            for (; at < run.end; ++at) {
                a.append(c.gates[at].a);
                b.append(c.gates[at].b);
            }
            out.append(nb::make_tuple(run.code, a, b));
        }
        return out;
    }
    std::vector<int64_t> factors() const { return {plan_.circuit.factors.begin(), plan_.circuit.factors.end()}; }

    // Makes every record a column of its own, in the place of the detectors and the observables.
    void take_records() {
        Circuit& c = plan_.circuit;
        c.terms.clear();
        c.ends.assign(1, 0);
        for (int64_t r = 0; r < c.records; ++r) {
            c.terms.push_back({static_cast<int32_t>(r), 1});
            c.ends.push_back(r + 1);
        }
        c.detectors = c.records;
    }

    // The gates that act, in order, as rows (code, a, b) of one array. The b of a MUL is its number in factors().
    nb::object gate_rows() const {
        const Circuit& c = plan_.circuit;
        auto kept = std::make_unique<std::vector<int64_t>>(3 * c.gates.size());
        int64_t* to = kept->data();
        size_t at = 0;
        for (const GateRun& run : c.gate_runs) {
            for (; at < run.end; ++at, to += 3) {
                to[0] = static_cast<int64_t>(run.code);
                to[1] = c.gates[at].a;
                to[2] = c.gates[at].b;
            }
        }
        int64_t* data = kept->data();
        const size_t size = kept->size();
        nb::capsule owner(kept.release(), [](void* p) noexcept { delete static_cast<std::vector<int64_t>*>(p); });
        return nb::cast(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(data, {size}, owner));
    }

    // Puts sums of records in the place of the detectors and the observables: column i has the records
    // rows[ends[i] .. ends[i + 1]) with their factors. constant says that without noise each sum is a constant for a start in |0>,
    // as record_relations finds them. The fills cancel then, and the run leaves them out.
    void take_relations(I64 ends, I64 rows, I64 factors, bool constant) {
        Circuit& c = plan_.circuit;
        const size_t n = ends.shape(0), terms = rows.shape(0);
        bool good = !ready_ && n > 0 && factors.shape(0) == terms && ends.data()[0] == 0 &&
                    ends.data()[n - 1] == static_cast<int64_t>(terms) && n <= size_t{1} << 31;
        for (size_t i = 1; good && i < n; ++i) good = ends.data()[i - 1] <= ends.data()[i];
        for (size_t i = 0; good && i < terms; ++i) {
            good = rows.data()[i] >= 0 && rows.data()[i] < c.records && factors.data()[i] >= 0 && factors.data()[i] < c.q;
        }
        if (!good) throw nb::value_error("FrameForward: the relations are not valid");
        c.terms.clear();
        c.terms.reserve(terms);
        for (size_t i = 0; i < terms; ++i) {
            c.terms.push_back({static_cast<int32_t>(rows.data()[i]), static_cast<int32_t>(factors.data()[i])});
        }
        c.ends.assign(ends.data(), ends.data() + n);
        c.detectors = static_cast<int64_t>(n) - 1;
        c.only_relations = constant;
    }

    // The gates and the noise of a circuit object with its loops written out, and no detectors. The object isn't needed after this.
    // take() and prepare() come next. False as in read_core.
    SDIM_FIRST_CALL bool read_gates(const CircuitCore& core, nb::handle rate_of) override { return read_core(core, CoreList::all, rate_of) && only_gates(true); }
    // For noise of any kind as in read_core_kinds, with take() and finish() to come next.
    bool read_gates_kinds(std::shared_ptr<const CircuitCore> core, nb::handle kind_of) override {
        return read_core_kinds(std::move(core), CoreList::all, kind_of) && only_gates(false);
    }
    SDIM_FIRST_CALL void take(Relations&& relations) override {
        Circuit& c = plan_.circuit;
        c.terms = std::move(relations.terms);
        c.ends = std::move(relations.ends);
        c.detectors = static_cast<int64_t>(c.ends.size()) - 1;
        c.only_relations = true;
    }
    SDIM_FIRST_CALL double get_ready(int64_t per_word, int64_t fill_width, int64_t most_work) override {
        return make_ready(per_word, fill_width, kEvents, most_work, int64_t{1} << 14);
    }
    SDIM_FIRST_CALL void ask_for_counts(nb::object slow_count) override { slow_count_ = std::move(slow_count); }
    SDIM_FIRST_CALL std::vector<int64_t> gate_factors() const override { return factors(); }
    SDIM_FIRST_CALL GateList gate_list() const override {
        const Circuit& c = plan_.circuit;
        GateList out;
        out.count = c.gates.size();
        out.pairs = c.gates.data();
        out.runs = c.gate_runs.data();
        out.run_count = c.gate_runs.size();
        if (c.loops) out.rounds = &c.rounds;
        return out;
    }

private:
    bool only_gates(bool fold) {
        write_out(false, fold);
        plan_.core = nullptr;
        plan_.by_run = false;
        plan_.runs = CoreRuns{};
        plan_.circuit.detectors = 0;
        held_core_.reset();
        return true;
    }

public:
    // The number of sites of each kind.
    int64_t group_size(int64_t g) const {
        return plan_.core ? plan_.group_sizes[static_cast<size_t>(g)] : plan_.circuit.groups[static_cast<size_t>(g)].size();
    }
    nb::list counts(int64_t kinds) const {
        std::vector<int64_t> found(static_cast<size_t>(std::max<int64_t>(kinds, 0)), 0);
        for (const Group& g : plan_.circuit.groups) {
            for (size_t r = 0; r < g.runs.size(); ++r) {
                if (g.runs[r].kind >= found.size()) throw nb::value_error("FrameForward: a kind is out of range");
                found[g.runs[r].kind] += (r + 1 < g.runs.size() ? g.runs[r + 1].first : group_size(&g - plan_.circuit.groups.data())) - g.runs[r].first;
            }
        }
        nb::list out;
        for (const int64_t n : found) out.append(n);
        return out;
    }

    // blocks: (form, value words, group, first, count, every, equal, mean). kinds: (keep or None, rank, phase, stars, bits,
    // cell, row).
    void finish(int64_t shots, int64_t fill_width, int64_t per_word, nb::list blocks, nb::list kinds, U64 cells, I64 choices,
                nb::object slow_count) {
        Plan& p = plan_;
        if (shots < 64 || shots > 1024 || (shots & (shots - 1)) || fill_width < 1 || fill_width > 64 || per_word < 1 ||
            (fill_width == 1) != (p.circuit.q == 2)) {
            throw nb::value_error("FrameForward: the plan is not valid");
        }
        p.shots = shots;
        p.fill_width = fill_width;
        p.per_word = per_word;
        for (const nb::handle b : blocks) {
            Block made;
            made.form = nb::cast<int32_t>(b[0]);
            made.words = nb::cast<int32_t>(b[1]);
            made.group = nb::cast<int64_t>(b[2]);
            made.first = nb::cast<int64_t>(b[3]);
            made.count = nb::cast<int64_t>(b[4]);
            made.every = nb::cast<bool>(b[5]);
            made.equal = nb::cast<bool>(b[6]);
            made.mean = nb::cast<double>(b[7]);
            if (made.group < 0 || made.group >= static_cast<int64_t>(p.circuit.groups.size()) || made.first < 0 ||
                made.count < 1 || made.words < 0 || made.words > 8 ||
                made.first + made.count > group_size(made.group)) {
                throw nb::value_error("FrameForward: a block is out of range");
            }
            p.blocks.push_back(made);
        }
        for (const nb::handle k : kinds) {
            Kind made;
            made.all = k[0].is_none();
            if (!made.all) made.keep = nb::cast<uint64_t>(k[0]);
            made.rank = nb::cast<int32_t>(k[1]);
            made.phase = nb::cast<bool>(k[2]);
            made.stars = nb::cast<bool>(k[3]);
            made.bits = nb::cast<int32_t>(k[4]);
            made.cell = nb::cast<int64_t>(k[5]);
            made.row = nb::cast<int64_t>(k[6]);
            p.kinds.push_back(made);
        }
        for (const Group& g : p.circuit.groups) {
            for (const Group::Run& r : g.runs) {
                if (r.kind >= p.kinds.size()) throw nb::value_error("FrameForward: a kind is out of range");
            }
        }
        p.cells.assign(cells.data(), cells.data() + cells.shape(0));
        p.choices.assign(choices.data(), choices.data() + choices.shape(0));
        slow_count_ = std::move(slow_count);
        ready_ = true;
    }

    // Makes the table that sample() needs with `from_table`, and returns whether there is one now. It would not be made with
    // more than `most` places or words, with more than `most_fills` for the fills, or with more than `mean` places for a
    // set. At q = 2 long sets become rows of bits if a row has at most `most_words` words. One thread at a time.
    bool make_table(int64_t most, int64_t most_fills, int64_t mean, int64_t most_words) {
        if (!ready_ || most < 0 || most >= int64_t{1} << 31) throw nb::value_error("FrameForward: there is no plan yet");
        std::unique_ptr<Table> made;
        // Other threads can draw from the groups of the plan, so these stay as they are.
        std::vector<Group> written;
        const std::vector<Group>& kept = plan_.circuit.groups;
        const bool folded = std::any_of(kept.begin(), kept.end(), [](const Group& g) { return !g.folds.empty(); });
        const std::vector<Group>& groups = folded ? written : kept;
        {
            nb::gil_scoped_release unlocked;
            if (folded) {
                for (const Group& g : kept) written.push_back(g.written());
            }
            const bool by_cost = mean < 0;
            if (by_cost && plan_.circuit.q == 2) {
                // Rows of a few words are faster than places, also for sets with few columns.
                const int64_t words = row_words(plan_.circuit);
                mean = words <= 4 ? 0 : std::min(words, kMeanPlaces);
            } else if (by_cost) {
                mean = mean_places();
            }
            const Limits limits{static_cast<size_t>(most), most_fills, mean};
            const auto sweep = [&](auto kind) {
                made = std::make_unique<Table>();
                if (!Sweep<kind.value>(plan_, groups, *made, limits).run()) made.reset();
            };
            if (plan_.circuit.q > 2) {
                sweep(std::integral_constant<Sets, Sets::values>{});
                if (made && by_cost && table_cost(*made) > run_cost()) made.reset();
                if (made) set_long_rows(*made, plan_.circuit);
            } else {
                if (mean > 0) sweep(std::integral_constant<Sets, Sets::places>{});
                if (!made && row_words(plan_.circuit) <= most_words) sweep(std::integral_constant<Sets, Sets::bits>{});
            }
        }
        if (made && made->words && !has_observables()) list_places(*made);
        if (made && plan_.circuit.q == 2) {
            made->paulis.resize(plan_.choices.size() / 4);
            for (size_t i = 0; i < plan_.choices.size(); ++i) made->paulis[i / 4] |= static_cast<uint8_t>((plan_.choices[i] != 0) << (i % 4));
            double candidates = 0, sites_per_shot = 0;
            for (const Block& block : plan_.blocks) {
                Table::Sources& sources = made->groups[static_cast<size_t>(block.group)];
                std::vector<uint64_t>& bounds = sources.bounds;
                const Group& sites = groups[static_cast<size_t>(block.group)];
                if (block.every) continue;
                candidates += block.mean;
                sites_per_shot += static_cast<double>(block.count);
                if (block.form >= kFirstEvent && sources.kinds.empty()) {
                    const auto uniform = [&](const Group::Run& run) { return plan_.kinds[run.kind].rank != 0; };
                    if (std::none_of(sites.runs.begin(), sites.runs.end(), uniform)) {
                        sources.kinds.reserve(static_cast<size_t>(sites.size()));
                        for (size_t r = 0; r < sites.runs.size(); ++r) {
                            const int64_t end = r + 1 < sites.runs.size() ? sites.runs[r + 1].first : sites.size();
                            sources.kinds.resize(static_cast<size_t>(end), sites.runs[r].kind);
                        }
                        if (!sources.kinds.empty() && sources.rank == 4) {
                            const uint32_t first = sources.kinds.front();
                            if (std::all_of(sources.kinds.begin(), sources.kinds.end(), [first](uint32_t k) { return k == first; }))
                                sources.common = first;
                            uint32_t live = 0;
                            for (size_t i = 0; i < sources.sets.size() && live != 15; ++i)
                                live |= static_cast<uint32_t>(sources.sets[i] != 0) << (i & 3);
                            sources.active = live;
                        }
                    }
                }
                if (block.equal || !bounds.empty()) continue;
                bounds.reserve(static_cast<size_t>(sites.size()));
                for (size_t r = 0; r < sites.runs.size(); ++r) {
                    const Kind& kind = plan_.kinds[sites.runs[r].kind];
                    const int64_t end = r + 1 < sites.runs.size() ? sites.runs[r + 1].first : sites.size();
                    // The rates of a group are more than half of the largest one, so `keep` is not 0.
                    bounds.resize(static_cast<size_t>(end), kind.all ? ~uint64_t{0} : kind.keep - 1);
                }
            }
            // block.mean counts proposals per tile before rejection. The threshold
            // of two candidates per thousand sites is a cost estimate only.
            made->frequent_paulis = plan_.shots == 64 && sites_per_shot > 0
                                    && candidates >= 0.002 * 64 * sites_per_shot;
            made->set_combine(candidates, sites_per_shot, plan_.shots);
        }
        table_ = std::move(made);
        return table_ != nullptr;
    }
    // What a kept one of a circuit object holds.
    size_t bytes() const {
        size_t all = plan_.circuit.bytes() + plan_.runs.runs.capacity() * sizeof(CoreRun);
        if (table_) {
            const Table& t = *table_;
            all += t.combination_bytes.load(std::memory_order_relaxed);
            all += 4 * (t.ends.capacity() + t.places.capacity() + t.coefs.capacity()) + 8 * t.bits.capacity() + (t.long_rows ? t.long_rows->held() : 0) + t.fills.capacity() * sizeof(Table::Fill);
            for (const Table::Sources& g : t.groups) all += 4 * (g.sets.capacity() + g.scales.capacity()) + 8 * g.bounds.capacity();
        }
        return all;
    }
    int64_t gate_count() const { return static_cast<int64_t>(plan_.circuit.gates.size()); }

    // For a circuit object after prepare(): the table for a call of many shots, from the circuit with its loops written out.
    // False if the circuit has more than `most_written` operations or the table is too large, and then the run goes through the gates.
    bool make_core_table(int64_t most_written) {
        if (plan_.core->totals().operations > most_written) return false;
        write_out();
        const int64_t gates = gate_count();
        const bool made = make_table(std::min((int64_t{1} << 31) - 1, kTableSize + 32 * gates), gates / kGatesPerFill, -1, kRowWords);
        // The run from the table needs the noise only, and the other one reads the circuit object.
        Circuit& c = plan_.circuit;
        const auto drop = [](auto&... all) { ((all = std::remove_reference_t<decltype(all)>{}), ...); };
        drop(c.gates, c.gate_runs, c.factors, c.terms, c.ends);
        if (made) {
            drop(plan_.runs.runs, plan_.runs.rounds);
        } else {
            for (Group& g : c.groups) drop(g.pairs);
        }
        return made;
    }

    // Shots first .. first + count - 1 of the stream of a key, to the first rows of det and obs.
    void sample(uint64_t start, uint64_t gamma, int64_t first, int64_t count, nb::handle det, nb::handle obs, bool packed,
                const std::string& isa_text, bool from_table, int write) const {
        const Circuit& c = plan_.circuit;
        Isa isa;
        if (!ready_ || (from_table && !table_) || !isa_from_name(isa_text, isa) || !isa_supported(isa) || first < 0 || count < 0 ||
            (packed && c.q != 2) || (write != static_cast<int>(Write::all) && write != static_cast<int>(Write::stream) && write != static_cast<int>(Write::clear))) {
            throw nb::value_error("FrameForward: the arguments of a draw are not valid");
        }
        check_end(first, count);
        const int64_t columns = static_cast<int64_t>(c.ends.size()) - 1;
        Py_buffer views[2];
        int held = 0;
        const auto release = [&] {
            while (held) PyBuffer_Release(&views[--held]);
        };
        Target out{};
        out.width[0] = c.detectors;
        out.width[1] = columns - c.detectors;
        bool good = true;
        const nb::handle arrays[2] = {det, obs};
        for (int part = 0; part < 2 && good; ++part) {
            Py_buffer& v = views[part];
            if (PyObject_GetBuffer(arrays[part].ptr(), &v, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
                release();
                throw nb::python_error();
            }
            ++held;
            const int64_t width = packed ? (out.width[part] + 7) / 8 : out.width[part];
            const auto item = static_cast<int>(v.itemsize);
            // One letter is an aligned integer in the byte order of the machine. NumPy writes '<', '>' or '=' before the others.
            const char* const format = v.format ? v.format : "B";
            good = format[0] && !format[1] && std::strchr("bBhHiIlLqQ", format[0]) && v.ndim == 2 && v.shape[0] >= count && v.shape[1] == width && (!packed || item == 1) &&
                   (item == 1 || item == 2 || item == 4 || item == 8) && (part == 0 || packed || item == out.item);
            out.item = packed ? 0 : item;
            out.data[part] = static_cast<uint8_t*>(v.buf);
        }
        if (!good) {
            release();
            throw nb::value_error("FrameForward: an array has the wrong shape or type");
        }
        out.how = static_cast<Write>(write);
        try {
            run(start, gamma, first, count, out, isa, from_table);
        } catch (...) {
            release();
            throw;
        }
        release();
    }

    SDIM_FIRST_CALL bool sizes(int64_t& detectors, int64_t& observables, int64_t& q) const override {
        const Circuit& c = plan_.circuit;
        detectors = c.detectors;
        observables = static_cast<int64_t>(c.ends.size()) - 1 - c.detectors;
        q = c.q;
        return ready_;
    }

    SDIM_FIRST_CALL int64_t column_words(bool from_table) const override {
        if (!ready_ || plan_.circuit.q != 2 || has_observables() || (from_table && (!table_ || table_->places.empty()))) return 0;
        return std::max<int64_t>(8, plan_.shots / 64);
    }
    void draw_columns(uint64_t start, uint64_t gamma, int64_t first, int64_t count, uint64_t* columns, int64_t words, Isa isa, bool from_table,
                      const ColumnReader& reader) const override {
        check_end(first, count);
        const int64_t block = column_words(from_table);
        const bool few = !from_table && words > 0 && words < block && std::has_single_bit(static_cast<uint64_t>(words)) && count <= 64 * words;
        if (!block || first % (64 * block) || (words != block && !few)) {
            throw nb::value_error("FrameForward: the arguments of a draw are not valid");
        }
        Target out{};
        out.width[0] = plan_.circuit.detectors;
        out.columns = columns;
        out.column_shift = std::countr_zero(static_cast<uint64_t>(64 * words));
        run(start, gamma, first, count, out, isa, from_table, &reader);
    }

    void draw(uint64_t start, uint64_t gamma, int64_t count, uint8_t* det, uint8_t* obs, int item, Isa isa,
              bool from_table) const override {
        if (!ready_ || (from_table && !table_) || count < 0 || (!item && plan_.circuit.q != 2)) {
            throw nb::value_error("FrameForward: the arguments of a draw are not valid");
        }
        int64_t q = 0;
        Target out{};
        sizes(out.width[0], out.width[1], q);
        out.data[0] = det;
        out.data[1] = obs;
        out.item = item;
        out.how = Write::all;
        run(start, gamma, 0, count, out, isa, from_table);
    }

    // The rows from .. to - 1 of the arrays of a call of `count` shots, whose first row is shot `first`.
    void draw_core(uint64_t start, uint64_t gamma, int64_t first, int64_t from, int64_t to, int64_t count, uint8_t* det, uint8_t* obs,
                   int item, Isa isa, bool from_table, double expected) const {
        Target out{};
        // With more events than _MOST_EVENTS of sdim._frame_forward, a run takes fewer shots together.
        out.most_words = static_cast<int>(std::clamp(static_cast<double>(int64_t{1} << 22) / (64 * expected + 1), 1.0, 8.0));
        out.width[0] = plan_.core->totals().detectors;
        out.width[1] = plan_.core->totals().observables;
        const auto row = [&](int part) { return item ? out.width[part] * item : (out.width[part] + 7) / 8; };
        out.data[0] = det + from * row(0);
        out.data[1] = obs + from * row(1);
        out.item = item;
        // As sdim._backend.write_of decides.
        const auto large = [&](int64_t least) { return row(0) + row(1) >= least / std::max<int64_t>(count, 1); };
        out.how = row(0) <= kSharedRow ? (large(kSharedStreamBytes) ? Write::stream : Write::all)
                  : large(kSparseStreamBytes) ? Write::stream : large(kStreamBytes) ? Write::clear : Write::all;
        run(start, gamma, first + from, to - from, out, isa, from_table);
    }

    // Shots first .. first + count - 1 of a circuit object. Without `obs` the columns of `det` are the M, M_X and RESET outcomes as
    // shifts from the reference shot, or with `reference` their values.
    void sample_object(uint64_t start, uint64_t gamma, int64_t first, int64_t count, nb::handle det, nb::handle obs, bool packed,
                       int most_words, const std::string& isa_text, std::optional<I64> reference) const {
        Isa isa;
        if (!ready_ || !plan_.core || !isa_from_name(isa_text, isa) || !isa_supported(isa) || first < 0 || count < 0 || (packed && plan_.circuit.q != 2)) {
            throw nb::value_error("FrameForward: the arguments of a draw are not valid");
        }
        struct Views {
            Py_buffer all[2];
            int held = 0;
            ~Views() {
                while (held) PyBuffer_Release(&all[--held]);
            }
        } views;
        Target out{};
        out.raw = obs.is_none();
        out.most_words = std::max(most_words, 1);
        out.width[0] = out.raw ? plan_.circuit.records : plan_.core->totals().detectors;
        out.width[1] = out.raw ? 0 : plan_.core->totals().observables;
        for (int part = 0; part < (out.raw ? 1 : 2); ++part) {
            Py_buffer& view = views.all[part];
            if (PyObject_GetBuffer((part ? obs : det).ptr(), &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) throw nb::python_error();
            ++views.held;
            const auto item = static_cast<int>(view.itemsize);
            if (view.ndim != 2 || view.shape[0] < count || view.shape[1] != (packed ? (out.width[part] + 7) / 8 : out.width[part]) ||
                !(item == 1 || (!packed && (item == 2 || item == 4 || item == 8))) || (part && item != views.all[0].itemsize)) {
                throw nb::value_error("FrameForward: an array has the wrong shape or type");
            }
            out.item = packed ? 0 : item;
            out.data[part] = static_cast<uint8_t*>(view.buf);
        }
        if (reference) {
            const auto q = static_cast<uint64_t>(plan_.circuit.q);
            const int64_t *from = reference->data(), *to = from + reference->size();
            if (!out.raw || to - from != out.width[0] || std::any_of(from, to, [&](int64_t v) { return static_cast<uint64_t>(v) >= q; })) {
                throw nb::value_error("FrameForward: a reference shot needs a value below q for each record");
            }
            out.reference = from;
        }
        run(start, gamma, first, count, out, isa, false);
    }

    int64_t shots() const { return plan_.shots; }
    int64_t records() const { return plan_.circuit.records; }
    nb::tuple widths() const {
        const auto columns = static_cast<int64_t>(plan_.circuit.ends.size()) - 1;
        return nb::make_tuple(plan_.circuit.detectors, columns - plan_.circuit.detectors);
    }

private:
    // What the run through the gates takes for a gate or a term and a shot, and for an event beyond what the table takes for one,
    // in units of what a place of the table takes. Of q = 3, up to 128, up to 2^15 and above. Measured with AVX2.
    static constexpr double kGateCost[4] = {0.047, 0.076, 0.144, 0.238}, kEventCost[4] = {7, 3, 4, 4};
    // As in sdim._frame_forward, where they have the same names.
    static constexpr int64_t kTableSize = int64_t{1} << 22, kGatesPerFill = 16, kMeanPlaces = 16, kRowWords = 64,
                             kStreamBytes = int64_t{1} << 22, kSparseStreamBytes = int64_t{1} << 26, kSharedStreamBytes = int64_t{48} << 20;

    // At q > 2 the most places of a set, on average, with which the table can be faster than the run through the gates. The table
    // adds some sets for each event and the run goes through every gate and every term of a detector. No limit if the events
    // are cheap also with a row of every column. table_cost() decides, and this stops tables sooner that are far too large.
    int64_t mean_places() const {
        const Circuit& c = plan_.circuit;
        const auto q = static_cast<uint64_t>(c.q);
        double sets = 0;        // of a shot
        for (const Block& b : plan_.blocks) {
            const int rank = b.form == kTwo || b.form >= kFirstEvent ? 4 : 2;
            sets += (b.every ? static_cast<double>(plan_.shots) : b.mean) * rank;
        }
        sets *= (1 - 1 / static_cast<double>(q)) / static_cast<double>(plan_.shots);
        const auto columns = static_cast<int64_t>(c.ends.size()) - 1;
        const double most = 4 * run_cost() / std::max(sets, 1e-9);
        if (most >= static_cast<double>(LongRows::cost(q, columns, columns))) return INT64_MAX >> 32;
        return static_cast<int64_t>(most);
    }

    // The time of a shot in the run through the gates, in places of a table.
    double run_cost() const {
        const Circuit& c = plan_.circuit;
        const auto steps = static_cast<double>(gate_count() + c.records + static_cast<int64_t>(c.terms.size()));
        double events = 0;
        for (const Block& b : plan_.blocks) events += b.every ? 1 : b.mean / static_cast<double>(plan_.shots);
        const int size = c.q == 3 ? 0 : c.q <= 128 ? 1 : c.q <= 1 << 15 ? 2 : 3;
        return kGateCost[size] * steps + kEventCost[size] * events;
    }

    // The mean time of a shot from this table, in places.
    double table_cost(const Table& t) const {
        const auto columns = static_cast<int64_t>(plan_.circuit.ends.size()) - 1;
        const auto q = static_cast<uint64_t>(plan_.circuit.q);
        const auto cost = [&](uint32_t set) { return static_cast<double>(LongRows::cost(q, columns, int64_t{t.ends[set + 1]} - t.ends[set])); };
        double all = 0;
        for (const Block& b : plan_.blocks) {
            const Table::Sources& sources = t.groups[static_cast<size_t>(b.group)];
            double places = 0;
            for (int64_t i = b.first * sources.rank; i < (b.first + b.count) * sources.rank; ++i) places += cost(sources.sets[static_cast<size_t>(i)]);
            all += places / static_cast<double>(b.count) * (b.every ? 1 : b.mean / static_cast<double>(plan_.shots));
        }
        for (const Table::Fill& f : t.fills) all += cost(f.reach.set);
        return all * (1 - 1 / static_cast<double>(q));
    }

    // The rows of the sets that reach many columns, for those that the noise or a fill uses.
    static void set_long_rows(Table& t, const Circuit& c) {
        const auto columns = static_cast<int64_t>(c.ends.size()) - 1;
        auto rows = std::make_unique<LongRows>(static_cast<uint64_t>(c.q), columns, t.ends.size() - 1);
        const auto need = [&](uint32_t set) {
            const uint32_t begin = t.ends[set], end = t.ends[set + 1];
            if (rows->number(set) >= 0 || !rows->takes(int64_t{end} - begin)) return;
            rows->start(set, int64_t{end} - begin);
            for (uint32_t k = begin; k < end; ++k) rows->put(t.places[k], t.coefs[k]);
        };
        for (const Table::Sources& group : t.groups) {
            for (const uint32_t set : group.sets) need(set);
        }
        for (const Table::Fill& f : t.fills) need(f.reach.set);
        if (!rows->empty()) t.long_rows = std::move(rows);
    }

    // What a loop has written so far.
    struct Written {
        size_t gates = 0, runs = 0, last_end = 0, measured = 0;
        int64_t record = 0;
        std::vector<std::pair<size_t, size_t>> groups;      // the gates and runs of each
    };
    // A loop in write_out(). The rounds after the second one are copies of it, unless `whole`.
    struct OpenLoop {
        const CoreRun *body, *stop;
        int64_t left, done;
        bool whole;
        size_t first = 0;       // of its gate runs, the first one that is its own
        Written before = {};    // the second round
    };

    // The gates of the runs of a circuit object with its loops written out, and at least as many as they have runs. An array that
    // grows as it is written touches new pages for each of its sizes, which takes longer than to write it.
    struct WrittenSizes {
        size_t gates = 0, runs = 0;
        std::vector<std::pair<size_t, size_t>> noise;       // the gates and runs of each group
    };
    static WrittenSizes written_sizes(const Plan& p) {
        const std::vector<CoreRun>& all = p.runs.runs;
        WrittenSizes out;
        out.noise.resize(p.circuit.groups.size());
        std::vector<std::pair<const CoreRun*, int64_t>> open;       // the end of each loop, and the rounds of those around it
        int64_t times = 1;
        for (const CoreRun *at = all.data(), *const stop = at + all.size(); at != stop; ++at) {
            while (!open.empty() && open.back().first == at) {
                times = open.back().second;
                open.pop_back();
            }
            if (at->gate == kRunLoop) {
                open.emplace_back(at + 1 + at->row, times);
                times *= at->count;
            } else if (at->gate == kN1 || at->gate == kN2) {
                const auto group = p.noise[static_cast<size_t>(at->kind)].first;
                if (group < 0) continue;
                auto& [gates, runs] = out.noise[static_cast<size_t>(group)];
                gates += static_cast<size_t>(times * at->count);
                runs += static_cast<size_t>(times);
            } else if (at->gate != kDetector && at->gate != kObservable) {
                const size_t each = at->gate == kMeasureReset ? 2 : 1;
                out.gates += static_cast<size_t>(times * at->count) * each;
                out.runs += static_cast<size_t>(times) * (each == 2 ? 2 * static_cast<size_t>(at->count) : 1);
            }
        }
        return out;
    }

    // The gates, noise and sums of the circuit object, as read_store() leaves them. Without `sums` it has none.
    // With `fold` the groups of noise keep the rounds of a loop as folds.
    SDIM_FIRST_CALL void write_out(bool sums = true, bool fold = false) {
        Plan& p = plan_;
        Circuit& c = p.circuit;
        const CircuitCore& core = *p.core;
        std::vector<int32_t> measured;      // the row of each record that lookbacks count
        if (sums) measured.reserve(static_cast<size_t>(core.totals().measured));
        std::vector<Term> logical;
        std::vector<int64_t> logical_ends;
        int64_t record = 0;
        for (Group& g : c.groups) g = Group{};
        c.ends.assign(1, 0);
        const WrittenSizes sizes = written_sizes(p);
        c.gates.reserve(sizes.gates);
        c.gate_runs.reserve(sizes.runs);
        for (size_t g = 0; !fold && g < c.groups.size(); ++g) {
            c.groups[g].pairs.reserve(sizes.noise[g].first);
            c.groups[g].runs.reserve(sizes.noise[g].second);
            c.groups[g].guide.reserve((sizes.noise[g].first >> Group::kGuide) + 1);
        }
        const auto take = [](Group::Pair* to, const uint32_t* w, int64_t count, bool two, uint32_t second) {
            if (two) {
                std::memcpy(to, w, static_cast<size_t>(count) * sizeof(Group::Pair));
            } else {
                for (int64_t i = 0; i < count; ++i) to[i] = {w[i], second};
            }
        };
        const auto written = [&] {
            Written now{c.gates.size(), c.gate_runs.size(), c.gates.size(), measured.size(), record, {}};
            for (const Group& g : c.groups) now.groups.emplace_back(g.pairs.size(), g.runs.size());
            return now;
        };
        size_t known = 0;           // the gates of c.rounds
        // Writes the rounds after the second one.
        const auto repeat = [&](const OpenLoop& loop) SDIM_FIRST_CALL {
            const Written& old = loop.before;
            const int64_t times = loop.left, gates = static_cast<int64_t>(c.gates.size() - old.gates), records = record - old.record;
            const size_t runs = c.gate_runs.size() - old.runs;
            repeat_rows(c.gates, old.gates, times);
            // A round can begin with more gates of the last run.
            const size_t joined = old.runs ? c.gate_runs[old.runs - 1].end - old.last_end : 0;
            if (runs == 0) {
                if (gates) c.gate_runs.back().end = c.gates.size();
            } else {
                const std::vector<GateRun> round(c.gate_runs.begin() + static_cast<std::ptrdiff_t>(old.runs), c.gate_runs.end());
                c.gate_runs.reserve(c.gate_runs.size() + runs * static_cast<size_t>(times));
                for (int64_t k = 1; k <= times; ++k) {
                    c.gate_runs.back().end += joined;
                    for (const GateRun& r : round) c.gate_runs.push_back({r.code, r.end + static_cast<size_t>(k * gates)});
                }
                const size_t end = c.gate_runs.size() - 1, first = loop.first + (joined > 0);    // the last run can still get longer
                if (end > first && end - first >= 3 * runs) {
                    c.rounds.push_back({first, runs, end});
                    known += static_cast<size_t>(times + 2) * static_cast<size_t>(gates);
                }
            }
            for (size_t g = 0; g < c.groups.size(); ++g) {
                const auto [pairs, noise_runs] = old.groups[g];
                if (fold) c.groups[g].fold(pairs, noise_runs, times, gates);
                else c.groups[g].repeat(pairs, noise_runs, times, gates);
            }
            repeat_rows(measured, old.measured, times, [&](int32_t row, int64_t k) { return static_cast<int32_t>(row + k * records); });
            record += times * records;
        };
        std::vector<OpenLoop> open;
        bool nested = false;
        const CoreRun *at = p.runs.runs.data(), *const stop = at + p.runs.runs.size();
        while (true) {
            if (!open.empty() && at == open.back().stop) {
                OpenLoop& loop = open.back();
                ++loop.done;
                --loop.left;
                if (loop.left > 0 && !loop.whole) {
                    if (loop.done == 1) loop.before = written();
                    if (loop.done == 2) {
                        repeat(loop);
                        loop.left = 0;
                    }
                }
                if (loop.left > 0) at = loop.body;
                else open.pop_back();
                continue;
            }
            if (at == stop) break;
            const CoreRun& run = *at++;
            if (run.gate == kRunLoop) {
                // Lookbacks can leave a round, and each MUL has a number of its own.
                const CoreRun* const end = at + run.row;
                const bool whole = std::any_of(at, end, [](const CoreRun& r) {
                    return r.gate == kRunLoop || r.gate == kDetector || r.gate == kObservable || r.gate == kMul;
                });
                nested = nested || !open.empty();
                open.push_back({at, end, run.count, 0, whole, c.gate_runs.size()});
                continue;
            }
            const auto* words = reinterpret_cast<const uint32_t*>(run.at);
            const int32_t code = run.gate;
            if (run.count == 0) continue;
            if (code == kN1 || code == kN2) {
                const auto [group, kind] = p.noise[static_cast<size_t>(run.kind)];
                if (group < 0) continue;
                take(c.groups[static_cast<size_t>(group)].add(run.count, static_cast<uint32_t>(c.gates.size()), kind), words, run.count,
                     code == kN2, 0);
            } else if (code == kDetector || code == kObservable) {
                std::vector<Term>& terms = code == kDetector ? c.terms : logical;
                std::vector<int64_t>& ends = code == kDetector ? c.ends : logical_ends;
                for (int64_t row = run.row; row < run.row + run.count; ++row) {
                    const int32_t *w = core.words() + core.start(row), *end = core.words() + core.end(row);
                    const int step = core.kind(row).shape == CoreShape::records ? 1 : 2;
                    for (; w != end; w += step) terms.push_back({measured[measured.size() + static_cast<size_t>(int64_t{*w})], step == 1 ? 1 : w[1]});
                    ends.push_back(static_cast<int64_t>(terms.size()));
                }
            } else if (code == kMeasureReset) {
                for (int64_t i = 0; i < run.count; ++i) {
                    *c.add(kM, 1) = {words[i], 0};
                    *c.add(kReset, 1) = {words[i], 0};
                    if (sums) measured.push_back(static_cast<int32_t>(record));
                    record += 2;
                }
            } else {
                uint32_t second = 0;
                if (code == kMul) {
                    const CoreKind& kind = core.kinds()[static_cast<size_t>(run.kind)];
                    second = static_cast<uint32_t>(c.factors.size() / 2);
                    c.factors.push_back(kind.factor);
                    c.factors.push_back(kind.inverse);
                }
                take(c.add(static_cast<uint32_t>(code), run.count), words, run.count, code >= kCnot && code <= kSwap, second);
                if (sums && (code == kM || code == kMX)) {
                    for (int64_t i = 0; i < run.count; ++i) measured.push_back(static_cast<int32_t>(record + i));
                }
                if (code >= kM && code <= kReset) record += run.count;
            }
        }
        // Other stretches that repeat are found in the gates, if they can matter next to the loops.
        c.loops = !nested && known > 0 && c.gates.size() - known <= std::max(known, kLeastGates);
        std::reverse(c.rounds.begin(), c.rounds.end());
        const auto base = static_cast<int64_t>(c.terms.size());
        c.terms.insert(c.terms.end(), logical.begin(), logical.end());
        for (const int64_t e : logical_ends) c.ends.push_back(base + e);
    }

    // The run of sample() and draw(), without the GIL.
    bool has_observables() const { return static_cast<int64_t>(plan_.circuit.ends.size()) - 1 != plan_.circuit.detectors; }

    // The places of sets that are rows of bits, which draw_columns() needs. None for sets with many places, which are slow one by one.
    static void list_places(Table& t) {
        const auto words = static_cast<size_t>(t.words), sets = t.bits.size() / words;
        size_t all = 0;
        for (const uint64_t w : t.bits) all += static_cast<size_t>(std::popcount(w));
        if (all > sets * (8 + 4 * words)) return;
        t.ends.assign(1, 0);
        t.ends.reserve(sets + 1);
        t.places.clear();
        t.places.reserve(all + 4);
        for (size_t i = 0; i < t.bits.size(); ++i) {
            for (uint64_t w = t.bits[i]; w; w &= w - 1) t.places.push_back(static_cast<uint32_t>(i % words * 64) + static_cast<uint32_t>(std::countr_zero(w)));
            if (i % words == words - 1) t.ends.push_back(static_cast<uint32_t>(t.places.size()));
        }
        t.places.resize(all + 4);       // a reader copies four places at once
    }

    // A stream has 2^56 pair numbers (sdim/_poisson_plan.py), and a shot has a number below 2^63.
    void check_end(int64_t first, int64_t count) const {
        const uint64_t end = static_cast<uint64_t>(first) + static_cast<uint64_t>(count);
        if (end >> 63 || end / static_cast<uint64_t>(plan_.shots) + 1 > (uint64_t{1} << 56) / std::max<uint64_t>(1, plan_pairs(plan_)))
            throw nb::value_error("the stream of this seed has no more shots");
    }

    void run(uint64_t start, uint64_t gamma, int64_t first, int64_t count, const Target& out, Isa isa, bool from_table,
             const ColumnReader* reader = nullptr) const {
        // The sums cost as much as some ten counts without them.
        const bool kept_counts = count > kFewTiles * plan_.shots;
        if (kept_counts) std::call_once(counted_, [&] { set_counts(); });
        const auto as = [&](auto ring) {
            nb::gil_scoped_release unlocked;
            sample_as(plan_, from_table ? table_.get() : nullptr, ring, start, gamma, slow_count_, kept_counts, first, count, out, isa, reader);
            if (out.how != Write::all) write_fence();
        };
        const int64_t q = plan_.circuit.q;
        if (count == 0) return;
        if (q == 2) {
            as(Bits{});
        } else if (q == 3) {
            as(Trits{3, isa});
        } else if (q <= 128) {
            as(Residues<uint8_t>{static_cast<uint64_t>(q), isa});
        } else if (q <= 1 << 15) {
            as(Residues<uint16_t>{static_cast<uint64_t>(q), isa});
        } else {
            as(Residues<uint32_t>{static_cast<uint64_t>(q), isa});
        }
    }

    mutable Plan plan_;     // only `counts` changes once it is ready
    std::vector<Plain> plain_;
    bool sums_ = true;
    std::unique_ptr<Table> table_;
    // The full blocks of a group have one mean, so there are few tables. Threads can draw meanwhile, without them.
    void set_counts() const {
        for (Block& b : plan_.blocks) {
            if (b.every) continue;
            if (plan_.counts.empty() || plan_.counts.back().mean() != b.mean) plan_.counts.emplace_back(b.mean);
            b.counts = plan_.counts.size() - 1;
        }
    }

    nb::object slow_count_;
    mutable std::once_flag counted_;     // only under the GIL, so no fork of Python finds it taken
    bool ready_ = false;
    std::shared_ptr<const CircuitCore> held_core_;      // of read_core_kinds()
};

// The next 64 bits of a NumPy BitGenerator, from its capsule, whose struct NumPy documents in numpy/random/bitgen.h. The
// caller holds the lock of the generator.
uint64_t next_uint64(nb::handle capsule) {
    struct BitGen {
        void* state;
        uint64_t (*next_uint64)(void*);
    };
    const auto* bits = static_cast<const BitGen*>(PyCapsule_GetPointer(capsule.ptr(), "BitGenerator"));
    if (bits == nullptr) throw nb::python_error();
    return bits->next_uint64(bits->state);
}

}  // namespace

// _TABLE_SHOTS of sdim._frame_forward.
static constexpr int64_t kTableShots = 256, kTableShotsAbove = 64;

struct CoreFrame {
    std::shared_ptr<const CircuitCore> core;
    std::unique_ptr<FrameForward> own;
    nb::object plan;                // or the FrameForward of a ForwardPlan
    FrameForward* frame = nullptr;
    double expected = 0.0;          // events in a shot
    bool from_table = false;
};

bool wants_table(const CircuitCore& core, int64_t shots) { return shots >= (core.dimension() == 2 ? kTableShots : kTableShotsAbove); }

size_t core_frame_bytes(const CoreFrame& f) { return f.frame->bytes(); }
int64_t core_frame_tile(const CoreFrame& f) { return f.frame->shots(); }
uint64_t core_frame_pairs(const CoreFrame& f) { return f.frame->pairs(); }
const CircuitCore& core_frame_circuit(const CoreFrame& f) { return *f.core; }

std::shared_ptr<const CoreFrame> make_core_frame(std::shared_ptr<const CircuitCore> core, nb::handle rate_of, nb::object slow_count,
                                                 int64_t per_word, int64_t fill_width, int64_t most_work, int64_t most_written, bool table) {
    auto made = std::make_shared<CoreFrame>();
    made->own = std::make_unique<FrameForward>(core->qudits(), core->dimension());
    made->frame = made->own.get();
    made->core = std::move(core);
    if (!made->frame->read_core(*made->core, CoreList::frames, rate_of)) return nullptr;
    made->expected = made->frame->prepare(per_word, fill_width, kEvents, most_work, int64_t{1} << 14, std::move(slow_count));
    made->from_table = table && made->frame->make_core_table(most_written);
    return made;
}

std::shared_ptr<const CoreFrame> core_frame_of(std::shared_ptr<const CircuitCore> core, nb::object plan, double expected,
                                               int64_t most_written, bool table) {
    auto made = std::make_shared<CoreFrame>();
    made->frame = &nb::cast<FrameForward&>(plan);
    if (!made->frame->of_core(*core)) return nullptr;
    made->plan = std::move(plan);
    made->core = std::move(core);
    made->expected = expected;
    made->from_table = table && made->frame->make_core_table(most_written);
    return made;
}

void draw_core_frame(const CoreFrame& f, nb::handle share, uint64_t start, uint64_t gamma, int64_t first, int64_t count, uint8_t* det,
                     uint8_t* obs, int item, Isa isa) {
    // As FrameForward::sample says.
    const uint64_t stop = static_cast<uint64_t>(first) + static_cast<uint64_t>(count);
    if (first < 0 || count < 0 || stop >> 63 ||
        stop / static_cast<uint64_t>(f.frame->shots()) + 1 > (uint64_t{1} << 56) / std::max<uint64_t>(1, f.frame->pairs()))
        throw nb::value_error("the stream of this seed has no more shots");
    const auto draw = [&](int64_t from, int64_t to) {
        if (from < 0 || to > count || from > to) throw nb::value_error("these aren't shots of the call");
        f.frame->draw_core(start, gamma, first, from, to, count, det, obs, item, isa, f.from_table, f.expected);
    };
    // The parts meet at multiples of `size`, so that no tile is drawn twice.
    const int64_t size = std::max<int64_t>(f.frame->shots(), 512);
    if (count <= size) {
        draw(0, count);
    } else {        // it has called `draw` for all shots, and no thread is in it any more, when it returns or raises
        const CoreTotals& all = f.core->totals();
        share(nb::cpp_function(draw), count, size, f.core->dimension() > 2, all.records, all.detectors + all.observables, f.expected,
              f.from_table);
    }
}

bool core_events(const CircuitCore& core, CoreRuns& runs, nb::handle rate_of, nb::object slow_count, int64_t per_word, int64_t fill_width,
                 int64_t most_work, uint64_t start, uint64_t gamma, std::vector<CoreRecords::Error>& out) {
    FrameForward frame(core.qudits(), core.dimension());
    if (!frame.read_core(core, CoreList::noise, rate_of)) return false;
    frame.prepare(per_word, fill_width, kEvents, most_work, int64_t{1} << 14, std::move(slow_count));
    frame.core_events(start, gamma, out);
    runs = frame.take_runs();
    return true;
}

bool core_read_kinds(std::shared_ptr<const CircuitCore> core, nb::handle frame, bool frames, nb::handle kind_of) {
    return nb::cast<FrameForward&>(frame).read_core_kinds(std::move(core), frames ? CoreList::frames : CoreList::noise, kind_of);
}

bool core_events_of(const CircuitCore& core, nb::handle frame, CoreRuns& runs, uint64_t start, uint64_t gamma,
                    std::vector<CoreRecords::Error>& out) {
    const auto& plan = nb::cast<const FrameForward&>(frame);
    if (!plan.of_core(core)) return false;
    plan.core_events(start, gamma, out);
    runs = plan.runs();
    return true;
}

nb::object new_small_frame(int64_t n, int64_t q, SmallFrame*& made) {
    auto own = std::make_unique<FrameForward>(n, q);
    FrameForward* frame = own.get();
    nb::object object = nb::cast(own.release(), nb::rv_policy::take_ownership);
    made = frame;
    return object;
}

SDIM_FIRST_CALL nb::object new_record_frame(int64_t n, int64_t q, RecordFrame*& made) {
    auto own = std::make_unique<FrameForward>(n, q);
    made = own.get();
    return nb::cast(own.release(), nb::rv_policy::take_ownership);
}

SmallFrame* small_frame_of(nb::handle plan) {
    return nb::isinstance<FrameForward>(plan) ? nb::inst_ptr<FrameForward>(plan) : nullptr;
}

void bind_frame_forward(nb::module_& m) {
    m.def("next_uint64", &next_uint64);
    m.def("read_list_sums", &read_list_sums);
    m.def("forward_kernel_from_cpuid", [](const std::string& isa, uint32_t max_leaf, uint32_t leaf1_ecx, uint32_t leaf1_edx,
                                          uint32_t leaf7_ebx, uint32_t max_ext_leaf, uint32_t ext1_ecx, uint64_t xcr0, bool os_zmm) {
        Isa asked;
        if (!isa_from_name(isa, asked)) throw nb::value_error("unknown instruction set");
        return std::string(isa_name(kernel_of(asked, {max_leaf, leaf1_ecx, leaf1_edx, leaf7_ebx, max_ext_leaf, ext1_ecx, xcr0, os_zmm})));
    }, "The kernel (\"scalar\", \"avx2\" or \"avx512\") that FrameForward.sample runs for `isa` on an x86-64 CPU with these CPUID "
       "words and XCR0. Always \"scalar\" in a build without those kernels. For tests.");
    nb::class_<FrameForward>(m, "FrameForward")
        .def(nb::init<int64_t, int64_t>())
        .def("read", &FrameForward::read)
        .def("leave_sums", &FrameForward::leave_sums, "Makes read() and read_plain() leave out the detectors and observables.")
        .def("read_plain", &FrameForward::read_plain)
        .def("prepare", &FrameForward::prepare)
        .def("parts", &FrameForward::parts)
        .def("block_count", &FrameForward::block_count)
        .def("load", &FrameForward::load)
        .def("counts", &FrameForward::counts)
        .def("gates", &FrameForward::gates)
        .def("factors", &FrameForward::factors)
        .def("take_records", &FrameForward::take_records)
        .def("sample_object", &FrameForward::sample_object, "start"_a, "gamma"_a, "first"_a, "count"_a, "det"_a, "obs"_a.none(), "packed"_a,
             "most_words"_a, "isa"_a, "reference"_a.noconvert().none() = nb::none())
        .def("bytes", &FrameForward::bytes)
        .def("gate_rows", &FrameForward::gate_rows)
        .def("take_relations", &FrameForward::take_relations, "ends"_a, "rows"_a, "factors"_a, "constant"_a = false)
        .def("finish", &FrameForward::finish, "shots"_a, "fill_width"_a, "per_word"_a, "blocks"_a, "kinds"_a, "cells"_a,
             "choices"_a, "slow_count"_a.none())
        .def("make_table", &FrameForward::make_table)
        .def("gate_count", &FrameForward::gate_count)
        .def("sample", &FrameForward::sample)
        .def("shots", &FrameForward::shots)
        .def("records", &FrameForward::records)
        .def("widths", &FrameForward::widths);
}

}  // namespace sdim_native
