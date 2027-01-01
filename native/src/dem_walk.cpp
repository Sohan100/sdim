// The sampling walk of sdim.dem's DEM sampler (`_sample_chunks` and `_sample_chunks_bits`) in C++.
//
// The walk reads the random numbers of the numba kernels in the same order and does the same
// IEEE binary64 operations in the same order (this file is compiled with -ffp-contract=off, so no
// multiply-add is fused), so it gives the same rows, byte for byte, as the numba kernels on every
// platform and with every instruction set. No step calls the C library's math functions: the
// geometric skips use the logarithm of sdim._geometric, whose tables Python hands over once
// (`dem_walk_tables`), and floors are taken through integer conversions.
//
// See `_walk_kernel` in sdim/dem.py for the walk itself and sdim/_geometric.py for the skips.
//
// Each block of 256 shots runs in two passes. The first reads the block's random numbers, in the
// kernel's order, and lists the mechanisms that fire, with the coefficients they drew. The random
// numbers come from a buffer that also holds, for each, the fast logarithm of the geometric skip
// it would give (computed for a whole buffer at once, eight at a time with AVX-512), so that the
// chain from one candidate to the next is short. At q = 2 a candidate is handled without a branch:
// its coefficients are the low kSkipFree bits of its own skip draw, which the skip does not read.
// Where a code's bins allow it, the walk instead follows several blocks at once in lanes (see
// walk_lanes_body and walk_vlanes_avx512), which take the same numbers of each block in the same
// order and so give the same rows. The second pass adds the generators of the listed mechanisms
// to the rows, one shot at a time, with the mechanisms' blocks of `pack` fetched ahead, and
// writes each row out in order: bit-packed rows directly, dense rows at q = 2 from a bit row
// (expanded eight or 64 columns at a time), and other dense rows from a scratch row. Sums mod q
// do not depend on the order of their terms, so the rows are those of the kernel.
#include "dem_walk.hpp"
#include "geo_skip.hpp"
#include "magic_shots.hpp"
#include "magic_walk.hpp"
#include "team.hpp"
#include "numpy_out.hpp"

#include "cpu.hpp"
#include "fork_lock.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#define SDIM_WALK_X86 1
#endif

// SDIM_WALK_ALIGN: the lane walks start on a 64-byte boundary, so their loops keep the same offsets
// in cache lines and uop-cache windows whatever code precedes them (with identical machine code, a
// start at 32 mod 64 instead of 0 cost 1-2 % per shot).
#if defined(__GNUC__) || defined(__clang__)
#define SDIM_WALK_TARGET(x) __attribute__((target(x)))
#define SDIM_WALK_FLATTEN __attribute__((flatten))
#define SDIM_WALK_PREFETCH(p) __builtin_prefetch(p)
#define SDIM_WALK_ALIGN __attribute__((aligned(64)))
#define SDIM_WALK_PRAGMA(x) _Pragma(#x)
#define SDIM_WALK_UNROLL(n) SDIM_WALK_PRAGMA(GCC unroll n)
#elif defined(SDIM_WALK_X86)
#define SDIM_WALK_TARGET(x)
#define SDIM_WALK_FLATTEN
#define SDIM_WALK_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#define SDIM_WALK_ALIGN
#define SDIM_WALK_UNROLL(n)
#else
#define SDIM_WALK_TARGET(x)
#define SDIM_WALK_FLATTEN
#define SDIM_WALK_PREFETCH(p) ((void)(p))
#define SDIM_WALK_ALIGN
#define SDIM_WALK_UNROLL(n)
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

// The tables of sdim._geometric and sdim.dem_fast, set once by `dem_walk_tables`.
struct GeoTables : sdim_geo::Tables {
    alignas(16) double pair[256][2];  // 2**63 * inv_c[i] and ln_c[i], for the vector logarithms
};

GeoTables g_tables;
std::atomic<bool> g_tables_set{false};

constexpr int kTerms = 12;
constexpr double kSplit = 134217729.0;
constexpr uint64_t kOneN = uint64_t{1} << 54;
constexpr uint64_t kNearOne = (uint64_t{1} << 54) - (uint64_t{1} << 45);
constexpr double kMargin = 0x1p-47;
constexpr uint64_t kLow32 = 0xFFFFFFFFull;

// The instruction sets the walk has kernels for (`dem_walk`'s isa, where the CPU has it): every
// level gives the same numbers.
constexpr int kLevelScalar = 0;
constexpr int kLevelAvx2 = 1;
constexpr int kLevelAvx512 = 2;

inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

struct Rng {
    uint64_t s0, s1, s2, s3;
    inline uint64_t next() {
        const uint64_t result = rotl(s1 * 5, 7) * 9;
        const uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = rotl(s3, 45);
        return result;
    }
};

// sdim.dem._open_unit.
inline double open_unit(uint64_t r) { return (static_cast<double>(r >> 11) + 0.5) * (1.0 / 9007199254740992.0); }

inline int clz64(uint64_t x) { return x == 0 ? 64 : std::countl_zero(x); }

// sdim._geometric._ln_fast.
inline double ln_fast(const GeoTables& g, uint64_t n) {
    const int lz = clz64(n);
    const uint64_t x = n << lz;
    const int64_t i = static_cast<int64_t>((x >> 55) & 255);
    const uint64_t centre = 0x8000000000000000ull + (static_cast<uint64_t>(i) << 55) + 0x40000000000000ull;
    const double t = static_cast<double>(static_cast<int64_t>(x - centre)) * g.inv_c[i];
    const double t2 = t * t;
    const double lo = t + t2 * -0.5;
    const double hi = (0.3333333333333333 + t * -0.25) + t2 * 0.2;
    const double p = lo + (t2 * t) * hi;
    return static_cast<double>(int64_t{9} - lz) * g.ln2 + (g.ln_c[i] + p);
}

struct DD {
    double h, l;
};

inline DD fast_two_sum(double a, double b) {
    const double s = a + b;
    return {s, b - (s - a)};
}

inline DD two_sum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

inline DD two_prod(double a, double b) {
    const double p = a * b;
    double c = kSplit * a;
    const double ah = c - (c - a);
    const double al = a - ah;
    c = kSplit * b;
    const double bh = c - (c - b);
    const double bl = b - bh;
    return {p, ((ah * bh - p) + ah * bl + al * bh) + al * bl};
}

inline DD mul_dd(double ah, double al, double bh, double bl) {
    DD pe = two_prod(ah, bh);
    double e = pe.l;
    e += ah * bl + al * bh;
    return fast_two_sum(pe.h, e);
}

inline DD add_dd(double ah, double al, double bh, double bl) {
    DD se = two_sum(ah, bh);
    DD tf = two_sum(al, bl);
    double e = se.l + tf.h;
    DD s2 = fast_two_sum(se.h, e);
    e = s2.l + tf.l;
    return fast_two_sum(s2.h, e);
}

inline DD ln1p_dd(const GeoTables& g, double th, double tl) {
    double rh = g.inv_k_hi[kTerms - 1];
    double rl = g.inv_k_lo[kTerms - 1];
    for (int k = kTerms - 1; k > 0; --k) {
        DD m = mul_dd(th, tl, rh, rl);
        DD r = add_dd(g.inv_k_hi[k - 1], g.inv_k_lo[k - 1], -m.h, -m.l);
        rh = r.h;
        rl = r.l;
    }
    return mul_dd(th, tl, rh, rl);
}

inline DD ln_dd(const GeoTables& g, uint64_t n) {
    if (n >= kNearOne) {
        const double v = static_cast<double>(kOneN - n) * (1.0 / 18014398509481984.0);
        return ln1p_dd(g, -v, 0.0);
    }
    const int lz = clz64(n);
    const uint64_t x = n << lz;
    const int64_t i = static_cast<int64_t>((x >> 55) & 255);
    const uint64_t centre = 0x8000000000000000ull + (static_cast<uint64_t>(i) << 55) + 0x40000000000000ull;
    const double d = static_cast<double>(static_cast<int64_t>(x - centre));
    const double c = static_cast<double>(513 + 2 * i) * 18014398509481984.0;
    const double th = d / c;
    DD pe = two_prod(th, c);
    const double tl = ((d - pe.h) - pe.l) / c;
    DD s = ln1p_dd(g, th, tl);
    const double k = static_cast<double>(int64_t{9} - lz);
    DD kk = two_prod(k, g.ln2);
    kk.l += k * g.ln2_lo;
    kk = add_dd(kk.h, kk.l, g.ln_c[i], g.ln_c_lo[i]);
    return add_dd(kk.h, kk.l, s.h, s.l);
}


// floor(x) without the C library: exact for every binary64 number (|x| >= 2**52 is an integer).
inline double floor_exact(double x) {
    if (!(std::fabs(x) < 4503599627370496.0)) return x;
    const double t = static_cast<double>(static_cast<int64_t>(x));
    return t > x ? t - 1.0 : t;
}

// The n of sdim._geometric._skip_unit for the uniform number open_unit(r), uint64(open_unit(r) * 2**54),
// in integers: with t = r >> 11, t + 0.5 is exact below 2**52 and rounds half to even above.
inline uint64_t unit_n(uint64_t r) {
    const uint64_t t = r >> 11;
    return t < (uint64_t{1} << 52) ? 2 * t + 1 : 2 * (t + (t & 1));
}

// sdim._geometric._skip_exact.
[[gnu::noinline]] double skip_exact(const GeoTables& g, uint64_t n, double lk) {
    if (n >= kOneN) return 0.0;
    DD hl = ln_dd(g, n);
    return floor_exact((hl.h + hl.l) / lk);
}

// sdim._geometric._skip_unit(open_unit(r), lk, limit), given ln = _ln_fast(n) of that draw and
// inv = 1.0 / lk (the same binary64 numbers the kernel computes).
inline double skip_from_ln(const GeoTables& g, double ln, uint64_t r, double lk, double inv, int64_t limit) {
    const double x = ln * inv;
    const double delta = (x + std::fabs(inv)) * kMargin;
    if (x - delta >= static_cast<double>(limit)) return x;
    const double f = floor_exact(x);
    if (x - f > delta && (f + 1.0) - x > delta) return f;
    return skip_exact(g, unit_n(r), lk);
}

// What skip_from_ln decides from ln alone, before the limit is known: floor(ln * inv) (capped at
// 2**62) when that is the skip at every limit, else -1 (the caller then runs skip_from_ln). When
// x - delta >= limit, skip_from_ln returns x and the walk moves past the bin; floor(x) >= limit then
// too, so the walk moves past the bin all the same.
inline int64_t skip_pre(double ln, double inv) {
    const double x = ln * inv;
    const double delta = (x + std::fabs(inv)) * kMargin;
    const double f = floor_exact(x);
    if (x - f > delta && (f + 1.0) - x > delta) return static_cast<int64_t>(std::min(f, 4611686018427387904.0));
    return -1;
}

void skip_pre_scalar(const double* ln, double inv, int64_t* out, int64_t count) {
    for (int64_t j = 0; j < count; ++j) out[j] = skip_pre(ln[j], inv);
}

// ln_fast(unit_n(r[j])) for j < count.
void ln_batch_scalar(const GeoTables& g, const uint64_t* r, double* out, int64_t count) {
    for (int64_t j = 0; j < count; ++j) out[j] = ln_fast(g, unit_n(r[j]));
}

#if SDIM_WALK_X86
// ln_fast(unit_n(r)) of eight numbers. With t = r >> 11 the double D = t + 0.5 has the bits of ln_fast's x: n is
// 2 D, so x is D's significand M in [1, 2) times 2**63, and 9 - lz is D's exponent less 53. The conversion of
// x - centre there is exact, as is M - c here, with c = 1 + (i + 0.5) / 256, so the products and sums that follow
// are of the same numbers, in the same order.
[[gnu::always_inline]] SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd") inline __m512d ln_avx512(const GeoTables& g, __m512i rv) {
    const auto all = [](double v) SDIM_WALK_TARGET("avx512f") { return _mm512_set1_pd(v); };
    const __m512d D = _mm512_add_pd(_mm512_cvtepu64_pd(_mm512_srli_epi64(rv, 11)), all(0.5));
    const __m512i bits = _mm512_castpd_si512(D);
    const __m512i i = _mm512_and_si512(_mm512_srli_epi64(bits, 44), _mm512_set1_epi64(255));
    // The first 8 bits of the significand, then a one: (bits & 0xff << 44) | the bits of 1 + 2**-9.
    const __m512i c = _mm512_ternarylogic_epi64(bits, _mm512_set1_epi64(int64_t{255} << 44),
                                                _mm512_set1_epi64(0x3ff0080000000000LL), 0xEA);
    const __m512d M = _mm512_getmant_pd(D, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src);
    const __m512d k = _mm512_sub_pd(_mm512_getexp_pd(D), all(53.0));
    const __m512i at = _mm512_add_epi64(i, i);
    const __m512d inv_c = _mm512_i64gather_pd(at, g.pair[0], 8), ln_c = _mm512_i64gather_pd(at, g.pair[0] + 1, 8);
    const __m512d t = _mm512_mul_pd(_mm512_sub_pd(M, _mm512_castsi512_pd(c)), inv_c);
    const __m512d t2 = _mm512_mul_pd(t, t);
    const __m512d lo = _mm512_add_pd(t, _mm512_mul_pd(t2, all(-0.5)));
    const __m512d hi = _mm512_add_pd(_mm512_add_pd(all(0.3333333333333333), _mm512_mul_pd(t, all(-0.25))), _mm512_mul_pd(t2, all(0.2)));
    const __m512d p = _mm512_add_pd(lo, _mm512_mul_pd(_mm512_mul_pd(t2, t), hi));
    return _mm512_add_pd(_mm512_mul_pd(k, all(g.ln2)), _mm512_add_pd(ln_c, p));
}

SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd")
void ln_batch_avx512(const GeoTables& g, const uint64_t* r, double* out, int64_t count) {
    int64_t j = 0;
    for (; j + 8 <= count; j += 8) _mm512_storeu_pd(out + j, ln_avx512(g, _mm512_loadu_si512(r + j)));
    ln_batch_scalar(g, r + j, out + j, count - j);
}

// ln_fast(unit_n(r)) of four numbers with AVX2 (no FMA), as ln_avx512. AVX2 has no 64-bit integer to double
// conversions. t + 0.5 is hi 2**32 + (lo + 0.5) of exact doubles, rounded once, as the scalar sum rounds it.
[[gnu::always_inline]] SDIM_WALK_TARGET("avx2") inline __m256d ln_avx2(const GeoTables& g, __m256i rv) {
    const auto all = [](double v) SDIM_WALK_TARGET("avx2") { return _mm256_set1_pd(v); };
    const auto bits_of = [](int64_t v) SDIM_WALK_TARGET("avx2") { return _mm256_set1_epi64x(v); };
    const __m256i exp52 = bits_of(0x4330000000000000LL), exp84 = bits_of(0x4530000000000000LL);  // of 2**52 and 2**84
    const __m256i first8 = bits_of(int64_t{255} << 44), significand = bits_of((int64_t{1} << 52) - 1);
    const __m256i centre = bits_of(0x3ff0080000000000LL), unit = bits_of(0x3ff0000000000000LL);  // of 1 + 2**-9 and 1
    const __m256i t = _mm256_srli_epi64(rv, 11);
    const __m256d high = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(t, 32), exp84)), all(0x1p84));
    const __m256d low = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_blend_epi32(t, exp52, 0xAA)), all(0x1p52 - 0.5));
    const __m256i bits = _mm256_castpd_si256(_mm256_add_pd(high, low));
    const __m256d k = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(bits, 52), exp52)),
                                    all(0x1p52 + 1023.0 + 53.0));
    const __m256d M = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(bits, significand), unit));
    const __m256d c = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(bits, first8), centre));
    // Four loads of a pair cost less than two gathers.
    const __m256i index = _mm256_srli_epi64(_mm256_and_si256(bits, first8), 44);
    const __m128i i01 = _mm256_castsi256_si128(index), i23 = _mm256_extracti128_si256(index, 1);
    const auto pair = [&](int64_t i) SDIM_WALK_TARGET("avx2") { return _mm_load_pd(g.pair[i]); };
    const __m256d p02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(pair(_mm_cvtsi128_si64(i01))), pair(_mm_cvtsi128_si64(i23)), 1);
    const __m256d p13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(pair(_mm_extract_epi64(i01, 1))), pair(_mm_extract_epi64(i23, 1)), 1);
    const __m256d inv_c = _mm256_unpacklo_pd(p02, p13), ln_c = _mm256_unpackhi_pd(p02, p13);
    const __m256d tt = _mm256_mul_pd(_mm256_sub_pd(M, c), inv_c);
    const __m256d t2 = _mm256_mul_pd(tt, tt);
    const __m256d lo = _mm256_add_pd(tt, _mm256_mul_pd(t2, all(-0.5)));
    const __m256d hi = _mm256_add_pd(_mm256_add_pd(all(0.3333333333333333), _mm256_mul_pd(tt, all(-0.25))),
                                     _mm256_mul_pd(t2, all(0.2)));
    const __m256d p = _mm256_add_pd(lo, _mm256_mul_pd(_mm256_mul_pd(t2, tt), hi));
    return _mm256_add_pd(_mm256_mul_pd(k, all(g.ln2)), _mm256_add_pd(ln_c, p));
}

SDIM_WALK_TARGET("avx2")
void ln_batch_avx2(const GeoTables& g, const uint64_t* r, double* out, int64_t count) {
    int64_t j = 0;
    for (; j + 4 <= count; j += 4)
        _mm256_storeu_pd(out + j, ln_avx2(g, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + j))));
    ln_batch_scalar(g, r + j, out + j, count - j);
}

// skip_pre_scalar eight lanes at a time (count a multiple of 8).
SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd")
void skip_pre_avx512(const double* ln, double inv, int64_t* out, int64_t count) {
    const __m512d vinv = _mm512_set1_pd(inv);
    const __m512d ainv = _mm512_set1_pd(std::fabs(inv));
    const __m512d margin = _mm512_set1_pd(kMargin);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d cap = _mm512_set1_pd(4611686018427387904.0);
    const __m512i none = _mm512_set1_epi64(-1);
    for (int64_t j = 0; j < count; j += 8) {
        const __m512d x = _mm512_mul_pd(_mm512_loadu_pd(ln + j), vinv);
        const __m512d delta = _mm512_mul_pd(_mm512_add_pd(x, ainv), margin);
        // floor_exact: the floor of every finite number, x itself at |x| >= 2**52.
        const __m512d f = _mm512_roundscale_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        const __mmask8 ok = _mm512_cmp_pd_mask(_mm512_sub_pd(x, f), delta, _CMP_GT_OQ) &
                            _mm512_cmp_pd_mask(_mm512_sub_pd(_mm512_add_pd(f, one), x), delta, _CMP_GT_OQ);
        const __m512i v = _mm512_cvttpd_epi64(_mm512_min_pd(f, cap));
        _mm512_storeu_si512(out + j, _mm512_mask_mov_epi64(none, ok, v));
    }
}

bool cpu_has_avx512_walk() {
#if defined(__GNUC__) || defined(__clang__)
    // isa_supported(avx512) also covers VL, BMI1, BMI2, LZCNT and POPCNT of the walk's target, whatever isa asked.
    static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                           __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("avx512bw") &&
                           sdim_native::isa_supported(sdim_native::Isa::avx512);
    return ok;
#else
    return false;
#endif
}
#endif

// A binned mechanism as the first pass reads it, in 4 bytes so that the records of a code stay in
// the L2 cache: kMetaSlow or its number of generators (at most 32) in the low 6 bits, and the index
// of its probability in Plan::pmv above them. Its block in `pack` is Plan::off[k].
constexpr uint32_t kMetaSlow = 63;
constexpr int kMetaShift = 6;
// The low bits of a draw that open_unit drops. The skip past a candidate reads only the top 53
// bits of its draw, so at q = 2 these are the first coefficients of the candidate when it fires
// (sdim.dem._SKIP_FREE_BITS). A mechanism with more generators takes the slow path (kMetaSlow).
constexpr int64_t kSkipFree = 11;
// The longest lists Plan::fix takes.
constexpr int64_t kFixMax = 8;

// What `dem_walk_plan` makes of a sampler's arrays, once per sampler.
struct Plan {
    sdim_native::Pace pace;  // of a block of magic_walk
    std::vector<uint32_t> meta;
    // Bins whose mechanisms all take the masked fast path with at most 4 probabilities: a byte a
    // mechanism (its number of generators, and the index of its probability in bin_pm[4 b ..]
    // above bit 6), which stays in the caches where the 4-byte records do not.
    std::vector<int64_t> bin_ptr;
    std::vector<char> bin_small;
    std::vector<double> bin_pm;
    std::vector<uint8_t> meta8;
    // Plan::masked: the targets of each mechanism (by Plan::off index), foff[k] the position of
    // [n, t << 5 | generator, ...] in flip, its n targets with an odd coefficient.
    std::vector<uint32_t> flip;
    std::vector<uint32_t> foff;
    // The same lists for the lanes when none is longer than kFixMax: mechanism k's at
    // fix[kFixMax k ..], padded with entries of generator 31, which no mask has (masks are below
    // 2**kSkipFree), on the targets of its entries in turn. The lanes apply them in a loop of fixed length,
    // which does not mispredict where the lists' lengths vary. Empty when a list is longer.
    std::vector<uint32_t> fix;
    int fix_len = kFixMax;  // no list of `fix` is longer: 1, 2, 4 or kFixMax
    // Plan::fix for bit-packed rows of `words_nd` detectors (made by word_lists on the first such
    // walk), when no mechanism has an odd coefficient past its first G = words_g <= 4 generators
    // and its detector targets fit W = words_w <= 3 8-byte windows of the row: mechanism k's
    // record at words[(H + W G) k ..], H = 1 + W / 2, is the byte offset of its first window with
    // the observable byte that generator g flips at bit 32 + 8 g, the offsets of its other windows
    // two to a word (unused ones repeat the first, with no bits), then the bits that each
    // generator flips in each window. A fired mechanism costs one read-modify-write a window and
    // one of the observable byte.
    mutable sdim_native::ForkLock words_mu;
    mutable std::atomic<bool> words_done{false};
    mutable int64_t words_nd = -1;
    mutable int words_g = 0;
    mutable int words_w = 0;
    mutable bool words_obs = false;
    mutable std::vector<uint64_t> words;
    // Or, when the windows do not fit, Plan::fix decoded for the same rows: mechanism k's record at
    // bytes[9 k ..] is the observable byte that generator g flips at bit 8 g, then its kFixMax
    // detector entries, byte << 8 | bit << 5 | generator, padded with generator 31 on the bytes of
    // its entries in turn.
    mutable std::vector<uint32_t> bytes;
    // At q > 2, for the lanes (walk_lanes_body with a LaneModSink), when no binned mechanism is a
    // table, has more than 4 generators or more than kFixMax entries, and every target is below
    // 2**27: mechanism k's record at qfix[qfix_at + kFixMax k ..], one 64-byte line, is its entries
    // value << 32 | generator << 27 | target (the value as in `pack`), padded with entries of value
    // 0 on the targets of its entries in turn. Empty otherwise.
    std::vector<uint64_t> qfix;
    size_t qfix_at = 0;
    std::vector<uint32_t> off;
    std::vector<double> pmv;
    // q = 2 and no mechanism has more than 32 generators: a fired mechanism's coefficients fit in a
    // 32-bit mask.
    bool masked = false;
    // At q = 2, one or two bins, each of one probability (bin_small). A bin's candidates then all draw a coin or
    // none does. same_generators: all mechanisms have as many generators.
    bool even = false;
    bool same_generators = false;
    bool has_zero_entry = false;
    int64_t d = 0;
    int64_t n_mech = 0;
    int64_t pack_size = 0;
    int pack_bits = 0;
    // The pack array make_plan was given (run takes no other), and the largest target of a mechanism
    // (-1 if none): the rows must hold it. make_plan checks, and the walk reads, pack_read: the copy
    // pack_own, so that a pack changed after the plan was made changes nothing, or, for a
    // DemSamplerCore, whose pack never changes, the array itself (pack_own empty).
    const void* pack_data = nullptr;
    const void* pack_read = nullptr;
    std::vector<int64_t> pack_own;
    int64_t max_target = -1;
    // tab_info as make_plan checked it, whether a mechanism uses each table, and the sizes of
    // tab_keep / tab_alias and of tab_coef that the rows of those tables read.
    std::vector<int64_t> tab_info;
    std::vector<char> tab_used;
    int64_t tab_slots = 0;
    int64_t tab_coefs = 0;
    // The table arrays (data and size of tab_info, tab_keep, tab_alias, tab_coef) that a run last
    // took, and the rows of tab_keep, tab_alias and tab_coef that the first run to take them copied
    // and checked: the walk reads the copy (made once, never replaced), so tables changed after the
    // check change nothing, and the check costs a pass over the tables, once.
    struct Tables {
        std::vector<uint64_t> keep;
        std::vector<int64_t> alias;
        std::vector<uint64_t> coef;
    };
    mutable sdim_native::ForkLock tab_mu;
    mutable std::array<std::pair<const void*, size_t>, 4> tab_seen{};
    mutable std::unique_ptr<const Tables> tab_copy;
};

// The random numbers of one block, a buffer at a time, with ln_fast of each and their top bits.
constexpr int64_t kSkipWindow = 32;

struct Stream {
    static constexpr int64_t kCap = 1024;
    Rng rng{};
    int64_t i = 0;
    int64_t n = 0;
    int64_t fill = 0;  // the size of the next refill: small blocks need few draws
    int64_t used = 0;    // the draws of the block before buf[0]
    int64_t expect = 0;  // the draws the stream's previous block took (0: no block yet)
    int64_t min_new = 64;  // the fewest new draws of a refill once expect is known
    int level = kLevelScalar;
    // Not zeroed when made (`new Stream`, 25 KB): refill writes buf[0 .. n) and ln[0 .. n + kSkipWindow),
    // the last kSkipWindow as 0, so that the skip_pre windows past n read numbers that were written.
    alignas(64) uint64_t buf[kCap];
    alignas(64) double ln[kCap + kSkipWindow];
    // skip_pre of draws i .. sk_hi - 1 for the bin being walked (sk_hi = 0 after a refill).
    alignas(64) int64_t sk[kCap + kSkipWindow];
    int64_t sk_hi = 0;

    inline void fill_skips(int64_t at, double inv) {
#if SDIM_WALK_X86
        if (level == kLevelAvx512) {
            skip_pre_avx512(ln + at, inv, sk + at, kSkipWindow);
        } else
#endif
        {
            skip_pre_scalar(ln + at, inv, sk + at, kSkipWindow);
        }
        sk_hi = at + kSkipWindow;
    }

    // i is the draws the previous block took past buf[0] (the caller writes it back first).
    void start(const uint64_t* state) {
        if (n > 0) expect = used + i;
        rng = Rng{state[0], state[1], state[2], state[3]};
        i = n = 0;
        used = 0;
        fill = 64;
        sk_hi = 0;
    }

    // Only how many draws are made ahead depends on the sizes here, not their values or order. The
    // first block's refills grow 64, 128, ... kCap; the next blocks, which take about as many draws
    // as the one before, make what that one took plus a margin, so that the draws left unused at the
    // end of a block are few rather than up to most of a kCap refill. At least min_new new draws:
    // 64 by default, as the Walker reads up to 34 past i after a refill; the lanes read at most 2.
    // The new draws are rounded up to a multiple of 4, the width of ln_batch_avx2.
    [[gnu::noinline]] void refill(const GeoTables& g) {
        const int64_t m = n - i;
        used += i;
        std::memmove(buf, buf + i, sizeof(uint64_t) * m);
        std::memmove(ln, ln + i, sizeof(double) * m);
        int64_t f = fill;
        fill = std::min(2 * fill, kCap);
        if (expect > 0) f = std::max(m + min_new, expect - used + expect / 32 + 16);
        f = std::min(kCap, m + ((f - m + 3) & ~int64_t{3}));
        for (int64_t j = m; j < f; ++j) buf[j] = rng.next();
#if SDIM_WALK_X86
        if (level == kLevelAvx512) {
            ln_batch_avx512(g, buf + m, ln + m, f - m);
        } else if (level == kLevelAvx2) {
            ln_batch_avx2(g, buf + m, ln + m, f - m);
        } else
#endif
        {
            ln_batch_scalar(g, buf + m, ln + m, f - m);
        }
        std::memset(ln + f, 0, sizeof(double) * kSkipWindow);
        sk_hi = 0;
        i = 0;
        n = f;
    }

    inline void ensure(const GeoTables& g, int64_t k) {
        if (i + k > n) refill(g);
    }

    inline uint64_t draw(const GeoTables& g) {
        ensure(g, 1);
        return buf[i++];
    }
};

struct Event {
    uint32_t k;    // the mechanism: its index among the binned ones, or n_mech + its always-on index
    uint32_t val;  // the coefficients as a bit mask (Plan::masked), or their position in `coefs`
};

template <typename P>
struct Model {
    int64_t n_bins;
    const int64_t* bin_ptr;
    const double* bin_pmax;
    const double* bin_log_keep;
    int64_t n_always;
    int64_t n_mech;
    const P* pack;
    int64_t d;
    uint64_t thresh;
    uint64_t nprime;
    const int64_t* tab_info;  // 5 per table
    const uint64_t* tab_keep;
    const int64_t* tab_alias;
    const uint64_t* tab_coef;
    const uint32_t* meta;
    const char* bin_small;
    const double* bin_pm;
    const uint8_t* meta8;
    const uint32_t* flip;
    const uint32_t* foff;
    const uint32_t* off;  // n_mech binned ones, then the always-on ones
    const double* pmv;
    const uint64_t* qrec = nullptr;  // Plan::qfix of the binned mechanisms at q > 2, if it has them
};

// Bit-packed rows at q = 2 (stim's bit_packed=True layout), written in place.
struct BitsOut {
    uint8_t* det;
    uint8_t* obs;
    int64_t det_stride;
    int64_t obs_stride;
    int64_t nd;
    uint8_t* drow = nullptr;
    uint8_t* orow = nullptr;
    void begin(int64_t shot) {
        drow = det + shot * det_stride;
        orow = obs + shot * obs_stride;
    }
    inline void add(int64_t t, uint64_t inc) {
        if (t < nd) {
            drow[t >> 3] ^= static_cast<uint8_t>(inc << (t & 7));
        } else {
            t -= nd;
            orow[t >> 3] ^= static_cast<uint8_t>(inc << (t & 7));
        }
    }
    void end() {}
};

// Dense rows at q = 2: each value (0 or 1) added in place, as the rows come zeroed (a byte per value,
// so no bit row to expand: a shot writes only the values its events reach).
template <typename T>
struct DenseFlipOut {
    T* det;
    T* obs;
    int64_t det_stride;
    int64_t obs_stride;
    int64_t nd;
    T* drow = nullptr;
    T* orow = nullptr;
    void begin(int64_t shot) {
        drow = det + shot * det_stride;
        orow = obs + shot * obs_stride;
    }
    inline void add(int64_t t, uint64_t inc) {
        if (t < nd) {
            drow[t] ^= static_cast<T>(inc);
        } else {
            orow[t - nd] ^= static_cast<T>(inc);
        }
    }
    void end() {}
};

// Dense rows at q != 2: a scratch row of the detectors and observables, copied into the output.
template <typename T>
struct DenseOut {
    T* det;
    T* obs;
    int64_t det_stride;
    int64_t obs_stride;
    int64_t nd;
    int64_t no;
    int64_t d;
    std::vector<T> row;
    T* drow = nullptr;
    T* orow = nullptr;
    DenseOut(T* det_, T* obs_, int64_t ds, int64_t os, int64_t nd_, int64_t no_, int64_t d_)
        : det(det_), obs(obs_), det_stride(ds), obs_stride(os), nd(nd_), no(no_), d(d_),
          row(static_cast<size_t>(nd_ + no_), T{0}) {}
    void begin(int64_t shot) {
        drow = det + shot * det_stride;
        orow = obs + shot * obs_stride;
    }
    inline void add(int64_t t, uint64_t inc) {
        T* p = row.data() + t;
        const int64_t y = static_cast<int64_t>(*p) + static_cast<int64_t>(inc);
        *p = static_cast<T>(y >= d ? y - d : y);
    }
    void end() {
        std::memcpy(drow, row.data(), sizeof(T) * nd);
        if (no) std::memcpy(orow, row.data() + nd, sizeof(T) * no);
        std::memset(row.data(), 0, sizeof(T) * row.size());
    }
};

constexpr int64_t kPrefetch = 8;

template <typename P, bool Masked>
struct Walker {
    const GeoTables& g;
    const Model<P>& m;
    Stream& st;
    std::vector<Event> ev;
    std::vector<uint32_t> coefs;
    int64_t ne = 0;
    size_t n_coef = 0;

    // A mechanism at `off` fires: its draws, in the kernel's order, and its event. rs is the skip
    // draw that followed it when has_rs (a binned mechanism).
    [[gnu::noinline]] void fire(uint32_t k, uint64_t rs, bool has_rs) {
        const int64_t off = m.off[k];
        int64_t n_gen = static_cast<int64_t>(m.pack[off]);
        int64_t coef = -1;
        if (n_gen < 0) {
            const int64_t* ti = m.tab_info + 5 * (-n_gen - 1);
            int64_t alt = 0;
            const int64_t n_alt = ti[1];
            if (n_alt > 1) {
                uint64_t prod;
                while (true) {
                    prod = (st.draw(g) >> 32) * static_cast<uint64_t>(n_alt);
                    if ((prod & kLow32) >= static_cast<uint64_t>(ti[4])) break;
                }
                alt = static_cast<int64_t>(prod >> 32);
                if (st.draw(g) >= m.tab_keep[ti[0] + alt]) alt = m.tab_alias[ti[0] + alt];
            }
            n_gen = ti[3];
            coef = ti[2] + alt * n_gen;
        }
        bool has_low = false;
        uint64_t low = 0;
        auto next_coef = [&](int64_t gi) -> uint64_t {
            if (coef >= 0) return m.tab_coef[coef++];
            if (m.d == 2 && has_rs && gi < kSkipFree) return (rs >> gi) & 1;
            uint64_t prod;
            while (true) {
                uint64_t x;
                if (has_low) {
                    x = low;
                    has_low = false;
                } else {
                    const uint64_t r = st.draw(g);
                    x = r >> 32;
                    low = r & kLow32;
                    has_low = true;
                }
                prod = x * static_cast<uint64_t>(m.d);
                if ((prod & kLow32) >= m.thresh) break;
            }
            return prod >> 32;
        };
        if (ev.size() < static_cast<size_t>(ne + 1)) ev.resize(2 * ev.size() + 64);
        if constexpr (Masked) {
            uint32_t mask = 0;
            for (int64_t gi = 0; gi < n_gen; ++gi) mask |= static_cast<uint32_t>(next_coef(gi) & 1) << gi;
            ev[ne] = {k, mask};
            ne += mask != 0;
        } else {
            // coefs is a buffer of n_coef used entries: no per-generator size check.
            const size_t at = n_coef;
            if (coefs.size() < at + 1 + static_cast<size_t>(n_gen)) coefs.resize(2 * coefs.size() + 1 + n_gen + 64);
            uint32_t* cf = coefs.data() + at;
            cf[0] = static_cast<uint32_t>(n_gen);
            uint64_t any = 0;
            for (int64_t gi = 0; gi < n_gen; ++gi) {
                const uint64_t a = next_coef(gi);
                any |= a;
                cf[1 + gi] = static_cast<uint32_t>(a);
            }
            ev[ne] = {k, static_cast<uint32_t>(at)};
            ne += any != 0;
            n_coef = any != 0 ? at + 1 + static_cast<size_t>(n_gen) : at;
        }
    }

    // The first pass over a block of n_shots shots: the events of shot s are ev[ptr[s]] .. ev[ptr[s + 1] - 1].
    template <typename Finish>
    void decide(int64_t n_shots, int64_t* nxt, uint64_t* active, const double* inv, const char* pre_bin, int64_t* ptr,
                Finish finish) {
        const int64_t n_bins = m.n_bins;
        const int64_t n_words = (n_bins + 63) / 64;
        ne = 0;
        n_coef = 0;
        for (int64_t b = 0; b < n_bins; ++b) {
            const int64_t n_b = m.bin_ptr[b + 1] - m.bin_ptr[b];
            const int64_t total = n_b * n_shots;
            st.ensure(g, 1);
            const double skip = skip_from_ln(g, st.ln[st.i], st.buf[st.i], m.bin_log_keep[b], inv[b], total);
            ++st.i;
            nxt[b] = skip < static_cast<double>(total) ? static_cast<int64_t>(skip) : total;
            if (nxt[b] < total) active[(nxt[b] / n_b) * n_words + (b >> 6)] |= uint64_t{1} << (b & 63);
        }
        const bool skip_empty = n_words == 1 && m.n_always == 0;
        for (int64_t s = 0; s < n_shots; ++s) {
            if (skip_empty) {
                while (s < n_shots && active[s] == 0) ptr[s++] = ne;
                if (s == n_shots) break;
            }
            ptr[s] = ne;
            for (int64_t ia = 0; ia < m.n_always; ++ia) fire(static_cast<uint32_t>(m.n_mech + ia), 0, false);
            const int64_t row = s * n_words;
            for (int64_t word = 0; word < n_words; ++word) {
                uint64_t bits = active[row + word];
                active[row + word] = 0;
                while (bits != 0) {
                    const int64_t b = word * 64 + std::countr_zero(bits);
                    bits &= bits - 1;
                    const int64_t first = m.bin_ptr[b];
                    const int64_t n_b = m.bin_ptr[b + 1] - first;
                    const int64_t total = n_b * n_shots;
                    const int64_t base = first - s * n_b;  // k = base + pos
                    const int64_t end = (s + 1) * n_b;
                    const double pmax = m.bin_pmax[b];
                    const double lk = m.bin_log_keep[b];
                    const double ib = inv[b];
                    int64_t pos = nxt[b];
                    const bool pre = pre_bin[b];
                    st.sk_hi = 0;
                    // The stream position and the event count live in registers here; the slow
                    // paths (fire, refill) read and write them through st.i and ne.
                    int64_t i = st.i;
                    int64_t nev = ne;
                    if (Masked && m.bin_small[b]) {
                        if (static_cast<int64_t>(ev.size()) < nev + (end - pos)) ev.resize(ev.size() + 2 * (end - pos) + 64);
                        Event* evp = ev.data();
                        const uint8_t* meta8 = m.meta8 + base;
                        const double* pmc = m.bin_pm + 4 * b;
                        while (pos < end) {
                            const uint32_t meta = meta8[pos];
                            const double pm = pmc[meta >> kMetaShift];
                            const uint32_t ngen = meta & kMetaSlow;
                            if (i + 34 > st.n) [[unlikely]] {
                                st.i = i;
                                st.refill(g);
                                i = st.i;
                            }
                            // A branch on the coin, not its value: in most bins every mechanism has
                            // the bin's probability, and the stream position then does not wait for
                            // the coin's arithmetic.
                            bool fires = true;
                            if (pm < pmax) {
                                fires = open_unit(st.buf[i]) * pmax < pm;
                                ++i;
                            }
                            // The coefficients are the low bits of the skip's draw.
                            const uint32_t mask = static_cast<uint32_t>(st.buf[i]) & ((uint32_t{1} << ngen) - 1);
                            evp[nev] = {static_cast<uint32_t>(base + pos), mask};
                            nev += fires & (mask != 0);
                            const int64_t left = total - 1 - pos;
                            const int64_t at = i++;
                            int64_t skip = -1;
                            if (pre) {
                                if (at >= st.sk_hi) [[unlikely]] st.fill_skips(at, ib);
                                skip = st.sk[at];
                            }
                            if (skip < 0) {
                                const double x = skip_from_ln(g, st.ln[at], st.buf[at], lk, ib, left);
                                skip = x >= static_cast<double>(left) ? left : static_cast<int64_t>(x);
                            }
                            pos = skip >= left ? total : pos + 1 + skip;
                        }
                    }
                    while (pos < end) {
                        const uint32_t k = static_cast<uint32_t>(base + pos);
                        const uint32_t meta = m.meta[k];
                        const double pm = m.pmv[meta >> kMetaShift];
                        const uint32_t ngen = meta & kMetaSlow;
                        if (Masked && static_cast<int64_t>(ev.size()) <= nev) [[unlikely]] ev.resize(2 * ev.size() + 64);
                        if (i + 34 > st.n) [[unlikely]] {
                            st.i = i;
                            st.refill(g);
                            i = st.i;
                        }
                        bool fires = true;
                        if constexpr (Masked) {
                            // The coin of a mechanism less likely than the bin's largest, without a branch.
                            const int64_t coin = pm < pmax;
                            fires = (open_unit(st.buf[i]) * pmax < pm) | (coin == 0);
                            i += coin;
                        } else if (pm < pmax) {
                            // A branch on whether there is a coin: the stream position then does not
                            // wait for the mechanism's probability.
                            fires = open_unit(st.buf[i]) * pmax < pm;
                            ++i;
                        }
                        const int64_t left = total - 1 - pos;
                        const int64_t at = i++;
                        int64_t skip = -1;
                        if (pre) {
                            if (at >= st.sk_hi) [[unlikely]] st.fill_skips(at, ib);
                            skip = st.sk[at];
                        }
                        if (skip < 0) {
                            const double x = skip_from_ln(g, st.ln[at], st.buf[at], lk, ib, left);
                            skip = x >= static_cast<double>(left) ? left : static_cast<int64_t>(x);
                        }
                        const uint64_t rs = st.buf[at];
                        pos = skip >= left ? total : pos + 1 + skip;
                        if (Masked && ngen != kMetaSlow) {
                            // The coefficients are the low bits of the skip's draw.
                            const uint32_t mask = static_cast<uint32_t>(rs) & ((uint32_t{1} << ngen) - 1);
                            ev[nev] = {k, mask};
                            nev += fires & (mask != 0);
                        } else if (fires) {
                            st.i = i;
                            ne = nev;
                            fire(k, rs, true);
                            i = st.i;
                            nev = ne;
                        }
                    }
                    st.i = i;
                    ne = nev;
                    nxt[b] = pos;
                    if (pos < total) {
                        const int64_t shot = pos < end + n_b ? s + 1 : pos / n_b;
                        active[shot * n_words + (b >> 6)] |= uint64_t{1} << (b & 63);
                    }
                }
            }
            finish(s, ptr[s], ne);
        }
        ptr[n_shots] = ne;
    }

    // The events e0 .. e1 - 1 of a shot added to a dense row from the fixed 64-byte records of
    // Model::qrec (one line a mechanism, indexed by k, without a branch on the coefficients); an
    // always-on mechanism reads its generators from the pack. Addition mod q is order-free, so the
    // row is the one the pack's loop gives.
    template <bool Mont, typename T>
    [[gnu::always_inline]] inline void apply_qfix(int64_t e0, int64_t e1, T* row) const {
        const P* pack = m.pack;
        const uint64_t d_u = static_cast<uint64_t>(m.d);
        const int64_t d = m.d;
        const uint64_t nprime = m.nprime;
        const uint64_t* rec = m.qrec;
        const int64_t n_mech = m.n_mech;
        const auto add_inc = [&](int64_t t, uint64_t inc) {
            T* p = row + t;
            const int64_t y = static_cast<int64_t>(*p) + static_cast<int64_t>(inc);
            *p = static_cast<T>(y >= d ? y - d : y);
        };
        const auto add = [&](int64_t t, uint64_t prod) {
            if constexpr (Mont) {
                const uint64_t q = ((prod & kLow32) * nprime) & kLow32;
                const uint64_t x = (prod + q * d_u) >> 32;
                add_inc(t, x >= d_u ? x - d_u : x);
            } else {
                add_inc(t, prod % d_u);
            }
        };
        for (int64_t e = e0; e < e1; ++e) {
            if (e + kPrefetch < ne) SDIM_WALK_PREFETCH(rec + kFixMax * static_cast<int64_t>(ev[e + kPrefetch].k));
            const uint32_t k = ev[e].k;
            const uint32_t* a = coefs.data() + ev[e].val + 1;
            if (static_cast<int64_t>(k) < n_mech) [[likely]] {
                const uint64_t* r = rec + kFixMax * static_cast<int64_t>(k);
                SDIM_WALK_UNROLL(8)
                for (int64_t j = 0; j < kFixMax; ++j) {
                    const uint64_t x = r[j];
                    add(static_cast<int64_t>(x & ((uint64_t{1} << 27) - 1)),
                        static_cast<uint64_t>(a[(x >> 27) & 3]) * (x >> 32));
                }
                continue;
            }
            int64_t kk = static_cast<int64_t>(m.off[k]) + 1;
            const int64_t n_gen = a[-1];
            for (int64_t gi = 0; gi < n_gen; ++gi) {
                const int64_t n_ent = static_cast<int64_t>(pack[kk++]);
                for (int64_t j = 0; j < n_ent; ++j, kk += 2) {
                    if constexpr (Mont) {
                        add(static_cast<int64_t>(pack[kk]), static_cast<uint64_t>(a[gi]) * static_cast<uint64_t>(pack[kk + 1]));
                    } else {
                        add_inc(static_cast<int64_t>(pack[kk]),
                                static_cast<uint64_t>(static_cast<int64_t>(a[gi]) * static_cast<int64_t>(pack[kk + 1]) % d));
                    }
                }
            }
        }
    }

    // The second pass: the generators of the events of each shot, added to its row.
    template <typename Out>
    void apply(int64_t lo, int64_t n_shots, const int64_t* ptr, Out& out) {
        const P* pack = m.pack;
        const uint64_t d_u = static_cast<uint64_t>(m.d);
        const uint64_t nprime = m.nprime;
        for (int64_t s = 0; s < n_shots; ++s) {
            // The rows come zeroed: a shot without events keeps its row.
            if (ptr[s] == ptr[s + 1]) continue;
            out.begin(lo + s);
            if constexpr (Masked) {
                // Every listed target of the mechanism, each flipped by its generator's bit of the
                // mask: no branch on the coefficients, which are as likely 0 as 1.
                for (int64_t e = ptr[s]; e < ptr[s + 1]; ++e) {
                    if (e + 2 * kPrefetch < ne) SDIM_WALK_PREFETCH(m.foff + ev[e + 2 * kPrefetch].k);
                    if (e + kPrefetch < ne) {
                        const uint32_t* ahead = m.flip + m.foff[ev[e + kPrefetch].k];
                        SDIM_WALK_PREFETCH(ahead);
                        SDIM_WALK_PREFETCH(ahead + 16);
                    }
                    const uint32_t* fl = m.flip + m.foff[ev[e].k];
                    const uint32_t mask = ev[e].val;
                    const uint32_t n = fl[0];
                    for (uint32_t j = 1; j <= n; ++j) out.add(static_cast<int64_t>(fl[j] >> 5), (mask >> (fl[j] & 31)) & 1);
                }
                out.end();
                continue;
            }
            if constexpr (requires { out.row; }) {
                if (m.qrec != nullptr) {
                    if (nprime != 0) {
                        apply_qfix<true>(ptr[s], ptr[s + 1], out.row.data());
                    } else {
                        apply_qfix<false>(ptr[s], ptr[s + 1], out.row.data());
                    }
                    out.end();
                    continue;
                }
            }
            for (int64_t e = ptr[s]; e < ptr[s + 1]; ++e) {
                if (e + 2 * kPrefetch < ne) SDIM_WALK_PREFETCH(m.off + ev[e + 2 * kPrefetch].k);
                if (e + kPrefetch < ne) {
                    const P* ahead = pack + m.off[ev[e + kPrefetch].k];
                    SDIM_WALK_PREFETCH(ahead);
                    SDIM_WALK_PREFETCH(ahead + 64 / sizeof(P));
                }
                int64_t kk = static_cast<int64_t>(m.off[ev[e].k]) + 1;
                {
                    const uint32_t* cf = coefs.data() + ev[e].val;
                    const int64_t n_gen = cf[0];
                    for (int64_t gi = 0; gi < n_gen; ++gi) {
                        const int64_t n_ent = static_cast<int64_t>(pack[kk]);
                        ++kk;
                        const uint64_t a = cf[1 + gi];
                        if (a == 0) {
                            kk += 2 * n_ent;
                            continue;
                        }
                        for (int64_t j = 0; j < n_ent; ++j) {
                            const int64_t t = static_cast<int64_t>(pack[kk]);
                            uint64_t inc;
                            if (nprime != 0) {
                                const uint64_t prod = a * static_cast<uint64_t>(pack[kk + 1]);
                                const uint64_t q = ((prod & kLow32) * nprime) & kLow32;
                                const uint64_t x = (prod + q * d_u) >> 32;
                                inc = x >= d_u ? x - d_u : x;
                            } else {
                                inc = static_cast<uint64_t>((static_cast<int64_t>(a) *
                                                             static_cast<int64_t>(pack[kk + 1])) % m.d);
                            }
                            out.add(t, inc);
                            kk += 2;
                        }
                    }
                }
            }
            out.end();
        }
    }
};



// ---- Several blocks at once (q = 2, every bin small, no always-on mechanism) ----
//
// The first pass of a block is one chain: where the next candidate is depends on the skip of the
// last, and where that skip's random number sits depends on how many numbers the last candidate
// drew. Blocks have their own random states, so the walk follows kLanes blocks at once, a
// candidate of each in turn, and their chains overlap. Each lane walks its block as `decide`
// does, without a branch on the data: the bins' next candidates are keys (shot, bin, position)
// and the next candidate of the block is the least key; a coin is a comparison of the top 53 bits
// of its number with a threshold. The events of a block are applied to its rows when the lane is
// done with it.
constexpr int kLanes = 4;
constexpr int kLaneBins = 8;
constexpr uint64_t kKeyNone = ~uint64_t{0};

// A bin as the lanes read it.
struct LaneBin {
    int64_t first;  // its first mechanism
    int64_t n_b;
    uint64_t magic;  // pos / n_b = (pos * magic) >> shift for pos < 2**31
    int64_t shift;
    double inv;      // 1 / log_keep
    double abs_inv;  // |inv|
    double lk;
    double pad;
    // A candidate of class c draws a coin when coin[c] = 1, and fires when the coin's number
    // r has r >> 11 < thr[c], that is open_unit(r) * pmax < pm: the left side does not decrease
    // with r, so the numbers that fire are those below a threshold. Without a coin thr[c] = 2**53.
    uint64_t thr[4];
    int64_t coin[4];
};

struct LaneEvent {
    uint32_t k;
    uint32_t mask;
    uint32_t shot;
};

// An event at q > 2: the coefficients of the mechanism's generators (Plan::qfix: at most 4).
struct QLaneEvent {
    uint32_t k;
    uint32_t shot;
    uint32_t a[4];
};

// The fewest numbers r >> 11 for which open_unit(r) * pmax < pm fails (2**53 if none).
inline uint64_t coin_threshold(double pmax, double pm) {
    uint64_t lo = 0, hi = uint64_t{1} << 53;  // the predicate holds below lo and fails at hi
    auto holds = [&](uint64_t v) { return open_unit(v << 11) * pmax < pm; };
    if (holds(hi - 1)) return hi;
    if (!holds(0)) return 0;
    lo = 1;
    hi = hi - 1;
    // The predicate holds up to one point and fails from it on, near pm / pmax * 2**53: a bracket
    // of it grown from there, then the search below in the bracket, finds the same point as the
    // search over [1, 2**53 - 1] in a few steps instead of 53.
    const double guess = pm / pmax * 9007199254740992.0;
    if (guess >= 1.0 && guess < static_cast<double>(hi)) {
        const uint64_t at = static_cast<uint64_t>(guess);
        uint64_t step = 2;
        if (holds(at)) {
            // The point is above at: the first that fails is in (at, hi].
            uint64_t below = at;
            for (;;) {
                const uint64_t up = hi - below > step ? below + step : hi;
                if (up == hi || !holds(up)) {
                    lo = below + 1;
                    hi = up;
                    break;
                }
                below = up;
                step *= 2;
            }
        } else {
            // The first that fails is in [lo, at].
            uint64_t above = at;
            for (;;) {
                const uint64_t down = above - lo > step ? above - step : lo;
                if (down == lo || holds(down)) {
                    lo = down == lo && !holds(down) ? lo : down + 1;
                    hi = above;
                    break;
                }
                above = down;
                step *= 2;
            }
        }
    }
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (holds(mid)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// The LaneBins of a plan, or false when the lanes do not take it.
template <size_t Capacity>
bool lane_bins(const Plan& plan, const int64_t* bin_ptr, const double* bin_pmax, const double* bin_log_keep,
               int64_t n_bins, int64_t n_always, int64_t chunk, LaneBin (&out)[Capacity]) {
    if (!(plan.masked || !plan.qfix.empty()) || n_always != 0 || n_bins > static_cast<int64_t>(Capacity) ||
        chunk < 1 || chunk > (int64_t{1} << 16)) return false;
    for (int64_t b = 0; b < n_bins; ++b) {
        if (!plan.bin_small[b]) return false;
        LaneBin& B = out[b];
        B.first = bin_ptr[b];
        B.n_b = bin_ptr[b + 1] - bin_ptr[b];
        if (B.n_b < 1 || 2 * B.n_b * chunk >= (int64_t{1} << 31)) return false;
        // Granlund and Montgomery: with 2**(l-1) < n_b <= 2**l and magic = ceil(2**(31+l) / n_b) <= 2**32,
        // floor(pos * magic / 2**(31+l)) = floor(pos / n_b) for every pos < 2**31.
        // n_b < 2**30 (above), so l <= 30 and 2**(31+l) + n_b fits in 64 bits.
        int l = 0;
        while ((int64_t{1} << l) < B.n_b) ++l;
        const uint64_t num = uint64_t{1} << (31 + l);
        B.magic = (num + static_cast<uint64_t>(B.n_b) - 1) / static_cast<uint64_t>(B.n_b);
        B.shift = 31 + l;
        B.lk = bin_log_keep[b];
        B.inv = 1.0 / B.lk;
        B.abs_inv = std::fabs(B.inv);
        B.pad = 0.0;
        for (int c = 0; c < 4; ++c) {
            const double pm = plan.bin_pm[4 * b + c];
            B.coin[c] = pm < bin_pmax[b];
            B.thr[c] = B.coin[c] ? coin_threshold(bin_pmax[b], pm) : uint64_t{1} << 53;
        }
    }
    return true;
}

inline uint64_t min_u64(uint64_t a, uint64_t b) { return a < b ? a : b; }

inline uint64_t min8(const uint64_t* K) {
    return min_u64(min_u64(min_u64(K[0], K[1]), min_u64(K[2], K[3])),
                   min_u64(min_u64(K[4], K[5]), min_u64(K[6], K[7])));
}

struct Lane {
    Stream* st;
    std::vector<LaneEvent> ev;
    std::vector<QLaneEvent> qev;
    int64_t c = -1;
    int64_t lo = 0;
    int64_t n_shots = 0;
    uint64_t K[kLaneBins];
    int64_t tot[kLaneBins];
};

// Plan::fix, or nullptr when it is empty.
inline const uint32_t* fixed_lists(const Plan& plan) { return plan.fix.empty() ? nullptr : plan.fix.data(); }

// Where the rows of a lane's events go: bit-packed rows, or dense rows of T.
struct LaneBitsSink {
    uint8_t* det;
    uint8_t* obs;
    int64_t ds, os, nd;
    inline void flip(int64_t row, int64_t t, uint32_t bit) const {
        if (t < nd) {
            det[row * ds + (t >> 3)] ^= static_cast<uint8_t>(bit << (t & 7));
        } else {
            t -= nd;
            obs[row * os + (t >> 3)] ^= static_cast<uint8_t>(bit << (t & 7));
        }
    }
    // One row, flipped without a branch on whether a target is a detector or an observable.
    struct Row {
        uint8_t* d;
        uint8_t* o;
        int64_t nd;
        inline void flip(int64_t t, uint32_t bit) const {
            const bool is_obs = t >= nd;
            uint8_t* base = is_obs ? o : d;
            const int64_t u = is_obs ? t - nd : t;
            base[u >> 3] ^= static_cast<uint8_t>(bit << (u & 7));
        }
    };
    inline Row at(int64_t row) const { return {det + row * ds, obs + row * os, nd}; }
};

// LaneBitsSink with Plan::words: G generators and W windows a record, and Obs when a mechanism
// flips an observable.
template <int G, int W, bool Obs>
struct LaneWordSink : LaneBitsSink {
    static constexpr int64_t kHead = 1 + W / 2;
    static constexpr int64_t kStride = kHead + W * G;
    const uint64_t* words;
    [[gnu::always_inline]] inline void prefetch(uint32_t k) const {
        const uint64_t* r = words + kStride * k;
        // Every line of the record: one of more than 8 words can span three.
        SDIM_WALK_UNROLL(4)
        for (int64_t o = 0; o < kStride; o += 8) SDIM_WALK_PREFETCH(r + o);
        if constexpr (kStride % 8 != 1) SDIM_WALK_PREFETCH(r + kStride - 1);
    }
    [[gnu::always_inline]] static inline void xor_window(uint8_t* p, uint64_t v) {
        // One read-modify-write instruction: a load before the store would map the zero page on
        // the first touch of the fresh output and its store then fault again, onto small pages.
        // GNU inline assembly only: MSVC has no inline assembler on x64 (C4235), so it takes the
        // portable read-modify-write below, which gives the same bytes.
#if SDIM_WALK_X86 && (defined(__GNUC__) || defined(__clang__))
        asm("xorq %1, %0" : "+m"(*reinterpret_cast<uint64_t*>(p)) : "r"(v));
#else
        uint64_t x;
        std::memcpy(&x, p, 8);
        x ^= v;
        std::memcpy(p, &x, 8);
#endif
    }
    [[gnu::always_inline]] inline void fire(uint32_t k, uint32_t mask, int64_t row) const {
        const uint64_t* r = words + kStride * k;
        uint64_t on[G];
        SDIM_WALK_UNROLL(4)
        for (int gi = 0; gi < G; ++gi) on[gi] = uint64_t{0} - ((mask >> gi) & 1);
        uint8_t* base = det + row * ds;
        SDIM_WALK_UNROLL(4)
        for (int w = 0; w < W; ++w) {
            uint64_t v = 0;
            SDIM_WALK_UNROLL(4)
            for (int gi = 0; gi < G; ++gi) v ^= r[kHead + w * G + gi] & on[gi];
            const uint32_t o = w == 0 ? static_cast<uint32_t>(r[0])
                                      : static_cast<uint32_t>(r[1 + (w - 1) / 2] >> (32 * ((w - 1) & 1)));
            xor_window(base + o, v);
        }
        if constexpr (Obs) {
            uint64_t vo = 0;
            SDIM_WALK_UNROLL(4)
            for (int gi = 0; gi < G; ++gi) vo ^= (r[0] >> (32 + 8 * gi)) & on[gi];
            obs[row * os] ^= static_cast<uint8_t>(vo);
        }
    }
};

// LaneBitsSink with Plan::bytes, and Obs when a mechanism flips an observable.
template <bool Obs>
struct LaneByteSink : LaneBitsSink {
    static constexpr int64_t kStride = 1 + kFixMax;
    const uint32_t* bytes;
    [[gnu::always_inline]] inline void prefetch(uint32_t k) const {
        const uint32_t* r = bytes + kStride * k;
        SDIM_WALK_PREFETCH(r);
        SDIM_WALK_PREFETCH(r + kStride - 1);
    }
    // Byte gi of the result is 0xff when bit gi of the mask is set (gi < 8).
    [[gnu::always_inline]] static inline uint64_t spread(uint32_t mask) {
        const auto four = [](uint64_t x) { return ((x * 0x00204081u) & 0x01010101u) * 0xffu; };
        return four(mask & 15) | four((mask >> 4) & 15) << 32;
    }
    [[gnu::always_inline]] inline void fire(uint32_t k, uint32_t mask, int64_t row) const {
        const uint32_t* r = bytes + kStride * k;
        uint8_t* base = det + row * ds;
        const uint64_t on = spread(mask);
        SDIM_WALK_UNROLL(8)
        for (int64_t j = 0; j < kFixMax; ++j) {
            const uint32_t e = r[1 + j];
            base[e >> 16] ^= static_cast<uint8_t>((on >> (e & 63)) & (e >> 8));
        }
        if constexpr (Obs) {
            uint32_t vo = r[0] & static_cast<uint32_t>(on);
            vo ^= vo >> 16;
            vo ^= vo >> 8;
            obs[row * os] ^= static_cast<uint8_t>(vo);
        }
    }
};

template <typename Sink>
concept FiresWords = requires(const Sink& s, uint32_t k, uint32_t mask, int64_t row) { s.fire(k, mask, row); };

template <typename T>
struct LaneDenseSink {
    T* det;
    T* obs;
    int64_t ds, os, nd;
    int fix_len;  // Plan::fix_len
    inline void flip(int64_t row, int64_t t, uint32_t bit) const {
        if (t < nd) {
            det[row * ds + t] ^= static_cast<T>(bit);
        } else {
            obs[row * os + (t - nd)] ^= static_cast<T>(bit);
        }
    }
    struct Row {
        T* d;
        T* o;
        int64_t nd;
        inline void flip(int64_t t, uint32_t bit) const {
            const bool is_obs = t >= nd;
            T* base = is_obs ? o - nd : d;
            base[t] ^= static_cast<T>(bit);
        }
    };
    inline Row at(int64_t row) const { return {det + row * ds, obs + row * os, nd}; }
};

// Dense rows at q > 2 from Plan::qfix, for the lanes: Mont when q is odd (the values in `pack` are
// in Montgomery form, as `Walker::apply` reads them). A lane's events are in shot order; each shot
// is summed in a scratch row of the detectors then the observables (DenseOut's), which stays in
// the L1 cache, and copied out whole.
template <typename T, bool Mont>
struct LaneModSink {
    T* det;
    T* obs;
    int64_t ds, os, nd, no;
    int64_t d;
    uint64_t thresh;
    uint64_t nprime;
    const uint64_t* rec;
    T* row;
    [[gnu::always_inline]] inline void prefetch(uint32_t k) const { SDIM_WALK_PREFETCH(rec + kFixMax * k); }
    // Mechanism k fired with coefficients a: a loop of fixed length, without a branch.
    [[gnu::always_inline]] inline void fire(uint32_t k, const uint32_t* a) const {
        const uint64_t* r = rec + kFixMax * k;
        const uint64_t d_u = static_cast<uint64_t>(d);
        SDIM_WALK_UNROLL(8)
        for (int64_t j = 0; j < kFixMax; ++j) {
            const uint64_t e = r[j];
            const uint64_t prod = static_cast<uint64_t>(a[(e >> 27) & 3]) * (e >> 32);
            uint64_t inc;
            if constexpr (Mont) {
                const uint64_t q = ((prod & kLow32) * nprime) & kLow32;
                const uint64_t x = (prod + q * d_u) >> 32;
                inc = x >= d_u ? x - d_u : x;
            } else {
                inc = prod % d_u;
            }
            T* p = row + (e & ((uint64_t{1} << 27) - 1));
            const int64_t y = static_cast<int64_t>(*p) + static_cast<int64_t>(inc);
            *p = static_cast<T>(y >= d ? y - d : y);
        }
    }
    void flush(int64_t shot) const {
        std::memcpy(det + shot * ds, row, sizeof(T) * nd);
        if (no) std::memcpy(obs + shot * os, row + nd, sizeof(T) * no);
        std::memset(row, 0, sizeof(T) * (nd + no));
    }
};

template <typename Sink>
concept FiresCoefs = requires(const Sink& s, uint32_t k, const uint32_t* a) { s.fire(k, a); };

// Mechanism k fired in `row` with coefficient mask `mask`, from Plan::fix: a loop of fixed length.
template <int Len, typename Sink>
[[gnu::always_inline]] inline void apply_fixed(const uint32_t* fx, const Sink& sink, uint32_t k, uint32_t mask,
                                               int64_t row) {
    if constexpr (FiresWords<Sink>) {
        sink.fire(k, mask, row);
        return;
    }
    const auto r = sink.at(row);
    const uint32_t* fl = fx + kFixMax * k;
    SDIM_WALK_UNROLL(8)
    for (int64_t j = 0; j < Len; ++j) r.flip(static_cast<int64_t>(fl[j] >> 5), (mask >> (fl[j] & 31)) & 1);
}

// each.operator()<Len>() with the length of the lists of this sink.
template <typename Sink, typename Each>
[[gnu::always_inline]] inline void with_length(const Sink& sink, const Each& each) {
    if constexpr (requires { sink.fix_len; }) {
        if (sink.fix_len == 1) return each.template operator()<1>();
        if (sink.fix_len == 2) return each.template operator()<2>();
        if (sink.fix_len == 4) return each.template operator()<4>();
    }
    each.template operator()<kFixMax>();
}

template <typename Sink>
[[gnu::always_inline]] inline void prefetch_fixed(const uint32_t* fx, const Sink& sink, uint32_t k) {
    if constexpr (FiresWords<Sink>) {
        sink.prefetch(k);
    } else {
        SDIM_WALK_PREFETCH(fx + kFixMax * k);
    }
}

template <typename Sink>
void lane_apply(const uint32_t*, const uint32_t*, const uint32_t*, const QLaneEvent* ev, int64_t ne, int64_t lo,
                const Sink& sink) {
    for (int64_t e = 0; e < ne;) {
        const uint32_t shot = ev[e].shot;
        for (; e < ne && ev[e].shot == shot; ++e) {
            if (e + kPrefetch < ne) sink.prefetch(ev[e + kPrefetch].k);
            sink.fire(ev[e].k, ev[e].a);
        }
        sink.flush(lo + shot);
    }
}

template <typename Sink>
void lane_apply(const uint32_t* flip, const uint32_t* foff, const uint32_t* fx, const LaneEvent* ev, int64_t ne,
                int64_t lo, const Sink& sink) {
    if (fx != nullptr) {
        with_length(sink, [&]<int Len>() {
            for (int64_t e = 0; e < ne; ++e) {
                if (e + kPrefetch < ne) prefetch_fixed(fx, sink, ev[e + kPrefetch].k);
                apply_fixed<Len>(fx, sink, ev[e].k, ev[e].mask, lo + ev[e].shot);
            }
        });
        return;
    }
    for (int64_t e = 0; e < ne; ++e) {
        if (e + 2 * kPrefetch < ne) SDIM_WALK_PREFETCH(foff + ev[e + 2 * kPrefetch].k);
        if (e + kPrefetch < ne) {
            const uint32_t* ahead = flip + foff[ev[e + kPrefetch].k];
            SDIM_WALK_PREFETCH(ahead);
            SDIM_WALK_PREFETCH(ahead + 16);
        }
        const uint32_t* fl = flip + foff[ev[e].k];
        const uint32_t mask = ev[e].mask;
        const int64_t row = lo + ev[e].shot;
        const uint32_t n = fl[0];
        for (uint32_t j = 1; j <= n; ++j) sink.flip(row, static_cast<int64_t>(fl[j] >> 5), (mask >> (fl[j] & 31)) & 1);
    }
}

#if SDIM_WALK_X86
SDIM_WALK_TARGET("sse4.1")
inline double floor_sse41(double x) { return _mm_cvtsd_f64(_mm_round_sd(_mm_setzero_pd(), _mm_set_sd(x), _MM_FROUND_TO_NEG_INF)); }
#endif

template <bool Simd>
[[gnu::always_inline]] inline double floor_lane(double x) {
#if SDIM_WALK_X86
    if constexpr (Simd) return floor_sse41(x);
#endif
    return floor_exact(x);
}

// The events a lane has room for at first; it doubles them when a block needs more. Small: a call
// of a few shots then zeroes little.
constexpr int64_t kLaneEvents = 128;

template <int Level, typename Sink>
[[gnu::always_inline]] inline void walk_lanes_body(const GeoTables& g, const LaneBin* bins, int64_t n_bins,
                                                   const uint8_t* meta8, const uint32_t* flip, const uint32_t* foff, const uint32_t* fx,
                                                   const Sink& sink, int64_t shots, int64_t chunk,
                                                   const uint64_t* states, int64_t c_lo, int64_t c_hi) {
    // q > 2: a candidate that fires draws its coefficients after its skip, as Walker::fire does.
    constexpr bool Q = FiresCoefs<Sink>;
    using Ev = std::conditional_t<Q, QLaneEvent, LaneEvent>;
    Lane lanes[kLanes];
    std::unique_ptr<Stream> streams[kLanes];
    int64_t li[kLanes];
    int64_t lnev[kLanes];
    uint64_t lkey[kLanes];
    int64_t lcap[kLanes];
    Ev* lev[kLanes];
    int64_t next_c = c_lo;
    int live = 0;
    // Lanes past the number of blocks stay idle (start leaves them so) and never touch a stream or
    // an event; they point at lane 0's.
    const int busy = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(kLanes, c_hi - c_lo)));
    for (int l = 0; l < kLanes; ++l) {
        li[l] = 0;
        lnev[l] = 0;
        lkey[l] = 0;
        if (l >= busy) {
            lanes[l].st = streams[0].get();
            lcap[l] = lcap[0];
            lev[l] = lev[0];
            continue;
        }
        streams[l].reset(new Stream);
        streams[l]->level = Level;
        streams[l]->min_new = 16;
        lanes[l].st = streams[l].get();
        lcap[l] = kLaneEvents;
        if constexpr (Q) {
            lanes[l].qev.resize(kLaneEvents);
            lev[l] = lanes[l].qev.data();
        } else {
            lanes[l].ev.resize(kLaneEvents);
            lev[l] = lanes[l].ev.data();
        }
    }
    // Starts lane l on block next_c, or leaves it idle (n_shots = 0) when there is none.
    auto start = [&](int l) {
        Lane& L = lanes[l];
        Stream& st = *L.st;
        if (next_c >= c_hi) {
            L.n_shots = 0;
            L.c = -1;
            lkey[l] = 0;
            return;
        }
        const int64_t c = next_c++;
        ++live;
        L.c = c;
        st.i = li[l];
        st.start(states + 4 * c);
        L.lo = c * chunk;
        L.n_shots = std::min(chunk, shots - L.lo);
        for (int64_t b = 0; b < n_bins; ++b) {
            const LaneBin& B = bins[b];
            const int64_t total = B.n_b * L.n_shots;
            L.tot[b] = total;
            st.ensure(g, 1);
            const double skip = skip_from_ln(g, st.ln[st.i], st.buf[st.i], B.lk, B.inv, total);
            ++st.i;
            const int64_t pos = skip < static_cast<double>(total) ? static_cast<int64_t>(skip) : total;
            L.K[b] = static_cast<uint64_t>(pos / B.n_b) << 40 | static_cast<uint64_t>(b) << 32 |
                     static_cast<uint64_t>(pos);
        }
        for (int64_t b = n_bins; b < kLaneBins; ++b) L.K[b] = kKeyNone;
        lkey[l] = min8(L.K);
        li[l] = st.i;
        lnev[l] = 0;
    };
    for (int l = 0; l < kLanes; ++l) start(l);
    while (live > 0) {
        SDIM_WALK_UNROLL(4)
        for (int l = 0; l < kLanes; ++l) {
            Lane& L = lanes[l];
            Stream& st = *L.st;
            uint64_t key = lkey[l];
            if ((key >> 40) >= static_cast<uint64_t>(L.n_shots)) [[unlikely]] {
                if (L.c < 0) continue;
                lane_apply(flip, foff, fx, lev[l], lnev[l], L.lo, sink);
                --live;
                start(l);
                continue;
            }
            int64_t i = li[l];
            int64_t nev = lnev[l];
            if (nev >= lcap[l]) [[unlikely]] {
                if constexpr (Q) {
                    L.qev.resize(2 * L.qev.size());
                    lev[l] = L.qev.data();
                } else {
                    L.ev.resize(2 * L.ev.size());
                    lev[l] = L.ev.data();
                }
                lcap[l] = 2 * lcap[l];
            }
            // A step reads buf[i] and buf[i + coin] (coin <= 1); the coefficients refill themselves.
            if (i + 2 > st.n) [[unlikely]] {
                st.i = i;
                st.refill(g);
                i = st.i;
            }
            const uint64_t s = key >> 40;
            const int64_t b = static_cast<int64_t>((key >> 32) & 255);
            const int64_t pos = static_cast<int64_t>(key & 0xFFFFFFFFull);
            const LaneBin& B = bins[b];
            L.K[b] = kKeyNone;
            const uint64_t others = min8(L.K);
            const int64_t k = B.first + pos - static_cast<int64_t>(s) * B.n_b;
            const uint32_t meta = meta8[k];
            const uint32_t cls = meta >> kMetaShift;
            const int64_t ngen = static_cast<int64_t>(meta & kMetaSlow);
            const bool fires = (st.buf[i] >> 11) < B.thr[cls];
            i += B.coin[cls];
            const int64_t at = i++;
            if constexpr (!Q) {
                const uint32_t mask = static_cast<uint32_t>(st.buf[at]) & ((uint32_t{1} << ngen) - 1);
                lev[l][nev] = {static_cast<uint32_t>(k), mask, static_cast<uint32_t>(s)};
                nev += fires & (mask != 0);
            }
            const int64_t left = L.tot[b] - 1 - pos;
            const double x = st.ln[at] * B.inv;
            const double delta = (x + B.abs_inv) * kMargin;
            const double f = floor_lane<(Level >= kLevelAvx2)>(x);
            int64_t skip;
            if (static_cast<int>(x - f > delta) & static_cast<int>((f + 1.0) - x > delta)) [[likely]] {
                skip = static_cast<int64_t>(std::min(f, 4611686018427387904.0));
            } else {
                const double x2 = skip_from_ln(g, st.ln[at], st.buf[at], B.lk, B.inv, left);
                skip = x2 >= static_cast<double>(left) ? left : static_cast<int64_t>(x2);
            }
            skip = std::min(skip, left);
            if constexpr (Q) {
                if (fires) {
                    // Walker::fire's next_coef: the high then the low half of each number, a value
                    // x * q >> 32 kept when the low 32 bits of x * q are at least thresh.
                    Ev& E = lev[l][nev];
                    E.k = static_cast<uint32_t>(k);
                    E.shot = static_cast<uint32_t>(s);
                    const uint64_t d_u = static_cast<uint64_t>(sink.d);
                    uint64_t any = 0, low = 0;
                    bool has_low = false;
                    for (int64_t gi = 0; gi < ngen; ++gi) {
                        uint64_t prod;
                        while (true) {
                            uint64_t x;
                            if (has_low) {
                                x = low;
                                has_low = false;
                            } else {
                                if (i >= st.n) [[unlikely]] {
                                    st.i = i;
                                    st.refill(g);
                                    i = st.i;
                                }
                                const uint64_t r = st.buf[i++];
                                x = r >> 32;
                                low = r & kLow32;
                                has_low = true;
                            }
                            prod = x * d_u;
                            if ((prod & kLow32) >= sink.thresh) break;
                        }
                        E.a[gi] = static_cast<uint32_t>(prod >> 32);
                        any |= prod >> 32;
                    }
                    for (int64_t gi = ngen; gi < 4; ++gi) E.a[gi] = 0;
                    nev += any != 0;
                }
            }
            const uint64_t np = static_cast<uint64_t>(pos + 1 + skip);
            const uint64_t shot = (np * B.magic) >> B.shift;
            const uint64_t nk = shot << 40 | static_cast<uint64_t>(b) << 32 | np;
            L.K[b] = nk;
            lkey[l] = min_u64(nk, others);
            li[l] = i;
            lnev[l] = nev;
        }
    }
}

template <typename Sink>
SDIM_WALK_ALIGN void walk_lanes_scalar(const GeoTables& g, const LaneBin* bins, int64_t n_bins, const uint8_t* meta8,
                       const uint32_t* flip, const uint32_t* foff, const uint32_t* fx, const Sink& sink, int64_t shots, int64_t chunk,
                       const uint64_t* states, int64_t c_lo, int64_t c_hi) {
    walk_lanes_body<kLevelScalar>(g, bins, n_bins, meta8, flip, foff, fx, sink, shots, chunk, states, c_lo, c_hi);
}

#if SDIM_WALK_X86
template <typename Sink>
SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd,avx512bw,avx2,bmi,bmi2,lzcnt,popcnt,sse4.1") SDIM_WALK_ALIGN
void walk_lanes_avx512(const GeoTables& g, const LaneBin* bins, int64_t n_bins, const uint8_t* meta8,
                       const uint32_t* flip, const uint32_t* foff, const uint32_t* fx, const Sink& sink, int64_t shots, int64_t chunk,
                       const uint64_t* states, int64_t c_lo, int64_t c_hi) {
    walk_lanes_body<kLevelAvx512>(g, bins, n_bins, meta8, flip, foff, fx, sink, shots, chunk, states, c_lo, c_hi);
}

// The scalar lanes with SSE4.1's floor and the AVX2 ln_batch: the same numbers (floor_sse41 is
// floor_exact up to the sign of a zero, which no caller reads).
template <typename Sink>
SDIM_WALK_TARGET("avx2") SDIM_WALK_ALIGN
void walk_lanes_avx2(const GeoTables& g, const LaneBin* bins, int64_t n_bins, const uint8_t* meta8,
                     const uint32_t* flip, const uint32_t* foff, const uint32_t* fx, const Sink& sink, int64_t shots, int64_t chunk,
                     const uint64_t* states, int64_t c_lo, int64_t c_hi) {
    walk_lanes_body<kLevelAvx2>(g, bins, n_bins, meta8, flip, foff, fx, sink, shots, chunk, states, c_lo, c_hi);
}
#endif

// Rows that may hold anything before a walk: arrays without gaps, `det_row` and `obs_row` bytes a row.
struct UsedRows {
    uint8_t *det, *obs;
    int64_t det_row, obs_row;

    void clear(int64_t from, int64_t to) const {
        if (det_row) std::memset(det + from * det_row, 0, static_cast<size_t>((to - from) * det_row));
        if (obs_row) std::memset(obs + from * obs_row, 0, static_cast<size_t>((to - from) * obs_row));
    }
};

// Whether walk_lanes takes the walk of one or two bins without coins (walk_even_avx512 and walk_even_avx2).
constexpr int kEvenLanes = 8;
inline bool walks_even(const Plan& plan, const LaneBin* bins, int64_t n_bins, int64_t chunk, int64_t blocks, int level) {
    return level != kLevelScalar && plan.even && chunk <= 256 && blocks >= kEvenLanes / 2 && !bins[0].coin[0] &&
           !(n_bins == 2 && bins[1].coin[0]);
}

#if SDIM_WALK_X86
// ---- The lanes eight at a time, in the lanes of AVX-512 registers ----
//
// walk_lanes_body with eight blocks stepped together, a block in each 64-bit lane: the keys of bin
// b are a register K[b], a step reads its numbers with gathers, takes the logarithm of the skip's
// number in the step (and of no other number), and draws the next numbers of the blocks eight at a
// time. Each block keeps kRing numbers of its stream, read at ring[(i mod kRing) * kVL + l]: a lane
// draws kGen numbers at a time from h, a multiple of kGen, so a draw fills one half of the ring
// with plain masked stores. An
// event is one word: the mechanism, then its shot (< 256) from bit 32 and its mask (< 2**24) from
// bit 40.
constexpr int64_t kRing = 128;
constexpr int64_t kGen = 64;
constexpr int kVL = 8;

struct alignas(64) VLanes {
    uint64_t K[kLaneBins][kVL];
    uint64_t s[4][kVL];
    int64_t i[kVL];
    int64_t h[kVL];
    int64_t nev[kVL];
    int64_t nsh[kVL];
    int64_t c[kVL];
    uint64_t ring[kVL * kRing];
};

#define SDIM_VL_TARGET SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd,avx512bw,avx512vl,avx2,bmi,bmi2,lzcnt,popcnt")

// kGen more numbers of the stream of each lane in `want`.
SDIM_VL_TARGET
void vl_draw(VLanes& V, __mmask8 want) {
    __m512i s0 = _mm512_load_si512(V.s[0]), s1 = _mm512_load_si512(V.s[1]);
    __m512i s2 = _mm512_load_si512(V.s[2]), s3 = _mm512_load_si512(V.s[3]);
    static_assert(kRing == 2 * kGen);
    const __m512i h = _mm512_load_si512(V.h);
    const __mmask8 hi = _mm512_mask_test_epi64_mask(want, h, _mm512_set1_epi64(kGen));
    const __mmask8 lo = static_cast<__mmask8>(want & ~hi);
    for (int64_t j = 0; j < kGen; ++j) {
        // Rng::next: s1 * 5 and r * 9 as shifts and adds, mod 2**64 all the same.
        const __m512i a = _mm512_rol_epi64(_mm512_add_epi64(_mm512_slli_epi64(s1, 2), s1), 7);
        const __m512i res = _mm512_add_epi64(_mm512_slli_epi64(a, 3), a);
        const __m512i t = _mm512_slli_epi64(s1, 17);
        const __m512i n2 = _mm512_xor_si512(s2, s0);
        const __m512i n3 = _mm512_xor_si512(s3, s1);
        const __m512i n1 = _mm512_xor_si512(s1, n2);
        const __m512i n0 = _mm512_xor_si512(s0, n3);
        s0 = _mm512_mask_mov_epi64(s0, want, n0);
        s1 = _mm512_mask_mov_epi64(s1, want, n1);
        s2 = _mm512_mask_mov_epi64(s2, want, _mm512_xor_si512(n2, t));
        s3 = _mm512_mask_mov_epi64(s3, want, _mm512_rol_epi64(n3, 45));
        _mm512_mask_store_epi64(V.ring + j * kVL, lo, res);
        _mm512_mask_store_epi64(V.ring + (kGen + j) * kVL, hi, res);
    }
    _mm512_store_si512(V.s[0], s0);
    _mm512_store_si512(V.s[1], s1);
    _mm512_store_si512(V.s[2], s2);
    _mm512_store_si512(V.s[3], s3);
    _mm512_store_si512(V.h, _mm512_mask_add_epi64(h, want, h, _mm512_set1_epi64(kGen)));
}

// Out of line: vl_service holds the lanes' state, and inlined here the loop would lack registers. An event is
// its mechanism, then its row past `lo` in ShotBits bits from bit 32, then its mask.
template <int ShotBits, typename Sink>
[[gnu::noinline]] void vl_apply(const uint32_t* flip, const uint32_t* foff, const uint32_t* fx, const uint64_t* ev, int64_t ne,
              int64_t lo, const Sink& sink) {
    constexpr uint64_t kShots = (uint64_t{1} << ShotBits) - 1;
    if (fx != nullptr) {
        with_length(sink, [&]<int Len>() {
            for (int64_t e = 0; e < ne; ++e) {
                if (e + kPrefetch < ne) prefetch_fixed(fx, sink, static_cast<uint32_t>(ev[e + kPrefetch]));
                const uint64_t w = ev[e];
                apply_fixed<Len>(fx, sink, static_cast<uint32_t>(w), static_cast<uint32_t>(w >> (32 + ShotBits)),
                                 lo + static_cast<int64_t>((w >> 32) & kShots));
            }
        });
        return;
    }
    for (int64_t e = 0; e < ne; ++e) {
        if (e + 2 * kPrefetch < ne) SDIM_WALK_PREFETCH(foff + static_cast<uint32_t>(ev[e + 2 * kPrefetch]));
        if (e + kPrefetch < ne) {
            const uint32_t* ahead = flip + foff[static_cast<uint32_t>(ev[e + kPrefetch])];
            SDIM_WALK_PREFETCH(ahead);
            SDIM_WALK_PREFETCH(ahead + 16);
        }
        const uint64_t w = ev[e];
        const uint32_t* fl = flip + foff[static_cast<uint32_t>(w)];
        const uint32_t mask = static_cast<uint32_t>(w >> (32 + ShotBits));
        const int64_t row = lo + static_cast<int64_t>((w >> 32) & kShots);
        const uint32_t n = fl[0];
        for (uint32_t j = 1; j <= n; ++j) sink.flip(row, static_cast<int64_t>(fl[j] >> 5), (mask >> (fl[j] & 31)) & 1);
    }
}

// The tables of the bins, as the lanes read them.
struct VConst {
    __m512i first, nb, magic, shift, thr[4];
    __m512d inv, ainv;
};

// The eight blocks of a group, the state the steps keep in registers.
struct VGroup {
    std::unique_ptr<VLanes> V;
    // The events of lane l from ev[l * evcap], below its count nev[l]: written before they are
    // read, so the buffer is not zeroed.
    std::unique_ptr<uint64_t[]> ev;
    int64_t evcap = 0;
    __mmask8 live = 0;
    __m512i K[kLaneBins];
    __m512i vi, vh, vnev, vnsh, evbase;
};

[[gnu::always_inline]] SDIM_VL_TARGET inline void vl_load(VGroup& G) {
    for (int b = 0; b < kLaneBins; ++b) G.K[b] = _mm512_load_si512(G.V->K[b]);
    G.vi = _mm512_load_si512(G.V->i);
    G.vh = _mm512_load_si512(G.V->h);
    G.vnev = _mm512_load_si512(G.V->nev);
    G.vnsh = _mm512_load_si512(G.V->nsh);
    G.evbase = _mm512_mullo_epi64(_mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7), _mm512_set1_epi64(G.evcap));
}

// Writes the group's blocks that are done to their rows, starts lanes on the next blocks, draws
// numbers for the lanes that are short of them and makes room for events.
template <typename Sink>
[[gnu::noinline]] SDIM_VL_TARGET void vl_service(VGroup& G, __mmask8 act, const GeoTables& g, const LaneBin* bins,
                                                 int64_t n_bins, const uint32_t* flip, const uint32_t* foff, const uint32_t* fx,
                                                 const Sink& sink, int64_t shots, int64_t chunk,
                                                 const uint64_t* states, int64_t& next_c, int64_t c_hi) {
    VLanes& V = *G.V;
    for (int b = 0; b < kLaneBins; ++b) _mm512_store_si512(V.K[b], G.K[b]);
    _mm512_store_si512(V.i, G.vi);
    _mm512_store_si512(V.nev, G.vnev);
    for (int l = 0; l < kVL; ++l) {
        if (act >> l & 1) continue;
        if (G.live >> l & 1) {
            vl_apply<8>(flip, foff, fx, G.ev.get() + l * G.evcap, V.nev[l], V.c[l] * chunk, sink);
            G.live = static_cast<__mmask8>(G.live & ~(1u << l));
            V.nsh[l] = 0;
            V.c[l] = -1;
        }
        if (next_c >= c_hi) continue;
        const int64_t c = next_c++;
        V.c[l] = c;
        V.nsh[l] = std::min(chunk, shots - c * chunk);
        for (int w = 0; w < 4; ++w) V.s[w][l] = states[4 * c + w];
        V.i[l] = V.h[l] = V.nev[l] = 0;
        vl_draw(V, static_cast<__mmask8>(1u << l));
        for (int64_t b = 0; b < n_bins; ++b) {
            const LaneBin& B = bins[b];
            const int64_t total = B.n_b * V.nsh[l];
            const uint64_t r = V.ring[(V.i[l]++ & (kRing - 1)) * kVL + l];
            const double skip = skip_from_ln(g, ln_fast(g, unit_n(r)), r, B.lk, B.inv, total);
            const int64_t pos = skip < static_cast<double>(total) ? static_cast<int64_t>(skip) : total;
            V.K[b][l] = static_cast<uint64_t>(pos / B.n_b) << 40 | static_cast<uint64_t>(b) << 32 |
                        static_cast<uint64_t>(pos);
        }
        G.live = static_cast<__mmask8>(G.live | (1u << l));
    }
    __mmask8 low = 0, room = 0;
    for (int l = 0; l < kVL; ++l) {
        if (!(G.live >> l & 1)) continue;
        const int64_t avail = V.h[l] - V.i[l];
        if (avail < 34) low = static_cast<__mmask8>(low | (1u << l));
        if (avail <= kRing - kGen) room = static_cast<__mmask8>(room | (1u << l));
    }
    if (low) vl_draw(V, room);
    int64_t most = 0;
    for (int l = 0; l < kVL; ++l) most = std::max(most, V.nev[l]);
    if (most >= G.evcap) {
        const int64_t cap2 = 2 * G.evcap;
        std::unique_ptr<uint64_t[]> ev2(new uint64_t[static_cast<size_t>(kVL * cap2)]);
        for (int l = 0; l < kVL; ++l)
            std::memcpy(ev2.get() + l * cap2, G.ev.get() + l * G.evcap, sizeof(uint64_t) * V.nev[l]);
        G.ev.swap(ev2);
        G.evcap = cap2;
    }
    vl_load(G);
}

// One candidate of each lane of the group, or false (and nothing done) when the group needs
// vl_service first.
[[gnu::always_inline]] SDIM_VL_TARGET inline bool vl_step(VGroup& G, const VConst& C, const GeoTables& g,
                                                         const LaneBin* bins, const uint8_t* meta8, bool more,
                                                         __mmask8& act_out) {
    const __m512i one = _mm512_set1_epi64(1);
    const __m512i rm = _mm512_set1_epi64(kRing - 1);
    const __m512i base = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i b255 = _mm512_set1_epi64(255);
    const __m512i key = _mm512_min_epu64(
        _mm512_min_epu64(_mm512_min_epu64(G.K[0], G.K[1]), _mm512_min_epu64(G.K[2], G.K[3])),
        _mm512_min_epu64(_mm512_min_epu64(G.K[4], G.K[5]), _mm512_min_epu64(G.K[6], G.K[7])));
    const __m512i shot = _mm512_srli_epi64(key, 40);
    const __mmask8 act = _mm512_cmplt_epu64_mask(shot, G.vnsh);
    const __mmask8 need = _mm512_mask_cmplt_epi64_mask(act, _mm512_sub_epi64(G.vh, G.vi), _mm512_set1_epi64(34));
    const __mmask8 full = _mm512_mask_cmpge_epi64_mask(act, G.vnev, _mm512_set1_epi64(G.evcap));
    act_out = act;
    if (act != G.live || need != 0 || full != 0 || (G.live != 0xFF && more)) [[unlikely]] return false;
    const __m512i b = _mm512_and_si512(_mm512_srli_epi64(key, 32), b255);
    const __m512i pos = _mm512_and_si512(key, _mm512_set1_epi64(static_cast<int64_t>(kLow32)));
    const __m512i nb = _mm512_permutexvar_epi64(b, C.nb);
    const __m512i k = _mm512_sub_epi64(_mm512_add_epi64(_mm512_permutexvar_epi64(b, C.first), pos),
                                       _mm512_mul_epu32(shot, nb));
    const __m256i m32 = _mm512_mask_i64gather_epi32(_mm256_setzero_si256(), act, k, meta8, 1);
    // The coin's number and the next, read before the coin is known: the skip's number is the
    // second when there is a coin, else the first.
    const __m512i g0 = _mm512_mask_i64gather_epi64(_mm512_setzero_si512(), act,
                                                   _mm512_add_epi64(base, _mm512_slli_epi64(_mm512_and_si512(G.vi, rm), 3)), G.V->ring, 8);
    const __m512i g1 = _mm512_mask_i64gather_epi64(
        _mm512_setzero_si512(), act, _mm512_add_epi64(base, _mm512_slli_epi64(_mm512_and_si512(_mm512_add_epi64(G.vi, one), rm), 3)),
        G.V->ring, 8);
    const __m512i meta = _mm512_and_si512(_mm512_cvtepu32_epi64(m32), b255);
    const __m512i ngen = _mm512_and_si512(meta, _mm512_set1_epi64(63));
    const __m512i cls = _mm512_srli_epi64(meta, 6);
    const __m512i ti = _mm512_add_epi64(_mm512_slli_epi64(cls, 3), b);
    const __m512i tlo = _mm512_permutex2var_epi64(C.thr[0], ti, C.thr[1]);
    const __m512i thi = _mm512_permutex2var_epi64(C.thr[2], ti, C.thr[3]);
    const __m512i tc = _mm512_mask_mov_epi64(tlo, _mm512_cmpge_epu64_mask(cls, _mm512_set1_epi64(2)), thi);
    const __mmask8 cm = _mm512_mask_test_epi64_mask(act, tc, _mm512_set1_epi64(int64_t{1} << 60));
    const __mmask8 fires = static_cast<__mmask8>(
        (act & ~cm) | _mm512_mask_cmplt_epu64_mask(cm, _mm512_srli_epi64(g0, 11),
                                                    _mm512_and_si512(tc, _mm512_set1_epi64((int64_t{1} << 54) - 1))));
    const __m512i u = _mm512_mask_mov_epi64(g0, cm, g1);
    const __m512i msk = _mm512_and_si512(u, _mm512_sub_epi64(_mm512_sllv_epi64(one, ngen), one));
    const __mmask8 em = _mm512_mask_test_epi64_mask(fires, msk, msk);
    const __m512i e = _mm512_or_si512(_mm512_or_si512(k, _mm512_slli_epi64(shot, 32)), _mm512_slli_epi64(msk, 40));
    _mm512_mask_i64scatter_epi64(G.ev.get(), em, _mm512_add_epi64(G.evbase, G.vnev), e, 8);
    G.vnev = _mm512_mask_add_epi64(G.vnev, em, G.vnev, one);
    G.vi = _mm512_mask_add_epi64(G.vi, act, G.vi, _mm512_add_epi64(_mm512_maskz_mov_epi64(cm, one), one));
    const __m512d ln = ln_avx512(g, u);
    const __m512d x = _mm512_mul_pd(ln, _mm512_permutexvar_pd(b, C.inv));
    const __m512d delta = _mm512_mul_pd(_mm512_add_pd(x, _mm512_permutexvar_pd(b, C.ainv)), _mm512_set1_pd(kMargin));
    const __m512d f = _mm512_roundscale_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __mmask8 ok = _mm512_cmp_pd_mask(_mm512_sub_pd(x, f), delta, _CMP_GT_OQ) &
                        _mm512_cmp_pd_mask(_mm512_sub_pd(_mm512_add_pd(f, _mm512_set1_pd(1.0)), x), delta, _CMP_GT_OQ);
    __m512i sk = _mm512_cvttpd_epi64(_mm512_min_pd(f, _mm512_set1_pd(4611686018427387904.0)));
    const __m512i left = _mm512_sub_epi64(_mm512_sub_epi64(_mm512_mul_epu32(nb, G.vnsh), one), pos);
    const __mmask8 bad = static_cast<__mmask8>(act & ~ok);
    if (bad) [[unlikely]] {
        alignas(64) double a_ln[kVL];
        alignas(64) uint64_t a_u[kVL];
        alignas(64) int64_t a_left[kVL], a_b[kVL], a_sk[kVL];
        _mm512_store_pd(a_ln, ln);
        _mm512_store_si512(a_u, u);
        _mm512_store_si512(a_left, left);
        _mm512_store_si512(a_b, b);
        _mm512_store_si512(a_sk, sk);
        for (int l = 0; l < kVL; ++l) {
            if (!(bad >> l & 1)) continue;
            const LaneBin& B = bins[a_b[l]];
            const double x2 = skip_from_ln(g, a_ln[l], a_u[l], B.lk, B.inv, a_left[l]);
            a_sk[l] = x2 >= static_cast<double>(a_left[l]) ? a_left[l] : static_cast<int64_t>(x2);
        }
        sk = _mm512_load_si512(a_sk);
    }
    sk = _mm512_min_epi64(sk, left);
    const __m512i np = _mm512_add_epi64(_mm512_add_epi64(pos, one), sk);
    const __m512i ns = _mm512_srlv_epi64(_mm512_mul_epu32(np, _mm512_permutexvar_epi64(b, C.magic)),
                                         _mm512_permutexvar_epi64(b, C.shift));
    const __m512i nk = _mm512_or_si512(_mm512_or_si512(_mm512_slli_epi64(ns, 40), _mm512_slli_epi64(b, 32)), np);
    for (int bb = 0; bb < kLaneBins; ++bb)
        G.K[bb] = _mm512_mask_mov_epi64(G.K[bb], _mm512_mask_cmpeq_epi64_mask(act, b, _mm512_set1_epi64(bb)), nk);
    return true;
}

constexpr int kGroups = 4;

template <typename Sink>
SDIM_VL_TARGET void walk_vlanes_avx512(const GeoTables& g, const LaneBin* bins, int64_t n_bins, const uint8_t* meta8,
                                       const uint32_t* flip, const uint32_t* foff, const uint32_t* fx, const Sink& sink, int64_t shots,
                                       int64_t chunk, const uint64_t* states, int64_t c_lo, int64_t c_hi) {
    alignas(64) int64_t t_first[8] = {}, t_nb[8] = {}, t_magic[8] = {}, t_shift[8] = {};
    alignas(64) double t_inv[8] = {}, t_ainv[8] = {};
    alignas(64) uint64_t t_thr[4][kLaneBins] = {};
    for (int64_t b = 0; b < n_bins; ++b) {
        t_first[b] = bins[b].first;
        t_nb[b] = bins[b].n_b;
        t_magic[b] = static_cast<int64_t>(bins[b].magic);
        t_shift[b] = bins[b].shift;
        t_inv[b] = bins[b].inv;
        t_ainv[b] = bins[b].abs_inv;
        for (int c = 0; c < 4; ++c) t_thr[c][b] = bins[b].thr[c] | static_cast<uint64_t>(bins[b].coin[c]) << 60;
    }
    VConst C;
    C.first = _mm512_load_si512(t_first);
    C.nb = _mm512_load_si512(t_nb);
    C.magic = _mm512_load_si512(t_magic);
    C.shift = _mm512_load_si512(t_shift);
    C.inv = _mm512_load_pd(t_inv);
    C.ainv = _mm512_load_pd(t_ainv);
    for (int c = 0; c < 4; ++c) C.thr[c] = _mm512_load_si512(t_thr[c]);
    // Fewer groups when there are few blocks.
    const int n_groups = static_cast<int>(std::min<int64_t>(kGroups, (c_hi - c_lo + kVL - 1) / kVL));
    VGroup grp[kGroups];
    for (int gi = 0; gi < n_groups; ++gi) {
        VGroup& G = grp[gi];
        G.V.reset(new VLanes);
        std::memset(G.V.get(), 0, sizeof(VLanes));
        for (int b = 0; b < kLaneBins; ++b)
            for (int l = 0; l < kVL; ++l) G.V->K[b][l] = kKeyNone;
        for (int l = 0; l < kVL; ++l) G.V->c[l] = -1;
        G.evcap = 1024;
        G.ev.reset(new uint64_t[static_cast<size_t>(kVL * G.evcap)]);
        vl_load(G);
    }
    int64_t next_c = c_lo;
    for (;;) {
        bool any = false;
        for (int gi = 0; gi < n_groups; ++gi) {
            VGroup& G = grp[gi];
            __mmask8 act;
            if (!vl_step(G, C, g, bins, meta8, next_c < c_hi, act))
                vl_service(G, act, g, bins, n_bins, flip, foff, fx, sink, shots, chunk, states, next_c, c_hi);
            any |= G.live != 0;
        }
        if (!any && next_c >= c_hi) break;
    }
}

// ---- One or two bins without coins ----
//
// When the mechanisms of a bin all have its largest probability, a candidate takes one number of the stream: its
// low bits are the coefficients and the skip to the bin's next candidate depends on it alone. The skips of a
// whole buffer are then known before the walk, and eight blocks advance together, a number of each a step. A
// block that is done stays where it is until all eight are.
constexpr int kEvenSteps = 32;     // the numbers of a block in a buffer
constexpr int kEvenShotBits = 11;  // of an event's row: 8 blocks of at most 256 shots

struct EvenJob {
    const GeoTables& g;
    const LaneBin* bins;
    const uint8_t* meta8;
    int64_t shots, chunk;
    const uint64_t* states;
    int64_t c_lo, c_hi;
    void (*apply)(const void*, const uint64_t*, int64_t, int64_t);  // vl_apply<kEvenShotBits>
    const void* to;
    const UsedRows* used;  // null when the rows are zero
};

struct alignas(64) EvenState {
    static constexpr int kSize = kEvenLanes * kEvenSteps;
    uint64_t s[4][kEvenLanes];
    int64_t pos[2][kEvenLanes], shot[2][kEvenLanes], last[2][kEvenLanes];  // last: of the bin's positions
    int64_t n_shots[kEvenLanes], row[kEvenLanes], cleared[kEvenLanes];
    uint64_t buf[kSize];
    double ln[kSize];
    // The skips of the bins, -1 where the logarithm alone does not decide one. With AVX2 bin 1 has the high half.
    union {
        int32_t skip[2][kSize];
        uint64_t pair[kSize];
    };
    uint64_t ev[kSize + kEvenLanes];

    void start(const EvenJob& job, int n_bins, int64_t c) {
        for (int l = 0; l < kEvenLanes; ++l) {
            const bool used = c + l < job.c_hi;
            n_shots[l] = used ? std::min(job.chunk, job.shots - (c + l) * job.chunk) : 0;
            row[l] = l * job.chunk;
            cleared[l] = 0;
            for (int w = 0; w < 4; ++w) s[w][l] = used ? job.states[4 * (c + l) + w] : 0;
            for (int b = 0; b < 2; ++b) {
                pos[b][l] = shot[b][l] = 0;
                last[b][l] = b < n_bins ? job.bins[b].n_b * n_shots[l] - 1 : -1;
            }
        }
    }

    // The exact skip of bin b with number `at` of the buffer, when `left` positions are left.
    int64_t exact(const EvenJob& job, int64_t b, int at, int64_t left) const {
        const double x = skip_from_ln(job.g, ln[at], buf[at], job.bins[b].lk, job.bins[b].inv, left);
        return x >= static_cast<double>(left) ? left : static_cast<int64_t>(x);
    }

    // The first candidate of every bin, from the first numbers of the buffer.
    void first(const EvenJob& job, int n_bins) {
        for (int b = 0; b < n_bins; ++b) {
            for (int l = 0; l < kEvenLanes; ++l) {
                if (!n_shots[l]) continue;
                pos[b][l] = exact(job, b, b * kEvenLanes + l, last[b][l] + 1);
                shot[b][l] = pos[b][l] / job.bins[b].n_b;
            }
        }
    }

    // Clears the rows that the events so far can reach, when the next shot of each block is `next`. Rows are cleared
    // just before they are written. A step reaches few shots, so narrow rows are cleared some at a time.
    void clear(const EvenJob& job, int64_t c, const int64_t* next) {
        if (!job.used) return;
        for (int l = 0; l < kEvenLanes; ++l) {
            if (next[l] < cleared[l] || cleared[l] == n_shots[l]) continue;
            const int64_t ahead = 1 + 2048 / (1 + job.used->det_row);
            const int64_t to = std::min(next[l] + ahead, n_shots[l]), first = (c + l) * job.chunk;
            job.used->clear(first + cleared[l], first + to);
            cleared[l] = to;
        }
    }

    bool live(int n_bins) const {
        for (int l = 0; l < kEvenLanes; ++l)
            if (shot[0][l] < n_shots[l] || (n_bins == 2 && shot[1][l] < n_shots[l])) return true;
        return false;
    }
};

// The numbers of a buffer, their logarithms and the skips of the bins.
SDIM_VL_TARGET inline void even_draw_avx512(const EvenJob& job, EvenState& S, int n_bins) {
    __m512i s0 = _mm512_load_si512(S.s[0]), s1 = _mm512_load_si512(S.s[1]);
    __m512i s2 = _mm512_load_si512(S.s[2]), s3 = _mm512_load_si512(S.s[3]);
    const __m512d inv0 = _mm512_set1_pd(job.bins[0].inv), abs0 = _mm512_set1_pd(job.bins[0].abs_inv);
    const __m512d inv1 = _mm512_set1_pd(job.bins[n_bins - 1].inv), abs1 = _mm512_set1_pd(job.bins[n_bins - 1].abs_inv);
    const auto skips = [](__m512d ln, __m512d inv, __m512d abs_inv) SDIM_VL_TARGET {
        const __m512d x = _mm512_mul_pd(ln, inv);
        const __m512d delta = _mm512_mul_pd(_mm512_add_pd(x, abs_inv), _mm512_set1_pd(kMargin));
        const __m512d f = _mm512_roundscale_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        const __mmask8 sure = _mm512_cmp_pd_mask(_mm512_sub_pd(x, f), delta, _CMP_GT_OQ) &
                              _mm512_cmp_pd_mask(_mm512_sub_pd(_mm512_add_pd(f, _mm512_set1_pd(1.0)), x), delta, _CMP_GT_OQ);
        // A bin has fewer than 2**30 positions (lane_bins).
        return _mm512_mask_cvttpd_epi32(_mm256_set1_epi32(-1), sure, _mm512_min_pd(f, _mm512_set1_pd(1073741824.0)));
    };
    for (int j = 0; j < EvenState::kSize; j += kEvenLanes) {
        const __m512i a = _mm512_rol_epi64(_mm512_add_epi64(_mm512_slli_epi64(s1, 2), s1), 7);
        const __m512i r = _mm512_add_epi64(_mm512_slli_epi64(a, 3), a);
        const __m512i t = _mm512_slli_epi64(s1, 17);
        s2 = _mm512_xor_si512(s2, s0);
        s3 = _mm512_xor_si512(s3, s1);
        s1 = _mm512_xor_si512(s1, s2);
        s0 = _mm512_xor_si512(s0, s3);
        s2 = _mm512_xor_si512(s2, t);
        s3 = _mm512_rol_epi64(s3, 45);
        const __m512d ln = ln_avx512(job.g, r);
        _mm512_store_si512(S.buf + j, r);
        _mm512_store_pd(S.ln + j, ln);
        _mm256_store_si256(reinterpret_cast<__m256i*>(S.skip[0] + j), skips(ln, inv0, abs0));
        if (n_bins == 2) _mm256_store_si256(reinterpret_cast<__m256i*>(S.skip[1] + j), skips(ln, inv1, abs1));
    }
    _mm512_store_si512(S.s[0], s0);
    _mm512_store_si512(S.s[1], s1);
    _mm512_store_si512(S.s[2], s2);
    _mm512_store_si512(S.s[3], s3);
}

SDIM_WALK_TARGET("avx2") inline void even_draw_avx2(const EvenJob& job, EvenState& S, int n_bins) {
    const auto at = [](auto* p) SDIM_WALK_TARGET("avx2") { return reinterpret_cast<__m256i*>(p); };
    for (int h = 0; h < kEvenLanes; h += 4) {
        __m256i s0 = _mm256_load_si256(at(S.s[0] + h)), s1 = _mm256_load_si256(at(S.s[1] + h));
        __m256i s2 = _mm256_load_si256(at(S.s[2] + h)), s3 = _mm256_load_si256(at(S.s[3] + h));
        for (int j = h; j < EvenState::kSize; j += kEvenLanes) {
            const __m256i five = _mm256_add_epi64(_mm256_slli_epi64(s1, 2), s1);
            const __m256i a = _mm256_or_si256(_mm256_slli_epi64(five, 7), _mm256_srli_epi64(five, 57));
            _mm256_store_si256(at(S.buf + j), _mm256_add_epi64(_mm256_slli_epi64(a, 3), a));
            const __m256i t = _mm256_slli_epi64(s1, 17);
            s2 = _mm256_xor_si256(s2, s0);
            s3 = _mm256_xor_si256(s3, s1);
            s1 = _mm256_xor_si256(s1, s2);
            s0 = _mm256_xor_si256(s0, s3);
            s2 = _mm256_xor_si256(s2, t);
            s3 = _mm256_or_si256(_mm256_slli_epi64(s3, 45), _mm256_srli_epi64(s3, 19));
        }
        _mm256_store_si256(at(S.s[0] + h), s0);
        _mm256_store_si256(at(S.s[1] + h), s1);
        _mm256_store_si256(at(S.s[2] + h), s2);
        _mm256_store_si256(at(S.s[3] + h), s3);
    }
    ln_batch_avx2(job.g, S.buf, S.ln, EvenState::kSize);
    // A skip is sure when x - D and x + D have the same floor, with D above the margin of every x a bin can use
    // (it has fewer than 2**30 positions). 2**52 + (y - 0.5) has the floor of y in its low bits, for y not near an
    // integer.
    const auto all = [](double v) SDIM_WALK_TARGET("avx2") { return _mm256_set1_pd(v); };
    const auto skips = [&](__m256d ln, __m256d inv, __m256d below, __m256d above) SDIM_WALK_TARGET("avx2") {
        const __m256d x = _mm256_min_pd(_mm256_mul_pd(ln, inv), all(1073741824.5));
        const __m256i v = _mm256_castpd_si256(_mm256_add_pd(_mm256_sub_pd(x, below), all(0x1p52)));
        const __m256i w = _mm256_castpd_si256(_mm256_add_pd(_mm256_sub_pd(x, above), all(0x1p52)));
        return _mm256_or_si256(v, _mm256_xor_si256(_mm256_cmpeq_epi64(v, w), _mm256_set1_epi64x(-1)));
    };
    const auto wide = [](const LaneBin& B) { return (0x1p31 + 2 * B.abs_inv) * kMargin; };
    const LaneBin &B0 = job.bins[0], &B1 = job.bins[n_bins - 1];
    const __m256d inv0 = all(B0.inv), below0 = all(0.5 + wide(B0)), above0 = all(0.5 - wide(B0));
    const __m256d inv1 = all(B1.inv), below1 = all(0.5 + wide(B1)), above1 = all(0.5 - wide(B1));
    for (int j = 0; j < EvenState::kSize; j += 4) {
        const __m256d ln = _mm256_load_pd(S.ln + j);
        __m256i v = skips(ln, inv0, below0, above0);
        if (n_bins == 2) v = _mm256_blend_epi32(v, _mm256_slli_epi64(skips(ln, inv1, below1, above1), 32), 0xAA);
        _mm256_store_si256(at(S.pair + j), v);
    }
}

template <int Bins, bool Same>
SDIM_VL_TARGET SDIM_WALK_ALIGN void walk_even_avx512(const EvenJob& job) {
    const auto state = std::make_unique_for_overwrite<EvenState>();
    EvenState& S = *state;
    const LaneBin &B0 = job.bins[0], &B1 = job.bins[Bins - 1];
    const auto both = [](int64_t v) SDIM_VL_TARGET { return _mm512_set1_epi64(v); };
    const __m512i one = both(1), first0 = both(B0.first), first1 = both(B1.first), nb0 = both(B0.n_b), nb1 = both(B1.n_b);
    const __m512i magic0 = both(static_cast<int64_t>(B0.magic)), magic1 = both(static_cast<int64_t>(B1.magic));
    const __m512i shift0 = both(B0.shift), shift1 = both(B1.shift);
    const __m512i all = both((int64_t{1} << (job.meta8[0] & kMetaSlow)) - 1);
    for (int64_t c = job.c_lo; c < job.c_hi; c += kEvenLanes) {
        S.start(job, Bins, c);
        even_draw_avx512(job, S, Bins);
        S.first(job, Bins);
        const __m512i n_shots = _mm512_load_si512(S.n_shots), row = _mm512_load_si512(S.row);
        const __m512i last0 = _mm512_load_si512(S.last[0]), last1 = _mm512_load_si512(S.last[Bins - 1]);
        for (int from = Bins; S.live(Bins); from = 0) {
            if (!from) even_draw_avx512(job, S, Bins);
            __m512i p0 = _mm512_load_si512(S.pos[0]), p1 = _mm512_load_si512(S.pos[1]);
            __m512i s0 = _mm512_load_si512(S.shot[0]), s1 = _mm512_load_si512(S.shot[1]);
            int64_t ne = 0;
            for (int j = from * kEvenLanes; j < EvenState::kSize; j += kEvenLanes) {
                const __mmask8 second = Bins == 2 ? _mm512_cmplt_epi64_mask(s1, s0) : __mmask8{0};
                const auto pick = [second](__m512i a, __m512i b) SDIM_VL_TARGET {
                    return Bins == 2 ? _mm512_mask_mov_epi64(a, second, b) : a;
                };
                const __m512i pos = pick(p0, p1), shot = pick(s0, s1), n_b = pick(nb0, nb1);
                const __mmask8 act = _mm512_cmplt_epi64_mask(shot, n_shots);
                const __m512i k = _mm512_sub_epi64(_mm512_add_epi64(pick(first0, first1), pos), _mm512_mul_epu32(shot, n_b));
                __m512i mask = all;
                if constexpr (!Same) {
                    const __m256i meta = _mm512_mask_i64gather_epi32(_mm256_setzero_si256(), act, k, job.meta8, 1);
                    const __m512i gens = _mm512_and_si512(_mm512_cvtepu32_epi64(meta), _mm512_set1_epi64(kMetaSlow));
                    mask = _mm512_sub_epi64(_mm512_sllv_epi64(one, gens), one);
                }
                mask = _mm512_and_si512(mask, _mm512_load_si512(S.buf + j));
                const __mmask8 fires = _mm512_mask_test_epi64_mask(act, mask, mask);
                const __m512i e = _mm512_or_si512(_mm512_or_si512(k, _mm512_slli_epi64(_mm512_add_epi64(row, shot), 32)),
                                                  _mm512_slli_epi64(mask, 32 + kEvenShotBits));
                _mm512_storeu_si512(S.ev + ne, _mm512_maskz_compress_epi64(fires, e));
                ne += std::popcount(static_cast<unsigned>(fires));
                __m512i skip = _mm512_cvtepi32_epi64(_mm256_load_si256(reinterpret_cast<const __m256i*>(S.skip[0] + j)));
                if constexpr (Bins == 2)
                    skip = _mm512_mask_cvtepi32_epi64(skip, second,
                                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(S.skip[1] + j)));
                const __m512i left = _mm512_sub_epi64(pick(last0, last1), pos);
                if (unsigned bad = _mm512_movepi64_mask(skip) & act) [[unlikely]] {
                    alignas(64) int64_t v[8], most[8];
                    _mm512_store_si512(v, skip);
                    _mm512_store_si512(most, left);
                    for (; bad; bad &= bad - 1) {
                        const int l = std::countr_zero(bad);
                        v[l] = S.exact(job, (second >> l) & 1, j + l, most[l]);
                    }
                    skip = _mm512_load_si512(v);
                }
                // A block that is done has left = -1 and keeps its position.
                const __m512i np = _mm512_add_epi64(_mm512_add_epi64(pos, one), _mm512_min_epi64(skip, left));
                const __m512i ns = _mm512_srlv_epi64(_mm512_mul_epu32(np, pick(magic0, magic1)), pick(shift0, shift1));
                if constexpr (Bins == 2) {
                    p1 = _mm512_mask_mov_epi64(p1, second, np);
                    s1 = _mm512_mask_mov_epi64(s1, second, ns);
                    p0 = _mm512_mask_mov_epi64(np, second, p0);
                    s0 = _mm512_mask_mov_epi64(ns, second, s0);
                } else {
                    p0 = np;
                    s0 = ns;
                }
            }
            _mm512_store_si512(S.pos[0], p0);
            _mm512_store_si512(S.pos[1], p1);
            _mm512_store_si512(S.shot[0], s0);
            _mm512_store_si512(S.shot[1], s1);
            alignas(64) int64_t next[8];
            _mm512_store_si512(next, Bins == 2 ? _mm512_min_epi64(s0, s1) : s0);
            S.clear(job, c, next);
            job.apply(job.to, S.ev, ne, c * job.chunk);
        }
        S.clear(job, c, S.n_shots);  // blocks without a candidate
    }
}

// The order that moves the 64-bit lanes of a mask to the front, as 32-bit lanes.
struct FrontOrders {
    alignas(32) int32_t at[16][8]{};
    constexpr FrontOrders() {
        for (int m = 0; m < 16; ++m) {
            int n = 0;
            for (int l = 0; l < 4; ++l) {
                if (!((m >> l) & 1)) continue;
                at[m][n++] = 2 * l;
                at[m][n++] = 2 * l + 1;
            }
        }
    }
};
constexpr FrontOrders kFrontOrders;

template <int Bins, bool Same>
SDIM_WALK_TARGET("avx2,popcnt") SDIM_WALK_ALIGN void walk_even_avx2(const EvenJob& job) {
    const auto state = std::make_unique_for_overwrite<EvenState>();
    EvenState& S = *state;
    const LaneBin &B0 = job.bins[0], &B1 = job.bins[Bins - 1];
    const auto all4 = [](int64_t v) SDIM_WALK_TARGET("avx2") { return _mm256_set1_epi64x(v); };
    const auto load = [](const void* p) SDIM_WALK_TARGET("avx2") { return _mm256_load_si256(static_cast<const __m256i*>(p)); };
    // A number of each bin, and the one of the bin whose index is bit 1 of `which`.
    const auto of_bins = [](int64_t a, int64_t b) SDIM_WALK_TARGET("avx2") {
        return _mm256_castsi256_pd(_mm256_setr_epi64x(a, b, a, b));
    };
    const auto pick = [](__m256d of, __m256i which) SDIM_WALK_TARGET("avx2") {
        return _mm256_castpd_si256(Bins == 2 ? _mm256_permutevar_pd(of, which) : of);
    };
    const __m256d first = of_bins(B0.first, B1.first), n_b = of_bins(B0.n_b, B1.n_b), shift = of_bins(B0.shift, B1.shift);
    const __m256d magic = of_bins(static_cast<int64_t>(B0.magic), static_cast<int64_t>(B1.magic));
    const __m256i one = all4(1), zero = _mm256_setzero_si256(), bin_bit = all4(int64_t{1} << 32);
    const __m256i all = all4((int64_t{1} << (job.meta8[0] & kMetaSlow)) - 1);
    for (int64_t c = job.c_lo; c < job.c_hi; c += kEvenLanes) {
        S.start(job, Bins, c);
        even_draw_avx2(job, S, Bins);
        S.first(job, Bins);
        // The next candidates of a block, one per bin in no order: shot << 40 | bin << 32 | position. `pos` holds them
        // between buffers.
        alignas(32) int64_t(&key)[2][kEvenLanes] = S.pos;
        for (int l = 0; l < kEvenLanes; ++l)
            for (int b = 0; b < 2; ++b) key[b][l] |= S.shot[b][l] << 40 | static_cast<int64_t>(b) << 32;
        for (int from = Bins;; from = 0) {
            __m256i A[2] = {load(key[0]), load(key[0] + 4)}, B[2] = {load(key[1]), load(key[1] + 4)};
            __m256i busy = zero;
            for (int h = 0; h < 2; ++h) {
                const __m256i n_shots = load(S.n_shots + 4 * h);
                busy = _mm256_or_si256(busy, _mm256_cmpgt_epi64(n_shots, _mm256_srli_epi64(A[h], 40)));
                if (Bins == 2) busy = _mm256_or_si256(busy, _mm256_cmpgt_epi64(n_shots, _mm256_srli_epi64(B[h], 40)));
            }
            if (_mm256_testz_si256(busy, busy)) break;
            if (!from) even_draw_avx2(job, S, Bins);
            int64_t ne = 0;
            for (int j = from * kEvenLanes; j < EvenState::kSize; j += kEvenLanes) {
                SDIM_WALK_UNROLL(2)
                for (int h = 0; h < 2; ++h) {
                    const int at = j + 4 * h;
                    __m256i now = A[h];
                    if constexpr (Bins == 2) {
                        // The lesser of the two, and the other one stays.
                        const __m256i swap = _mm256_and_si256(_mm256_xor_si256(A[h], B[h]), _mm256_cmpgt_epi64(A[h], B[h]));
                        now = _mm256_xor_si256(A[h], swap);
                        B[h] = _mm256_xor_si256(B[h], swap);
                    }
                    const __m256i which = _mm256_srli_epi64(now, 31), shot = _mm256_srli_epi64(now, 40);
                    const __m256i pos = _mm256_blend_epi32(now, zero, 0xAA);
                    const __m256i n_shots = load(S.n_shots + 4 * h), size = pick(n_b, which);
                    const __m256i act = _mm256_cmpgt_epi64(n_shots, shot);
                    const __m256i k = _mm256_sub_epi64(_mm256_add_epi64(pick(first, which), pos), _mm256_mul_epu32(shot, size));
                    __m256i mask = all;
                    if constexpr (!Same) {
                        const __m128i meta = _mm256_mask_i64gather_epi32(
                            _mm_setzero_si128(), reinterpret_cast<const int*>(job.meta8), k,
                            _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(act, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6))), 1);
                        const __m256i gens = _mm256_and_si256(_mm256_cvtepu32_epi64(meta), all4(kMetaSlow));
                        mask = _mm256_sub_epi64(_mm256_sllv_epi64(one, gens), one);
                    }
                    mask = _mm256_and_si256(mask, load(S.buf + at));
                    const __m256i silent = _mm256_cmpeq_epi64(mask, zero);
                    const unsigned fires = static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_andnot_si256(silent, act))));
                    const __m256i rows = _mm256_add_epi64(load(S.row + 4 * h), shot);
                    const __m256i e = _mm256_or_si256(_mm256_or_si256(k, _mm256_slli_epi64(rows, 32)),
                                                      _mm256_slli_epi64(mask, 32 + kEvenShotBits));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(S.ev + ne),
                                        _mm256_permutevar8x32_epi32(e, load(kFrontOrders.at[fires])));
                    ne += std::popcount(fires);
                    // From here the low halves alone count. The skip of the bin moves to the low half.
                    __m256i skip = load(S.pair + at);
                    if constexpr (Bins == 2)
                        skip = _mm256_srlv_epi64(skip, _mm256_and_si256(_mm256_srli_epi64(now, 27), all4(32)));
                    // A block that is done has left = -1 and keeps its position.
                    const __m256i after = _mm256_add_epi64(pos, one);
                    const __m256i left = _mm256_sub_epi64(_mm256_mul_epu32(n_shots, size), after);
                    if (unsigned bad = static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_and_si256(_mm256_slli_epi64(skip, 32), act)))))
                        [[unlikely]] {
                        alignas(32) int64_t v[4], most[4], bin[4];
                        _mm256_store_si256(reinterpret_cast<__m256i*>(v), skip);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(most), left);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(bin), _mm256_srli_epi64(now, 32));
                        for (; bad; bad &= bad - 1) {
                            const int l = std::countr_zero(bad);
                            v[l] = S.exact(job, bin[l] & 1, at + l, most[l]);
                        }
                        skip = load(v);
                    }
                    const __m256i np = _mm256_blend_epi32(_mm256_add_epi32(after, _mm256_min_epi32(skip, left)), zero, 0xAA);
                    const __m256i ns = _mm256_srlv_epi64(_mm256_mul_epu32(np, pick(magic, which)), pick(shift, which));
                    A[h] = _mm256_or_si256(_mm256_or_si256(_mm256_slli_epi64(ns, 40), np), _mm256_and_si256(now, bin_bit));
                }
            }
            for (int h = 0; h < 2; ++h) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(key[0] + 4 * h), A[h]);
                _mm256_store_si256(reinterpret_cast<__m256i*>(key[1] + 4 * h), B[h]);
            }
            alignas(32) int64_t next[kEvenLanes];
            for (int l = 0; l < kEvenLanes; ++l) next[l] = (Bins == 2 ? std::min(key[0][l], key[1][l]) : key[0][l]) >> 40;
            S.clear(job, c, next);
            job.apply(job.to, S.ev, ne, c * job.chunk);
        }
        S.clear(job, c, S.n_shots);  // blocks without a candidate
    }
}
#endif

template <typename Sink>
void walk_lanes(const GeoTables& g, const LaneBin* bins, int64_t n_bins, const uint8_t* meta8, const uint32_t* flip,
                const uint32_t* foff, const uint32_t* fx, const Sink& sink, int64_t shots, int64_t chunk, const uint64_t* states,
                int64_t c_lo, int64_t c_hi, int level, const Plan& plan, const UsedRows* used) {
    nb::gil_scoped_release release;
#if SDIM_WALK_X86
    if constexpr (!FiresCoefs<Sink>) {
        if (walks_even(plan, bins, n_bins, chunk, c_hi - c_lo, level)) {
            const auto apply = [](const void* to, const uint64_t* ev, int64_t ne, int64_t lo) {
                const auto& [lists, at, fixed, out] = *static_cast<const std::tuple<const uint32_t*, const uint32_t*, const uint32_t*, const Sink&>*>(to);
                vl_apply<kEvenShotBits>(lists, at, fixed, ev, ne, lo, out);
            };
            const std::tuple<const uint32_t*, const uint32_t*, const uint32_t*, const Sink&> to{flip, foff, fx, sink};
            const EvenJob job{g, bins, meta8, shots, chunk, states, c_lo, c_hi, apply, &to, used};
            const bool same = plan.same_generators;
            if (level == kLevelAvx512) {
                if (n_bins == 1) same ? walk_even_avx512<1, true>(job) : walk_even_avx512<1, false>(job);
                else same ? walk_even_avx512<2, true>(job) : walk_even_avx512<2, false>(job);
            } else {
                if (n_bins == 1) same ? walk_even_avx2<1, true>(job) : walk_even_avx2<1, false>(job);
                else same ? walk_even_avx2<2, true>(job) : walk_even_avx2<2, false>(job);
            }
            return;
        }
    }
    if constexpr (!FiresCoefs<Sink>) {
        // The vector lanes take as long for one block as for eight. Fewer blocks than kLanes go to the four scalar lanes
        // below, which draw the same rows.
        if (level == kLevelAvx512 && chunk <= 256 && c_hi - c_lo >= kLanes) {
            walk_vlanes_avx512(g, bins, n_bins, meta8, flip, foff, fx, sink, shots, chunk, states, c_lo, c_hi);
            return;
        }
    }
    if (level == kLevelAvx512) {
        walk_lanes_avx512(g, bins, n_bins, meta8, flip, foff, fx, sink, shots, chunk, states, c_lo, c_hi);
        return;
    }
    if (level == kLevelAvx2) {
        walk_lanes_avx2(g, bins, n_bins, meta8, flip, foff, fx, sink, shots, chunk, states, c_lo, c_hi);
        return;
    }
#endif
    walk_lanes_scalar(g, bins, n_bins, meta8, flip, foff, fx, sink, shots, chunk, states, c_lo, c_hi);
}

struct MagicOut {
    const sdim_magic::Axes& axes;
    uint8_t *det, *obs;
    int nd, width, item;
    int64_t ds, os;

    std::vector<sdim_magic::Response> responses;
    uint8_t masks[64]{};
    bool uniform = false;
    bool sparse = false;
    bool compiled = false;
    LaneBin bins[16];

    struct Effect {
        uint64_t image, touched, value;
    };
    struct Transition {
        uint64_t touched, value;
        sdim_magic::Affine<8> map;
    };
    std::vector<uint32_t> offsets;
    std::vector<Effect> effects;
    std::vector<Transition> transitions;
    struct WideEffect {
        sdim_magic::Image image;
        uint64_t touched[2], value[2];
    };
    std::vector<WideEffect> wide;
    std::vector<sdim_magic::Affine<4, sdim_magic::Image>> maps;

    static size_t slot(uint64_t touched, uint64_t value) {
        return ((touched ^ std::rotl(value, 23)) * 0x9e3779b97f4a7c15ULL) >> 55;
    }

    void prepare_short(const Model<int32_t>& m, int64_t blocks, int64_t chunk) {
        if (!sparse || axes.size > 128 || m.n_mech > 1024) return;
        const bool two_words = width > 64 || axes.size > 64;
        if (two_words && blocks < (65536 + chunk - 1) / chunk) return;
        size_t total = 0;
        for (int64_t k = 0; k < m.n_mech; ++k) {
            const auto n = m.meta[k] & kMetaSlow;
            if (n < 1 || n > 4) return;
            total += (1u << n) - 1;
        }
        // Amortize expansion over at least eight attempted shots per effect.
        if (total > 8192 || blocks < (8 * static_cast<int64_t>(total) + chunk - 1) / chunk) return;
        offsets.resize(m.n_mech);
        if (two_words) {
            wide.reserve(total);
            maps.resize(total);
        } else {
            effects.reserve(total + m.n_mech);
            transitions.resize(512);
        }
        for (int64_t k = 0; k < m.n_mech; ++k) {
            offsets[k] = static_cast<uint32_t>(two_words ? wide.size() : effects.size());
            if (!two_words) effects.push_back({});  // Slot zero also covers a rejected draw.
            const uint32_t limit = 1u << (m.meta[k] & kMetaSlow);
            for (uint32_t mask = 1; mask < limit; ++mask) {
                sdim_magic::Shot shot;
                shot.fire(m.flip + m.foff[k], mask, width);
                if (two_words) {
                    auto& map = maps[wide.size()];
                    wide.push_back({shot.image, {shot.touched[0], shot.touched[1]}, {shot.value[0], shot.value[1]}});
                    if (!(shot.value[0] | shot.value[1])) {
                        map.base = shot.image;
                        map.draws = 0;
                    } else if (!map.prepare(axes, shot)) {
                        map.draws = -1;
                    }
                    continue;
                }
                const uint64_t touched = shot.touched[0], value = shot.value[0];
                effects.push_back({shot.image.word[0], touched, value});
                if (!value) continue;
                // A rotation depends on both masks, never the direct readout shift.
                auto& t = transitions[slot(touched, value)];
                if (t.touched) continue;
                shot.image = {};
                if (t.map.prepare(axes, shot)) {
                    t.touched = touched;
                    t.value = value;
                }
            }
        }
    }

    void short_draw(Effect sum, const GeoTables& g, Stream& st, int64_t row) const {
        auto [image, touched, value] = sum;
        if (value) {
            const auto& t = transitions[slot(touched, value)];
            if (t.touched == touched && t.value == value) {
                image ^= t.map.base;
                for (int i = 0; i < t.map.draws; ++i)
                    image ^= (uint64_t{0} - (st.draw(g) >> 63)) & t.map.flip[i];
            } else {
                sdim_magic::Shot shot;
                shot.touched[0] = touched;
                shot.value[0] = value;
                shot.rotate(axes, [&]() { return st.draw(g); });
                image ^= shot.image.word[0];
            }
        }
        put_word(row, image, 0);
    }

    void wide_draw(const Event* events, int64_t count, const GeoTables& g, Stream& st, int64_t row) const {
        auto index = [&](Event e) { return offsets[e.k] + e.val - 1; };
        if (count == 1) {
            const auto& map = maps[index(events[0])];
            if (map.draws >= 0) {
                auto image = map.base;
                for (int i = 0; i < map.draws; ++i) {
                    const uint64_t mask = uint64_t{0} - (st.draw(g) >> 63);
                    for (int w = 0; w < 2; ++w) image.word[w] ^= mask & map.flip[i].word[w];
                }
                put(row, image);
                return;
            }
        }
        // Multiple faults can cancel toggles or share gauge coins. Rotate their combined effect once.
        sdim_magic::Shot shot;
        for (int64_t i = 0; i < count; ++i) {
            const auto& e = wide[index(events[i])];
            shot.image ^= e.image;
            for (int w = 0; w < 2; ++w) {
                shot.touched[w] |= e.touched[w];
                shot.value[w] ^= e.value[w];
            }
        }
        if (shot.value[0] | shot.value[1]) shot.rotate(axes, [&]() { return st.draw(g); });
        put(row, shot.image);
    }

    void prepare(const Model<int32_t>& m, int64_t blocks, int64_t chunk) {
        prepare_short(m, blocks, chunk);
        if (!effects.empty() || !wide.empty()) return;
        const int64_t n = m.n_mech + m.n_always;
        if (!n || n > 64 || width > 64) return;
        for (int64_t k = 0; k < n; ++k)
            if (m.pack[m.off[k]] > 2) return;
        responses.resize(3 * n);
        for (int64_t k = 0; k < n; ++k) {
            const uint32_t limit = uint32_t{1} << m.pack[m.off[k]];
            masks[k] = static_cast<uint8_t>(limit - 1);
            for (uint32_t mask = 1; mask < limit; ++mask) {
                sdim_magic::Shot effect;
                effect.fire(m.flip + m.foff[k], mask, width);
                if (!responses[3 * k + mask - 1].prepare(axes, effect)) {
                    responses.clear();
                    return;
                }
            }
        }
        if (m.n_always || m.n_bins < 1 || m.n_bins > 2) return;
        for (int64_t b = 0; b < m.n_bins; ++b) {
            if (m.bin_ptr[b] == m.bin_ptr[b + 1]) return;
            for (int64_t k = m.bin_ptr[b]; k < m.bin_ptr[b + 1]; ++k)
                if (m.pmv[m.meta[k] >> kMetaShift] != m.bin_pmax[b]) return;
        }
        uniform = true;
    }

    // Uniform bins use no acceptance draw. Keep one cursor per bin and
    // finish each shot before drawing any candidate of the following shot.
    template <int Bins, typename Finish>
    void decide_uniform(const Model<int32_t>& m, const GeoTables& g, Stream& st, int64_t shots,
                        const double* inv, Event* events, Finish finish) const {
        int64_t next[Bins], size[Bins], total[Bins];
        for (int b = 0; b < Bins; ++b) {
            size[b] = m.bin_ptr[b + 1] - m.bin_ptr[b];
            total[b] = size[b] * shots;
            st.ensure(g, 1);
            const auto at = st.i++;
            const double x = skip_from_ln(g, st.ln[at], st.buf[at], m.bin_log_keep[b], inv[b], total[b]);
            next[b] = x >= total[b] ? total[b] : static_cast<int64_t>(x);
        }
        for (int64_t s = 0; s < shots; ++s) {
            int count = 0;
            for (int b = 0; b < Bins; ++b) {
                const int64_t start = s * size[b];
                while (next[b] < start + size[b]) {
                    st.ensure(g, 34);
                    const auto at = st.i++;
                    const uint64_t draw = st.buf[at];
                    const auto k = static_cast<uint32_t>(m.bin_ptr[b] + next[b] - start);
                    const uint32_t mask = static_cast<uint32_t>(draw) & masks[k];
                    events[count] = {k, mask};
                    count += mask != 0;
                    const int64_t left = total[b] - next[b] - 1;
                    const double x = skip_from_ln(g, st.ln[at], draw, m.bin_log_keep[b], inv[b], left);
                    next[b] += 1 + (x >= left ? left : static_cast<int64_t>(x));
                }
            }
            if (count) finish(s, 0, count);
        }
    }

    // Schedule only the bins with a candidate in this shot. Reuse the lane
    // thresholds and exact quotient, but finish the shot before the next bin
    // event of a later shot can consume a gauge coin's place in the stream.
    template <bool Combine, typename Finish>
    void decide_sparse(const Model<int32_t>& m, const GeoTables& g, Stream& st, int64_t shots,
                       int64_t* next, uint64_t* active, Event* events, Finish finish, int64_t lo) const {
        for (int64_t b = 0; b < m.n_bins; ++b) {
            const auto& bin = bins[b];
            const int64_t total = bin.n_b * shots;
            st.ensure(g, 1);
            const auto at = st.i++;
            const double x = skip_from_ln(g, st.ln[at], st.buf[at], bin.lk, bin.inv, total);
            if (x < total) {
                next[b] = static_cast<int64_t>(x);
                active[(next[b] * bin.magic) >> bin.shift] |= uint64_t{1} << b;
            }
        }
        for (int64_t s = 0; s < shots; ++s) {
            auto bits = active[s];
            if (!bits) continue;
            active[s] = 0;
            int count = 0;
            Effect sum{};
            for (; bits; bits &= bits - 1) {
                const int b = std::countr_zero(bits);
                const auto& bin = bins[b];
                const int64_t start = s * bin.n_b;
                const int64_t total = shots * bin.n_b;
                int64_t pos = next[b];
                do {
                    const auto k = static_cast<uint32_t>(bin.first + pos - start);
                    const uint32_t meta = m.meta8[k], cls = meta >> kMetaShift;
                    st.ensure(g, 2);
                    const bool fires = (st.buf[st.i] >> 11) < bin.thr[cls];
                    st.i += bin.coin[cls];
                    const auto at = st.i++;
                    const uint64_t draw = st.buf[at];
                    const uint32_t mask = static_cast<uint32_t>(draw) & ((1u << (meta & kMetaSlow)) - 1);
                    if constexpr (Combine) {
                        const auto& e = effects[offsets[k] + (fires ? mask : 0)];
                        sum.image ^= e.image;
                        // A cancelled toggle still separates two pieces of the same run.
                        sum.touched |= e.touched;
                        sum.value ^= e.value;
                    } else {
                        events[count] = {k, mask};
                        count += fires & (mask != 0);
                    }
                    const int64_t left = total - pos - 1;
                    const double x = skip_from_ln(g, st.ln[at], draw, bin.lk, bin.inv, left);
                    pos += 1 + (x >= left ? left : static_cast<int64_t>(x));
                } while (pos < start + bin.n_b);
                if (pos < total) {
                    next[b] = pos;
                    active[(pos * bin.magic) >> bin.shift] |= uint64_t{1} << b;
                }
            }
            if constexpr (Combine) {
                short_draw(sum, g, st, lo + s);
            } else if (count) {
                finish(s, 0, count);
            }
        }
    }

    bool independent(const Event* events, int64_t count, const GeoTables& g, Stream& st, int64_t shot) const {
        if (responses.empty() || count > 4) return false;
        auto response = [&](Event e) -> const sdim_magic::Response& {
            return responses[3 * e.k + e.val - 1];
        };
        auto sample = [&](const sdim_magic::Response& r) {
            uint64_t image = r.base;
            // Unused columns are zero. Read ahead, but consume only the actual coins.
            st.ensure(g, 4);
            for (int j = 0; j < 4; ++j) image ^= (uint64_t{0} - (st.buf[st.i + j] >> 63)) & r.flip[j];
            st.i += r.draws;
            return image;
        };
        if (count == 1) {
            put_word(shot, sample(response(events[0])), 0);
            return true;
        }
        // Different chains can still share gauge columns. Require disjoint
        // spans in position order before consuming any of this shot's coins.
        const sdim_magic::Response* terms[4];
        for (int i = 0; i < count; ++i) {
            const auto& r = response(events[i]);
            int j = i;
            while (j && r.first < terms[j - 1]->first) {
                terms[j] = terms[j - 1];
                --j;
            }
            if ((j && terms[j - 1]->end > r.first) || (j < i && r.end > terms[j + 1]->first)) return false;
            terms[j] = &r;
        }
        uint64_t image = 0;
        for (int i = 0; i < count; ++i) image ^= sample(*terms[i]);
        put_word(shot, image, 0);
        return true;
    }

    void put(int64_t shot, sdim_magic::Image image) const {
        put_word(shot, image.word[0], 0);
        if (image.word[1]) put_word(shot, image.word[1], 64);
    }

    void put_word(int64_t shot, uint64_t image, int offset) const {
        if (!item) {
            for (; image; image &= image - 1) {
                const int t = offset + std::countr_zero(image);
                const int bit = t < nd ? t : t - nd;
                uint8_t* row = t < nd ? det + shot * ds : obs + shot * os;
                row[bit / 8] ^= uint8_t{1} << (bit % 8);
            }
            return;
        }
        for (; image; image &= image - 1) {
            const int t = offset + std::countr_zero(image);
            // The plan requires little endian; flip the low byte of either integer dtype.
            if (t < nd) det[shot * ds + t * item] ^= 1;
            else obs[shot * os + (t - nd) * item] ^= 1;
        }
    }
};

#include "magic_kept.hpp"
#include "magic_wide.hpp"

bool first_small_magic(const Plan& plan, const Model<int32_t>& m, const uint64_t* states, int64_t n, const MagicOut& out);

template <typename P, bool Masked, typename Out>
void walk(const GeoTables& g, const Model<P>& m, Out& out, int64_t shots, int64_t chunk, const uint64_t* states,
          int64_t c_lo, int64_t c_hi, int level) {
    const int64_t n_bins = m.n_bins;
    const int64_t n_words = (n_bins + 63) / 64;
    std::vector<int64_t> nxt(static_cast<size_t>(n_bins));
    std::vector<uint64_t> active(static_cast<size_t>(chunk * n_words), 0);
    std::vector<double> inv(static_cast<size_t>(n_bins));
    std::vector<int64_t> ptr(static_cast<size_t>(chunk + 1));
    // With AVX-512, bins with a few candidates a shot read their skips from windows of skip_pre.
    // Without, a window costs more than the one or two skips a visit of a bin reads from it, and
    // skip_from_ln gives the same skips (see skip_pre).
    std::vector<char> pre(static_cast<size_t>(n_bins));
    for (int64_t b = 0; b < n_bins; ++b) {
        inv[b] = 1.0 / m.bin_log_keep[b];
        pre[b] = level == kLevelAvx512 && static_cast<double>(m.bin_ptr[b + 1] - m.bin_ptr[b]) * m.bin_pmax[b] >= 2.0;
    }
    std::unique_ptr<Stream> st(new Stream);
    st->level = level;
    Walker<P, Masked> w{g, m, *st, {}, {}, 0};
    if constexpr (std::is_same_v<Out, MagicOut>) {
        if (c_hi - c_lo >= (4096 + chunk - 1) / chunk) out.prepare(m, c_hi - c_lo, chunk);
        if (!out.effects.empty()) {
            for (int64_t c = c_lo; c < c_hi; ++c) {
                st->start(states + 4 * c);
                const int64_t lo = c * chunk;
                out.template decide_sparse<true>(m, g, *st, std::min(chunk, shots - lo), nxt.data(),
                                                 active.data(), nullptr, nullptr, lo);
            }
            return;
        }
    }
    w.ev.resize(4096);
    for (int64_t c = c_lo; c < c_hi; ++c) {
        st->start(states + 4 * c);
        const int64_t lo = c * chunk;
        const int64_t n_shots = std::min(chunk, shots - lo);
        // Gauge coins belong between this shot's decisions and the next shot's
        // first draw. Plain walks still apply their events a block at a time.
        auto finish = [&](int64_t s, int64_t first, int64_t last) {
            if constexpr (std::is_same_v<Out, MagicOut>) {
                if (first == last) return;
                if (!out.wide.empty()) {
                    out.wide_draw(w.ev.data() + first, last - first, g, *st, lo + s);
                    return;
                }
                if (out.independent(w.ev.data() + first, last - first, g, *st, lo + s)) return;
                sdim_magic::Shot shot;
                for (int64_t i = first; i < last; ++i) {
                    const Event e = w.ev[i];
                    shot.fire(m.flip + m.foff[e.k], e.val, out.width);
                }
                shot.rotate(out.axes, [&]() { return st->draw(g); });
                out.put(lo + s, shot.image);
            }
        };
        if constexpr (std::is_same_v<Out, MagicOut>) {
            if (out.uniform) {
                if (n_bins == 1)
                    out.template decide_uniform<1>(m, g, *st, n_shots, inv.data(), w.ev.data(), finish);
                else
                    out.template decide_uniform<2>(m, g, *st, n_shots, inv.data(), w.ev.data(), finish);
                continue;
            }
            if (out.sparse && m.n_mech <= static_cast<int64_t>(w.ev.size())) {
                out.template decide_sparse<false>(m, g, *st, n_shots, nxt.data(), active.data(), w.ev.data(), finish, lo);
                continue;
            }
        }
        w.decide(n_shots, nxt.data(), active.data(), inv.data(), pre.data(), ptr.data(), finish);
        if constexpr (!std::is_same_v<Out, MagicOut>) w.apply(lo, n_shots, ptr.data(), out);
    }
}

using ConstI64_1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstI64_2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstU64_1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstU64_2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstF64_1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using AnyRows = nb::ndarray<nb::ndim<2>, nb::device::cpu>;
using AnyPack = nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using sdim_walk::F64_1;
using sdim_walk::I64_1;
using sdim_walk::I64_2;
using sdim_walk::Pack;
using sdim_walk::Rows;
using sdim_walk::U64_1;
using sdim_walk::U64_2;

void set_tables(ConstF64_1 ln_c, ConstF64_1 ln_c_lo, ConstF64_1 inv_c, ConstF64_1 inv_k_hi, ConstF64_1 inv_k_lo,
                double ln2, double ln2_lo) {
    if (ln_c.shape(0) != 256 || ln_c_lo.shape(0) != 256 || inv_c.shape(0) != 256 || inv_k_hi.shape(0) != kTerms ||
        inv_k_lo.shape(0) != kTerms)
        throw nb::value_error("dem_walk_tables: wrong table sizes");
    GeoTables t;
    std::memcpy(t.ln_c, ln_c.data(), sizeof t.ln_c);
    std::memcpy(t.ln_c_lo, ln_c_lo.data(), sizeof t.ln_c_lo);
    std::memcpy(t.inv_c, inv_c.data(), sizeof t.inv_c);
    std::memcpy(t.inv_k_hi, inv_k_hi.data(), sizeof t.inv_k_hi);
    std::memcpy(t.inv_k_lo, inv_k_lo.data(), sizeof t.inv_k_lo);
    t.ln2 = ln2;
    t.ln2_lo = ln2_lo;
    for (int i = 0; i < 256; ++i) {
        t.pair[i][0] = 0x1p63 * t.inv_c[i];
        t.pair[i][1] = t.ln_c[i];
    }
    static_assert(sizeof t == sizeof(double) * (5 * 256 + 2 * kTerms + 2), "no padding, which memcmp below would read");
    if (!g_tables_set.load()) {
        g_tables = t;
        g_tables_set.store(true);
    } else if (std::memcmp(&g_tables, &t, sizeof t) != 0) {
        throw nb::value_error("dem_walk_tables: the tables were already set to other values");
    }
}

template <typename P>
bool fill_plan(Plan& plan, const I64_2& info, const P* pack, int64_t pack_size, const I64_2& tab_info) {
    const int64_t n = static_cast<int64_t>(info.shape(0));
    const int64_t n_tab = tab_info.shape(0) ? static_cast<int64_t>(tab_info.shape(0)) : 0;
    if (n && info.shape(1) != 2) return false;
    if (n_tab && tab_info.shape(1) != 5) return false;
    plan.meta.resize(static_cast<size_t>(n));
    plan.off.resize(static_cast<size_t>(n));
    plan.pmv.clear();
    // The class of each distinct pmax bits, numbered in order of first appearance: an open-addressing
    // table of at least twice as many slots as classes (slot value 0 empty, else class + 1), doubled
    // as classes are added. A model has few distinct probabilities, and mechanisms of one come in runs.
    size_t n_slots = 64;
    std::vector<std::pair<uint64_t, uint32_t>> slots(n_slots, {0, 0});
    auto slot_of = [&](uint64_t bits) {
        size_t h = static_cast<size_t>((bits * 0x9E3779B97F4A7C15ULL) >> 32) & (n_slots - 1);
        while (slots[h].second != 0 && slots[h].first != bits) h = (h + 1) & (n_slots - 1);
        return h;
    };
    uint64_t last_bits = 0;
    uint32_t last_class = 0;  // class + 1 of last_bits, 0 before the first mechanism
    bool masked = plan.d == 2;
    for (int64_t k = 0; k < n; ++k) {
        const int64_t off = info.data()[2 * k];
        if (off < 0 || off >= pack_size) return false;
        const int64_t ng = static_cast<int64_t>(pack[off]);
        int64_t gens = ng;
        if (ng < 0) {
            if (ng < -n_tab) return false;
            gens = tab_info.data()[5 * (-ng - 1) + 3];
        }
        masked = masked && gens <= 32;
        uint64_t pm_bits;
        std::memcpy(&pm_bits, &info.data()[2 * k + 1], sizeof pm_bits);
        if (last_class == 0 || pm_bits != last_bits) {
            size_t h = slot_of(pm_bits);
            if (slots[h].second == 0) {
                if (plan.pmv.size() >= (size_t{1} << (32 - kMetaShift))) return false;
                if (2 * (plan.pmv.size() + 1) > n_slots) {
                    std::vector<std::pair<uint64_t, uint32_t>> old(2 * n_slots, {0, 0});
                    old.swap(slots);
                    n_slots *= 2;
                    for (const auto& s : old)
                        if (s.second != 0) slots[slot_of(s.first)] = s;
                    h = slot_of(pm_bits);
                }
                slots[h] = {pm_bits, static_cast<uint32_t>(plan.pmv.size()) + 1};
                double pm;
                std::memcpy(&pm, &pm_bits, sizeof pm);
                plan.pmv.push_back(pm);
            }
            last_bits = pm_bits;
            last_class = slots[h].second;
        }
        const uint32_t code = ng >= 0 && ng <= kSkipFree ? static_cast<uint32_t>(ng) : kMetaSlow;
        plan.meta[k] = ((last_class - 1) << kMetaShift) | code;
        plan.off[k] = static_cast<uint32_t>(off);
    }
    plan.masked = masked;
    return true;
}

// Plan::flip and Plan::foff from `pack`; false when a target does not fit 27 bits.
template <typename P>
bool fill_flips(Plan& plan, const P* pack, const I64_2& tab_info) {
    const size_t n = plan.off.size();
    // A record is a count and at most one item per entry, and an entry takes two words of the pack.
    size_t cap = n + static_cast<size_t>(plan.pack_size) / 2 + 1;
    plan.flip.resize(cap);
    plan.foff.resize(n);
    uint32_t* fl = plan.flip.data();
    size_t at = 0;
    const auto grow = [&](size_t need) {
        cap = std::max(2 * cap, need);
        plan.flip.resize(cap);
        fl = plan.flip.data();
    };
    for (size_t k = 0; k < n; ++k) {
        int64_t kk = plan.off[k];
        int64_t n_gen = static_cast<int64_t>(pack[kk]);
        if (n_gen < 0) n_gen = tab_info.data()[5 * (-n_gen - 1) + 3];
        ++kk;
        if (at >= (size_t{1} << 32)) return false;
        plan.foff[k] = static_cast<uint32_t>(at);
        if (cap <= at) grow(at + 1);
        size_t e = at + 1;
        for (int64_t gi = 0; gi < n_gen; ++gi) {
            const int64_t n_ent = static_cast<int64_t>(pack[kk]);
            if (n_ent > 0 && cap - e < static_cast<size_t>(n_ent)) grow(e + static_cast<size_t>(n_ent));
            for (int64_t j = 0; j < n_ent; ++j) {
                const int64_t t = static_cast<int64_t>(pack[kk + 1 + 2 * j]);
                if (t < 0 || t >= (int64_t{1} << 27)) return false;
                fl[e] = static_cast<uint32_t>((t << 5) | gi);
                e += static_cast<uint64_t>(pack[kk + 2 + 2 * j]) & 1;
            }
            kk += 1 + 2 * n_ent;
        }
        fl[at] = static_cast<uint32_t>(e - at - 1);
        at = e;
    }
    plan.flip.resize(at);
    return true;
}

// Plan::fix and Plan::fix_len from Plan::flip.
void fill_fix(Plan& plan) {
    const size_t n = plan.foff.size();
    bool fits = true;
    uint32_t longest = 1;
    for (size_t k = 0; k < n && fits; ++k) {
        longest = std::max(longest, plan.flip[plan.foff[k]]);
        fits = longest <= kFixMax;
    }
    if (fits) {
        plan.fix_len = static_cast<int>(std::bit_ceil(longest));
        plan.fix.resize(n * kFixMax);
        for (size_t k = 0; k < n; ++k) {
            const uint32_t* fl = plan.flip.data() + plan.foff[k];
            uint32_t* pw = plan.fix.data() + k * kFixMax;
            // A pad takes the target of the entry kFixMax - n before it rather than of the first, so that
            // the chains of read-modify-writes of one byte stay short.
            const int64_t n_fl = fl[0];
            const int64_t m = std::min<int64_t>(n_fl, kFixMax);
            for (int64_t j = 0; j < m; ++j) pw[j] = fl[j + 1];
            // fl[1 + (j - n_fl) % n_fl] for j from n_fl on: the pad n_fl before, itself an entry or a pad.
            if (n_fl == 0) {
                for (int64_t j = 0; j < kFixMax; ++j) pw[j] = 31u;
            } else {
                for (int64_t j = m; j < kFixMax; ++j) pw[j] = (pw[j - n_fl] & ~31u) | 31u;
            }
        }
    }
}

// Plan::qfix of the binned mechanisms, or none (left empty) when one does not fit.
template <typename P>
void fill_qfix(Plan& plan, const P* pack) {
    const int64_t n = plan.n_mech;
    std::vector<uint64_t> q(static_cast<size_t>(n * kFixMax + 8), 0);
    // The records start on a 64-byte line.
    const size_t at = (8 - (reinterpret_cast<std::uintptr_t>(q.data()) / 8) % 8) % 8;
    for (int64_t k = 0; k < n; ++k) {
        int64_t kk = plan.off[k];
        const int64_t n_gen = static_cast<int64_t>(pack[kk++]);
        if (n_gen < 0 || n_gen > 4) return;
        uint64_t* r = q.data() + at + kFixMax * k;
        int64_t n_e = 0;
        for (int64_t gi = 0; gi < n_gen; ++gi) {
            const int64_t n_ent = static_cast<int64_t>(pack[kk++]);
            if (n_ent < 0 || n_e + n_ent > kFixMax) return;
            for (int64_t j = 0; j < n_ent; ++j, kk += 2) {
                const int64_t t = static_cast<int64_t>(pack[kk]);
                const int64_t c = static_cast<int64_t>(pack[kk + 1]);
                if (t < 0 || t >= (int64_t{1} << 27) || c < 0 || c >= plan.d) return;
                r[n_e++] = static_cast<uint64_t>(c) << 32 | static_cast<uint64_t>(gi) << 27 | static_cast<uint64_t>(t);
            }
        }
        for (int64_t j = n_e, w = 0; j < kFixMax; ++j) {
            r[j] = n_e ? r[w] & ((uint64_t{1} << 27) - 1) : 0;
            if (n_e && ++w == n_e) w = 0;
        }
    }
    plan.qfix = std::move(q);
    plan.qfix_at = at;
}

// Whether every mechanism's block in `pack` (n_gen, then per generator n_ent and n_ent (target,
// coefficient) pairs; a table's n_gen when negative) lies inside it with targets >= 0 and
// coefficients in [0, q), and every row of tab_info is one the walk can read; records the largest
// target, tab_info, the tables the blocks use and the table sizes their rows read.
template <typename P>
bool check_blocks(Plan& plan, const P* pack, const I64_2& tab_info) {
    const int64_t n_tab = tab_info.shape(0) ? static_cast<int64_t>(tab_info.shape(0)) : 0;
    const int64_t* ti = tab_info.data();
    for (int64_t t = 0; t < n_tab; ++t) {
        const int64_t* r = ti + 5 * t;
        const int64_t n_alt = r[1], n_gen = r[3];
        if (r[0] < 0 || n_alt < 0 || n_alt >= (int64_t{1} << 32) || r[2] < 0 || n_gen < 0) return false;
        if (r[4] != (n_alt ? (int64_t{1} << 32) % n_alt : 0)) return false;
    }
    std::vector<char> used(static_cast<size_t>(n_tab), 0);
    int64_t max_t = -1;
    const int64_t size = plan.pack_size;
    for (const uint32_t off : plan.off) {
        int64_t kk = off;
        int64_t n_gen = static_cast<int64_t>(pack[kk++]);
        if (n_gen < 0) {
            if (n_gen < -n_tab) return false;
            used[static_cast<size_t>(-n_gen - 1)] = 1;
            n_gen = ti[5 * (-n_gen - 1) + 3];
        }
        for (int64_t gi = 0; gi < n_gen; ++gi) {
            if (kk >= size) return false;
            const int64_t n_ent = static_cast<int64_t>(pack[kk++]);
            if (n_ent < 0 || n_ent > (size - kk) / 2) return false;
            for (int64_t j = 0; j < n_ent; ++j, kk += 2) {
                const int64_t t = static_cast<int64_t>(pack[kk]);
                const int64_t c = static_cast<int64_t>(pack[kk + 1]);
                if (t < 0 || c < 0 || c >= plan.d) return false;
                if (c == 0) plan.has_zero_entry = true;
                max_t = std::max(max_t, t);
            }
        }
    }
    // Only the tables of the blocks are read (_table_arrays gives a table of no rows no slots and no
    // coefficients; its mechanisms are left out).
    int64_t slots = 0, coefs = 0;
    for (int64_t t = 0; t < n_tab; ++t) {
        if (!used[static_cast<size_t>(t)]) continue;
        const int64_t* r = ti + 5 * t;
        const int64_t n_alt = r[1], n_gen = r[3];
        if (r[0] > INT64_MAX - n_alt) return false;
        slots = std::max(slots, r[0] + n_alt);
        // fire reads n_gen coefficients of row alt < max(n_alt, 1) from r[2].
        const int64_t rows = std::max<int64_t>(n_alt, 1);
        if (n_gen > 0 && rows > (INT64_MAX - r[2]) / n_gen) return false;
        coefs = std::max(coefs, r[2] + rows * n_gen);
    }
    plan.max_target = max_t;
    plan.tab_info.assign(ti, ti + 5 * n_tab);
    plan.tab_used = std::move(used);
    plan.tab_slots = slots;
    plan.tab_coefs = coefs;
    return true;
}

// The plan of a sampler's arrays, or None when the walk does not take them. With own_pack the plan
// checks and reads a copy of `pack` (Plan::pack_own); without, the caller keeps `pack` unchanged
// for the plan's life.
nb::object plan_of(const I64_2& info, const Pack& pack, const I64_2& tab_info, const I64_1& always_off,
                   const I64_1& bin_ptr, int64_t d, bool own_pack) {
    if constexpr (std::endian::native != std::endian::little) return nb::none();
    auto plan = std::make_unique<Plan>();
    plan->d = d;
    plan->n_mech = static_cast<int64_t>(info.shape(0));
    plan->pack_size = static_cast<int64_t>(pack.shape(0));
    if (plan->pack_size >= (int64_t{1} << 32) || d < 1 || d >= (int64_t{1} << 31)) return nb::none();
    if (pack.dtype() == nb::dtype<int32_t>()) {
        plan->pack_bits = 32;
    } else if (pack.dtype() == nb::dtype<int64_t>()) {
        plan->pack_bits = 64;
    } else {
        return nb::none();
    }
    plan->pack_data = pack.data();
    plan->pack_read = pack.data();
    if (own_pack) {
        const size_t n_bytes = static_cast<size_t>(plan->pack_size) * static_cast<size_t>(plan->pack_bits / 8);
        plan->pack_own.resize((n_bytes + 7) / 8);
        if (n_bytes) std::memcpy(plan->pack_own.data(), pack.data(), n_bytes);
        plan->pack_read = plan->pack_own.data();
    }
    const void* src = plan->pack_read;
    const bool ok = plan->pack_bits == 32
                        ? fill_plan(*plan, info, static_cast<const int32_t*>(src), plan->pack_size, tab_info)
                        : fill_plan(*plan, info, static_cast<const int64_t*>(src), plan->pack_size, tab_info);
    if (!ok) return nb::none();
    // The always-on mechanisms have no record but an offset after the binned ones; their generators
    // must fit the mask all the same.
    const int64_t n_tab = tab_info.shape(0) ? static_cast<int64_t>(tab_info.shape(0)) : 0;
    if (plan->n_mech + static_cast<int64_t>(always_off.shape(0)) >= (int64_t{1} << 32)) return nb::none();
    plan->off.reserve(plan->off.size() + always_off.shape(0));
    for (size_t ia = 0; ia < always_off.shape(0); ++ia) {
        const int64_t off = always_off.data()[ia];
        if (off < 0 || off >= plan->pack_size) return nb::none();
        plan->off.push_back(static_cast<uint32_t>(off));
        const int64_t ng = plan->pack_bits == 32 ? static_cast<const int32_t*>(src)[off]
                                                 : static_cast<const int64_t*>(src)[off];
        int64_t gens = ng;
        if (ng < 0) {
            if (ng < -n_tab) return nb::none();
            gens = tab_info.data()[5 * (-ng - 1) + 3];
        }
        if (gens > 32) plan->masked = false;
    }
    // Every block inside the pack, and the tables' rows, before anything below reads them.
    const bool ok_blocks = plan->pack_bits == 32
                               ? check_blocks(*plan, static_cast<const int32_t*>(src), tab_info)
                               : check_blocks(*plan, static_cast<const int64_t*>(src), tab_info);
    if (!ok_blocks) return nb::none();
    if (plan->masked) {
        const bool ok_flip = plan->pack_bits == 32
                                 ? fill_flips(*plan, static_cast<const int32_t*>(src), tab_info)
                                 : fill_flips(*plan, static_cast<const int64_t*>(src), tab_info);
        if (!ok_flip) plan->masked = false;
    }
    if (plan->masked) fill_fix(*plan);
    if (d > 2) {
        if (plan->pack_bits == 32) {
            fill_qfix(*plan, static_cast<const int32_t*>(src));
        } else {
            fill_qfix(*plan, static_cast<const int64_t*>(src));
        }
    }
    const int64_t n_bins = static_cast<int64_t>(bin_ptr.shape(0)) - 1;
    if (n_bins < 0 || bin_ptr.data()[0] != 0 || bin_ptr.data()[n_bins] != plan->n_mech) return nb::none();
    // Non-decreasing from 0 to n_mech, so every bin lies in [0, n_mech], before the loop below reads
    // meta[k] and writes meta8[k] for the bin's mechanisms.
    for (int64_t b = 0; b < n_bins; ++b)
        if (bin_ptr.data()[b + 1] < bin_ptr.data()[b]) return nb::none();
    plan->bin_ptr.assign(bin_ptr.data(), bin_ptr.data() + n_bins + 1);
    plan->bin_small.assign(static_cast<size_t>(n_bins), 0);
    plan->bin_pm.assign(static_cast<size_t>(4 * n_bins), 0.0);
    // Four bytes past the end: the lanes read a mechanism's byte with a four-byte gather.
    plan->meta8.assign(static_cast<size_t>(plan->n_mech) + 4, 0);
    for (int64_t b = 0; b < n_bins; ++b) {
        const int64_t lo = plan->bin_ptr[b], hi = plan->bin_ptr[b + 1];
        bool small = plan->masked || !plan->qfix.empty();
        int n_cls = 0;
        uint32_t cls[4] = {0, 0, 0, 0};
        for (int64_t k = lo; k < hi && small; ++k) {
            const uint32_t meta = plan->meta[k];
            if ((meta & kMetaSlow) == kMetaSlow) {
                small = false;
                break;
            }
            // One class per distinct pmax: the pmv entries are distinct bit patterns.
            const uint32_t cl = meta >> kMetaShift;
            int c = 0;
            while (c < n_cls && cls[c] != cl) ++c;
            if (c == n_cls) {
                if (n_cls == 4) {
                    small = false;
                    break;
                }
                cls[n_cls] = cl;
                plan->bin_pm[4 * b + n_cls++] = plan->pmv[cl];
            }
            plan->meta8[k] = static_cast<uint8_t>((meta & kMetaSlow) | (c << kMetaShift));
        }
        plan->bin_small[b] = small;
        plan->even = (b == 0 || plan->even) && small && n_cls == 1 && plan->masked && n_bins <= 2;
    }
    if (plan->even) {
        const auto gens = [&](int64_t k) { return plan->meta8[k] & kMetaSlow; };
        plan->same_generators = true;
        for (int64_t k = 1; k < plan->n_mech && plan->same_generators; ++k) plan->same_generators = gens(k) == gens(0);
    }
    return nb::cast(plan.release(), nb::rv_policy::take_ownership);
}

nb::object make_plan(ConstI64_2 info, AnyPack pack, ConstI64_2 tab_info, ConstI64_1 always_off, ConstI64_1 bin_ptr,
                     int64_t d) {
    return plan_of(sdim_walk::span_of<const int64_t, 2>(info), sdim_walk::pack_of(pack),
                   sdim_walk::span_of<const int64_t, 2>(tab_info), sdim_walk::span_of<const int64_t, 1>(always_off),
                   sdim_walk::span_of<const int64_t, 1>(bin_ptr), d, true);
}

// Plan::bytes for rows of nd detectors and obs_bytes bytes of observables, or none when the plan
// has no Plan::fix, a row is 2**16 bytes or more, a detector's generator is past the first 8, or a
// mechanism flips an observable past the first 8 or with a generator past the first 4. A record is
// the observable header (byte g: the observables of generator g) and kFixMax entries
// byte << 16 | bit mask << 8 | 8 * generator; a pad repeats an entry's byte with no bit.
void byte_lists(const Plan& plan, int64_t nd, int64_t obs_bytes) {
    const size_t n = plan.foff.size();
    if (plan.fix.empty() || nd < 1 || (nd + 7) / 8 >= (int64_t{1} << 16)) return;
    bool any_obs = false;
    std::vector<uint32_t> out(n * (1 + kFixMax), 0);
    for (size_t k = 0; k < n; ++k) {
        const uint32_t* fl = plan.flip.data() + plan.foff[k];
        uint32_t* r = out.data() + k * (1 + kFixMax);
        int64_t n_det = 0;
        for (uint32_t j = 1; j <= fl[0]; ++j) {
            const int64_t t = fl[j] >> 5;
            const uint32_t gen = fl[j] & 31;
            if (t < nd) {
                if (gen >= 8) return;
                r[1 + n_det++] = static_cast<uint32_t>((t >> 3) << 16 | (uint32_t{1} << (t & 7)) << 8 | 8 * gen);
            } else {
                if (t - nd >= 8 || obs_bytes < 1 || gen >= 4) return;
                r[0] ^= 1u << (8 * gen + (t - nd));
                any_obs = true;
            }
        }
        for (int64_t j = n_det; j < kFixMax; ++j) r[1 + j] = n_det ? r[1 + j % n_det] & ~0xffffu : 0u;
    }
    plan.bytes = std::move(out);
    plan.words_obs = any_obs;
}

// Plan::words for rows of nd detectors and obs_bytes bytes of observables, made once; false when
// the plan has none for them: no Plan::fix, rows of fewer than 8 bytes, or a mechanism whose
// detectors do not fit 3 windows, that flips an observable past the first 8 or has an odd
// coefficient past its first 4 generators. A mechanism's windows are taken greedily from its
// lowest target byte, each starting at its first byte not yet covered (or 8 bytes before the end
// of the row), so they hold each target once.
bool word_lists(const Plan& plan, int64_t nd, int64_t obs_bytes) {
    if (!plan.words_done.load(std::memory_order_acquire)) {
        std::lock_guard<sdim_native::ForkLock> lock(plan.words_mu);
        if (!plan.words_done.load(std::memory_order_relaxed)) {
            const int64_t width = (nd + 7) / 8;
            const size_t n = plan.foff.size();
            bool ok = !plan.fix.empty() && width >= 8 && width < (int64_t{1} << 32);
            plan.bytes.clear();
            std::vector<std::vector<int64_t>> win(n);
            uint32_t n_gen = 1;
            size_t n_win = 1;
            bool any_obs = false;
            for (size_t k = 0; k < n && ok; ++k) {
                const uint32_t* fl = plan.flip.data() + plan.foff[k];
                std::vector<int64_t> bytes;
                for (uint32_t j = 1; j <= fl[0]; ++j) {
                    const int64_t t = fl[j] >> 5;
                    n_gen = std::max(n_gen, (fl[j] & 31) + 1);
                    if (t < nd) {
                        bytes.push_back(t >> 3);
                    } else if (t - nd >= 8 || obs_bytes < 1) {
                        ok = false;
                    } else {
                        any_obs = true;
                    }
                }
                std::sort(bytes.begin(), bytes.end());
                for (const int64_t b : bytes)
                    if (win[k].empty() || b >= win[k].back() + 8) win[k].push_back(std::min(b, width - 8));
                if (win[k].empty()) win[k].push_back(0);
                n_win = std::max(n_win, win[k].size());
            }
            ok = ok && n_gen <= 4 && n_win <= 3;
            const int g_n = n_gen <= 2 ? 2 : 4;
            const int w_n = static_cast<int>(n_win);
            const size_t head = 1 + w_n / 2;
            const size_t stride = head + static_cast<size_t>(w_n * g_n);
            std::vector<uint64_t> words(ok ? n * stride : 0, 0);
            for (size_t k = 0; k < n && ok; ++k) {
                const uint32_t* fl = plan.flip.data() + plan.foff[k];
                uint64_t* r = words.data() + k * stride;
                const std::vector<int64_t>& wk = win[k];
                for (int w = 0; w < w_n; ++w) {
                    const uint64_t o = static_cast<uint64_t>(w < static_cast<int>(wk.size()) ? wk[w] : wk[0]);
                    if (w == 0) {
                        r[0] = o;
                    } else {
                        r[1 + (w - 1) / 2] |= o << (32 * ((w - 1) & 1));
                    }
                }
                for (uint32_t j = 1; j <= fl[0]; ++j) {
                    const int64_t t = fl[j] >> 5;
                    const uint32_t gen = fl[j] & 31;
                    if (t < nd) {
                        // The window that holds t: the last that starts at or before its byte.
                        size_t w = 0;
                        while (w + 1 < wk.size() && wk[w + 1] <= (t >> 3)) ++w;
                        r[head + w * g_n + gen] ^= uint64_t{1} << (t - 8 * wk[w]);
                    } else {
                        r[0] ^= uint64_t{1} << (32 + 8 * gen + (t - nd));
                    }
                }
            }
            plan.words_nd = nd;
            if (!ok) byte_lists(plan, nd, obs_bytes);
            if (ok) {
                plan.words = std::move(words);
                plan.words_g = g_n;
                plan.words_w = w_n;
                plan.words_obs = any_obs;
            }
            plan.words_done.store(true, std::memory_order_release);
        }
    }
    return plan.words_nd == nd && (!plan.words.empty() || !plan.bytes.empty());
}

// Calls f with the sink of bit-packed rows that word_lists has made lists for.
template <typename F>
void with_word_sink(const Plan& plan, const LaneBitsSink& sink, const F& f) {
    if (plan.words.empty()) {
        if (plan.words_obs) f(LaneByteSink<true>{sink, plan.bytes.data()});
        else f(LaneByteSink<false>{sink, plan.bytes.data()});
        return;
    }
    const auto pick = [&]<int G, int W>() {
        if (plan.words_obs) f(LaneWordSink<G, W, true>{sink, plan.words.data()});
        else f(LaneWordSink<G, W, false>{sink, plan.words.data()});
    };
    const int gw = plan.words_g * 10 + plan.words_w;
    if (gw == 21) pick.template operator()<2, 1>();
    else if (gw == 22) pick.template operator()<2, 2>();
    else if (gw == 23) pick.template operator()<2, 3>();
    else if (gw == 41) pick.template operator()<4, 1>();
    else if (gw == 42) pick.template operator()<4, 2>();
    else pick.template operator()<4, 3>();
}

template <typename T>
bool row_ok(const Rows& a, int64_t shots, int64_t width) {
    if (a.dtype() != nb::dtype<T>()) return false;
    if (static_cast<int64_t>(a.shape(0)) != shots || static_cast<int64_t>(a.shape(1)) != width) return false;
    if (width > 1 && a.stride(1) != 1) return false;
    if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T)) return false;
    return true;
}

template <typename P, bool Masked, typename Out>
void run_walk_body(const Model<P>& m, Out& out, int64_t shots, int64_t chunk, const uint64_t* states, int64_t c_lo,
                   int64_t c_hi, int level) {
    nb::gil_scoped_release release;
    walk<P, Masked>(g_tables, m, out, shots, chunk, states, c_lo, c_hi, level);
}

// Out of line: inlined into run, the bit-packed one-block walk's loop compiles to about 4% more
// instructions. The walks of unpacked rows are faster inlined (1-2% fewer cycles).
template <typename P, bool Masked>
[[gnu::noinline]] void run_walk_bits(const Model<P>& m, BitsOut& out, int64_t shots, int64_t chunk,
                                     const uint64_t* states, int64_t c_lo, int64_t c_hi, int level) {
    run_walk_body<P, Masked>(m, out, shots, chunk, states, c_lo, c_hi, level);
}

template <typename P, bool Masked, typename Out>
void run_walk(const Model<P>& m, Out& out, int64_t shots, int64_t chunk, const uint64_t* states, int64_t c_lo,
              int64_t c_hi, int level) {
    if constexpr (std::is_same_v<Out, BitsOut>)
        run_walk_bits<P, Masked>(m, out, shots, chunk, states, c_lo, c_hi, level);
    else
        run_walk_body<P, Masked>(m, out, shots, chunk, states, c_lo, c_hi, level);
}

// Whether the table arrays go with the plan: tab_info its rows, tab_keep, tab_alias and tab_coef as
// long as the rows read, and each alias a row of its own table (Walker::fire reads its
// coefficients). The first arrays to pass are copied and the copy checked, once (Plan::tab_copy);
// later calls pass the same arrays or ones equal to the copy. `tabs` is the copy the walk reads, or
// null when there are no tables.
bool tables_ok(const Plan& plan, const I64_2& tab_info, const U64_1& tab_keep, const I64_1& tab_alias,
               const U64_1& tab_coef, const Plan::Tables*& tabs) {
    tabs = nullptr;
    const size_t n_info = tab_info.shape(0) ? 5 * static_cast<size_t>(tab_info.shape(0)) : 0;
    if (n_info != plan.tab_info.size()) return false;
    if (n_info == 0) return true;
    const std::array<std::pair<const void*, size_t>, 4> arrays = {{{tab_info.data(), n_info},
                                                                   {tab_keep.data(), tab_keep.shape(0)},
                                                                   {tab_alias.data(), tab_alias.shape(0)},
                                                                   {tab_coef.data(), tab_coef.shape(0)}}};
    std::lock_guard<sdim_native::ForkLock> lock(plan.tab_mu);
    if (plan.tab_copy && plan.tab_seen == arrays) {
        tabs = plan.tab_copy.get();
        return true;
    }
    if (std::memcmp(tab_info.data(), plan.tab_info.data(), sizeof(int64_t) * n_info) != 0) return false;
    if (static_cast<int64_t>(tab_keep.shape(0)) < plan.tab_slots ||
        static_cast<int64_t>(tab_alias.shape(0)) < plan.tab_slots ||
        static_cast<int64_t>(tab_coef.shape(0)) < plan.tab_coefs)
        return false;
    const size_t slots = static_cast<size_t>(plan.tab_slots), coefs = static_cast<size_t>(plan.tab_coefs);
    if (plan.tab_copy) {
        const Plan::Tables& c = *plan.tab_copy;
        if ((slots && (std::memcmp(c.keep.data(), tab_keep.data(), sizeof(uint64_t) * slots) != 0 ||
                       std::memcmp(c.alias.data(), tab_alias.data(), sizeof(int64_t) * slots) != 0)) ||
            (coefs && std::memcmp(c.coef.data(), tab_coef.data(), sizeof(uint64_t) * coefs) != 0))
            return false;
    } else {
        auto c = std::make_unique<Plan::Tables>();
        c->keep.assign(tab_keep.data(), tab_keep.data() + slots);
        c->alias.assign(tab_alias.data(), tab_alias.data() + slots);
        c->coef.assign(tab_coef.data(), tab_coef.data() + coefs);
        for (size_t t = 0; t < n_info; t += 5) {
            const int64_t* r = plan.tab_info.data() + t;
            if (!plan.tab_used[t / 5] || r[1] < 2) continue;
            for (int64_t j = 0; j < r[1]; ++j) {
                const int64_t a = c->alias[static_cast<size_t>(r[0] + j)];
                if (a < 0 || a >= r[1]) return false;
            }
        }
        plan.tab_copy = std::move(c);
    }
    plan.tab_seen = arrays;
    tabs = plan.tab_copy.get();
    return true;
}

template <typename P, typename T>
bool run_dense(const Model<P>& m, const Plan& plan, const LaneBin* lb, const Rows& det, const Rows& obs, int64_t nd,
               int64_t no, int64_t shots, int64_t chunk, const uint64_t* states, int64_t c_lo, int64_t c_hi,
               int level, const UsedRows* used) {
    if (!row_ok<T>(det, shots, nd) || !row_ok<T>(obs, shots, no)) return false;
    T* dp = static_cast<T*>(det.data());
    T* op = static_cast<T*>(obs.data());
    const int64_t ds = static_cast<int64_t>(det.stride(0)), os = static_cast<int64_t>(obs.stride(0));
    const bool masked = plan.masked;
    // At q > 2 the lanes win while the scratch row of a shot is small (measured: rotated d=5..9 and
    // unrotated d=5..7 at q=3 gain 4-22%; repetition d=25 (624 detectors) is even and rotated d=11
    // (1320) loses ~3%); past that the Walker's path below is used. Both give the same output.
    if (lb != nullptr && m.d != 2 && (nd + no) * static_cast<int64_t>(sizeof(T)) <= 1024) {
        const uint64_t* rec = plan.qfix.data() + plan.qfix_at;
        std::vector<T> row(static_cast<size_t>(nd + no), T{0});
        if (m.nprime != 0) {
            walk_lanes(g_tables, lb, m.n_bins, plan.meta8.data(), nullptr, nullptr, nullptr,
                       LaneModSink<T, true>{dp, op, ds, os, nd, no, m.d, m.thresh, m.nprime, rec, row.data()}, shots, chunk, states,
                       c_lo, c_hi, level, plan, used);
        } else {
            walk_lanes(g_tables, lb, m.n_bins, plan.meta8.data(), nullptr, nullptr, nullptr,
                       LaneModSink<T, false>{dp, op, ds, os, nd, no, m.d, m.thresh, m.nprime, rec, row.data()}, shots, chunk, states,
                       c_lo, c_hi, level, plan, used);
        }
        return true;
    }
    if (lb != nullptr && m.d == 2) {
        walk_lanes(g_tables, lb, m.n_bins, plan.meta8.data(), plan.flip.data(), plan.foff.data(),
                   fixed_lists(plan), LaneDenseSink<T>{dp, op, ds, os, nd, plan.fix_len}, shots, chunk, states, c_lo, c_hi,
                   level, plan, used);
        return true;
    }
    if (m.d == 2) {
        DenseFlipOut<T> out{dp, op, ds, os, nd};
        if (masked) {
            run_walk<P, true>(m, out, shots, chunk, states, c_lo, c_hi, level);
        } else {
            run_walk<P, false>(m, out, shots, chunk, states, c_lo, c_hi, level);
        }
        return true;
    }
    DenseOut<T> out(dp, op, ds, os, nd, no, m.d);
    run_walk<P, false>(m, out, shots, chunk, states, c_lo, c_hi, level);
    return true;
}

template <typename P>
bool run(const Plan& plan, const Pack& pack_any, int64_t c_lo, int64_t c_hi, const Rows& det, const Rows& obs,
         int64_t chunk, const U64_2& states, const I64_1& bin_ptr, const F64_1& bin_pmax, const F64_1& bin_log_keep,
         const I64_1& always_off, int64_t d, uint64_t thresh, uint64_t nprime, const I64_2& tab_info,
         const U64_1& tab_keep, const I64_1& tab_alias, const U64_1& tab_coef, int64_t bits_nd, int level,
         MagicOut* magic, bool dirty, int64_t threads) {
    const int64_t n_bins = static_cast<int64_t>(bin_pmax.shape(0));
    if (static_cast<int64_t>(bin_ptr.shape(0)) != n_bins + 1 || static_cast<int64_t>(bin_log_keep.shape(0)) != n_bins)
        return false;
    if ((n_bins ? bin_ptr.data()[n_bins] : 0) != plan.n_mech) return false;
    if (tab_info.shape(0) && tab_info.shape(1) != 5) return false;
    if (states.shape(1) != 4 || c_lo < 0 || c_hi < c_lo || static_cast<int64_t>(states.shape(0)) < c_hi) return false;
    if (d != plan.d || chunk < 1) return false;
    // The pack the plan checked, at most 2**16 rows a block (the lanes' limit; _SAMPLE_CHUNK is 256),
    // and the constants of `d` (_sampler_arrays): rejection below thresh, which must end.
    if (pack_any.data() != plan.pack_data || chunk > (int64_t{1} << 16)) return false;
    const uint64_t d_u = static_cast<uint64_t>(d);
    if (thresh != (uint64_t{1} << 32) % d_u) return false;
    if (nprime != 0 && (nprime > kLow32 || d_u % 2 == 0 || ((nprime * d_u) & kLow32) != kLow32)) return false;
    // Each bin's pmax and log(1 - pmax) as _sampler_arrays makes them: the skips are then finite.
    // Copied first, as the pack and the tables are: the walk, without the GIL, reads what was checked.
    const std::vector<double> pmax_v(bin_pmax.data(), bin_pmax.data() + n_bins);
    const std::vector<double> keep_v(bin_log_keep.data(), bin_log_keep.data() + n_bins);
    for (int64_t b = 0; b < n_bins; ++b) {
        const double pmax = pmax_v[static_cast<size_t>(b)], lk = keep_v[static_cast<size_t>(b)];
        if (!(pmax > 0.0 && pmax < 1.0) || !(lk < 0.0) || !std::isfinite(lk)) return false;
    }
    const Plan::Tables* tabs = nullptr;
    if (!tables_ok(plan, tab_info, tab_keep, tab_alias, tab_coef, tabs)) return false;
    if (static_cast<int64_t>(plan.bin_ptr.size()) != n_bins + 1 ||
        !std::equal(plan.bin_ptr.begin(), plan.bin_ptr.end(), bin_ptr.data()))
        return false;
    const int64_t n_always = static_cast<int64_t>(always_off.shape(0));
    if (static_cast<int64_t>(plan.off.size()) != plan.n_mech + n_always) return false;
    for (int64_t ia = 0; ia < n_always; ++ia)
        if (always_off.data()[ia] != static_cast<int64_t>(plan.off[plan.n_mech + ia])) return false;
    Model<P> m{n_bins, plan.bin_ptr.data(), pmax_v.data(), keep_v.data(), n_always, plan.n_mech,
               static_cast<const P*>(plan.pack_read), d, thresh, nprime,
               tabs ? plan.tab_info.data() : tab_info.data(), tabs ? tabs->keep.data() : tab_keep.data(),
               tabs ? tabs->alias.data() : tab_alias.data(), tabs ? tabs->coef.data() : tab_coef.data(),
               plan.meta.data(), plan.bin_small.data(),
               plan.bin_pm.data(), plan.meta8.data(), plan.flip.data(), plan.foff.data(), plan.off.data(), plan.pmv.data()};
    if (d > 2 && !plan.qfix.empty()) m.qrec = plan.qfix.data() + plan.qfix_at;
    const int64_t shots = static_cast<int64_t>(obs.shape(0));
    if (c_hi > c_lo && (c_hi - 1) * chunk >= shots) return false;
    const uint64_t* st = states.data();
    if constexpr (std::is_same_v<P, int32_t>) {
        if (magic) {
            // Only the compiler supplies private full blocks, with no shared
            // states or output buffers. All pack, table and bin checks above
            // also apply to the first calls made before building a kept plan.
            if (magic->compiled && level != kLevelScalar && threads == 1 && !c_lo && c_hi > 0 && c_hi <= 8 &&
                chunk == kKeptChunk && c_hi * kKeptChunk == shots && n_bins >= 1 && n_bins <= 2 &&
                !n_always && plan.n_mech == n_bins && magic->width <= 64 &&
                first_small_magic(plan, m, st, c_hi, *magic)) return true;
            if (n_bins > 2 && c_hi - c_lo >= (4096 + chunk - 1) / chunk)
                magic->sparse = lane_bins(plan, m.bin_ptr, m.bin_pmax, m.bin_log_keep, n_bins, n_always, chunk,
                                          magic->bins);
            const int64_t blocks = c_hi - c_lo, tasks = std::min(blocks, 4 * threads);
            if (threads > 1 && blocks > 1) {
                nb::gil_scoped_release release;
                sdim_native::on_team_if_paid(tasks, threads, static_cast<double>(blocks), plan.pace, [&](int64_t i) {
                    MagicOut own = *magic;
                    walk<P, true>(g_tables, m, own, shots, chunk, st, c_lo + blocks * i / tasks,
                                  c_lo + blocks * (i + 1) / tasks, level);
                });
                return true;
            }
            run_walk<P, true>(m, *magic, shots, chunk, st, c_lo, c_hi, level);
            return true;
        }
    }
    LaneBin lane_bin[kLaneBins];
    const LaneBin* lb = (d == 2 || !plan.qfix.empty()) && lane_bins(plan, plan.bin_ptr.data(), pmax_v.data(), keep_v.data(), n_bins,
                                            n_always, chunk, lane_bin)
                            ? lane_bin
                            : nullptr;
    // Rows that may hold anything are cleared here, or row by row in the walk that can.
    UsedRows rows{}, *used = nullptr;
    if (dirty) {
        const int64_t item = det.dtype().bits / 8, dw = static_cast<int64_t>(det.shape(1)), ow = static_cast<int64_t>(obs.shape(1));
        if (static_cast<int64_t>(det.shape(0)) != shots || (dw && det.stride(0) != dw) || (ow && obs.stride(0) != ow)) return false;
        rows = {static_cast<uint8_t*>(det.data()), static_cast<uint8_t*>(obs.data()), dw * item, ow * item};
        if (d == 2 && lb != nullptr && walks_even(plan, lb, n_bins, chunk, c_hi - c_lo, level)) used = &rows;
        else if (c_hi > c_lo) rows.clear(c_lo * chunk, std::min(shots, c_hi * chunk));
    }
    if (bits_nd >= 0) {
        if (d != 2 || bits_nd > (int64_t{1} << 62)) return false;
        const int64_t width = static_cast<int64_t>(det.shape(1));
        if (!row_ok<uint8_t>(det, shots, width) || width != (bits_nd + 7) / 8) return false;
        if (!row_ok<uint8_t>(obs, shots, static_cast<int64_t>(obs.shape(1)))) return false;
        // A target t >= bits_nd is bit t - bits_nd of the observables' bytes.
        const int64_t obs_bit = plan.max_target - bits_nd;
        if (obs_bit >= 0 && (obs_bit >> 3) >= static_cast<int64_t>(obs.shape(1))) return false;
        if (lb != nullptr) {
            const LaneBitsSink sink{static_cast<uint8_t*>(det.data()), static_cast<uint8_t*>(obs.data()),
                                    static_cast<int64_t>(det.stride(0)), static_cast<int64_t>(obs.stride(0)), bits_nd};
            const auto lanes = [&](const auto& s) {
                walk_lanes(g_tables, lb, n_bins, plan.meta8.data(), plan.flip.data(), plan.foff.data(),
                           fixed_lists(plan), s, shots, chunk, st, c_lo, c_hi, level, plan, used);
            };
            if (word_lists(plan, bits_nd, static_cast<int64_t>(obs.shape(1)))) {
                with_word_sink(plan, sink, lanes);
                return true;
            }
            lanes(sink);
            return true;
        }
        BitsOut out{static_cast<uint8_t*>(det.data()), static_cast<uint8_t*>(obs.data()),
                    static_cast<int64_t>(det.stride(0)), static_cast<int64_t>(obs.stride(0)), bits_nd};
        if (plan.masked) {
            run_walk<P, true>(m, out, shots, chunk, st, c_lo, c_hi, level);
        } else {
            run_walk<P, false>(m, out, shots, chunk, st, c_lo, c_hi, level);
        }
        return true;
    }
    const int64_t nd = static_cast<int64_t>(det.shape(1)), no = static_cast<int64_t>(obs.shape(1));
    if (plan.max_target - nd >= no) return false;
    const bool is_uint = det.dtype().code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt);
    switch (det.dtype().bits) {
        case 8:
            return is_uint ? run_dense<P, uint8_t>(m, plan, lb, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, level, used)
                           : run_dense<P, int8_t>(m, plan, lb, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, level, used);
        case 16:
            return is_uint ? run_dense<P, uint16_t>(m, plan, lb, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, level, used)
                           : run_dense<P, int16_t>(m, plan, lb, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, level, used);
        case 32:
            return is_uint ? run_dense<P, uint32_t>(m, plan, lb, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, level, used)
                           : run_dense<P, int32_t>(m, plan, lb, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, level, used);
        case 64:
            return is_uint ? run_dense<P, uint64_t>(m, plan, lb, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, level, used)
                           : run_dense<P, int64_t>(m, plan, lb, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, level, used);
        default:
            return false;
    }
}

bool walk_of(const Plan& plan, int64_t c_lo, int64_t c_hi, const Rows& det, const Rows& obs, int64_t chunk,
             const U64_2& states, const I64_1& bin_ptr, const F64_1& bin_pmax, const F64_1& bin_log_keep,
             const I64_1& always_off, const Pack& pack, int64_t d, uint64_t thresh, uint64_t nprime,
             const I64_2& tab_info, const U64_1& tab_keep, const I64_1& tab_alias, const U64_1& tab_coef,
             int64_t bits_nd, const std::string& isa, MagicOut* magic = nullptr, bool dirty = false, int64_t threads = 1) {
    if (!g_tables_set.load()) throw nb::value_error("dem_walk: call dem_walk_tables first");
    if (det.dtype() != obs.dtype()) return false;
    if (static_cast<int64_t>(pack.shape(0)) != plan.pack_size) return false;
    int level = kLevelScalar;
#if SDIM_WALK_X86
    if (isa == "avx512" && cpu_has_avx512_walk()) {
        level = kLevelAvx512;
    } else if ((isa == "avx2" || isa == "avx512") && sdim_native::isa_supported(sdim_native::Isa::avx2)) {
        level = kLevelAvx2;
    }
#endif
    if (pack.dtype() == nb::dtype<int32_t>() && plan.pack_bits == 32)
        return run<int32_t>(plan, pack, c_lo, c_hi, det, obs, chunk, states, bin_ptr, bin_pmax, bin_log_keep,
                            always_off, d, thresh, nprime, tab_info, tab_keep, tab_alias, tab_coef, bits_nd, level, magic, dirty,
                            threads);
    if (pack.dtype() == nb::dtype<int64_t>() && plan.pack_bits == 64)
        return run<int64_t>(plan, pack, c_lo, c_hi, det, obs, chunk, states, bin_ptr, bin_pmax, bin_log_keep,
                            always_off, d, thresh, nprime, tab_info, tab_keep, tab_alias, tab_coef, bits_nd, level, nullptr, dirty,
                            1);
    return false;
}

// An array argument of a call that a sampler makes for every few shots. The call takes the object and reads it here, because
// nanobind describes all arguments when it can't read one, and crashes when that is for lack of memory.
template <typename T>
struct Given { using type = T; };
template <typename... Ts>
struct Given<nb::ndarray<Ts...>> { using type = nb::handle; };

template <typename T, typename G>
decltype(auto) read_given(G& given) {
    if constexpr (std::is_same_v<std::decay_t<T>, std::decay_t<G>>) {
        return static_cast<T>(given);
    } else {
        std::decay_t<T> array;
        if (nb::try_cast(given, array, false)) return array;
        nb::ndarray<nb::ro> any;
        if (nb::ndarray_check(given) && !nb::try_cast(given, any, false)) {
            // A byte-swapped NumPy array cannot become even the untyped DLPack view.
            // Its buffer format distinguishes this from a failed allocation.
            Py_buffer view{};
            if (PyObject_GetBuffer(given.ptr(), &view, PyBUF_FORMAT | PyBUF_STRIDES) != 0) {
                PyErr_Clear();
                throw std::bad_alloc();
            }
            const char order = view.format ? view.format[0] : 0;
            const bool swapped = view.itemsize > 1 && (std::endian::native == std::endian::little
                                 ? (order == '>' || order == '!') : order == '<');
            PyBuffer_Release(&view);
            if (!swapped) throw std::bad_alloc();
        }
        throw nb::type_error("an array has the wrong type, size or order");
    }
}

template <auto Function>
struct Reading;
template <typename R, typename... Args, R (*Function)(Args...)>
struct Reading<Function> {
    static R call(std::conditional_t<std::is_same_v<std::decay_t<Args>, typename Given<std::decay_t<Args>>::type>, Args,
                                     typename Given<std::decay_t<Args>>::type>... args) {
        return Function(read_given<Args>(args)...);
    }
};

bool magic_walk(const Plan& plan, int64_t c_lo, int64_t c_hi, AnyRows det, AnyRows obs, int64_t chunk,
                ConstU64_2 states, ConstI64_1 bin_ptr, ConstF64_1 bin_pmax, ConstF64_1 bin_log_keep,
                ConstI64_1 always_off, AnyPack pack, nb::tuple axes, const std::string& isa, int bits_nd,
                int64_t threads) {
    using sdim_walk::span_of;
    if (!plan.masked || plan.d != 2 || plan.pack_bits != 32 || !plan.tab_info.empty() || plan.has_zero_entry ||
        det.shape(1) > 128 || obs.shape(1) > 128 - det.shape(1))
        return false;
    const Rows d = sdim_walk::rows_of(det), o = sdim_walk::rows_of(obs);
    const int dc = static_cast<int>(det.shape(1)), oc = static_cast<int>(obs.shape(1));
    const int64_t shots = static_cast<int64_t>(obs.shape(0));
    const bool packed = bits_nd >= 0;
    if (!(row_ok<uint8_t>(d, shots, dc) && row_ok<uint8_t>(o, shots, oc)) &&
        (packed || !(row_ok<int64_t>(d, shots, dc) && row_ok<int64_t>(o, shots, oc))))
        return false;
    int width = dc + oc;
    if (packed && (axes.size() != 18 || !nb::try_cast(axes[0], width, false) || width > 128 || bits_nd > width ||
                   dc != (bits_nd + 7) / 8 || oc != (width - bits_nd + 7) / 8))
        return false;
    sdim_magic::Axes chain;
    if (!chain.read(axes, width) || plan.max_target >= width + chain.size) return false;
    const int item = det.dtype().bits / 8;
    if ((dc && d.stride(0) != dc) || (oc && o.stride(0) != oc)) return false;
    MagicOut out{chain, static_cast<uint8_t*>(d.data()), static_cast<uint8_t*>(o.data()), packed ? bits_nd : dc,
                 width, packed ? 0 : item, dc * item, oc * item, {}};
    return walk_of(plan, c_lo, c_hi, d, o, chunk, span_of<const uint64_t, 2>(states),
                   span_of<const int64_t, 1>(bin_ptr), span_of<const double, 1>(bin_pmax),
                   span_of<const double, 1>(bin_log_keep), span_of<const int64_t, 1>(always_off),
                   sdim_walk::pack_of(pack), 2, 0, 0, {}, {}, {}, {}, -1, isa, &out, false, threads);
}

int walk_level(const std::string& isa) {
#if SDIM_WALK_X86
    if (isa == "avx512" && cpu_has_avx512_walk()) return kLevelAvx512;
    if ((isa == "avx2" || isa == "avx512") && sdim_native::isa_supported(sdim_native::Isa::avx2)) return kLevelAvx2;
#endif
    return kLevelScalar;
}

// For at most two single-mechanism bins there is at most one candidate
// of each bin in a shot. Tabulate the joint response, including cancelled
// chain positions, using the same rotation as the general walk.
template <int Coins>
bool small_magic_effects(const Plan& plan, const sdim_magic::Axes& axes, int width, const LaneBin* bins, int count,
                         MagicResponses<Coins>& rows) {
    int bits = 0;
    for (int b = 0; b < count; ++b) {
        const LaneBin& B = bins[b];
        const uint32_t meta = plan.meta8[b];
        // A thinning coin precedes the coefficient draw. Keep that case
        // and low candidate rates on the ordinary lane walk.
        if (B.n_b != 1 || B.first != b || B.coin[meta >> kMetaShift] || !(B.abs_inv <= 16)) return false;
        const int n = static_cast<int>(meta & kMetaSlow);
        if (bits + n > 6) return false;
        rows.mask[b] = (1 << n) - 1;
        rows.shift[b] = bits;
        bits += n;
    }
    for (int value = 0; value < (1 << bits); ++value) {
        sdim_magic::Shot shot;
        for (int b = 0; b < count; ++b) {
            const int mask = (value >> rows.shift[b]) & rows.mask[b];
            shot.fire(plan.flip.data() + plan.foff[b], static_cast<uint32_t>(mask), width);
        }
        sdim_magic::Affine<Coins> response;
        if (!response.prepare(axes, shot)) return false;
        auto& effect = rows.effect[value];
        effect.base = response.base;
        effect.draws = response.draws;
        std::copy_n(response.flip, Coins, effect.flip);
    }
    return true;
}

std::unique_ptr<const SmallMagicRows> small_magic_rows(const Plan& plan, const KeptPlan& p) {
    if (p.n_bins < 1 || p.n_bins > 2 || plan.n_mech != p.n_bins || !p.axes.size || p.width > 64 ||
        !g_tables_set.load()) return nullptr;
    auto rows = std::make_unique<SmallMagicRows>();
    if (!small_magic_effects(plan, p.axes, p.width, p.bins, p.n_bins, *rows)) return nullptr;
    for (int b = 0; b < p.n_bins; ++b) {
        const auto known = [&](uint64_t r) {
            return skip_pre(ln_fast(g_tables, unit_n(r)), p.bins[b].inv);
        };
        // unit_n is monotone and the geometric skip is nonincreasing.
        // Both endpoints must pass the same all-limits proof as skip_pre.
        for (int k = 0; k < 256; ++k) {
            const uint64_t lo = static_cast<uint64_t>(k) << 56;
            const int64_t low = known(lo), high = known(lo | (UINT64_MAX >> 8));
            rows->skip[b][k] = static_cast<uint8_t>(low >= 0 && low < 255 && low == high ? low : 255);
        }
    }
    return rows;
}

// The KeptPlan of a magic sampler's arrays and the masked detectors, or None when the walk does not
// take them: a table, an always-on mechanism, more than kKeptBins bins, more than 6 generators in a
// mechanism, more than 2**16 faults, or a model outside the bounds of magic_walk.
nb::object make_kept_plan(const Plan& plan, const I64_1& bin_ptr, const F64_1& bin_pmax, const F64_1& bin_log_keep,
                          const I64_1& always_off, const I64_1& mask, int width, std::unique_ptr<KeptPlan> kept) {
    if (plan.max_target >= width + kept->axes.size) return nb::none();
    if (!plan.masked || plan.d != 2 || plan.pack_bits != 32 || !plan.tab_info.empty() || plan.has_zero_entry)
        return nb::none();
    const int64_t n_bins = static_cast<int64_t>(bin_pmax.shape(0));
    if (n_bins < 1 || n_bins > kKeptBins || static_cast<int64_t>(bin_ptr.shape(0)) != n_bins + 1 ||
        static_cast<int64_t>(bin_log_keep.shape(0)) != n_bins || static_cast<int64_t>(plan.bin_ptr.size()) != n_bins + 1 ||
        !std::equal(plan.bin_ptr.begin(), plan.bin_ptr.end(), bin_ptr.data()))
        return nb::none();
    for (int64_t b = 0; b < n_bins; ++b) {
        const double pmax = bin_pmax.data()[b], lk = bin_log_keep.data()[b];
        if (!(pmax > 0.0 && pmax < 1.0) || !(lk < 0.0) || !std::isfinite(lk)) return nb::none();
    }
    if (!lane_bins(plan, bin_ptr.data(), bin_pmax.data(), bin_log_keep.data(), n_bins,
                   static_cast<int64_t>(always_off.shape(0)), kKeptChunk, kept->bins))
        return nb::none();
    kept->n_bins = static_cast<int>(n_bins);
    kept->width = width;
    kept->meta8 = plan.meta8;
    for (size_t k = 0; k < mask.shape(0); ++k) {
        const int64_t t = mask.data()[k];
        if (t < 0 || t >= width) return nb::none();
        if (!((kept->masked.word[t >> 6] >> (t & 63)) & 1)) kept->masked.toggle(static_cast<int>(t));
    }
    kept->fixed = kept->masked;
    for (int i = 0; i < kept->axes.size; ++i)
        for (int w = 0; w < 2; ++w) kept->fixed.word[w] &= ~kept->axes.at[i].img.word[w];
    kept->pos_words = kept->axes.size <= 128 ? 2 : 4;
    const int words = kept->pos_words;
    uint64_t chain_of[256];
    for (int i = 0, end = 0, c = -1; i < kept->axes.size; ++i) {
        if (i == end) {
            end = kept->axes.at[i].chain_end;
            ++c;
        }
        chain_of[i] = uint64_t{1} << (c & 63);
    }
    if (words == 2) kept->coins.read(kept->axes);
    kept->odd.read(kept->axes);
    for (int64_t b = 0; b < n_bins; ++b)
        kept->candidates += bin_pmax.data()[b] * static_cast<double>(kept->bins[b].n_b * kKeptChunk);
    size_t total = 0;
    for (int64_t k = 0; k < plan.n_mech; ++k) {
        const uint32_t n = plan.meta[k] & kMetaSlow;
        if (n > 6) return nb::none();
        kept->offsets.push_back(static_cast<uint32_t>(total));
        total += size_t{1} << n;
        if (total > (size_t{1} << 16)) return nb::none();
    }
    kept->info.resize(static_cast<size_t>(plan.n_mech));
    for (int64_t b = 0; b < n_bins; ++b) {
        for (int64_t k = bin_ptr.data()[b]; k < bin_ptr.data()[b + 1]; ++k) {
            const uint32_t meta = plan.meta8[k], cls = meta >> kMetaShift;
            const uint64_t coin = static_cast<uint64_t>(kept->bins[b].coin[cls]);
            kept->info[k] = uint64_t{kept->offsets[k]} << 32 | coin << 16 | cls << 8 | ((1u << (meta & kMetaSlow)) - 1);
        }
    }
    kept->store.resize(total * static_cast<size_t>(4 * words) + 8);
    std::vector<sdim_magic::Shot> turning;
    uint64_t* to = kept->store.data();
    while (reinterpret_cast<uintptr_t>(to) % 64) ++to;
    kept->words = to;
    for (int64_t k = 0; k < plan.n_mech; ++k) {
        const uint32_t limit = 1u << (plan.meta[k] & kMetaSlow);
        for (uint32_t m = 0; m < limit; ++m) {
            sdim_magic::Shot shot;
            shot.fire(plan.flip.data() + plan.foff[k], m, width);
            uint64_t chains = 0;
            for (int i = 0; i < kept->axes.size; ++i)
                if ((shot.touched[i >> 6] >> (i & 63)) & 1) chains |= chain_of[i];
            const uint64_t seen = coin_columns(kept->axes, shot.value, shot.touched, words);
            if (kept->odd.fits) {
                uint64_t active[2];
                kept->odd.activate(kept->axes, shot.value, active);
                shot.image ^= kept->odd.signs(active);
                std::copy(active, active + 2, shot.value);
            }
            const uint64_t first[8] = {shot.image.word[0], shot.image.word[1], shot.value[0], shot.value[1],
                                       shot.touched[0],    shot.touched[1],    seen,          chains};
            to = std::copy(first, first + 8, to);
            if (words == 4) {
                const uint64_t second[8] = {shot.value[2], shot.value[3], 0, 0, shot.touched[2], shot.touched[3], 0, 0};
                to = std::copy(second, second + 8, to);
            }
            if (chains && !kept->odd.fits) turning.push_back(shot);
        }
    }
    size_t places = 1;
    while (places < 2 * turning.size() + 2) places *= 2;
    kept->turns.resize(places);
    for (auto& shot : turning) {
        EntryView v;
        std::copy(shot.value, shot.value + 4, v.value);
        std::copy(shot.touched, shot.touched + 4, v.touched);
        Turn& t = const_cast<Turn&>(kept->turn(v, Turn::hash(v)));
        // One with too many coins leaves its place free again.
        if (t.free() && !t.make(kept->axes, v)) t = Turn{};
    }
    if (!mask.shape(0)) kept->small = small_magic_rows(plan, *kept);
    return nb::cast(kept.release(), nb::rv_policy::take_ownership);
}

nb::object magic_kept_plan(const Plan& plan, ConstI64_1 bin_ptr, ConstF64_1 bin_pmax, ConstF64_1 bin_log_keep,
                           ConstI64_1 always_off, nb::tuple axes, ConstI64_1 mask) {
    auto kept = std::make_unique<KeptPlan>();
    int width = 0;
    ConstI64_1 positions;
    if (axes.size() != 18 || !nb::try_cast(axes[0], width, false) || width < 0 || width > 128 ||
        !nb::try_cast(axes[3], positions, false))
        return nb::none();
    kept->axes.size = 0;  // a model without axes
    if (positions.shape(0) && !kept->axes.read(axes, width))
        return nb::none();
    using sdim_walk::span_of;
    return make_kept_plan(plan, span_of<const int64_t, 1>(bin_ptr), span_of<const double, 1>(bin_pmax),
                          span_of<const double, 1>(bin_log_keep), span_of<const int64_t, 1>(always_off),
                          span_of<const int64_t, 1>(mask), width, std::move(kept));
}

// The kept shots of whole blocks with these random states: (kept, at, rows), the number of kept shots,
// and those whose row is not zero, in shot order: at[i] the place of the shot among the kept ones, and
// two words rows[i] (bit t of the row is target t).
// Of the first block it leaves out the first `skip` shots, and of the last block it takes the shots before `stop`.
// `head` holds the first block when a call before this one has drawn it, and with `keep` the last one is drawn whole.
// A fourth item is then that block as a KeptTail, or None where the shots end with it.
nb::object magic_kept_draw(const KeptPlan& plan, ConstU64_2 states, int64_t c_lo, int64_t c_hi, const std::string& isa,
                           int64_t skip, int64_t stop, const KeptTail* head, bool keep) {
    if (!g_tables_set.load()) throw nb::value_error("magic_kept_draw: call dem_walk_tables first");
    if (states.shape(1) != 4 || c_lo < 0 || c_hi < c_lo || static_cast<int64_t>(states.shape(0)) < c_hi)
        throw nb::value_error("magic_kept_draw: the states do not cover the blocks");
    if (skip < 0 || skip >= kKeptChunk || stop < 1 || stop > kKeptChunk || (c_hi - c_lo < 2 && skip >= stop))
        throw nb::value_error("magic_kept_draw: wrong shots of a block");
    const int64_t n = c_hi - c_lo;
    const int level = walk_level(isa);
    const uint64_t* st = states.data() + 4 * c_lo;
    std::vector<int64_t> at;
    std::vector<uint64_t> images;
    int64_t kept = 0;
    std::unique_ptr<KeptTail> tail;
    {
        nb::gil_scoped_release release;
        const TurnLease lease(plan);
        // Appends the kept shots from .. to - 1 of a block that is drawn whole.
        const auto take = [&](const KeptTail& block, int64_t from, int64_t to) {
            const int64_t lo = block.before(from), hi = block.before(to);
            for (const auto& row : block.rows) {
                if (row.at < lo || row.at >= hi) continue;
                at.push_back(kept + row.at - lo);
                images.push_back(row.image.word[0]);
                images.push_back(row.image.word[1]);
            }
            kept += hi - lo;
        };
        // Appends the kept shots of blocks lo .. hi - 1 before `chunk`, without the first `drop` ones.
        const auto draw = [&](int64_t lo, int64_t hi, int64_t chunk, const KeptBlock& drop) {
            std::vector<KeptRow> rows[kKeptGroups * kKeptLanes];
            std::vector<KeptBlock> blocks(static_cast<size_t>(hi - lo));
            walk_kept(plan, st + 4 * lo, hi - lo, KeptOut{rows, blocks.data(), lease.cache.get()}, level, chunk);
            size_t total = at.size();
            for (const auto& r : rows) total += r.size();
            at.reserve(total);
            images.reserve(2 * total);
            size_t first = drop.to;  // the rows that are left out
            kept -= drop.kept;
            for (const auto& b : blocks) {
                for (size_t i = b.from + first; i < b.to; ++i) {
                    const auto& row = rows[b.lane][i];
                    at.push_back(kept + row.at);
                    images.push_back(row.image.word[0]);
                    images.push_back(row.image.word[1]);
                }
                first = 0;
                kept += b.kept;
            }
        };
        KeptBlock drop{0, 0, 0, 0};
        const int64_t start = head && n > 1 ? 1 : 0;  // the first block to draw
        if (start) {
            take(*head, skip, kKeptChunk);
        } else if (skip && n) {
            std::vector<KeptRow> rows[kKeptGroups * kKeptLanes];
            walk_kept(plan, st, 1, KeptOut{rows, &drop, lease.cache.get()}, level, skip);
            drop.to -= drop.from;
        }
        const int64_t whole = stop < kKeptChunk ? n - 1 : n;
        if (whole > start) draw(start, whole, kKeptChunk, drop);
        if (n && whole < n && whole && keep) {
            tail = std::make_unique<KeptTail>();
            std::vector<KeptRow> rows[kKeptLanes];
            KeptBlock block{};
            walk_kept(plan, st + 4 * whole, 1, TailOut{{rows, &block, lease.cache.get()}, tail->gone}, level);
            tail->rows = std::move(rows[0]);
            take(*tail, 0, stop);
        } else if (n && whole < n) {
            draw(whole, n, stop, whole ? KeptBlock{0, 0, 0, 0} : drop);
        }
    }
    const size_t total = at.size();
    nb::object places = sdim_native::numpy_array<int64_t>(std::move(at));
    nb::object rows = sdim_native::numpy_array<uint64_t>(std::move(images), total, 2);
    if (!keep) return nb::make_tuple(kept, places, rows);
    return nb::make_tuple(kept, places, rows, tail ? nb::cast(std::move(*tail)) : nb::none());
}

// As in first_kept and walk_kept_scalar, draw the first position of
// every bin before any coefficients, then resolve ties in bin order.
// A candidate's coefficient and following skip share a random word.
// A shot's gauge coin follows all its candidates, even if its image is zero.
template <int Bins, int Coins, typename Out>
SDIM_WALK_ALIGN void draw_small_magic(const MagicResponses<Coins>& rows, const LaneBin* bins, const uint64_t* states,
                                      int64_t n, const Out& out) {
    static_assert(Coins == 1 || Coins == 2);
    const auto skip = [&](uint64_t r, int b) {
        // The compiler's temporary plan does not build a skip table.
        if constexpr (std::is_same_v<Out, RowsOut>) {
            const int fast = rows.skip[b][r >> 56];
            if (fast != 255) [[likely]] return fast;
        }
        const LaneBin& B = bins[b];
        const double x = skip_from_ln(g_tables, ln_fast(g_tables, unit_n(r)), r, B.lk, B.inv, kKeptChunk);
        return static_cast<int>(std::min(x, static_cast<double>(kKeptChunk)));
    };
    for (int64_t c = 0; c < n; ++c) {
        if constexpr (std::is_same_v<Out, RowsOut>) out.start(c, 0);
        const uint64_t* st = states + 4 * c;
        Rng rng{st[0], st[1], st[2], st[3]};
        int a = skip(rng.next(), 0), b = static_cast<int>(kKeptChunk);
        if constexpr (Bins == 2) b = skip(rng.next(), 1);
        while (std::min(a, b) < kKeptChunk) {
            const int shot = std::min(a, b);
            int value = 0;
            if (a == shot) {
                const auto r = rng.next();
                value = static_cast<int>(r & rows.mask[0]);
                a += 1 + skip(r, 0);
            }
            if constexpr (Bins == 2) {
                if (b == shot) {
                    const auto r = rng.next();
                    value |= static_cast<int>(r & rows.mask[1]) << rows.shift[1];
                    b += 1 + skip(r, 1);
                }
            }
            const auto& effect = rows.effect[value];
            uint64_t image = effect.base;
            if (effect.draws) image ^= effect.flip[0] & (uint64_t{0} - (rng.next() >> 63));
            if constexpr (Coins == 2) {
                if (effect.draws == 2) image ^= effect.flip[1] & (uint64_t{0} - (rng.next() >> 63));
            }
            if (image) out.put(c * kKeptChunk + shot, sdim_magic::Image{{image, 0}});
        }
    }
}

// A few freshly cleared blocks of a compiled sampler. Use the same
// coefficient and coin responses, but no retained skip table or cache.
bool first_small_magic(const Plan& plan, const Model<int32_t>& m, const uint64_t* states, int64_t n, const MagicOut& out) {
    // More than two distinct gauge columns can require another draw.
    // Leave them to the general walk without expanding their responses.
    uint64_t gauge = 0;
    for (int i = 0; i < out.axes.size; ++i) gauge |= out.axes.at[i].gauge;
    if (std::popcount(gauge) > 2) return false;
    LaneBin bins[2];
    if (!lane_bins(plan, m.bin_ptr, m.bin_pmax, m.bin_log_keep, m.n_bins, m.n_always, kKeptChunk, bins)) return false;
    MagicResponses<2> rows;
    if (!small_magic_effects(plan, out.axes, out.width, bins, static_cast<int>(m.n_bins), rows)) return false;
    nb::gil_scoped_release release;
    if (m.n_bins == 1) draw_small_magic<1>(rows, bins, states, n, out);
    else draw_small_magic<2>(rows, bins, states, n, out);
    return true;
}

constexpr int64_t kLaneTask = 4;

// Draws n blocks into the rows of `out`, which starts at the first of them. The lanes take blocks side by side, so a
// task has at least kLaneTask of them. Without the GIL.
void lane_blocks(const KeptPlan& plan, const uint64_t* st, int64_t n, const RowsOut& out, int level, int64_t threads) {
    // Several for each thread only when they are long.
    const int64_t tasks = threads > 1 ? std::max<int64_t>({1, std::min(n / kLaneTask, threads), std::min(n / (4 * kLaneTask), 4 * threads)}) : 1;
    sdim_native::on_team_if_paid(tasks, threads, static_cast<double>(n), plan.pace, [&](int64_t i) {
        const int64_t lo = n * i / tasks, hi = n * (i + 1) / tasks;
        RowsOut own = out;
        own.det += lo * kKeptChunk * own.ds;
        own.obs += lo * kKeptChunk * own.os;
        if (plan.small && level != kLevelScalar) {
            if (plan.n_bins == 1) return draw_small_magic<1>(*plan.small, plan.bins, st + 4 * lo, hi - lo, own);
            return draw_small_magic<2>(*plan.small, plan.bins, st + 4 * lo, hi - lo, own);
        }
        const TurnLease lease(plan);
        own.cache = lease.cache.get();
        walk_kept(plan, st + 4 * lo, hi - lo, own, level);
    });
}

// Writes the shots of whole blocks with these random states into arrays, rows 256 * c onwards for block c:
// integers of any size, or bit-packed rows with nd = bits_nd detectors when that is not negative. Returns False, with
// nothing written, when the arrays do not fit.
bool magic_lane_rows(const KeptPlan& plan, ConstU64_2 states, int64_t c_lo, int64_t c_hi,
                     nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu> det,
                     nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu> obs, const std::string& isa, int bits_nd,
                     int64_t threads) {
    if (!g_tables_set.load()) throw nb::value_error("magic_lane_rows: call dem_walk_tables first");
    const int64_t rows = static_cast<int64_t>(det.shape(0)), dc = static_cast<int64_t>(det.shape(1));
    const int64_t oc = static_cast<int64_t>(obs.shape(1));
    const bool packed = bits_nd >= 0;
    const int64_t nd = packed ? bits_nd : dc;
    if (states.shape(1) != 4 || c_lo < 0 || c_hi < c_lo || static_cast<int64_t>(states.shape(0)) < c_hi ||
        rows < c_hi * kKeptChunk || static_cast<int64_t>(obs.shape(0)) != rows || det.dtype() != obs.dtype() ||
        nd > plan.width || (packed ? dc != (nd + 7) / 8 || oc != (plan.width - nd + 7) / 8 : dc + oc != plan.width))
        return false;
    const auto type = det.dtype();
    if ((type.code != static_cast<uint8_t>(nb::dlpack::dtype_code::UInt) &&
         type.code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int)) || (packed && type.bits != 8))
        return false;
    const int item = type.bits / 8;
    uint8_t *const d = static_cast<uint8_t*>(det.data()), *const o = static_cast<uint8_t*>(obs.data());
    const uint64_t* const st = states.data();
    const int level = walk_level(isa);
    nb::gil_scoped_release release;
    const RowsOut out{d + c_lo * kKeptChunk * dc * item, o + c_lo * kKeptChunk * oc * item, static_cast<int>(nd), plan.width,
                      packed ? 0 : item, dc * item, oc * item, nullptr};
    lane_blocks(plan, st + 4 * c_lo, c_hi - c_lo, out, level, threads);
    return true;
}

// A call of a sampler, with T the integers of its rows. `rest` is None or the rows (det, obs) of the last block of the
// call before, of which `used` are given out. The states are those of the blocks after it, as many as the call
// starts. Returns (det, obs, rest), with `rest` the rows of the last block when the call ends in it, else None. The
// arrays can have rows past the last shot, and None is in the place of an array without columns.
template <typename T, typename Draw>
nb::object whole_call(int64_t width, const sdim_walk::U64_2& states, int64_t shots, nb::object rest, int64_t used, int64_t nd,
                      const Draw& draw) {
    using Rows2 = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    if (!g_tables_set.load()) throw nb::value_error("magic_lane_call: call dem_walk_tables first");
    const int64_t no = width - nd;
    if (shots < 1 || nd < 1 || no < 0 || states.shape(1) != 4 || used < 0 || used > kKeptChunk)
        throw nb::value_error("magic_lane_call: wrong sizes");
    const size_t ds = static_cast<size_t>(nd) * sizeof(T), os = static_cast<size_t>(no) * sizeof(T);
    const int64_t done = rest.is_none() ? 0 : std::min(shots, kKeptChunk - used);
    const int64_t left = (shots - done) % kKeptChunk, n = (shots - done) / kKeptChunk + (left > 0);
    if (static_cast<int64_t>(states.shape(0)) < n) throw nb::value_error("magic_lane_call: the states do not cover the blocks");
    // With a part of a block at the end, a small call draws into a buffer and a large one into rows past the end.
    const size_t drawn = static_cast<size_t>(done + n * kKeptChunk);
    const bool buffered = left && drawn * (ds + os) <= size_t{1} << 16;
    const size_t rows = left && !buffered ? drawn : static_cast<size_t>(shots);
    alignas(uint64_t) uint8_t none = 0;  // where the rows of no observables are
    uint8_t *d, *o = &none;
    nb::object det, obs;
    // Small private outputs come from NumPy anyway. Take the pointers
    // from the checked allocator, avoiding two round trips through the
    // array protocol. Inputs including retained rows keep all their checks.
    auto& np = sdim_native::numpy_out_detail::numpy();
    if (width > 0 && width <= 128 && rows <= kKeptChunk &&
        rows * std::max(ds, os) < sdim_native::output_pool::kMinBytes && np.ok() && np.new_from_descr) {
        const auto make = [&](size_t cols, uint8_t*& data) {
            void* buf = nullptr;
            auto* raw = np.empty(np.dtype<T>(), 2, rows, cols, buf);
            if (!raw) throw nb::python_error();
            nb::object array = nb::steal(raw);
            if (!buf) throw std::bad_alloc();
            data = static_cast<uint8_t*>(buf);
            return array;
        };
        det = make(static_cast<size_t>(nd), d);
        obs = no ? make(static_cast<size_t>(no), o) : nb::none();
    } else {
        det = sdim_native::numpy_output<T>(rows, static_cast<size_t>(nd), false);
        obs = no ? sdim_native::numpy_output<T>(rows, static_cast<size_t>(no), false) : nb::none();
        d = reinterpret_cast<uint8_t*>(nb::cast<Rows2>(det).data());
        if (no) o = reinterpret_cast<uint8_t*>(nb::cast<Rows2>(obs).data());
    }
    if (done) {
        const auto give = [&](nb::handle from, int64_t width, uint8_t* to) {
            const Rows2 part = nb::cast<Rows2>(from);
            if (static_cast<int64_t>(part.shape(0)) != kKeptChunk || static_cast<int64_t>(part.shape(1)) != width)
                throw nb::value_error("magic_lane_call: wrong sizes");
            std::memcpy(to, part.data() + used * width, static_cast<size_t>(done * width) * sizeof(T));
        };
        const nb::tuple parts = nb::cast<nb::tuple>(rest);
        if (parts.size() != 2) throw nb::value_error("magic_lane_call: rest is (det, obs) or None");
        give(parts[0], nd, d);
        if (no) give(parts[1], no, o);
    }
    std::unique_ptr<uint8_t[]> buffer;
    uint8_t *to_d = d + static_cast<size_t>(done) * ds, *to_o = o + static_cast<size_t>(done) * os;
    const size_t rows_drawn = static_cast<size_t>(n * kKeptChunk);
    if (buffered) {
        buffer.reset(new uint8_t[rows_drawn * (ds + os)]);
        to_d = buffer.get();
        to_o = to_d + rows_drawn * ds;
    }
    if (n && !draw(n, to_d, to_o, ds, os)) return nb::none();
    if (!left) return nb::make_tuple(det, obs, nb::none());
    if (buffered) {
        std::memcpy(d + static_cast<size_t>(done) * ds, to_d, static_cast<size_t>(shots - done) * ds);
        std::memcpy(o + static_cast<size_t>(done) * os, to_o, static_cast<size_t>(shots - done) * os);
    }
    const size_t last = static_cast<size_t>((n - 1) * kKeptChunk);
    const nb::object more = nb::make_tuple(
        sdim_native::numpy_copy<T>(to_d + last * ds, static_cast<size_t>(kKeptChunk), static_cast<size_t>(nd)),
        no ? sdim_native::numpy_copy<T>(to_o + last * os, static_cast<size_t>(kKeptChunk), static_cast<size_t>(no)) : nb::none());
    return nb::make_tuple(det, obs, more);
}

// lane_blocks for a call of few blocks, on one thread. From the second such call in a row on it draws kBlocks blocks at once
// and keeps the rows for the calls after it. A block is known by its state, which says what its rows are, so no call gets the
// rows of another one. False when lane_blocks has to draw. `st` holds the states of n_states blocks, the first n for this call.
bool drawn_ahead(const KeptPlan& plan, const uint64_t* st, int64_t n_states, int64_t n, const RowsOut& out, int level) {
    constexpr int64_t kBlocks = DrawnAhead::kBlocks;
    const auto block_bytes = static_cast<size_t>(kKeptChunk * (out.ds + out.os));
    if (n > DrawnAhead::kMost || n_states < kBlocks + n || level == kLevelScalar || plan.candidates > 2000 ||
        block_bytes * kBlocks > size_t{1} << 18)
        return false;
    DrawnAhead mine;
    {
        const std::lock_guard<sdim_native::ForkLock> guard(plan.lock);
        std::swap(mine, plan.ahead);
    }
    const auto copy = [&](int64_t from, int64_t to, int64_t count) {
        const auto part = [&](uint8_t* rows, int64_t stride, const uint8_t* all) {
            const auto bytes = static_cast<size_t>(kKeptChunk * stride);
            if (bytes) std::memcpy(rows + static_cast<size_t>(to) * bytes, all + static_cast<size_t>(from) * bytes, static_cast<size_t>(count) * bytes);
        };
        part(out.det, out.ds, mine.rows.data());
        part(out.obs, out.os, mine.rows.data() + kBlocks * kKeptChunk * out.ds);
    };
    const bool follows = std::equal(st, st + 4, mine.next);
    bool drew = true;
    // The blocks that are here, and then those of another round.
    int64_t done = 0;
    const auto held = static_cast<int64_t>(mine.states.size() / 4);
    if (follows && mine.item == out.item && mine.nd == out.nd) {
        int64_t from = 0;
        while (from < held && !std::equal(st, st + 4, mine.states.data() + 4 * from)) ++from;
        while (done < n && from + done < held && std::equal(st + 4 * done, st + 4 * done + 4, mine.states.data() + 4 * (from + done))) ++done;
        if (done) copy(from, 0, done);
    }
    if (done < n && follows) {
        mine.states.clear();
        mine.rows.resize(block_bytes * kBlocks);
        RowsOut all = out;
        all.det = mine.rows.data();
        all.obs = all.det + kBlocks * kKeptChunk * out.ds;
        lane_blocks(plan, st + 4 * done, kBlocks, all, level, 1);
        mine.states.assign(st + 4 * done, st + 4 * (done + kBlocks));
        mine.item = out.item;
        mine.nd = out.nd;
        copy(0, done, n - done);
    } else if (done < n) {
        drew = false;
    }
    std::copy_n(st + 4 * n, 4, mine.next);
    const std::lock_guard<sdim_native::ForkLock> guard(plan.lock);
    std::swap(mine, plan.ahead);
    return drew;
}

template <typename T>
nb::object lane_call(const KeptPlan& plan, ConstU64_2 states, int64_t shots, nb::object rest, int64_t used, int64_t nd,
                     const std::string& isa, int64_t threads) {
    const auto given = sdim_walk::span_of<const uint64_t, 2>(states);
    return whole_call<T>(plan.width, given, shots, rest, used, nd, [&](int64_t n, uint8_t* det, uint8_t* obs, size_t ds, size_t os) {
        const int level = walk_level(isa);
        const RowsOut out{det, obs, static_cast<int>(nd), plan.width, static_cast<int>(sizeof(T)), static_cast<int64_t>(ds),
                          static_cast<int64_t>(os), nullptr};
        nb::gil_scoped_release release;
        if (!drawn_ahead(plan, given.data(), static_cast<int64_t>(given.shape(0)), n, out, level))
            lane_blocks(plan, given.data(), n, out, level, threads);
        return true;
    });
}

nb::object magic_lane_call(const KeptPlan& plan, ConstU64_2 states, int64_t shots, nb::object rest, int64_t used, int64_t nd,
                           int item, const std::string& isa, int64_t threads) {
    if (item == 1) return lane_call<uint8_t>(plan, states, shots, rest, used, nd, isa, threads);
    if (item == 8) return lane_call<int64_t>(plan, states, shots, rest, used, nd, isa, threads);
    throw nb::value_error("magic_lane_call: rows of uint8 or int64");
}

// Writes the rows of magic_kept_draw into zero arrays of an integer dtype.
bool magic_kept_rows(ConstI64_1 at, ConstU64_2 rows, nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu> det,
                     nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu> obs) {
    const int64_t n = static_cast<int64_t>(at.shape(0)), kept = static_cast<int64_t>(det.shape(0));
    const int64_t nd = static_cast<int64_t>(det.shape(1)), no = static_cast<int64_t>(obs.shape(1));
    if (rows.shape(1) != 2 || static_cast<int64_t>(rows.shape(0)) != n || static_cast<int64_t>(obs.shape(0)) != kept ||
        nd + no > 128 || det.dtype() != obs.dtype())
        return false;
    for (int64_t i = 0; i < n; ++i)
        if (at.data()[i] < 0 || at.data()[i] >= kept) return false;
    const auto write = [&](auto zero) {
        using T = decltype(zero);
        T *const d = static_cast<T*>(det.data()), *const o = static_cast<T*>(obs.data());
        for (int64_t i = 0; i < n; ++i) {
            const int64_t s = at.data()[i];
            for (int w = 0; w < 2; ++w) {
                for (uint64_t v = rows.data()[2 * i + w]; v; v &= v - 1) {
                    const int64_t t = 64 * w + std::countr_zero(v);
                    if (t < nd) d[s * nd + t] = 1;
                    else if (t < nd + no) o[s * no + t - nd] = 1;
                }
            }
        }
        return true;
    };
    const auto code = det.dtype().code;
    if (code != static_cast<uint8_t>(nb::dlpack::dtype_code::UInt) && code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int))
        return false;
    switch (det.dtype().bits) {
        case 8: return write(uint8_t{0});
        case 16: return write(uint16_t{0});
        case 32: return write(uint32_t{0});
        case 64: return write(uint64_t{0});
        default: return false;
    }
}

bool dem_walk(const Plan& plan, int64_t c_lo, int64_t c_hi, AnyRows det, AnyRows obs, int64_t chunk,
              ConstU64_2 states, ConstI64_1 bin_ptr, ConstF64_1 bin_pmax, ConstF64_1 bin_log_keep,
              ConstI64_1 always_off, AnyPack pack, int64_t d, uint64_t thresh, uint64_t nprime, ConstI64_2 tab_info,
              ConstU64_1 tab_keep, ConstI64_1 tab_alias, ConstU64_1 tab_coef, int64_t bits_nd, const std::string& isa, bool dirty) {
    using sdim_walk::span_of;
    return walk_of(plan, c_lo, c_hi, sdim_walk::rows_of(det), sdim_walk::rows_of(obs), chunk,
                   span_of<const uint64_t, 2>(states), span_of<const int64_t, 1>(bin_ptr),
                   span_of<const double, 1>(bin_pmax), span_of<const double, 1>(bin_log_keep),
                   span_of<const int64_t, 1>(always_off), sdim_walk::pack_of(pack), d, thresh, nprime,
                   span_of<const int64_t, 2>(tab_info), span_of<const uint64_t, 1>(tab_keep),
                   span_of<const int64_t, 1>(tab_alias), span_of<const uint64_t, 1>(tab_coef), bits_nd, isa, nullptr, dirty);
}

}  // namespace

const sdim_geo::Tables& sdim_native::walk_logs() { return g_tables; }

namespace sdim_walk {

nb::object plan(const I64_2& info, const Pack& pack, const I64_2& tab_info, const I64_1& always_off,
                const I64_1& bin_ptr, int64_t d) {
    return plan_of(info, pack, tab_info, always_off, bin_ptr, d, false);
}

bool tables_set() { return g_tables_set.load(); }

nb::object unmasked_plan(nb::handle walk, int width, const sdim_magic::Axes& axes, const I64_1& bin_ptr,
                         const F64_1& bin_pmax, const F64_1& bin_log_keep, const I64_1& always_off) {
    auto kept = std::make_unique<KeptPlan>();
    kept->axes = axes;
    return make_kept_plan(nb::cast<const Plan&>(walk), bin_ptr, bin_pmax, bin_log_keep, always_off, {}, width,
                          std::move(kept));
}

nb::object t_gate_call(nb::handle walk, int64_t width, const U64_2& states, int64_t shots, nb::object rest,
                       int64_t used, int64_t nd, int item) {
    const auto draw = [&](int64_t n, uint8_t* det, uint8_t* obs, size_t, size_t) {
        sdim_native::t_gate_rows(walk, states.data(), n, det, obs, item);
        return true;
    };
    switch (item) {
        case 1: return whole_call<uint8_t>(width, states, shots, rest, used, nd, draw);
        case 2: return whole_call<uint16_t>(width, states, shots, rest, used, nd, draw);
        case 4: return whole_call<uint32_t>(width, states, shots, rest, used, nd, draw);
        case 8: return whole_call<int64_t>(width, states, shots, rest, used, nd, draw);
        default: return nb::none();
    }
}

nb::object magic_call(nb::handle dem, const sdim_magic::Axes* axes, int64_t dim, int64_t width, const I64_1& bin_ptr, const F64_1& bin_pmax,
                      const F64_1& bin_log_keep, const I64_1& always_off, const Pack& pack, const U64_2& states,
                      int64_t shots, nb::object rest, int64_t used, int64_t nd, int item, const std::string& isa) {
    const Plan& plan = nb::cast<const Plan&>(dem);
    if (item != 1 && item != 8) return nb::none();
    if (axes != nullptr && (!plan.masked || dim != 2 || plan.d != 2 || plan.pack_bits != 32 || !plan.tab_info.empty() ||
                            plan.has_zero_entry || width > 128 || plan.max_target >= width + axes->size))
        return nb::none();
    // The constants of sdim.magic._packed_arrays: 2**32 mod d, and -1 / d mod 2**32 for odd d.
    uint32_t inverse = 1;
    for (int k = 0; k < 5; ++k) inverse *= 2 - static_cast<uint32_t>(dim) * inverse;
    const uint64_t thresh = (uint64_t{1} << 32) % static_cast<uint64_t>(dim), nprime = dim % 2 ? uint32_t{0} - inverse : 0;
    const auto draw = [&](int64_t n, uint8_t* det, uint8_t* obs, size_t ds, size_t os) {
        const size_t shape = static_cast<size_t>(n * kKeptChunk);
        std::memset(det, 0, shape * ds);
        std::memset(obs, 0, shape * os);
        const nb::dlpack::dtype type = item == 1 ? nb::dtype<uint8_t>() : nb::dtype<int64_t>();
        const Rows d{det, {shape, static_cast<size_t>(nd)}, {nd, 1}, type};
        const Rows o{obs, {shape, static_cast<size_t>(width - nd)}, {width - nd, 1}, type};
        if (axes == nullptr)
            return walk_of(plan, 0, n, d, o, kKeptChunk, states, bin_ptr, bin_pmax, bin_log_keep, always_off, pack, dim, thresh, nprime,
                           I64_2{nullptr, {0, 5}}, {}, {}, {}, -1, isa);
        MagicOut out{*axes, det, obs, static_cast<int>(nd), static_cast<int>(width), item, static_cast<int64_t>(ds), static_cast<int64_t>(os), {}};
        out.compiled = true;
        return walk_of(plan, 0, n, d, o, kKeptChunk, states, bin_ptr, bin_pmax, bin_log_keep, always_off, pack, 2, 0, 0, {}, {}, {},
                       {}, -1, isa, &out, false, 1);
    };
    if (item == 1) return whole_call<uint8_t>(width, states, shots, rest, used, nd, draw);
    return whole_call<int64_t>(width, states, shots, rest, used, nd, draw);
}

std::shared_ptr<const void> wide_plan(nb::handle dem, const I64_1& bin_ptr, const F64_1& bin_pmax, const F64_1& bin_log_keep,
                                      int64_t n_always, const WideAxes& axes, int64_t nd, int64_t n_real) {
    const Plan& plan = nb::cast<const Plan&>(dem);
    const int64_t n_bins = static_cast<int64_t>(bin_pmax.shape(0));
    if (!plan.masked || plan.d != 2 || !plan.tab_info.empty() || plan.has_zero_entry || n_bins < 1 || n_bins > kKeptBins ||
        static_cast<int64_t>(bin_ptr.shape(0)) != n_bins + 1 || static_cast<int64_t>(bin_log_keep.shape(0)) != n_bins ||
        static_cast<int64_t>(plan.bin_ptr.size()) != n_bins + 1 || plan.max_target >= n_real + 256 ||
        !std::equal(plan.bin_ptr.begin(), plan.bin_ptr.end(), bin_ptr.data()))
        return nullptr;
    for (int64_t b = 0; b < n_bins; ++b) {
        const double pmax = bin_pmax.data()[b], lk = bin_log_keep.data()[b];
        if (!(pmax > 0.0 && pmax < 1.0) || !(lk < 0.0) || !std::isfinite(lk)) return nullptr;
    }
    auto wide = std::make_shared<WidePlan>();
    KeptPlan& kept = wide->walk;
    if (!lane_bins(plan, bin_ptr.data(), bin_pmax.data(), bin_log_keep.data(), n_bins, n_always, kKeptChunk, kept.bins))
        return nullptr;
    kept.n_bins = static_cast<int>(n_bins);
    kept.axes.size = 0;
    kept.meta8 = plan.meta8;
    for (int64_t b = 0; b < n_bins; ++b) kept.candidates += bin_pmax.data()[b] * static_cast<double>(kept.bins[b].n_b * kKeptChunk);
    wide->axes = axes;
    wide->nd = nd;
    const size_t n = static_cast<size_t>(plan.n_mech);
    kept.offsets.resize(n);
    kept.info.resize(n);
    wide->flips.foff.resize(n);
    using Pattern = std::array<uint64_t, 8>;
    const auto from = chain_ends(axes);
    struct Hash {
        size_t operator()(const Pattern& p) const {
            uint64_t h = 0;
            for (const uint64_t w : p) h = (std::rotl(h, 29) ^ w) * 0x9E3779B97F4A7C15ull;
            return static_cast<size_t>(h ^ h >> 32);
        }
    };
    std::vector<Pattern> patterns(1);  // the first one is empty
    std::unordered_map<Pattern, uint16_t, Hash> known;
    known.reserve(n);
    for (int64_t b = 0; b < n_bins; ++b) {
        for (size_t k = static_cast<size_t>(bin_ptr.data()[b]); k < static_cast<size_t>(bin_ptr.data()[b + 1]); ++k) {
            const uint32_t gens = plan.meta8[k] & kMetaSlow, cls = plan.meta8[k] >> kMetaShift;
            if (gens > 6 || wide->which.size() >= (size_t{1} << 31)) return nullptr;
            kept.offsets[k] = static_cast<uint32_t>(wide->which.size());
            kept.info[k] = uint64_t{kept.offsets[k]} << 32 | static_cast<uint64_t>(kept.bins[b].coin[cls]) << 16 | cls << 8 | ((1u << gens) - 1);
            Pattern of[6]{};
            uint32_t chained = 0;  // the generators that flip a position
            const size_t count = wide->flips.flip.size();
            wide->flips.foff[k] = static_cast<uint32_t>(count);
            wide->flips.flip.push_back(0);
            const uint32_t* const fl = plan.flip.data() + plan.foff[k];
            for (uint32_t j = 1; j <= fl[0]; ++j) {
                const int64_t t = static_cast<int64_t>(fl[j] >> 5) - n_real;
                if (t < 0) {
                    wide->flips.flip.push_back(fl[j]);
                    ++wide->flips.flip[count];
                    continue;
                }
                Pattern& to = of[fl[j] & 31];
                for (size_t w = 0; w < 4; ++w) to[w] ^= from[static_cast<size_t>(t)][w];
                to[static_cast<size_t>(4 + (t >> 6))] |= uint64_t{1} << (t & 63);
                chained |= 1u << (fl[j] & 31);
            }
            const size_t first = wide->which.size();
            wide->which.resize(first + (size_t{1} << gens));
            if (!chained) continue;
            std::array<Pattern, 64> sums;
            sums[0] = {};
            for (uint32_t m = 1; m < 1u << gens; ++m) {
                const Pattern &rest = sums[m & (m - 1)], &one = of[std::countr_zero(m)];
                Pattern& sum = sums[m];
                for (size_t w = 0; w < 8; ++w) sum[w] = w < 4 ? rest[w] ^ one[w] : rest[w] | one[w];
                if (!(m & chained)) continue;
                const auto [found, fresh] = known.try_emplace(sum, static_cast<uint16_t>(patterns.size()));
                if (fresh) {
                    if (patterns.size() == size_t{1} << 16) return nullptr;
                    patterns.push_back(sum);
                }
                wide->which[first + m] = found->second;
            }
        }
    }
    fill_fix(wide->flips);
    kept.store.resize(8 * patterns.size() + 8);
    uint64_t* to = kept.store.data();
    while (reinterpret_cast<uintptr_t>(to) % 64) ++to;
    kept.words = to;
    for (const Pattern& p : patterns) to = std::copy(p.begin(), p.end(), to);
    return wide;
}

void wide_rows(const void* made, const uint64_t* states, int64_t n, const WideRows& rows, const WideTurn& turn,
               const std::string& isa) {
    const WidePlan& plan = *static_cast<const WidePlan*>(made);
    const int level = walk_level(isa);
    std::vector<uint64_t> list[kKeptGroups * kKeptLanes];
    uint64_t* at[kKeptGroups * kKeptLanes];
    for (int l = 0; l < kKeptGroups * kKeptLanes; ++l) {
        list[l].resize(plan.walk.info.size() + static_cast<size_t>(2 * plan.walk.candidates) + 64);
        at[l] = list[l].data();
    }
    uint64_t turned[kKeptGroups * kKeptLanes][4];
    const auto draw = [&](const auto& sink) {
        walk_kept_words<2>(plan.walk, states, n, WideOut<std::decay_t<decltype(sink)>>{&plan, sink, rows.det, rows.obs, rows.ds, rows.os, &turn, list, at, turned},
                           level, kKeptChunk);
    };
    const auto dense = [&](auto zero) {
        using T = decltype(zero);
        const int64_t size = sizeof(T);
        draw(LaneDenseSink<T>{reinterpret_cast<T*>(rows.det), reinterpret_cast<T*>(rows.obs), rows.ds / size, rows.os / size, plan.nd, plan.flips.fix_len});
    };
    if (rows.item == 1) return dense(uint8_t{0});
    if (rows.item == 2) return dense(uint16_t{0});
    if (rows.item == 4) return dense(uint32_t{0});
    if (rows.item == 8) return dense(uint64_t{0});
    const LaneBitsSink bits{rows.det, rows.obs, rows.ds, rows.os, plan.nd};
    if (!word_lists(plan.flips, plan.nd, rows.os)) return draw(bits);
    with_word_sink(plan.flips, bits, draw);
}

Logs logs_with(const std::string& isa) {
    if (!tables_set()) return nullptr;
#if SDIM_WALK_X86
    const int level = walk_level(isa);
    if (level == kLevelAvx512) return [](const uint64_t* r, double* out, int64_t n) { ln_batch_avx512(g_tables, r, out, n); };
    if (level == kLevelAvx2) return [](const uint64_t* r, double* out, int64_t n) { ln_batch_avx2(g_tables, r, out, n); };
#endif
    return [](const uint64_t* r, double* out, int64_t n) { ln_batch_scalar(g_tables, r, out, n); };
}

bool walk(nb::handle plan, int64_t c_lo, int64_t c_hi, const Rows& det, const Rows& obs, int64_t chunk,
          const U64_2& states, const I64_1& bin_ptr, const F64_1& bin_pmax, const F64_1& bin_log_keep,
          const I64_1& always_off, const Pack& pack, int64_t d, uint64_t thresh, uint64_t nprime,
          const I64_2& tab_info, const U64_1& tab_keep, const I64_1& tab_alias, const U64_1& tab_coef,
          int64_t bits_nd, const std::string& isa) {
    return walk_of(nb::cast<const Plan&>(plan), c_lo, c_hi, det, obs, chunk, states, bin_ptr, bin_pmax, bin_log_keep,
                    always_off, pack, d, thresh, nprime, tab_info, tab_keep, tab_alias, tab_coef, bits_nd, isa);
}

}  // namespace sdim_walk

// Test hook: how often on_team runs each of n tasks when the start of thread `fail_start` (from 1 on, 0 for none) throws
// std::bad_alloc, and task `fail_task` (from 0 on, -1 for none) throws std::runtime_error. With `interrupted`, every
// task of another thread than the caller's throws std::runtime_error once the caller has a task, and that one throws
// std::invalid_argument after one of them has, as when only the caller runs a signal handler.
std::vector<int64_t> team_test(int64_t n, int64_t threads, int64_t fail_start, int64_t fail_task, bool interrupted) {
    if (n < 0) throw nb::value_error("team_test: n is negative");
    std::vector<std::atomic<int64_t>> runs(static_cast<size_t>(n));
    {
        nb::gil_scoped_release release;
        int64_t started = 0;
        const auto caller = std::this_thread::get_id();
        std::atomic<bool> taken{false}, thrown{false};  // the caller has a task, another thread threw
        sdim_native::on_team(
            n, threads,
            [&](int64_t i) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));  // so that all threads take tasks
                if (i == fail_task) throw std::runtime_error("team_test: the task fails");
                if (interrupted && std::this_thread::get_id() != caller) {
                    for (int k = 0; !taken && k < 50000; k++) std::this_thread::sleep_for(std::chrono::microseconds(200));
                    thrown = true;
                    throw std::runtime_error("team_test: interrupted");
                }
                if (interrupted) {
                    taken = true;
                    for (int k = 0; !thrown && k < 50000; k++) std::this_thread::sleep_for(std::chrono::microseconds(200));
                    throw std::invalid_argument("team_test: the caller's");
                }
                ++runs[static_cast<size_t>(i)];
            },
            [&](std::vector<std::thread>& team, const auto& work) {
                if (++started == fail_start) throw std::bad_alloc();
                team.emplace_back(work);
            });
    }
    return {runs.begin(), runs.end()};
}

// Looks up a rotation three times in a TurnCache that had no memory for its second table the first time, for the
// tests. Returns whether that failed, and the third look-up found a rotation.
std::pair<bool, bool> turn_cache_test() {
    TurnCache cache;
    bool failed = false;
    try {
        cache.make_tables(64, [] { throw std::bad_alloc(); });
    } catch (const std::bad_alloc&) {
        failed = true;
    }
    const auto one = std::make_unique<sdim_magic::Axes>();  // a chain of one position
    sdim_magic::Axes& axes = *one;
    axes.size = axes.at[0].chain_end = axes.at[0].run_end = axes.at[0].span_end = 1;
    EntryView v;
    v.touched[0] = 1;
    const uint64_t hash = Turn::hash(v);
    const Turn* found = nullptr;
    for (int i = 0; i < 3; ++i) found = cache.find(axes, v, hash);
    return {failed, found != nullptr};
}

void register_dem_walk(nb::module_& m) {
    m.def("turn_cache_test", &turn_cache_test);
    m.def("team_test", &team_test, "n"_a, "threads"_a, "fail_start"_a, "fail_task"_a, "interrupted"_a = false);
    nb::class_<Plan>(m, "DemWalkPlan", "What dem_walk reads of a DEM sampler's arrays, made once per sampler.");
    m.def("dem_walk_tables", &set_tables, "ln_c"_a.noconvert(), "ln_c_lo"_a.noconvert(), "inv_c"_a.noconvert(),
          "inv_k_hi"_a.noconvert(), "inv_k_lo"_a.noconvert(), "ln2"_a, "ln2_lo"_a,
          "Hands over the tables of sdim._geometric's logarithms, once per process, before `dem_walk`.");
    m.def("dem_walk_plan", &make_plan, "info"_a.noconvert(), "pack"_a.noconvert(), "tab_info"_a.noconvert(),
          "always_off"_a.noconvert(), "bin_ptr"_a.noconvert(), "d"_a,
          "The DemWalkPlan of a sampler's arrays (see sdim.dem._sampler_arrays), or None when dem_walk does "
          "not take them.");
    m.def("magic_walk", &Reading<&magic_walk>::call, "plan"_a, "c_lo"_a, "c_hi"_a, "det"_a.noconvert(), "obs"_a.noconvert(),
          "chunk"_a, "states"_a.noconvert(), "bin_ptr"_a.noconvert(), "bin_pmax"_a.noconvert(),
          "bin_log_keep"_a.noconvert(), "always_off"_a.noconvert(), "pack"_a.noconvert(), "axes"_a, "isa"_a,
          "bits_nd"_a = -1, "threads"_a = 1,
          "Draw bounded qubit rotations in shot order, or return False without touching either output.");
    nb::class_<KeptPlan>(m, "MagicKeptPlan", "What magic_kept_draw reads of a sampler's arrays and one mask.")
        .def_prop_ro("_small_rows", [](const KeptPlan& p) { return p.small != nullptr; });
    nb::class_<KeptTail>(m, "MagicKeptTail", "The kept shots of the last block of a magic_kept_draw, for the next one.");
    m.def("magic_table_hashes", [](uint64_t low, uint64_t high) {
        const uint64_t odd[2]{low, high};
        EntryView one;
        one.value[0] = one.touched[0] = low;
        one.value[1] = one.touched[1] = high;
        return nb::make_tuple(OddMap::hash(odd), Turn::hash(one));
    }, "low"_a, "high"_a, "The hashes of the tables of a MagicKeptPlan for these 128 chain positions, for the tests.");
    m.def("magic_kept_plan", &magic_kept_plan, "plan"_a, "bin_ptr"_a.noconvert(), "bin_pmax"_a.noconvert(),
          "bin_log_keep"_a.noconvert(), "always_off"_a.noconvert(), "axes"_a, "mask"_a.noconvert(),
          "The MagicKeptPlan of the masked detectors, or None when magic_kept_draw does not take the model.");
    m.def("magic_kept_draw", &magic_kept_draw, "plan"_a, "states"_a.noconvert(), "c_lo"_a, "c_hi"_a, "isa"_a,
          "skip"_a = 0, "stop"_a = kKeptChunk, "head"_a = nb::none(), "keep"_a = false,
          "The shots of magic_walk on blocks of 256 shots, from shot `skip` of the first to shot `stop` - 1 of the last, in which every masked detector is 0: (their number, "
          "the places among them of the rows that are not zero, those rows, two words each). With `keep` a fourth item "
          "is the last block as a MagicKeptTail, which a call that starts in it takes as `head`, or None when `stop` "
          "is its end or it is the only block.");
    m.def("magic_lane_rows", &magic_lane_rows, "plan"_a, "states"_a.noconvert(), "c_lo"_a, "c_hi"_a, "det"_a.noconvert(),
          "obs"_a.noconvert(), "isa"_a, "bits_nd"_a = -1, "threads"_a = 1,
          "Write the shots of magic_walk on whole blocks of 256 shots into arrays, or return False.");
    m.def("magic_lane_call", &Reading<&magic_lane_call>::call, "plan"_a, "states"_a.noconvert(), "shots"_a, "rest"_a.none(), "used"_a,
          "nd"_a, "item"_a, "isa"_a, "threads"_a,
          "The rows (det, obs, rest) of the next shots of a sampler with a plan, after those left of its last block.");
    m.def("magic_kept_rows", &magic_kept_rows, "at"_a.noconvert(), "rows"_a.noconvert(), "det"_a.noconvert(), "obs"_a.noconvert(),
          "Write the rows of magic_kept_draw into zero arrays of detectors and observables.");
    m.def("dem_walk", &dem_walk, "plan"_a, "c_lo"_a, "c_hi"_a, "det"_a.noconvert(), "obs"_a.noconvert(), "chunk"_a,
          "states"_a.noconvert(), "bin_ptr"_a.noconvert(), "bin_pmax"_a.noconvert(), "bin_log_keep"_a.noconvert(),
          "always_off"_a.noconvert(), "pack"_a.noconvert(), "d"_a, "thresh"_a, "nprime"_a,
          "tab_info"_a.noconvert(), "tab_keep"_a.noconvert(), "tab_alias"_a.noconvert(), "tab_coef"_a.noconvert(),
          "bits_nd"_a, "isa"_a, "dirty"_a = false,
          "sdim.dem._sample_chunks (bits_nd < 0) or _sample_chunks_bits (bits_nd = the number of detectors) "
          "on blocks c_lo .. c_hi - 1 of zero rows: the same rows, byte for byte. With dirty the rows may hold "
          "anything before. Returns False, with nothing but zeros written, when an argument has a shape, dtype or value the walk does not take (a pack other than "
          "the plan's, rows narrower than its targets, tables other than its own, bins or constants that "
          "_sampler_arrays does not make; the caller then runs numba).");
}
