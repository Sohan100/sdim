// The kernel of the event sampler at q > 2, with rows of residues. docs/design/noise-events.md has the rules that fix every
// value, and sdim/_poisson_kernel.py is the same kernel in numba.
#include "poisson_rows.hpp"

#include "poisson_lanes.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

namespace sdim_native {
namespace {

using namespace lanes;

// Products mod q of a residue and the value of an entry. At odd q the values are in Montgomery form.
struct Odd {
    uint64_t q, nprime;

    SDIM_PR_INLINE uint64_t times(uint64_t a, uint64_t value) const {
        const uint64_t t = a * value;
        const uint64_t m = (t & 0xFFFFFFFFu) * nprime & 0xFFFFFFFFu;
        const uint64_t r = (t + m * q) >> 32;
        return std::min(r, r - q);
    }
};

struct Even {
    uint64_t q, nprime;

    SDIM_PR_INLINE uint64_t times(uint64_t a, uint64_t value) const { return a * value % q; }
};

// floor(x * y / 2**64) for y < 2**32.
SDIM_PR_INLINE uint64_t high(uint64_t x, uint64_t y) {
    return ((x >> 32) * y + ((x & 0xFFFFFFFFu) * y >> 32)) >> 32;
}

template <class T, class Mod>
SDIM_PR_INLINE void add_entries(T* row, const uint64_t* e, int64_t n, uint64_t a, const Mod& mod) {
    for (int64_t k = 0; k < n; ++k) {
        T& to = row[e[k] & 0xFFFFFFFFu];
        const uint64_t sum = to + mod.times(a, e[k] >> 32);
        to = static_cast<T>(std::min(sum, sum - mod.q));
    }
}

// Lines whose sources all have kSize entries.
template <int kSize, class T, class Mod>
void add_lines(uint8_t* out, const uint64_t* entry, const Where& w, const uint64_t* words, const Round& at, int n,
               const int* which, const Mod& mod) {
    for (int j = 0; j < n; ++j) {
        const int i = which ? which[j] : j;
        const uint64_t a = 1 + high(w.values(words, i)[0], mod.q - 1);
        add_entries(reinterpret_cast<T*>(out + at.base[j]), entry + static_cast<size_t>(at.source[j]) * kSize, kSize, a,
                    mod);
    }
}

// The same with the products of kBatch entries at a time, if V has them and q is odd.
template <class V, class T, class Mod>
SDIM_PR_INLINE void add_long(T* row, const uint64_t* e, int64_t n, uint64_t a, const Mod& mod) {
    if constexpr (V::kProducts && std::is_same_v<Mod, Odd>) {
        constexpr int kBatch = 8;
        const auto q = static_cast<uint32_t>(mod.q);
        for (; n >= kBatch; n -= kBatch, e += kBatch) {
            alignas(32) uint32_t by[kBatch];
            V::products(e, a, mod.q, mod.nprime, by);
            for (int k = 0; k < kBatch; ++k) {
                T& to = row[static_cast<uint32_t>(e[k])];
                const uint32_t sum = to + by[k];
                to = static_cast<T>(std::min(sum, sum - q));
            }
        }
    }
    add_entries(row, e, n, a, mod);
}

// Any other sources, whose rows are lists of entries.
template <class V, class T, class Mod>
void add_lists(const EventPlanQ& p, const int64_t* f, const Where& w, const uint64_t* words, const Round& at, int n,
               const int* which, Seen& seen, uint8_t* out, const Mod& mod, LongAdds& later) {
    const int64_t rank = f[kRank];
    // factor * row number `of` of `entries` for the event at `base`, now or with the others of its shot.
    const auto add = [&](uint64_t base, int64_t of, uint64_t factor) {
        if (p.long_rows && p.long_rows->number(static_cast<size_t>(of)) >= 0) {
            later.add(base / static_cast<uint64_t>(p.stride), p.long_rows->number(static_cast<size_t>(of)), factor);
        } else {
            add_long<V>(reinterpret_cast<T*>(out + base), p.entry + p.entries[of], p.entries[of + 1] - p.entries[of], factor, mod);
        }
    };
    for (int j = 0; j < n; ++j) {
        const int i = which ? which[j] : j;
        const auto source = static_cast<int64_t>(at.source[j]);
        const uint64_t* value = w.values(words, i);
        const int64_t row = f[kRow] + source * rank;
        if (f[kKind] == kLine) {
            add(at.base[j], row, 1 + high(value[0], mod.q - 1));
            continue;
        }
        const uint64_t* factor = nullptr;
        if (f[kKind] == kOnce) {
            factor = first_event_factors(p, f, w, at, j, value[0], seen);
            if (!factor) {
                continue;
            }
        }
        uint64_t x = 0;
        for (int64_t r = 0; r < rank; ++r) {
            uint64_t a;
            if (factor) {
                a = factor[r];
            } else {
                if (r % p.per_word == 0) {
                    x = value[kLanes * (r / p.per_word)];
                }
                a = high(x, mod.q);
                x *= mod.q;
            }
            if (a) {
                add(at.base[j], row + r, a);
            }
        }
    }
}

// Up to this q the sum of four products of residues fits in 16 bits.
constexpr uint64_t kSmallResidue = 128;

// Whether a block can have matrices.
bool has_matrices(const EventPlanQ& p, const int64_t* f) {
    return (f[kKind] == kSpan || f[kKind] == kOnce) && f[kRank] >= 2 && f[kRank] <= 4 && !f[kEvery] &&
           (p.q <= kSmallResidue || p.q % 2 != 0);
}

// The targets that a source has room for, for a number of them that a loop adds.
constexpr int room_for(int targets) { return targets <= 4 ? 4 : targets <= 8 ? 8 : 16; }

SDIM_PR_INLINE void prefetch(const uint8_t* at) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(at);
#else
    (void)at;
#endif
}

// The source of the event that is this far ahead is brought into the cache.
constexpr int kAhead = 12;

struct alignas(64) Factors {
    uint32_t a[4][kEvents];  // of row t for each event
};

// The factors of the rows of n events, 0 for an event that does not count. The events are number which[0], which[1], ... of
// the round, in increasing order, or all of the first n.
SDIM_PR_INLINE void find_factors(const EventPlanQ& p, const int64_t* f, const Where& w, const uint64_t* words,
                                 const Round& at, int n, const int* which, Seen& seen, Factors& to) {
    const auto rank = static_cast<int>(f[kRank]);
    if (f[kKind] == kOnce) {
        for (int i = 0; i < n; ++i) {
            const uint64_t* factor = first_event_factors(p, f, w, at, i, w.values(words, which ? which[i] : i)[0], seen);
            for (int t = 0; t < rank; ++t) {
                to.a[t][i] = factor ? static_cast<uint32_t>(factor[t]) : 0;
            }
        }
        return;
    }
    constexpr uint64_t kLow = 0xFFFFFFFFu;
    const int end = which && n ? which[n - 1] + 1 : n;
    for (int i = 0; i < end; i += kLanes) {
        const uint64_t* value = w.values(words, i);
        uint64_t x[kLanes];
        for (int t = 0; t < rank; ++t) {
            if (t % p.per_word == 0) {
                std::memcpy(x, value + kLanes * (t / p.per_word), sizeof x);
            }
            uint32_t* a = to.a[t] + i;
            for (int lane = 0; lane < kLanes; ++lane) {
                const uint64_t low = (x[lane] & kLow) * p.q, high = (x[lane] >> 32) * p.q + (low >> 32);
                a[lane] = static_cast<uint32_t>(high >> 32);
                x[lane] = high << 32 | (low & kLow);
            }
        }
    }
    for (int t = 0; which && t < rank; ++t) {
        for (int i = 0; i < n; ++i) {
            to.a[t][i] = to.a[t][which[i]];
        }
    }
}

// What a combine function reads: the records of a block, the sources of n events and their factors.
struct Records {
    const uint8_t* first;
    size_t size;
    const uint32_t* source;
    const Factors* by;
    int n;
    uint32_t q, nprime;

    const uint8_t* at(int i) const { return first + source[i] * size; }

    // The values of the source of event i. This also brings a later record into the cache.
    SDIM_PR_INLINE const uint8_t* values(int i, int room) const {
        if (i + kAhead < n) {
            prefetch(at(i + kAhead));
        }
        return at(i) + 4 * room;
    }
};

// Combine functions. small<kRoom, kRows> writes for each event kRoom sums of kRows values times their factors, mod
// q <= kSmallResidue. The quotient by inverse = floor(2**16 / q) is at most 1 too small. large does the same for
// odd q < 2**31 and values in Montgomery form. Its sums are below 4 q**2, so their high halves are below 2 q.
struct PlainSums : Scalar {
    static constexpr Isa kIsa = Isa::scalar;
    static constexpr bool kProducts = false;
    template <int kRoom, int kRows>
    static void small(const Records& r, uint16_t* sums) {
        const uint32_t inverse = 65536 / r.q;
        for (int i = 0; i < r.n; ++i, sums += kRoom) {
            const uint8_t* value = r.values(i, kRoom);
            for (int k = 0; k < kRoom; ++k) {
                uint32_t sum = 0;
                for (int t = 0; t < kRows; ++t) {
                    sum += r.by->a[t][i] * value[t * kRoom + k];
                }
                const uint32_t rest = sum - (sum * inverse >> 16) * r.q;
                sums[k] = static_cast<uint16_t>(std::min(rest, rest - r.q));
            }
        }
    }

    template <int kRoom, int kRows>
    static void large(const Records& r, uint32_t* sums) {
        for (int i = 0; i < r.n; ++i, sums += kRoom) {
            uint32_t value[kRows * kRoom];
            std::memcpy(value, r.values(i, kRoom), sizeof value);
            for (int k = 0; k < kRoom; ++k) {
                uint64_t sum = 0;
                for (int t = 0; t < kRows; ++t) {
                    sum += static_cast<uint64_t>(r.by->a[t][i]) * value[t * kRoom + k];
                }
                const uint64_t top = static_cast<uint64_t>(r.q) << 32;
                sum = sum >= top ? sum - top : sum;
                const uint32_t m = static_cast<uint32_t>(sum) * r.nprime;
                const auto high = static_cast<uint32_t>((sum + static_cast<uint64_t>(m) * r.q) >> 32);
                sums[k] = std::min(high, high - r.q);
            }
        }
    }
};

#if defined(SDIM_PR_X86)
struct Avx2Sums : Avx2 {
    static constexpr Isa kIsa = Isa::avx2;
    static constexpr bool kProducts = true;

    // a times the values of 8 entries, mod q.
    SDIM_PR_TARGET("avx2") static void products(const uint64_t* e, uint64_t a, uint64_t q, uint64_t nprime, uint32_t* to) {
        const __m256i by = _mm256_set1_epi64x(static_cast<int64_t>(a)), n = _mm256_set1_epi64x(static_cast<int64_t>(nprime)),
                      all = _mm256_set1_epi64x(static_cast<int64_t>(q));
        const auto four = [&](const uint64_t* from) SDIM_PR_TARGET("avx2") {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from));
            const __m256i t = _mm256_mul_epu32(_mm256_srli_epi64(x, 32), by);
            const __m256i sum = _mm256_add_epi64(t, _mm256_mul_epu32(_mm256_mul_epu32(t, n), all));      // its low halves are 0
            return _mm256_min_epu32(sum, _mm256_sub_epi64(sum, _mm256_slli_epi64(all, 32)));
        };
        // The high halves of 0 .. 3 and 4 .. 7, as 0 4 1 5 2 6 3 7, then in order.
        const __m256i both = _mm256_blend_epi32(_mm256_srli_epi64(four(e), 32), four(e + 4), 0xAA);
        _mm256_store_si256(reinterpret_cast<__m256i*>(to),
                           _mm256_permutevar8x32_epi32(both, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7)));
    }

    template <int kRoom, int kRows>
    SDIM_PR_TARGET("avx2") static void small(const Records& r, uint16_t* sums) {
        const auto q = static_cast<short>(r.q), inverse = static_cast<short>(65536 / r.q);
        for (int i = 0; i < r.n; ++i, sums += kRoom) {
            const uint8_t* value = r.values(i, kRoom);
            if constexpr (kRoom == 16) {
                __m256i sum = _mm256_setzero_si256();
                for (int t = 0; t < kRows; ++t) {
                    const __m256i v = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(value + 16 * t)));
                    sum = _mm256_add_epi16(sum, _mm256_mullo_epi16(v, _mm256_set1_epi16(static_cast<short>(r.by->a[t][i]))));
                }
                const __m256i quotient = _mm256_mulhi_epu16(sum, _mm256_set1_epi16(inverse));
                const __m256i rest = _mm256_sub_epi16(sum, _mm256_mullo_epi16(quotient, _mm256_set1_epi16(q)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums),
                                    _mm256_min_epu16(rest, _mm256_sub_epi16(rest, _mm256_set1_epi16(q))));
            } else {
                __m128i sum = _mm_setzero_si128();
                for (int t = 0; t < kRows; ++t) {
                    __m128i v;
                    if constexpr (kRoom == 8) {
                        v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(value + 8 * t));
                    } else {
                        int32_t four;
                        std::memcpy(&four, value + 4 * t, 4);
                        v = _mm_cvtsi32_si128(four);
                    }
                    const __m128i a = _mm_set1_epi16(static_cast<short>(r.by->a[t][i]));
                    sum = _mm_add_epi16(sum, _mm_mullo_epi16(_mm_cvtepu8_epi16(v), a));
                }
                const __m128i quotient = _mm_mulhi_epu16(sum, _mm_set1_epi16(inverse));
                __m128i rest = _mm_sub_epi16(sum, _mm_mullo_epi16(quotient, _mm_set1_epi16(q)));
                rest = _mm_min_epu16(rest, _mm_sub_epi16(rest, _mm_set1_epi16(q)));
                if constexpr (kRoom == 8) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sums), rest);
                } else {
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(sums), rest);
                }
            }
        }
    }

    template <int kRoom, int kRows>
    SDIM_PR_TARGET("avx2") static void large(const Records& r, uint32_t* sums) {
        const __m256i q = _mm256_set1_epi64x(r.q), top = _mm256_slli_epi64(q, 32);
        const __m256i nprime = _mm256_set1_epi64x(r.nprime);
        const __m256i evens = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        for (int i = 0; i < r.n; ++i, sums += kRoom) {
            const uint8_t* value = r.values(i, kRoom);
            for (int k = 0; k < kRoom; k += 4) {
                __m256i sum = _mm256_setzero_si256();
                for (int t = 0; t < kRows; ++t) {
                    const __m256i v = _mm256_cvtepu32_epi64(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(value + 4 * (t * kRoom + k))));
                    const __m256i a = _mm256_set1_epi32(static_cast<int>(r.by->a[t][i]));
                    sum = _mm256_add_epi64(sum, _mm256_mul_epu32(v, a));
                }
                sum = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, top));
                const __m256i m = _mm256_mul_epu32(sum, nprime);
                const __m256i high = _mm256_srli_epi64(_mm256_add_epi64(sum, _mm256_mul_epu32(m, q)), 32);
                const __m256i rest = _mm256_min_epu32(high, _mm256_sub_epi32(high, q));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(sums + k),
                                 _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(rest, evens)));
            }
        }
    }
};

struct Avx512Sums : Avx512 {
    static constexpr Isa kIsa = Isa::avx512;
    static constexpr bool kProducts = true;
    SDIM_PR_TARGET("avx2") static void products(const uint64_t* e, uint64_t a, uint64_t q, uint64_t nprime, uint32_t* to) {
        Avx2Sums::products(e, a, q, nprime, to);
    }

    template <int kRoom, int kRows>
    SDIM_PR_TARGET(SDIM_PR_512) static void small(const Records& r, uint16_t* sums) {
        Avx2Sums::small<kRoom, kRows>(r, sums);
    }

    template <int kRoom, int kRows>
    SDIM_PR_TARGET(SDIM_PR_512) static void large(const Records& r, uint32_t* sums) {
        if constexpr (kRoom == 4) {
            Avx2Sums::large<kRoom, kRows>(r, sums);
        } else {
            const __m512i q = _mm512_set1_epi64(r.q), top = _mm512_slli_epi64(q, 32);
            const __m512i nprime = _mm512_set1_epi64(r.nprime);
            for (int i = 0; i < r.n; ++i, sums += kRoom) {
                const uint8_t* value = r.values(i, kRoom);
                for (int k = 0; k < kRoom; k += 8) {
                    __m512i sum = _mm512_setzero_si512();
                    for (int t = 0; t < kRows; ++t) {
                        const __m512i v = _mm512_cvtepu32_epi64(
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(value + 4 * (t * kRoom + k))));
                        const __m512i a = _mm512_set1_epi32(static_cast<int>(r.by->a[t][i]));
                        sum = _mm512_add_epi64(sum, _mm512_mul_epu32(v, a));
                    }
                    sum = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, top));
                    const __m512i m = _mm512_mul_epu32(sum, nprime);
                    const __m512i high = _mm512_srli_epi64(_mm512_add_epi64(sum, _mm512_mul_epu32(m, q)), 32);
                    const __m512i rest = _mm512_min_epu32(high, _mm512_sub_epi32(high, q));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums + k), _mm512_cvtepi64_epi32(rest));
                }
            }
        }
    }
};
#elif defined(SDIM_PR_NEON)
struct NeonSums : Neon {
    static constexpr Isa kIsa = Isa::neon;
    static constexpr bool kProducts = false;
    template <int kRoom, int kRows>
    static void small(const Records& r, uint16_t* sums) {
        const auto q = static_cast<uint16_t>(r.q), inverse = static_cast<uint16_t>(65536 / r.q);
        for (int i = 0; i < r.n; ++i, sums += kRoom) {
            const uint8_t* value = r.values(i, kRoom);
            for (int k = 0; k < kRoom; k += 8) {
                uint16x8_t sum = vdupq_n_u16(0);
                for (int t = 0; t < kRows; ++t) {
                    uint8x8_t v;
                    if constexpr (kRoom == 4) {
                        uint32_t four;
                        std::memcpy(&four, value + 4 * t, 4);
                        v = vcreate_u8(four);
                    } else {
                        v = vld1_u8(value + t * kRoom + k);
                    }
                    sum = vmlal_u8(sum, v, vdup_n_u8(static_cast<uint8_t>(r.by->a[t][i])));
                }
                const uint16x8_t quotient = vcombine_u16(vshrn_n_u32(vmull_n_u16(vget_low_u16(sum), inverse), 16),
                                                         vshrn_n_u32(vmull_n_u16(vget_high_u16(sum), inverse), 16));
                uint16x8_t rest = vsubq_u16(sum, vmulq_n_u16(quotient, q));
                rest = vminq_u16(rest, vsubq_u16(rest, vdupq_n_u16(q)));
                if constexpr (kRoom == 4) {
                    vst1_u16(sums, vget_low_u16(rest));
                } else {
                    vst1q_u16(sums + k, rest);
                }
            }
        }
    }

    template <int kRoom, int kRows>
    static void large(const Records& r, uint32_t* sums) {
        const uint32x2_t q = vdup_n_u32(r.q), nprime = vdup_n_u32(r.nprime);
        const uint64x2_t top = vdupq_n_u64(static_cast<uint64_t>(r.q) << 32);
        for (int i = 0; i < r.n; ++i, sums += kRoom) {
            const uint8_t* value = r.values(i, kRoom);
            for (int k = 0; k < kRoom; k += 2) {
                uint64x2_t sum = vdupq_n_u64(0);
                for (int t = 0; t < kRows; ++t) {
                    const uint32x2_t v = vreinterpret_u32_u8(vld1_u8(value + 4 * (t * kRoom + k)));
                    sum = vmlal_u32(sum, v, vdup_n_u32(r.by->a[t][i]));
                }
                const uint32x4_t whole = vreinterpretq_u32_u64(sum);
                sum = vreinterpretq_u64_u32(vminq_u32(whole, vsubq_u32(whole, vreinterpretq_u32_u64(top))));
                const uint32x2_t m = vmul_u32(vmovn_u64(sum), nprime);
                const uint32x2_t high = vshrn_n_u64(vmlal_u32(sum, m, q), 32);
                vst1_u32(sums + k, vmin_u32(high, vsub_u32(high, q)));
            }
        }
    }
};
#endif

// The events of a block with matrices: kAdd targets, in records with room for more.
template <class V, int kAdd, int kRows, class T, bool kSmall>
SDIM_PR_INLINE void add_grid(const EventPlanQ& p, const SourceGrid::Block& g, const Round& at, int n,
                             const Factors& by, uint8_t* out) {
    constexpr int kRoom = room_for(kAdd);
    const auto q = static_cast<uint32_t>(p.q);
    const Records r{p.grid->bytes.data() + g.first, static_cast<size_t>(g.size), at.source, &by, n, q,
                    static_cast<uint32_t>(p.nprime)};
    alignas(64) std::conditional_t<kSmall, uint16_t, uint32_t> sums[kEvents * kRoom];
    if constexpr (kSmall) {
        V::template small<kRoom, kRows>(r, sums);
    } else {
        V::template large<kRoom, kRows>(r, sums);
    }
    for (int i = 0; i < n; ++i) {
        const uint8_t* target = r.at(i);
        T* row = reinterpret_cast<T*>(out + at.base[i]);
        for (int k = 0; k < kAdd; ++k) {
            uint32_t to;
            std::memcpy(&to, target + 4 * k, 4);
            const uint32_t x = static_cast<uint32_t>(row[to]) + sums[i * kRoom + k];
            row[to] = static_cast<T>(std::min(x, x - q));
        }
    }
}

template <class V, class T, bool kSmall>
SDIM_PR_INLINE void add_matrices(const EventPlanQ& p, const SourceGrid::Block& g, const Round& at, int n,
                                 const Factors& by, uint8_t* out) {
    switch (g.targets + g.rows) {
        case 4 + 2: return add_grid<V, 4, 2, T, kSmall>(p, g, at, n, by, out);
        case 4 + 4: return add_grid<V, 4, 4, T, kSmall>(p, g, at, n, by, out);
        case 6 + 4: return add_grid<V, 6, 4, T, kSmall>(p, g, at, n, by, out);
        case 8 + 4: return add_grid<V, 8, 4, T, kSmall>(p, g, at, n, by, out);
        default: return add_grid<V, 16, 4, T, kSmall>(p, g, at, n, by, out);
    }
}

// Adds the events of one round. A struct and not a lambda, so that it is always compiled for the instruction set of its
// caller.
template <class V, class T, class Mod>
struct Add {
    const EventPlanQ& p;
    Mod mod;
    LongAdds& later;
    Isa isa;

    // Brings what waits to the rows at `tile`.
    void flush(uint8_t* tile) const {
        later.flush(*p.long_rows, reinterpret_cast<T*>(tile), p.stride / static_cast<int64_t>(sizeof(T)), isa,
                    [&](const LongAdd& a, T* row) {
                        const int64_t* own = p.entries + p.long_rows->set(a.row);
                        add_long<V>(row, p.entry + own[0], own[1] - own[0], a.factor, mod);
                    });
    }

    SDIM_PR_INLINE void operator()(const int64_t* f, const Where& w, const uint64_t* words, const Round& at, int n,
                                   const int* which, Seen& seen, uint8_t* tile) const {
        // Few events of a round are faster one by one.
        if (p.grid && (!which || (n && 4 * n > which[n - 1]))) {
            const SourceGrid::Block& g = p.grid->blocks[static_cast<size_t>((f - p.blocks) / kBlockFields)];
            if (g.targets) {
                Factors by;
                std::memset(by.a[2], 0, 2 * sizeof by.a[2]);
                find_factors(p, f, w, words, at, n, which, seen, by);
                if (p.q <= kSmallResidue) {
                    add_matrices<V, T, true>(p, g, at, n, by, tile);
                } else {
                    add_matrices<V, T, false>(p, g, at, n, by, tile);
                }
                return;
            }
        }
        const uint64_t* entry = p.entry + f[kEntry];
        switch (f[kKind] == kLine ? f[kWidth] : 0) {
            case 1: return add_lines<1, T>(tile, entry, w, words, at, n, which, mod);
            case 2: return add_lines<2, T>(tile, entry, w, words, at, n, which, mod);
            case 4: return add_lines<4, T>(tile, entry, w, words, at, n, which, mod);
            case 6: return add_lines<6, T>(tile, entry, w, words, at, n, which, mod);
            case 8: return add_lines<8, T>(tile, entry, w, words, at, n, which, mod);
            default:
                add_lists<V, T>(p, f, w, words, at, n, which, seen, tile, mod, later);
                if (later.full()) flush(tile);
        }
    }
};

template <class V, class T, class Mod>
SDIM_PR_INLINE bool draw(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    LongAdds later;
    const Add<V, T, Mod> add{p, {p.q, p.nprime}, later, V::kIsa};
    const auto tiles = [&](int64_t at, int64_t some, uint8_t* to) {
        return draw_tiles<V>(p, at, some, to, few, [](const int64_t*) { return false; }, add);
    };
    if (!p.long_rows) return tiles(first, n, out);
    // What waits belongs to one tile.
    for (int64_t j = 0; j < n; ++j) {
        uint8_t* const tile = out + static_cast<size_t>(j) * static_cast<size_t>(p.shots * p.stride);
        if (!tiles(first + j, 1, tile)) return false;
        add.flush(tile);
    }
    return true;
}

// `draw` for the type of a row and the parity of q.
template <class V>
SDIM_PR_INLINE bool draw_typed(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    const bool odd = p.q % 2 != 0;
    if (p.q <= 1 << 8) {
        return odd ? draw<V, uint8_t, Odd>(p, first, n, out, few) : draw<V, uint8_t, Even>(p, first, n, out, few);
    }
    if (p.q <= 1 << 16) {
        return odd ? draw<V, uint16_t, Odd>(p, first, n, out, few) : draw<V, uint16_t, Even>(p, first, n, out, few);
    }
    return odd ? draw<V, uint32_t, Odd>(p, first, n, out, few) : draw<V, uint32_t, Even>(p, first, n, out, few);
}

#if defined(SDIM_PR_X86)
SDIM_PR_TARGET("avx2")
bool draw_avx2(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    return draw_typed<Avx2Sums>(p, first, n, out, few);
}

SDIM_PR_TARGET(SDIM_PR_512)
bool draw_avx512(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    return draw_typed<Avx512Sums>(p, first, n, out, few);
}
#endif

bool draw_with(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few, Isa isa) {
    switch (isa) {
#if defined(SDIM_PR_X86)
        case Isa::avx512: return draw_avx512(p, first, n, out, few);
        case Isa::avx2: return draw_avx2(p, first, n, out, few);
#elif defined(SDIM_PR_NEON)
        case Isa::neon: return draw_typed<NeonSums>(p, first, n, out, few);
#endif
        default: return draw_typed<PlainSums>(p, first, n, out, few);
    }
}

}  // namespace

namespace {

constexpr int kMostTargets = 16;

// Writes the record of the source whose rows are row[0] .. row[rank], with g.targets targets. False if it has more.
bool put_source(const EventPlanQ& p, const int64_t* row, int64_t rank, const SourceGrid::Block& g, bool small,
                uint32_t width, uint8_t* to) {
    const int room = room_for(g.targets);
    uint32_t target[kMostTargets], value[4 * kMostTargets] = {};
    int found = 0;
    for (int64_t r = 0; r < rank; ++r) {
        for (int64_t e = row[r]; e < row[r + 1]; ++e) {
            const auto at = static_cast<uint32_t>(p.entry[e]);
            const uint64_t v = p.entry[e] >> 32;
            int k = 0;
            while (k < found && target[k] != at) {
                ++k;
            }
            if (k == found) {
                if (found == g.targets) {
                    return false;
                }
                target[found++] = at;
            }
            value[r * room + k] = static_cast<uint32_t>(small && p.nprime ? Odd{p.q, p.nprime}.times(1, v) : v);
        }
    }
    // Columns near the first target that the source does not have, if the row is wide enough. Two additions to one column
    // in a row would make the CPU wait.
    uint32_t column = found ? target[0] / kMostTargets * kMostTargets : 0;
    for (uint32_t tries = 0; found < room; ++tries, column = column + 1 < width ? column + 1 : 0) {
        if (tries >= width || std::find(target, target + found, column) == target + found) {
            target[found++] = column;
        }
    }
    const auto columns = static_cast<size_t>(room), values = columns * static_cast<size_t>(g.rows);
    std::memcpy(to, target, 4 * columns);
    if (small) {
        std::copy(value, value + values, to + 4 * columns);
    } else {
        std::memcpy(to + 4 * columns, value, 4 * values);
    }
    return true;
}

}  // namespace

SourceGrid make_grid(const EventPlanQ& p, int64_t rows) {
    SourceGrid grid;
    grid.blocks.resize(static_cast<size_t>(p.n_blocks));
    const bool small = p.q <= kSmallResidue;
    const auto width = static_cast<uint32_t>(p.stride / residue_bytes(p.q));
    for (int64_t b = 0; b < p.n_blocks; ++b) {
        const int64_t* f = p.blocks + b * kBlockFields;
        const int64_t rank = f[kRank], end = b + 1 < p.n_blocks ? f[kBlockFields + kRow] : rows;
        if (!has_matrices(p, f)) {
            continue;
        }
        const int64_t n = (end - f[kRow]) / rank;
        const size_t first = grid.bytes.size();
        // The smallest shape that holds every source.
        for (const int targets : {4, 6, 8, kMostTargets}) {
            SourceGrid::Block g;
            g.targets = targets;
            g.rows = rank == 2 && targets == 4 ? 2 : 4;
            g.first = static_cast<int64_t>(first);
            g.size = static_cast<int64_t>(room_for(targets)) * (4 + g.rows * (small ? 1 : 4));
            grid.bytes.resize(first + static_cast<size_t>(n * g.size));
            int64_t i = 0;
            while (i < n && put_source(p, p.entries + f[kRow] + i * rank, rank, g, small, width,
                                       grid.bytes.data() + g.first + i * g.size)) {
                ++i;
            }
            if (i == n) {
                grid.blocks[static_cast<size_t>(b)] = g;
                break;
            }
        }
        if (grid.blocks[static_cast<size_t>(b)].targets == 0) {
            grid.bytes.resize(first);
        }
    }
    return grid;
}

namespace {

// use(b, first row, last row) for the blocks whose rows add_lists reads, if the matrices are not there.
template <class Use>
void for_lists(const EventPlanQ& p, int64_t rows, const Use& use) {
    for (int64_t b = 0; b < p.n_blocks; ++b) {
        const int64_t* f = p.blocks + b * kBlockFields;
        if (f[kKind] == kLine && f[kWidth]) continue;
        use(b, f[kRow], b + 1 < p.n_blocks ? f[kBlockFields + kRow] : rows);
    }
}

}  // namespace

std::unique_ptr<LongRows> make_long_rows(const EventPlanQ& p, int64_t rows) {
    auto made = std::make_unique<LongRows>(p.q, p.stride / residue_bytes(p.q), static_cast<size_t>(rows));
    const Odd odd{p.q, p.nprime};
    for_lists(p, rows, [&](int64_t, int64_t first, int64_t last) {
        for (int64_t r = first; r < last; ++r) {
            const int64_t begin = p.entries[r], end = p.entries[r + 1];
            if (!made->takes(end - begin)) continue;
            made->start(static_cast<size_t>(r), end - begin);
            for (int64_t e = begin; e < end; ++e) {
                const uint64_t v = p.entry[e] >> 32;
                made->put(static_cast<int64_t>(p.entry[e] & 0xFFFFFFFFu), p.nprime ? odd.times(1, v) : v);
            }
        }
    });
    if (made->empty()) made.reset();
    return made;
}

namespace {

double block_mean(const uint64_t* mean, int64_t b) {
    return static_cast<double>(mean[3 * b + 2]) + static_cast<double>(mean[3 * b + 1]) * 0x1p-64;
}

// To make a row takes about as long as an event saves with it.
constexpr double kRowPays = 2;

int64_t tiles_for(double sources, double events) {
    return sources == 0 ? INT64_MAX : static_cast<int64_t>(std::min(kRowPays * sources / std::max(events, 1e-9), 1e15));
}

}  // namespace

int64_t long_tiles(const EventPlanQ& p, int64_t rows) {
    const LongRows shape(p.q, p.stride / residue_bytes(p.q), 0);
    double sources = 0, events = 0;
    for_lists(p, rows, [&](int64_t b, int64_t first, int64_t last) {
        int64_t found = 0;
        for (int64_t r = first; r < last; ++r) found += shape.takes(p.entries[r + 1] - p.entries[r]);
        if (found) {
            sources += static_cast<double>(found);
            events += block_mean(p.mean, b) * static_cast<double>(p.shots) * static_cast<double>(found * p.blocks[b * kBlockFields + kRank]) /
                      static_cast<double>(last - first);
        }
    });
    return tiles_for(sources, events);
}

namespace {

// Whether the sources of a block at q = 2 get rows of bits: with masks for 16 columns or more, and one in 16 of all or more.
bool has_bit_rows(const int64_t* f, int64_t stride) { return f[kWidth] >= 16 && 2 * f[kWidth] >= stride; }

// The sources of a block. One with an event in every shot has a single source and 0 in kMany.
int64_t sources_of(const int64_t* f) { return f[kEvery] ? 1 : f[kMany] & 0xFFFFFFFF; }

// The mean number of events of a block in a tile.
double events_of(const int64_t* f, const uint64_t* mean, int64_t b, int64_t shots) {
    return (f[kEvery] ? 1.0 : block_mean(mean, b)) * static_cast<double>(shots);
}

template <class Entry>
std::unique_ptr<BitRows> bit_rows(const EventPlan2<Entry>& p) {
    auto made = std::make_unique<BitRows>();
    made->words = (p.stride + 7) / 8;
    made->first.assign(static_cast<size_t>(p.n_blocks), -1);
    for (int64_t b = 0; b < p.n_blocks; ++b) {
        const int64_t* f = p.blocks + b * kBlockFields;
        if (!has_bit_rows(f, p.stride)) continue;
        const int64_t many = sources_of(f), size = f[kWidth];
        const size_t first = made->bits.size();
        made->first[static_cast<size_t>(b)] = static_cast<int64_t>(first);
        made->bits.resize(first + static_cast<size_t>(4 * many * made->words));
        for (int64_t s = 0; s < many; ++s) {
            auto* rows = reinterpret_cast<uint8_t*>(made->bits.data() + first + static_cast<size_t>(4 * s * made->words));
            for (int64_t k = 0; k < size; ++k) {
                const Entry x = p.entry[f[kEntry] + s * size + k];
                for (int t = 0; t < 4; ++t) {
                    rows[static_cast<size_t>(8 * t * made->words) + static_cast<size_t>(x >> (kMaskBits + 3))] ^=
                        static_cast<uint8_t>(((x >> t) & 1) << ((x >> kMaskBits) & 7));
                }
            }
        }
    }
    return made;
}

}  // namespace

std::unique_ptr<BitRows> make_bit_rows(const EventPlan2<uint32_t>& plan) { return bit_rows(plan); }
std::unique_ptr<BitRows> make_bit_rows(const EventPlan2<uint64_t>& plan) { return bit_rows(plan); }

int64_t bit_tiles(const int64_t* blocks, int64_t n_blocks, const uint64_t* mean, int64_t shots, int64_t stride) {
    double sources = 0, events = 0;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t* f = blocks + b * kBlockFields;
        if (has_bit_rows(f, stride)) {
            sources += static_cast<double>(sources_of(f));
            events += events_of(f, mean, b, shots);
        }
    }
    return tiles_for(sources, events);
}

int64_t grid_tiles(const EventPlanQ& p, int64_t rows) {
    double sources = 0, events = 0;
    for (int64_t b = 0; b < p.n_blocks; ++b) {
        const int64_t* f = p.blocks + b * kBlockFields;
        if (has_matrices(p, f)) {
            const uint64_t* m = p.mean + 3 * b;
            const int64_t end = b + 1 < p.n_blocks ? f[kBlockFields + kRow] : rows;
            sources += static_cast<double>((end - f[kRow]) / f[kRank]);
            events += (static_cast<double>(m[2]) + static_cast<double>(m[1]) * 0x1p-64) * static_cast<double>(p.shots);
        }
    }
    // The time to make the matrix of a source, in units of what they save for one event. Measured on surface codes with
    // 6,000 to 650,000 sources. The lists of many sources are not in the caches, so there the matrices save more.
    const double pay = (p.q <= kSmallResidue ? 2.5 : 6.0) * std::min(1.0, std::sqrt(12000.0 / std::max(sources, 1.0)));
    return sources == 0 ? INT64_MAX : static_cast<int64_t>(std::min(pay * sources / std::max(events, 1e-9), 1e15));
}

int residue_bytes(uint64_t q) { return q <= 1 << 8 ? 1 : q <= 1 << 16 ? 2 : 4; }

bool draw_event_rows(const EventPlanQ& plan, int64_t first, int64_t n, uint8_t* out, Isa isa) {
    return draw_with(plan, first, n, out, nullptr, isa);
}

bool draw_few_rows(const EventPlanQ& plan, int64_t tile, int64_t first, int64_t n, uint8_t* out, Isa isa) {
    Few few;
    few.first = first;
    few.n = n;
    return draw_with(plan, tile, 1, out, &few, isa);
}

}  // namespace sdim_native
