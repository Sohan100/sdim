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
        return r >= q ? r - q : r;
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
        to = static_cast<T>(sum >= mod.q ? sum - mod.q : sum);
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

// Any other sources, whose rows are lists of entries.
template <class T, class Mod>
void add_lists(const EventPlanQ& p, const int64_t* f, const Where& w, const uint64_t* words, const Round& at, int n,
               const int* which, Seen& seen, uint8_t* out, const Mod& mod) {
    const int64_t rank = f[kRank];
    for (int j = 0; j < n; ++j) {
        const int i = which ? which[j] : j;
        const auto source = static_cast<int64_t>(at.source[j]);
        const uint64_t* value = w.values(words, i);
        const int64_t* row = p.entries + f[kRow] + source * rank;
        T* to = reinterpret_cast<T*>(out + at.base[j]);
        if (f[kKind] == kLine) {
            add_entries(to, p.entry + row[0], row[1] - row[0], 1 + high(value[0], mod.q - 1), mod);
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
                add_entries(to, p.entry + row[r], row[r + 1] - row[r], a, mod);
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
            default: return add_lists<T>(p, f, w, words, at, n, which, seen, tile, mod);
        }
    }
};

template <class V, class T, class Mod>
SDIM_PR_INLINE bool draw(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    return draw_tiles<V>(p, first, n, out, few, [](const int64_t*) { return false; },
                         Add<V, T, Mod>{p, {p.q, p.nprime}});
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
