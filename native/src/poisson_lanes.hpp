// What the event kernels at q = 2 and at larger q share: the generator, the source and the row of each event, and the
// loop over tiles and blocks. docs/noise-events.md has the rules.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "poisson_rows.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SDIM_PR_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define SDIM_PR_NEON 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_PR_TARGET(x) __attribute__((target(x)))
#define SDIM_PR_INLINE inline __attribute__((always_inline))
#else
#define SDIM_PR_TARGET(x)
#define SDIM_PR_INLINE __forceinline
#endif

namespace sdim_native::lanes {

// The columns of a block and of a choice table, and the kinds of sources (_poisson_build, _poisson_rates).
enum { kKind, kEvery, kValues, kFirst, kBits, kCell, kCount, kThreshold, kRoom, kRank, kRow, kWidth, kEntry };
enum { kChoiceBits, kChoiceCell, kChoiceFactor, kChoiceWidth };
enum { kFixed, kLine, kSpan, kOnce };
constexpr int kGuideBits = 10, kMaskBits = 4, kCoefficientBit = 12;
constexpr int kLanes = 8, kBatches = 4, kGroups = 16;
constexpr int kEvents = kGroups * kBatches * kLanes;  // of one round

struct alignas(64) State {
    uint64_t s[4][kLanes];
};

struct alignas(64) Round {
    uint64_t base[kEvents];    // the first byte of the row
    uint32_t source[kEvents];  // in the block
    uint8_t pick[kEvents];     // the coefficients of a small span, 1 for a fixed row
};

SDIM_PR_INLINE uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

SDIM_PR_INLINE uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

SDIM_PR_INLINE void seed_lanes(State& st, uint64_t start, uint64_t gamma, uint64_t first, int lo, int hi) {
    for (int lane = lo; lane < hi; ++lane) {
        for (int k = 0; k < 4; ++k) {
            st.s[k][lane] = mix(start + (first + static_cast<uint64_t>(4 * lane + k + 1)) * gamma);
        }
    }
}

// One step of lane `lane`.
SDIM_PR_INLINE uint64_t step_lane(State& st, int lane) {
    uint64_t s0 = st.s[0][lane], s1 = st.s[1][lane], s2 = st.s[2][lane], s3 = st.s[3][lane];
    const uint64_t r = rotl(s0 + s3, 23) + s0;
    const uint64_t t = s1 << 17;
    s2 ^= s0;
    s3 ^= s1;
    s1 ^= s2;
    s0 ^= s3;
    s2 ^= t;
    st.s[0][lane] = s0;
    st.s[1][lane] = s1;
    st.s[2][lane] = s2;
    st.s[3][lane] = rotl(s3, 45);
    return r;
}

// What an event needs to find its source and its row.
struct Where {
    const uint64_t* cells;  // of the block
    uint64_t base;          // the first byte of the tile
    uint64_t stride;
    uint64_t shot_mask;
    int rest;  // the bits of a word below the cell
    uint64_t always;
    int64_t group, batch;  // words of a group and of a batch

    // The first value word of event i of a round. The next one is kLanes further.
    const uint64_t* values(const uint64_t* words, int i) const {
        return words + (i >> 5) * group + 8 + ((i >> 3) & 3) * batch + 8 + (i & 7);
    }
};

struct Scalar {
    static void fill(State& st, uint64_t* out, int64_t steps, int lanes) {
        for (int lane = 0; lane < lanes; ++lane) {
            uint64_t s0 = st.s[0][lane], s1 = st.s[1][lane], s2 = st.s[2][lane], s3 = st.s[3][lane];
            for (int64_t r = 0; r < steps; ++r) {
                out[kLanes * r + lane] = rotl(s0 + s3, 23) + s0;
                const uint64_t t = s1 << 17;
                s2 ^= s0;
                s3 ^= s1;
                s1 ^= s2;
                s0 ^= s3;
                s2 ^= t;
                s3 = rotl(s3, 45);
            }
            st.s[0][lane] = s0;
            st.s[1][lane] = s1;
            st.s[2][lane] = s2;
            st.s[3][lane] = s3;
        }
    }

    static void locate(const Where& w, const uint64_t* words, int n, Round& to) {
        for (int i = 0; i < n; ++i) {
            locate_one(w, words, i, to, i);
        }
    }

    // Event i of a round as event j of `to`.
    static SDIM_PR_INLINE void locate_one(const Where& w, const uint64_t* words, int i, Round& to, int j) {
        const uint64_t* group = words + (i >> 5) * w.group;
        const int lane = i & 7, batch = (i >> 3) & 3;
        const uint64_t field = group[lane] >> (16 * batch);
        const uint64_t x = group[8 + batch * w.batch + lane];
        const uint64_t cell = x >> w.rest;
        const uint64_t* c = w.cells + 2 * cell;
        to.source[j] = static_cast<uint32_t>((x & ((uint64_t{1} << w.rest) - 1)) < c[0] ? cell : c[1]);
        to.base[j] = w.base + (field & w.shot_mask) * w.stride;
        to.pick[j] = static_cast<uint8_t>(((field >> kCoefficientBit) & 15) | w.always);
    }
};

// Some shots of a tile.
struct Few {
    int64_t first, n;
    int which[kEvents];     // the events of a round in them, in order
};

// Locates the events of a round of n that are in the shots of `few`, with rows from its first shot on. Returns how many.
// need() comes before the first look at the cells.
template <class Need>
SDIM_PR_INLINE int locate_few(const Where& w, const uint64_t* words, int n, Few& few, Round& to, Need need) {
    const auto lo = static_cast<uint64_t>(few.first), size = static_cast<uint64_t>(few.n);
    int found = 0;
    for (int g = 0; 32 * g < n; ++g) {
        const uint64_t* group = words + g * w.group;
        uint64_t any = 0;
        for (int batch = 0; batch < kBatches; ++batch) {
            for (int lane = 0; lane < kLanes; ++lane) {
                any |= static_cast<uint64_t>((((group[lane] >> (16 * batch)) - lo) & w.shot_mask) < size);
            }
        }
        if (!any) {
            continue;
        }
        need();
        for (int i = 32 * g; i < std::min(n, 32 * g + 32); ++i) {
            const uint64_t shot = (group[i & 7] >> (16 * ((i >> 3) & 3))) & w.shot_mask;
            if (shot - lo < size) {
                Scalar::locate_one(w, words, i, to, found);
                to.base[found] = (shot - lo) * w.stride;
                few.which[found++] = i;
            }
        }
    }
    return found;
}
// The events of a block that were in a shot already: open addressing, one stamp for each block and tile.
struct Seen {
    std::vector<uint64_t> key;
    std::vector<uint64_t> mark;
    uint64_t stamp = 0;

    void reserve(int64_t most) {
        size_t slots = 4;
        while (slots < 2 * static_cast<size_t>(most)) {
            slots *= 2;
        }
        key.assign(slots, 0);
        mark.assign(slots, 0);
    }

    bool first(uint64_t k) {
        const size_t mask = key.size() - 1;
        size_t slot = static_cast<size_t>((k * 0x9E3779B97F4A7C15ull) >> 20) & mask;
        while (mark[slot] == stamp) {
            if (key[slot] == k) {
                return false;
            }
            slot = (slot + 1) & mask;
        }
        mark[slot] = stamp;
        key[slot] = k;
        return true;
    }
};
// The coefficients of the row that event j of `at` picks with the word x in a block of first events, or null if the source
// had an event in the shot before.
template <class Plan>
SDIM_PR_INLINE const uint64_t* first_event_factors(const Plan& p, const int64_t* f, const Where& w, const Round& at,
                                                   int j, uint64_t x, Seen& seen) {
    const uint64_t source = at.source[j], shot = (at.base[j] - w.base) / w.stride;
    if (!f[kEvery] && !seen.first(source * static_cast<uint64_t>(p.shots) + shot)) {
        return nullptr;
    }
    const int64_t* c = p.choices + 4 * p.choice[f[kFirst] + static_cast<int64_t>(source)];
    const int rest = static_cast<int>(64 - c[kChoiceBits]);
    const uint64_t cell = x >> rest;
    const uint64_t* t = p.cells + 2 * (static_cast<uint64_t>(c[kChoiceCell]) + cell);
    const uint64_t pick = (x & ((uint64_t{1} << rest) - 1)) < t[0] ? cell : t[1];
    return p.factors + c[kChoiceFactor] + static_cast<int64_t>(pick) * c[kChoiceWidth];
}

// Draws tiles first_tile .. first_tile + n_tiles - 1 to `out`, or the shots `few` of one tile. The plan `p` has the
// members of EventPlan2, and V makes the words and locates the events. For every round of a block,
// add(f, w, words, at, n, which, seen, tile) adds the n events of `at` to the rows at `tile`. f are the fields of the
// block, and which is null or the numbers of the events in the round. A plan with a null guide, and `few`, take the
// numbers of events from quick_count. False if one of them needs a count table.
template <class V, class Plan, class Add>
SDIM_PR_INLINE bool draw_tiles(const Plan& p, int64_t first_tile, int64_t n_tiles, uint8_t* out, Few* few, Add add) {
    int64_t longest = 0, most = 0;
    for (int64_t b = 0; b < p.n_blocks; ++b) {
        const int64_t* f = p.blocks + b * kBlockFields;
        longest = std::max(longest, f[kValues]);
        if (f[kKind] == kOnce && !f[kEvery]) {
            most = std::max(most, f[kRoom]);
        }
    }
    std::vector<uint64_t> space(static_cast<size_t>(kLanes * kGroups * (1 + kBatches * (1 + longest)) + 8));
    uint64_t* words = space.data() + ((64 - reinterpret_cast<uintptr_t>(space.data()) % 64) % 64) / 8;
    Seen seen;
    if (most) {
        seen.reserve(most);
    }
    State st{};     // V::fill reads all lanes, also those that a block with few events does not seed
    Round at;
    const size_t tile_bytes = static_cast<size_t>(few ? few->n : p.shots) * static_cast<size_t>(p.stride);
    for (int64_t j = 0; j < n_tiles; ++j) {
        uint8_t* tile = out + static_cast<size_t>(j) * tile_bytes;
        std::memset(tile, 0, tile_bytes);
        for (int64_t b = 0; b < p.n_blocks; ++b) {
            const int64_t* f = p.blocks + b * kBlockFields;
            const uint64_t pair = static_cast<uint64_t>(first_tile + j) * static_cast<uint64_t>(p.n_blocks) +
                                  static_cast<uint64_t>(b);
            const uint64_t first = ((4 + p.stream) << 61) + 32 * pair;
            seed_lanes(st, p.start, p.gamma, first, 0, 1);
            const uint64_t u = step_lane(st, 0);
            int64_t n = p.shots;
            if ((few || !p.guide) && !f[kEvery]) {
                const uint64_t* m = p.mean + 3 * b;
                const double mean = (static_cast<double>(m[2]) + static_cast<double>(m[1]) * 0x1p-64 +
                                     static_cast<double>(m[0]) * 0x1p-128) * static_cast<double>(p.shots);
                n = quick_count(mean, u);
                if (n < 0) {
                    return false;
                }
                if (n == 0) {
                    continue;
                }
                if (f[kKind] == kOnce && 2 * static_cast<size_t>(n) > seen.key.size()) {
                    seen.reserve(n);
                }
            } else if (!f[kEvery]) {
                int64_t k = p.guide[(b << kGuideBits) + static_cast<int64_t>(u >> (64 - kGuideBits))];
                const uint64_t* c = p.counts + f[kThreshold];
                const int64_t last = f[kRoom] - f[kCount];
                while (k < last && c[k] <= u) {
                    ++k;
                }
                n = f[kCount] + k;
                if (n == 0) {
                    continue;
                }
            }
            const int lanes = static_cast<int>(std::min<int64_t>(n, kLanes));
            seed_lanes(st, p.start, p.gamma, first, 1, lanes);
            for (int lane = 1; lane < lanes; ++lane) {
                step_lane(st, lane);  // step 0, whose other words nobody reads
            }
            Where w;
            w.cells = p.cells + 2 * f[kCell];
            w.base = 0;
            w.stride = static_cast<uint64_t>(p.stride);
            w.shot_mask = static_cast<uint64_t>(p.shots - 1);
            w.rest = static_cast<int>(64 - f[kBits]);
            w.always = f[kKind] == kFixed;
            w.batch = kLanes * (1 + f[kValues]);
            w.group = kLanes + kBatches * w.batch;
            ++seen.stamp;
            const auto need = [&] {
                if (p.parts) {
                    p.parts->need_cells(b);
                }
            };
            for (int64_t done = 0; done < n; done += kEvents) {
                const int now = static_cast<int>(std::min<int64_t>(n - done, kEvents));
                const int64_t groups = (now + kBatches * kLanes - 1) / (kBatches * kLanes);
                int events = now;
                V::fill(st, words, groups * w.group / kLanes, lanes);
                if (few && f[kEvery]) {
                    events = 0;
                    for (int i = 0; i < now; ++i) {
                        if (done + i >= few->first && done + i < few->first + few->n) {
                            at.source[events] = 0;
                            at.base[events] = static_cast<uint64_t>(done + i - few->first) * w.stride;
                            at.pick[events] =
                                (words[(i >> 5) * w.group + (i & 7)] >> (16 * ((i >> 3) & 3) + kCoefficientBit)) & 15;
                            few->which[events++] = i;
                        }
                    }
                } else if (few) {
                    events = locate_few(w, words, now, *few, at, need);
                } else if (f[kEvery]) {
                    for (int i = 0; i < now; ++i) {
                        at.source[i] = 0;
                        at.base[i] = static_cast<uint64_t>(done + i) * w.stride;
                        at.pick[i] = (words[(i >> 5) * w.group + (i & 7)] >> (16 * ((i >> 3) & 3) + kCoefficientBit)) & 15;
                    }
                } else {
                    V::locate(w, words, now, at);
                }
                if (few && p.parts) {
                    p.parts->need_entries(b, at.source, events);
                }
                add(f, w, words, at, events, few ? few->which : nullptr, seen, tile);
            }
        }
    }
    return true;
}

#if defined(SDIM_PR_X86)
struct Avx2 {
    SDIM_PR_TARGET("avx2") static SDIM_PR_INLINE __m256i rot(__m256i x, int k) {
        return _mm256_or_si256(_mm256_slli_epi64(x, k), _mm256_srli_epi64(x, 64 - k));
    }

    SDIM_PR_TARGET("avx2") static void fill(State& st, uint64_t* out, int64_t steps, int lanes) {
        for (int half = 0; half < lanes; half += 4) {
            __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(st.s[0] + half));
            __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(st.s[1] + half));
            __m256i s2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(st.s[2] + half));
            __m256i s3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(st.s[3] + half));
            for (int64_t r = 0; r < steps; ++r) {
                const __m256i word = _mm256_add_epi64(rot(_mm256_add_epi64(s0, s3), 23), s0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(out + kLanes * r + half), word);
                const __m256i t = _mm256_slli_epi64(s1, 17);
                s2 = _mm256_xor_si256(s2, s0);
                s3 = _mm256_xor_si256(s3, s1);
                s1 = _mm256_xor_si256(s1, s2);
                s0 = _mm256_xor_si256(s0, s3);
                s2 = _mm256_xor_si256(s2, t);
                s3 = rot(s3, 45);
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(st.s[0] + half), s0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(st.s[1] + half), s1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(st.s[2] + half), s2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(st.s[3] + half), s3);
        }
    }

    // Four events at a time. The two halves of a cell come from two loads of 128 bits for each pair, which is
    // faster than a gather on the CPUs whose gathers are slow.
    SDIM_PR_TARGET("avx2") static void locate(const Where& w, const uint64_t* words, int n, Round& to) {
        const __m256i low = _mm256_set1_epi64x(static_cast<int64_t>((uint64_t{1} << w.rest) - 1));
        const __m256i top = _mm256_set1_epi64x(INT64_MIN);
        const __m256i shots = _mm256_set1_epi64x(static_cast<int64_t>(w.shot_mask));
        const __m256i stride = _mm256_set1_epi64x(static_cast<int64_t>(w.stride));
        const __m256i base = _mm256_set1_epi64x(static_cast<int64_t>(w.base));
        const __m256i always = _mm256_set1_epi64x(static_cast<int64_t>(w.always));
        const __m256i fifteen = _mm256_set1_epi64x(15);
        const __m128i rest = _mm_cvtsi32_si128(w.rest);
        const __m256i evens = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        for (int i = 0; i < n; i += 4) {
            const uint64_t* group = words + (i >> 5) * w.group;
            const int lane = i & 7, batch = (i >> 3) & 3;
            const __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(group + 8 + batch * w.batch + lane));
            const __m256i field = _mm256_srl_epi64(_mm256_load_si256(reinterpret_cast<const __m256i*>(group + lane)),
                                                   _mm_cvtsi32_si128(16 * batch));
            const __m256i cell = _mm256_srl_epi64(x, rest);
            alignas(32) uint64_t at[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(at), cell);
            const auto pair = [&w](uint64_t c) {
                return reinterpret_cast<const __m128i*>(w.cells + 2 * c);
            };
            const __m256i a = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(pair(at[0]))),
                                                      _mm_loadu_si128(pair(at[2])), 1);
            const __m256i b = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(pair(at[1]))),
                                                      _mm_loadu_si128(pair(at[3])), 1);
            const __m256i threshold = _mm256_unpacklo_epi64(a, b), alias = _mm256_unpackhi_epi64(a, b);
            const __m256i stay = _mm256_cmpgt_epi64(_mm256_xor_si256(threshold, top),
                                                    _mm256_xor_si256(_mm256_and_si256(x, low), top));
            const __m256i source = _mm256_blendv_epi8(alias, cell, stay);
            _mm_store_si128(reinterpret_cast<__m128i*>(to.source + i),
                            _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(source, evens)));
            const __m256i row = _mm256_mul_epu32(_mm256_and_si256(field, shots), stride);
            _mm256_store_si256(reinterpret_cast<__m256i*>(to.base + i), _mm256_add_epi64(base, row));
            const __m256i pick = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi64(field, kCoefficientBit), fifteen), always);
            const __m128i p4 = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(pick, evens));
            const __m128i p2 = _mm_packs_epi32(p4, p4);
            const int32_t p1 = _mm_cvtsi128_si32(_mm_packus_epi16(p2, p2));
            std::memcpy(to.pick + i, &p1, 4);
        }
    }
};

#define SDIM_PR_512 "avx512f,avx512bw,avx512dq,avx512vl,bmi,bmi2"

struct Avx512 {
    SDIM_PR_TARGET(SDIM_PR_512) static void fill(State& st, uint64_t* out, int64_t steps, int) {
        __m512i s0 = _mm512_load_si512(st.s[0]), s1 = _mm512_load_si512(st.s[1]);
        __m512i s2 = _mm512_load_si512(st.s[2]), s3 = _mm512_load_si512(st.s[3]);
        for (int64_t r = 0; r < steps; ++r) {
            _mm512_store_si512(out + kLanes * r,
                               _mm512_add_epi64(_mm512_rol_epi64(_mm512_add_epi64(s0, s3), 23), s0));
            const __m512i t = _mm512_slli_epi64(s1, 17);
            s2 = _mm512_xor_si512(s2, s0);
            s3 = _mm512_xor_si512(s3, s1);
            s1 = _mm512_xor_si512(s1, s2);
            s0 = _mm512_xor_si512(s0, s3);
            s2 = _mm512_xor_si512(s2, t);
            s3 = _mm512_rol_epi64(s3, 45);
        }
        _mm512_store_si512(st.s[0], s0);
        _mm512_store_si512(st.s[1], s1);
        _mm512_store_si512(st.s[2], s2);
        _mm512_store_si512(st.s[3], s3);
    }

    SDIM_PR_TARGET(SDIM_PR_512) static void locate(const Where& w, const uint64_t* words, int n, Round& to) {
        const __m512i low = _mm512_set1_epi64(static_cast<int64_t>((uint64_t{1} << w.rest) - 1));
        const __m512i shots = _mm512_set1_epi64(static_cast<int64_t>(w.shot_mask));
        const __m512i stride = _mm512_set1_epi64(static_cast<int64_t>(w.stride));
        const __m512i base = _mm512_set1_epi64(static_cast<int64_t>(w.base));
        const __m512i always = _mm512_set1_epi64(static_cast<int64_t>(w.always));
        const __m512i fifteen = _mm512_set1_epi64(15);
        const __m128i rest = _mm_cvtsi32_si128(w.rest);
        const __mmask8 all = 0xFF;
        for (int i = 0; i < n; i += 8) {
            const uint64_t* group = words + (i >> 5) * w.group;
            const int batch = (i >> 3) & 3;
            const __m512i x = _mm512_load_si512(group + 8 + batch * w.batch);
            const __m512i field = _mm512_srl_epi64(_mm512_load_si512(group), _mm_cvtsi32_si128(16 * batch));
            const __m512i cell = _mm512_srl_epi64(x, rest);
            const __m512i twice = _mm512_add_epi64(cell, cell);
            const __m512i none = _mm512_setzero_si512();
            const __m512i threshold = _mm512_mask_i64gather_epi64(none, all, twice, w.cells, 8);
            const __m512i alias = _mm512_mask_i64gather_epi64(none, all, twice, w.cells + 1, 8);
            const __mmask8 stay = _mm512_cmplt_epu64_mask(_mm512_and_si512(x, low), threshold);
            const __m512i source = _mm512_mask_blend_epi64(stay, alias, cell);
            _mm256_store_si256(reinterpret_cast<__m256i*>(to.source + i), _mm512_cvtepi64_epi32(source));
            const __m512i row = _mm512_mul_epu32(_mm512_and_si512(field, shots), stride);
            _mm512_store_si512(to.base + i, _mm512_add_epi64(base, row));
            const __m512i pick = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi64(field, kCoefficientBit), fifteen), always);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(to.pick + i), _mm512_cvtepi64_epi8(pick));
        }
    }
};

#elif defined(SDIM_PR_NEON)

struct Neon {
    static SDIM_PR_INLINE uint64x2_t rot23(uint64x2_t x) { return vsriq_n_u64(vshlq_n_u64(x, 23), x, 41); }
    static SDIM_PR_INLINE uint64x2_t rot45(uint64x2_t x) { return vsriq_n_u64(vshlq_n_u64(x, 45), x, 19); }

    static void fill(State& st, uint64_t* out, int64_t steps, int lanes) {
        for (int pair = 0; pair < lanes; pair += 2) {
            uint64x2_t s0 = vld1q_u64(st.s[0] + pair), s1 = vld1q_u64(st.s[1] + pair);
            uint64x2_t s2 = vld1q_u64(st.s[2] + pair), s3 = vld1q_u64(st.s[3] + pair);
            for (int64_t r = 0; r < steps; ++r) {
                vst1q_u64(out + kLanes * r + pair, vaddq_u64(rot23(vaddq_u64(s0, s3)), s0));
                const uint64x2_t t = vshlq_n_u64(s1, 17);
                s2 = veorq_u64(s2, s0);
                s3 = veorq_u64(s3, s1);
                s1 = veorq_u64(s1, s2);
                s0 = veorq_u64(s0, s3);
                s2 = veorq_u64(s2, t);
                s3 = rot45(s3);
            }
            vst1q_u64(st.s[0] + pair, s0);
            vst1q_u64(st.s[1] + pair, s1);
            vst1q_u64(st.s[2] + pair, s2);
            vst1q_u64(st.s[3] + pair, s3);
        }
    }

    static void locate(const Where& w, const uint64_t* words, int n, Round& to) {
        const uint64x2_t low = vdupq_n_u64((uint64_t{1} << w.rest) - 1);
        const uint64x2_t shots = vdupq_n_u64(w.shot_mask), base = vdupq_n_u64(w.base);
        const uint64x2_t always = vdupq_n_u64(w.always), fifteen = vdupq_n_u64(15);
        const uint32x2_t stride = vdup_n_u32(static_cast<uint32_t>(w.stride));
        const int64x2_t rest = vdupq_n_s64(-w.rest);
        for (int i = 0; i < n; i += 2) {
            const uint64_t* group = words + (i >> 5) * w.group;
            const int lane = i & 7, batch = (i >> 3) & 3;
            const uint64x2_t x = vld1q_u64(group + 8 + batch * w.batch + lane);
            const uint64x2_t field = vshlq_u64(vld1q_u64(group + lane), vdupq_n_s64(-16 * batch));
            const uint64x2_t cell = vshlq_u64(x, rest);
            const uint64x2_t a = vld1q_u64(w.cells + 2 * vgetq_lane_u64(cell, 0));
            const uint64x2_t b = vld1q_u64(w.cells + 2 * vgetq_lane_u64(cell, 1));
            const uint64x2_t stay = vcltq_u64(vandq_u64(x, low), vzip1q_u64(a, b));
            const uint64x2_t source = vbslq_u64(stay, cell, vzip2q_u64(a, b));
            vst1_u32(to.source + i, vmovn_u64(source));
            vst1q_u64(to.base + i, vmlal_u32(base, vmovn_u64(vandq_u64(field, shots)), stride));
            const uint64x2_t pick = vorrq_u64(vandq_u64(vshrq_n_u64(field, kCoefficientBit), fifteen), always);
            to.pick[i] = static_cast<uint8_t>(vgetq_lane_u64(pick, 0));
            to.pick[i + 1] = static_cast<uint8_t>(vgetq_lane_u64(pick, 1));
        }
    }
};

#endif

}  // namespace sdim_native::lanes
