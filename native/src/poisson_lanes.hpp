// What the event kernels at q = 2 and at larger q share: the generator, the source and the row of each event, and the
// loop over tiles and blocks. docs/design/noise-events.md has the rules.
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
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
enum { kKind, kEvery, kValues, kFirst, kMany, kCell, kCount, kThreshold, kRoom, kRank, kRow, kWidth, kEntry };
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
    uint8_t pick[kEvents];     // the coefficients of a small span, 1 for any other source, 0 for one that does not stay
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
    const uint64_t* cells;  // for each source the largest rest of a word with which a candidate stays
    uint64_t many;          // sources of the block
    uint64_t in_table;      // cells of the table of classes, 0 for a block of one class
    const uint64_t* table;  // for each cell the first source of the class, and from bit 32 on how many it has
    bool all_stay;
    uint64_t base;          // the first byte of the tile
    uint64_t stride;
    uint64_t shot_mask;
    uint64_t always;
    int64_t group, batch;  // words of a group and of a batch

    // The first value word of event i of a round. The next one is kLanes further.
    const uint64_t* values(const uint64_t* words, int i) const {
        return words + (i >> 5) * group + 8 + ((i >> 3) & 3) * batch + 8 + (i & 7);
    }
};

// Moves the candidates that stay, those with a pick, to the front of `at` and writes their numbers. Returns how many.
inline int close_up_lanes(Round& at, int n, int* which) {
    int events = 0;
    for (int i = 0; i < n; ++i) {
        at.source[events] = at.source[i];
        at.base[events] = at.base[i];
        which[events] = i;
        events += at.pick[i] != 0;
    }
    return events;
}

struct Scalar {
    static int close_up(Round& at, int n, int* which) { return close_up_lanes(at, n, which); }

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

    // floor(x y / 2**64) for y < 2**32.
    static SDIM_PR_INLINE uint64_t high(uint64_t x, uint64_t y) {
        return ((x >> 32) * y + ((x & 0xFFFFFFFFu) * y >> 32)) >> 32;
    }

    // Event i of a round as event j of `to`. Whether it stays.
    static SDIM_PR_INLINE bool locate_one(const Where& w, const uint64_t* words, int i, Round& to, int j) {
        const uint64_t* group = words + (i >> 5) * w.group;
        const int lane = i & 7, batch = (i >> 3) & 3;
        const uint64_t field = group[lane] >> (16 * batch);
        uint64_t x = group[8 + batch * w.batch + lane], many = w.many, first = 0;
        if (w.in_table) {
            const uint64_t of = w.table[high(x, w.in_table)];
            x *= w.in_table;
            many = of >> 32;
            first = of & 0xFFFFFFFFu;
        }
        const uint64_t source = first + high(x, many);
        const bool stays = w.all_stay || x * many <= w.cells[source];
        to.source[j] = static_cast<uint32_t>(source);
        to.base[j] = w.base + (field & w.shot_mask) * w.stride;
        to.pick[j] = stays ? static_cast<uint8_t>(((field >> kCoefficientBit) & 15) | w.always) : uint8_t{0};
        return stays;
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
                const bool stays = Scalar::locate_one(w, words, i, to, found);
                to.base[found] = (shot - lo) * w.stride;
                few.which[found] = i;
                found += stays;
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
// block, and which is null or the numbers of the events in the round. With flips(f) the add of a block needs no `which`:
// it does nothing for an event with a pick of 0. A plan with a null guide, and `few`, take the
// numbers of events from quick_count. False if one of them needs a count table. With a `done` other than NoDone there are
// no rows: out is not used, and done(j) comes after the last event of tile first_tile + j.
struct NoDone {
    void operator()(int64_t) const {}
};
template <class V, class Plan, class Flips, class Add, class Done = NoDone>
SDIM_PR_INLINE bool draw_tiles(const Plan& p, int64_t first_tile, int64_t n_tiles, uint8_t* out, Few* few, Flips flips,
                               Add add, Done done_tile = {}) {
    constexpr bool kRows = std::is_same_v<Done, NoDone>;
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
    // The vector kernels need 64-byte alignment. GCC's ASan fake stack can leave
    // these locals 32 bytes off even when a scalar call checks the same types.
#if defined(__SANITIZE_ADDRESS__)
    const auto state = std::make_unique<State>();
    const std::unique_ptr<Round> group(new Round);
    State& st = *state;
    Round& at = *group;
#else
    State st{};     // V::fill reads all lanes, also those that a block with few events does not seed
    Round at;
#endif
    int stayed[kEvents];
    const size_t tile_bytes = static_cast<size_t>(few ? few->n : p.shots) * static_cast<size_t>(p.stride);
    for (int64_t j = 0; j < n_tiles; ++j) {
        uint8_t* tile = nullptr;
        if constexpr (kRows) {
            tile = out + static_cast<size_t>(j) * tile_bytes;
            std::memset(tile, 0, tile_bytes);
        }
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
            w.all_stay = f[kCell] < 0;
            w.cells = p.cells + (w.all_stay ? 0 : f[kCell]);
            w.many = static_cast<uint64_t>(f[kMany]) & 0xFFFFFFFFu;
            w.in_table = static_cast<uint64_t>(f[kMany]) >> 32;
            w.table = w.cells + w.many + (w.many & 1);
            const bool flip = flips(f);
            w.base = 0;
            w.stride = static_cast<uint64_t>(p.stride);
            w.shot_mask = static_cast<uint64_t>(p.shots - 1);
            w.always = f[kKind] == kFixed || !flip;
            w.batch = kLanes * (1 + f[kValues]);
            w.group = kLanes + kBatches * w.batch;
            ++seen.stamp;
            const auto need = [&] {
                if (p.parts && !w.all_stay) {
                    p.parts->need_cells(b);
                }
            };
            for (int64_t done = 0; done < n; done += kEvents) {
                const int now = static_cast<int>(std::min<int64_t>(n - done, kEvents));
                const int64_t groups = (now + kBatches * kLanes - 1) / (kBatches * kLanes);
                int events = now;
                const int* which = few ? few->which : nullptr;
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
                    if (!flip && !w.all_stay) {
                        events = V::close_up(at, now, stayed);
                        which = stayed;
                    }
                }
                if (few && p.parts) {
                    p.parts->need_entries(b, at.source, events);
                }
                add(f, w, words, at, events, which, seen, tile);
            }
        }
        done_tile(j);
    }
    return true;
}

#if defined(SDIM_PR_X86)
struct Avx2 {
    static int close_up(Round& at, int n, int* which) { return close_up_lanes(at, n, which); }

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

    // Four events at a time. Single loads are faster than a gather on the CPUs whose gathers are slow.
    SDIM_PR_TARGET("avx2") static SDIM_PR_INLINE __m256i look_up(const uint64_t* t, __m256i at) {
        alignas(32) uint64_t k[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(k), at);
        const auto one = [t](uint64_t i) { return reinterpret_cast<const __m128i*>(t + i); };
        const __m128i a = _mm_unpacklo_epi64(_mm_loadl_epi64(one(k[0])), _mm_loadl_epi64(one(k[1])));
        const __m128i b = _mm_unpacklo_epi64(_mm_loadl_epi64(one(k[2])), _mm_loadl_epi64(one(k[3])));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
    }

    // The high word of x y for y < 2**32, and the low word in `low`.
    SDIM_PR_TARGET("avx2") static SDIM_PR_INLINE __m256i times(__m256i x, __m256i y, __m256i& low) {
        const __m256i a = _mm256_mul_epu32(x, y);
        const __m256i b = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(x, 32), y), _mm256_srli_epi64(a, 32));
        low = _mm256_blend_epi32(a, _mm256_slli_epi64(b, 32), 0xAA);
        return _mm256_srli_epi64(b, 32);
    }

    SDIM_PR_TARGET("avx2") static void locate(const Where& w, const uint64_t* words, int n, Round& to) {
        __m256i many = _mm256_set1_epi64x(static_cast<int64_t>(w.many));
        const __m256i in_table = _mm256_set1_epi64x(static_cast<int64_t>(w.in_table));
        const __m256i top = _mm256_set1_epi64x(INT64_MIN);
        const __m256i shots = _mm256_set1_epi64x(static_cast<int64_t>(w.shot_mask));
        const __m256i stride = _mm256_set1_epi64x(static_cast<int64_t>(w.stride));
        const __m256i base = _mm256_set1_epi64x(static_cast<int64_t>(w.base));
        const __m256i always = _mm256_set1_epi64x(static_cast<int64_t>(w.always));
        const __m256i fifteen = _mm256_set1_epi64x(15);
        const __m256i evens = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        for (int i = 0; i < n; i += 4) {
            const uint64_t* group = words + (i >> 5) * w.group;
            const int lane = i & 7, batch = (i >> 3) & 3;
            __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(group + 8 + batch * w.batch + lane));
            const __m256i field = _mm256_srl_epi64(_mm256_load_si256(reinterpret_cast<const __m256i*>(group + lane)),
                                                   _mm_cvtsi32_si128(16 * batch));
            __m256i first = _mm256_setzero_si256(), rest;
            if (w.in_table) {
                first = look_up(w.table, times(x, in_table, x));    // only its low halves count
                many = _mm256_srli_epi64(first, 32);
            }
            const __m256i source = _mm256_blend_epi32(_mm256_add_epi32(times(x, many, rest), first),
                                                      _mm256_setzero_si256(), 0xAA);
            _mm_store_si128(reinterpret_cast<__m128i*>(to.source + i),
                            _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(source, evens)));
            const __m256i row = _mm256_mul_epu32(_mm256_and_si256(field, shots), stride);
            _mm256_store_si256(reinterpret_cast<__m256i*>(to.base + i), _mm256_add_epi64(base, row));
            __m256i pick = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi64(field, kCoefficientBit), fifteen), always);
            if (!w.all_stay) {
                const __m256i most = look_up(w.cells, source);
                pick = _mm256_andnot_si256(_mm256_cmpgt_epi64(_mm256_xor_si256(rest, top), _mm256_xor_si256(most, top)),
                                           pick);
            }
            const __m128i p4 = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(pick, evens));
            const __m128i p2 = _mm_packs_epi32(p4, p4);
            const int32_t p1 = _mm_cvtsi128_si32(_mm_packus_epi16(p2, p2));
            std::memcpy(to.pick + i, &p1, 4);
        }
    }
};

#define SDIM_PR_512 "avx512f,avx512bw,avx512dq,avx512vl,bmi,bmi2"

struct Avx512 {
    SDIM_PR_TARGET(SDIM_PR_512) static int close_up(Round& at, int n, int* which) {
        static_assert(kEvents % 8 == 0);
        int events = 0;
        __m256i number = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        for (int i = 0; i < n; i += 8) {
            const __m128i pick = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(at.pick + i));
            auto stay = static_cast<__mmask8>(_mm_test_epi8_mask(pick, pick));
            if (n - i < 8) {
                stay = static_cast<__mmask8>(stay & ((1 << (n - i)) - 1));
            }
            // Eight values at once, of which the later ones are written again. That ends before the place that is read next.
            const __m512i source =
                _mm512_cvtepu32_epi64(_mm256_load_si256(reinterpret_cast<const __m256i*>(at.source + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(at.source + events),
                                _mm512_cvtepi64_epi32(_mm512_maskz_compress_epi64(stay, source)));
            _mm512_storeu_si512(at.base + events,
                                _mm512_maskz_compress_epi64(stay, _mm512_load_si512(at.base + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(which + events),
                                _mm512_cvtepi64_epi32(_mm512_maskz_compress_epi64(stay, _mm512_cvtepu32_epi64(number))));
            events += std::popcount(static_cast<unsigned>(stay));
            number = _mm256_add_epi32(number, _mm256_set1_epi32(8));
        }
        return events;
    }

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

    SDIM_PR_TARGET(SDIM_PR_512) static SDIM_PR_INLINE __m512i look_up(const uint64_t* t, __m512i at) {
        return _mm512_mask_i64gather_epi64(_mm512_setzero_si512(), 0xFF, at, t, 8);
    }

    SDIM_PR_TARGET(SDIM_PR_512) static SDIM_PR_INLINE __m512i times(__m512i x, __m512i y, __m512i& low) {
        const __m512i a = _mm512_mul_epu32(x, y);
        const __m512i b = _mm512_add_epi64(_mm512_mul_epu32(_mm512_srli_epi64(x, 32), y), _mm512_srli_epi64(a, 32));
        low = _mm512_mask_blend_epi32(0xAAAA, a, _mm512_slli_epi64(b, 32));
        return _mm512_srli_epi64(b, 32);
    }

    SDIM_PR_TARGET(SDIM_PR_512) static void locate(const Where& w, const uint64_t* words, int n, Round& to) {
        __m512i many = _mm512_set1_epi64(static_cast<int64_t>(w.many));
        const __m512i in_table = _mm512_set1_epi64(static_cast<int64_t>(w.in_table));
        const __m512i below = _mm512_set1_epi64(0xFFFFFFFF);
        const __m512i shots = _mm512_set1_epi64(static_cast<int64_t>(w.shot_mask));
        const __m512i stride = _mm512_set1_epi64(static_cast<int64_t>(w.stride));
        const __m512i base = _mm512_set1_epi64(static_cast<int64_t>(w.base));
        const __m512i always = _mm512_set1_epi64(static_cast<int64_t>(w.always));
        const __m512i fifteen = _mm512_set1_epi64(15);
        for (int i = 0; i < n; i += 8) {
            const uint64_t* group = words + (i >> 5) * w.group;
            const int batch = (i >> 3) & 3;
            __m512i x = _mm512_load_si512(group + 8 + batch * w.batch);
            const __m512i field = _mm512_srl_epi64(_mm512_load_si512(group), _mm_cvtsi32_si128(16 * batch));
            __m512i first = _mm512_setzero_si512(), rest;
            if (w.in_table) {
                const __m512i of = look_up(w.table, times(x, in_table, x));
                many = _mm512_srli_epi64(of, 32);
                first = _mm512_and_si512(of, below);
            }
            const __m512i source = _mm512_add_epi64(times(x, many, rest), first);
            _mm256_store_si256(reinterpret_cast<__m256i*>(to.source + i), _mm512_cvtepi64_epi32(source));
            const __m512i row = _mm512_mul_epu32(_mm512_and_si512(field, shots), stride);
            _mm512_store_si512(to.base + i, _mm512_add_epi64(base, row));
            __m512i pick = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi64(field, kCoefficientBit), fifteen), always);
            if (!w.all_stay) {
                pick = _mm512_maskz_mov_epi64(_mm512_cmple_epu64_mask(rest, look_up(w.cells, source)), pick);
            }
            _mm_storel_epi64(reinterpret_cast<__m128i*>(to.pick + i), _mm512_cvtepi64_epi8(pick));
        }
    }
};

#elif defined(SDIM_PR_NEON)

struct Neon {
    static int close_up(Round& at, int n, int* which) { return close_up_lanes(at, n, which); }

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

    static SDIM_PR_INLINE uint64x2_t look_up(const uint64_t* t, uint64x2_t at) {
        return vcombine_u64(vld1_u64(t + vgetq_lane_u64(at, 0)), vld1_u64(t + vgetq_lane_u64(at, 1)));
    }

    // The high word of x y for y < 2**32, and the low word in `low`.
    static SDIM_PR_INLINE uint64x2_t times(uint64x2_t x, uint32x2_t y, uint64x2_t& low) {
        const uint64x2_t a = vmull_u32(vmovn_u64(x), y);
        const uint64x2_t b = vmlal_u32(vshrq_n_u64(a, 32), vshrn_n_u64(x, 32), y);
        low = vsliq_n_u64(a, b, 32);
        return vshrq_n_u64(b, 32);
    }

    static void locate(const Where& w, const uint64_t* words, int n, Round& to) {
        uint32x2_t many = vdup_n_u32(static_cast<uint32_t>(w.many));
        const uint32x2_t in_table = vdup_n_u32(static_cast<uint32_t>(w.in_table));
        const uint64x2_t shots = vdupq_n_u64(w.shot_mask), base = vdupq_n_u64(w.base);
        const uint64x2_t always = vdupq_n_u64(w.always), fifteen = vdupq_n_u64(15);
        const uint32x2_t stride = vdup_n_u32(static_cast<uint32_t>(w.stride));
        for (int i = 0; i < n; i += 2) {
            const uint64_t* group = words + (i >> 5) * w.group;
            const int lane = i & 7, batch = (i >> 3) & 3;
            uint64x2_t x = vld1q_u64(group + 8 + batch * w.batch + lane);
            const uint64x2_t field = vshlq_u64(vld1q_u64(group + lane), vdupq_n_s64(-16 * batch));
            uint64x2_t first = vdupq_n_u64(0), rest;
            if (w.in_table) {
                first = look_up(w.table, times(x, in_table, x));    // only its low halves count
                many = vshrn_n_u64(first, 32);
            }
            const uint64x2_t source = vaddw_u32(times(x, many, rest), vmovn_u64(first));
            vst1_u32(to.source + i, vmovn_u64(source));
            vst1q_u64(to.base + i, vmlal_u32(base, vmovn_u64(vandq_u64(field, shots)), stride));
            uint64x2_t pick = vorrq_u64(vandq_u64(vshrq_n_u64(field, kCoefficientBit), fifteen), always);
            if (!w.all_stay) {
                pick = vandq_u64(pick, vcleq_u64(rest, look_up(w.cells, source)));
            }
            to.pick[i] = static_cast<uint8_t>(vgetq_lane_u64(pick, 0));
            to.pick[i + 1] = static_cast<uint8_t>(vgetq_lane_u64(pick, 1));
        }
    }
};

#endif

}  // namespace sdim_native::lanes
