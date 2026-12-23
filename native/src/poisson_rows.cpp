// The kernel of the event sampler at q = 2. docs/noise-events.md has the rules that fix every bit, and
// sdim/_poisson_kernel.py is the same kernel in numba.
//
// The work of a block and a tile has three steps: the words of the eight lanes, then the source, the row and the
// coefficients of each event, then the flips. An instruction set replaces the first two. With AVX2 and AVX-512
// the byte and the bit of each flip are also computed for 8 entries at once. The flips themselves hit random
// bytes, so they are one at a time everywhere.
#include "poisson_rows.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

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

namespace sdim_native {
namespace {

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
};

struct Scalar {
    static constexpr int kFlip = 0;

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
SDIM_PR_INLINE int locate_few(const Where& w, const uint64_t* words, int n, Few& few, Round& to) {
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

template <class Entry, int kSize>
void flip_small(uint8_t* out, const Entry* entry, const Round& at, int n) {
    for (int i = 0; i < n; ++i) {
        const Entry* e = entry + static_cast<size_t>(at.source[i]) * kSize;
        uint8_t* row = out + at.base[i];
        const unsigned pick = at.pick[i];
        for (int k = 0; k < kSize; ++k) {
            const Entry x = e[k];
            const unsigned bit = (0x6996u >> (x & pick)) & 1u;
            row[x >> (kMaskBits + 3)] ^= static_cast<uint8_t>(bit << ((x >> kMaskBits) & 7));
        }
    }
}

template <class Entry, class V>
SDIM_PR_INLINE void flip_block(uint8_t* out, const Entry* entry, int64_t size, const Round& at, int n) {
    if constexpr (V::kFlip != 0 && sizeof(Entry) == 4) {
        switch (size) {
            case 2: return V::template flip<2>(out, entry, at, n);
            case 4: return V::template flip<4>(out, entry, at, n);
            case 6: return V::template flip<6>(out, entry, at, n);
            case 8: return V::template flip<8>(out, entry, at, n);
            default: break;
        }
    }
    switch (size) {
        case 1: return flip_small<Entry, 1>(out, entry, at, n);
        case 2: return flip_small<Entry, 2>(out, entry, at, n);
        case 4: return flip_small<Entry, 4>(out, entry, at, n);
        case 6: return flip_small<Entry, 6>(out, entry, at, n);
        case 8: return flip_small<Entry, 8>(out, entry, at, n);
        default: break;
    }
    for (int i = 0; i < n; ++i) {
        const Entry* e = entry + static_cast<size_t>(at.source[i]) * static_cast<size_t>(size);
        uint8_t* row = out + at.base[i];
        const unsigned pick = at.pick[i];
        for (int64_t k = 0; k < size; ++k) {
            const unsigned bit = (0x6996u >> (e[k] & pick)) & 1u;
            row[e[k] >> (kMaskBits + 3)] ^= static_cast<uint8_t>(bit << ((e[k] >> kMaskBits) & 7));
        }
    }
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

// Spans with value steps and first events, whose rows are lists. The events are number which[0], which[1], ... of the
// round, or all of the first n.
template <class Entry>
void flip_lists(const EventPlan2<Entry>& p, const int64_t* b, const Where& w, const uint64_t* words, const Round& at,
                int n, const int* which, Seen& seen, uint8_t* out) {
    const int64_t rank = b[kRank];
    const bool once = b[kKind] == kOnce;
    for (int j = 0; j < n; ++j) {
        const int i = which ? which[j] : j;     // in the round
        const uint64_t source = at.source[j];
        const uint64_t* value = words + (i >> 5) * w.group + 8 + ((i >> 3) & 3) * w.batch + 8 + (i & 7);
        const int64_t* row = p.entries + b[kRow] + static_cast<int64_t>(source) * rank;
        const uint64_t* factor = nullptr;
        if (once) {
            const uint64_t shot = (at.base[j] - w.base) / w.stride;
            if (!b[kEvery] && !seen.first(source * static_cast<uint64_t>(p.shots) + shot)) {
                continue;
            }
            const int64_t* c = p.choices + 4 * p.choice[b[kFirst] + static_cast<int64_t>(source)];
            const int rest = static_cast<int>(64 - c[kChoiceBits]);
            const uint64_t x = value[0], cell = x >> rest;
            const uint64_t* t = p.cells + 2 * (static_cast<uint64_t>(c[kChoiceCell]) + cell);
            const uint64_t pick = (x & ((uint64_t{1} << rest) - 1)) < t[0] ? cell : t[1];
            factor = p.factors + c[kChoiceFactor] + static_cast<int64_t>(pick) * c[kChoiceWidth];
        }
        uint8_t* to = out + at.base[j];
        for (int64_t r = 0; r < rank; ++r) {
            // The digits of a word in base 2 are its bits from the top.
            const bool take = once ? factor[r] != 0 : (value[8 * (r >> 5)] >> (63 - (r & 31))) & 1;
            if (take) {
                for (int64_t e = row[r]; e < row[r + 1]; ++e) {
                    const Entry x = p.entry[e];
                    to[x >> (kMaskBits + 3)] ^= static_cast<uint8_t>(1u << ((x >> kMaskBits) & 7));
                }
            }
        }
    }
}

template <class Entry, class V>
SDIM_PR_INLINE bool draw(const EventPlan2<Entry>& p, int64_t first_tile, int64_t n_tiles, uint8_t* out, Few* few) {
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
    State st;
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
            if (few && !f[kEvery]) {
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
                    events = locate_few(w, words, now, *few, at);
                } else if (f[kEvery]) {
                    for (int i = 0; i < now; ++i) {
                        at.source[i] = 0;
                        at.base[i] = static_cast<uint64_t>(done + i) * w.stride;
                        at.pick[i] = (words[(i >> 5) * w.group + (i & 7)] >> (16 * ((i >> 3) & 3) + kCoefficientBit)) & 15;
                    }
                } else {
                    V::locate(w, words, now, at);
                }
                if (f[kWidth]) {
                    flip_block<Entry, V>(tile, p.entry + f[kEntry], f[kWidth], at, events);
                } else {
                    flip_lists(p, f, w, words, at, events, few ? few->which : nullptr, seen, tile);
                }
            }
        }
    }
    return true;
}

#if defined(SDIM_PR_X86)

struct Avx2 {
    static constexpr int kFlip = 1;

    // 8 entries at a time: the byte of each in its row, and the bit to flip there or 0.
    template <int size>
    SDIM_PR_TARGET("avx2") static void flip(uint8_t* out, const uint32_t* entry, const Round& at, int n) {
        const __m256i odd = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0));
        const __m256i seven = _mm256_set1_epi32(7);
        [[maybe_unused]] const __m256i six = _mm256_setr_epi32(-1, -1, -1, -1, -1, -1, 0, 0);
        const int each = 8 / size;
        alignas(32) uint32_t byte[8], bit[8];
        int i = 0;
        for (; i + each <= n; i += each) {
            __m256i x, pick;
            const uint32_t* s = at.source + i;
            if constexpr (size == 4) {
                x = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(entry + size_t{4} * s[0]))),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(entry + size_t{4} * s[1])), 1);
                pick = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32(at.pick[i])),
                                               _mm_set1_epi32(at.pick[i + 1]), 1);
            } else if constexpr (size == 2) {
                uint64_t e[4];
                for (int k = 0; k < 4; ++k) {
                    std::memcpy(e + k, entry + size_t{2} * s[k], 8);
                }
                x = _mm256_setr_epi64x(static_cast<int64_t>(e[0]), static_cast<int64_t>(e[1]),
                                       static_cast<int64_t>(e[2]), static_cast<int64_t>(e[3]));
                uint32_t four;
                std::memcpy(&four, at.pick + i, 4);
                const __m256i p = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(static_cast<int>(four)));
                pick = _mm256_or_si256(p, _mm256_slli_epi64(p, 32));
            } else if constexpr (size == 6) {
                x = _mm256_maskload_epi32(reinterpret_cast<const int*>(entry + size_t{6} * s[0]), six);
                pick = _mm256_set1_epi32(at.pick[i]);
            } else {
                x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(entry + size_t{8} * s[0]));
                pick = _mm256_set1_epi32(at.pick[i]);
            }
            const __m256i one = _mm256_shuffle_epi8(odd, _mm256_and_si256(x, pick));
            const __m256i place = _mm256_and_si256(_mm256_srli_epi32(x, kMaskBits), seven);
            _mm256_store_si256(reinterpret_cast<__m256i*>(bit), _mm256_sllv_epi32(one, place));
            _mm256_store_si256(reinterpret_cast<__m256i*>(byte), _mm256_srli_epi32(x, kMaskBits + 3));
            for (int k = 0; k < each; ++k) {
                uint8_t* row = out + at.base[i + k];
                for (int t = 0; t < size; ++t) {
                    row[byte[k * size + t]] ^= static_cast<uint8_t>(bit[k * size + t]);
                }
            }
        }
        for (; i < n; ++i) {
            const uint32_t* e = entry + static_cast<size_t>(at.source[i]) * static_cast<size_t>(size);
            for (int k = 0; k < size; ++k) {
                const unsigned one = (0x6996u >> (e[k] & at.pick[i])) & 1u;
                out[at.base[i] + (e[k] >> (kMaskBits + 3))] ^= static_cast<uint8_t>(one << ((e[k] >> kMaskBits) & 7));
            }
        }
    }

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
    static constexpr int kFlip = 1;

    template <int size>
    SDIM_PR_TARGET(SDIM_PR_512) static void flip(uint8_t* out, const uint32_t* entry, const Round& at, int n) {
        Avx2::flip<size>(out, entry, at, n);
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
    static constexpr int kFlip = 0;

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

#if defined(SDIM_PR_X86)
template <class Entry>
SDIM_PR_TARGET("avx2")
bool draw_avx2(const EventPlan2<Entry>& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    return few ? draw<Entry, Avx2>(p, first, n, out, few) : draw<Entry, Avx2>(p, first, n, out, nullptr);
}

template <class Entry>
SDIM_PR_TARGET(SDIM_PR_512)
bool draw_avx512(const EventPlan2<Entry>& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    return few ? draw<Entry, Avx512>(p, first, n, out, few) : draw<Entry, Avx512>(p, first, n, out, nullptr);
}
#endif

template <class Entry>
bool draw_with(const EventPlan2<Entry>& p, int64_t first, int64_t n, uint8_t* out, Few* few, Isa isa) {
    switch (isa) {
#if defined(SDIM_PR_X86)
        case Isa::avx512: return draw_avx512(p, first, n, out, few);
        case Isa::avx2: return draw_avx2(p, first, n, out, few);
#elif defined(SDIM_PR_NEON)
        case Isa::neon: return draw<Entry, Neon>(p, first, n, out, few);
#endif
        default: return draw<Entry, Scalar>(p, first, n, out, few);
    }
}

}  // namespace

template <class Entry>
void draw_event_rows(const EventPlan2<Entry>& plan, int64_t first, int64_t n, uint8_t* out, Isa isa) {
    draw_with(plan, first, n, out, nullptr, isa);
}

template <class Entry>
bool draw_few_rows(const EventPlan2<Entry>& plan, int64_t tile, int64_t first, int64_t n, uint8_t* out, Isa isa) {
    Few few;
    few.first = first;
    few.n = n;
    return draw_with(plan, tile, 1, out, &few, isa);
}

int64_t quick_count(double mean, uint64_t u) {
    // The terms P(N = n) / P(N = m) for m = floor(mean), up to the first below 2**-60 on each side, at most kMost of them.
    // docs/noise-events.md proves that every sum below, over the sum of all terms, is within 2e-11 of the exact
    // probability, for any rounding of the single operations and with or without fused multiply-add.
    constexpr double kError = 1e-10;
    constexpr int kMost = 2500;
    if (!(mean > 0.0 && mean <= 65536.0)) {
        return -1;
    }
    const auto middle = static_cast<int64_t>(mean);
    double up[kMost];
    double term = 1.0, below = 0.0, above = 0.0;
    const double inverse = 1.0 / mean;
    int n_up = 0;
    int64_t low = middle;       // the first term of `below`
    for (; low > 0 && term > 0x1p-60; --low) {
        term *= static_cast<double>(low) * inverse;
        below += term;
        if (middle - low >= kMost) {
            return -1;
        }
    }
    term = 1.0;
    while (term > 0x1p-60) {
        if (n_up == kMost) {
            return -1;
        }
        up[n_up++] = term;      // of middle + n_up - 1
        above += term;
        term *= mean / static_cast<double>(middle + n_up);
    }
    const double sum = below + above;
    const double x = (static_cast<double>(u >> 32) * 0x1p-32 + static_cast<double>(u & 0xFFFFFFFFu) * 0x1p-64) * sum;
    const double error = kError * sum;
    // P(N <= n) * sum, down or up from the middle, to the first n on the other side of x.
    double reached = below;     // for n = middle - 1
    if (x < reached) {
        int64_t n = middle - 1;
        term = 1.0;
        for (; n >= low; --n) {
            term *= static_cast<double>(n + 1) * inverse;
            if (reached - term <= x) {
                break;
            }
            reached -= term;
        }
        // reached is the value for n, and reached - term that for n - 1.
        if (n < low || reached - x <= error || (n > 0 && x - (reached - term) <= error)) {
            return -1;
        }
        return n;
    }
    for (int k = 0; k < n_up; ++k) {
        const double next = reached + up[k];
        if (x < next) {
            const int64_t n = middle + k;
            return next - x <= error || (n > 0 && x - reached <= error) ? -1 : n;
        }
        reached = next;
    }
    return -1;
}

QuickCounts::QuickCounts(double mean) : mean_(mean) {
    // The operations are those of quick_count, in the same order.
    constexpr int kMost = 2500;
    if (!(mean > 0.0 && mean <= 65536.0)) return;
    const auto middle = static_cast<int64_t>(mean);
    const double inverse = 1.0 / mean;
    double term = 1.0, below = 0.0, above = 0.0;
    std::vector<double> down, up;
    int64_t low = middle;
    for (; low > 0 && term > 0x1p-60; --low) {
        term *= static_cast<double>(low) * inverse;
        below += term;
        down.push_back(term);
        if (middle - low >= kMost) return;
    }
    term = 1.0;
    while (term > 0x1p-60) {
        if (static_cast<int>(up.size()) == kMost) return;
        up.push_back(term);
        above += term;
        term *= mean / static_cast<double>(middle + static_cast<int64_t>(up.size()));
    }
    low_ = low;
    sum_ = below + above;
    reached_.resize(down.size() + 1 + up.size());
    double reached = below;
    for (size_t k = down.size();; --k) {        // the sum for middle - 1, then down
        reached_[k] = reached;
        if (k == 0) break;
        reached -= down[down.size() - k];
    }
    reached = below;
    for (size_t k = 0; k < up.size(); ++k) reached_[down.size() + 1 + k] = reached += up[k];
    guide_.resize(size_t{1} << kGuideBits);
    uint32_t at = 1;
    for (size_t g = 0; g < guide_.size(); ++g) {
        const double x = std::ldexp(static_cast<double>(g), -kGuideBits) * sum_;
        while (at + 1 < reached_.size() && reached_[at] <= x) ++at;
        guide_[g] = at;
    }
}

int64_t QuickCounts::operator()(uint64_t u) const {
    constexpr double kError = 1e-10;
    if (guide_.empty()) return -1;
    const double x = (static_cast<double>(u >> 32) * 0x1p-32 + static_cast<double>(u & 0xFFFFFFFFu) * 0x1p-64) * sum_;
    const double error = kError * sum_;
    // The first sum above x. The sums do not fall, since no term is negative.
    size_t at = guide_[u >> (64 - kGuideBits)];
    while (at < reached_.size() && reached_[at] <= x) ++at;
    if (at == reached_.size()) return -1;
    const int64_t n = low_ + static_cast<int64_t>(at) - 1;
    if (x < reached_[0] || reached_[at] - x <= error || (n > 0 && x - reached_[at - 1] <= error)) return -1;
    return n;
}

namespace {

namespace nb = nanobind;

template <class T>
using Array = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Table = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Cells = nb::ndarray<const uint64_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;
using Mean = nb::ndarray<const uint64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Out = nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

Isa checked_isa(const std::string& text) {
    Isa isa;
    if (!isa_from_name(text, isa) || !isa_supported(isa)) {
        throw std::invalid_argument("isa \"" + text + "\" is not supported on this CPU");
    }
    return isa;
}

using Values = nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// A plan of sdim._poisson_build at q = 2 and the key of a stream. It holds the arrays, whose contents it trusts.
class EventRows {
public:
    EventRows(Table blocks, Cells cells, Array<uint64_t> counts, Array<int32_t> guide, Array<int64_t> entries,
              nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu, nb::ro> entry, Array<int64_t> choice,
              Table choices, Array<uint64_t> factors, Mean mean, nb::object slow_counts, int64_t shots, int64_t stride,
              uint64_t start, uint64_t gamma, uint64_t stream)
        : blocks_(blocks), n_blocks_(static_cast<int64_t>(blocks.shape(0))),
          cells_(cells), counts_(counts), guide_(guide), entries_(entries), entry_(entry), mean_(mean),
          slow_counts_(std::move(slow_counts)),
          choice_(choice), choices_(choices), factors_(factors), shots_(shots), stride_(stride), start_(start),
          gamma_(gamma), stream_(stream) {
        wide_ = entry.dtype() == nb::dtype<uint64_t>();
        if (!wide_ && entry.dtype() != nb::dtype<uint32_t>()) {
            throw std::invalid_argument("entry must be uint32 or uint64");
        }
        if (blocks.shape(1) != kBlockFields || choices.shape(1) != 4 ||
            (guide.shape(0) != 0 && guide.shape(0) != blocks.shape(0) << kGuideBits) ||
            mean.shape(0) != blocks.shape(0)) {
            throw std::invalid_argument("the arrays do not have the shapes of a plan");
        }
        if (shots < 1 || (shots & (shots - 1)) != 0 || stride < 1) {
            throw std::invalid_argument("shots must be a power of two and stride positive");
        }
        ready_ = guide.shape(0) != 0 || blocks.shape(0) == 0;
    }

    void draw(int64_t first, int64_t n, Out out, const std::string& isa_text) {
        const Isa isa = checked_isa(isa_text);
        if (first < 0 || n < 0 || out.shape(0) != static_cast<size_t>(n * shots_ * stride_)) {
            throw std::invalid_argument("out must hold exactly the rows of the tiles");
        }
        uint8_t* to = out.data();
        need_counts();
        nb::gil_scoped_release release;
        if (wide_) {
            draw_event_rows(plan<uint64_t>(), first, n, to, isa);
        } else {
            draw_event_rows(plan<uint32_t>(), first, n, to, isa);
        }
    }

    // Writes shots first + from .. first + to - 1 of the stream to rows from .. to - 1 of `det` and `obs`, the detectors
    // and the observables. The arrays have numbers of 1, 2, 4 or 8 bytes, or packed bits in uint8. `write` is a number
    // of Write. A tile of which only a part is wanted is kept for the next call.
    void sample(int64_t first, int64_t from, int64_t to, Values det, Values obs, int64_t detectors, int64_t observables,
                bool packed, int write, const std::string& isa_text) {
        const Isa isa = checked_isa(isa_text);
        const int item = packed ? 0 : static_cast<int>(det.dtype().bits) / 8;
        const auto bytes = [&](int64_t width) { return packed ? (width + 7) >> 3 : width; };
        if (detectors < 0 || observables < 0 || (detectors + observables + 7) >> 3 > stride_) {
            throw std::invalid_argument("the rows do not have these columns");
        }
        if ((item != 0 && item != 1 && item != 2 && item != 4 && item != 8) || det.dtype() != obs.dtype() ||
            (packed && det.dtype().bits != 8)) {
            throw std::invalid_argument("the arrays must have one type, of 1, 2, 4 or 8 bytes, or uint8 for bits");
        }
        if (static_cast<int64_t>(det.shape(1)) != bytes(detectors) ||
            static_cast<int64_t>(obs.shape(1)) != bytes(observables) || first < 0 || from < 0 || from > to ||
            to > static_cast<int64_t>(std::min(det.shape(0), obs.shape(0)))) {
            throw std::invalid_argument("det and obs must have the columns and hold the shots");
        }
        if (write < 0 || write > static_cast<int>(Write::ones)) {
            throw std::invalid_argument("write must be a way to write");
        }
        const auto how = static_cast<Write>(write);
        const int64_t size = item ? item : 1, det_row = bytes(detectors) * size, obs_row = bytes(observables) * size;
        auto* det_out = static_cast<uint8_t*>(det.data());
        auto* obs_out = static_cast<uint8_t*>(obs.data());
        const auto put = [&](const uint8_t* rows, int64_t at, int64_t n) {
            write_columns(rows, stride_, n, 0, detectors, item, det_out + at * det_row, how, isa);
            write_columns(rows, stride_, n, detectors, observables, item, obs_out + at * obs_row, how, isa);
        };
        const auto room = static_cast<size_t>(shots_ * stride_);
        // A few shots of a tile that no call read yet are drawn alone, without count tables. If more of the tile is
        // wanted later, it is drawn whole.
        const int64_t only = (first + from) / shots_, begin = (first + from) % shots_;
        bool alone = to > from && to - from <= kFewShots && begin + to - from <= shots_ && shots_ > kFewShots;
        if (alone) {
            const std::lock_guard<std::mutex> hold(kept_lock_);
            alone = only != kept_tile_ && only != begun_tile_;
            begun_tile_ = only;
        }
        if (alone) {
            std::unique_ptr<uint8_t[]> few(new uint8_t[static_cast<size_t>((to - from) * stride_)]);
            nb::gil_scoped_release release;
            // Another thread can make the count tables now, so this reads the arrays of the constructor only.
            const bool drawn = wide_ ? draw_few_rows(plan<uint64_t>(false), only, begin, to - from, few.get(), isa)
                                     : draw_few_rows(plan<uint32_t>(false), only, begin, to - from, few.get(), isa);
            if (drawn) {
                put(few.get(), from, to - from);
                return;
            }
        }
        need_counts();
        nb::gil_scoped_release release;
        std::unique_ptr<uint8_t[]> rows;
        for (int64_t at = from; at < to;) {
            const int64_t tile = (first + at) / shots_, skip = (first + at) % shots_;
            const int64_t n = std::min(shots_ - skip, to - at);
            if (n == shots_) {
                if (!rows) {
                    rows.reset(new uint8_t[room]);
                }
                draw_tile(tile, rows.get(), isa);
                put(rows.get(), at, n);
            } else {
                const std::lock_guard<std::mutex> hold(kept_lock_);
                if (kept_tile_ != tile) {
                    if (!kept_) {
                        kept_.reset(new uint8_t[room]);
                    }
                    draw_tile(tile, kept_.get(), isa);
                    kept_tile_ = tile;
                }
                put(kept_.get() + skip * stride_, at, n);
            }
            at += n;
        }
        if (how == Write::stream) {
            write_fence();
        }
    }

private:
    static constexpr int64_t kFewShots = 32;

    // Makes the count tables, if the plan came without them. The caller holds the GIL.
    void need_counts() {
        if (ready_) {
            return;
        }
        std::vector<int64_t> blocks(blocks_.data(), blocks_.data() + n_blocks_ * kBlockFields);
        std::vector<uint64_t> counts;
        std::vector<int32_t> guide;
        make_counts(blocks.data(), static_cast<size_t>(n_blocks_), mean_.data(), shots_, slow_counts_, counts, guide);
        // Another thread can have been here, if the tables needed Python.
        if (!ready_) {
            own_blocks_.swap(blocks);
            own_counts_.swap(counts);
            own_guide_.swap(guide);
            ready_ = true;
        }
    }

    void draw_tile(int64_t tile, uint8_t* out, Isa isa) const {
        if (wide_) {
            draw_event_rows(plan<uint64_t>(), tile, 1, out, isa);
        } else {
            draw_event_rows(plan<uint32_t>(), tile, 1, out, isa);
        }
    }

    // Without `counted` it has the arrays of the constructor, which can lack the count tables.
    template <class Entry>
    EventPlan2<Entry> plan(bool counted = true) const {
        const bool own = counted && !own_guide_.empty();
        return {own ? own_blocks_.data() : blocks_.data(), n_blocks_,
                cells_.data(),   own ? own_counts_.data() : counts_.data(),
                own ? own_guide_.data() : guide_.data(),
                entries_.data(),
                static_cast<const Entry*>(entry_.data()),
                choice_.data(),  choices_.data(),
                factors_.data(), shots_,
                stride_,         start_,
                gamma_,          stream_,
                mean_.data()};
    }

    Table blocks_;
    int64_t n_blocks_;
    Cells cells_;
    Array<uint64_t> counts_;
    Array<int32_t> guide_;
    Array<int64_t> entries_;
    nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu, nb::ro> entry_;
    Mean mean_;
    nb::object slow_counts_;
    Array<int64_t> choice_;
    Table choices_;
    Array<uint64_t> factors_;
    int64_t shots_, stride_;
    uint64_t start_, gamma_, stream_;
    // The blocks with their count tables, if the plan came without. Written once, before the first read.
    std::vector<int64_t> own_blocks_;
    std::vector<uint64_t> own_counts_;
    std::vector<int32_t> own_guide_;
    bool ready_ = false;    // the count tables are there
    bool wide_ = false;
    // The rows of the tile that the last sample ended in.
    std::mutex kept_lock_;
    std::unique_ptr<uint8_t[]> kept_;
    int64_t kept_tile_ = -1;
    int64_t begun_tile_ = -1;   // the last tile of which a few shots were drawn alone
};

}  // namespace

void bind_poisson_rows(nb::module_& m) {
    nb::class_<EventRows>(m, "EventRows")
        .def(nb::init<Table, Cells, Array<uint64_t>, Array<int32_t>, Array<int64_t>,
                      nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu, nb::ro>, Array<int64_t>, Table,
                      Array<uint64_t>, Mean, nb::object, int64_t, int64_t, uint64_t, uint64_t, uint64_t>())
        .def("draw", &EventRows::draw)
        .def("sample", &EventRows::sample);
    m.def("poisson_quick_count", &quick_count);
    m.def("poisson_quick_counts", [](double mean, const std::vector<uint64_t>& words) {
        const QuickCounts count(mean);
        std::vector<int64_t> out;
        for (const uint64_t u : words) out.push_back(count(u));
        return out;
    });
}

}  // namespace sdim_native
