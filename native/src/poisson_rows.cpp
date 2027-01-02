// The kernel of the event sampler at q = 2, and the class EventRows for every q. docs/design/noise-events.md has the rules
// that fix every bit, and sdim/_poisson_draw.py is the same kernel in numba.
//
// The work of a block and a tile has three steps: the words of the eight lanes, then the source, the row and the
// coefficients of each event, then the flips. An instruction set replaces the first two. With AVX2 and AVX-512
// the byte and the bit of each flip are also computed for 8 entries at once. The flips themselves hit random
// bytes, so they are one at a time everywhere.
#include "poisson_rows.hpp"
#include "first_call_place.hpp"

#include "numpy_out.hpp"
#include "poisson_lanes.hpp"
#include "poisson_sparse.hpp"
#include "scratch_lease.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace sdim_native {
namespace {

using namespace lanes;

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
    if constexpr (requires { V::kFlip; } && sizeof(Entry) == 4) {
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
// A block with more entries than this has them beyond the L2 cache.
constexpr size_t kFarEntries = size_t{1} << 19;

// Asks for the entries of a round before the first of them is used, so that the reads from memory overlap.
template <class Entry>
SDIM_PR_INLINE void fetch_entries(const Entry* entry, int64_t size, uint64_t many, const Round& at, int n) {
#if defined(__GNUC__) || defined(__clang__)
    if (many * static_cast<size_t>(size) * sizeof(Entry) > kFarEntries) {
        for (int i = 0; i < n; ++i) {
            __builtin_prefetch(entry + static_cast<size_t>(at.source[i]) * static_cast<size_t>(size));
        }
    }
#endif
}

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
        const uint64_t* value = w.values(words, i);
        const int64_t* row = p.entries + b[kRow] + static_cast<int64_t>(source) * rank;
        const uint64_t* factor = nullptr;
        if (once) {
            factor = first_event_factors(p, b, w, at, j, value[0], seen);
            if (!factor) {
                continue;
            }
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

// Flips with the rows of a BitRows.
template <class Plan>
SDIM_PR_INLINE void flip_rows(const Plan& p, const int64_t* f, const Round& at, int n, uint8_t* out) {
    const int64_t words = p.bit_rows->words;
    const uint64_t* first = p.bit_rows->bits.data() + p.bit_rows->first[static_cast<size_t>((f - p.blocks) / kBlockFields)];
    for (int i = 0; i < n; ++i) {
        const uint64_t* own = first + 4 * static_cast<int64_t>(at.source[i]) * words;
        uint8_t* const row = out + at.base[i];
        for (unsigned pick = at.pick[i]; pick; pick &= pick - 1) {
            const auto* from = reinterpret_cast<const uint8_t*>(own + std::countr_zero(pick) * words);
            for (int64_t k = 0; k < p.stride; ++k) row[k] ^= from[k];
        }
    }
}

template <class Entry, class V>
SDIM_PR_INLINE bool draw(const EventPlan2<Entry>& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    return draw_tiles<V>(p, first, n, out, few, [](const int64_t* f) { return f[kWidth] != 0; },
                         [&p](const int64_t* f, const Where& w, const uint64_t* words, const Round& at, int events,
                              const int* which, Seen& seen, uint8_t* tile) {
                             if (f[kWidth] && p.bit_rows && p.bit_rows->first[static_cast<size_t>((f - p.blocks) / kBlockFields)] >= 0) {
                                 flip_rows(p, f, at, events, tile);
                             } else if (f[kWidth]) {
                                 fetch_entries(p.entry + f[kEntry], f[kWidth], w.many, at, events);
                                 flip_block<Entry, V>(tile, p.entry + f[kEntry], f[kWidth], at, events);
                             } else {
                                 flip_lists(p, f, w, words, at, events, which, seen, tile);
                             }
                         });
}

#if defined(SDIM_PR_X86)

struct Avx2Flip : Avx2 {
    static constexpr bool kFlip = true;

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
};

struct Avx512Flip : Avx512 {
    static constexpr bool kFlip = true;

    template <int size>
    SDIM_PR_TARGET(SDIM_PR_512) static void flip(uint8_t* out, const uint32_t* entry, const Round& at, int n) {
        Avx2Flip::flip<size>(out, entry, at, n);
    }
};

template <class Entry>
SDIM_PR_TARGET("avx2")
bool draw_avx2(const EventPlan2<Entry>& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    return few ? draw<Entry, Avx2Flip>(p, first, n, out, few) : draw<Entry, Avx2Flip>(p, first, n, out, nullptr);
}

template <class Entry>
SDIM_PR_TARGET(SDIM_PR_512)
bool draw_avx512(const EventPlan2<Entry>& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    return few ? draw<Entry, Avx512Flip>(p, first, n, out, few) : draw<Entry, Avx512Flip>(p, first, n, out, nullptr);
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
bool draw_event_rows(const EventPlan2<Entry>& plan, int64_t first, int64_t n, uint8_t* out, Isa isa) {
    return draw_with(plan, first, n, out, nullptr, isa);
}

template <class Entry>
bool draw_few_rows(const EventPlan2<Entry>& plan, int64_t tile, int64_t first, int64_t n, uint8_t* out, Isa isa) {
    Few few;
    few.first = first;
    few.n = n;
    return draw_with(plan, tile, 1, out, &few, isa);
}

SDIM_FIRST_CALL int64_t quick_count(double mean, uint64_t u) {
    // The terms P(N = n) / P(N = m) for m = floor(mean), up to the first below 2**-60 on each side, at most kMost of them.
    // docs/design/noise-events.md proves that every sum below, over the sum of all terms, is within 2e-11 of the exact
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
using namespace nb::literals;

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

// A plan of sdim._poisson_build and the key of a stream. It holds the arrays, whose contents it trusts.
class EventRows : public TileSource {
public:
    // With arrays of its own.
    EventRows(EventArrays&& own, nb::object slow_counts, int64_t shots, int64_t stride, uint64_t start, uint64_t gamma,
              uint64_t stream, uint64_t q, uint64_t nprime, int64_t per_word)
        : own_(std::move(own)), parts_(std::move(own_.later)), n_blocks_(static_cast<int64_t>(own_.view().n_blocks())),
          at_{own_.view().blocks.data(), own_.view().cells.get(), own_.view().counts.data(), own_.view().guide.data(),
              q == 2 ? own_.view().short_entries.data() : own_.view().entries.get(),
              q == 2 ? static_cast<const void*>(own_.view().entry.get()) : own_.view().wide_entry.get(), own_.view().choice.data(),
              own_.view().choices.data(), own_.view().factors.data(), own_.view().mean.get()},
          n_entries_(static_cast<int64_t>(own_.view().n_entries)), slow_counts_(std::move(slow_counts)), shots_(shots),
          stride_(stride), start_(start), gamma_(gamma), stream_(stream), q_(q), nprime_(nprime), per_word_(per_word) {
        events_ = sum_events();
        wide_ = q != 2;
        ready_ = !own_.view().guide.empty() || n_blocks_ == 0;
    }

    EventRows(Table blocks, Cells cells, Array<uint64_t> counts, Array<int32_t> guide, Array<int64_t> entries,
              nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu, nb::ro> entry, Array<int64_t> choice,
              Table choices, Array<uint64_t> factors, Mean mean, nb::object slow_counts, int64_t shots, int64_t stride,
              uint64_t start, uint64_t gamma, uint64_t stream, uint64_t q, uint64_t nprime, int64_t per_word)
        : parts_(nullptr), held_{blocks, cells, counts, guide, entries, entry, choice, choices, factors, mean},
          n_blocks_(static_cast<int64_t>(blocks.shape(0))),
          at_{blocks.data(), cells.data(), counts.data(), guide.data(), entries.data(), entry.data(), choice.data(),
              choices.data(), factors.data(), mean.data()},
          n_entries_(static_cast<int64_t>(entries.shape(0))), slow_counts_(std::move(slow_counts)), shots_(shots),
          stride_(stride), start_(start), gamma_(gamma), stream_(stream), q_(q), nprime_(nprime), per_word_(per_word) {
        wide_ = entry.dtype() == nb::dtype<uint64_t>();
        if (!wide_ && entry.dtype() != nb::dtype<uint32_t>()) {
            throw std::invalid_argument("entry must be uint32 or uint64");
        }
        if (q < 2 || q >= uint64_t{1} << 31 || per_word < 1 || (q > 2 && !wide_)) {
            throw std::invalid_argument("q must be below 2**31, with entries of 64 bits above 2");
        }
        if (blocks.shape(1) != kBlockFields || choices.shape(1) != 4 ||
            (guide.shape(0) != 0 && guide.shape(0) != blocks.shape(0) << kGuideBits) ||
            mean.shape(0) != blocks.shape(0)) {
            throw std::invalid_argument("the arrays do not have the shapes of a plan");
        }
        // The field of an event has room for 1,024 shots, and the bytes of a tile have to fit into int64.
        if (shots < 1 || shots > 1024 || (shots & (shots - 1)) != 0 || stride < 1 || stride > INT64_MAX / shots) {
            throw std::invalid_argument("shots must be a power of two up to 1024, and stride positive and not too large");
        }
        // The external mean needs a row for every block before sum_events can read it.
        events_ = sum_events();
        ready_ = guide.shape(0) != 0 || blocks.shape(0) == 0;
    }

    void draw(int64_t first, int64_t n, Out out, const std::string& isa_text) {
        const Isa isa = checked_isa(isa_text);
        check_tiles(first, n);
        const auto tile = static_cast<size_t>(shots_ * stride_);
        if (out.shape(0) % tile != 0 || out.shape(0) / tile != static_cast<size_t>(n)) {
            throw std::invalid_argument("out must hold exactly the rows of the tiles");
        }
        uint8_t* to = out.data();
        parts_.need_all();
        need_counts();
        need_grid(n);
        nb::gil_scoped_release release;
        draw_tiles(first, n, to, isa, true);
    }

    // Writes shots first + from .. first + to - 1 of the stream to rows from .. to - 1 of `det` and `obs`, the detectors
    // and the observables. The arrays have numbers of 1, 2, 4 or 8 bytes, or packed bits in uint8. `write` is a number
    // of Write. A tile of which only a part is wanted is kept for the next call.
    void sample(int64_t first, int64_t from, int64_t to, Values det, Values obs, int64_t detectors, int64_t observables,
                bool packed, int write, const std::string& isa_text) {
        const Isa isa = checked_isa(isa_text);
        const int item = packed ? 0 : static_cast<int>(det.dtype().bits) / 8;
        const auto bytes = [&](int64_t width) { return packed ? (width + 7) >> 3 : width; };
        const int from_item = q_ == 2 ? 0 : residue_bytes(q_);
        // The most columns of a row, so that no sum below can overflow.
        const int64_t columns = q_ == 2 ? std::min(stride_, (INT64_MAX - 7) / 8) * 8 : stride_ / from_item;
        if (detectors < 0 || observables < 0 || detectors > columns || observables > columns - detectors) {
            throw std::invalid_argument("the rows do not have these columns");
        }
        if ((item != 0 && item != 1 && item != 2 && item != 4 && item != 8) || det.dtype() != obs.dtype() ||
            (packed && det.dtype().bits != 8)) {
            throw std::invalid_argument("the arrays must have one type, of 1, 2, 4 or 8 bytes, or uint8 for bits");
        }
        if (item < from_item) {
            throw std::invalid_argument("the type of the arrays does not hold the residues");
        }
        if (static_cast<int64_t>(det.shape(1)) != bytes(detectors) ||
            static_cast<int64_t>(obs.shape(1)) != bytes(observables) || first < 0 || from < 0 || from > to ||
            to > static_cast<int64_t>(std::min(det.shape(0), obs.shape(0)))) {
            throw std::invalid_argument("det and obs must have the columns and hold the shots");
        }
        if (write < 0 || write > static_cast<int>(Write::clear)) {
            throw std::invalid_argument("write must be a way to write");
        }
        // With 8 blocks or fewer the tiles of a stream can reach shot 2**63, which this call cannot count.
        if (to > INT64_MAX - shots_ || first > INT64_MAX - shots_ - to) {
            throw std::invalid_argument("the stream of this seed has no such shots");
        }
        check_tiles(first / shots_, (first % shots_ + to + shots_ - 1) / shots_);
        write_shots(first, from, to, static_cast<uint8_t*>(det.data()), static_cast<uint8_t*>(obs.data()), detectors,
                    observables, item, static_cast<Write>(write), isa, static_cast<int64_t>(det.shape(0)));
    }

    // New detector and observable arrays. Ordinarily the call stays in one tile and below the
    // buffer pool's byte threshold. For unpacked, native-width results the caller can also ask for
    // that many values across tiles, after checking the work of every tile.
    template <bool residues>
    SDIM_FIRST_CALL nb::object sample_new(int64_t first, int64_t n, nb::handle dtype, int64_t detectors, int64_t observables, bool packed,
                          const std::string& isa_text) {
        if (first < 0 || n < 1 || n > (residues ? kSmallBytes - 1 : shots_) ||
            first > INT64_MAX - shots_ - n || (!residues && first % shots_ + n > shots_)) {
            return nb::none();
        }
        const Isa isa = checked_isa(isa_text);
        const int from_item = q_ == 2 ? 0 : residue_bytes(q_);
        auto& np = numpy_out_detail::numpy();
        if (detectors < 0 || observables < 0 || detectors > INT32_MAX || observables > INT32_MAX ||
            (q_ == 2 ? (detectors + observables + 7) >> 3 : (detectors + observables) * from_item) > stride_ ||
            !np.ok() || (packed && q_ != 2) ||
            Py_TYPE(Py_TYPE(dtype.ptr())) != Py_TYPE(Py_TYPE(np.i64))) {
            return nb::none();
        }
        int64_t item = from_item;
        if constexpr (residues) {
            if (!item) item = 1;
            if (packed || (dtype.ptr() != (item == 1 ? np.u8 : item == 2 ? np.u16 : np.u32) &&
                           !(item == 4 && dtype.ptr() == np.i32)))
                return nb::none();
        } else {
            if (dtype.ptr() == np.u8) item = 1;
            else if (dtype.ptr() == np.i64 || dtype.ptr() == np.u64) item = 8;
            else if (dtype.ptr() == np.u16) item = 2;
            else if (dtype.ptr() == np.u32 || dtype.ptr() == np.i32) item = 4;
            else {
                // The public sampler checks this too. A matching item size alone does not
                // make the destination an array of native integers.
                const auto kind = nb::cast<std::string>(dtype.attr("kind"));
                if ((kind != "i" && kind != "u") || !nb::cast<bool>(dtype.attr("isnative"))) return nb::none();
                item = nb::cast<int64_t>(dtype.attr("itemsize"));
            }
        }
        if ((item != 1 && item != 2 && item != 4 && item != 8) || item < from_item || (packed && item != 1)) {
            return nb::none();
        }
        const int64_t det_columns = packed ? (detectors + 7) >> 3 : detectors;
        const int64_t obs_columns = packed ? (observables + 7) >> 3 : observables;
        if (n * std::max(det_columns, obs_columns) * (residues ? 1 : item) >= kSmallBytes) {
            return nb::none();
        }
        if ((residues ? first + n - 1 : first) / shots_ >= kMaxPairs / std::max<int64_t>(n_blocks_, 1)) {
            return nb::none();
        }
        void *det_at = nullptr, *obs_at = nullptr;
        const nb::object det = nb::steal(
            np.empty(dtype.ptr(), 2, static_cast<size_t>(n), static_cast<size_t>(det_columns), det_at));
        const nb::object obs = det.is_valid() ? nb::steal(np.empty(dtype.ptr(), 2, static_cast<size_t>(n),
                                                                   static_cast<size_t>(obs_columns), obs_at))
                                              : nb::object();
        if (!obs.is_valid()) {
            throw nb::python_error();
        }
        write_shots(first, 0, n, static_cast<uint8_t*>(det_at), static_cast<uint8_t*>(obs_at), detectors, observables,
                    packed ? 0 : static_cast<int>(item), Write::all, isa, n);
        return nb::make_tuple(det, obs);
    }

    // The shots first .. first + n - 1 as sparse rows, the rows that `sample` gives: (offsets, columns, values, observables),
    // the offsets and columns in int64, the values and the dense observables in `dtype`, a NumPy type of integers or bool.
    // `way` is 0, or 1 or 2 to draw from the events or through dense rows whatever is faster.
    nb::object sparse(int64_t first, int64_t n, nb::handle dtype, int64_t detectors, int64_t observables, int way,
                      const std::string& isa_text) {
        const Isa isa = checked_isa(isa_text);
        const int from_item = q_ == 2 ? 0 : residue_bytes(q_);
        const auto item = nb::cast<int64_t>(dtype.attr("itemsize"));
        if (way < 0 || way > 2) throw std::invalid_argument("way must be 0, 1 or 2");
        check_sparse(first, n, detectors, observables);
        if ((item != 1 && item != 2 && item != 4 && item != 8) || item < from_item) {
            throw std::invalid_argument("the type does not hold the residues");
        }
        const bool marks = way ? way == 1 : marks_pay();
        // The buffers of a thread stay from call to call, since new pages for them cost more than a small call. A count
        // callback or a NumPy allocation can enter sparse again on this thread, so each call holds buffers of its own.
        struct Scratch : SparseOut {
            void trim() {
                if (bytes() > kSparseBytes) *this = Scratch{};
            }
        };
        ScratchLease<Scratch> held;
        SparseOut& out = *held;
        out.clear();
        out.counts.reserve(static_cast<size_t>(n));
        if (n > 0) {
            sparse_shots(first, n, detectors, detectors + observables, marks, isa, out);
        }
        return sparse_arrays(out, n, dtype, item, observables);
    }

    int64_t dimension() const override { return static_cast<int64_t>(q_); }
    int64_t tile_shots() const override { return shots_; }
    void prepare(int64_t first, int64_t n, int64_t detectors, int64_t observables) override {
        check_sparse(first, n, detectors, observables);
        parts_.need_all();
        need_counts();
        if (!marks_pay()) need_grid(n / shots_ + 1);
    }
    void draw_tile(int64_t tile, int64_t detectors, int64_t columns, Isa isa, SparseOut& out) override {
        bool drawn;
        if (marks_pay()) {
            drawn = with_plan(true, [&](const auto& p) { return event_rows(p, {tile, 1, detectors, columns}, out, isa); });
        } else {
            const std::unique_ptr<uint8_t[]> rows(new uint8_t[static_cast<size_t>(shots_ * stride_)]);
            drawn = draw_tiles(tile, 1, rows.get(), isa, true);
            if (drawn) scan_rows(rows.get(), stride_, shots_, detectors, columns, q_ == 2 ? 0 : residue_bytes(q_), out);
        }
        if (!drawn) throw std::runtime_error("a tile was drawn before its count tables were there");
    }

    void draw_passes(const Passes& section, int64_t from, int64_t tiles, Isa isa, PassRows& rows) override {
        if (!with_plan(true, [&](const auto& p) { return pass_events(p, section, from, tiles, rows, isa); }))
            throw std::runtime_error("a tile was drawn before its count tables were there");
    }

    int64_t blocks() const { return n_blocks_; }

    // The mean number of events of a shot.
    double events() const { return events_; }

private:
    void check_sparse(int64_t first, int64_t n, int64_t detectors, int64_t observables) const {
        const int64_t most = q_ == 2 ? std::min(stride_, INT64_MAX / 8) * 8 : stride_ / residue_bytes(q_);
        if (first < 0 || n < 0 || n > INT64_MAX - shots_ - first || detectors < 0 || observables < 0 || detectors > most ||
            observables > most - detectors) {
            throw std::invalid_argument("the stream of this seed has no such shots or columns");
        }
        check_tiles(first / shots_, (first % shots_ + n + shots_ - 1) / shots_);
    }

    // Whether sparse rows straight from the events are faster than through dense ones. An event costs about as much as `cost`
    // bytes of a dense row, and a shot less. Measured on surface and repetition codes and on random models of 30 to 30,000
    // detectors.
    bool marks_pay() const {
        const int item = q_ == 2 ? 0 : residue_bytes(q_);
        const double cost = q_ == 2 ? 30 : item == 1 ? 120 : item == 2 ? 35 : 80;
        return static_cast<double>(stride_) + 20 >= cost * events_;
    }

    double sum_events() const {
        double sum = 0;
        for (int64_t b = 0; b < n_blocks_; ++b) {
            sum += static_cast<double>(at_.mean[3 * b + 2]) + 0x1p-64 * static_cast<double>(at_.mean[3 * b + 1]);
        }
        return sum;
    }

    void sparse_shots(int64_t first, int64_t n, int64_t detectors, int64_t columns, bool marks, Isa isa, SparseOut& out) {
        const int item = q_ == 2 ? 0 : residue_bytes(q_);
        const int64_t only = first / shots_, begin = first % shots_, tiles = (begin + n + shots_ - 1) / shots_;
        if (draws_alone(only, begin, n)) {
            nb::gil_scoped_release release;
            const bool drawn = with_plan(false, [&](const auto& p) {
                if (marks) return event_rows(p, {only, 1, detectors, columns, begin, n}, out, isa);
                std::unique_ptr<uint8_t[]> few(new uint8_t[static_cast<size_t>(n * stride_)]);
                if (!draw_few_rows(p, only, begin, n, few.get(), isa)) return false;
                scan_rows(few.get(), stride_, n, detectors, columns, item, out);
                return true;
            });
            if (drawn) return;
            out.clear();
        }
        parts_.need_all();
        bool counted = counts_pay(tiles);
        if (counted) need_counts();
        if (!marks) need_grid(tiles);
        const auto whole = [&](int64_t tile, int64_t some, SparseOut& to) {
            return with_plan(counted, [&](const auto& p) { return event_rows(p, {tile, some, detectors, columns}, to, isa); });
        };
        const auto draw = [&] {
            nb::gil_scoped_release release;
            std::unique_ptr<uint8_t[]> rows;
            for (int64_t at = 0; at < n;) {
                const int64_t tile = (first + at) / shots_, skip = (first + at) % shots_;
                int64_t now = std::min(shots_ - skip, n - at);
                if (now == shots_ && marks) {
                    now = (n - at) / shots_ * shots_;
                    if (!whole(tile, now / shots_, out)) return false;
                } else if (now == shots_) {
                    if (!rows) rows.reset(new uint8_t[static_cast<size_t>(shots_ * stride_)]);
                    if (!draw_tiles(tile, 1, rows.get(), isa, counted)) return false;
                    scan_rows(rows.get(), stride_, now, detectors, columns, item, out);
                } else {
                    const std::lock_guard<sdim_native::ForkLock> hold(kept_lock_);
                    if (marks && kept_tile_ != tile) {
                        if (kept_sparse_tile_ != tile || kept_detectors_ != detectors) {
                            kept_sparse_tile_ = kNoTile;
                            kept_sparse_.clear();
                            if (!whole(tile, 1, kept_sparse_)) return false;
                            kept_offsets_.assign(1, 0);
                            for (const int64_t c : kept_sparse_.counts) kept_offsets_.push_back(kept_offsets_.back() + c);
                            // Last, since any allocation above can throw.
                            kept_detectors_ = detectors;
                            kept_sparse_tile_ = tile;
                        }
                        append_kept(skip, now, columns - detectors, out);
                    } else {
                        if (!keep_tile(tile, isa, counted)) return false;
                        scan_rows(kept_.get() + skip * stride_, stride_, now, detectors, columns, item, out);
                    }
                }
                at += now;
            }
            return true;
        };
        if (!draw()) {
            need_counts();
            counted = true;
            out.clear();
            draw();
        }
    }

    // Appends the shots from .. from + n - 1 of the kept sparse tile. The caller holds its lock.
    void append_kept(int64_t from, int64_t n, int64_t observables, SparseOut& out) const {
        const auto add = [](auto& to, const auto& all, int64_t a, int64_t b) { to.insert(to.end(), all.begin() + a, all.begin() + b); };
        const int64_t a = kept_offsets_[static_cast<size_t>(from)], b = kept_offsets_[static_cast<size_t>(from + n)];
        add(out.counts, kept_sparse_.counts, from, from + n);
        add(out.cols, kept_sparse_.cols, a, b);
        if (q_ != 2) add(out.values, kept_sparse_.values, a, b);
        add(out.obs, kept_sparse_.obs, from * observables, (from + n) * observables);
    }

    // The arrays of `sparse`.
    static nb::object sparse_arrays(SparseOut& out, int64_t n, nb::handle dtype, int64_t item, int64_t observables) {
        auto& np = numpy_out_detail::numpy();
        if (!np.ok()) throw std::runtime_error("numpy.empty is not there");
        const auto make = [&](PyObject* type, int nd, size_t rows, size_t cols, void*& at) {
            if (8 * rows * (nd == 1 ? 1 : cols) < output_pool::kMinBytes) {
                nb::object small = nb::steal(np.empty(type, nd, rows, cols, at));
                if (!small.is_valid()) throw nb::python_error();
                return small;
            }
            const Py_ssize_t dims[2] = {static_cast<Py_ssize_t>(rows), static_cast<Py_ssize_t>(cols)};
            nb::object made = nb::steal(output_pool::new_array(type, nd, dims, false, nullptr));
            Py_buffer view;
            if (!made.is_valid() || PyObject_GetBuffer(made.ptr(), &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
                throw nb::python_error();
            }
            at = view.buf;
            PyBuffer_Release(&view);
            return made;
        };
        void *offsets_at = nullptr, *cols_at = nullptr, *values_at = nullptr, *obs_at = nullptr;
        const size_t found = out.cols.size(), rows = static_cast<size_t>(n);
        const nb::object offsets = make(np.i64, 1, rows + 1, 0, offsets_at), cols = make(np.i64, 1, found, 0, cols_at);
        const nb::object values = make(dtype.ptr(), 1, found, 0, values_at);
        const nb::object obs = make(dtype.ptr(), 2, rows, static_cast<size_t>(observables), obs_at);
        {
            nb::gil_scoped_release release;
            auto* sums = static_cast<int64_t*>(offsets_at);
            sums[0] = 0;
            for (size_t i = 0; i < rows; ++i) sums[i + 1] = sums[i] + out.counts[i];
            if (found) std::memcpy(cols_at, out.cols.data(), 8 * found);
            const auto fill = [&](auto* v, auto* o) {
                using T = std::remove_pointer_t<decltype(v)>;
                if (out.values.empty()) {
                    std::fill_n(v, found, T{1});
                } else {
                    for (size_t i = 0; i < found; ++i) v[i] = static_cast<T>(out.values[i]);
                }
                for (size_t i = 0; i < out.obs.size(); ++i) o[i] = static_cast<T>(out.obs[i]);
            };
            switch (item) {
                case 1: fill(static_cast<uint8_t*>(values_at), static_cast<uint8_t*>(obs_at)); break;
                case 2: fill(static_cast<uint16_t*>(values_at), static_cast<uint16_t*>(obs_at)); break;
                case 4: fill(static_cast<uint32_t*>(values_at), static_cast<uint32_t*>(obs_at)); break;
                default: fill(static_cast<uint64_t*>(values_at), static_cast<uint64_t*>(obs_at)); break;
            }
        }
        return nb::make_tuple(offsets, cols, values, obs);
    }

    // Whether the shots begin .. begin + n - 1 of a tile are drawn alone, without count tables: a few shots of a tile that no
    // call read yet. If more of the tile is wanted later, it is drawn whole.
    bool draws_alone(int64_t tile, int64_t begin, int64_t n) {
        if (n <= 0 || n > std::min(kFewShots, shots_ / 2) || begin + n > shots_) return false;
        const std::lock_guard<sdim_native::ForkLock> hold(kept_lock_);
        // After a kept tile the calls go on through this one.
        const int64_t kept = std::max(kept_tile_, kept_sparse_tile_);
        const bool alone = tile != kept_tile_ && tile != kept_sparse_tile_ && tile != begun_tile_ && tile != kept + 1;
        begun_tile_ = tile;
        return alone;
    }

    // Whether a call for so many tiles takes the count tables. They cost more than the numbers of events of a few tiles
    // without them. The rows are the same.
    bool counts_pay(int64_t tiles) {
        if (ready_ || tiles > kQuickTiles - quick_tiles_) return true;
        quick_tiles_ += tiles;
        return false;
    }

    // Keeps a tile of dense rows. False if it needs the count tables. The caller holds the lock.
    bool keep_tile(int64_t tile, Isa isa, bool counted) {
        if (kept_tile_ == tile) return true;
        if (!kept_) kept_.reset(new uint8_t[static_cast<size_t>(shots_ * stride_)]);
        kept_tile_ = kNoTile;
        if (!draw_tiles(tile, 1, kept_.get(), isa, counted)) return false;
        kept_tile_ = tile;
        return true;
    }

    // Copy a positive number of bytes per row. The last piece ends
    // at the end of the row, possibly overlapping the preceding one.
    SDIM_FIRST_CALL void split(const uint8_t* rows, int64_t n, uint8_t* out, int64_t width) const {
        const auto pieces = [&](auto bytes) {
            constexpr int64_t step = decltype(bytes)::value;
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t* from = rows + i * stride_;
                uint8_t* to = out + i * width;
                for (int64_t j = 0; j < width - step; j += step) std::memcpy(to + j, from + j, step);
                std::memcpy(to + (width - step), from + (width - step), step);
            }
        };
        if (width >= 16) pieces(std::integral_constant<int, 16>{});
        else if (width >= 8) pieces(std::integral_constant<int, 8>{});
        else if (width >= 4) pieces(std::integral_constant<int, 4>{});
        else if (width >= 2) pieces(std::integral_constant<int, 2>{});
        else pieces(std::integral_constant<int, 1>{});
    }

    // `sample` for checked arguments. `item` is the bytes of a value, 0 for packed bits, and `whole` the shots of the call
    // that this is a part of.
    SDIM_FIRST_CALL void write_shots(int64_t first, int64_t from, int64_t to, uint8_t* det_out, uint8_t* obs_out, int64_t detectors,
                     int64_t observables, int item, Write how, Isa isa, int64_t whole) {
        const int from_item = q_ == 2 ? 0 : residue_bytes(q_);
        const auto row = [&](int64_t width) { return item ? width * item : (width + 7) >> 3; };
        const int64_t det_row = row(detectors), obs_row = row(observables);
        const auto put = [&](const uint8_t* rows, int64_t at, int64_t n) {
            if (q_ != 2) {
                // Short native-width rows only need splitting. Avoid entering
                // the widening kernels or calling a copy function for each row.
                if (item == from_item && how == Write::all && std::max(det_row, obs_row) <= 128) {
                    if (det_row) split(rows, n, det_out + at * det_row, det_row);
                    if (obs_row) split(rows + det_row, n, obs_out + at * obs_row, obs_row);
                    return;
                }
                write_residues(rows, from_item, stride_, n, 0, detectors, item, det_out + at * det_row, how, isa);
                write_residues(rows, from_item, stride_, n, detectors, observables, item, obs_out + at * obs_row, how, isa);
                return;
            }
            write_columns(rows, stride_, n, 0, detectors, item, det_out + at * det_row, how, isa);
            write_columns(rows, stride_, n, detectors, observables, item, obs_out + at * obs_row, how, isa);
        };
        const auto room = static_cast<size_t>(shots_ * stride_);
        const int64_t only = (first + from) / shots_, begin = (first + from) % shots_;
        if (draws_alone(only, begin, to - from)) {
            std::unique_ptr<uint8_t[]> few(new uint8_t[static_cast<size_t>((to - from) * stride_)]);
            nb::gil_scoped_release release;
            // Another thread can make the count tables now, so this reads the arrays of the constructor only.
            const bool drawn = with_plan(
                false, [&](const auto& p) { return draw_few_rows(p, only, begin, to - from, few.get(), isa); });
            if (drawn) {
                put(few.get(), from, to - from);
                if (how == Write::stream || how == Write::clear) {
                    write_fence();
                }
                return;
            }
        }
        parts_.need_all();
        bool counted = counts_pay(to > from ? (first + to - 1) / shots_ - only + 1 : 0);
        if (counted) {
            need_counts();
        }
        need_grid(whole / shots_ + 1);
        // False if a number of events needs a count table.
        const auto write_all = [&] {
            nb::gil_scoped_release release;
            std::unique_ptr<uint8_t[]> rows;
            for (int64_t at = from; at < to;) {
                const int64_t tile = (first + at) / shots_, skip = (first + at) % shots_;
                const int64_t n = std::min(shots_ - skip, to - at);
                if (n == shots_) {
                    if (!rows) {
                        rows.reset(new uint8_t[room]);
                    }
                    if (!draw_tiles(tile, 1, rows.get(), isa, counted)) {
                        return false;
                    }
                    put(rows.get(), at, n);
                } else {
                    const std::lock_guard<sdim_native::ForkLock> hold(kept_lock_);
                    if (!keep_tile(tile, isa, counted)) {
                        return false;
                    }
                    put(kept_.get() + skip * stride_, at, n);
                }
                at += n;
            }
            return true;
        };
        if (!write_all()) {
            // With no lock held, since the tables can need Python.
            need_counts();
            counted = true;
            write_all();
        }
        if (how == Write::stream || how == Write::clear) {
            write_fence();
        }
    }

    static constexpr int64_t kSmallBytes = 1 << 16;     // _SMALL_BYTES of sdim/_poisson_kernel.py
    static constexpr int64_t kFewShots = 32;
    static constexpr size_t kSparseBytes = size_t{1} << 24;     // of the buffers of `sparse` that a thread keeps
    static constexpr int64_t kNoTile = -2;     // not the one before tile 0
    static constexpr int64_t kQuickTiles = 4;   // without count tables, in all calls
    static constexpr int64_t kMaxPairs = int64_t{1} << 56;      // MAX_PAIRS of sdim/_poisson_plan.py

    // Throws if the stream does not have the tiles first .. first + n - 1.
    void check_tiles(int64_t first, int64_t n) const {
        const int64_t most = kMaxPairs / std::max<int64_t>(1, n_blocks_);
        if (first < 0 || n < 0 || first > most || n > most - first) {
            throw std::invalid_argument("the stream of this seed has no such shots");
        }
    }

    // Makes the count tables, if the plan came without them. The caller holds the GIL.
    void need_counts() {
        if (ready_) {
            return;
        }
        std::vector<int64_t> blocks(at_.blocks, at_.blocks + n_blocks_ * kBlockFields);
        std::vector<uint64_t> counts;
        std::vector<int32_t> guide;
        make_counts(blocks.data(), static_cast<size_t>(n_blocks_), at_.mean, shots_, slow_counts_, counts, guide);
        // Another thread can have been here, if the tables needed Python.
        if (!ready_) {
            own_blocks_.swap(blocks);
            own_counts_.swap(counts);
            own_guide_.swap(guide);
            ready_ = true;
        }
    }

    // Makes the matrices of the sources at q > 2, once, when a call for this many tiles and the calls before it are worth
    // them. The caller holds the GIL.
    void need_grid(int64_t tiles) {
        tiles_ = std::min(tiles_, INT64_MAX - 1 - tiles) + tiles;
        if (q_ == 2) {
            if (long_from_ < 0) long_from_ = bit_tiles(at_.blocks, n_blocks_, at_.mean, shots_, stride_);
            if (!own_bits_ && tiles_ >= long_from_) {
                own_bits_ = wide_ ? make_bit_rows(plan<uint64_t>(false)) : make_bit_rows(plan<uint32_t>(false));
                bits_.store(own_bits_.get(), std::memory_order_release);
            }
            return;
        }
        if (own_grid_ && (own_long_ || long_from_ == INT64_MAX)) return;
        const EventPlanQ p{plan<uint64_t>(true), q_, nprime_, per_word_, nullptr, nullptr};
        const int64_t rows = n_entries_ - 1;
        if (grid_from_ < 0) {
            grid_from_ = grid_tiles(p, rows);
            long_from_ = long_tiles(p, rows);
        }
        if (!own_long_ && tiles_ >= long_from_) {
            own_long_ = make_long_rows(p, rows);
            long_.store(own_long_.get(), std::memory_order_release);
        }
        if (!own_grid_ && tiles_ >= grid_from_) {
            own_grid_ = std::make_unique<SourceGrid>(make_grid(p, rows));
            grid_.store(own_grid_.get(), std::memory_order_release);
        }
    }

    // Without `counted` it uses no count tables, and gives false if it needs them.
    bool draw_tiles(int64_t first, int64_t n, uint8_t* out, Isa isa, bool counted) {
        return with_plan(counted, [&](auto p) {
            if constexpr (std::is_same_v<decltype(p), EventPlanQ>) {
                p.grid = grid_.load(std::memory_order_acquire);
                p.long_rows = long_.load(std::memory_order_acquire);
            } else {
                p.bit_rows = bits_.load(std::memory_order_acquire);
            }
            return draw_event_rows(p, first, n, out, isa);
        });
    }

    // use(plan) with the plan for the kernel of this q.
    template <class Use>
    bool with_plan(bool counted, Use use) {
        if (q_ != 2) {
            return use(EventPlanQ{plan<uint64_t>(counted), q_, nprime_, per_word_, nullptr, nullptr});
        }
        return wide_ ? use(plan<uint64_t>(counted)) : use(plan<uint32_t>(counted));
    }

    // Without `counted` it has the arrays of the constructor and no guide.
    template <class Entry>
    EventPlan2<Entry> plan(bool counted) {
        const bool own = counted && !own_guide_.empty();
        return {own ? own_blocks_.data() : at_.blocks, n_blocks_, at_.cells,
                own ? own_counts_.data() : at_.counts, !counted ? nullptr : own ? own_guide_.data() : at_.guide, at_.entries,
                static_cast<const Entry*>(at_.entry), at_.choice, at_.choices, at_.factors, shots_, stride_, start_,
                gamma_, stream_, at_.mean, &parts_};
    }

    // The arrays of the plan: those of NumPy, or its own.
    struct Pointers {
        const int64_t* blocks;
        const uint64_t *cells, *counts;
        const int32_t* guide;
        const int64_t* entries;
        const void* entry;
        const int64_t *choice, *choices;
        const uint64_t *factors, *mean;
    };
    EventArrays own_;
    BlockParts parts_;      // of own_
    struct Held {
        Table blocks;
        Cells cells;
        Array<uint64_t> counts;
        Array<int32_t> guide;
        Array<int64_t> entries;
        nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu, nb::ro> entry;
        Array<int64_t> choice;
        Table choices;
        Array<uint64_t> factors;
        Mean mean;
    };
    Held held_;
    int64_t n_blocks_;
    Pointers at_;
    int64_t n_entries_;
    nb::object slow_counts_;
    int64_t shots_, stride_;
    uint64_t start_, gamma_, stream_;
    uint64_t q_, nprime_;
    int64_t per_word_;
    // The blocks with their count tables, if the plan came without. Written once, before the first read.
    std::vector<int64_t> own_blocks_;
    std::vector<uint64_t> own_counts_;
    std::vector<int32_t> own_guide_;
    bool ready_ = false;    // the count tables are there
    bool wide_ = false;
    // Threads that draw read grid_, also while need_grid sets it.
    std::unique_ptr<SourceGrid> own_grid_;
    int64_t tiles_ = 0, grid_from_ = -1;
    std::atomic<const SourceGrid*> grid_{nullptr};
    // The same for the rows of many entries, which bits_ has at q = 2.
    std::unique_ptr<LongRows> own_long_;
    std::unique_ptr<BitRows> own_bits_;
    int64_t long_from_ = -1;
    std::atomic<const LongRows*> long_{nullptr};
    std::atomic<const BitRows*> bits_{nullptr};
    // The rows of the tile that the last sample ended in.
    sdim_native::ForkLock kept_lock_;
    std::unique_ptr<uint8_t[]> kept_;
    int64_t kept_tile_ = kNoTile;
    // The same as sparse rows, for `sparse`.
    SparseOut kept_sparse_;
    std::vector<int64_t> kept_offsets_;
    int64_t kept_sparse_tile_ = kNoTile, kept_detectors_ = 0;
    double events_ = 0;
    int64_t quick_tiles_ = 0;   // the tiles that calls took without count tables
    int64_t begun_tile_ = -1;   // the last tile of which a few shots were drawn alone
};

}  // namespace

nb::object make_event_rows(EventArrays&& arrays, nb::object slow_counts, int64_t shots, int64_t stride, uint64_t start,
                           uint64_t gamma, uint64_t stream, uint64_t q, uint64_t nprime, int64_t per_word) {
    return nb::cast(new EventRows(std::move(arrays), std::move(slow_counts), shots, stride, start, gamma, stream, q, nprime,
                                  per_word),
                    nb::rv_policy::take_ownership);
}

TileSource* tile_source_of(nb::handle rows) {
    return nb::isinstance<EventRows>(rows) ? nb::cast<EventRows*>(rows) : nullptr;
}

void bind_poisson_rows(nb::module_& m) {
    nb::class_<EventRows>(m, "EventRows")
        .def(nb::init<Table, Cells, Array<uint64_t>, Array<int32_t>, Array<int64_t>,
                      nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu, nb::ro>, Array<int64_t>, Table,
                      Array<uint64_t>, Mean, nb::object, int64_t, int64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int64_t>())
        // Without noconvert an array with strides would be copied, and the rows written to the copy.
        .def("draw", &EventRows::draw, "first"_a, "n"_a, "out"_a.noconvert(), "isa"_a)
        .def("sample", &EventRows::sample, "first"_a, "from"_a, "to"_a, "det"_a.noconvert(), "obs"_a.noconvert(),
             "detectors"_a, "observables"_a, "packed"_a, "write"_a, "isa"_a)
        .def("sample_new", &EventRows::sample_new<false>, "first"_a, "n"_a, "dtype"_a, "detectors"_a, "observables"_a,
             "packed"_a, "isa"_a)
        .def("sample_residues", &EventRows::sample_new<true>, "first"_a, "n"_a, "dtype"_a, "detectors"_a,
             "observables"_a, "packed"_a, "isa"_a)
        .def("sparse", &EventRows::sparse, "first"_a, "n"_a, "dtype"_a, "detectors"_a, "observables"_a, "way"_a, "isa"_a)
        .def_prop_ro("blocks", &EventRows::blocks)
        .def_prop_ro("events", &EventRows::events);
    m.def("poisson_quick_count", &quick_count);
    m.def("poisson_quick_counts", [](double mean, const std::vector<uint64_t>& words) {
        const QuickCounts count(mean);
        std::vector<int64_t> out;
        for (const uint64_t u : words) out.push_back(count(u));
        return out;
    });
}

}  // namespace sdim_native
