#include "record_shifts.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <iterator>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SDIM_SHIFT_X86 1
#define SDIM_SHIFT_FOR(x) __attribute__((target(x)))
#define SDIM_SHIFT_INLINE inline __attribute__((always_inline))
#endif

namespace sdim_native {

namespace {

constexpr double kOneCost = 4;      // of a step for a single record, in steps for a vector

// Which record of a vector the step has.
[[maybe_unused]] constexpr int only_lane(uint64_t mask) { return std::countr_zero(mask); }

#ifdef SDIM_SHIFT_X86
namespace avx512 {
#define SDIM_SHIFT_TARGET SDIM_SHIFT_FOR("avx512f,avx512bw,avx512dq,avx512vl,avx2,bmi,bmi2")
#define SDIM_SHIFT_OP SDIM_SHIFT_TARGET SDIM_SHIFT_INLINE static
template <class T>
struct Lanes {
    static constexpr int64_t kLanes = 64 / sizeof(T);
    using V = __m512i;
    SDIM_SHIFT_OP V zero() { return _mm512_setzero_si512(); }
    SDIM_SHIFT_OP V load(const T* from) { return _mm512_loadu_si512(from); }
    SDIM_SHIFT_OP void store(T* to, V v) { _mm512_storeu_si512(to, v); }
    SDIM_SHIFT_OP V all(T x) {
        if constexpr (sizeof(T) == 1) return _mm512_set1_epi8(static_cast<char>(x));
        else if constexpr (sizeof(T) == 2) return _mm512_set1_epi16(static_cast<short>(x));
        else return _mm512_set1_epi32(static_cast<int>(x));
    }
    SDIM_SHIFT_OP V masked(const T* from, uint64_t mask) {
        if constexpr (sizeof(T) == 1) return _mm512_maskz_loadu_epi8(mask, from);
        else if constexpr (sizeof(T) == 2) return _mm512_maskz_loadu_epi16(static_cast<__mmask32>(mask), from);
        else return _mm512_maskz_loadu_epi32(static_cast<__mmask16>(mask), from);
    }
    SDIM_SHIFT_OP V add(V v, V x, V q) {
        if constexpr (sizeof(T) == 1) {
            const V sum = _mm512_add_epi8(v, x);
            return _mm512_min_epu8(sum, _mm512_sub_epi8(sum, q));
        } else if constexpr (sizeof(T) == 2) {
            const V sum = _mm512_add_epi16(v, x);
            return _mm512_min_epu16(sum, _mm512_sub_epi16(sum, q));
        } else {
            const V sum = _mm512_add_epi32(v, x);
            return _mm512_min_epu32(sum, _mm512_sub_epi32(sum, q));
        }
    }
    SDIM_SHIFT_OP V subtract(V v, V x, V q) {
        if constexpr (sizeof(T) == 1) {
            const V rest = _mm512_sub_epi8(v, x);
            return _mm512_min_epu8(rest, _mm512_add_epi8(rest, q));
        } else if constexpr (sizeof(T) == 2) {
            const V rest = _mm512_sub_epi16(v, x);
            return _mm512_min_epu16(rest, _mm512_add_epi16(rest, q));
        } else {
            const V rest = _mm512_sub_epi32(v, x);
            return _mm512_min_epu32(rest, _mm512_add_epi32(rest, q));
        }
    }
};
#include "record_shifts_run.hpp"
#undef SDIM_SHIFT_TARGET
}  // namespace avx512

namespace avx2 {
#define SDIM_SHIFT_TARGET SDIM_SHIFT_FOR("avx2,bmi,bmi2")
template <class T>
struct Lanes {
    static constexpr int64_t kLanes = 32 / sizeof(T);
    using V = __m256i;
    SDIM_SHIFT_OP V zero() { return _mm256_setzero_si256(); }
    SDIM_SHIFT_OP V load(const T* from) { return _mm256_loadu_si256(reinterpret_cast<const V*>(from)); }
    SDIM_SHIFT_OP void store(T* to, V v) { _mm256_storeu_si256(reinterpret_cast<V*>(to), v); }
    SDIM_SHIFT_OP V all(T x) {
        if constexpr (sizeof(T) == 1) return _mm256_set1_epi8(static_cast<char>(x));
        else if constexpr (sizeof(T) == 2) return _mm256_set1_epi16(static_cast<short>(x));
        else return _mm256_set1_epi32(static_cast<int>(x));
    }
    SDIM_SHIFT_OP V masked(const T* from, uint64_t mask) {
        const V bits = _mm256_set1_epi32(static_cast<int>(mask));
        V lanes;
        if constexpr (sizeof(T) == 1) {
            const V own = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
            const V byte = _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303);
            lanes = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bits, byte), own), own);
        } else if constexpr (sizeof(T) == 2) {
            const V own = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
            lanes = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(static_cast<short>(mask)), own), own);
        } else {
            const V own = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            lanes = _mm256_cmpeq_epi32(_mm256_and_si256(bits, own), own);
        }
        return _mm256_and_si256(load(from), lanes);
    }
    SDIM_SHIFT_OP V add(V v, V x, V q) {
        if constexpr (sizeof(T) == 1) {
            const V sum = _mm256_add_epi8(v, x);
            return _mm256_min_epu8(sum, _mm256_sub_epi8(sum, q));
        } else if constexpr (sizeof(T) == 2) {
            const V sum = _mm256_add_epi16(v, x);
            return _mm256_min_epu16(sum, _mm256_sub_epi16(sum, q));
        } else {
            const V sum = _mm256_add_epi32(v, x);
            return _mm256_min_epu32(sum, _mm256_sub_epi32(sum, q));
        }
    }
    SDIM_SHIFT_OP V subtract(V v, V x, V q) {
        if constexpr (sizeof(T) == 1) {
            const V rest = _mm256_sub_epi8(v, x);
            return _mm256_min_epu8(rest, _mm256_add_epi8(rest, q));
        } else if constexpr (sizeof(T) == 2) {
            const V rest = _mm256_sub_epi16(v, x);
            return _mm256_min_epu16(rest, _mm256_add_epi16(rest, q));
        } else {
            const V rest = _mm256_sub_epi32(v, x);
            return _mm256_min_epu32(rest, _mm256_add_epi32(rest, q));
        }
    }
};
#include "record_shifts_run.hpp"
#undef SDIM_SHIFT_OP
#undef SDIM_SHIFT_TARGET
}  // namespace avx2
#endif

}  // namespace

ShiftRows::ShiftRows(int64_t q, int64_t detectors, int item, Isa isa, const std::vector<Record>& records, const std::vector<Term>& terms)
    : q_(q), detectors_(detectors), records_(static_cast<int64_t>(records.size())), lanes_((isa == Isa::avx512 ? 64 : 32) / item), item_(item),
      isa_(isa) {
    const int64_t L = lanes_, words = (records_ + L - 1) / L;
    constants_.assign(static_cast<size_t>(words * L * item), 0);
    constant_.assign(static_cast<size_t>(words), 0);
    // The steps of a vector by the depth of what they read in it, 0 for everything outside.
    struct Open {
        int depth;
        ShiftStep step;
    };
    std::vector<Open> open;
    int depths[64] = {};
    size_t term = 0;
    for (int64_t w = 0; w < words; ++w) {
        open.clear();
        const int64_t begin = w * L, end = std::min(begin + L, records_);
        const auto add = [&](int depth, ShiftStep::From from, bool minus, int64_t at, uint64_t bit) {
            // Neighbours mostly have the same steps, so the last ones are looked at first.
            for (size_t i = open.size(); i-- > 0;) {
                ShiftStep& s = open[i].step;
                // A bit twice would be one term less.
                if (open[i].depth == depth && s.from == from && s.minus == minus && s.at == at && !(s.mask & bit)) {
                    s.mask |= bit;
                    return;
                }
            }
            open.push_back({depth, {from, minus, 1, at, bit}});
        };
        for (int64_t j = begin; j < end; ++j) {
            const Record& r = records[static_cast<size_t>(j)];
            const int64_t k = j - begin;
            const uint64_t bit = uint64_t{1} << k;
            depths[k] = 0;
            if (r.detector < 0) {
                add(0, ShiftStep::fill, false, fills_++ - k, bit);
                term = r.terms;
                continue;
            }
            if (r.constant) {
                constant_[static_cast<size_t>(w)] = 1;
                std::memcpy(constants_.data() + j * item, &r.constant, static_cast<size_t>(item));      // little-endian
            }
            const int64_t at = r.detector - k;
            if (at < 0) add(0, ShiftStep::det_head, false, at + L, bit);
            else if (at + L > detectors_) add(0, ShiftStep::det_tail, false, at - (detectors_ - L), bit);
            else add(0, ShiftStep::det, false, at, bit);
            for (; term < r.terms; ++term) {
                const Term& t = terms[term];
                const int64_t record = t.record;
                if (record >= begin) depths[k] = std::max(depths[k], depths[record - begin] + 1);
            }
            for (term = j ? records[static_cast<size_t>(j - 1)].terms : 0; term < r.terms; ++term) {
                const Term& t = terms[term];
                const int64_t record = t.record;
                const int depth = record >= begin ? depths[record - begin] + 1 : 0;
                const bool minus = t.factor == static_cast<uint64_t>(q - 1);
                if (t.factor != 1 && !minus) {
                    open.push_back({depth, {ShiftStep::one, false, t.factor, record, bit}});
                } else {
                    add(depth, depth ? ShiftStep::within : ShiftStep::row, minus, record - k, bit);
                }
            }
        }
        std::stable_sort(open.begin(), open.end(), [](const Open& a, const Open& b) { return a.depth < b.depth; });
        for (const Open& o : open) {
            steps_.push_back(o.step);
            cost_ += o.step.from == ShiftStep::one ? kOneCost : 1;
        }
        ends_.push_back(static_cast<uint32_t>(steps_.size()));
    }
}

bool ShiftRows::worth() const {
    // Steps for each record up to which they were faster, for values of 1, 2 and 4 bytes. The columns of a long circuit leave the caches.
    static constexpr double kMost[2][2][3] = {{{0.13, 0.19, 0.36}, {0.2, 0.3, 0.5}}, {{0.1, 0.13, 0.26}, {0.16, 0.22, 0.4}}};
    const double most = kMost[isa_ == Isa::avx512][records_ >= 2048][item_ / 2];
    return cost_ <= most * static_cast<double>(records_);
}

template <class T>
const T* ShiftRows::run(const T* det, const T* fill, T* room) const {
#ifdef SDIM_SHIFT_X86
    const auto* constants = reinterpret_cast<const T*>(constants_.data());
    const auto q = static_cast<uint64_t>(q_);
    if (isa_ == Isa::avx512) {
        return avx512::run_shifts<avx512::Lanes<T>>(steps_.data(), ends_.data(), ends_.size(), constants, constant_.data(), det, detectors_, fill, room, q);
    }
    return avx2::run_shifts<avx2::Lanes<T>>(steps_.data(), ends_.data(), ends_.size(), constants, constant_.data(), det, detectors_, fill, room, q);
#else
    (void)det, (void)fill;
    return room;
#endif
}
template const uint8_t* ShiftRows::run(const uint8_t*, const uint8_t*, uint8_t*) const;
template const uint16_t* ShiftRows::run(const uint16_t*, const uint16_t*, uint16_t*) const;
template const uint32_t* ShiftRows::run(const uint32_t*, const uint32_t*, uint32_t*) const;

}  // namespace sdim_native
