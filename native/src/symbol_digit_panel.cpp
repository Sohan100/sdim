// The kernels of symbol_digit_panel.hpp.
#include "symbol_digit_panel.hpp"

#include "frame_events_shared.hpp"
#include "pauli_lines.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <type_traits>

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U16 = std::uint16_t;
using U8 = std::uint8_t;

// even += by s for the even places of s and odd for the odd ones, of four rows, in sums of twice the width.
// Compilers do not find the product of two halves of a lane by themselves, nor the sum of two products in one step,
// which holds in signed lanes because all numbers are below half of their range.
struct Sums {
    static constexpr bool kWide = false;        // whether sums of 64 bits pay
    template <class T, class Wide>
    static SDIM_FE_INLINE void add(Wide* __restrict even, Wide* __restrict odd, const T* const* s, const T* by,
                                   I64 words) {
        const T *const s0 = s[0], *const s1 = s[1], *const s2 = s[2], *const s3 = s[3];
        const Wide c0 = by[0], c1 = by[1], c2 = by[2], c3 = by[3];
        for (I64 i = 0; i < words; ++i)
            even[i] = static_cast<Wide>(even[i] + c0 * s0[2 * i] + c1 * s1[2 * i] + c2 * s2[2 * i] + c3 * s3[2 * i]);
        for (I64 i = 0; i < words; ++i)
            odd[i] = static_cast<Wide>(odd[i] + c0 * s0[2 * i + 1] + c1 * s1[2 * i + 1] + c2 * s2[2 * i + 1] +
                                       c3 * s3[2 * i + 1]);
    }
};
#ifdef SDIM_FE_X86
struct Sums256 {
    static constexpr bool kWide = true;
    SDIM_FE_TARGET("avx2")
    static SDIM_FE_INLINE __m256i load(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }
    SDIM_FE_TARGET("avx2")
    static SDIM_FE_INLINE void store(void* p, __m256i v) { _mm256_storeu_si256(static_cast<__m256i*>(p), v); }
    SDIM_FE_TARGET("avx2")
    static void add(U16* even, U16* odd, const U8* const* s, const U8* by, I64 words) {
        const __m256i mask = _mm256_set1_epi16(255);
        for (I64 i = 0; i < words; i += 16) {
            __m256i e = load(even + i), o = load(odd + i);
            for (int m = 0; m < 4; m += 2) {
                const __m256i c = _mm256_set1_epi16(static_cast<short>(by[m] | by[m + 1] << 8));
                const __m256i a = load(s[m] + 2 * i), b = load(s[m + 1] + 2 * i);
                const __m256i low = _mm256_or_si256(_mm256_and_si256(a, mask), _mm256_slli_epi16(b, 8));
                const __m256i high = _mm256_or_si256(_mm256_srli_epi16(a, 8), _mm256_andnot_si256(mask, b));
                e = _mm256_add_epi16(e, _mm256_maddubs_epi16(low, c));
                o = _mm256_add_epi16(o, _mm256_maddubs_epi16(high, c));
            }
            store(even + i, e);
            store(odd + i, o);
        }
    }
    SDIM_FE_TARGET("avx2")
    static void add(U32* even, U32* odd, const U16* const* s, const U16* by, I64 words) {
        const __m256i mask = _mm256_set1_epi32(0xFFFF);
        for (I64 i = 0; i < words; i += 8) {
            __m256i e = load(even + i), o = load(odd + i);
            for (int m = 0; m < 4; m += 2) {
                const __m256i c = _mm256_set1_epi32(static_cast<int>(by[m] | U32{by[m + 1]} << 16));
                const __m256i a = load(s[m] + 2 * i), b = load(s[m + 1] + 2 * i);
                const __m256i low = _mm256_or_si256(_mm256_and_si256(a, mask), _mm256_slli_epi32(b, 16));
                const __m256i high = _mm256_or_si256(_mm256_srli_epi32(a, 16), _mm256_andnot_si256(mask, b));
                e = _mm256_add_epi32(e, _mm256_madd_epi16(low, c));
                o = _mm256_add_epi32(o, _mm256_madd_epi16(high, c));
            }
            store(even + i, e);
            store(odd + i, o);
        }
    }
    SDIM_FE_TARGET("avx2")
    static void add(U64* even, U64* odd, const U32* const* s, const U32* by, I64 words) {
        for (I64 i = 0; i < words; i += 4) {
            __m256i e = load(even + i);
            __m256i o = load(odd + i);
            for (int m = 0; m < 4; ++m) {
                const __m256i c = _mm256_set1_epi64x(by[m]);
                const __m256i a = load(s[m] + 2 * i);
                e = _mm256_add_epi64(e, _mm256_mul_epu32(a, c));
                o = _mm256_add_epi64(o, _mm256_mul_epu32(_mm256_srli_epi64(a, 32), c));
            }
            store(even + i, e);
            store(odd + i, o);
        }
    }
};
struct Sums512 {
    static constexpr bool kWide = true;
    SDIM_FE_TARGET("avx512f,avx512bw")
    static void add(U16* even, U16* odd, const U8* const* s, const U8* by, I64 words) {
        const __m512i mask = _mm512_set1_epi16(255);
        for (I64 i = 0; i < words; i += 32) {
            __m512i e = _mm512_loadu_si512(even + i), o = _mm512_loadu_si512(odd + i);
            for (int m = 0; m < 4; m += 2) {
                const __m512i c = _mm512_set1_epi16(static_cast<short>(by[m] | by[m + 1] << 8));
                const __m512i a = _mm512_loadu_si512(s[m] + 2 * i), b = _mm512_loadu_si512(s[m + 1] + 2 * i);
                const __m512i low = _mm512_or_si512(_mm512_and_si512(a, mask), _mm512_slli_epi16(b, 8));
                const __m512i high = _mm512_or_si512(_mm512_srli_epi16(a, 8), _mm512_andnot_si512(mask, b));
                e = _mm512_add_epi16(e, _mm512_maddubs_epi16(low, c));
                o = _mm512_add_epi16(o, _mm512_maddubs_epi16(high, c));
            }
            _mm512_store_si512(even + i, e);
            _mm512_store_si512(odd + i, o);
        }
    }
    SDIM_FE_TARGET("avx512f,avx512bw")
    static void add(U32* even, U32* odd, const U16* const* s, const U16* by, I64 words) {
        const __m512i mask = _mm512_set1_epi32(0xFFFF);
        for (I64 i = 0; i < words; i += 16) {
            __m512i e = _mm512_loadu_si512(even + i), o = _mm512_loadu_si512(odd + i);
            for (int m = 0; m < 4; m += 2) {
                const __m512i c = _mm512_set1_epi32(static_cast<int>(by[m] | U32{by[m + 1]} << 16));
                const __m512i a = _mm512_loadu_si512(s[m] + 2 * i), b = _mm512_loadu_si512(s[m + 1] + 2 * i);
                const __m512i low = _mm512_or_si512(_mm512_and_si512(a, mask), _mm512_slli_epi32(b, 16));
                const __m512i high = _mm512_or_si512(_mm512_srli_epi32(a, 16), _mm512_andnot_si512(mask, b));
                e = _mm512_add_epi32(e, _mm512_madd_epi16(low, c));
                o = _mm512_add_epi32(o, _mm512_madd_epi16(high, c));
            }
            _mm512_store_si512(even + i, e);
            _mm512_store_si512(odd + i, o);
        }
    }
    SDIM_FE_TARGET("avx512f")
    static void add(U64* even, U64* odd, const U32* const* s, const U32* by, I64 words) {
        for (I64 i = 0; i < words; i += 8) {
            __m512i e = _mm512_load_si512(even + i), o = _mm512_load_si512(odd + i);
            for (int m = 0; m < 4; ++m) {
                const __m512i c = _mm512_set1_epi64(by[m]), a = _mm512_loadu_si512(s[m] + 2 * i);
                e = _mm512_add_epi64(e, _mm512_mul_epu32(a, c));
                o = _mm512_add_epi64(o, _mm512_mul_epu32(_mm512_srli_epi64(a, 32), c));
            }
            _mm512_store_si512(even + i, e);
            _mm512_store_si512(odd + i, o);
        }
    }
};
#endif

// d += s or d -= s.
template <class T>
SDIM_FE_INLINE void add_row(T* __restrict d, const T* __restrict s, bool minus, I64 count, T q) {
    if (minus) {
        for (I64 i = 0; i < count; ++i) {
            const T t = static_cast<T>(d[i] + q - s[i]);
            d[i] = std::min<T>(t, static_cast<T>(t - q));
        }
    } else {
        for (I64 i = 0; i < count; ++i) {
            const T t = static_cast<T>(d[i] + s[i]);
            d[i] = std::min<T>(t, static_cast<T>(t - q));
        }
    }
}

// The rows go in by fours.  Below 2^15 the products go into sums of twice the width, where four of them and a
// number below q always fit, and which are reduced when the next four might not.  Below 2^29, on x86, sums of
// 64 bits hold all products of a call.  Above, and for fewer than four rows, each product is reduced with the quotient
// floor(c 2^32 / q), which is right up to one q.
template <class Sum, class T>
SDIM_FE_INLINE void combine(T* __restrict d, const T* __restrict rows, I64 stride, const T* c, int k, I64 count,
                            U32 q) {
    if (k == 1 && (c[0] == 1 || c[0] == q - 1)) return add_row(d, rows, c[0] != 1, count, static_cast<T>(q));
    constexpr I64 kPart = 512 / sizeof(T);          // so that the sums stay in the nearest cache
    constexpr int kMost = 64;
    int used[kMost + 3], left = 0;
    for (int j = 0; j < k; ++j)
        if (c[j]) used[left++] = j;
    while (left % 4 > 1) used[left++] = -1;         // 2 or 3 become 4
    if constexpr (sizeof(T) == 4) {
        const auto times = [q](U32 by, U32 ratio, U32 a) SDIM_TILES_LAMBDA {
            const U32 t = by * a - static_cast<U32>(U64{ratio} * a >> 32) * q;
            return std::min(t, t - q);
        };
        const auto add = [q](U32 a, U32 b) SDIM_TILES_LAMBDA { return std::min(a + b, a + b - q); };
        if (Sum::kWide && left >= 4 && q < U32{1} << 29) {
            // sum = high 2^32 + low, and both parts are reduced as products with 2^32 mod q and with 1.
            const U32 one = static_cast<U32>((U64{1} << 32) / q), turn = static_cast<U32>((U64{1} << 32) % q);
            const U32 ratio = static_cast<U32>((U64{turn} << 32) / q);
            for (I64 from = 0; from < count; from += kPart) {
                const I64 size = std::min(kPart, count - from), words = size / 2;
                T* __restrict to = d + from;
                alignas(64) U64 even[kPart / 2] = {}, odd[kPart / 2] = {}, low[kPart / 2], high[kPart / 2];
                for (int j = 0; j < left; j += 4) {
                    U32 by[4] = {};
                    const T* s[4];
                    for (int m = 0; m < 4; ++m) {
                        const int row = j + m < left ? used[j + m] : -1;
                        if (row >= 0) by[m] = c[row];
                        s[m] = rows + stride * std::max(row, 0) + from;
                    }
                    Sum::add(even, odd, s, by, words);
                }
                for (I64 i = 0; i < words; ++i) {
                    low[i] = (even[i] & 0xFFFFFFFF) | odd[i] << 32;
                    high[i] = even[i] >> 32 | (odd[i] >> 32) << 32;
                }
                U32 lows[kPart], highs[kPart];
                std::memcpy(lows, low, sizeof(U32) * static_cast<std::size_t>(size));
                std::memcpy(highs, high, sizeof(U32) * static_cast<std::size_t>(size));
                for (I64 i = 0; i < size; ++i)
                    to[i] = add(to[i], add(times(turn, ratio, highs[i]), times(1, one, lows[i])));
            }
            return;
        }
        for (I64 from = 0; from < count; from += kPart) {
            const I64 size = std::min(kPart, count - from);
            T* __restrict to = d + from;
            for (int j = 0; j < left; j += 4) {
                U32 by[4], ratio[4];
                const T* s[4];
                const int four = std::min(4, left - j);
                for (int m = 0; m < four; ++m) {
                    const int row = used[j + m];
                    by[m] = row < 0 ? 0 : c[row];
                    ratio[m] = static_cast<U32>((U64{by[m]} << 32) / q);
                    s[m] = rows + stride * std::max(row, 0) + from;
                }
                if (four == 1) {
                    for (I64 i = 0; i < size; ++i) to[i] = add(to[i], times(by[0], ratio[0], s[0][i]));
                    continue;
                }
                for (I64 i = 0; i < size; ++i)
                    to[i] = add(to[i], add(add(times(by[0], ratio[0], s[0][i]), times(by[1], ratio[1], s[1][i])),
                                           add(times(by[2], ratio[2], s[2][i]), times(by[3], ratio[3], s[3][i]))));
            }
        }
    } else {
        using Wide = std::conditional_t<sizeof(T) == 1, U16, U32>;
        using Wider = std::conditional_t<sizeof(T) == 1, U32, U64>;
        constexpr int kBits = 8 * sizeof(Wide);
        const Wide ratio = static_cast<Wide>((U64{1} << kBits) / q), small = static_cast<Wide>(q);
        const U64 most = U64{q - 1} * (q - 1);
        const int fit = static_cast<int>(std::min<U64>(1 << 20, (static_cast<Wide>(~Wide{0}) - (q - 1)) / most)) & ~3;
        const auto reduce = [&](Wide* sums, I64 words) SDIM_TILES_LAMBDA {
            for (I64 i = 0; i < words; ++i) {
                const Wide quotient = static_cast<Wide>(Wider{sums[i]} * ratio >> kBits);
                const Wide t = static_cast<Wide>(sums[i] - quotient * small);
                sums[i] = std::min<Wide>(t, static_cast<Wide>(t - small));
            }
        };
        for (I64 from = 0; from < count; from += kPart) {
            const I64 words = std::min(kPart, count - from) / 2;
            T* __restrict to = d + from;
            alignas(64) Wide even[kPart / 2], odd[kPart / 2];
            for (I64 i = 0; i < words; ++i) {
                even[i] = to[2 * i];
                odd[i] = to[2 * i + 1];
            }
            int held = 0;
            for (int j = 0; j < left; j += 4) {
                if (held == fit) {
                    reduce(even, words);
                    reduce(odd, words);
                    held = 0;
                }
                held += 4;
                T by[4] = {};
                const T* s[4];
                for (int m = 0; m < 4; ++m) {
                    const int row = j + m < left ? used[j + m] : -1;
                    if (row >= 0) by[m] = c[row];
                    s[m] = rows + stride * std::max(row, 0) + from;
                }
                Sum::add(even, odd, s, by, words);
            }
            reduce(even, words);
            reduce(odd, words);
            for (I64 i = 0; i < words; ++i) {
                to[2 * i] = static_cast<T>(even[i]);
                to[2 * i + 1] = static_cast<T>(odd[i]);
            }
        }
    }
}

template <class T>
void combine_plain(T* d, const T* rows, I64 stride, const T* c, int k, I64 count, U32 q) {
    combine<Sums>(d, rows, stride, c, k, count, q);
}
#ifdef SDIM_FE_X86
template <class T>
SDIM_FE_TARGET("avx2")
void combine_avx2(T* d, const T* rows, I64 stride, const T* c, int k, I64 count, U32 q) {
    combine<Sums256>(d, rows, stride, c, k, count, q);
}
template <class T>
SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl")
void combine_avx512(T* d, const T* rows, I64 stride, const T* c, int k, I64 count, U32 q) {
    combine<Sums512>(d, rows, stride, c, k, count, q);
}
#endif

}  // namespace

template <class T>
typename DigitPanel<T>::Combine DigitPanel<T>::combine_of(Isa isa) {
#ifdef SDIM_FE_X86
    if (isa == Isa::avx512) return combine_avx512<T>;
    if (isa == Isa::avx2) return combine_avx2<T>;
#endif
    (void)isa;
    return combine_plain<T>;
}

template <class T>
void DigitPanel<T>::make(const T* noted, const std::vector<Note>& notes) {
    const int count = static_cast<int>(notes.size());
    constexpr I64 kLine = 64 / sizeof(T);
    const I64 half = kLine * L_, width = 2 * half;
    if (rows_.data() == nullptr) {
        rows_ = LineStore(2 * L_ * kNotes);
        sets_ = LineStore(kSets / kLine * kNotes);
    }
    notes_ = notes;
    firsts_.clear();
    int before[kNotes], last[kNotes];       // the outcome before j with the same pivot row or -1, and the last one
    for (int j = 0; j < count; ++j) {
        before[j] = -1;
        last[j] = j;
        for (int i = 0; i < count; ++i) {
            if (notes[static_cast<std::size_t>(i)].pivot != notes[static_cast<std::size_t>(j)].pivot) continue;
            if (i < j) before[j] = i;
            last[j] = std::max(last[j], i);
        }
        if (before[j] < 0) firsts_.push_back(j);
    }
    const auto pivot = [&](int j) { return notes_[static_cast<std::size_t>(j)].pivot; };

    // All s for a 1 in one pivot row of alpha: s_j = f_j (start_j + the sum of s_i a_i[p_j]).
    T* const sets = reinterpret_cast<T*>(sets_.data());
    std::fill_n(sets, kSets * kNotes, T{0});
    for (std::size_t r = 0; r < firsts_.size(); ++r) {
        T* const s = sets + kSets * static_cast<I64>(r);
        for (int j = firsts_[r]; j < count; ++j) {
            U64 found = j == firsts_[r];
            for (int i = std::max(firsts_[r], before[j] + 1); i < j; ++i)
                if (s[i]) found = (found + U64{s[i]} * noted[width * i + pivot(j)]) % q_;
            s[j] = static_cast<T>(found * notes_[static_cast<std::size_t>(j)].factor % q_);
        }
    }

    // a with g in its pivot row, which takes the entry of alpha there to 0, and b with the entry that beta gets.
    T* const rows = reinterpret_cast<T*>(rows_.data());
    std::memcpy(rows, noted, static_cast<std::size_t>(width * count) * sizeof(T));
    for (int j = 0; j < count; ++j) {
        T* const row = rows + width * j;
        const T entry = static_cast<T>(notes_[static_cast<std::size_t>(j)].entry);
        row[pivot(j)] = entry;
        for (const int k : firsts_)
            if (j <= last[k]) row[half + pivot(k)] = j == last[k] ? entry : T{0};
    }
}

template <class T>
void DigitPanel<T>::apply(T* column) const {
    constexpr I64 kLine = 64 / sizeof(T);
    alignas(64) T start[kSets], s[kSets] = {};
    T any = 0;
    T* const beta = column + kLine * L_;
    const int firsts = static_cast<int>(firsts_.size()), count = static_cast<int>(notes_.size());
    for (int r = 0; r < firsts; ++r) {
        const I64 p = notes_[static_cast<std::size_t>(firsts_[static_cast<std::size_t>(r)])].pivot;
        any |= start[r] = column[p];
        beta[p] = 0;
    }
    if (any == 0) return;
    combine_(s, reinterpret_cast<const T*>(sets_.data()), kSets, start, firsts, kSets, q_);
    combine_(column, reinterpret_cast<const T*>(rows_.data()), 2 * kLine * L_, s, count, 2 * kLine * L_, q_);
}

template class DigitPanel<std::uint8_t>;
template class DigitPanel<std::uint16_t>;
template class DigitPanel<std::uint32_t>;

}  // namespace sdim_native
