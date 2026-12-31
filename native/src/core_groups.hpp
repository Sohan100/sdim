// The rows of a circuit object (circuit_core.hpp) at q = 2 in groups of 64, for loops that go through a circuit once.
//
// One loop writes the gate of each operation and another its qubits. Neither branches on the gate or on the size of a row with at
// most four operations.
#pragma once

#include "circuit_core.hpp"
#include "frame_events_shared.hpp"

#include <cstdint>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace sdim_native::core_groups {

using I32 = std::int32_t;
using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U16 = std::uint16_t;

constexpr I64 kGroup = 64, kWide = 4;       // rows, and operations of a row
constexpr I64 kAheadRows = 512, kAheadWords = 768;
constexpr I32 kCoreMul = 22;               // the gate id of MUL

// What the kind of a row means here. 0 to 13 are the gates. A row that does nothing can have words, such as those of a detector or of
// a MUL, whose factor is 1 at q = 2.
enum : U32 { kNothing = 14, kLeft = 15 };

// The operations of a group. `gate` has 16 times the gate, and `pair` qubit a in the low half and qubit b in the high one. b = a for
// a gate on one qubit. There is room behind the last one, as the loops write several at a time.
struct Group {
    alignas(64) U32 gate[(kGroup + 8) * kWide];
    alignas(64) U64 pair[(kGroup + 8) * kWide];
    I64 count;
};

struct Rows {
    const CircuitCore& core;
    const U64* rows;
    const I32* words;
    static constexpr std::size_t kFew = 64;
    std::vector<U16> gate;          // 16 times that of each kind, and at least kFew
    bool few = false;               // no more than kFew kinds
    U32 of(I64 row) const { return gate[static_cast<std::size_t>(core.kind_of(row))] >> 4; }

    explicit Rows(const CircuitCore& c) : core(c), rows(c.row_data()), words(c.words()) {
        for (const CoreKind& kind : c.kinds()) {
            const I32 g = kind.gate;
            const bool one = g >= 0 && g <= 8 && kind.shape == CoreShape::one, two = g >= 9 && g <= 13 && kind.shape == CoreShape::two;
            const bool nothing = g == kCoreDetector || g == kCoreObservable || g == kCoreTick || g == kCoreOutput ||
                                 g == kCoreDecision || (g == kCoreMul && kind.shape == CoreShape::one && kind.factor != 0);
            gate.push_back(one || two ? static_cast<U16>(16 * g) : nothing ? 16 * kNothing : 16 * kLeft);
        }
        few = gate.size() <= kFew;
        if (few) gate.resize(kFew, 16 * kLeft);
    }
};

// The operations of the kGroup rows from `first` on, in their order. False if a row has more than kWide or a gate for the other code.
inline bool read_plain(const Rows& r, I64 first, Group& to) {
    constexpr U64 kKind = (U64{1} << CircuitCore::kKindBits) - 1;
    const U64* const rows = r.rows + first;
    const U16* const gates = r.gate.data();
    U64 at = static_cast<U64>(r.core.start(first));
    const I32* w = r.words + at;
    I64 count = 0;
    for (I64 i = 0; i < kGroup; ++i) {
        const U32 gate = gates[rows[i] & kKind];
        const U64 end = rows[i] >> CircuitCore::kKindBits, has = (end - at) >> (gate - 16 * 9 < 16 * 5);
        if (SDIM_FE_UNLIKELY(has > (gate < 16 * kNothing ? U64{kWide} : 0))) return false;
        for (I64 k = 0; k < kWide; ++k) to.gate[count + k] = gate;
        count += static_cast<I64>(has);
        at = end;
    }
    for (I64 i = 0; i < count; ++i) {
        const U64 two = to.gate[i] >= 16 * 9;
        to.pair[i] = static_cast<U32>(w[0]) | static_cast<U64>(static_cast<U32>(w[two])) << 32;
        w += 1 + two;
    }
    to.count = count;
    return true;
}

#if defined(SDIM_FE_X86)
#define SDIM_GROUPS_AVX512 SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl,bmi2,popcnt")

// The gates of the same rows.
SDIM_GROUPS_AVX512
inline bool gates_avx512(const Rows& r, I64 first, Group& to) {
    const U64* const rows = r.rows + first;
    const I64 start = r.core.start(first);
    if (r.core.end(first + kGroup - 1) - start > 2 * kWide * kGroup) return false;      // so 32 bits are enough for the ends
    const __m512i low_gates = _mm512_loadu_si512(r.gate.data()), high_gates = _mm512_loadu_si512(r.gate.data() + 32);
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i one = _mm512_set1_epi32(1), nine = _mm512_set1_epi32(16 * 9), nothing = _mm512_set1_epi32(16 * kNothing);
    alignas(64) U32 gates[kGroup], sizes[kGroup];
    __m512i before = _mm512_set1_epi32(static_cast<int>(start));
    U32 bad = 0, more = 0;
    for (I64 i = 0; i < kGroup; i += 16) {
        const __m512i a = _mm512_loadu_si512(rows + i), b = _mm512_loadu_si512(rows + i + 8);
        const __m512i kind = _mm512_permutex2var_epi32(a, even, b);
        const __m512i end = _mm512_permutex2var_epi32(_mm512_srli_epi64(a, CircuitCore::kKindBits), even, _mm512_srli_epi64(b, CircuitCore::kKindBits));
        // Of the kind only 6 bits count, as there are at most 64.
        const __m512i gate = _mm512_and_si512(_mm512_permutex2var_epi16(low_gates, kind, high_gates), _mm512_set1_epi32(0xF0));
        const __m512i words = _mm512_sub_epi32(end, _mm512_alignr_epi32(end, before, 15));
        before = end;
        const __mmask16 two = _mm512_cmpge_epu32_mask(gate, nine), idle = _mm512_cmpge_epu32_mask(gate, nothing);
        const __m512i halved = _mm512_mask_srli_epi32(words, two, words, 1);
        const __m512i size = _mm512_mask_slli_epi32(halved, idle, words, 3);        // more than kWide if an idle row has words
        bad |= _mm512_cmpgt_epu32_mask(size, _mm512_set1_epi32(kWide));
        more |= _mm512_cmpneq_epi32_mask(size, one);
        _mm512_store_si512(gates + i, gate);
        _mm512_store_si512(to.gate + i, gate);
        _mm512_store_si512(sizes + i, size);
    }
    if (SDIM_FE_UNLIKELY(bad)) return false;
    to.count = kGroup;
    if (more == 0) return true;      // each row has one operation
    I64 count = 0;
    for (I64 i = 0; i < kGroup; ++i) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(to.gate + count), _mm_set1_epi32(static_cast<int>(gates[i])));
        count += sizes[i];
    }
    to.count = count;
    return true;
}

// The qubits of the operations, which are at w.
SDIM_GROUPS_AVX512
inline void qubits_avx512(const I32* w, Group& to) {
    const __m512i nine = _mm512_set1_epi32(16 * 9);
    for (I64 i = 0; i < to.count; i += 16) {
        // The low half of a lane gets a word, and the high half one where the gate has two qubits.
        const U32 two = _mm512_cmpge_epu32_mask(_mm512_load_si512(to.gate + i), nine);
        U32 places = 0x55555555 | _pdep_u32(two, 0xAAAAAAAA);
        if (to.count - i < 16) places &= (U32{1} << 2 * (to.count - i)) - 1;
        for (int half = 0; half < 2; ++half) {
            const auto here = static_cast<__mmask16>(places >> 16 * half);
            const __m512i pair = _mm512_maskz_expandloadu_epi32(here, w);
            w += _mm_popcnt_u32(here);
            _mm512_store_si512(to.pair + i + 8 * half, _mm512_mask_shuffle_epi32(pair, static_cast<__mmask16>(~here), pair, _MM_PERM_CCAA));
        }
    }
}
#endif

class GroupReader {
public:
    GroupReader(const Rows& rows, bool avx512) : r_(rows), avx512_(avx512 && rows.few) {}

    // The kGroup rows from `low` on. False if they have to go row by row.
    bool read(I64 low, Group& group) const {
#if defined(SDIM_FE_X86)
        if (avx512_) {
            if (!gates_avx512(r_, low, group)) return false;
            qubits_avx512(r_.words + r_.core.start(low), group);
            return true;
        }
#endif
        return read_plain(r_, low, group);
    }

    // Fetches what comes kAheadRows later, or before. A prefetch of any address is allowed.
    template <bool Back>
    void ahead(I64 low) const {
        const auto rows = reinterpret_cast<std::uintptr_t>(r_.rows + low);
        const auto words = reinterpret_cast<std::uintptr_t>(r_.words + r_.core.start(low));
        for (I64 k = 0; k < kGroup / 8; ++k) {
            const auto by = static_cast<std::uintptr_t>((Back ? -kAheadRows : kAheadRows) * 8 + 64 * k);
            SDIM_FE_PREFETCH(reinterpret_cast<const char*>(rows + by));
        }
        for (I64 k = 0; k < 6; ++k) {
            const auto by = static_cast<std::uintptr_t>((Back ? -kAheadWords : kAheadWords) * 4 + 64 * k);
            SDIM_FE_PREFETCH(reinterpret_cast<const char*>(words + by));
        }
    }

private:
    const Rows& r_;
    const bool avx512_;
};

}  // namespace sdim_native::core_groups
