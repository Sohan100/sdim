// One Pauli string through the gates of a circuit object (circuit_core.hpp) at q = 2, for a circuit that is used once.
//
// The rows go in groups of 64, in three loops. The first writes the gate of each operation, the second its qubits, and the third
// takes the string through the operations. No loop branches on the gate or on the size of a row with at most four operations. A
// group with a longer row goes row by row. The object has checked its qubits, so nothing here does.
#include "circuit_core.hpp"
#include "core_engines.hpp"
#include "frame_events_shared.hpp"
#include "pauli_steps.hpp"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I32 = std::int32_t;
using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U16 = std::uint16_t;
using U8 = std::uint8_t;

constexpr I64 kGroup = 64, kWide = 4;       // rows, and operations of a row
constexpr I64 kAheadRows = 512, kAheadWords = 768;
constexpr I64 kTurn = I64{1} << 21;         // operations between two looks at the signals

// What the kind of a row means here. 0 to 13 are the gates. A row that does nothing can have words, such as those of a detector.
enum : U32 { kNothing = 14, kLeft = 15 };

// of[inverse][16 gate + s_a + 4 s_b] = new s_a + 2^8 s_b + 2^24 phase. The sum of a group's entries has the phases above bit 24,
// as the states below it are too small to reach that.
struct Table {
    alignas(64) U32 of[2][256] = {};
    constexpr Table() {
        for (int inverse = 0; inverse < 2; ++inverse)
            for (int gate = 0; gate < 14; ++gate)
                for (int k = 0; k < 16; ++k) {
                    const U32 t = kSteps.of[inverse][gate].step[k];
                    of[inverse][16 * gate + k] = (t & 0xFFFF) | (t >> 16) << 24;
                }
    }
};
constexpr Table kTable;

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
                                 g == kCoreDecision;
            gate.push_back(one || two ? static_cast<U16>(16 * g) : nothing ? 16 * kNothing : 16 * kLeft);
        }
        few = gate.size() <= kFew;
        if (few) gate.resize(kFew, 16 * kLeft);
    }
};

// The operations of the kGroup rows from `first` on, in their order. False if a row has more than kWide or a gate for the other code.
bool read_plain(const Rows& r, I64 first, Group& to) {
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
#define SDIM_STRING_AVX512 SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl,bmi2,popcnt")

// The gates of the same rows.
SDIM_STRING_AVX512
bool gates_avx512(const Rows& r, I64 first, Group& to) {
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
SDIM_STRING_AVX512
void qubits_avx512(const I32* w, Group& to) {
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

template <bool Inverse>
class StringRun {
public:
    StringRun(const Rows& rows, U8* state, bool avx512) : r_(rows), state_(state), avx512_(avx512 && rows.few) {}

    // The rows first .. end - 1, none of them a loop. False for a gate that the other code has to take.
    bool rows(I64 first, I64 end) {
        Group group;
        for (I64 left = end - first; left > 0;) {
            const I64 size = std::min(left, kGroup), low = Inverse ? first + left - size : end - left;
            left -= size;
            ahead(low);
            if (size == kGroup && read(low, group)) {
                run_group(group);
                look(size);
                continue;
            }
            for (I64 k = 0; k < size; ++k)
                if (!row(low + (Inverse ? size - 1 - k : k))) return false;
        }
        return true;
    }

    I64 phase() const { return static_cast<I64>(phase_ & 3); }

private:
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

    // Fetches what comes kAheadRows later. A prefetch of any address is allowed.
    void ahead(I64 low) const {
        const auto rows = reinterpret_cast<std::uintptr_t>(r_.rows + low);
        const auto words = reinterpret_cast<std::uintptr_t>(r_.words + r_.core.start(low));
        for (I64 k = 0; k < kGroup / 8; ++k) {
            const auto by = static_cast<std::uintptr_t>((Inverse ? -kAheadRows : kAheadRows) * 8 + 64 * k);
            SDIM_FE_PREFETCH(reinterpret_cast<const char*>(rows + by));
        }
        for (I64 k = 0; k < 6; ++k) {
            const auto by = static_cast<std::uintptr_t>((Inverse ? -kAheadWords : kAheadWords) * 4 + 64 * k);
            SDIM_FE_PREFETCH(reinterpret_cast<const char*>(words + by));
        }
    }

    // One operation. The entry of the table has the phase. The writes of bytes could change any member, so the loops keep copies.
    static U32 step(U8* state, U64 a, U64 b, const U32* table) {
        const U32 t = table[state[a] + 4 * U64{state[b]}];
        // With b = a the second byte is the old state, and the new one is written over it.
        state[b] = static_cast<U8>(t >> 8);
        state[a] = static_cast<U8>(t);
        return t;
    }

    void run_group(const Group& group) {
        U8* const state = state_;
        const I64 count = group.count;
        U64 sum = 0;
        const auto one = [&](I64 i) {
            const I64 at = Inverse ? count - 1 - i : i;
            const U64 pair = group.pair[at];
            sum += step(state, static_cast<U32>(pair), pair >> 32, kTable.of[Inverse] + group.gate[at]);
        };
        I64 i = 0;
        for (; i + 4 <= count; i += 4) {
            one(i);
            one(i + 1);
            one(i + 2);
            one(i + 3);
        }
        for (; i < count; ++i) one(i);
        phase_ += sum >> 24;
    }

    bool row(I64 i) {
        const U32 gate = r_.of(i);
        look(1);
        if (gate == 0 || gate == kNothing) return true;
        if (gate == kLeft) return r_.core.end(i) == r_.core.start(i);
        const U32* const table = kTable.of[Inverse] + 16 * gate;
        const I32* const w = r_.words + r_.core.start(i);
        U8* const state = state_;
        U64 phase = 0;
        const I64 two = gate >= 9, size = (r_.core.end(i) - r_.core.start(i)) >> two;
        for (I64 done = 0; done < size;) {      // in parts, as a row can have any number of operations
            const I64 stop = std::min(size, done + kTurn);
            look(stop - done);
            for (; done < stop; ++done) {
                const I64 at = Inverse ? size - 1 - done : done;
                phase += step(state, static_cast<U64>(w[at << two]), static_cast<U64>(w[(at << two) + two]), table) >> 24;
            }
        }
        phase_ += phase;
        return true;
    }

    // Runs the handlers of signals from time to time, and throws what they raise.
    void look(I64 operations) {
        since_ += operations;
        if (SDIM_FE_LIKELY(since_ < kTurn)) return;
        since_ = 0;
        nb::gil_scoped_acquire acquire;
        if (PyErr_CheckSignals() != 0) throw nb::python_error();
    }

    const Rows& r_;
    U8* const state_;
    const bool avx512_;
    U64 phase_ = 0;
    I64 since_ = 0;
};

// The circuit as stretches of rows and the ends of its loops, which can be read from both sides.
struct Part {
    enum Type { stretch, open, close } type;
    I64 first, end;     // the rows of a stretch, or the rounds of a loop and the place of its other end
};

std::vector<Part> parts_of(const Rows& r) {
    const CircuitCore& core = r.core;
    const I64 count = core.rows();
    std::vector<Part> parts;
    bool loops = false;
    for (const CoreKind& kind : core.kinds()) loops = loops || kind.shape == CoreShape::loop;
    if (!loops) return {{Part::stretch, 0, count}};
    struct Open {
        std::size_t part;
        I64 end;
    };
    std::vector<Open> opened;
    I64 from = 0;
    // Leaves out rows that do nothing, so that a long loop around them takes no time.
    const auto stretch = [&](I64 end) {
        for (I64 row = from; row < end; ++row)
            if (const U32 gate = r.of(row); gate != 0 && gate != kNothing) {
                parts.push_back({Part::stretch, row, end});
                break;
            }
    };
    for (I64 row = 0; row < count || !opened.empty();) {
        if (!opened.empty() && opened.back().end == row) {
            stretch(row);
            from = row;
            const std::size_t at = opened.back().part;
            opened.pop_back();
            if (at + 1 == parts.size()) {
                parts.pop_back();
            } else {
                parts[at].end = static_cast<I64>(parts.size());
                parts.push_back({Part::close, parts[at].first, static_cast<I64>(at)});
            }
            continue;
        }
        const I64 body = core.body(row);
        if (body < 0) {
            ++row;
            continue;
        }
        stretch(row);
        from = row + 1;
        if (body > 0 && core.rounds(row) > 0) {
            opened.push_back({parts.size(), row + 1 + body});
            parts.push_back({Part::open, core.rounds(row), 0});
        } else {
            from += body;
        }
        row = from;
    }
    stretch(count);
    return parts;
}

template <bool Inverse>
I64 run_string(const Rows& r, U8* state, bool avx512) {
    StringRun<Inverse> run(r, state, avx512);
    const std::vector<Part> parts = parts_of(r);
    std::vector<I64> rounds;        // left in the loops that run
    const I64 count = static_cast<I64>(parts.size());
    for (I64 k = 0; k < count; ++k) {
        const Part& part = parts[static_cast<std::size_t>(Inverse ? count - 1 - k : k)];
        if (part.type == Part::stretch) {
            if (!run.rows(part.first, part.end)) return -1;
        } else if (part.type == (Inverse ? Part::close : Part::open)) {
            rounds.push_back(part.first);
        } else if (--rounds.back() > 0) {
            k = Inverse ? count - 1 - part.end : part.end;      // to the start of the loop, and on behind it
        } else {
            rounds.pop_back();
        }
    }
    return run.phase();
}

}  // namespace

I64 core_string(const CircuitCore& core, U8* state, bool inverse, Isa isa) {
    const Rows rows(core);
    const bool avx512 = isa == Isa::avx512;
    return inverse ? run_string<true>(rows, state, avx512) : run_string<false>(rows, state, avx512);
}

}  // namespace sdim_native
