// One Pauli string through the gates of a circuit object (circuit_core.hpp) at q = 2, for a circuit that is used once.
//
// The rows go in the groups of core_groups.hpp, and a loop over the operations of a group takes the string through them. It doesn't
// branch on the gate. A group with a long row goes row by row. The object has checked its qubits, so nothing here does.
#include "circuit_core.hpp"
#include "core_engines.hpp"
#include "core_groups.hpp"
#include "core_parts.hpp"
#include "pauli_steps.hpp"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using namespace core_groups;

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;

constexpr I64 kTurn = I64{1} << 21;         // operations between two looks at the signals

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

template <bool Inverse>
class StringRun {
public:
    StringRun(const Rows& rows, U8* state, bool avx512) : r_(rows), reader_(rows, avx512), state_(state) {}

    // The rows first .. end - 1, none of them a loop. False for a gate that the other code has to take.
    bool rows(I64 first, I64 end) {
        Group group;
        for (I64 left = end - first; left > 0;) {
            const I64 size = std::min(left, kGroup), low = Inverse ? first + left - size : end - left;
            left -= size;
            reader_.template ahead<Inverse>(low);
            if (size == kGroup && reader_.read(low, group)) {
                run_group(group.gate, group.pair, group.count);
                look(size);
                continue;
            }
            for (I64 k = 0; k < size; ++k)
                if (!row(low + (Inverse ? size - 1 - k : k))) return false;
        }
        return true;
    }

    // Operations of a loop.
    void kept(const core_parts::Parts& parts, I64 first, I64 end) {
        constexpr I64 kPart = 1 << 12;      // see kTable
        for (I64 left = end - first; left > 0;) {
            const I64 size = std::min(left, kPart), low = Inverse ? first + left - size : end - left;
            left -= size;
            run_group(parts.gate.data() + low, parts.pair.data() + low, size);
            look(size);
        }
    }

    I64 phase() const { return static_cast<I64>(phase_ & 3); }

private:
    // One operation. The entry of the table has the phase. The writes of bytes could change any member, so the loops keep copies.
    static U32 step(U8* state, U64 a, U64 b, const U32* table) {
        const U32 t = table[state[a] + 4 * U64{state[b]}];
        // With b = a the second byte is the old state, and the new one is written over it.
        state[b] = static_cast<U8>(t >> 8);
        state[a] = static_cast<U8>(t);
        return t;
    }

    void run_group(const U32* const gates, const U64* const pairs, const I64 count) {
        U8* const state = state_;
        U64 sum = 0;
        const auto one = [&](I64 i) {
            const I64 at = Inverse ? count - 1 - i : i;
            const U64 pair = pairs[at];
            sum += step(state, static_cast<U32>(pair), pair >> 32, kTable.of[Inverse] + gates[at]);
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
    const GroupReader reader_;
    U8* const state_;
    U64 phase_ = 0;
    I64 since_ = 0;
};

template <bool Inverse>
I64 run_string(const Rows& r, const core_parts::Parts& parts, U8* state, bool avx512) {
    StringRun<Inverse> run(r, state, avx512);
    const bool good = core_parts::run_parts<Inverse>(parts.list, [&](const core_parts::Part& part) {
        if (part.type == core_parts::Part::rows) return run.rows(part.first, part.end);
        run.kept(parts, part.first, part.end);
        return true;
    });
    return good ? run.phase() : -1;
}

}  // namespace

I64 core_string(const CircuitCore& core, const core_parts::Parts& parts, U8* state, bool inverse, Isa isa) {
    if (parts.refused) return -1;
    const Rows rows(core);
    const bool avx512 = isa == Isa::avx512;
    return inverse ? run_string<true>(rows, parts, state, avx512) : run_string<false>(rows, parts, state, avx512);
}

}  // namespace sdim_native
