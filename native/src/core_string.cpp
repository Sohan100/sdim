// One Pauli string through the gates of a circuit object (circuit_core.hpp) at q = 2, for a circuit that is used once.
//
// The rows go in the groups of core_groups.hpp, and a loop over the operations of a group takes the string through them. It doesn't
// branch on the gate. A group with a long row goes row by row. The object has checked its qubits, so nothing here does.
#include "circuit_core.hpp"
#include "core_engines.hpp"
#include "core_groups.hpp"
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
    const GroupReader reader_;
    U8* const state_;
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
