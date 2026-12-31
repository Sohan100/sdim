// A circuit object with loops at q = 2 or above as a list of parts, which can be read from both sides, and the operations of its loops
// at q = 2, read once for all rounds.
#pragma once

#include "core_groups.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace sdim_native::core_parts {

using core_groups::I32;
using core_groups::I64;
using core_groups::kLeft;
using core_groups::kNothing;
using core_groups::Rows;
using core_groups::U32;
using core_groups::U64;

struct Part {
    enum Type { rows, kept, open, close } type;
    I64 first, end;     // rows of the circuit, operations of `Parts`, or the rounds of a loop and the place of its other end
};

struct Parts {
    std::vector<Part> list;
    std::vector<U32> gate;      // of the kept operations, as in core_groups::Group
    std::vector<U64> pair;
};

// Loops without rounds or without a gate are left out, so that a long loop around nothing takes no time.
inline std::vector<Part> parts_of(const Rows& r) {
    const CircuitCore& core = r.core;
    const I64 count = core.rows();
    std::vector<Part> parts;
    bool loops = false;
    for (const CoreKind& kind : core.kinds()) loops = loops || kind.shape == CoreShape::loop;
    if (!loops) return {{Part::rows, 0, count}};
    struct Open {
        std::size_t part;
        I64 end;
    };
    std::vector<Open> opened;
    I64 from = 0;
    const auto stretch = [&](I64 end) {
        for (I64 row = from; row < end; ++row)
            if (const U32 gate = r.of(row); gate != 0 && gate != kNothing) {
                parts.push_back({Part::rows, row, end});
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

// Adds the operations of rows without a loop. False if there is a gate for the other code.
inline bool keep_rows(const Rows& r, I64 first, I64 end, Parts& to) {
    for (I64 row = first; row < end; ++row) {
        const U32 gate = r.of(row);
        const I32 *w = r.words + r.core.start(row), *const stop = r.words + r.core.end(row);
        if (gate == 0 || gate == kNothing) continue;
        if (gate == kLeft) {
            if (w != stop) return false;
            continue;
        }
        for (const I64 two = gate >= 9; w < stop; w += 1 + two) {
            to.gate.push_back(16 * gate);
            to.pair.push_back(static_cast<U32>(w[0]) | static_cast<U64>(static_cast<U32>(w[two])) << 32);
        }
    }
    return true;
}

// The parts with the rows in loops as kept operations. A short loop without another one inside is written out several times, so that a
// round of the loop that is left has more operations. False if a loop has a gate for the other code.
inline bool keep_loops(const Rows& r, Parts& out) {
    constexpr I64 kShort = 256, kLong = 512, kMostKept = 1 << 16;     // operations
    const std::vector<Part> parts = parts_of(r);
    std::vector<Part>& list = out.list;
    std::vector<std::size_t> opened;
    for (const Part& part : parts) {
        if (part.type == Part::open) {
            opened.push_back(list.size());
            list.push_back(part);
        } else if (part.type == Part::rows) {
            if (opened.empty()) {
                list.push_back(part);
                continue;
            }
            const I64 first = static_cast<I64>(out.gate.size());
            if (!keep_rows(r, part.first, part.end, out)) return false;
            list.push_back({Part::kept, first, static_cast<I64>(out.gate.size())});
        } else {
            const std::size_t at = opened.back();
            opened.pop_back();
            I64 rounds = list[at].first, rest = 0;
            const Part body = list.back();
            const I64 size = body.end - body.first, have = static_cast<I64>(out.gate.size());
            if (list.size() == at + 2 && body.type == Part::kept && size > 0 && size <= kShort && rounds > 1 && have < kMostKept) {
                const I64 times = std::min(rounds, kLong / size);
                out.gate.resize(static_cast<std::size_t>(have + times * size));
                out.pair.resize(static_cast<std::size_t>(have + times * size));
                for (I64 k = 0; k < times; ++k) {
                    std::copy_n(out.gate.begin() + body.first, size, out.gate.begin() + have + k * size);
                    std::copy_n(out.pair.begin() + body.first, size, out.pair.begin() + have + k * size);
                }
                list.back() = {Part::kept, have, have + times * size};
                rest = rounds % times * size;
                rounds /= times;
            }
            if (rounds == 1) {
                list.erase(list.begin() + static_cast<std::ptrdiff_t>(at));
                // What was inside moves by one place.
                for (std::size_t k = at; k < list.size(); ++k)
                    if (list[k].type == Part::open || list[k].type == Part::close) --list[k].end;
            } else {
                list[at] = {Part::open, rounds, static_cast<I64>(list.size())};
                list.push_back({Part::close, rounds, static_cast<I64>(at)});
            }
            if (rest > 0) list.push_back({Part::kept, have, have + rest});
        }
    }
    return true;
}

// part(p) for each part that isn't the end of a loop, in the order in which the circuit runs, or back. False once part(p) is false.
template <bool Inverse, class Run>
bool run_parts(const std::vector<Part>& parts, Run&& run) {
    std::vector<I64> rounds;        // left in the loops that run
    const I64 count = static_cast<I64>(parts.size());
    for (I64 k = 0; k < count; ++k) {
        const Part& part = parts[static_cast<std::size_t>(Inverse ? count - 1 - k : k)];
        if (part.type == Part::rows || part.type == Part::kept) {
            if (!run(part)) return false;
        } else if (part.type == (Inverse ? Part::close : Part::open)) {
            rounds.push_back(part.first);
        } else if (--rounds.back() > 0) {
            k = Inverse ? count - 1 - part.end : part.end;      // to the start of the loop, and on behind it
        } else {
            rounds.pop_back();
        }
    }
    return true;
}

}  // namespace sdim_native::core_parts
