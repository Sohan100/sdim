// Stretches of a list of gates that repeat, for the search of record_relations.cpp. Private.
#pragma once

#include "record_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace sdim_native {

// Runs [first, end) of the list repeat after `size` runs. The hashes say so, and same_gates() is sure.
struct GateRounds {
    std::size_t first, size, end;
};

inline std::size_t run_start(const GateList& gates, std::size_t run) { return run ? gates.runs[run - 1].end : 0; }

// In a shorter circuit the search takes less time than it takes to look for rounds.
constexpr std::size_t kLeastGates = 2048;

// The stretches of at least three rounds, the last one first. Its time is linear in the gates.
inline std::vector<GateRounds> find_rounds(const GateList& gates) {
    std::vector<GateRounds> found;
    const std::size_t count = gates.run_count;
    if (gates.runs == nullptr || gates.count < kLeastGates || count < 6) return found;
    std::vector<std::uint64_t> key(count);
    for (std::size_t r = 0; r < count; ++r) {
        // A sum of products of 32 bits, which compilers make with vectors.
        const std::size_t begin = run_start(gates, r);
        const GatePair* const pairs = gates.pairs + begin;
        const auto size = static_cast<std::uint32_t>(gates.runs[r].end - begin);
        std::uint64_t h = 0;
        for (std::uint32_t i = 0; i < size; ++i) {
            h += std::uint64_t{pairs[i].a + i * 0x9E3779B1u} * ((pairs[i].b ^ 0x5BD1E995u) + i * 0x85EBCA77u);
        }
        h = (h ^ h >> 29 ^ std::uint64_t{gates.runs[r].code} << 32 ^ size) * 0x9E3779B97F4A7C15ull;
        key[r] = h;
    }
    // The run before each one with the same key.
    constexpr std::size_t kNone = ~std::size_t{0};
    std::unordered_map<std::uint64_t, std::size_t> last;
    last.reserve(std::min<std::size_t>(count, 4096));
    std::vector<std::size_t> before(count);
    for (std::size_t r = 0; r < count; ++r) {
        const auto [at, fresh] = last.try_emplace(key[r], r);
        before[r] = fresh ? kNone : at->second;
        at->second = r;
    }
    std::size_t work = 16 * count;
    for (std::size_t end = count; end >= 6;) {
        std::size_t next = end - 1;
        std::size_t other = before[end - 1];
        for (int tries = 0; tries < 16 && other != kNone && work; ++tries, other = before[other]) {
            const std::size_t size = end - 1 - other;
            std::size_t same = 0;       // the runs before `end` that are those `size` runs earlier
            while (same < end - size && key[end - 1 - same] == key[end - 1 - same - size]) ++same;
            work -= std::min(work, same + 1);
            if (same >= 2 * size) {
                found.push_back({end - size - same, size, end});
                next = end - size - same;
                break;
            }
        }
        end = next;
    }
    return found;
}

// Whether the gates of runs [from, to) are those `size` runs later.
inline bool same_gates(const GateList& gates, std::size_t from, std::size_t to, std::size_t size) {
    if (from >= to) return true;
    const std::size_t shift = run_start(gates, from + size) - run_start(gates, from);
    for (std::size_t r = from; r < to; ++r) {
        if (gates.runs[r].code != gates.runs[r + size].code || gates.runs[r].end + shift != gates.runs[r + size].end) return false;
    }
    const std::size_t begin = run_start(gates, from), end = gates.runs[to - 1].end;
    return std::equal(gates.pairs + begin, gates.pairs + end, gates.pairs + begin + shift,
                      [](const GatePair& x, const GatePair& y) { return x.a == y.a && x.b == y.b; });
}

}  // namespace sdim_native
