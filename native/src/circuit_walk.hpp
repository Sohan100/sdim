// Walks the rows of a circuit in the order in which it runs, with its REPEAT blocks as blocks. A loop is a row that is followed
// by its body, and nothing marks the end of the body (native/circuit-store.md). The walks need no Python.
#pragma once

#include "circuit_store.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace sdim_native {

// `rows` says what a row is:
//     std::int64_t body(std::int64_t row)     the rows of a loop's body, nested loops included, or -1 for a call
//     std::int64_t rounds(std::int64_t row)   of a loop
// and `visit` gets the rows:
//     void call(std::int64_t row)
//     bool round(std::int64_t loop, std::int64_t k)      before round k of a loop. False leaves out this and all later rounds.
//     void leave(std::int64_t loop)       optional. After the last round of a loop whose round 0 wasn't left out.
// A loop ends after round 0 if there is nothing in its body to visit, only loops without rounds or calls. So a long loop around
// nothing takes no time. An inner loop that `round` leaves out does count as something.
template <class Rows, class Visit>
void walk_circuit(const Rows& rows, std::int64_t first, std::int64_t end, Visit&& visit) {
    struct Open {
        std::int64_t loop, end, k, rounds;
        bool empty;     // so far
    };
    std::vector<Open> open;
    std::int64_t row = first;
    while (true) {
        while (!open.empty() && row == open.back().end) {
            Open& now = open.back();
            if (!now.empty && ++now.k < now.rounds && visit.round(now.loop, now.k)) {
                row = now.loop + 1;
            } else {
                const Open done = now;
                open.pop_back();
                if (!done.empty && !open.empty()) open.back().empty = false;
                if constexpr (requires { visit.leave(done.loop); }) visit.leave(done.loop);
            }
        }
        if (row >= end) return;
        const std::int64_t body = rows.body(row);
        if (body < 0) {
            if (!open.empty()) open.back().empty = false;
            visit.call(row++);
            continue;
        }
        const std::int64_t rounds = rows.rounds(row);
        if (body == 0 || rounds <= 0) {
            row += 1 + body;
            continue;
        }
        if (!visit.round(row, 0)) {
            if (!open.empty()) open.back().empty = false;
            row += 1 + body;
            continue;
        }
        open.push_back({row, row + 1 + body, 0, rounds, true});
        ++row;
    }
}

// Visits each stored row from `first` to end - 1 once, however many rounds its loops have:
//     void call(std::int64_t row)
//     void open(std::int64_t loop)       before the body of a loop, also of one with no rounds or an empty body
//     void close(std::int64_t loop)      after it
template <class Rows, class Visit>
void walk_stored(const Rows& rows, std::int64_t first, std::int64_t end, Visit&& visit) {
    std::vector<std::pair<std::int64_t, std::int64_t>> open;    // the loop and the end of its body
    for (std::int64_t row = first;; ++row) {
        while (!open.empty() && open.back().second == row) {
            visit.close(open.back().first);
            open.pop_back();
        }
        if (row >= end) return;
        const std::int64_t body = rows.body(row);
        if (body < 0) {
            visit.call(row);
        } else {
            open.push_back({row, row + 1 + body});
            visit.open(row);
        }
    }
}

// The same backwards, so close(loop) comes before the body and open(loop) after it.
template <class Rows, class Visit>
void walk_stored_back(const Rows& rows, std::int64_t first, std::int64_t end, Visit&& visit) {
    std::vector<std::pair<std::int64_t, std::int64_t>> loops;   // the end of the body and the loop
    for (std::int64_t row = first; row < end; ++row) {
        if (const std::int64_t body = rows.body(row); body >= 0) loops.push_back({row + 1 + body, row});
    }
    // The last end first, and of loops that end together the outer one.
    std::sort(loops.begin(), loops.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    std::size_t next = 0;
    for (std::int64_t row = end - 1; row >= first; --row) {
        for (; next < loops.size() && loops[next].first == row + 1; ++next) visit.close(loops[next].second);
        if (rows.body(row) < 0) {
            visit.call(row);
        } else {
            visit.open(row);
        }
    }
}

// The rows of a store (circuit_store.hpp).
struct StoreRows {
    const StoreRow* rows;
    std::int64_t body(std::int64_t row) const { return rows[row].gate == kLoopGate ? rows[row].body : -1; }
    std::int64_t rounds(std::int64_t row) const { return rows[row].param; }
};

}  // namespace sdim_native
