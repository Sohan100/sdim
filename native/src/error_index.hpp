// What a walk of error_walk.hpp kept, listed by the detectors and observables that each place reaches. Rounds that are alike stay
// one entry: a detector says which round of a loop a place has to be in. The places are noise gates (error_explain.cpp) or qudits
// at a TICK (regions.cpp). native/error-explanations.md describes it. Private.
#pragma once

#include "circuit_places.hpp"
#include "error_walk.hpp"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sdim_native {

// Lets Ctrl+C through every now and then while the GIL is released.
class Signals {
public:
    void check() {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_ < std::chrono::milliseconds(50)) return;
        last_ = now;
        nanobind::gil_scoped_acquire held;
        if (PyErr_CheckSignals() != 0) throw nanobind::python_error();
    }

private:
    std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

namespace error_index_types {

using U32 = std::uint32_t;
using U64 = std::uint64_t;
using I32 = std::int32_t;
using I64 = std::int64_t;
using Powers = std::array<U32, 4>;      // of X and Z on the first qudit, then on the second

// Numbers of gates by a target, in rising order for each target.
class ByTarget {
public:
    void add(U32 target, U32 gate) { entries_.emplace_back(target, gate); }

    void finish() {
        if (entries_.empty()) return;
        U32 high = 0;
        low_ = std::numeric_limits<U32>::max();
        for (const auto& [target, gate] : entries_) low_ = std::min(low_, target), high = std::max(high, target);
        const size_t range = size_t{high} - low_ + 1;
        gates_.resize(entries_.size());
        if (range <= 8 * entries_.size() + 1024) {
            starts_.assign(range + 1, 0);
            for (const auto& [target, gate] : entries_) ++starts_[target - low_ + 1];
            for (size_t i = 0; i < range; ++i) starts_[i + 1] += starts_[i];
            std::vector<size_t> at(starts_.begin(), starts_.end() - 1);
            for (const auto& [target, gate] : entries_) gates_[at[target - low_]++] = gate;
        } else {
            std::stable_sort(entries_.begin(), entries_.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (!i || entries_[i].first != entries_[i - 1].first) {
                    keys_.push_back(entries_[i].first);
                    starts_.push_back(i);
                }
                gates_[i] = entries_[i].second;
            }
            starts_.push_back(entries_.size());
        }
        std::vector<std::pair<U32, U32>>().swap(entries_);
    }

    std::pair<const U32*, size_t> find(I64 target) const {
        if (gates_.empty() || target < low_) return {nullptr, 0};
        size_t i;
        if (keys_.empty()) {
            i = static_cast<size_t>(target - low_);
            if (i + 1 >= starts_.size()) return {nullptr, 0};
        } else {
            const auto found = std::lower_bound(keys_.begin(), keys_.end(), target, [](U32 a, I64 b) { return a < b; });
            if (found == keys_.end() || *found != target) return {nullptr, 0};
            i = static_cast<size_t>(found - keys_.begin());
        }
        return {gates_.data() + starts_[i], starts_[i + 1] - starts_[i]};
    }

private:
    std::vector<std::pair<U32, U32>> entries_;
    U32 low_ = 0;
    std::vector<size_t> starts_;
    std::vector<U32> keys_, gates_;     // no keys: `starts_` has every target from `low_` on
};

struct Gate {
    I64 number = 0;             // among the operations without the identity, of the round that was walked
    size_t first = 0, end = 0;  // its entries
    double p = 0.0;
    U64 seen = 0;               // bit t % 64 for each target t
    I32 q0 = 0, q1 = -1, code = 0, table = -1;
    std::uint8_t present = 0;   // which of X and Z on each qudit it can apply on its own
};

// The gates of a level of the walk: of the whole circuit without its blocks, or of a block without the blocks in it.
struct Level {
    ByTarget detectors, observables;
    std::vector<size_t> inner;
    I64 copies = 0, det_shift = 0, number_shift = 0;        // the rounds are `copies` more, each this far in front of the last
    I64 low = 0, high = -1;                                 // of the detectors in it, of the round that was walked
};

struct Table {
    bool classes = false;
    U32 masks = 0;              // bit m for a class that is nonzero on the coordinates in m
    std::vector<Powers> rows;
};

// Rounds that are alike for an error: `times` of them, `shift` operations apart.
struct Free {
    I64 times, shift;
};

// Gates that reach a target, in one round of each block around them.
struct Span {
    const U32* gates;
    size_t count;
    I64 det, number;            // what the rounds add to detectors and to numbers of operations
    size_t free, free_end;      // the blocks whose round doesn't matter
};

class ErrorIndex {
public:
    ErrorIndex(std::shared_ptr<const CircuitCore> core, const Walk& walk) : core(std::move(core)), places(*this->core),
          d(static_cast<U64>(this->core->dimension())), boundary(static_cast<U32>(this->core->totals().detectors)) {
        read_gates(walk);
    }

    std::shared_ptr<const CircuitCore> core;
    CircuitPlaces places;
    U64 d;
    U32 boundary;               // the first target that is an observable
    std::vector<Gate> gates;    // in the order of the walk
    std::vector<U32> targets, coefs;            // of the entries of all gates, 4 coefficients each
    std::vector<Level> levels;                  // the first one is the circuit
    std::vector<Table> tables;
    bool bits = false;          // q = 2 without a table: a fault is found among all sums

    void use_tables(const std::unordered_map<I64, I32>& by_kind) {
        bits = d == 2;
        if (by_kind.empty()) return;
        for (Gate& gate : gates) {
            const CoreKind& kind = core->kind(places.at(gate.number).row);
            if (kind.channel != 't') continue;
            const auto found = by_kind.find(2 * I64{kind.slot} + (gate.q1 >= 0));
            if (found == by_kind.end()) continue;
            gate.table = found->second;
            bits = false;
        }
    }

    // Gates that reach the target, for all rounds.
    void gather(size_t at, I64 target, bool observable, Span now, std::vector<Free>& free, std::vector<Span>& out) const {
        const Level& level = levels[at];
        const auto found = (observable ? level.observables : level.detectors).find(target);
        if (found.second) {
            now.gates = found.first;
            now.count = found.second;
            out.push_back(now);
        }
        for (const size_t inner : level.inner) {
            const Level& in = levels[inner];
            if (observable || in.det_shift == 0) {
                if (!observable && (target < in.low || target > in.high)) continue;
                Span next = now;
                if (in.copies) {
                    next.free = free.size();
                    for (size_t i = now.free; i < now.free_end; ++i) free.push_back(Free{free[i]});
                    free.push_back({in.copies + 1, in.number_shift});
                    next.free_end = free.size();
                }
                gather(inner, target, observable, next, free, out);
                continue;
            }
            if (in.low > in.high) continue;
            const I64 step = -in.det_shift;         // a round in front has smaller numbers
            I64 i = target >= in.low ? 0 : (in.low - target + step - 1) / step;
            for (; i <= in.copies && target + i * step <= in.high; ++i) {
                Span next = now;
                next.det -= i * step;
                next.number += i * in.number_shift;
                gather(inner, target + i * step, observable, next, free, out);
            }
        }
    }

private:
    void read_gates(const Walk& walk) {
        const Sets& sets = walk.sets();
        const NoiseRowInts& rows = walk.gates;
        const size_t n = rows.codes.size();
        std::vector<size_t> gate_of(n + 1);
        std::vector<std::pair<U32, U32>> column[4];
        size_t probe = 0;
        for (size_t r = 0; r < n;) {
            // A gate with class keys has a row for each subgroup, the last one first. A TICK has one for each qudit.
            Gate gate;
            gate.number = walk.ir[r];
            gate.q0 = static_cast<I32>(rows.q0[r]);
            gate.q1 = static_cast<I32>(rows.q1[r]);
            gate.code = static_cast<I32>(rows.codes[r]);
            for (auto& c : column) c.clear();
            size_t end = r;
            for (; end < n && walk.ir[end] == gate.number && rows.q0[end] == gate.q0; ++end) {
                gate_of[end] = gates.size();
                const auto code = static_cast<size_t>(rows.codes[end]);
                for (I64 k = walk.probe_count[code]; k-- > 0; ++probe) {
                    const size_t i = 4 * code + static_cast<size_t>(k);
                    const auto j = static_cast<size_t>(2 * walk.probe_qudit[i] + walk.probe_kind[i]);
                    gate.present |= static_cast<std::uint8_t>(1u << j);
                    column[j].clear();
                    sets.each(sets.probes[probe], [&](U32 target, U32 value) { column[j].emplace_back(target, value); });
                }
            }
            for (size_t i = end; i-- > r;) gate.p += rows.prob[i];
            r = end;
            gate.first = targets.size();
            size_t at[4] = {0, 0, 0, 0};
            while (true) {
                U64 target = ~U64{0};
                for (size_t j = 0; j < 4; ++j)
                    if (at[j] < column[j].size()) target = std::min(target, U64{column[j][at[j]].first});
                if (target == ~U64{0}) break;
                targets.push_back(static_cast<U32>(target));
                gate.seen |= U64{1} << (target & 63);
                for (size_t j = 0; j < 4; ++j)
                    coefs.push_back(at[j] < column[j].size() && column[j][at[j]].first == target ? column[j][at[j]++].second : 0);
            }
            gate.end = targets.size();
            gates.push_back(gate);
        }
        gate_of[n] = gates.size();
        read_level(walk.blocks, 0, n, gate_of);
    }

    size_t read_level(const std::vector<Block>& blocks, size_t first, size_t end, const std::vector<size_t>& gate_of) {
        const size_t self = levels.size();
        levels.emplace_back();
        Level level;
        level.low = std::numeric_limits<I64>::max();
        size_t at = first;
        const auto add = [&](size_t to) {
            for (size_t g = gate_of[at]; g < gate_of[to]; ++g)
                for (size_t e = gates[g].first; e < gates[g].end; ++e) {
                    const U32 target = targets[e];
                    if (target < boundary) {
                        level.low = std::min(level.low, I64{target});
                        level.high = std::max(level.high, I64{target});
                        level.detectors.add(target, static_cast<U32>(g));
                    } else {
                        level.observables.add(target, static_cast<U32>(g));
                    }
                }
        };
        for (const Block& block : blocks) {
            add(block.first);
            const size_t inner = read_level(block.inner, block.first, block.end, gate_of);
            Level& in = levels[inner];
            in.copies = block.copies;
            in.det_shift = block.det_shift;
            in.number_shift = block.ir_shift;
            if (in.low <= in.high) {
                level.low = std::min(level.low, in.low + in.copies * in.det_shift);
                level.high = std::max(level.high, in.high);
            }
            level.inner.push_back(inner);
            at = block.end;
        }
        add(end);
        level.detectors.finish();
        level.observables.finish();
        levels[self] = std::move(level);
        return self;
    }
};

}  // namespace error_index_types
}  // namespace sdim_native
