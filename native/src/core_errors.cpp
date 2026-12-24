// The error model of a circuit object (circuit_core.hpp), from one walk backwards over its rows. It gives the arrays of the
// model that sdim.dem makes (native/core-error-model.md). It never raises for a circuit: whatever it doesn't cover, errors
// included, gives None, and sdim.dem runs as before and words the error. Private.
#include "core_errors.hpp"

#include "dem_parts.hpp"
#include "numpy_out.hpp"

#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using std::int32_t;
using std::int64_t;
using std::uint32_t;
using std::uint64_t;

// A model is written out up to these many operations, with the rounds of all loops, and detectors. The folded walk takes far
// more, but it then goes to at most kMostSteps rows and words itself.
constexpr int64_t kMostOperations = int64_t{1} << 27, kMostDetectors = int64_t{1} << 25;
constexpr int64_t kMostSteps = int64_t{1} << 24, kMostCounted = int64_t{1} << 60, kMostFolded = (int64_t{1} << 30) - 1;

// A multiple of a set of targets. Set 0 is empty.
struct Reached {
    uint32_t set = 0, scale = 1;
};

// Sets of targets with coefficients mod q, each sorted by target. A set never changes once it is made, so qudits and noise
// gates share them, each with a factor. The sums are those of sdim.dem._backward_kernel.
class Sets {
public:
    explicit Sets(uint64_t d) : d_(d), ends_{0, 0} {}

    // The roots: what `collect` keeps. The walk fills them.
    std::vector<Reached> maps;      // X and Z of each qudit
    std::vector<Reached> probes;    // of each noise gate, in the order of the walk

    bool empty(const Reached& r) const { return ends_[r.set] == ends_[r.set + 1]; }
    size_t size(const Reached& r) const { return ends_[r.set + 1] - ends_[r.set]; }

    void negate(Reached& r) const {
        if (d_ != 2) r.scale = static_cast<uint32_t>(d_ - r.scale);     // a scale is never 0
    }
    void scale(Reached& r, uint64_t by) const { r.scale = static_cast<uint32_t>(r.scale * by % d_); }

    // A new set of these entries, in the order of their targets, none twice and no coefficient 0.
    Reached make(const std::vector<std::pair<uint32_t, uint32_t>>& entries) {
        if (entries.empty()) return {};
        Reached none;
        room(none, entries.size());
        size_t k = ends_.back();
        for (const auto& [target, coefficient] : entries) {
            targets_[k] = target;
            coefs_[k++] = coefficient;
        }
        ends_.push_back(k);
        return {static_cast<uint32_t>(ends_.size() - 2), 1};
    }

    // a += b, or a -= b. `a` is one of the maps.
    void add(Reached& a, Reached b, bool minus) {
        if (empty(b)) return;
        if (minus) negate(b);
        if (!a.set) {
            a = b;
            return;
        }
        if (a.set == b.set) {
            const uint64_t both = d_ == 2 ? 0 : (uint64_t{a.scale} + b.scale) % d_;
            if (both == 0) {
                a = {};
                return;
            }
            a.scale = static_cast<uint32_t>(both);      // q is prime
            return;
        }
        room(b, size(a) + size(b));
        const size_t old = ends_.back(), i1 = ends_[a.set + 1], j1 = ends_[b.set + 1];
        size_t i = ends_[a.set], j = ends_[b.set], k = old;
        uint32_t *t = targets_.data(), *c = coefs_.data();
        while (i < i1 || j < j1) {
            const uint64_t u = i < i1 ? t[i] : ~uint64_t{0}, v = j < j1 ? t[j] : ~uint64_t{0};
            uint64_t value = 0;
            if (u <= v) value += uint64_t{a.scale} * c[i++] % d_;
            if (v <= u) value += uint64_t{b.scale} * c[j++] % d_;
            value -= value >= d_ ? d_ : 0;
            t[k] = static_cast<uint32_t>(std::min(u, v));
            c[k] = static_cast<uint32_t>(value);
            k += value != 0;
        }
        if (k == old) {
            a = {};
            return;
        }
        ends_.push_back(k);
        a = {static_cast<uint32_t>(ends_.size() - 2), 1};
    }

    // The entries of a set as they are, one target and coefficient after another.
    template <typename Each>
    void each(const Reached& r, Each&& f) const {
        for (size_t i = ends_[r.set]; i < ends_[r.set + 1]; ++i)
            f(targets_[i], static_cast<uint32_t>(uint64_t{r.scale} * coefs_[i] % d_));
    }

    // Moves the detectors, the targets below `detectors`, of every map by `by`.
    void shift_maps(uint32_t detectors, int64_t by) {
        std::unordered_map<uint32_t, uint32_t> made;
        std::vector<std::pair<uint32_t, uint32_t>> entries;
        for (size_t m = 0; m < maps.size(); ++m) {
            const uint32_t set = maps[m].set;
            if (!set) continue;
            const auto found = made.find(set);
            if (found != made.end()) {
                maps[m].set = found->second;
                continue;
            }
            entries.clear();
            for (size_t i = ends_[set]; i < ends_[set + 1]; ++i) {
                const uint32_t target = targets_[i];
                entries.emplace_back(target < detectors ? static_cast<uint32_t>(target + by) : target, coefs_[i]);
            }
            // Growing first keeps the numbers of the sets, so `made` stays right.
            const uint32_t scale = maps[m].scale;
            maps[m] = {};
            if (ends_.back() + entries.size() > targets_.size()) grow(entries.size());
            const Reached now = make(entries);
            maps[m] = {now.set, scale};
            made.emplace(set, now.set);
        }
    }

    // Drops the maps and every set that no noise gate holds.
    void trim() {
        maps.clear();
        maps.shrink_to_fit();
        probes.shrink_to_fit();
        std::vector<uint32_t> moved(ends_.size() - 1, 0), targets, coefs;
        std::vector<size_t> ends{0};
        moved[0] = 1;
        for (const Reached& r : probes) moved[r.set] = 1;
        for (size_t i = 0; i < moved.size(); ++i) {
            if (!moved[i]) continue;
            targets.insert(targets.end(), targets_.begin() + static_cast<std::ptrdiff_t>(ends_[i]),
                           targets_.begin() + static_cast<std::ptrdiff_t>(ends_[i + 1]));
            coefs.insert(coefs.end(), coefs_.begin() + static_cast<std::ptrdiff_t>(ends_[i]),
                         coefs_.begin() + static_cast<std::ptrdiff_t>(ends_[i + 1]));
            moved[i] = static_cast<uint32_t>(ends.size() - 1);
            ends.push_back(targets.size());
        }
        targets_ = targets;
        coefs_ = coefs;
        ends_ = ends;
        for (Reached& r : probes) r.set = moved[r.set];
    }

    size_t bytes() const {
        return probes.capacity() * sizeof(Reached) + (targets_.capacity() + coefs_.capacity()) * sizeof(uint32_t) +
               ends_.capacity() * sizeof(size_t);
    }

private:
    // Room for `need` entries more, keeping every set.
    void grow(size_t need) {
        targets_.resize(2 * (ends_.back() + need));
        coefs_.resize(targets_.size());
    }

    // Room for `need` entries more. Leaves out the sets that neither the roots nor `b` hold.
    void room(Reached& b, size_t need) {
        if (ends_.back() + need <= targets_.size()) return;
        std::vector<uint32_t> moved(ends_.size() - 1, 0);
        const auto hold = [&](const Reached& r) { moved[r.set] = 1; };
        moved[0] = 1;
        for (const Reached& r : maps) hold(r);
        for (const Reached& r : probes) hold(r);
        hold(b);
        size_t live = 0;
        for (size_t i = 0; i < moved.size(); ++i) live += moved[i] ? ends_[i + 1] - ends_[i] : 0;
        std::vector<uint32_t> targets(std::max({size_t{1024}, 2 * (live + need), targets_.size()})), coefs(targets.size());
        std::vector<size_t> ends{0};
        for (size_t i = 0; i < moved.size(); ++i) {
            if (!moved[i]) continue;
            const size_t from = ends_[i], to = ends.back(), n = ends_[i + 1] - from;
            std::copy_n(targets_.data() + from, n, targets.data() + to);
            std::copy_n(coefs_.data() + from, n, coefs.data() + to);
            moved[i] = static_cast<uint32_t>(ends.size() - 1);
            ends.push_back(to + n);
        }
        targets_.swap(targets);
        coefs_.swap(coefs);
        ends_.swap(ends);
        for (Reached& r : maps) r.set = moved[r.set];
        for (Reached& r : probes) r.set = moved[r.set];
        b.set = moved[b.set];
    }

    uint64_t d_;
    std::vector<size_t> ends_;                      // set i has the entries ends[i] .. ends[i + 1] - 1
    std::vector<uint32_t> targets_, coefs_;
};

// The operations of the rows [first, end) that sdim counts in its IR, which leaves the identity out, with the rounds of all
// loops. False above kMostCounted.
bool count_operations(const CircuitCore& core, int64_t first, int64_t end, int64_t& out) {
    out = 0;
    for (int64_t row = first; row < end; ++row) {
        const CoreKind& kind = core.kind(row);
        if (kind.shape == CoreShape::loop) {
            const int64_t body = core.body(row), rounds = core.rounds(row);
            int64_t each = 0;
            if (!count_operations(core, row + 1, row + 1 + body, each)) return false;
            if (each && rounds > (kMostCounted - out) / each) return false;
            out += rounds * each;
            row += body;
            continue;
        }
        if (kind.gate == 0) continue;
        int64_t n = 1;
        if (kind.shape == CoreShape::one || kind.shape == CoreShape::two) {
            n = (core.end(row) - core.start(row)) / core_step(kind.shape);
            if (kind.gate == kMeasureReset) n *= 2;
        }
        out += n;
        if (out > kMostCounted) return false;
    }
    return true;
}

// Rounds of a loop that are alike. The noise gates and detectors of [first, end) and [det_first, det_end), in the order of the
// walk, come `copies` more times, each with the detectors and operations moved by `det_shift` and `ir_shift` more.
struct Block {
    size_t first = 0, end = 0, det_first = 0, det_end = 0;
    int64_t copies = 0, det_shift = 0, ir_shift = 0;
    std::vector<Block> inner;
};

// Loops of fewer rounds are walked round by round.
constexpr int64_t kFewestRounds = 8;

class Walk {
public:
    explicit Walk(const CircuitCore& core) : core_(core), d_(static_cast<uint64_t>(core.dimension())), sets_(d_) {}

    // A detector or observable whose text has no words in the object, such as one whose records cancel: the records that the
    // text needs before it, and the sum. By params slot.
    struct Text {
        int64_t needed = 0;
        std::vector<std::pair<int32_t, uint32_t>> terms;    // lookback and coefficient
    };
    std::unordered_map<int32_t, Text> texts;
    // The rows that sdim.dem._noise_rows makes of a noise gate with a table, one for each subgroup of a gate with class keys,
    // by 2 * slot, plus 1 for two qudits.
    struct Row {
        int32_t code = 0;
        double p = 0.0, pi = 0.0;
        int32_t table = -1;         // of the PauliTable in a list in Python, -1 for a subgroup
    };
    std::unordered_map<int64_t, std::vector<Row>> tables;
    std::vector<int64_t> probe_count, probe_qudit, probe_kind;     // sdim.dem._PROBE_*
    std::vector<int64_t> table_of;              // of each noise gate
    bool any_table = false;                     // a gate with a PauliTable, whose mechanisms Python makes
    NoiseRowInts gates;                 // of the noise gates, in the order of the walk
    std::vector<int64_t> ir;
    std::vector<int32_t> det_slots, obs_slots;      // the params slot of each detector and observable, -1 without one; reversed
    std::vector<Block> blocks;                      // in the order of the walk, none inside another of this list
    bool fold = true;                               // false walks every round
    int64_t operations = 0;                         // that run, with the rounds of all loops

    // Whether the model is small enough to write out.
    bool writable() const {
        return operations <= kMostOperations && core_.totals().detectors + core_.totals().observables <= kMostDetectors;
    }

    bool run() {
        const CoreTotals& totals = core_.totals();
        if (totals.detectors > kMostFolded || totals.observables > kMostDetectors) return false;
        if (!count_operations(core_, 0, core_.rows(), ir_)) return false;
        operations = ir_;
        sets_.maps.assign(2 * static_cast<size_t>(core_.qudits()), Reached{});
        head_.assign(64, -1);
        measured_ = totals.measured;
        detectors_ = totals.detectors;
        observables_ = totals.observables;
        if (!walk(0, core_.rows())) return false;
        // The Z of every qudit is random at the start.
        for (size_t m = 1; m < sets_.maps.size(); m += 2)
            if (!sets_.empty(sets_.maps[m])) return false;
        return pending_ == 0;
    }

    // The noise gates and detectors with every block written out, in the order of the circuit.
    struct Written {
        NoiseRowInts gates;
        std::vector<int64_t> ir, table_of, probe_start, ptr, tgt, val;
        std::vector<int32_t> det_slots, obs_slots;
    };

    Written write() const {
        struct Copy {
            size_t gate;
            int64_t det, ir;
        };
        Written out;
        std::vector<Copy> order;
        expand(blocks, 0, gates.codes.size(), 0, 0, [&](size_t g, int64_t det, int64_t op) { order.push_back({g, det, op}); });
        expand_labels(blocks, 0, det_slots.size(), out.det_slots);
        std::reverse(order.begin(), order.end());
        std::reverse(out.det_slots.begin(), out.det_slots.end());
        out.obs_slots.assign(obs_slots.rbegin(), obs_slots.rend());

        const size_t n = order.size();
        std::vector<size_t> first_probe(gates.codes.size() + 1, 0);
        for (size_t g = 0; g < gates.codes.size(); ++g)
            first_probe[g + 1] = first_probe[g] + static_cast<size_t>(probe_count[static_cast<size_t>(gates.codes[g])]);
        out.probe_start.assign(n + 1, 0);
        for (size_t i = 0; i < n; ++i)
            out.probe_start[i + 1] = out.probe_start[i] + probe_count[static_cast<size_t>(gates.codes[order[i].gate])];
        out.ptr.assign(1, 0);
        out.ptr.reserve(static_cast<size_t>(out.probe_start[n]) + 1);
        const auto boundary = static_cast<uint32_t>(core_.totals().detectors);
        for (const Copy& copy : order) {
            const size_t g = copy.gate;
            // The probes of a gate went in from its last to its first.
            for (size_t p = first_probe[g + 1]; p-- > first_probe[g];) {
                sets_.each(sets_.probes[p], [&](uint32_t target, uint32_t value) {
                    out.tgt.push_back(target < boundary ? static_cast<int64_t>(target) + copy.det : static_cast<int64_t>(target));
                    out.val.push_back(value);
                });
                out.ptr.push_back(static_cast<int64_t>(out.tgt.size()));
            }
            out.gates.codes.push_back(gates.codes[g]);
            out.gates.q0.push_back(gates.q0[g]);
            out.gates.q1.push_back(gates.q1[g]);
            out.gates.prob.push_back(gates.prob[g]);
            out.gates.pi.push_back(gates.pi[g]);
            out.ir.push_back(ir[g] + copy.ir);
            out.table_of.push_back(table_of[g]);
        }
        out.gates.gate.resize(n);
        std::iota(out.gates.gate.begin(), out.gates.gate.end(), int64_t{0});
        return out;
    }

    // Lets go of what only the walk needed.
    void finish() {
        sets_.trim();
        std::vector<int32_t>().swap(head_);
        std::vector<Waiting>().swap(pool_);
        std::vector<std::pair<uint32_t, uint32_t>>().swap(entries_);
        texts.clear();
        tables.clear();
    }

    // The memory of what `write` reads, in bytes.
    size_t bytes() const {
        return sets_.bytes() + (det_slots.capacity() + obs_slots.capacity()) * sizeof(int32_t) +
               (gates.codes.capacity() + gates.q0.capacity() + gates.q1.capacity() + ir.capacity() + table_of.capacity()) * 8 +
               (gates.prob.capacity() + gates.pi.capacity()) * 8 + bytes(blocks);
    }

    static size_t bytes(const std::vector<Block>& list) {
        size_t out = list.capacity() * sizeof(Block);
        for (const Block& block : list) out += bytes(block.inner);
        return out;
    }

private:
    // Calls f(gate, detector shift, operation shift) for the noise gates of [first, end), blocks written out.
    template <typename F>
    static void expand(const std::vector<Block>& inside, size_t first, size_t end, int64_t det, int64_t op, F&& f) {
        size_t at = first;
        for (const Block& block : inside) {
            for (; at < block.first; ++at) f(at, det, op);
            for (int64_t i = 0; i <= block.copies; ++i)
                expand(block.inner, block.first, block.end, det + i * block.det_shift, op + i * block.ir_shift, f);
            at = block.end;
        }
        for (; at < end; ++at) f(at, det, op);
    }

    void expand_labels(const std::vector<Block>& inside, size_t first, size_t end, std::vector<int32_t>& out) const {
        size_t at = first;
        for (const Block& block : inside) {
            out.insert(out.end(), det_slots.begin() + static_cast<std::ptrdiff_t>(at),
                       det_slots.begin() + static_cast<std::ptrdiff_t>(block.det_first));
            for (int64_t i = 0; i <= block.copies; ++i) expand_labels(block.inner, block.det_first, block.det_end, out);
            at = block.det_end;
        }
        out.insert(out.end(), det_slots.begin() + static_cast<std::ptrdiff_t>(at), det_slots.begin() + static_cast<std::ptrdiff_t>(end));
    }

    bool walk(int64_t first, int64_t end) {
        // The rows of this level: a loop stands for itself and its body.
        std::vector<int64_t> rows;
        rows.reserve(static_cast<size_t>(end - first));
        for (int64_t row = first; row < end; ++row) {
            rows.push_back(row);
            if (core_.kind(row).shape == CoreShape::loop) row += core_.body(row);
        }
        for (auto it = rows.rbegin(); it != rows.rend(); ++it) {
            const int64_t row = *it;
            if (core_.kind(row).shape != CoreShape::loop) {
                if (!step(row)) return false;
            } else if (!loop(row)) {
                return false;
            }
        }
        return true;
    }

    // Whether rounds of these rows can be alike up to a shift of the detectors: an observable is a new target each round, and a
    // text without words has to be checked against the records in front of it every time.
    bool shifts(int64_t first, int64_t end) const {
        for (int64_t row = first; row < end; ++row) {
            const CoreKind& kind = core_.kind(row);
            if (kind.gate == kCoreObservable) return false;
            if (kind.gate == kCoreDetector && kind.shape != CoreShape::records && kind.shape != CoreShape::terms) return false;
        }
        return true;
    }

    // A walk position, and the state there: all that the rows in front can see, with detectors and records counted from here.
    struct Mark {
        std::vector<uint32_t> state;
        size_t gate = 0, label = 0, block = 0;
        int64_t ir = 0, measured = 0, detectors = 0, pending = 0;
    };

    // Writes the state to `out`, or with `same` compares it and stops at the first difference.
    bool state(std::vector<uint32_t>& out, bool same) const {
        const auto boundary = static_cast<uint32_t>(core_.totals().detectors);
        const auto front = static_cast<uint32_t>(detectors_);
        size_t at = 0;
        bool equal = true;
        const auto put = [&](uint32_t value) {
            if (!same)
                out.push_back(value);
            else if (equal && (at >= out.size() || out[at] != value))
                equal = false;
            ++at;
        };
        const auto relative = [&](uint32_t target) {
            return target < boundary ? target - front : (uint32_t{1} << 30) + (target - boundary);
        };
        if (!same) out.clear();
        for (const Reached& r : sets_.maps) {
            put(static_cast<uint32_t>(sets_.size(r)));
            if (!equal) return false;
            sets_.each(r, [&](uint32_t target, uint32_t value) {
                put(relative(target));
                put(value);
            });
        }
        int64_t left = pending_;
        std::vector<std::pair<uint32_t, uint32_t>> entries;
        for (int64_t back = 1; left > 0 && equal; ++back) {
            int32_t e = head_[static_cast<size_t>(measured_ - back) & (head_.size() - 1)];
            if (e < 0) continue;
            --left;
            entries.clear();
            for (; e >= 0; e = pool_[static_cast<size_t>(e)].next)
                entries.emplace_back(relative(pool_[static_cast<size_t>(e)].target), pool_[static_cast<size_t>(e)].coefficient);
            std::sort(entries.begin(), entries.end());
            put(static_cast<uint32_t>(back));
            put(static_cast<uint32_t>(entries.size()));
            for (const auto& [target, coefficient] : entries) {
                put(target);
                put(coefficient);
            }
        }
        return equal && (!same || at == out.size());
    }

    void mark(Mark& m) {
        state(m.state, false);
        m.gate = gates.codes.size();
        m.label = det_slots.size();
        m.block = blocks.size();
        m.ir = ir_;
        m.measured = measured_;
        m.detectors = detectors_;
        m.pending = pending_;
    }

    bool loop(int64_t row) {
        const int64_t body = core_.body(row), first = row + 1, end = row + 1 + body;
        int64_t each = 0;
        if (!count_operations(core_, first, end, each)) return false;
        if (!each) return true;         // only the identity, which does nothing
        int64_t left = core_.rounds(row);
        // Brent's cycle search: the state after each round against that of one mark, which moves at 1, 2, 4, ... rounds.
        Mark at;
        int64_t power = 1, since = 0;
        bool look = fold && left >= kFewestRounds && shifts(first, end);
        if (look) mark(at);
        while (left > 0) {
            if (!walk(first, end)) return false;
            --left;
            if (!look || left == 0) continue;
            ++since;
            if (at.pending == pending_ && state(at.state, true)) {
                const int64_t times = left / since;
                if (times > 0 && !skip(at, times)) return false;
                left -= times * since;
                look = false;
            } else if (since == power) {
                mark(at);
                power *= 2;
                since = 0;
                look = power < left;
            }
        }
        return true;
    }

    // The rounds since `from` come `times` more.
    bool skip(const Mark& from, int64_t times) {
        const int64_t detectors = from.detectors - detectors_, records = from.measured - measured_, operations = from.ir - ir_;
        Block block;
        block.first = from.gate;
        block.end = gates.codes.size();
        block.det_first = from.label;
        block.det_end = det_slots.size();
        block.copies = times;
        block.det_shift = -detectors;
        block.ir_shift = -operations;
        block.inner.assign(std::make_move_iterator(blocks.begin() + static_cast<std::ptrdiff_t>(from.block)),
                           std::make_move_iterator(blocks.end()));
        blocks.resize(from.block);
        if (block.first != block.end || block.det_first != block.det_end) blocks.push_back(std::move(block));

        // The records that wait move back with the rounds, and their detectors with them.
        std::vector<std::pair<int64_t, int32_t>> waiting;
        int64_t left = pending_;
        for (int64_t back = 1; left > 0; ++back) {
            int32_t& head = head_[static_cast<size_t>(measured_ - back) & (head_.size() - 1)];
            if (head < 0) continue;
            --left;
            waiting.emplace_back(measured_ - back, head);
            head = -1;
        }
        const int64_t record_shift = times * records, detector_shift = times * detectors;
        const auto boundary = static_cast<uint32_t>(core_.totals().detectors);
        measured_ -= record_shift;
        detectors_ -= detector_shift;
        ir_ -= times * operations;
        if (measured_ < 0 || detectors_ < 0) return false;
        for (const auto& [record, head] : waiting) {
            if (record - record_shift < 0) return false;        // a detector that names a record before the circuit
            head_[static_cast<size_t>(record - record_shift) & (head_.size() - 1)] = head;
            for (int32_t e = head; e >= 0; e = pool_[static_cast<size_t>(e)].next) {
                uint32_t& target = pool_[static_cast<size_t>(e)].target;
                if (target < boundary) target = static_cast<uint32_t>(target - detector_shift);
            }
        }
        sets_.shift_maps(boundary, -detector_shift);
        return true;
    }

    // What is random without noise has to reach no detector.
    bool fixed(const Reached& r) const { return sets_.empty(r); }

    bool measure(int64_t qudit, bool x_basis) {
        Reached* a = sets_.maps.data() + 2 * qudit;
        Reached &random = a[x_basis ? 0 : 1];
        if (!fixed(random)) return false;
        random = {};
        const int64_t record = --measured_;
        if (record < 0) return false;
        int32_t& slot = head_[static_cast<size_t>(record) & (head_.size() - 1)];
        int32_t at = slot;
        if (at < 0) return true;
        slot = -1;
        --pending_;
        entries_.clear();
        for (; at >= 0; at = pool_[static_cast<size_t>(at)].next)
            entries_.emplace_back(pool_[static_cast<size_t>(at)].target, pool_[static_cast<size_t>(at)].coefficient);
        std::sort(entries_.begin(), entries_.end());
        size_t kept = 0;
        for (size_t i = 0; i < entries_.size();) {
            const uint32_t target = entries_[i].first;
            uint64_t sum = 0;
            for (; i < entries_.size() && entries_[i].first == target; ++i) sum = (sum + entries_[i].second) % d_;
            if (sum) entries_[kept++] = {target, static_cast<uint32_t>(sum)};
        }
        entries_.resize(kept);
        const Reached read = sets_.make(entries_);
        sets_.add(sets_.maps[static_cast<size_t>(2 * qudit + (x_basis ? 1 : 0))], read, false);
        return true;
    }

    bool reset(int64_t qudit) {
        Reached* a = sets_.maps.data() + 2 * qudit;
        if (!fixed(a[1])) return false;
        a[0] = a[1] = {};
        return true;
    }

    // A detector or observable: its records wait until the walk reaches them.
    bool read(int64_t row, const CoreKind& kind, int64_t target) {
        if (target < 0) return false;
        const int32_t* w = core_.words() + core_.start(row);
        const int64_t words = core_.end(row) - core_.start(row);
        const int64_t step = kind.shape == CoreShape::terms ? 2 : 1;
        for (int64_t i = 0; i < words; i += step)
            if (!wait(w[i], step == 2 ? static_cast<uint32_t>(w[i + 1]) : 1u, target)) return false;
        return true;
    }

    bool wait(int64_t lookback, uint32_t coefficient, int64_t target) {
        const int64_t record = measured_ + lookback;
        if (record < 0 || record >= measured_ || pool_.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            return false;
        if (static_cast<size_t>(-lookback) > head_.size()) widen(static_cast<size_t>(-lookback));
        int32_t& head = head_[static_cast<size_t>(record) & (head_.size() - 1)];
        pending_ += head < 0;
        pool_.push_back({head, static_cast<uint32_t>(target), coefficient});
        head = static_cast<int32_t>(pool_.size() - 1);
        return true;
    }

    // Makes the ring of waiting records hold `span` records back from here.
    void widen(size_t span) {
        size_t size = head_.size();
        while (size < span) size *= 2;
        std::vector<int32_t> wider(size, -1);
        for (int64_t back = 1; back <= static_cast<int64_t>(head_.size()); ++back) {
            const int64_t record = measured_ - back;
            wider[static_cast<size_t>(record) & (size - 1)] = head_[static_cast<size_t>(record) & (head_.size() - 1)];
        }
        head_.swap(wider);
    }

    bool sum(int64_t row, const CoreKind& kind, int64_t target) {
        if (kind.shape == CoreShape::records || kind.shape == CoreShape::terms) return read(row, kind, target);
        const auto text = texts.find(kind.slot);
        if (text == texts.end() || target < 0 || text->second.needed > measured_) return false;
        for (const auto& [lookback, coefficient] : text->second.terms)
            if (!wait(lookback, coefficient, target)) return false;
        return true;
    }

    void noise(int64_t q0, int64_t q1, int64_t code, double p, double pi, int64_t table = -1) {
        // The probes go in from the last to the first, since `write` turns their order around.
        for (int64_t k = probe_count[static_cast<size_t>(code)]; k-- > 0;) {
            const int64_t q = probe_qudit[static_cast<size_t>(4 * code + k)] ? q1 : q0;
            sets_.probes.push_back(sets_.maps[static_cast<size_t>(2 * q + probe_kind[static_cast<size_t>(4 * code + k)])]);
        }
        table_of.push_back(table);
        any_table = any_table || table >= 0;
        gates.codes.push_back(code);
        gates.q0.push_back(q0);
        gates.q1.push_back(q1);
        gates.prob.push_back(p);
        gates.pi.push_back(pi);
        ir.push_back(ir_);
    }

    // A noise gate with a table. False where Python has no rows for it.
    bool table_noise(const CoreKind& kind, int qudits, const int32_t* w, int64_t words) {
        const auto found = tables.find(2 * int64_t{kind.slot} + qudits - 1);
        if (found == tables.end()) return false;
        for (int64_t i = words - qudits; i >= 0; i -= qudits) {
            --ir_;
            const int64_t q0 = w[i], q1 = qudits == 2 ? w[i + 1] : -1;
            for (auto it = found->second.rbegin(); it != found->second.rend(); ++it) noise(q0, q1, it->code, it->p, it->pi, it->table);
        }
        return true;
    }

    bool step(int64_t row) {
        const CoreKind& kind = core_.kind(row);
        const int32_t g = kind.gate;
        const int32_t* w = core_.words() + core_.start(row);
        const int64_t words = core_.end(row) - core_.start(row);
        if (g == 0) return true;        // the identity
        // A loop whose rounds are not alike is walked round by round. A circuit too large to write out has to end early.
        steps_ += 1 + words;
        if (steps_ > kMostSteps && !writable()) return false;
        if (g == kCoreTick) {
            --ir_;
            return true;
        }
        if (g == kCoreDetector || g == kCoreObservable) {
            --ir_;
            if (g == kCoreDetector) {
                det_slots.push_back(kind.slot);
                return sum(row, kind, --detectors_);
            }
            obs_slots.push_back(kind.slot);
            const int64_t index = --observables_;
            return index >= 0 && sum(row, kind, core_.totals().detectors + index);
        }
        if (g == kCoreN1 && kind.shape == CoreShape::one && kind.channel == 't') return table_noise(kind, 1, w, words);
        if (g == kCoreN2 && kind.shape == CoreShape::two && kind.channel == 't') return table_noise(kind, 2, w, words);
        if (kind.shape == CoreShape::one) {
            const bool both = g == kMeasureReset;
            int32_t code = 0;
            double pi = 0.0;
            if (g == kCoreN1) {
                if (kind.channel != 'd' && kind.channel != 'f' && kind.channel != 'p') return false;
                code = kind.channel == 'd' ? 0 : kind.channel == 'f' ? 1 : 2;
                if (!probability(kind.p, code == 0 ? 2 : 1, pi)) return false;
            }
            for (int64_t i = words; i-- > 0;) {
                const int64_t q = w[i];
                if (both) {
                    ir_ -= 2;
                    if (!reset(q) || !measure(q, false)) return false;
                    continue;
                }
                --ir_;
                Reached* a = sets_.maps.data() + 2 * q;
                switch (g) {
                    case 1: case 2: case 3: case 4: break;      // a Pauli moves no error
                    case 5: std::swap(a[0], a[1]), sets_.negate(a[1]); break;
                    case 6: std::swap(a[0], a[1]), sets_.negate(a[0]); break;
                    case 7: sets_.add(a[0], a[1], false); break;
                    case 8: sets_.add(a[0], a[1], true); break;
                    case kCoreMul: sets_.scale(a[0], kind.factor), sets_.scale(a[1], kind.inverse); break;
                    case kCoreM: if (!measure(q, false)) return false; break;
                    case kCoreMX: if (!measure(q, true)) return false; break;
                    case kCoreReset: if (!reset(q)) return false; break;
                    case kCoreN1: noise(q, -1, code, kind.p, pi); break;
                    default: return false;
                }
            }
            return true;
        }
        if (kind.shape == CoreShape::two) {
            double pi = 0.0;
            if (g == kCoreN2) {
                if (!probability(kind.p, 4, pi)) return false;
            } else if (g < kCoreCnot || g > kCoreSwap) {
                return false;
            }
            for (int64_t i = words - 2; i >= 0; i -= 2) {
                --ir_;
                Reached *a = sets_.maps.data() + 2 * int64_t{w[i]}, *b = sets_.maps.data() + 2 * int64_t{w[i + 1]};
                switch (g) {
                    case 9: sets_.add(a[0], b[0], false), sets_.add(b[1], a[1], true); break;
                    case 10: sets_.add(a[0], b[0], true), sets_.add(b[1], a[1], false); break;
                    case 11: sets_.add(a[0], b[1], false), sets_.add(b[0], a[1], false); break;
                    case 12: sets_.add(a[0], b[1], true), sets_.add(b[0], a[1], true); break;
                    case kCoreSwap: std::swap(a[0], b[0]), std::swap(a[1], b[1]); break;
                    default: noise(w[i], w[i + 1], 3, kind.p, pi); break;
                }
            }
            return true;
        }
        return false;
    }

    // pi of sdim.dem._noise_rows for a channel of `rank` generators, false where that raises.
    bool probability(double p, int rank, double& pi) const {
        double power = 1.0;
        for (int i = 0; i < rank; ++i) power *= static_cast<double>(d_);
        const double den = 1.0 - 1.0 / power;
        pi = p / den;
        if (!(pi <= 1.0 + 1e-12)) return false;
        pi = std::min(pi, 1.0);
        return true;
    }

    struct Waiting {
        int32_t next;
        uint32_t target, coefficient;
    };

    const CircuitCore& core_;
    uint64_t d_;
    Sets sets_;
    std::vector<int32_t> head_;                 // by record mod its size, the last entry of `pool_` that reads it, -1 without
    int64_t pending_ = 0;                       // records that wait
    int64_t steps_ = 0;                         // rows and their words that the walk has gone to
    std::vector<Waiting> pool_;
    std::vector<std::pair<uint32_t, uint32_t>> entries_;
    int64_t ir_ = 0, measured_ = 0, detectors_ = 0, observables_ = 0;
};

// The label of each detector or observable: that of its params, "" without one. None for a label that isn't a str.
nb::object labels(const std::vector<int32_t>& slots, nb::list objects) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(slots.size()));
    if (list == nullptr) throw nb::python_error();
    nb::object out = nb::steal(list);
    const nb::str key("label"), none("");
    for (size_t i = 0; i < slots.size(); ++i) {
        nb::object label = nb::borrow<nb::object>(none);
        if (slots[i] >= 0) {
            if (slots[i] >= static_cast<int64_t>(objects.size())) return nb::none();
            nb::object params = objects[static_cast<size_t>(slots[i])];
            if (!PyDict_CheckExact(params.ptr())) return nb::none();
            if (PyObject* found = PyDict_GetItemWithError(params.ptr(), key.ptr()); found != nullptr) {
                if (PyUnicode_CheckExact(found))
                    label = nb::borrow<nb::object>(found);
                else if (found != Py_None)
                    return nb::none();
            } else if (PyErr_Occurred()) {
                throw nb::python_error();
            }
        }
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), label.release().ptr());
    }
    return out;
}

}  // namespace

// The texts of the detectors and observables that have no words, as `resolve` reads their params.
void read_texts(const CircuitCore& core, nb::list objects, nb::handle resolve, Walk& walk) {
    for (const CoreKind& kind : core.kinds()) {
        if ((kind.gate != kCoreDetector && kind.gate != kCoreObservable) || kind.shape != CoreShape::none || kind.slot < 0 ||
            kind.slot >= static_cast<int64_t>(objects.size()) || walk.texts.count(kind.slot))
            continue;
        nb::object found = resolve(objects[static_cast<size_t>(kind.slot)]);
        if (found.is_none()) continue;      // the walk gives up if it meets this one
        const nb::tuple parts = nb::cast<nb::tuple>(found);
        Walk::Text text;
        text.needed = nb::cast<int64_t>(parts[0]);
        for (nb::handle term : nb::cast<nb::tuple>(parts[1])) {
            const nb::tuple pair = nb::cast<nb::tuple>(term);
            text.terms.emplace_back(nb::cast<int32_t>(pair[0]), nb::cast<uint32_t>(pair[1]));
        }
        walk.texts.emplace(kind.slot, std::move(text));
    }
}

namespace {

// The blocks as (passes, detectors in a pass, noise gates walked in a pass, inner blocks), in the order of the circuit.
nb::tuple block_tuple(const std::vector<Block>& blocks) {
    nb::list out;
    for (auto block = blocks.rbegin(); block != blocks.rend(); ++block)
        out.append(nb::make_tuple(block->copies + 1, -block->det_shift, block->end - block->first, block_tuple(block->inner)));
    return nb::tuple(out);
}

}  // namespace

// The walk of one circuit object, folded as it was walked.
struct CoreErrorWalk {
    std::shared_ptr<const CircuitCore> core;
    Walk walk;
    explicit CoreErrorWalk(std::shared_ptr<const CircuitCore> held) : core(std::move(held)), walk(*core) {}

    // (detectors, observables, detector labels, observable labels, columns, any_table), or None.
    nb::object columns(nb::list objects, nb::handle class_names, bool merge) const {
        Walk::Written out;
        if (!walk.writable()) return nb::none();
        {
            nb::gil_scoped_release released;
            out = walk.write();
        }
        nb::object det = labels(out.det_slots, objects), obs = labels(out.obs_slots, objects);
        if (det.is_none() || obs.is_none()) return nb::none();
        nb::object made;
        if (walk.any_table) {
            // The arguments of sdim.dem._Compiled, for the mechanisms to be made as for any circuit with tables.
            const auto array = [](auto&& values) { return numpy_array<int64_t>(std::move(values)); };
            made = nb::make_tuple(array(std::move(out.ir)), array(std::move(out.gates.codes)), array(std::move(out.gates.q0)),
                                  array(std::move(out.gates.q1)), numpy_array<double>(std::move(out.gates.prob)),
                                  numpy_array<double>(std::move(out.gates.pi)), array(std::move(out.table_of)),
                                  array(std::move(out.probe_start)), array(std::move(out.ptr)), array(std::move(out.tgt)),
                                  array(std::move(out.val)));
        } else {
            made = model_columns_of_rows(out.gates, span(out.ir), class_names.ptr(), core->dimension(), merge,
                                         span(out.probe_start), span(out.ptr), span(out.tgt), span(out.val));
            if (made.is_none()) return made;
        }
        return nb::make_tuple(core->totals().detectors, core->totals().observables, det, obs, made, walk.any_table);
    }
};

nb::object core_error_walk(std::shared_ptr<const CircuitCore> core, nb::list objects, nb::handle resolve, nb::list table_rows,
                           DemInt64 probe_count, DemInt64 probe_qudit, DemInt64 probe_kind, bool fold) {
    const size_t codes = probe_count.shape(0);
    if (codes < 4 || probe_qudit.shape(0) != 4 * codes || probe_kind.shape(0) != 4 * codes) return nb::none();
    auto held = std::make_unique<CoreErrorWalk>(std::move(core));
    Walk& walk = held->walk;
    walk.fold = fold;
    walk.probe_count.assign(probe_count.data(), probe_count.data() + codes);
    walk.probe_qudit.assign(probe_qudit.data(), probe_qudit.data() + 4 * codes);
    walk.probe_kind.assign(probe_kind.data(), probe_kind.data() + 4 * codes);
    read_texts(*held->core, objects, resolve, walk);
    for (nb::handle entry : table_rows) {
        const nb::tuple parts = nb::cast<nb::tuple>(entry);
        std::vector<Walk::Row>& rows = walk.tables[2 * nb::cast<int64_t>(parts[0]) + nb::cast<int64_t>(parts[1]) - 1];
        for (nb::handle each : nb::cast<nb::list>(parts[2])) {
            const nb::tuple row = nb::cast<nb::tuple>(each);
            Walk::Row made{nb::cast<int32_t>(row[0]), nb::cast<double>(row[1]), nb::cast<double>(row[2]), nb::cast<int32_t>(row[3])};
            if (made.code < 0 || made.code >= static_cast<int64_t>(codes)) return nb::none();
            rows.push_back(made);
        }
    }
    {
        nb::gil_scoped_release released;
        if (!walk.run()) return nb::none();
        walk.finish();
    }
    return nb::cast(std::move(held));
}

void bind_core_errors(nb::module_& m) {
    nb::class_<CoreErrorWalk>(m, "_CoreErrorWalk")
        .def("columns", &CoreErrorWalk::columns)
        .def("walked", [](const CoreErrorWalk& self) { return self.walk.gates.codes.size(); })
        .def("blocks", [](const CoreErrorWalk& self) { return block_tuple(self.walk.blocks); })
        .def("nbytes", [](const CoreErrorWalk& self) { return self.walk.bytes(); });
}

}  // namespace sdim_native
