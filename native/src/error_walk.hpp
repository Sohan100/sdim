// The walk backwards over a circuit object (circuit_core.hpp) that gives each noise gate the detectors and observables that its
// errors flip, with alike rounds of a loop walked once (native/core-error-model.md). Private.
#pragma once

#include "circuit_core.hpp"
#include "dem_parts.hpp"
#include "scratch_lease.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sdim_native {

using std::int32_t;
using std::int64_t;
using std::uint32_t;
using std::uint64_t;

// A model is written out up to these many operations, with the rounds of all loops, and detectors. The folded walk takes far
// more, but it then goes to at most kMostSteps rows and words itself
// and makes at most kMostEntries entries of sets.
inline constexpr int64_t kMostOperations = int64_t{1} << 27, kMostDetectors = int64_t{1} << 25;
inline constexpr int64_t kMostSteps = int64_t{1} << 24, kMostEntries = int64_t{1} << 26;
inline constexpr int64_t kMostCounted = int64_t{1} << 60, kMostFolded = (int64_t{1} << 30) - 1;

// A multiple of a set of targets. Set 0 is empty.
struct Reached {
    uint32_t set = 0, scale = 1;
};

// The arrays of the largest Sets that is gone, for a ScratchLease (scratch_lease.hpp).
struct SetArrays {
    std::vector<uint32_t> targets, coefs;
    void trim() { trim_vectors(kScratchBound, targets, coefs); }
};

// Sets of targets with coefficients mod q, each sorted by target. A set never changes once it is made, so qudits and noise
// gates share them, each with a factor. The sums are those of sdim.dem._backward_kernel.
class Sets {
public:
    explicit Sets(uint64_t d) : d_(d), ends_{0, 0} {}

    // Starts with the arrays that this thread kept, and gives them back for the next walk if they are larger than what it has.
    void borrow() {
        ScratchLease<SetArrays> kept;
        targets_.swap(kept->targets);
        coefs_.swap(kept->coefs);
        coefs_.resize(targets_.size());
    }
    void give_back() {
        ScratchLease<SetArrays> kept;
        if (targets_.size() <= kept->targets.size()) return;
        targets_.swap(kept->targets);
        coefs_.swap(kept->coefs);
    }

    // The roots: what `collect` keeps. The walk fills them.
    std::vector<Reached> maps;      // X and Z of each qudit
    std::vector<Reached> probes;    // of each noise gate, in the order of the walk
    // With `few` only the qudits in `used` have maps that are ever filled, and nothing goes over the others.
    std::vector<int32_t> used;
    bool few = false;

    size_t filled() const { return few ? 2 * used.size() : maps.size(); }
    const Reached& filled(size_t i) const { return maps[place(i)]; }

    size_t written() const { return written_; }
    bool empty(const Reached& r) const { return ends_[r.set] == ends_[r.set + 1]; }
    // The lowest target of a set that is not empty.
    uint32_t lowest(const Reached& r) const { return targets_[ends_[r.set]]; }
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
        written_ += entries.size();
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
        const size_t old = ends_.back();
        // Most factors are 1, and a division for each entry would take longer than the rest.
        const uint64_t d = d_, by_a = a.scale, by_b = b.scale;
        const auto as_is = [](uint32_t c) { return uint64_t{c}; };
        const size_t k = by_a == 1 && by_b == 1
                             ? merged(a, b, as_is, as_is)
                             : by_a == 1 ? merged(a, b, as_is, [=](uint32_t c) { return by_b * c % d; })
                                         : merged(a, b, [=](uint32_t c) { return by_a * c % d; }, [=](uint32_t c) { return by_b * c % d; });
        if (k == old) {
            a = {};
            return;
        }
        ends_.push_back(k);
        written_ += k - old;
        a = {static_cast<uint32_t>(ends_.size() - 2), 1};
    }

    // The entries of a set as they are, one target and coefficient after another.
    template <typename Each>
    void each(const Reached& r, Each&& f) const {
        const size_t end = ends_[r.set + 1];
        if (r.scale == 1) {
            for (size_t i = ends_[r.set]; i < end; ++i) f(targets_[i], coefs_[i]);
            return;
        }
        for (size_t i = ends_[r.set]; i < end; ++i) f(targets_[i], static_cast<uint32_t>(uint64_t{r.scale} * coefs_[i] % d_));
    }

    // Drops the maps and every set that no noise gate holds. With `keep` the room that is left over goes too, which takes a
    // copy.
    void trim(bool keep) {
        maps.clear();
        maps.shrink_to_fit();
        used.clear();
        used.shrink_to_fit();
        std::vector<uint32_t>().swap(spare_targets_);
        std::vector<uint32_t>().swap(spare_coefs_);
        std::vector<uint32_t> moved(ends_.size() - 1, 0);
        moved[0] = 1;
        for (const Reached& r : probes) moved[r.set] = 1;
        size_t made = 0, live = 0;
        for (size_t i = 0, from = 0; i < moved.size(); ++i) {
            const size_t end = ends_[i + 1], n = end - from;
            if (moved[i]) {
                if (live != from) {
                    std::copy_n(targets_.data() + from, n, targets_.data() + live);
                    std::copy_n(coefs_.data() + from, n, coefs_.data() + live);
                }
                moved[i] = static_cast<uint32_t>(made);
                live += n;
                ends_[++made] = live;
            }
            from = end;
        }
        ends_.resize(made + 1);
        for (Reached& r : probes) r.set = moved[r.set];
        if (!keep && targets_.size() <= 4 * (live + 1024)) return;
        probes.shrink_to_fit();
        ends_.shrink_to_fit();
        const auto end = static_cast<std::ptrdiff_t>(live);
        std::vector<uint32_t> targets(targets_.begin(), targets_.begin() + end), coefs(coefs_.begin(), coefs_.begin() + end);
        give_back();
        targets_.swap(targets);
        coefs_.swap(coefs);
    }

    size_t bytes() const {
        return probes.capacity() * sizeof(Reached) + (targets_.capacity() + coefs_.capacity()) * sizeof(uint32_t) +
               ends_.capacity() * sizeof(size_t);
    }

private:
    size_t place(size_t i) const { return few ? 2 * static_cast<size_t>(used[i / 2]) + i % 2 : i; }

    // Writes the sum of two sets behind the last one, their coefficients read through `of_a` and `of_b`, and gives its end.
    template <typename OfA, typename OfB>
    size_t merged(const Reached& a, const Reached& b, OfA&& of_a, OfB&& of_b) {
        const uint64_t d = d_;
        const size_t i1 = ends_[a.set + 1], j1 = ends_[b.set + 1];
        size_t i = ends_[a.set], j = ends_[b.set], k = ends_.back();
        uint32_t *t = targets_.data(), *c = coefs_.data();
        while (i < i1 && j < j1) {
            const uint32_t u = t[i], v = t[j];
            uint64_t value = 0;
            if (u <= v) value += of_a(c[i++]);
            if (v <= u) value += of_b(c[j++]);
            value -= value >= d ? d : 0;
            t[k] = std::min(u, v);
            c[k] = static_cast<uint32_t>(value);
            k += value != 0;
        }
        for (; i < i1; ++i, ++k) t[k] = t[i], c[k] = static_cast<uint32_t>(of_a(c[i]));
        for (; j < j1; ++j, ++k) t[k] = t[j], c[k] = static_cast<uint32_t>(of_b(c[j]));
        return k;
    }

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
        for (size_t i = 0; i < filled(); ++i) hold(filled(i));
        for (const Reached& r : probes) hold(r);
        hold(b);
        size_t live = 0;
        for (size_t i = 0; i < moved.size(); ++i) live += moved[i] ? ends_[i + 1] - ends_[i] : 0;
        // The arrays of the time before, so that a long walk doesn't take new memory each time.
        std::vector<uint32_t>&targets = spare_targets_, &coefs = spare_coefs_;
        targets.resize(std::max({size_t{1024}, 2 * (live + need), targets_.size()}));
        coefs.resize(targets.size());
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
        for (size_t i = 0; i < filled(); ++i) maps[place(i)].set = moved[maps[place(i)].set];
        for (Reached& r : probes) r.set = moved[r.set];
        b.set = moved[b.set];
    }

    size_t written_ = 0;                            // entries that have been made
    uint64_t d_;
    std::vector<size_t> ends_;                      // set i has the entries ends[i] .. ends[i + 1] - 1
    std::vector<uint32_t> targets_, coefs_, spare_targets_, spare_coefs_;
};

// The operations of the rows [first, end) that sdim counts in its IR, which leaves the identity out, with the rounds of all
// loops. False above kMostCounted.
inline bool count_operations(const CircuitCore& core, int64_t first, int64_t end, int64_t& out) {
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
// walk, come `copies` more times, each with `per_pass` detectors and `ops` operations fewer than the one before it: the walked
// pass is the last of them in the circuit. `span` says how many passes after its own a noise gate of a pass can reach with its
// detectors, 0 for a pass without detectors.
struct Block {
    size_t first = 0, end = 0, det_first = 0, det_end = 0;
    int64_t copies = 0, per_pass = 0, ops = 0, span = 0;
    std::vector<Block> inner;
    int64_t skipped() const;        // the detectors that the walk left out here, those of the inner blocks included
};

// The detectors that the blocks of a list stand for and the walk did not go to.
inline int64_t skipped_by(const std::vector<Block>& list) {
    int64_t out = 0;
    for (const Block& block : list) out += block.skipped();
    return out;
}
inline int64_t Block::skipped() const { return copies * per_pass + skipped_by(inner); }

// The walk numbers detectors in 32 bits, downwards from here, and leaves out those of the rounds that it skips. Targets from
// here on are observables.
inline constexpr uint32_t kObservableTargets = uint32_t{1} << 30;

// The parts of a state that two passes have to share. A test leaves one out, to see that the walk needs it.
enum StatePart : uint32_t {
    kMapDetectors = 1, kMapObservables = 2, kMapCoefficients = 4,
    kRecordPlaces = 8, kRecordTargets = 16, kRecordCoefficients = 32,
};

// Loops of fewer rounds are walked round by round.
inline constexpr int64_t kFewestRounds = 8;

class Walk {
public:
    explicit Walk(const CircuitCore& core) : core_(core), d_(static_cast<uint64_t>(core.dimension())), sets_(d_) {}

    void borrow() { sets_.borrow(); }
    void give_back() { sets_.give_back(); }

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
    uint32_t uncompared = 0;                        // StatePart values that `state` leaves out; 0 outside of tests
    // What the search for alike rounds has read, and what the walk has done.
    std::pair<int64_t, int64_t> search_cost() const { return {compared_, steps_}; }
    // Asked now and then by the walk and `write`, which stop when it says yes. A walk that was stopped has `stopped` set.
    bool (*interrupted)() = nullptr;
    bool stopped = false;
    int64_t operations = 0;                         // that run, with the rounds of all loops

    // Whether the model is small enough to write out.
    bool writable() const {
        return operations <= kMostOperations && core_.totals().detectors + core_.totals().observables <= kMostDetectors;
    }

    // For detecting regions (regions.cpp). The qudits that something reaches at each TICK take the place of the noise gates, each
    // as one of code 0, whose unit errors are X and Z.
    bool ticks = false;
    bool drop_random = false;                       // leaves out what a random outcome reaches, where the walk gives up else
    // With `some` only the targets of `chosen`, in rising order, observables behind the detectors of the circuit. The walk
    // then numbers the detectors as the circuit does, those of skipped rounds included, and rounds are alike if none of the
    // detectors in them is chosen. With `whole` all detectors are chosen, and get the numbers that they have without `some`.
    bool some = false, whole = false;
    std::vector<uint32_t> chosen;

    bool run() {
        const CoreTotals& totals = core_.totals();
        if (totals.observables > kMostDetectors) return false;
        if (!count_operations(core_, 0, core_.rows(), ir_)) return false;
        operations = ir_;
        sets_.maps.assign(2 * static_cast<size_t>(core_.qudits()), Reached{});
        sets_.few = few_qudits(0, core_.rows(), core_.qudits() / 4, sets_.used);
        head_.assign(64, -1);
        measured_ = totals.measured;
        detectors_ = kMostFolded;
        if (still()) {
            if (totals.detectors > kMostFolded) return false;
            detectors_ = totals.detectors;
        }
        for (uint32_t& target : chosen)
            if (target >= totals.detectors) target = static_cast<uint32_t>(target - totals.detectors) + kObservableTargets;
        observables_ = totals.observables;
        if (!walk(0, core_.rows())) return false;
        // The Z of every qudit is random at the start.
        for (size_t m = 1; m < sets_.filled(); m += 2)
            if (!fixed(sets_.filled(m))) return false;
        return pending_ == 0;
    }

    // A noise gate of the written-out circuit: its number in the walk, what to add to the walk's detector numbers and
    // operation index, and where it lies: the top block and the pass of it in the order of the circuit, or block -1 and the
    // number of top blocks in front of it.
    struct Copy {
        size_t gate;
        int64_t det, ir;
        int32_t block, part;
    };

    // The noise gates and detectors with every block written out, in the order of the circuit.
    struct Written {
        NoiseRowInts gates;
        std::vector<int64_t> ir, table_of, probe_start, ptr, tgt, val;
        std::vector<int32_t> det_slots, obs_slots;
        bool stopped = false;       // by `interrupted`, and then the rest is not filled

        // For a ScratchLease (scratch_lease.hpp).
        void trim() {
            trim_vectors(kScratchBound, gates.codes, gates.q0, gates.q1, gates.gate, gates.prob, gates.pi, ir, table_of,
                         probe_start, ptr, tgt, val, det_slots, obs_slots);
        }
        void clear() {
            for (std::vector<int64_t>* each :
                 {&gates.codes, &gates.q0, &gates.q1, &gates.gate, &ir, &table_of, &probe_start, &ptr, &tgt, &val})
                each->clear();
            gates.prob.clear();
            gates.pi.clear();
            det_slots.clear();
            obs_slots.clear();
            stopped = false;
        }
    };

    // The blocks with `copies[i]` more passes of top block i, counted in the order of the walk, or as the walk left them.
    std::vector<Block> with_copies(const std::vector<int64_t>& copies) const {
        std::vector<Block> out = blocks;
        for (size_t i = 0; i < out.size() && i < copies.size(); ++i) out[i].copies = copies[i];
        return out;
    }

    // The detectors and operations of the circuit that the walk's blocks stand for, with those of `list`.
    std::pair<int64_t, int64_t> totals_with(const std::vector<Block>& list) const {
        int64_t det = core_.totals().detectors, ops = operations;
        for (size_t i = 0; i < list.size(); ++i) {
            det -= (blocks[i].copies - list[i].copies) * blocks[i].per_pass;
            ops -= (blocks[i].copies - list[i].copies) * blocks[i].ops;
        }
        return {det, ops};
    }

    // The noise gates of the circuit with the blocks `list`, in its order.
    std::vector<Copy> order(const std::vector<Block>& list) const {
        std::vector<Copy> out;
        // Gates that the walk went to before a block that has fewer passes now have so many operations fewer in front.
        int64_t fewer = 0;
        for (size_t i = 0; i < list.size(); ++i) fewer += (blocks[i].copies - list[i].copies) * blocks[i].ops;
        const int64_t first = static_cast<int64_t>(-detectors_);
        // In the order of the walk, which is that of the circuit backwards.
        size_t at = 0;
        int64_t det = first + skipped_by(list), ir = -fewer;
        const auto top = static_cast<int32_t>(list.size());
        for (size_t b = 0; b < list.size(); ++b) {
            const Block& block = list[b];
            for (; at < block.first; ++at) out.push_back({at, det, ir, -1, top - static_cast<int32_t>(b)});
            det -= block.skipped();
            for (int64_t i = 0; i <= block.copies; ++i)
                expand(block.inner, block.first, block.end, det + (block.copies - i) * block.per_pass, ir - i * block.ops,
                       [&](size_t g, int64_t d, int64_t op) {
                           out.push_back({g, d, op, top - 1 - static_cast<int32_t>(b),
                                          static_cast<int32_t>(block.copies - i)});
                       });
            ir += (blocks[b].copies - block.copies) * blocks[b].ops;
            at = block.end;
        }
        for (; at < gates.codes.size(); ++at) out.push_back({at, det, ir, -1, 0});
        std::reverse(out.begin(), out.end());
        return out;
    }

    // What to add to the walk's detector numbers at each gate of the walk, for the pass of its blocks that the walk went to.
    std::vector<int64_t> offsets() const {
        std::vector<int64_t> out(gates.codes.size());
        walked_offsets(blocks, 0, out.size(), -detectors_, out);
        return out;
    }

    // The probe range of each gate of the walk.
    std::vector<size_t> first_probes() const {
        std::vector<size_t> out(gates.codes.size() + 1, 0);
        for (size_t g = 0; g < gates.codes.size(); ++g)
            out[g + 1] = out[g] + static_cast<size_t>(probe_count[static_cast<size_t>(gates.codes[g])]);
        return out;
    }

    // Calls f(target, coefficient) for the response of the walk's probe p. A detector d is d + `det` then, and observable i
    // is `detectors` + i.
    template <typename F>
    void response(size_t p, int64_t det, int64_t detectors, F&& f) const {
        sets_.each(sets_.probes[p], [&](uint32_t target, uint32_t value) {
            f(target < kObservableTargets ? static_cast<int64_t>(target) + det
                                          : detectors + static_cast<int64_t>(target - kObservableTargets),
              value);
        });
    }

    // Appends the gate of `copy`, with the detectors numbered from `det0` and observable i as target `detectors` + i.
    void append(Written& out, const Copy& copy, const std::vector<size_t>& first_probe, int64_t det0, int64_t detectors) const {
        const size_t g = copy.gate;
        // The probes of a gate went in from its last to its first.
        for (size_t p = first_probe[g + 1]; p-- > first_probe[g];) {
            size_t at = out.tgt.size();
            out.tgt.resize(at + sets_.size(sets_.probes[p]));
            out.val.resize(out.tgt.size());
            response(p, copy.det - det0, detectors, [&](int64_t target, uint32_t value) {
                out.tgt[at] = target;
                out.val[at++] = value;
            });
            out.ptr.push_back(static_cast<int64_t>(out.tgt.size()));
        }
        out.probe_start.push_back(static_cast<int64_t>(out.ptr.size()) - 1);
        out.gates.gate.push_back(static_cast<int64_t>(out.gates.codes.size()));
        out.gates.codes.push_back(gates.codes[g]);
        out.gates.q0.push_back(gates.q0[g]);
        out.gates.q1.push_back(gates.q1[g]);
        out.gates.prob.push_back(gates.prob[g]);
        out.gates.pi.push_back(gates.pi[g]);
        out.ir.push_back(ir[g] + copy.ir);
        out.table_of.push_back(table_of[g]);
    }

    // Only the slots of the labels of what `write` gives. `out` is empty.
    void label_slots(const std::vector<Block>& list, Written& out) const {
        expand_labels(list, 0, det_slots.size(), out.det_slots);
        std::reverse(out.det_slots.begin(), out.det_slots.end());
        out.obs_slots.assign(obs_slots.rbegin(), obs_slots.rend());
    }

    void write(const std::vector<Block>& list, Written& out) const {
        label_slots(list, out);
        const std::vector<Copy> copies = order(list);
        const std::vector<size_t> first_probe = first_probes();
        const int64_t detectors = totals_with(list).first;
        out.probe_start.assign(1, 0);
        out.ptr.assign(1, 0);
        size_t entries = 0, done = 0;
        for (const Copy& copy : copies)
            for (size_t p = first_probe[copy.gate]; p < first_probe[copy.gate + 1]; ++p) entries += sets_.size(sets_.probes[p]);
        out.tgt.reserve(entries);
        out.val.reserve(entries);
        for (const Copy& copy : copies) {
            if (++done % (1 << 16) == 0 && interrupted != nullptr && interrupted()) {
                out.stopped = true;
                return;
            }
            append(out, copy, first_probe, 0, detectors);
        }
    }

    // The sets that `probes` of the noise gates name.
    const Sets& sets() const { return sets_; }

    // Lets go of what only the walk needed.
    void finish() {
        sets_.trim(!blocks.empty());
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
    // `offsets` for the gates of [first, end), with the numbers that `expand` gives the last pass of every block.
    static void walked_offsets(const std::vector<Block>& inside, size_t first, size_t end, int64_t det, std::vector<int64_t>& out) {
        size_t at = first;
        det += skipped_by(inside);
        for (const Block& block : inside) {
            for (; at < block.first; ++at) out[at] = det;
            det -= block.skipped();
            walked_offsets(block.inner, block.first, block.end, det + block.copies * block.per_pass, out);
            at = block.end;
        }
        for (; at < end; ++at) out[at] = det;
    }

    // Calls f(gate, detector offset, operation shift) for the noise gates of [first, end), blocks written out. `det` is the
    // offset of the gates that the walk went to after every block of the range.
    template <typename F>
    static void expand(const std::vector<Block>& inside, size_t first, size_t end, int64_t det, int64_t op, F&& f) {
        size_t at = first;
        det += skipped_by(inside);
        for (const Block& block : inside) {
            for (; at < block.first; ++at) f(at, det, op);
            det -= block.skipped();
            for (int64_t i = 0; i <= block.copies; ++i)
                expand(block.inner, block.first, block.end, det + (block.copies - i) * block.per_pass, op - i * block.ops, f);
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

    // Lists the qudits that the gates of the rows [first, end) name, where they can only be few of all.
    bool few_qudits(int64_t first, int64_t end, int64_t most, std::vector<int32_t>& out) const {
        const auto named = [&](int64_t row) {
            const CoreShape shape = core_.kind(row).shape;
            return shape == CoreShape::one || shape == CoreShape::two ? core_.end(row) - core_.start(row) : int64_t{0};
        };
        int64_t words = 0;
        for (int64_t row = first; row < end; ++row) words += named(row);
        if (words >= most) return false;
        for (int64_t row = first; row < end; ++row) {
            const int32_t* w = core_.words() + core_.start(row);
            out.insert(out.end(), w, w + named(row));
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return true;
    }

    // What the rounds of a loop can change: the maps of the qudits in `used` with `few`, else all. `others` says whether a
    // map that they don't change names a detector.
    struct Body {
        std::vector<int32_t> used;
        bool few = false, others = false;
    };

    Body body_of(int64_t first, int64_t end) const {
        Body out;
        out.few = few_qudits(first, end, static_cast<int64_t>(sets_.filled() / 2), out.used);
        if (!out.few || still()) return out;
        compared_ += static_cast<int64_t>(sets_.filled());
        auto next = out.used.begin();
        for (size_t i = 0; i < sets_.filled() && !out.others; i += 2) {
            const int32_t qudit = sets_.few ? sets_.used[i / 2] : static_cast<int32_t>(i / 2);
            if (next != out.used.end() && *next == qudit) {
                ++next;
                continue;
            }
            for (size_t k = i; k < i + 2; ++k) {
                const Reached& r = sets_.filled(k);
                out.others = out.others || (!sets_.empty(r) && sets_.lowest(r) < kObservableTargets);
            }
        }
        return out;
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
    bool state(const Body& body, std::vector<uint32_t>& out, bool same) const {
        const uint32_t boundary = kObservableTargets;
        const auto front = static_cast<uint32_t>(detectors_);
        size_t at = 0;
        bool equal = true;
        const auto put = [&](uint32_t value, uint32_t part = 0) {
            if (uncompared & part) value = 0;
            if (!same)
                out.push_back(value);
            else if (equal && (at >= out.size() || out[at] != value))
                equal = false;
            ++at;
        };
        const auto relative = [&](uint32_t target) {
            if (still()) return target;
            return target < boundary ? target - front : target;
        };
        if (!same) out.clear();
        // The other maps stay as they are, so their detectors are as far away as before only if there is no new detector.
        if (body.few) put(body.others ? front : 0, kMapDetectors);
        const size_t maps = body.few ? 2 * body.used.size() : sets_.filled();
        for (size_t i = 0; i < maps; ++i) {
            const Reached& r = body.few ? sets_.maps[2 * static_cast<size_t>(body.used[i / 2]) + i % 2] : sets_.filled(i);
            ++compared_;
            put(static_cast<uint32_t>(sets_.size(r)));
            if (!equal) return false;
            compared_ += static_cast<int64_t>(sets_.size(r));
            sets_.each(r, [&](uint32_t target, uint32_t value) {
                put(relative(target), target < boundary ? kMapDetectors : kMapObservables);
                put(value, kMapCoefficients);
            });
        }
        int64_t left = pending_;
        std::vector<std::pair<uint32_t, uint32_t>> entries;
        for (int64_t back = 1; left > 0 && equal; ++back) {
            ++compared_;
            int32_t e = head_[static_cast<size_t>(measured_ - back) & (head_.size() - 1)];
            if (e < 0) continue;
            --left;
            entries.clear();
            for (; e >= 0; e = pool_[static_cast<size_t>(e)].next)
                entries.emplace_back(relative(pool_[static_cast<size_t>(e)].target), pool_[static_cast<size_t>(e)].coefficient);
            compared_ += static_cast<int64_t>(entries.size());
            std::sort(entries.begin(), entries.end());
            put(static_cast<uint32_t>(back), kRecordPlaces);
            put(static_cast<uint32_t>(entries.size()));
            for (const auto& [target, coefficient] : entries) {
                put(target, kRecordTargets);
                put(coefficient, kRecordCoefficients);
            }
        }
        return equal && (!same || at == out.size());
    }

    void mark(const Body& body, Mark& m) {
        state(body, m.state, false);
        m.gate = gates.codes.size();
        m.label = det_slots.size();
        m.block = blocks.size();
        m.ir = ir_;
        m.measured = measured_;
        m.detectors = detectors_;
        m.pending = pending_;
    }

    // A comparison of states reads every map and every record back to the last one that waits, with their entries, after every
    // round. Where that is far more than the walk itself does, in rows and in entries of sets, the rounds are walked.
    bool worth_looking() const {
        const int64_t walked = steps_ + static_cast<int64_t>(sets_.written());
        return compared_ <= 8 * walked + 16 * static_cast<int64_t>(sets_.filled()) + 65536;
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
        bool look = fold && left >= kFewestRounds && shifts(first, end) && worth_looking();
        const Body named = look ? body_of(first, end) : Body{};
        if (look) mark(named, at);
        while (left > 0) {
            if (!walk(first, end)) return false;
            --left;
            if (!go_on()) return false;
            if (!look || left == 0) continue;
            ++since;
            if (!worth_looking()) {
                look = false;
                continue;
            }
            int64_t times = left / since;
            if (at.pending == pending_ && (!still() || (times = passes(at, times)) > 0) && state(named, at.state, true)) {
                if (times > 0 && !skip(at, times)) return false;
                left -= times * since;
                look = still() && left >= kFewestRounds;       // rounds after a chosen detector can be alike again
                if (look) mark(named, at);
                power = 1;
                since = 0;
            } else if (since == power) {
                mark(named, at);
                power *= 2;
                since = 0;
                look = power < left;
            }
        }
        return true;
    }

    bool still() const { return some && !whole; }
    bool wanted(int64_t target) const {
        if (!some || (whole && target < kObservableTargets)) return true;
        return std::binary_search(chosen.begin(), chosen.end(), static_cast<uint32_t>(target));
    }

    // How many more times, at most `times`, the rounds since `from` can come without a chosen detector. 0 if they have one.
    int64_t passes(const Mark& from, int64_t times) const {
        const int64_t detectors = from.detectors - detectors_;
        const auto next = std::lower_bound(chosen.begin(), chosen.end(), static_cast<uint32_t>(detectors_));
        if (next != chosen.end() && *next < from.detectors) return 0;
        if (next == chosen.begin() || !detectors) return times;
        return std::min(times, (detectors_ - 1 - int64_t{*std::prev(next)}) / detectors);
    }

    // One more than the distance from here to the farthest detector that the state names, or 0 where it names none.
    int64_t farthest() const {
        int64_t out = 0;
        const auto see = [&](uint32_t target) {
            if (target < kObservableTargets) out = std::max(out, static_cast<int64_t>(target) - detectors_ + 1);
        };
        for (size_t i = 0; i < sets_.filled(); ++i) sets_.each(sets_.filled(i), [&](uint32_t target, uint32_t) { see(target); });
        int64_t left = pending_;
        for (int64_t back = 1; left > 0; ++back) {
            int32_t e = head_[static_cast<size_t>(measured_ - back) & (head_.size() - 1)];
            if (e < 0) continue;
            --left;
            for (; e >= 0; e = pool_[static_cast<size_t>(e)].next) see(pool_[static_cast<size_t>(e)].target);
        }
        return out;
    }

    // The rounds since `from` come `times` more.
    bool skip(const Mark& from, int64_t times) {
        const int64_t walked_detectors = from.detectors - detectors_, records = from.measured - measured_, operations = from.ir - ir_;
        Block block;
        block.first = from.gate;
        block.end = gates.codes.size();
        block.det_first = from.label;
        block.det_end = det_slots.size();
        block.copies = times;
        block.ops = operations;
        block.inner.assign(std::make_move_iterator(blocks.begin() + static_cast<std::ptrdiff_t>(from.block)),
                           std::make_move_iterator(blocks.end()));
        blocks.resize(from.block);
        block.per_pass = still() ? 0 : walked_detectors + skipped_by(block.inner);
        if (block.per_pass && times > (kMostCounted - 1) / block.per_pass) return false;
        if (block.per_pass) block.span = (farthest() + block.per_pass - 1) / block.per_pass;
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
        const int64_t record_shift = times * records;
        measured_ -= record_shift;
        if (still()) detectors_ -= times * walked_detectors;
        ir_ -= times * operations;
        if (measured_ < 0 || detectors_ < 0) return false;
        for (const auto& [record, head] : waiting) {
            if (record - record_shift < 0) return false;        // a detector that names a record before the circuit
            head_[static_cast<size_t>(record - record_shift) & (head_.size() - 1)] = head;
        }
        return true;
    }

    // What is random without noise has to reach no detector.
    bool fixed(const Reached& r) const { return drop_random || sets_.empty(r); }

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
        // The ring of waiting records is as long as the farthest lookback. A circuit too large to write out has a short one.
        if (-lookback > kMostSteps && !writable()) return false;
        const int64_t record = measured_ + lookback;
        if (record >= 0 && record < measured_ && !wanted(target)) return true;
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

    // What reaches each qudit at a TICK.
    void keep_tick() {
        for (int64_t q = core_.qudits(); q-- > 0;) {
            const size_t at = static_cast<size_t>(2 * q);
            if (!sets_.empty(sets_.maps[at]) || !sets_.empty(sets_.maps[at + 1])) noise(q, -1, 0, 0.0, 0.0);
        }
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

    // Asks `interrupted` once in every so much work, which takes a few milliseconds. False once it has said yes.
    bool go_on() {
        const int64_t work = steps_ + compared_ + static_cast<int64_t>(sets_.written());
        if (work < next_poll_ || interrupted == nullptr) return !stopped;
        next_poll_ = work + (int64_t{1} << 20);
        stopped = stopped || interrupted();
        return !stopped;
    }

    bool step(int64_t row) {
        const CoreKind& kind = core_.kind(row);
        const int32_t g = kind.gate;
        const int32_t* w = core_.words() + core_.start(row);
        const int64_t words = core_.end(row) - core_.start(row);
        if (g == 0) return true;        // the identity
        // A loop whose rounds are not alike is walked round by round. A circuit too large to write out has to end early.
        steps_ += 1 + words;
        // and its sets may grow with every round, to the square of the rounds.
        if ((steps_ > kMostSteps || static_cast<int64_t>(sets_.written()) > kMostEntries) && !writable()) return false;
        if (!go_on()) return false;
        if (g == kCoreTick) {
            --ir_;
            if (ticks) keep_tick();
            return true;
        }
        if (ticks && (g == kCoreN1 || g == kCoreN2)) {
            ir_ -= words / core_step(kind.shape);
            return true;
        }
        if (g == kCoreDetector || g == kCoreObservable) {
            --ir_;
            if (g == kCoreDetector) {
                det_slots.push_back(kind.slot);
                return detectors_ > 0 && sum(row, kind, --detectors_);
            }
            obs_slots.push_back(kind.slot);
            const int64_t index = --observables_;
            return index >= 0 && sum(row, kind, kObservableTargets + index);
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
    int64_t next_poll_ = 0;                     // the work at which `go_on` asks again
    int64_t steps_ = 0;                         // rows and their words that the walk has gone to
    mutable int64_t compared_ = 0;              // maps, records and their entries that `state` has gone to
    std::vector<Waiting> pool_;
    std::vector<std::pair<uint32_t, uint32_t>> entries_;
    int64_t ir_ = 0, measured_ = 0, detectors_ = 0, observables_ = 0;
};

}  // namespace sdim_native
