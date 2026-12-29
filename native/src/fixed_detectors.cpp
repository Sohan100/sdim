// Whether the detectors and observables of a circuit object have fixed values without noise. `python -m sdim detect` refuses a circuit
// where they don't, and this answers without making its error model. Private.
#include "compile.hpp"
#include "core_engines.hpp"
#include "long_run.hpp"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I32 = std::int32_t;
using I64 = std::int64_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr I64 kMostListed = I64{1} << 22;       // runs, which take 32 bytes each

// Walks back through the gates with the Pauli of each target, a detector or observable, as `_backwards` of sdim._time_reverse does.
// A target is random if its Pauli doesn't commute with a measurement or a RESET, or with the Z of a qudit at the start.
class FixedTargets {
public:
    explicit FixedTargets(const CircuitCore& core)
        : core_(core), q_(static_cast<U64>(core.dimension())), at_(static_cast<std::size_t>(core.qudits())),
          last_(static_cast<std::size_t>(core.qudits()), 0),
          first_(static_cast<std::size_t>(core.totals().measured), -1), record_(core.totals().measured),
          target_(core.totals().detectors + core.totals().observables) {}

    // False too if the walk can't tell.
    bool run() {
        if (target_ >= I64{1} << 31) return false;
        CoreRuns list;
        if (!list_runs(core_, CoreList::frames, kMostListed, list)) return false;
        for (std::size_t i = list.runs.size(); i-- > 0;) {
            if (!back(list.runs[i])) return false;
        }
        return std::all_of(at_.begin(), at_.end(), [](const Row& row) { return none(row, false); });
    }

private:
    struct Entry {
        U32 target, x, z;
    };
    using Row = std::vector<Entry>;     // from the last target to the first, so the walk back adds at the end
    struct Term {
        I64 next;
        U32 target, factor;
    };

    static bool none(const Row& row, bool z) {
        return std::none_of(row.begin(), row.end(), [z](const Entry& e) { return (z ? e.z : e.x) != 0; });
    }
    U64 minus(U64 v) const { return v ? q_ - v : 0; }

    // Adds a part of each entry of `from`, with a sign, to a part of `to`.
    void add(Row& to, const Row& from, bool from_z, bool to_z, bool negative) {
        added_.clear();
        for (const Entry& e : from) {
            const U64 part = from_z ? e.z : e.x;
            if (part == 0) continue;
            const U32 v = static_cast<U32>(negative ? q_ - part : part);
            added_.push_back({e.target, to_z ? 0 : v, to_z ? v : 0});
        }
        merge(to);
    }
    // Adds the entries of added_, which are in the order of a row. Entries of `to` before the first of them stay where they are.
    void merge(Row& to) {
        if (added_.empty()) return;
        if (to.empty()) {
            to = added_;
            return;
        }
        std::size_t kept = to.size();
        while (kept > 0 && to[kept - 1].target <= added_.front().target) --kept;
        merged_.clear();
        std::size_t i = kept, k = 0;
        while (i < to.size() && k < added_.size()) {
            if (to[i].target > added_[k].target) {
                merged_.push_back(to[i++]);
            } else if (to[i].target < added_[k].target) {
                merged_.push_back(added_[k++]);
            } else {
                const Entry sum{to[i].target, static_cast<U32>((U64{to[i].x} + added_[k].x) % q_),
                                static_cast<U32>((U64{to[i].z} + added_[k].z) % q_)};
                if (sum.x || sum.z) merged_.push_back(sum);
                ++i;
                ++k;
            }
        }
        merged_.insert(merged_.end(), to.begin() + static_cast<std::ptrdiff_t>(i), to.end());
        merged_.insert(merged_.end(), added_.begin() + static_cast<std::ptrdiff_t>(k), added_.end());
        to.resize(kept);
        to.insert(to.end(), merged_.begin(), merged_.end());
    }

    // A record of Z, or of X, whose outcome is that of the inverse of X.
    bool measure(I32 qudit, bool of_x) {
        Row& row = at_[static_cast<std::size_t>(qudit)];
        // A measurement adds only terms of its own kind, so the next one of that kind on the qudit needs no look at the row.
        char& last = last_[static_cast<std::size_t>(qudit)];
        const char kind = of_x ? 'x' : 'z';
        if (last != kind && !none(row, of_x)) return false;
        last = kind;
        added_.clear();
        for (I64 t = first_[static_cast<std::size_t>(--record_)]; t >= 0; t = terms_[static_cast<std::size_t>(t)].next) {
            const Term& term = terms_[static_cast<std::size_t>(t)];     // the last one put in has the lowest target
            if (!added_.empty() && added_.back().target == term.target) {
                U32& part = of_x ? added_.back().x : added_.back().z;
                part = static_cast<U32>((U64{part} + (of_x ? minus(term.factor) : term.factor)) % q_);
                if (part == 0) added_.pop_back();
            } else {
                added_.push_back({term.target, of_x ? static_cast<U32>(minus(term.factor)) : 0, of_x ? 0 : term.factor});
            }
        }
        std::reverse(added_.begin(), added_.end());
        merge(row);
        return true;
    }
    bool reset(I32 qudit) {
        Row& row = at_[static_cast<std::size_t>(qudit)];
        if (!none(row, false)) return false;
        row.clear();
        return true;
    }

    bool take_sums(const CoreRun& run) {
        for (I64 row = run.row + run.count; row-- > run.row;) {
            --target_;
            const CoreShape shape = core_.kind(row).shape;
            const I32 *w = core_.words() + core_.start(row), *const end = core_.words() + core_.end(row);
            if (shape != CoreShape::records && shape != CoreShape::terms && w != end) return false;
            const I64 step = core_step(shape);
            for (; w != end; w += step) {
                const I64 record = record_ + *w;
                if (*w >= 0 || record < 0) return false;
                const U32 factor = step == 2 ? static_cast<U32>(w[1]) : 1;
                if (factor == 0) continue;
                I64& first = first_[static_cast<std::size_t>(record)];
                terms_.push_back({first, static_cast<U32>(target_), factor});
                first = static_cast<I64>(terms_.size()) - 1;
            }
        }
        return true;
    }

    bool back(const CoreRun& run) {
        const CoreKind& kind = core_.kinds()[static_cast<std::size_t>(run.kind)];
        if (run.gate == kCoreDetector || run.gate == kCoreObservable) return take_sums(run);
        // The error model refuses rates above full mixing, 1 - 1 / q or more, and checks tables.
        if (run.gate == kCoreN1 || run.gate == kCoreN2) return kind.channel != 't' && kind.p >= 0.0 && kind.p <= 0.5;
        const I64 step = core_step(kind.shape);
        for (I64 i = run.count; i-- > 0;) {
            if ((++steps_ & 4095) == 0) look_();
            const I32* const w = run.at + i * step;
            if (!gate(run.gate, kind, w[0], step == 2 ? w[1] : -1)) return false;
        }
        return true;
    }

    bool gate(I32 gate, const CoreKind& kind, I32 a, I32 b) {
        Row& here = at_[static_cast<std::size_t>(a)];
        if (gate > 4 && gate != kCoreM && gate != kCoreMX) {
            last_[static_cast<std::size_t>(a)] = 0;
            if (b >= 0) last_[static_cast<std::size_t>(b)] = 0;
        }
        switch (gate) {
            case 0: case 1: case 2: case 3: case 4: return true;
            case 5: case 6:
                for (Entry& e : here) {
                    const U32 x = e.x;
                    e.x = gate == 5 ? e.z : static_cast<U32>(minus(e.z));
                    e.z = gate == 5 ? static_cast<U32>(minus(x)) : x;
                }
                return true;
            case 7: case 8:
                for (Entry& e : here) e.z = static_cast<U32>((e.z + (gate == 7 ? minus(e.x) : U64{e.x})) % q_);
                return true;
            case 9: case 10: {
                Row& there = at_[static_cast<std::size_t>(b)];
                add(there, here, false, false, gate == 9);
                add(here, there, true, true, gate == 10);
                return true;
            }
            case 11: case 12: {
                Row& there = at_[static_cast<std::size_t>(b)];
                add(here, there, false, true, gate == 11);
                add(there, here, false, true, gate == 11);
                return true;
            }
            case kCoreSwap: std::swap(here, at_[static_cast<std::size_t>(b)]); return true;
            case kCoreMul:
                for (Entry& e : here) {
                    e.x = static_cast<U32>(U64{e.x} * kind.inverse % q_);
                    e.z = static_cast<U32>(U64{e.z} * kind.factor % q_);
                }
                return true;
            case kCoreM: case kCoreMX: return measure(a, gate == kCoreMX);
            case kCoreReset: return reset(a);
            case kMeasureReset: return reset(a) && measure(a, false);
            default: return false;
        }
    }

    const CircuitCore& core_;
    U64 q_;
    std::vector<Row> at_;       // of each qudit
    std::vector<char> last_;    // 'z' or 'x' if the gate before in the walk was such a measurement of the qudit, else 0
    std::vector<I64> first_;    // of the terms of each record
    std::vector<Term> terms_;
    Row added_, merged_;
    I64 record_, target_;       // the numbers of those after the place in the circuit
    U64 steps_ = 0;
    SignalLook look_;
};

}  // namespace

void bind_fixed_detectors(nb::module_& m) {
    // True if all detectors and observables of a circuit object at prime q that starts in |0> are sums of records with a fixed value
    // without noise, and no rate is near full mixing. False says nothing.
    m.def("has_fixed_detectors", [](nb::handle object) {
        const auto core = core_of(object);
        bool found = false;
        if (!core->in_loop()) without_gil([&] { found = FixedTargets(*core).run(); });
        return found;
    }, nb::arg("core"));
}

}  // namespace sdim_native
