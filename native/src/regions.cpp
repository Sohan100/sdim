// The detecting regions of a circuit, for sdim._regions. The walk of error_walk.hpp keeps what an X and a Z at each TICK flip,
// with alike rounds of a loop once, and error_index.hpp lists the qudits at the TICKs by target. native/regions.md describes it.
#include "regions.hpp"
#include "signals.hpp"

#include "core_errors.hpp"
#include "error_index.hpp"
#include "slot_objects.hpp"

#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using namespace error_index_types;

struct Regions {
    std::unique_ptr<const ErrorIndex> index;
    I64 ticks = 0;
};

// The TICKs of the rows [first, end) over all rounds.
I64 count_ticks(const CircuitCore& core, I64 first, I64 end) {
    I64 out = 0;
    for (I64 row = first; row < end; ++row) {
        if (core.kind(row).shape == CoreShape::loop) {
            out += core.rounds(row) * count_ticks(core, row + 1, row + 1 + core.body(row));
            row += core.body(row);
        } else {
            out += core.kind(row).gate == kCoreTick;
        }
    }
    return out;
}

// Makes the {tick: Pauli} dicts of the targets.
class RegionMaker {
public:
    RegionMaker(nb::object owner, const Regions& regions, nb::handle pauli)
        : owner_(std::move(owner)), index_(*regions.index), class_(nb::borrow(pauli)),
          pauli_(pauli, {"dimension", "factors", "phase"}), nothing_(made(PyTuple_New(0))),
          dimension_(number(static_cast<I64>(index_.d))), zero_(number(0)) {}

    // The region of a target at the TICKs in `ticks`, a set of ints, or at all of them if it's None.
    nb::object region(I64 target, nb::handle ticks) {
        places_.clear();
        find(target);
        const nb::object out = made(PyDict_New());
        for (size_t i = 0; i < places_.size();) {
            const I64 tick = places_[i].tick;
            size_t end = i;
            while (end < places_.size() && places_[end].tick == tick) ++end;
            const nb::object key = number(tick);
            const int asked = ticks.is_none() ? 1 : PySet_Contains(ticks.ptr(), key.ptr());
            check(asked >= 0);
            if (asked) {
                const nb::object factors = made(PyDict_New());
                for (; i < end; ++i)
                    check(PyDict_SetItem(factors.ptr(), qudit(places_[i].qudit).ptr(), pair(places_[i].a, places_[i].b).ptr()) == 0);
                const nb::object made = pauli_.make(nothing_.ptr(), {dimension_.ptr(), factors.ptr(), zero_.ptr()});
                check(PyDict_SetItem(out.ptr(), key.ptr(), made.ptr()) == 0);
            }
            i = end;
        }
        return out;
    }

private:
    struct Place {
        I64 tick;
        U32 qudit, a, b;
    };

    // Fills `places_` by rising TICK and qudit.
    void find(I64 target) {
        const auto d = static_cast<U32>(index_.d);
        free_.clear();
        spans_.clear();
        index_.gather(0, target, target >= index_.boundary, Span{nullptr, 0, 0, 0, 0, 0}, free_, spans_);
        size_t work = 0;
        for (const Span& span : spans_) {
            const size_t from = places_.size();
            const auto stored = static_cast<U32>(target < index_.boundary ? target - span.det : target);
            I64 last = -1, tick = 0;
            for (size_t k = 0; k < span.count; ++k) {
                const Gate& gate = index_.gates[span.gates[k]];
                if (gate.number != last) last = gate.number, tick = index_.places.at(gate.number + span.number).tick;
                const auto begin = index_.targets.begin() + static_cast<std::ptrdiff_t>(gate.first);
                const auto end = index_.targets.begin() + static_cast<std::ptrdiff_t>(gate.end);
                const auto e = static_cast<size_t>(std::lower_bound(begin, end, stored) - index_.targets.begin());
                const U32 x = index_.coefs[4 * e], z = index_.coefs[4 * e + 1];
                places_.push_back({tick, static_cast<U32>(gate.q0), z ? d - z : 0, x});
            }
            // Once for each round of the blocks whose round doesn't matter. A round in front has smaller numbers.
            for (size_t j = span.free; j < span.free_end; ++j) {
                const size_t end = places_.size();
                const I64 number = index_.gates[span.gates[0]].number + span.number;
                const I64 shift = index_.places.at(number + free_[j].shift).tick - index_.places.at(number).tick;
                for (I64 t = 1; t < free_[j].times; ++t) {
                    if ((++work & 4095) == 0 && PyErr_CheckSignals() != 0) throw nb::python_error();
                    for (size_t l = from; l < end; ++l) {
                        Place more = places_[l];
                        more.tick += t * shift;
                        places_.push_back(more);
                    }
                }
            }
        }
        std::reverse(places_.begin(), places_.end());
        const auto before = [](const Place& p, const Place& r) { return std::tie(p.tick, p.qudit) < std::tie(r.tick, r.qudit); };
        if (!std::is_sorted(places_.begin(), places_.end(), before)) std::sort(places_.begin(), places_.end(), before);
    }

    // Each qudit and each pair of powers is one object for all Paulis.
    const nb::object& qudit(U32 k) {
        if (k >= qudits_.size()) qudits_.resize(k + 1);
        if (!qudits_[k].is_valid()) qudits_[k] = number(k);
        return qudits_[k];
    }

    const nb::object& pair(U32 a, U32 b) {
        const U64 code = a * index_.d + b;
        const auto found = pairs_.find(code);
        if (found != pairs_.end()) return found->second;
        if (pairs_.size() >= size_t{1} << 16) pairs_.clear();
        nb::object both = numbers(a, b);
        return pairs_.emplace(code, std::move(both)).first->second;
    }

    nb::object owner_;          // keeps `index_`
    const ErrorIndex& index_;
    nb::object class_;
    SlotClass<3> pauli_;
    nb::object nothing_, dimension_, zero_;
    std::vector<nb::object> qudits_;
    std::unordered_map<U64, nb::object> pairs_;
    std::vector<Place> places_;
    std::vector<Free> free_;
    std::vector<Span> spans_;
};

}  // namespace

nb::object detecting_regions(std::shared_ptr<const CircuitCore> core, nb::list objects, nb::handle resolve, nb::object chosen,
                             bool all_detectors, bool drop_random) {
    if (!ErrorIndex::fits(*core)) return nb::none();
    Walk walk(*core);
    walk.ticks = true;
    walk.drop_random = drop_random;
    walk.probe_count = {2};
    walk.probe_qudit = {0, 0, 0, 0};
    walk.probe_kind = {0, 1, 0, 0};
    if (!chosen.is_none()) {
        walk.some = true;
        walk.whole = all_detectors;
        for (nb::handle target : nb::cast<nb::list>(chosen)) walk.chosen.push_back(nb::cast<uint32_t>(target));
    }
    read_texts(*core, objects, resolve, walk);
    walk.interrupted = signalled;
    auto out = std::make_unique<Regions>();
    bool ran = false;
    {
        nb::gil_scoped_release released;
        ran = walk.run();
    }
    if (walk.stopped) throw nb::python_error();
    if (!ran) return nb::none();
    {
        nb::gil_scoped_release released;
        out->ticks = count_ticks(*core, 0, core->rows());
        out->index = std::make_unique<ErrorIndex>(std::move(core), walk);
    }
    return nb::cast(std::move(out));
}

void bind_regions(nb::module_& m) {
    nb::class_<Regions>(m, "_Regions")
        .def_ro("ticks", &Regions::ticks)
        .def_prop_ro("places", [](const Regions& self) { return self.index->gates.size(); })
        .def("maker", [](nb::handle_t<Regions> self, nb::handle pauli) {
            return std::make_unique<RegionMaker>(nb::borrow(self), nb::cast<const Regions&>(self), pauli);
        });
    nb::class_<RegionMaker>(m, "_RegionMaker").def("region", &RegionMaker::region, nb::arg("target"), nb::arg("ticks").none());
}

}  // namespace sdim_native
