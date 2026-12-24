// The error model of a circuit object (circuit_core.hpp), from one walk backwards over its rows. It gives the arrays of the
// model that sdim.dem makes (native/core-error-model.md). It never raises for a circuit: whatever it doesn't cover, errors
// included, gives None, and sdim.dem runs as before and words the error. Private.
#include "core_errors.hpp"

#include "dem_parts.hpp"
#include "error_explain.hpp"
#include "regions.hpp"
#include "error_walk.hpp"
#include "signals.hpp"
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

// The label of each detector or observable: that of its params, "" without one. None for a label that isn't a str.
nb::object labels(const std::vector<int32_t>& slots, nb::list objects) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(slots.size()));
    if (list == nullptr) throw nb::python_error();
    nb::object out = nb::steal(list);
    const nb::object key = nb::steal(PyUnicode_FromString("label")), none = nb::steal(PyUnicode_FromString(""));
    if (!key.is_valid() || !none.is_valid()) throw nb::python_error();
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
        if (out.stopped) throw nb::python_error();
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
    walk.interrupted = signalled;
    bool ran = false;
    {
        nb::gil_scoped_release released;
        ran = walk.run();
        if (ran) walk.finish();
    }
    if (walk.stopped) throw nb::python_error();
    if (!ran) return nb::none();
    return nb::cast(std::move(held));
}

void bind_core_errors(nb::module_& m) {
    nb::class_<CoreErrorWalk>(m, "_CoreErrorWalk")
        .def("columns", &CoreErrorWalk::columns)
        .def("error_index", [](const CoreErrorWalk& self, nb::list tables) { return error_index(self.core, self.walk, tables); })
        .def("walked", [](const CoreErrorWalk& self) { return self.walk.gates.codes.size(); })
        .def("blocks", [](const CoreErrorWalk& self) { return block_tuple(self.walk.blocks); })
        .def("nbytes", [](const CoreErrorWalk& self) { return self.walk.bytes(); })
        .def("search_cost", [](const CoreErrorWalk& self) {
            const auto [compared, steps] = self.walk.search_cost();
            return nb::make_tuple(compared, steps);
        });
    bind_error_explain(m);
    bind_regions(m);
}

}  // namespace sdim_native
