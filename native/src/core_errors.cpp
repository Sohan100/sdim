// The error model of a circuit object (circuit_core.hpp), from one walk backwards over its rows. It gives the arrays of the
// model that sdim.dem makes (native/core-error-model.md). It never raises for a circuit: whatever it doesn't cover, errors
// included, gives None, and sdim.dem runs as before and words the error. Private.
#include "core_errors.hpp"

#include "circuit_store.hpp"
#include "dem_parts.hpp"
#include "error_explain.hpp"
#include "error_lines.hpp"
#include "regions.hpp"
#include "error_walk.hpp"
#include "signals.hpp"
#include "numpy_out.hpp"

#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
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

// The texts of the detectors and observables that have no words, as `resolve` reads their params. False where it can't read one,
// which the walk would give up at.
bool read_texts(const CircuitCore& core, nb::list objects, nb::handle resolve, Walk& walk) {
    for (const CoreKind& kind : core.kinds()) {
        if ((kind.gate != kCoreDetector && kind.gate != kCoreObservable) || kind.shape != CoreShape::none || kind.slot < 0 ||
            kind.slot >= static_cast<int64_t>(objects.size()) || walk.texts.count(kind.slot))
            continue;
        nb::object found = resolve(objects[static_cast<size_t>(kind.slot)]);
        if (found.is_none()) return false;
        const nb::tuple parts = nb::cast<nb::tuple>(found);
        Walk::Text text;
        text.needed = nb::cast<int64_t>(parts[0]);
        for (nb::handle term : nb::cast<nb::tuple>(parts[1])) {
            const nb::tuple pair = nb::cast<nb::tuple>(term);
            text.terms.emplace_back(nb::cast<int32_t>(pair[0]), nb::cast<uint32_t>(pair[1]));
        }
        walk.texts.emplace(kind.slot, std::move(text));
    }
    return true;
}

namespace {

// The blocks as (passes, detectors in a pass, noise gates walked in a pass, inner blocks), in the order of the circuit.
nb::tuple block_tuple(const std::vector<Block>& blocks) {
    nb::list out;
    for (auto block = blocks.rbegin(); block != blocks.rend(); ++block)
        out.append(nb::make_tuple(block->copies + 1, block->per_pass, block->end - block->first, block_tuple(block->inner)));
    return nb::tuple(out);
}

// Block::span of each block, in the order of the circuit.
nb::tuple span_tuple(const std::vector<Block>& blocks) {
    nb::list out;
    for (auto block = blocks.rbegin(); block != blocks.rend(); ++block) out.append(block->span);
    return nb::tuple(out);
}

}  // namespace

// The walk of one circuit object, folded as it was walked.
struct CoreErrorWalk {
    std::shared_ptr<const CircuitCore> core;
    Walk walk;
    explicit CoreErrorWalk(std::shared_ptr<const CircuitCore> held) : core(std::move(held)), walk(*core) { walk.borrow(); }
    ~CoreErrorWalk() { walk.give_back(); }
    CoreErrorWalk(const CoreErrorWalk&) = delete;
    CoreErrorWalk& operator=(const CoreErrorWalk&) = delete;

    // What a model is made of: the columns of a ModelStore, or with tables the arguments of sdim.dem._Compiled. None
    // where the arrays give none.
    nb::object made(Walk::Written& out, nb::handle class_names, bool merge) const {
        if (walk.any_table) {
            const auto array = [](auto&& values) { return numpy_array<int64_t>(std::move(values)); };
            return nb::make_tuple(array(std::move(out.ir)), array(std::move(out.gates.codes)), array(std::move(out.gates.q0)),
                                  array(std::move(out.gates.q1)), numpy_array<double>(std::move(out.gates.prob)),
                                  numpy_array<double>(std::move(out.gates.pi)), array(std::move(out.table_of)),
                                  array(std::move(out.probe_start)), array(std::move(out.ptr)), array(std::move(out.tgt)),
                                  array(std::move(out.val)));
        }
        return model_columns_of_rows(out.gates, span(out.ir), class_names.ptr(), core->dimension(), merge,
                                     span(out.probe_start), span(out.ptr), span(out.tgt), span(out.val));
    }

    // (detectors, observables, detector labels, observable labels, columns, any_table), or None where the model is too
    // large to write out. `block` >= 0 gives that block, in the order of the circuit, `passes` passes.
    nb::object columns(nb::list objects, nb::handle class_names, bool merge, int64_t block, int64_t passes) const {
        std::vector<int64_t> copies;
        for (const Block& each : walk.blocks) copies.push_back(each.copies);
        if (block >= 0) {
            if (block >= static_cast<int64_t>(copies.size()) || passes < 1 || passes > kMostOperations) return nb::none();
            copies[copies.size() - 1 - static_cast<size_t>(block)] = passes - 1;
        }
        const std::vector<Block> list = walk.with_copies(copies);
        const auto [detectors, operations] = walk.totals_with(list);
        if (operations > kMostOperations || detectors + core->totals().observables > kMostDetectors) return nb::none();
        ScratchLease<Walk::Written> lease;
        Walk::Written& out = *lease;
        out.clear();
        {
            nb::gil_scoped_release released;
            walk.write(list, out);
        }
        if (out.stopped) throw nb::python_error();
        nb::object det = labels(out.det_slots, objects), obs = labels(out.obs_slots, objects);
        if (det.is_none() || obs.is_none()) return nb::none();
        nb::object columns = made(out, class_names, merge);
        if (columns.is_none()) return columns;
        return nb::make_tuple(detectors, core->totals().observables, det, obs, columns, walk.any_table);
    }

    // The two lists of labels of `columns`, or None where it gives None for them.
    nb::object label_lists(nb::list objects) const {
        Walk::Written out;
        walk.label_slots(walk.blocks, out);
        nb::object det = labels(out.det_slots, objects), obs = labels(out.obs_slots, objects);
        if (det.is_none() || obs.is_none()) return nb::none();
        return nb::make_tuple(det, obs);
    }

    // (detectors, observables, detectors written out, blocks, sections, any_table), or None. A block is (count, shift of
    // the detectors in a pass), a section (shift of its detectors, columns).
    nb::object sections(nb::handle class_names) const {
        LineSections out;
        bool found = false;
        {
            nb::gil_scoped_release released;
            found = line_sections(walk, static_cast<uint64_t>(core->dimension()), out);
        }
        if (out.stopped) throw nb::python_error();
        if (!found) return nb::none();
        nb::list blocks, parts;
        for (const LineSections::Repeated& block : out.blocks) blocks.append(nb::make_tuple(block.count, block.per_pass));
        for (LineSections::Section& section : out.sections) {
            nb::object columns = made(section.gates, class_names, true);
            if (columns.is_none()) return columns;
            parts.append(nb::make_tuple(section.shift, columns));
        }
        return nb::make_tuple(core->totals().detectors, core->totals().observables, out.detectors, blocks, parts,
                              walk.any_table);
    }
};

nb::object core_error_walk(std::shared_ptr<const CircuitCore> core, nb::list objects, nb::handle resolve, nb::list table_rows,
                           DemInt64 probe_count, DemInt64 probe_qudit, DemInt64 probe_kind, bool fold,
                          uint32_t uncompared) {
    const size_t codes = probe_count.shape(0);
    if (codes < 4 || probe_qudit.shape(0) != 4 * codes || probe_kind.shape(0) != 4 * codes) return nb::none();
    auto held = std::make_unique<CoreErrorWalk>(std::move(core));
    Walk& walk = held->walk;
    walk.fold = fold;
    walk.uncompared = uncompared;
    walk.probe_count.assign(probe_count.data(), probe_count.data() + codes);
    walk.probe_qudit.assign(probe_qudit.data(), probe_qudit.data() + 4 * codes);
    walk.probe_kind.assign(probe_kind.data(), probe_kind.data() + 4 * codes);
    if (!read_texts(*held->core, objects, resolve, walk)) return nb::none();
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

// (the most rounds that a loop has, the rows with all loops written out) of the packed rows of a store, up to 2^60.
nb::tuple loop_totals(nb::bytearray packed) {
    constexpr int64_t kMost = int64_t{1} << 60;
    const char* bytes = packed.c_str();
    const auto count = static_cast<int64_t>(packed.size() / sizeof(StoreRow));
    int64_t most = 0, total = 0, times = 1;
    std::vector<std::pair<int64_t, int64_t>> open;      // the row behind a loop, and `times` there
    for (int64_t at = 0; at < count; ++at) {
        for (; !open.empty() && at >= open.back().first; open.pop_back()) times = open.back().second;
        StoreRow row;
        std::memcpy(&row, bytes + at * static_cast<int64_t>(sizeof(StoreRow)), sizeof(StoreRow));
        if (row.gate != kLoopGate) {
            total = std::min(kMost, total + times);
            continue;
        }
        open.emplace_back(at + 1 + row.body, times);
        const int64_t rounds = std::clamp(row.param, int64_t{0}, kMost);
        most = std::max(most, rounds);
        times = rounds > 0 && times > kMost / rounds ? kMost : times * rounds;
    }
    return nb::make_tuple(most, total);
}

void bind_core_errors(nb::module_& m) {
    m.def("loop_totals", loop_totals);
    nb::class_<CoreErrorWalk>(m, "_CoreErrorWalk")
        .def("columns", &CoreErrorWalk::columns)
        .def("labels", &CoreErrorWalk::label_lists)
        .def("error_index", [](const CoreErrorWalk& self, nb::list tables) { return error_index(self.core, self.walk, tables); })
        .def("sections", &CoreErrorWalk::sections)
        .def("walked", [](const CoreErrorWalk& self) { return self.walk.gates.codes.size(); })
        .def("blocks", [](const CoreErrorWalk& self) { return block_tuple(self.walk.blocks); })
        .def("spans", [](const CoreErrorWalk& self) { return span_tuple(self.walk.blocks); })
        .def("nbytes", [](const CoreErrorWalk& self) { return self.walk.bytes(); })
        .def("search_cost", [](const CoreErrorWalk& self) {
            const auto [compared, steps] = self.walk.search_cost();
            return nb::make_tuple(compared, steps);
        });
    bind_error_explain(m);
    bind_regions(m);
}

}  // namespace sdim_native
