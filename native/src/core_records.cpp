// The records of a circuit object: record_plan.hpp from the object to the two samplers, without arrays of Python. Private.
#include "compile.hpp"
#include "core_engines.hpp"
#include "long_run.hpp"
#include "numpy_out.hpp"
#include "record_plan.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using Column = nb::ndarray<const I64, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::object column(const std::vector<I64>& values) {
    numpy_out_detail::Numpy& np = numpy_out_detail::numpy();
    if (!np.ok()) throw nb::python_error();
    void* data = nullptr;
    nb::object out = nb::steal(np.empty(np.i64, 1, values.size(), 0, data));
    if (!out.is_valid()) throw nb::python_error();
    if (!values.empty()) std::memcpy(data, values.data(), 8 * values.size());
    return out;
}

// What sdim._measurement_records keeps for a dimension. The terms of the relations are at most usual + for_gate * gates +
// for_record * records.
struct Limits {
    I64 usual, for_gate, for_record, solving, clearing, clearing_for_gate, reached, fewest_qudits, probed, probed_per;
};

class PlannedRecords {
public:
    // `ways` has _plain_rate, _slow_count, the digits of a word, the width of a fill and MAX_BLOCK_WORK.
    PlannedRecords(nb::object frame, I64 n, I64 q, I64 records, const Limits& limits, nb::tuple ways)
        : frame_(std::move(frame)), ways_(std::move(ways)), n_(n), q_(q), records_(records), limits_(limits),
          gates_(frame_gates(frame_)), factors_(frame_factors(frame_)) {}

    void search() {
        const auto gates = static_cast<I64>(gates_.count);
        SearchLimits most{most_terms(), limits_.solving};
        if (q_ == 2) most.clearing = limits_.clearing + limits_.clearing_for_gate * gates;
        without_gil([&] {
            if (n_ >= limits_.fewest_qudits
                && tangled_gates(n_, q_, gates_, factors_.data(), records_, limits_.reached, 1,
                                 std::min(records_, n_ + limits_.probed + n_ / limits_.probed_per))) {
                state_ = "stopped";
                return;
            }
            look(most);
        });
        finish();
    }

    // After "costly": the relations that the forms gave, or without them those of a search with no limit on what it clears.
    void go_on(nb::object found) {
        if (state_ != std::string("costly")) throw nb::value_error("the search didn't stop there");
        if (found.is_none()) {
            without_gil([&] { look({most_terms(), limits_.solving}); });
        } else {
            const auto given = nb::cast<std::tuple<Column, Column, Column, Column>>(found);
            const auto copy = [](std::vector<I64>& to, const Column& from) { to.assign(from.data(), from.data() + from.shape(0)); };
            copy(relations_.ends, std::get<0>(given));
            copy(relations_.rows, std::get<1>(given));
            copy(relations_.factors, std::get<2>(given));
            copy(relations_.constants, std::get<3>(given));
            rows_made_ = make_record_rows(q_, records_, nb::cast<I64>(ways_[3]), relations_);
            state_ = "ready";
        }
        finish();
    }

    I64 most_terms() const { return limits_.usual + limits_.for_gate * static_cast<I64>(gates_.count) + limits_.for_record * records_; }
    const char* state() const { return state_; }
    I64 records() const { return records_; }
    I64 detectors() const { return static_cast<I64>(relations_.constants.size()); }
    double expected() const { return expected_; }
    nb::object frame() const { return frame_; }
    nb::object rows() const { return rows_; }
    nb::tuple relations() const {
        return nb::make_tuple(column(relations_.ends), column(relations_.rows), column(relations_.factors), column(relations_.constants));
    }

private:
    void look(const SearchLimits& most) {
        const I64 width = width_;
        const SearchEnd end = find_relations(n_, q_, gates_, factors_.data(), records_, most, relations_);
        state_ = end == SearchEnd::found ? "ready" : end == SearchEnd::costly ? "costly" : "stopped";
        if (end == SearchEnd::found) rows_made_ = make_record_rows(q_, records_, width, relations_);
    }
    void finish() {
        if (!rows_made_) return;
        rows_ = own_rows(std::move(rows_made_));
        expected_ = prepare_relations(frame_, relations_, nb::cast<I64>(ways_[2]), width_, nb::cast<I64>(ways_[4]), ways_[1]);
    }

    nb::object frame_, rows_ = nb::none();
    nb::tuple ways_;
    I64 n_, q_, records_;
    Limits limits_;
    GateList gates_;            // of frame_, until it is prepared
    std::vector<I64> factors_;
    Relations relations_;
    RowsPointer rows_made_;
    const char* state_ = "stopped";
    double expected_ = 0.0;
    I64 width_ = nb::cast<I64>(ways_[3]);
};

// The PlannedRecords of a circuit object at prime q for qudits that start in |0>. None for a circuit that the way through the arrays
// has to take, such as one with a detector that isn't a sum of records, whose error that way words.
nb::object planned_records(nb::handle object, nb::tuple ways, const std::tuple<I64, I64, I64, I64, I64, I64, I64, I64, I64, I64>& limits) {
    const std::shared_ptr<const CircuitCore> core = core_of(object);
    if (core->in_loop()) return nb::none();
    bool known = false;
    without_gil([&] {
        CoreRuns runs;
        known = list_runs(*core, CoreList::frames, kMostRuns, runs, true);
    });
    if (!known) return nb::none();
    nb::object frame = frame_of_gates(*core, ways[0]);
    if (frame.is_none()) return frame;
    const auto& [usual, for_gate, for_record, solving, clearing, clearing_for_gate, reached, fewest, probed, probed_per] = limits;
    auto made = std::make_unique<PlannedRecords>(std::move(frame), core->qudits(), core->dimension(), core->totals().records,
                                              Limits{usual, for_gate, for_record, solving, clearing, clearing_for_gate, reached, fewest,
                                                     probed, probed_per},
                                              std::move(ways));
    made->search();
    return nb::cast(made.release(), nb::rv_policy::take_ownership);
}

}  // namespace

void bind_core_records(nb::module_& m) {
    nb::class_<PlannedRecords>(m, "_PlannedRecords")
        .def_prop_ro("state", &PlannedRecords::state)
        .def_prop_ro("most_terms", &PlannedRecords::most_terms)
        .def_prop_ro("records", &PlannedRecords::records)
        .def_prop_ro("detectors", &PlannedRecords::detectors)
        .def_prop_ro("expected", &PlannedRecords::expected)
        .def_prop_ro("frame", &PlannedRecords::frame)
        .def_prop_ro("rows", &PlannedRecords::rows)
        .def("relations", &PlannedRecords::relations)
        .def("go_on", &PlannedRecords::go_on, nb::arg("found").none());
    m.def("planned_records", &planned_records, nb::arg("core"), nb::arg("ways"), nb::arg("limits"));
}

}  // namespace sdim_native
