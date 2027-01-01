// The records of a circuit object: record_plan.hpp from the object to the two samplers, without arrays of Python. Private.
#include "compile.hpp"
#include "core_engines.hpp"
#include "first_call_place.hpp"
#include "long_run.hpp"
#include "numpy_out.hpp"
#include "record_columns.hpp"
#include "record_plan.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using Column = nb::ndarray<const I64, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class T, class Of = std::identity>
nb::object column(const std::vector<T>& values, Of of = {}) {
    numpy_out_detail::Numpy& np = numpy_out_detail::numpy();
    if (!np.ok()) throw nb::python_error();
    void* data = nullptr;
    nb::object out = nb::steal(np.empty(np.i64, 1, values.size(), 0, data));
    if (!out.is_valid()) throw nb::python_error();
    std::ranges::transform(values, static_cast<I64*>(data), of);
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
    // `known` has the relations of all records of this circuit, if an earlier search has found them.
    PlannedRecords(const CircuitCore& core, nb::object frame, RecordFrame* made, const Limits& limits, nb::tuple ways, bool resets, const Relations* known, bool only_search)
        : frame_(std::move(frame)), ways_(std::move(ways)), made_(made), n_(core.qudits()), q_(core.dimension()),
          records_(core.totals().records), limits_(limits), per_word_(nb::cast<I64>(ways_[2])), width_(nb::cast<I64>(ways_[3])),
          most_work_(nb::cast<I64>(ways_[4])), resets_(resets), known_(known), searches_(only_search) {
        made_->ask_for_counts(ways_[1]);
    }

    // Of a frame that has read its circuit. `kinds` says that its noise needs them.
    PlannedRecords(nb::object frame, RecordFrame* made, const Limits& limits, nb::tuple ways, bool resets, const Relations* known, bool kinds)
        : frame_(std::move(frame)), ways_(std::move(ways)), made_(made), n_(made->sizes().qudits), q_(made->sizes().dimension),
          records_(made->sizes().records), limits_(limits), per_word_(nb::cast<I64>(ways_[2])), width_(nb::cast<I64>(ways_[3])),
          most_work_(nb::cast<I64>(ways_[4])), resets_(resets), known_(known), searches_(false), kinds_(kinds) {
        made_->ask_for_counts(ways_[1]);
        without_gil([&] { search(); });
    }

    // Without the GIL. False if the noise needs kinds, on a new frame.
    bool read(const CircuitCore& core) {
        if (!made_->read_gates(core, ways_[0])) return false;
        search();
        return true;
    }
    bool read_kinds(const std::shared_ptr<const CircuitCore>& core, nb::handle kind_of) {
        kinds_ = true;
        if (!made_->read_gates_kinds(core, kind_of)) return false;
        without_gil([&] { search(); });
        return true;
    }

    // For one that only searched: what is left of the plan, with the columns of a call. After "found" it is ready.
    void finish_plan(bool resets) {
        if (!searches_) throw nb::value_error("the plan isn't one of a search");
        searches_ = false;
        resets_ = resets;
        if (state_ == std::string("found")) without_gil([&] { finish(); });
    }
    // The first row of a call after "found", see related_row. None if the noise needs tables.
    nb::object first_row(nb::handle object, nb::handle draw, bool wide, bool resets) const {
        if (state_ != std::string("found") || kinds_) return nb::none();
        const std::shared_ptr<const CircuitCore> core = core_of(object);
        if (core->totals().records != records_ || core->qudits() != n_ || core->dimension() != q_) throw nb::value_error("the plan is of another circuit");
        return related_row(core, relations_, ways_, draw, wide, resets);
    }

    // After "costly": the relations that the forms gave, or without them those of a search with no limit on what it clears.
    void go_on(nb::object found) {
        if (state_ != std::string("costly")) throw nb::value_error("the search didn't stop there");
        if (found.is_none()) {
            without_gil([&] { look({most_terms(), limits_.solving}); });
            return;
        }
        const auto given = nb::cast<std::tuple<Column, Column, Column, Column>>(found);
        const auto& [ends, rows, factors, constants] = given;
        const size_t count = constants.shape(0), terms = rows.shape(0);
        const auto inside = [](I64 v, I64 end) { return v >= 0 && v < end; };
        bool good = ends.shape(0) == count + 1 && factors.shape(0) == terms && ends.data()[0] == 0 && ends.data()[count] == static_cast<I64>(terms);
        Relations made;
        I64 before = -1;
        for (size_t i = 0; good && i < count; ++i) {
            const I64 from = ends.data()[i], last = ends.data()[i + 1] - 1;
            good = from <= last && last < static_cast<I64>(terms) && inside(constants.data()[i], q_);
            if (!good) break;
            const I64 lead = rows.data()[last];
            good = lead > before && lead < records_ && factors.data()[last] == 1;
            for (I64 t = from; good && t <= last; ++t) {
                const I64 row = rows.data()[t], factor = factors.data()[t];
                good = inside(row, t < last ? lead : records_) && factor > 0 && factor < q_;
                made.terms.push_back({static_cast<std::int32_t>(row), static_cast<std::int32_t>(factor)});
            }
            made.ends.push_back(last + 1);
            made.constants.push_back(static_cast<std::uint32_t>(constants.data()[i]));
            before = lead;
        }
        if (!good) throw nb::value_error("the relations are not valid");
        relations_ = std::move(made);
        without_gil([&] { finish(); });
    }

    I64 most_terms() const { return limits_.usual + limits_.for_gate * gates_ + limits_.for_record * records_; }
    const char* state() const { return state_; }
    I64 records() const { return records_; }
    I64 detectors() const { return detectors_; }
    nb::object expected() const { return kinds_ ? nb::none() : nb::object(nb::float_(expected_)); }
    nb::object frame() const { return frame_; }
    nb::object rows() {
        if (rows_made_) rows_ = own_rows(std::move(rows_made_));
        return rows_;
    }
    // Of the records that have a slot.
    nb::tuple relations() {
        Relations all = rows().is_none() ? Relations{} : relations_of(rows_);
        if (!slots_.all()) {        // those have slots in the place of records
            std::vector<std::int32_t> record(static_cast<size_t>(slots_.count));
            for (size_t i = 0; i < slots_.of.size(); ++i) {
                if (slots_.of[i] >= 0) record[static_cast<size_t>(slots_.of[i])] = static_cast<std::int32_t>(i);
            }
            for (sum_texts::Term& term : all.terms) term.row = record.at(static_cast<size_t>(term.row));
        }
        return nb::make_tuple(column(all.ends), column(all.terms, &sum_texts::Term::row), column(all.terms, &sum_texts::Term::coef),
                              column(all.constants));
    }

    bool reset_columns() const { return resets_; }
    I64 columns() const { return slots_.all() ? records_ : slots_.columns; }
    nb::object slots() const { return slots_.all() ? nb::none() : column(slots_.of); }
    // Whether it still has the relations of all records, and not only those of its columns.
    bool has_all() const { return slots_.all(); }
    Relations whole() { return rows().is_none() ? Relations{} : relations_of(rows_); }

private:
    // None of these needs the GIL.
    void search() {
        if (known_) {
            relations_ = *known_;
            return finish();
        }
        const GateList gates = made_->gate_list();
        gates_ = static_cast<I64>(gates.count);
        SearchLimits most{most_terms(), limits_.solving};
        if (q_ == 2) most.clearing = limits_.clearing + limits_.clearing_for_gate * gates_;
        if (n_ >= limits_.fewest_qudits) {
            most.reached = limits_.reached;
            most.each = 1;
            most.probed = n_ + limits_.probed + n_ / limits_.probed_per;
        }
        look(most);
    }
    void look(const SearchLimits& most) {
        const SearchEnd end = find_relations(n_, q_, made_->gate_list(), made_->gate_factors().data(), records_, most, relations_);
        state_ = end == SearchEnd::costly ? "costly" : "stopped";
        if (end != SearchEnd::found) return;
        if (searches_) state_ = "found";
        else finish();
    }
    void finish() {
        if (!resets_) slots_ = measured_slots(made_->gate_list(), records_, relations_);
        if (slots_.all()) {
            rows_made_ = make_record_rows(q_, records_, width_, relations_);
            detectors_ = static_cast<I64>(relations_.constants.size());
            made_->take(std::move(relations_));
            relations_ = {};
        } else {
            Relations kept = kept_relations(relations_, slots_);
            rows_made_ = make_record_rows(q_, records_, width_, kept, slots_);
            detectors_ = static_cast<I64>(kept.constants.size());
            made_->take(std::move(kept));
            relations_ = {};        // they take about 1 MB for a d = 21 surface code
        }
        if (!kinds_) expected_ = made_->get_ready(per_word_, width_, most_work_);
        state_ = "ready";
    }

    nb::object frame_, rows_ = nb::none();
    nb::tuple ways_;
    RecordFrame* made_;         // that of frame_
    I64 n_, q_, records_, gates_ = 0, detectors_ = 0;
    Limits limits_;
    I64 per_word_, width_, most_work_;
    bool resets_;                   // whether a RESET has a column
    const Relations* known_;        // only valid while the object is made
    bool searches_;                 // whether it stops after the search, until finish_plan()
    RecordSlots slots_;
    Relations relations_;           // until the plan is ready
    RowsPointer rows_made_;
    const char* state_ = "stopped";
    bool kinds_ = false;        // ForwardPlan makes the tables of the noise
    double expected_ = 0.0;
};

using LimitTuple = std::tuple<I64, I64, I64, I64, I64, I64, I64, I64, I64, I64>;
Limits limits_of(const LimitTuple& limits) {
    return std::apply([](auto... of) { return Limits{of...}; }, limits);
}

// The relations of all records that `other`, a PlannedRecords of the same circuit or None, still has. Whether it has them.
bool known_relations(nb::handle other, I64 records, Relations& known) {
    if (other.is_none() || !nb::cast<PlannedRecords&>(other).has_all()) return false;
    known = nb::cast<PlannedRecords&>(other).whole();
    if (known.ends.back() && known.terms.back().row >= records) throw nb::value_error("the relations are of another circuit");
    return true;
}

// The PlannedRecords of a FrameForward that has read a store and isn't ready yet, at prime q for qudits that start in |0>. So a circuit
// that was made gate by gate needs no object. `kinds` says that ForwardPlan makes the tables of its noise. `other` is as `known` below.
nb::object planned_frame(nb::object frame, nb::tuple ways, const LimitTuple& limits, bool kinds, bool resets, nb::handle other) {
    RecordFrame* const made = record_frame_of(frame);
    if (made == nullptr) throw nb::value_error("the frame hasn't read a circuit or is ready");
    Relations known;
    const bool has = known_relations(other, made->sizes().records, known);
    return nb::cast(std::make_unique<PlannedRecords>(std::move(frame), made, limits_of(limits), std::move(ways), resets, has ? &known : nullptr, kinds).release(),
                    nb::rv_policy::take_ownership);
}

// The PlannedRecords of a circuit object at prime q for qudits that start in |0>, with a column for each RESET or without. `known` is one of
// the same circuit with the other columns, or None. It spares the search if it has a column for each record. kind_of is for noise that _plain_rate leaves out, see
// FrameForward::read_core_kinds. With `only_search` it stops after the search, as "found". None for a circuit that the way through the arrays has to take, such as one with a detector that isn't a
// sum of records, whose error that way words.
nb::object planned_records(nb::handle object, nb::tuple ways, const LimitTuple& limits,
                           nb::handle kind_of, bool resets, nb::handle other, bool only_search) {
    const std::shared_ptr<const CircuitCore> core = core_of(object);
    if (core->in_loop()) return nb::none();
    const Limits all = limits_of(limits);
    Relations known;
    const bool has = known_relations(other, core->totals().records, known);
    const auto fresh = [&] {
        RecordFrame* frame = nullptr;
        nb::object made = new_record_frame(core->qudits(), core->dimension(), frame);
        return std::make_unique<PlannedRecords>(*core, std::move(made), frame, all, ways, resets, has ? &known : nullptr, only_search && !has);
    };
    auto made = fresh();
    bool listed = false, read = false;
    without_gil([&] {
        {
            CoreRuns runs;
            listed = list_runs(*core, CoreList::frames, kMostRuns, runs, true);
        }
        read = listed && made->read(*core);
    });
    if (!listed) return nb::none();
    if (!read) {
        made = fresh();
        if (!made->read_kinds(core, kind_of)) return nb::none();
    }
    return nb::cast(made.release(), nb::rv_policy::take_ownership);
}

}  // namespace

// A record reads earlier ones only, so one way back through the relations finds the RESET records that something reads.
SDIM_FIRST_CALL RecordSlots measured_slots(const GateList& gates, I64 records, const Relations& relations) {
    RecordSlots out;
    constexpr std::int32_t kReset = -3, kRead = -4;     // until they have their slots
    std::size_t at = 0;
    std::int64_t resets = 0;
    std::vector<std::int32_t> of;
    of.reserve(static_cast<std::size_t>(records));
    for (std::size_t run = 0; run < gates.run_count; ++run) {
        const std::size_t end = gates.runs[run].end, count = end - std::exchange(at, end);
        const auto code = gates.runs[run].code;
        if (code < 14 || code > 16) continue;
        if (code == 16) resets += static_cast<I64>(count);
        of.insert(of.end(), count, code == 16 ? kReset : 0);
    }
    if (!resets) return out;
    if (static_cast<I64>(of.size()) != records) throw std::logic_error("the gates have another number of records");
    const sum_texts::Term* const terms = relations.terms.data();
    for (std::size_t i = relations.constants.size(); i-- > 0;) {
        const I64 last = relations.ends[i + 1] - 1;
        std::int32_t& lead = of[static_cast<std::size_t>(terms[last].row)];
        if (lead == kReset) {
            lead = RecordSlots::kLeftOut;
            continue;
        }
        for (I64 t = relations.ends[i]; t < last; ++t) {
            std::int32_t& read = of[static_cast<std::size_t>(terms[t].row)];
            if (read == kReset) read = kRead;
        }
    }
    out.columns = records - resets;
    std::int32_t column = 0, slot = static_cast<std::int32_t>(out.columns);
    for (std::int32_t& now : of) now = now == 0 ? column++ : now == kRead ? slot++ : now == kReset ? RecordSlots::kUnread : now;
    out.count = slot;
    out.of = std::move(of);
    return out;
}

SDIM_FIRST_CALL Relations kept_relations(const Relations& relations, const RecordSlots& slots) {
    Relations out;
    const std::size_t n = relations.constants.size();
    out.ends.reserve(n + 1);
    out.constants.reserve(n);
    out.terms.reserve(relations.terms.size());
    for (std::size_t i = 0; i < n; ++i) {
        const auto from = relations.terms.begin() + relations.ends[i], to = relations.terms.begin() + relations.ends[i + 1];
        if (slots.of[static_cast<std::size_t>((to - 1)->row)] == RecordSlots::kLeftOut) continue;
        out.terms.insert(out.terms.end(), from, to);
        out.ends.push_back(static_cast<I64>(out.terms.size()));
        out.constants.push_back(relations.constants[i]);
    }
    return out;
}

void bind_core_records(nb::module_& m) {
    nb::class_<PlannedRecords>(m, "_PlannedRecords")
        .def_prop_ro("state", &PlannedRecords::state)
        .def_prop_ro("most_terms", &PlannedRecords::most_terms)
        .def_prop_ro("records", &PlannedRecords::records)
        .def_prop_ro("detectors", &PlannedRecords::detectors)
        .def_prop_ro("expected", &PlannedRecords::expected)
        .def_prop_ro("frame", &PlannedRecords::frame)
        .def_prop_ro("rows", &PlannedRecords::rows)
        .def_prop_ro("reset_columns", &PlannedRecords::reset_columns)
        .def_prop_ro("columns", &PlannedRecords::columns)
        .def_prop_ro("slots", &PlannedRecords::slots)
        .def("relations", &PlannedRecords::relations)
        .def("finish", &PlannedRecords::finish_plan, nb::arg("reset_columns"))
        .def("first_row", &PlannedRecords::first_row, nb::arg("core"), nb::arg("draw"), nb::arg("wide"), nb::arg("reset_columns"))
        .def("go_on", &PlannedRecords::go_on, nb::arg("found").none());
    m.def("planned_frame", &planned_frame, nb::arg("frame"), nb::arg("ways"), nb::arg("limits"), nb::arg("kinds"), nb::arg("reset_columns"),
          nb::arg("known").none() = nb::none());
    m.def("planned_records", &planned_records, nb::arg("core"), nb::arg("ways"), nb::arg("limits"), nb::arg("kind_of"),
          nb::arg("reset_columns") = true, nb::arg("known").none() = nb::none(), nb::arg("only_search") = false);
}

}  // namespace sdim_native
