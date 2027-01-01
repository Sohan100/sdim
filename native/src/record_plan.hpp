// A circuit object ready for its records: the gates written out, the relations between the records, and the two samplers.
// docs/design/measurement-records.md has the relations, sdim/_measurement_records.py the limits. Private.
#pragma once

#include "sum_texts.hpp"

#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace sdim_native {

class CircuitCore;
class RecordRows;

struct GatePair {   // the qudits of a gate, and for a MUL the number of its factor
    std::uint32_t a, b;
};
struct GateRun {    // consecutive gates of one code. In a memory each measurement with a reset is two runs, so there can be many.
    std::uint64_t code : 8, end : 56;
};

// Runs [first, end) of a list repeat after `size` runs. The hashes of find_rounds() or a loop say so, and same_gates() is sure.
struct GateRounds {
    std::size_t first, size, end;
};

// The gates of a circuit without its noise, as FrameForward holds them, or as rows (code, a, b) in `rows`.
struct GateList {
    std::size_t count = 0;
    const GatePair* pairs = nullptr;
    const GateRun* runs = nullptr;
    std::size_t run_count = 0;
    const std::int64_t* rows = nullptr;
    const std::vector<GateRounds>* rounds = nullptr;    // the last one first, if the circuit says them
};

// Relation i is on the records terms[ends[i] .. ends[i + 1]) with their factors, the last of which it fixes with the factor 1. The
// relations are in the order of those records, and the others of a relation come before its own. `ends` and `terms` are as FrameForward
// holds its detectors, so that it takes them without a copy.
struct Relations {
    std::vector<std::int64_t> ends{0};
    std::vector<std::uint32_t> constants;
    std::vector<sum_texts::Term> terms;
};

struct SearchLimits {
    std::int64_t terms = 0, solving = 0, clearing = std::numeric_limits<std::int64_t>::max();
    // With `probed` records the search also stops, as too long, where tangled_gates(.., reached, each, probed) is true.
    std::int64_t reached = 0, each = 0, probed = 0;
};
enum class SearchEnd { found, too_long, costly };

// record_relations.cpp. Both run without the GIL and throw Interrupted for a signal (long_run.hpp). `factors` has a and its inverse for each MUL.
SearchEnd find_relations(std::int64_t n, std::int64_t q, const GateList& gates, const std::int64_t* factors, std::int64_t records,
                         const SearchLimits& limits, Relations& out);
// Whether the last `some` of the records say that the relations are too long for a plan, see Search::probe.
bool tangled_gates(std::int64_t n, std::int64_t q, const GateList& gates, const std::int64_t* factors, std::int64_t records,
                   std::int64_t most, std::int64_t each, std::int64_t some);

// record_rows.cpp: a RecordRows with a column for each record. The relations have to be right. It needs no GIL. Python gets it from
// `own_rows`, and `relations_of` gives the relations back.
struct FreeRows {
    void operator()(RecordRows* rows) const;
};
using RowsPointer = std::unique_ptr<RecordRows, FreeRows>;
RowsPointer make_record_rows(std::int64_t q, std::int64_t records, std::int64_t fill_width, const Relations& relations);
nanobind::object own_rows(RowsPointer rows);
Relations relations_of(nanobind::handle rows);

// text_shot.cpp: the first row of a call as uint8 or int64 (`wide`), at a prime q, from the relations of all records and no plan. It is the
// row that the plan gives for the seed of `draw`. `ways` are those of planned_records. The noise has to be that of read_gates. None, with
// nothing drawn, for loops that would take long to write out.
nanobind::object related_row(const std::shared_ptr<const CircuitCore>& core, const Relations& relations, const nanobind::tuple& ways,
                             nanobind::handle draw, bool wide, bool resets);

// The part of FrameForward (frame_forward.cpp) that the records of a circuit object use. Only what takes an object of Python needs the GIL,
// but read_gates() can ask rate_of without it.
struct RecordSizesOfFrame {
    std::int64_t qudits, dimension, records;
};
class RecordFrame {
public:
    virtual ~RecordFrame() = default;

    // Reads the gates and the noise, with the loops written out. False for noise that needs tables or large rates, and for gates that no
    // engine knows. The object is of no use then.
    virtual bool read_gates(const CircuitCore& core, nanobind::handle rate_of) = 0;
    // The same for noise of any kind, see FrameForward::read_core_kinds. ForwardPlan calls finish() after take().
    virtual bool read_gates_kinds(std::shared_ptr<const CircuitCore> core, nanobind::handle kind_of) = 0;
    virtual GateList gate_list() const = 0;     // valid until the plan is ready
    virtual std::vector<std::int64_t> gate_factors() const = 0;
    virtual void take(Relations&& relations) = 0;           // which become its detectors, and have to be right
    virtual double get_ready(std::int64_t per_word, std::int64_t fill_width, std::int64_t most_work) = 0;    // the events in a shot
    virtual void ask_for_counts(nanobind::object slow_count) = 0;
    virtual RecordSizesOfFrame sizes() const = 0;
};
nanobind::object new_record_frame(std::int64_t n, std::int64_t q, RecordFrame*& made);
RecordFrame* record_frame_of(nanobind::handle frame);       // that of a FrameForward that has read a circuit and isn't ready, or null

}  // namespace sdim_native
