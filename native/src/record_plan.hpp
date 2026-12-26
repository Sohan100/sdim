// A circuit object ready for its records: the gates written out, the relations between the records, and the two samplers.
// docs/design/measurement-records.md has the relations, sdim/_measurement_records.py the limits. Private.
#pragma once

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
struct GateRun {    // consecutive gates of one code
    std::uint32_t code;
    std::size_t end;
};

// The gates of a circuit without its noise, as FrameForward holds them, or as rows (code, a, b) in `rows`.
struct GateList {
    std::size_t count = 0;
    const GatePair* pairs = nullptr;
    const GateRun* runs = nullptr;
    std::size_t run_count = 0;
    const std::int64_t* rows = nullptr;
};

// Relation i is on the records rows[ends[i] .. ends[i + 1]) with their factors, the last of which it fixes.
struct Relations {
    std::vector<std::int64_t> ends{0}, rows, factors, constants;
};

struct SearchLimits {
    std::int64_t terms = 0, solving = 0, clearing = std::numeric_limits<std::int64_t>::max();
};
enum class SearchEnd { found, too_long, costly };

// record_relations.cpp. Both run without the GIL and throw Interrupted for a signal (long_run.hpp). `factors` has a and its inverse for each MUL.
SearchEnd find_relations(std::int64_t n, std::int64_t q, const GateList& gates, const std::int64_t* factors, std::int64_t records,
                         const SearchLimits& limits, Relations& out);
// Whether the last `some` of the records say that the relations are too long for a plan, see Search::probe.
bool tangled_gates(std::int64_t n, std::int64_t q, const GateList& gates, const std::int64_t* factors, std::int64_t records,
                   std::int64_t most, std::int64_t each, std::int64_t some);

// record_rows.cpp: a RecordRows with a column for each record. It needs no GIL. Python gets it from `own_rows`.
struct FreeRows {
    void operator()(RecordRows* rows) const;
};
using RowsPointer = std::unique_ptr<RecordRows, FreeRows>;
RowsPointer make_record_rows(std::int64_t q, std::int64_t records, std::int64_t fill_width, const Relations& relations);
nanobind::object own_rows(RowsPointer rows);

// frame_forward.cpp: a new FrameForward with the gates and the noise of a circuit object, its loops written out. None for noise that
// needs tables or large rates, and for gates that no engine knows. The caller holds the GIL.
nanobind::object frame_of_gates(const CircuitCore& core, nanobind::handle rate_of);
// Its gates, which stay valid while it lives, and the factors of its MUL gates.
GateList frame_gates(nanobind::handle frame);
std::vector<std::int64_t> frame_factors(nanobind::handle frame);
// Makes the relations its detectors and gets it ready to draw them. The events in a shot.
double prepare_relations(nanobind::handle frame, const Relations& relations, std::int64_t per_word, std::int64_t fill_width,
                         std::int64_t most_work, nanobind::object slow_count);

}  // namespace sdim_native
