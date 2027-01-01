// The columns of rows that have none for a RESET (docs/design/measurement-records.md, "Without the columns of RESET"). Private.
#pragma once

#include "record_plan.hpp"

#include <cstdint>
#include <vector>

namespace sdim_native {

// Where the values of each record go. The first slots are the columns, in the order of their records. The others are for records without a
// column that a later one reads.
struct RecordSlots {
    static constexpr std::int32_t kUnread = -1;     // a random record that nothing reads. It still has its fill
    static constexpr std::int32_t kLeftOut = -2;    // a record that is gone with its relation
    std::vector<std::int32_t> of;                   // for each record
    std::int64_t columns = 0, count = 0;
    // The same with a slot for each record.
    bool all() const { return of.empty(); }
};

// The slots of the M and M_X records among the records of a circuit at prime q, from its gates and the relations of all records.
RecordSlots measured_slots(const GateList& gates, std::int64_t records, const Relations& relations);
// The relations of the records that have a slot.
Relations kept_relations(const Relations& relations, const RecordSlots& slots);

// record_rows.cpp: make_record_rows() for kept_relations() and their slots.
RowsPointer make_record_rows(std::int64_t q, std::int64_t records, std::int64_t fill_width, const Relations& kept, const RecordSlots& slots);

}  // namespace sdim_native
