// What next_records.cpp needs of a RecordRows (record_rows.cpp). Private.
#pragma once

#include "cpu.hpp"

#include <nanobind/nanobind.h>

#include <cstdint>

namespace sdim_native {

struct RecordSizes {
    std::int64_t q, columns, detectors, det_stride;     // the bytes of a row of detectors
    int det_item;                                       // those of a value in it, 0 for packed bits
};

// False for an object that is no RecordRows.
bool record_sizes(nanobind::handle rows, RecordSizes& out);

// The records of shots 0 .. count - 1, as RecordRows.sample writes them. `det` has the rows of the detectors, or is null without noise. An
// `item` of 0 is for packed bits. The caller holds the GIL, and the run releases it.
void draw_records(nanobind::handle rows, std::uint64_t start, std::uint64_t gamma, std::int64_t count, const std::uint8_t* det,
                  std::uint8_t* out, int item, Isa isa);
// The same with the detectors that `noise` draws, in one go. False if this is not the way for these shots, before anything is written.
class SmallFrame;
bool draw_records(nanobind::handle rows, std::uint64_t start, std::uint64_t gamma, std::int64_t count, const SmallFrame& noise,
                  bool from_table, std::uint8_t* out, int item, Isa isa);

}  // namespace sdim_native
