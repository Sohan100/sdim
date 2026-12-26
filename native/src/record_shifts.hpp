// Records at q > 2 summed in the row of a shot, without turning it (docs/design/measurement-records.md). Private.
//
// In a circuit of equal rounds the terms of neighbouring records are at one distance from them. So a vector of records is a sum of a few
// vectors of the same row, of the detectors and of the random values, each at its own place and with a mask.
#pragma once

#include "cpu.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace sdim_native {

// A step adds the values of `from` at `at` + k to the records k of a vector whose bits are in `mask`.
struct ShiftStep {
    enum From : uint8_t { det, det_head, det_tail, fill, row, within, one };
    From from;          // `within` reads the vector itself, and `one` adds factor * record `at` to the record of the mask
    bool minus;
    uint32_t factor;    // of `one`
    int64_t at;
    uint64_t mask;
};

class ShiftRows {
public:
    struct Record {
        uint32_t constant, terms;       // the end of its terms
        int32_t detector;               // or -1 for a random one
    };
    struct Term {
        uint32_t record, factor;
    };

    // The records have a column each and either a detector or a random value. `item` is the size of a value, and `isa` avx2 or avx512,
    // as x86_bmi_kernel gives it, since both kernels use BMI.
    ShiftRows(int64_t q, int64_t detectors, int item, Isa isa, const std::vector<Record>& records, const std::vector<Term>& terms);

    // Whether this is faster than columns. It was measured for each size and instruction set.
    bool worth() const;

    int64_t lanes() const { return lanes_; }
    int64_t fills() const { return fills_; }
    // The values that a row of random values has, `lanes` before the first and after the last included, and those of a room.
    int64_t fill_width() const { return fills_ + 2 * lanes_; }
    int64_t room() const { return static_cast<int64_t>(ends_.size()) * lanes_ + 6 * lanes_; }

    // The records of a shot, somewhere in `room`. `det` has its detectors, or is null if they are all 0, and `fill` the first random value.
    template <class T>
    const T* run(const T* det, const T* fill, T* room) const;

private:
    template <class V>
    friend struct ShiftRun;
    int64_t q_, detectors_, records_, fills_ = 0, lanes_;
    int item_;
    Isa isa_;
    double cost_ = 0;
    std::vector<ShiftStep> steps_;
    std::vector<uint32_t> ends_;            // of the steps of each vector
    std::vector<uint8_t> constants_;        // the values of all vectors
    std::vector<uint8_t> constant_;         // whether a vector has one that is not 0
};

}  // namespace sdim_native
