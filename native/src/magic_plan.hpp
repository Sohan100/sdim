// The plan of the state engine (sdim._magic_state.Plan), as the set-up of magic_order.cpp hands it to the
// kernel of magic_state.cpp.
#pragma once

#include <nanobind/nanobind.h>

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace sdim_state {

using Terms = std::vector<std::pair<int, uint32_t>>;  // (number, coefficient)

// A value over F_q: a constant, coins and earlier outcomes.
struct Value {
    uint32_t constant = 0;
    Terms coins, outcomes;
};

// A rotation about X^x Z^z of the open qudits, or the measurement of it.
struct Step {
    bool rotate = false, grow = false;
    int index = 0;  // of the rotation or the outcome
    std::vector<uint32_t> x, z;
    Value digit;
};

struct Plan {
    uint64_t q = 2;
    int width = 0, coins = 0, outcomes = 0, faults = 0;
    std::vector<Step> steps;
    std::vector<Value> outputs;
    std::vector<std::array<int64_t, 3>> angles;                     // of each rotation, see magic_order.cpp
    std::vector<std::vector<uint32_t>> axis_faults, output_faults;  // the digit that each unit fault adds
};

// The plan in a Python object of magic_order.cpp.
const Plan& plan_of(nanobind::handle setup);

void register_magic_order(nanobind::module_& m);
void register_magic_state(nanobind::module_& m);

}  // namespace sdim_state
