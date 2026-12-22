// The event sampler of docs/noise-events.md at q = 2, the native twin of sdim/_poisson_kernel.py.
#pragma once

#include <nanobind/nanobind.h>

#include <cstdint>

#include "cpu.hpp"

namespace sdim_native {

// The arrays of sdim._poisson_build.EventPlan at q = 2, and the key of the stream.
template <class Entry>
struct EventPlan2 {
    const int64_t* blocks;  // kBlockFields for each block
    int64_t n_blocks;
    const uint64_t* cells;  // threshold and alias of each cell
    const uint64_t* counts;
    const int32_t* guide;
    const int64_t* entries;
    const Entry* entry;
    const int64_t* choice;
    const int64_t* choices;
    const uint64_t* factors;
    int64_t shots;   // of a tile, a power of two
    int64_t stride;  // bytes of a row
    uint64_t start, gamma, stream;
};

constexpr int kBlockFields = 13;

// Writes tiles first .. first + n - 1 to out, n * shots * stride bytes. Every instruction set gives the same
// bytes, and one without a kernel here runs the portable one.
template <class Entry>
void draw_event_rows(const EventPlan2<Entry>& plan, int64_t first, int64_t n, uint8_t* out, Isa isa);

// Adds the class EventRows, the plan of a model with its draw(first, n, out, isa).
void bind_poisson_rows(nanobind::module_& m);

// Adds poisson_plan, the arrays of a plan from the mechanisms of a model (poisson_build.cpp).
void bind_poisson_build(nanobind::module_& m);

}  // namespace sdim_native
