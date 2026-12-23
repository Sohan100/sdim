// The event sampler of docs/noise-events.md at q = 2, the native twin of sdim/_poisson_kernel.py.
#pragma once

#include <nanobind/nanobind.h>

#include <cstdint>
#include <vector>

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
    const uint64_t* mean;   // the rate of each block in 3 limbs, in units of 2**-128
};

constexpr int kBlockFields = 13;

// Writes tiles first .. first + n - 1 to out, n * shots * stride bytes. Every instruction set gives the same
// bytes, and one without a kernel here runs the portable one.
template <class Entry>
void draw_event_rows(const EventPlan2<Entry>& plan, int64_t first, int64_t n, uint8_t* out, Isa isa);

// Writes shots first .. first + n - 1 of a tile, the bytes that they have in draw_event_rows. It reads neither counts nor
// guide nor the columns of the blocks for them. False, with nothing useful written, if a number of events needs them.
template <class Entry>
bool draw_few_rows(const EventPlan2<Entry>& plan, int64_t tile, int64_t first, int64_t n, uint8_t* out, Isa isa);

// The number of events of a Poisson law with this mean for the word u, if doubles settle it, else -1. It is the number of
// n with floor(2**64 P(N <= n)) <= u, as with a count table.
int64_t quick_count(double mean, uint64_t u);

// quick_count for many words of one mean. It keeps the sums that quick_count makes, so the answers are the same.
class QuickCounts {
public:
    explicit QuickCounts(double mean);
    int64_t operator()(uint64_t u) const;
    double mean() const { return mean_; }

private:
    static constexpr int kGuideBits = 8;
    double mean_, sum_ = 0.0;
    int64_t low_ = 0;                   // the count of reached_[1]
    std::vector<double> reached_;       // P(N <= n) * sum_ for n = low_ - 1, low_, ..
    std::vector<uint32_t> guide_;       // where the search for the words with these top bits begins, empty without sums
};

// Sets the count tables and the guides of the blocks, and the columns of `blocks` for them (poisson_build.cpp). `mean` is
// EventPlan2::mean. slow_counts(limbs) gives the table of a mean that this leaves to Python.
void make_counts(int64_t* blocks, size_t nb, const uint64_t* mean, int64_t shots, nanobind::handle slow_counts,
                 std::vector<uint64_t>& counts, std::vector<int32_t>& guide);

// Columns begin .. begin + width - 1 of n rows of `stride` bytes, as values of `item` bytes, 1, 2, 4 or 8, or packed
// with item 0 (poisson_out.cpp). out is aligned to the values. write_fence comes after the last call with `stream`.
enum class Write {
    all,     // every value
    stream,  // the same, long rows around the caches
    ones,    // only the ones, to an array of zeros. Packed rows are written in full
};
void write_columns(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, int item, uint8_t* out,
                   Write how, Isa isa);
void write_fence();

// Adds the class EventRows, the plan of a model with its draw(first, n, out, isa) and its sample,
// which writes detectors and observables.
void bind_poisson_rows(nanobind::module_& m);

// Adds poisson_plan, the arrays of a plan from the mechanisms of a model (poisson_build.cpp).
void bind_poisson_build(nanobind::module_& m);

}  // namespace sdim_native
