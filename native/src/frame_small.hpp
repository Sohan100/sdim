// What frame_small.cpp needs of the forward frame sampler (frame_forward.cpp) and of the seeds (dem_sampler.cpp). It is a file of
// its own because frame_forward.cpp takes more than a minute to compile.
#pragma once

#include "cpu.hpp"

#include <nanobind/nanobind.h>

#include <cstdint>
#include <functional>

namespace sdim_native {

// The part of FrameForward that a call for a few shots uses. Every method but draw() needs the GIL.
class SmallFrame {
public:
    virtual ~SmallFrame() = default;

    // See FrameForward.
    virtual int read_plain(nanobind::handle store, nanobind::handle rate_of, nanobind::handle factor_of) = 0;
    virtual double prepare(int64_t per_word, int64_t fill_width, int64_t least_events, int64_t most_work, int64_t most_events,
                           nanobind::object slow_count) = 0;

    // The numbers of detectors and observables, and q. False before the plan is ready.
    virtual bool sizes(int64_t& detectors, int64_t& observables, int64_t& q) const = 0;

    // Shots 0 .. count - 1 of the stream of a key, from the gates or, with `from_table`, from the table that make_table made.
    // The rows of `item` bytes for a value, or of packed bits with item = 0, fill det and obs, which have to be large enough.
    // The caller holds the GIL, and the run releases it.
    virtual void draw(uint64_t start, uint64_t gamma, int64_t count, uint8_t* det, uint8_t* obs, int item, Isa isa,
                      bool from_table) const = 0;

    // At q = 2 without observables also as columns, a block of 64 * column_words(from_table) shots at a time, 512 or 1024. That is 0 for other plans
    // and tables.
    // After each block `columns` has `words` words for each detector, and reader(done, now) gets the number of its first shot, counted
    // from `first`, and of its shots. The bits after them can be anything. `first` is a multiple of a block. The reader runs without the GIL.
    // `words` is column_words(from_table), or without a table a smaller power of two with a bit for each of the `count` shots.
    using ColumnReader = std::function<void(int64_t done, int64_t now)>;
    virtual int64_t column_words(bool from_table) const = 0;
    virtual void draw_columns(uint64_t start, uint64_t gamma, int64_t first, int64_t count, uint64_t* columns, int64_t words, Isa isa, bool from_table,
                              const ColumnReader& reader) const = 0;
};

// A new FrameForward for n qudits, or a null object with a Python error, and its SmallFrame. The class of the object is the one
// that Python knows.
nanobind::object new_small_frame(int64_t n, int64_t q, SmallFrame*& made);

// The SmallFrame of a FrameForward, null for any other object.
SmallFrame* small_frame_of(nanobind::handle plan);

// The key of the stream of a seed, as seed_stream_key gives it.
void stream_key_of(uint64_t seed, uint64_t& start, uint64_t& gamma);

}  // namespace sdim_native
