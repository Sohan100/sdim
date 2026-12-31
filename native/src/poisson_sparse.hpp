// Sparse rows of the event sampler, from dense rows (poisson_sparse.cpp) or straight from the events (poisson_marks.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "poisson_rows.hpp"

#include <nanobind/nanobind.h>

namespace sdim_native {

// The rows of some shots. The observables stay dense.
struct SparseOut {
    std::vector<int64_t> counts;   // of the detectors that are not zero in each row
    std::vector<int64_t> cols;
    std::vector<uint32_t> values;  // of cols, empty at q = 2, where every value is 1
    std::vector<uint32_t> obs;     // row by row

    size_t bytes() const { return 8 * (counts.capacity() + cols.capacity()) + 4 * (values.capacity() + obs.capacity()); }
    void clear() {
        counts.clear();
        cols.clear();
        values.clear();
        obs.clear();
    }
};

// Appends n rows of `stride` bytes with `columns` values of `item` bytes, or bits with item 0. The columns from `detectors`
// on are the observables.
void scan_rows(const uint8_t* rows, int64_t stride, int64_t n, int64_t detectors, int64_t columns, int item, SparseOut& out);

// Appends the shots of tiles first .. first + tiles - 1 of a plan straight from their events, or with n > 0 the shots
// from .. from + n - 1 of tile `first`, as draw_few_rows draws them. False if a number of events needs a count table that the
// plan does not have. Then `out` can hold a part of the rows.
struct SparseTiles {
    int64_t first, tiles, detectors, columns;
    int64_t from = 0, n = 0;
};
template <class Entry>
bool event_rows(const EventPlan2<Entry>& plan, const SparseTiles& which, SparseOut& out, Isa isa);
bool event_rows(const EventPlanQ& plan, const SparseTiles& which, SparseOut& out, Isa isa);

// The records of the shots of a tile, all zero between tiles. T is the type of a residue. At q = 2 there are none.
template <class T>
struct Marks {
    size_t words = 0, summaries = 0, stride = 0;  // of one shot, in words of 64 bits
    size_t width = 0;
    std::vector<uint64_t> bits;                   // words, then summaries, for each shot
    std::vector<T> residue;                       // `width` for each shot at q > 2
    bool clean = true;                            // false while events are in the records
    bool touched = false;                         // whether an event came since the last read_marks

    void shape(size_t shots, size_t columns, bool residues) {
        words = (columns + 63) / 64;
        summaries = (words + 63) / 64;
        stride = words + summaries;
        width = columns;
        if (!clean) {
            bits.clear();
            residue.clear();
        }
        // Zeros stay zeros, so a record of another size needs no new ones.
        bits.resize(std::max(bits.size(), shots * stride + 1), 0);
        if (residues) {
            residue.resize(std::max(residue.size(), shots * columns + 1), 0);
        }
        clean = false;
        touched = false;
    }

    size_t bytes() const { return 8 * bits.size() + sizeof(T) * residue.size(); }
};

constexpr size_t kKeptBytes = size_t{1} << 23;

// The records of some shots of a model that keeps its loop. Each section of its lines draws its events into them, and
// read_pass_rows takes the rows out.
struct PassRows {
    int64_t shots = 0, detectors = 0, observables = 0;
    Marks<uint8_t> bytes;       // for q <= 2**8
    Marks<uint16_t> pairs;      // for q <= 2**16
    Marks<uint32_t> words;
    void trim() {
        if (bytes.bytes() + pairs.bytes() + words.bytes() > kKeptBytes) *this = PassRows{};
    }
};
void begin_pass_rows(PassRows& rows, uint64_t q, int64_t shots, int64_t detectors, int64_t observables);
void read_pass_rows(PassRows& rows, uint64_t q, SparseOut& out);

// A section of lines that repeats: shot p * n + s of its stream, counted from tile `first`, is pass p of shot s of n.
struct Passes {
    int64_t first, passes;
    int64_t shift, step;    // what to add to the detectors of its first pass, and more for each further pass
    int64_t detectors;      // of its lines. The columns behind them are the observables
};
// Marks the events of `tiles` tiles, the first one `from` tiles behind the first of the section. Every shot of theirs costs
// what its events do. False as for event_rows.
template <class Entry>
bool pass_events(const EventPlan2<Entry>& plan, const Passes& section, int64_t from, int64_t tiles, PassRows& rows, Isa isa);
bool pass_events(const EventPlanQ& plan, const Passes& section, int64_t from, int64_t tiles, PassRows& rows, Isa isa);

// Whole tiles of a stream as sparse rows, for a loop that draws them on its own threads. EventRows is one.
class TileSource {
public:
    virtual ~TileSource() = default;
    virtual int64_t dimension() const = 0;
    virtual int64_t tile_shots() const = 0;
    // Checks the shots first .. first + n - 1 and the columns, and makes what the draws of their tiles read. With the GIL.
    virtual void prepare(int64_t first, int64_t n, int64_t detectors, int64_t observables) = 0;
    // Appends all shots of a tile that prepare() was called for. From any thread.
    virtual void draw_tile(int64_t tile, int64_t detectors, int64_t columns, Isa isa, SparseOut& out) = 0;
    // Marks the events of tiles that prepare() was called for, as pass_events does. From any thread.
    virtual void draw_passes(const Passes& section, int64_t from, int64_t tiles, Isa isa, PassRows& rows) = 0;
};
// Null for an object that is no EventRows.
TileSource* tile_source_of(nanobind::handle rows);

void bind_poisson_sparse(nanobind::module_& m);
void bind_poisson_marks(nanobind::module_& m);
// Adds loop_rows, the rows of a model that keeps its loop (loop_rows.cpp).
void bind_loop_rows(nanobind::module_& m);

}  // namespace sdim_native
