// Sparse rows of the event sampler, from dense rows (poisson_sparse.cpp) or straight from the events (poisson_marks.cpp).
#pragma once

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
};
// Null for an object that is no EventRows.
TileSource* tile_source_of(nanobind::handle rows);

void bind_poisson_sparse(nanobind::module_& m);
void bind_poisson_marks(nanobind::module_& m);
// Adds loop_rows, the rows of a model that keeps its loop (loop_rows.cpp).
void bind_loop_rows(nanobind::module_& m);

}  // namespace sdim_native
