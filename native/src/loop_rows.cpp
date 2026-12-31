// Sparse rows of an error model whose loop is kept as one pass of lines (sdim._loop_model, native/core-error-model.md part 4).
//
// The model comes in sections of lines, and each section has a stream of the event sampler of its own. A section of
// lines that repeat is drawn once for each pass of each shot: pass p of shot s of n is shot p * n + s of its stream. An event goes
// straight to the row of its shot, moved by its pass (PassPlace in poisson_marks.cpp), so the time goes with the events and not
// with shots times passes.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cpu.hpp"
#include "interrupt.hpp"
#include "numpy_out.hpp"
#include "poisson_sparse.hpp"
#include "scratch_lease.hpp"

namespace nb = nanobind;

namespace sdim_native {
namespace {

// The tiles that are drawn between two looks for a signal.
constexpr int64_t kTiles = 16;

// Rows that a thread keeps from call to call.
struct SparseRows : SparseOut {
    void trim() {
        if (bytes() > kKeptBytes) *this = SparseRows{};
    }
};

struct Section {
    TileSource* source;
    Passes lines;
    int64_t tiles;
};

// (offsets, detectors, values, observables): `shots` shots of a model with so many detectors and observables whose sections are the
// tuples (EventRows, first shot of its stream, passes, shift, step, detectors) of `parts`, as int64 arrays, the observables flat.
// They use the shots of each stream from the first one to first + passes * shots, up to a whole tile. The calling thread draws them,
// and several can do that at once. It trusts that the detectors of every pass are detectors of the model (LoopSampler.of).
nb::tuple loop_rows(nb::list parts, int64_t shots, int64_t detectors, int64_t observables, const std::string& isa_text) {
    Isa isa;
    if (!isa_from_name(isa_text, isa) || !isa_supported(isa)) throw std::invalid_argument("isa \"" + isa_text + "\" is not supported on this CPU");
    if (shots < 1 || detectors < 0 || observables < 0) throw std::invalid_argument("loop_rows: no shots, or a negative number of columns");
    std::vector<Section> sections;
    int64_t q = 0;
    for (nb::handle part : parts) {
        const nb::tuple entry = nb::cast<nb::tuple>(part);
        TileSource* const source = tile_source_of(entry[0]);
        if (source == nullptr) throw std::invalid_argument("loop_rows: a section has no EventRows");
        const int64_t first = nb::cast<int64_t>(entry[1]), passes = nb::cast<int64_t>(entry[2]), size = source->tile_shots();
        const Passes lines{first / size, passes, nb::cast<int64_t>(entry[3]), nb::cast<int64_t>(entry[4]), nb::cast<int64_t>(entry[5])};
        if (passes < 0 || first < 0 || first % size || (q && q != source->dimension()) || passes > (INT64_MAX / 4 - first) / shots)
            throw std::invalid_argument("loop_rows: the sections do not fit together");
        q = source->dimension();
        if (passes == 0) continue;
        source->prepare(first, passes * shots, lines.detectors, observables);
        sections.push_back({source, lines, (passes * shots + size - 1) / size});
    }
    const auto dimension = static_cast<uint64_t>(q ? q : 2);
    std::vector<int64_t> offsets, cols, values, obs;
    {
        nb::gil_scoped_release released;
        ScratchLease<PassRows> rows;
        ScratchLease<SparseRows> held;
        SparseOut& out = *held;
        out.clear();
        begin_pass_rows(*rows, dimension, shots, detectors, observables);
        Interrupt interrupt;
        for (const Section& section : sections)
            for (int64_t t = 0; t < section.tiles; t += kTiles) {
                interrupt(1024);
                section.source->draw_passes(section.lines, t, std::min(kTiles, section.tiles - t), isa, *rows);
            }
        read_pass_rows(*rows, dimension, out);
        offsets.reserve(static_cast<std::size_t>(shots) + 1);
        offsets.push_back(0);
        for (const int64_t fired : out.counts) offsets.push_back(offsets.back() + fired);
        cols.assign(out.cols.begin(), out.cols.end());
        if (q == 2) {
            values.assign(cols.size(), 1);
        } else {
            values.assign(out.values.begin(), out.values.end());
        }
        obs.assign(out.obs.begin(), out.obs.end());
    }
    return nb::make_tuple(numpy_array<int64_t>(std::move(offsets)), numpy_array<int64_t>(std::move(cols)),
                          numpy_array<int64_t>(std::move(values)), numpy_array<int64_t>(std::move(obs)));
}

}  // namespace

void bind_loop_rows(nb::module_& m) {
    using namespace nb::literals;
    m.def("loop_rows", &loop_rows, "sections"_a, "shots"_a, "detectors"_a, "observables"_a, "isa"_a);
}

}  // namespace sdim_native
