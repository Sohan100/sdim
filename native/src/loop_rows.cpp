// Sparse rows of an error model whose loop is kept as one pass of lines (sdim._loop_sampler, native/core-error-model.md part 4).
//
// The model comes in sections of lines, and each section has a stream of the event sampler of its own. A section of
// lines that repeat is drawn once for each pass of each shot: pass p of shot s is shot p * n + s of its stream. The events of a shot
// then come in the order of the passes, and only those of passes that share detectors have to be merged.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cpu.hpp"
#include "interrupt.hpp"
#include "numpy_out.hpp"
#include "poisson_sparse.hpp"
#include "team.hpp"

namespace nb = nanobind;

namespace sdim_native {
namespace {

struct Section {
    TileSource* source;
    int64_t first;          // its next free shot, the first one of a tile
    int64_t passes;
    int64_t shift, step;    // what to add to the detectors of its first pass, and more for each further pass
    int64_t detectors;      // of its rows. The columns behind them are the observables
    // The shots of the stream that `shots` shots of the model take: whole tiles, so that no two threads draw one.
    int64_t room(int64_t shots) const {
        const int64_t size = source->tile_shots();
        return (passes * shots + size - 1) / size * size;
    }
};

// The rows of some shots, one behind the other.
struct Rows {
    std::vector<int64_t> sizes, cols, values, obs;
};

// Adds the sorted entries of `more` to those of `out` from `base` on, which are sorted too.
void merge_in(Rows& out, std::size_t base, const int64_t* cols, const uint32_t* values, std::size_t n, uint32_t q,
              std::vector<int64_t>& tail, std::vector<int64_t>& tail_values) {
    std::size_t i = 0;
    if (out.cols.size() > base && out.cols.back() >= cols[0]) {
        const auto from = std::lower_bound(out.cols.begin() + static_cast<std::ptrdiff_t>(base), out.cols.end(), cols[0]);
        const std::ptrdiff_t at = from - out.cols.begin();
        tail.assign(from, out.cols.end());
        out.cols.resize(static_cast<std::size_t>(at));
        if (values) {
            tail_values.assign(out.values.begin() + at, out.values.end());
            out.values.resize(static_cast<std::size_t>(at));
        }
        for (std::size_t t = 0; t < tail.size();) {
            if (i == n || tail[t] < cols[i]) {
                out.cols.push_back(tail[t]);
                if (values) out.values.push_back(tail_values[t]);
                ++t;
            } else if (cols[i] < tail[t]) {
                out.cols.push_back(cols[i]);
                if (values) out.values.push_back(values[i]);
                ++i;
            } else {
                const int64_t sum = values ? (tail_values[t] + values[i]) % q : 0;
                if (sum) {
                    out.cols.push_back(tail[t]);
                    out.values.push_back(sum);
                }
                ++t, ++i;
            }
        }
    }
    out.cols.insert(out.cols.end(), cols + i, cols + n);
    if (values) out.values.insert(out.values.end(), values + i, values + n);
}

// Draws `shots` shots. at[k] is the first shot of the stream of section k to use.
void draw(const std::vector<Section>& sections, const std::vector<int64_t>& at, int64_t shots, int64_t observables, uint32_t q, Isa isa,
          bool caller, Rows& out) {
    struct Run {
        int64_t shot;
        std::size_t first, size;
    };
    std::vector<Run> runs;      // the fired detectors of one shot in one pass, in the order of the passes
    std::vector<int64_t> cols;
    std::vector<uint32_t> values;
    std::vector<std::size_t> starts(static_cast<std::size_t>(shots) + 1);
    out.obs.assign(static_cast<std::size_t>(shots * observables), 0);
    SparseOut tile;
    Interrupt interrupt;
    const auto many = static_cast<std::size_t>(observables);
    for (std::size_t k = 0; k < sections.size(); ++k) {
        const Section& section = sections[k];
        const int64_t size = section.source->tile_shots(), first = at[k] / size;
        int64_t shot = 0, pass = 0;
        for (int64_t t = 0; pass < section.passes; ++t) {
            if (caller) interrupt(1024);
            tile.clear();
            section.source->draw_tile(first + t, section.detectors, section.detectors + observables, isa, tile);
            const int64_t* from = tile.cols.data();
            const uint32_t* own = tile.values.data();
            const uint32_t* obs = tile.obs.data();
            for (int64_t s = 0; s < size && pass < section.passes; ++s, obs += many) {
                const auto fired = static_cast<std::size_t>(tile.counts[static_cast<std::size_t>(s)]);
                if (fired) {
                    const int64_t shift = section.shift + pass * section.step;
                    runs.push_back({shot, cols.size(), fired});
                    ++starts[static_cast<std::size_t>(shot) + 1];
                    for (std::size_t i = 0; i < fired; ++i) cols.push_back(from[i] + shift);
                    from += fired;
                    if (q != 2) {
                        values.insert(values.end(), own, own + fired);
                        own += fired;
                    }
                }
                int64_t* const to = out.obs.data() + static_cast<std::size_t>(shot) * many;
                for (std::size_t o = 0; o < many; ++o)
                    if (obs[o]) to[o] = (to[o] + obs[o]) % q;
                if (++shot == shots) shot = 0, ++pass;
            }
        }
    }
    // The runs by shot. Those of a shot keep their order.
    for (std::size_t s = 1; s < starts.size(); ++s) starts[s] += starts[s - 1];
    std::vector<Run> sorted(runs.size());
    {
        std::vector<std::size_t> next(starts.begin(), starts.end() - 1);
        for (const Run& run : runs) sorted[next[static_cast<std::size_t>(run.shot)]++] = run;
    }
    out.cols.reserve(cols.size());
    if (q != 2) out.values.reserve(cols.size());
    out.sizes.reserve(static_cast<std::size_t>(shots));
    std::vector<int64_t> tail, tail_values;
    for (std::size_t s = 0; s + 1 < starts.size(); ++s) {
        const std::size_t base = out.cols.size();
        for (std::size_t r = starts[s]; r < starts[s + 1]; ++r) {
            merge_in(out, base, cols.data() + sorted[r].first, q == 2 ? nullptr : values.data() + sorted[r].first, sorted[r].size, q, tail,
                     tail_values);
        }
        out.sizes.push_back(static_cast<int64_t>(out.cols.size() - base));
    }
}

// (offsets, detectors, values, observables, first): `shots` shots of the model whose sections are the tuples (EventRows, first
// shot of its stream, passes, shift, step, detectors) of `parts`, as int64 arrays, the observables flat. `first` has the next
// free shot of each stream. The rows depend on `split`, how many threads they are shared out for, and not on how many run.
nb::tuple loop_rows(nb::list parts, int64_t shots, int64_t observables, int64_t split, const std::string& isa_text) {
    Isa isa;
    if (!isa_from_name(isa_text, isa) || !isa_supported(isa)) throw std::invalid_argument("isa \"" + isa_text + "\" is not supported on this CPU");
    if (shots < 1 || observables < 0) throw std::invalid_argument("loop_rows: no shots, or a negative number of observables");
    std::vector<Section> sections;
    int64_t q = 0;
    for (nb::handle part : parts) {
        const nb::tuple entry = nb::cast<nb::tuple>(part);
        const Section section{tile_source_of(entry[0]), nb::cast<int64_t>(entry[1]), nb::cast<int64_t>(entry[2]), nb::cast<int64_t>(entry[3]),
                              nb::cast<int64_t>(entry[4]), nb::cast<int64_t>(entry[5])};
        if (section.source == nullptr) throw std::invalid_argument("loop_rows: a section has no EventRows");
        if (section.passes < 0 || section.first < 0 || section.first % section.source->tile_shots() || (q && q != section.source->dimension()) ||
            section.passes > (INT64_MAX / 4 - section.first) / shots)
            throw std::invalid_argument("loop_rows: the sections do not fit together");
        q = section.source->dimension();
        if (section.passes) sections.push_back(section);
    }
    const int64_t teams = std::clamp<int64_t>(split, 1, shots);
    // Where the shots of each thread begin, in the model and in the streams.
    std::vector<int64_t> begin(static_cast<std::size_t>(teams) + 1);
    std::vector<std::vector<int64_t>> at(static_cast<std::size_t>(teams) + 1);
    for (const Section& section : sections) at[0].push_back(section.first);
    for (int64_t t = 0; t < teams; ++t) {
        const auto i = static_cast<std::size_t>(t);
        begin[i + 1] = shots * (t + 1) / teams;
        for (std::size_t k = 0; k < sections.size(); ++k) at[i + 1].push_back(at[i][k] + sections[k].room(begin[i + 1] - begin[i]));
    }
    for (std::size_t k = 0; k < sections.size(); ++k) {
        const Section& section = sections[k];
        section.source->prepare(section.first, at.back()[k] - section.first, section.detectors, observables);
    }
    std::vector<Rows> rows(static_cast<std::size_t>(teams));
    std::vector<int64_t> offsets{0};
    {
        nb::gil_scoped_release released;
        const auto caller = std::this_thread::get_id();
        on_team(teams, teams, [&](int64_t t) {
            const auto i = static_cast<std::size_t>(t);
            draw(sections, at[i], begin[i + 1] - begin[i], observables, static_cast<uint32_t>(q ? q : 2), isa,
                 std::this_thread::get_id() == caller, rows[i]);
        });
        offsets.reserve(static_cast<std::size_t>(shots) + 1);
        for (const Rows& part : rows)
            for (const int64_t size : part.sizes) offsets.push_back(offsets.back() + size);
        for (std::size_t i = 1; i < rows.size(); ++i) {
            const auto join = [](std::vector<int64_t>& to, std::vector<int64_t>& from) {
                to.insert(to.end(), from.begin(), from.end());
                from = {};
            };
            join(rows[0].cols, rows[i].cols);
            join(rows[0].values, rows[i].values);
            join(rows[0].obs, rows[i].obs);
        }
        if (q <= 2) rows[0].values.assign(rows[0].cols.size(), 1);
    }
    nb::list next;
    for (std::size_t k = 0, used = 0; k < parts.size(); ++k) {
        const nb::tuple entry = nb::cast<nb::tuple>(parts[k]);
        next.append(nb::cast<int64_t>(entry[2]) ? nb::cast(at.back()[used++]) : nb::object(entry[1]));
    }
    return nb::make_tuple(numpy_array<int64_t>(std::move(offsets)), numpy_array<int64_t>(std::move(rows[0].cols)),
                          numpy_array<int64_t>(std::move(rows[0].values)), numpy_array<int64_t>(std::move(rows[0].obs)), next);
}

}  // namespace

void bind_loop_rows(nb::module_& m) {
    using namespace nb::literals;
    m.def("loop_rows", &loop_rows, "sections"_a, "shots"_a, "observables"_a, "split"_a, "isa"_a);
}

}  // namespace sdim_native
