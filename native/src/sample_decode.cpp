// Draws the shots of an error model, decodes them and counts the logical errors, tile by tile (docs/design/sample-and-decode.md).
//
// The rows are those that EventRows.sparse gives, and the predictions those of the decoder's own call for the same rows.
// Shots that the decoder leaves come back as sparse rows, and Python decodes them.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cpu.hpp"
#include "interrupt.hpp"
#include "poisson_sparse.hpp"
#include "shot_decoder.hpp"
#include "team.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using Mask = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Predictions = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// Predicts 0, as shepherd's "none" decoder.
class ZeroDecoder final : public ShotDecoder {
public:
    explicit ZeroDecoder(int64_t observables) : observables_(observables) {}
    bool decode(const int64_t*, const uint32_t*, std::size_t, int64_t* out) override {
        std::fill_n(out, observables_, int64_t{0});
        return true;
    }

private:
    int64_t observables_;
};

// The shots of a tile that the decoder left.
struct Left {
    int64_t tile = 0;
    std::vector<int64_t> shots, sizes, cols;    // sizes: the number of fired detectors of each shot
    std::vector<uint32_t> values, obs;
};

// What a thread keeps from tile to tile.
struct Work {
    SparseOut rows;
    std::unique_ptr<ShotDecoder> decoder;
    std::vector<int64_t> predicted;
    Interrupt interrupt;
    int64_t errors = 0, discards = 0, large = 0;
};

template <class To, class From>
nb::object array_of(const std::vector<From>& values) {
    auto kept = std::make_unique<std::vector<To>>(values.begin(), values.end());
    auto* const at = kept.get();
    nb::capsule owner(at, [](void* p) noexcept { delete static_cast<std::vector<To>*>(p); });
    kept.release();
    return nb::cast(nb::ndarray<nb::numpy, To, nb::ndim<1>>(at->data(), {at->size()}, owner));
}

// The shots first .. first + n - 1 of the stream of `rows`. `tables` are those of a decoder, or None for predictions of 0, and
// `limits` belong to them. A shot with a fired detector in `mask` is a discard, which is not decoded. `out` gets the predictions,
// and its rows of discards and of shots that are left stay as they are.
// Returns (errors, discards, large, shots, offsets, detectors, values, observables), the last five for the shots that are left,
// by their number in the call.
nb::tuple sample_decode(nb::handle rows, nb::handle tables, int64_t max_cells, int64_t limit, int64_t cap, int64_t first, int64_t n,
                        int64_t q, int64_t detectors, int64_t observables, std::optional<Mask> mask, std::optional<Predictions> out,
                        int64_t threads, const std::string& isa_text) {
    Isa isa;
    if (!isa_from_name(isa_text, isa) || !isa_supported(isa)) {
        throw std::invalid_argument("isa \"" + isa_text + "\" is not supported on this CPU");
    }
    TileSource* const source = tile_source_of(rows);
    if (source == nullptr) throw std::invalid_argument("sample_decode: rows must be an EventRows");
    DecoderKind kind;
    if (tables.is_none()) {
        kind.q = q, kind.detectors = detectors, kind.observables = observables;
        kind.make = [observables] { return std::make_unique<ZeroDecoder>(observables); };
    } else if (!growth_decoder(tables, max_cells, limit, cap, kind) && !match_decoder(tables, kind)) {
        throw std::invalid_argument("sample_decode: not the tables of a decoder");
    }
    if (kind.q != q || source->dimension() != q || kind.detectors != detectors || kind.observables != observables) {
        throw std::invalid_argument("sample_decode: the decoder and the rows are of different models");
    }
    if ((mask && static_cast<int64_t>(mask->shape(0)) != detectors) ||
        (out && (static_cast<int64_t>(out->shape(0)) != n || static_cast<int64_t>(out->shape(1)) != observables))) {
        throw std::invalid_argument("sample_decode: an array of the wrong shape");
    }
    // The threads read them without the GIL, whatever the decoder does meanwhile.
    const nb::object kept = nb::borrow(tables);
    source->prepare(first, n, detectors, observables);      // checks the numbers too
    const bool* const dropped = mask ? mask->data() : nullptr;
    int64_t* const to = out ? out->data() : nullptr;
    int64_t errors = 0, discards = 0, large = 0;
    std::vector<Left> left;
    if (n > 0) {
        nb::gil_scoped_release release;
        const int64_t size = source->tile_shots(), begin = first / size, end = (first + n - 1) / size + 1;
        std::mutex lock;        // of the two lists
        std::vector<std::unique_ptr<Work>> idle;
        const auto caller = std::this_thread::get_id();
        const auto columns = static_cast<std::size_t>(observables);
        on_team(end - begin, threads, [&](int64_t task) {
            std::unique_ptr<Work> work;
            {
                const std::lock_guard<std::mutex> hold(lock);
                if (!idle.empty()) {
                    work = std::move(idle.back());
                    idle.pop_back();
                }
            }
            if (!work) {
                work = std::make_unique<Work>();
                work->decoder = kind.make();
                work->predicted.resize(columns);
            }
            Work& w = *work;
            Left rest;
            rest.tile = task;
            const int64_t tile = begin + task, base = tile * size - first;     // the number of the tile's first shot in the call
            w.rows.clear();
            source->draw_tile(tile, detectors, detectors + observables, isa, w.rows);
            const int64_t* cols = w.rows.cols.data();
            const uint32_t* values = q == 2 ? nullptr : w.rows.values.data();
            const uint32_t* obs = w.rows.obs.data();
            for (int64_t s = 0; s < size; ++s, obs += columns) {
                const auto fired = static_cast<std::size_t>(w.rows.counts[static_cast<std::size_t>(s)]);
                const int64_t* const at = cols;
                const uint32_t* const own = values;
                cols += fired;
                if (values) values += fired;
                const int64_t shot = base + s;
                if (shot < 0 || shot >= n) continue;
                if (dropped && std::any_of(at, at + fired, [&](int64_t c) { return dropped[c]; })) {
                    ++w.discards;
                    continue;
                }
                // Python runs the handlers of signals in one thread only, which can be this call's.
                if (std::this_thread::get_id() == caller) w.interrupt(fired);
                if (!w.decoder->decode(at, own, fired, w.predicted.data())) {
                    rest.shots.push_back(shot);
                    rest.sizes.push_back(static_cast<int64_t>(fired));
                    rest.cols.insert(rest.cols.end(), at, at + fired);
                    if (own) rest.values.insert(rest.values.end(), own, own + fired);
                    rest.obs.insert(rest.obs.end(), obs, obs + columns);
                    continue;
                }
                w.large += w.decoder->large();
                w.errors += !std::equal(w.predicted.begin(), w.predicted.end(), obs,
                                        [](int64_t a, uint32_t b) { return a == static_cast<int64_t>(b); });
                if (to) std::copy(w.predicted.begin(), w.predicted.end(), to + static_cast<std::size_t>(shot) * columns);
            }
            const std::lock_guard<std::mutex> hold(lock);
            if (!rest.shots.empty()) left.push_back(std::move(rest));
            idle.push_back(std::move(work));
        });
        for (const auto& work : idle) {
            errors += work->errors;
            discards += work->discards;
            large += work->large;
        }
        std::sort(left.begin(), left.end(), [](const Left& a, const Left& b) { return a.tile < b.tile; });
    }
    std::vector<int64_t> shots, offsets{0}, cols;
    std::vector<uint32_t> values, obs;
    for (const Left& part : left) {
        shots.insert(shots.end(), part.shots.begin(), part.shots.end());
        for (const int64_t fired : part.sizes) offsets.push_back(offsets.back() + fired);
        cols.insert(cols.end(), part.cols.begin(), part.cols.end());
        values.insert(values.end(), part.values.begin(), part.values.end());
        obs.insert(obs.end(), part.obs.begin(), part.obs.end());
    }
    if (q == 2) values.assign(cols.size(), 1);
    return nb::make_tuple(errors, discards, large, array_of<int64_t>(shots), array_of<int64_t>(offsets), array_of<int64_t>(cols),
                          array_of<int64_t>(values), array_of<int64_t>(obs));
}

}  // namespace

void bind_sample_decode(nb::module_& m) {
    m.def("sample_decode", &sample_decode, "rows"_a, "tables"_a.none(), "max_cells"_a, "limit"_a, "cap"_a, "first"_a, "n"_a, "q"_a,
          "detectors"_a, "observables"_a, "mask"_a.noconvert().none(), "out"_a.noconvert().none(), "threads"_a, "isa"_a);
}

}  // namespace sdim_native
