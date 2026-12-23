// The rows of a model in one call, for sdim._dem_event_sampler: the plan of sdim._poisson_build and its EventRows, without
// a NumPy array for each part of the plan.
#include "poisson_rows.hpp"

#include <stdexcept>

#include "model_store.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

// An EventRows, or None for a model that build_plan takes, or refuses. `columns` are those of a ModelStore, and `rules`
// are what sdim._poisson_build._native_plan passes to poisson_plan.
nb::object event_rows_of_model(nb::handle columns, int64_t q, int64_t width, int64_t shots, int64_t block_sources,
                               uint64_t limit, int rate_span, int64_t class_cells, int64_t per_word, nb::handle rates,
                               nb::object slow_counts, int64_t stride, uint64_t start, uint64_t gamma,
                               uint64_t stream, uint64_t nprime) {
    ModelColumnsView model;
    EventArrays arrays;
    if (shots < 1 || (shots & (shots - 1)) != 0 || stride < 1 || block_sources < 1 || per_word < 1 ||
        rate_span < 0 || rate_span > 128 || class_cells < 1) {
        throw std::invalid_argument("these are not the rules of a plan");
    }
    if (!model.read(columns.ptr()) ||
        !plan_of_columns(model, {q, width, shots, block_sources, limit, rate_span, class_cells, per_word, rates,
                                 slow_counts}, arrays)) {
        return nb::none();
    }
    return make_event_rows(std::move(arrays), std::move(slow_counts), shots, stride, start, gamma, stream,
                           static_cast<uint64_t>(q), nprime, per_word);
}

}  // namespace

void bind_poisson_new(nb::module_& m) {
    m.def("event_rows_of_model", &event_rows_of_model, "columns"_a, "q"_a, "width"_a, "shots"_a, "block_sources"_a,
          "limit"_a, "rate_span"_a, "class_cells"_a, "per_word"_a, "rates"_a, "slow_counts"_a,
          "stride"_a, "start"_a, "gamma"_a, "stream"_a, "nprime"_a);
}

}  // namespace sdim_native
