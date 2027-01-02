// The rows of a model in one call, for sdim._dem_event_sampler: the plan of sdim._poisson_build and its EventRows, without
// a NumPy array for each part of the plan.
#include "poisson_rows.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "compile.hpp"
#include "model_store.hpp"
#include "numpy_out.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

// The most shots of a tile (MOST_TILE_SHOTS of sdim._poisson_plan).
constexpr int64_t kMostTileShots = 4096;

// What sdim._poisson_build._row_rules and _plan_rules say about a model, and the key of its stream.
struct RowRules {
    int64_t q, width, shots, block_sources;
    uint64_t limit;
    int rate_span;
    int64_t class_cells, per_word;
    nb::object rates, slow_counts;
    int64_t stride;
    uint64_t start, gamma, stream, nprime;
};

// An EventRows, or None if plan(rules, arrays) is false.
template <class Plan>
nb::object rows_of(const RowRules& r, const Plan& plan) {
    EventArrays arrays;
    if (r.shots < 1 || r.shots > kMostTileShots || (r.shots & (r.shots - 1)) != 0 || r.stride < 1 ||
        r.stride > INT64_MAX / r.shots || r.block_sources < 1 || r.per_word < 1 ||
        r.rate_span < 0 || r.rate_span > 128 || r.class_cells < 1) {
        throw std::invalid_argument("these are not the rules of a plan");
    }
    if (!plan(EventRules{r.q, r.width, r.shots, r.block_sources, r.limit, r.rate_span, r.class_cells, r.per_word, r.rates,
                         r.slow_counts}, arrays)) {
        return nb::none();
    }
    return make_event_rows(std::move(arrays), r.slow_counts, r.shots, r.stride, r.start, r.gamma, r.stream,
                           static_cast<uint64_t>(r.q), r.nprime, r.per_word);
}

// `columns` are those of a ModelStore, and `tables` are the arrays of a TableStore or None. None for a model that build_plan
// takes, or refuses.
nb::object event_rows_of_model(nb::handle columns, int64_t q, int64_t width, int64_t shots, int64_t block_sources,
                               uint64_t limit, int rate_span, int64_t class_cells, int64_t per_word, nb::object rates,
                               nb::object slow_counts, int64_t stride, uint64_t start, uint64_t gamma,
                               uint64_t stream, uint64_t nprime, nb::handle tables) {
    return rows_of({q, width, shots, block_sources, limit, rate_span, class_cells, per_word, std::move(rates),
                           std::move(slow_counts), stride, start, gamma, stream, nprime},
                   [&](const EventRules& rules, EventArrays& arrays) {
                       ModelColumnsView model;
                       TableArrays tabled;
                       const bool any = !tables.is_none();
                       return model.read(columns.ptr()) && (!any || tabled.read(tables, model.n_mech)) &&
                              plan_of_columns(model, any ? &tabled : nullptr, rules, arrays);
                   });
}

// A copy of a list in the bytes that unpacked_columns reads: the numbers of mechanisms, generators and entries and the
// bytes of a coefficient, then the arrays. There are no coefficients if all are 1.
nb::object packed_columns(const ListCopy& c) {
    const size_t n = c.probability.size(), rows = c.offset.size() - 1, entries = c.target.size();
    const int64_t head[4] = {static_cast<int64_t>(n), static_cast<int64_t>(rows), static_cast<int64_t>(entries),
                             c.ones ? 0 : 4};
    const size_t size = sizeof head + 8 * n + 4 * (n + 1 + rows + 1 + entries + (c.ones ? 0 : entries));
    nb::object out = nb::steal(PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(size)));
    if (!out.is_valid()) {
        throw nb::python_error();
    }
    char* to = PyBytes_AS_STRING(out.ptr());
    const auto put = [&](const void* from, size_t bytes) {
        if (bytes) {
            std::memcpy(to, from, bytes);
        }
        to += bytes;
    };
    put(head, sizeof head);
    put(c.probability.data(), 8 * n);
    put(c.first.data(), 4 * (n + 1));
    put(c.offset.data(), 4 * (rows + 1));
    put(c.target.data(), 4 * entries);
    put(c.value.data(), c.ones ? 0 : 4 * entries);
    return out;
}

// The five arrays of a ModelStore from packed_columns.
nb::object unpacked_columns(nb::bytes packed) {
    int64_t head[4];
    const char* from = packed.c_str();
    if (packed.size() < sizeof head) {
        throw std::invalid_argument("these are not packed columns");
    }
    std::memcpy(head, from, sizeof head);
    from += sizeof head;
    const auto n = static_cast<size_t>(head[0]), rows = static_cast<size_t>(head[1]), entries = static_cast<size_t>(head[2]);
    if (head[0] < 0 || head[1] < 0 || head[2] < 0 || std::max({n, rows, entries}) > INT32_MAX ||
        (head[3] != 0 && head[3] != 4) ||
        packed.size() != sizeof head + 8 * n + 4 * (n + 1 + rows + 1 + entries + (head[3] ? entries : 0))) {
        throw std::invalid_argument("these are not packed columns");
    }
    RawArray<double> probability(n);
    std::memcpy(probability.data.get(), from, 8 * n);
    from += 8 * n;
    const auto take = [&](size_t count) {
        RawArray<int64_t> out(count);
        for (size_t i = 0; i < count; ++i) {
            int32_t x;
            std::memcpy(&x, from, 4);
            from += 4;
            out[i] = x;
        }
        return numpy_array<int64_t>(std::move(out), count);
    };
    nb::object first = take(n + 1), offset = take(rows + 1), target = take(entries), value;
    if (head[3]) {
        value = take(entries);
    } else {
        RawArray<int64_t> ones(entries);
        std::fill_n(ones.data.get(), entries, int64_t{1});
        value = numpy_array<int64_t>(std::move(ones), entries);
    }
    return nb::make_tuple(numpy_array<double>(std::move(probability), n), first, offset, target, value);
}

// (the EventRows, packed_columns) for a list of mechanisms, or None for one that plan_of_list does not take.
nb::object event_rows_of_list(nb::handle mechanisms, nb::handle type, int64_t q, int64_t width, int64_t shots,
                              int64_t block_sources, uint64_t limit, int rate_span, int64_t class_cells,
                              int64_t per_word, nb::object rates, nb::object slow_counts, int64_t stride,
                              uint64_t start, uint64_t gamma, uint64_t stream, uint64_t nprime) {
    // A thread keeps the arrays for its next list. They are taken from it, since reading a list can run Python code.
    thread_local ListCopy kept;
    ListCopy copy = std::exchange(kept, ListCopy{});
    const nb::object rows = rows_of({q, width, shots, block_sources, limit, rate_span, class_cells, per_word,
                                     std::move(rates), std::move(slow_counts), stride, start, gamma, stream, nprime},
                                    [&](const EventRules& rules, EventArrays& arrays) {
                                        return plan_of_list(mechanisms, type, rules, arrays, copy);
                                    });
    if (rows.is_none()) {
        return rows;
    }
    nb::object out = nb::make_tuple(rows, packed_columns(copy));
    if (copy.bytes() <= size_t{1} << 21) {
        kept = std::move(copy);
    }
    return out;
}

}  // namespace

void bind_poisson_new(nb::module_& m) {
    m.def("event_rows_of_model", &event_rows_of_model, "columns"_a, "q"_a, "width"_a, "shots"_a, "block_sources"_a,
          "limit"_a, "rate_span"_a, "class_cells"_a, "per_word"_a, "rates"_a, "slow_counts"_a,
          "stride"_a, "start"_a, "gamma"_a, "stream"_a, "nprime"_a, "tables"_a.none() = nb::none());
    m.def("event_rows_of_list", &event_rows_of_list, "mechanisms"_a, "mechanism_type"_a, "q"_a, "width"_a, "shots"_a,
          "block_sources"_a, "limit"_a, "rate_span"_a, "class_cells"_a, "per_word"_a, "rates"_a, "slow_counts"_a,
          "stride"_a, "start"_a, "gamma"_a, "stream"_a, "nprime"_a);
    m.def("unpacked_columns", &unpacked_columns, "packed"_a);
}

}  // namespace sdim_native
