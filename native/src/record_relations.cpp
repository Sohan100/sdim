// The relations between the records of a circuit without noise at each q, with the search of record_search.hpp, and what Python calls of it.
#include "compile.hpp"
#include "numpy_out.hpp"
#include "record_search.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class T, class Of = std::identity>
nb::object as_array(const std::vector<T>& v, Of of = {}) {
    auto kept = std::make_unique<std::vector<int64_t>>(v.size());
    std::ranges::transform(v, kept->begin(), of);
    int64_t* data = kept->data();
    const size_t size = kept->size();
    nb::capsule owner(kept.release(), [](void* p) noexcept { delete static_cast<std::vector<int64_t>*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(data, {size}, owner));
}

// The number of records of the gates, whose arguments are checked for `name`.
int64_t checked_records(const char* name, bool good, int64_t n, int64_t q, const I64& gates, const I64& factors) {
    const size_t count = gates.shape(0) / 3;
    const auto inside = [](int64_t v, int64_t end) { return v >= 0 && v < end; };
    good = good && n >= 0 && n < int64_t{1} << 31 && q >= 2 && q < int64_t{1} << 31 && gates.shape(0) % 3 == 0 &&
           factors.shape(0) % 2 == 0;
    int64_t records = 0;
    for (size_t i = 0; good && i < count; ++i) {
        const int64_t* g = gates.data() + 3 * i;
        const bool two = g[0] >= kCnot && g[0] <= kSwap;
        good = inside(g[1], n) && inside(g[2], two ? n : g[0] == kMul ? static_cast<int64_t>(factors.shape(0) / 2) : 1) &&
               !(two && g[1] == g[2]);
        records += g[0] >= kM && g[0] <= kReset;
    }
    for (size_t i = 0; good && i < factors.shape(0); ++i) good = inside(factors.data()[i], q);
    if (!good) throw nb::value_error((std::string(name) + ": the arguments are not valid").c_str());
    return records;
}

// search(ring) with the type of the rows at q > 2.
template <class F>
auto with_ring(int64_t q, F search) {
    if (q == 3) return search(std::type_identity<Trits>{});
    if (q < 128) return search(std::type_identity<Values<uint8_t>>{});
    if (q < 1 << 15) return search(std::type_identity<Values<uint16_t>>{});
    return search(std::type_identity<Values<uint32_t>>{});
}

// Without the GIL. Both throw Interrupted for a signal.
SearchEnd search_relations(int64_t n, int64_t q, const GateList& gates, const int64_t* factors, int64_t records, const SearchLimits& limits,
                           size_t large, Isa isa, Relations& out, size_t* skipped = nullptr) {
    if (q == 2) return search_bits(n, gates, factors, records, limits, large, isa, out, skipped);
    try {
        return with_ring(q, [&]<class Ring>(std::type_identity<Ring>) {
            return search_rows<Ring>(n, q, gates, factors, records, limits, large, isa, out, skipped);
        });
    } catch (const Raised&) {     // of this file only
        throw Interrupted{};
    }
}

bool probe_gates(int64_t n, int64_t q, const GateList& gates, const int64_t* factors, int64_t records, int64_t most, int64_t each,
                 int64_t some) {
    if (q == 2) return probe_bits(n, gates, factors, records, most, each, some);
    try {
        return with_ring(q, [&]<class Ring>(std::type_identity<Ring>) { return probe_rows<Ring>(n, q, gates, factors, records, most, each, some); });
    } catch (const Raised&) {
        throw Interrupted{};
    }
}

// The relations as columns (ends, records, factors, constants), each with its leading record last and the factor 1 there,
// for qudits that start in |0>. Or None if they have more than `most_terms` terms, and an
// empty tuple if the fills clear more than `most_clearing` entries, which the numba kernel counts too. `gates` and `factors` are
// those of FrameForward.load.
// `large` and `isa` are for tests, see Search. Neither changes the relations.
// `guard` has most, each and records of tangled_records. If that is true the answer is None.
// With `rounds` it looks for rounds that repeat, as find_relations does, and gives the number of gates that it skipped too.
nb::object record_relations(int64_t n, int64_t q, I64 gates, I64 factors, int64_t most_terms, int64_t most_solving,
                            int64_t most_clearing, int64_t large, const std::string& isa_text, bool rounds,
                            const std::tuple<int64_t, int64_t, int64_t>& guard) {
    const auto [reached, each, probed] = guard;
    const int64_t records = checked_records(
        "record_relations", most_terms >= 0 && most_solving >= 0 && most_clearing >= 0 && large >= 0 && reached >= 0 &&
                            reached < int64_t{1} << 40 && each >= 0 && each < int64_t{1} << 20 && probed >= 0, n, q, gates, factors);
    Isa isa = best_isa();
    if (!isa_text.empty() && (!isa_from_name(isa_text, isa) || !isa_supported(isa))) {
        throw nb::value_error("record_relations: this machine has no such instruction set");
    }
    GateList list;
    list.count = gates.shape(0) / 3;
    list.rows = gates.data();
    std::vector<GatePair> pairs;
    std::vector<GateRun> runs;
    if (rounds) {
        for (size_t i = 0; i < list.count; ++i) {
            const int64_t* const gate = list.rows + 3 * i;
            pairs.push_back({static_cast<uint32_t>(gate[1]), static_cast<uint32_t>(gate[2])});
            if (runs.empty() || runs.back().code != gate[0]) runs.push_back({static_cast<uint32_t>(gate[0]), 0});
            runs.back().end = i + 1;
        }
        list = {list.count, pairs.data(), runs.data(), runs.size(), nullptr};
    }
    const SearchLimits most{most_terms, most_solving, most_clearing, reached, each, probed};
    size_t skipped = 0;
    Relations found;
    SearchEnd end;
    try {
        nb::gil_scoped_release unlocked;
        end = search_relations(n, q, list, factors.data(), records, most, static_cast<size_t>(large), isa,
                               found, &skipped);
    } catch (const Interrupted&) {
        throw nb::python_error();
    }
    if (end == SearchEnd::costly) return nb::make_tuple();
    if (end == SearchEnd::too_long) return nb::none();
    nb::object ends = as_array(found.ends), constants = as_array(found.constants);
    nb::object rows = as_array(found.terms, &sum_texts::Term::row), kept = as_array(found.terms, &sum_texts::Term::coef);
    if (rounds) return nb::make_tuple(ends, rows, kept, constants, skipped);
    return nb::make_tuple(ends, rows, kept, constants);
}

// Whether the sums of the last `records` records, or of all if there are fewer, are so long and so many that the search is
// not worth it: see Search::probe.
bool tangled_records(int64_t n, int64_t q, I64 gates, I64 factors, int64_t most, int64_t each, int64_t records) {
    const int64_t all = checked_records("tangled_records", most >= 0 && most < int64_t{1} << 40 && each >= 0 &&
                                        each < int64_t{1} << 20 && records >= 0, n, q, gates, factors);
    GateList list;
    list.count = gates.shape(0) / 3;
    list.rows = gates.data();
    try {
        nb::gil_scoped_release unlocked;
        return probe_gates(n, q, list, factors.data(), all, most, each, std::min(all, records));
    } catch (const Interrupted&) {
        throw nb::python_error();
    }
}

}  // namespace

SearchEnd find_relations(int64_t n, int64_t q, const GateList& gates, const int64_t* factors, int64_t records, const SearchLimits& limits,
                         Relations& out) {
    return search_relations(n, q, gates, factors, records, limits, kLarge, best_isa(), out);
}

bool tangled_gates(int64_t n, int64_t q, const GateList& gates, const int64_t* factors, int64_t records, int64_t most, int64_t each,
                   int64_t some) {
    return probe_gates(n, q, gates, factors, records, most, each, some);
}

void bind_record_relations(nb::module_& m) {
    m.def("tangled_records", &tangled_records, "n"_a, "q"_a, "gates"_a, "factors"_a, "most"_a, "each"_a, "records"_a);
    m.def("record_relations", &record_relations, "n"_a, "q"_a, "gates"_a, "factors"_a, "most_terms"_a, "most_solving"_a,
          "most_clearing"_a = std::numeric_limits<int64_t>::max(), "large"_a = static_cast<int64_t>(kLarge), "isa"_a = "",
          "rounds"_a = false, "guard"_a = std::tuple<int64_t, int64_t, int64_t>(0, 0, 0));
}

}  // namespace sdim_native
