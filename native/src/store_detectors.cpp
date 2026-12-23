// The detectors and observables of a circuit store whose sums of records are held as numbers (rows with
// param <= -2, see native/circuit-store.md), read without making the text of any of them.
#include "circuit_store.hpp"
#include "compile.hpp"
#include "numpy_out.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

constexpr std::int64_t kFar = std::int64_t{1} << 61;

using In = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::object ints(std::vector<std::int64_t>&& values) { return numpy_array<std::int64_t>(std::move(values)); }

// Whether the calls of head h have the one parameter "expr", a sum of terms.
class SumHeads {
public:
    explicit SumHeads(const StoreView& view) : known_(static_cast<std::size_t>(PyList_GET_SIZE(view.heads)), -1) {}
    bool operator()(const StoreView& view, std::int32_t h) {
        if (h < 0 || static_cast<std::size_t>(h) >= known_.size()) return false;
        signed char& known = known_[static_cast<std::size_t>(h)];
        if (known < 0) known = check(PyList_GET_ITEM(view.heads, h)) ? 1 : 0;
        return known != 0;
    }

private:
    static bool check(PyObject* head) {
        if (!PyTuple_CheckExact(head) || PyTuple_GET_SIZE(head) != 6) return false;
        PyObject *keys = PyTuple_GET_ITEM(head, 4), *fixed = PyTuple_GET_ITEM(head, 5);
        return PyTuple_CheckExact(keys) && PyTuple_GET_SIZE(keys) == 1 && PyTuple_CheckExact(fixed)
               && PyTuple_GET_SIZE(fixed) == 1 && PyTuple_GET_ITEM(fixed, 0) == Py_None
               && PyUnicode_CheckExact(PyTuple_GET_ITEM(keys, 0))
               && PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(keys, 0), "expr") == 0;
    }
    std::vector<signed char> known_;
};

// The pairs of block -2 - param: [first, last), or false.
bool block_of(const StoreView& view, std::int64_t param, std::int64_t& first, std::int64_t& last) {
    const std::int64_t block = -2 - param;
    if (param > -2 || block >= view.term_blocks) return false;
    first = block ? view.term_ends[block - 1] : 0;
    last = view.term_ends[block];
    return first >= 0 && first <= last && last <= view.term_ends[view.term_blocks - 1];
}

// (detectors, observables, records) of a store, its loops counted with all their rounds, when the records of
// every detector and observable exist where it stands.  Of one that is not held as numbers, need(its params)
// gives how many it needs, None for the caller's own check.  None where one is out of range or not read.
nb::object store_sums_in_range(nb::handle store, nb::handle need) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    SumHeads sums(view);
    struct Open {
        std::int64_t end, times, before[3];
        std::int64_t from;      // the records before the round of the nearest loop whose rounds share their instructions
    };
    std::vector<Open> open;
    std::int64_t count[3] = {0, 0, 0};      // detectors, observables, records
    for (std::int64_t i = 0;; ++i) {
        while (!open.empty() && i >= open.back().end) {
            const Open& loop = open.back();
            for (int k = 0; k < 3; ++k) {
                const std::int64_t added = count[k] - loop.before[k];
                if (added && loop.times > kFar / added) return nb::none();
                count[k] = loop.before[k] + added * loop.times;
                if (count[k] > kFar) return nb::none();
            }
            open.pop_back();
        }
        if (i >= view.count) break;
        const StoreRow& row = view.rows[i];
        if (row.gate == kLoopGate) {
            if (row.param < 0 || row.body < 0 || row.body > view.count - i - 1) return nb::none();
            if (row.param == 0) {
                i += row.body;
                continue;
            }
            open.push_back({i + 1 + row.body, row.param, {count[0], count[1], count[2]},
                            (row.kind & kSharedRounds) ? count[2] : open.empty() ? 0 : open.back().from});
            continue;
        }
        if (row.gate < 0 || (row.kind & kOddRow)) return nb::none();
        const std::int64_t size = row.end - (i ? view.rows[i - 1].end : 0);
        if (row.gate == 14 || row.gate == 15) count[2] += size;
        if (row.gate != 19 && row.gate != 20) continue;
        std::int64_t first, last;
        if (row.param >= 0) {
            // Python code: the store is read again after it.
            const int gate = row.gate;
            const std::int64_t rows = view.count;
            nb::object needed = need(row_params_to_read(store, i));
            if (!view.read(store.ptr())) throw nb::python_error();
            if (view.count != rows || !PyLong_CheckExact(needed.ptr()) || nb::cast<std::int64_t>(needed) > count[2])
                return nb::none();
            count[gate == 20] += size;
            continue;
        }
        if (size != 1 || !sums(view, row.head) || !block_of(view, row.param, first, last)) return nb::none();
        // A round has at least the records of the first one before it.  In a round that shares its instructions a
        // sum looks back no further than its start (see _check_lookbacks).
        const std::int64_t from = open.empty() ? 0 : open.back().from;
        for (std::int64_t t = first; t < last; ++t) {
            const std::int64_t record = view.terms[2 * t];
            if (record < 0 ? record < from - count[2] : from || record >= count[2]) return nb::none();
        }
        ++count[row.gate == 20];
    }
    return nb::make_tuple(count[0], count[1], count[2]);
}

// The detectors and observables at `positions` of a store with its loops written out, `seen` records before
// each: (the coefficients of each kind of sum as tuples, the kind of each detector, offsets, records,
// logical).  None unless each is a sum held as numbers of one or more different records that exist there.
nb::object store_sums(nb::handle store, In positions, In seen) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    const std::size_t n = positions.shape(0);
    if (seen.shape(0) != n) return nb::none();
    SumHeads sums(view);
    std::map<std::vector<std::int64_t>, std::int64_t> kinds;
    std::vector<const std::vector<std::int64_t>*> shapes;
    std::vector<std::int64_t> kind_of(n), offsets{0}, records, coefs, sorted;
    std::vector<std::uint8_t> logical(n);
    std::int64_t i = 0, start = 0;
    for (std::size_t k = 0; k < n; ++k) {
        const std::int64_t at = positions.data()[k];
        while (i < view.count && view.rows[i].end <= at) start = view.rows[i++].end;
        if (i >= view.count || at != start || view.rows[i].end != at + 1) return nb::none();
        const StoreRow& row = view.rows[i];
        std::int64_t first, last;
        if ((row.gate != 19 && row.gate != 20) || (row.kind & kOddRow) || !sums(view, row.head)
            || !block_of(view, row.param, first, last) || first == last)
            return nb::none();
        coefs.clear();
        sorted.clear();
        for (std::int64_t t = first; t < last; ++t) {
            const std::int64_t record = view.terms[2 * t] + seen.data()[k];      // a lookback
            if (record < 0 || record >= seen.data()[k]) return nb::none();
            records.push_back(record);
            sorted.push_back(record);
            coefs.push_back(view.terms[2 * t + 1]);
        }
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) return nb::none();
        const auto [found, fresh] = kinds.try_emplace(coefs, static_cast<std::int64_t>(shapes.size()));
        if (fresh) shapes.push_back(&found->first);
        kind_of[k] = found->second;
        offsets.push_back(static_cast<std::int64_t>(records.size()));
        logical[k] = row.gate == 20;
    }
    nb::list made;
    for (const auto* shape : shapes) {
        nb::list some;
        for (const std::int64_t c : *shape) some.append(c);
        made.append(nb::tuple(some));
    }
    return nb::make_tuple(made, ints(std::move(kind_of)), ints(std::move(offsets)), ints(std::move(records)),
                          numpy_bools(std::move(logical)));
}

// The linear rows of _DetectorProgram, (detectors, observables), of detectors whose sums are of the given
// kinds: a detector of kind k reads widths[k] records, whose coefficients follow those of the kinds before in
// coefs, at rows[record]. None for another number of records, or a record without a row.
nb::object sum_rows(In kind_of, In offsets, In records, nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu> logical,
                    In widths, In coefs, In rows) {
    const std::int64_t n = static_cast<std::int64_t>(kind_of.shape(0)), kinds = static_cast<std::int64_t>(widths.shape(0));
    if (offsets.shape(0) != kind_of.shape(0) + 1 || logical.shape(0) != kind_of.shape(0)) return nb::none();
    std::vector<std::int64_t> first(static_cast<std::size_t>(kinds) + 1, 0);
    for (std::int64_t k = 0; k < kinds; ++k) {
        if (widths.data()[k] < 0) return nb::none();
        first[k + 1] = first[k] + widths.data()[k];
    }
    if (first[kinds] != static_cast<std::int64_t>(coefs.shape(0)) || offsets.data()[0] != 0
        || offsets.data()[n] != static_cast<std::int64_t>(records.shape(0)))
        return nb::none();
    std::int64_t count[2] = {0, 0}, terms[2] = {0, 0};
    for (std::int64_t i = 0; i < n; ++i) {
        const std::int64_t k = kind_of.data()[i], size = offsets.data()[i + 1] - offsets.data()[i];
        if (k < 0 || k >= kinds || size != widths.data()[k]) return nb::none();
        ++count[logical.data()[i]];
        terms[logical.data()[i]] += size;
    }
    nb::object made[2];
    for (int which = 0; which < 2; ++which) {
        if (!count[which]) {
            made[which] = nb::none();
            continue;
        }
        const auto width = static_cast<std::size_t>(count[which]), size = static_cast<std::size_t>(terms[which]);
        RawArray<std::int64_t> ends(width + 1), row(size), coef(size), consts(width), columns(width);
        ends[0] = 0;
        std::size_t c = 0, t = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            if (logical.data()[i] != (which == 1)) continue;
            const std::int64_t* from = coefs.data() + first[kind_of.data()[i]];
            for (std::int64_t j = offsets.data()[i]; j < offsets.data()[i + 1]; ++j, ++t) {
                const std::int64_t record = records.data()[j];
                if (record < 0 || record >= static_cast<std::int64_t>(rows.shape(0))) return nb::none();
                row[t] = rows.data()[record];
                coef[t] = *from++;
            }
            consts[c] = 0;
            columns[c] = static_cast<std::int64_t>(c);
            ends[++c] = static_cast<std::int64_t>(t);
        }
        made[which] = nb::make_tuple(numpy_array<std::int64_t>(std::move(ends), width + 1),
                                     numpy_array<std::int64_t>(std::move(row), size),
                                     numpy_array<std::int64_t>(std::move(coef), size),
                                     numpy_array<std::int64_t>(std::move(consts), width),
                                     numpy_array<std::int64_t>(std::move(columns), width));
    }
    return nb::make_tuple(made[0], made[1]);
}

}  // namespace

void bind_store_detectors(nb::module_& m) {
    m.def("store_sums_in_range", &store_sums_in_range, "store"_a, "need"_a);
    m.def("sum_rows", &sum_rows, "kind_of"_a.noconvert(), "offsets"_a.noconvert(), "records"_a.noconvert(),
          "logical"_a.noconvert(), "widths"_a.noconvert(), "coefs"_a.noconvert(), "rows"_a.noconvert());
    m.def("store_sums", &store_sums, "store"_a, "positions"_a.noconvert(), "seen"_a.noconvert());
}

}  // namespace sdim_native
