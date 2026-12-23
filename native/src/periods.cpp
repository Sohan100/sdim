// Says whether a circuit's arrays can hold a loop that was written out, for sdim/_periods.py, which
// finds the loops and checks them row by row.
//
// The answer false means that the search of _periods.py finds nothing.  true means only that it may
// find something, so every comparison here may take two rows as equal that the search tells apart,
// and never the other way round.  A circuit without a repeat costs one pass over its rows.
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "circuit_store.hpp"

namespace nb = nanobind;

namespace sdim_native {
namespace {

// The constants of sdim/_periods.py of the same names.
constexpr std::int64_t kWindow = 8, kFraction = 8;

// Whether two parameter values may be read alike.  It runs no Python code.
bool value_may_equal(PyObject* a, PyObject* b, int depth) {
    if (a == b) return true;
    if (Py_TYPE(a) != Py_TYPE(b)) return false;
    if (PyFloat_CheckExact(a)) {
        const double x = PyFloat_AS_DOUBLE(a), y = PyFloat_AS_DOUBLE(b);
        return std::memcmp(&x, &y, sizeof x) == 0;
    }
    if (PyLong_CheckExact(a)) return PyObject_RichCompareBool(a, b, Py_EQ) == 1;
    if (PyUnicode_CheckExact(a)) return PyUnicode_Compare(a, b) == 0;
    if (depth >= 4) return true;
    if (PyTuple_CheckExact(a) || PyList_CheckExact(a)) {
        const Py_ssize_t n = Py_SIZE(a);
        if (n != Py_SIZE(b)) return false;
        PyObject** x = PySequence_Fast_ITEMS(a);
        PyObject** y = PySequence_Fast_ITEMS(b);
        for (Py_ssize_t i = 0; i < n; ++i)
            if (!value_may_equal(x[i], y[i], depth + 1)) return false;
        return true;
    }
    if (PyDict_CheckExact(a)) {
        if (PyDict_GET_SIZE(a) != PyDict_GET_SIZE(b)) return false;
        Py_ssize_t at = 0;
        PyObject *key, *value;
        while (PyDict_Next(a, &at, &key, &value)) {
            if (!PyUnicode_CheckExact(key)) return true;
            PyObject* other = PyDict_GetItem(b, key);
            if (other == nullptr || !value_may_equal(value, other, depth + 1)) return false;
        }
        return true;
    }
    return true;    // arrays and other objects: the search compares them
}

class Rows {
public:
    Rows(const StoreView& view, std::int32_t observable, std::vector<std::int32_t> record_gates)
        : view_(view), observable_(observable), record_gates_(std::move(record_gates)) {}

    std::int64_t count() const { return view_.count; }
    bool barrier(std::int64_t row) const { return view_.rows[row].gate == observable_; }

    // What a row must share with any row equal to it: the gate and the first qudit.
    std::uint64_t key(std::int64_t row) const {
        const std::int64_t start = view_.start(row);
        const std::int64_t first = view_.rows[row].end > start ? view_.qudits.at(start) : -1;
        return (static_cast<std::uint64_t>(first) << 16) ^ static_cast<std::uint32_t>(view_.rows[row].gate);
    }

    bool may_equal(std::int64_t i, std::int64_t j) const {
        const StoreRow &a = view_.rows[i], &b = view_.rows[j];
        if (a.gate != b.gate || (a.kind & 3) != (b.kind & 3)) return false;
        const std::int64_t first = view_.start(i), second = view_.start(j), n = a.end - first;
        if (n != b.end - second) return false;
        for (std::int64_t k = 0; k < n; ++k)
            if (view_.qudits.at(first + k) != view_.qudits.at(second + k)
                || view_.targets.at(first + k) != view_.targets.at(second + k))
                return false;
        return params_may_equal(a, b);
    }

private:
    bool params_may_equal(const StoreRow& a, const StoreRow& b) const {
        const std::int64_t x = a.param, y = b.param;
        if (x >= 0 && y >= 0) {
            // A detector, a feedback or a decision names records, which move from round to round.
            if (std::find(record_gates_.begin(), record_gates_.end(), a.gate) != record_gates_.end()) return true;
            if (x == y) return true;
            if (x >= PyList_GET_SIZE(view_.params) || y >= PyList_GET_SIZE(view_.params)) return true;
            PyObject* p = PyList_GET_ITEM(view_.params, x);
            PyObject* q = PyList_GET_ITEM(view_.params, y);
            // One call may keep its dict and an equal one only the values.
            if (PyDict_CheckExact(p) != PyDict_CheckExact(q)) return true;
            return value_may_equal(p, q, 0);
        }
        if (x == kNoParams && y == kNoParams) return true;
        if (x <= -2 && y <= -2) {
            // Sums of records kept as numbers: as many terms, with the same coefficients.
            const std::int64_t s = -2 - x, t = -2 - y;
            if (s >= view_.term_blocks || t >= view_.term_blocks) return true;
            const std::int64_t from = s ? view_.term_ends[s - 1] : 0, to = t ? view_.term_ends[t - 1] : 0;
            const std::int64_t n = view_.term_ends[s] - from;
            if (n != view_.term_ends[t] - to) return false;
            for (std::int64_t k = 0; k < n; ++k)
                if (view_.terms[2 * (from + k) + 1] != view_.terms[2 * (to + k) + 1]) return false;
            return true;
        }
        // A sum kept as numbers may equal the same sum in a dict.
        if (std::min(x, y) <= -2 && std::max(x, y) >= 0) return true;
        const std::int64_t slot = std::max(x, y);
        if (std::min(x, y) != kNoParams || slot >= PyList_GET_SIZE(view_.params)) return false;
        PyObject* value = PyList_GET_ITEM(view_.params, slot);
        return PyDict_CheckExact(value) && PyDict_GET_SIZE(value) == 0;    // an empty dict is no parameter
    }

    const StoreView& view_;
    std::int32_t observable_;
    std::vector<std::int32_t> record_gates_;
};

struct Anchor {
    std::int64_t row;
    std::int64_t next = 0;      // matches before this row lie in a stretch that was measured
    std::uint64_t key;
};

// Whether the rows [lo, hi), which hold no barrier, may hold a loop that the search reports.
bool stretch_may_loop(const Rows& rows, std::int64_t lo, std::int64_t hi, std::int64_t min_saved) {
    const std::int64_t n = hi - lo, need = std::max(min_saved, n / kFraction);
    if (need > n / 2) return false;
    const std::int64_t window = std::max<std::int64_t>(1, std::min(kWindow, need / 2));
    // The search's probes.  A loop that leaves out `need` rows holds one of them and its window.
    std::vector<Anchor> anchors;
    std::uint64_t filter[4] = {0, 0, 0, 0};
    const auto bit = [](std::uint64_t key) { return static_cast<unsigned>((key * 0x9E3779B97F4A7C15ULL) >> 56); };
    for (std::int64_t i = lo; i < hi - window; i += need - window + 1) {
        Anchor anchor{i};
        anchor.key = rows.key(i);
        anchors.push_back(anchor);
        filter[bit(anchor.key) >> 6] |= std::uint64_t{1} << (bit(anchor.key) & 63);
    }
    // Rows compared while stretches are measured.  Past it the answer is "maybe", which keeps the screen
    // linear where many distances match for a while.
    std::int64_t budget = 8 * n + 4096;
    for (std::int64_t j = lo + 1; j <= hi - window; ++j) {
        const std::uint64_t key = rows.key(j);
        const unsigned at = bit(key);
        if (!(filter[at >> 6] >> (at & 63) & 1)) continue;
        for (Anchor& anchor : anchors) {
            const std::int64_t i = anchor.row;
            if (i >= j || anchor.key != key || j < anchor.next) continue;
            std::int64_t k = 0;
            while (k < window && rows.may_equal(i + k, j + k)) ++k;
            if (k < window) continue;
            const std::int64_t d = j - i;
            // A loop at distance d needs a run of `least` rows around the anchor, which then reaches
            // half of that to one side.  Two rows of each side rule out nearly every other distance.
            const std::int64_t least = (need + d - 1) / d * d, half = (least - 1) / 2;
            const bool ahead = i + half + d < hi && rows.may_equal(i + half, i + half + d)
                               && rows.may_equal(i + half / 2, i + half / 2 + d);
            if (!ahead && !(i - half >= lo && rows.may_equal(i - half, i - half + d)
                            && rows.may_equal(i - half / 2, i - half / 2 + d)))
                continue;
            std::int64_t first = i, last = i + window;
            while (first > lo && rows.may_equal(first - 1, first - 1 + d)) --first;
            while (last + d < hi && rows.may_equal(last, last + d)) ++last;
            const std::int64_t run = last - first;
            if (run >= least) return true;
            budget -= run;
            if (budget < 0) return true;
            if (run >= d) anchor.next = last + d - window + 1;
        }
    }
    return false;
}

bool periods_maybe(nb::handle store, std::int64_t min_saved, std::int32_t observable,
                   std::vector<std::int32_t> record_gates) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    const Rows rows(view, observable, std::move(record_gates));
    std::int64_t lo = 0;
    for (std::int64_t row = 0; row <= rows.count(); ++row) {
        if (row < rows.count() && !rows.barrier(row)) continue;
        if (stretch_may_loop(rows, lo, row, min_saved)) return true;
        lo = row + 1;
    }
    return false;
}

}  // namespace

void bind_periods(nb::module_& m) {
    m.def("periods_maybe", &periods_maybe,
          "Whether a store without loops and odd rows may hold a loop that sdim._periods reports.");
}

}  // namespace sdim_native
