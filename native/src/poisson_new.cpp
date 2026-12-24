// The rows of a model in one call, for sdim._dem_event_sampler: the plan of sdim._poisson_build and its EventRows, without
// a NumPy array for each part of the plan.
#include "poisson_rows.hpp"

#include <stdexcept>
#include <vector>

#include "compile.hpp"
#include "model_store.hpp"
#include "numpy_out.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

// The most shots of a tile (sdim._poisson_plan.tile_shots).
constexpr int64_t kMostTileShots = 1024;

// The columns of a ModelStore with the mechanisms of a list, all instances of `type` without a table, whose
// probabilities are floats and whose targets and coefficients are ints of 64 bits. None for any other list.
nb::object model_columns(nb::handle mechanisms, nb::handle type) {
    PyObject* list = mechanisms.ptr();
    if (!PyList_CheckExact(list) || !PyType_Check(type.ptr())) {
        return nb::none();
    }
    const nb::object names[3] = {nb::steal(PyUnicode_InternFromString("probability")),
                                 nb::steal(PyUnicode_InternFromString("table")),
                                 nb::steal(PyUnicode_InternFromString("generators"))};
    const getattrofunc get = reinterpret_cast<PyTypeObject*>(type.ptr())->tp_getattro;
    if (!names[0].is_valid() || !names[1].is_valid() || !names[2].is_valid() || get == nullptr) {
        PyErr_Clear();
        return nb::none();
    }
    const Py_ssize_t n = PyList_GET_SIZE(list);
    std::vector<double> probability;
    std::vector<int64_t> first{0}, offset{0}, target, coefficient;
    probability.reserve(static_cast<size_t>(n));
    first.reserve(static_cast<size_t>(n) + 1);
    offset.reserve(static_cast<size_t>(n) + 1);
    target.reserve(2 * static_cast<size_t>(n));
    coefficient.reserve(2 * static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        // Reading a field can run Python code that changes the list.
        if (PyList_GET_SIZE(list) != n || reinterpret_cast<PyObject*>(Py_TYPE(PyList_GET_ITEM(list, i))) != type.ptr()) {
            return nb::none();
        }
        const nb::object mechanism = nb::borrow(PyList_GET_ITEM(list, i));
        const nb::object p = nb::steal(get(mechanism.ptr(), names[0].ptr()));
        const nb::object table = p.is_valid() ? nb::steal(get(mechanism.ptr(), names[1].ptr())) : nb::object();
        const nb::object rows = table.is_valid() ? nb::steal(get(mechanism.ptr(), names[2].ptr())) : nb::object();
        if (!rows.is_valid()) {
            PyErr_Clear();
            return nb::none();
        }
        if (!PyFloat_CheckExact(p.ptr()) || !table.is_none() || !PyList_CheckExact(rows.ptr())) {
            return nb::none();
        }
        probability.push_back(PyFloat_AS_DOUBLE(p.ptr()));
        for (Py_ssize_t g = 0; g < PyList_GET_SIZE(rows.ptr()); ++g) {
            PyObject* row = PyList_GET_ITEM(rows.ptr(), g);
            if (!PyDict_CheckExact(row)) {
                return nb::none();
            }
            Py_ssize_t at = 0;
            PyObject *key, *value;
            while (PyDict_Next(row, &at, &key, &value)) {
                int64_t t, c;
                if (!instruction_int64(key, t) || !instruction_int64(value, c)) {
                    return nb::none();
                }
                target.push_back(t);
                coefficient.push_back(c);
            }
            offset.push_back(static_cast<int64_t>(target.size()));
        }
        first.push_back(static_cast<int64_t>(offset.size()) - 1);
    }
    return nb::make_tuple(numpy_array(std::move(probability)), numpy_array(std::move(first)),
                          numpy_array(std::move(offset)), numpy_array(std::move(target)),
                          numpy_array(std::move(coefficient)));
}

// An EventRows, or None for a model that build_plan takes, or refuses. `columns` are those of a ModelStore, and `rules`
// are what sdim._poisson_build._native_plan passes to poisson_plan.
nb::object event_rows_of_model(nb::handle columns, int64_t q, int64_t width, int64_t shots, int64_t block_sources,
                               uint64_t limit, int64_t per_word, nb::handle rates, nb::object slow_counts, int64_t stride,
                               uint64_t start, uint64_t gamma, uint64_t stream, uint64_t nprime) {
    ModelColumnsView model;
    EventArrays arrays;
    if (shots < 1 || shots > kMostTileShots || (shots & (shots - 1)) != 0 || stride < 1 || stride > INT64_MAX / shots ||
        block_sources < 1 || per_word < 1) {
        throw std::invalid_argument("these are not the rules of a plan");
    }
    if (!model.read(columns.ptr()) ||
        !plan_of_columns(model, {q, width, shots, block_sources, limit, per_word, rates, slow_counts}, arrays)) {
        return nb::none();
    }
    return make_event_rows(std::move(arrays), std::move(slow_counts), shots, stride, start, gamma, stream,
                           static_cast<uint64_t>(q), nprime, per_word);
}

}  // namespace

void bind_poisson_new(nb::module_& m) {
    m.def("model_columns", &model_columns, "mechanisms"_a, "type"_a);
    m.def("event_rows_of_model", &event_rows_of_model, "columns"_a, "q"_a, "width"_a, "shots"_a, "block_sources"_a,
          "limit"_a, "per_word"_a, "rates"_a, "slow_counts"_a, "stride"_a, "start"_a, "gamma"_a, "stream"_a, "nprime"_a);
}

}  // namespace sdim_native
