// The rows of a small call of sdim.dem.CompiledDemSampler, copied from the blocks that it keeps.
#include "compile.hpp"
#include "output_pool.hpp"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace nb = nanobind;

namespace sdim_native {
namespace {

// The bytes of a C-contiguous array of two dimensions.
class Rows {
public:
    explicit Rows(nb::handle array) {
        if (PyObject_GetBuffer(array.ptr(), &view_, PyBUF_C_CONTIGUOUS) != 0) throw nb::python_error();
        if (view_.ndim != 2) {
            PyBuffer_Release(&view_);
            throw nb::value_error("kept_rows: an array does not have two dimensions");
        }
    }
    ~Rows() { PyBuffer_Release(&view_); }
    Rows(const Rows&) = delete;
    Rows& operator=(const Rows&) = delete;

    int64_t rows() const { return view_.shape[0]; }
    int64_t columns() const { return view_.shape[1]; }
    size_t row_bytes() const { return static_cast<size_t>(view_.shape[1] * view_.itemsize); }
    const char* row(int64_t k) const { return static_cast<const char*>(view_.buf) + static_cast<size_t>(k) * row_bytes(); }

private:
    Py_buffer view_;
};

// `shots` rows as a new array of `dtype`: those of `now` from row `used` on, then the first ones of `next`, which can be None.
nb::object joined(nb::handle now, nb::handle next, int64_t used, int64_t shots, nb::handle dtype) {
    const Rows from(now);
    const int64_t own = std::min(shots, from.rows() - used);
    const Py_ssize_t dims[2] = {static_cast<Py_ssize_t>(shots), static_cast<Py_ssize_t>(from.columns())};
    nb::object made = nb::steal(output_pool::new_array(dtype.ptr(), 2, dims, false, nullptr));
    if (!made.is_valid()) throw nb::python_error();
    const Rows to(made);
    if (to.row_bytes() != from.row_bytes()) throw nb::value_error("kept_rows: the arrays do not have the dtype");
    auto* out = const_cast<char*>(to.row(0));
    const size_t bytes = from.row_bytes();
    if (bytes) std::memcpy(out, from.row(used), static_cast<size_t>(own) * bytes);
    if (own < shots) {
        const Rows rest(next);
        if (rest.row_bytes() != bytes || rest.rows() < shots - own) throw nb::value_error("kept_rows: the next block does not fit");
        if (bytes) std::memcpy(out + static_cast<size_t>(own) * bytes, rest.row(0), static_cast<size_t>(shots - own) * bytes);
    }
    return made;
}

// (detectors, observables) of `shots` shots, given two pairs of such arrays.
nb::object kept_rows(nb::handle det, nb::handle obs, int64_t used, int64_t shots, nb::handle next_det, nb::handle next_obs,
                     nb::handle dtype) {
    const int64_t rows = Rows(det).rows();
    if (used < 0 || shots < 1 || used >= rows || Rows(obs).rows() != rows || (shots > rows - used && next_det.is_none()))
        throw nb::value_error("kept_rows: the rows are out of range");
    nb::object first = joined(det, next_det, used, shots, dtype);
    return nb::make_tuple(first, joined(obs, next_obs, used, shots, dtype));
}

}  // namespace

void bind_kept_rows(nb::module_& m) {
    m.def("kept_rows", &kept_rows, nb::arg(), nb::arg(), nb::arg(), nb::arg(), nb::arg().none(), nb::arg().none(), nb::arg());
}

}  // namespace sdim_native
