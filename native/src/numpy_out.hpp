// NumPy arrays returned to Python.  A small array is made by numpy.empty and filled with a copy:
// that costs a fraction of wrapping a buffer as nanobind does (a capsule, then NumPy reads the
// buffer protocol and parses its format), which dominates calls that return many small arrays.  A
// large one is wrapped without a copy.  Either way the array is C-contiguous, aligned, writeable
// and of the same dtype, shape and values.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "cpu.hpp"
#include "output_pool.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {

namespace numpy_out_detail {

// numpy.empty and the dtypes made here, looked up once with the GIL held.
struct Numpy {
    PyObject* empty_fn = nullptr;
    PyObject* f64 = nullptr;
    PyObject* i64 = nullptr;
    PyObject* i32 = nullptr;
    PyObject* u64 = nullptr;
    PyObject* u8 = nullptr;
    PyObject* boolean = nullptr;
    PyObject* dtype_name = nullptr;
    PyObject* u16 = nullptr;
    PyObject* u32 = nullptr;
    bool failed = false, asked = false;
    // NumPy's C API, read from its _ARRAY_API capsule once ok() holds: the ndarray type and
    // PyArray_NewFromDescr, which numpy.empty calls itself.  Null where they could not be checked
    // (see load_api); numpy.empty then makes the arrays.
    using NewFromDescr = PyObject* (*)(PyTypeObject*, PyObject*, int, const Py_ssize_t*, const Py_ssize_t*, void*,
                                       int, PyObject*);
    PyTypeObject* array_type = nullptr;
    NewFromDescr new_from_descr = nullptr;
    // What int64_row uses before ok() was asked.
    PyObject* row_dtype = nullptr;
    PyTypeObject* row_type = nullptr;
    NewFromDescr row_maker = nullptr;
    bool row_checked = false, no_row = false;

    // The data pointer of an array that new_from_descr made: the field after the object header.
    static char* data_of(PyObject* array) {
        return *reinterpret_cast<char**>(reinterpret_cast<char*>(array) + sizeof(PyObject));
    }

    // The table of NumPy's C API, null where it is not found or has another ndarray type than its module.
    static void** api_table() {
        // NumPy is imported, so the module is looked up and not imported: an import runs Python code, in
        // which a signal handler can raise, and the errors here are cleared.
        const auto loaded = [](const char* name) -> PyObject* {
            PyObject* key = PyUnicode_FromString(name);
            PyObject* found = key ? PyImport_GetModule(key) : nullptr;
            Py_XDECREF(key);
            return found;
        };
        PyObject* module = loaded("numpy._core._multiarray_umath");
        if (module == nullptr) module = loaded("numpy.core._multiarray_umath");
        PyObject* capsule = module ? PyObject_GetAttrString(module, "_ARRAY_API") : nullptr;
        PyObject* ndarray = capsule ? PyObject_GetAttrString(module, "ndarray") : nullptr;
        Py_XDECREF(module);
        void** api = nullptr;
        if (capsule != nullptr && PyCapsule_CheckExact(capsule))
            api = static_cast<void**>(PyCapsule_GetPointer(capsule, nullptr));
        Py_XDECREF(capsule);
        PyErr_Clear();
        if (api != nullptr && ndarray != static_cast<PyObject*>(api[2])) api = nullptr;
        Py_XDECREF(ndarray);   // the type lives as long as NumPy, which this module holds
        return api;
    }

    // Takes the C API from the capsule, and keeps it only if it makes what numpy.empty makes here:
    // an exact ndarray of the dtype and shape asked for, whose buffer starts at data_of.
    void load_api() {
        void** const api = api_table();
        if (api == nullptr) return;
        auto make = reinterpret_cast<NewFromDescr>(api[94]);
        auto type = static_cast<PyTypeObject*>(api[2]);
        PyObject* dtypes[2] = {i64, u8};
        const Py_ssize_t sizes[2] = {8, 1};
        for (int k = 0; k < 2; ++k) {
            const Py_ssize_t dims[2] = {3, 2};
            Py_INCREF(dtypes[k]);
            PyObject* array = make(type, dtypes[k], 2, dims, nullptr, nullptr, 0, nullptr);
            if (array == nullptr) {
                PyErr_Clear();
                return;
            }
            Py_buffer view;
            bool good = Py_TYPE(array) == type
                        && PyObject_GetBuffer(array, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) == 0;
            if (good) {
                good = view.buf == data_of(array) && view.len == 6 * sizes[k] && view.itemsize == sizes[k]
                       && view.ndim == 2 && view.shape[0] == 3 && view.shape[1] == 2;
                PyBuffer_Release(&view);
            }
            PyObject* dtype = good ? PyObject_GetAttrString(array, "dtype") : nullptr;
            good = good && dtype == dtypes[k];
            Py_XDECREF(dtype);
            Py_DECREF(array);
            PyErr_Clear();
            if (!good) return;
        }
        array_type = type;
        new_from_descr = make;
    }

    // A new C-contiguous array of `dtype` and shape (rows,) (nd 1) or (rows, cols) (nd 2) as
    // numpy.empty makes it, its data at `data`; null with a Python error set on failure.
    PyObject* empty(PyObject* dtype, int nd, size_t rows, size_t cols, void*& data) {
        if (new_from_descr != nullptr) {
            const Py_ssize_t dims[2] = {static_cast<Py_ssize_t>(rows), static_cast<Py_ssize_t>(cols)};
            Py_INCREF(dtype);   // stolen
            PyObject* array = new_from_descr(array_type, dtype, nd, dims, nullptr, nullptr, 0, nullptr);
            if (array != nullptr) data = data_of(array);
            return array;
        }
        return call_empty(empty_fn, dtype, nd, rows, cols, data);
    }

    // numpy.empty for the first array of a process, or null after that and where it is not at hand. ok() takes longer than some arrays
    // that are made by this function, so it waits until there is a second one. No error is set, and no Python code runs.
    PyObject* first_empty() {
        if (empty_fn != nullptr || failed || asked) return nullptr;
        asked = true;
        PyObject* key = PyUnicode_FromString("numpy");
        PyObject* numpy = key ? PyImport_GetModule(key) : nullptr;
        PyObject* fn = numpy ? PyObject_GetAttrString(numpy, "empty") : nullptr;
        Py_XDECREF(key);
        Py_XDECREF(numpy);
        PyErr_Clear();
        return fn;
    }

    // The same as empty(), by a call of `fn`, which is numpy.empty.
    static PyObject* call_empty(PyObject* fn, PyObject* dtype, int nd, size_t rows, size_t cols, void*& data) {
        PyObject* shape = nd == 1 ? PyLong_FromSize_t(rows)
                                  : Py_BuildValue("(nn)", static_cast<Py_ssize_t>(rows), static_cast<Py_ssize_t>(cols));
        if (shape == nullptr) return nullptr;
        PyObject* args[2] = {shape, dtype};
        PyObject* array = PyObject_Vectorcall(fn, args, 2, nullptr);
        Py_DECREF(shape);
        if (array == nullptr) return nullptr;
        Py_buffer view;
        if (PyObject_GetBuffer(array, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
            Py_DECREF(array);
            return nullptr;
        }
        data = view.buf;
        PyBuffer_Release(&view);
        return array;
    }

    // An array of int64 of shape (1, cols) as empty() makes it, or null without an error set where the C API is not at hand.
    // The first shot of a process asks for this one type only, which takes a third of what ok() does. It is checked as
    // load_api does, on the first array made here.
    SDIM_HOT PyObject* int64_row(size_t cols, void*& data) {
        if (new_from_descr != nullptr) {
            PyObject* array = empty(i64, 2, 1, cols, data);
            if (array == nullptr) throw nb::python_error();
            return array;
        }
        if (no_row || empty_fn != nullptr) return nullptr;     // ok() may have refused the C API
        if (row_maker == nullptr) {
            void** const api = api_table();
            // PyArray_DescrFromType with NPY_LONG or NPY_LONGLONG, the one that numpy.dtype("int64") is.
            row_dtype = api ? reinterpret_cast<PyObject* (*)(int)>(api[45])(sizeof(long) == 8 ? 7 : 9) : nullptr;
            PyErr_Clear();
            if (row_dtype == nullptr) {
                no_row = true;
                return nullptr;
            }
            row_type = static_cast<PyTypeObject*>(api[2]);
            row_maker = reinterpret_cast<NewFromDescr>(api[94]);
        }
        const Py_ssize_t dims[2] = {1, static_cast<Py_ssize_t>(cols)};
        PyObject* array = row_maker(row_type, Py_NewRef(row_dtype), 2, dims, nullptr, nullptr, 0, nullptr);
        if (array == nullptr) throw nb::python_error();
        if (!row_checked) {
            Py_buffer view;
            bool good = Py_TYPE(array) == row_type && PyObject_GetBuffer(array, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) == 0;
            if (good) {
                good = view.buf == data_of(array) && view.itemsize == 8 && view.len == static_cast<Py_ssize_t>(8 * cols);
                PyBuffer_Release(&view);
            }
            if (!good) {
                PyErr_Clear();
                Py_DECREF(array);
                no_row = true;
                row_maker = nullptr;
                return nullptr;
            }
            row_checked = true;
        }
        data = data_of(array);
        return array;
    }

    bool ok() {
        if (empty_fn != nullptr) return true;
        if (failed) return false;
        PyObject* numpy = PyImport_ImportModule("numpy");
        PyObject* dtype = numpy ? PyObject_GetAttrString(numpy, "dtype") : nullptr;
        PyObject* fn = numpy ? PyObject_GetAttrString(numpy, "empty") : nullptr;
        constexpr int kTypes = 8;
        PyObject* got[kTypes] = {};
        const char* names[kTypes] = {"float64", "int64", "int32", "uint64", "uint8", "bool", "uint16", "uint32"};
        bool all = dtype != nullptr && fn != nullptr;
        for (int k = 0; all && k < kTypes; ++k) {
            got[k] = PyObject_CallFunction(dtype, "s", names[k]);
            all = got[k] != nullptr;
        }
        Py_XDECREF(numpy);
        Py_XDECREF(dtype);
        if (!all) {
            PyErr_Clear();
            Py_XDECREF(fn);
            for (PyObject* g : got) Py_XDECREF(g);
            failed = true;
            return false;
        }
        f64 = got[0], i64 = got[1], i32 = got[2], u64 = got[3], u8 = got[4], boolean = got[5], u16 = got[6], u32 = got[7];
        dtype_name = PyUnicode_InternFromString("dtype");
        if (dtype_name == nullptr) {
            PyErr_Clear();
            Py_DECREF(fn);
            failed = true;
            return false;
        }
        load_api();
        empty_fn = fn;     // last: set once everything it needs is in place
        return true;
    }

    // Whether `array` is an exact ndarray of float64 (`real`) or of int64, by its dtype object. False can be wrong.
    bool has_dtype(PyObject* array, bool real) {
        if (!ok() || array_type == nullptr || Py_TYPE(array) != array_type) return false;
        PyObject* got = PyObject_GetAttr(array, dtype_name);
        if (got == nullptr) {
            PyErr_Clear();
            return false;
        }
        Py_DECREF(got);
        return got == (real ? f64 : i64);
    }

    template <typename T>
    PyObject* dtype() const {
        if constexpr (std::is_same_v<T, double>) return f64;
        else if constexpr (std::is_same_v<T, int64_t>) return i64;
        else if constexpr (std::is_same_v<T, int32_t>) return i32;
        else if constexpr (std::is_same_v<T, uint64_t>) return u64;
        else if constexpr (std::is_same_v<T, uint8_t>) return u8;
        else if constexpr (std::is_same_v<T, bool>) return boolean;
        else if constexpr (std::is_same_v<T, uint16_t>) return u16;
        else if constexpr (std::is_same_v<T, uint32_t>) return u32;
        else static_assert(sizeof(T) == 0, "no NumPy dtype for this type");
    }
};

inline Numpy& numpy() {
    static Numpy instance;
    return instance;
}

// Arrays up to this size are copied into numpy.empty; larger ones are wrapped.
constexpr size_t kCopyBytes = size_t{1} << 15;

}  // namespace numpy_out_detail

// A new NumPy array of T of shape (rows,) when cols == 0, else (rows, cols), holding a copy of
// the rows * max(cols, 1) values at data, made by numpy.empty; None if numpy.empty is not at hand.
template <typename T>
nb::object numpy_copy(const void* data, size_t rows, size_t cols = 0) {
    auto& np = numpy_out_detail::numpy();
    if (!np.ok()) return nb::none();
    void* out = nullptr;
    PyObject* array = np.empty(np.dtype<T>(), cols == 0 ? 1 : 2, rows, cols, out);
    if (array == nullptr) throw nb::python_error();
    const size_t bytes = rows * (cols == 0 ? 1 : cols) * sizeof(T);
    if (bytes != 0) std::memcpy(out, data, bytes);
    return nb::steal(array);
}

// numpy.empty of T of shape (rows,) or (rows, cols), zero-filled when zeroed; None if numpy.empty
// is not at hand or the array is large.
template <typename T>
nb::object numpy_fresh(size_t rows, size_t cols, bool zeroed) {
    const size_t bytes = rows * (cols == 0 ? 1 : cols) * sizeof(T);
    auto& np = numpy_out_detail::numpy();
    if (bytes > numpy_out_detail::kCopyBytes || !np.ok()) return nb::none();
    void* out = nullptr;
    PyObject* array = np.empty(np.dtype<T>(), cols == 0 ? 1 : 2, rows, cols, out);
    if (array == nullptr) throw nb::python_error();
    if (zeroed && bytes != 0) std::memset(out, 0, bytes);
    return nb::steal(array);
}

// A new NumPy array of T of shape (rows,) when cols == 0, else (rows, cols), for a sampler to
// return: from the output pool when it has at least output_pool::kMinBytes (see output_pool.hpp),
// else numpy.empty or numpy.zeros.  Zero-filled when zeroed; otherwise its values are unspecified
// and the caller writes every one.  When warm is not null it is set to whether every page of the
// buffer was touched before (a buffer from the pool), when streaming stores pay.
template <typename T>
nb::object numpy_output(size_t rows, size_t cols, bool zeroed, bool* warm = nullptr) {
    auto& np = numpy_out_detail::numpy();
    if (!np.ok()) {   // ok() leaves no error set
        PyErr_SetString(PyExc_ImportError, "sdim._native cannot make NumPy arrays: numpy did not import");
        throw nb::python_error();
    }
    const Py_ssize_t dims[2] = {static_cast<Py_ssize_t>(rows), static_cast<Py_ssize_t>(cols)};
    PyObject* array = output_pool::new_array(np.dtype<T>(), cols == 0 ? 1 : 2, dims, zeroed, warm);
    if (array == nullptr) throw nb::python_error();
    return nb::steal(array);
}

// The values at data (owned by `owner`) as a NumPy array of shape (rows,) or (rows, cols):
// a copy when small, else the buffer itself, kept alive by owner.
template <typename T>
nb::object numpy_wrap(T* data, size_t rows, size_t cols, nb::handle owner) {
    const size_t count = rows * (cols == 0 ? 1 : cols);
    if (count * sizeof(T) <= numpy_out_detail::kCopyBytes) {
        nb::object made = numpy_copy<T>(data, rows, cols);
        if (!made.is_none()) return made;
    }
    if (cols == 0) return nb::ndarray<nb::numpy, T, nb::ndim<1>>(data, {rows}, owner).cast();
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(data, {rows, cols}, owner).cast();
}

// values as a NumPy array of shape (rows,) or (rows, cols) (rows = values.size() by default).
template <typename T>
nb::object numpy_array(std::vector<T>&& values, size_t rows, size_t cols = 0) {
    if (values.size() * sizeof(T) <= numpy_out_detail::kCopyBytes) {
        nb::object made = numpy_copy<T>(values.data(), rows, cols);
        if (!made.is_none()) return made;
    }
    auto* data = new std::vector<T>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    if (cols == 0) return nb::ndarray<nb::numpy, T, nb::ndim<1>>(data->data(), {rows}, owner).cast();
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(data->data(), {rows, cols}, owner).cast();
}

template <typename T>
nb::object numpy_array(std::vector<T>&& values) {
    const size_t rows = values.size();
    return numpy_array<T>(std::move(values), rows);
}

// n values of T left uninitialised, for an output whose every value is written before it is returned.
template <typename T>
struct RawArray {
    std::unique_ptr<T[]> data;
    explicit RawArray(size_t n) : data(new T[n > 0 ? n : 1]) {}
    T& operator[](size_t i) { return data[i]; }
    const T& operator[](size_t i) const { return data[i]; }
};

template <typename T>
nb::object numpy_array(RawArray<T>&& values, size_t rows, size_t cols = 0) {
    nb::capsule owner(values.data.get(), [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return numpy_wrap<T>(values.data.release(), rows, cols, owner);
}

// Bytes 0 and 1 as a NumPy bool array.
inline nb::object numpy_bools(std::vector<uint8_t>&& values) {
    const size_t n = values.size();
    if (n <= numpy_out_detail::kCopyBytes) {
        nb::object made = numpy_copy<bool>(values.data(), n);
        if (!made.is_none()) return made;
    }
    auto* data = new std::vector<uint8_t>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<uint8_t>*>(p); });
    return nb::ndarray<nb::numpy, bool, nb::ndim<1>>(reinterpret_cast<bool*>(data->data()), {n}, owner).cast();
}

}  // namespace sdim_native
