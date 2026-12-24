// How an array argument is loaded with NumPy before 2.1. CMake includes this header in every source
// file of the extension, so that no file has nanobind's own caster for the same type.
//
// nanobind asks an array for __dlpack__ first. NumPy before 2.1 refuses that for a writeable or a
// read-only array, with an exception, and while Python 3.13 or older makes the exception's text,
// signal handlers run: what one raises takes the exception's place, and nanobind clears it and reads
// the array another way. A memoryview has no __dlpack__, so with such a NumPy an array is loaded
// through one, which refuses nothing that fits, and nanobind's own way is left for an array that
// needs a conversion. A function that gave back the array it was given would give back the
// memoryview; none does. With NumPy 2.1 or later nothing is different from nanobind.
#pragma once

#define SDIM_ARRAY_ARGS 1     // module.cpp checks that the header was forced in

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <cstdio>
#include <type_traits>

NAMESPACE_BEGIN(NB_NAMESPACE)
NAMESPACE_BEGIN(detail)

// Whether the NumPy in use is older than 2.1, found once. Runs no Python code.
inline bool sdim_numpy_before_2_1() noexcept {
    static int before = -1;
    if (before < 0) {
        PyObject* name = PyUnicode_FromString("numpy");
        PyObject* numpy = name ? PyImport_GetModule(name) : nullptr;
        PyObject* version = numpy ? PyObject_GetAttrString(numpy, "__version__") : nullptr;
        const char* text = version ? PyUnicode_AsUTF8(version) : nullptr;
        int major = 0, minor = 0;
        if (text && std::sscanf(text, "%d.%d", &major, &minor) == 2)
            before = major < 2 || (major == 2 && minor < 1);
        Py_XDECREF(version);
        Py_XDECREF(numpy);
        Py_XDECREF(name);
        PyErr_Clear();
        if (before < 0) return true;    // not known yet: the way that is right for every NumPy
    }
    return before != 0;
}

template <typename... Args>
    requires(sizeof...(Args) >= 0)      // more constrained than nanobind's, so this one is taken
struct type_caster<ndarray<Args...>> {
    using Config = ndarray_config_t<int, Args...>;
    using Scalar = typename Config::Scalar;

    NB_TYPE_CASTER(ndarray<Args...>,
                   Config::Framework::name +
                   const_name("[") +
                       concat_maybe(dtype_name<Scalar>::name,
                                    Config::Shape::name,
                                    Config::Order::name,
                                    Config::DeviceType::name,
                                    dtype_const_name<Scalar>::name) +
                   const_name("]"))

    bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept {
        if (src.is_none() && flags & cast_flags::accepts_none) {
            value = ndarray<Args...>();
            return true;
        }

        int64_t shape_buf[Config::N <= 0 ? 1 : Config::N];
        ndarray_config config{Config()};
        if constexpr (Config::N > 0) {
            Config::Shape::put(shape_buf);
            config.shape = shape_buf;
        } else {
            (void) shape_buf;
        }

        ndarray_handle* h = nullptr;
        if (sdim_numpy_before_2_1() && PyObject_CheckBuffer(src.ptr())) {
            if constexpr (!std::is_const_v<Scalar>) {
                // The object itself, before any copy of it: what is written into a copy of a
                // read-only array would be lost.
                Py_buffer probe;
                if (PyObject_GetBuffer(src.ptr(), &probe, PyBUF_STRIDED) != 0) {
                    PyErr_Clear();
                    return false;
                }
                PyBuffer_Release(&probe);
            }
            PyObject* view = PyMemoryView_FromObject(src.ptr());
            if (view) {
                h = NB_CALL(ndarray_import)(NB_CTX_C(cleanup), view, &config, false, cleanup);
                Py_DECREF(view);    // the handle keeps its own reference
            } else {
                PyErr_Clear();
            }
            // Asked without max_version, which is not refused.
            config.ro = true;
        }
        if (!h)
            h = NB_CALL(ndarray_import)(NB_CTX_C(cleanup), src.ptr(), &config, flags & cast_flags::convert,
                                        cleanup);
        value = ndarray<Args...>(h);
        return h != nullptr;
    }

    static handle from_cpp(const ndarray<Args...>& tensor, rv_policy policy, cleanup_list* cleanup) noexcept {
        return NB_CALL(ndarray_export)(NB_CTX_C(cleanup), tensor.handle(), Config::Framework::value, policy, cleanup);
    }
};

NAMESPACE_END(detail)
NAMESPACE_END(NB_NAMESPACE)
