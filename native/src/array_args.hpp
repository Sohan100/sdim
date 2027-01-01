// How an array argument is loaded with NumPy before 2.1. CMake includes this header in every source
// file of the extension, so that no file has nanobind's own caster for the same type.
//
// nanobind asks an array for __dlpack__ first. NumPy before 2.1 refuses that for a writeable or a
// read-only array, with an exception, and while Python 3.13 or older makes the exception's text,
// signal handlers run: what one raises takes the exception's place, and nanobind clears it and reads
// the array another way. A memoryview has no __dlpack__, so with such a NumPy an array is loaded
// through one, which refuses nothing that fits, and nanobind's own way is left for an array that
// needs a conversion. A function that gave back the array it was given would give back the
// memoryview; none does.
//
// With every NumPy, an array that isn't aligned is replaced by an aligned one of the same items, for each function that
// takes an nb::ndarray without as_given. What the function writes is copied back when the last nb::ndarray of it goes,
// also after an error.
#pragma once

#define SDIM_ARRAY_ARGS 1     // module.cpp checks that the header was forced in

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "aligned_copy.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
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
struct ndarray_config_t<int, sdim_native::as_given, Args...> : ndarray_config_t<int, Args...> {};

template <typename... Args>
    requires(sizeof...(Args) >= 0)      // more constrained than nanobind's, so this one is taken
struct type_caster<ndarray<Args...>> {
    using Config = ndarray_config_t<int, Args...>;
    using Scalar = typename Config::Scalar;

    using Value = ndarray<Args...>;
    static constexpr auto Name = Config::Framework::name +
                                 const_name("[") +
                                     concat_maybe(dtype_name<Scalar>::name,
                                                  Config::Shape::name,
                                                  Config::Order::name,
                                                  Config::DeviceType::name,
                                                  dtype_const_name<Scalar>::name) +
                                 const_name("]");
    template <typename T_> using Cast = movable_cast_t<T_>;
    template <typename T_> static constexpr bool can_cast() { return true; }
    // These are NB_TYPE_CASTER's, but for the error.
    explicit operator Value*() { return &checked(); }
    explicit operator Value&() { return checked(); }
    explicit operator Value&&() { return (Value&&) checked(); }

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
        if constexpr (kMayNeedCopy)
            if (h && sdim_native::AlignedCopy::needed(value.data(), value.itemsize())) [[unlikely]] align();
        return h != nullptr;
    }

    static handle from_cpp(const ndarray<Args...>& tensor, rv_policy policy, cleanup_list* cleanup) noexcept {
        return NB_CALL(ndarray_export)(NB_CTX_C(cleanup), tensor.handle(), Config::Framework::value, policy, cleanup);
    }

private:
    static constexpr bool kMayNeedCopy = [] {
        if constexpr ((std::is_same_v<Args, sdim_native::as_given> || ...)) return false;
        else if constexpr (std::is_void_v<Scalar>) return true;
        else return sizeof(Scalar) > 1;
    }();

    // The copy goes first, which writes to the array.
    struct Copied {
        Value array;
        sdim_native::AlignedCopy copy;
    };

    void align() noexcept {
        static_assert(Config::Order::value != 'F', "the copy is in C order");
        std::unique_ptr<Copied> made(new (std::nothrow) Copied);
        const size_t dims = value.ndim(), item = value.itemsize();
        std::unique_ptr<int64_t[]> strides(new (std::nothrow) int64_t[dims + 1]);
        std::unique_ptr<size_t[]> shape(new (std::nothrow) size_t[dims + 1]);
        no_memory = !made || !strides || !shape;
        if (no_memory) return;
        for (size_t k = 0; k < dims; ++k) {
            strides[k] = value.stride(k) * static_cast<int64_t>(item);
            shape[k] = value.shape(k);
        }
        no_memory = !made->copy.take(const_cast<void*>(static_cast<const void*>(value.data())), item, static_cast<int>(dims),
                                     shape.get(), strides.get(), !std::is_const_v<Scalar>);
        if (no_memory) return;
        made->array = value;
        PyObject* owner = PyCapsule_New(made.get(), nullptr, [](PyObject* capsule) {
            delete static_cast<Copied*>(PyCapsule_GetPointer(capsule, nullptr));
        });
        if (owner == nullptr) {
            PyErr_Clear();
            no_memory = true;
            return;
        }
        const Copied& kept = *made.release();
        // Without strides the array is one in C order, as the copy is.
        value = Value(kept.copy.data(), dims, shape.get(), handle(owner), nullptr,
                      kept.array.dtype(), kept.array.device_type(), kept.array.device_id(), 'C');
        Py_DECREF(owner);
    }

    Value& checked() {
        if (no_memory) throw std::bad_alloc();
        return value;
    }

    Value value;
    bool no_memory = false;
};

NAMESPACE_END(detail)
NAMESPACE_END(NB_NAMESPACE)
