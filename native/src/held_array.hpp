// An argument that is an array of integers in one piece, read through Python's buffer protocol. nanobind's ndarray is more general, and
// its first use in a process takes longer than one Pauli string through a small circuit. An argument of another type, order
// or number of dimensions is no match, which is a TypeError, and nothing is converted. The same holds for a read-only array when T is not const.
// One that isn't aligned is copied, and back when this goes if T is not const (aligned_copy.hpp).
#pragma once

#include "aligned_copy.hpp"

#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace sdim_native {

// D dimensions. The last one has `Last` entries, unless that is 0.
template <class T, int D = 1, std::size_t Last = 0>
class HeldArray {
public:
    HeldArray() = default;
    HeldArray(HeldArray&& other) noexcept { *this = std::move(other); }
    HeldArray& operator=(HeldArray&& other) noexcept {
        std::swap(view_, other.view_);
        std::swap(held_, other.held_);
        std::swap(data_, other.data_);
        std::swap(shape_, other.shape_);
        std::swap(copy_, other.copy_);
        std::swap(no_memory_, other.no_memory_);
        return *this;
    }
    ~HeldArray() {
        copy_.reset();      // writes to the view
        if (held_) PyBuffer_Release(&view_);        // the caller of a kernel holds the GIL when its arguments go
    }

    T* data() const { return data_; }
    std::size_t shape(int k) const { return shape_[k]; }

    bool read(PyObject* object) noexcept {
        constexpr int kFlags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (std::is_const_v<T> ? 0 : PyBUF_WRITABLE);
        if (held_ || !PyObject_CheckBuffer(object)) return false;
        if (PyObject_GetBuffer(object, &view_, kFlags) != 0) {
            PyErr_Clear();
            return false;
        }
        held_ = true;
        if (view_.ndim != D || view_.itemsize != static_cast<Py_ssize_t>(sizeof(T)) || !of_type(view_.format))
            return false;
        for (int k = 0; k < D; ++k) shape_[k] = static_cast<std::size_t>(view_.shape[k]);       // `shape` can point into the view
        if (Last != 0 && shape_[D - 1] != Last) return false;
        data_ = static_cast<T*>(view_.buf);
        if (AlignedCopy::needed(data_, sizeof(T))) [[unlikely]] return align();
        return true;
    }
    // Whether `read` was false only since there was no memory for a copy.
    bool no_memory() const { return no_memory_; }

private:
    bool align() noexcept {
        copy_.reset(new (std::nothrow) AlignedCopy);
        no_memory_ = !copy_ || !copy_->take(view_.buf, sizeof(T), D, view_.shape, view_.strides, !std::is_const_v<T>);
        if (!no_memory_) data_ = static_cast<T*>(copy_->data());
        return !no_memory_;
    }

    // One letter is an integer in the byte order of the machine. NumPy writes a = before it for an array that isn't aligned.
    static bool of_type(const char* format) noexcept {
        if (format == nullptr) format = "B";
        if (format[0] == '=') ++format;
        if (format[0] == '\0' || format[1] != '\0') return false;
        for (const char* c = std::is_signed_v<std::remove_const_t<T>> ? "bhilq" : "BHILQ"; *c; ++c)
            if (*c == format[0]) return true;
        return false;
    }

    Py_buffer view_{};
    bool held_ = false;
    T* data_ = nullptr;
    std::size_t shape_[D] = {};
    std::unique_ptr<AlignedCopy> copy_;
    bool no_memory_ = false;
};

}  // namespace sdim_native

namespace nanobind::detail {

template <class T, int D, std::size_t Last>
struct type_caster<sdim_native::HeldArray<T, D, Last>> {
    using Held = sdim_native::HeldArray<T, D, Last>;
    using Value = Held;
    static constexpr auto Name = const_name("numpy.ndarray");
    template <typename>
    using Cast = Held;
    template <typename>
    static constexpr bool can_cast() { return true; }

    bool from_python(handle source, std::uint8_t, cleanup_list*) noexcept { return value.read(source.ptr()) || value.no_memory(); }
    explicit operator Held() {
        if (value.no_memory()) throw std::bad_alloc();
        return std::move(value);
    }

private:
    Held value;
};

}  // namespace nanobind::detail
