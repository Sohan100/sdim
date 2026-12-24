// An array that grows at its end, for the big outputs whose size is not known before they are written.
//
// It grows with realloc, which on Linux moves the pages of a large block without copying them, so the
// old and the new block are never both in memory. std::vector would copy. The values must be trivially
// copyable, and pages that were never written cost no memory.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

#include "numpy_out.hpp"

namespace sdim_native {

template <typename T>
class Grown {
    static_assert(std::is_trivially_copyable_v<T>);

public:
    Grown() = default;
    Grown(Grown&& other) noexcept { swap(other); }
    Grown& operator=(Grown&& other) noexcept {
        swap(other);
        return *this;
    }
    Grown(const Grown&) = delete;
    Grown& operator=(const Grown&) = delete;
    ~Grown() { std::free(data_); }

    std::size_t size() const { return size_; }
    T* data() { return data_; }
    const T* data() const { return data_; }
    T& operator[](std::size_t i) { return data_[i]; }
    const T& operator[](std::size_t i) const { return data_[i]; }
    T& back() { return data_[size_ - 1]; }
    const T& back() const { return data_[size_ - 1]; }

    void push_back(T value) {
        if (size_ == room_) more(1);
        data_[size_++] = value;
    }
    // Room for `n` more values, which the caller writes from the returned place on before `grew(n)`.
    T* extend(std::size_t n) {
        if (room_ - size_ < n) more(n);
        return data_ + size_;
    }
    void grew(std::size_t n) { size_ += n; }
    void append(const T* from, std::size_t n) {
        if (n == 0) return;
        T* to = extend(n);
        for (std::size_t i = 0; i < n; ++i) to[i] = from[i];
        size_ += n;
    }

    // The values as a NumPy array that owns them. With the GIL held.
    nb::object numpy() {
        if (size_ * sizeof(T) <= numpy_out_detail::kCopyBytes) return numpy_copy<T>(data_, size_);
        if (T* fitted = static_cast<T*>(std::realloc(data_, size_ * sizeof(T)))) data_ = fitted;
        room_ = size_;
        nb::capsule owner(data_, [](void* p) noexcept { std::free(p); });
        T* held = std::exchange(data_, nullptr);
        const std::size_t n = std::exchange(size_, 0);
        room_ = 0;
        return nb::ndarray<nb::numpy, T, nb::ndim<1>>(held, {n}, owner).cast();
    }

private:
    void swap(Grown& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        std::swap(room_, other.room_);
    }
    void more(std::size_t n) {
        constexpr std::size_t most = std::numeric_limits<std::size_t>::max() / sizeof(T) / 2;
        if (n > most || size_ > most - n) throw std::bad_alloc();
        std::size_t room = room_ < 64 ? 64 : 2 * room_;
        if (room < size_ + n) room = size_ + n;
        T* moved = static_cast<T*>(std::realloc(data_, room * sizeof(T)));
        if (moved == nullptr) throw std::bad_alloc();
        data_ = moved;
        room_ = room;
    }

    T* data_ = nullptr;
    std::size_t size_ = 0, room_ = 0;
};

}  // namespace sdim_native
