// The items of an array that isn't aligned, such as one that starts at an odd byte of a buffer. C++ may read and write an
// integer or a double only at an address that is a multiple of its size, and a compiler may turn a loop into instructions
// that fail elsewhere. The arguments of the extension (HeldArray, and nb::ndarray in array_args.hpp) therefore take the items of
// such an array into memory of their own, and an array to write to gets them back when the argument goes, also after an error.
//
// All items are copied back. So threads that write to parts of one array must each be given their part alone, or an
// aligned array.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

namespace sdim_native {

// Among the arguments of an nb::ndarray: the function gets an array that isn't aligned as it is, since it checks for one
// itself, to refuse it, to leave it to another function, or to read it by bytes.
struct as_given {};

class AlignedCopy {
public:
    // Whether items of `item` bytes at `data` need a copy. The size of an item is a power of 2, and 8 is enough above that.
    static bool needed(const void* data, std::size_t item) noexcept {
        return (reinterpret_cast<std::uintptr_t>(data) & ((item < 8 ? item : 8) - 1)) != 0;
    }

    AlignedCopy() = default;
    AlignedCopy(const AlignedCopy&) = delete;
    AlignedCopy& operator=(const AlignedCopy&) = delete;
    ~AlignedCopy() {
        if (write_) move(from_, strides(), static_cast<char*>(data()), strides() + ndim_, 0);
    }

    // Copies the items, with strides in bytes, into rows without gaps. The array has to stay until this goes when `write` is
    // set. False when there is no memory.
    template <class Size, class Stride>
    [[nodiscard]] bool take(void* from, std::size_t item, int ndim, const Size* shape, const Stride* strides, bool write) noexcept {
        const auto dims = static_cast<std::size_t>(ndim);
        std::size_t bytes = item;
        for (std::size_t k = 0; k < dims; ++k) bytes *= static_cast<std::size_t>(shape[k]);
        block_.reset(new (std::nothrow) std::int64_t[3 * dims + (bytes + 7) / 8 + 1]);
        if (!block_) return false;
        from_ = static_cast<char*>(from);
        item_ = item;
        ndim_ = ndim;
        auto stride = static_cast<std::int64_t>(item);
        for (std::size_t k = dims; k-- > 0;) {
            block_[k] = static_cast<std::int64_t>(shape[k]);
            block_[dims + k] = static_cast<std::int64_t>(strides[k]);
            block_[2 * dims + k] = stride;
            stride *= block_[k];
        }
        if (bytes) move(static_cast<char*>(data()), this->strides() + ndim_, from_, this->strides(), 0);
        write_ = write && bytes;
        return true;
    }

    void* data() const noexcept { return block_.get() + 3 * static_cast<std::size_t>(ndim_); }

private:
    const std::int64_t* strides() const noexcept { return block_.get() + ndim_; }     // of the array, then those of the copy

    void move(char* to, const std::int64_t* to_strides, const char* from, const std::int64_t* from_strides, int k) const noexcept {
        if (k == ndim_) {
            std::memcpy(to, from, item_);
            return;
        }
        const std::int64_t count = block_[k], a = to_strides[k], b = from_strides[k];
        const auto item = static_cast<std::int64_t>(item_);
        if (k == ndim_ - 1 && a == item && b == item) {
            std::memcpy(to, from, static_cast<std::size_t>(count * item));
            return;
        }
        for (std::int64_t i = 0; i < count; ++i) move(to + i * a, to_strides, from + i * b, from_strides, k + 1);
    }

    std::unique_ptr<std::int64_t[]> block_;     // the shape, the strides of the array, those of the copy, the items
    char* from_ = nullptr;
    std::size_t item_ = 0;
    int ndim_ = 0;
    bool write_ = false;
};

}  // namespace sdim_native
