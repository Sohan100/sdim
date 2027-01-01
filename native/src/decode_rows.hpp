// Dense detector values as the one-call decoders read them (decode_match.cpp, decode_growth.cpp,
// decode_lift.cpp).  A call that decodes one shot costs a few microseconds, most of it checks and
// small arrays made in Python, so these calls take the caller's array as it is and leave every
// unusual one to Python, which decodes it as before or raises its error.
#pragma once

#include <nanobind/nanobind.h>

#include "fork_lock.hpp"
#include "numpy_out.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>

namespace sdim_native {

// A read-only view of an ndarray (no subclass) of shape (shots, detectors) with at least one shot, of a
// native boolean or integer dtype, aligned, with contiguous rows.  `ok` is false for anything else.
class DetectorRows {
  public:
    enum class Kind : uint8_t { boolean, i8, u8, i16, u16, i32, u32, i64, u64 };

    DetectorRows(PyObject* array, int64_t detectors, int64_t most_shots) {
        auto& np = numpy_out_detail::numpy();
        if (!np.ok() || np.array_type == nullptr || Py_TYPE(array) != np.array_type) return;
        if (PyObject_GetBuffer(array, &view_, PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
            PyErr_Clear();    // a dtype without a buffer format
            return;
        }
        held_ = true;
        if (view_.ndim != 2 || view_.shape[1] != detectors || view_.shape[0] < 1 || view_.shape[0] > most_shots) return;
        if (view_.format == nullptr || view_.format[0] == 0 || view_.format[1] != 0) return;    // one native item
        if (!known(view_.format[0], view_.itemsize)) return;
        const Py_ssize_t size = view_.itemsize;
        if (detectors > 1 && view_.strides[1] != size) return;
        if (reinterpret_cast<uintptr_t>(view_.buf) % static_cast<uintptr_t>(size) != 0 ||
            (view_.shape[0] > 1 && view_.strides[0] % size != 0))
            return;
        shots = view_.shape[0];
        ok = true;
    }
    ~DetectorRows() {
        if (held_) PyBuffer_Release(&view_);
    }
    DetectorRows(const DetectorRows&) = delete;
    DetectorRows& operator=(const DetectorRows&) = delete;

    const void* row(int64_t s) const {
        return static_cast<const char*>(view_.buf) + (s == 0 ? 0 : s * view_.strides[0]);
    }
    int64_t bytes() const { return static_cast<int64_t>(view_.len); }
    int64_t contiguous_width() const {
        return ok && view_.strides[0] == view_.len / shots ? view_.strides[0] : 0;
    }

    // Calls f(row pointer of the item type, whether the items are booleans).
    template <class F>
    void read(int64_t s, F&& f) const {
        const void* p = row(s);
        switch (kind) {
            case Kind::boolean: return f(static_cast<const uint8_t*>(p), true);
            case Kind::i8: return f(static_cast<const int8_t*>(p), false);
            case Kind::u8: return f(static_cast<const uint8_t*>(p), false);
            case Kind::i16: return f(static_cast<const int16_t*>(p), false);
            case Kind::u16: return f(static_cast<const uint16_t*>(p), false);
            case Kind::i32: return f(static_cast<const int32_t*>(p), false);
            case Kind::u32: return f(static_cast<const uint32_t*>(p), false);
            case Kind::i64: return f(static_cast<const int64_t*>(p), false);
            case Kind::u64: return f(static_cast<const uint64_t*>(p), false);
        }
    }

    bool ok = false;
    int64_t shots = 0;
    Kind kind = Kind::u8;

  private:
    bool known(char format, Py_ssize_t size) {
        const bool is_signed = std::strchr("bhilq", format) != nullptr;
        if (format == '?') {
            kind = Kind::boolean;
            return size == 1;
        }
        if (!is_signed && std::strchr("BHILQ", format) == nullptr) return false;
        switch (size) {
            case 1: kind = is_signed ? Kind::i8 : Kind::u8; return true;
            case 2: kind = is_signed ? Kind::i16 : Kind::u16; return true;
            case 4: kind = is_signed ? Kind::i32 : Kind::u32; return true;
            case 8: kind = is_signed ? Kind::i64 : Kind::u64; return true;
            default: return false;
        }
    }

    Py_buffer view_{};
    bool held_ = false;
};

// v mod q in [0, q), for any integer type.
template <class V>
inline int64_t residue(V v, int64_t q) {
    if constexpr (std::is_same_v<V, uint64_t>) {
        return static_cast<int64_t>(v < static_cast<uint64_t>(q) ? v : v % static_cast<uint64_t>(q));
    } else {
        const int64_t x = static_cast<int64_t>(v);
        if (x >= 0 && x < q) return x;
        const int64_t r = x % q;
        return r < 0 ? r + q : r;
    }
}

// 1 in each byte of `word` that is not 0.
inline uint64_t nonzero_bytes(uint64_t word) {
    constexpr uint64_t kLow = 0x7f7f7f7f7f7f7f7fULL;
    return ((((word & kLow) + kLow) | word) & ~kLow) >> 7;
}

// Bit k is set where row[k] is not 0, for the 64 / sizeof(V) entries from `row` on.
template <class V>
inline uint64_t nonzero_mask(const V* row) {
    uint64_t mask = 0;
    if constexpr (sizeof(V) == 1 && std::endian::native == std::endian::little) {
        for (int k = 0; k < 8; ++k) {
            uint64_t word;
            std::memcpy(&word, row + 8 * k, 8);
            if (word == 0) continue;
            mask |= ((nonzero_bytes(word) * 0x0102040810204080ULL) >> 56) << (8 * k);
        }
    } else {
        constexpr int kChunk = 64 / static_cast<int>(sizeof(V));
        for (int k = 0; k < kChunk; ++k) mask |= static_cast<uint64_t>(row[k] != 0) << k;
    }
    return mask;
}

// Calls take(column, value mod q) for the entries of row[0 .. nodes) that are not 0 mod q, in order.  A
// boolean counts as 1 whatever its byte is.  Most rows are mostly zero, so they are read 64 bytes at a time.
template <class V, class F>
inline void nonzero_residues(const V* row, bool boolean, int64_t nodes, int64_t q, F&& take) {
    constexpr int64_t kChunk = 64 / static_cast<int64_t>(sizeof(V));
    auto one = [&](int64_t t) {
        const int64_t r = boolean ? 1 : residue(row[t], q);
        if (r != 0) take(t, r);
    };
    int64_t t = 0;
    for (; t + kChunk <= nodes; t += kChunk) {
        V any = 0;
        for (int64_t k = 0; k < kChunk; ++k) any = static_cast<V>(any | row[t + k]);
        if (any == 0) continue;
        for (uint64_t mask = nonzero_mask(row + t); mask != 0; mask &= mask - 1) one(t + std::countr_zero(mask));
    }
    constexpr int64_t kWord = 8 / static_cast<int64_t>(sizeof(V));
    for (; t + kWord <= nodes; t += kWord) {
        uint64_t word;
        std::memcpy(&word, row + t, 8);
        if (word == 0) continue;
        if constexpr (sizeof(V) == 1 && std::endian::native == std::endian::little) {
            for (word = nonzero_bytes(word); word != 0; word &= word - 1) one(t + (std::countr_zero(word) >> 3));
        } else {
            for (int64_t k = 0; k < kWord; ++k)
                if (row[t + k] != 0) one(t + k);
        }
    }
    for (; t < nodes; ++t)
        if (row[t] != 0) one(t);
}

// Work arrays kept between the calls of one decoder.  A call takes a set and gives it back, so two threads
// never share one.  A call that throws drops its set, which may be half used.
template <class W>
class WorkPool {
  public:
    std::unique_ptr<W> take() {
        std::lock_guard<sdim_native::ForkLock> guard(lock_);
        if (free_.empty()) return nullptr;
        auto out = std::move(free_.back());
        free_.pop_back();
        return out;
    }
    void give_back(std::unique_ptr<W> work) {
        std::lock_guard<sdim_native::ForkLock> guard(lock_);
        if (free_.size() < 4) free_.push_back(std::move(work));
    }

  private:
    sdim_native::ForkLock lock_;
    std::vector<std::unique_ptr<W>> free_;
};

// Calls of few bytes keep the GIL: giving it up and taking it again costs as much as they do.
constexpr int64_t kKeepGilBytes = 4096;

// The most shots of a call that takes this way.
constexpr int64_t kFewRows = 256;
constexpr int64_t kMoreRows = 4096;    // of MatchRows, whose caller bounds the entries

}  // namespace sdim_native
