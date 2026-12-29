#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "dem_parts.hpp"
#include "numpy_out.hpp"
#include "signals.hpp"

// The arrays of a sdim._model_store.ModelStore, as the native code that makes its list or its text
// reads them.
namespace sdim_native {

using ConstDoubleVector =
    nanobind::ndarray<const double, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;
using ConstInt64Vector =
    nanobind::ndarray<const int64_t, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;
using ConstByteVector =
    nanobind::ndarray<const uint8_t, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;

// v in decimal, written at `at`, which moves past it.
inline void write_int(char*& at, int64_t v) {
    char digits[20];
    int k = 0;
    uint64_t u = v < 0 ? uint64_t{0} - static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
    do {
        digits[k++] = static_cast<char>('0' + u % 10);
        u /= 10;
    } while (u);
    if (v < 0) *at++ = '-';
    while (k) *at++ = digits[--k];
}

inline void write_chars(char*& at, const char* text, std::size_t size) {
    std::memcpy(at, text, size);
    at += size;
}

// Whether `first` (n + 1 numbers) splits `size` things into n ranges.
inline bool splits(I64Span first, std::size_t n, std::size_t size) {
    if (first.n != n + 1 || first.p[0] != 0 || first.p[n] != static_cast<int64_t>(size)) return false;
    // The sign bits of the numbers and of their differences, which do not overflow if no number is negative.
    uint64_t wrong = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto a = static_cast<uint64_t>(first.p[i]), b = static_cast<uint64_t>(first.p[i + 1]);
        wrong |= a | (b - a);
    }
    return wrong >> 63 == 0;
}

// The mechanisms of a sdim._model_store.ModelStore: its columns (probability, first, offset, target,
// coefficient). Keep each export until the last read. Releasing a custom buffer can
// run Python, invalidate its data, or start a nested build on this thread.
struct ModelColumnsView {
    ModelColumnsView() = default;
    ModelColumnsView(const ModelColumnsView&) = delete;
    ModelColumnsView& operator=(const ModelColumnsView&) = delete;
    ~ModelColumnsView() {
        while (held_) PyBuffer_Release(&views_[--held_]);
    }

    const double* probability = nullptr;
    const int64_t *first = nullptr, *offset = nullptr, *target = nullptr, *coefficient = nullptr;
    std::size_t n_mech = 0, n_offsets = 0, n_targets = 0;

    // False for anything but five arrays that fit together.
    bool read(PyObject* columns) {
        if (held_ || !PyTuple_CheckExact(columns) || PyTuple_GET_SIZE(columns) != 5) return false;
        const void* data[5];
        std::size_t n[5];
        for (Py_ssize_t k = 0; k < 5; ++k) {
            // The buffer protocol, which costs a fraction of a cast to nb::ndarray.
            Py_buffer& view = views_[k];
            PyObject* array = PyTuple_GET_ITEM(columns, k);
            // NumPy writes a new format string for each array, so the usual types are told by their dtype object.
            const bool known = numpy_out_detail::numpy().has_dtype(array, k == 0);
            if (PyObject_GetBuffer(array, &view, PyBUF_C_CONTIGUOUS | (known ? 0 : PyBUF_FORMAT)) != 0) {
                if (!drop_expected_error()) throw nanobind::python_error();
                return false;
            }
            ++held_;
            const char kind = known ? 0 : view.format != nullptr && view.format[0] != 0 && view.format[1] == 0 ? view.format[0] : 0;
            const bool good = view.ndim == 1 && view.itemsize == 8 &&
                              (known || (k == 0 ? kind == 'd' : kind == 'l' || kind == 'q')) &&
                              reinterpret_cast<uintptr_t>(view.buf) % alignof(int64_t) == 0;
            data[k] = view.buf;
            n[k] = static_cast<std::size_t>(view.len) / 8;
            if (!good) return false;
        }
        n_mech = n[0];
        n_offsets = n[2];
        n_targets = n[3];
        probability = static_cast<const double*>(data[0]);
        first = static_cast<const int64_t*>(data[1]);
        offset = static_cast<const int64_t*>(data[2]);
        target = static_cast<const int64_t*>(data[3]);
        coefficient = static_cast<const int64_t*>(data[4]);
        return n[3] == n[4] && n[2] > 0 && splits(first, n[1], n_mech, n[2] - 1) &&
               splits(offset, n[2], n[2] - 1, n[3]);
    }

    // Whether the `count` numbers at `ptr` split `size` things into n ranges.
    static bool splits(const int64_t* ptr, std::size_t count, std::size_t n, std::size_t size) {
        return sdim_native::splits(I64Span{ptr, count}, n, size);
    }

private:
    Py_buffer views_[5];
    std::size_t held_ = 0;
};

// The sources of a ModelStore (see sdim._model_store.ModelSources): text k is the gates first[k] ..
// first[k + 1] - 1 joined with "+", or, without names, those bytes of a UTF-8 text. Mechanism i
// joins the texts of its picks with "+", and without picks it has text i.
class SourceTexts {
public:
    // Throws a ValueError where the arrays do not fit together or are not those of m mechanisms.
    SourceTexts(std::size_t m, const ConstInt64Vector& first, nanobind::handle rows, nanobind::handle names,
                const std::optional<ConstInt64Vector>& pick_first, const std::optional<ConstInt64Vector>& pick)
        : first_(view(first)), gates_(!names.is_none()), picked_(pick_first.has_value() && pick.has_value()) {
        std::size_t size = 0;
        if (gates_) {
            held_rows_ = nanobind::cast<ConstInt64Vector>(rows, false);
            rows_ = view(held_rows_);
            if (rows_.n % 4 != 0) refuse();
            size = rows_.n / 4;
            for (nanobind::handle name : nanobind::cast<nanobind::tuple>(names)) {
                PyObject* text = name.ptr();
                if (!PyUnicode_CheckExact(text) || !PyUnicode_IS_ASCII(text) || PyUnicode_GET_LENGTH(text) < 2) refuse();
                starts_.emplace_back(reinterpret_cast<const char*>(PyUnicode_DATA(text)),
                                     static_cast<std::size_t>(PyUnicode_GET_LENGTH(text)));
            }
            for (std::size_t r = 0; r < rows_.n; r += 4)
                if (rows_.p[r] < 0 || rows_.p[r] >= static_cast<int64_t>(starts_.size())) refuse();
        } else {
            held_text_ = nanobind::cast<ConstByteVector>(rows, false);
            text_ = reinterpret_cast<const char*>(held_text_.data());
            size = held_text_.shape(0);
        }
        if (first_.n == 0 || !splits(first_, first_.n - 1, size)) refuse();
        if (picked_) {
            pick_first_ = view(*pick_first);
            pick_ = view(*pick);
            if (!splits(pick_first_, m, pick_.n)) refuse();
            for (std::size_t k = 0; k < pick_.n; ++k)
                if (pick_.p[k] < 0 || pick_.p[k] >= static_cast<int64_t>(texts())) refuse();
        } else if (texts() != m) {
            refuse();
        }
    }

    std::size_t texts() const { return first_.n - 1; }
    bool picked() const { return picked_; }
    // The picks of mechanism i, and their number.
    const int64_t* picks(std::size_t i) const { return pick_.p + pick_first_.p[i]; }
    std::size_t count(std::size_t i) const { return static_cast<std::size_t>(pick_first_.p[i + 1] - pick_first_.p[i]); }

    // Puts the source of mechanism i at the end of `out`, which is not cleared.
    void append(std::string& out, std::size_t i) const {
        if (!picked_) return append_text(out, static_cast<int64_t>(i));
        const int64_t* k = picks(i);
        for (std::size_t j = 0; j < count(i); ++j) {
            if (j != 0) out.push_back('+');
            append_text(out, k[j]);
        }
    }

private:
    static I64Span view(const ConstInt64Vector& a) { return {a.data(), a.shape(0)}; }
    [[noreturn]] static void refuse() { throw nanobind::value_error("the sources of the model do not fit together"); }

    void append_text(std::string& out, int64_t k) const {
        const int64_t lo = first_.p[k], hi = first_.p[k + 1];
        if (!gates_) {
            out.append(text_ + lo, static_cast<std::size_t>(hi - lo));
            return;
        }
        for (int64_t s = lo; s < hi; ++s) {
            const int64_t* row = rows_.p + 4 * s;
            const std::string& start = starts_[static_cast<std::size_t>(row[0])];
            char tail[72];
            char* at = tail;
            write_int(at, row[1]);
            write_chars(at, ":q", 2);
            write_int(at, row[2]);
            if (start[1] == '2') {
                write_chars(at, ",q", 2);
                write_int(at, row[3]);
            }
            if (s != lo) out.push_back('+');
            out.append(start).append(tail, static_cast<std::size_t>(at - tail));
        }
    }

    I64Span first_, rows_{}, pick_first_{}, pick_{};
    const char* text_ = nullptr;
    bool gates_, picked_;
    std::vector<std::string> starts_;
    ConstInt64Vector held_rows_;
    ConstByteVector held_text_;
};

}  // namespace sdim_native
