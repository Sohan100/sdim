// The rows of the event sampler at q > 2 in the layout of a sample: detectors and observables apart, as values of 1, 2, 4
// or 8 bytes. They are written straight from the residues of a tile.
#include "poisson_rows.hpp"

#include <cstring>

namespace sdim_native {
namespace {

template <class From, class T>
void widen(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, uint8_t* out) {
    for (int64_t i = 0; i < n; ++i) {
        const From* row = reinterpret_cast<const From*>(rows + i * stride) + begin;
        T* to = reinterpret_cast<T*>(out) + i * width;
        if constexpr (sizeof(From) == sizeof(T)) {
            std::memcpy(to, row, static_cast<size_t>(width) * sizeof(T));
        } else {
            for (int64_t k = 0; k < width; ++k) {
                to[k] = row[k];
            }
        }
    }
}

template <class From>
void widen_to(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, int item, uint8_t* out) {
    switch (item) {
        case 1: return widen<From, uint8_t>(rows, stride, n, begin, width, out);
        case 2: return widen<From, uint16_t>(rows, stride, n, begin, width, out);
        case 4: return widen<From, uint32_t>(rows, stride, n, begin, width, out);
        default: return widen<From, uint64_t>(rows, stride, n, begin, width, out);
    }
}

}  // namespace

void write_residues(const uint8_t* rows, int from, int64_t stride, int64_t n, int64_t begin, int64_t width, int item,
                    uint8_t* out, Write, Isa) {
    switch (from) {
        case 1: return widen_to<uint8_t>(rows, stride, n, begin, width, item, out);
        case 2: return widen_to<uint16_t>(rows, stride, n, begin, width, item, out);
        default: return widen_to<uint32_t>(rows, stride, n, begin, width, item, out);
    }
}

}  // namespace sdim_native
