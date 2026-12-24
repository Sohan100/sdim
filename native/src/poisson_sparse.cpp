// The sparse rows of rows of bits or of values, the native twin of sdim._sparse_events._scan_rows.
//
// The event sampler draws a tile of at most 512 KiB at a time, and the chain walk a piece of a few MiB. This reads
// the columns that are not zero, in the order of the columns, and passes over blocks of zeros. The last
// `columns - detectors` columns are the observables, which stay dense.
#include "poisson_sparse.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "numpy_out.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace sdim_native {
namespace {

namespace nb = nanobind;

// A NumPy array that takes over a vector. numpy_out.hpp knows fewer types.
template <class T>
nb::object owned_array(std::vector<T>&& values) {
    auto* data = new std::vector<T>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(data->data(), {data->size()}, owner).cast();
}

// Bit k of the result says that row[k] is not zero, for the 64 bytes of values at row.
template <class T>
inline uint64_t mask_of(const T* row) {
    constexpr size_t per = 64 / sizeof(T);
    uint64_t mask = 0;
#if defined(__x86_64__) || defined(_M_X64)
    if constexpr (sizeof(T) == 1) {
        for (int k = 0; k < 4; ++k) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 16 * k));
            const auto zero = static_cast<uint64_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())));
            mask |= (zero ^ 0xFFFF) << (16 * k);
        }
        return mask;
    }
#endif
    for (size_t k = 0; k < per; ++k) {
        mask |= static_cast<uint64_t>(row[k] != 0) << k;
    }
    return mask;
}

// The columns and values found, written through pointers into buffers that a thread keeps from call to call.
struct Found {
    std::vector<int64_t> cols;
    std::vector<uint32_t> values;
    size_t n = 0;

    // Room for `more` entries after the n that are there.
    void room(size_t more, bool residues) {
        if (cols.size() < n + more) {
            cols.resize(2 * (n + more));
        }
        if (residues && values.size() < n + more) {
            values.resize(2 * (n + more));
        }
    }
};

// Buffers above this many entries are freed after the call.
constexpr size_t kKeptEntries = size_t{1} << 20;

// Appends the entries of one row of values to `out`, and writes the columns from `detectors` on to `dense`.
template <class T>
inline void scan_values(const T* row, size_t detectors, size_t columns, uint32_t* dense, Found& out) {
    constexpr size_t per = 64 / sizeof(T);
    int64_t* cols = out.cols.data();
    uint32_t* values = out.values.data();
    size_t n = out.n, c = 0;
    for (; c + per <= detectors; c += per) {
        for (uint64_t m = mask_of(row + c); m != 0; m &= m - 1) {
            const size_t t = c + static_cast<size_t>(std::countr_zero(m));
            cols[n] = static_cast<int64_t>(t);
            values[n] = static_cast<uint32_t>(row[t]);
            ++n;
        }
    }
    for (; c < detectors; ++c) {
        cols[n] = static_cast<int64_t>(c);
        values[n] = static_cast<uint32_t>(row[c]);
        n += row[c] != 0;
    }
    for (; c < columns; ++c) {
        dense[c - detectors] = static_cast<uint32_t>(row[c]);
    }
    out.n = n;
}

// The same for a row of bits in little-endian order. The bytes past the last column are not read.
inline void scan_bits(const uint8_t* row, size_t detectors, size_t columns, uint32_t* dense, Found& out) {
    int64_t* cols = out.cols.data();
    size_t n = out.n;
    // Two columns are written whether the word has them or not, and n counts those that it has, so that the usual
    // word needs no branch that a CPU would guess wrong. The buffer has room for both.
    const auto emit = [&](uint64_t w, size_t first) {
        constexpr uint64_t kTop = uint64_t{1} << 63;
        const auto count = static_cast<size_t>(std::popcount(w));
        const uint64_t rest = w & (w - 1);
        cols[n] = static_cast<int64_t>(first + static_cast<size_t>(std::countr_zero(w | kTop)));
        cols[n + 1] = static_cast<int64_t>(first + static_cast<size_t>(std::countr_zero(rest | kTop)));
        if (count > 2) {
            size_t at = n + 2;
            for (uint64_t more = rest & (rest - 1); more != 0; more &= more - 1) {
                cols[at++] = static_cast<int64_t>(first + static_cast<size_t>(std::countr_zero(more)));
            }
        }
        n += count;
    };
    const size_t whole = detectors / 64;
    for (size_t k = 0; k < whole; ++k) {
        uint64_t w;
        std::memcpy(&w, row + 8 * k, 8);
        emit(w, 64 * k);
    }
    if (detectors % 64 != 0) {
        uint64_t w = 0;
        std::memcpy(&w, row + 8 * whole, (detectors % 64 + 7) / 8);
        emit(w & ((uint64_t{1} << (detectors % 64)) - 1), 64 * whole);
    }
    for (size_t c = detectors; c < columns; ++c) {
        dense[c - detectors] = (row[c >> 3] >> (c & 7)) & 1;
    }
    out.n = n;
}

// (counts, columns, values, observables) of `rows`, whose rows hold `columns` columns, as values or as bits. The counts
// and columns are int64, the values and the flat observables uint32, and the values are None for bits.
template <class T>
nb::object row_nonzeros(nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> rows, size_t detectors,
                        size_t columns, bool bits) {
    const size_t shots = rows.shape(0), width = rows.shape(1);
    if (detectors > columns || (bits ? sizeof(T) != 1 || width < (columns + 7) / 8 : width < columns)) {
        throw std::invalid_argument("the rows do not have these columns");
    }
    static thread_local Found found;
    found.n = 0;
    std::vector<int64_t> counts(shots);
    std::vector<uint32_t> obs(shots * (columns - detectors));
    {
        nb::gil_scoped_release release;
        for (size_t r = 0; r < shots; ++r) {
            const T* row = rows.data() + r * width;
            uint32_t* dense = obs.data() + r * (columns - detectors);
            const size_t before = found.n;
            found.room(detectors + 2, !bits);
            if constexpr (sizeof(T) == 1) {
                if (bits) {
                    scan_bits(row, detectors, columns, dense, found);
                } else {
                    scan_values(row, detectors, columns, dense, found);
                }
            } else {
                scan_values(row, detectors, columns, dense, found);
            }
            counts[r] = static_cast<int64_t>(found.n - before);
        }
    }
    const size_t n = found.n;
    nb::object made = bits ? nb::none() : owned_array(std::vector<uint32_t>(found.values.begin(), found.values.begin() + n));
    nb::object cols = numpy_copy<int64_t>(found.cols.data(), n);
    if (cols.is_none()) {
        cols = numpy_array<int64_t>(std::vector<int64_t>(found.cols.begin(), found.cols.begin() + n), n);
    }
    if (found.cols.size() > kKeptEntries) {
        found = Found();
    }
    return nb::make_tuple(numpy_array<int64_t>(std::move(counts), shots), cols, made, owned_array(std::move(obs)));
}

template <class T>
void scan_all(const uint8_t* rows, int64_t stride, int64_t n, size_t detectors, size_t columns, bool bits, SparseOut& out) {
    static thread_local Found found;
    found.n = 0;
    const size_t observables = columns - detectors, at = out.obs.size();
    out.obs.resize(at + static_cast<size_t>(n) * observables);
    for (int64_t r = 0; r < n; ++r) {
        const uint8_t* row = rows + r * stride;
        uint32_t* dense = out.obs.data() + at + static_cast<size_t>(r) * observables;
        const size_t before = found.n;
        found.room(detectors + 2, !bits);
        if (bits) {
            scan_bits(row, detectors, columns, dense, found);
        } else {
            scan_values(reinterpret_cast<const T*>(row), detectors, columns, dense, found);
        }
        out.counts.push_back(static_cast<int64_t>(found.n - before));
    }
    const auto end = static_cast<std::ptrdiff_t>(found.n);
    out.cols.insert(out.cols.end(), found.cols.begin(), found.cols.begin() + end);
    if (!bits) out.values.insert(out.values.end(), found.values.begin(), found.values.begin() + end);
    if (found.cols.size() > kKeptEntries) found = Found();
}

}  // namespace

void scan_rows(const uint8_t* rows, int64_t stride, int64_t n, int64_t detectors, int64_t columns, int item, SparseOut& out) {
    const auto d = static_cast<size_t>(detectors), c = static_cast<size_t>(columns);
    switch (item) {
        case 0:
        case 1: scan_all<uint8_t>(rows, stride, n, d, c, item == 0, out); break;
        case 2: scan_all<uint16_t>(rows, stride, n, d, c, false, out); break;
        default: scan_all<uint32_t>(rows, stride, n, d, c, false, out); break;
    }
}

void bind_poisson_sparse(nb::module_& m) {
    using namespace nb::literals;
    m.def("row_nonzeros", &row_nonzeros<uint8_t>, "rows"_a.noconvert(), "detectors"_a, "columns"_a, "bits"_a);
    m.def("row_nonzeros", &row_nonzeros<uint16_t>, "rows"_a.noconvert(), "detectors"_a, "columns"_a, "bits"_a);
    m.def("row_nonzeros", &row_nonzeros<uint32_t>, "rows"_a.noconvert(), "detectors"_a, "columns"_a, "bits"_a);
    m.def("row_nonzeros", &row_nonzeros<int64_t>, "rows"_a.noconvert(), "detectors"_a, "columns"_a, "bits"_a);
}

}  // namespace sdim_native
