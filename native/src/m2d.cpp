// Measurement records to detectors and observables (see sdim/_m2d.py, whose numpy route gives the
// same bytes).  Every target t is (consts[t] + sum of coefs[k] * record[rows[k]]) mod q for k in
// [offsets[t], offsets[t + 1]), written to output column cols[t].  Columns below `split` go to out0
// and the rest to out1.  At q = 2 the shots are transposed into words of 64 shots per record and
// the targets are XORs of those words.  Integer work only.
#include "compile.hpp"
#include "cpu.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#define SDIM_M2D_X86 1
#define SDIM_M2D_INLINE inline __attribute__((always_inline))
#else
#define SDIM_M2D_X86 0
#define SDIM_M2D_INLINE inline
#endif

namespace sdim_native {
namespace {

using Ints = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Data = nb::ndarray<nb::ro, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Out = nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu>;

struct Targets {
    const int64_t *offsets, *rows, *coefs, *consts, *cols;
    size_t count;
};

struct Sink {
    uint8_t* data;
    size_t width;      // columns of values, not bytes
    size_t row_bytes;  // bytes of one shot
    int itemsize;      // 1, 2, 4 or 8; unused for packed output
};

struct Job {
    const uint8_t* data;
    size_t shots, stride_bytes, columns;
    int itemsize;  // of the input; 0 for bit-packed input
    uint64_t q;
    Targets targets;
    Sink out[2];
    bool packed_out;
    // Set when a value is not a residue mod q.
    size_t bad_shot = 0, bad_column = 0;
    bool bad = false;
};

SDIM_M2D_INLINE void transpose64(uint64_t* a) {
    uint64_t m = 0x00000000FFFFFFFFull;
    for (int j = 32; j != 0; j >>= 1, m ^= m << j) {
        for (int k = 0; k < 64; k += 2 * j) {
            for (int i = k; i < k + j; ++i) {
                const uint64_t t = ((a[i] >> j) ^ a[i + j]) & m;
                a[i] ^= t << j;
                a[i + j] ^= t;
            }
        }
    }
}

// Byte k of the result is bit k of the index.
constexpr std::array<uint64_t, 256> spread_table() {
    std::array<uint64_t, 256> table{};
    for (unsigned v = 0; v < 256; ++v)
        for (int k = 0; k < 8; ++k) table[v] |= uint64_t{(v >> k) & 1u} << (8 * k);
    return table;
}
constexpr std::array<uint64_t, 256> kSpread = spread_table();

// The bits of `count` <= 64 values 0 or 1 of one shot; `bad` collects every other bit of them.
template <class T>
SDIM_M2D_INLINE uint64_t pack_values(const T* values, size_t count, uint64_t& bad) {
    uint64_t bits = 0;
    size_t k = 0;
    if constexpr (sizeof(T) == 1) {
        for (; k + 8 <= count; k += 8) {
            uint64_t x;
            std::memcpy(&x, values + k, 8);
            bad |= x & 0xFEFEFEFEFEFEFEFEull;
            bits |= (((x & 0x0101010101010101ull) * 0x0102040810204080ull) >> 56) << k;
        }
    }
    for (; k < count; ++k) {
        const uint64_t v = static_cast<uint64_t>(static_cast<std::make_unsigned_t<T>>(values[k]));
        bad |= v >> 1;
        bits |= (v & 1) << k;
    }
    return bits;
}

constexpr size_t kGroups = 8;  // 64-shot groups of one block at q = 2

// One block of the q = 2 route: the shots [start, start + count), count <= 64 * kGroups.
// `records` holds kGroups words per input column (rounded up to 64 columns), `values` kGroups words
// per output column.
template <class T>
SDIM_M2D_INLINE void bits_block(Job& job, size_t start, size_t count, uint64_t* records, uint64_t* values) {
    const size_t groups = (count + 63) / 64;
    const size_t words = (job.columns + 63) / 64;
    alignas(64) uint64_t tile[64];
    for (size_t g = 0; g < groups; ++g) {
        const size_t shots = std::min<size_t>(64, count - 64 * g);
        const uint8_t* first = job.data + (start + 64 * g) * job.stride_bytes;
        for (size_t w = 0; w < words; ++w) {
            const size_t width = std::min<size_t>(64, job.columns - 64 * w);
            uint64_t bad = 0;
            for (size_t s = 0; s < shots; ++s) {
                const uint8_t* row = first + s * job.stride_bytes;
                if constexpr (std::is_same_v<T, void>) {
                    uint64_t x = 0;
                    std::memcpy(&x, row + 8 * w, (width + 7) / 8);
                    tile[s] = x;
                } else {
                    tile[s] = pack_values(reinterpret_cast<const T*>(row) + 64 * w, width, bad);
                }
            }
            if constexpr (!std::is_same_v<T, void>) {
                if (bad && !job.bad) {
                    // The first bad value in row order: a later word of an earlier shot counts too.
                    for (size_t s = 0; s < shots && !job.bad; ++s) {
                        const T* row = reinterpret_cast<const T*>(first + s * job.stride_bytes);
                        for (size_t k = 0; k < job.columns; ++k) {
                            if (static_cast<uint64_t>(row[k]) > 1) {
                                job.bad = true;
                                job.bad_shot = start + 64 * g + s;
                                job.bad_column = k;
                                break;
                            }
                        }
                    }
                    return;
                }
            }
            for (size_t s = shots; s < 64; ++s) tile[s] = 0;
            transpose64(tile);
            for (size_t k = 0; k < 64; ++k) records[(64 * w + k) * kGroups + g] = tile[k];
        }
    }
    const Targets& t = job.targets;
    for (size_t i = 0; i < t.count; ++i) {
        alignas(64) uint64_t acc[kGroups];
        const uint64_t fill = (t.consts[i] & 1) ? ~uint64_t{0} : 0;
        for (size_t g = 0; g < kGroups; ++g) acc[g] = fill;
        for (int64_t k = t.offsets[i]; k < t.offsets[i + 1]; ++k) {
            const uint64_t* row = records + t.rows[k] * kGroups;
            for (size_t g = 0; g < kGroups; ++g) acc[g] ^= row[g];
        }
        std::memcpy(values + t.cols[i] * kGroups, acc, sizeof(acc));
    }
    size_t base = 0;
    for (const Sink& out : job.out) {
        for (size_t g = 0; g < groups; ++g) {
            const size_t shots = std::min<size_t>(64, count - 64 * g);
            uint8_t* first = out.data + (start + 64 * g) * out.row_bytes;
            for (size_t w = 0; 64 * w < out.width; ++w) {
                const size_t width = std::min<size_t>(64, out.width - 64 * w);
                for (size_t k = 0; k < width; ++k) tile[k] = values[(base + 64 * w + k) * kGroups + g];
                for (size_t k = width; k < 64; ++k) tile[k] = 0;
                transpose64(tile);
                for (size_t s = 0; s < shots; ++s) {
                    uint8_t* row = first + s * out.row_bytes;
                    const uint64_t x = tile[s];
                    if (job.packed_out) {
                        std::memcpy(row + 8 * w, &x, (width + 7) / 8);
                    } else if (out.itemsize == 1) {
                        uint8_t* dst = row + 64 * w;
                        size_t k = 0;
                        for (; k + 8 <= width; k += 8) std::memcpy(dst + k, &kSpread[(x >> k) & 0xFF], 8);
                        if (k < width) std::memcpy(dst + k, &kSpread[(x >> k) & 0xFF], width - k);
                    } else {
                        uint8_t* dst = row + 64 * w * out.itemsize;
                        for (size_t k = 0; k < width; ++k) {
                            const uint64_t v = (x >> k) & 1;
                            std::memcpy(dst + k * out.itemsize, &v, out.itemsize);  // little-endian
                        }
                    }
                }
            }
        }
        base += out.width;
    }
}

constexpr size_t kLanes = 32;  // shots of one block at q > 2
constexpr size_t kTile = 32;

// One block of the q > 2 route.  `records` holds kLanes residues per input column, and `values`
// kLanes per output column.  Both transposes go in tiles of kTile columns, which stay in cache.
template <class T>
SDIM_M2D_INLINE void residue_block(Job& job, size_t start, size_t count, uint32_t* records, uint32_t* values) {
    const uint64_t q = job.q;
    uint64_t tops[kLanes] = {};
    for (size_t first = 0; first < job.columns; first += kTile) {
        const size_t last = std::min(job.columns, first + kTile);
        for (size_t s = 0; s < count; ++s) {
            const T* row = reinterpret_cast<const T*>(job.data + (start + s) * job.stride_bytes);
            uint64_t top = tops[s];
            for (size_t c = first; c < last; ++c) {
                // A negative value becomes one above every q.
                const uint64_t v = static_cast<uint64_t>(row[c]);
                top = std::max(top, v);
                records[c * kLanes + s] = static_cast<uint32_t>(v);
            }
            tops[s] = top;
        }
    }
    for (size_t s = 0; s < count; ++s) {
        if (tops[s] < q) continue;
        const T* row = reinterpret_cast<const T*>(job.data + (start + s) * job.stride_bytes);
        for (size_t c = 0; c < job.columns; ++c) {
            if (static_cast<uint64_t>(row[c]) >= q) {
                job.bad = true;
                job.bad_shot = start + s;
                job.bad_column = c;
                return;
            }
        }
    }
    const Targets& t = job.targets;
    const uint32_t q32 = static_cast<uint32_t>(q);
    for (size_t i = 0; i < t.count; ++i) {
        alignas(64) uint32_t acc[kLanes];
        for (size_t s = 0; s < kLanes; ++s) acc[s] = static_cast<uint32_t>(t.consts[i]);
        for (int64_t k = t.offsets[i]; k < t.offsets[i + 1]; ++k) {
            const uint32_t* row = records + t.rows[k] * kLanes;
            const uint64_t c = static_cast<uint64_t>(t.coefs[k]);
            // q < 2**31, so a sum of two residues fits, and t - q wraps above t when t < q.
            if (c == 1) {
                for (size_t s = 0; s < kLanes; ++s) {
                    const uint32_t v = acc[s] + row[s];
                    acc[s] = std::min(v, v - q32);
                }
            } else if (c == q - 1) {
                for (size_t s = 0; s < kLanes; ++s) {
                    const uint32_t v = acc[s] - row[s];
                    acc[s] = std::min(v, v + q32);
                }
            } else {
                for (size_t s = 0; s < count; ++s) acc[s] = static_cast<uint32_t>((acc[s] + c * row[s]) % q);
            }
        }
        std::memcpy(values + t.cols[i] * kLanes, acc, sizeof(acc));
    }
    size_t base = 0;
    for (const Sink& out : job.out) {
        for (size_t first = 0; first < out.width; first += kTile) {
            const size_t last = std::min(out.width, first + kTile);
            for (size_t s = 0; s < count; ++s) {
                uint8_t* row = out.data + (start + s) * out.row_bytes;
                for (size_t c = first; c < last; ++c) {
                    const uint64_t v = values[(base + c) * kLanes + s];
                    switch (out.itemsize) {  // little-endian
                        case 1: row[c] = static_cast<uint8_t>(v); break;
                        case 2: std::memcpy(row + 2 * c, &v, 2); break;
                        case 4: std::memcpy(row + 4 * c, &v, 4); break;
                        default: std::memcpy(row + 8 * c, &v, 8); break;
                    }
                }
            }
        }
        base += out.width;
    }
}

template <class T>
SDIM_M2D_INLINE void run_body(Job& job) {
    const size_t outputs = job.out[0].width + job.out[1].width;
    if (job.q == 2) {
        std::vector<uint64_t> records((job.columns + 63) / 64 * 64 * kGroups);
        std::vector<uint64_t> values(outputs * kGroups);
        for (size_t start = 0; start < job.shots && !job.bad; start += 64 * kGroups)
            bits_block<T>(job, start, std::min(64 * kGroups, job.shots - start), records.data(), values.data());
    } else if constexpr (!std::is_same_v<T, void>) {
        std::vector<uint32_t> records(job.columns * kLanes);
        std::vector<uint32_t> values(outputs * kLanes);
        for (size_t start = 0; start < job.shots && !job.bad; start += kLanes)
            residue_block<T>(job, start, std::min(kLanes, job.shots - start), records.data(), values.data());
    }
}

template <class T>
void run_base(Job& job) { run_body<T>(job); }
#if SDIM_M2D_X86 && (defined(__GNUC__) || defined(__clang__))
template <class T>
__attribute__((target("avx2"))) void run_avx2(Job& job) { run_body<T>(job); }
template <class T>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) void run_avx512(Job& job) { run_body<T>(job); }
#endif

template <class T>
void run_typed(Job& job) {
#if SDIM_M2D_X86
    if (best_isa() == Isa::avx512) return run_avx512<T>(job);
    if (best_isa() == Isa::avx2) return run_avx2<T>(job);
#endif
    run_base<T>(job);
}

Sink sink(const Out& out, size_t width, bool packed) {
    Sink s{};
    s.data = static_cast<uint8_t*>(out.data());
    s.itemsize = static_cast<int>(out.itemsize());
    s.width = width;
    const size_t expected = packed ? (width + 7) / 8 : width;
    if (out.shape(1) != expected || (packed && s.itemsize != 1)) throw nb::value_error("m2d: output shape");
    s.row_bytes = out.shape(1) * s.itemsize;
    return s;
}

// None, or (shot, column) of the first value that is not a residue mod q.
std::optional<std::pair<size_t, size_t>> m2d_run(Data data, bool packed_in, size_t columns, uint64_t q,
                                                 Ints offsets, Ints rows, Ints coefs, Ints consts, Ints cols,
                                                 Out out0, size_t width0, Out out1, size_t width1,
                                                 bool packed_out) {
    Job job{};
    job.data = static_cast<const uint8_t*>(data.data());
    job.shots = data.shape(0);
    job.columns = columns;
    job.q = q;
    job.packed_out = packed_out;
    const nb::dlpack::dtype dtype = data.dtype();
    job.itemsize = packed_in ? 0 : static_cast<int>(data.itemsize());
    job.stride_bytes = data.shape(1) * data.itemsize();
    if (q < 2 || q >= (uint64_t{1} << 31) || (packed_out && q != 2) || (packed_in && q != 2)) {
        throw nb::value_error("m2d: dimension");
    }
    if (data.shape(1) != (packed_in ? (columns + 7) / 8 : columns) || (packed_in && data.itemsize() != 1)) {
        throw nb::value_error("m2d: input shape");
    }
    // The CSR arrays come from sdim/_m2d.py; a wrong one must not read or write out of bounds.
    const size_t count = consts.shape(0);
    if (offsets.shape(0) != count + 1 || cols.shape(0) != count || coefs.shape(0) != rows.shape(0)) {
        throw nb::value_error("m2d: target arrays");
    }
    for (size_t i = 0; i < count; ++i) {
        if (offsets(i) < 0 || offsets(i + 1) < offsets(i) || cols(i) < 0 ||
            static_cast<uint64_t>(cols(i)) >= width0 + width1) {
            throw nb::value_error("m2d: target arrays");
        }
    }
    if (count && static_cast<uint64_t>(offsets(count)) > rows.shape(0)) throw nb::value_error("m2d: target arrays");
    for (size_t k = 0; k < rows.shape(0); ++k) {
        if (rows(k) < 0 || static_cast<uint64_t>(rows(k)) >= columns) throw nb::value_error("m2d: record index");
    }
    if (out0.shape(0) != job.shots || out1.shape(0) != job.shots) throw nb::value_error("m2d: output shape");
    job.targets = {offsets.data(), rows.data(), coefs.data(), consts.data(), cols.data(), count};
    job.out[0] = sink(out0, width0, packed_out);
    job.out[1] = sink(out1, width1, packed_out);
    const bool is_signed = dtype.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int);
    {
        nb::gil_scoped_release release;
        switch (job.itemsize) {
            case 0: run_typed<void>(job); break;
            case 1: is_signed ? run_typed<int8_t>(job) : run_typed<uint8_t>(job); break;
            case 2: is_signed ? run_typed<int16_t>(job) : run_typed<uint16_t>(job); break;
            case 4: is_signed ? run_typed<int32_t>(job) : run_typed<uint32_t>(job); break;
            default: is_signed ? run_typed<int64_t>(job) : run_typed<uint64_t>(job); break;
        }
    }
    if (job.bad) return std::make_pair(job.bad_shot, job.bad_column);
    return std::nullopt;
}

}  // namespace

void bind_m2d(nb::module_& m) {
    m.def("m2d_run", &m2d_run, "data"_a.noconvert(), "packed_in"_a, "columns"_a, "q"_a, "offsets"_a.noconvert(),
          "rows"_a.noconvert(), "coefs"_a.noconvert(), "consts"_a.noconvert(), "cols"_a.noconvert(),
          "out0"_a.noconvert(), "width0"_a, "out1"_a.noconvert(), "width1"_a, "packed_out"_a);
}

}  // namespace sdim_native
