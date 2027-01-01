// The DEM sampler's walk (sdim.dem._sample_chunks and _sample_chunks_bits) in C++.
#pragma once

#include "magic_walk.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

// Adds dem_walk_tables and dem_walk to the module.
void register_dem_walk(nanobind::module_& m);

// dem_walk_plan and dem_walk for other C++ callers (sdim.dem.CompiledDemSampler's native core):
// the same functions, the arrays passed as spans rather than converted from Python.
namespace sdim_walk {
namespace nb = nanobind;

// GCC's address sanitizer can place a 64-byte-aligned local 32 bytes off on its fake stack.
// Only for scalar scratch and kernels that accept unaligned arrays.
#if defined(__SANITIZE_ADDRESS__)
constexpr size_t kScalarStackAlignment = 16;
#else
constexpr size_t kScalarStackAlignment = 64;
#endif

// What the walk reads of an array: its data, shape and dtype (and, for rows, strides in items), as
// a nanobind view of the array gives them. It holds no reference: the caller keeps the data alive.
template <typename T, size_t N>
struct Span {
    T* ptr = nullptr;
    size_t dims[N] = {};
    T* data() const { return ptr; }
    size_t shape(size_t i) const { return dims[i]; }
};

struct Rows {
    void* ptr = nullptr;
    size_t dims[2] = {};
    int64_t strides[2] = {};
    nb::dlpack::dtype dt;
    void* data() const { return ptr; }
    size_t shape(size_t i) const { return dims[i]; }
    int64_t stride(size_t i) const { return strides[i]; }
    nb::dlpack::dtype dtype() const { return dt; }
};

struct Pack {
    const void* ptr = nullptr;
    size_t dims[1] = {};
    nb::dlpack::dtype dt;
    const void* data() const { return ptr; }
    size_t shape(size_t i) const { return dims[i]; }
    nb::dlpack::dtype dtype() const { return dt; }
};

using I64_1 = Span<const int64_t, 1>;
using I64_2 = Span<const int64_t, 2>;
using U64_1 = Span<const uint64_t, 1>;
using U64_2 = Span<const uint64_t, 2>;
using F64_1 = Span<const double, 1>;

template <typename T, size_t N, typename A>
Span<T, N> span_of(const A& a) {
    Span<T, N> s;
    s.ptr = a.data();
    for (size_t i = 0; i < N; ++i) s.dims[i] = a.shape(i);
    return s;
}

template <typename A>
Rows rows_of(const A& a) {
    Rows r;
    r.ptr = a.data();
    for (size_t i = 0; i < 2; ++i) {
        r.dims[i] = a.shape(i);
        r.strides[i] = a.stride(i);
    }
    r.dt = a.dtype();
    return r;
}

template <typename A>
Pack pack_of(const A& a) {
    Pack p;
    p.ptr = a.data();
    p.dims[0] = a.shape(0);
    p.dt = a.dtype();
    return p;
}

using ConstI64_1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstI64_2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstU64_1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstU64_2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstF64_1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using AnyRows = nb::ndarray<nb::ndim<2>, nb::device::cpu>;
using AnyPack = nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// dem_walk_plan: a DemWalkPlan, or None. Unlike dem_walk_plan, the plan reads `pack` itself rather than a
// copy: the caller keeps it unchanged for the plan's life (DemSamplerCore).
nb::object plan(const I64_2& info, const Pack& pack, const I64_2& tab_info, const I64_1& always_off,
                const I64_1& bin_ptr, int64_t d);
// Whether dem_walk_tables has been called.
bool tables_set();
// The function (r, out, count) that sets out[j] to ln_fast of the skip draw r[j] with an instruction set, for any
// count. Null before dem_walk_tables.
using Logs = void (*)(const uint64_t*, double*, int64_t);
Logs logs_with(const std::string& isa);
// dem_walk, `plan` being a DemWalkPlan.
bool walk(nb::handle plan, int64_t c_lo, int64_t c_hi, const Rows& det, const Rows& obs, int64_t chunk,
          const U64_2& states, const I64_1& bin_ptr, const F64_1& bin_pmax, const F64_1& bin_log_keep,
          const I64_1& always_off, const Pack& pack, int64_t d, uint64_t thresh, uint64_t nprime,
          const I64_2& tab_info, const U64_1& tab_keep, const I64_1& tab_alias, const U64_1& tab_coef,
          int64_t bits_nd, const std::string& isa);

// Make a qubit lane plan directly from the first walk, without arrays of the model or a detector mask.
nb::object unmasked_plan(nb::handle walk, int width, const sdim_magic::Axes& axes, const I64_1& bin_ptr,
                         const F64_1& bin_pmax, const F64_1& bin_log_keep, const I64_1& always_off);

// Calls of a compiled sampler above q = 2 with rotating axes. Each output item is 1, 2, 4 or 8 bytes.
nb::object t_gate_call(nb::handle walk, int64_t width, const U64_2& states, int64_t shots, nb::object rest,
                       int64_t used, int64_t nd, int item);

// The rows of the next `shots` shots of a model with T gates and no table: (det, obs, the last block when only its first
// rows are used, or None), as magic_lane_call gives them.  magic_walk draws them with the `axes`, at q = 2, and dem_walk
// without.  None for a model that it does not take.  `item` is the size of a value, 1 (uint8) or 8 (int64), `nd` the
// number of detectors and `rest` the block drawn last, of which `used` rows were given, or None.
nb::object magic_call(nb::handle plan, const sdim_magic::Axes* axes, int64_t d, int64_t width, const I64_1& bin_ptr, const F64_1& bin_pmax,
                      const F64_1& bin_log_keep, const I64_1& always_off, const Pack& pack, const U64_2& states,
                      int64_t shots, nb::object rest, int64_t used, int64_t nd, int item, const std::string& isa);

// ---- Models with T gates at q = 2 in lanes, see magic_wide.hpp ----

// What the lanes read of the chains, a bit per position.
struct WideAxes {
    uint64_t first[4]{};   // the first positions of the chains
    uint64_t alone[4]{};   // an active shot has a term here
    uint64_t second[4]{};  // the second positions of pairs that turn in opposite ways

    // Whether a shot may have a term: `acc` has the positions where it is active and those that its faults touch. A
    // pair that turns in opposite ways has none when the shot is active on both and no fault touches the second one.
    [[gnu::always_inline]] bool turns(const uint64_t* acc) const {
        uint64_t some = 0, carry = 0;
        for (int w = 0; w < 4; ++w) {
            const uint64_t a = acc[w], before = a << 1 | carry;
            carry = a >> 63;
            some |= (a & alone[w]) | (((a ^ before) | (a & acc[4 + w])) & second[w]);
        }
        return some != 0;
    }
};

// The positions from i to the end of its chain, for every i. A fault that flips position i makes the shot active on
// them, or no longer active.
inline std::array<std::array<uint64_t, 4>, 256> chain_ends(const WideAxes& axes) {
    std::array<std::array<uint64_t, 4>, 256> from{};
    for (size_t i = 256; i-- > 0;) {
        if (i + 1 < 256 && !((axes.first[(i + 1) >> 6] >> ((i + 1) & 63)) & 1)) from[i] = from[i + 1];
        from[i][i >> 6] |= uint64_t{1} << (i & 63);
    }
    return from;
}

// The rotation of a shot, from the positions where it is active and those that its faults touch. It takes its coins from
// next(source) and flips the row (det, obs).
struct WideTurn {
    void* self;
    void (*turn)(void* self, const uint64_t* active, const uint64_t* touched, void* source, uint64_t (*next)(void*),
                 uint8_t* det, uint8_t* obs);
};

struct WideRows {
    uint8_t *det, *obs;
    int64_t ds, os;  // the bytes of a row
    int item;        // the bytes of a value, 0 for bit-packed rows
};

// The lanes for the model of a DemWalkPlan whose targets from n_real on are chain positions, or null when they do not
// take it.
std::shared_ptr<const void> wide_plan(nb::handle plan, const I64_1& bin_ptr, const F64_1& bin_pmax, const F64_1& bin_log_keep,
                                      int64_t n_always, const WideAxes& axes, int64_t nd, int64_t n_real);
// Writes n blocks of 256 shots, the same rows as MagicShotWalk. Without the GIL.
void wide_rows(const void* plan, const uint64_t* states, int64_t n, const WideRows& rows, const WideTurn& turn,
               const std::string& isa);
}  // namespace sdim_walk
