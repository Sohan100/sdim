// The fast walk of the DEM sampler, `_walk_bits` and `_walk_residues` of sdim/dem_fast.py, in C++.
//
// Both read the random numbers of the numba kernels in the same order and do the same binary64
// operations in the same order (CMakeLists.txt: -ffp-contract=off), so a seed gives the same rows.
// See the docstring of sdim/dem_fast.py for the walk. The numba kernels stay the fallback (no
// extension, an older one, SDIM_NO_NATIVE, or an output these do not take).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "compile.hpp"
#include "cpu.hpp"
#include "lengths.hpp"

using sdim_native::len_of;
using sdim_native::require;

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define SDIM_FAST_X86 1
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace {

template <typename T>
using In = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <typename T>
using In2 = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Out = nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu>;

constexpr int64_t kLine = 0, kSubWord = 1, kTable = 3, kSubOne = 4, kSubMany = 5;
constexpr uint64_t kKeepAll = uint64_t(1) << 63;
constexpr uint64_t kLow32 = 0xFFFFFFFFull;
// A * in tab_coef (sdim.dem._PACKED_STAR). Its lowest bit is 1, which is what the walk at q = 2 reads.
constexpr uint64_t kStar = ~uint64_t(0);

// xoshiro256**, as sdim.dem._next_u64.
struct Rng {
    uint64_t s0, s1, s2, s3;
    uint64_t next() {
        const uint64_t result = std::rotl(s1 * 5, 7) * 9;
        const uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = std::rotl(s3, 45);
        return result;
    }
};

// What every bin of a walk reads.
struct Model {
    const double* ln_c;
    const double* inv_c;
    const uint64_t* thr;
    const int64_t* tab_of;
    const int64_t* tab_info;    // rows of 5
    const uint64_t* tab_keep;
    const int64_t* tab_alias;
    const uint64_t* tab_coef;
};

// ln(u) for u = (2 m + 1) * 2**-54, m the top 53 bits of r: sdim.dem_fast._log_unit, step for step.
inline double log_unit(const Model& m, uint64_t r) {
    const uint64_t n = (r >> 10) | 1;
    const int lz = std::countl_zero(n);
    const uint64_t x = n << lz;
    const uint64_t i = (x >> 55) & 255;
    const uint64_t centre = 0x8000000000000000ull + (i << 55) + 0x40000000000000ull;
    const double t = static_cast<double>(static_cast<int64_t>(x - centre)) * m.inv_c[i];
    const double t2 = t * t;
    const double lo = t + t2 * -0.5;
    const double hi = 0.3333333333333333 + t * -0.25 + t2 * 0.2;
    const double p = lo + (t2 * t) * hi;
    return static_cast<double>(9 - lz) * 0x1.62e42fefa39efp-1 + (m.ln_c[i] + p);
}

// The candidates of one bin, in order: the mechanism j and the shot s of each that thinning keeps.
template <typename Fire>
inline void candidates(const Model& m, int64_t first, int64_t mechanisms, double inv, Rng& rng, Fire&& fire) {
    const double total = static_cast<double>(mechanisms * 256);
    double posf = -1.0;
    for (;;) {
        // floor of a number that is not negative, or one that ends the bin whatever its fraction is.
        const double skip = log_unit(m, rng.next()) * inv;
        posf += 1.0 + (skip < total ? static_cast<double>(static_cast<int64_t>(skip)) : skip);
        if (!(posf < total)) return;
        const uint64_t pos = static_cast<uint64_t>(static_cast<int64_t>(posf));
        const int64_t j = first + static_cast<int64_t>(pos >> 8);
        const uint64_t th = m.thr[j];
        if (th != kKeepAll && (rng.next() >> 1) >= th) continue;
        fire(j, static_cast<int64_t>(pos & 255));
    }
}

// The row of table tb that a firing draws (sdim.dem_fast._table_row).
inline int64_t table_row(const Model& m, int64_t tb, Rng& rng) {
    const int64_t* info = m.tab_info + 5 * tb;
    const int64_t n_alt = info[1];
    int64_t alt = 0;
    if (n_alt > 1) {
        uint64_t prod;
        do {
            prod = (rng.next() >> 32) * static_cast<uint64_t>(n_alt);
        } while ((prod & kLow32) < static_cast<uint64_t>(info[4]));
        alt = static_cast<int64_t>(prod >> 32);
        if (rng.next() >= m.tab_keep[info[0] + alt]) alt = m.tab_alias[info[0] + alt];
    }
    return alt;
}

// ------------------------------------------------------------------ writing the rows

// Calls f with an unsigned zero of `size` bytes, the entry type of an integer or boolean output. The
// values are not negative, so the unsigned type of the same width stores them. f holds the loop, which
// then has its type and can be vectorized.
template <typename F>
inline void with_entry(size_t size, F&& f) {
    switch (size) {
        case 1: f(uint8_t{}); break;
        case 2: f(uint16_t{}); break;
        case 4: f(uint32_t{}); break;
        default: f(uint64_t{}); break;
    }
}

// Runs f compiled for the instruction set `isa` (one of x86_bmi_kernel) of the CPU, as numba compiles its kernels: the
// extension itself targets the baseline. -ffp-contract=off keeps the results those of the baseline.
#if defined(SDIM_FAST_X86) && (defined(__GNUC__) || defined(__clang__))
template <typename F>
__attribute__((target("avx2,bmi,bmi2,lzcnt"), flatten)) void on_avx2(const F& f) {
    f();
}
template <typename F>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,bmi,bmi2,lzcnt"), flatten)) void on_avx512(const F& f) {
    f();
}
#endif
template <typename F>
void on_isa(sdim_native::Isa isa, const F& f) {
#ifdef SDIM_FAST_X86
    switch (isa) {
        case sdim_native::Isa::avx512: on_avx512(f); return;
        case sdim_native::Isa::avx2: on_avx2(f); return;
        default: break;
    }
#endif
    f();
}

struct Rows {
    void* data;
    size_t size;        // bytes of an entry
    int64_t width;
};

inline bool rows_of(const Out& out, Rows& rows) {
    const auto code = out.dtype().code;
    const size_t bits = out.dtype().bits;
    if (code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) &&
        code != static_cast<uint8_t>(nb::dlpack::dtype_code::UInt) &&
        code != static_cast<uint8_t>(nb::dlpack::dtype_code::Bool))
        return false;
    if (bits != 8 && bits != 16 && bits != 32 && bits != 64) return false;
    rows = {out.data(), bits / 8, static_cast<int64_t>(out.shape(1))};
    return true;
}

// The uint64 whose byte k is bit k of the byte b.
inline uint64_t spread_byte(uint64_t b) {
    const uint64_t x = (b * 0x0101010101010101ull) & 0x8040201008040201ull;
    return ((x + 0x7F7F7F7F7F7F7F7Full) >> 7) & 0x0101010101010101ull;
}

// Bit t of the block's buffer from byte `from` of row s onwards, to entry t of row row0 + s of out.
void spread_bits(const uint64_t* words, int64_t row_bytes, int64_t from, const Rows& out, int64_t row0,
                 int64_t n_rows) {
    const int64_t width = out.width;
    if constexpr (std::endian::native == std::endian::little) {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(words) + from;
        with_entry(out.size, [&](auto zero) {
            using Value = decltype(zero);
            for (int64_t s = 0; s < n_rows; ++s) {
                const uint8_t* src = bytes + s * row_bytes;
                Value* dst = static_cast<Value*>(out.data) + (row0 + s) * width;
                int64_t t = 0;
                if constexpr (sizeof(Value) == 1) {
                    for (; t + 8 <= width; t += 8) {
                        const uint64_t v = spread_byte(src[t >> 3]);
                        std::memcpy(dst + t, &v, 8);
                    }
                }
                // 64 bits at a time (the buffer has a spare word after its last row).
                for (; t + 64 <= width; t += 64) {
                    uint64_t w;
                    std::memcpy(&w, src + (t >> 3), 8);
                    for (int b = 0; b < 64; ++b) dst[t + b] = static_cast<Value>((w >> b) & 1);
                }
                if (t < width) {
                    uint64_t w;
                    std::memcpy(&w, src + (t >> 3), 8);
                    for (int b = 0; b < static_cast<int>(width - t); ++b)
                        dst[t + b] = static_cast<Value>((w >> b) & 1);
                }
            }
        });
    } else {
        for (int64_t s = 0; s < n_rows; ++s) {
            const int64_t base = 8 * (s * row_bytes + from), o0 = (row0 + s) * width;
            with_entry(out.size, [&](auto zero) {
                auto* dst = static_cast<decltype(zero)*>(out.data) + o0;
                for (int64_t t = 0; t < width; ++t)
                    dst[t] = static_cast<decltype(zero)>((words[(base + t) >> 6] >> ((base + t) & 63)) & 1);
            });
        }
    }
}

// The bytes `from` onwards of each row of the buffer to the rows of a uint8 array (bit-packed rows).
void copy_bytes(const uint64_t* words, int64_t row_bytes, int64_t from, const Rows& out, int64_t row0,
                int64_t n_rows) {
    const int64_t width = out.width;
    if (width == 0) return;
    uint8_t* dst = static_cast<uint8_t*>(out.data) + row0 * width;
    for (int64_t s = 0; s < n_rows; ++s, dst += width) {
        const int64_t i0 = s * row_bytes + from;
        if constexpr (std::endian::native == std::endian::little) {
            std::memcpy(dst, reinterpret_cast<const uint8_t*>(words) + i0, static_cast<size_t>(width));
        } else {
            for (int64_t i = 0; i < width; ++i)
                dst[i] = static_cast<uint8_t>(words[(i0 + i) >> 3] >> (((i0 + i) & 7) << 3));
        }
    }
}

// ------------------------------------------------------------------ q = 2

template <typename Entry>
void walk_bits(const Model& m, int64_t c_lo, int64_t c_hi, const uint64_t* states, const int64_t* bin_ptr,
               const double* bin_inv, const int64_t* bin_kind, const int64_t* bin_rank, int64_t n_bins,
               const int64_t* ent_ptr, const Entry* ent, int gshift, int64_t nd, int64_t no, int64_t rows,
               const Rows& det, const Rows& obs, bool packed) {
    const int64_t nbd = (nd + 7) >> 3, nbo = (no + 7) >> 3;
    const int64_t row_bytes = nbd + nbo;
    const uint64_t row_bits = static_cast<uint64_t>(8 * row_bytes);
    std::vector<uint64_t> buffer(static_cast<size_t>(32 * row_bytes + 1));
    uint64_t* buf = buffer.data();
    int64_t most = 1;
    for (int64_t b = 0; b < n_bins; ++b) most = std::max(most, (bin_rank[b] + 63) >> 6);
    std::vector<uint64_t> scratch(static_cast<size_t>(most));
    uint64_t* sw = scratch.data();
    const uint64_t gmask = (uint64_t(1) << gshift) - 1;

    for (int64_t c = c_lo; c < c_hi; ++c) {
        Rng rng{states[4 * c], states[4 * c + 1], states[4 * c + 2], states[4 * c + 3]};
        std::fill(buffer.begin(), buffer.end(), 0);
        for (int64_t b = 0; b < n_bins; ++b) {
            const int64_t first = bin_ptr[b], count = bin_ptr[b + 1] - first;
            const int64_t kind = bin_kind[b], rank = bin_rank[b];
            if (kind == kLine) {
                candidates(m, first, count, bin_inv[b], rng, [&](int64_t j, int64_t s) {
                    const uint64_t xr = static_cast<uint64_t>(s) * row_bits;
                    for (int64_t e = ent_ptr[j], e1 = ent_ptr[j + 1]; e < e1; ++e) {
                        const uint64_t x = xr + (static_cast<uint64_t>(ent[e]) >> gshift);
                        buf[x >> 6] ^= uint64_t(1) << (x & 63);
                    }
                });
            } else if (kind == kSubWord) {
                const int top = static_cast<int>(64 - rank);
                candidates(m, first, count, bin_inv[b], rng, [&](int64_t j, int64_t s) {
                    uint64_t r;
                    do {
                        r = rng.next();
                    } while ((r >> top) == 0);
                    const uint64_t xr = static_cast<uint64_t>(s) * row_bits;
                    for (int64_t e = ent_ptr[j], e1 = ent_ptr[j + 1]; e < e1; ++e) {
                        const uint64_t code = static_cast<uint64_t>(ent[e]);
                        const uint64_t x = xr + (code >> gshift);
                        buf[x >> 6] ^= ((r >> (63 - (code & gmask))) & 1) << (x & 63);
                    }
                });
            } else {
                const int64_t nw = (rank + 63) >> 6;
                candidates(m, first, count, bin_inv[b], rng, [&](int64_t j, int64_t s) {
                    if (kind == kTable) {
                        const int64_t tb = m.tab_of[j];
                        const int64_t alt = table_row(m, tb, rng);
                        const int64_t width = m.tab_info[5 * tb + 3];
                        const int64_t base = m.tab_info[5 * tb + 2] + alt * width;
                        std::fill(sw, sw + nw, 0);
                        for (int64_t g = 0; g < width; ++g)
                            if (m.tab_coef[base + g] & 1) sw[g >> 6] |= uint64_t(1) << (63 - (g & 63));
                    } else {
                        const int last = static_cast<int>(64 * nw - rank);
                        bool nonzero = false;
                        while (!nonzero) {
                            for (int64_t i = 0; i < nw; ++i) {
                                uint64_t r = rng.next();
                                if (i == nw - 1) r = (r >> last) << last;
                                sw[i] = r;
                                nonzero |= r != 0;
                            }
                        }
                    }
                    const uint64_t xr = static_cast<uint64_t>(s) * row_bits;
                    for (int64_t e = ent_ptr[j], e1 = ent_ptr[j + 1]; e < e1; ++e) {
                        const uint64_t code = static_cast<uint64_t>(ent[e]);
                        const uint64_t g = code & gmask;
                        const uint64_t x = xr + (code >> gshift);
                        buf[x >> 6] ^= ((sw[g >> 6] >> (63 - (g & 63))) & 1) << (x & 63);
                    }
                });
            }
        }
        const int64_t row0 = c * 256;
        const int64_t n_rows = std::min<int64_t>(256, rows - row0);
        if (n_rows <= 0) continue;
        if (packed) {
            copy_bytes(buf, row_bytes, 0, det, row0, n_rows);
            copy_bytes(buf, row_bytes, nbd, obs, row0, n_rows);
        } else {
            spread_bits(buf, row_bytes, 0, det, row0, n_rows);
            spread_bits(buf, row_bytes, nbd, obs, row0, n_rows);
        }
    }
}

// ------------------------------------------------------------------ any q

template <typename Work, typename Target>
void walk_residues(const Model& m, int64_t c_lo, int64_t c_hi, const uint64_t* states, const int64_t* bin_ptr,
                   const double* bin_inv, const int64_t* bin_kind, const int64_t* bin_rank, int64_t n_bins,
                   const int64_t* gen_ptr, const int64_t* ent_ptr, const Target* ent_tgt, const int64_t* ent_val,
                   int64_t q, uint64_t nprime, int64_t nd, int64_t no, int64_t rows, const Rows& det,
                   const Rows& obs) {
    const uint64_t qu = static_cast<uint64_t>(q), one_less = qu - 1;
    const uint64_t thresh = (uint64_t(1) << 32) % qu;
    const uint64_t thresh1 = q > 2 ? (uint64_t(1) << 32) % one_less : 0;
    int64_t most = 1;
    for (int64_t b = 0; b < n_bins; ++b) most = std::max(most, bin_rank[b]);
    std::vector<uint64_t> drawn(static_cast<size_t>(most));
    uint64_t* coef = drawn.data();
    const int64_t width = nd + no;
    std::vector<Work> buffer(static_cast<size_t>(256 * width));
    Work* buf = buffer.data();

    for (int64_t c = c_lo; c < c_hi; ++c) {
        Rng rng{states[4 * c], states[4 * c + 1], states[4 * c + 2], states[4 * c + 3]};
        std::fill(buffer.begin(), buffer.end(), Work(0));
        for (int64_t b = 0; b < n_bins; ++b) {
            const int64_t first = bin_ptr[b], kind = bin_kind[b];
            candidates(m, first, bin_ptr[b + 1] - first, bin_inv[b], rng, [&](int64_t j, int64_t s) {
                const int64_t g0 = gen_ptr[j], n_gen = gen_ptr[j + 1] - g0;
                if (kind == kSubOne) {
                    uint64_t prod;
                    do {
                        prod = (rng.next() >> 32) * one_less;
                    } while ((prod & kLow32) < thresh1);
                    coef[0] = (prod >> 32) + 1;
                } else if (kind == kSubMany) {
                    bool nonzero = false;
                    while (!nonzero) {
                        for (int64_t g = 0; g < n_gen; ++g) {
                            uint64_t prod;
                            do {
                                prod = (rng.next() >> 32) * qu;
                            } while ((prod & kLow32) < thresh);
                            coef[g] = prod >> 32;
                            nonzero |= coef[g] != 0;
                        }
                    }
                } else {
                    const int64_t tb = m.tab_of[j];
                    const int64_t base = m.tab_info[5 * tb + 2] + table_row(m, tb, rng) * n_gen;
                    for (int64_t g = 0; g < n_gen; ++g) {
                        coef[g] = m.tab_coef[base + g];
                        if (coef[g] != kStar) continue;
                        // A * of the row: a number of its own, uniform on 1 .. q - 1.
                        uint64_t prod;
                        do {
                            prod = (rng.next() >> 32) * one_less;
                        } while ((prod & kLow32) < thresh1);
                        coef[g] = (prod >> 32) + 1;
                    }
                }
                Work* row = buf + s * width;
                for (int64_t g = 0; g < n_gen; ++g) {
                    const uint64_t a = coef[g];
                    if (a == 0) continue;
                    for (int64_t e = ent_ptr[g0 + g], e1 = ent_ptr[g0 + g + 1]; e < e1; ++e) {
                        int64_t inc;
                        if (nprime != 0) {
                            const uint64_t prod = a * static_cast<uint64_t>(ent_val[e]);
                            const uint64_t mm = ((prod & kLow32) * nprime) & kLow32;
                            const uint64_t x = (prod + mm * qu) >> 32;
                            inc = static_cast<int64_t>(x >= qu ? x - qu : x);
                        } else {
                            inc = static_cast<int64_t>((a * static_cast<uint64_t>(ent_val[e])) % qu);
                        }
                        Work& value = row[ent_tgt[e]];
                        const int64_t y = static_cast<int64_t>(value) + inc;
                        value = static_cast<Work>(y >= q ? y - q : y);
                    }
                }
            });
        }
        const int64_t row0 = c * 256;
        const int64_t n_rows = std::min<int64_t>(256, rows - row0);
        with_entry(det.size, [&](auto zero) {
            using Value = decltype(zero);
            for (int64_t s = 0; s < n_rows; ++s) {
                const Work* row = buf + s * width;
                Value* to_det = static_cast<Value*>(det.data) + (row0 + s) * nd;
                Value* to_obs = static_cast<Value*>(obs.data) + (row0 + s) * no;
                for (int64_t t = 0; t < nd; ++t) to_det[t] = static_cast<Value>(row[t]);
                for (int64_t t = 0; t < no; ++t) to_obs[t] = static_cast<Value>(row[nd + t]);
            }
        });
    }
}

// ------------------------------------------------------------------ bindings

// The arrays both walks take, checked against each other; false for an output they do not write.
struct Common {
    Model model;
    int64_t n_bins, rows;
    Rows det, obs;
    sdim_native::Isa level;
};

bool common(Common& c, int64_t c_lo, int64_t c_hi, const In2<uint64_t>& states, const In<int64_t>& bin_ptr,
            const In<double>& bin_inv, const In<int64_t>& bin_kind, const In<int64_t>& bin_rank,
            const In<uint64_t>& thr, const In<int64_t>& tab_of, const In2<int64_t>& tab_info,
            const In<uint64_t>& tab_keep, const In<int64_t>& tab_alias, const In<uint64_t>& tab_coef,
            const Out& det, const Out& obs, const In<double>& ln_c, const In<double>& inv_c, const std::string& isa) {
    c.level = sdim_native::x86_bmi_kernel(isa, sdim_native::x86_words());
    const size_t bins = bin_ptr.shape(0) - 1;
    if (c_lo < 0 || c_hi < c_lo || static_cast<size_t>(c_hi) > states.shape(0) || states.shape(1) != 4 ||
        bin_ptr.shape(0) == 0 || bin_inv.shape(0) != bins || bin_kind.shape(0) != bins || bin_rank.shape(0) != bins ||
        static_cast<size_t>(bin_ptr.data()[bins]) > thr.shape(0) || tab_of.shape(0) != thr.shape(0) ||
        tab_info.shape(1) != 5 || ln_c.shape(0) != 256 || inv_c.shape(0) != 256 || det.shape(0) != obs.shape(0))
        throw std::invalid_argument("dem_fast: arrays of the wrong shape");
    require(len_of(tab_alias) == len_of(tab_keep), "dem_fast: tab_alias has the wrong length");
    c.model = {ln_c.data(), inv_c.data(), thr.data(), tab_of.data(), tab_info.data(), tab_keep.data(),
               tab_alias.data(), tab_coef.data()};
    c.n_bins = static_cast<int64_t>(bins);
    c.rows = static_cast<int64_t>(obs.shape(0));
    return rows_of(det, c.det) && rows_of(obs, c.obs);
}

bool bits(int64_t c_lo, int64_t c_hi, In2<uint64_t> states, In<int64_t> bin_ptr, In<double> bin_inv,
          In<int64_t> bin_kind, In<int64_t> bin_rank, In<uint64_t> thr, In<int64_t> ent_ptr, nb::handle ent,
          int gshift, In<int64_t> tab_of, In2<int64_t> tab_info, In<uint64_t> tab_keep, In<int64_t> tab_alias,
          In<uint64_t> tab_coef, int64_t nd, int64_t no, Out det, Out obs, bool packed, In<double> ln_c,
          In<double> inv_c, const std::string& isa) {
    Common c;
    if (!common(c, c_lo, c_hi, states, bin_ptr, bin_inv, bin_kind, bin_rank, thr, tab_of, tab_info, tab_keep,
                tab_alias, tab_coef, det, obs, ln_c, inv_c, isa))
        return false;
    const int64_t det_width = packed ? (nd + 7) / 8 : nd, obs_width = packed ? (no + 7) / 8 : no;
    if (nd < 0 || no < 0 || c.det.width != det_width || c.obs.width != obs_width ||
        (packed && (c.det.size != 1 || c.obs.size != 1)) || gshift < 0 || gshift > 63 ||
        ent_ptr.shape(0) != thr.shape(0) + 1)
        throw std::invalid_argument("dem_fast_bits: arrays of the wrong shape");
    auto run = [&](const auto* entries) {
        nb::gil_scoped_release release;
        on_isa(c.level, [&] {
            walk_bits(c.model, c_lo, c_hi, states.data(), bin_ptr.data(), bin_inv.data(), bin_kind.data(),
                      bin_rank.data(), c.n_bins, ent_ptr.data(), entries, gshift, nd, no, c.rows, c.det, c.obs,
                      packed);
        });
    };
    In<uint32_t> narrow;
    In<int64_t> wide;
    const int64_t listed = ent_ptr.data()[len_of(thr)];
    const auto checked = [&](const auto& array) {
        require(len_of(array) >= listed, "dem_fast_bits: ent has the wrong length");
        run(array.data());
    };
    if (nb::try_cast(ent, narrow, false)) checked(narrow);
    else if (nb::try_cast(ent, wide, false)) checked(wide);
    else return false;
    return true;
}

bool residues(int64_t c_lo, int64_t c_hi, In2<uint64_t> states, In<int64_t> bin_ptr, In<double> bin_inv,
              In<int64_t> bin_kind, In<int64_t> bin_rank, In<uint64_t> thr, In<int64_t> gen_ptr,
              In<int64_t> ent_ptr, nb::handle ent_tgt, In<int64_t> ent_val, In<int64_t> tab_of,
              In2<int64_t> tab_info, In<uint64_t> tab_keep, In<int64_t> tab_alias, In<uint64_t> tab_coef, int64_t q,
              uint64_t nprime, int64_t nd, Out det, Out obs, In<double> ln_c, In<double> inv_c, const std::string& isa) {
    Common c;
    if (!common(c, c_lo, c_hi, states, bin_ptr, bin_inv, bin_kind, bin_rank, thr, tab_of, tab_info, tab_keep,
                tab_alias, tab_coef, det, obs, ln_c, inv_c, isa))
        return false;
    const int64_t no = c.obs.width;
    if (q < 1 || q > 0x7FFFFFFF || c.det.width != nd || gen_ptr.shape(0) != thr.shape(0) + 1 ||
        ent_ptr.shape(0) == 0 || c.det.size != c.obs.size)
        throw std::invalid_argument("dem_fast_residues: arrays of the wrong shape");
    auto run = [&](const auto* targets) {
        nb::gil_scoped_release release;
        auto walk = [&](auto work) {
            on_isa(c.level, [&] {
                walk_residues<decltype(work)>(c.model, c_lo, c_hi, states.data(), bin_ptr.data(), bin_inv.data(),
                                              bin_kind.data(), bin_rank.data(), c.n_bins, gen_ptr.data(),
                                              ent_ptr.data(), targets, ent_val.data(), q, nprime, nd, no, c.rows,
                                              c.det, c.obs);
            });
        };
        if (q <= 1 << 8) walk(uint8_t{});
        else if (q <= 1 << 16) walk(uint16_t{});
        else walk(uint32_t{});
    };
    In<int32_t> narrow;
    In<int64_t> wide;
    const int64_t n_gens = gen_ptr.data()[len_of(thr)];
    require(len_of(ent_ptr) > n_gens, "dem_fast_residues: ent_ptr has the wrong length");
    const int64_t listed = ent_ptr.data()[n_gens];
    require(len_of(ent_val) >= listed, "dem_fast_residues: ent_val has the wrong length");
    const auto checked = [&](const auto& array) {
        require(len_of(array) >= listed, "dem_fast_residues: ent_tgt has the wrong length");
        run(array.data());
    };
    if (nb::try_cast(ent_tgt, narrow, false)) checked(narrow);
    else if (nb::try_cast(ent_tgt, wide, false)) checked(wide);
    else return false;
    return true;
}

}  // namespace

namespace sdim_native {

void bind_dem_fast(nb::module_& m) {
    m.def("dem_fast_bits", &bits, "c_lo"_a, "c_hi"_a, "states"_a.noconvert(), "bin_ptr"_a.noconvert(),
          "bin_inv"_a.noconvert(), "bin_kind"_a.noconvert(), "bin_rank"_a.noconvert(), "thr"_a.noconvert(),
          "ent_ptr"_a.noconvert(), "ent"_a, "gshift"_a, "tab_of"_a.noconvert(), "tab_info"_a.noconvert(),
          "tab_keep"_a.noconvert(), "tab_alias"_a.noconvert(), "tab_coef"_a.noconvert(), "nd"_a, "no"_a,
          "det"_a.noconvert(), "obs"_a.noconvert(), "packed"_a, "ln_c"_a.noconvert(), "inv_c"_a.noconvert(), "isa"_a,
          "sdim.dem_fast._walk_bits, with the same rows; False, with nothing written, for arrays it does not take.");
    m.def("dem_fast_residues", &residues, "c_lo"_a, "c_hi"_a, "states"_a.noconvert(), "bin_ptr"_a.noconvert(),
          "bin_inv"_a.noconvert(), "bin_kind"_a.noconvert(), "bin_rank"_a.noconvert(), "thr"_a.noconvert(),
          "gen_ptr"_a.noconvert(), "ent_ptr"_a.noconvert(), "ent_tgt"_a, "ent_val"_a.noconvert(),
          "tab_of"_a.noconvert(), "tab_info"_a.noconvert(), "tab_keep"_a.noconvert(), "tab_alias"_a.noconvert(),
          "tab_coef"_a.noconvert(), "q"_a, "nprime"_a, "nd"_a, "det"_a.noconvert(), "obs"_a.noconvert(),
          "ln_c"_a.noconvert(), "inv_c"_a.noconvert(), "isa"_a,
          "sdim.dem_fast._walk_residues, with the same rows; False, with nothing written, for arrays it does not take.");
}

}  // namespace sdim_native
