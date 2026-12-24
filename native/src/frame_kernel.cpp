// The int64 frame kernel of sdim.program (_frame_ops) and the Z-liveness pass before it (_z_liveness), in C++,
// so that a first simulation needs no numba. The same operations on the same arrays in the same order, so the
// same records and the same generator state. Each function returns True, or None with nothing changed where an
// argument is not one the callers make, and the numba kernel then runs.
#include "frame_kernel.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "frame_events_shared.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using i64 = std::int64_t;
template <class T, int N>
using Array = nb::ndarray<T, nb::ndim<N>, nb::c_contig, nb::device::cpu>;
using IV = Array<const i64, 1>;

constexpr i64 kZA = 1, kZB = 2;

bool z_liveness(IV op, IV qa, IV qb, Array<i64, 1> flags, Array<bool, 1> live_) {
    const std::size_t m = op.shape(0), n = live_.shape(0);
    if (qa.shape(0) != m || qb.shape(0) != m || flags.shape(0) != m) return false;
    const i64 *g_ = op.data(), *a_ = qa.data(), *b_ = qb.data();
    for (std::size_t i = 0; i < m; ++i)
        if (a_[i] < 0 || static_cast<std::size_t>(a_[i]) >= n || b_[i] < 0 || static_cast<std::size_t>(b_[i]) >= n)
            return false;
    i64* out = flags.data();
    bool* live = live_.data();
    for (std::size_t i = m; i-- > 0;) {
        const i64 g = g_[i], a = a_[i], b = b_[i];
        if (g == 9 || g == 10) {
            if (live[a]) {
                out[i] = kZA;
                live[b] = true;
            }
        } else if (g == 11 || g == 12 || g == 18) {
            out[i] = (live[a] ? kZA : 0) | (live[b] ? kZB : 0);
        } else if (g == 7 || g == 8 || g == 17 || g == 22) {
            if (live[a]) out[i] = kZA;
        } else if (g == 5 || g == 6) {
            if (live[a]) out[i] = kZA;
            live[a] = true;
        } else if (g == 13) {
            std::swap(live[a], live[b]);
            out[i] = kZA | kZB;
        } else if (g == 14 || g == 16) {
            if (live[a]) out[i] = kZA;
            live[a] = false;
        } else if (g == 15) {
            live[a] = true;
        }
    }
    return true;
}

// sdim.program._rng_below: exactly uniform in [0, n), for 1 <= n < 2**63.
inline i64 below(Rng& rng, i64 n) {
    if (n <= i64{0xFFFFFFFF}) return rng.below(static_cast<std::uint64_t>(n));
    const i64 limit = (INT64_MAX / n) * n;
    for (;;) {
        const i64 r = static_cast<i64>(rng.next() >> 1);
        if (r < limit) return r % n;
    }
}

// sdim.program._rng_fill_below: the accepted draws are those of below().
SDIM_FE_INLINE void fill_below(Rng& state, i64 n, i64* row, i64 width) {
    Rng rng = state;
    const std::uint64_t nn = static_cast<std::uint64_t>(n);
    const std::uint64_t threshold = (0x100000000ull - nn) % nn;
    for (i64 i = 0; i < width; ++i) {
        std::uint64_t prod;
        do prod = (rng.next() >> 32) * nn;
        while ((prod & 0xFFFFFFFFull) < threshold);
        row[i] = static_cast<i64>(prod >> 32);
    }
    state = rng;
}

SDIM_FE_INLINE void add_mod(i64* row, const i64* values, i64 d, i64 width) {
    for (i64 s = 0; s < width; ++s) {
        const i64 v = row[s] + values[s];
        row[s] = v >= d ? v - d : v;
    }
}
SDIM_FE_INLINE void sub_mod(i64* row, const i64* values, i64 d, i64 width) {
    for (i64 s = 0; s < width; ++s) {
        const i64 v = row[s] - values[s];
        row[s] = v < 0 ? v + d : v;
    }
}
inline void add_one(i64* row, i64 s, i64 value, i64 d) {
    const i64 v = row[s] + value;
    row[s] = v >= d ? v - d : v;
}

// The stream _rng_next_hit reads: one output, and the ln of 1 - unit() of it.
struct HitStream {
    Rng* rng;
    const LogTables* T;
    SDIM_FE_INLINE std::uint64_t next_ln(double& l) {
        const std::uint64_t r = rng->next();
        l = ln_fast(*T, skip_n(r));
        return r;
    }
};

struct Frame {
    i64 *x, *z;
    i64 n, width_cap, d;
    Rng rng;
    LogTables T;
    const i64 *kinds, *modes, *cdf_offset, *table_offset, *table_size, *table_exponents;
    const double *log_q, *cdf_data, *table_cdf;
    i64* next_hit;
    i64 cdf_len;

    i64* xr(i64 q) const { return x + q * width_cap; }
    i64* zr(i64 q) const { return z + q * width_cap; }

    void sampled_pauli(i64 kind, i64 a, i64 b, i64 s, bool za, bool zb, i64 start, i64 len) {
        if (kind == kN1D) {
            const i64 r = 1 + below(rng, d * d - 1);
            add_one(xr(a), s, r % d, d);
            if (za) add_one(zr(a), s, r / d, d);
        } else if (kind == kN1F) {
            add_one(xr(a), s, 1 + below(rng, d - 1), d);
        } else if (kind == kN1P) {
            const i64 v = 1 + below(rng, d - 1);
            if (za) add_one(zr(a), s, v, d);
        } else if (kind == kPauliTable || kind == kPauliClass) {
            const double u = rng.unit();
            i64 lo = start, hi = start + len - 1;
            while (lo < hi) {
                const i64 mid = (lo + hi) >> 1;
                if (table_cdf[mid] > u) hi = mid;
                else lo = mid + 1;
            }
            i64 x1 = table_exponents[4 * lo], z1 = table_exponents[4 * lo + 1], x2 = table_exponents[4 * lo + 2],
                z2 = table_exponents[4 * lo + 3];
            if (kind == kPauliClass) {
                if (x1 != 0) x1 = 1 + below(rng, d - 1);
                if (z1 != 0) z1 = 1 + below(rng, d - 1);
                if (x2 != 0) x2 = 1 + below(rng, d - 1);
                if (z2 != 0) z2 = 1 + below(rng, d - 1);
            }
            if (x1 != 0) add_one(xr(a), s, x1, d);
            if (za && z1 != 0) add_one(zr(a), s, z1, d);
            if (x2 != 0) add_one(xr(b), s, x2, d);
            if (zb && z2 != 0) add_one(zr(b), s, z2, d);
        } else {
            i64 x1, z1, x2, z2;
            do {
                x1 = below(rng, d);
                z1 = below(rng, d);
                x2 = below(rng, d);
                z2 = below(rng, d);
            } while (x1 == 0 && z1 == 0 && x2 == 0 && z2 == 0);
            add_one(xr(a), s, x1, d);
            if (za) add_one(zr(a), s, z1, d);
            add_one(xr(b), s, x2, d);
            if (zb) add_one(zr(b), s, z2, d);
        }
    }

    void lazy_noise(i64 k, i64 a, i64 b, i64 f, i64 width, i64 col0, i64 shots) {
        const i64 kind = kinds[k], mode = modes[k];
        const bool za = (f & kZA) != 0, zb = (f & kZB) != 0;
        if (mode == kPerShot) {
            const i64 off = cdf_offset[k];
            const double first = cdf_data[off];
            for (i64 s = 0; s < width; ++s) {
                const double u = rng.unit();
                if (u < first) continue;
                i64 lo = 1, hi = cdf_len - 1;
                while (lo < hi) {
                    const i64 mid = (lo + hi) / 2;
                    if (cdf_data[off + mid] > u) hi = mid;
                    else lo = mid + 1;
                }
                i64 idx = lo;
                const i64 z2 = idx % d;
                idx /= d;
                const i64 x2 = idx % d;
                idx /= d;
                const i64 z1 = idx % d, x1 = idx / d;
                add_one(xr(a), s, x1, d);
                if (za) add_one(zr(a), s, z1, d);
                add_one(xr(b), s, x2, d);
                if (zb) add_one(zr(b), s, z2, d);
            }
        } else if (mode == kGeometric || mode == kAlways) {
            const bool geometric = mode == kGeometric;
            const i64 end = col0 + width;
            i64 h = geometric ? next_hit[k] : col0;
            const i64 start = table_offset[k], len = table_size[k];
            HitStream hits{&rng, &T};
            const double inv = geometric ? 1.0 / log_q[k] : 0.0;
            while (h < end) {
                sampled_pauli(kind, a, b, h - col0, za, zb, start, len);
                if (geometric) h = sdim_native::next_hit(hits, T, log_q + k, inv, h, shots);
                else h += 1;
            }
            if (geometric) next_hit[k] = h;
        }
    }
};

bool load_tables(const nb::tuple& constants, LogTables& T) {
    if (constants.size() != 7) return false;
    double* out[5] = {T.ln_c, T.inv_c, T.ln_c_lo, T.inv_k_hi, T.inv_k_lo};
    static constexpr std::size_t sizes[5] = {256, 256, 256, 12, 12};
    for (int i = 0; i < 5; ++i) {
        Array<const double, 1> a;
        if (!nb::try_cast(constants[i], a, false) || a.shape(0) != sizes[i]) return false;
        std::memcpy(out[i], a.data(), sizes[i] * sizeof(double));
    }
    return nb::try_cast(constants[5], T.ln2) && nb::try_cast(constants[6], T.ln2_lo);
}

// What the op loop reads besides the frame.
template <class R>
struct Loop {
    const i64 *op, *qa, *qb, *pa, *pb, *zf;
    const bool* z_live0;
    i64 num_live, start, end, block, first, last, shots;
    R* out;
    i64 width_records;
    const i64* noise;
    i64 columns, parts;
    bool lazy;
};

// The blocks and ops of _frame_ops.
template <class R>
SDIM_FE_INLINE void run_loop(Frame& F, const Loop<R>& L) {
    const i64 d = F.d, n = F.n, cap = F.width_cap;
    for (i64 col0 = L.first; col0 < L.last;) {
        i64 width;
        if (L.lazy) {
            width = std::min(L.block, L.last - col0);
            std::fill_n(F.x, n * cap, 0);
            for (std::size_t q = 0; q < static_cast<std::size_t>(L.num_live); ++q)
                if (L.z_live0[q]) fill_below(F.rng, d, F.zr(static_cast<i64>(q)), width);
        } else {
            width = L.last - col0;
        }
        for (i64 i = L.start; i < L.end; ++i) {
            const i64 g = L.op[i], a = L.qa[i], f = L.zf[i];
            switch (g) {
                case 9: {  // CNOT
                    const i64 b = L.qb[i];
                    add_mod(F.xr(b), F.xr(a), d, width);
                    if (f & kZA) sub_mod(F.zr(a), F.zr(b), d, width);
                    break;
                }
                case 10: {
                    const i64 b = L.qb[i];
                    sub_mod(F.xr(b), F.xr(a), d, width);
                    if (f & kZA) add_mod(F.zr(a), F.zr(b), d, width);
                    break;
                }
                case 17:
                case 18: {
                    const i64 b = L.qb[i], k = L.pa[i];
                    if (L.lazy) {
                        const i64 mode = F.modes[k];
                        if (mode == kNever || (mode == kGeometric && F.next_hit[k] >= col0 + width)) break;
                        F.lazy_noise(k, a, b, f, width, col0, L.shots);
                    } else {
                        for (i64 c = 0; c < (g == 18 ? 4 : 2); ++c) {
                            const i64 q = c < 2 ? a : b;
                            i64* row;
                            if (c % 2 == 0) row = F.xr(q);
                            else if (f & (c == 1 ? kZA : kZB)) row = F.zr(q);
                            else continue;
                            const i64* w_ = L.noise + (k * L.columns) * L.parts + c;
                            for (i64 sh = 0; sh < width; ++sh) {
                                i64 w = w_[sh * L.parts];
                                if (w < 0 || w >= d) {
                                    w %= d;
                                    if (w < 0) w += d;
                                }
                                add_one(row, sh, w, d);
                            }
                        }
                    }
                    break;
                }
                case 14:
                case 15:
                case 16: {
                    i64* row = g == 15 ? F.zr(a) : F.xr(a);
                    R* rec = L.out + L.pa[i] * L.width_records + (col0 - L.first);
                    for (i64 sh = 0; sh < width; ++sh) rec[sh] = static_cast<R>(row[sh]);
                    if (g == 15) {
                        if (L.lazy) fill_below(F.rng, d, F.xr(a), width);
                    } else {
                        if (g == 16) std::fill_n(row, width, 0);
                        if (L.lazy && (f & kZA)) fill_below(F.rng, d, F.zr(a), width);
                    }
                    break;
                }
                case 5:
                case 6: {
                    i64 *xr = F.xr(a), *zr = F.zr(a);
                    const bool keep = (f & kZA) != 0;
                    if (g == 5) {
                        for (i64 sh = 0; sh < width; ++sh) {
                            const i64 t = xr[sh], v = zr[sh];
                            xr[sh] = v != 0 ? d - v : 0;
                            if (keep) zr[sh] = t;
                        }
                    } else {
                        for (i64 sh = 0; sh < width; ++sh) {
                            const i64 t = xr[sh];
                            xr[sh] = zr[sh];
                            if (keep) zr[sh] = t != 0 ? d - t : 0;
                        }
                    }
                    break;
                }
                case 7:
                    if (f & kZA) add_mod(F.zr(a), F.xr(a), d, width);
                    break;
                case 8:
                    if (f & kZA) sub_mod(F.zr(a), F.xr(a), d, width);
                    break;
                case 11: {
                    const i64 b = L.qb[i];
                    if (f & kZB) add_mod(F.zr(b), F.xr(a), d, width);
                    if (f & kZA) add_mod(F.zr(a), F.xr(b), d, width);
                    break;
                }
                case 12: {
                    const i64 b = L.qb[i];
                    if (f & kZB) sub_mod(F.zr(b), F.xr(a), d, width);
                    if (f & kZA) sub_mod(F.zr(a), F.xr(b), d, width);
                    break;
                }
                case 13: {
                    const i64 b = L.qb[i];
                    if (a != b) {
                        std::swap_ranges(F.xr(a), F.xr(a) + width, F.xr(b));
                        std::swap_ranges(F.zr(a), F.zr(a) + width, F.zr(b));
                    }
                    break;
                }
                case 22: {
                    const i64 ma = L.pa[i];
                    i64* xr = F.xr(a);
                    for (i64 sh = 0; sh < width; ++sh) xr[sh] = xr[sh] * ma % d;
                    if (f & kZA) {
                        const i64 mi = L.pb[i];
                        i64* zr = F.zr(a);
                        for (i64 sh = 0; sh < width; ++sh) zr[sh] = zr[sh] * mi % d;
                    }
                    break;
                }
                default:
                    break;
            }
        }
        col0 += width;
    }
}

template <class R>
void run_baseline(Frame& F, const Loop<R>& L) {
    run_loop(F, L);
}

#if defined(SDIM_FE_X86)
// The same code with AVX2, whose 64-bit compares let the row loops vectorize.
template <class R>
SDIM_FE_TARGET("avx2")
void run_avx2(Frame& F, const Loop<R>& L) {
    run_loop(F, L);
}
#endif

template <class R>
nb::object frame_ops(IV op, IV qa, IV qb, IV pa, IV pb, IV zf, i64 start, i64 end, i64 d, Array<i64, 2> x,
                     Array<i64, 2> z, Array<const bool, 1> z_live0, i64 block, Array<R, 2> records, i64 first, i64 last,
                     i64 shots, Array<const i64, 3> noise, IV kinds, IV modes, Array<const double, 1> log_q,
                     Array<i64, 1> next_hit, IV cdf_offset, Array<const double, 1> cdf_data, i64 cdf_len,
                     IV table_offset, IV table_size, Array<const double, 1> table_cdf, Array<const i64, 2> table_exponents,
                     Array<std::uint64_t, 1> state, bool lazy, nb::tuple constants, const std::string& isa) {
    const i64 m = static_cast<i64>(op.shape(0)), n = static_cast<i64>(x.shape(0)), cap = static_cast<i64>(x.shape(1));
    // The bounds of everything the loop indexes.
    if (static_cast<i64>(qa.shape(0)) != m || static_cast<i64>(qb.shape(0)) != m ||
        static_cast<i64>(pa.shape(0)) != m || static_cast<i64>(pb.shape(0)) != m ||
        static_cast<i64>(zf.shape(0)) != m || start < 0 || end > m || d < 2 || d >= (i64{1} << 31) ||
        static_cast<i64>(z.shape(0)) != n || static_cast<i64>(z.shape(1)) != cap ||
        static_cast<i64>(z_live0.shape(0)) > n || state.shape(0) != 4 || first < 0 || first > last || block < 1)
        return nb::none();
    const i64 span = lazy ? std::min(block, last - first) : last - first;
    if (span > cap) return nb::none();
    const i64 num_records = static_cast<i64>(records.shape(0)), width_records = static_cast<i64>(records.shape(1));
    if (width_records < last - first) return nb::none();
    const i64 num_noise = static_cast<i64>(kinds.shape(0));
    for (i64 i = std::max<i64>(start, 0); i < end; ++i) {
        const i64 g = op.data()[i], a = qa.data()[i], b = qb.data()[i], p = pa.data()[i];
        if (a < 0 || a >= n) return nb::none();
        if ((g >= 9 && g <= 13) || g == 18) {
            if (b < 0 || b >= n) return nb::none();
        }
        if ((g >= 14 && g <= 16) && (p < 0 || p >= num_records)) return nb::none();
        if (g == 17 || g == 18) {
            if (p < 0) return nb::none();
            if (lazy) {
                if (p >= num_noise) return nb::none();
            } else if (p >= static_cast<i64>(noise.shape(0)) || last > static_cast<i64>(noise.shape(1)) ||
                       static_cast<i64>(noise.shape(2)) < (g == 18 ? 4 : 2)) {
                return nb::none();
            }
        }
    }
    Frame F{};
    F.x = x.data();
    F.z = z.data();
    F.n = n;
    F.width_cap = cap;
    F.d = d;
    if (lazy && num_noise) {
        const std::size_t k = static_cast<std::size_t>(num_noise);
        if (modes.shape(0) != k || log_q.shape(0) != k || next_hit.shape(0) != k || table_offset.shape(0) != k ||
            table_size.shape(0) != k)
            return nb::none();
        const i64 entries = static_cast<i64>(table_cdf.shape(0));
        for (std::size_t i = 0; i < k; ++i) {
            const i64 mode = modes.data()[i], kind = kinds.data()[i];
            // Tables that mix * with fixed exponents (kind 7), and any later kind.
            if (kind < 0 || kind > kPauliClass) return nb::none();
            if (mode == kGeometric && !(log_q.data()[i] < 0.0 && log_q.data()[i] > -HUGE_VAL)) return nb::none();
            if ((mode == kGeometric || mode == kAlways) && (kind == kPauliTable || kind == kPauliClass)) {
                const i64 at = table_offset.data()[i], len = table_size.data()[i];
                if (at < 0 || len < 1 || at + len > entries || static_cast<i64>(table_exponents.shape(0)) < at + len ||
                    table_exponents.shape(1) != 4)
                    return nb::none();
            }
            if (mode == kPerShot) {
                if (cdf_offset.shape(0) != k) return nb::none();
                const i64 off = cdf_offset.data()[i];
                if (off < 0 || cdf_len < 2 || off + cdf_len > static_cast<i64>(cdf_data.shape(0))) return nb::none();
            }
        }
    }
    if (lazy && !load_tables(constants, F.T)) return nb::none();
    F.kinds = kinds.data();
    F.modes = modes.data();
    F.log_q = log_q.data();
    F.next_hit = next_hit.data();
    F.cdf_offset = cdf_offset.data();
    F.cdf_data = cdf_data.data();
    F.cdf_len = cdf_len;
    F.table_offset = table_offset.data();
    F.table_size = table_size.data();
    F.table_cdf = table_cdf.data();
    F.table_exponents = table_exponents.data();
    std::uint64_t* s = state.data();
    F.rng = Rng{s[0], s[1], s[2], s[3]};
    R* const out = records.data();
    const i64 columns = static_cast<i64>(noise.shape(1)), parts = static_cast<i64>(noise.shape(2));
    Loop<R> loop{op.data(), qa.data(), qb.data(), pa.data(), pb.data(), zf.data(), z_live0.data(),
                 static_cast<i64>(z_live0.shape(0)), start, end, block, first, last, shots, out, width_records,
                 noise.data(), columns, parts, lazy};
#if defined(SDIM_FE_X86)
    const bool wide = isa == "avx2" || isa == "avx512";
    if (wide && !isa_supported(Isa::avx2)) return nb::none();
#endif
    {
        nb::gil_scoped_release release;
#if defined(SDIM_FE_X86)
        if (wide)
            run_avx2(F, loop);
        else
#endif
            run_baseline(F, loop);
    }
    s[0] = F.rng.s0;
    s[1] = F.rng.s1;
    s[2] = F.rng.s2;
    s[3] = F.rng.s3;
    return nb::bool_(true);
}

// _records_by_shot: out[s, r] = (reference[r] + shifts[r, s]) mod q for entries of both inputs in [0, q).
template <class R, class O>
void records_by_shot(Array<const R, 2> shifts, Array<const i64, 1> reference, i64 d, Array<O, 2> out) {
    const i64 num = static_cast<i64>(shifts.shape(0)), shots = static_cast<i64>(shifts.shape(1));
    if (static_cast<i64>(reference.shape(0)) < num || static_cast<i64>(out.shape(0)) < shots ||
        static_cast<i64>(out.shape(1)) < num)
        throw nb::type_error("arrays of the wrong shapes");
    const R* in = shifts.data();
    const i64* ref = reference.data();
    O* to = out.data();
    const i64 width = static_cast<i64>(out.shape(1));
    nb::gil_scoped_release release;
    constexpr i64 kTile = 64;
    for (i64 start = 0; start < shots; start += kTile) {
        const i64 stop = std::min(start + kTile, shots);
        for (i64 r = 0; r < num; ++r) {
            const i64 base = ref[r];
            const R* row = in + r * shots;
            for (i64 s = start; s < stop; ++s) {
                i64 value = base + static_cast<i64>(row[s]);
                if (value >= d) value -= d;
                to[s * width + r] = static_cast<O>(value);
            }
        }
    }
}

// The loop of linear_targets. Values are below d < 2**31, so a sum of two fits 32 bits, and a term
// of coefficient 1 or d - 1 is one addition and one unsigned minimum, which vectorizes.
template <class R, class O>
SDIM_FE_INLINE void linear_rows(const R* in, const i64* off, const i64* row_of, const i64* coef, const i64* consts,
                                const i64* cols, i64 targets, i64 shots, i64 width, i64 d, O* to) {
    constexpr i64 kTile = 64;
    const uint32_t q = static_cast<uint32_t>(d);
    uint32_t acc[kTile];
    for (i64 start = 0; start < shots; start += kTile) {
        const i64 count = std::min(kTile, shots - start);
        for (i64 t = 0; t < targets; ++t) {
            std::fill(acc, acc + count, static_cast<uint32_t>(consts[t]));
            for (i64 k = off[t]; k < off[t + 1]; ++k) {
                const i64 c = coef[k];
                const R* row = in + row_of[k] * shots + start;
                if (c == 1) {
                    for (i64 s = 0; s < count; ++s) {
                        const uint32_t v = acc[s] + static_cast<uint32_t>(row[s]);
                        acc[s] = std::min(v, v - q);
                    }
                } else if (c == d - 1) {
                    for (i64 s = 0; s < count; ++s) {
                        const uint32_t v = acc[s] - static_cast<uint32_t>(row[s]);
                        acc[s] = std::min(v, v + q);
                    }
                } else {
                    for (i64 s = 0; s < count; ++s)
                        acc[s] = static_cast<uint32_t>((acc[s] + c * static_cast<i64>(row[s])) % d);
                }
            }
            const i64 col = cols[t];
            for (i64 s = 0; s < count; ++s) to[(start + s) * width + col] = static_cast<O>(acc[s]);
        }
    }
}

#if defined(SDIM_FE_X86)
template <class... A>
SDIM_FE_TARGET("avx2")
void linear_rows_avx2(A... a) {
    linear_rows(a...);
}
template <class... A>
SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl")
void linear_rows_avx512(A... a) {
    linear_rows(a...);
}
#endif

// sdim.program._linear_targets: out[s, cols[t]] = (consts[t] + sum of coefs[k] * records[rows[k], s])
// mod d, with k from offsets[t] to offsets[t + 1] - 1. Records and coefficients are in [0, d).
template <class R, class O>
void linear_targets(Array<const R, 2> records, IV offsets, IV rows, IV coefs, IV consts, IV cols, i64 d,
                    Array<O, 2> out, const std::string& isa_text) {
    const i64 targets = static_cast<i64>(cols.shape(0)), shots = static_cast<i64>(records.shape(1));
    const i64 num = static_cast<i64>(records.shape(0)), width = static_cast<i64>(out.shape(1));
    if (d < 2 || d >= (i64{1} << 31) || static_cast<i64>(out.shape(0)) < shots ||
        static_cast<i64>(offsets.shape(0)) != targets + 1 || static_cast<i64>(consts.shape(0)) != targets ||
        coefs.shape(0) != rows.shape(0))
        throw nb::type_error("arrays of the wrong shapes");
    const i64 *off = offsets.data(), *row_of = rows.data(), *coef = coefs.data();
    const i64 terms = static_cast<i64>(rows.shape(0));
    for (i64 t = 0; t < targets; ++t)
        if (off[t] < 0 || off[t + 1] < off[t] || off[t + 1] > terms || cols.data()[t] < 0 || cols.data()[t] >= width)
            throw nb::value_error("a target is out of range");
    for (i64 k = 0; k < terms; ++k)
        if (row_of[k] < 0 || row_of[k] >= num) throw nb::value_error("a record is out of range");
    const R* in = records.data();
    const i64 *cons = consts.data(), *col_of = cols.data();
    O* to = out.data();
    Isa isa;
    if (!isa_from_name(isa_text, isa) || !isa_supported(isa))
        throw nb::value_error("an instruction set this machine does not run");
    nb::gil_scoped_release release;
#if defined(SDIM_FE_X86)
    if (isa == Isa::avx512) return linear_rows_avx512(in, off, row_of, coef, cons, col_of, targets, shots, width, d, to);
    if (isa == Isa::avx2) return linear_rows_avx2(in, off, row_of, coef, cons, col_of, targets, shots, width, d, to);
#endif
    linear_rows(in, off, row_of, coef, cons, col_of, targets, shots, width, d, to);
}

// _floor_mod_int64: out[i] = values[i] % q with Python's sign rule, for q >= 1.
void floor_mod(IV values, i64 d, Array<i64, 1> out) {
    if (d < 1 || out.shape(0) < values.shape(0)) throw nb::type_error("arrays of the wrong shapes");
    const i64* v = values.data();
    i64* to = out.data();
    for (std::size_t i = 0; i < values.shape(0); ++i) {
        const i64 r = v[i] % d;
        to[i] = r < 0 ? r + d : r;
    }
}

}  // namespace

void bind_frame_kernel(nb::module_& m) {
    m.def(
        "frame_z_liveness",
        [](IV op, IV qa, IV qb, Array<i64, 1> flags, Array<bool, 1> live) -> nb::object {
            return z_liveness(op, qa, qb, flags, live) ? nb::object(nb::bool_(true)) : nb::object(nb::none());
        },
        "op"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert(), "flags"_a.noconvert(), "live"_a.noconvert());
    // One overload for each dtype of the records; noconvert() keeps every array as it is.
    auto bind = [&m](auto* fn) {
        m.def("frame_ops", fn, "op"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert(), "pa"_a.noconvert(),
              "pb"_a.noconvert(), "zf"_a.noconvert(), "start"_a, "end"_a, "d"_a, "x"_a.noconvert(), "z"_a.noconvert(),
              "z_live0"_a.noconvert(), "block"_a, "records"_a.noconvert(), "first"_a, "last"_a, "shots"_a,
              "noise"_a.noconvert(), "kinds"_a.noconvert(), "modes"_a.noconvert(), "log_q"_a.noconvert(),
              "next_hit"_a.noconvert(), "cdf_offset"_a.noconvert(), "cdf_data"_a.noconvert(), "cdf_len"_a,
              "table_offset"_a.noconvert(), "table_size"_a.noconvert(), "table_cdf"_a.noconvert(),
              "table_exponents"_a.noconvert(), "rng"_a.noconvert(), "lazy"_a, "constants"_a, "isa"_a);
    };
    bind(&frame_ops<std::int32_t>);
    bind(&frame_ops<std::int64_t>);
    auto records = [&m](auto* fn) {
        m.def("frame_records_by_shot", fn, "shifts"_a.noconvert(), "reference"_a.noconvert(), "d"_a,
              "out"_a.noconvert());
    };
    records(&records_by_shot<std::int32_t, std::uint8_t>);
    records(&records_by_shot<std::int32_t, std::uint16_t>);
    records(&records_by_shot<std::int32_t, std::uint32_t>);
    records(&records_by_shot<std::int32_t, std::int32_t>);
    records(&records_by_shot<std::int32_t, std::int64_t>);
    records(&records_by_shot<std::int64_t, std::int64_t>);
    auto linear = [&m](auto* fn) {
        m.def("frame_linear_targets", fn, "records"_a.noconvert(), "offsets"_a.noconvert(), "rows"_a.noconvert(),
              "coefs"_a.noconvert(), "consts"_a.noconvert(), "cols"_a.noconvert(), "d"_a, "out"_a.noconvert(), "isa"_a);
    };
    linear(&linear_targets<std::int32_t, std::uint8_t>);
    linear(&linear_targets<std::int32_t, std::uint16_t>);
    linear(&linear_targets<std::int32_t, std::uint32_t>);
    linear(&linear_targets<std::int32_t, std::int32_t>);
    linear(&linear_targets<std::int32_t, std::int64_t>);
    linear(&linear_targets<std::int64_t, std::uint8_t>);
    linear(&linear_targets<std::int64_t, std::uint16_t>);
    linear(&linear_targets<std::int64_t, std::uint32_t>);
    linear(&linear_targets<std::int64_t, std::int32_t>);
    linear(&linear_targets<std::int64_t, std::int64_t>);
    m.def("frame_floor_mod", &floor_mod, "values"_a.noconvert(), "d"_a, "out"_a.noconvert());
}

}  // namespace sdim_native
