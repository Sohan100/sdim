// The reference shot of the frame samplers: `sdim.tableau.tableau_runner.TableauRunner.run_records`
// with the noise off, in one call.
//
// The loop is that of `_run_kernel` (any prime q below 2**31, on the tableau's int64 arrays in
// place) and of `tableau_bits._run_bits` (q = 2, on bit-packed rows), kernel for kernel, with every
// random measurement completed here as `TableauRunner._random_outcome` and `_run_bits` complete it.
// Its outcome is drawn by calling the Python function `draw(d)` (`measurement_outcome`), in the same
// order as the Python loops, so Python's `random` module is read exactly as before. The tableau and
// the outcomes are then exactly those of the numba loops (tests/test_native_compile.py).
//
// Every value is reduced (X and Z powers mod q, phases mod the phase order) and every product is of
// two reduced values below 2**31, so it is below 2**62 and fits int64; sums of two reduced values
// are below 2**32.
#include "compile.hpp"
#include "circuit_store.hpp"
#include "column_shot.hpp"
#include "core_engines.hpp"
#include "flat_ops.hpp"
#include "folded_records.hpp"
#include "held_store.hpp"
#include "kept_shots.hpp"
#include "noisy_shot.hpp"
#include "numpy_out.hpp"
#include "scratch_lease.hpp"
#include "signal_watch.hpp"
#include "text_shot.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <bit>
#include <memory>
#include <optional>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using I64 = int64_t;
using U64 = uint64_t;

// The operation codes, in the order of `tableau_runner._BIT_CODES`.
struct Codes {
    I64 skip, pauli, h, h_inv, p, p_inv, cnot, cnot_inv, cz, cz_inv, swap, measure, measure_x, reset, noise,
        multiply;
};

// A popcount that compiles to the instruction where the baseline has it, and else to a few
// arithmetic operations instead of a library call.
inline int popcount64(U64 v) {
#if defined(__POPCNT__) || defined(__ARM_NEON) || defined(__aarch64__)
    return std::popcount(v);
#else
    v = v - ((v >> 1) & 0x5555555555555555ULL);
    v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
    v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<int>((v * 0x0101010101010101ULL) >> 56);
#endif
}

inline I64 floor_mod(I64 v, I64 m) {
    I64 r = v % m;
    return r < 0 ? r + m : r;
}
inline I64 floor_div(I64 a, I64 b) {
    I64 q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}
inline I64 canon(I64 v, I64 m) { return (v >= 0 && v < m) ? v : floor_mod(v, m); }
inline I64 mulmod(I64 a, I64 b, I64 m) { return (a * b) % m; }
inline I64 addmod(I64 a, I64 b, I64 m) {
    I64 s = a + b;
    return s >= m ? s - m : s;
}
inline I64 submod(I64 a, I64 b, I64 m) {
    I64 s = a - b;
    return s < 0 ? s + m : s;
}
inline I64 triangular_mod(I64 n, I64 m) { return (n * (n - 1) / 2) % m; }
inline I64 scaled_mod(I64 c, I64 po, I64 m) {
    while (c >= m) c -= m;
    c *= po;
    if (c >= m) c -= m;
    return c;
}
I64 inverse_mod(I64 a, I64 m) {
    I64 t = 0, nt = 1, r = m, nr = floor_mod(a, m);
    while (nr != 0) {
        I64 q = r / nr, tmp = t - q * nt;
        t = nt;
        nt = tmp;
        tmp = r - q * nr;
        r = nr;
        nr = tmp;
    }
    return floor_mod(t, m);
}

// ------------------------------------------------------------------------------------------------
// Any prime q: `_run_kernel` and `_random_outcome` of tableau_runner on the reduced int64 arrays.
// x[r * n + i] is the X power of stabilizer i on qudit r.
struct Dense {
    I64 *x, *z, *ph, *dx, *dz, *dph;
    I64 n, d, order, po;
    std::vector<I64> xcount;

    I64* row(I64* a, I64 r) const { return a + r * n; }

    void hadamard_rows(I64* xr, I64* zr, I64* p, bool inverse, I64* count) const {
        for (I64 i = 0; i < n; ++i) {
            I64 xv = xr[i], zv = zr[i], nx, nz;
            if (!(xv | zv)) continue;
            if (count) count[i] += (canon(zv, d) != 0) - (canon(xv, d) != 0);
            if (inverse) {
                nx = zv;
                nz = xv != 0 ? d - xv : 0;
            } else {
                nx = zv != 0 ? d - zv : 0;
                nz = xv;
            }
            if (nx && nz) p[i] = addmod(p[i], po * mulmod(nx, nz, d), order);
            xr[i] = nx;
            zr[i] = nz;
        }
    }
    static void hadamard_qubit_rows(I64* xr, I64* zr, I64* p, I64* count, I64 n) {
        for (I64 i = 0; i < n; ++i) {
            I64 xv = xr[i], zv = zr[i];
            xr[i] = zv;
            zr[i] = xv;
            p[i] = p[i] ^ ((xv & zv) << 1);
            if (count) count[i] += zv - xv;
        }
    }
    void hadamard(I64 q, bool inverse) {
        I64 *xr = row(x, q), *zr = row(z, q);
        if (d == 2) {
            hadamard_qubit_rows(xr, zr, ph, xcount.data(), n);
            hadamard_qubit_rows(row(dx, q), row(dz, q), dph, nullptr, n);
            return;
        }
        hadamard_rows(xr, zr, ph, inverse, xcount.data());
        hadamard_rows(row(dx, q), row(dz, q), dph, inverse, nullptr);
    }
    void phase_rows(I64* xr, I64* zr, I64* p, bool inverse) const {
        for (I64 i = 0; i < n; ++i) {
            I64 xv = xr[i];
            I64 t = po == 2 ? mulmod(xv, xv, order) : triangular_mod(xv, order);
            if (inverse) {
                p[i] = submod(p[i], t, order);
                zr[i] = submod(zr[i], xv, d);
            } else {
                p[i] = addmod(p[i], t, order);
                zr[i] = addmod(zr[i], xv, d);
            }
        }
    }
    void phase(I64 q, bool inverse) {
        phase_rows(row(x, q), row(z, q), ph, inverse);
        phase_rows(row(dx, q), row(dz, q), dph, inverse);
    }
    static bool any_nonzero(const I64* r, I64 n) {
        I64 acc = 0;
        for (I64 i = 0; i < n; ++i) acc |= r[i];
        return acc != 0;
    }
    // Scan the current source, not a cached support: measurements and Python
    // draws can change it. Empty cache lines need no destination or count access.
    template <class Update>
    void nonempty_chunks(const I64* src, Update update) const {
        I64 i = 0;
        for (; i + 8 <= n; i += 8) {
            if (!any_nonzero(src + i, 8)) continue;
            for (I64 j = i; j < i + 8; ++j) update(j);
        }
        for (; i < n; ++i)
            if (src[i]) update(i);
    }
    void cnot(I64 c, I64 t, bool inverse) {
        I64 *xc = row(x, c), *xt = row(x, t), *zc = row(z, c), *zt = row(z, t);
        I64 *dxc = row(dx, c), *dxt = row(dx, t), *dzc = row(dz, c), *dzt = row(dz, t);
        if (d == 2) {
            if (any_nonzero(xc, n))
                for (I64 i = 0; i < n; ++i) {
                    I64 old = xt[i], nw = old ^ xc[i];
                    xt[i] = nw;
                    xcount[i] += nw - old;
                }
            if (any_nonzero(zt, n))
                for (I64 i = 0; i < n; ++i) zc[i] ^= zt[i];
            if (any_nonzero(dxc, n))
                for (I64 i = 0; i < n; ++i) dxt[i] ^= dxc[i];
            if (any_nonzero(dzt, n))
                for (I64 i = 0; i < n; ++i) dzc[i] ^= dzt[i];
            return;
        }
        nonempty_chunks(xc, [&](I64 i) {
            I64 old = xt[i], nw = inverse ? submod(old, xc[i], d) : addmod(old, xc[i], d);
            xt[i] = nw;
            xcount[i] += (nw != 0) - (old != 0);
        });
        nonempty_chunks(zt, [&](I64 i) { zc[i] = inverse ? addmod(zc[i], zt[i], d) : submod(zc[i], zt[i], d); });
        nonempty_chunks(dxc, [&](I64 i) { dxt[i] = inverse ? submod(dxt[i], dxc[i], d) : addmod(dxt[i], dxc[i], d); });
        nonempty_chunks(dzt, [&](I64 i) { dzc[i] = inverse ? addmod(dzc[i], dzt[i], d) : submod(dzc[i], dzt[i], d); });
    }
    void pauli_rows(const I64* xr, const I64* zr, I64* p, I64 a, I64 b) const {
        if (d != 2 && b == 0) {
            // RESET corrects by X only, so just the Z support contributes.
            nonempty_chunks(zr, [&](I64 i) {
                if (zr[i]) p[i] = addmod(p[i], po * submod(0, mulmod(a, zr[i], d), d), order);
            });
            return;
        }
        for (I64 i = 0; i < n; ++i) {
            I64 s = submod(mulmod(b, xr[i], d), mulmod(a, zr[i], d), d);
            I64 v = p[i] + po * s;
            if (v >= order) v -= order;
            p[i] = v;
        }
    }
    void pauli(I64 q, I64 a, I64 b) {
        pauli_rows(row(x, q), row(z, q), ph, a, b);
        pauli_rows(row(dx, q), row(dz, q), dph, a, b);
    }
    void multiply(I64 q, I64 scalar, I64 inv) {
        for (I64* pair : {row(x, q), row(dx, q)})
            for (I64 i = 0; i < n; ++i) pair[i] = mulmod(pair[i], scalar, d);
        for (I64* pair : {row(z, q), row(dz, q)})
            for (I64 i = 0; i < n; ++i) pair[i] = mulmod(pair[i], inv, d);
    }
    I64 det_measure(I64 q) const {
        const I64* dq = row(dx, q);
        std::vector<I64> cols, facs;
        for (I64 i = 0; i < n; ++i) {
            I64 v = canon(dq[i], d);
            if (v != 0) {
                cols.push_back(i);
                facs.push_back(v);
            }
        }
        const std::size_t k = cols.size();
        std::vector<I64> commute(k, 0), xz(k, 0);
        for (I64 r = 0; r < n; ++r) {
            const I64 *xr = row(x, r), *zr = row(z, r);
            I64 prefix = 0;
            for (std::size_t j = 0; j < k; ++j) {
                I64 i = cols[j];
                I64 xv = canon(xr[i], d), zv = canon(zr[i], d);
                if (xv != 0) {
                    if (prefix != 0) commute[j] = addmod(commute[j], mulmod(prefix, xv, order), order);
                    if (zv != 0) xz[j] = addmod(xz[j], mulmod(xv, zv, order), order);
                }
                if (zv != 0) prefix = addmod(prefix, mulmod(zv, facs[j], order), order);
            }
        }
        I64 phase = 0;
        for (std::size_t j = 0; j < k; ++j) {
            I64 fac = facs[j];
            I64 c = mulmod(fac, commute[j], order) + mulmod(xz[j], triangular_mod(fac, order), order) * po;
            phase += mulmod(fac, canon(ph[cols[j]], order), order);
            phase += scaled_mod(c, po, order);
            while (phase >= order) phase -= order;
        }
        return phase;
    }
    I64 det_phase(I64 q) const {
        const I64* dq = row(dx, q);
        I64 phase = 0;
        for (I64 i = 0; i < n; ++i) {
            I64 fac = dq[i];
            if (fac != 0) {
                if (xcount[i] != 0) return det_measure(q);
                phase += mulmod(fac, ph[i], order);
                if (phase >= order) phase -= order;
            }
        }
        return phase;
    }
    void exponentiate(I64 col, I64 e) {
        I64 xzs = 0;
        for (I64 r = 0; r < n; ++r) {
            I64 &xe = x[r * n + col], &ze = z[r * n + col];
            I64 xv = canon(xe, d), zv = canon(ze, d);
            if (xv != 0 && zv != 0) xzs = addmod(xzs, mulmod(xv, zv, order), order);
            xe = mulmod(xv, e, d);
            ze = mulmod(zv, e, d);
        }
        I64 power_phase = mulmod(xzs, triangular_mod(e, order), order) * po;
        I64 p = mulmod(canon(ph[col], order), e, order) + power_phase;
        while (p >= order) p -= order;
        ph[col] = p;
    }
    I64 collapse_phase(I64 p, I64 phf, I64 fac, I64 dot, I64 xzs) const {
        I64 commute = mulmod(fac, dot, order) + mulmod(xzs, triangular_mod(fac, order), order) * po;
        p = canon(p, order) + mulmod(phf, fac, order);
        p += scaled_mod(commute, po, order);
        while (p >= order) p -= order;
        return p;
    }
    void random_measure(I64 q, I64 f) {
        std::vector<I64> xf(n), zf(n);
        I64 xzs = 0;
        for (I64 r = 0; r < n; ++r) {
            I64 xv = canon(x[r * n + f], d), zv = canon(z[r * n + f], d);
            xf[r] = xv;
            zf[r] = zv;
            if (xv != 0 && zv != 0) xzs = addmod(xzs, mulmod(xv, zv, order), order);
        }
        I64 phf = canon(ph[f], order);
        std::vector<I64> dcols, dfac, scols, sfac;
        const I64 *dq = row(dx, q), *xq = row(x, q);
        for (I64 i = 0; i < n; ++i) {
            if (i == f) continue;
            I64 v = canon(dq[i], d);
            if (v != 0) {
                dcols.push_back(i);
                dfac.push_back(d - v);
            }
            v = canon(xq[i], d);
            if (v != 0) {
                scols.push_back(i);
                sfac.push_back(d - v);
            }
        }
        const std::size_t nd = dcols.size(), ns = scols.size();
        std::vector<I64> dsum(nd, 0), ssum(ns, 0);
        for (I64 r = 0; r < n; ++r) {
            I64 a = xf[r], b = zf[r];
            if (a == 0 && b == 0) continue;
            I64 *dxr = row(dx, r), *dzr = row(dz, r), *xr = row(x, r), *zr = row(z, r);
            for (std::size_t k = 0; k < nd; ++k) {
                I64 i = dcols[k];
                I64 vz = canon(dzr[i], d);
                if (a != 0) {
                    dsum[k] = addmod(dsum[k], mulmod(vz, a, order), order);
                    dxr[i] = addmod(canon(dxr[i], d), mulmod(a, dfac[k], d), d);
                }
                if (b != 0) vz = addmod(vz, mulmod(b, dfac[k], d), d);
                dzr[i] = vz;
            }
            for (std::size_t k = 0; k < ns; ++k) {
                I64 i = scols[k];
                I64 vz = canon(zr[i], d);
                if (a != 0) {
                    ssum[k] = addmod(ssum[k], mulmod(vz, a, order), order);
                    xr[i] = addmod(canon(xr[i], d), mulmod(a, sfac[k], d), d);
                }
                if (b != 0) vz = addmod(vz, mulmod(b, sfac[k], d), d);
                zr[i] = vz;
            }
        }
        for (std::size_t k = 0; k < nd; ++k) dph[dcols[k]] = collapse_phase(dph[dcols[k]], phf, dfac[k], dsum[k], xzs);
        for (std::size_t k = 0; k < ns; ++k) ph[scols[k]] = collapse_phase(ph[scols[k]], phf, sfac[k], ssum[k], xzs);
        for (I64 r = 0; r < n; ++r) {
            dx[r * n + f] = xf[r];
            dz[r * n + f] = zf[r];
            x[r * n + f] = 0;
            z[r * n + f] = 0;
        }
        z[q * n + f] = 1;
        dph[f] = phf;
    }
    void recount(const std::vector<I64>& cols) {
        for (I64 i : cols) {
            I64 c = 0;
            for (I64 r = 0; r < n; ++r) c += x[r * n + i] != 0;
            xcount[i] = c;
        }
    }
};

// ------------------------------------------------------------------------------------------------
// q = 2: `tableau_bits` on bit-packed rows (see that module's docstring for the encoding).
struct Bits {
    I64 n, nw, planes;
    std::vector<U64> x, z, dx, dz, p0, p1, dp0, dp1, c;
    std::vector<U64> smask, dmask, sdot, ddot;
    // A known Z eigenvalue survives operations on other qubits, including
    // projections. Only assume a valid stabilizer state for our own identity.
    std::vector<int8_t> known_z;
    // Identity only. Up to the first CNOT each generator pair is local, so
    // choose its X/Z orientation there. Later H gates swap the local axes.
    bool css = false, oriented = false;
    std::vector<unsigned char> flipped;
    // A conservative union of X/Z and destabilizer support per group of rows.
    // Single-qubit gates cannot introduce a bit outside this union.
    static constexpr I64 group_size = 8;
    std::vector<U64> support;
    I64 projections = 0;
    mutable std::vector<U64> x_present;
    mutable std::vector<unsigned char> dirty;
    mutable std::vector<I64> word_scratch;  // det_phase's list of words

    U64& at(std::vector<U64>& a, I64 r, I64 w) { return a[r * nw + w]; }

    Bits(const I64* ax, const I64* az, const I64* aph, const I64* adx, const I64* adz, const I64* adph, I64 n_)
        : n(n_), nw(n_ > 0 ? (n_ + 63) / 64 : 1), planes(std::max<I64>(std::bit_width(static_cast<U64>(n_)), 1)) {
        for (auto* v : {&x, &z, &dx, &dz}) v->assign(n * nw, 0);
        for (auto* v : {&p0, &p1, &dp0, &dp1, &smask, &dmask, &sdot, &ddot}) v->assign(nw, 0);
        word_scratch.assign(nw, 0);
        x_present.assign(nw, 0);
        dirty.assign(nw, 0);
        c.assign(planes * nw, 0);
        pack_rows(ax, x);
        pack_rows(az, z);
        pack_rows(adx, dx);
        pack_rows(adz, dz);
        pack_phases(aph, p0, p1);
        pack_phases(adph, dp0, dp1);
        for (I64 r = 0; r < n; ++r)
            for (I64 w = 0; w < nw; ++w)
                if (x[r * nw + w]) count_add(w, x[r * nw + w]);
    }
    // The tableau of |0...0> that `ExtendedTableau(n, 2)` makes: Z_r stabilizes qudit r and X_r
    // destabilizes it, all phases 0 and no X in any stabilizer.
    explicit Bits(I64 n_)
        : n(n_), nw(n_ > 0 ? (n_ + 63) / 64 : 1), planes(std::max<I64>(std::bit_width(static_cast<U64>(n_)), 1)) {
        known_z.assign(n, 0);
        css = true;
        flipped.assign(n, 0);
        for (auto* v : {&x, &z, &dx, &dz}) v->assign(n * nw, 0);
        for (auto* v : {&p0, &p1, &dp0, &dp1, &smask, &dmask, &sdot, &ddot}) v->assign(nw, 0);
        word_scratch.assign(nw, 0);
        x_present.assign(nw, 0);
        dirty.assign(nw, 0);
        c.assign(planes * nw, 0);
        for (I64 r = 0; r < n; ++r) {
            z[r * nw + (r >> 6)] = U64{1} << (r & 63);
            dx[r * nw + (r >> 6)] = U64{1} << (r & 63);
        }
    }
    void pack_rows(const I64* a, std::vector<U64>& bits) {
        for (I64 r = 0; r < n; ++r) {
            const I64* row = a + r * n;
            for (I64 w = 0; w < nw; ++w) {
                const I64 lo = 64 * w, hi = std::min(n, lo + 64);
                U64 v = 0;
                for (I64 i = lo; i < hi; ++i) v |= static_cast<U64>(row[i] & 1) << (i - lo);
                bits[r * nw + w] = v;
            }
        }
    }
    void pack_phases(const I64* ph, std::vector<U64>& lo, std::vector<U64>& hi) {
        for (I64 i = 0; i < n; ++i) {
            if (ph[i] & 1) lo[i >> 6] |= U64{1} << (i & 63);
            if (ph[i] & 2) hi[i >> 6] |= U64{1} << (i & 63);
        }
    }
    void store(I64* ax, I64* az, I64* aph, I64* adx, I64* adz, I64* adph, I64* xcount) {
        auto unpack = [&](std::vector<U64>& bits, I64* a) {
            for (I64 r = 0; r < n; ++r) {
                I64* row = a + r * n;
                for (I64 w = 0; w < nw; ++w) {
                    const I64 lo = 64 * w, hi = std::min(n, lo + 64);
                    const U64 v = bits[r * nw + w];
                    for (I64 i = lo; i < hi; ++i) row[i] = static_cast<I64>((v >> (i - lo)) & 1);
                }
            }
        };
        unpack(x, ax);
        unpack(z, az);
        unpack(dx, adx);
        unpack(dz, adz);
        for (I64 i = 0; i < n; ++i) {
            const I64 w = i >> 6, s = i & 63;
            aph[i] = static_cast<I64>(((p0[w] >> s) & 1) | (((p1[w] >> s) & 1) << 1));
            adph[i] = static_cast<I64>(((dp0[w] >> s) & 1) | (((dp1[w] >> s) & 1) << 1));
            if (!xcount) continue;
            I64 v = 0;
            for (I64 k = 0; k < planes; ++k) v |= static_cast<I64>((c[k * nw + w] >> s) & 1) << k;
            xcount[i] = v;
        }
    }
    void count_add(I64 w, U64 carry) {
        x_present[w] |= carry;
        for (I64 k = 0; carry && k < planes; ++k) {
            U64& plane = c[k * nw + w];
            U64 t = plane & carry;
            plane ^= carry;
            carry = t;
        }
    }
    void count_sub(I64 w, U64 borrow) {
        if (borrow & c[w]) dirty[w] = 1;
        for (I64 k = 0; borrow && k < planes; ++k) {
            U64& plane = c[k * nw + w];
            U64 t = ~plane & borrow;
            plane ^= borrow;
            borrow = t;
        }
    }
    void x_change(I64 w, U64 old, U64 nw_) {
        U64 gained = nw_ & ~old, lost = old & ~nw_;
        if (gained) count_add(w, gained);
        if (lost) count_sub(w, lost);
    }
    U64 has_x(I64 w) const {
        // A column can only lose its last X on a decrement from an odd count. Refresh
        // that word once, not once per deterministic measurement that uses it.
        if (!dirty[w]) return x_present[w];
        U64 acc = 0;
        for (I64 k = 0; k < planes; ++k) acc |= c[k * nw + w];
        dirty[w] = 0;
        return x_present[w] = acc;
    }
    // The gates read nw and the rows into locals first: a store through a U64 may alias the I64
    // members, so the compiler would reload them at every word.
    void h(I64 q) {
        if (!known_z.empty()) known_z[q] = -1;
        if (css && oriented) flipped[q] ^= 1;
        const I64 W = nw;
        U64 *xq = &x[q * W], *zq = &z[q * W], *dxq = &dx[q * W], *dzq = &dz[q * W];
        U64 *P1 = p1.data(), *DP1 = dp1.data();
        for (I64 w = 0; w < W; ++w) {
            U64 dxv = dxq[w], dzv = dzq[w];
            DP1[w] ^= dxv & dzv;
            dxq[w] = dzv;
            dzq[w] = dxv;
        }
        for (I64 w = 0; w < W; ++w) {
            U64 xv = xq[w], zv = zq[w];
            P1[w] ^= xv & zv;
            xq[w] = zv;
            zq[w] = xv;
            if (xv != zv) x_change(w, xv, zv);
        }
    }
    void p(I64 q, bool inverse) {
        css = false;
        const I64 W = nw;
        const U64 inv = inverse ? ~U64{0} : 0;
        const U64 *xq = &x[q * W], *dxq = &dx[q * W];
        U64 *zq = &z[q * W], *dzq = &dz[q * W];
        U64 *P0 = p0.data(), *P1 = p1.data(), *DP0 = dp0.data(), *DP1 = dp1.data();
        for (I64 w = 0; w < W; ++w) {
            U64 xv = xq[w];
            P1[w] ^= (P0[w] ^ inv) & xv;
            P0[w] ^= xv;
            zq[w] ^= xv;
            U64 dxv = dxq[w];
            DP1[w] ^= (DP0[w] ^ inv) & dxv;
            DP0[w] ^= dxv;
            dzq[w] ^= dxv;
        }
    }
    void cnot(I64 a, I64 b) {
        projections = 0;
        if (css) {
            oriented = true;
            if (a == b || flipped[a] != flipped[b]) css = false;
        }
        if (!known_z.empty()) known_z[b] = -1;
        const I64 W = nw;
        U64 *za = &z[a * W], *dxb = &dx[b * W], *dza = &dz[a * W];
        const U64 *zb = &z[b * W], *dxa = &dx[a * W], *dzb = &dz[b * W];
        for (I64 w = 0; w < W; ++w) {
            za[w] ^= zb[w];
            dxb[w] ^= dxa[w];
            dza[w] ^= dzb[w];
        }
        U64* xb = &x[b * W];
        const U64* xa = &x[a * W];
        for (I64 w = 0; w < W; ++w) {
            const U64 add = xa[w];
            if (add) {
                const U64 old = xb[w], nv = old ^ add;
                xb[w] = nv;
                x_change(w, old, nv);
            }
        }
    }
    void pauli(I64 q, I64 a, I64 b) {
        if (a && !known_z.empty()) known_z[q] = -1;
        const I64 W = nw;
        const U64 ma = a ? ~U64{0} : 0, mb = b ? ~U64{0} : 0;
        const U64 *xq = &x[q * W], *zq = &z[q * W], *dxq = &dx[q * W], *dzq = &dz[q * W];
        U64 *P1 = p1.data(), *DP1 = dp1.data();
        for (I64 w = 0; w < W; ++w) {
            P1[w] ^= (mb & xq[w]) ^ (ma & zq[w]);
            DP1[w] ^= (mb & dxq[w]) ^ (ma & dzq[w]);
        }
    }
    static U64 prefix_xor(U64 v) {
        v ^= v << 1;
        v ^= v << 2;
        v ^= v << 4;
        v ^= v << 8;
        v ^= v << 16;
        v ^= v << 32;
        return v;
    }
    I64 det_phase(I64 q) const {
        // The phase is only needed mod 4: the p0 bits are summed mod 4 bit by bit (s0 + 2 s1) and
        // the p1 bits mod 2 (their xor), so each word costs a few operations and the popcounts run
        // once.  Words where the destabilizer has no bit add nothing.
        const I64 W = nw;
        const U64* dxq = &dx[q * W];
        U64 s0 = 0, s1 = 0, odd = 0;
        bool slow = false;
        // The words where the destabilizer has bits, in order: words without any add nothing below
        // either (no bit of m, and the carry passes them unchanged).
        I64* words = word_scratch.data();
        I64 kw = 0;
        for (I64 w = 0; w < W; ++w) {
            U64 m = dxq[w];
            if (!m) continue;
            if (!css) words[kw++] = w;
            U64 a = p0[w] & m;
            s1 ^= s0 & a;
            s0 ^= a;
            odd ^= p1[w] & m;
            // In local CSS axes each stabilizer is pure X or pure Z and
            // its paired destabilizer has the opposite type. dx[q] selects
            // just one stabilizer type: no row has both selected X and Z.
            if (!css && (m & has_x(w))) slow = true;
        }
        I64 phase = popcount64(s0) + 2 * popcount64(s1) + 2 * popcount64(odd);
        if (slow) {
            I64 parity = 0;
            const U64* X = x.data();
            const U64* Z = z.data();
            for (I64 r = 0; r < n; ++r) {
                const U64* xr = X + r * W;
                U64 hit = 0;
                for (I64 j = 0; j < kw; ++j) hit |= xr[words[j]] & dxq[words[j]];
                if (!hit) continue;
                const U64* zrow = Z + r * W;
                U64 carry = 0;
                for (I64 j = 0; j < kw; ++j) {
                    const I64 w = words[j];
                    U64 m = dxq[w];
                    U64 zr = zrow[w] & m;
                    U64 before = (prefix_xor(zr) << 1) ^ carry;
                    parity += popcount64(before & xr[w] & m);
                    if (popcount64(zr) & 1) carry = ~carry;
                }
            }
            phase += 2 * (parity & 1);
        }
        return phase & 3;
    }
    bool row_nonzero(const std::vector<U64>& a, I64 q) const {
        for (I64 w = 0; w < nw; ++w)
            if (a[q * nw + w]) return true;
        return false;
    }
    void index_support() {
        const I64 W = nw;
        support.assign(((n + group_size - 1) / group_size) * W, 0);
        for (I64 r = 0; r < n; ++r) {
            U64* group = &support[(r / group_size) * W];
            const I64 base = r * W;
            for (I64 w = 0; w < W; ++w)
                group[w] |= x[base + w] | z[base + w] | dx[base + w] | dz[base + w];
        }
    }
    void collapse_rows(I64 first, I64 end, I64 wf, U64 bit) {
        const I64 W = nw;
        // One pass over the rows does what three passes over them did: each row only changes itself,
        // sdot and ddot read a row before it changes, and none of the row changes but the last
        // (column f) touches bit f, so they commute with it.  Column f of the destabilizers becomes
        // the old column f of the stabilizers, and column f of the stabilizers is cleared (Z_q is
        // set below).
        for (I64 r = first; r < end; ++r) {
            U64* xr = &x[r * W];
            U64* zr = &z[r * W];
            U64* dxr = &dx[r * W];
            U64* dzr = &dz[r * W];
            // When neither old column has support here, copying f and clearing f
            // both leave the row untouched, including the products' phase terms.
            if (!((xr[wf] | zr[wf] | dxr[wf] | dzr[wf]) & bit)) continue;
            const bool cx = xr[wf] & bit, cz = zr[wf] & bit;
            if (cx) {
                for (I64 w = 0; w < W; ++w) {
                    sdot[w] ^= zr[w];
                    ddot[w] ^= dzr[w];
                }
                for (I64 w = 0; w < W; ++w) {
                    U64 old = xr[w], nv = old ^ smask[w];
                    if (w == wf) nv &= ~bit;
                    if (nv != old) {
                        xr[w] = nv;
                        x_change(w, old, nv);
                    }
                    dxr[w] ^= dmask[w];
                }
                dxr[wf] |= bit;
            } else {
                dxr[wf] &= ~bit;
            }
            if (cz) {
                for (I64 w = 0; w < W; ++w) {
                    zr[w] ^= smask[w];
                    dzr[w] ^= dmask[w];
                }
                dzr[wf] |= bit;
                zr[wf] &= ~bit;
            } else {
                dzr[wf] &= ~bit;
            }
        }
    }
    I64 collapse(I64 q) {
        // Stop tracking before the first projection, including a throwing draw.
        css = false;
        const I64 W = nw;
        I64 f = -1;
        for (I64 w = 0; w < W; ++w) {
            U64 v = x[q * W + w];
            if (v) {
                f = 64 * w + std::countr_zero(v);
                break;
            }
        }
        const I64 wf = f >> 6;
        const unsigned bf = static_cast<unsigned>(f & 63);
        const U64 bit = U64{1} << bf;
        const I64 phf = static_cast<I64>((p0[wf] >> bf) & 1) | (static_cast<I64>((p1[wf] >> bf) & 1) << 1);
        for (I64 w = 0; w < W; ++w) {
            smask[w] = x[q * W + w];
            dmask[w] = dx[q * W + w];
            sdot[w] = 0;
            ddot[w] = 0;
        }
        smask[wf] &= ~bit;
        dmask[wf] &= ~bit;
        // Building the index reads W words per row. Wait for a run of W
        // projections without a CNOT before paying for it.
        if (n >= 128 && projections < W) {
            if (projections + 1 == W) index_support();
            ++projections;
        }
        if (projections < W) {
            collapse_rows(0, n, wf, bit);
        } else {
            for (I64 r = 0; r < n; r += group_size) {
                U64* group = &support[(r / group_size) * W];
                if (!(group[wf] & bit)) continue;
                collapse_rows(r, std::min(n, r + group_size), wf, bit);
                // Only these masks can spread support; f already belongs to the group.
                for (I64 w = 0; w < W; ++w) group[w] |= smask[w] | dmask[w];
            }
        }
        const U64 lo = (phf & 1) ? ~U64{0} : 0, hi = (phf & 2) ? ~U64{0} : 0;
        for (I64 w = 0; w < W; ++w) {
            U64 m = smask[w];
            U64 carry = p0[w] & m & lo;
            p0[w] ^= m & lo;
            p1[w] ^= carry ^ (m & hi) ^ (sdot[w] & m);
            m = dmask[w];
            carry = dp0[w] & m & lo;
            dp0[w] ^= m & lo;
            dp1[w] ^= carry ^ (m & hi) ^ (ddot[w] & m);
        }
        z[q * W + wf] |= bit;
        if (phf & 1) dp0[wf] |= bit; else dp0[wf] &= ~bit;
        if (phf & 2) dp1[wf] |= bit; else dp1[wf] &= ~bit;
        // Phase f keeps its value until the outcome is drawn (set_outcome), as in
        // _random_measure_kernel, so a draw that raises leaves the gate loop's tableau.
        return f;
    }
    void set_outcome(I64 f, I64 outcome) {
        const U64 bit = U64{1} << (f & 63);
        p0[f >> 6] &= ~bit;
        if (outcome & 1) p1[f >> 6] |= bit; else p1[f >> 6] &= ~bit;
    }
};

using Matrix = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Vector = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Program = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstVector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using BoolOut = nb::ndarray<bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

I64 draw_outcome(nb::handle draw, I64 d) { return nb::cast<I64>(draw(d)); }

// draw(d) by calling `draw`, or, where the caller found that draw(d) is `random`'s own
// choice(range(d)) on a generator whose methods are those of random.Random
// (sdim.tableau._draws.stock_getrandbits), Random._randbelow_with_getrandbits's loop on that
// generator's getrandbits: the same calls of getrandbits, so the same outcomes and generator state.
struct Draw {
    nb::handle draw;
    PyObject* getrandbits = nullptr;
    // Called with the row of each noise gate, or null while the noise is off: the powers (a, b) of the error, or
    // (a1, b1, a2, b2) for two qudits, or None for no error.
    PyObject* noise = nullptr;

    I64 operator()(I64 d) const {
        if (!getrandbits) return draw_outcome(draw, d);
        nb::object k = nb::steal(PyLong_FromLong(static_cast<long>(std::bit_width(static_cast<U64>(d)))));
        if (!k.is_valid()) throw nb::python_error();
        for (;;) {
            nb::object r = nb::steal(PyObject_CallOneArg(getrandbits, k.ptr()));
            if (!r.is_valid()) throw nb::python_error();
            const long long v = PyLong_AsLongLong(r.ptr());
            if (v == -1 && PyErr_Occurred()) throw nb::python_error();
            if (v < d) return v;
        }
    }
};

// A noise gate in row i of the program, on q or on q and tq.
template <class State>
void noise_gate(State& t, const Draw& draw, I64 i, I64 q, I64 tq, I64 d) {
    if (!draw.noise) return;
    const nb::object row = nb::steal(PyLong_FromLongLong(i));
    if (!row.is_valid()) throw nb::python_error();
    const nb::object drawn = nb::steal(PyObject_CallOneArg(draw.noise, row.ptr()));
    if (!drawn.is_valid()) throw nb::python_error();
    if (drawn.is_none()) return;
    if (!PyTuple_CheckExact(drawn.ptr()) || (PyTuple_GET_SIZE(drawn.ptr()) != 2 && PyTuple_GET_SIZE(drawn.ptr()) != 4))
        throw nb::type_error("a noise gate draws None or a tuple of 2 or 4 powers");
    I64 power[4] = {};
    for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(drawn.ptr()); ++j) {
        const long long v = PyLong_AsLongLong(PyTuple_GET_ITEM(drawn.ptr(), j));
        if (v == -1 && PyErr_Occurred()) throw nb::python_error();
        power[j] = floor_mod(v, d);
    }
    if (power[0] || power[1]) t.pauli(q, power[0], power[1]);
    if (power[2] || power[3]) t.pauli(tq, power[2], power[3]);
}

// M, M_X or RESET of one qudit.
template <class Drawn, typename Record>
void measure_dense(Dense& t, I64 q, Op kind, const Drawn& draw, Record record) {
    if (kind == Op::measure_x) t.hadamard(q, true);
    const I64* xq = t.row(t.x, q);
    bool random = false;
    for (I64 j = 0; j < t.n; ++j)
        if (xq[j] != 0) {
            random = true;
            break;
        }
    if (!random) {
        I64 phase = t.det_phase(q);
        I64 value = floor_mod(floor_div(-phase, t.po), t.d);
        record(value, true);
        if (kind == Op::reset && value != 0) t.pauli(q, t.d - value, 0);
        else if (kind == Op::measure_x) t.hadamard(q, false);
        return;
    }
    // TableauRunner._random_outcome.
    std::vector<I64> changed;
    for (I64 j = 0; j < t.n; ++j)
        if (xq[j] != 0) changed.push_back(j);
    const I64 first = changed[0];
    const I64 xpow = canon(xq[first], t.d);
    if (xpow != 1) t.exponentiate(first, inverse_mod(xpow, t.d));
    t.random_measure(q, first);
    const I64 outcome = draw(t.d);
    // (-outcome * po) % order, as Python computes it: order divides po * (outcome - x).
    t.ph[first] = floor_mod(-(floor_mod(outcome, t.order) * t.po), t.order);
    t.recount(changed);
    record(outcome, false);
    if (kind == Op::reset) {
        I64 value = floor_mod(outcome, t.d);
        if (value) t.pauli(q, t.d - value, 0);
    } else if (kind == Op::measure_x) {
        t.hadamard(q, false);
    }
}

template <class Drawn, typename Record>
void measure_bits(Bits& t, I64 q, Op kind, const Drawn& draw, Record record) {
    if (kind == Op::measure_x) t.h(q);
    I64 outcome = t.known_z.empty() ? -1 : t.known_z[q];
    if (outcome >= 0 || !t.row_nonzero(t.x, q)) {
        if (outcome < 0) outcome = floor_mod(floor_div(-t.det_phase(q), 2), 2);
        record(outcome, true);
    } else {
        const I64 f = t.collapse(q);
        outcome = draw(2);
        record(outcome, false);
        t.set_outcome(f, outcome);
    }
    if (kind == Op::reset) {
        if (outcome & 1) t.pauli(q, 1, 0);
        outcome = 0;
    } else if (kind == Op::measure_x) {
        t.h(q);
        return;
    }
    if (!t.known_z.empty()) t.known_z[q] = static_cast<int8_t>(outcome & 1);
}

// Guesses in ns, for a SignalWatch.
I64 gate_time(I64 n) { return 20 + n; }
I64 measurement_time(I64 n) { return 20 + n * n / 8; }

template <typename Record>
I64 run_dense(Dense& t, const I64* prog, I64 g, const Codes& k, const Draw& draw, Record record) {
    SignalWatch watch;
    for (I64 i = 0; i < g; ++i) {
        watch.look(gate_time(t.n));
        const I64* op = prog + 5 * i;
        const I64 code = op[0], q = op[1], tq = op[2];
        // The caller checked every row, but draw(d) runs Python code that can change the program,
        // and the program can share memory with the tableau or output arrays: each row's qudits are
        // read once and checked here.
        if (q < 0 || q >= t.n || tq < 0 || tq >= t.n) throw nb::value_error("qudit out of range");
        if (code == k.skip) continue;
        if (code == k.noise) {
            noise_gate(t, draw, i, q, tq, t.d);
        } else if (code == k.cnot || code == k.cnot_inv) {
            t.cnot(q, tq, code == k.cnot_inv);
        } else if (code == k.measure || code == k.reset || code == k.measure_x) {
            watch.look(measurement_time(t.n));
            measure_dense(t, q, code == k.measure ? Op::measure : code == k.reset ? Op::reset : Op::measure_x, draw,
                          [&](I64 value, bool deterministic) { record(i, value, deterministic); });
        } else if (code == k.pauli) {
            t.pauli(q, op[3], op[4]);
        } else if (code == k.h || code == k.h_inv) {
            t.hadamard(q, code == k.h_inv);
        } else if (code == k.p || code == k.p_inv) {
            t.phase(q, code == k.p_inv);
        } else if (code == k.cz || code == k.cz_inv) {
            t.hadamard(tq, true);
            t.cnot(q, tq, code == k.cz_inv);
            t.hadamard(tq, false);
        } else if (code == k.swap) {
            t.cnot(q, tq, false);
            t.hadamard(q, false);
            t.hadamard(tq, false);
            t.cnot(q, tq, false);
            t.hadamard(q, false);
            t.hadamard(tq, false);
            t.cnot(q, tq, false);
            t.hadamard(tq, false);
            t.hadamard(tq, false);
        } else if (code == k.multiply) {
            t.multiply(q, op[3], op[4]);
        }
    }
    return g;
}

template <typename Record>
void run_bits(Bits& t, const I64* prog, I64 g, const Codes& k, const Draw& draw, Record record) {
    SignalWatch watch;
    for (I64 i = 0; i < g; ++i) {
        watch.look(gate_time(t.n));
        const I64* op = prog + 5 * i;
        const I64 code = op[0], q = op[1], tq = op[2];
        // As in run_dense: draw(d) can change the program after the caller checked it.
        if (q < 0 || q >= t.n || tq < 0 || tq >= t.n) throw nb::value_error("qudit out of range");
        if (code == k.skip || code == k.multiply) continue;
        if (code == k.noise) {
            noise_gate(t, draw, i, q, tq, 2);
        } else if (code == k.cnot || code == k.cnot_inv) {
            t.cnot(q, tq);
        } else if (code == k.measure || code == k.reset || code == k.measure_x) {
            watch.look(measurement_time(t.n));
            measure_bits(t, q, code == k.measure ? Op::measure : code == k.reset ? Op::reset : Op::measure_x, draw,
                         [&](I64 value, bool deterministic) { record(i, value, deterministic); });
        } else if (code == k.pauli) {
            t.pauli(q, op[3], op[4]);
        } else if (code == k.h || code == k.h_inv) {
            t.h(q);
        } else if (code == k.p) {
            t.p(q, false);
        } else if (code == k.p_inv) {
            t.p(q, true);
        } else if (code == k.cz || code == k.cz_inv) {
            t.h(tq);
            t.cnot(q, tq);
            t.h(tq);
        } else if (code == k.swap) {
            t.cnot(q, tq);
            t.h(q);
            t.h(tq);
            t.cnot(q, tq);
            t.h(q);
            t.h(tq);
            t.cnot(q, tq);
            t.h(tq);
            t.h(tq);
        }
    }
}

// The gates of FlatOps on either state. The qudits were checked when they were read, and nothing can
// change them: a draw is a call of getrandbits, which runs no code that knows them.
inline void flat_gate(Bits& t, Op op, I64 q, I64 tq, I64 a, I64 b) {
    switch (op) {
        case Op::pauli: t.pauli(q, a, b); break;
        case Op::h: case Op::h_inv: t.h(q); break;
        case Op::p: t.p(q, false); break;
        case Op::p_inv: t.p(q, true); break;
        case Op::cnot: case Op::cnot_inv: t.cnot(q, tq); break;
        case Op::cz: case Op::cz_inv: t.h(tq); t.cnot(q, tq); t.h(tq); break;
        case Op::swap:
            t.cnot(q, tq); t.h(q); t.h(tq); t.cnot(q, tq); t.h(q); t.h(tq); t.cnot(q, tq); t.h(tq); t.h(tq);
            break;
        default: break;
    }
}
inline void flat_gate(Dense& t, Op op, I64 q, I64 tq, I64 a, I64 b) {
    switch (op) {
        case Op::pauli: t.pauli(q, a, b); break;
        case Op::h: t.hadamard(q, false); break;
        case Op::h_inv: t.hadamard(q, true); break;
        case Op::p: t.phase(q, false); break;
        case Op::p_inv: t.phase(q, true); break;
        case Op::cnot: t.cnot(q, tq, false); break;
        case Op::cnot_inv: t.cnot(q, tq, true); break;
        case Op::cz: case Op::cz_inv: t.hadamard(tq, true); t.cnot(q, tq, op == Op::cz_inv); t.hadamard(tq, false); break;
        case Op::swap:
            t.cnot(q, tq, false); t.hadamard(q, false); t.hadamard(tq, false); t.cnot(q, tq, false);
            t.hadamard(q, false); t.hadamard(tq, false); t.cnot(q, tq, false); t.hadamard(tq, false);
            t.hadamard(tq, false);
            break;
        default: break;
    }
}
template <class Drawn, class Record>
void flat_measure(Bits& t, I64 q, Op kind, const Drawn& draw, Record record) { measure_bits(t, q, kind, draw, record); }
template <class Drawn, class Record>
void flat_measure(Dense& t, I64 q, Op kind, const Drawn& draw, Record record) { measure_dense(t, q, kind, draw, record); }

template <class State, class Drawn, class Record>
void run_flat(State& t, const FlatOps& ops, const Drawn& draw, Record record) {
    SignalWatch watch;
    for (const OpBlock& block : ops.blocks) {
        if (block.op == Op::measure || block.op == Op::measure_x || block.op == Op::reset) {
            for (I64 i = block.start; i < block.end; ++i) {
                watch.look(measurement_time(t.n));
                flat_measure(t, ops.qudits[i], block.op, draw, record);
            }
        } else {
            for (I64 i = block.start; i < block.end; ++i) {
                watch.look(gate_time(t.n));
                flat_gate(t, block.op, ops.qudits[i], ops.targets[i], block.a, block.b);
            }
        }
    }
}

Codes read_codes(ConstVector codes) {
    if (codes.shape(0) < 16) throw nb::value_error("bad program or codes");
    const I64* cd = codes.data();
    return Codes{cd[0], cd[1], cd[2], cd[3], cd[4], cd[5], cd[6], cd[7],
                 cd[8], cd[9], cd[10], cd[11], cd[12], cd[13], cd[14], cd[15]};
}

// Every qudit of the program must be in range: compile checked that, so this only guards memory.
void check_program(const Program& program, I64 n) {
    if (program.shape(1) != 5) throw nb::value_error("bad program or codes");
    const I64 g = static_cast<I64>(program.shape(0));
    const I64* prog = program.data();
    for (I64 i = 0; i < g; ++i) {
        const I64* op = prog + 5 * i;
        if (op[1] < 0 || op[1] >= n || op[2] < 0 || op[2] >= n) throw nb::value_error("qudit out of range");
    }
}

I64 tableau_run(Program program, ConstVector codes, Matrix x, Matrix z, Vector ph, Matrix dx, Matrix dz, Vector dph,
                I64 d, I64 order, I64 po, bool bits, Vector out_ops, Vector out_values, BoolOut out_det,
                Vector xcount, nb::handle draw, nb::handle getrandbits, nb::handle noise) {
    const I64 n = static_cast<I64>(x.shape(0));
    for (auto* a : {&x, &z, &dx, &dz})
        if (static_cast<I64>(a->shape(0)) != n || static_cast<I64>(a->shape(1)) != n)
            throw nb::value_error("the tableau blocks must be n x n");
    if (static_cast<I64>(ph.shape(0)) != n || static_cast<I64>(dph.shape(0)) != n ||
        static_cast<I64>(xcount.shape(0)) != n)
        throw nb::value_error("the phase vectors and xcount must have n entries");
    if (program.shape(1) != 5 || codes.shape(0) < 16) throw nb::value_error("bad program or codes");
    if (d < 2 || d >= (I64{1} << 31) || order != po * d || (po != 1 && po != 2) || (bits && d != 2))
        throw nb::value_error("bad dimension or phase order");
    if (out_values.shape(0) != out_ops.shape(0) || out_det.shape(0) != out_ops.shape(0))
        throw nb::value_error("the outputs must have the same length");
    const I64* cd = codes.data();
    const Codes k{cd[0], cd[1], cd[2], cd[3], cd[4], cd[5], cd[6], cd[7],
                  cd[8], cd[9], cd[10], cd[11], cd[12], cd[13], cd[14], cd[15]};
    const I64 g = static_cast<I64>(program.shape(0));
    const I64* prog = program.data();
    // Every qudit of the program must be in range: compile checked that, so this only guards memory.
    for (I64 i = 0; i < g; ++i) {
        const I64* op = prog + 5 * i;
        if (op[1] < 0 || op[1] >= n || op[2] < 0 || op[2] >= n) throw nb::value_error("qudit out of range");
    }
    const I64 cap = static_cast<I64>(out_ops.shape(0));
    I64 count = 0;
    I64 *ops = out_ops.data(), *values = out_values.data();
    bool* det = out_det.data();
    auto record = [&](I64 i, I64 value, bool deterministic) {
        if (count >= cap) throw nb::value_error("more measurements than outputs");
        ops[count] = i;
        values[count] = value;
        det[count] = deterministic;
        ++count;
    };
    const Draw outcome{draw, getrandbits.is_none() ? nullptr : getrandbits.ptr(), noise.is_none() ? nullptr : noise.ptr()};
    if (bits) {
        Bits t(x.data(), z.data(), ph.data(), dx.data(), dz.data(), dph.data(), n);
        try {
            run_bits(t, prog, g, k, outcome, record);
        } catch (...) {
            // As the Python loop's `finally`: the arrays hold the tableau where the loop stopped.
            t.store(x.data(), z.data(), ph.data(), dx.data(), dz.data(), dph.data(), xcount.data());
            throw;
        }
        t.store(x.data(), z.data(), ph.data(), dx.data(), dz.data(), dph.data(), xcount.data());
        return count;
    }
    Dense t{x.data(), z.data(), ph.data(), dx.data(), dz.data(), dph.data(), n, d, order, po, std::vector<I64>(n, 0)};
    for (I64 r = 0; r < n; ++r)
        for (I64 i = 0; i < n; ++i) t.xcount[i] += t.x[r * n + i] != 0;
    try {
        run_dense(t, prog, g, k, outcome, record);
    } catch (...) {
        std::copy(t.xcount.begin(), t.xcount.end(), xcount.data());
        throw;
    }
    std::copy(t.xcount.begin(), t.xcount.end(), xcount.data());
    return count;
}

nb::object reference_records(Program& program, std::vector<I64>&& ops, std::vector<I64>&& values, const bool* det,
                             I64 count, ConstVector& qudits, ConstVector& record_qudit, I64 d);

// One shot of `Program.simulate(shots=1)` at q = 2 without noise: `run_bits` on a tableau packed
// from the initial arrays (or the |0...0> tableau, without reading any), which keeps the packed
// final tableau until `store` writes it out, so a program whose tableau is never read never makes
// the int64 arrays.  `count` is the number of measurements recorded so far, also after a raise.
struct BitsShot {
    Bits t;
    I64 count = 0;

    explicit BitsShot(I64 n) : t(n) {}
    BitsShot(Matrix x, Matrix z, Vector ph, Matrix dx, Matrix dz, Vector dph)
        : t(check_shapes(x, z, ph, dx, dz, dph), z.data(), ph.data(), dx.data(), dz.data(), dph.data(),
            static_cast<I64>(x.shape(0))) {}

    static const I64* check_shapes(Matrix& x, Matrix& z, Vector& ph, Matrix& dx, Matrix& dz, Vector& dph) {
        const I64 n = static_cast<I64>(x.shape(0));
        for (auto* a : {&x, &z, &dx, &dz})
            if (static_cast<I64>(a->shape(0)) != n || static_cast<I64>(a->shape(1)) != n)
                throw nb::value_error("the tableau blocks must be n x n");
        if (static_cast<I64>(ph.shape(0)) != n || static_cast<I64>(dph.shape(0)) != n)
            throw nb::value_error("the phase vectors must have n entries");
        return x.data();
    }

    template <class Record>
    void execute(Program& program, const Codes& k, const Draw& draw, Record record) {
        run_bits(t, program.data(), static_cast<I64>(program.shape(0)), k, draw, record);
    }

    // tableau_run_reference with `bits` on this shot's packed tableau, which keeps the final state:
    // the run's records with room for `cap` measurements, as that function returns them.  A packed
    // tableau holds reduced values, so its modulo() calls change nothing.  `getrandbits` as in run.
    nb::object run_reference(Program program, ConstVector codes, I64 cap, ConstVector qudits,
                             ConstVector record_qudit, nb::handle draw, nb::handle getrandbits);

    void store(Matrix x, Matrix z, Vector ph, Matrix dx, Matrix dz, Vector dph) {
        check_shapes(x, z, ph, dx, dz, dph);
        if (static_cast<I64>(x.shape(0)) != t.n) throw nb::value_error("the tableau blocks must be n x n");
        t.store(x.data(), z.data(), ph.data(), dx.data(), dz.data(), dph.data(), nullptr);
    }
};

// Unlike a scoped ScratchLease, a shot can outlive its call and be read on a
// different thread. Move the storage into the shot, and give it to the thread
// that destroys the shot only after its last reader is done.
thread_local std::vector<I64> spare_dense;

struct DenseShot {
    std::vector<I64> data;
    Dense t{};
    I64 count = 0;

    DenseShot(I64 n, I64 d) {
        if (n < 1 || n >= (I64{1} << 20) || d < 3 || d >= (I64{1} << 31) || !(d & 1))
            throw nb::value_error("bad dense shot size or dimension");
        const I64 m = n * n;
        const size_t size = static_cast<size_t>(4 * m + 2 * n);
        if (spare_dense.capacity() >= size && spare_dense.capacity() <= 2 * size) data.swap(spare_dense);
        data.assign(size, 0);
        I64* p = data.data();
        t = Dense{p, p + m, p + 4 * m, p + 2 * m, p + 3 * m, p + 4 * m + n,
                  n, d, d, 1, std::vector<I64>(n, 0)};
        for (I64 i = 0; i < n; ++i) t.z[i * (n + 1)] = t.dx[i * (n + 1)] = 1;
    }
    ~DenseShot() {
        if (data.capacity() * sizeof(I64) <= kScratchBound) data.swap(spare_dense);
    }
    DenseShot(const DenseShot&) = delete;
    DenseShot& operator=(const DenseShot&) = delete;

    template <class Record>
    void execute(Program& program, const Codes& k, const Draw& draw, Record record) {
        run_dense(t, program.data(), static_cast<I64>(program.shape(0)), k, draw, record);
    }
    void store(Matrix x, Matrix z, Vector ph, Matrix dx, Matrix dz, Vector dph) {
        BitsShot::check_shapes(x, z, ph, dx, dz, dph);
        const size_t n = static_cast<size_t>(t.n);
        if (x.shape(0) != n) throw nb::value_error("the tableau blocks must be n x n");
        std::copy_n(t.x, n * n, x.data());
        std::copy_n(t.z, n * n, z.data());
        std::copy_n(t.ph, n, ph.data());
        std::copy_n(t.dx, n * n, dx.data());
        std::copy_n(t.dz, n * n, dz.data());
        std::copy_n(t.dph, n, dph.data());
    }
};

I64 shot_dimension(const BitsShot&) { return 2; }
I64 shot_dimension(const DenseShot& shot) { return shot.t.d; }

// A draw can run another program on the same shot. Publish progress, but
// never use the nested call's count to index this call's output buffers.
struct ShotCount {
    I64& visible;
    I64 written = 0;

    explicit ShotCount(I64& count) : visible(count) { visible = 0; }
    void advance() { visible = ++written; }
    ~ShotCount() { visible = written; }
};

template <class Shot>
I64 shot_run(Shot& s, Program program, ConstVector codes, Vector out_ops, Vector out_values, BoolOut out_det,
             nb::handle draw, nb::handle getrandbits, nb::handle noise) {
    const Codes k = read_codes(codes);
    check_program(program, s.t.n);
    if (out_values.shape(0) != out_ops.shape(0) || out_det.shape(0) != out_ops.shape(0))
        throw nb::value_error("the outputs must have the same length");
    const I64 cap = static_cast<I64>(out_ops.shape(0));
    I64 *ops = out_ops.data(), *values = out_values.data();
    bool* det = out_det.data();
    ShotCount count(s.count);
    auto record = [&](I64 i, I64 value, bool deterministic) {
        if (count.written >= cap) throw nb::value_error("more measurements than outputs");
        ops[count.written] = i;
        values[count.written] = value;
        det[count.written] = deterministic;
        count.advance();
    };
    s.execute(program, k, Draw{draw, getrandbits.is_none() ? nullptr : getrandbits.ptr(), noise.is_none() ? nullptr : noise.ptr()}, record);
    return count.written;
}

using ConstBool = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::object BitsShot::run_reference(Program program, ConstVector codes, I64 cap, ConstVector qudits,
                                   ConstVector record_qudit, nb::handle draw, nb::handle getrandbits) {
    if (cap < 0) throw nb::value_error("bad dimension, phase order or capacity");
    std::vector<I64> ops(static_cast<size_t>(cap)), values(static_cast<size_t>(cap));
    std::unique_ptr<bool[]> det(new bool[static_cast<size_t>(cap) + 1]);
    const size_t shape_cap[1] = {static_cast<size_t>(cap)};
    const I64 k = shot_run(*this, program, codes, Vector(ops.data(), 1, shape_cap), Vector(values.data(), 1, shape_cap),
                           BoolOut(det.get(), 1, shape_cap), draw, getrandbits, nb::none());
    return reference_records(program, std::move(ops), std::move(values), det.get(), k, qudits, record_qudit, 2);
}

// `Program._run_tableau`'s results of one shot from the arrays of `run_records`: for each record in
// order, `results[measured[op]].append([MeasurementResult(measured[op], deterministic, value)])`,
// then the flat list `[rounds[0] for per_qudit in results for rounds in per_qudit]`.  With `fast`
// (the caller checked that `cls` is the unchanged dataclass, whose __init__ only sets the four
// fields in order) each result is `object.__new__(cls)` and the first runs `cls.__init__`; else
// `cls(qudit_index, deterministic, value)` is called.  `table`, a list or None, is
// `measured` by operation index (None where an operation is not in it), read before `measured`.
// Without `measured` (a null handle), `op` holds the qudits themselves.
// Lists of lists are read in place; anything else as Python reads it. With defer_rounds the
// caller supplied private lists: keep the actual objects and wrap each in [result] on first read.
// With `fast`, the results after the first get their four fields by PyObject_GenericSetAttr in the
// order of the dataclass's fields, which is what its __init__ does with the class's
// object.__setattr__ (the caller checked both), without a Python frame per result: the same
// attributes in the same order, so the same __dict__, equality, repr and pickle.
template <typename Det>
nb::list fill_impl(nb::handle cls, bool fast, nb::handle measured, nb::handle table, const I64* op,
                   const I64* value, const Det* is_det, I64 count, nb::handle results, bool defer_rounds = false) {
    if (fast && !PyType_Check(cls.ptr())) throw nb::type_error("fast needs a class");
    // object.__new__ called from C skips the check that refuses a class with another C base (a dict
    // made so has no keys table): fast needs the class's own tp_new to be object.__new__.
    if (fast && reinterpret_cast<PyTypeObject*>(cls.ptr())->tp_new != PyBaseObject_Type.tp_new)
        throw nb::type_error("fast needs a class made by object.__new__");
    if (measured.is_valid() && !PyDict_Check(measured.ptr())) throw nb::type_error("measured must be a dict");
    nb::object empty = nb::steal(PyTuple_New(0));
    if (!empty.is_valid()) throw nb::python_error();
    PyTypeObject* type = reinterpret_cast<PyTypeObject*>(cls.ptr());
    nb::object init;
    // Deferred rounds append to private lists, so allocate directly as we fill them instead of
    // staging a second array of object references. Keep the allocation order for eager results
    // where the caller's containers can run Python. Initialize the first before allocating
    // the rest because each new instance shrinks
    // the class's shared attribute keys (CPython 3.12): allocated before any instance stored its
    // fields, they would leave no room for the field names, and every instance from then on would
    // hold a dict of its own.
    std::vector<nb::object> made;
    static PyObject* field_names[4] = {
        PyUnicode_InternFromString("qudit_index"), PyUnicode_InternFromString("deterministic"),
        PyUnicode_InternFromString("measurement_value"), PyUnicode_InternFromString("stabilizer_tableau")};
    if (fast) {
        init = cls.attr("__init__");
        for (PyObject* name : field_names)
            if (name == nullptr) throw nb::python_error();
    }
    PyObject* tab = table.is_valid() && PyList_CheckExact(table.ptr()) ? table.ptr() : nullptr;
    PyObject* res = results.ptr();
    SignalWatch watch;
    for (I64 k = 0; k < count; ++k) {
        watch.look(200);
        nb::object qudit;
        if (tab && op[k] >= 0 && op[k] < static_cast<I64>(PyList_GET_SIZE(tab))) {
            PyObject* q = PyList_GET_ITEM(tab, static_cast<Py_ssize_t>(op[k]));
            if (q != Py_None) qudit = nb::borrow(q);
        }
        if (!qudit.is_valid()) {
            nb::object key = nb::steal(PyLong_FromLongLong(op[k]));
            if (!key.is_valid()) throw nb::python_error();
            if (!measured.is_valid()) {
                qudit = std::move(key);
            } else {
                PyObject* q = PyDict_GetItemWithError(measured.ptr(), key.ptr());
                if (!q) {
                    if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, key.ptr());
                    throw nb::python_error();
                }
                qudit = nb::borrow(q);
            }
        }
        nb::object v = nb::steal(PyLong_FromLongLong(value[k]));
        if (!v.is_valid()) throw nb::python_error();
        PyObject* d = is_det[k] ? Py_True : Py_False;
        nb::object result;
        if (fast) {
            if (k == 0 || defer_rounds) result = nb::steal(PyBaseObject_Type.tp_new(type, empty.ptr(), nullptr));
            else result = std::move(made[static_cast<size_t>(k)]);
            if (!result.is_valid()) throw nb::python_error();
            if (k == 0) {
                PyObject* args[] = {result.ptr(), qudit.ptr(), d, v.ptr(), Py_None};
                nb::object done = nb::steal(PyObject_Vectorcall(init.ptr(), args, 5, nullptr));
                if (!done.is_valid()) throw nb::python_error();
            } else {
                PyObject* fields[4] = {qudit.ptr(), d, v.ptr(), Py_None};
                for (int f = 0; f < 4; ++f)
                    if (PyObject_GenericSetAttr(result.ptr(), field_names[f], fields[f]) < 0) throw nb::python_error();
            }
            if (k == 0 && count > 1 && !defer_rounds) {
                made.resize(static_cast<size_t>(count));
                for (I64 j = 1; j < count; ++j) {
                    watch.look(100);
                    made[static_cast<size_t>(j)] = nb::steal(PyBaseObject_Type.tp_new(type, empty.ptr(), nullptr));
                    if (!made[static_cast<size_t>(j)].is_valid()) throw nb::python_error();
                }
            }
        } else {
            result = nb::steal(PyObject_CallFunctionObjArgs(cls.ptr(), qudit.ptr(), d, v.ptr(), nullptr));
            if (!result.is_valid()) throw nb::python_error();
        }
        nb::object inner;
        if (defer_rounds) {
            inner = std::move(result);
        } else {
            inner = nb::steal(PyList_New(1));
            if (!inner.is_valid()) throw nb::python_error();
            PyList_SET_ITEM(inner.ptr(), 0, result.release().ptr());
        }
        // results[qudit] of a list by a non-negative int in range is its item.
        PyObject* rounds = nullptr;
        if (PyList_CheckExact(res) && PyLong_CheckExact(qudit.ptr())) {
            const Py_ssize_t i = PyLong_AsSsize_t(qudit.ptr());
            if (i == -1 && PyErr_Occurred()) PyErr_Clear();
            else if (i >= 0 && i < PyList_GET_SIZE(res) && PyList_CheckExact(PyList_GET_ITEM(res, i)))
                rounds = PyList_GET_ITEM(res, i);
        }
        if (rounds) {
            if (PyList_Append(rounds, inner.ptr()) < 0) throw nb::python_error();
            continue;
        }
        nb::object owned = nb::steal(PyObject_GetItem(res, qudit.ptr()));
        if (!owned.is_valid()) throw nb::python_error();
        if (PyList_CheckExact(owned.ptr())) {
            if (PyList_Append(owned.ptr(), inner.ptr()) < 0) throw nb::python_error();
        } else {
            owned.attr("append")(inner);
        }
    }
    // The flat list: presized when every level is a list and every round has an item.
    if (PyList_CheckExact(res)) {
        Py_ssize_t total = 0;
        bool plain = true;
        for (Py_ssize_t i = 0; plain && i < PyList_GET_SIZE(res); ++i) {
            PyObject* per = PyList_GET_ITEM(res, i);
            if (!PyList_CheckExact(per)) { plain = false; break; }
            for (Py_ssize_t j = 0; !defer_rounds && j < PyList_GET_SIZE(per); ++j) {
                PyObject* rounds = PyList_GET_ITEM(per, j);
                if (!PyList_CheckExact(rounds) || PyList_GET_SIZE(rounds) < 1) { plain = false; break; }
            }
            total += PyList_GET_SIZE(per);
        }
        if (plain) {
            nb::object flat = nb::steal(PyList_New(total));
            if (!flat.is_valid()) throw nb::python_error();
            // On Python 3.11 PyList_New can run the cyclic GC, whose finalizers can change `results`:
            // fill only while it keeps the shape counted above, else make the list as below.
            Py_ssize_t at = 0;
            bool same = true;
            for (Py_ssize_t i = 0; same && i < PyList_GET_SIZE(res); ++i) {
                PyObject* per = PyList_GET_ITEM(res, i);
                if (!PyList_CheckExact(per)) { same = false; break; }
                for (Py_ssize_t j = 0; j < PyList_GET_SIZE(per); ++j) {
                    PyObject* x = PyList_GET_ITEM(per, j);
                    if (!defer_rounds) {
                        if (!PyList_CheckExact(x) || PyList_GET_SIZE(x) < 1) { same = false; break; }
                        x = PyList_GET_ITEM(x, 0);
                    }
                    if (at == total) { same = false; break; }
                    Py_INCREF(x);
                    PyList_SET_ITEM(flat.ptr(), at++, x);
                }
            }
            if (same && at == total) return nb::steal<nb::list>(flat.release());
        }
    }
    nb::list flat;
    for (nb::handle per_qudit : results)
        for (nb::handle rounds : per_qudit) {
            if (defer_rounds) flat.append(rounds);
            else flat.append(rounds[0]);
        }
    return flat;
}

nb::list fill_results(nb::handle cls, bool fast, nb::dict measured, ConstVector ops, ConstVector values,
                      ConstBool det, I64 count, nb::list results) {
    if (count < 0 || count > static_cast<I64>(ops.shape(0)) || count > static_cast<I64>(values.shape(0)) ||
        count > static_cast<I64>(det.shape(0)))
        throw nb::value_error("count is out of range");
    return fill_impl(cls, fast, measured, nb::handle(), ops.data(), values.data(), det.data(), count, results);
}

// The frame shots of Program.simulate as results, after the reference shot in `results`, a list of qudits with a list of
// rounds each. Record r belongs to round rounds[r] of qudit qudits[r]. Its results get the flag deterministic[r] and the
// values (reference[r] + records[r, s]) mod dimension, with both parts in [0, dimension). `cls` is a class for which
// _fast_result_class holds, so a result gets its fields as in fill_impl. Returns false, with nothing done, for lists of
// another type.
bool extend_results(nb::handle cls, nb::handle results, ConstVector qudits, ConstVector rounds, ConstBool deterministic,
                    ConstVector reference, nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> records,
                    I64 dimension) {
    const auto count = static_cast<I64>(records.shape(0)), shots = static_cast<I64>(records.shape(1));
    if (static_cast<I64>(qudits.shape(0)) != count || static_cast<I64>(rounds.shape(0)) != count ||
        static_cast<I64>(deterministic.shape(0)) != count || static_cast<I64>(reference.shape(0)) != count)
        throw nb::value_error("the arrays of the records have different lengths");
    if (dimension < 1 || dimension >= I64{1} << 31) throw nb::value_error("the dimension is out of range");
    if (!PyType_Check(cls.ptr()) || reinterpret_cast<PyTypeObject*>(cls.ptr())->tp_new != PyBaseObject_Type.tp_new)
        throw nb::type_error("the results need a class made by object.__new__");
    std::vector<nb::object> targets(static_cast<size_t>(count));     // empty for a round that the reference shot has not
    if (!PyList_CheckExact(results.ptr())) return false;
    for (I64 r = 0; r < count; ++r) {
        const I64 a = qudits.data()[r], m = rounds.data()[r];
        if (a < 0 || a >= static_cast<I64>(PyList_GET_SIZE(results.ptr())) || m < 0) return false;
        PyObject* own = PyList_GET_ITEM(results.ptr(), a);
        if (!PyList_CheckExact(own)) return false;
        if (m >= static_cast<I64>(PyList_GET_SIZE(own))) continue;
        if (!PyList_CheckExact(PyList_GET_ITEM(own, m))) return false;
        targets[static_cast<size_t>(r)] = nb::borrow(PyList_GET_ITEM(own, m));
    }
    const nb::object empty = nb::steal(PyTuple_New(0));
    if (!empty.is_valid()) throw nb::python_error();
    const nb::object init = cls.attr("__init__");
    PyObject* names[4];
    static const char* const texts[4] = {"qudit_index", "deterministic", "measurement_value", "stabilizer_tableau"};
    nb::object held[4];
    for (int f = 0; f < 4; ++f) {
        held[f] = nb::steal(PyUnicode_InternFromString(texts[f]));
        if (!held[f].is_valid()) throw nb::python_error();
        names[f] = held[f].ptr();
    }
    auto* const type = reinterpret_cast<PyTypeObject*>(cls.ptr());
    bool first = true;
    for (I64 r = 0; r < count; ++r) {
        if (!targets[static_cast<size_t>(r)].is_valid()) continue;
        const nb::object qudit = nb::steal(PyLong_FromLongLong(qudits.data()[r]));
        if (!qudit.is_valid()) throw nb::python_error();
        PyObject* const flag = deterministic.data()[r] ? Py_True : Py_False;
        const int32_t* const row = records.data() + r * shots;
        for (I64 s = 0; s < shots; ++s) {
            I64 value = reference.data()[r] + row[s];
            if (value >= dimension) value -= dimension;
            const nb::object number = nb::steal(PyLong_FromLongLong(value));
            const nb::object result = nb::steal(PyBaseObject_Type.tp_new(type, empty.ptr(), nullptr));
            if (!number.is_valid() || !result.is_valid()) throw nb::python_error();
            if (first) {        // the class then knows the names of the fields, see fill_impl
                PyObject* args[] = {result.ptr(), qudit.ptr(), flag, number.ptr(), Py_None};
                const nb::object done = nb::steal(PyObject_Vectorcall(init.ptr(), args, 5, nullptr));
                if (!done.is_valid()) throw nb::python_error();
                first = false;
            } else {
                PyObject* fields[4] = {qudit.ptr(), flag, number.ptr(), Py_None};
                for (int f = 0; f < 4; ++f)
                    if (PyObject_GenericSetAttr(result.ptr(), names[f], fields[f]) < 0) throw nb::python_error();
            }
            if (PyList_Append(targets[static_cast<size_t>(r)].ptr(), result.ptr()) < 0) throw nb::python_error();
        }
    }
    return true;
}

// shot_run, then fill_results on its records, in one call: the records are not kept in arrays.
// If the shot raises (a draw), the results of the measurements before are made, as
// Program._run_lazy_shot does, and the shot keeps the tableau where it stopped.
template <class Shot>
nb::list shot_results(Shot& s, Program program, ConstVector codes, nb::handle draw,
                      nb::handle getrandbits, nb::handle cls, bool fast, nb::handle measured,
                      nb::handle table, nb::handle results, I64 capacity, nb::handle groups, nb::handle noise) {
    const Codes k = read_codes(codes);
    check_program(program, s.t.n);
    std::vector<I64> ops, values;
    std::vector<unsigned char> det;
    if (capacity > 0) {
        ops.reserve(static_cast<size_t>(capacity));
        values.reserve(static_cast<size_t>(capacity));
        det.reserve(static_cast<size_t>(capacity));
    }
    ShotCount count(s.count);
    auto record = [&](I64 i, I64 value, bool deterministic) {
        ops.push_back(i);
        values.push_back(value);
        det.push_back(deterministic);
        count.advance();
    };
    const Draw d{draw, getrandbits.is_none() ? nullptr : getrandbits.ptr(), noise.is_none() ? nullptr : noise.ptr()};
    try {
        s.execute(program, k, d, record);
    } catch (...) {
        s.count = count.written;
        fill_impl(cls, fast, measured, table, ops.data(), values.data(), det.data(), count.written, results);
        throw;
    }
    const bool defer = !groups.is_none();
    return fill_impl(cls, fast, measured, table, ops.data(), values.data(), det.data(), count.written,
                     defer ? groups : results, defer);
}

// The values of a shot as a new array of shape (1, values).
nb::object row_of(const FoldedRecords& records) {
    const auto size = static_cast<size_t>(records.size());
    auto* data = new I64[size + 1];
    nb::capsule free(data, [](void* p) noexcept { delete[] static_cast<I64*>(p); });
    records.write(data);
    return numpy_wrap<I64>(data, 1, size, free);
}
SDIM_HOT nb::object row_of(const std::vector<I64>& values) {
    if (!values.empty() && values.size() * sizeof(I64) <= numpy_out_detail::kCopyBytes) {
        void* data = nullptr;
        if (nb::object made = nb::steal(numpy_out_detail::numpy().int64_row(values.size(), data)); made.is_valid()) {
            std::memcpy(data, values.data(), values.size() * sizeof(I64));
            return made;
        }
    }
    auto* data = new I64[values.size() + 1];
    nb::capsule free(data, [](void* p) noexcept { delete[] static_cast<I64*>(p); });
    std::copy(values.begin(), values.end(), data);
    // numpy_wrap takes 0 columns as one axis.
    if (values.empty()) return nb::ndarray<nb::numpy, I64, nb::ndim<2>>(data, {1, 0}, free).cast();
    return numpy_wrap<I64>(data, 1, values.size(), free);
}

// The records of a shot of FlatOps, and the operations, which know the qudit of each.
struct FlatRecords {
    nb::object owner;
    const FlatOps* ops;
    std::vector<I64> values;
    std::vector<std::uint8_t> deterministic;
    I64 work = 0;       // what residue_shot returned, 0 for the other shots

    // The outcomes as a new array of shape (1, measurements).
    nb::object row() const { return row_of(values); }
    // The qudits (int64), outcomes (int64) and flags (bool), in circuit order.
    nb::object arrays() const {
        return nb::make_tuple(numpy_array<I64>(ops->measured()), numpy_array<I64>(std::vector<I64>(values)),
                              numpy_bools(std::vector<std::uint8_t>(deterministic)));
    }
    // What tableau_run_reference returns for the same shot on `program`, the runner's rows of the same
    // operations, where m, mx and reset are the codes of the measurements.
    nb::object reference(Program program, I64 m, I64 mx, I64 reset, ConstVector qudits,
                         ConstVector record_qudit) const {
        std::vector<I64> rows;
        rows.reserve(values.size());
        for (size_t r = 0; r < program.shape(0); ++r) {
            const I64 code = program.data()[5 * r];
            if (code == m || code == mx || code == reset) rows.push_back(static_cast<I64>(r));
        }
        if (rows.size() != values.size()) throw nb::value_error("the program has other measurements");
        const std::unique_ptr<bool[]> flags(new bool[values.size() + 1]);
        std::copy(deterministic.begin(), deterministic.end(), flags.get());
        const I64 count = static_cast<I64>(values.size());
        return reference_records(program, std::move(rows), std::vector<I64>(values), flags.get(), count, qudits,
                                 record_qudit, ops->d);
    }
    // fill_impl on private lists: the results in qudit order, and per qudit in groups.
    nb::list results(nb::handle cls, bool fast, nb::list groups, bool defer) const {
        const std::vector<I64> qudits = ops->measured();
        return fill_impl(cls, fast, nb::handle(), nb::handle(), qudits.data(), values.data(), deterministic.data(),
                         static_cast<I64>(values.size()), groups, defer);
    }
};

// A noiseless shot of FlatOps from the state of `shot`, which keeps the tableau at the end. getrandbits is
// that of a stock generator (sdim.tableau._draws.stock_getrandbits), so no other code runs in the shot.
template <class Shot>
FlatRecords flat_shot(nb::object ops, Shot& shot, nb::handle getrandbits) {
    const FlatOps& flat = nb::cast<const FlatOps&>(ops);
    if (flat.n != shot.t.n || flat.d != shot_dimension(shot)) throw nb::value_error("the shot has another size");
    if (getrandbits.is_none()) throw nb::type_error("a flat shot needs getrandbits");
    FlatRecords out{ops, &flat, {}, {}, 0};
    out.values.reserve(static_cast<size_t>(flat.measurements));
    out.deterministic.reserve(static_cast<size_t>(flat.measurements));
    ShotCount count(shot.count);
    run_flat(shot.t, flat, Draw{nb::handle(), getrandbits.ptr()}, [&](I64 value, bool deterministic) {
        out.values.push_back(value);
        out.deterministic.push_back(deterministic);
        count.advance();
    });
    return out;
}

// The outcomes of a seeded shot, uniform on 0 .. d - 1 up to 2^-64. Word n of a seed is mix(start + (n + 1) gamma) with
// SplitMix64's mix, and the shot reads the xoshiro256++ generator whose state is the words 2^62 to 2^62 + 3. The DEM
// sampler counts its words from 0, and those from 2^63 on are for samplers that draw noise events. A random measurement takes the next word x and gives floor(x d / 2^64).
struct SeededDraw {
    U64 s[4];
    U64 d;

    SeededDraw(U64 start, U64 gamma, I64 dimension) : d(static_cast<U64>(dimension)) {
        for (U64 j = 0; j < 4; ++j) {
            U64 z = start + ((U64{1} << 62) + j + 1) * gamma;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
            s[j] = z ^ (z >> 31);
        }
    }
    I64 next() {
        const U64 x = std::rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = std::rotl(s[3], 45);
        // d < 2^31, so neither product overflows and the result is exact.
        return static_cast<I64>(((x >> 32) * d + (((x & 0xFFFFFFFFu) * d) >> 32)) >> 32);
    }
};

// The records of flat_shot, with the same draws, from column_shot or residue_shot, which leave no tableau. With a
// tuple (start, gamma) of native.seed_stream_key in place of getrandbits, the draws are those of SeededDraw.
SDIM_HOT FlatRecords flat_column_shot(nb::object ops, nb::handle getrandbits, const std::string& isa, bool pext) {
    FlatOps& flat = nb::cast<FlatOps&>(ops);
    Isa kind = best_isa();
    if (!isa.empty() && (!isa_from_name(isa, kind) || !isa_supported(kind))) throw nb::value_error("unknown instruction set");
    if (flat.d != 2 && !(flat.d & 1)) throw nb::value_error("column shots need a prime dimension");
    if (getrandbits.is_none()) throw nb::type_error("a flat shot needs getrandbits");
    if (flat.live.empty() && (flat.d != 2 || flat.n > kSmallColumns)) flat.live = column_liveness(flat);
    FlatRecords out{ops, &flat, {}, {}, 0};
    out.values.reserve(static_cast<size_t>(flat.measurements));
    out.deterministic.reserve(static_cast<size_t>(flat.measurements));
    struct Drawer { Draw draw; I64 d; } drawer{Draw{nb::handle(), getrandbits.ptr()}, flat.d};
    ColumnDraw draw{[](void* self) {
        const auto* from = static_cast<const Drawer*>(self);
        return static_cast<int>(from->draw(from->d));
    }, &drawer};
    std::optional<SeededDraw> seeded;
    if (PyTuple_CheckExact(getrandbits.ptr())) {
        const auto [start, gamma] = nb::cast<std::pair<U64, U64>>(getrandbits);
        seeded.emplace(start, gamma, flat.d);
        draw = ColumnDraw{[](void* self) { return static_cast<int>(static_cast<SeededDraw*>(self)->next()); }, &*seeded};
    }
    if (flat.d == 2)
        column_shot(flat, flat.live.data(), kind, pext && has_fast_pext(), draw, out.values, out.deterministic);
    else
        out.work = residue_shot(flat, flat.live.data(), kind, draw, out.values, out.deterministic);
    return out;
}

// The records of shot 0 of the seed (symbol_shots.cpp) for the operations of a store, by a run with values (symbol_run.cpp), or from what
// symbol_kept_shots or symbol_kept_frame has kept of the store. None for a circuit that the other ways have to take.
nb::object flat_symbol_shot(nb::object ops, nb::handle store, U64 seed, const std::string& isa, int threads, nb::handle kept) {
    const FlatOps& flat = nb::cast<const FlatOps&>(ops);
    check_store(store);
    Isa kind;
    if (!isa_from_name(isa, kind) || !isa_supported(kind)) throw nb::value_error("this CPU or build has no kernels for this isa");
    if (!flat.current(store.ptr())) throw nb::value_error("the store has changed");
    FlatRecords out{ops, &flat, {}, {}, 0};
    if (kept.is_none()) {
        const HeldStore held(store.ptr());
        bool done = false;
        {
            nb::gil_scoped_release unlocked;
            done = store_records(held.view, flat.n, flat.d, kind, seed, threads, flat.measurements, out.values, out.deterministic);
        }
        if (!done) return nb::none();
        return nb::cast(std::move(out), nb::rv_policy::move);
    }
    const auto* from = static_cast<const KeptShot*>(PyCapsule_GetPointer(kept.ptr(), "sdim kept shots"));
    if (from == nullptr) throw nb::python_error();
    if (static_cast<I64>(from->records()) != flat.measurements) throw nb::value_error("the shots are those of another circuit");
    kept_records(*from, seed, out.values, out.deterministic);
    return nb::cast(std::move(out), nb::rv_policy::move);
}

// Runs the operations of `records` on the state of `shot` with their recorded outcomes in place of draws, so
// that `shot` ends with the tableau of the shot that drew them. The other outcomes and the flags have to come out
// as they were recorded.
template <class Shot>
void flat_replay(const FlatRecords& records, Shot& shot) {
    const FlatOps& flat = *records.ops;
    if (flat.n != shot.t.n || flat.d != shot_dimension(shot)) throw nb::value_error("the shot has another size");
    ShotCount count(shot.count);
    const auto outcome = [&](I64) {
        if (count.written >= static_cast<I64>(records.values.size())) throw std::runtime_error("the replay of a shot has more outcomes");
        return records.values[static_cast<size_t>(count.written)];
    };
    run_flat(shot.t, flat, outcome, [&](I64 value, bool deterministic) {
        const size_t at = static_cast<size_t>(count.written);
        if (at >= records.values.size() || records.values[at] != value || (records.deterministic[at] != 0) != deterministic)
            throw std::runtime_error("the replay of a shot has other outcomes");
        count.advance();
    });
}

// The same for a shot of a circuit object, with its errors.
inline void core_multiply(Bits&, I64, I64, I64) {}
inline void core_multiply(Dense& t, I64 q, I64 a, I64 b) { t.multiply(q, a, b); }

template <class Shot>
void core_replay(const CoreRecords& records, Shot& shot) {
    static constexpr Op kOps[] = {Op::pauli, Op::pauli, Op::pauli, Op::pauli, Op::pauli, Op::h, Op::h_inv, Op::p, Op::p_inv,
                                  Op::cnot, Op::cnot_inv, Op::cz, Op::cz_inv, Op::swap, Op::measure, Op::measure_x, Op::reset};
    const CircuitCore& core = *records.core;
    const I64 q = core.dimension();
    if (core.qudits() != shot.t.n || q != shot_dimension(shot)) throw nb::value_error("the shot has another size");
    CoreRuns listed;
    if (!list_runs(core, CoreList::all, kMostLooped, listed, true, kWritten)) throw std::runtime_error("the replay doesn't know the circuit");
    ShotCount count(shot.count);
    // `check` comes once for each record, after `outcome` if that is asked for one.
    ShotReader reader(records);
    I64 recorded = 0;
    bool was_deterministic = false, there = reader.next(recorded, was_deterministic);
    const auto outcome = [&](I64) {
        if (!there) throw std::runtime_error("the replay of a shot has more outcomes");
        return recorded;
    };
    const auto check = [&](I64 value, bool deterministic) {
        if (!there || recorded != value || was_deterministic != deterministic) throw std::runtime_error("the replay of a shot has other outcomes");
        count.advance();
        there = reader.next(recorded, was_deterministic);
    };
    SignalWatch watch;
    const I64 gate = gate_time(shot.t.n), measurement = measurement_time(shot.t.n);
    I64 gates = 0;              // noise gates before the run
    auto error = records.errors.begin();
    RunWalk runs(listed);
    while (const CoreRun* const next = runs.next()) {
        const CoreRun& run = *next;
        const std::int32_t* const w = run.at;
        if (run.gate == kCoreN1 || run.gate == kCoreN2) {
            const I64 size = run.gate == kCoreN2 ? 2 : 1;
            for (; error != records.errors.end() && error->gate < gates + run.count; ++error) {
                for (I64 i = 0; i < size; ++i) {
                    const I64 x = error->error.x[i], z = error->error.z[i];
                    if (x || z) shot.t.pauli(w[size * (error->gate - gates) + i], x, z);
                }
            }
            gates += run.count;
        } else if (run.gate == kCoreMul) {
            const CoreKind& kind = core.kinds()[static_cast<size_t>(run.kind)];
            for (I64 k = 0; k < run.count; ++k) watch.look(gate), core_multiply(shot.t, w[k], kind.factor, kind.inverse);
        } else if (run.gate == kMeasureReset) {
            for (I64 k = 0; k < run.count; ++k) {
                watch.look(measurement);
                flat_measure(shot.t, w[k], Op::measure, outcome, check);
                flat_measure(shot.t, w[k], Op::reset, outcome, check);
            }
        } else if (run.gate >= kCoreM) {
            for (I64 k = 0; k < run.count; ++k) watch.look(measurement), flat_measure(shot.t, w[k], kOps[run.gate], outcome, check);
        } else if (run.gate >= kCoreCnot) {
            for (I64 k = 0; k < run.count; ++k) watch.look(gate), flat_gate(shot.t, kOps[run.gate], w[2 * k], w[2 * k + 1], 0, 0);
        } else {
            const I64 power = run.gate & 1 ? 1 : q - 1;
            const bool x = run.gate <= 2;
            for (I64 k = 0; k < run.count; ++k) watch.look(gate), flat_gate(shot.t, kOps[run.gate], w[k], w[k], x ? power : 0, x ? 0 : power);
        }
    }
    if (there) throw std::runtime_error("the replay of a shot has fewer outcomes");
}

// The qudit of each record. Call it with the GIL, which guards the one that several records share.
std::shared_ptr<const std::vector<I64>> measured_of(const CoreRecords& records) {
    if (records.measured && !records.measured->empty()) return records.measured;
    std::vector<I64> out;
    out.reserve(static_cast<size_t>(records.core->totals().records));
    CoreRuns listed;
    if (!list_runs(*records.core, CoreList::gates, kMostLooped, listed, true, kWritten)) throw std::runtime_error("the replay doesn't know the circuit");
    RunWalk runs(listed);
    while (const CoreRun* const next = runs.next()) {
        const CoreRun& run = *next;
        if (run.gate < kCoreM || (run.gate > kCoreReset && run.gate != kMeasureReset)) continue;
        for (I64 k = 0; k < run.count; ++k) {
            out.push_back(run.at[k]);
            if (run.gate == kMeasureReset) out.push_back(run.at[k]);
        }
    }
    if (!records.measured) return std::make_shared<const std::vector<I64>>(std::move(out));
    *records.measured = std::move(out);
    return records.measured;
}

// The values and flags of a shot, also of one that keeps them folded.
std::pair<std::vector<I64>, std::vector<std::uint8_t>> records_of(const CoreRecords& records) {
    if (!records.folded) return {records.values, records.deterministic};
    std::pair<std::vector<I64>, std::vector<std::uint8_t>> out;
    out.first.reserve(static_cast<size_t>(records.folded->size()));
    out.second.reserve(static_cast<size_t>(records.folded->size()));
    ShotReader reader(records);
    bool deterministic = false;
    for (I64 value = 0; reader.next(value, deterministic);) {
        out.first.push_back(value);
        out.second.push_back(deterministic);
    }
    return out;
}

// The FlatOps of a store (see flat_ops.hpp), or None where the shot has to go through the runner.
SDIM_HOT nb::object flat_ops(nb::handle store, I64 n, I64 d, nb::handle needed, bool noiseless, PyObject* expr = nullptr) {
    check_store(store);
    auto made = std::make_unique<FlatOps>();
    if (n < 1 || d < 2 || d >= (I64{1} << 31) || !made->read(store.ptr(), n, d, needed.ptr(), noiseless, expr)) return nb::none();
    return nb::cast(made.release(), nb::rv_policy::take_ownership);
}

// The names that a shot looks up. program_shot gets them from sdim.program, whose code holds them as interned strings, and
// passes them on as `names`. Making them here, or only writing down where they are, takes longer in the first call of a process
// than a small shot does.
enum ShotName { kCircuits, kInitial, kNoise, kOperations, kColumns, kColumnsOdd, kInstructions, kQudits, kDimension, kItems, kShot,
                kRecords, kPendingReference, kTableau, kResults, kLazyTableau, kReferenceRecords, kExpr, kFlatOperations, kChoice,
                kRandbelow, kGetrandbits, kDict, kRng, kSetstate, kUnread, kClosed, kReaders, kDerived, kLeftOut, kShotArrays, kWantsForms,
                kNoiselessRecords, kShotNames };
using ShotNames = PyObject* const*;

// One of the names from kFlatOperations on, also for the calls without `names`.
SDIM_HOT PyObject* shot_name(ShotName which, ShotNames names) {
    if (names) return names[which];
    static const char* const text[] = {"flat_operations", "choice", "_randbelow", "getrandbits", "__dict__", "rng", "__setstate__"};
    static PyObject* made[std::size(text)] = {};
    PyObject*& name = made[which - kFlatOperations];
    if (!name && !(name = PyUnicode_InternFromString(text[which - kFlatOperations]))) throw nb::python_error();
    return name;
}

// The checks and the shot of tableau_runner.flat_shot on the columns in one call: the operations kept in
// `derived` where they are current, else read and kept there, then the records of flat_column_shot. Nothing, with
// nothing drawn, where the shot has to go through the runner.
SDIM_HOT std::optional<FlatRecords> store_shot(nb::handle store, nb::handle derived, I64 n, I64 d, nb::handle needed, bool noise_on,
                                      nb::handle getrandbits, const std::string& isa, ShotNames names = nullptr) {
    PyObject* const key = shot_name(kFlatOperations, names);
    nb::object ops = nb::borrow(PyDict_GetItemWithError(derived.ptr(), key));
    if (!ops.is_valid() && PyErr_Occurred()) throw nb::python_error();
    const FlatOps* flat = nullptr;
    if (!ops.is_valid() || !nb::try_cast(ops, flat) || !flat || flat->n != n || flat->d != d || !flat->current(store.ptr())) {
        ops = flat_ops(store, n, d, needed, noise_on, names ? names[kExpr] : nullptr);
        if (ops.is_none()) return std::nullopt;
        flat = nb::cast<const FlatOps*>(ops);
        if (PyDict_SetItem(derived.ptr(), key, ops.ptr()) < 0) throw nb::python_error();
    }
    if ((noise_on && flat->noise) || !flat->measurements) return std::nullopt;
    return flat_column_shot(ops, getrandbits, isa, true);
}

nb::object flat_store_shot(nb::handle store, nb::dict derived, I64 n, I64 d, nb::handle needed, bool noise_on,
                           nb::handle getrandbits, const std::string& isa) {
    std::optional<FlatRecords> records = store_shot(store, derived, n, d, needed, noise_on, getrandbits, isa);
    return records ? nb::cast(std::move(*records), nb::rv_policy::move) : nb::none();
}

// The records and flags of the shot of flat_store_shot whose random outcomes are all 0, at an odd prime d, and the PhaseLog of
// that run, or None for a log of more than `most_bytes`. None in the place of the pair as in flat_store_shot.
nb::object flat_store_log(nb::handle store, nb::dict derived, I64 n, I64 d, nb::handle needed, const std::string& isa, size_t most_bytes) {
    static PyObject* const key = PyUnicode_InternFromString("flat_operations");
    if (!key) throw nb::python_error();
    if (d < 3 || !(d & 1)) throw nb::value_error("a log needs an odd prime dimension");
    Isa kind;
    if (!isa_from_name(isa, kind) || !isa_supported(kind)) throw nb::value_error("unknown instruction set");
    nb::object ops = nb::borrow(PyDict_GetItemWithError(derived.ptr(), key));
    if (!ops.is_valid() && PyErr_Occurred()) throw nb::python_error();
    FlatOps* flat = nullptr;
    if (!ops.is_valid() || !nb::try_cast(ops, flat) || !flat || flat->n != n || flat->d != d || !flat->current(store.ptr())) {
        ops = flat_ops(store, n, d, needed, false);
        if (ops.is_none()) return ops;
        flat = nb::cast<FlatOps*>(ops);
        if (PyDict_SetItem(derived.ptr(), key, ops.ptr()) < 0) throw nb::python_error();
    }
    if (!flat->measurements) return nb::none();
    if (flat->live.empty()) flat->live = column_liveness(*flat);
    std::vector<I64> values;
    std::vector<std::uint8_t> deterministic;
    auto log = std::make_unique<PhaseLog>(d, static_cast<size_t>(2 * n), most_bytes);
    residue_shot(*flat, flat->live.data(), kind, ColumnDraw{[](void*) { return 0; }, nullptr}, values, deterministic, log.get());
    nb::object kept = log->full() ? nb::none() : nb::cast(log.release(), nb::rv_policy::take_ownership);
    return nb::make_tuple(numpy_array<I64>(std::move(values)), numpy_bools(std::move(deterministic)), kept);
}

// sdim.tableau._draws.stock_getrandbits after its look at `draw`: the bound getrandbits of the generator that
// `local`, a threading.local, holds as rng, else of the one behind module.choice, where choice, _randbelow and
// getrandbits are those of `random`, a tuple of random.Random and the three. None for any other generator.
SDIM_HOT nb::object stock_getrandbits(nb::handle module, nb::handle local, nb::tuple random, ShotNames given = nullptr) {
    PyObject* const names[5] = {shot_name(kChoice, given), shot_name(kRandbelow, given), shot_name(kGetrandbits, given),
                                shot_name(kDict, given), shot_name(kRng, given)};
    const auto attribute = [](PyObject* of, PyObject* name) {
        nb::object found = nb::steal(PyObject_GetAttr(of, name));
        if (!found.is_valid()) throw nb::python_error();
        return found;
    };
    if (nb::len(random) != 4) throw nb::value_error("random.Random and three of its methods are needed");
    PyObject* const* const stock = &PyTuple_GET_ITEM(random.ptr(), 0);
    const nb::object own = attribute(local.ptr(), names[3]);
    if (!PyDict_Check(own.ptr())) return nb::none();
    nb::object rng = nb::borrow(PyDict_GetItemWithError(own.ptr(), names[4]));
    if (!rng.is_valid() && PyErr_Occurred()) throw nb::python_error();
    if (!rng.is_valid() || rng.is_none()) {
        const nb::object choice = attribute(module.ptr(), names[0]);
        if (!PyMethod_Check(choice.ptr()) || PyMethod_GET_FUNCTION(choice.ptr()) != stock[1]) return nb::none();
        rng = nb::borrow(PyMethod_GET_SELF(choice.ptr()));
    }
    if (!PyObject_TypeCheck(rng.ptr(), reinterpret_cast<PyTypeObject*>(stock[0]))) return nb::none();
    PyObject* const kind = reinterpret_cast<PyObject*>(Py_TYPE(rng.ptr()));
    for (int i = 0; i < 3; ++i)
        if (attribute(kind, names[i]).ptr() != stock[i + 1]) return nb::none();
    const nb::object set = attribute(rng.ptr(), names[3]);
    if (!PyDict_Check(set.ptr())) return nb::none();
    for (int i = 0; i < 3; ++i) {
        const int has = PyDict_Contains(set.ptr(), names[i]);
        if (has < 0) throw nb::python_error();
        if (has) return nb::none();
    }
    return attribute(rng.ptr(), names[2]);
}

// Whether getattr(object, name) is value for each (object, name, value) of a tuple.
SDIM_HOT bool attributes_are(nb::handle expected) {
    if (!PyTuple_CheckExact(expected.ptr())) throw nb::type_error("attributes_are takes a tuple");
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(expected.ptr()); ++i) {
        PyObject* entry = PyTuple_GET_ITEM(expected.ptr(), i);
        if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 3)
            throw nb::type_error("attributes_are takes tuples (object, name, value)");
        PyObject* found = PyObject_GetAttr(PyTuple_GET_ITEM(entry, 0), PyTuple_GET_ITEM(entry, 1));
        if (!found) throw nb::python_error();
        const bool same = found == PyTuple_GET_ITEM(entry, 2);
        Py_DECREF(found);
        if (!same) return false;
    }
    return true;
}

// attributes_are(expected), for a class that `registry`, copyreg.dispatch_table, does not hold and that has no __setstate__.
SDIM_HOT bool plain_copies(nb::handle cls, nb::dict registry, nb::handle expected, ShotNames names = nullptr) {
    const int found = PyDict_Contains(registry.ptr(), cls.ptr());
    if (found < 0) throw nb::python_error();
    return !found && attributes_are(expected) && !PyObject_HasAttr(cls.ptr(), shot_name(kSetstate, names));
}

// What program_state, program_shot and program_records compare with, sdim.program._ONE_CALL and _ONE_SIMULATE.
struct KnownParts {
    PyObject* const* items;
    SDIM_HOT explicit KnownParts(PyObject* known) {
        if (!PyTuple_CheckExact(known) || PyTuple_GET_SIZE(known) != 15) throw nb::value_error("the 15 things to compare with are needed");
        items = &PyTuple_GET_ITEM(known, 0);
        if (!PyTuple_CheckExact(items[10]) || PyTuple_GET_SIZE(items[10]) != kShotNames) throw nb::value_error("the names are needed");
    }
    ShotNames names() const { return &PyTuple_GET_ITEM(items[10], 0); }
};

SDIM_HOT PyObject* dict_entry(PyObject* dict, PyObject* key) {
    PyObject* const found = PyDict_GetItemWithError(dict, key);
    if (!found && PyErr_Occurred()) throw nb::python_error();
    return found;
}

// The __dict__ of an exact Circuit whose operations are in arrays, without loops or anything shared with other circuits,
// and its store. False for any other object.
SDIM_HOT bool plain_circuit(PyObject* circuit, const KnownParts& known, nb::object& fields, nb::object& store) {
    if (reinterpret_cast<PyObject*>(Py_TYPE(circuit)) != known.items[0]) return false;
    fields = nb::steal(PyObject_GenericGetDict(circuit, nullptr));
    if (!fields.is_valid()) throw nb::python_error();
    store = nb::borrow(dict_entry(fields.ptr(), known.names()[kOperations]));
    // A store that has only been read as a text has no rows yet.
    if (!store.is_valid() || !store_class || reinterpret_cast<PyObject*>(Py_TYPE(store.ptr())) != store_class
        || !store_slot(store.ptr(), store_slots.rows) || store_slot(store.ptr(), store_slots.closed) != Py_False
        || store_slot(store.ptr(), store_slots.folded) != Py_False)
        return false;
    PyObject* const shared = store_slot(store.ptr(), store_slots.nodes);
    return shared && PyList_CheckExact(shared) && !PyList_GET_SIZE(shared);
}

SDIM_HOT nb::object new_object(PyObject* cls) {
    nb::object made = nb::steal(PyType_GenericAlloc(reinterpret_cast<PyTypeObject*>(cls), 0));
    if (!made.is_valid()) throw nb::python_error();
    return made;
}

SDIM_HOT void set_attribute(const nb::object& of, PyObject* key, PyObject* value) {
    if (PyObject_SetAttr(of.ptr(), key, value) < 0) throw nb::python_error();
}

SDIM_HOT void set_entry(const nb::object& dict, PyObject* key, PyObject* value) {
    if (PyDict_SetItem(dict.ptr(), key, value) < 0) throw nb::python_error();
}

// program_state(circuit, known): the __dict__ of a new Program(circuit) for qubits, once no gate is outside the Clifford group.
// None for any other circuit, which Program.__init__ then looks at itself.
SDIM_HOT PyObject* program_state(PyObject*, PyObject* const* args, Py_ssize_t count) {
    if (count != 2) throw nb::type_error("program_state(circuit, known)");
    const KnownParts known(args[1]);
    const ShotNames names = known.names();
    PyObject *const template_ = known.items[11], *const gates = known.items[12], *const most = known.items[13];
    nb::object fields, store;
    if (!PyBytes_CheckExact(gates) || !PyDict_CheckExact(template_)) throw nb::type_error("program_state needs bytes and a dict");
    if (!plain_circuit(args[0], known, fields, store)) Py_RETURN_NONE;
    PyObject *const n_object = dict_entry(fields.ptr(), names[kQudits]), *const d_object = dict_entry(fields.ptr(), names[kDimension]);
    I64 n = 0, d = 0, limit = 0;
    if (!n_object || !d_object || !instruction_int64(n_object, n) || !instruction_int64(d_object, d) || !instruction_int64(most, limit)
        || n < 0 || n >= limit || d != 2)
        Py_RETURN_NONE;
    if (store_has_gate(store.ptr(), reinterpret_cast<const bool*>(PyBytes_AS_STRING(gates)), PyBytes_GET_SIZE(gates)) != 0) Py_RETURN_NONE;
    const nb::object start = new_object(known.items[1]);
    set_attribute(start, names[kQudits], n_object);
    set_attribute(start, names[kDimension], d_object);
    nb::object state = nb::steal(PyDict_Copy(template_));
    nb::object circuits = nb::steal(PyList_New(1)), results = nb::steal(PyList_New(0));
    if (!state.is_valid() || !circuits.is_valid() || !results.is_valid()) throw nb::python_error();
    PyList_SET_ITEM(circuits.ptr(), 0, Py_NewRef(args[0]));
    set_entry(state, names[kCircuits], circuits.ptr());
    set_entry(state, names[kInitial], start.ptr());
    set_entry(state, names[kTableau], start.ptr());
    set_entry(state, names[kResults], results.ptr());
    return state.release().ptr();
}

SDIM_HOT nb::object attribute_of(PyObject* of, PyObject* key) {
    nb::object found = nb::steal(PyObject_GetAttr(of, key));
    if (!found.is_valid()) throw nb::python_error();
    return found;
}

// The text of a circuit that has only been read as an object, and has no noise, for a program that starts from n qudits of dimension
// d. `fields` and `store` are what plain_circuit has found. Null core for any other circuit.
SDIM_HOT UnreadText noiseless_text(const nb::object& fields, const nb::object& store, const KnownParts& known, I64 n, I64 d) {
    const ShotNames names = known.names();
    if (!fields.is_valid() || !store.is_valid() || reinterpret_cast<PyObject*>(Py_TYPE(store.ptr())) != known.items[14]) return {};
    const nb::object unread = attribute_of(store.ptr(), names[kUnread]);
    if (unread.is_none() || attribute_of(store.ptr(), names[kClosed]).ptr() != Py_False) return {};
    I64 readers = 0, own_n = 0, own_d = 0;
    if (!instruction_int64(attribute_of(store.ptr(), names[kReaders]).ptr(), readers) || readers) return {};
    PyObject *const n_object = dict_entry(fields.ptr(), names[kQudits]), *const d_object = dict_entry(fields.ptr(), names[kDimension]);
    if (!n_object || !d_object || !instruction_int64(n_object, own_n) || !instruction_int64(d_object, own_d) || own_n != n || own_d != d)
        return {};
    UnreadText text = unread_text(unread.ptr());
    if (!text.core || text.core->qudits() != n || text.core->dimension() != d || !without_noise(*text.core)) return {};
    return text;
}

// The program of program_shot and program_records, checked as far as the two have it in common: its one circuit, and the default
// tableau that it starts from.
struct OneProgram {
    const KnownParts known;
    const ShotNames names;
    PyObject *circuit = nullptr, *noisy = nullptr;
    nb::object n_object, d_object;
    I64 n = 0, d = 0;

    SDIM_HOT explicit OneProgram(PyObject* with) : known(with), names(known.names()) {}
    SDIM_HOT bool read(PyObject* state) {
        if (!PyDict_CheckExact(state)) return false;
        PyObject *const listed = dict_entry(state, names[kCircuits]), *const start = dict_entry(state, names[kInitial]);
        noisy = dict_entry(state, names[kNoise]);
        if (!listed || !PyList_CheckExact(listed) || PyList_GET_SIZE(listed) != 1 || !start || (noisy != Py_True && noisy != Py_False)
            || reinterpret_cast<PyObject*>(Py_TYPE(start)) != known.items[1])
            return false;
        circuit = PyList_GET_ITEM(listed, 0);
        n_object = attribute_of(start, names[kQudits]);
        d_object = attribute_of(start, names[kDimension]);
        return instruction_int64(n_object.ptr(), n) && instruction_int64(d_object.ptr(), d) && n >= 1;
    }
    // The instruction set of sdim._backend.native_isa, which reads the variable at its first call and says what is wrong with it.
    // False where that function has to be asked.
    SDIM_HOT bool instructions(std::string& isa) const {
        PyObject* const backend = known.items[5];
        const nb::object chosen = attribute_of(backend, names[kInstructions]);
        if (PyUnicode_CheckExact(chosen.ptr())) {
            const char* const text = PyUnicode_AsUTF8(chosen.ptr());
            if (!text) throw nb::python_error();
            isa = text;
            return true;
        }
        const char* const asked = std::getenv("SDIM_NATIVE_ISA");
        if (!chosen.is_none() || (asked && *asked)) return false;
        isa = isa_name(best_isa());
        const nb::object found = nb::steal(PyUnicode_FromStringAndSize(isa.data(), static_cast<Py_ssize_t>(isa.size())));
        if (!found.is_valid() || PyObject_SetAttr(backend, names[kInstructions], found.ptr()) < 0) throw nb::python_error();
        return true;
    }
    // The getrandbits of the generator that random.choice draws from, or None unless all of it is Python's own. The tableau that
    // the shot starts from must be one that is copied in the plain way.
    SDIM_HOT nb::object generator() const {
        const nb::tuple copies = nb::borrow<nb::tuple>(known.items[7]), draws = nb::borrow<nb::tuple>(known.items[8]);
        if (nb::len(copies) != 3 || nb::len(draws) != 3 || !PyDict_Check(nb::handle(copies[1]).ptr())
            || !PyTuple_CheckExact(nb::handle(draws[2]).ptr()))
            throw nb::value_error("the arguments of the two checks are needed");
        if (!plain_copies(copies[0], nb::borrow<nb::dict>(copies[1]), copies[2], names)) return nb::none();
        return stock_getrandbits(draws[0], draws[1], nb::borrow<nb::tuple>(draws[2]), names);
    }
};

// The two objects that a program keeps of a shot, a LazyTableau and a _FlatShotRecords. They are made before anything is drawn.
struct KeptObjects {
    nb::object lazy, kept;
    SDIM_HOT explicit KeptObjects(const OneProgram& of) : lazy(new_object(of.known.items[2])), kept(new_object(of.known.items[3])) {
        const ShotNames names = of.names;
        set_attribute(lazy, names[kQudits], of.n_object.ptr());
        set_attribute(lazy, names[kDimension], of.d_object.ptr());
        set_attribute(lazy, names[kItems], Py_None);
        set_attribute(lazy, names[kShot], Py_None);
        set_attribute(kept, names[kQudits], of.n_object.ptr());
    }
    // As Program._keep_shot. The first is the only name that can be new, so only that one can need memory.
    SDIM_HOT void keep(PyObject* state, ShotNames names, const nb::object& records) const {
        set_attribute(lazy, names[kRecords], records.ptr());
        set_attribute(kept, names[kRecords], records.ptr());
        PyObject* const left[][2] = {{names[kLazyTableau], lazy.ptr()}, {names[kPendingReference], Py_None}, {names[kTableau], Py_None},
                                     {names[kResults], Py_None}, {names[kReferenceRecords], kept.ptr()}};
        for (const auto& [key, value] : left)
            if (PyDict_SetItem(state, key, value) < 0) throw nb::python_error();
    }
};

// program_shot(state, known): the outcomes of a shot of sdim.program.Program._flat_shot as an array of shape (1, count), for the
// usual program in one call from Python. The circuit is in arrays (see plain_circuit) or has only been read from a text, the
// tableau the default one and the generator that of `random`. `state` is the program's __dict__, which keeps the shot. None, with
// nothing drawn or changed, where a check says no.
SDIM_HOT PyObject* program_shot(PyObject*, PyObject* const* args, Py_ssize_t count) {
    if (count != 2) throw nb::type_error("program_shot(state, known)");
    OneProgram program(args[1]);
    if (!program.read(args[0])) Py_RETURN_NONE;
    const KnownParts& known = program.known;
    const ShotNames names = program.names;
    const I64 n = program.n, d = program.d;
    nb::object fields, store, derived, needed = nb::borrow(known.items[9]);
    UnreadText text;
    bool first = false, in_arrays = plain_circuit(program.circuit, known, fields, store);
    if (!in_arrays) {
        text = noiseless_text(fields, store, known, n, d);
        if (!text.core) Py_RETURN_NONE;
        first = !dict_entry(text.known.ptr(), names[kLeftOut]);
        if (!first && d != 2) {
            // The second shot looks at whether the arrays are worth it (_keeps_shot_arrays of sdim._object_shot).
            PyObject* const kept = dict_entry(text.known.ptr(), names[kShotArrays]);
            if (!kept) Py_RETURN_NONE;
            if (kept == Py_True) {
                const nb::object own = attribute_of(text.read.ptr(), names[kDict]);
                PyObject* const pair = PyDict_Check(own.ptr()) ? dict_entry(own.ptr(), names[kShotArrays]) : nullptr;
                if (!pair || !PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2) Py_RETURN_NONE;
                store = nb::borrow(PyTuple_GET_ITEM(pair, 0));
                needed = nb::borrow(PyTuple_GET_ITEM(pair, 1));
                derived = attribute_of(store.ptr(), names[kDerived]);
                in_arrays = true;
            }
        }
    } else {
        derived = nb::borrow(store_slot(store.ptr(), store_slots.derived));
        // Whoever holds the lock of the store may be in the middle of an edit, and the usual way waits for the end of it.
        I64 readers = 0;
        if (!instruction_int64(store_slot(store.ptr(), store_slots.readers), readers) || readers) Py_RETURN_NONE;
    }
    const bool noise_on = program.noisy == Py_True;
    if (in_arrays) {
        I64 least = 0;
        if (!derived.is_valid() || !PyDict_CheckExact(derived.ptr())) Py_RETURN_NONE;
        // A circuit with noise gates runs another way. Asked before the checks below, which take a tenth of a small shot. The
        // reading of the operations looks at every row, so that a long circuit is not gone through twice here.
        if (noise_on && !dict_entry(derived.ptr(), names[kFlatOperations]) && noise_among_first(store.ptr(), 2000)) Py_RETURN_NONE;
        if (!instruction_int64(attribute_of(known.items[4], names[d == 2 ? kColumns : kColumnsOdd]).ptr(), least) || n < least) Py_RETURN_NONE;
    }
    std::string isa;
    if (!attributes_are(known.items[6]) || !program.instructions(isa)) Py_RETURN_NONE;
    const nb::object bits = program.generator();
    if (bits.is_none()) Py_RETURN_NONE;
    const KeptObjects made(program);
    nb::object row, records;
    if (in_arrays) {
        std::optional<FlatRecords> ran = store_shot(store, derived, n, d, needed, noise_on, bits, isa, names);
        if (!ran) Py_RETURN_NONE;
        row = row_of(ran->values);
        records = nb::cast(std::move(*ran), nb::rv_policy::move);
    } else {
        Isa kind = best_isa();
        if (!isa.empty() && (!isa_from_name(isa, kind) || !isa_supported(kind))) throw nb::value_error("unknown instruction set");
        CoreRecords ran;
        ran.core = text.core;
        if (!text_shot(text.object, first, kind, bits.ptr(), ran)) Py_RETURN_NONE;
        if (first) set_entry(text.known, names[kLeftOut], nb::int_(ran.left_out).ptr());
        row = ran.folded ? row_of(*ran.folded) : row_of(ran.values);
        records = nb::cast(std::move(ran), nb::rv_policy::move);
    }
    made.keep(args[0], names, records);
    return row.release().ptr();
}

// program_records(state, known): the records of the shot of sdim.program.Program._symbol_shot for a program of one circuit that has
// only been read from a text and has no noise, which the program then keeps. The seed that was drawn where the object can't run it,
// for the tableau to go on with. None, with nothing drawn or changed, where a check says no.
SDIM_HOT PyObject* program_records(PyObject*, PyObject* const* args, Py_ssize_t count) {
    if (count != 2) throw nb::type_error("program_records(state, known)");
    OneProgram program(args[1]);
    if (!program.read(args[0])) Py_RETURN_NONE;
    const ShotNames names = program.names;
    nb::object fields, store;
    if (plain_circuit(program.circuit, program.known, fields, store)) Py_RETURN_NONE;
    const UnreadText text = noiseless_text(fields, store, program.known, program.n, program.d);
    std::string isa;
    if (!text.core || !attributes_are(program.known.items[6]) || !program.instructions(isa)) Py_RETURN_NONE;
    // After a few shots the object asks for the forms that serve the later ones (held_core of sdim._circuit_object).
    PyObject* const asked[] = {text.object.ptr()};
    const nb::object wanted = nb::steal(PyObject_VectorcallMethod(names[kWantsForms], asked, 1, nullptr));
    if (!wanted.is_valid()) throw nb::python_error();
    const int wants = PyObject_IsTrue(wanted.ptr());
    if (wants < 0) throw nb::python_error();
    if (wants || program.generator().is_none()) Py_RETURN_NONE;
    const nb::object bits = attribute_of(nb::handle(nb::borrow<nb::tuple>(program.known.items[8])[0]).ptr(), names[kGetrandbits]);
    const nb::object name = nb::steal(PyUnicode_FromStringAndSize(isa.data(), static_cast<Py_ssize_t>(isa.size())));
    const nb::object width = nb::steal(PyLong_FromLong(64));
    if (!name.is_valid() || !width.is_valid()) throw nb::python_error();
    const KeptObjects made(program);
    nb::object seed = nb::steal(PyObject_CallOneArg(bits.ptr(), width.ptr()));
    if (!seed.is_valid()) throw nb::python_error();
    PyObject* const shot[] = {text.object.ptr(), seed.ptr(), name.ptr()};
    nb::object records = nb::steal(PyObject_VectorcallMethod(names[kNoiselessRecords], shot, 3, nullptr));
    if (!records.is_valid()) throw nb::python_error();
    if (records.is_none()) return seed.release().ptr();
    made.keep(args[0], names, records);
    return records.release().ptr();
}

// variable_is_set(name): whether the environment has a variable that is not empty, without what os.environ.get costs at its first use.
PyObject* variable_is_set(PyObject*, PyObject* const* args, Py_ssize_t count) {
    const char* const name = count == 1 && PyUnicode_Check(args[0]) ? PyUnicode_AsUTF8(args[0]) : nullptr;
    if (!name) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "variable_is_set(name)");
        return nullptr;
    }
    const char* const value = std::getenv(name);
    return PyBool_FromLong(value && *value);
}

// Without nanobind, whose first call in a process takes longer than these checks.
PyMethodDef program_methods[] = {
    {"program_state", (PyCFunction)(void (*)(void))guarded<program_state>, METH_FASTCALL, nullptr},
    {"variable_is_set", (PyCFunction)(void (*)(void))guarded<variable_is_set>, METH_FASTCALL, nullptr},
    {"program_shot", (PyCFunction)(void (*)(void))guarded<program_shot>, METH_FASTCALL, nullptr},
    {"program_records", (PyCFunction)(void (*)(void))guarded<program_records>, METH_FASTCALL, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

// _reduce_vector of tableau_optimized on `size` entries: each one outside [0, m) becomes a % m as
// Python computes it.
void reduce_entries(I64* a, size_t size, I64 m) {
    for (size_t i = 0; i < size; ++i)
        if (a[i] < 0 || a[i] >= m) a[i] = floor_mod(a[i], m);
}

void tableau_reduce(Matrix x, Matrix z, Vector ph, Matrix dx, Matrix dz, Vector dph, I64 d, I64 order) {
    if (d < 2 || order < 2) throw nb::value_error("bad dimension or phase order");
    reduce_entries(x.data(), x.size(), d);
    reduce_entries(z.data(), z.size(), d);
    reduce_entries(ph.data(), ph.size(), order);
    reduce_entries(dx.data(), dx.size(), d);
    reduce_entries(dz.data(), dz.size(), d);
    reduce_entries(dph.data(), dph.size(), order);
}

// The reference shot of Program._fused_reference on a tableau whose arrays _fast_params accepts:
// tableau.modulo(), tableau_run with room for `cap` measurements, tableau.modulo() again (the
// second one only when the run returns).  Returns (ops, values, deterministic, the program's qudit
// of each measurement, qudits[op] of each, the values mod q when the program's qudits are
// record_qudit, else None).  `getrandbits` as in tableau_run.
nb::object tableau_run_reference(Program program, ConstVector codes, Matrix x, Matrix z, Vector ph, Matrix dx,
                                 Matrix dz, Vector dph, I64 d, I64 order, I64 po, bool bits, I64 cap,
                                 ConstVector qudits, ConstVector record_qudit, nb::handle draw,
                                 nb::handle getrandbits) {
    if (d < 2 || order < 2 || cap < 0) throw nb::value_error("bad dimension, phase order or capacity");
    const size_t n = x.shape(0);
    const size_t blocks = x.shape(0) * x.shape(1);
    for (auto* a : {&x, &z, &dx, &dz})
        if (a->shape(0) * a->shape(1) != blocks) throw nb::value_error("the tableau blocks must be n x n");
    tableau_reduce(x, z, ph, dx, dz, dph, d, order);
    std::vector<I64> ops(static_cast<size_t>(cap)), values(static_cast<size_t>(cap)), xcount(n);
    std::unique_ptr<bool[]> det(new bool[static_cast<size_t>(cap) + 1]);
    const size_t shape_cap[1] = {static_cast<size_t>(cap)};
    const size_t shape_n[1] = {n};
    const I64 count = tableau_run(program, codes, x, z, ph, dx, dz, dph, d, order, po, bits,
                                  Vector(ops.data(), 1, shape_cap), Vector(values.data(), 1, shape_cap),
                                  BoolOut(det.get(), 1, shape_cap), Vector(xcount.data(), 1, shape_n), draw,
                                  getrandbits, nb::none());
    tableau_reduce(x, z, ph, dx, dz, dph, d, order);
    return reference_records(program, std::move(ops), std::move(values), det.get(), count, qudits, record_qudit, d);
}

// The records of a reference run as tableau_run_reference returns them: (ops, values,
// deterministic, the program's qudit of each measurement, qudits[op] of each, the values mod q
// when the program's qudits are record_qudit, else None).
nb::object reference_records(Program& program, std::vector<I64>&& ops, std::vector<I64>&& values, const bool* det,
                             I64 count, ConstVector& qudits, ConstVector& record_qudit, I64 d) {
    const size_t k = static_cast<size_t>(count);
    const I64 rows = static_cast<I64>(program.shape(0));
    const I64 nq = static_cast<I64>(qudits.shape(0));
    std::vector<I64> slots(k), qudit_of(k), reduced(k);
    std::vector<uint8_t> det_out(k);
    bool same = record_qudit.shape(0) == k;
    for (size_t i = 0; i < k; ++i) {
        const I64 op = ops[i];
        if (op < 0 || op >= rows || op >= nq) throw nb::value_error("measurement outside the program");
        slots[i] = program.data()[5 * op + 1];
        qudit_of[i] = qudits.data()[op];
        reduced[i] = floor_mod(values[i], d);
        det_out[i] = det[i];
        if (same && record_qudit.data()[i] != slots[i]) same = false;
    }
    ops.resize(k);
    values.resize(k);
    auto ints = [](std::vector<I64>&& v) { return numpy_array<I64>(std::move(v)); };
    nb::object det_array = numpy_bools(std::move(det_out));
    nb::object reference = nb::none();
    if (same) reference = ints(std::move(reduced));
    return nb::make_tuple(ints(std::move(ops)), ints(std::move(values)), det_array, ints(std::move(slots)),
                          ints(std::move(qudit_of)), reference);
}

template <class Shot>
void bind_shot(nb::class_<Shot>& cls) {
    cls.def("run", &shot_run<Shot>, "program"_a.noconvert(), "codes"_a.noconvert(), "ops"_a.noconvert(),
            "values"_a.noconvert(), "deterministic"_a.noconvert(), "draw"_a, "getrandbits"_a = nb::none(),
            "noise"_a = nb::none())
        .def("run_results", &shot_results<Shot>, "program"_a.noconvert(), "codes"_a.noconvert(), "draw"_a,
             "getrandbits"_a.none(), "cls"_a, "fast"_a, "measured"_a, "table"_a.none(), "results"_a, "capacity"_a,
             "groups"_a = nb::none(), "noise"_a = nb::none(),
             "run(...) and fill_results(...) on its records in one call: returns the flat list of results. "
             "getrandbits, where not None, is the bound getrandbits of the generator that draw(d) = "
             "choice(range(d)) reads, called as random.Random._randbelow calls it.")
        .def("store", &Shot::store, "x"_a.noconvert(), "z"_a.noconvert(), "ph"_a.noconvert(),
             "dx"_a.noconvert(), "dz"_a.noconvert(), "dph"_a.noconvert())
        .def_ro("count", &Shot::count)
        .def_prop_ro("num_qudits", [](const Shot& s) { return s.t.n; });
}

}  // namespace

void bind_tableau_run(nb::module_& m) {
    m.def("tableau_reduce", &tableau_reduce, "x"_a.noconvert(), "z"_a.noconvert(), "ph"_a.noconvert(),
          "dx"_a.noconvert(), "dz"_a.noconvert(), "dph"_a.noconvert(), "d"_a, "order"_a);
    m.def("tableau_run_reference", &tableau_run_reference, "program"_a.noconvert(), "codes"_a.noconvert(),
          "x"_a.noconvert(), "z"_a.noconvert(), "ph"_a.noconvert(), "dx"_a.noconvert(), "dz"_a.noconvert(),
          "dph"_a.noconvert(), "d"_a, "order"_a, "po"_a, "bits"_a, "cap"_a, "qudits"_a.noconvert(),
          "record_qudit"_a.noconvert(), "draw"_a, "getrandbits"_a = nb::none());
    m.def("tableau_run", &tableau_run, "program"_a.noconvert(), "codes"_a.noconvert(), "x"_a.noconvert(),
          "z"_a.noconvert(), "ph"_a.noconvert(), "dx"_a.noconvert(), "dz"_a.noconvert(), "dph"_a.noconvert(),
          "d"_a, "order"_a, "po"_a, "bits"_a, "ops"_a.noconvert(), "values"_a.noconvert(),
          "deterministic"_a.noconvert(), "xcount"_a.noconvert(), "draw"_a, "getrandbits"_a = nb::none(),
          "noise"_a = nb::none(),
          "Runs the compiled operations of sdim.tableau.tableau_runner (rows code, qudit, target, a, b) "
          "with the noise off, or with the errors that noise(row) draws, on the reduced int64 tableau arrays, in place, as TableauRunner.run_records "
          "does: on bit-packed rows when `bits` (d = 2), else on the arrays. Each measurement writes its "
          "operation, outcome and whether it was deterministic; a random one draws its outcome with "
          "draw(d). xcount gets the X counts of the stabilizers. Returns the number of measurements.");
    nb::class_<BitsShot> bits(m, "BitsShot",
                         "One noiseless d = 2 shot of TableauRunner on bit-packed rows: BitsShot(n) starts from "
                         "the |0...0> tableau of ExtendedTableau(n, 2), BitsShot(x, z, ph, dx, dz, dph) from those "
                         "arrays (read, not changed). run(...) runs the compiled operations as tableau_run does "
                         "with bits; store(...) writes the tableau after the operations run so far (reduced) "
                         "into six int64 arrays.");
    bits.def(nb::init<I64>(), "n"_a)
        .def(nb::init<Matrix, Matrix, Vector, Matrix, Matrix, Vector>(), "x"_a.noconvert(), "z"_a.noconvert(),
             "ph"_a.noconvert(), "dx"_a.noconvert(), "dz"_a.noconvert(), "dph"_a.noconvert())
        .def("run_reference", &BitsShot::run_reference, "program"_a.noconvert(), "codes"_a.noconvert(), "cap"_a,
             "qudits"_a.noconvert(), "record_qudit"_a.noconvert(), "draw"_a, "getrandbits"_a = nb::none());
    bind_shot(bits);
    nb::class_<DenseShot> dense(m, "DenseShot", "A noiseless shot on a private dense identity tableau.");
    dense.def(nb::init<I64, I64>(), "n"_a, "d"_a);
    bind_shot(dense);
    nb::class_<FlatOps>(m, "FlatOps", "The checked gates and measurements of a circuit's store, read in place.")
        .def("current", [](const FlatOps& f, nb::handle store) {
            check_store(store);
            return f.current(store.ptr());
        }, "store"_a)
        .def_ro("count", &FlatOps::count)
        .def_ro("measurements", &FlatOps::measurements)
        .def_ro("noise", &FlatOps::noise)
        .def_ro("num_qudits", &FlatOps::n)
        .def_ro("dimension", &FlatOps::d);
    nb::class_<FlatRecords>(m, "FlatRecords", "The records of one shot of FlatOps.")
        .def("row", &FlatRecords::row)
        .def_ro("work", &FlatRecords::work)
        .def("arrays", &FlatRecords::arrays)
        .def("reference", &FlatRecords::reference, "program"_a.noconvert(), "m"_a, "mx"_a, "reset"_a,
             "qudits"_a.noconvert(), "record_qudit"_a.noconvert())
        .def("results", &FlatRecords::results, "cls"_a, "fast"_a, "groups"_a, "defer"_a);
    nb::class_<CoreRecords>(m, "_CoreRecords", "The records of one shot of a circuit object, as FlatRecords gives them.")
        .def("row", [](const CoreRecords& r) { return r.folded ? row_of(*r.folded) : row_of(r.values); })
        .def("weyl_blocks", &weyl_blocks)
        .def("left_out", [](const CoreRecords& r) { return r.left_out; })
        .def("errors", [](const CoreRecords& r) {
            nb::list all;
            for (const CoreRecords::Error& e : r.errors) all.append(nb::make_tuple(e.gate, e.error.x[0], e.error.z[0], e.error.x[1], e.error.z[1]));
            return all;
        }, "(noise gate, x, z, x2, z2) for each error, X^x Z^z on its first qudit and its second.")
        .def("arrays", [](const CoreRecords& r) {
            auto [values, deterministic] = records_of(r);
            return nb::make_tuple(numpy_array<I64>(std::vector<I64>(*measured_of(r))), numpy_array<I64>(std::move(values)),
                                  numpy_bools(std::move(deterministic)));
        })
        .def("results", [](const CoreRecords& r, nb::handle cls, bool fast, nb::list groups, bool defer) {
            const auto qudits = measured_of(r);
            std::pair<std::vector<I64>, std::vector<std::uint8_t>> own;
            if (r.folded) own = records_of(r);
            const std::vector<I64>& values = r.folded ? own.first : r.values;
            return fill_impl(cls, fast, nb::handle(), nb::handle(), qudits->data(), values.data(), (r.folded ? own.second : r.deterministic).data(),
                             static_cast<I64>(values.size()), groups, defer);
        }, "cls"_a, "fast"_a, "groups"_a, "defer"_a);
    m.def("plain_copies", [](nb::handle cls, nb::dict registry, nb::handle expected) { return plain_copies(cls, registry, expected); }, "cls"_a, "registry"_a, "expected"_a,
          "attributes_are(expected), for a class that `registry`, copyreg.dispatch_table, does not hold and that has no "
          "__setstate__.");
    m.def("attributes_are", &attributes_are, "expected"_a, "Whether getattr(object, name) is value for each (object, name, value) of a tuple.");
    m.def("store_has_gate", [](nb::handle store, nb::bytes gates) -> nb::object {
        check_store(store);
        const int found = store_has_gate(store.ptr(), static_cast<const bool*>(gates.data()), static_cast<I64>(gates.size()));
        return found < 0 ? nb::none() : nb::object(nb::bool_(found == 1));
    }, "store"_a, "gates"_a.noconvert(), "Whether a store has a call of one of the gates, or None where its arrays do not hold every call.");
    m.def("flat_ops", [](nb::handle store, I64 n, I64 d, nb::handle needed, bool noiseless) {
        check_store(store);
        return flat_ops(store, n, d, needed, noiseless);
    }, "store"_a, "n"_a, "d"_a, "needed"_a, "noiseless"_a = false);
    m.def("flat_shot", &flat_shot<BitsShot>, "ops"_a, "shot"_a, "getrandbits"_a);
    m.def("flat_shot", &flat_shot<DenseShot>, "ops"_a, "shot"_a, "getrandbits"_a);
    m.def("flat_column_shot", &flat_column_shot, "ops"_a, "getrandbits"_a, "isa"_a = "", "pext"_a = true);
    m.def("flat_symbol_shot", &flat_symbol_shot, "ops"_a, "store"_a, "seed"_a, "isa"_a, "threads"_a, "kept"_a.none());
    m.def("flat_store_shot", &flat_store_shot, "store"_a, "derived"_a, "n"_a, "d"_a, "needed"_a, "noise_on"_a,
          "getrandbits"_a, "isa"_a);
    if (PyModule_AddFunctions(m.ptr(), program_methods) < 0) throw nb::python_error();
    nb::class_<PhaseLog>(m, "_PhaseLog", "What the phases of a noiseless shot went through, for shots with other random outcomes.")
        .def_prop_ro("bytes", &PhaseLog::bytes)
        .def_prop_ro("records", &PhaseLog::records)
        .def("fill", [](const PhaseLog& log, U64 seed, nb::ndarray<I64, nb::ndim<1>, nb::c_contig, nb::device::cpu> row) {
            if (static_cast<I64>(row.shape(0)) != log.records()) throw nb::value_error("the row has another number of records");
            const I64 q = log.dimension();
            for (size_t k = 0; k < row.shape(0); ++k)
                if (row.data()[k] < 0 || row.data()[k] >= q) throw nb::value_error("a record outside 0 .. q - 1");
            SymbolDraws draws(static_cast<std::uint32_t>(q), seed, 0);
            log.replay(row.data(), [&] { return static_cast<I64>(draws.next()); });
        }, "seed"_a, "row"_a.noconvert(), "Turns a row into the one with the same noise whose random records are the fills of shot 0 of the seed.");
    m.def("flat_store_log", &flat_store_log, "store"_a, "derived"_a, "n"_a, "d"_a, "needed"_a, "isa"_a, "most_bytes"_a);
    m.def("stock_getrandbits", [](nb::handle module, nb::handle local, nb::tuple random) { return stock_getrandbits(module, local, random); }, "module"_a, "local"_a, "random"_a);
    m.def("flat_replay", &flat_replay<BitsShot>, "records"_a, "shot"_a);
    m.def("flat_replay", &flat_replay<DenseShot>, "records"_a, "shot"_a);
    m.def("flat_replay", &core_replay<BitsShot>, "records"_a, "shot"_a);
    m.def("flat_replay", &core_replay<DenseShot>, "records"_a, "shot"_a);
    m.def("extend_results", &extend_results, "cls"_a, "results"_a, "qudits"_a.noconvert(), "rounds"_a.noconvert(),
          "deterministic"_a.noconvert(), "reference"_a.noconvert(), "records"_a.noconvert(), "dimension"_a,
          "Appends the results of the frame shots of Program.simulate to those of its reference shot, and returns whether it "
          "could.");
    m.def("fill_results", &fill_results, "cls"_a, "fast"_a, "measured"_a, "ops"_a.noconvert(),
          "values"_a.noconvert(), "deterministic"_a.noconvert(), "count"_a, "results"_a,
          "Program._run_tableau's results of one shot from run_records' arrays: appends "
          "[MeasurementResult(measured[op], deterministic, value)] to results[measured[op]] for each of the "
          "first `count` records and returns the flat list of results in qudit order.");
}

}  // namespace sdim_native
