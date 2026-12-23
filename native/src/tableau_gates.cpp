// The per-gate kernels of the prime-dimension tableau (sdim.tableau.tableau_optimized), in C++, so that
// ExtendedTableau needs no numba. Each does what the numba kernel of its name does, on the same arrays,
// to the same values. d is 2 or odd and below 2**31, so the order is below 2**32 only at d = 2 and every
// product of two reduced values is below 2**62.
#include "tableau_gates.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using i64 = std::int64_t;
using Matrix = nb::ndarray<i64, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Vector = nb::ndarray<i64, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Python's v % m for m > 0.
inline i64 canon(i64 v, i64 m) {
    if (v >= 0 && v < m) return v;
    const i64 r = v % m;
    return r < 0 ? r + m : r;
}

// a * b mod m for 0 <= a, b < m < 2**31, without a 64-bit division: see tableau_optimized._modq.
inline i64 mulmod(i64 a, i64 b, i64 m, double minv) {
    const i64 t = a * b;
    i64 r = t - static_cast<i64>(static_cast<double>(t) * minv) * m;
    if (r < 0) r += m;
    else if (r >= m) r -= m;
    return r;
}
inline i64 addmod(i64 a, i64 b, i64 m) {
    const i64 s = a + b;
    return s >= m ? s - m : s;
}
inline i64 submod(i64 a, i64 b, i64 m) {
    const i64 s = a - b;
    return s < 0 ? s + m : s;
}
inline i64 triangular_mod(i64 v, i64 m, double minv) {
    const i64 t = v * (v - 1) / 2;
    i64 r = t - static_cast<i64>(static_cast<double>(t) * minv) * m;
    if (r < 0) r += m;
    else if (r >= m) r -= m;
    return r;
}
inline i64 scaled_mod(i64 c, i64 po, i64 m) {
    while (c >= m) c -= m;
    c *= po;
    if (c >= m) c -= m;
    return c;
}
inline void reduce(i64* v, i64 n, i64 m) {
    for (i64 i = 0; i < n; ++i) v[i] = canon(v[i], m);
}

// A tableau's arrays: the X and Z blocks (qudits x generators) and phases of the stabilizers and of the
// destabilizers.
struct Tableau {
    i64 *x, *z, *ph, *dx, *dz, *dph;
    i64 nr, nc, d, order, po;
};

Tableau tableau_of(const Matrix& x, const Matrix& z, const Vector& ph, const Matrix& dx, const Matrix& dz,
                   const Vector& dph, i64 d, i64 order, i64 po) {
    const std::size_t nr = x.shape(0), nc = x.shape(1);
    for (const Matrix* m : {&z, &dx, &dz})
        if (m->shape(0) != nr || m->shape(1) != nc) throw nb::type_error("tableau arrays of different shapes");
    if (ph.shape(0) != nc || dph.shape(0) != nc) throw nb::type_error("tableau phases of the wrong length");
    if (d < 2 || d >= (i64{1} << 31) || (po != 1 && po != 2) || order != d * po)
        throw nb::type_error("not a dimension of the tableau kernels");
    return {x.data(), z.data(), ph.data(), dx.data(), dz.data(), dph.data(),
            static_cast<i64>(nr), static_cast<i64>(nc), d, order, po};
}

void hadamard_rows(i64* xr, i64* zr, i64* ph, const Tableau& t, bool inverse, double dinv) {
    const i64 n = t.nc, d = t.d, order = t.order, po = t.po;
    reduce(xr, n, d);
    reduce(zr, n, d);
    reduce(ph, n, order);
    for (i64 i = 0; i < n; ++i) {
        const i64 xv = xr[i], zv = zr[i];
        i64 nx, nz;
        if (inverse) {
            nx = zv;
            nz = xv != 0 ? d - xv : 0;
        } else {
            nx = zv != 0 ? d - zv : 0;
            nz = xv;
        }
        i64 p = ph[i] + po * mulmod(nx, nz, d, dinv);
        if (p >= order) p -= order;
        xr[i] = nx;
        zr[i] = nz;
        ph[i] = p;
    }
}

void phase_rows(i64* xr, i64* zr, i64* ph, const Tableau& t, bool inverse, double oinv) {
    const i64 n = t.nc, d = t.d, order = t.order;
    reduce(xr, n, d);
    reduce(zr, n, d);
    reduce(ph, n, order);
    for (i64 i = 0; i < n; ++i) {
        const i64 xv = xr[i];
        const i64 gain = t.po == 2 ? mulmod(xv, xv, order, oinv) : triangular_mod(xv, order, oinv);
        if (inverse) {
            ph[i] = submod(ph[i], gain, order);
            zr[i] = submod(zr[i], xv, d);
        } else {
            ph[i] = addmod(ph[i], gain, order);
            zr[i] = addmod(zr[i], xv, d);
        }
    }
}

void cnot_rows(i64* x, i64* z, i64 c, i64 target, i64 n, i64 d, bool inverse) {
    i64 *xc = x + c * n, *xt = x + target * n, *zc = z + c * n, *zt = z + target * n;
    reduce(xc, n, d);
    reduce(xt, n, d);
    reduce(zc, n, d);
    reduce(zt, n, d);
    if (inverse) {
        for (i64 i = 0; i < n; ++i) {
            xt[i] = submod(xt[i], xc[i], d);
            zc[i] = addmod(zc[i], zt[i], d);
        }
    } else {
        for (i64 i = 0; i < n; ++i) {
            xt[i] = addmod(xt[i], xc[i], d);
            zc[i] = submod(zc[i], zt[i], d);
        }
    }
}

void multiply_rows(i64* xr, i64* zr, i64 n, i64 scalar, i64 inverse, i64 d, double dinv) {
    reduce(xr, n, d);
    reduce(zr, n, d);
    for (i64 i = 0; i < n; ++i) {
        zr[i] = mulmod(zr[i], inverse, d, dinv);
        xr[i] = mulmod(xr[i], scalar, d, dinv);
    }
}

void pauli_rows(i64* xr, i64* zr, i64* ph, const Tableau& t, i64 a, i64 b, double dinv) {
    const i64 n = t.nc, d = t.d, order = t.order;
    reduce(xr, n, d);
    reduce(zr, n, d);
    reduce(ph, n, order);
    for (i64 i = 0; i < n; ++i) {
        const i64 s = submod(mulmod(b, xr[i], d, dinv), mulmod(a, zr[i], d, dinv), d);
        i64 p = ph[i] + t.po * s;
        if (p >= order) p -= order;
        ph[i] = p;
    }
}

enum Gate { kH, kHInv, kP, kPInv, kCnot, kCnotInv, kPauli, kMultiply };

// One gate on qudit q (the control of a CNOT). a and b are a CNOT's target and nothing, a Pauli's
// exponents, or a multiplication's scalar and its inverse.
void tableau_gate(int gate, const Matrix& x, const Matrix& z, const Vector& ph, const Matrix& dx, const Matrix& dz,
                  const Vector& dph, i64 q, i64 a, i64 b, i64 d, i64 order, i64 po) {
    const Tableau t = tableau_of(x, z, ph, dx, dz, dph, d, order, po);
    if (q < 0 || q >= t.nr || ((gate == kCnot || gate == kCnotInv) && (a < 0 || a >= t.nr)))
        throw nb::index_error("qudit out of range");
    if ((gate == kPauli || gate == kMultiply) && (a < 0 || a >= d || b < 0 || b >= d))
        throw nb::type_error("exponent out of range");
    const i64 at = q * t.nc;
    const double dinv = 1.0 / static_cast<double>(d), oinv = 1.0 / static_cast<double>(order);
    switch (gate) {
        case kH:
        case kHInv:
            hadamard_rows(t.x + at, t.z + at, t.ph, t, gate == kHInv, dinv);
            hadamard_rows(t.dx + at, t.dz + at, t.dph, t, gate == kHInv, dinv);
            break;
        case kP:
        case kPInv:
            phase_rows(t.x + at, t.z + at, t.ph, t, gate == kPInv, oinv);
            phase_rows(t.dx + at, t.dz + at, t.dph, t, gate == kPInv, oinv);
            break;
        case kCnot:
        case kCnotInv:
            cnot_rows(t.x, t.z, q, a, t.nc, d, gate == kCnotInv);
            cnot_rows(t.dx, t.dz, q, a, t.nc, d, gate == kCnotInv);
            reduce(t.ph, t.nc, order);
            reduce(t.dph, t.nc, order);
            break;
        case kPauli:
            pauli_rows(t.x + at, t.z + at, t.ph, t, a, b, dinv);
            pauli_rows(t.dx + at, t.dz + at, t.dph, t, a, b, dinv);
            break;
        case kMultiply:
            multiply_rows(t.x + at, t.z + at, t.nc, a, b, d, dinv);
            multiply_rows(t.dx + at, t.dz + at, t.nc, a, b, d, dinv);
            break;
        default:
            throw nb::value_error("unknown gate");
    }
}

i64 collapse_phase(i64 p, i64 phf, i64 fac, i64 dot, i64 xz, i64 order, i64 po, double oinv) {
    const i64 commute = mulmod(fac, dot, order, oinv) + mulmod(xz, triangular_mod(fac, order, oinv), order, oinv) * po;
    p = canon(p, order) + mulmod(phf, fac, order, oinv);
    p += scaled_mod(commute, po, order);
    while (p >= order) p -= order;
    return p;
}

// _random_measure_kernel: stabilizer f has X power 1 on qudit q.
void random_collapse(const Tableau& t, i64 q, i64 f) {
    const i64 nr = t.nr, nc = t.nc, d = t.d, order = t.order, po = t.po;
    const double dinv = 1.0 / static_cast<double>(d), oinv = 1.0 / static_cast<double>(order);
    std::vector<i64> xf(nr), zf(nr);
    i64 xz = 0;
    for (i64 r = 0; r < nr; ++r) {
        const i64 xv = canon(t.x[r * nc + f], d), zv = canon(t.z[r * nc + f], d);
        xf[r] = xv;
        zf[r] = zv;
        if (xv != 0 && zv != 0) xz = addmod(xz, mulmod(xv, zv, order, oinv), order);
    }
    const i64 phf = canon(t.ph[f], order);
    std::vector<i64> dcols, dfac, scols, sfac;
    for (i64 i = 0; i < nc; ++i) {
        if (i == f) continue;
        i64 v = canon(t.dx[q * nc + i], d);
        if (v != 0) {
            dcols.push_back(i);
            dfac.push_back(d - v);
        }
        v = canon(t.x[q * nc + i], d);
        if (v != 0) {
            scols.push_back(i);
            sfac.push_back(d - v);
        }
    }
    std::vector<i64> dsum(dcols.size(), 0), ssum(scols.size(), 0);
    auto add = [&](i64* x, i64* z, const std::vector<i64>& cols, const std::vector<i64>& facs, std::vector<i64>& sums,
                   i64 a, i64 b) {
        for (std::size_t k = 0; k < cols.size(); ++k) {
            const i64 i = cols[k];
            i64 vz = canon(z[i], d);
            if (a != 0) {
                sums[k] = addmod(sums[k], mulmod(vz, a, order, oinv), order);
                x[i] = addmod(canon(x[i], d), mulmod(a, facs[k], d, dinv), d);
            }
            if (b != 0) vz = addmod(vz, mulmod(b, facs[k], d, dinv), d);
            z[i] = vz;
        }
    };
    for (i64 r = 0; r < nr; ++r) {
        const i64 a = xf[r], b = zf[r];
        if (a == 0 && b == 0) continue;
        add(t.dx + r * nc, t.dz + r * nc, dcols, dfac, dsum, a, b);
        add(t.x + r * nc, t.z + r * nc, scols, sfac, ssum, a, b);
    }
    for (std::size_t k = 0; k < dcols.size(); ++k)
        t.dph[dcols[k]] = collapse_phase(t.dph[dcols[k]], phf, dfac[k], dsum[k], xz, order, po, oinv);
    for (std::size_t k = 0; k < scols.size(); ++k)
        t.ph[scols[k]] = collapse_phase(t.ph[scols[k]], phf, sfac[k], ssum[k], xz, order, po, oinv);
    for (i64 r = 0; r < nr; ++r) {
        t.dx[r * nc + f] = xf[r];
        t.dz[r * nc + f] = zf[r];
        t.x[r * nc + f] = 0;
        t.z[r * nc + f] = 0;
    }
    t.z[q * nc + f] = 1;
    t.dph[f] = phf;
}

// _det_measure_kernel.
i64 det_phase(const Tableau& t, i64 q) {
    const i64 nr = t.nr, nc = t.nc, d = t.d, order = t.order, po = t.po;
    const double oinv = 1.0 / static_cast<double>(order);
    std::vector<i64> cols, facs;
    for (i64 i = 0; i < nc; ++i) {
        const i64 v = canon(t.dx[q * nc + i], d);
        if (v != 0) {
            cols.push_back(i);
            facs.push_back(v);
        }
    }
    const std::size_t k = cols.size();
    std::vector<i64> commute(k, 0), xz(k, 0);
    for (i64 r = 0; r < nr; ++r) {
        i64 prefix = 0;
        for (std::size_t j = 0; j < k; ++j) {
            const i64 xv = canon(t.x[r * nc + cols[j]], d), zv = canon(t.z[r * nc + cols[j]], d);
            if (xv != 0) {
                if (prefix != 0) commute[j] = addmod(commute[j], mulmod(prefix, xv, order, oinv), order);
                if (zv != 0) xz[j] = addmod(xz[j], mulmod(xv, zv, order, oinv), order);
            }
            if (zv != 0) prefix = addmod(prefix, mulmod(zv, facs[j], order, oinv), order);
        }
    }
    i64 phase = 0;
    for (std::size_t j = 0; j < k; ++j) {
        const i64 fac = facs[j];
        const i64 c = mulmod(fac, commute[j], order, oinv)
                      + mulmod(xz[j], triangular_mod(fac, order, oinv), order, oinv) * po;
        phase += mulmod(fac, canon(t.ph[cols[j]], order), order, oinv);
        phase += scaled_mod(c, po, order);
        while (phase >= order) phase -= order;
    }
    return phase;
}

// The first stabilizer with a non-zero X power on qudit q and that power, or (-1, phase) for a
// deterministic measurement, phase being that of the product of stabilizers that equals Z_q.
nb::tuple tableau_first_x(const Matrix& x, const Matrix& z, const Vector& ph, const Matrix& dx, const Matrix& dz,
                          const Vector& dph, i64 q, i64 d, i64 order, i64 po) {
    const Tableau t = tableau_of(x, z, ph, dx, dz, dph, d, order, po);
    if (q < 0 || q >= t.nr) throw nb::index_error("qudit out of range");
    for (i64 i = 0; i < t.nc; ++i) {
        const i64 v = canon(t.x[q * t.nc + i], d);
        if (v != 0) return nb::make_tuple(i, v);
    }
    return nb::make_tuple(-1, det_phase(t, q));
}

// The tableau of a random measurement of qudit q: stabilizer f, raised to the power e so that its X
// power on q is 1, collapses the others onto Z_q.  The caller sets phase f from the outcome.
void tableau_collapse(const Matrix& x, const Matrix& z, const Vector& ph, const Matrix& dx, const Matrix& dz,
                      const Vector& dph, i64 q, i64 f, i64 e, i64 d, i64 order, i64 po) {
    const Tableau t = tableau_of(x, z, ph, dx, dz, dph, d, order, po);
    if (q < 0 || q >= t.nr || f < 0 || f >= t.nc) throw nb::index_error("qudit out of range");
    if (e < 1 || e >= d) throw nb::type_error("exponent out of range");
    const double dinv = 1.0 / static_cast<double>(d), oinv = 1.0 / static_cast<double>(order);
    if (e != 1) {
        // _exponentiate_kernel
        i64 xz = 0;
        for (i64 r = 0; r < t.nr; ++r) {
            const i64 at = r * t.nc + f;
            const i64 xv = canon(t.x[at], d), zv = canon(t.z[at], d);
            if (xv != 0 && zv != 0) xz = addmod(xz, mulmod(xv, zv, order, oinv), order);
            t.x[at] = mulmod(xv, e, d, dinv);
            t.z[at] = mulmod(zv, e, d, dinv);
        }
        const i64 gain = mulmod(xz, triangular_mod(e, order, oinv), order, oinv) * po;
        i64 p = mulmod(canon(t.ph[f], order), e, order, oinv) + gain;
        while (p >= order) p -= order;
        t.ph[f] = p;
    }
    random_collapse(t, q, f);
}

}  // namespace

void bind_tableau_gates(nb::module_& m) {
    m.def("tableau_gate", &tableau_gate, "gate"_a, "x"_a.noconvert(), "z"_a.noconvert(), "ph"_a.noconvert(),
          "dx"_a.noconvert(), "dz"_a.noconvert(), "dph"_a.noconvert(), "q"_a, "a"_a, "b"_a, "d"_a, "order"_a, "po"_a);
    m.def("tableau_first_x", &tableau_first_x, "x"_a.noconvert(), "z"_a.noconvert(), "ph"_a.noconvert(),
          "dx"_a.noconvert(), "dz"_a.noconvert(), "dph"_a.noconvert(), "q"_a, "d"_a, "order"_a, "po"_a);
    m.def("tableau_collapse", &tableau_collapse, "x"_a.noconvert(), "z"_a.noconvert(), "ph"_a.noconvert(),
          "dx"_a.noconvert(), "dz"_a.noconvert(), "dph"_a.noconvert(), "q"_a, "f"_a, "e"_a, "d"_a, "order"_a, "po"_a);
}

}  // namespace sdim_native
