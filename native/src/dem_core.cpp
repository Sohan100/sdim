// The array passes of sdim.dem._compile after Program._build_ir: the frame checks and MUL factors
// (dem_prep), the record rows of the detectors and observables (dem_incidence), and the unit-fault
// probes with their responses from the backward sweep of sdim.dem._backward_kernel (dem_responses).
// Integer arithmetic only, mod q < 2**31, so every product fits in int64 as in the numba kernel.
// An error is returned as a tuple that sdim.dem turns into the message it always raised, and
// anything these passes do not cover returns None, so the Python code does the work (and raises).
#include "compile.hpp"
#include "numpy_out.hpp"
#include "dem_parts.hpp"
#include "scratch_lease.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using OutArray = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;

constexpr int64_t kM = 14, kMX = 15, kReset = 16, kMul = 22;

nb::object to_numpy(std::vector<int64_t>&& values) {
    return numpy_array<int64_t>(std::move(values));
}

bool frame_gate(int64_t g) { return (g >= 5 && g <= 16) || g == kMul; }
bool two_qudit_gate(int64_t g) { return g >= 9 && g <= 13; }

// a^-1 mod q for 0 <= a < q, or -1 when gcd(a, q) != 1.
int64_t inverse_mod(int64_t a, int64_t d) {
    int64_t r0 = d, r1 = a, s0 = 0, s1 = 1;
    while (r1 != 0) {
        const int64_t q = r0 / r1;
        int64_t t = r0 - q * r1;
        r0 = r1;
        r1 = t;
        t = s0 - q * s1;
        s0 = s1;
        s1 = t;
    }
    if (r0 != 1) return -1;
    return ((s0 % d) + d) % d;
}

// What _compile computes from the IR before _detector_coefficients: (qb, mul_a, mul_inv, rec_of_op,
// n_recs, error), error being None, ("index", qudit) or ("twice", op, gate id, qudit) as
// _frame_qudits raises them.  None when a MUL factor has no inverse (Python's pow raises).
}  // namespace

bool dem_prep_core(I64Span gid, I64Span qa, I64Span qb, I64Span scalar, int64_t n_qudits, int64_t d, DemPrep& out) {
    const size_t n = gid.n;
    if (d < 2 || d >= (int64_t(1) << 31) || qa.n != n || qb.n != n || scalar.n != n) return false;
    const int64_t* g = gid.p;
    const int64_t* a = qa.p;
    const int64_t* b = qb.p;
    const int64_t* s = scalar.p;
    std::vector<int64_t>& mul_a = out.mul_a;
    std::vector<int64_t>& mul_inv = out.mul_inv;
    std::vector<int64_t>& rec_of_op = out.rec_of_op;
    std::vector<int64_t>& qb2 = out.qb;
    mul_a.assign(n, 1);
    mul_inv.assign(n, 1);
    rec_of_op.assign(n, -1);
    qb2.assign(b, b + n);
    int64_t n_recs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (g[i] == kMul) {
            const int64_t f = ((s[i] % d) + d) % d;
            const int64_t inv = inverse_mod(f, d);
            if (inv < 0) return false;
            mul_a[i] = f;
            mul_inv[i] = inv;
        }
        if (g[i] == kM || g[i] == kMX) rec_of_op[i] = n_recs++;
    }
    // _frame_qudits: the range check first, over every frame op, two-qudit target and Pauli.
    bool any = false;
    int64_t lo = 0, hi = 0;
    auto see = [&](int64_t q) {
        if (!any) {
            lo = hi = q;
            any = true;
        } else {
            lo = std::min(lo, q);
            hi = std::max(hi, q);
        }
    };
    int64_t same = -1;
    for (size_t i = 0; i < n; ++i) {
        const bool frame = frame_gate(g[i]);
        const bool two = frame && two_qudit_gate(g[i]) && b[i] != -1;
        if (frame) {
            see(a[i]);
            if (two) {
                see(b[i]);
                if (same < 0 && a[i] == b[i]) same = static_cast<int64_t>(i);
            } else {
                qb2[i] = -1;
            }
        } else if (g[i] >= 1 && g[i] <= 4) {
            see(a[i]);
        }
    }
    out.n_recs = n_recs;
    out.error = 0;
    if (any && (lo < 0 || hi >= n_qudits)) {
        out.error = 1;
        out.e1 = lo < 0 ? lo : hi;
    } else if (same >= 0) {
        out.error = 2;
        out.e1 = same;
        out.e2 = g[same];
        out.e3 = a[same];
    }
    return true;
}

nb::object dem_prep(ConstInt64Vector gid, ConstInt64Vector qa, ConstInt64Vector qb, ConstInt64Vector scalar,
                    int64_t n_qudits, int64_t d) {
    DemPrep p;
    if (!dem_prep_core(span(gid), span(qa), span(qb), span(scalar), n_qudits, d, p)) return nb::none();
    nb::object error = nb::none();
    if (p.error == 1)
        error = nb::make_tuple("index", p.e1);
    else if (p.error == 2)
        error = nb::make_tuple("twice", p.e1, p.e2, p.e3);
    return nb::make_tuple(to_numpy(std::move(p.qb)), to_numpy(std::move(p.mul_a)), to_numpy(std::move(p.mul_inv)),
                          to_numpy(std::move(p.rec_of_op)), p.n_recs, error);
}

namespace {

// The record rows (rptr, rtgt, rcoef) of _compile from the coefficient dicts of the detectors and
// then the observables, or None for anything but int records in [0, n_recs) and values in [0, q).
nb::object dem_incidence(nb::handle targets, int64_t n_recs, int64_t d) {
    PyObject* list = targets.ptr();
    if (!PyList_CheckExact(list) || n_recs < 0 || d < 2 || d >= (int64_t(1) << 31)) return nb::none();
    const Py_ssize_t n_targets = PyList_GET_SIZE(list);
    std::vector<int64_t> rec, tgt, coef;
    for (Py_ssize_t t = 0; t < n_targets; ++t) {
        PyObject* dict = PyList_GET_ITEM(list, t);
        if (!PyDict_CheckExact(dict)) return nb::none();
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(dict, &pos, &key, &value)) {
            if (!PyLong_CheckExact(key) || !PyLong_CheckExact(value)) return nb::none();
            int overflow = 0;
            const long long r = PyLong_AsLongLongAndOverflow(key, &overflow);
            if (overflow) return nb::none();
            const long long c = PyLong_AsLongLongAndOverflow(value, &overflow);
            if (overflow) return nb::none();
            if (r < 0 || r >= n_recs || c < 0 || c >= d) return nb::none();
            rec.push_back(r);
            tgt.push_back(t);
            coef.push_back(c);
        }
    }
    // A stable sort by record: within a record, the order above.
    std::vector<int64_t> rptr(static_cast<size_t>(n_recs) + 1, 0);
    for (int64_t r : rec) ++rptr[static_cast<size_t>(r) + 1];
    for (size_t r = 0; r < static_cast<size_t>(n_recs); ++r) rptr[r + 1] += rptr[r];
    std::vector<int64_t> fill(rptr.begin(), rptr.end() - 1), rtgt(rec.size()), rcoef(rec.size());
    for (size_t k = 0; k < rec.size(); ++k) {
        const int64_t at = fill[static_cast<size_t>(rec[k])]++;
        rtgt[static_cast<size_t>(at)] = tgt[k];
        rcoef[static_cast<size_t>(at)] = coef[k];
    }
    return nb::make_tuple(to_numpy(std::move(rptr)), to_numpy(std::move(rtgt)), to_numpy(std::move(rcoef)));
}

// A multiple of a set of targets. Set 0 is empty.
struct Reached {
    uint32_t set = 0, scale = 1;
};

// The working vectors of dem_responses_core (see scratch_lease.hpp).
struct ResponseScratch {
    std::vector<int64_t> order, random;
    std::vector<size_t> ends, new_ends;
    std::vector<uint32_t> targets, coefs, new_targets, new_coefs, moved;
    std::vector<Reached> maps, probes;

    void trim() {
        trim_vectors(kScratchBound, order, random, ends, new_ends, targets, coefs, new_targets, new_coefs, moved, maps,
                     probes);
    }
};

// Codes with one or two consecutive X,Z pairs in qudit order. Check the
// actual table, since direct callers can use other layouts. One word covers
// all standard codes. Any remaining codes use the general probe loop.
struct ProbePairs {
    uint64_t bits = 0;

    ProbePairs(I64Span count, I64Span second, I64Span kind) {
        for (size_t c = 0; c < count.n && c < 64; ++c) {
            if (count.p[c] != 2 && count.p[c] != 4) continue;
            const size_t n = static_cast<size_t>(count.p[c]);
            size_t k = 0;
            while (k < n && (second.p[4 * c + k] != 0) == (k >= 2) && kind.p[4 * c + k] == int64_t(k & 1)) ++k;
            if (k == n) bits |= uint64_t{1} << c;
        }
    }

    bool has(int64_t c) const { return static_cast<uint64_t>(c) < 64 && ((bits >> c) & 1); }
};

// The probes of the noise gates: gate i has the probes start[i] .. start[i + 1] - 1, at the state after gate op[i], each of the
// X or Z (kind) of its first or second qudit. `order` has the gates by op, or is null for gates already in order.
struct NoiseProbes {
    const int64_t *op, *codes, *q0, *q1, *start, *second, *kind, *order;
    size_t n;
    ProbePairs pairs;
};

// sdim.dem._backward_kernel: the response of every noise probe, (ptr, tgt, val) in probe order, and the targets that are random
// without noise.
//
// A set never changes once it is made, so the X and Z of the qudits and the probes share the sets, each with a factor. H, SWAP
// and MUL move or scale them and copy nothing. Set 1 + r has the targets of record r.
template <bool kTwo>    // q = 2, where every factor and coefficient is 1
class BackwardSweep {
public:
    BackwardSweep(ResponseScratch& scratch, int64_t d, int64_t n_qudits, size_t n_probes)
        : s_(scratch), d_(static_cast<uint64_t>(d)), ends_(scratch.ends), targets_(scratch.targets), coefs_(scratch.coefs) {
        s_.maps.assign(2 * static_cast<size_t>(n_qudits), Reached{});
        s_.probes.assign(n_probes, Reached{});
        s_.random.clear();
    }

    void read_records(const int64_t* rptr, size_t n_records, const int64_t* rtgt, const int64_t* rcoef) {
        records_ = n_records;
        ends_.assign(2, 0);
        const auto size = static_cast<size_t>(rptr[n_records] - rptr[0]);
        targets_.resize(std::max({size_t{1024}, 2 * size, targets_.capacity()}));
        // At q = 2 every retained coefficient is 1. Store just the targets and fill
        // the public coefficient column once, after finding the output lengths.
        if (!kTwo) coefs_.resize(targets_.size());
        size_t k = 0;
        for (size_t r = 0; r < n_records; ++r) {
            for (int64_t i = rptr[r]; i < rptr[r + 1]; ++i) {
                targets_[k] = static_cast<uint32_t>(rtgt[i]);
                if (!kTwo) coefs_[k] = static_cast<uint32_t>(rcoef[i]);
                k += rcoef[i] != 0;
            }
            ends_.push_back(k);
        }
    }

    void run(const int64_t* gid, const int64_t* qa, const int64_t* qb, const int64_t* mul_a, const int64_t* mul_inv,
             const int64_t* rec_of_op, int64_t n_ops, const NoiseProbes& noise) {
        Reached* maps = s_.maps.data();
        size_t left = noise.n;
        for (int64_t op = n_ops - 1;; --op) {
            for (; left; --left) {
                const int64_t i = noise.order ? noise.order[left - 1] : static_cast<int64_t>(left - 1);
                if (noise.op[i] < op) break;
                const int64_t n = noise.start[i + 1] - noise.start[i];
                if (!n) continue;
                Reached* to = s_.probes.data() + noise.start[i];
                if (noise.pairs.has(noise.codes[i])) {
                    std::copy_n(maps + 2 * noise.q0[i], 2, to);
                    if (n == 4) std::copy_n(maps + 2 * noise.q1[i], 2, to + 2);
                } else {
                    const int64_t *second = noise.second + 4 * noise.codes[i], *kind = noise.kind + 4 * noise.codes[i];
                    const int64_t qudits[2] = {noise.q0[i], noise.q1[i]};
                    for (int64_t k = 0; k < n; ++k) to[k] = maps[2 * qudits[second[k] != 0] + kind[k]];
                }
            }
            if (op < 0) break;
            const int64_t g = gid[op];
            if (g >= 9 && g <= 13) {
                if (qb[op] < 0) continue;
                Reached *a = maps + 2 * qa[op], *b = maps + 2 * qb[op];
                switch (g) {
                    case 9: add(a[0], b[0], false), add(b[1], a[1], true); break;
                    case 10: add(a[0], b[0], true), add(b[1], a[1], false); break;
                    case 11: add(a[0], b[1], false), add(b[0], a[1], false); break;
                    case 12: add(a[0], b[1], true), add(b[0], a[1], true); break;
                    default: std::swap(a[0], b[0]), std::swap(a[1], b[1]); break;
                }
            } else if ((g >= 5 && g <= 8) || g == kMul || (g >= 14 && g <= 16)) {
                Reached *a = maps + 2 * qa[op], &x = a[0], &z = a[1];
                switch (g) {
                    case 5: std::swap(x, z), negate(z); break;
                    case 6: std::swap(x, z), negate(x); break;
                    case 7: add(x, z, false); break;
                    case 8: add(x, z, true); break;
                    case kMul:
                        x.scale = static_cast<uint32_t>(x.scale * static_cast<uint64_t>(mul_a[op]) % d_);
                        z.scale = static_cast<uint32_t>(z.scale * static_cast<uint64_t>(mul_inv[op]) % d_);
                        break;
                    case kReset: random(z), x = z = {}; break;
                    case kM: random(z), z = {}, add(x, {static_cast<uint32_t>(1 + rec_of_op[op]), 1}, false); break;
                    default: random(x), x = {}, add(z, {static_cast<uint32_t>(1 + rec_of_op[op]), 1}, false); break;
                }
            }
        }
        for (size_t m = 1; m < s_.maps.size(); m += 2) random(maps[m]);
    }

    void write(std::vector<int64_t>& ptr, std::vector<int64_t>& tgt, std::vector<int64_t>& val) const {
        const size_t n = s_.probes.size();
        ptr.resize(n + 1);
        ptr[0] = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t set = s_.probes[i].set;
            ptr[i + 1] = ptr[i] + static_cast<int64_t>(ends_[set + 1] - ends_[set]);
        }
        tgt.resize(static_cast<size_t>(ptr[n]));
        if (kTwo) val.assign(tgt.size(), 1);
        else val.resize(tgt.size());
        int64_t *t = tgt.data(), *y = val.data();
        for (const Reached& r : s_.probes) {
            for (size_t i = ends_[r.set]; i < ends_[r.set + 1]; ++i) {
                *t++ = targets_[i];
                if (!kTwo) *y++ = static_cast<int64_t>(scaled(coefs_[i], r.scale));
            }
        }
    }

private:
    // The Z of a qudit is random when the qudit starts, is reset or is measured, and so is its X when that is measured.
    void random(const Reached& r) {
        for (size_t i = ends_[r.set]; i < ends_[r.set + 1]; ++i) s_.random.push_back(targets_[i]);
    }

    void negate(Reached& r) const {
        if (!kTwo) r.scale = static_cast<uint32_t>(d_ - r.scale);   // a scale is never 0
    }

    // Only nonzero coefficients are stored. The scales +1 and -1 cover all
    // invertible factors at q = 3 and the common signs of Clifford gates.
    uint64_t scaled(uint32_t v, uint32_t factor) const {
        if (factor == 1) return v;
        if (factor == d_ - 1) return d_ - v;
        return uint64_t{factor} * v % d_;
    }

    // a += b, or a -= b.
    void add(Reached& a, Reached b, bool minus) {
        if (ends_[b.set] == ends_[b.set + 1]) return;
        if (minus) negate(b);
        if (!a.set) {
            a = b;
            return;
        }
        if (a.set == b.set) {
            const uint64_t both = kTwo ? 0 : (uint64_t{a.scale} + b.scale) % d_;
            if (both == 0) {
                a = {};
                return;
            }
            // The multiple of a set can be 0 in part when q is not a prime, and is made below.
            if (std::gcd(both, d_) == 1) {
                a.scale = static_cast<uint32_t>(both);
                return;
            }
        }
        const size_t need = ends_[a.set + 1] - ends_[a.set] + ends_[b.set + 1] - ends_[b.set];
        if (ends_.back() + need > targets_.size()) collect(b, need);
        const size_t old = ends_.back(), i1 = ends_[a.set + 1], j1 = ends_[b.set + 1];
        size_t i = ends_[a.set], j = ends_[b.set], k = old;
        uint32_t* t = targets_.data();
        if (kTwo) {
            while (i < i1 && j < j1) {
                const uint32_t u = t[i], v = t[j];
                t[k] = std::min(u, v);
                k += u != v;
                i += u <= v;
                j += v <= u;
            }
            while (i < i1) t[k++] = t[i++];
            while (j < j1) t[k++] = t[j++];
        } else {
            uint32_t* c = coefs_.data();
            while (i < i1 || j < j1) {
                const uint64_t u = i < i1 ? t[i] : ~uint64_t{0}, v = j < j1 ? t[j] : ~uint64_t{0};
                uint64_t value = 0;
                if (u <= v) value += scaled(c[i++], a.scale);
                if (v <= u) value += scaled(c[j++], b.scale);
                value -= value >= d_ ? d_ : 0;
                t[k] = static_cast<uint32_t>(std::min(u, v));
                c[k] = static_cast<uint32_t>(value);
                k += value != 0;
            }
        }
        if (k == old) {
            a = {};
            return;
        }
        ends_.push_back(k);
        a = {static_cast<uint32_t>(ends_.size() - 2), 1};
    }

    // Leaves out the sets that neither a qudit, a probe nor `b` holds, and makes room for as much again and for `need` more.
    void collect(Reached& b, size_t need) {
        std::vector<uint32_t>& moved = s_.moved;
        moved.assign(ends_.size() - 1, 0);
        const auto hold = [&](const Reached& r) { moved[r.set] = 1; };
        for (size_t r = 0; r <= records_; ++r) moved[r] = 1;
        for (const Reached& r : s_.maps) hold(r);
        for (const Reached& r : s_.probes) hold(r);
        hold(b);
        size_t live = 0;
        for (size_t i = 0; i < moved.size(); ++i) live += moved[i] ? ends_[i + 1] - ends_[i] : 0;
        s_.new_targets.resize(std::max(2 * (live + need), s_.new_targets.capacity()));
        if (!kTwo) s_.new_coefs.resize(s_.new_targets.size());
        s_.new_ends.assign(1, 0);
        for (size_t i = 0; i < moved.size(); ++i) {
            if (!moved[i]) continue;
            const size_t from = ends_[i], to = s_.new_ends.back(), n = ends_[i + 1] - from;
            std::copy_n(targets_.data() + from, n, s_.new_targets.data() + to);
            if (!kTwo) std::copy_n(coefs_.data() + from, n, s_.new_coefs.data() + to);
            moved[i] = static_cast<uint32_t>(s_.new_ends.size() - 1);
            s_.new_ends.push_back(to + n);
        }
        targets_.swap(s_.new_targets);
        if (!kTwo) coefs_.swap(s_.new_coefs);
        ends_.swap(s_.new_ends);
        for (Reached& r : s_.maps) r.set = moved[r.set];
        for (Reached& r : s_.probes) r.set = moved[r.set];
        b.set = moved[b.set];
    }

    ResponseScratch& s_;
    uint64_t d_;
    size_t records_ = 0;
    std::vector<size_t>& ends_;         // set i has the entries ends[i] .. ends[i + 1] - 1
    std::vector<uint32_t>&targets_, &coefs_;
};

// What BackwardSweep and the probe loop read without a check, as dem_prep and dem_incidence make
// it: the qudits of the frame gates below n_qudits, a record for each M and M_X, the record rows
// (rptr increasing from >= 0 to at most len(rtgt), rcoef in [0, q), rtgt in 32 bits), the factors of MUL in [0, q),
// and the probe tables (counts 0 .. 4, kinds 0 or 1).
bool responses_args_ok(I64Span gid, I64Span qa, I64Span qb, I64Span mul_a, I64Span mul_inv, I64Span rec_of_op,
                       I64Span rptr, I64Span rtgt, I64Span rcoef, I64Span probe_count, I64Span probe_kind_table,
                       int64_t d, int64_t n_qudits) {
    for (size_t i = 0; i < gid.n; ++i) {
        const int64_t g = gid.p[i];
        const bool a_in = qa.p[i] >= 0 && qa.p[i] < n_qudits;
        if (two_qudit_gate(g)) {
            if (qb.p[i] >= 0 && (!a_in || qb.p[i] >= n_qudits)) return false;
        } else if (frame_gate(g) && g != kM && g != kMX && g != kReset && !a_in) {
            // (M, M_X and RESET are probes: their qudits are checked below, an error ("index", q).)
            return false;
        }
        if ((g == kM || g == kMX) && rec_of_op.p[i] < 0) return false;
        if (g == kMul && (mul_a.p[i] < 0 || mul_a.p[i] >= d || mul_inv.p[i] < 0 || mul_inv.p[i] >= d)) return false;
    }
    if (rptr.p[0] < 0 || rptr.p[rptr.n - 1] > static_cast<int64_t>(rtgt.n)) return false;
    for (size_t r = 1; r < rptr.n; ++r)
        if (rptr.p[r] < rptr.p[r - 1]) return false;
    for (size_t k = 0; k < rcoef.n; ++k)
        if (rcoef.p[k] < 0 || rcoef.p[k] >= d || rtgt.p[k] < 0 || rtgt.p[k] > UINT32_MAX) return false;
    for (size_t c = 0; c < probe_count.n; ++c) {
        const int64_t n = probe_count.p[c];
        if (n < 0 || n > 4) return false;
        for (int64_t k = 0; k < n; ++k)
            if (probe_kind_table.p[4 * c + k] != 0 && probe_kind_table.p[4 * c + k] != 1) return false;
    }
    return true;
}

// The rest of _compile on the backward path: the noise and determinism probes, their checks and
// responses.  Returns (probe_start, ptr, tgt, val) of the noise probes, or ("index", qudit),
// ("twice", gate) or ("random", targets) for the errors _compile raises, or None.
}  // namespace

int dem_responses_core(I64Span gid, I64Span qa, I64Span qb, I64Span mul_a, I64Span mul_inv, I64Span rec_of_op,
                       I64Span rptr, I64Span rtgt, I64Span rcoef, I64Span codes, I64Span q0, I64Span q1,
                       I64Span gate_op, I64Span probe_count, I64Span probe_qudit_table, I64Span probe_kind_table,
                       I64Span code_two_qudit, int64_t d, int64_t n_qudits, DemResponses& result) {
    const int64_t n_ops = static_cast<int64_t>(gid.n);
    const size_t n_gates = codes.n;
    const int64_t n_codes = static_cast<int64_t>(probe_count.n);
    if (d < 2 || d >= (int64_t(1) << 31) || n_qudits < 0 || qa.n != gid.n || qb.n != gid.n || mul_a.n != gid.n ||
        mul_inv.n != gid.n || rec_of_op.n != gid.n || rptr.n < 1 || rtgt.n != rcoef.n || q0.n != n_gates ||
        q1.n != n_gates || gate_op.n != n_gates || probe_qudit_table.n != 4 * probe_count.n ||
        probe_kind_table.n != 4 * probe_count.n || code_two_qudit.n != probe_count.n)
        return -1;
    // Set zero, one set per record and at most two additional sets per gate.
    // Reached::set and the next offset in ends_ must both fit in uint32_t.
    if (rptr.n > UINT32_MAX || gid.n > (UINT32_MAX - rptr.n) / 2) return -1;
    if (!responses_args_ok(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, probe_count, probe_kind_table, d,
                           n_qudits))
        return -1;
    const int64_t* g = gid.p;
    const int64_t* c = codes.p;
    std::vector<int64_t>& probe_start = result.probe_start;
    probe_start.assign(n_gates + 1, 0);
    for (size_t i = 0; i < n_gates; ++i) {
        if (c[i] < 0 || c[i] >= n_codes) return -1;
        probe_start[i + 1] = probe_start[i] + probe_count.p[c[i]];
    }
    const int64_t n_noise = probe_start[n_gates];
    // The qudits of all probes: those of the noise gates that a probe acts on, and those of M, M_X and RESET.
    int64_t lo = 0, hi = -1;
    const auto see = [&](int64_t q) { lo = std::min(lo, q), hi = std::max(hi, q); };
    const ProbePairs pairs(probe_count, probe_qudit_table, probe_kind_table);
    bool sorted = true;
    for (size_t i = 0; i < n_gates; ++i) {
        const int64_t n = probe_count.p[c[i]];
        if (pairs.has(c[i])) {
            see(q0.p[i]);
            if (n == 4) see(q1.p[i]);
        } else {
            for (int64_t k = 0; k < n; ++k) see(probe_qudit_table.p[4 * c[i] + k] == 0 ? q0.p[i] : q1.p[i]);
        }
        sorted = sorted && (i == 0 || gate_op.p[i - 1] <= gate_op.p[i]);
    }
    for (int64_t i = 0; i < n_ops; ++i)
        if (g[i] == kM || g[i] == kMX || g[i] == kReset) see(qa.p[i]);
    if (lo < 0 || hi >= n_qudits) {
        result.error = nb::make_tuple("index", lo < 0 ? lo : hi);
        return 1;
    }
    for (size_t i = 0; i < n_gates; ++i)
        if (code_two_qudit.p[c[i]] && q0.p[i] == q1.p[i]) {
            result.error = nb::make_tuple("twice", static_cast<int64_t>(i));
            return 1;
        }
    for (size_t i = 0; i < n_gates; ++i)
        if (probe_count.p[c[i]] && (gate_op.p[i] < -1 || gate_op.p[i] >= n_ops)) return -1;
    for (int64_t i = 0; i < n_ops; ++i) {
        const int64_t r = rec_of_op.p[i];
        if (r >= 0 && static_cast<uint64_t>(r) >= rptr.n - 1) return -1;
    }
    ScratchLease<ResponseScratch> lease;
    ResponseScratch& scratch = *lease;
    std::vector<int64_t>& order = scratch.order;
    if (!sorted) {
        order.resize(n_gates);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return gate_op.p[a] < gate_op.p[b]; });
    }
    const NoiseProbes noise{gate_op.p, c, q0.p, q1.p, probe_start.data(), probe_qudit_table.p, probe_kind_table.p,
                            sorted ? nullptr : order.data(), n_gates, pairs};
    std::vector<int64_t>& ptr = result.ptr;
    std::vector<int64_t>& tgt = result.tgt;
    std::vector<int64_t>& val = result.val;
    const auto sweep = [&](auto&& backwards) {
        backwards.read_records(rptr.p, rptr.n - 1, rtgt.p, rcoef.p);
        backwards.run(g, qa.p, qb.p, mul_a.p, mul_inv.p, rec_of_op.p, n_ops, noise);
        if (scratch.random.empty()) backwards.write(ptr, tgt, val);
    };
    if (d == 2) {
        sweep(BackwardSweep<true>(scratch, d, n_qudits, static_cast<size_t>(n_noise)));
    } else {
        sweep(BackwardSweep<false>(scratch, d, n_qudits, static_cast<size_t>(n_noise)));
    }
    if (std::vector<int64_t>& random = scratch.random; !random.empty()) {
        std::sort(random.begin(), random.end());
        random.erase(std::unique(random.begin(), random.end()), random.end());
        nb::list names;
        for (int64_t t : random) names.append(t);
        result.error = nb::make_tuple("random", names);
        return 1;
    }
    return 0;
}

nb::object dem_responses(ConstInt64Vector gid, ConstInt64Vector qa, ConstInt64Vector qb, ConstInt64Vector mul_a,
                         ConstInt64Vector mul_inv, ConstInt64Vector rec_of_op, ConstInt64Vector rptr,
                         ConstInt64Vector rtgt, ConstInt64Vector rcoef, ConstInt64Vector codes, ConstInt64Vector q0,
                         ConstInt64Vector q1, ConstInt64Vector gate_op, ConstInt64Vector probe_count,
                         ConstInt64Vector probe_qudit_table, ConstInt64Vector probe_kind_table,
                         ConstInt64Vector code_two_qudit, int64_t d, int64_t n_qudits) {
    DemResponses r;
    const int status = dem_responses_core(span(gid), span(qa), span(qb), span(mul_a), span(mul_inv), span(rec_of_op),
                                          span(rptr), span(rtgt), span(rcoef), span(codes), span(q0), span(q1),
                                          span(gate_op), span(probe_count), span(probe_qudit_table),
                                          span(probe_kind_table), span(code_two_qudit), d, n_qudits, r);
    if (status < 0) return nb::none();
    if (status > 0) return r.error;
    return nb::make_tuple(to_numpy(std::move(r.probe_start)), to_numpy(std::move(r.ptr)), to_numpy(std::move(r.tgt)),
                          to_numpy(std::move(r.val)));
}


namespace {

// The array part of sdim.dem._split_noise: the first operation with a qudit outside the circuit,
// ("bad", index, whether it is the qudit and not the target), or (kept mask, noise positions, IR
// index of each noise gate, kept operations before each as a list).
}  // namespace

int split_noise_core(const int64_t* g, const int64_t* q, const int64_t* t, const bool* qn, const bool* tn, size_t n,
                     int64_t n_qudits, NoiseSplit& out, std::vector<bool>* keep) {
    const int64_t lo = -n_qudits;
    for (size_t i = 0; i < n; ++i) {
        const bool bad_qudit = !qn[i] && (q[i] < lo || q[i] >= n_qudits) && (g[i] < 19 || g[i] > 21);
        const bool two = (g[i] >= 9 && g[i] <= 13) || g[i] == 18;
        const bool bad_target = !tn[i] && (t[i] < lo || t[i] >= n_qudits) && two;
        if (bad_qudit || bad_target) {
            out.noise_at.assign(1, static_cast<int64_t>(i));
            out.ir_index.assign(1, bad_qudit ? 1 : 0);
            return 1;
        }
    }
    out.noise_at.clear();
    out.ir_index.clear();
    out.kept_before.clear();
    if (keep != nullptr) keep->assign(n, false);
    int64_t present = 0, kept = 0;
    for (size_t i = 0; i < n; ++i) {
        const bool noise = g[i] == 17 || g[i] == 18;
        const bool k = g[i] != 0 && !noise;
        if (keep != nullptr) (*keep)[i] = k;
        if (noise) {
            out.noise_at.push_back(static_cast<int64_t>(i));
            out.ir_index.push_back(present);
            out.kept_before.push_back(kept);
        }
        present += g[i] != 0;
        kept += k;
    }
    return 0;
}

nb::object split_noise_fields(ConstInt64Vector gid, ConstInt64Vector qudit, ConstInt64Vector target,
                              nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu> qudit_none,
                              nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu> target_none,
                              int64_t n_qudits) {
    const size_t n = gid.shape(0);
    if (qudit.shape(0) != n || target.shape(0) != n || qudit_none.shape(0) != n || target_none.shape(0) != n ||
        n_qudits < 0)
        return nb::none();
    NoiseSplit split;
    std::vector<bool> keep_bits;
    if (split_noise_core(gid.data(), qudit.data(), target.data(), qudit_none.data(), target_none.data(), n, n_qudits,
                         split, &keep_bits) != 0)
        return nb::make_tuple("bad", split.noise_at[0], split.ir_index[0] != 0);
    auto* keep = new bool[n ? n : 1];
    nb::capsule own_keep(keep, [](void* p) noexcept { delete[] static_cast<bool*>(p); });
    for (size_t i = 0; i < n; ++i) keep[i] = keep_bits[i];
    nb::list kept_before;
    for (int64_t k : split.kept_before) kept_before.append(k);
    return nb::make_tuple(numpy_wrap<bool>(keep, n, 0, own_keep),
                          to_numpy(std::move(split.noise_at)), to_numpy(std::move(split.ir_index)), kept_before);
}

namespace {

// The DETECTOR and LOGICAL_OBSERVABLE operations of an _OperationStore from its block arrays (ends,
// gate id of each block, params of each block): (distinct expressions in order of first use, the
// measurements before the first detector of each, number of DETECTORs, of LOGICAL_OBSERVABLEs, of
// measurements), or None unless every detector's params is a dict with a str "expr".  For
// sdim.program._check_record_references: the measurements before a detector only grow, so an
// expression whose references are in range at its first detector is in range at all of them.
nb::object store_detector_records(ConstInt64Vector ends, ConstInt64Vector block_gid, nb::list params) {
    const size_t n_blocks = ends.shape(0);
    if (block_gid.shape(0) != n_blocks || params.size() != n_blocks) return nb::none();
    const int64_t* e = ends.data();
    const int64_t* g = block_gid.data();
    nb::str expr_key("expr");
    nb::dict seen_expressions;
    nb::list uniques, first_seen;
    int64_t measured = 0, n_det = 0, n_obs = 0, start = 0;
    for (size_t b = 0; b < n_blocks; ++b) {
        const int64_t count = e[b] - start;
        start = e[b];
        if (g[b] == kM || g[b] == kMX) {
            measured += count;
        } else if ((g[b] == 19 || g[b] == 20) && count > 0) {
            // The lookup can run a key's __eq__ (Python code), which can change the list and free the
            // dict: the list's length is checked again for each block, and the dict and expression held.
            if (PyList_GET_SIZE(params.ptr()) != static_cast<Py_ssize_t>(n_blocks)) return nb::none();
            nb::object p = nb::borrow(PyList_GET_ITEM(params.ptr(), static_cast<Py_ssize_t>(b)));
            if (!PyDict_CheckExact(p.ptr())) return nb::none();
            PyObject* found = PyDict_GetItemWithError(p.ptr(), expr_key.ptr());
            if (found == nullptr) {
                if (PyErr_Occurred()) PyErr_Clear();
                return nb::none();
            }
            nb::object expr_held = nb::borrow(found);
            PyObject* expr = expr_held.ptr();
            if (!PyUnicode_CheckExact(expr)) return nb::none();
            const int known = PyDict_Contains(seen_expressions.ptr(), expr);
            if (known < 0) throw nb::python_error();
            if (!known) {
                if (PyDict_SetItem(seen_expressions.ptr(), expr, Py_None) < 0) throw nb::python_error();
                uniques.append(nb::borrow(expr));
                first_seen.append(measured);
            }
            (g[b] == 19 ? n_det : n_obs) += count;
        }
    }
    return nb::make_tuple(uniques, first_seen, n_det, n_obs, measured);
}

}  // namespace

void bind_dem_core(nb::module_& m) {
    m.def("store_detector_records", &store_detector_records, "ends"_a.noconvert(), "block_gid"_a.noconvert(),
          "params"_a, "The detectors of a store's blocks for sdim.program._check_record_references, or None.");
    m.def("split_noise_fields", &split_noise_fields, "gid"_a.noconvert(), "qudit"_a.noconvert(),
          "target"_a.noconvert(), "qudit_none"_a.noconvert(), "target_none"_a.noconvert(), "n_qudits"_a,
          "The checks and masks of sdim.dem._split_noise from the instruction fields, or None.");
    m.def("dem_prep", &dem_prep, "gid"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert(), "scalar"_a.noconvert(),
          "n_qudits"_a, "d"_a,
          "(qb, mul_a, mul_inv, rec_of_op, n_recs, error) of sdim.dem._compile from the IR, or None.");
    m.def("dem_incidence", &dem_incidence, "targets"_a, "n_recs"_a, "d"_a,
          "(rptr, rtgt, rcoef) of sdim.dem._compile from the coefficient dicts, or None.");
    m.def("dem_responses", &dem_responses, "gid"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert(),
          "mul_a"_a.noconvert(), "mul_inv"_a.noconvert(), "rec_of_op"_a.noconvert(), "rptr"_a.noconvert(),
          "rtgt"_a.noconvert(), "rcoef"_a.noconvert(), "codes"_a.noconvert(), "q0"_a.noconvert(),
          "q1"_a.noconvert(), "gate_op"_a.noconvert(), "probe_count"_a.noconvert(),
          "probe_qudit"_a.noconvert(), "probe_kind"_a.noconvert(), "code_two_qudit"_a.noconvert(), "d"_a,
          "n_qudits"_a,
          "(probe_start, ptr, tgt, val) of the noise probes of sdim.dem._compile from the backward sweep, an "
          "error tuple, or None.");
}

}  // namespace sdim_native
