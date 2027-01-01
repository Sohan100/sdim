// The stages of sdim.magic's compile in C++, for every prime q below 2^31.  Each returns the arrays of
// its Python counterpart, or None for input it does not take, which then goes to the counterpart.
#include "core_engines.hpp"
#include "dem_parts.hpp"
#include "dem_walk.hpp"
#include "magic_walk.hpp"
#include "magic_shots.hpp"
#include "numpy_out.hpp"
#include "qubit_sweep.hpp"
#include "stage_arrays.hpp"

#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using In = View<int64_t>;
using I64 = Ints;
using Plain = std::vector<int64_t>;     // as the stages of other files take them

I64Span span(const I64& a) { return {a.data(), a.size()}; }
I64Span span(const Plain& a) { return sdim_native::span(a); }
I64 kept(const Plain& a) { return I64(a.begin(), a.end()); }

// Runs the handlers of signals that wait, so that Ctrl+C ends a long compile. Needs the GIL.
void look_for_signals() {
    if (PyErr_CheckSignals() != 0) throw nb::python_error();
}

// Arithmetic mod d < 2^31.  A product of two residues plus a residue is below 2^63.
class Mod {
public:
    explicit Mod(uint64_t d) : d_(d), inverse_(~uint64_t{0} / d) {}

    uint32_t reduce(uint64_t x) const {
#if defined(_MSC_VER) && !defined(__clang__)
#if defined(_M_X64) || defined(_M_ARM64)
        const uint64_t q = __umulh(x, inverse_);
#else
        const uint64_t q = x / d_;
#endif
#else
        const uint64_t q = static_cast<uint64_t>((static_cast<unsigned __int128>(x) * inverse_) >> 64);
#endif
        // q is the quotient, or up to two less.
        uint64_t r = x - q * d_;
        while (r >= d_) r -= d_;
        return static_cast<uint32_t>(r);
    }
    uint32_t mul(uint64_t a, uint64_t b) const { return reduce(a * b); }

    uint32_t inverse(uint32_t a) const {
        int64_t r0 = static_cast<int64_t>(d_), r1 = a, s0 = 0, s1 = 1;
        while (r1) {
            const int64_t q = r0 / r1;
            std::swap(r0 -= q * r1, r1);
            std::swap(s0 -= q * s1, s1);
        }
        return static_cast<uint32_t>(s0 < 0 ? s0 + static_cast<int64_t>(d_) : s0);
    }

private:
    uint64_t d_, inverse_;
};

struct Term {
    int32_t target;
    uint32_t value;
};

struct Span {
    size_t start = 0, size = 0;
};

// The op codes of sdim.magic._magic_kernel.
enum : int64_t {
    kX = 1, kXInv, kZ, kZInv, kH, kHInv, kP, kPInv, kCnot, kCnotInv, kCz, kCzInv, kSwap, kM, kMX, kReset,
    kMul = 22, kT, kTInv, kDiag = 1000, kFeedbackX, kFeedbackZ
};

// Whether the sweep does anything at an op of this code.  Noise, detectors and the like are skipped.
bool acts(int64_t g) { return (g >= kX && g <= kReset) || (g >= kMul && g <= kTInv) || (g >= kDiag && g <= kFeedbackZ); }

// The results of the stages that have many, in the order in which Python reads them.
using Chains = std::array<I64, 20>;
using GaugeRows = std::tuple<I64, I64, I64, int64_t, I64, I64, I64, I64, I64, I64, I64, I64, I64>;
using Model = std::tuple<std::vector<double>, I64, I64, I64, I64, I64, I64, I64, I64, I64, I64, I64, I64>;

bool within(const In& a, int64_t lo, int64_t hi) {
    const int64_t* p = a.data();
    bool ok = true;
    for (size_t i = 0; i < a.shape(0); ++i) ok &= p[i] >= lo && p[i] < hi;
    return ok;
}

Made<I64, I64, I64, I64, I64> magic_sweep(In gid, In qa, In qb, In mul_a, In mul_inv, In rec_of_op, In rptr, In rtgt, In rcoef, In visit,
                       In probe_op, In probe_qudit, In probe_kind, In probe_dedupe, int64_t d, int64_t n_qudits,
                       int64_t n_targets, int64_t stop_probes, int64_t stop_target, int64_t class_limit) {
    const size_t n_ops = gid.shape(0), n_probes = visit.shape(0);
    constexpr int64_t kLimit = int64_t{1} << 31;
    if (d < 2 || d >= kLimit || n_qudits < 0 || n_qudits >= kLimit / 4 || n_targets < 0 || n_targets >= kLimit)
        return {};
    for (const In* a : {&qa, &qb, &mul_a, &mul_inv, &rec_of_op})
        if (a->shape(0) != n_ops) return {};
    for (const In* a : {&probe_op, &probe_qudit, &probe_kind, &probe_dedupe})
        if (a->shape(0) != n_probes) return {};
    const size_t n_entries = rtgt.shape(0);
    if (!rptr.shape(0) || rcoef.shape(0) != n_entries || rptr(0) != 0) return {};
    const int64_t n_recs = static_cast<int64_t>(rptr.shape(0)) - 1;
    for (int64_t r = 0; r < n_recs; ++r)
        if (rptr(r + 1) < rptr(r)) return {};
    if (rptr(n_recs) > static_cast<int64_t>(n_entries) || !within(rtgt, 0, n_targets) || !within(rcoef, 0, d) ||
        !within(mul_a, 0, d) || !within(mul_inv, 0, d) || !within(visit, 0, static_cast<int64_t>(n_probes)) ||
        !within(probe_kind, 0, 2))
        return {};
    int64_t n_slots = 0;
    for (size_t op = 0; op < n_ops; ++op)
        if (gid(op) == kFeedbackX || gid(op) == kFeedbackZ) {
            if (qb(op) < 0 || qb(op) >= kLimit / 4) return {};
            n_slots = std::max(n_slots, qb(op) + 1);
        }
    for (size_t op = 0; op < n_ops; ++op) {
        const int64_t g = gid(op), b = qb(op);
        if (!acts(g)) continue;
        if (qa(op) < 0 || qa(op) >= n_qudits) return {};
        if (g >= kCnot && g <= kSwap) {
            if (b >= n_qudits || b == qa(op)) return {};
        } else if (g == kM || g == kMX || g == kT || g == kTInv) {
            if (rec_of_op(op) < 0 || rec_of_op(op) >= n_recs || b >= n_slots) return {};
        }
    }
    const int64_t n_maps = 2 * n_qudits + n_slots;
    int64_t n_classes = 1;
    for (size_t k = 0; k < n_probes; ++k) {
        if (probe_qudit(k) < 0 || probe_qudit(k) >= n_maps || 2 * probe_qudit(k) + probe_kind(k) >= n_maps ||
            probe_dedupe(k) < 0)
            return {};
        n_classes = std::max(n_classes, probe_dedupe(k) - 1);
    }
    if (n_classes > 16) return {};

    const Mod mod(static_cast<uint64_t>(d));
    const uint32_t q = static_cast<uint32_t>(d), half = static_cast<uint32_t>((d + 1) / 2);
    I64 phase(static_cast<size_t>(n_targets)), rep(n_probes, -1);
    std::vector<Span> maps(static_cast<size_t>(n_maps)), found(n_probes);
    std::vector<Term> pool(static_cast<size_t>(std::max<int64_t>(1024, 2 * n_maps))), next, out;
    size_t used = 0;
    // The stored deduplicated probes by a hash of their response, open addressing.
    std::vector<std::pair<uint64_t, int64_t>> table;
    size_t stored = 0;
    I64 first_op, class_count;
    const auto shift_phase = [&](const Span& m, uint32_t f) {
        for (size_t i = m.start; i < m.start + m.size; ++i) {
            int64_t& p = phase[static_cast<size_t>(pool[i].target)];
            p = mod.reduce(static_cast<uint64_t>(p) + uint64_t{f} * pool[i].value);
        }
    };
    // Reads probe pr. Returns true when it is a check that fails.
    const auto read = [&](int64_t pr) {
        const Span m = maps[static_cast<size_t>(2 * probe_qudit(pr) + probe_kind(pr))];
        const Term* row = pool.data() + m.start;
        const int64_t flag = probe_dedupe(pr);
        if (flag == 1) {
            if (!m.size) return false;
            const uint32_t inverse = mod.inverse(row[0].value);
            uint64_t key = m.size;
            for (size_t i = 0; i < m.size; ++i) {
                const uint64_t y = inverse == 1 ? row[i].value : mod.mul(row[i].value, inverse);
                key = (key ^ (static_cast<uint64_t>(row[i].target) << 32 | y)) * 0x9e3779b97f4a7c15ull;
                key ^= key >> 29;
            }
            if (2 * (stored + 1) > table.size()) {
                std::vector<std::pair<uint64_t, int64_t>> old(std::max<size_t>(64, 4 * table.size()), {0, -1});
                old.swap(table);
                for (const auto& e : old) {
                    if (e.second < 0) continue;
                    size_t at = e.first & (table.size() - 1);
                    while (table[at].second >= 0) at = (at + 1) & (table.size() - 1);
                    table[at] = e;
                }
            }
            size_t at = key & (table.size() - 1);
            for (; table[at].second >= 0; at = (at + 1) & (table.size() - 1)) {
                const Span& o = found[static_cast<size_t>(table[at].second)];
                if (table[at].first != key || o.size != m.size) continue;
                const Term* other = out.data() + o.start;
                size_t i = 0;
                while (i < m.size && other[i].target == row[i].target &&
                       mod.mul(other[i].value, row[0].value) == mod.mul(row[i].value, other[0].value))
                    ++i;
                if (i == m.size) {
                    rep[static_cast<size_t>(pr)] = table[at].second;
                    return false;
                }
            }
            table[at] = {key, pr};
            ++stored;
            rep[static_cast<size_t>(pr)] = pr;
        }
        Span& to = found[static_cast<size_t>(pr)];
        to.start = out.size();
        if (flag >= 2) {
            if (first_op.empty()) {
                first_op.assign(static_cast<size_t>(n_classes * n_targets), -2);
                class_count.assign(static_cast<size_t>(n_classes * n_targets), 0);
            }
            const size_t base = static_cast<size_t>((flag - 2) * n_targets);
            const int64_t p = probe_op(pr);
            for (size_t i = 0; i < m.size; ++i) {
                const size_t c = base + static_cast<size_t>(row[i].target);
                if (first_op[c] != p && class_count[c] < class_limit) {
                    first_op[c] = p;
                    ++class_count[c];
                }
                if (first_op[c] == p) out.push_back(row[i]);
            }
        } else {
            out.insert(out.end(), row, row + m.size);
        }
        to.size = out.size() - to.start;
        // The targets increase, so the last one decides.
        return pr < stop_probes && to.size && out.back().target >= stop_target;
    };
    // Map dst += c times the terms at(j), j < n, which are sorted too. The terms may be in the pool.
    const auto add = [&](size_t dst, uint32_t c, size_t n, auto&& at) {
        const Term* a = pool.data() + maps[dst].start;
        const Term* const a_end = a + maps[dst].size;
        Term* to = pool.data() + used;
        size_t j = 0;
        while (a < a_end || j < n) {
            if (j == n) {
                to = std::copy(a, a_end, to);
                break;
            }
            const Term b = at(j);
            if (a < a_end && a->target < b.target) {
                *to++ = *a++;
                continue;
            }
            uint64_t y = c == 1 ? b.value : c == q - 1 ? (b.value ? q - b.value : 0) : mod.mul(c, b.value);
            ++j;
            if (a < a_end && a->target == b.target) {
                y += a++->value;
                if (y >= q) y -= q;
            }
            if (y) *to++ = {b.target, static_cast<uint32_t>(y)};
        }
        const size_t end = static_cast<size_t>(to - pool.data());
        maps[dst] = {used, end - used};
        used = end;
    };
    const auto reserve = [&](size_t need) {
        if (used + need <= pool.size()) return;
        size_t live = 0;
        for (const Span& m : maps) live += m.size;
        next.resize(std::max(2 * (live + need), pool.size()));
        used = 0;
        for (Span& m : maps) {
            std::copy_n(pool.data() + m.start, m.size, next.data() + used);
            m.start = used;
            used += m.size;
        }
        pool.swap(next);
    };
    const auto add_map = [&](int64_t dst, int64_t src, uint32_t c) {
        const size_t s = static_cast<size_t>(src), t = static_cast<size_t>(dst);
        if (!maps[s].size) return;
        reserve(maps[t].size + maps[s].size);
        const size_t from = maps[s].start;
        add(t, c, maps[s].size, [&](size_t j) { return pool[from + j]; });
    };
    const auto add_record = [&](int64_t dst, int64_t r) {
        const size_t from = static_cast<size_t>(rptr(r)), n = static_cast<size_t>(rptr(r + 1)) - from;
        if (!n) return;
        reserve(maps[static_cast<size_t>(dst)].size + n);
        add(static_cast<size_t>(dst), 1, n, [&](size_t j) {
            return Term{static_cast<int32_t>(rtgt(from + j)), static_cast<uint32_t>(rcoef(from + j))};
        });
    };
    {
        nb::gil_scoped_release release;
        using Clock = std::chrono::steady_clock;
        Clock::time_point looked = Clock::now();
        size_t v = 0;
        for (int64_t op = static_cast<int64_t>(n_ops) - 1;; --op) {
            if ((op & 1023) == 1023 && Clock::now() - looked > std::chrono::milliseconds(100)) {
                nb::gil_scoped_acquire gil;
                look_for_signals();
                looked = Clock::now();
            }
            bool stopped = false;
            while (!stopped && v < n_probes && probe_op(visit(v)) >= op) stopped = read(visit(v++));
            if (op < 0 || stopped) break;
            if (!acts(gid(op))) continue;
            const int64_t g = gid(op), x = 2 * qa(op), z = x + 1, b = qb(op);
            Span &mx = maps[static_cast<size_t>(x)], &mz = maps[static_cast<size_t>(z)];
            const uint32_t a = static_cast<uint32_t>(mul_a(op)), inv = static_cast<uint32_t>(mul_inv(op));
            const auto scale = [&](const Span& m, uint32_t f) {
                if (f == 1) return;
                for (size_t i = m.start; i < m.start + m.size; ++i) pool[i].value = mod.mul(pool[i].value, f);
            };
            const auto negate = [&](const Span& m) {
                for (size_t i = m.start; i < m.start + m.size; ++i) pool[i].value = q - pool[i].value;
            };
            switch (g) {
            case kX: shift_phase(mx, 1); break;
            case kXInv: shift_phase(mx, q - 1); break;
            case kZ: shift_phase(mz, 1); break;
            case kZInv: shift_phase(mz, q - 1); break;
            case kH:
                std::swap(mx, mz);
                negate(mz);
                break;
            case kHInv:
                std::swap(mx, mz);
                negate(mx);
                break;
            case kP:
                shift_phase(mz, q - half);
                add_map(x, z, 1);
                break;
            case kPInv:
                shift_phase(mz, half);
                add_map(x, z, q - 1);
                break;
            case kCnot:
            case kCnotInv:
                if (b < 0) break;
                add_map(x, 2 * b, g == kCnot ? 1 : q - 1);
                add_map(2 * b + 1, z, g == kCnot ? q - 1 : 1);
                break;
            case kCz:
            case kCzInv:
                if (b < 0) break;
                add_map(x, 2 * b + 1, g == kCz ? 1 : q - 1);
                add_map(2 * b, z, g == kCz ? 1 : q - 1);
                break;
            case kSwap:
                if (b < 0) break;
                std::swap(mx, maps[static_cast<size_t>(2 * b)]);
                std::swap(mz, maps[static_cast<size_t>(2 * b + 1)]);
                break;
            case kReset: mx.size = mz.size = 0; break;
            case kMul:
                scale(mx, a);
                scale(mz, inv);
                break;
            case kDiag:
                shift_phase(mz, mod.reduce(inv + uint64_t{q - half} * a));
                if (a) add_map(x, z, a);
                break;
            case kFeedbackX:
            case kFeedbackZ: add_map(2 * n_qudits + b, g == kFeedbackX ? x : z, a); break;
            default: {  // M, M_X, T, T_INV
                const int64_t to = g == kMX ? z : x;
                add_record(to, rec_of_op(op));
                if (b >= 0) add_map(to, 2 * n_qudits + b, 1);
            }
            }
        }
    }
    I64 ptr(n_probes + 1), tgt, val;
    tgt.reserve(out.size());
    val.reserve(out.size());
    for (size_t k = 0; k < n_probes; ++k) {
        for (size_t i = found[k].start; i < found[k].start + found[k].size; ++i) {
            tgt.push_back(out[i].target);
            val.push_back(out[i].value);
        }
        ptr[k + 1] = static_cast<int64_t>(tgt.size());
    }
    return {{std::move(ptr), std::move(tgt), std::move(val), std::move(phase), std::move(rep)}};
}

size_t at(int64_t i) { return static_cast<size_t>(i); }

// Whether ptr is a CSR pointer of n rows over the entries of a and b.
bool is_csr(const In& ptr, size_t n, const In& a, const In& b) {
    if (ptr.shape(0) != n + 1 || ptr(0) != 0 || a.shape(0) != b.shape(0)) return false;
    for (size_t i = 0; i < n; ++i)
        if (ptr(i + 1) < ptr(i)) return false;
    return ptr(n) <= static_cast<int64_t>(a.shape(0));
}

int64_t mod_floor(int64_t x, int64_t m) {
    x %= m;
    return x < 0 ? x + m : x;
}

// A sparse row over the gauge columns that takes one entry in constant time.
class Row {
public:
    Row(size_t n, uint32_t q) : value_(n), place_(n), q_(q) {}
    size_t size() const { return columns_.size(); }
    void clear() {
        for (int64_t k : columns_) value_[at(k)] = 0;
        columns_.clear();
    }
    void add(int64_t k, uint32_t y) {
        if (!y) return;
        uint32_t& v = value_[at(k)];
        if (!v) {
            place_[at(k)] = columns_.size();
            columns_.push_back(k);
        }
        const uint64_t sum = uint64_t{v} + y;
        v = static_cast<uint32_t>(sum >= q_ ? sum - q_ : sum);
        if (!v) {
            const size_t hole = place_[at(k)];
            columns_[hole] = columns_.back();
            place_[at(columns_[hole])] = hole;
            columns_.pop_back();
        }
    }
    // Appends the entries in increasing column order.
    void write(I64& col, I64& val) {
        sorted_.assign(columns_.begin(), columns_.end());
        std::sort(sorted_.begin(), sorted_.end());
        for (int64_t k : sorted_) {
            col.push_back(k);
            val.push_back(value_[at(k)]);
        }
    }

private:
    std::vector<uint32_t> value_;
    std::vector<size_t> place_;
    I64 columns_, sorted_;
    uint64_t q_;
};

// sdim.magic._build_chains: the fields of _Chains in order.
std::optional<Chains> magic_chains(int64_t d, In sign, In phase, In img_ptr, In img_tgt, In img_val, In kap_ptr, In kap_col,
                        In kap_val, In parent, int64_t n_cols) {
    const size_t n = sign.shape(0);
    const int64_t count = static_cast<int64_t>(n);
    if (d < 2 || d >= int64_t{1} << 31 || n_cols < 0 || phase.shape(0) != n || parent.shape(0) != n ||
        !is_csr(img_ptr, n, img_tgt, img_val) || !is_csr(kap_ptr, n, kap_col, kap_val) || !within(kap_col, 0, n_cols) ||
        !within(kap_val, 0, d) || !within(parent, -1, count))
        return {};
    const uint32_t q = static_cast<uint32_t>(d);
    I64 child(n, -1), order(n), position(n), ch_end(n);
    for (size_t g = 0; g < n; ++g)
        if (parent(g) >= 0) {
            if (parent(g) >= static_cast<int64_t>(g) || child[at(parent(g))] >= 0) return {};
            child[at(parent(g))] = static_cast<int64_t>(g);
        }
    size_t pos = 0;
    for (size_t head = 0; head < n; ++head) {
        if (parent(head) >= 0) continue;
        const size_t start = pos;
        for (int64_t g = static_cast<int64_t>(head); g >= 0; g = child[at(g)]) {
            position[at(g)] = static_cast<int64_t>(pos);
            order[pos++] = g;
        }
        std::fill(ch_end.begin() + static_cast<std::ptrdiff_t>(start), ch_end.begin() + static_cast<std::ptrdiff_t>(pos),
                  static_cast<int64_t>(pos));
    }
    // Runs: a position joins the run of the one before it on its chain when its chain row is empty and
    // its phase and its row img are those of its parent.
    I64 run_of(n), run_start, run_end, sign_prefix(n + 1), run_live, run_axis, run_phase, net_runs;
    const auto same_img = [&](size_t g, size_t h) {
        const int64_t size = img_ptr(g + 1) - img_ptr(g), a = img_ptr(g), b = img_ptr(h);
        if (img_ptr(h + 1) - b != size) return false;
        for (int64_t e = 0; e < size; ++e)
            if (img_tgt(at(a + e)) != img_tgt(at(b + e)) || img_val(at(a + e)) != img_val(at(b + e))) return false;
        return true;
    };
    for (size_t p = 0; p < n; ++p) {
        const size_t g = at(order[p]), h = p ? at(order[p - 1]) : 0;
        const bool joins = p && parent(g) == order[p - 1] && kap_ptr(g + 1) == kap_ptr(g) &&
                           mod_floor(phase(g), d) == mod_floor(phase(h), d) && same_img(g, h);
        if (!joins) run_start.push_back(static_cast<int64_t>(p));
        run_of[p] = static_cast<int64_t>(run_start.size()) - 1;
        sign_prefix[p + 1] = sign_prefix[p] + sign(g);
    }
    const size_t n_runs = run_start.size();
    if (n_runs) run_end.assign(run_start.begin() + 1, run_start.end());
    run_end.push_back(count);
    I64 r_ptr{0}, r_tgt, r_val;
    for (size_t r = 0; r < n_runs; ++r) {
        const size_t g = at(order[at(run_start[r])]);
        const bool live = img_ptr(g + 1) > img_ptr(g);
        run_axis.push_back(static_cast<int64_t>(g));
        run_live.push_back(live);
        run_phase.push_back(mod_floor(phase(g), d));
        const int64_t w = sign_prefix[at(run_end[r])] - sign_prefix[at(run_start[r])];
        if (live && w % (d == 2 ? 4 : d)) net_runs.push_back(static_cast<int64_t>(r));
        for (size_t e = at(img_ptr(g)); e < at(img_ptr(g + 1)); ++e) {
            r_tgt.push_back(img_tgt(e));
            r_val.push_back(mod_floor(img_val(e), d));
        }
        r_ptr.push_back(static_cast<int64_t>(r_tgt.size()));
    }
    // kappa' of each run (15.4). private_of is the smallest column that only this axis holds.
    std::vector<uint8_t> holders(at(n_cols));
    for (size_t e = 0; e < at(kap_ptr(n)); ++e) {
        uint8_t& h = holders[at(kap_col(e))];
        h = static_cast<uint8_t>(h < 2 ? h + 1 : 2);
    }
    I64 private_of(n, -1);
    for (size_t g = 0; g < n; ++g)
        for (size_t e = at(kap_ptr(g)); e < at(kap_ptr(g + 1)) && private_of[g] < 0; ++e)
            if (holders[at(kap_col(e))] == 1) private_of[g] = kap_col(e);
    std::array<Row, 3> rows{Row(at(n_cols), q), Row(at(n_cols), q), Row(at(n_cols), q)};
    Row &plain = rows[0], *current = &rows[1], *fresh = &rows[2];
    const auto add_row = [&](Row& row, int64_t g) {
        for (size_t e = at(kap_ptr(at(g))); e < at(kap_ptr(at(g) + 1)); ++e)
            row.add(kap_col(e), static_cast<uint32_t>(kap_val(e)));
    };
    I64 k_ptr{0}, k_col, k_val;
    std::vector<uint8_t> restart(n_runs);
    std::vector<size_t> bounds;
    for (size_t r = 0; r < n_runs;) {
        const int64_t end = ch_end[at(run_start[r])];
        size_t stop = r;
        bounds.clear();
        for (; stop < n_runs && run_start[stop] < end; ++stop)
            if (private_of[at(run_axis[stop])] >= 0) bounds.push_back(stop);
        // The rule of sdim.magic._restarts.
        if (!bounds.empty()) {
            plain.clear();
            for (size_t k = r; k < bounds[0]; ++k) add_row(plain, run_axis[k]);
            bool active = false;
            for (size_t s = 0; s < bounds.size(); ++s) {
                const size_t a = bounds[s], b = s + 1 < bounds.size() ? bounds[s + 1] : stop;
                fresh->clear();
                fresh->add(private_of[at(run_axis[a])], 1);
                bool kept_ok = true, new_ok = true;
                size_t kept_size = 0, new_size = 0;
                for (size_t k = a; k < b; ++k) {
                    const int64_t g = run_axis[k];
                    add_row(plain, g);
                    if (k > a) add_row(*fresh, g);
                    if (active) add_row(*current, g);
                    if (!run_live[k]) continue;
                    if (active) kept_ok = kept_ok && current->size() <= plain.size() + 1;
                    kept_size += active ? current->size() : plain.size();
                    new_ok = new_ok && fresh->size() <= plain.size() + 1;
                    new_size += fresh->size();
                }
                if (new_ok && (!kept_ok || new_size <= kept_size)) {
                    restart[a] = 1;
                    std::swap(current, fresh);
                    active = true;
                } else if (!kept_ok) {
                    std::fill(restart.begin() + static_cast<std::ptrdiff_t>(r),
                              restart.begin() + static_cast<std::ptrdiff_t>(stop), uint8_t{0});
                    active = false;
                }
            }
        }
        // The row from here on is the plain one until the first restart.
        Row& row = plain;
        row.clear();
        for (size_t k = r; k < stop; ++k) {
            const int64_t g = run_axis[k];
            if (restart[k]) {
                row.clear();
                row.add(private_of[at(g)], 1);
            } else {
                add_row(row, g);
            }
            if (run_live[k]) row.write(k_col, k_val);
            k_ptr.push_back(static_cast<int64_t>(k_col.size()));
        }
        r = stop;
    }
    I64 live_prefix(n + 1), useful_end(n);
    for (size_t p = 0; p < n; ++p) {
        const size_t g = at(order[p]);
        live_prefix[p + 1] = live_prefix[p] + (img_ptr(g + 1) > img_ptr(g));
    }
    for (size_t p = n; p-- > 0;) {
        const bool last = static_cast<int64_t>(p) + 1 == ch_end[p];
        useful_end[p] = live_prefix[p + 1] > live_prefix[p] && (last || !useful_end[p + 1])
                            ? static_cast<int64_t>(p) + 1
                            : last ? 0 : useful_end[p + 1];
    }
    // The end holds for the whole chain, also after its last live position.
    for (size_t p = 1; p < n; ++p)
        if (ch_end[p] == ch_end[p - 1]) useful_end[p] = useful_end[p - 1];
    return {{std::move(order), std::move(position), std::move(child), std::move(ch_end), std::move(run_of),
             std::move(run_start), std::move(run_end), std::move(sign_prefix), std::move(net_runs),
             std::move(run_live), std::move(run_axis), std::move(run_phase), std::move(r_ptr), std::move(r_tgt),
             std::move(r_val), std::move(k_ptr), std::move(k_col), std::move(k_val), std::move(live_prefix),
             std::move(useful_end)}};
}

// value[g] += value[parent[g]] mod d in order, the prefix sums along the chains.
std::optional<I64> magic_chain_sums(int64_t d, In value, In parent) {
    const size_t n = value.shape(0);
    constexpr int64_t kMost = int64_t{1} << 62;     // so that no sum passes 2^63
    if (d < 2 || d >= int64_t{1} << 31 || parent.shape(0) != n || !within(value, -kMost, kMost)) return {};
    I64 out(value.data(), value.data() + n);
    for (size_t g = 0; g < n; ++g) {
        if (parent(g) >= static_cast<int64_t>(g)) return {};
        if (parent(g) >= 0) out[g] = mod_floor(out[g] + out[at(parent(g))], d);
    }
    return std::move(out);
}

// sdim.magic._net_run_kappas.
Made<I64, I64, I64> magic_net_kappas(int64_t d, In order, In ch_end, In run_of, In run_start, In net_runs, In kap_ptr, In kap_col,
                            In kap_val, int64_t n_cols) {
    const size_t n = order.shape(0);
    const int64_t count = static_cast<int64_t>(n), n_runs = static_cast<int64_t>(run_start.shape(0));
    if (d < 2 || d >= int64_t{1} << 31 || n_cols < 0 || ch_end.shape(0) != n || run_of.shape(0) != n ||
        !is_csr(kap_ptr, n, kap_col, kap_val) || !within(kap_col, 0, n_cols) || !within(kap_val, 0, d) ||
        !within(order, 0, count) || !within(run_of, 0, n_runs) || !within(net_runs, 0, n_runs))
        return {};
    std::vector<uint8_t> want(at(n_runs));
    for (size_t k = 0; k < net_runs.shape(0); ++k) want[at(net_runs(k))] = 1;
    I64 ptr{0}, col, val;
    Row row(at(n_cols), static_cast<uint32_t>(d));
    for (size_t p = 0; p < n && net_runs.shape(0); ++p) {
        if (p == 0 || ch_end(p - 1) == static_cast<int64_t>(p)) row.clear();
        const size_t g = at(order(p));
        for (size_t e = at(kap_ptr(g)); e < at(kap_ptr(g + 1)); ++e)
            row.add(kap_col(e), static_cast<uint32_t>(kap_val(e)));
        const size_t r = at(run_of(p));
        if (want[r] && run_start(r) == static_cast<int64_t>(p)) {
            row.write(col, val);
            ptr.push_back(static_cast<int64_t>(col.size()));
        }
    }
    return {{std::move(ptr), std::move(col), std::move(val)}};
}

struct Entry {
    int64_t row;
    uint32_t value;
};
using Column = std::vector<Entry>;

// a - f b mod q, both sorted by row.
void subtract(Column& a, const Column& b, uint32_t f, const Mod& mod, uint32_t q, Column& out) {
    out.clear();
    size_t i = 0, j = 0;
    while (i < a.size() || j < b.size()) {
        if (j == b.size() || (i < a.size() && a[i].row < b[j].row)) {
            out.push_back(a[i++]);
            continue;
        }
        const uint32_t product = mod.mul(b[j].value, f);
        uint64_t y = product ? q - product : 0;
        const int64_t row = b[j++].row;
        if (i < a.size() && a[i].row == row) y += a[i++].value;
        if (y >= q) y -= q;
        if (y) out.push_back({row, static_cast<uint32_t>(y)});
    }
    a.swap(out);
}

// The columns that are independent of the ones before them.  Column c is the entries ptr[c]:ptr[c + 1] of tgt
// and val.
I64 column_basis(const int64_t* ptr, size_t n, const int64_t* tgt, const int64_t* val, uint32_t q) {
    const Mod mod(q);
    std::unordered_map<int64_t, size_t> pivot;      // the basis vector whose first row this is
    pivot.reserve(n);
    std::vector<Column> basis;
    I64 kept;
    Column rest, spare;
    for (size_t c = 0; c < n; ++c) {
        rest.clear();
        for (int64_t e = ptr[c]; e < ptr[c + 1]; ++e) rest.push_back({tgt[e], static_cast<uint32_t>(val[e])});
        while (!rest.empty()) {
            const auto found = pivot.find(rest[0].row);
            if (found == pivot.end()) break;
            subtract(rest, basis[found->second], rest[0].value, mod, q, spare);
        }
        if (rest.empty()) continue;
        const uint32_t inverse = mod.inverse(rest[0].value);
        if (inverse != 1)
            for (Entry& e : rest) e.value = mod.mul(e.value, inverse);
        pivot.emplace(rest[0].row, basis.size());
        basis.push_back(rest);
        kept.push_back(static_cast<int64_t>(c));
    }
    return kept;
}

// sdim.magic._column_basis.
std::optional<I64> magic_column_basis(In cptr, In ctgt, In cval, int64_t d) {
    if (d < 2 || d >= int64_t{1} << 31 || !cptr.shape(0)) return {};
    const size_t n = cptr.shape(0) - 1;
    if (!is_csr(cptr, n, ctgt, cval) || !within(cval, 1, d)) return {};
    return column_basis(cptr.data(), n, ctgt.data(), cval.data(), static_cast<uint32_t>(d));
}

// sdim.magic._gauge_shifts: the rows that are a non-zero multiple of a column.
std::optional<Flag8> magic_gauge_shifts(In cptr, In ctgt, In cval, In row_ptr, In row_tgt, In row_val, int64_t d) {
    if (d < 2 || d >= int64_t{1} << 31 || !cptr.shape(0) || !row_ptr.shape(0)) return {};
    const size_t n_cols = cptr.shape(0) - 1, n_rows = row_ptr.shape(0) - 1;
    if (!is_csr(cptr, n_cols, ctgt, cval) || !is_csr(row_ptr, n_rows, row_tgt, row_val) || !within(cval, 1, d) ||
        !within(row_val, 1, d))
        return {};
    const Mod mod(static_cast<uint64_t>(d));
    const auto hash = [&](const In& tgt, const In& val, size_t a, size_t b) {
        const uint32_t inverse = val(a) == 1 ? 1 : mod.inverse(static_cast<uint32_t>(val(a)));
        uint64_t key = b - a;
        for (size_t e = a; e < b; ++e) {
            const uint64_t y = inverse == 1 ? static_cast<uint64_t>(val(e)) : mod.mul(static_cast<uint64_t>(val(e)), inverse);
            key = (key ^ (static_cast<uint64_t>(tgt(e)) << 32 | y)) * 0x9e3779b97f4a7c15ull;
            key ^= key >> 29;
        }
        return key;
    };
    size_t size = 16;
    while (size < 2 * n_cols) size *= 2;
    std::vector<std::pair<uint64_t, int64_t>> table(size, {0, -1});
    for (size_t c = 0; c < n_cols; ++c) {
        if (cptr(c) == cptr(c + 1)) return {};
        const uint64_t key = hash(ctgt, cval, at(cptr(c)), at(cptr(c + 1)));
        size_t place = key & (size - 1);
        while (table[place].second >= 0) place = (place + 1) & (size - 1);
        table[place] = {key, static_cast<int64_t>(c)};
    }
    std::vector<uint8_t> out(n_rows);
    for (size_t r = 0; r < n_rows && n_cols; ++r) {
        const size_t a = at(row_ptr(r)), b = at(row_ptr(r + 1));
        if (a == b) continue;
        const uint64_t key = hash(row_tgt, row_val, a, b);
        for (size_t place = key & (size - 1); table[place].second >= 0 && !out[r]; place = (place + 1) & (size - 1)) {
            if (table[place].first != key) continue;
            const size_t c = at(table[place].second), s = at(cptr(c));
            if (at(cptr(c + 1)) - s != b - a) continue;
            size_t e = 0;
            while (e < b - a && row_tgt(a + e) == ctgt(s + e) &&
                   mod.mul(static_cast<uint64_t>(row_val(a + e)), static_cast<uint64_t>(cval(s))) ==
                       mod.mul(static_cast<uint64_t>(cval(s + e)), static_cast<uint64_t>(row_val(a))))
                ++e;
            out[r] = e == b - a;
        }
    }
    return out;
}

using Set = I64;       // increasing

void toggle(Set& a, const Set& b, Set& spare) {
    spare.clear();
    std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(spare));
    a.swap(spare);
}

// The query targets of sdim._magic_qubit.signs with the records they read, for its second sweep:
// (index, detector, rptr, rtgt, rcoef).  detector is -1 for the sign of the chain target `index`.
Made<I64, I64, I64, I64, I64> magic_sign_queries(In parent, In kappa_ptr, In kappa_col, In zeta_ptr, In zeta_col, In rec_ptr, In rec_tgt,
                              In rec_coef) {
    const size_t n_axes = parent.shape(0);
    if (!zeta_ptr.shape(0) || rec_ptr.shape(0) < n_axes + 1) return {};
    const size_t n_real = zeta_ptr.shape(0) - 1, n_records = rec_ptr.shape(0) - 1, n_recs = n_records - n_axes;
    if (!is_csr(kappa_ptr, n_axes, kappa_col, kappa_col) || !is_csr(zeta_ptr, n_real, zeta_col, zeta_col) ||
        !is_csr(rec_ptr, n_records, rec_tgt, rec_coef) || !within(parent, -1, static_cast<int64_t>(n_axes)))
        return {};
    std::unordered_map<int64_t, size_t> pivot;
    std::vector<std::pair<Set, Set>> basis;         // a row over the columns and the chain targets it sums
    Set row, combo, gates, spare;
    const auto reduce = [&](const In& ptr, const In& col, size_t i) {
        row.assign(col.data() + ptr(i), col.data() + ptr(i + 1));
        combo.clear();
        while (!row.empty()) {
            const auto found = pivot.find(row[0]);
            if (found == pivot.end()) return;
            toggle(row, basis[found->second].first, spare);
            toggle(combo, basis[found->second].second, spare);
        }
    };
    // (record, query, coefficient) in query order.
    I64 index, detector, record, query, coef, target_query(n_real, -1);
    const auto ask = [&](int64_t i, int64_t j) {
        gates.clear();
        for (int64_t h : combo) {
            gates.push_back(h);
            if (parent(at(h)) >= 0) gates.push_back(parent(at(h)));
        }
        std::sort(gates.begin(), gates.end());
        for (size_t k = 0; k < gates.size(); ++k) {
            size_t end = k;
            while (end < gates.size() && gates[end] == gates[k]) ++end;
            if ((end - k) & 1) {
                record.push_back(static_cast<int64_t>(n_recs) + gates[k]);
                query.push_back(static_cast<int64_t>(index.size()));
            }
            k = end - 1;
        }
        if (j >= 0) target_query[at(j)] = static_cast<int64_t>(index.size());
        index.push_back(i);
        detector.push_back(j);
    };
    for (size_t h = 0; h < n_axes; ++h) {
        const int64_t axis = static_cast<int64_t>(h);
        reduce(kappa_ptr, kappa_col, h);
        toggle(combo, Set{axis}, spare);
        if (row.empty()) {
            ask(axis, -1);
        } else {
            pivot.emplace(row[0], basis.size());
            basis.emplace_back(row, combo);
        }
    }
    for (size_t j = 0; j < n_real; ++j) {
        if (zeta_ptr(j) == zeta_ptr(j + 1)) continue;
        reduce(zeta_ptr, zeta_col, j);
        if (row.empty()) ask(static_cast<int64_t>(j), static_cast<int64_t>(j));
    }
    // The rows of the records: those of the circuit first, then one per gate.
    I64 rptr(n_records + 1), rtgt, rcoef;
    std::vector<std::pair<int64_t, int64_t>> terms;
    for (size_t r = 0; r < n_recs; ++r) {
        terms.clear();
        for (size_t e = at(rec_ptr(r)); e < at(rec_ptr(r + 1)); ++e) {
            const int64_t t = rec_tgt(e);
            if (t < 0 || t >= static_cast<int64_t>(n_real)) return {};
            if (target_query[at(t)] >= 0) terms.emplace_back(target_query[at(t)], rec_coef(e) & 3);
        }
        std::stable_sort(terms.begin(), terms.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& t : terms) {
            rtgt.push_back(t.first);
            rcoef.push_back(t.second);
        }
        rptr[r + 1] = static_cast<int64_t>(rtgt.size());
    }
    for (int64_t r : record) ++rptr[at(r) + 1];
    for (size_t r = n_recs; r < n_records; ++r) rptr[r + 1] += rptr[r];
    I64 next(rptr.begin(), rptr.end() - 1);
    rtgt.resize(at(rptr[n_records]));
    rcoef.resize(rtgt.size(), 1);
    for (size_t k = 0; k < record.size(); ++k) rtgt[at(next[at(record[k])]++)] = query[k];
    return {{std::move(index), std::move(detector), std::move(rptr), std::move(rtgt), std::move(rcoef)}};
}

// The determinism tests of sdim.magic._determinism and sdim._magic_qubit.determinism, and the noiseless
// values: (random, reference, whether every value is a power of the root of unity).  c holds the phases of
// the targets.
Made<Flag8, I64, bool> magic_determinism(int64_t d, In axis_sign, In b, In c, In img_ptr, In img_tgt, In img_val, In zeta_ptr,
                             In zeta_col, In zeta_val, In order, In sign_prefix, In run_start, In run_end, In run_phase,
                             In net_runs, In r_ptr, In r_tgt, In r_val, In kappa_ptr, In kappa_col, In kappa_val,
                             int64_t n_cols) {
    const size_t n_axes = axis_sign.shape(0), n_net = net_runs.shape(0), n_runs = run_start.shape(0);
    if (d < 2 || d >= int64_t{1} << 31 || !zeta_ptr.shape(0) || n_cols < 0) return {};
    const size_t n_real = zeta_ptr.shape(0) - 1;
    const int64_t targets = static_cast<int64_t>(n_real), axes = static_cast<int64_t>(n_axes);
    if (b.shape(0) != n_axes || c.shape(0) < n_real || order.shape(0) != n_axes || sign_prefix.shape(0) != n_axes + 1 ||
        run_end.shape(0) < n_runs || run_phase.shape(0) != n_runs || !is_csr(img_ptr, n_axes, img_tgt, img_val) ||
        !is_csr(zeta_ptr, n_real, zeta_col, zeta_val) || !is_csr(r_ptr, n_runs, r_tgt, r_val) ||
        !is_csr(kappa_ptr, n_net, kappa_col, kappa_val) || !within(img_tgt, 0, targets) || !within(r_tgt, 0, targets) ||
        !within(zeta_col, 0, n_cols) || !within(kappa_col, 0, n_cols) || !within(net_runs, 0, static_cast<int64_t>(n_runs)) ||
        !within(order, 0, axes) || !within(run_start, 0, axes + 1) || !within(run_end, 0, axes + 1) ||
        !within(img_val, 0, d) || !within(r_val, 0, d) || !within(zeta_val, 0, d) || !within(kappa_val, 0, d) ||
        !within(b, 0, d))
        return {};
    const Mod mod(static_cast<uint64_t>(d));
    const uint64_t q = static_cast<uint64_t>(d), half = (q + 1) / 2, lam = d == 3 ? 2 : 1;
    std::vector<uint8_t> random(n_real);
    I64 reference(n_real);

    // The runs that each target meets, as (n, value of img).
    I64 start(n_real + 1);
    for (size_t k = 0; k < n_net; ++k)
        for (size_t e = at(r_ptr(at(net_runs(k)))); e < at(r_ptr(at(net_runs(k)) + 1)); ++e) ++start[at(r_tgt(e)) + 1];
    for (size_t j = 0; j < n_real; ++j) start[j + 1] += start[j];
    std::vector<std::pair<size_t, uint64_t>> meets(at(start[n_real]));
    I64 next(start.begin(), start.end() - 1);
    for (size_t k = 0; k < n_net; ++k)
        for (size_t e = at(r_ptr(at(net_runs(k)))); e < at(r_ptr(at(net_runs(k)) + 1)); ++e)
            meets[at(next[at(r_tgt(e))]++)] = {k, static_cast<uint64_t>(r_val(e))};
    // Per run: the net weight mod q, or at q = 2 the parity of its odd weights, the F_2 part of (D2) and
    // its odd weights added as +1 and -1.
    std::vector<uint64_t> weight(n_net), linear(n_net);
    I64 signed_odd(n_net);
    for (size_t k = 0; k < n_net; ++k) {
        const size_t r = at(net_runs(k));
        if (d != 2) {
            weight[k] = static_cast<uint64_t>(mod_floor(sign_prefix(at(run_end(r))) - sign_prefix(at(run_start(r))), d));
            continue;
        }
        uint64_t odd = 0, two = 0;
        for (int64_t p = run_start(r); p < run_end(r); ++p) {
            const int64_t w = axis_sign(at(order(at(p)))) & 3;
            odd += w & 1;
            two += w == 2;
            signed_odd[k] += w == 1 ? 1 : w == 3 ? -1 : 0;
        }
        weight[k] = odd & 1;
        linear[k] = (two + static_cast<uint64_t>(run_phase(r) & 1) * odd) & 1;
    }
    std::vector<uint64_t> sum(at(n_cols));
    I64 whole(d == 2 ? at(n_cols) : 0), touched;
    std::vector<uint8_t> seen(at(n_cols));
    const auto touch = [&](int64_t k) {
        if (!seen[at(k)]) {
            seen[at(k)] = 1;
            touched.push_back(k);
        }
    };
    struct Half {
        int64_t column;
        size_t run, entry;
        uint64_t weight;
    };
    std::vector<Half> halves;
    for (size_t j = 0; j < n_real; ++j) {
        // (D2), summed over the columns.
        touched.clear();
        halves.clear();
        for (size_t m = at(start[j]); m < at(start[j + 1]); ++m) {
            const size_t k = meets[m].first, r = at(net_runs(k));
            const uint64_t s = q - meets[m].second;     // img is not 0
            const uint64_t w1 = d == 2 ? weight[k] : mod.mul(weight[k], s);
            const uint64_t phase = static_cast<uint64_t>(run_phase(r));
            const uint64_t w2 = d == 2 ? 0 : mod.mul(mod.mul(lam, w1), mod.reduce(phase + s * half));
            for (size_t e = at(kappa_ptr(k)); e < at(kappa_ptr(k + 1)); ++e) {
                const int64_t col = kappa_col(e);
                touch(col);
                if (d == 2) {
                    sum[at(col)] ^= linear[k];
                    whole[at(col)] += signed_odd[k];
                } else {
                    sum[at(col)] = mod.reduce(sum[at(col)] + w2 * static_cast<uint64_t>(kappa_val(e)));
                }
                if (w1) halves.push_back({col, k, e, w1});
            }
        }
        for (size_t e = at(zeta_ptr(j)); e < at(zeta_ptr(j + 1)); ++e) {
            const int64_t col = zeta_col(e);
            touch(col);
            if (d == 2)
                sum[at(col)] ^= 1;
            else
                sum[at(col)] = mod.reduce(sum[at(col)] + (q - static_cast<uint64_t>(zeta_val(e))));
        }
        bool bad = false;
        for (int64_t k : touched) {
            if (d == 2) {
                const int64_t w = whole[at(k)];
                bad |= (w & 1) || ((static_cast<int64_t>(sum[at(k)]) + (w >> 1)) & 1);
                whole[at(k)] = 0;
            } else {
                bad |= sum[at(k)] != 0;
            }
            sum[at(k)] = 0;
            seen[at(k)] = 0;
        }
        // (D1), one row of the symmetric matrix at a time.  Its diagonal is a part of (D2) at q = 2.
        if (!bad && halves.size() > 1)
            std::sort(halves.begin(), halves.end(), [](const Half& x, const Half& y) { return x.column < y.column; });
        for (size_t lo = 0; lo < halves.size() && !bad;) {
            size_t hi = lo;
            touched.clear();
            for (; hi < halves.size() && halves[hi].column == halves[lo].column; ++hi) {
                const Half& h = halves[hi];
                const uint64_t f = d == 2 ? 1 : mod.mul(h.weight, static_cast<uint64_t>(kappa_val(h.entry)));
                for (size_t e = h.entry + (d == 2); e < at(kappa_ptr(h.run + 1)); ++e) {
                    const int64_t col = kappa_col(e);
                    touch(col);
                    sum[at(col)] = d == 2 ? sum[at(col)] ^ 1
                                          : mod.reduce(sum[at(col)] + f * static_cast<uint64_t>(kappa_val(e)));
                }
            }
            for (int64_t k : touched) {
                bad |= sum[at(k)] != 0;
                sum[at(k)] = 0;
                seen[at(k)] = 0;
            }
            lo = hi;
        }
        random[j] = bad;
    }

    // The noiseless values read every axis.
    bool exact = true;
    I64 ninth(d == 3 ? n_real : 0);
    for (size_t j = 0; j < n_real; ++j) reference[j] = d == 2 ? mod_floor(2 * c(j), 8) : c(j);
    const uint64_t inv12 = d > 3 ? mod.inverse(static_cast<uint32_t>(12 % q)) : 0;
    for (size_t g = 0; g < n_axes; ++g) {
        const int64_t w = axis_sign(g);
        const uint64_t phase = static_cast<uint64_t>(b(g));
        for (size_t e = at(img_ptr(g)); e < at(img_ptr(g + 1)); ++e) {
            int64_t& r = reference[at(img_tgt(e))];
            const uint64_t s = mod.reduce(q - static_cast<uint64_t>(img_val(e)));
            if (d == 2) {
                r = mod_floor(r + mod_floor(w, 8) * (2 * static_cast<int64_t>(phase & 1) - 1), 8);
            } else if (d == 3) {
                r = mod_floor(r - mod_floor(w, 3) * static_cast<int64_t>(s * (1 + phase * phase)), 3);
                int64_t& t = ninth[at(img_tgt(e))];
                t = mod_floor(t + mod_floor(w, 9) * static_cast<int64_t>(s * s * s % 9), 9);
            } else {
                const uint64_t cubic = mod.mul(mod.mul(mod.mul(s, s), s), inv12);
                const uint64_t square = mod.mul(mod.mul(mod.mul(s, phase), phase), half);
                r = mod.reduce(static_cast<uint64_t>(r) +
                               static_cast<uint64_t>(mod_floor(w, d)) * mod.reduce(cubic + q - square));
            }
        }
    }
    for (size_t j = 0; j < n_real; ++j) {
        if (d == 2) {
            exact &= random[j] || reference[j] % 4 == 0;
            reference[j] = random[j] ? 0 : reference[j] / 4;
        } else if (d == 3 && n_axes) {
            exact &= random[j] || ninth[j] % 3 == 0;
            reference[j] = mod_floor(reference[j] - ninth[j] / 3, 3);
        }
    }
    return {{std::move(random), std::move(reference), exact}};
}


// sdim.magic._build_model.  table[i] numbers the distinct tables, -1 for a gate without one, and table_reads[k]
// says whether a row of its table has a coefficient on probe k.  The row of a probe with shift is empty.  Gates from merge_before on stay separate.
// Returns the arrays of MagicModel, the rows as probe indices, and the tables in the order of the model.
std::optional<Model> magic_model(int64_t d, int64_t n_real, In probe_start, In row_ptr, In row_tgt, In row_val, Flags seen, Flags shift,
                                             Floats prob, Floats pi, In table, Flags table_reads, bool merge, In instruction,
                       int64_t merge_before) {
    const size_t n_gates = prob.shape(0), n_probes = seen.shape(0);
    const int64_t probes = static_cast<int64_t>(n_probes);
    if (d < 2 || d >= int64_t{1} << 31 || pi.shape(0) != n_gates || table.shape(0) != n_gates ||
        instruction.shape(0) != n_gates || table_reads.shape(0) != n_probes || shift.shape(0) != n_probes ||
        probe_start.shape(0) != n_gates + 1 ||
        !within(probe_start, 0, probes + 1) || !is_csr(row_ptr, n_probes, row_tgt, row_val) || !within(row_val, 1, d) ||
        !within(table, -1, static_cast<int64_t>(n_gates)))
        return {};
    for (size_t i = 0; i < n_gates; ++i)
        if (probe_start(i + 1) < probe_start(i)) return {};
    const Mod mod(static_cast<uint64_t>(d));
    struct Line {
        size_t probe;
        uint32_t scale;
        int64_t gates;
    };
    std::vector<Line> lines;
    std::vector<double> probability;
    I64 ones, group, higher;
    std::vector<std::pair<uint64_t, int64_t>> hashes(64, {0, -1});
    const auto start = [&](size_t probe) { return at(row_ptr(probe)); };
    const auto line_of = [&](size_t probe) {
        const size_t a = start(probe), size = start(probe + 1) - a;
        const uint32_t scale = row_val(a) == 1 ? 1 : mod.inverse(static_cast<uint32_t>(row_val(a)));
        const auto scaled = [&](size_t e, uint32_t f) {
            return f == 1 ? static_cast<uint32_t>(row_val(e)) : mod.mul(static_cast<uint64_t>(row_val(e)), f);
        };
        uint64_t key = size;
        for (size_t e = a; e < a + size; ++e) {
            key = (key ^ (static_cast<uint64_t>(row_tgt(e)) << 32 | scaled(e, scale))) * 0x9e3779b97f4a7c15ull;
            key ^= key >> 29;
        }
        if (2 * (lines.size() + 1) > hashes.size()) {
            std::vector<std::pair<uint64_t, int64_t>> old(4 * hashes.size(), {0, -1});
            old.swap(hashes);
            for (const auto& h : old) {
                if (h.second < 0) continue;
                size_t place = h.first & (hashes.size() - 1);
                while (hashes[place].second >= 0) place = (place + 1) & (hashes.size() - 1);
                hashes[place] = h;
            }
        }
        size_t place = key & (hashes.size() - 1);
        for (; hashes[place].second >= 0; place = (place + 1) & (hashes.size() - 1)) {
            if (hashes[place].first != key) continue;
            const Line& other = lines[at(hashes[place].second)];
            const size_t b = start(other.probe);
            if (start(other.probe + 1) - b != size) continue;
            size_t e = 0;
            while (e < size && row_tgt(a + e) == row_tgt(b + e) && scaled(a + e, scale) == scaled(b + e, other.scale)) ++e;
            if (e == size) return hashes[place].second;
        }
        hashes[place] = {key, static_cast<int64_t>(lines.size())};
        lines.push_back({probe, scale, 0});
        return static_cast<int64_t>(lines.size()) - 1;
    };
    I64 ranks;
    for (size_t i = 0; i < n_gates; ++i) {
        const size_t a = at(probe_start(i)), b = at(probe_start(i + 1));
        size_t rank = 0, only = 0;
        bool reads = false;
        for (size_t k = a; k < b; ++k)
            if (seen(k)) {
                ++rank;
                only = k;
                reads |= table_reads(k);
            }
        if (!rank || prob(i) <= 0.0 || (table(i) >= 0 && rank < b - a && !reads)) continue;
        if (merge && rank == 1 && table(i) < 0 && instruction(i) < merge_before) {
            if (shift(only) || row_ptr(only + 1) == row_ptr(only)) return {};
            const int64_t line = line_of(only);
            if (at(line) == probability.size())
                probability.push_back(pi(i));
            else
                probability[at(line)] = merge_probabilities(probability[at(line)], pi(i));
            ++lines[at(line)].gates;
            ones.push_back(static_cast<int64_t>(i));
            group.push_back(line);
        } else {
            higher.push_back(static_cast<int64_t>(i));
            ranks.push_back(static_cast<int64_t>(table(i) >= 0 ? b - a : rank));
        }
    }
    const size_t n_lines = lines.size();
    I64 generator_ptr{0}, source_ptr{0}, table_index(n_lines, -1), row_probe, tables;
    std::unordered_map<int64_t, int64_t> table_place;
    I64 f_ptr{0}, f_target, f_value, tau_ptr{0}, tau_axis, tau_value;
    const auto write_row = [&](size_t probe, uint32_t scale) {
        for (size_t e = start(probe); e < start(probe + 1) && !shift(probe); ++e) {
            const int64_t value = scale == 1 ? row_val(e) : mod.mul(static_cast<uint64_t>(row_val(e)), scale);
            if (row_tgt(e) < n_real) {
                f_target.push_back(row_tgt(e));
                f_value.push_back(value);
            } else {
                tau_axis.push_back(row_tgt(e) - n_real);
                tau_value.push_back(value);
            }
        }
        f_ptr.push_back(static_cast<int64_t>(f_target.size()));
        tau_ptr.push_back(static_cast<int64_t>(tau_axis.size()));
        row_probe.push_back(static_cast<int64_t>(probe));
    };
    for (const Line& line : lines) {
        write_row(line.probe, line.scale);
        generator_ptr.push_back(generator_ptr.back() + 1);
        source_ptr.push_back(source_ptr.back() + line.gates);
    }
    I64 source_gate(ones.size()), next(source_ptr.begin(), source_ptr.end());
    for (size_t k = 0; k < ones.size(); ++k) source_gate[at(next[at(group[k])]++)] = ones[k];
    for (size_t k = 0; k < higher.size(); ++k) {
        const size_t i = at(higher[k]);
        int64_t place = -1;
        if (table(i) >= 0) {
            const auto found = table_place.emplace(table(i), static_cast<int64_t>(tables.size()));
            if (found.second) tables.push_back(higher[k]);
            place = found.first->second;
        }
        table_index.push_back(place);
        probability.push_back(pi(i));
        for (size_t p = at(probe_start(i)); p < at(probe_start(i + 1)); ++p)
            if (table(i) >= 0 || seen(p)) write_row(p, 1);
        generator_ptr.push_back(generator_ptr.back() + ranks[k]);
        source_ptr.push_back(source_ptr.back() + 1);
        source_gate.push_back(higher[k]);
    }
    return {{std::move(probability), std::move(generator_ptr), std::move(table_index), std::move(tables),
             std::move(f_ptr), std::move(f_target), std::move(f_value), std::move(tau_ptr), std::move(tau_axis),
             std::move(tau_value), std::move(row_probe), std::move(source_ptr), std::move(source_gate)}};
}

// sdim.magic._chain_rows: (row_ptr, row_tgt, row_val, rotates).
Made<I64, I64, I64, Flag8> magic_chain_rows(int64_t d, int64_t n_real, In f_ptr, In f_target, In f_value, In tau_ptr, In tau_axis,
                            In tau_value, In position, In ch_end, In useful_end, In live_prefix) {
    const size_t n_pos = position.shape(0);
    const int64_t axes = static_cast<int64_t>(n_pos);
    if (d < 2 || d >= int64_t{1} << 31 || !f_ptr.shape(0)) return {};
    const size_t n_rows = f_ptr.shape(0) - 1;
    if (!is_csr(f_ptr, n_rows, f_target, f_value) || !is_csr(tau_ptr, n_rows, tau_axis, tau_value) ||
        !within(tau_axis, 0, axes) || !within(position, 0, axes) || ch_end.shape(0) != n_pos ||
        useful_end.shape(0) != n_pos || live_prefix.shape(0) != n_pos + 1 || !within(ch_end, 0, axes + 1))
        return {};
    I64 row_ptr(n_rows + 1), row_tgt, row_val;
    std::vector<uint8_t> rotates(n_rows);
    row_tgt.reserve(f_target.shape(0) + tau_axis.shape(0));
    row_val.reserve(f_target.shape(0) + tau_axis.shape(0));
    std::vector<std::pair<int64_t, int64_t>> chain;
    for (size_t r = 0; r < n_rows; ++r) {
        for (size_t e = at(f_ptr(r)); e < at(f_ptr(r + 1)); ++e) {
            row_tgt.push_back(f_target(e));
            row_val.push_back(mod_floor(f_value(e), d));
        }
        chain.clear();
        for (size_t e = at(tau_ptr(r)); e < at(tau_ptr(r + 1)); ++e) {
            const int64_t p = position(at(tau_axis(e)));
            if (p < useful_end(at(p))) chain.emplace_back(p, mod_floor(tau_value(e), d));
        }
        std::stable_sort(chain.begin(), chain.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        // The prefix sums along each chain: a piece with a non-zero sum that holds a live position rotates.
        int64_t total = 0;
        bool any = false;
        for (size_t k = 0; k < chain.size() && !any; ++k) {
            const size_t p = at(chain[k].first);
            if (k == 0 || ch_end(p) != ch_end(at(chain[k - 1].first))) total = 0;
            total = (total + chain[k].second) % d;
            const bool last = k + 1 == chain.size() || ch_end(at(chain[k + 1].first)) != ch_end(p);
            const int64_t stop = last ? ch_end(p) : chain[k + 1].first;
            any = total && live_prefix(at(stop)) > live_prefix(p);
        }
        rotates[r] = any;
        if (any)
            for (const auto& c : chain) {
                row_tgt.push_back(n_real + c.first);
                row_val.push_back(c.second);
            }
        row_ptr[r + 1] = static_cast<int64_t>(row_tgt.size());
    }
    return {{std::move(row_ptr), std::move(row_tgt), std::move(row_val), std::move(rotates)}};
}

// The generators of sdim.magic._sampler_arrays: (gens, generators of each mechanism, their sizes, targets,
// values and the mechanism of each entry).
Made<I64, I64, I64, I64, I64, I64> magic_generators(In generator_ptr, In table_index, In f_ptr, Flags rotates, In row_ptr, In row_tgt,
                            In row_val) {
    if (!generator_ptr.shape(0) || !f_ptr.shape(0)) return {};
    const size_t n_mech = generator_ptr.shape(0) - 1, n_rows = f_ptr.shape(0) - 1;
    if (table_index.shape(0) != n_mech || rotates.shape(0) != n_rows || !is_csr(row_ptr, n_rows, row_tgt, row_val) ||
        generator_ptr(0) != 0 || generator_ptr(n_mech) != static_cast<int64_t>(n_rows))
        return {};
    for (size_t m = 0; m < n_mech; ++m)
        if (generator_ptr(m + 1) < generator_ptr(m)) return {};
    I64 gens, counts(n_mech), sizes, tgt, val, owner;
    for (size_t m = 0; m < n_mech; ++m)
        for (size_t r = at(generator_ptr(m)); r < at(generator_ptr(m + 1)); ++r) {
            if (table_index(m) < 0 && f_ptr(r + 1) == f_ptr(r) && !rotates(r)) continue;
            gens.push_back(static_cast<int64_t>(r));
            ++counts[m];
            sizes.push_back(row_ptr(r + 1) - row_ptr(r));
            for (size_t e = at(row_ptr(r)); e < at(row_ptr(r + 1)); ++e) {
                tgt.push_back(row_tgt(e));
                val.push_back(row_val(e));
                owner.push_back(static_cast<int64_t>(m));
            }
        }
    return {{std::move(gens), std::move(counts), std::move(sizes), std::move(tgt), std::move(val), std::move(owner)}};
}

// sdim.magic._record_rows, with the targets as (record, target, coefficient) in target order.
Made<I64, I64, I64, I64, I64, I64, I64> record_rows(In gid, int64_t n_real, In record, In target, In value, In parent, int64_t d) {
    const size_t n_ops = gid.shape(0), n_axes = parent.shape(0), n_terms = record.shape(0);
    if (d < 2 || d >= int64_t{1} << 31 || target.shape(0) != n_terms || value.shape(0) != n_terms) return {};
    I64 rec_of_op(n_ops, -1), child(n_axes, -1);
    int64_t n_recs = 0, axis = 0;
    for (size_t op = 0; op < n_ops; ++op)
        if (gid(op) == kM || gid(op) == kMX) rec_of_op[op] = n_recs++;
    for (size_t op = 0; op < n_ops; ++op)
        if (gid(op) == kT || gid(op) == kTInv) rec_of_op[op] = n_recs + axis++;
    if (axis != static_cast<int64_t>(n_axes) || !within(record, 0, n_recs) || !within(value, 0, d)) return {};
    for (size_t g = 0; g < n_axes; ++g) {
        if (parent(g) < -1 || parent(g) >= static_cast<int64_t>(g)) return {};
        if (parent(g) >= 0) child[at(parent(g))] = static_cast<int64_t>(g);
    }
    I64 ptr(at(n_recs) + n_axes + 1);
    for (size_t k = 0; k < n_terms; ++k) ++ptr[at(record(k)) + 1];
    for (size_t r = 0; r < at(n_recs); ++r) ptr[r + 1] += ptr[r];
    I64 tgt(n_terms), coef(n_terms), next(ptr.begin(), ptr.end());
    for (size_t k = 0; k < n_terms; ++k) {
        const size_t e = at(next[at(record(k))]++);
        tgt[e] = target(k);
        coef[e] = value(k);
    }
    I64 chain_ptr(ptr), chain_tgt(tgt), chain_coef(coef);
    for (size_t g = 0; g < n_axes; ++g) {
        const int64_t own = n_real + static_cast<int64_t>(g);
        tgt.push_back(own);
        coef.push_back(1);
        ptr[at(n_recs) + g + 1] = static_cast<int64_t>(tgt.size());
        chain_tgt.push_back(own);
        chain_coef.push_back(1);
        if (child[g] >= 0) {
            chain_tgt.push_back(n_real + child[g]);
            chain_coef.push_back(d - 1);
        }
        chain_ptr[at(n_recs) + g + 1] = static_cast<int64_t>(chain_tgt.size());
    }
    return {{std::move(rec_of_op), std::move(ptr), std::move(tgt), std::move(coef), std::move(chain_ptr),
             std::move(chain_tgt), std::move(chain_coef)}};
}

// The same for Python.  targets is a list of dicts {record: coefficient}, or (their number, record, target, coefficient),
// and parents a list of ints.
nb::object magic_records(In gid, nb::object targets, nb::list parents, int64_t d) {
    const bool flat = nb::isinstance<nb::tuple>(targets);
    if ((!flat && !PyList_CheckExact(targets.ptr())) || d < 2 || d >= int64_t{1} << 31) return nb::none();
    const auto integer = [](PyObject* value, int64_t& out) {
        if (!PyLong_CheckExact(value)) return false;
        int overflow = 0;
        out = PyLong_AsLongLongAndOverflow(value, &overflow);
        return overflow == 0;
    };
    I64 parent(parents.size());
    for (size_t g = 0; g < parent.size(); ++g)
        if (!integer(PyList_GET_ITEM(parents.ptr(), static_cast<Py_ssize_t>(g)), parent[g])) return nb::none();
    if (flat)
        return python_value(record_rows(gid, nb::cast<int64_t>(targets[0]), nb::cast<In>(targets[1]), nb::cast<In>(targets[2]),
                                        nb::cast<In>(targets[3]), parent, d));
    const size_t n_real = nb::len(targets);
    I64 record, target, value;
    for (size_t t = 0; t < n_real; ++t) {
        PyObject* row = PyList_GET_ITEM(targets.ptr(), static_cast<Py_ssize_t>(t));
        if (!PyDict_CheckExact(row)) return nb::none();
        PyObject *key, *entry;
        Py_ssize_t place = 0;
        while (PyDict_Next(row, &place, &key, &entry)) {
            int64_t r, c;
            if (!integer(key, r) || !integer(entry, c)) return nb::none();
            record.push_back(r);
            target.push_back(static_cast<int64_t>(t));
            value.push_back(mod_floor(c, d));
        }
    }
    return python_value(record_rows(gid, static_cast<int64_t>(n_real), record, target, value, parent, d));
}

// sdim.magic._gauge_rows.  kinds holds the numbers of a start, a reset and a record.
std::optional<GaugeRows> magic_gauge_rows(int64_t d, int64_t n_real, int64_t n_axes, int64_t n_qudits, int64_t gauge_end, bool compress,
                            In ptr, In tgt, In val, In rep, In events, In gid, In qa, In instruction,
                            std::array<int64_t, 3> kinds) {
    const int64_t n_probes = static_cast<int64_t>(ptr.shape(0)) - 1, n_ops = static_cast<int64_t>(gid.shape(0));
    const int64_t n_events = static_cast<int64_t>(events.shape(0)), n_rows = n_real + n_axes;
    if (d < 2 || d >= int64_t{1} << 31 || n_real < 0 || n_axes < 0 || n_qudits < 0 || gauge_end > n_probes ||
        gauge_end != n_axes + n_qudits + n_events || !is_csr(ptr, at(n_probes), tgt, val) ||
        rep.shape(0) != at(n_probes) || !within(tgt, 0, n_rows) || !within(val, 1, d) || !within(events, 0, n_ops) ||
        qa.shape(0) != gid.shape(0) || instruction.shape(0) != gid.shape(0))
        return {};
    I64 cptr{0}, live;
    const int64_t begin = ptr(at(n_axes)), end = ptr(at(gauge_end));
    I64 ctgt(tgt.data() + begin, tgt.data() + end), cval(val.data() + begin, val.data() + end);
    for (int64_t k = n_axes; k < gauge_end; ++k) {
        const int64_t a = ptr(at(k)) - begin, b = ptr(at(k) + 1) - begin, event = k - n_axes;
        if (a == b) continue;
        cptr.push_back(b);
        live.push_back(event);
        // A record writes x and the others -x, or z for M_X.
        if (d != 2 && event >= n_qudits && gid(at(events(at(event - n_qudits)))) == kM)
            for (int64_t e = a; e < b; ++e) cval[at(e)] = d - cval[at(e)];
    }
    int64_t n_found = static_cast<int64_t>(live.size());
    I64 kept;
    if (compress) {
        n_found = 0;
        for (size_t k = 0; k < rep.shape(0); ++k) n_found += rep(k) >= 0;
        kept = column_basis(cptr.data(), live.size(), ctgt.data(), cval.data(), static_cast<uint32_t>(d));
    } else {
        for (int64_t k = 0; k < n_found; ++k) kept.push_back(k);
    }
    I64 start(at(n_rows) + 1);
    for (int64_t c : kept)
        for (int64_t e = cptr[at(c)]; e < cptr[at(c) + 1]; ++e) ++start[at(ctgt[at(e)]) + 1];
    for (size_t r = 0; r < at(n_rows); ++r) start[r + 1] += start[r];
    const int64_t split = start[at(n_real)];
    I64 zeta_ptr(start.begin(), start.begin() + n_real + 1), kappa_ptr(start.begin() + n_real, start.end());
    for (int64_t& p : kappa_ptr) p -= split;
    I64 zeta_col(at(split)), zeta_val(at(split)), kappa_col(at(start.back() - split)), kappa_val(kappa_col.size());
    I64 kind, from, qudit;
    for (size_t k = 0; k < kept.size(); ++k) {
        const size_t c = at(kept[k]);
        for (int64_t e = cptr[c]; e < cptr[c + 1]; ++e) {
            const int64_t place = start[at(ctgt[at(e)])]++;
            (place < split ? zeta_col[at(place)] : kappa_col[at(place - split)]) = static_cast<int64_t>(k);
            (place < split ? zeta_val[at(place)] : kappa_val[at(place - split)]) = cval[at(e)];
        }
        const int64_t event = live[c];
        if (event < n_qudits) {
            kind.push_back(kinds[0]);
            from.push_back(-1);
            qudit.push_back(event);
        } else {
            const size_t op = at(events(at(event - n_qudits)));
            kind.push_back(gid(op) == kReset ? kinds[1] : kinds[2]);
            from.push_back(instruction(op));
            qudit.push_back(qa(op));
        }
    }
    return {{std::move(cptr), std::move(ctgt), std::move(cval), n_found, std::move(zeta_ptr), std::move(zeta_col),
             std::move(zeta_val), std::move(kappa_ptr), std::move(kappa_col), std::move(kappa_val), std::move(kind),
             std::move(from), std::move(qudit)}};
}

std::vector<int64_t> list_ints(const nb::object& list) {
    std::vector<int64_t> out(nb::len(list));
    for (size_t i = 0; i < out.size(); ++i) out[i] = nb::cast<int64_t>(nb::handle(PyList_GET_ITEM(list.ptr(), static_cast<Py_ssize_t>(i))));
    return out;
}

std::vector<double> list_doubles(const nb::object& list) {
    std::vector<double> out(nb::len(list));
    for (size_t i = 0; i < out.size(); ++i) out[i] = nb::cast<double>(nb::handle(PyList_GET_ITEM(list.ptr(), static_cast<Py_ssize_t>(i))));
    return out;
}

// sdim.magic._table_rows of noise gates, whose params are at block_of in `params`.
nb::object python_noise_rows(int64_t d, int64_t n_qudits, const I64& gate, const I64& q0, const I64& q1, const I64& block_of,
                             const nb::object& params, const I64& ir_index) {
    const auto list = [](const I64& a) {
        nb::list out = nb::steal<nb::list>(PyList_New(static_cast<Py_ssize_t>(a.size())));
        if (!out.is_valid()) throw nb::python_error();
        for (size_t i = 0; i < a.size(); ++i) {
            PyObject* const x = PyLong_FromLongLong(a[i]);
            if (x == nullptr) throw nb::python_error();
            PyList_SET_ITEM(out.ptr(), static_cast<Py_ssize_t>(i), x);
        }
        return out;
    };
    return nb::module_::import_("sdim.magic").attr("_table_rows")(d, n_qudits, list(gate), list(q0), list(q1), list(block_of), params,
                                                                  list(ir_index));
}

// The rows of sdim.dem._noise_rows, a gate in each.
struct Noise {
    NoiseRowInts row;
    I64 gate_id, ir_index;      // of each gate
    nb::object lists;           // the rows themselves when a gate has class keys or a table

    // The lists for Python, made once.  The numbers go then.
    nb::object python();
    // `noise_rows` calls noise_rows_core for the gates, and `table_rows` has sdim.magic._table_rows read them when one has a table.
    // False where a gate has to raise.
    template <class Rows, class Tables>
    bool read(Rows&& noise_rows, Tables&& table_rows) {
        row.only = true;
        const bool plain = !noise_rows(&row).is_none();
        if (plain && !row.classes) return true;
        lists = row.classes ? noise_rows(nullptr) : nb::object(nb::none());
        if (lists.is_none()) lists = table_rows();
        if (lists.is_none()) return false;
        row.q0 = list_ints(lists[2]);
        row.q1 = list_ints(lists[3]);
        row.codes = list_ints(lists[5]);
        row.prob = list_doubles(lists[6]);
        row.pi = list_doubles(lists[7]);
        row.gate = list_ints(lists[9]);
        return true;
    }
};

nb::object Noise::python() {
    if (lists.is_valid()) return lists;
    static const char* const names[4] = {"d", "f", "p", "d2"};
    const size_t n = row.codes.size();
    nb::object channel[4], code[4], lists[10];
    for (int c = 0; c < 4; ++c) {
        channel[c] = nb::steal(PyUnicode_InternFromString(names[c]));
        code[c] = nb::steal(PyLong_FromLong(c));
        if (!channel[c].is_valid() || !code[c].is_valid()) throw nb::python_error();
    }
    for (nb::object& list : lists) {
        list = nb::steal(PyList_New(static_cast<Py_ssize_t>(n)));
        if (!list.is_valid()) throw nb::python_error();
    }
    const auto put = [&](int c, size_t r, PyObject* value) {
        if (value == nullptr) throw nb::python_error();
        PyList_SET_ITEM(lists[c].ptr(), static_cast<Py_ssize_t>(r), value);
    };
    // Gates that follow each other mostly have the same probability, and then share a float.
    nb::object shared[2];
    const auto number = [&](int c, const std::vector<double>& x, size_t r) {
        if (r == 0 || std::memcmp(&x[r], &x[r - 1], sizeof(double)) != 0) shared[c] = nb::steal(PyFloat_FromDouble(x[r]));
        if (!shared[c].is_valid()) throw nb::python_error();
        return nb::object(shared[c]).release().ptr();
    };
    for (size_t r = 0; r < n; ++r) {
        const size_t gate = at(row.gate[r]), kind = at(row.codes[r]);
        put(0, r, PyLong_FromLongLong(ir_index[gate]));
        put(1, r, PyLong_FromLongLong(gate_id[gate]));
        put(2, r, PyLong_FromLongLong(row.q0[r]));
        put(3, r, PyLong_FromLongLong(row.q1[r]));
        put(4, r, channel[kind].inc_ref().ptr());
        put(5, r, code[kind].inc_ref().ptr());
        put(6, r, number(0, row.prob, r));
        put(7, r, number(1, row.pi, r));
        put(8, r, nb::none().release().ptr());
        put(9, r, PyLong_FromLongLong(row.gate[r]));
    }
    nb::object made = nb::steal(PyTuple_New(10));
    if (!made.is_valid()) throw nb::python_error();
    for (int c = 0; c < 10; ++c) PyTuple_SET_ITEM(made.ptr(), c, lists[c].release().ptr());
    if (!this->lists.is_valid()) {
        this->lists = made;
        row = {};
        I64().swap(gate_id);
        I64().swap(ir_index);
    }
    return this->lists;
}

// A circuit as read_store gives it.
struct Store {
    I64 gid, qa, qb, mul_a, mul_inv, instruction, t_op, t_sign, t_qudit, t_parent;
    I64 noise;                      // rows of three
    I64 record, target, coef;
    nb::object sources;             // the names of the T gates
    Noise rows;
    int64_t n_det, n_obs;
    nb::object det_labels, obs_labels;
};

// The ops of a gate that sdim.magic splits, as expand gives them.
struct Part {
    int64_t gate, qudit, target, scalar, weight;
    nb::object name;
};
struct Parts {
    nb::object key;         // held, so that its address stays its own
    std::vector<Part> parts;
};
Parts parts_of(nb::object key) {
    Parts out;
    for (nb::handle part : key)
        out.parts.push_back({nb::cast<int64_t>(part[0]), nb::cast<int64_t>(part[1]), nb::cast<int64_t>(part[2]),
                             nb::cast<int64_t>(part[3]), nb::cast<int64_t>(part[4]), nb::borrow(part[5])});
    out.key = std::move(key);
    return out;
}

// What sdim.magic._Sweep._parse makes of a circuit held as an _OperationStore: (gid, qa, qb, mul_a, mul_inv,
// instruction, the T gates as (op, weight, name, qudit, parent), the noise gates as (instruction, ops before, IR index),
// the rows of sdim.dem._noise_rows, the counts and labels of the detectors and observables, and the records
// that they read as (record, target, coefficient)).  None where _parse takes another path or raises, and for
// every gate whose id is set in `refused`.  expand(gate, qudit, target, params) gives the ops of the gates from
// 25 on that are not annotations (see sdim.magic._store_expander), and names holds the names of T and T_INV.
std::optional<Store> read_store(nb::handle blocks, int64_t n_qudits, nb::handle dimension, int64_t d, nb::handle resolve,
                       Flags refused, int64_t n1_id, double den1, double den2, double den4, nb::handle class_rows,
                       nb::handle expand, nb::tuple names, bool tables) {
    Plain ends, ids, kinds, qudits, targets;
    // The operations of a circuit as (list, class, names), see instruction_columns, or its store.
    const bool listed = PyTuple_CheckExact(blocks.ptr()) && PyTuple_GET_SIZE(blocks.ptr()) == 3;
    const nb::object params = listed
        ? instruction_columns(blocks[0], blocks[1], blocks[2], ends, ids, kinds, qudits, targets)
        : block_columns(blocks, ends, ids, kinds, qudits, targets, true);
    if (params.is_none()) return {};
    const size_t n_blocks = ends.size(), count = qudits.size();
    if (ids.size() != n_blocks || kinds.size() != n_blocks || targets.size() != count) return {};
    I64 gates(count);
    std::unique_ptr<bool[]> none(new bool[2 * count + 1]);
    size_t start = 0;
    for (size_t b = 0; b < n_blocks; ++b) {
        if (ids[b] < 0 || at(ids[b]) >= refused.shape(0) || refused(at(ids[b])) || ends[b] < static_cast<int64_t>(start) ||
            at(ends[b]) > count)
            return {};
        for (; start < at(ends[b]); ++start) {
            gates[start] = ids[b];
            none[start] = !(kinds[b] & 1);
            none[count + start] = !(kinds[b] & 2);
        }
    }
    if (start != count) return {};
    NoiseSplit split;
    if (split_noise_core(gates.data(), qudits.data(), targets.data(), none.get(), none.get() + count, count, n_qudits,
                         split, nullptr) != 0)
        return {};
    const size_t n_noise = split.noise_at.size();
    I64 noise_gid(n_noise), noise_q(n_noise), noise_t(n_noise), block_of(n_noise), noise(3 * n_noise);
    for (size_t k = 0; k < n_noise; ++k) {
        const size_t i = at(split.noise_at[k]);
        if (none[i] || (gates[i] != n1_id && none[count + i])) return {};
        noise_gid[k] = gates[i];
        noise_q[k] = qudits[i];
        noise_t[k] = targets[i];
        block_of[k] = std::upper_bound(ends.begin(), ends.end(), split.noise_at[k]) - ends.begin();
        if (gates[i] != n1_id && mod_floor(noise_q[k], n_qudits) == mod_floor(noise_t[k], n_qudits)) return {};
        noise[3 * k] = split.noise_at[k];       // the ops before it follow below
        noise[3 * k + 2] = split.ir_index[k];
    }
    Noise rows;
    const auto noise_rows = [&](NoiseRowInts* numbers) {
        return noise_rows_core(span(noise_gid), span(noise_q), span(noise_t), span(block_of), params.ptr(),
                               span(split.ir_index), n1_id, n_qudits, den1, den2, den4, numbers, class_rows.ptr());
    };
    const auto table_rows = [&] {
        return !tables ? nb::object(nb::none()) : python_noise_rows(d, n_qudits, noise_gid, noise_q, noise_t, block_of, params, kept(split.ir_index));
    };
    if (!rows.read(noise_rows, table_rows)) return {};
    rows.gate_id = std::move(noise_gid);
    rows.ir_index = kept(split.ir_index);
    StoreIr ir;
    StoreTerms terms;
    if (!store_ir_core(span(ends), span(ids), span(kinds), params.ptr(), span(qudits), span(targets), n_qudits, dimension,
                       nb::none(), ir, true) ||
        !store_terms_core(span(ends), span(ids), params.ptr(), span(ir.detector_at), span(ir.detector_seen), resolve,
                          terms) ||
        !terms.error.is_none())
        return {};
    // The IR holds every gate but the identity.
    I64 gid, qa, qb, scalar, instruction, t_op, t_sign, t_qudit, t_parent, last(at(n_qudits), -1);
    nb::list sources = made_or_throw<nb::list>(PyList_New(0));
    const auto push = [&](int64_t g, int64_t a, int64_t b, int64_t c, size_t from) {
        gid.push_back(g);
        qa.push_back(a);
        qb.push_back(b);
        scalar.push_back(c);
        instruction.push_back(static_cast<int64_t>(from));
    };
    const auto push_t = [&](int64_t q, int64_t weight, nb::handle name, size_t from) {
        t_op.push_back(static_cast<int64_t>(gid.size()));
        t_sign.push_back(weight);
        t_qudit.push_back(q);
        t_parent.push_back(last[at(q)]);
        last[at(q)] = static_cast<int64_t>(t_op.size()) - 1;
        sources.append(name);
        push(weight > 0 ? kT : kTInv, q, -1, -1, from);
    };
    std::unordered_map<PyObject*, Parts> expanded;
    // The ops of record-controlled Paulis: their place, the slot of the record and the power.
    I64 fed_op, fed_power, record_op;
    std::vector<std::pair<int64_t, int64_t>> slots;     // (record, slot) in order of slot
    std::unordered_map<int64_t, int64_t> slot_of;
    size_t row = 0, block = 0, noise_seen = 0;
    for (size_t i = 0; i < count; ++i) {
        const int64_t g = gates[i];
        while (at(ends[block]) <= i) ++block;
        if (g == 0) continue;
        if (4 * row + 3 >= ir.ir.size()) return {};
        const int64_t* r = ir.ir.data() + 4 * row++;
        const int64_t q = r[1];
        const bool inside = q >= 0 && q < n_qudits;
        if (g == 17 || g == 18) {
            noise[3 * noise_seen++ + 1] = static_cast<int64_t>(gid.size());
        } else if (g == kT || g == kTInv) {
            if (!inside) return {};
            push_t(q, g == kT ? 1 : -1, names[g == kT ? 0 : 1], i);
        } else if (g <= kTInv || g == 34 || g == 35 || g == 37 || g == 38 || g == 40) {
            if (g == kReset) {
                if (!inside) return {};
                last[at(q)] = -1;
            }
            if (g == kM || g == kMX) record_op.push_back(static_cast<int64_t>(gid.size()));
            push(g, q, r[2], r[3], i);
        } else if (g == 33) {
            nb::object found = expand(g, q, r[2], nb::borrow(PyList_GET_ITEM(params.ptr(), static_cast<Py_ssize_t>(block))));
            if (found.is_none() || !inside) return {};
            int64_t record = nb::cast<int64_t>(found[0]);
            const int64_t before = static_cast<int64_t>(record_op.size());
            if (record < 0) record += before;
            if (record < 0 || record >= before) return {};
            for (int64_t code = kFeedbackX; code <= kFeedbackZ; ++code) {
                const int64_t power = nb::cast<int64_t>(found[code - kFeedbackX + 1]);
                if (!power) continue;
                const auto place = slot_of.emplace(record, static_cast<int64_t>(slots.size()));
                if (place.second) slots.emplace_back(record, place.first->second);
                fed_op.push_back(static_cast<int64_t>(gid.size()));
                fed_power.push_back(power);
                push(code, q, place.first->second, -1, i);
            }
        } else {
            nb::object found = expand(g, q, r[2], nb::borrow(PyList_GET_ITEM(params.ptr(), static_cast<Py_ssize_t>(block))));
            if (found.is_none()) return {};
            const nb::object key = found[0], on = found[1];
            Parts& ops = expanded[key.ptr()];
            if (!ops.key.is_valid()) {
                ops = parts_of(key);
            }
            int64_t qudit[3] = {-1, -1, -1};
            const bool mapped = !on.is_none();
            if (mapped)
                for (size_t k = 0; k < nb::len(on) && k < 3; ++k) qudit[k] = nb::cast<int64_t>(on[k]);
            for (const Part& part : ops.parts) {
                if (mapped && (part.qudit < 0 || part.qudit > 2 || part.target > 2)) return {};
                const int64_t a = mapped ? qudit[part.qudit] : part.qudit;
                const int64_t b = mapped && part.target >= 0 ? qudit[part.target] : part.target;
                if (a < 0 || a >= n_qudits || (part.target >= 0 && (b < 0 || b >= n_qudits))) return {};
                if (part.weight)
                    push_t(a, part.weight, part.name, i);
                else
                    push(part.gate, a, b, part.scalar, i);
            }
        }
    }
    DemPrep prep;
    if (4 * row != ir.ir.size() || !dem_prep_core(span(gid), span(qa), span(qb), span(scalar), n_qudits, d, prep) ||
        prep.error != 0)
        return {};
    for (int64_t op : t_op) prep.qb[at(op)] = -1;
    for (size_t k = 0; k < fed_op.size(); ++k) {
        prep.qb[at(fed_op[k])] = qb[at(fed_op[k])];
        prep.mul_a[at(fed_op[k])] = fed_power[k];
    }
    for (const auto& s : slots) prep.qb[at(record_op[at(s.first)])] = s.second;
    I64 order(terms.recs.size()), record, target, coef;
    for (size_t k = 0; k < order.size(); ++k) order[k] = static_cast<int64_t>(k);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return terms.tgts[at(a)] < terms.tgts[at(b)]; });
    for (int64_t k : order) {
        if (terms.recs[at(k)] < 0 || terms.recs[at(k)] >= prep.n_recs) return {};
        record.push_back(terms.recs[at(k)]);
        target.push_back(terms.tgts[at(k)]);
        coef.push_back(terms.coefs[at(k)]);
    }
    return Store{std::move(gid), std::move(qa), kept(prep.qb), kept(prep.mul_a), kept(prep.mul_inv),
                 std::move(instruction), std::move(t_op), std::move(t_sign), std::move(t_qudit), std::move(t_parent),
                 std::move(noise), std::move(record), std::move(target), std::move(coef), std::move(sources), std::move(rows),
                 terms.n_det, terms.n_obs, std::move(terms.det_labels), std::move(terms.obs_labels)};
}

// The same of the circuit object, which needs no params for most gates.  Nothing where read_store has to take the circuit, or
// where that would pass on its noise too, and then `passed` is set.
std::optional<Store> read_circuit_core(const HeldCore& held, int64_t n_qudits, int64_t d, nb::handle resolve, int64_t n1_id, double den1,
                                       double den2, double den4, nb::handle class_rows, nb::handle expand, nb::tuple names, bool tables,
                                       bool& passed) {
    const CircuitCore& core = *held.core;
    if (core.qudits() != n_qudits || core.dimension() != d || core.totals().operations >= kMostRuns) return {};
    const Mod mod(static_cast<uint64_t>(d));
    const auto n_ops = static_cast<size_t>(core.totals().operations);
    I64 gid, qa, qb, mul_a, mul_inv, instruction, t_op, t_sign, t_qudit, t_parent, last(at(n_qudits), -1);
    for (I64* a : {&gid, &qa, &qb, &mul_a, &mul_inv, &instruction}) a->reserve(n_ops);
    I64 noise, noise_gid, noise_q, noise_t, block_of, ir_index;
    I64 record_op;                                      // the op of each record, when a FEEDBACK can ask for it
    std::unordered_map<int64_t, int64_t> slot_of;       // of the records that a FEEDBACK reads
    nb::list sources = made_or_throw<nb::list>(PyList_New(0));
    int64_t op_index = 0, ir_seen = 0, measured = 0;    // operations, those that are no identity, and records so far
    const auto push = [&](int64_t g, int64_t a, int64_t b) {
        gid.push_back(g);
        qa.push_back(a);
        qb.push_back(b);
        mul_a.push_back(1);
        mul_inv.push_back(1);
        instruction.push_back(op_index);
    };
    const auto push_t = [&](int64_t q, int64_t weight, nb::handle name) {
        t_op.push_back(static_cast<int64_t>(gid.size()));
        t_sign.push_back(weight);
        t_qudit.push_back(q);
        t_parent.push_back(last[at(q)]);
        last[at(q)] = static_cast<int64_t>(t_op.size()) - 1;
        sources.append(name);
        push(weight > 0 ? kT : kTInv, q, -1);
    };
    const auto object = [&](int32_t slot) { return nb::object(held.objects[static_cast<size_t>(slot)]); };

    // What needs Python, once for each kind of row, and for a Pauli product once for its words.
    const std::vector<CoreKind>& kinds = core.kinds();
    nb::list noise_params = made_or_throw<nb::list>(PyList_New(0));
    I64 noise_block(kinds.size(), -1);
    std::unordered_map<std::string, Parts> expanded;
    const auto split = [&](int32_t kind, const int32_t* w, size_t count) -> const Parts* {
        const CoreKind& k = kinds[static_cast<size_t>(kind)];
        std::string key(reinterpret_cast<const char*>(&kind), sizeof kind);
        if (k.shape == CoreShape::product) key.append(reinterpret_cast<const char*>(w), 4 * count);
        const auto found = expanded.find(key);
        if (found != expanded.end()) return &found->second;
        nb::object params;
        if (k.slot >= 0) {
            params = object(k.slot);
        } else if (k.shape == CoreShape::product) {
            nb::list words = made_or_throw<nb::list>(PyList_New(0));
            for (size_t i = 0; i < count; ++i) words.append(w[i]);
            params = nb::module_::import_("sdim._circuit_object").attr("circuit_core")().attr("_params_of")(k.gate, static_cast<int>(k.shape), words, "", 0.0, 0, "", d);
        } else {
            params = made_or_throw<nb::dict>(PyDict_New());
            if (k.shape == CoreShape::three) params["qudits"] = nb::make_tuple(0, 1, 2);
        }
        nb::object made = expand(k.gate, 0, 1, params);
        if (made.is_none()) return nullptr;
        // The ops of a product name the qudits of the circuit, the others the place among the qudits of the gate.
        if (nb::object(made[1]).is_none() != (k.shape == CoreShape::product)) return nullptr;
        return &expanded.emplace(std::move(key), parts_of(nb::object(made[0]))).first->second;
    };
    std::unordered_map<int32_t, std::array<int64_t, 2>> fed;       // the powers of X and Z of each kind of FEEDBACK

    // The terms of the detectors and of the observables, and those that a text gives, which are read together at the end.
    struct Sums {
        I64 record, target, coef;
        int64_t count = 0;
    } sums[2];
    struct Text {
        int64_t target, seen;
        int32_t slot;
        size_t place;       // among the terms
        bool logical;
    };
    std::vector<Text> texts;
    const auto sum = [&](const CoreKind& k, const int32_t* w, size_t count) {
        Sums& to = sums[k.gate == kCoreObservable];
        if (k.slot >= 0 || k.shape == CoreShape::none) {
            texts.push_back({to.count++, measured, k.slot, to.record.size(), k.gate == kCoreObservable});
            return k.slot >= 0;
        }
        const size_t first = to.record.size(), step = k.shape == CoreShape::terms ? 2 : 1;
        for (size_t i = 0; i < count; i += step) {
            const int64_t record = measured + w[i], c = step == 2 ? w[i + 1] : 1;
            size_t e = first;
            while (e < to.record.size() && to.record[e] != record) ++e;
            if (e < to.record.size()) {
                to.coef[e] = (to.coef[e] + c) % d;
                continue;
            }
            to.record.push_back(record);
            to.target.push_back(to.count);
            to.coef.push_back(c % d);
        }
        size_t kept = first;
        for (size_t e = first; e < to.record.size(); ++e) {
            if (to.coef[e] == 0) continue;
            to.record[kept] = to.record[e];
            to.coef[kept++] = to.coef[e];
        }
        for (I64* a : {&to.record, &to.target, &to.coef}) a->resize(kept);
        ++to.count;
        return true;
    };

    const bool feeds = std::any_of(kinds.begin(), kinds.end(), [](const CoreKind& k) { return k.gate == kCoreFeedback; });
    const auto run = [&](int64_t row) {
        const int32_t kind = core.kind_of(row);
        const CoreKind& k = kinds[static_cast<size_t>(kind)];
        const int32_t* w = core.words() + core.start(row);
        const auto count = static_cast<size_t>(core.end(row) - core.start(row));
        const auto step = static_cast<size_t>(core_step(k.shape));
        const auto next = [&] {
            ++op_index;
            ++ir_seen;
        };
        switch (k.gate) {
            case 0: op_index += static_cast<int64_t>(k.shape == CoreShape::none ? 1 : count); return true;
            case kCoreN1:
            case kCoreN2: {
                int64_t& block = noise_block[static_cast<size_t>(kind)];
                if (block < 0) {
                    block = static_cast<int64_t>(nb::len(noise_params));
                    if (k.slot >= 0) {
                        noise_params.append(object(k.slot));
                    } else {
                        nb::dict params = made_or_throw<nb::dict>(PyDict_New());
                        if (k.gate == kCoreN1) params["noise_channel"] = nb::str(&k.channel, 1);
                        params["prob"] = k.p;
                        noise_params.append(params);
                    }
                }
                for (size_t i = 0; i < count; i += step, next()) {
                    noise_gid.push_back(k.gate);
                    noise_q.push_back(w[i]);
                    noise_t.push_back(step == 2 ? w[i + 1] : -1);
                    block_of.push_back(block);
                    ir_index.push_back(ir_seen);
                    noise.insert(noise.end(), {op_index, static_cast<int64_t>(gid.size()), ir_seen});
                }
                return true;
            }
            case kCoreDetector:
            case kCoreObservable:
                push(k.gate, -1, -1);
                next();
                return sum(k, w, count);
            case kCoreTick:
            case kCoreOutput:
            case kCoreDecision:
                push(k.gate, -1, -1);
                next();
                return true;
            case kCoreT:
            case kCoreTInv:
                for (size_t i = 0; i < count; ++i, next()) push_t(w[i], k.gate == kCoreT ? 1 : -1, names[k.gate == kCoreT ? 0 : 1]);
                return true;
            case kMeasureReset:
                for (size_t i = 0; i < count; ++i)
                    for (int64_t g : {kM, kReset}) {
                        if (g == kM) {
                            if (feeds) record_op.push_back(static_cast<int64_t>(gid.size()));
                            ++measured;
                        } else {
                            last[at(w[i])] = -1;
                        }
                        push(g, w[i], -1);
                        next();
                    }
                return true;
            case kCoreFeedback: {
                auto known = fed.find(kind);
                if (known == fed.end()) {
                    nb::object params;
                    if (k.slot >= 0) {
                        params = object(k.slot);
                    } else {
                        const char* const pauli = k.channel == 'X' ? "X" : k.channel == 'x' ? "X_INV" : k.channel == 'Z' ? "Z"
                                                  : k.channel == 'z' ? "Z_INV" : "Y";
                        params = made_or_throw<nb::dict>(PyDict_New());
                        params["rec"] = 0;
                        params["pauli"] = pauli;
                    }
                    nb::object found = expand(k.gate, 0, -1, params);
                    if (found.is_none()) return false;
                    known = fed.emplace(kind, std::array<int64_t, 2>{nb::cast<int64_t>(found[1]), nb::cast<int64_t>(found[2])}).first;
                }
                for (size_t i = 0; i < count; i += 2, next()) {
                    const int64_t record = w[i] < 0 ? w[i] + measured : w[i];
                    if (record < 0 || record >= measured) return false;
                    for (int64_t code = kFeedbackX; code <= kFeedbackZ; ++code) {
                        const int64_t power = known->second[at(code - kFeedbackX)];
                        if (!power) continue;
                        const auto place = slot_of.emplace(record, static_cast<int64_t>(slot_of.size()));
                        if (place.second) qb[at(record_op[at(record)])] = place.first->second;
                        push(code, w[i + 1], place.first->second);
                        mul_a.back() = power;
                    }
                }
                return true;
            }
            case kCoreCS:
            case kCoreCSInv:
            case kCoreCCZ:
            case kCoreCH:
            case kCoreTPP:
            case kCoreTPPInv:
            case kCoreSPP:
            case kCoreSPPInv: {
                const Parts* ops = split(kind, w, count);
                if (ops == nullptr) return false;
                const bool mapped = k.shape != CoreShape::product;
                for (size_t i = 0; i < count; i += mapped ? step : count, next())
                    for (const Part& part : ops->parts) {
                        const auto size = static_cast<int64_t>(step);
                        if (mapped && (part.qudit < 0 || part.qudit >= size || part.target >= size)) return false;
                        const int64_t a = mapped ? w[i + at(part.qudit)] : part.qudit;
                        const int64_t b = mapped && part.target >= 0 ? w[i + at(part.target)] : part.target;
                        if (a < 0 || a >= n_qudits || b >= n_qudits) return false;
                        if (part.weight) {
                            push_t(a, part.weight, part.name);
                            continue;
                        }
                        push(part.gate, a, b);
                        if (part.gate == kMul) {
                            const uint32_t f = mod.reduce(static_cast<uint64_t>(mod_floor(part.scalar, d)));
                            if (f == 0) return false;
                            mul_a.back() = f;
                            mul_inv.back() = mod.inverse(f);
                        }
                    }
                return true;
            }
            default:
                if (k.gate < 1 || k.gate > kMul) return false;
                for (size_t i = 0; i < count; i += step, next()) {
                    if (k.gate == kM || k.gate == kMX) {
                        if (feeds) record_op.push_back(static_cast<int64_t>(gid.size()));
                        ++measured;
                    } else if (k.gate == kReset) {
                        last[at(w[i])] = -1;
                    }
                    push(k.gate, w[i], step == 2 ? w[i + 1] : -1);
                    if (k.gate == kMul) {
                        mul_a.back() = k.factor;
                        mul_inv.back() = k.inverse;
                    }
                }
                return true;
        }
    };
    struct Visit {
        decltype(run)& one;
        bool good = true;
        void call(int64_t row) { good = good && one(row); }
        bool round(int64_t, int64_t) const { return good; }
    } visit{run};
    walk_circuit(core, 0, core.rows(), visit);
    if (!visit.good) return {};

    nb::list labels[2];
    for (int logical = 0; logical < 2; ++logical) {
        labels[logical] = made_or_throw<nb::list>(PyList_New(static_cast<Py_ssize_t>(sums[logical].count)));
        for (int64_t i = 0; i < sums[logical].count; ++i) {
            PyObject* empty = PyUnicode_InternFromString("");
            if (empty == nullptr) throw nb::python_error();
            PyList_SET_ITEM(labels[logical].ptr(), static_cast<Py_ssize_t>(i), empty);
        }
    }
    if (!texts.empty()) {
        I64 ends, ids, place, seen;
        nb::list params = made_or_throw<nb::list>(PyList_New(0));
        for (const Text& t : texts) {
            place.push_back(static_cast<int64_t>(ends.size()));
            ends.push_back(static_cast<int64_t>(ends.size()) + 1);
            ids.push_back(t.logical ? kCoreObservable : kCoreDetector);
            seen.push_back(t.seen);
            params.append(object(t.slot));
        }
        StoreTerms terms;
        if (!store_terms_core(span(ends), span(ids), params.ptr(), span(place), span(seen), resolve, terms) || !terms.error.is_none())
            return {};
        // The terms of text i, by its number among the detectors or observables that are texts.
        std::vector<I64> found[2];
        found[0].resize(at(terms.n_det));
        found[1].resize(at(terms.n_obs));
        for (size_t e = 0; e < terms.recs.size(); ++e) {
            const bool logical = terms.tgts[e] >= terms.n_det;
            I64& to = found[logical][at(terms.tgts[e] - (logical ? terms.n_det : 0))];
            to.insert(to.end(), {terms.recs[e], terms.coefs[e]});
        }
        size_t number[2] = {0, 0}, from[2] = {0, 0};
        Sums merged[2];
        const auto copy_until = [&](int k, size_t stop) {
            const auto part = [&](const I64& a, I64& to) {
                to.insert(to.end(), a.begin() + static_cast<std::ptrdiff_t>(from[k]), a.begin() + static_cast<std::ptrdiff_t>(stop));
            };
            part(sums[k].record, merged[k].record);
            part(sums[k].target, merged[k].target);
            part(sums[k].coef, merged[k].coef);
            from[k] = stop;
        };
        for (const Text& t : texts) {
            copy_until(t.logical, t.place);
            const size_t i = number[t.logical]++;
            labels[t.logical][static_cast<size_t>(t.target)] = nb::object((t.logical ? terms.obs_labels : terms.det_labels)[i]);
            const I64& of = found[t.logical][i];
            for (size_t e = 0; e < of.size(); e += 2) {
                merged[t.logical].record.push_back(of[e]);
                merged[t.logical].target.push_back(t.target);
                merged[t.logical].coef.push_back(of[e + 1]);
            }
        }
        for (int k = 0; k < 2; ++k) {
            copy_until(k, sums[k].record.size());
            merged[k].count = sums[k].count;
            sums[k] = std::move(merged[k]);
        }
    }
    for (int64_t& t : sums[1].target) t += sums[0].count;
    const auto joined = [](I64& a, const I64& b) {
        a.insert(a.end(), b.begin(), b.end());
        return std::move(a);
    };
    for (int64_t r : sums[0].record)
        if (r < 0 || r >= measured) return {};
    for (int64_t r : sums[1].record)
        if (r < 0 || r >= measured) return {};

    Noise rows;
    const auto noise_rows = [&](NoiseRowInts* numbers) {
        return noise_rows_core(span(noise_gid), span(noise_q), span(noise_t), span(block_of), noise_params.ptr(), span(ir_index), n1_id,
                               n_qudits, den1, den2, den4, numbers, class_rows.ptr());
    };
    const auto table_rows = [&] {
        return !tables ? nb::object(nb::none())
                       : python_noise_rows(d, n_qudits, noise_gid, noise_q, noise_t, block_of, noise_params, ir_index);
    };
    if (!rows.read(noise_rows, table_rows)) {
        passed = true;
        return {};
    }
    rows.gate_id = std::move(noise_gid);
    rows.ir_index = std::move(ir_index);
    return Store{std::move(gid), std::move(qa), std::move(qb), std::move(mul_a), std::move(mul_inv), std::move(instruction),
                 std::move(t_op), std::move(t_sign), std::move(t_qudit), std::move(t_parent), std::move(noise),
                 joined(sums[0].record, sums[1].record), joined(sums[0].target, sums[1].target), joined(sums[0].coef, sums[1].coef),
                 std::move(sources), std::move(rows), sums[0].count, sums[1].count, std::move(labels[0]), std::move(labels[1])};
}

constexpr Py_ssize_t kReadStores = 2000;

// The store of `blocks` as read_store takes them, or of a Circuit, from the circuit object that it keeps when that can hold it.
// Without `tables`, nothing for a circuit with a noise table.
std::optional<Store> read_circuit(nb::handle blocks, int64_t n_qudits, nb::handle dimension, int64_t d, nb::handle resolve,
                                  Flags refused, int64_t n1_id, double den1, double den2, double den4, nb::handle class_rows,
                                  nb::handle expand, nb::tuple names, bool tables) {
    nb::object gates = nb::borrow(blocks);
    if (nb::hasattr(blocks, "num_qudits")) {
        // The first object of a process loads modules for .35 ms.  It saves about .2 us for each call of a circuit, so the calls of
        // the first circuits are read from their stores until they add up to that.  All of this holds the GIL.
        static Py_ssize_t read = 0;
        if (read < kReadStores && nb::cast<nb::dict>(nb::module_::import_("sys").attr("modules")).contains("sdim._circuit_core"))
            read = kReadStores;
        bool store = read < kReadStores;
        if (store) {
            gates = nb::module_::import_("sdim.magic").attr("_store_gates")(blocks);
            if (gates.is_none()) return {};
            const nb::object calls = nb::isinstance<nb::tuple>(gates) ? nb::object(gates[0]) : gates;   // a list, or the store
            read += static_cast<Py_ssize_t>(nb::len(calls));
            store = read < kReadStores;
        }
        if (store) {
            std::optional<Store> made = read_store(gates, n_qudits, dimension, d, resolve, refused, n1_id, den1, den2, den4, class_rows,
                                                   expand, names, tables);
            if (made) return made;      // the object can hold noise that this passes on
        }
        if (const HeldCore held = held_core(blocks); held.core) {
            bool passed = false;
            std::optional<Store> made = read_circuit_core(held, n_qudits, d, resolve, n1_id, den1, den2, den4, class_rows, expand, names, tables,
                                                          passed);
            if (made || passed) return made;
        }
        gates = nb::module_::import_("sdim.magic").attr("_store_gates")(blocks);
        if (gates.is_none()) return {};
    }
    return read_store(gates, n_qudits, dimension, d, resolve, refused, n1_id, den1, den2, den4, class_rows, expand, names, tables);
}

// The arrays of a store in the order of sdim.magic._written.
nb::object python_store(Store& s, const Lent& lent) {
    return python_tuple(std::tuple(
        lent(s.gid), lent(s.qa), lent(s.qb), lent(s.mul_a), lent(s.mul_inv), lent(s.instruction), lent(s.t_op), lent(s.t_sign),
        s.sources, lent(s.t_qudit), lent(s.t_parent), lent(s.noise, s.noise.size() / 3, 3), s.rows.python(), s.n_det, s.n_obs,
        s.det_labels, s.obs_labels, lent(s.record), lent(s.target), lent(s.coef)));
}

nb::object magic_store(nb::handle blocks, int64_t n_qudits, nb::handle dimension, int64_t d, nb::handle resolve,
                       Flags refused, int64_t n1_id, double den1, double den2, double den4, nb::handle class_rows,
                       nb::handle expand, nb::tuple names) {
    std::optional<Store> made = read_circuit(blocks, n_qudits, dimension, d, resolve, refused, n1_id, den1, den2, den4, class_rows,
                                             expand, names, false);
    if (!made) return nb::none();
    auto kept = std::make_unique<Store>(std::move(*made));
    Store& store = *kept;
    return python_store(store, Lent(owned_by_python(std::move(kept))));
}

void append(std::string& out, int64_t x) {
    char digits[24];
    out.append(digits, std::to_chars(digits, digits + sizeof digits, x).ptr);
}

// Python's repr of doubles, each value made once.
class Reprs {
public:
    const std::string& operator()(double x) {
        uint64_t bits;
        std::memcpy(&bits, &x, sizeof bits);
        std::string& text = known_[bits];
        if (text.empty()) {
            char* made = PyOS_double_to_string(x, 'r', 0, Py_DTSF_ADD_DOT_0, nullptr);
            if (made == nullptr) throw nb::python_error();
            text = made;
            PyMem_Free(made);
        }
        return text;
    }

private:
    std::unordered_map<uint64_t, std::string> known_;
};

// CSR rows whose pointers stay inside the entries.
struct Rows {
    const int64_t *ptr, *index, *value;
    size_t rows;
    bool good;

    Rows(const In& p, const In& i, const In& v)
        : ptr(p.data()), index(i.data()), value(v.data()), rows(p.shape(0) ? p.shape(0) - 1 : 0),
          good(p.shape(0) > 0 && i.shape(0) == v.shape(0) && ptr[0] == 0 && at(ptr[rows]) == i.shape(0)) {
        for (size_t r = 0; good && r < rows; ++r) good = ptr[r] <= ptr[r + 1];
    }

    // The checks of sdim.magic._check_rows: `count` rows, increasing indices below `columns`, values in [1, d).
    bool proper(size_t count, int64_t columns, int64_t d) const {
        if (!good || rows != count) return false;
        for (size_t r = 0; r < rows; ++r) {
            int64_t before = -1;
            for (int64_t e = ptr[r]; e < ptr[r + 1]; before = index[e++])
                if (index[e] <= before || index[e] >= columns || value[e] < 1 || value[e] >= d) return false;
        }
        return true;
    }
};

using Csr = std::array<In, 3>;

Rows rows_of(const Csr& a) { return Rows(a[0], a[1], a[2]); }

// Whether the arrays of a MagicDetectorErrorModel pass the checks of its __post_init__, those of the tables
// aside.  Where one fails the caller runs the checks again and raises the error.
bool magic_check_model(int64_t d, int64_t n_real, int64_t n_gauge, int64_t modulus, In sign, In phase, In parent,
                       const Csr& img, const Csr& kappa, Floats probability, In table_index, int64_t n_tables,
                       In generator_ptr, const Csr& f, const Csr& tau) {
    const size_t n_axes = sign.shape(0), n_mech = probability.shape(0);
    if (d < 2 || d >= int64_t{1} << 31 || modulus < 1 || modulus >= int64_t{1} << 31 || phase.shape(0) != n_axes ||
        parent.shape(0) != n_axes || table_index.shape(0) != n_mech ||
        generator_ptr.shape(0) != n_mech + 1)
        return false;
    for (size_t m = 0; m < n_mech; ++m)
        if (!(probability(m) >= 0.0 && probability(m) <= 1.0) || table_index(m) < -1 || table_index(m) >= n_tables)
            return false;
    std::vector<char> followed(n_axes, 0);
    for (size_t g = 0; g < n_axes; ++g) {
        const int64_t w = sign(g), h = parent(g);
        if (w > modulus || w < -modulus || 2 * w > modulus || 2 * w <= -modulus || w % d == 0) return false;
        if (phase(g) < 0 || phase(g) >= d || h < -1 || h >= static_cast<int64_t>(g)) return false;
        if (h >= 0 && std::exchange(followed[at(h)], 1)) return false;
    }
    const Rows fr = rows_of(f), tr = rows_of(tau);
    if (!fr.good || generator_ptr(0) != 0 || at(generator_ptr(n_mech)) != fr.rows) return false;
    for (size_t m = 0; m < n_mech; ++m)
        if (generator_ptr(m) > generator_ptr(m + 1)) return false;
    return rows_of(img).proper(n_axes, n_real, d) && rows_of(kappa).proper(n_axes, n_gauge, d) &&
           fr.proper(fr.rows, n_real, d) && tr.proper(fr.rows, static_cast<int64_t>(n_axes), d);
}

// The names of the mechanisms, as MagicModel.source gives them.  heads holds the text of each gate code before
// the "@", and two whether the gate has two qudits.
nb::object magic_sources(In source_ptr, In source_gate, In code, In ir_index,
                         nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> qudits,
                         const std::vector<std::string>& heads, const std::vector<bool>& two) {
    const size_t n_gates = code.shape(0);
    const Rows rows(source_ptr, source_gate, source_gate);
    if (!rows.good || ir_index.shape(0) != n_gates || qudits.shape(0) != n_gates || qudits.shape(1) != 2 ||
        two.size() != heads.size() || !within(source_gate, 0, static_cast<int64_t>(n_gates)) ||
        !within(code, 0, static_cast<int64_t>(heads.size())))
        return nb::none();
    std::vector<std::string> names(n_gates);
    for (size_t i = 0; i < n_gates; ++i) {
        std::string& name = names[i];
        name = heads[at(code(i))];
        name += '@';
        append(name, ir_index(i));
        name += ":q";
        append(name, qudits(i, 0));
        if (two[at(code(i))]) {
            name += ",q";
            append(name, qudits(i, 1));
        }
    }
    nb::object out = nb::steal(PyList_New(static_cast<Py_ssize_t>(rows.rows)));
    if (!out.is_valid()) throw nb::python_error();
    std::string text;
    for (size_t m = 0; m < rows.rows; ++m) {
        text.clear();
        for (int64_t e = rows.ptr[m]; e < rows.ptr[m + 1]; ++e) {
            if (e > rows.ptr[m]) text += '+';
            text += names[at(rows.index[e])];
        }
        PyObject* name = PyUnicode_FromStringAndSize(text.data(), static_cast<Py_ssize_t>(text.size()));
        if (name == nullptr) throw nb::python_error();
        PyList_SET_ITEM(out.ptr(), static_cast<Py_ssize_t>(m), name);
    }
    return out;
}

// The lines of the axes, `tables`, and the lines of the mechanisms of MagicDetectorErrorModel._text.  kinds holds
// the names of the weights.  None for a source that is not printable ASCII without a space at either end.
nb::object magic_text(int64_t n_det, int64_t n_real, In sign, In phase, In parent, const Csr& img, const Csr& kappa,
                      const std::unordered_map<int64_t, std::string>& kinds, const std::string& tables,
                      Floats probability, In table_index, In generator_ptr, const Csr& f, const Csr& tau,
                      nb::list sources) {
    const size_t n_axes = sign.shape(0), n_mech = probability.shape(0);
    const Rows ir = rows_of(img), kr = rows_of(kappa), fr = rows_of(f), tr = rows_of(tau);
    if (!ir.good || !kr.good || !fr.good || !tr.good || ir.rows != n_axes || kr.rows != n_axes || phase.shape(0) != n_axes ||
        parent.shape(0) != n_axes || tr.rows != fr.rows || generator_ptr.shape(0) != n_mech + 1 ||
        table_index.shape(0) != n_mech || sources.size() != n_mech || !within(img[1], 0, n_real) || !within(f[1], 0, n_real) ||
        !within(generator_ptr, 0, static_cast<int64_t>(fr.rows) + 1))
        return nb::none();
    std::string out;
    out.reserve(24 * (f[1].shape(0) + tau[1].shape(0) + img[1].shape(0)) + 64 * (n_mech + n_axes));
    const auto entry = [&](char letter, int64_t index, int64_t value) {
        out += letter;
        append(out, index);
        out += '=';
        append(out, value);
        out += ' ';
    };
    const auto targets = [&](const Rows& r, size_t row) {
        for (int64_t e = r.ptr[row]; e < r.ptr[row + 1]; ++e)
            entry(r.index[e] < n_det ? 'D' : 'L', r.index[e] < n_det ? r.index[e] : r.index[e] - n_det, r.value[e]);
    };
    for (size_t g = 0; g < n_axes; ++g) {
        const auto kind = kinds.find(sign(g));
        if (kind == kinds.end()) return nb::none();
        out += "AXIS A";
        append(out, static_cast<int64_t>(g));
        out += ' ';
        out += kind->second;
        out += ' ';
        append(out, phase(g));
        out += ' ';
        if (parent(g) >= 0) {
            out += "parent=A";
            append(out, parent(g));
            out += ' ';
        }
        targets(ir, g);
        out += "| ";
        for (int64_t e = kr.ptr[g]; e < kr.ptr[g + 1]; ++e) entry('K', kr.index[e], kr.value[e]);
        out.back() = '\n';
    }
    out += tables;
    Reprs repr;
    for (size_t m = 0; m < n_mech; ++m) {
        if (table_index(m) < 0) {
            out += "ERROR(";
            out += repr(probability(m));
            out += ") ";
        } else {
            out += "ERROR[T";
            append(out, table_index(m));
            out += "] ";
        }
        if (generator_ptr(m) > generator_ptr(m + 1)) return nb::none();
        for (size_t r = at(generator_ptr(m)); r < at(generator_ptr(m + 1)); ++r) {
            if (r > at(generator_ptr(m))) out += "| ";
            targets(fr, r);
            for (int64_t e = tr.ptr[r]; e < tr.ptr[r + 1]; ++e) entry('A', tr.index[e], tr.value[e]);
            if (fr.ptr[r] == fr.ptr[r + 1] && tr.ptr[r] == tr.ptr[r + 1]) out += "0 ";
        }
        PyObject* source = PyList_GET_ITEM(sources.ptr(), static_cast<Py_ssize_t>(m));
        if (!PyUnicode_CheckExact(source) || !PyUnicode_IS_ASCII(source)) return nb::none();
        const Py_ssize_t size = PyUnicode_GET_LENGTH(source);
        if (size) {
            const char* text = reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(source));
            if (text[0] == ' ' || text[size - 1] == ' ' ||
                std::any_of(text, text + size, [](char c) { return c < ' ' || c > '~'; }))
                return nb::none();
            out += "# ";
            out.append(text, static_cast<size_t>(size));
            out += ' ';
        }
        out.back() = '\n';
    }
    nb::object made = nb::steal(PyUnicode_DecodeUTF8(out.data(), static_cast<Py_ssize_t>(out.size()), nullptr));
    if (!made.is_valid()) throw nb::python_error();
    return made;
}

// The ops of a sweep.
struct Ops {
    In gid, qa, qb, mul_a, mul_inv;
    Ops(In gid, In qa, In qb, In mul_a, In mul_inv) : gid(gid), qa(qa), qb(qb), mul_a(mul_a), mul_inv(mul_inv) {}
    explicit Ops(const Store& s) : Ops(s.gid, s.qa, s.qb, s.mul_a, s.mul_inv) {}
};

// One backward sweep in the order of _Sweep.run and _magic_qubit.run_sweep, or nothing.
Made<I64, I64, I64, I64, I64> run_sweep(int64_t d, const Ops& ops, const In& rec_of_op, const In& rptr, const In& rtgt,
                                        const In& rcoef, const I64& probe_op, const I64& probe_qudit, const I64& probe_kind,
                                        const I64& dedupe, int64_t n_qudits, int64_t n_targets, int64_t stop_probes,
                                        int64_t stop_target, int64_t class_limit = 1) {
    const size_t n_ops = ops.gid.shape(0), n_probes = probe_op.size();
    // The probes from the last op to the first, those of one op in their order.
    I64 start(n_ops + 2, 0), visit(n_probes);
    for (int64_t op : probe_op) ++start[n_ops - at(op + 1) + 1];
    for (size_t i = 0; i <= n_ops; ++i) start[i + 1] += start[i];
    for (size_t k = 0; k < n_probes; ++k) visit[at(start[n_ops - at(probe_op[k] + 1)]++)] = static_cast<int64_t>(k);
    if (d != 2)
        return magic_sweep(ops.gid, ops.qa, ops.qb, ops.mul_a, ops.mul_inv, rec_of_op, rptr, rtgt, rcoef, visit,
                           probe_op, probe_qudit, probe_kind, dedupe, d, n_qudits, n_targets, stop_probes, stop_target, class_limit);
    const bool narrow = n_targets <= 256 && n_qudits <= 128 && n_ops <= 4096 && n_probes <= 8192;
    const auto sweep = !narrow ? &qubit_small::sweep<0> : n_targets <= 64 ? &qubit_small::sweep<1> : &qubit_small::sweep<4>;
    return sweep(ops.gid, ops.qa, ops.qb, ops.mul_a, ops.mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, probe_op,
                 probe_qudit, probe_kind, dedupe, n_qudits, n_targets, stop_probes, stop_target, class_limit);
}

// sdim._magic_merge._sweep_round without open ports, for faults that are all direct: whether the axes fail to commute, axis_op,
// group, lead, phase, last_anti, last_noise_op, last_noise_gate, anti_ptr, anti_src and anti_full.  Where they commute, the arrays
// after axis_op are empty.
Made<bool, I64, I64, I64, I64, I64, I64, I64, I64, I64, Flag8> magic_round(
    In gid, In qa, In qb, In mul_a, In mul_inv, int64_t d, int64_t n_qudits, In site_op, In site_gate, In site_qudit, In site_kind,
    int64_t depth) {
    const size_t n_ops = gid.shape(0), n_sites = site_op.shape(0);
    const auto ops = static_cast<int64_t>(n_ops);
    if (d < 2 || d >= int64_t{1} << 31 || n_qudits < 1 || n_qudits >= int64_t{1} << 29 || qa.shape(0) != n_ops || qb.shape(0) != n_ops ||
        mul_a.shape(0) != n_ops || mul_inv.shape(0) != n_ops || site_gate.shape(0) != n_sites || site_qudit.shape(0) != n_sites ||
        site_kind.shape(0) != n_sites || !within(site_op, -1, ops) || depth < 1)
        return {};
    look_for_signals();
    I64 axis_op, resets, meas, rec_of_op(n_ops, -1);
    for (size_t i = 0; i < n_ops; ++i) {
        if (gid(i) == kT || gid(i) == kTInv) axis_op.push_back(static_cast<int64_t>(i));
        else if (gid(i) == kReset) resets.push_back(static_cast<int64_t>(i));
        else if (gid(i) == kM || gid(i) == kMX) {
            rec_of_op[i] = static_cast<int64_t>(meas.size());
            meas.push_back(static_cast<int64_t>(i));
        }
    }
    const size_t n_axes = axis_op.size(), n_recs = meas.size();
    const auto axes = static_cast<int64_t>(n_axes);
    I64 rptr(n_recs + n_axes + 1, 0), rtgt(n_axes);
    const I64 rcoef(n_axes, 1);
    for (size_t g = 0; g < n_axes; ++g) {
        rec_of_op[at(axis_op[g])] = static_cast<int64_t>(n_recs + g);
        rptr[n_recs + 1 + g] = static_cast<int64_t>(g) + 1;
        rtgt[g] = static_cast<int64_t>(g);
    }
    const Ops all(gid, qa, qb, mul_a, mul_inv);
    I64 op(axis_op), qudit, kind(n_axes, 1);
    for (int64_t i : axis_op) qudit.push_back(qa(at(i)));
    // A round whose axes commute needs nothing else.
    const auto first = run_sweep(d, all, rec_of_op, rptr, rtgt, rcoef, op, qudit, kind, I64(n_axes, 0), n_qudits, axes, axes, 0, depth);
    if (!first) return {};
    if (std::get<0>(*first).back() == 0) return {{false, std::move(axis_op), {}, {}, {}, {}, {}, {}, {}, {}, {}}};

    // The probes of sdim._magic_merge._sweep_round, in its order.
    const auto probe = [&](int64_t o, int64_t q, int64_t k) {
        op.push_back(o);
        qudit.push_back(q);
        kind.push_back(k);
    };
    for (int64_t k = 0; k < 2; ++k)
        for (int64_t q = 0; q < n_qudits; ++q) probe(-1, q, k);
    for (int64_t k = 0; k < 2; ++k)
        for (int64_t i : resets) probe(i, qa(at(i)), k);
    for (int64_t i : meas) probe(i, qa(at(i)), gid(at(i)) == kM);
    for (int64_t i : meas)
        if (qb(at(i)) >= 0) probe(i, n_qudits + qb(at(i)) / 2, qb(at(i)) % 2);
    const size_t sites = op.size();
    for (size_t k = 0; k < n_sites; ++k) probe(site_op(k), site_qudit(k), site_kind(k));
    I64 classes(op.size(), 0);
    std::fill(classes.begin(), classes.begin() + static_cast<std::ptrdiff_t>(n_axes), 2);
    std::fill(classes.begin() + static_cast<std::ptrdiff_t>(sites), classes.end(), 3);
    look_for_signals();
    const auto swept = run_sweep(d, all, rec_of_op, rptr, rtgt, rcoef, op, qudit, kind, classes, n_qudits, axes, 0, 0, depth);
    if (!swept) return {};
    const auto& [ptr, tgt, val, phase, rep] = *swept;
    look_for_signals();

    // The rows of the probes [from, to) by target, each target's entries in the order of the probes.
    const auto by_target = [&](size_t from, size_t to, auto&& take) {
        I64 start(n_axes + 1, 0);
        const size_t lo = at(ptr[from]), hi = at(ptr[to]);
        for (size_t e = lo; e < hi; ++e) ++start[at(tgt[e]) + 1];
        for (size_t g = 0; g < n_axes; ++g) start[g + 1] += start[g];
        I64 next(start);
        for (size_t p = from; p < to; ++p)
            for (size_t e = at(ptr[p]); e < at(ptr[p + 1]); ++e) take(at(next[at(tgt[e])]++), static_cast<int64_t>(p), val[e]);
        return start;
    };
    // The earlier axes that fail to commute with each one, the latest first.
    I64 anti_src(at(ptr[n_axes])), last_anti(n_axes, -1);
    I64 anti_ptr = by_target(0, n_axes, [&](size_t place, int64_t p, int64_t) { anti_src[place] = p; });
    Flag8 anti_full(n_axes);
    for (size_t g = 0; g < n_axes; ++g) {
        std::reverse(anti_src.begin() + anti_ptr[g], anti_src.begin() + anti_ptr[g + 1]);
        if (anti_ptr[g] < anti_ptr[g + 1]) last_anti[g] = anti_src[at(anti_ptr[g])];
        anti_full[g] = anti_ptr[g + 1] - anti_ptr[g] >= depth;
    }
    // The labels, scaled to a leading 1, get numbers in the order of their first axes.
    I64 where(at(ptr[sites] - ptr[n_axes])), value(where.size()), group(n_axes), lead(n_axes);
    const I64 row = by_target(n_axes, sites, [&](size_t place, int64_t p, int64_t v) {
        where[place] = p;
        value[place] = v;
    });
    const Mod mod(static_cast<uint64_t>(d));
    std::unordered_multimap<uint64_t, size_t> known;
    int64_t groups = 0;
    for (size_t g = 0; g < n_axes; ++g) {
        const size_t a = at(row[g]), b = at(row[g + 1]);
        if (a == b) return {};      // no axis is the identity
        lead[g] = value[a];
        const uint32_t scale = lead[g] == 1 ? 1 : mod.inverse(static_cast<uint32_t>(lead[g]));
        uint64_t key = b - a;
        for (size_t e = a; e < b; ++e) {
            if (scale != 1) value[e] = mod.mul(static_cast<uint64_t>(value[e]), scale);
            key = (key ^ (static_cast<uint64_t>(where[e]) << 32 | static_cast<uint64_t>(value[e]))) * 0x9e3779b97f4a7c15ull;
            key ^= key >> 29;
        }
        const auto same = known.equal_range(key);
        auto found = same.first;
        const auto equal = [&](size_t h) {
            const size_t c = at(row[h]), size = b - a;
            return at(row[h + 1]) - c == size && std::equal(&where[a], &where[a] + size, &where[c]) &&
                   std::equal(&value[a], &value[a] + size, &value[c]);
        };
        while (found != same.second && !equal(found->second)) ++found;
        if (found != same.second) {
            group[g] = group[found->second];
        } else {
            group[g] = groups++;
            known.emplace(key, g);
        }
    }
    // The latest fault that fails to commute with each axis.
    I64 last_op(n_axes, -1), last_gate(n_axes, -1);
    for (size_t p = sites; p < op.size(); ++p)
        for (size_t e = at(ptr[p]); e < at(ptr[p + 1]); ++e) {
            const size_t g = at(tgt[e]), k = p - sites;
            if (site_op(k) < last_op[g]) continue;
            last_op[g] = site_op(k);
            last_gate[g] = site_gate(k);
        }
    return {{true, std::move(axis_op), std::move(group), std::move(lead), I64(phase), std::move(last_anti), std::move(last_op),
             std::move(last_gate), std::move(anti_ptr), std::move(anti_src), std::move(anti_full)}};
}

// What sdim.magic._sampler_arrays makes of a model without tables: the rows of magic_chain_rows, the rows that are
// generators, the parts of the work per shot (always, binned and on the axes) and the layout of sdim.dem._sample_plan.
struct Layout {
    std::tuple<I64, I64, I64, Flag8> rows;
    I64 gens;
    int64_t always_work = 0;
    double binned = 0, turns = 0;
    std::vector<int32_t> pack;
    I64 info, always_off, bin_ptr;
    std::vector<double> bin_pmax;
    I64 order;
};

using Records = std::tuple<I64, I64, I64, I64, I64, I64, I64>;

constexpr int64_t kStackBlocks = 64;     // longer calls keep the block states on the heap

// The model of a circuit as the stages above make it.  A MagicSampler draws from it, and its arrays are made for Python
// when somebody reads them.
struct Compiled {
    int64_t d = 0;
    Store store;
    bool clash = false;         // two T gates do not commute as written
    // The rest, or nothing where the Python code has to go on from the store, or to raise.
    struct Rest {
        Records records;
        GaugeRows gauge;
        Chains chains;
        Model model;
        std::tuple<I64, I64, I64, I64, I64, I64> faults;        // gate, qudit and kind of the rows, then of the noise gates
        I64 pairs;                                              // their qudits, in rows of two
        int64_t n_shifts;
        std::tuple<I64, I64, I64, I64, I64, I64> axes;          // the rows img, the phases and the reference
    };
    std::optional<Rest> rest;

    // For a sampler, made by `prepare`: the layout, log(1 - p) of its bins and the work per shot.
    std::optional<Layout> layout;
    std::vector<double> keep;
    double cost = 0;
    // For its first calls, made by the first one.
    bool turns = false;
    nb::object walk, qudit;
    std::unique_ptr<sdim_magic::Axes> chain;

    int64_t n_real() const { return store.n_det + store.n_obs; }
    size_t n_mech() const { return std::get<0>(rest->model).size(); }
    bool prepare(nb::handle cache, nb::handle log_keep);
    bool prepare_walk();
    nb::object lane_info() const;
    nb::object lanes();
    nb::object call(uint64_t base, uint64_t gamma, int64_t blocks, int64_t shots, nb::object rest, int64_t used, int item,
                    const std::string& isa);
};

// sdim.magic.model of a circuit held as an _OperationStore.  The first arguments are those of magic_store, and
// probe_count, probe_qudit and probe_kind are the tables of sdim.dem._noise_probes, the last two flat.  Nothing
// where magic_store gives None.
std::unique_ptr<Compiled> compile_circuit(nb::handle blocks, int64_t n_qudits, nb::handle dimension, int64_t d, nb::handle resolve,
                         Flags refused, int64_t n1_id, double den1, double den2, double den4, nb::handle class_rows,
                         nb::handle expand, nb::tuple names, In probe_count, In probe_qudit, In probe_kind,
                         std::array<int64_t, 3> kinds, bool compress, bool merge) {
    std::optional<Store> read = read_circuit(blocks, n_qudits, dimension, d, resolve, refused, n1_id, den1, den2, den4,
                                             class_rows, expand, names, true);
    if (!read) return nullptr;
    auto made = std::make_unique<Compiled>();
    made->d = d;
    made->store = std::move(*read);
    const Store& store = made->store;
    const auto leave = [&](bool clash) {
        made->clash = clash;
        return std::move(made);
    };
    const In gid = store.gid, qa = store.qa, t_op = store.t_op, t_sign = store.t_sign, t_parent = store.t_parent;
    const int64_t n_real = store.n_det + store.n_obs;
    const size_t n_ops = gid.shape(0), n_axes = t_op.shape(0);
    const int64_t axes = static_cast<int64_t>(n_axes);

    look_for_signals();
    auto records = record_rows(gid, n_real, store.record, store.target, store.coef, t_parent, d);
    if (!records) return leave(false);
    const In rec_of_op = std::get<0>(*records);

    // sdim.dem._noise_probes and sdim.magic._read_noise.
    const NoiseRowInts& rows = store.rows.row;
    const Plain &code = rows.codes, &q0 = rows.q0, &q1 = rows.q1, &gate_row = rows.gate;
    const size_t n_gates = code.size(), n_kinds = probe_count.shape(0), wide = n_kinds ? probe_kind.shape(0) / n_kinds : 0;
    if (probe_qudit.shape(0) != probe_kind.shape(0)) return leave(false);
    const I64& noise = store.noise;
    // The probes of the noise come last in these lists.  What only the later stages need is made after the sweep, which takes the
    // most memory.
    I64 op(t_op.data(), t_op.data() + n_axes), qudit(store.t_qudit), kind(n_axes + at(n_qudits), 1);
    op.insert(op.end(), at(n_qudits), -1);
    for (int64_t q = 0; q < n_qudits; ++q) qudit.push_back(q);
    for (size_t i = 0; i < n_ops; ++i) {
        if (gid(i) != kM && gid(i) != kMX && gid(i) != kReset) continue;
        op.push_back(static_cast<int64_t>(i));
        qudit.push_back(qa(i));
        kind.push_back(gid(i) != kMX);
    }
    const size_t gauge_end = op.size();
    I64 probe_start(1, 0);
    for (size_t i = 0; i < n_gates; ++i) {
        if (code[i] < 0 || at(code[i]) >= n_kinds) return leave(false);
        const int64_t probes = probe_count(at(code[i]));
        if (probes < 0 || at(probes) > wide) return leave(false);
        for (size_t k = 0; k < at(probes); ++k) {
            const size_t cell = at(code[i]) * wide + k;
            qudit.push_back(probe_qudit(cell) == 0 ? q0[i] : q1[i]);
            kind.push_back(probe_kind(cell));
            op.push_back(noise[3 * at(gate_row[i]) + 1] - 1);
        }
        probe_start.push_back(static_cast<int64_t>(op.size() - gauge_end));
    }

    // The probes are those of sdim.magic._analyze: the T gates, the starts of the qudits, the events and the noise.
    I64 dedupe(op.size(), 0);
    if (compress) std::fill(dedupe.begin() + static_cast<std::ptrdiff_t>(n_axes), dedupe.begin() + static_cast<std::ptrdiff_t>(gauge_end), 1);
    auto swept = run_sweep(d, Ops(store), rec_of_op, std::get<4>(*records), std::get<5>(*records), std::get<6>(*records), op, qudit,
                           kind, dedupe, n_qudits, n_real + axes, axes, n_real);
    if (!swept) return leave(false);
    const auto cut = [](I64& a, size_t lo, size_t hi) {
        I64 part(a.data() + lo, a.data() + hi);
        I64().swap(a);
        return part;
    };
    I64().swap(dedupe);
    I64 noise_qudit = cut(qudit, gauge_end, qudit.size()), noise_kind = cut(kind, gauge_end, kind.size());
    I64 events = cut(op, n_axes + at(n_qudits), gauge_end);
    auto& [ptr, tgt, val, phase, rep] = *swept;
    const size_t end = at(ptr[n_axes]), gauge_stop = at(ptr[gauge_end]);
    for (size_t e = 0; e < end; ++e)
        if (tgt[e] >= n_real) return leave(true);
    const auto piece = [](const I64& a, size_t lo, size_t hi) { return I64(a.data() + lo, a.data() + hi); };
    I64 img_ptr = piece(ptr, 0, n_axes + 1), img_tgt = piece(tgt, 0, end), img_val = piece(val, 0, end);

    look_for_signals();
    std::optional<GaugeRows> gauge = magic_gauge_rows(d, n_real, axes, n_qudits, static_cast<int64_t>(gauge_end), compress, ptr,
                                                      tgt, val, rep, events, gid, qa, store.instruction, kinds);
    if (!gauge) return leave(false);
    I64().swap(rep);
    I64().swap(events);
    const auto& [col_ptr, col_tgt, col_val, n_found, zeta_ptr, zeta_col, zeta_val, kap_ptr, kap_col, kap_val, gauge_kind,
                 gauge_from, gauge_qudit] = *gauge;
    const int64_t n_cols = static_cast<int64_t>(gauge_kind.size()), some_cols = std::max<int64_t>(n_cols, 1);

    // The signs, sdim._magic_qubit.signs at q = 2.
    I64 sign = piece(phase, at(n_real), at(n_real) + n_axes), value = piece(phase, 0, at(n_real));
    if (d == 2) {
        const auto asked = magic_sign_queries(t_parent, kap_ptr, kap_col, zeta_ptr, zeta_col, std::get<1>(*records),
                                              std::get<2>(*records), std::get<3>(*records));
        if (!asked) return leave(false);
        std::fill(sign.begin(), sign.end(), 0);
        for (int64_t& x : value) x &= 3;
        const auto& [index, detector, rptr, rtgt, rcoef] = *asked;
        if (!index.empty()) {
            const I64 no;
            const auto answer = run_sweep(d, Ops(store), rec_of_op, rptr, rtgt, rcoef, no, no, no, no, n_qudits,
                                          static_cast<int64_t>(index.size()), 0, 0);
            if (!answer) return leave(false);
            const I64& found = std::get<3>(*answer);
            for (size_t i = 0; i < index.size(); ++i) {
                if (detector[i] >= 0)
                    value[at(index[i])] = found[i];
                else if (found[i] & 1)
                    return leave(false);
                else
                    sign[at(index[i])] = found[i] >> 1;
            }
        }
    }
    look_for_signals();
    std::optional<I64> b = magic_chain_sums(d, sign, t_parent);
    if (!b) return leave(false);
    std::optional<Chains> chains = magic_chains(d, t_sign, *b, img_ptr, img_tgt, img_val, kap_ptr, kap_col, kap_val, t_parent,
                                                n_cols);
    if (!chains) return leave(false);
    const Chains& ch = *chains;
    look_for_signals();
    const auto net = magic_net_kappas(d, ch[0], ch[3], ch[4], ch[5], ch[8], kap_ptr, kap_col, kap_val, n_cols);
    if (!net) return leave(false);
    look_for_signals();
    auto test = magic_determinism(d, t_sign, *b, d == 2 ? value : phase, img_ptr, img_tgt, img_val, zeta_ptr, zeta_col, zeta_val,
                                  ch[0], ch[7], ch[5], ch[6], ch[11], ch[8], ch[12], ch[13], ch[14], std::get<0>(*net),
                                  std::get<1>(*net), std::get<2>(*net), some_cols);
    if (!test || !std::get<2>(*test)) return leave(false);
    for (uint8_t random : std::get<0>(*test))
        if (random) return leave(false);

    look_for_signals();
    // The fault table and the mechanisms, as in sdim.magic._build_model without a table gate.
    const size_t n_probes = noise_qudit.size();
    I64 probe_gate, from(n_gates), pairs(2 * n_gates);
    probe_gate.reserve(n_probes);
    for (size_t i = 0; i < n_gates; ++i) {
        probe_gate.insert(probe_gate.end(), at(probe_start[i + 1] - probe_start[i]), static_cast<int64_t>(i));
        from[i] = noise[3 * at(gate_row[i])];
        pairs[2 * i] = q0[i];
        pairs[2 * i + 1] = q1[i];
    }
    I64 row_ptr(n_probes + 1);
    for (size_t k = 0; k <= n_probes; ++k) row_ptr[k] = ptr[gauge_end + k] - static_cast<int64_t>(gauge_stop);
    const size_t n_entries = tgt.size() - gauge_stop;
    const In row_tgt(tgt.data() + gauge_stop, n_entries), row_val(val.data() + gauge_stop, n_entries);
    const std::optional<Flag8> shifted = magic_gauge_shifts(col_ptr, col_tgt, col_val, row_ptr, row_tgt, row_val, d);
    if (!shifted) return leave(false);
    int64_t n_shifts = 0;
    Flag8 live(n_probes);
    for (size_t k = 0; k < n_probes; ++k) {
        n_shifts += (*shifted)[k];
        live[k] = row_ptr[k + 1] > row_ptr[k] && !(*shifted)[k];
    }
    look_for_signals();
    // The tables get numbers in the order of their first gates, as in sdim.magic._build_model.
    I64 table(n_gates, -1);
    Flag8 table_reads(n_probes);
    if (store.rows.lists.is_valid()) {
        const nb::object tables = store.rows.lists[8];
        std::unordered_map<PyObject*, std::pair<int64_t, std::vector<uint8_t>>> number;
        for (size_t i = 0; i < n_gates; ++i) {
            const nb::handle one = PyList_GET_ITEM(tables.ptr(), static_cast<Py_ssize_t>(i));
            if (one.is_none()) continue;
            const auto known = number.try_emplace(one.ptr(), static_cast<int64_t>(number.size()), std::vector<uint8_t>());
            std::vector<uint8_t>& reads = known.first->second.second;
            if (known.second)
                for (nb::handle column : one.attr("coefficients").attr("any")(0).attr("tolist")()) reads.push_back(nb::cast<bool>(column));
            table[i] = known.first->second.first;
            if (at(probe_start[i + 1] - probe_start[i]) != reads.size()) return leave(false);
            std::copy(reads.begin(), reads.end(), table_reads.data() + probe_start[i]);
        }
    }
    std::optional<Model> model = magic_model(d, n_real, probe_start, row_ptr, row_tgt, row_val, live, *shifted, rows.prob, rows.pi, table,
                                             table_reads, merge, from, INT64_MAX);
    if (!model) return leave(false);
    look_for_signals();
    const I64& row_probe = std::get<10>(*model);
    const auto taken = [&](const I64& a) {
        I64 out(row_probe.size());
        for (size_t r = 0; r < out.size(); ++r) out[r] = a[at(row_probe[r])];
        return out;
    };
    I64 ir_index(n_gates);
    for (size_t i = 0; i < n_gates; ++i) ir_index[i] = store.rows.ir_index[at(gate_row[i])];
    std::tuple faults(taken(probe_gate), taken(noise_qudit), taken(noise_kind), std::move(from), std::move(ir_index), kept(code));
    made->rest.emplace(Compiled::Rest{
        std::move(*records), std::move(*gauge), std::move(*chains), std::move(*model), std::move(faults), std::move(pairs), n_shifts,
        {std::move(img_ptr), std::move(img_tgt), std::move(img_val), std::move(*b), std::move(value),
         std::move(std::get<1>(*test))}});
    return made;
}

// The arrays of a compiled circuit for sdim.magic._native_model: (those of the store, whether two T gates do not
// commute, the rest or None).
nb::object python_compiled(nb::object self) {
    Compiled* const made = nb::cast<Compiled*>(self);
    const Lent lent(std::move(self));
    nb::object rest = nb::none();
    if (made->rest) {
        const Compiled::Rest& r = *made->rest;
        const auto& [gate, qudit, kind, from, ir_index, code] = r.faults;
        rest = nb::make_tuple(lent(r.records), lent(r.gauge), lent(r.chains), lent(r.model),
                              python_tuple(std::tuple(lent(gate), lent(qudit), lent(kind), lent(from), lent(ir_index), lent(code),
                                                      lent(r.pairs, r.pairs.size() / 2, 2), r.n_shifts)),
                              lent(r.axes));
    }
    return nb::make_tuple(python_store(made->store, lent), made->clash, rest);
}

// The layout of a model without tables, or nothing where the Python code has to make it.  Rows go to 32-bit blocks.
std::optional<Layout> sampler_layout(int64_t d, int64_t n_real, Floats probability, In generator_ptr, In table_index, const Csr& f,
                         const Csr& tau, In position, In ch_end, In useful_end, In live_prefix, In run_of, In img_ptr,
                         In kap_ptr) {
    const size_t n_mech = probability.shape(0), n_pos = position.shape(0);
    const int64_t n_runs = static_cast<int64_t>(img_ptr.shape(0)) - 1;
    if (generator_ptr.shape(0) != n_mech + 1 || table_index.shape(0) < n_mech || n_runs < 0 || kap_ptr.shape(0) != img_ptr.shape(0) ||
        run_of.shape(0) != n_pos || !within(run_of, 0, n_runs) || n_real < 0 ||
        n_real + static_cast<int64_t>(n_pos) > INT32_MAX || !within(f[1], 0, n_real))
        return {};
    for (size_t m = 0; m < n_mech; ++m)
        if (probability(m) != probability(m) || table_index(m) >= 0) return {};
    auto rows = magic_chain_rows(d, n_real, f[0], f[1], f[2], tau[0], tau[1], tau[2], position, ch_end, useful_end, live_prefix);
    if (!rows) return {};
    auto parts = magic_generators(generator_ptr, table_index, f[0], std::get<3>(*rows), std::get<0>(*rows), std::get<1>(*rows),
                                  std::get<2>(*rows));
    if (!parts) return {};
    const In n_gens = std::get<1>(*parts), sizes = std::get<2>(*parts), tgt = std::get<3>(*parts), val = std::get<4>(*parts),
             owner = std::get<5>(*parts);
    const size_t n_gen = sizes.shape(0), n_ent = tgt.shape(0);

    I64 gen_ptr(n_mech + 1, 0), ent_ptr(n_gen + 1, 0), order, always;
    for (size_t g = 0; g < n_gen; ++g) ent_ptr[g + 1] = ent_ptr[g] + sizes(g);
    std::vector<double> terms;
    int64_t always_work = 0;
    const auto entries = [&](size_t m) { return ent_ptr[at(gen_ptr[m + 1])] - ent_ptr[at(gen_ptr[m])]; };
    for (size_t m = 0; m < n_mech; ++m) {
        gen_ptr[m + 1] = gen_ptr[m] + n_gens(m);
        const int64_t count = entries(m), work = n_gens(m) + count;
        if (count == 0 || !(probability(m) > 0.0)) continue;
        if (probability(m) < 1.0) {
            order.push_back(static_cast<int64_t>(m));
            terms.push_back(probability(m) * static_cast<double>(work));
        } else {
            always.push_back(static_cast<int64_t>(m));
            always_work += work;
        }
    }
    const auto bits = [&](int64_t m) {
        int64_t b;
        std::memcpy(&b, probability.data() + m, sizeof b);
        return b;
    };
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return (bits(a) >> 49) < (bits(b) >> 49); });
    const size_t n_live = order.size();
    order.insert(order.end(), always.begin(), always.end());
    I64 info(2 * n_live), always_off, bin_ptr;
    std::vector<double> bin_pmax;
    std::vector<int32_t> pack;
    pack.reserve(order.size() + n_gen + 2 * n_ent);
    for (size_t k = 0; k < order.size(); ++k) {
        const size_t m = at(order[k]);
        const auto offset = static_cast<int64_t>(pack.size());
        if (k < n_live) {
            info[2 * k] = offset;
            info[2 * k + 1] = bits(order[k]);
            if (k == 0 || (bits(order[k]) >> 49) != (bits(order[k - 1]) >> 49)) {
                bin_ptr.push_back(static_cast<int64_t>(k));
                bin_pmax.push_back(probability(m));
            }
            bin_pmax.back() = std::max(bin_pmax.back(), probability(m));
        } else {
            always_off.push_back(offset);
        }
        pack.push_back(static_cast<int32_t>(n_gens(m)));
        for (size_t g = at(gen_ptr[m]); g < at(gen_ptr[m + 1]); ++g) {
            pack.push_back(static_cast<int32_t>(sizes(g)));
            for (size_t e = at(ent_ptr[g]); e < at(ent_ptr[g + 1]); ++e) {
                pack.push_back(static_cast<int32_t>(tgt(e)));
                // Montgomery form at odd q.
                pack.push_back(static_cast<int32_t>(d == 2 ? val(e) : (val(e) << 32) % d));
            }
        }
    }
    bin_ptr.push_back(static_cast<int64_t>(n_live));

    // An entry on a chain position costs the rows img and kappa' of its run once per shot.
    std::vector<double> turns(n_ent);
    for (size_t e = 0; e < n_ent; ++e) {
        if (tgt(e) < n_real) continue;
        const size_t run = at(run_of(at(tgt(e) - n_real)));
        turns[e] = std::min(probability(at(owner(e))), 1.0) *
                   static_cast<double>(1 + img_ptr(run + 1) - img_ptr(run) + kap_ptr(run + 1) - kap_ptr(run));
    }
    return Layout{std::move(*rows), std::move(std::get<0>(*parts)), always_work, numpy_sum(terms), numpy_sum(turns),
                  std::move(pack), std::move(info), std::move(always_off), std::move(bin_ptr), std::move(bin_pmax),
                  std::move(order)};
}

nb::object python_layout(const Layout& a, const Lent& lent) {
    return nb::make_tuple(lent(a.rows), lent(a.gens), a.always_work, a.binned, a.turns,
                          nb::make_tuple(lent(a.pack), lent(a.info, a.info.size() / 2, 2), lent(a.always_off), lent(a.bin_ptr),
                                         lent(a.bin_pmax), lent(a.order)));
}

nb::object magic_sampler(int64_t d, int64_t n_real, Floats probability, In generator_ptr, In table_index, const Csr& f,
                         const Csr& tau, In position, In ch_end, In useful_end, In live_prefix, In run_of, In img_ptr,
                         In kap_ptr) {
    auto made = sampler_layout(d, n_real, probability, generator_ptr, table_index, f, tau, position, ch_end, useful_end, live_prefix,
                               run_of, img_ptr, kap_ptr);
    if (!made) return nb::none();
    auto kept = std::make_unique<Layout>(std::move(*made));
    const Layout& layout = *kept;
    return python_layout(layout, Lent(owned_by_python(std::move(kept))));
}

bool Compiled::prepare(nb::handle cache, nb::handle log_keep) {
    if (!rest || layout) return layout.has_value();
    const auto& [probability, generator_ptr, table_index, shift, f_ptr, f_target, f_value, tau_ptr, tau_axis, tau_value, row_probe,
                 source_ptr, source_gate] = rest->model;
    const Chains& ch = rest->chains;
    std::optional<Layout> made = sampler_layout(d, n_real(), probability, generator_ptr, table_index, {f_ptr, f_target, f_value},
                                                {tau_ptr, tau_axis, tau_value}, ch[1], ch[3], ch[19], ch[18], ch[4], ch[12], ch[15]);
    if (!made) return false;
    look_for_signals();
    keep = bins_keep(made->bin_pmax.data(), made->bin_pmax.size(), cache, log_keep);
    cost = static_cast<double>(made->always_work) + made->binned + made->turns;
    const I64& target = std::get<1>(made->rows);
    turns = std::any_of(target.begin(), target.end(), [this](int64_t t) { return t >= n_real(); });
    layout = std::move(made);
    return true;
}

template <typename T, typename Alloc>
sdim_walk::Span<const T, 1> view(const std::vector<T, Alloc>& x) {
    return {x.data(), {x.size()}};
}

// The walk and the positions of its rotations also serve the qubit sampler in lanes.
bool Compiled::prepare_walk() {
    if (turns && n_real() > 128) return false;
    if (!walk.is_valid()) {
        const Layout& a = *layout;
        const sdim_walk::I64_1 always = view(a.always_off), bin_ptr = view(a.bin_ptr);
        const sdim_walk::Pack pack{a.pack.data(), {a.pack.size()}, nb::dtype<int32_t>()};
        std::unique_ptr<sdim_magic::Axes> made;
        if (turns) {
            const Chains& ch = rest->chains;
            const In tables[17] = {In(), In(), In(), ch[3], ch[4], ch[5], ch[6], ch[7], ch[8], ch[9], ch[11], ch[12],
                                   ch[13], ch[14], ch[15], ch[16], ch[17]};
            made = std::make_unique<sdim_magic::Axes>();
            if (!made->read(tables, static_cast<int64_t>(std::get<10>(rest->gauge).size()), static_cast<int>(n_real())))
                return false;
        }
        walk = sdim_walk::plan({a.info.data(), {a.info.size() / 2, 2}}, pack, {a.info.data(), {0, 5}}, always, bin_ptr, d);
        chain = std::move(made);
    }
    return !walk.is_none();
}

// The counts used by MagicSampler._lane_costs and _draw_cost before it has Python arrays.
nb::object Compiled::lane_info() const {
    if (!layout) return nb::none();
    const I64& ptr = std::get<1>(rest->model);
    uint64_t entries = 0;
    for (size_t i = 1; i < ptr.size(); ++i)
        entries += uint64_t{1} << std::min<int64_t>(ptr[i] - ptr[i - 1], 20);
    const Layout& a = *layout;
    double work = 0;
    for (size_t b = 0; b < a.bin_pmax.size(); ++b)
        work += a.bin_pmax[b] * static_cast<double>(a.bin_ptr[b + 1] - a.bin_ptr[b]);
    return nb::make_tuple(entries, work, a.always_off.size());
}

nb::object Compiled::lanes() {
    if (!layout || d != 2 || !turns || !prepare_walk()) return nb::none();
    const Layout& a = *layout;
    return sdim_walk::unmasked_plan(walk, static_cast<int>(n_real()), *chain, view(a.bin_ptr), view(a.bin_pmax),
                                    view(keep), view(a.always_off));
}

// The next rows of a sampler, see sdim_walk::magic_call, or None for a model that is not for magic_walk.  The states of the
// blocks are those of sdim.dem._block_states: word j of block c is output 4 c + j of the SplitMix64 from `base` with the
// step `gamma`.
nb::object Compiled::call(uint64_t base, uint64_t gamma, int64_t blocks, int64_t shots, nb::object before, int64_t used,
                          int item, const std::string& isa) {
    if (!layout) return nb::none();
    // A carry from the last call only reduces the number of new blocks.
    if (blocks < 0 || shots < 1 || blocks > 1 + (shots - 1) / 256)
        throw nb::value_error("MagicCompiled.call: too many blocks");
    if (used < 0 || used > 256) throw nb::value_error("MagicCompiled.call: wrong sizes");
    const int64_t done = before.is_none() ? 0 : std::min(shots, 256 - used);
    if (shots > done && blocks < 1 + (shots - done - 1) / 256)
        throw nb::value_error("MagicCompiled.call: the states do not cover the blocks");
    if ((item != 1 && item != 2 && item != 4 && item != 8) || (item < 4 && d > (int64_t{1} << (item * 8))))
        return nb::none();
    if (n_real() <= 0 || shots > INT64_MAX / item / n_real() - 256)
        throw nb::value_error("MagicCompiled.call: rows too large");
    uint64_t small[4 * kStackBlocks];
    std::unique_ptr<uint64_t[]> more;
    if (blocks > kStackBlocks) more.reset(new uint64_t[4 * at(blocks)]);
    auto* const states = more ? more.get() : small;
    for (size_t k = 0; k < 4 * at(blocks); ++k) {
        uint64_t z = base + static_cast<uint64_t>(k) * gamma;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        states[k] = z ^ (z >> 31);
    }
    const Layout& a = *layout;
    if (turns && d != 2) {
        if (!qudit.is_valid()) {
            // _chain_arrays leaves out the ordering, live-prefix and run-weight columns.
            const Chains& ch = rest->chains;
            const TGateRows rows{d, store.n_det, n_real(), static_cast<int64_t>(std::get<10>(rest->gauge).size()),
                                 {ch[3], ch[4], ch[5], ch[6], ch[7], ch[8], ch[9], ch[11], ch[12], ch[13],
                                  ch[14], ch[15], ch[16], ch[17]},
                                 a.bin_ptr, a.info, a.always_off, a.bin_pmax, keep, a.pack};
            qudit = t_gate_walk(rows, isa);
        }
        return sdim_walk::t_gate_call(qudit, n_real(), {states, {at(blocks), 4}}, shots, std::move(before),
                                      used, store.n_det, item);
    }
    if (!prepare_walk()) return nb::none();
    const sdim_walk::I64_1 always = view(a.always_off), bin_ptr = view(a.bin_ptr);
    const sdim_walk::Pack pack{a.pack.data(), {a.pack.size()}, nb::dtype<int32_t>()};
    return sdim_walk::magic_call(walk, chain.get(), d, n_real(), bin_ptr, view(a.bin_pmax), view(keep), always, pack,
                                 sdim_walk::U64_2{states, {at(blocks), 4}}, shots, std::move(before), used, store.n_det, item, isa);
}

}  // namespace

void bind_magic_compile(nb::module_& m) {
    m.def("magic_sweep", bound<&magic_sweep>, "gid"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert(), "mul_a"_a.noconvert(),
          "mul_inv"_a.noconvert(), "rec_of_op"_a.noconvert(), "rptr"_a.noconvert(), "rtgt"_a.noconvert(),
          "rcoef"_a.noconvert(), "visit"_a.noconvert(), "probe_op"_a.noconvert(), "probe_qudit"_a.noconvert(),
          "probe_kind"_a.noconvert(), "probe_dedupe"_a.noconvert(), "d"_a, "n_qudits"_a, "n_targets"_a,
          "stop_probes"_a = 0, "stop_target"_a = 0, "class_limit"_a = 1,
          "The arrays of sdim.magic._magic_kernel, or None for arguments it does not take.");
    m.def("magic_store", &magic_store);
    nb::class_<Compiled>(m, "MagicCompiled")
        .def("arrays", &python_compiled)
        .def("prepare", &Compiled::prepare)
        .def("lane_info", &Compiled::lane_info)
        .def("lanes", &Compiled::lanes)
        .def_prop_ro("qudit_walk", [](const Compiled& c) { return c.qudit.is_valid() ? c.qudit : nb::none(); })
        .def("layout", [](nb::object c) { return python_layout(*nb::cast<const Compiled&>(c).layout, Lent(c)); })
        .def("call", &Compiled::call, "base"_a, "gamma"_a, "blocks"_a, "shots"_a, "rest"_a.none(), "used"_a,
             "item"_a, "isa"_a)
        .def("sizes", [](const Compiled& c) {
            // (detectors, observables, mechanisms, work per shot, bins, whether a row reaches a chain, rows of the fault
            // table, chain positions)
            const Layout& a = *c.layout;
            return nb::make_tuple(c.store.n_det, c.store.n_obs, c.n_mech(), c.cost, a.bin_pmax.size(),
                                  c.turns,
                                  std::get<10>(c.rest->model).size(), c.rest->chains[3].size());
        })
        .def_prop_ro("complete", [](const Compiled& c) { return c.rest.has_value(); });
    m.def("magic_compile", &compile_circuit);
    m.def("magic_sampler", &magic_sampler);
    m.def("magic_check_model", &magic_check_model);
    m.def("magic_sources", &magic_sources);
    m.def("magic_text", &magic_text);
    m.def("magic_records", &magic_records);
    m.def("magic_gauge_rows", bound<&magic_gauge_rows>);
    m.def("magic_chains", bound<&magic_chains>);
    m.def("magic_chain_sums", bound<&magic_chain_sums>);
    m.def("magic_net_kappas", bound<&magic_net_kappas>);
    m.def("magic_column_basis", bound<&magic_column_basis>);
    m.def("magic_gauge_shifts", bound<&magic_gauge_shifts>);
    m.def("magic_sign_queries", bound<&magic_sign_queries>);
    m.def("magic_determinism", bound<&magic_determinism>);
    m.def("magic_model", bound<&magic_model>);
    m.def("magic_round", bound<&magic_round>);
    m.def("magic_chain_rows", bound<&magic_chain_rows>);
    m.def("magic_generators", bound<&magic_generators>);
}

}  // namespace sdim_native
