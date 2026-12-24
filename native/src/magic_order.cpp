// The set-up of the state engine: sdim._magic_state.normal_form, simplify and make_plan, and the order search
// of sdim._magic_order, with the same result. All of it is exact arithmetic over F_q.
//
// At q = 2 a row is a row of bits, at odd q one of 32-bit digits, so every function is a template over
// the two. A Pauli is i^phase X^x Z^z at q = 2 and w^phase W(x, z) with the Weyl operator W at odd q.
//
// The angles of a rotation are integers: (e_0, e_1) in eighths of a turn at q = 2, (e_0, e_1, e_2) in ninths
// at q = 3, and at q >= 5 the polynomial (a, b, c) with the angle (a k^3 + b k^2 + c k) / q turns.
#include "magic_plan.hpp"
#include "numpy_out.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using sdim_state::Plan;
using sdim_state::Step;
using sdim_state::Value;
using std::size_t;
using std::vector;

// The parity of a word. std::popcount is a call where the compiler may not take the instruction for granted.
inline uint32_t parity(uint64_t x) {
#if defined(__GNUC__)
    return static_cast<uint32_t>(__builtin_parityll(x));
#else
    x ^= x >> 32;
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    return 0x6996u >> (x & 15) & 1;
#endif
}

struct Bits {
    using T = uint64_t;
    static constexpr int kPerWord = 64;
    uint64_t q = 2;
    static size_t words(int n) { return (static_cast<size_t>(n) + 63) / 64; }
    static uint32_t get(const T* a, int i) { return a[i >> 6] >> (i & 63) & 1; }
    static void set(T* a, int i, uint32_t v) { a[i >> 6] = (a[i >> 6] & ~(T(1) << (i & 63))) | T(v) << (i & 63); }
    void add(T* a, const T* b, uint32_t c, size_t w) const {
        if (c)
            for (size_t i = 0; i < w; i++) a[i] ^= b[i];
    }
    void scale(T*, uint32_t, size_t) const {}
    uint32_t dot(const T* a, const T* b, size_t w) const {
        T x = 0;
        for (size_t i = 0; i < w; i++) x ^= a[i] & b[i];
        return parity(x);
    }
    uint32_t neg(uint32_t a) const { return a; }
    uint32_t inv(uint32_t a) const { return a; }
    uint32_t mul(uint32_t a, uint32_t b) const { return a & b; }
    static int lead(const T* a, size_t w) {
        for (size_t i = 0; i < w; i++)
            if (a[i]) return static_cast<int>(i) * 64 + std::countr_zero(a[i]);
        return -1;
    }
    template <class G>
    static void each(const T* a, int n, G g) {
        for (size_t w = 0; w < words(n); w++)
            for (T x = a[w]; x; x &= x - 1) {
                const int j = static_cast<int>(w) * 64 + std::countr_zero(x);
                if (j >= n) return;
                g(j, 1u);
            }
    }
};

struct Digits {
    using T = uint32_t;
    static constexpr int kPerWord = 1;
    uint64_t q = 3;
    static size_t words(int n) { return static_cast<size_t>(n); }
    static uint32_t get(const T* a, int i) { return a[i]; }
    static void set(T* a, int i, uint32_t v) { a[i] = v; }
    void add(T* a, const T* b, uint32_t c, size_t w) const {
        if (c)
            for (size_t i = 0; i < w; i++) a[i] = static_cast<T>((a[i] + uint64_t(c) * b[i]) % q);
    }
    void scale(T* a, uint32_t c, size_t w) const {
        for (size_t i = 0; i < w; i++) a[i] = static_cast<T>(uint64_t(c) * a[i] % q);
    }
    uint32_t dot(const T* a, const T* b, size_t w) const {
        uint64_t x = 0;
        for (size_t i = 0; i < w; i++) x = (x + uint64_t(a[i]) * b[i]) % q;
        return static_cast<uint32_t>(x);
    }
    uint32_t neg(uint32_t a) const { return a ? static_cast<uint32_t>(q - a) : 0; }
    uint32_t mul(uint32_t a, uint32_t b) const { return static_cast<uint32_t>(uint64_t(a) * b % q); }
    uint32_t inv(uint32_t a) const {
        uint64_t r = 1, b = a;
        for (uint64_t e = q - 2; e; e >>= 1, b = b * b % q)
            if (e & 1) r = r * b % q;
        return static_cast<uint32_t>(r);
    }
    static int lead(const T* a, size_t w) {
        for (size_t i = 0; i < w; i++)
            if (a[i]) return static_cast<int>(i);
        return -1;
    }
    template <class G>
    static void each(const T* a, int n, G g) {
        for (int j = 0; j < n; j++)
            if (a[j]) g(j, a[j]);
    }
};

template <class F>
struct Matrix {
    using T = typename F::T;
    size_t w = 0;
    int n = 0;
    vector<T> d;
    Matrix() = default;
    Matrix(int rows, int cols) : w(F::words(cols)), n(rows), d(static_cast<size_t>(rows) * w, 0) {}
    T* operator[](int i) { return d.data() + static_cast<size_t>(i) * w; }
    const T* operator[](int i) const { return d.data() + static_cast<size_t>(i) * w; }
    void push(const T* r) {
        const size_t at = d.size();
        d.resize(at + w);
        std::copy(r, r + w, d.data() + at);
        n++;
    }
    void insert(int k, const T* r) {
        d.insert(d.begin() + static_cast<std::ptrdiff_t>(k * w), r, r + w);
        n++;
    }
    void drop(int k) {
        d.erase(d.begin() + static_cast<std::ptrdiff_t>(k * w), d.begin() + static_cast<std::ptrdiff_t>((k + 1) * w));
        n--;
    }
    void clear() {
        d.clear();
        n = 0;
    }
};

// Matrices over F_q, with the pivots and the row order of sdim._magic_order._reduce and _kernel.
template <class F>
struct Algebra {
    using T = typename F::T;
    using M = Matrix<F>;
    F f;

    // The reduced row echelon form, without zero rows unless `keep`. Returns the pivots.
    vector<int> reduce(M& a, int cols, bool keep = false) const {
        vector<int> pivots;
        int r = 0;
        if constexpr (F::kPerWord == 64) {
            const size_t w = a.w;
            for (size_t k = 0; k < F::words(cols) && r < a.n; k++) {
                const int left = cols - static_cast<int>(k) * 64;
                T open = left < 64 ? (T(1) << left) - 1 : ~T(0);  // the columns of this word still to look at
                while (r < a.n) {
                    T some = 0;
                    for (int i = r; i < a.n; i++) some |= a[i][k];
                    some &= open;
                    if (!some) break;
                    const int b = std::countr_zero(some);
                    open &= ~T(1) << b;
                    int p = r;
                    while (!(a[p][k] >> b & 1)) p++;
                    if (p != r) std::swap_ranges(a[p], a[p] + w, a[r]);
                    const T* const pivot = a[r];
                    for (int i = 0; i < a.n; i++) {
                        T* const row = a[i];
                        if (i != r && (row[k] >> b & 1))
                            for (size_t j = 0; j < w; j++) row[j] ^= pivot[j];
                    }
                    pivots.push_back(static_cast<int>(k) * 64 + b);
                    r++;
                }
            }
            if (!keep) {
                a.d.resize(static_cast<size_t>(r) * w);
                a.n = r;
            }
            return pivots;
        }
        for (int c = 0; c < cols && r < a.n; c++) {
            int p = r;
            while (p < a.n && !F::get(a[p], c)) p++;
            if (p == a.n) continue;
            if (p != r) std::swap_ranges(a[p], a[p] + a.w, a[r]);
            const uint32_t v = F::get(a[r], c);
            if (v != 1) f.scale(a[r], f.inv(v), a.w);
            for (int i = 0; i < a.n; i++)
                if (i != r) f.add(a[i], a[r], f.neg(F::get(a[i], c)), a.w);
            pivots.push_back(c);
            r++;
        }
        if (!keep) {
            a.d.resize(static_cast<size_t>(r) * a.w);
            a.n = r;
        }
        return pivots;
    }
    M transpose(const M& a, int cols) const {
        M b(cols, a.n);
        for (int i = 0; i < a.n; i++) F::each(a[i], cols, [&](int j, uint32_t v) { F::set(b[j], i, v); });
        return b;
    }
    M times(const M& a, const M& b, int cols) const {
        M c(a.n, cols);
        for (int i = 0; i < a.n; i++) F::each(a[i], b.n, [&](int k, uint32_t v) { f.add(c[i], b[k], v, c.w); });
        return c;
    }
    // The rows v with a v = 0, one per free column.
    M kernel(M a, int cols) const {
        const vector<int> pivots = reduce(a, cols);
        vector<int> free_row(cols, 0);
        for (int p : pivots) free_row[p] = -1;
        M k(cols - static_cast<int>(pivots.size()), cols);
        int r = 0;
        for (int c = 0; c < cols; c++)
            if (free_row[c] == 0) {
                F::set(k[r], c, 1);
                free_row[c] = r++;
            }
        for (int i = 0; i < a.n; i++)
            F::each(a[i], cols, [&](int c, uint32_t v) {
                if (free_row[c] >= 0) F::set(k[free_row[c]], pivots[i], f.neg(v));
            });
        return k;
    }
    M stack(const M& a, const M& b, int cols) const {
        M c(0, cols);
        c.n = a.n + b.n;
        c.d = a.d;
        c.d.insert(c.d.end(), b.d.begin(), b.d.end());
        return c;
    }
    void put(M& to, int row, int column, const M& a, int cols) const {
        for (int i = 0; i < a.n; i++) F::each(a[i], cols, [&](int j, uint32_t v) { F::set(to[row + i], column + j, v); });
    }
    M columns(const M& a, int first, int last) const {
        M b(a.n, last - first);
        for (int i = 0; i < a.n; i++)
            F::each(a[i], last, [&](int j, uint32_t v) {
                if (j >= first) F::set(b[i], j - first, v);
            });
        return b;
    }
    M negated(M a) const {
        for (int i = 0; i < a.n; i++) f.scale(a[i], f.neg(1), a.w);
        return a;
    }
};

// The order search, sdim._magic_order. A problem is a form on F_q^size, the axes and outputs in it, and the
// stabilizers of a pure first state.
template <class F>
struct Search {
    using T = typename F::T;
    using M = Matrix<F>;
    // What commutes with the outputs and with all rotations left.
    //
    // `members` are rotations left whose rows <v, .> are, with those of the outputs, a basis of the span of all. Row k
    // of `partners` commutes with the outputs and with every member but members[k], which gives 1. So when a member
    // goes, the last rotation left that does not commute with its partner takes its place, or, if there is none, the
    // partner joins `apart`. The rows of `apart` are reduced with their last entries as pivots, in ascending order.
    struct Span {
        M apart, dual, partners;  // `dual` holds the rows <v, .> of `apart`
        vector<int> pivots, members, member_of;
    };
    // The stabilizer group, always in reduced echelon form.
    struct Group : M {
        vector<int> pivots;
    };
    struct State {
        Group group;
        vector<int> left;
        vector<uint64_t> mask;       // the bits of `left`
        std::shared_ptr<Span> span;  // shared by all copies, so `own` comes before a change
    };

    F f;
    int size, half, m, no;
    size_t W;
    M form, axes, outs, dual, dual_out, start;
    size_t words;
    vector<uint64_t> before;  // for each rotation the bits of the earlier ones that do not commute with it
    vector<int> same;         // the first axis equal to each one
    M* found = nullptr;       // gets every Pauli that is measured
    vector<T> spare;
    vector<uint32_t> values;
    std::shared_ptr<Span> whole;  // the span of all rotations

    Search(F field, int size_, const M& form_, const M& axes_, const M& outs_, const M& start_)
        : f(field),
          size(size_),
          half(size_ / 2),
          m(axes_.n),
          no(outs_.n),
          W(F::words(size_)),
          form(form_),
          axes(axes_),
          outs(outs_),
          dual(m, size_),
          dual_out(no, size_),
          start(start_),
          words((static_cast<size_t>(m) + 63) / 64),
          before(words * m),
          same(m) {
        for (int i = 0; i < m; i++) image(axes[i], dual[i]);
        for (int i = 0; i < no; i++) image(outs[i], dual_out[i]);
        for (int i = 0; i < m; i++) {
            same[i] = i;
            for (int j = 0; j < i; j++)
                if (f.dot(dual[i], axes[j], W)) before[i * words + j / 64] |= uint64_t(1) << (j % 64);
            for (int j = 0; j < i; j++)
                if (std::equal(axes[i], axes[i] + W, axes[j])) {
                    same[i] = j;
                    break;
                }
        }
        whole = std::make_shared<Span>();
        Span& p = *whole;
        p.apart = M(size, size);
        p.partners = M(0, size);
        p.member_of.assign(m, -1);
        for (int i = 0; i < size; i++) {
            F::set(p.apart[i], i, 1);
            p.pivots.push_back(i);
        }
        for (int i = 0; i < no; i++) take(p, dual_out[i], -1);
        // The last ones first, so that most rotations that go are no members.
        for (int i = m; i-- > 0 && p.apart.n;) take(p, dual[i], i);
        p.dual = M(p.apart.n, size);
        for (int k = 0; k < p.apart.n; k++) image(p.apart[k], p.dual[k]);
    }

    // out = the row of <v, .>
    void image(const T* v, T* out) const {
        std::fill(out, out + W, T(0));
        F::each(v, size, [&](int j, uint32_t x) { f.add(out, form[j], x, W); });
    }
    static int last(const T* a, int cols) {
        while (cols-- > 0)
            if (F::get(a, cols)) return cols;
        return -1;
    }
    // Adds the row <v, .> of rotation i, or of an output for i = -1, to a span.
    void take(Span& p, const T* row, int i) {
        values.resize(p.apart.n);
        int k = -1;
        for (int a = 0; a < p.apart.n; a++)
            if ((values[a] = f.dot(row, p.apart[a], W)) && k < 0) k = a;
        if (k < 0) return;
        spare.assign(p.apart[k], p.apart[k] + W);
        f.scale(spare.data(), f.inv(values[k]), W);
        // Row k has the first pivot of these, so the others stay reduced.
        for (int a = k + 1; a < p.apart.n; a++) f.add(p.apart[a], spare.data(), f.neg(values[a]), W);
        p.apart.drop(k);
        p.pivots.erase(p.pivots.begin() + k);
        for (int a = 0; a < p.partners.n; a++) f.add(p.partners[a], spare.data(), f.neg(f.dot(row, p.partners[a], W)), W);
        if (i < 0) return;
        p.member_of[i] = p.partners.n;
        p.members.push_back(i);
        p.partners.push(spare.data());
    }
    void remove(State& s, int i) {
        s.left.erase(std::lower_bound(s.left.begin(), s.left.end(), i));
        s.mask[i / 64] &= ~(uint64_t(1) << (i % 64));
        const int k = s.span->member_of[i];
        if (k < 0) return;
        if (s.span.use_count() > 1) s.span = std::make_shared<Span>(*s.span);
        Span& p = *s.span;
        p.member_of[i] = -1;
        for (size_t a = s.left.size(); a-- > 0;) {
            const int j = s.left[a];
            const uint32_t x = f.dot(dual[j], p.partners[k], W);
            if (!x) continue;
            f.scale(p.partners[k], f.inv(x), W);
            for (int b = 0; b < p.partners.n; b++)
                if (b != k) f.add(p.partners[b], p.partners[k], f.neg(f.dot(dual[j], p.partners[b], W)), W);
            p.members[k] = j;
            p.member_of[j] = k;
            return;
        }
        spare.assign(p.partners[k], p.partners[k] + W);
        const int end = p.partners.n - 1;
        if (k != end) {
            std::copy(p.partners[end], p.partners[end] + W, p.partners[k]);
            p.members[k] = p.members[end];
            p.member_of[p.members[k]] = k;
        }
        p.partners.drop(end);
        p.members.pop_back();

        T* v = spare.data();
        for (int a = 0; a < p.apart.n; a++) f.add(v, p.apart[a], f.neg(F::get(v, p.pivots[a])), W);
        const int pivot = last(v, size);
        f.scale(v, f.inv(F::get(v, pivot)), W);
        vector<T> d(W);
        image(v, d.data());
        for (int a = 0; a < p.apart.n; a++)
            if (const uint32_t x = F::get(p.apart[a], pivot)) {
                f.add(p.apart[a], v, f.neg(x), W);
                f.add(p.dual[a], d.data(), f.neg(x), W);
            }
        const auto at = std::lower_bound(p.pivots.begin(), p.pivots.end(), pivot) - p.pivots.begin();
        p.pivots.insert(p.pivots.begin() + at, pivot);
        p.apart.insert(static_cast<int>(at), v);
        p.dual.insert(static_cast<int>(at), d.data());
    }
    bool meets(const State& s, int i) const {
        for (int k = 0; k < s.group.n; k++)
            if (f.dot(dual[i], s.group[k], W)) return true;
        return false;
    }
    // Makes rows [first, n) commute with a Pauli, all but the last one that does not. Returns that one or -1.
    int isolate(M& g, const T* d, int first, const vector<char>* gone) const {
        vector<uint32_t> v(g.n);
        int k = -1;
        for (int i = first; i < g.n; i++)
            if (!(gone && (*gone)[i]) && (v[i] = f.dot(d, g[i], W))) k = i;
        if (k < 0) return k;
        const uint32_t inverse = f.inv(v[k]);
        for (int i = first; i < g.n; i++)
            if (i != k && v[i]) f.add(g[i], g[k], f.neg(f.mul(v[i], inverse)), W);
        return k;
    }
    // Keeps the part of the group that commutes with a Pauli. The row that goes has the last pivot of all that do not
    // commute, so adding it to the others leaves them reduced.
    void restrict(Group& g, const T* d) {
        values.resize(g.n);
        int k = -1;
        for (int i = 0; i < g.n; i++)
            if ((values[i] = f.dot(d, g[i], W)) && (k < 0 || g.pivots[i] > g.pivots[k])) k = i;
        if (k < 0) return;
        const uint32_t inverse = f.inv(values[k]);
        for (int i = 0; i < g.n; i++)
            if (i != k && values[i]) f.add(g[i], g[k], f.neg(f.mul(values[i], inverse)), W);
        g.drop(k);
        g.pivots.erase(g.pivots.begin() + k);
    }
    // Adds a Pauli to the group. False when it is there already.
    bool insert(Group& g, const T* row) {
        spare.assign(row, row + W);
        T* v = spare.data();
        for (int i = 0; i < g.n; i++)
            if (const uint32_t x = F::get(v, g.pivots[i])) f.add(v, g[i], f.neg(x), W);
        const int p = F::lead(v, W);
        if (p < 0) return false;
        f.scale(v, f.inv(F::get(v, p)), W);
        for (int i = 0; i < g.n; i++)
            if (const uint32_t x = F::get(g[i], p)) f.add(g[i], v, f.neg(x), W);
        g.push(v);
        g.pivots.push_back(p);
        return true;
    }
    // The Paulis to measure before each of some rotations, see `_swap_for`, from one elimination.
    struct Swaps {
        M t;
        vector<int> pivots;
        int c = 0;
    };
    Swaps swaps(const State& s, const vector<int>& rotations) const {
        const Span& p = *s.span;
        Swaps out;
        out.c = p.apart.n;
        out.t = M(s.group.n, out.c + static_cast<int>(rotations.size()));
        for (int r = 0; r < s.group.n; r++) {
            for (int k = 0; k < out.c; k++)
                if (const uint32_t x = f.dot(p.dual[k], s.group[r], W)) F::set(out.t[r], k, f.neg(x));
            for (size_t k = 0; k < rotations.size(); k++)
                if (const uint32_t x = f.dot(dual[rotations[k]], s.group[r], W))
                    F::set(out.t[r], out.c + static_cast<int>(k), f.neg(x));
        }
        out.pivots = Algebra<F>{f}.reduce(out.t, out.c, true);
        return out;
    }
    // The Pauli for the rotation in place `column` of `rotations`. False when there is none.
    bool swap_for(const Swaps& w, const M& apart, int column, vector<T>& out) const {
        const int rank = static_cast<int>(w.pivots.size());
        for (int r = rank; r < w.t.n; r++)
            if (F::get(w.t[r], w.c + column)) return false;
        out.assign(W, 0);
        for (int r = 0; r < rank; r++)
            if (const uint32_t x = F::get(w.t[r], w.c + column)) f.add(out.data(), apart[w.pivots[r]], x, W);
        return true;
    }
    // Rotation i. True when it opens a qudit. `all` are the swaps of the state, with that of i in place `column`.
    bool rotate(State& s, int i, const Swaps* all = nullptr, int column = 0) {
        bool grew = false;
        if (meets(s, i)) {
            Swaps own;
            if (!all) {
                own = swaps(s, {i});
                all = &own;
            }
            vector<T> v;
            if (swap_for(*all, s.span->apart, column, v)) {
                vector<T> d(W);
                image(v.data(), d.data());
                restrict(s.group, d.data());
                insert(s.group, v.data());
                if (found) found->push(v.data());
            } else {
                restrict(s.group, dual[i]);
                grew = true;
            }
        }
        remove(s, i);
        return grew;
    }
    // Measures all that commutes with what is left, the outputs and the group.
    bool forget(State& s) {
        if (s.group.n == half) return false;
        const Span& now = *s.span;
        const int c = now.apart.n;
        if (!c) return false;
        // The combinations of `apart` that commute with the group.
        M t(0, c);
        vector<T> d(W), line(t.w);
        for (int k = 0; k < s.group.n; k++) {
            std::fill(line.begin(), line.end(), T(0));
            bool some = false;
            for (int a = 0; a < c; a++)
                if (const uint32_t x = f.dot(now.dual[a], s.group[k], W)) {
                    F::set(line.data(), a, x);
                    some = true;
                }
            if (some) t.push(line.data());
        }
        const Algebra<F> algebra{f};
        M apart = t.n ? algebra.times(algebra.kernel(std::move(t), c), now.apart, size) : now.apart;
        bool any = false;
        vector<char> gone(apart.n, 0);
        for (int a = 0; a < apart.n && s.group.n < half; a++) {
            if (gone[a] || !insert(s.group, apart[a])) continue;
            if (found) found->push(apart[a]);
            any = true;
            image(apart[a], d.data());
            const int k = isolate(apart, d.data(), a + 1, &gone);
            if (k >= 0) gone[k] = 1;
        }
        return any;
    }
    // The rotations left that commute with all the ones left before them.
    vector<int> ready(const State& s) const {
        vector<int> out;
        for (int i : s.left) {
            const uint64_t* b = &before[i * words];
            bool free = true;
            for (size_t w = s.left[0] / 64; w <= static_cast<size_t>(i) / 64 && free; w++) free = !(b[w] & s.mask[w]);
            if (free) out.push_back(i);
        }
        return out;
    }
    void settle(State& s, vector<int>& taken) {
        for (;;) {
            vector<int> free;
            for (int i : ready(s))
                if (!meets(s, i)) free.push_back(i);
            for (int i : free) remove(s, i);
            taken.insert(taken.end(), free.begin(), free.end());
            if (!forget(s) && free.empty()) return;
        }
    }
    State first() const {
        State s{{start, {}}, vector<int>(m), vector<uint64_t>(words), whole};
        for (int k = 0; k < start.n; k++) s.group.pivots.push_back(F::lead(start[k], W));
        std::iota(s.left.begin(), s.left.end(), 0);
        for (int i = 0; i < m; i++) s.mask[i / 64] |= uint64_t(1) << (i % 64);
        return s;
    }
    // The most open qudits of the order of the circuit.
    int circuit() {
        State s = first();
        int peak = 0;
        forget(s);
        for (int i = 0; i < m; i++) {
            rotate(s, i);
            peak = std::max(peak, half - s.group.n);
            forget(s);
        }
        return peak;
    }
    // The greedy order: the rotation that leaves the fewest open qudits, then the fewest rotations, then the
    // first one. Returns its peak, or -1 as soon as that reaches `best`.
    int greedy(vector<int>& order, int best) {
        State s = first();
        order.clear();
        settle(s, order);
        int peak = 0;
        size_t tried = 0;  // since the last look for a signal
        while (!s.left.empty()) {
            const vector<int> can = ready(s);
            if ((tried += can.size()) >= 1024) {
                tried = 0;
                nb::gil_scoped_acquire gil;
                if (PyErr_CheckSignals() != 0) throw nb::python_error();
            }
            const Swaps all = swaps(s, can);
            State best_state;
            vector<int> best_taken;
            int chosen = -1;
            std::pair<int, size_t> best_key;
            bool best_grew = false;
            for (size_t a = 0; a < can.size(); a++) {
                const int i = can[a];
                bool seen = false;
                for (size_t b = 0; b < a && !seen; b++) seen = same[can[b]] == same[i];
                if (seen) continue;
                State t = s;
                const bool grew = rotate(t, i, &all, static_cast<int>(a));
                vector<int> taken;
                settle(t, taken);
                const std::pair<int, size_t> key(half - t.group.n, t.left.size());
                if (chosen < 0 || key < best_key) {
                    chosen = i;
                    best_key = key;
                    best_state = std::move(t);
                    best_taken = std::move(taken);
                    best_grew = grew;
                }
            }
            peak = std::max(peak, half - s.group.n + best_grew);
            if (peak >= best) return -1;
            order.push_back(chosen);
            order.insert(order.end(), best_taken.begin(), best_taken.end());
            s = std::move(best_state);
        }
        return peak;
    }
};

// The operations of a circuit, as sdim.magic._Sweep has them.
struct Ops {
    const int64_t *gid, *qa, *qb, *mul_a, *mul_inv;
    int64_t count;
};
struct Csr {
    const int64_t *ptr, *index, *value;
    int64_t rows;
};

template <class F>
struct Setup {
    using T = typename F::T;
    using M = Matrix<F>;
    struct Pauli {
        vector<T> d;  // x, then z
        int64_t phase = 0;
    };
    // The Pauli acts as w^value on the state, with the value over (1, coins, outcomes).
    struct Member {
        Pauli p;
        vector<T> value;
    };

    F f;
    Algebra<F> algebra;
    int64_t q, phases, half;
    int n = 0;     // qudits of a Pauli
    size_t W = 0;  // words of its x

    vector<Pauli> axes, outputs;
    vector<std::array<int64_t, 3>> angles;
    vector<int64_t> gates;
    M axis_faults, output_faults;  // columns in the order of `column`
    vector<int> column;
    int faults = 0;
    M checks;

    int width = 0, coins = 0, outcomes = 0;
    vector<int> order;
    vector<Step> steps;
    vector<Value> values;
    int refused_width = -1;
    int64_t refused_gate = -1;

    explicit Setup(int64_t q_) : q(q_), phases(q_ == 2 ? 4 : q_), half(q_ == 2 ? 0 : (q_ + 1) / 2) {
        f.q = static_cast<uint64_t>(q);
        algebra.f = f;
    }

    // ------------------------------------------------------------------ Paulis
    static int64_t mod(int64_t a, int64_t m) {
        if constexpr (F::kPerWord == 64) return a & (m - 1);  // m is 2 or 4
        a %= m;
        return a < 0 ? a + m : a;
    }
    Pauli unit() const { return {vector<T>(2 * W, 0), 0}; }
    Pauli single(int kind, int a) const {
        Pauli p = unit();
        F::set(p.d.data() + kind * W, a, 1);
        return p;
    }
    // <a, b>, with a b = w^<a, b> b a.
    int64_t form(const Pauli& a, const Pauli& b) const {
        const T *x = a.d.data(), *y = b.d.data();
        if constexpr (F::kPerWord == 64) {
            T all = 0;
            for (size_t i = 0; i < W; i++) all ^= (x[W + i] & y[i]) ^ (x[i] & y[W + i]);
            return parity(all);
        }
        return mod(int64_t(f.dot(x + W, y, W)) - int64_t(f.dot(x, y + W, W)), q);
    }
    // a <- a b^power
    void times(Pauli& a, const Pauli& b, int64_t power) const {
        if constexpr (F::kPerWord == 64) {
            const int64_t k = mod(power, 4);
            if (!k) return;
            T *x = a.d.data();
            const T *y = b.d.data();
            // The factors after the first one meet a Z part that b has changed at every other one, by <z of b, x of b>.
            T first = 0, self = 0;
            for (size_t i = 0; i < W; i++) {
                first ^= x[W + i] & y[i];
                self ^= y[W + i] & y[i];
            }
            a.phase = (a.phase + k * b.phase + 2 * (k * parity(first) + k / 2 * parity(self))) & 3;
            if (k & 1)
                for (size_t i = 0; i < 2 * W; i++) x[i] ^= y[i];
        } else {
            const int64_t p = mod(power, q);
            if (!p) return;
            a.phase = (a.phase + b.phase * p % q + form(a, b) * p % q * half) % q;
            f.add(a.d.data(), b.d.data(), static_cast<uint32_t>(p), 2 * W);
        }
    }
    Pauli power(const Pauli& b, int64_t p) const {
        Pauli a = unit();
        times(a, b, p);
        return a;
    }
    // The phase that makes a Pauli Hermitian at q = 2 and of order q at odd q.
    int64_t weyl(const Pauli& a) const {
        if constexpr (F::kPerWord == 64) {
            int c = 0;
            for (size_t i = 0; i < W; i++) c += std::popcount(a.d[i] & a.d[W + i]);
            return c & 3;
        }
        return 0;
    }
    static bool zero(const T* a, size_t w) {
        return std::all_of(a, a + w, [](T v) { return v == 0; });
    }

    // ------------------------------------------------------------------ the normal form
    // unit_faults: rows (op it comes before, qudit, x, z).
    void read(int qudits, int fresh, const Ops& ops, const int64_t* unit_faults, int num_faults, const Csr& reads,
              const int64_t* signs, const int64_t* instructions) {
        n = qudits + fresh;
        W = F::words(n);
        vector<Pauli> x, z, records;
        for (int a = 0; a < qudits; a++) {
            x.push_back(single(0, a));
            z.push_back(single(1, a));
        }
        int64_t slots = 0;
        for (int64_t i = 0; i < ops.count; i++)
            if (ops.gid[i] == 14 || ops.gid[i] == 15) slots = std::max(slots, ops.qb[i] + 1);
        vector<Pauli> slot(static_cast<size_t>(slots));
        int last = qudits;
        const int64_t step = phases / q;

        faults = num_faults;
        column.resize(faults);
        std::iota(column.begin(), column.end(), 0);
        std::stable_sort(column.begin(), column.end(), [&](int a, int b) { return unit_faults[4 * a] < unit_faults[4 * b]; });
        size_t at = 0;
        vector<Pauli> pushed;
        vector<int> before;  // the rotations before each fault
        const auto push = [&](int64_t i) {
            for (; at < column.size() && unit_faults[4 * column[at]] == i; at++) {
                const int64_t* e = unit_faults + 4 * column[at];
                Pauli p = power(x[e[1]], e[2]);
                times(p, z[e[1]], e[3]);
                pushed.push_back(std::move(p));
                before.push_back(static_cast<int>(axes.size()));
            }
        };
        const auto turn = [&](Pauli& p, int64_t by) { p.phase = mod(p.phase + by * step, phases); };
        const auto hadamard = [&](int64_t a, bool inverse) {
            if (inverse) {
                Pauli t = power(x[a], -1);
                x[a] = std::move(z[a]);
                z[a] = std::move(t);
            } else {
                Pauli t = power(z[a], -1);
                z[a] = std::move(x[a]);
                x[a] = std::move(t);
            }
        };
        for (int64_t i = 0; i < ops.count; i++) {
            push(i);
            const int64_t g = ops.gid[i], a = ops.qa[i], b = ops.qb[i], c = ops.mul_a[i], inv = ops.mul_inv[i];
            const int s = g == 9 || g == 11 ? 1 : -1;
            switch (g) {
                case 1:
                case 2: turn(z[a], g == 1 ? 1 : -1); break;
                case 3:
                case 4: turn(x[a], g == 3 ? -1 : 1); break;
                case 5:
                case 6: hadamard(a, g == 6); break;
                case 7:
                case 8:
                case 1000: {
                    const int64_t p = g == 7 ? 1 : g == 8 ? -1 : c;
                    if (q == 2) {
                        for (int64_t k = mod(p, 4); k > 0; k--) {
                            times(x[a], z[a], 1);
                            x[a].phase = (x[a].phase + 3) & 3;
                        }
                    } else {
                        times(x[a], z[a], -p);
                    }
                    if (g == 1000) turn(x[a], -inv);
                    break;
                }
                case 9:
                case 10:
                    times(z[b], z[a], s);
                    times(x[a], x[b], -s);
                    break;
                case 11:
                case 12:
                    times(x[a], z[b], -s);
                    times(x[b], z[a], -s);
                    break;
                case 13:
                    std::swap(x[a], x[b]);
                    std::swap(z[a], z[b]);
                    break;
                case 22:
                    z[a] = power(z[a], c);
                    x[a] = power(x[a], inv);
                    break;
                case 14:
                case 15: {
                    const int e = last++;
                    if (g == 15) hadamard(a, true);
                    Pauli r = z[a];
                    times(r, single(1, e), 1);
                    times(x[a], single(0, e), -1);
                    if (g == 15) hadamard(a, false);
                    if (b >= 0) slot[b] = r;
                    records.push_back(std::move(r));
                    break;
                }
                case 16: {
                    const int e = last++;
                    x[a] = single(0, e);
                    z[a] = single(1, e);
                    break;
                }
                case 23:
                case 24: axes.push_back(z[a]); break;
                case 1001: times(z[a], slot[b], c); break;
                case 1002: times(x[a], slot[b], -c); break;
                default: break;
            }
        }
        push(ops.count);
        for (int64_t j = 0; j < reads.rows; j++) {
            Pauli o = unit();
            for (int64_t k = reads.ptr[j]; k < reads.ptr[j + 1]; k++) times(o, records[reads.index[k]], reads.value[k]);
            outputs.push_back(std::move(o));
        }

        // A fault F adds -<F, P> = x_F z_P - z_F x_P to the digit of P.
        const int wide = static_cast<int>(W) * F::kPerWord;
        M dual(2 * wide, faults);
        for (int e = 0; e < faults; e++) {
            const T* d = pushed[e].d.data();
            F::each(d, wide, [&](int j, uint32_t v) { F::set(dual[wide + j], e, v); });
            F::each(d + W, wide, [&](int j, uint32_t v) { F::set(dual[j], e, f.neg(v)); });
        }
        const auto digits = [&](const Pauli& p, T* out) {
            F::each(p.d.data(), 2 * wide, [&](int j, uint32_t v) { f.add(out, dual[j], v, dual.w); });
        };
        axis_faults = M(static_cast<int>(axes.size()), faults);
        output_faults = M(static_cast<int>(outputs.size()), faults);
        for (size_t i = 0; i < axes.size(); i++) {
            digits(axes[i], axis_faults[i]);
            // Later faults do not reach the rotation.
            const auto end = std::upper_bound(before.begin(), before.end(), static_cast<int>(i));
            for (int e = static_cast<int>(end - before.begin()); e < faults; e++) F::set(axis_faults[i], e, 0);
        }
        for (size_t j = 0; j < outputs.size(); j++) digits(outputs[j], output_faults[j]);

        for (size_t i = 0; i < axes.size(); i++) {
            const int64_t s = signs[i];
            if (q == 2)
                angles.push_back({0, mod(s, 8), 0});
            else if (q == 3)
                angles.push_back({0, mod(s, 9), mod(8 * s, 9)});
            else
                angles.push_back({mod(s, q) * f.inv(static_cast<uint32_t>(6 % q)) % q, 0, 0});
            gates.push_back(instructions[i]);
        }
    }

    // ------------------------------------------------------------------ fewer rotations
    // Whether a rotation is a Clifford gate: angles (a k^2 + b k) / q turns up to a constant, a k / 4 at q = 2.
    bool clifford(const std::array<int64_t, 3>& e, int64_t& a, int64_t& b) const {
        if (q > 3) {
            a = e[1];
            b = e[2];
            return e[0] == 0;
        }
        const int64_t one = e[1] - e[0], two = e[2] - e[0];
        if (q == 2) {
            a = mod(one, 8) / 2;
            b = 0;
            return one % 2 == 0;
        }
        const int64_t u = mod(one, 9) / 3, v = mod(two, 9) / 3;
        b = mod(2 * (u - v), 3);
        a = mod(u - b, 3);
        return one % 3 == 0 && two % 3 == 0;
    }
    // The angles for the axis A of a rotation about w^t A^c.
    std::array<int64_t, 3> shifted(const std::array<int64_t, 3>& e, int64_t c, int64_t t) const {
        std::array<int64_t, 3> out{};
        if (q <= 3) {
            for (int64_t k = 0; k < q; k++) out[k] = e[mod(c * k + t, q)];
            return out;
        }
        const int64_t at = e[0] * t % q, c2 = c * c % q;
        out[0] = e[0] * (c2 * c % q) % q;
        out[1] = (3 * at + e[1]) % q * c2 % q;
        out[2] = ((3 * at + 2 * e[1]) % q * t + e[2]) % q * c % q;
        return out;
    }
    void drop(int i) {
        axes.erase(axes.begin() + i);
        angles.erase(angles.begin() + i);
        gates.erase(gates.begin() + i);
        axis_faults.drop(i);
    }
    // Pushes the Clifford rotation i to the end, so every later Pauli Q turns into U^-1 Q U.
    void absorb(int i, int64_t a, int64_t b) {
        const Pauli axis = axes[i];
        const vector<T> own(axis_faults[i], axis_faults[i] + axis_faults.w);
        const auto pass = [&](Pauli& p, T* digits) {
            const int64_t g = form(axis, p);
            if (!g) return;
            int64_t c;
            if (q == 2) {
                c = a & 1;
                times(p, axis, c);
                p.phase = mod(p.phase - a, 4);
            } else {
                c = mod(-2 * a % q * g, q);
                times(p, axis, c);
                p.phase = mod(p.phase - a * g % q * g % q - b * g % q, q);
            }
            f.add(digits, own.data(), static_cast<uint32_t>(c), own.size());
        };
        for (size_t j = i + 1; j < axes.size(); j++) pass(axes[j], axis_faults[j]);
        for (size_t j = 0; j < outputs.size(); j++) pass(outputs[j], output_faults[j]);
    }
    // c with b = a^c up to a phase, or 0.
    uint32_t ratio(const Pauli& a, const Pauli& b) const {
        const int k = F::lead(a.d.data(), 2 * W);
        if (k < 0) return 0;
        const uint32_t c = f.mul(F::get(b.d.data(), k), f.inv(F::get(a.d.data(), k)));
        if (!c) return 0;
        vector<T> d = b.d;
        f.add(d.data(), a.d.data(), f.neg(c), d.size());
        return zero(d.data(), d.size()) ? c : 0;
    }
    bool simplify_once(bool quiet) {
        const int m = static_cast<int>(axes.size());
        const auto commutes = [&](int i, int first, int last) {
            for (int j = first; j < last; j++)
                if (form(axes[i], axes[j])) return false;
            return true;
        };
        for (int i = 0; i < m; i++) {
            const bool known = zero(axes[i].d.data(), W) && commutes(i, 0, i);
            const bool unseen = !known && commutes(i, i + 1, m) &&
                                std::all_of(outputs.begin(), outputs.end(), [&](auto& o) { return !form(axes[i], o); });
            int64_t a, b;
            const bool gate = !known && !unseen && clifford(angles[i], a, b);
            if (gate) absorb(i, a, b);
            if (known || unseen || gate) {
                drop(i);
                return true;
            }
        }
        for (int i = 0; i < m; i++)
            for (int j = i + 1; j < m; j++) {
                if (const uint32_t c = ratio(axes[i], axes[j])) {
                    vector<T> gap(axis_faults[j], axis_faults[j] + axis_faults.w);
                    f.add(gap.data(), axis_faults[i], f.neg(c), gap.size());
                    const bool apart = !zero(gap.data(), gap.size());
                    if (quiet || !apart) {
                        if (apart) checks.push(gap.data());
                        const int64_t t = mod(axes[j].phase - power(axes[i], c).phase, phases) / (q == 2 ? 2 : 1);
                        const std::array<int64_t, 3> add = shifted(angles[j], c, t);
                        const int64_t turn = q == 2 ? 8 : q == 3 ? 9 : q;
                        for (int k = 0; k < 3; k++) angles[i][k] = (angles[i][k] + add[k]) % turn;
                        drop(j);
                        return true;
                    }
                }
                if (form(axes[i], axes[j])) break;
            }
        return false;
    }
    void simplify(bool quiet) {
        checks = M(0, faults);
        while (simplify_once(quiet)) {
        }
        checks = in_order(checks);
        algebra.reduce(checks, faults);
    }
    // The columns in the order in which the faults were given.
    M in_order(const M& a) const {
        M out(a.n, faults);
        for (int i = 0; i < a.n; i++) F::each(a[i], faults, [&](int j, uint32_t v) { F::set(out[i], column[j], v); });
        return out;
    }

    // ------------------------------------------------------------------ the steps, `_Builder`
    size_t value_words = 0;
    int first_outcome = 0;
    vector<Member> group;
    vector<int> leads;                       // the pivot of each member of the group
    vector<std::pair<Member, Member>> open;  // X and Z of each open qudit

    Member blank() const { return {unit(), vector<T>(value_words, 0)}; }
    int64_t reduced(int64_t a) const { return mod(a, phases); }
    void times(Member& a, const Member& b, int64_t power) const {
        f.add(a.value.data(), b.value.data(), static_cast<uint32_t>(mod(power, q)), value_words);
        times(a.p, b.p, power);
    }
    void shift(vector<T>& value, int64_t by) const {
        F::set(value.data(), 0, static_cast<uint32_t>(mod(F::get(value.data(), 0) + by, q)));
    }
    bool contains(const Pauli& p) const {
        vector<T> r = p.d;
        for (size_t k = 0; k < group.size(); k++) f.add(r.data(), group[k].p.d.data(), f.neg(F::get(r.data(), leads[k])), 2 * W);
        return zero(r.data(), r.size());
    }
    void join(Member member) {
        for (size_t k = 0; k < group.size(); k++)
            if (const uint32_t c = F::get(member.p.d.data(), leads[k])) times(member, group[k], -int64_t(c));
        const int first = F::lead(member.p.d.data(), 2 * W);
        Member one = blank();
        times(one, member, f.inv(F::get(member.p.d.data(), first)));
        for (Member& s : group)
            if (const uint32_t c = F::get(s.p.d.data(), first)) times(s, one, -int64_t(c));
        group.push_back(std::move(one));
        leads.push_back(first);
    }
    void join_coin(const Pauli& p) {
        Member c{p, vector<T>(value_words, 0)};
        F::set(c.value.data(), ++coins, 1);
        join(std::move(c));
    }
    // The digits on the open qudits and the value t with p = w^t X^x Z^z. The Pauli commutes with the group.
    vector<T> split(const Pauli& p, vector<uint32_t>& xs, vector<uint32_t>& zs) const {
        const size_t k = open.size();
        xs.resize(k);
        zs.resize(k);
        Member whole = blank();
        int64_t dots = 0;
        for (size_t i = 0; i < k; i++) {
            xs[i] = static_cast<uint32_t>(form(open[i].second.p, p));
            zs[i] = static_cast<uint32_t>(mod(-form(open[i].first.p, p), q));
            dots = reduced(dots + reduced(int64_t(xs[i]) * zs[i]));
            times(whole, open[i].first, xs[i]);
            times(whole, open[i].second, zs[i]);
        }
        vector<T> rest = p.d;
        f.add(rest.data(), whole.p.d.data(), f.neg(1), rest.size());
        for (size_t g = 0; g < group.size(); g++)
            if (const uint32_t c = F::get(rest.data(), leads[g])) {
                f.add(rest.data(), group[g].p.d.data(), f.neg(c), rest.size());
                times(whole, group[g], c);
            }
        if (!zero(rest.data(), rest.size())) throw std::runtime_error("a Pauli outside of the group and the open qudits");
        int64_t gap = p.phase - whole.p.phase;
        if (q == 2) {
            gap -= dots;
            if (gap & 1) throw std::runtime_error("a Pauli that is not Hermitian");
            gap /= 2;
        } else {
            gap -= dots * half % q;
        }
        shift(whole.value, gap);
        return whole.value;
    }
    // The members that do not commute with p, as (place, <member, p>).
    vector<std::pair<int, int64_t>> outside(const Pauli& p) const {
        vector<std::pair<int, int64_t>> out;
        for (size_t k = 0; k < group.size(); k++)
            if (const int64_t c = form(group[k].p, p)) out.emplace_back(static_cast<int>(k), c);
        return out;
    }
    // Makes all of them but the last commute, and takes that one out of the group.
    Member isolate(const vector<std::pair<int, int64_t>>& out, int64_t& inverse) {
        const int k = out.back().first;
        inverse = f.inv(static_cast<uint32_t>(out.back().second));
        Member s = group[k];
        for (size_t i = 0; i + 1 < out.size(); i++) times(group[out[i].first], s, -reduced(out[i].second * inverse));
        group.erase(group.begin() + k);
        leads.erase(leads.begin() + k);
        return s;
    }
    static bool any(const vector<uint32_t>& a) {
        return std::any_of(a.begin(), a.end(), [](uint32_t v) { return v != 0; });
    }
    Value value(const vector<T>& row) const {
        Value v;
        v.constant = F::get(row.data(), 0);
        for (int i = 0; i < coins; i++)
            if (const uint32_t c = F::get(row.data(), 1 + i)) v.coins.emplace_back(i, c);
        for (int i = 0; i < outcomes; i++)
            if (const uint32_t c = F::get(row.data(), first_outcome + i)) v.outcomes.emplace_back(i, c);
        return v;
    }
    void rotate(int i, const Pauli& p) {
        const auto out = outside(p);
        vector<uint32_t> xs, zs;
        if (out.empty()) {
            const vector<T> v = split(p, xs, zs);
            if (any(xs) || any(zs)) steps.push_back({true, false, i, xs, zs, value(v)});
            return;
        }
        int64_t inverse;
        const Member s = isolate(out, inverse);
        Member rest{p, vector<T>(value_words, 0)};
        vector<std::pair<int64_t, int64_t>> parts;
        for (const auto& [x, z] : open) parts.emplace_back(form(z.p, p), mod(-form(x.p, p), q));
        for (size_t k = 0; k < open.size(); k++) {
            times(rest, open[k].first, -parts[k].first);
            times(rest, open[k].second, -parts[k].second);
        }
        rest.p.phase = weyl(rest.p);
        rest.value.assign(value_words, 0);
        Member z = blank();
        times(z, s, inverse);
        const int64_t plain = weyl(z.p);
        int64_t gap = z.p.phase - plain;
        if (q == 2) gap = (gap - (gap & 1)) / 2;
        shift(z.value, -gap);
        z.p.phase = plain;
        open.emplace_back(std::move(rest), std::move(z));
        // The value of the new X is free. This one makes the digit of the rotation vanish.
        vector<T> v = split(p, xs, zs);
        f.scale(v.data(), f.neg(1), value_words);
        open.back().first.value = std::move(v);
        width = std::max(width, static_cast<int>(open.size()));
        steps.push_back({true, true, i, xs, zs, {}});
    }
    void measure(const Pauli& p) {
        const auto out = outside(p);
        int64_t inverse;
        if (!out.empty()) {
            const Member s = isolate(out, inverse);
            for (auto& [x, z] : open)
                for (Member* k : {&x, &z}) times(*k, s, -reduced(form(k->p, p) * inverse));
            join_coin(p);
            return;
        }
        vector<uint32_t> xs, zs;
        vector<T> v = split(p, xs, zs);
        const bool flips = any(xs);
        if (!flips && !any(zs)) return;
        const int outcome = outcomes++;
        steps.push_back({false, false, outcome, xs, zs, {}});
        F::set(v.data(), first_outcome + outcome, 1);
        const vector<uint32_t>& by = flips ? xs : zs;
        int at = static_cast<int>(by.size()) - 1;
        while (!by[at]) at--;
        inverse = f.inv(by[at]);
        const Member use = flips ? open[at].second : open[at].first;
        for (int i = 0; i < static_cast<int>(by.size()); i++) {
            if (i == at) continue;
            const int64_t a = mod(zs[i] * inverse, q), b = mod(xs[i] * inverse, q);
            times(open[i].first, use, flips ? a : -a);
            times(open[i].second, use, flips ? -b : 0);
        }
        open.erase(open.begin() + at);
        join({p, std::move(v)});
    }

    // ------------------------------------------------------------------ make_plan
    void plan(bool search, double max_amplitudes) {
        const int m = static_cast<int>(axes.size()), no = static_cast<int>(outputs.size()), rows_n = m + no;
        const int wide = static_cast<int>(W) * F::kPerWord;  // columns of x with the padding
        const auto pauli = [&](int i) -> const Pauli& { return i < m ? axes[i] : outputs[i - m]; };
        M rows(rows_n, 2 * wide), flipped(rows_n, 2 * wide);
        for (int i = 0; i < rows_n; i++) {
            const T* d = pauli(i).d.data();
            std::copy(d, d + 2 * W, rows[i]);
            std::copy(d + W, d + 2 * W, flipped[i]);
            std::copy(d, d + W, flipped[i] + W);
            f.scale(flipped[i] + W, f.neg(1), W);
        }
        M commutators(rows_n, rows_n);
        for (int i = 0; i < rows_n; i++)
            for (int j = 0; j < rows_n; j++) F::set(commutators[i], j, f.dot(flipped[i], rows[j], 2 * W));
        const M flips = algebra.columns(rows, 0, wide);

        const M partner = partners(commutators, flips, m, wide);
        const int given = static_cast<int>(partner_count);
        // `reduced`: the problem in a basis of the axes, outputs and partners.
        const int all = rows_n + given;
        M joined(all, all);
        algebra.put(joined, 0, 0, commutators, rows_n);
        algebra.put(joined, 0, rows_n, partner, given);
        algebra.put(joined, rows_n, 0, algebra.negated(algebra.transpose(partner, given)), rows_n);
        M echelon = joined;
        const vector<int> basis = algebra.reduce(echelon, all);
        const int size = static_cast<int>(basis.size());
        M on_basis(all, size), form_(size, size), coordinates(all, size), known(0, size);
        vector<int> where(all, -1);
        for (int k = 0; k < size; k++) where[basis[k]] = k;
        for (int i = 0; i < all; i++)
            F::each(joined[i], all, [&](int c, uint32_t v) {
                if (where[c] >= 0) F::set(on_basis[i], where[c], v);
            });
        for (int k = 0; k < size; k++) std::copy(on_basis[basis[k]], on_basis[basis[k]] + on_basis.w, form_[k]);
        if (size) {
            M solve(size, size + all);
            algebra.put(solve, 0, 0, algebra.transpose(form_, size), size);
            algebra.put(solve, 0, size, algebra.transpose(on_basis, size), all);
            algebra.reduce(solve, size + all);
            coordinates = algebra.transpose(algebra.columns(solve, size, size + all), all);
            M coin(all, wide + given);
            algebra.put(coin, 0, 0, flips, wide);
            for (int k = 0; k < given; k++) F::set(coin[rows_n + k], wide + k, 1);
            known = algebra.times(algebra.kernel(algebra.transpose(coin, wide + given), all), coordinates, size);
            algebra.reduce(known, size);
        }
        // `pure`: the other half of a mixed first state.
        const int more = 2 * (size / 2 - known.n), total = size + more;
        M form(total, total), start(0, total), twin(more, more), axis_rows(m, total), output_rows(no, total);
        algebra.put(form, 0, 0, form_, size);
        if (more) {
            M rest(0, size);
            if (known.n) {
                const M commute = algebra.kernel(algebra.times(known, form_, size), size);
                M both = algebra.transpose(algebra.stack(known, commute, size), size);
                for (int k : algebra.reduce(both, known.n + commute.n))
                    if (k >= known.n) rest.push(commute[k - known.n]);
            } else {
                rest = M(size, size);
                for (int i = 0; i < size; i++) F::set(rest[i], i, 1);
            }
            twin = algebra.negated(algebra.times(algebra.times(rest, form_, size), algebra.transpose(rest, size), more));
            algebra.put(form, size, size, twin, more);
            start = M(known.n + more, total);
            algebra.put(start, 0, 0, known, size);
            algebra.put(start, known.n, 0, rest, size);
            for (int k = 0; k < more; k++) F::set(start[known.n + k], size + k, 1);
            algebra.reduce(start, total);
        } else {
            start = known;  // reduced
        }
        for (int i = 0; i < rows_n; i++)
            F::each(coordinates[i], size, [&](int k, uint32_t v) { F::set(i < m ? axis_rows[i] : output_rows[i - m], k, v); });

        Search<F> s(f, total, form, axis_rows, output_rows, start);
        int peak = s.circuit();
        order.resize(m);
        std::iota(order.begin(), order.end(), 0);
        if (search && peak > 0) {
            vector<int> found;
            const int w = s.greedy(found, peak);
            if (w >= 0) {
                peak = w;
                order = std::move(found);
            }
        }
        double amplitudes = 1;
        for (int k = 0; k < peak; k++) amplitudes *= static_cast<double>(q);
        const bool refused = amplitudes > max_amplitudes;

        // Paulis for the partners and the other half, on qudits of their own.
        M solve(rows_n, 2 * wide + given);
        algebra.put(solve, 0, 0, flipped, 2 * wide);
        algebra.put(solve, 0, 2 * wide, partner, given);
        const vector<int> pivots = algebra.reduce(solve, 2 * wide + given);
        M real(given, 2 * wide);
        for (int i = 0; i < solve.n; i++)
            for (int k = 0; k < given; k++)
                if (const uint32_t v = F::get(solve[i], 2 * wide + k)) F::set(real[k], pivots[i], v);
        const int extra = given + more, base = n;
        n = base + extra;
        W = F::words(n);
        const auto widen = [&](const T* row, int64_t phase) {
            Pauli p = unit();
            F::each(row, 2 * wide,
                    [&](int c, uint32_t v) { F::set(p.d.data() + (c < wide ? 0 : W), c < wide ? c : c - wide, v); });
            p.phase = phase;
            return p;
        };
        for (Pauli& p : axes) p = widen(p.d.data(), p.phase);
        for (Pauli& p : outputs) p = widen(p.d.data(), p.phase);
        vector<Pauli> found_real, added;
        for (int k = 0; k < given; k++) found_real.push_back(widen(real[k], 0));
        for (int k = 0; k < extra; k++) {
            Pauli p = k < given ? found_real[k] : unit();
            F::set(p.d.data(), base + k, 1);
            for (int l = 0; l <= k; l++) {
                int64_t v = 0;
                if (k < given)
                    v = mod(-this->form(found_real[k], found_real[l]), q);
                else if (l >= given)
                    v = F::get(twin[k - given], l - given);
                if (v) F::set(p.d.data() + W, base + l, static_cast<uint32_t>(v));
            }
            added.push_back(std::move(p));
        }
        vector<const Pauli*> of_basis;
        for (int b : basis) of_basis.push_back(b < rows_n ? &pauli(b) : &added[b - rows_n]);
        for (int k = 0; k < more; k++) of_basis.push_back(&added[given + k]);
        const auto lift = [&](const T* v) {
            Pauli p = unit();
            F::each(v, total, [&](int k, uint32_t c) { times(p, *of_basis[k], c); });
            p.phase = weyl(p);
            return p;
        };
        first_outcome = 1 + 2 * (rows_n + extra) + m;
        value_words = F::words(first_outcome + 2 * (rows_n + extra) + m);

        // The first state: the combinations of all rows without an X, then the coins, then the pure rest.
        M span = rows;
        algebra.reduce(span, 2 * wide);
        vector<Pauli> spanning;
        for (int i = 0; i < span.n; i++) spanning.push_back(widen(span[i], 0));
        const auto combine = [&](const T* c) {
            Pauli p = unit();
            F::each(c, span.n, [&](int k, uint32_t v) { f.add(p.d.data(), spanning[k].d.data(), v, 2 * W); });
            p.phase = weyl(p);
            return p;
        };
        const M plain = algebra.kernel(algebra.transpose(algebra.columns(span, 0, wide), wide), span.n);
        for (int i = 0; i < plain.n; i++) join({combine(plain[i]), vector<T>(value_words, 0)});
        M meets(span.n + given, span.n);
        for (int a = 0; a < span.n; a++)
            for (int b = a; b < meets.n; b++) {
                const uint32_t v = static_cast<uint32_t>(this->form(spanning[a], b < span.n ? spanning[b] : added[b - span.n]));
                F::set(meets[b], a, v);
                if (b < span.n) F::set(meets[a], b, f.neg(v));
            }
        const M centre = algebra.kernel(meets, span.n);
        for (int i = 0; i < centre.n; i++) {
            const Pauli p = combine(centre[i]);
            if (!contains(p)) join_coin(p);
        }
        for (int i = 0; i < start.n; i++) {
            const Pauli p = lift(start[i]);
            if (!contains(p)) join({p, vector<T>(value_words, 0)});
        }

        M measured(0, total);
        s.found = &measured;
        const auto flush = [&] {
            for (int i = 0; i < measured.n; i++) measure(lift(measured[i]));
            measured.clear();
        };
        auto state = s.first();
        s.forget(state);
        flush();
        for (int i : order) {
            s.rotate(state, i);
            flush();
            rotate(i, axes[i]);
            if (refused && static_cast<int>(open.size()) == peak) {
                refused_width = peak;
                refused_gate = gates[i];
                return;
            }
            s.forget(state);
            flush();
            if (static_cast<int>(open.size()) != s.half - state.group.n)
                throw std::runtime_error("the open qudits differ from the width");
        }
        if (!open.empty()) throw std::runtime_error("open qudits are left at the end");
        for (const Pauli& o : outputs) measure(o);
        for (const Pauli& o : outputs) {
            vector<uint32_t> xs, zs;
            values.push_back(value(split(o, xs, zs)));
        }
    }

    size_t partner_count = 0;
    // `_magic_order.partners`.
    M partners(const M& commutators, const M& flips, int m, int wide) {
        const int size = commutators.n;
        const M centre = algebra.kernel(algebra.transpose(commutators, size), size);
        partner_count = 0;
        if (!centre.n) return M(size, 0);
        const M known =
            algebra.times(algebra.kernel(algebra.transpose(algebra.times(centre, flips, wide), wide), centre.n), centre, size);
        const M ends = algebra.times(algebra.kernel(algebra.transpose(algebra.columns(centre, 0, m), m), centre.n), centre, size);
        M fixed = algebra.stack(known, ends, size);
        algebra.reduce(fixed, size);
        M both = algebra.transpose(algebra.stack(fixed, centre, size), size), free(0, size);
        for (int k : algebra.reduce(both, fixed.n + centre.n))
            if (k >= fixed.n) free.push(centre[k - fixed.n]);
        const int count = free.n;
        partner_count = count;
        M solve(fixed.n + count, size + count);
        algebra.put(solve, 0, 0, algebra.stack(fixed, free, size), size);
        for (int i = 0; i < count; i++) F::set(solve[fixed.n + i], size + i, 1);
        const vector<int> pivots = algebra.reduce(solve, size + count);
        M out(size, count);
        for (int i = 0; i < solve.n; i++)
            for (int k = 0; k < count; k++)
                if (const uint32_t v = F::get(solve[i], size + k)) F::set(out[pivots[i]], k, v);
        return out;
    }
};

// ---------------------------------------------------------------------- the Python class
using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64_2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

using Table = std::pair<vector<int64_t>, size_t>;  // the entries and the number of rows

class StateSetup {
public:
    // ops: gid, qa, qb, mul_a, mul_inv. reads: the records of each output as (ptr, record, coefficient).
    // merge: 0 no, 1 yes, 2 yes for quiet faults. order: 0 the circuit's, 1 searched, -1 stops after the merge.
    StateSetup(int64_t q, int64_t qudits, const nb::tuple& ops, I64_2 faults, const nb::tuple& reads, I64 signs, I64 instructions,
               int merge, int order, double max_amplitudes) {
        I64 a[5], r[3];
        if (ops.size() != 5 || reads.size() != 3) throw nb::value_error("MagicStateSetup: wrong number of arrays");
        for (int i = 0; i < 5; i++) a[i] = nb::cast<I64>(ops[i]);
        for (int i = 0; i < 3; i++) r[i] = nb::cast<I64>(reads[i]);
        check(q, qudits, a, faults, r, signs, instructions);
        nb::gil_scoped_release release;
        const auto run = [&](auto field) {
            using F = decltype(field);
            Setup<F> s(q);
            int fresh = 0;
            for (size_t i = 0; i < a[0].shape(0); i++) fresh += a[0].data()[i] >= 14 && a[0].data()[i] <= 16;
            s.read(static_cast<int>(qudits), fresh,
                   {a[0].data(), a[1].data(), a[2].data(), a[3].data(), a[4].data(), static_cast<int64_t>(a[0].shape(0))},
                   faults.data(), static_cast<int>(faults.shape(0)),
                   {r[0].data(), r[1].data(), r[2].data(), static_cast<int64_t>(r[0].shape(0)) - 1}, signs.data(),
                   instructions.data());
            if (merge) s.simplify(merge == 2);
            keep(s);
            if (order >= 0) s.plan(order == 1, max_amplitudes);
            finish(s);
        };
        if (q == 2)
            run(Bits{});
        else
            run(Digits{});
    }

    Plan plan;
    Table axes, outputs, checks;
    vector<int64_t> gates, order;
    int refused_width = -1;
    int64_t refused_gate = -1;

private:
    static void require(bool ok) {
        if (!ok) throw nb::value_error("MagicStateSetup: the arrays do not fit each other");
    }
    static void check(int64_t q, int64_t qudits, const I64* a, const I64_2& faults, const I64* r, const I64& signs,
                      const I64& instructions) {
        require(q >= 2 && q < (int64_t(1) << 31) && qudits >= 0 && qudits < (1 << 24));
        const size_t count = a[0].shape(0);
        for (int i = 1; i < 5; i++) require(a[i].shape(0) == count);
        const int64_t *g = a[0].data(), *x = a[1].data(), *y = a[2].data(), *c = a[3].data(), *e = a[4].data();
        int64_t records = 0, rotations = 0;
        vector<char> written(count + 1, 0);
        for (size_t i = 0; i < count; i++) {
            const int64_t k = g[i];
            if ((k >= 1 && k <= 16) || (k >= 22 && k <= 24) || (k >= 1000 && k <= 1002)) require(x[i] >= 0 && x[i] < qudits);
            if (k >= 9 && k <= 13) require(y[i] >= 0 && y[i] < qudits && y[i] != x[i]);
            if (k == 1001 || k == 1002) require(y[i] >= 0 && y[i] <= int64_t(count) && written[y[i]]);
            if (k == 14 || k == 15) {
                require(y[i] >= -1 && y[i] <= int64_t(count));
                if (y[i] >= 0) written[y[i]] = 1;
                records++;
            }
            require(c[i] > -q && c[i] < q && e[i] > -q && e[i] < q);
            rotations += k == 23 || k == 24;
        }
        require(faults.shape(1) == 4);
        for (size_t i = 0; i < faults.shape(0); i++) {
            const int64_t* f = faults.data() + 4 * i;
            require(f[0] >= 0 && f[0] <= int64_t(count) && f[1] >= 0 && f[1] < qudits);
            require(f[2] > -q && f[2] < q && f[3] > -q && f[3] < q);
        }
        require(r[0].shape(0) >= 1 && r[1].shape(0) == r[2].shape(0) && r[0].data()[0] == 0);
        const size_t rows = r[0].shape(0) - 1;
        for (size_t i = 0; i < rows; i++) require(r[0].data()[i] <= r[0].data()[i + 1]);
        require(r[0].data()[rows] == int64_t(r[1].shape(0)));
        for (size_t i = 0; i < r[1].shape(0); i++) {
            require(r[1].data()[i] >= 0 && r[1].data()[i] < records);
            require(r[2].data()[i] > -q && r[2].data()[i] < q);
        }
        require(int64_t(signs.shape(0)) == rotations && int64_t(instructions.shape(0)) == rotations);
        for (size_t i = 0; i < signs.shape(0); i++) require(signs.data()[i] > -q * 9 && signs.data()[i] < q * 9);
    }
    // The normal form, before the Paulis get more qudits.
    template <class F>
    void keep(const Setup<F>& s) {
        const auto table = [&](const auto& paulis) {
            Table t;
            t.second = paulis.size();
            for (const auto& p : paulis) {
                for (int j = 0; j < s.n; j++) t.first.push_back(F::get(p.d.data(), j));
                for (int j = 0; j < s.n; j++) t.first.push_back(F::get(p.d.data() + s.W, j));
                t.first.push_back(p.phase);
            }
            return t;
        };
        axes = table(s.axes);
        outputs = table(s.outputs);
        checks.second = s.checks.n;
        for (int i = 0; i < s.checks.n; i++)
            for (int j = 0; j < s.faults; j++) checks.first.push_back(F::get(s.checks[i], j));
        size = s.n;
    }
    template <class F>
    void finish(Setup<F>& s) {
        const auto digits = [&](const Matrix<F>& a) {
            vector<vector<uint32_t>> rows(a.n, vector<uint32_t>(s.faults, 0));
            for (int i = 0; i < a.n; i++) F::each(a[i], s.faults, [&](int j, uint32_t v) { rows[i][s.column[j]] = v; });
            return rows;
        };
        plan.q = static_cast<uint64_t>(s.q);
        plan.width = s.width;
        plan.coins = s.coins;
        plan.outcomes = s.outcomes;
        plan.faults = s.faults;
        plan.steps = std::move(s.steps);
        plan.outputs = std::move(s.values);
        plan.angles = std::move(s.angles);
        plan.axis_faults = digits(s.axis_faults);
        plan.output_faults = digits(s.output_faults);
        gates = std::move(s.gates);
        order.assign(s.order.begin(), s.order.end());
        refused_width = s.refused_width;
        refused_gate = s.refused_gate;
    }

public:
    int size = 0;
};

nb::object table(const Table& t, size_t columns) {
    // numpy_array takes 0 columns as one dimension.
    if (!columns) return nb::module_::import_("numpy").attr("zeros")(nb::make_tuple(t.second, 0), "int64");
    return sdim_native::numpy_array<int64_t>(vector<int64_t>(t.first), t.second, columns);
}

nb::object digit_table(const vector<vector<uint32_t>>& rows, int columns) {
    Table t;
    t.second = rows.size();
    for (const auto& r : rows) t.first.insert(t.first.end(), r.begin(), r.end());
    return table(t, static_cast<size_t>(columns));
}

vector<int64_t> value_row(const Plan& p, const Value& v) {
    vector<int64_t> row(1 + p.coins + p.outcomes, 0);
    row[0] = v.constant;
    for (const auto& [i, c] : v.coins) row[1 + i] = c;
    for (const auto& [i, c] : v.outcomes) row[1 + p.coins + i] = c;
    return row;
}

nb::object value_table(const Plan& p, const vector<Value>& values) {
    Table t;
    t.second = values.size();
    for (const Value& v : values) {
        const vector<int64_t> row = value_row(p, v);
        t.first.insert(t.first.end(), row.begin(), row.end());
    }
    return table(t, static_cast<size_t>(1 + p.coins + p.outcomes));
}

}  // namespace

const sdim_state::Plan& sdim_state::plan_of(nb::handle setup) { return nb::cast<const StateSetup&>(setup).plan; }

void sdim_state::register_magic_order(nb::module_& m) {
    nb::class_<StateSetup>(m, "MagicStateSetup", "The normal form and the plan of sdim._magic_state for a circuit.")
        .def(nb::init<int64_t, int64_t, const nb::tuple&, I64_2, const nb::tuple&, I64, I64, int, int, double>(), "q"_a,
             "qudits"_a, "ops"_a, "faults"_a.noconvert(), "reads"_a, "signs"_a.noconvert(), "instructions"_a.noconvert(),
             "merge"_a, "order"_a, "max_amplitudes"_a)
        .def_ro("refused_width", &StateSetup::refused_width)
        .def_ro("refused_gate", &StateSetup::refused_gate)
        .def_prop_ro("width", [](const StateSetup& s) { return s.plan.width; })
        .def_prop_ro("num_coins", [](const StateSetup& s) { return s.plan.coins; })
        .def_prop_ro("num_outcomes", [](const StateSetup& s) { return s.plan.outcomes; })
        .def_prop_ro(
            "num_rotations", [](const StateSetup& s) { return s.axes.second; }, "The rotations left after the merge.")
        .def(
            "normal",
            [](const StateSetup& s) {
                vector<int64_t> angles;
                const size_t w = s.plan.q == 2 ? 2 : 3;
                for (const auto& a : s.plan.angles) angles.insert(angles.end(), a.begin(), a.begin() + w);
                const size_t wide = 2 * static_cast<size_t>(s.size) + 1;
                return nb::make_tuple(table(s.axes, wide), table({angles, s.plan.angles.size()}, w), table(s.outputs, wide),
                                      digit_table(s.plan.axis_faults, s.plan.faults),
                                      digit_table(s.plan.output_faults, s.plan.faults),
                                      sdim_native::numpy_array<int64_t>(vector<int64_t>(s.gates)),
                                      table(s.checks, static_cast<size_t>(s.plan.faults)));
            },
            "(axes, angles, outputs, axis_faults, output_faults, gates, rows of the quiet faults).")
        .def("order", [](const StateSetup& s) { return sdim_native::numpy_array<int64_t>(vector<int64_t>(s.order)); })
        .def("outputs", [](const StateSetup& s) { return value_table(s.plan, s.plan.outputs); })
        .def(
            "steps",
            [](const StateSetup& s) {
                nb::list out;
                for (const Step& t : s.plan.steps) {
                    nb::list x, z;
                    for (uint32_t v : t.x) x.append(v);
                    for (uint32_t v : t.z) z.append(v);
                    nb::object digit = nb::none();
                    if (t.rotate) digit = sdim_native::numpy_array<int64_t>(value_row(s.plan, t.digit));
                    out.append(nb::make_tuple(t.rotate, t.index, t.grow, nb::tuple(x), nb::tuple(z), digit));
                }
                return out;
            },
            "(rotate, index, grow, x, z, digit) of each step.");
}
