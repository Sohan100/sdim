// See prime_power_frame.hpp.
//
// A collapse to the outcome m of Z_a, whose string is M, is a change of the virtual qudits. In each type it takes two steps, a
// product of CNOTs each, that leave M on at most two qudits of that type and keep the state. What is left is a problem on at most
// e + 2 qudits: the subgroup that commutes with M, and M itself, brought to one type per qudit. All this multiplies the matrix of
// the strings from the right. Gates multiply it from the left, so a string can wait with its changes until something reads it.
#include "prime_power_frame.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "numpy_out.hpp"

namespace nb = nanobind;

namespace sdim_native {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U16 = std::uint16_t;
using U8 = std::uint8_t;

U64 inverse_mod(U64 k, U64 m) {
    I64 a = static_cast<I64>(k % m), b = static_cast<I64>(m), x = 1, y = 0;
    while (b) {
        const I64 f = a / b;
        a = std::exchange(b, a - f * b);
        x = std::exchange(y, x - f * y);
    }
    if (a != 1) throw std::invalid_argument("the number has no inverse");
    return static_cast<U64>(x < 0 ? x + static_cast<I64>(m) : x);
}

namespace {

#if defined(_MSC_VER) && !defined(__clang__)
#define SDIM_INLINE __forceinline
#define SDIM_RESTRICT __restrict
#else
#define SDIM_INLINE inline __attribute__((always_inline))
#define SDIM_RESTRICT __restrict__
#endif

template <class T>
using Wide = std::conditional_t<sizeof(T) == 1, U16, std::conditional_t<sizeof(T) == 2, U32, U64>>;

// Numbers mod D in words T, with D a power of 2 or an odd number below half the range of T. A factor f comes with
// w = floor(f 2^B / D) for the B bits of a word, and then c f - floor(c w / 2^B) D is c f mod D or that plus D (Shoup).
template <class T, bool kTwo>
struct Words {
    static constexpr int kBits = 8 * static_cast<int>(sizeof(T));

    static SDIM_INLINE T times(T c, T f, T w, T D) {
        const T high = static_cast<T>(static_cast<Wide<T>>(static_cast<Wide<T>>(c) * w) >> kBits);
        return static_cast<T>(static_cast<Wide<T>>(static_cast<Wide<T>>(c) * f) - static_cast<Wide<T>>(static_cast<Wide<T>>(high) * D));
    }
    // The sum of v f mod D.
    static SDIM_INLINE U64 dot(const T* SDIM_RESTRICT v, const T* SDIM_RESTRICT f, const T* SDIM_RESTRICT w, I64 n, T D) {
        if constexpr (kTwo) {
            T sum = 0;
            for (I64 i = 0; i < n; ++i) sum = static_cast<T>(sum + static_cast<T>(static_cast<U32>(v[i]) * f[i]));
            return sum & static_cast<T>(D - 1);
        } else {
            constexpr I64 kPart = 1 << 14;
            U64 sum = 0;
            for (I64 from = 0; from < n; from += kPart) {
                Wide<T> part = 0;
                const I64 to = std::min(n, from + kPart);
                for (I64 i = from; i < to; ++i) part += times(v[i], f[i], w[i], D);
                sum += part;
            }
            return sum % D;
        }
    }
    // v -= c f
    static SDIM_INLINE void take(T* SDIM_RESTRICT v, T c, const T* SDIM_RESTRICT f, const T* SDIM_RESTRICT w, I64 n, T D) {
        if constexpr (kTwo) {
            const T mask = static_cast<T>(D - 1);
            for (I64 i = 0; i < n; ++i) v[i] = static_cast<T>(static_cast<T>(v[i] - static_cast<T>(static_cast<U32>(c) * f[i])) & mask);
        } else {
            const T minus = static_cast<T>(D - c);
            for (I64 i = 0; i < n; ++i) {
                T t = times(minus, f[i], w[i], D);
                t = std::min(t, static_cast<T>(t - D));
                t = static_cast<T>(t + v[i]);
                v[i] = std::min(t, static_cast<T>(t - D));
            }
        }
    }
    static SDIM_INLINE void add(T* SDIM_RESTRICT d, const T* SDIM_RESTRICT s, I64 n, T D) {
        for (I64 i = 0; i < n; ++i) {
            const T t = static_cast<T>(d[i] + s[i]);
            if constexpr (kTwo) d[i] = t & static_cast<T>(D - 1);
            else d[i] = std::min(t, static_cast<T>(t - D));
        }
    }
    static SDIM_INLINE void subtract(T* SDIM_RESTRICT d, const T* SDIM_RESTRICT s, I64 n, T D) {
        for (I64 i = 0; i < n; ++i) {
            const T t = static_cast<T>(d[i] - s[i]);
            if constexpr (kTwo) d[i] = t & static_cast<T>(D - 1);
            else d[i] = std::min(t, static_cast<T>(t + D));
        }
    }
    static SDIM_INLINE void negate(T* d, I64 n, T D) {
        for (I64 i = 0; i < n; ++i) {
            const T t = static_cast<T>(D - d[i]);
            if constexpr (kTwo) d[i] = t & static_cast<T>(D - 1);
            else d[i] = t == D ? T{0} : t;
        }
    }
    static SDIM_INLINE T any(const T* v, I64 n) {
        T all = 0;
        for (I64 i = 0; i < n; ++i) all |= v[i];
        return all;
    }
    // The parity of the sum of bit i of a z times bit j of a x.
    static SDIM_INLINE U32 parity(const T* SDIM_RESTRICT z, const T* SDIM_RESTRICT x, T a, int i, int j, I64 n) {
        T all = 0;
        for (I64 k = 0; k < n; ++k)
            all ^= static_cast<T>((static_cast<T>(static_cast<U32>(a) * z[k]) >> i) & (static_cast<T>(static_cast<U32>(a) * x[k]) >> j));
        return all & 1u;
    }
};

template <class T>
struct Kernels {
    U64 (*dot)(const T*, const T*, const T*, I64, T);
    void (*take)(T*, T, const T*, const T*, I64, T);
    void (*add)(T*, const T*, I64, T);
    void (*subtract)(T*, const T*, I64, T);
    void (*negate)(T*, I64, T);
    T (*any)(const T*, I64);
    U32 (*parity)(const T*, const T*, T, int, int, I64);
};

#define SDIM_FRAME_KERNELS(NAME, TARGET)                                                                                    \
    template <class T, bool kTwo>                                                                                           \
    struct NAME {                                                                                                           \
        using K = Words<T, kTwo>;                                                                                           \
        TARGET static U64 dot(const T* v, const T* f, const T* w, I64 n, T D) { return K::dot(v, f, w, n, D); }             \
        TARGET static void take(T* v, T c, const T* f, const T* w, I64 n, T D) { K::take(v, c, f, w, n, D); }               \
        TARGET static void add(T* d, const T* s, I64 n, T D) { K::add(d, s, n, D); }                                        \
        TARGET static void subtract(T* d, const T* s, I64 n, T D) { K::subtract(d, s, n, D); }                              \
        TARGET static void negate(T* d, I64 n, T D) { K::negate(d, n, D); }                                                 \
        TARGET static T any(const T* v, I64 n) { return K::any(v, n); }                                                     \
        TARGET static U32 parity(const T* z, const T* x, T a, int i, int j, I64 n) { return K::parity(z, x, a, i, j, n); }  \
        static constexpr Kernels<T> all{&dot, &take, &add, &subtract, &negate, &any, &parity};                              \
    };

SDIM_FRAME_KERNELS(Plain, )
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
SDIM_FRAME_KERNELS(Avx2, __attribute__((target("avx2"))))
SDIM_FRAME_KERNELS(Avx512, __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,prefer-vector-width=512"))))
#endif

template <class T, bool kTwo>
const Kernels<T>& kernels_for(Isa isa) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (isa == Isa::avx512) return Avx512<T, kTwo>::all;
    if (isa == Isa::avx2) return Avx2<T, kTwo>::all;
#endif
    static_cast<void>(isa);
    return Plain<T, kTwo>::all;
}

// The operators w^-r W(z, x) on the few qudits of the small problem, with numbers mod D.
constexpr int kMostSupport = 34;        // two for each type t with 2 t <= e, and e <= 30
struct Small {
    U64 r = 0;
    std::array<U64, kMostSupport> z{}, x{};
};
struct Step {
    enum Kind : U8 { hadamard, swap, multiply, cnot, cz, phase } kind;
    U8 i, j;
    U64 f, inverse;
};

// The arithmetic of the small problem.
class SmallGroup {
public:
    SmallGroup(U32 p, int e) : p_(p), e_(e), two_(p == 2) {
        for (int k = 0; k < e; ++k) q_ *= p;
        D_ = two_ ? 2 * q_ : q_;
        for (U64 v = 1; v <= q_; v *= p) powers_.push_back(v);
        powers_.push_back(powers_.back() * p);
    }
    U64 q() const { return q_; }
    U64 D() const { return D_; }
    U64 power(int k) const { return powers_[static_cast<std::size_t>(k)]; }
    // How often p divides v, `top` for 0 and at most.
    int order(U64 v, int top) const {
        if (v == 0) return top;
        if (two_) return std::min(top, std::countr_zero(v));
        int k = 0;
        for (; k < top && v % p_ == 0; ++k) v /= p_;
        return k;
    }
    U64 minus(U64 v, U64 m) const { return v % m ? m - v % m : 0; }

    // a^f b^g for commuting a and b.
    Small product(const Small& a, U64 f, const Small& b, U64 g, int K) const {
        Small c;
        f %= D_, g %= D_;
        U64 cross = 0;          // [a, b] mod D
        for (int i = 0; i < K; ++i) cross = (cross + a.z[i] * b.x[i] % D_ + D_ - a.x[i] * b.z[i] % D_) % D_;
        if (cross % q_) throw std::logic_error("strings that have to commute do not");
        c.r = (f % q_ * a.r + g % q_ * b.r % q_) % q_;
        if (two_ && cross) c.r = (c.r + (f & g & 1) * (q_ - cross / 2 % q_)) % q_;
        for (int i = 0; i < K; ++i) {
            c.z[i] = (a.z[i] * f % D_ + b.z[i] * g % D_) % D_;
            c.x[i] = (a.x[i] * f % D_ + b.x[i] * g % D_) % D_;
        }
        return c;
    }
    // The same operator with entries below q: W(z + q a, x + q b) = (-1)^(z b + a x) W(z, x) for even q.
    void reduce(Small& g, int K) const {
        if (!two_) return;
        U64 sign = 0;
        for (int i = 0; i < K; ++i) {
            const U64 z = g.z[i] % q_, x = g.x[i] % q_;
            sign ^= (z & (g.x[i] / q_)) ^ (x & (g.z[i] / q_)) ^ (q_ & (g.z[i] / q_) & (g.x[i] / q_));
            g.z[i] = z, g.x[i] = x;
        }
        g.r = (g.r + (sign & 1) * (q_ / 2)) % q_;
    }
    void apply(const Step& s, U64* z, U64* x) const {
        const int i = s.i, j = s.j;
        switch (s.kind) {
            case Step::hadamard: {
                const U64 t = z[i];
                z[i] = x[i];
                x[i] = t ? D_ - t : 0;
                break;
            }
            case Step::swap: std::swap(z[i], z[j]), std::swap(x[i], x[j]); break;
            case Step::multiply: z[i] = z[i] * s.inverse % D_, x[i] = x[i] * s.f % D_; break;
            case Step::cnot: z[j] = (z[j] + (D_ - s.f) * z[i]) % D_, x[i] = (x[i] + s.f * x[j]) % D_; break;
            case Step::cz: x[j] = (x[j] + (D_ - s.f) * z[i]) % D_, x[i] = (x[i] + (D_ - s.f) * z[j]) % D_; break;
            case Step::phase: x[i] = (x[i] + (D_ - s.f) * z[i]) % D_; break;
        }
    }

    // Takes the state that Z^(p^type) and X^(p^(e - type)) fix on each of K qudits to the one after a measurement of `measured`
    // with the phase it has. The steps bring that to a state of the same form with new types, but for the phases, which a string
    // takes by r -= z_i of_z[i] + x_i of_x[i].
    void collapse(const Small& measured, int K, int* type, std::vector<Step>& steps, U64* of_z, U64* of_x);

private:
    bool trivial(const Small& g, int K) const {
        for (int i = 0; i < K; ++i)
            if (g.z[i] % q_ || g.x[i] % q_) return false;
        if (g.r) throw std::logic_error("a multiple of the identity in a stabilizer group");
        return true;
    }

    U32 p_;
    int e_;
    bool two_;
    U64 q_ = 1, D_;
    std::vector<U64> powers_;
};

void SmallGroup::collapse(const Small& measured, int K, int* type, std::vector<Step>& steps, U64* of_z, U64* of_x) {
    std::vector<Small> group;
    std::vector<U64> cross;
    for (int k = 0; k < K; ++k) {
        Small g;
        g.z[k] = power(type[k]) % D_;
        group.push_back(g);
        cross.push_back(g.z[k] * measured.x[k] % q_);
        g.z[k] = 0;
        g.x[k] = power(e_ - type[k]) % D_;
        group.push_back(g);
        cross.push_back(minus(g.x[k] * measured.z[k], q_));
    }
    // The subgroup that commutes with it.
    std::size_t least = 0;
    for (std::size_t i = 1; i < group.size(); ++i)
        if (order(cross[i], e_) < order(cross[least], e_)) least = i;
    if (const int w = order(cross[least], e_); w < e_) {
        const U64 u = inverse_mod(cross[least] / power(w), q_);
        const Small by = group[least];
        for (std::size_t i = 0; i < group.size(); ++i)
            if (i != least) group[i] = product(group[i], 1, by, minus(cross[i] / power(w) * u, q_), K);
        group[least] = product(by, power(e_ - w), Small{}, 0, K);
    }
    group.push_back(measured);

    // `live` are those that the qudits from t on still need.
    std::vector<std::size_t> live(group.size());
    for (std::size_t i = 0; i < live.size(); ++i) live[i] = i;
    const auto step = [&](Step::Kind kind, int i, int j, U64 f) {
        const Step s{kind, static_cast<U8>(i), static_cast<U8>(j), f % D_, kind == Step::multiply ? inverse_mod(f, D_) : 0};
        if (kind != Step::hadamard && kind != Step::swap && s.f == (kind == Step::multiply ? 1u : 0u)) return;
        steps.push_back(s);
        for (Small& g : group) apply(s, g.z.data(), g.x.data());
    };
    for (int t = 0; t < K; ++t) {
        for (Small& g : group) reduce(g, K);
        int w = e_, at = t;
        bool in_x = false;
        std::size_t best = 0;
        for (std::size_t l = 0; l < live.size() && w > 0; ++l)
            for (int k = t; k < K; ++k) {
                const Small& g = group[live[l]];
                if (const int v = order(g.z[k], e_); v < w) w = v, at = k, in_x = false, best = l;
                if (const int v = order(g.x[k], e_); v < w) w = v, at = k, in_x = true, best = l;
            }
        // The group has p^(e K) elements, so the least order is at most e / 2.
        if (2 * w > e_) throw std::logic_error("a type above e / 2");
        type[t] = w;
        const std::size_t chosen = live[best];
        const U64 pw = power(w);
        if (in_x) step(Step::hadamard, at, 0, 0);
        if (at != t) step(Step::swap, t, at, 0);
        step(Step::multiply, t, 0, group[chosen].z[t] / pw);
        for (int k = t + 1; k < K; ++k) step(Step::cnot, t, k, group[chosen].z[k] / pw);
        for (int k = t + 1; k < K; ++k) step(Step::cz, t, k, group[chosen].x[k] / pw);
        step(Step::phase, t, 0, group[chosen].x[t] / pw);
        live.erase(live.begin() + static_cast<std::ptrdiff_t>(best));
        const Small by = group[chosen];
        for (const std::size_t l : live) {
            group[l] = product(group[l], 1, by, minus(group[l].z[t] / pw, D_), K);
            reduce(group[l], K);
        }
        // What is left has x_t only, and one of them gives it to the others.
        std::size_t j = live.size();
        int v = e_;
        for (std::size_t l = 0; l < live.size(); ++l)
            if (const int o = order(group[live[l]].x[t], e_); o < v) v = o, j = l;
        if (j < live.size()) {
            const Small g = group[live[j]];
            const U64 u = inverse_mod(g.x[t] / power(v), q_);
            for (std::size_t l = 0; l < live.size(); ++l)
                if (l != j) {
                    group[live[l]] = product(group[live[l]], 1, g, minus(group[live[l]].x[t] / power(v) % q_ * u, q_), K);
                    reduce(group[live[l]], K);
                }
            group.push_back(product(g, power(e_ - v), Small{}, 0, K));
            reduce(group.back(), K);
            live[j] = group.size() - 1;
        }
    }

    // The phases of Z^(p^type) and X^(p^(e - type)), from an echelon form.
    struct Pivot {
        bool in_x;
        int k, w;
        U64 u;
        Small g;
    };
    std::vector<Pivot> pivots;
    const auto entry = [this](const Small& g, bool in_x, int k) { return (in_x ? g.x[k] : g.z[k]) % q_; };
    for (int row = 0; row < 2 * K; ++row) {
        const bool in_x = row >= K;
        const int k = in_x ? row - K : row;
        std::erase_if(group, [&](const Small& g) { return trivial(g, K); });
        std::size_t at = group.size();
        int w = e_;
        for (std::size_t i = 0; i < group.size(); ++i)
            if (const int o = order(entry(group[i], in_x, k), e_); o < w) w = o, at = i;
        if (at == group.size()) continue;
        const Small g = group[at];
        const U64 u = inverse_mod(entry(g, in_x, k) / power(w), q_);
        for (std::size_t i = 0; i < group.size(); ++i)
            if (i != at) group[i] = product(group[i], 1, g, minus(entry(group[i], in_x, k) / power(w) * u, q_), K);
        group[at] = product(g, power(e_ - w), Small{}, 0, K);
        pivots.push_back({in_x, k, w, u, g});
    }
    std::erase_if(group, [&](const Small& g) { return trivial(g, K); });
    if (!group.empty()) throw std::logic_error("too many generators");
    std::fill(of_z, of_z + K, U64{0});
    std::fill(of_x, of_x + K, U64{0});
    for (std::size_t i = pivots.size(); i-- > 0;) {
        Pivot& a = pivots[i];
        for (std::size_t j = i + 1; j < pivots.size(); ++j) {
            const Pivot& b = pivots[j];
            if (const U64 v = entry(a.g, b.in_x, b.k)) a.g = product(a.g, 1, b.g, minus(v / power(b.w) * b.u, q_), K);
        }
        if (a.w != (a.in_x ? e_ - type[a.k] : type[a.k])) throw std::logic_error("a qudit without a type");
        Small g = product(a.g, a.u, Small{}, 0, K);     // p^w at this place, mod q
        reduce(g, K);
        if (g.r % power(a.w)) throw std::logic_error("a phase that its power does not have");
        (a.in_x ? of_x : of_z)[a.k] = g.r / power(a.w);
    }
}

template <class T, bool kTwo>
class Frame final : public PrimePowerFrame {
public:
    Frame(I64 n, U32 p, int e, Isa isa)
        : n_(n), stride_((n + kPad - 1) / kPad * kPad), e_(e), small_(p, e), q_(small_.q()), D_(small_.D()),
          words_(static_cast<T>(D_)), kernels_(kernels_for<T, kTwo>(isa)), cells_(static_cast<std::size_t>(4 * n * stride_ + kPad)),
          strings_(static_cast<std::size_t>(2 * n)), type_(static_cast<std::size_t>(n)), left_(static_cast<std::size_t>(n)) {
        T* at = cells_.data() + (64 - reinterpret_cast<std::uintptr_t>(cells_.data()) % 64) % 64 / sizeof(T);
        for (String& s : strings_) s.z = std::exchange(at, at + 2 * stride_);
        for (I64 a = 0; a < n; ++a) strings_[a].z[a] = 1, strings_[n + a].z[stride_ + a] = 1;
    }

    void hadamard(I64 a, bool inverse) override {
        std::swap(strings_[a], strings_[n_ + a]);
        String& s = strings_[inverse ? a : n_ + a];
        kernels_.negate(s.z, 2 * stride_, words_);
        s.r = s.r ? q_ - s.r : 0;
    }
    void phase(I64 a, bool inverse) override { add(n_ + a, a, !inverse); }
    void cnot(I64 control, I64 target, bool inverse) override {
        add(target, control, inverse);
        add(n_ + control, n_ + target, !inverse);
    }
    void cz(I64 a, I64 b, bool inverse) override {
        add(n_ + a, b, !inverse);
        add(n_ + b, a, !inverse);
    }
    void swap(I64 a, I64 b) override {
        std::swap(strings_[a], strings_[b]);
        std::swap(strings_[n_ + a], strings_[n_ + b]);
    }
    void pauli(I64 a, U64 x, U64 z) override {
        strings_[a].r = (strings_[a].r + q_ - x) % q_;
        strings_[n_ + a].r = (strings_[n_ + a].r + z) % q_;
    }
    void multiply(I64 a, U64 k, U64 inverse) override {
        scale(strings_[a], k);
        scale(strings_[n_ + a], inverse);
    }

    void expect(const I64* qudits, I64 count) override { expected_.assign(qudits, qudits + count), done_ = 0; }

    Values values(I64 a) override {
        // The strings that are read next take a few changes at a time together, which stay in the cache.
        if (changes_.size() >= together_ + kTogether) {
            for (std::size_t i = done_; i < expected_.size(); ++i) read(expected_[i]);
            together_ = changes_.size();
        }
        if (done_ < expected_.size() && expected_[done_] == a) ++done_;
        const String& s = read(a);
        const T *z = s.z, *x = s.z + stride_;
        // The power p^sig of M is the least one that is fixed on each qudit.
        int sig = 0;
        if (typed_ == 0) {
            sig = std::max(e_ - (kernels_.any(x, n_) ? least(x) : e_), 0);
            // e - t is e here, and t - order(z) at most 0.
        } else {
            for (I64 i = 0; i < n_; ++i) {
                sig = std::max({sig, type_[i] - small_.order(z[i], e_), e_ - type_[i] - small_.order(x[i], e_)});
            }
        }
        const U64 power = small_.power(sig);
        U64 c = s.r ? (q_ - s.r) * power % q_ : 0;
        if constexpr (kTwo) {
            U32 odd = 0;
            const T by = static_cast<T>(power);
            if (typed_ == 0) {
                odd = kernels_.parity(z, x, by, 0, e_, n_);
            } else {
                for (I64 i = 0; i < n_; ++i)
                    odd ^= Words<T, kTwo>::parity(z + i, x + i, by, type_[i], e_ - type_[i], 1);
            }
            if (odd) c = (c + q_ / 2) % q_;
        }
        if (c % power) throw std::logic_error("a phase that no outcome has");
        return {power, c / power};
    }

    void collapse(I64 a, U64 m) override {
        String& s = read(a);
        std::copy(s.z, s.z + n_, left_.begin());
        std::vector<T> left_x(s.z + stride_, s.z + stride_ + n_);
        T *z = left_.data(), *x = left_x.data();
        Change change;
        const int top = small_.order(D_, 64);
        for (int t = 0; 2 * t <= e_; ++t) {
            if (t > 0 && typed_ == 0) break;
            Class c;
            c.j = pivot(x, t, top, -1);
            if (c.j >= 0) {
                factors(x, t, c.j, top, c.first);
                const U64 sum = c.first.dot(z, *this);
                z[c.j] = static_cast<T>((z[c.j] + sum) % D_);
                for (I64 i = 0; i < n_; ++i)
                    if (i != c.j && type_[i] == t) x[i] = 0;
                change.support.push_back(c.j);
                change.type.push_back(t);
            }
            c.k = pivot(z, t, top, c.j);
            if (c.k >= 0) {
                const T kept = c.j >= 0 ? std::exchange(z[c.j], T{0}) : T{0};
                factors(z, t, c.k, top, c.second);
                if (c.j >= 0) z[c.j] = kept;
                const U64 sum = c.second.dot(x, *this);
                x[c.k] = static_cast<T>((x[c.k] + sum) % D_);
                for (I64 i = 0; i < n_; ++i)
                    if (i != c.k && i != c.j && type_[i] == t) z[i] = 0;
                change.support.push_back(c.k);
                change.type.push_back(t);
            }
            if (c.j >= 0 || c.k >= 0) change.classes.push_back(std::move(c));
        }
        const int K = static_cast<int>(change.support.size());
        if (K > kMostSupport) throw std::logic_error("a support that is too large");
        Small measured;
        measured.r = (s.r + m) % q_;
        for (int k = 0; k < K; ++k) {
            measured.z[k] = z[change.support[k]];
            measured.x[k] = x[change.support[k]];
        }
        change.of_z.resize(K);
        change.of_x.resize(K);
        small_.collapse(measured, K, change.type.data(), change.steps, change.of_z.data(), change.of_x.data());
        for (int k = 0; k < K; ++k) {
            const int t = change.type[k];
            int& now = type_[change.support[k]];
            typed_ += (t != 0) - (now != 0);
            now = t;
        }
        bytes_ += change.bytes();
        changes_.push_back(std::move(change));
        // The list takes at most twice the memory of the strings, and a little.
        if (bytes_ > 2 * sizeof(T) * cells_.size() + (std::size_t{1} << 16)) {
            for (std::size_t to = 0; to < changes_.size();) {
                to = std::min(to + kTogether, changes_.size());
                for (String& each : strings_) bring(each, to);
            }
            for (String& each : strings_) each.at = 0;
            changes_.clear();
            bytes_ = together_ = 0;
        }
    }

private:
    static constexpr std::size_t kTogether = 32;
    static constexpr I64 kPad = 64 / static_cast<I64>(sizeof(T));
    struct String {
        T* z = nullptr;         // z, and x stride_ after it
        U64 r = 0;
        std::size_t at = 0;     // how many of changes_ it has
    };
    // Factors for the qudits of a type, all n of them or a list.
    struct Factors {
        std::vector<T> f, w;
        std::vector<std::int32_t> where;
        bool dense = false;

        U64 dot(const T* v, const Frame& frame) const {
            if (dense) return frame.kernels_.dot(v, f.data(), w.data(), frame.n_, frame.words_);
            U64 sum = 0;
            for (std::size_t i = 0; i < where.size(); ++i) sum = (sum + static_cast<U64>(v[where[i]]) * f[i]) % frame.D_;
            return sum;
        }
        void take(T* v, T c, const Frame& frame) const {
            if (c == 0) return;
            if (dense) return frame.kernels_.take(v, c, f.data(), w.data(), frame.n_, frame.words_);
            for (std::size_t i = 0; i < where.size(); ++i)
                v[where[i]] = static_cast<T>((v[where[i]] + static_cast<U64>(frame.D_ - c) * f[i]) % frame.D_);
        }
    };
    // z_j += z f, x -= x_j f, then x_k += x g, z -= z_k g.
    struct Class {
        I64 j = -1, k = -1;
        Factors first, second;
    };
    struct Change {
        std::vector<Class> classes;
        std::vector<I64> support;
        std::vector<int> type;
        std::vector<Step> steps;
        std::vector<U64> of_z, of_x;

        std::size_t bytes() const {
            std::size_t all = sizeof *this + 64 * support.size() + sizeof(Step) * steps.size();
            for (const Class& c : classes)
                for (const Factors* f : {&c.first, &c.second}) all += sizeof(T) * (f->f.size() + f->w.size()) + 4 * f->where.size();
            return all + classes.size() * sizeof(Class);
        }
    };

    int least(const T* v) const {
        if constexpr (kTwo) return small_.order(kernels_.any(v, n_), e_);
        int w = e_;
        for (I64 i = 0; i < n_ && w > 0; ++i)
            if (v[i]) w = std::min(w, small_.order(v[i], e_));
        return w;
    }
    // The first qudit of type t, but for `skip`, whose entry p divides least often. -1 if all are 0.
    I64 pivot(const T* v, int t, int top, I64 skip) const {
        I64 at = -1;
        int w = top;
        for (I64 i = 0; i < n_ && w > 0; ++i)
            if (v[i] && type_[i] == t && i != skip)
                if (const int o = small_.order(v[i], top); o < w) w = o, at = i;
        return at;
    }
    // f_i = v_i / v_at mod D on the other qudits of type t.
    void factors(const T* v, int t, I64 at, int top, Factors& out) const {
        const U64 power = small_.power(small_.order(v[at], top)), u = inverse_mod(v[at] / power, D_);
        I64 count = 0;
        for (I64 i = 0; i < n_; ++i) count += v[i] != 0;
        out.dense = 8 * count > n_;
        if (out.dense) {
            out.f.assign(static_cast<std::size_t>(n_), 0);
            if (!kTwo) out.w.assign(static_cast<std::size_t>(n_), 0);
        }
        for (I64 i = 0; i < n_; ++i) {
            if (v[i] == 0 || i == at || type_[i] != t) continue;
            const U64 f = v[i] / power * u % D_;
            const T w = kTwo ? T{0} : static_cast<T>((f << (8 * sizeof(T))) / D_);
            if (out.dense) {
                out.f[i] = static_cast<T>(f);
                if (!kTwo) out.w[i] = w;
            } else {
                out.f.push_back(static_cast<T>(f));
                out.where.push_back(static_cast<std::int32_t>(i));
            }
        }
    }

    String& read(I64 i) {
        bring(strings_[i], changes_.size());
        return strings_[i];
    }
    void bring(String& s, std::size_t to) {
        for (; s.at < to; ++s.at) change(s, changes_[s.at]);
    }
    void change(String& s, const Change& c) const {
        T *z = s.z, *x = s.z + stride_;
        for (const Class& each : c.classes) {
            if (each.j >= 0) {
                z[each.j] = static_cast<T>((z[each.j] + each.first.dot(z, *this)) % D_);
                each.first.take(x, x[each.j], *this);
            }
            if (each.k >= 0) {
                x[each.k] = static_cast<T>((x[each.k] + each.second.dot(x, *this)) % D_);
                each.second.take(z, z[each.k], *this);
            }
        }
        const int K = static_cast<int>(c.support.size());
        U64 sz[kMostSupport], sx[kMostSupport];
        U64 some = 0;
        for (int k = 0; k < K; ++k) some |= (sz[k] = z[c.support[k]]) | (sx[k] = x[c.support[k]]);
        if (some == 0) return;
        for (const Step& step : c.steps) small_.apply(step, sz, sx);
        U64 r = s.r;
        for (int k = 0; k < K; ++k) {
            r += q_ - (sz[k] * c.of_z[k] + sx[k] * c.of_x[k] % q_) % q_;
            z[c.support[k]] = static_cast<T>(sz[k]);
            x[c.support[k]] = static_cast<T>(sx[k]);
        }
        s.r = r % q_;
    }
    void add(I64 to, I64 from, bool minus) {
        String &d = strings_[to], &s = strings_[from];
        const std::size_t at = std::max(d.at, s.at);
        bring(d, at);
        bring(s, at);
        (minus ? kernels_.subtract : kernels_.add)(d.z, s.z, 2 * stride_, words_);
        d.r = (d.r + (minus ? q_ - s.r : s.r)) % q_;
    }
    void scale(String& s, U64 k) const {
        for (I64 i = 0; i < 2 * stride_; ++i) s.z[i] = static_cast<T>(s.z[i] * k % D_);
        s.r = s.r * (k % q_) % q_;
    }

    I64 n_, stride_;
    int e_;
    SmallGroup small_;
    U64 q_, D_;
    T words_;                   // D, which is 0 for the full range of T
    const Kernels<T>& kernels_;
    std::vector<T> cells_;
    std::vector<String> strings_;       // Z_a, then X_a
    std::vector<int> type_;
    I64 typed_ = 0;                     // how many types are not 0
    std::vector<Change> changes_;
    std::size_t bytes_ = 0;             // of changes_
    std::vector<I64> expected_;         // and how many of them are done
    std::size_t done_ = 0;
    std::size_t together_ = 0;          // the changes that the expected strings have
    std::vector<T> left_;
};

}  // namespace

std::unique_ptr<PrimePowerFrame> PrimePowerFrame::make(I64 n, U32 p, int e, Isa isa) {
    if (n < 0 || n >= I64{1} << 30 || p < 2 || e < 1 || e > 30) throw std::invalid_argument("n, p or e out of range");
    U64 q = 1;
    for (int i = 0; i < e; ++i)
        if ((q *= p) >= U64{1} << 31) throw std::invalid_argument("p^e has to be below 2^31");
    if (p == 2) {
        if (e < 8) return std::make_unique<Frame<U8, true>>(n, p, e, isa);
        if (e < 16) return std::make_unique<Frame<U16, true>>(n, p, e, isa);
        return std::make_unique<Frame<U32, true>>(n, p, e, isa);
    }
    if (p % 2 == 0) throw std::invalid_argument("p has to be a prime");
    if (q < 32768) return std::make_unique<Frame<U16, false>>(n, p, e, isa);
    return std::make_unique<Frame<U32, false>>(n, p, e, isa);
}

namespace {

using In = nb::ndarray<const I64, nb::c_contig, nb::device::cpu>;

// For the tests and timings of the frame alone: it runs rows (operation, a, b) and gives s, kappa and the outcome of each
// measurement, kappa + (p^e / s) (its draw mod s).
struct TestFrame {
    I64 n;
    U64 q, D;
    std::unique_ptr<PrimePowerFrame> frame;

    TestFrame(I64 n_, U32 p, int e, const std::string& name) : n(n_), q(1) {
        Isa isa;
        if (!isa_from_name(name, isa) || !isa_supported(isa)) throw nb::value_error("this CPU or build has no kernels for this isa");
        frame = PrimePowerFrame::make(n, p, e, isa);
        for (int i = 0; i < e; ++i) q *= p;
        D = p == 2 ? 2 * q : q;
    }
    nb::tuple run(const In& ops, const In& draws) {
        if (ops.ndim() != 2 || ops.shape(1) != 3 || draws.ndim() != 1) throw nb::value_error("the arrays have other shapes");
        const I64 rows = static_cast<I64>(ops.shape(0)), most = static_cast<I64>(draws.shape(0));
        const I64 *op = ops.data(), *drawn = draws.data();
        std::vector<I64> s, kappa, outcome, next;
        I64 known = 0;          // the measurements before this row have been announced
        {
            nb::gil_scoped_release release;
            for (I64 i = 0; i < rows; ++i, op += 3) {
                const I64 a = op[1], b = op[2];
                if (a < 0 || a >= n || b < 0) throw std::invalid_argument("an operand is out of range");
                switch (op[0]) {
                    case 0: case 1: frame->hadamard(a, op[0] == 1); break;
                    case 2: case 3: frame->phase(a, op[0] == 3); break;
                    case 4: case 5:
                        if (b >= n || a == b) throw std::invalid_argument("an operand is out of range");
                        frame->cnot(a, b, op[0] == 5);
                        break;
                    case 6: frame->pauli(a, static_cast<U64>(b) % q, 0); break;
                    case 7: frame->pauli(a, 0, static_cast<U64>(b) % q); break;
                    case 8: frame->multiply(a, static_cast<U64>(b) % D, inverse_mod(static_cast<U64>(b), D)); break;
                    case 9: case 10: {
                        if (i >= known) {
                            next.clear();
                            for (known = i; known < rows && (op[3 * (known - i)] == 9 || op[3 * (known - i)] == 10); ++known) {
                                const I64 b = op[3 * (known - i) + 1];
                                if (b < 0 || b >= n) throw std::invalid_argument("an operand is out of range");
                                next.push_back(b);
                            }
                            frame->expect(next.data(), static_cast<I64>(next.size()));
                        }
                        const PrimePowerFrame::Values v = frame->values(a);
                        U64 m = v.kappa;
                        if (v.s > 1) {
                            const std::size_t j = s.size();
                            if (static_cast<I64>(j) >= most || drawn[j] < 0) throw std::invalid_argument("a draw is missing or negative");
                            m += q / v.s * (static_cast<U64>(drawn[j]) % v.s);
                            frame->collapse(a, m);
                        }
                        s.push_back(static_cast<I64>(v.s));
                        kappa.push_back(static_cast<I64>(v.kappa));
                        outcome.push_back(static_cast<I64>(m));
                        if (op[0] == 10) frame->pauli(a, (q - m) % q, 0);
                        break;
                    }
                    default: throw std::invalid_argument("no such operation");
                }
            }
        }
        return nb::make_tuple(numpy_array(std::move(s)), numpy_array(std::move(kappa)), numpy_array(std::move(outcome)));
    }
};

}  // namespace

void bind_prime_power_frame(nb::module_& m) {
    nb::class_<TestFrame>(m, "PrimePowerFrame", "The strings of one shot at a prime power. For tests.")
        .def(nb::init<I64, U32, int, const std::string&>())
        .def("run", &TestFrame::run);
}

}  // namespace sdim_native
