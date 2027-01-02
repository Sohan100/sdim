// The shots of the state engine (sdim._magic_engine) for circuits that sdim.magic refuses.
//
// A shot of the plan is a list of levels. A level is some rotations of the open qudits and then one
// MEASURE. A state is the vector after a MEASURE, with a fixed phase and rounded to a fixed grid, and a node
// is a state after the rotations of the next level for one set of digits. Equal states are one state, so
// a shot that meets known nodes costs one lookup, one draw and one comparison for each level.
//
// States and nodes depend on the digits and outcomes of a shot alone. What is kept, who made it
// and when it is thrown away changes no row.
//
// sdim._magic_engine is this file in NumPy with the same binary64 operations in the same order, so
// it draws the same rows. This file is compiled with -ffp-contract=off.
#include "cpu.hpp"
#include "fault_block.hpp"
#include "magic_plan.hpp"
#include "numpy_out.hpp"
#include "team.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
#define SDIM_ST_AVX2 1
#define SDIM_ST_TARGET __attribute__((target("avx2,popcnt")))
#define SDIM_ST_TARGET_512 __attribute__((target("avx512f,avx512dq,popcnt")))
#endif
#if defined(__GNUC__)
#define SDIM_ST_INLINE inline __attribute__((always_inline))
#else
#define SDIM_ST_INLINE inline
#endif

namespace {

using sdim_state::Plan;
using sdim_state::Step;
using std::vector;

constexpr int kShots = 256, kWords = 4;
constexpr uint64_t kNever = ~uint64_t(0);       // the threshold of a draw that is always below
constexpr double kTiny = 0x1p-40;               // sdim._magic_state._TINY
constexpr int kKnownBits = 10;                  // the most bits of digits of a level in the finished tables
constexpr size_t kKnown = size_t(1) << 16;      // the most entries of the finished tables
constexpr int kDenseBits = 4;                   // levels with at most this many bits of digits get a table
constexpr double kTurn8 = 0.78539816339744828;  // pi / 4

// ---------------------------------------------------------------------- numbers
// cos and sin of 2 pi a / n, with the same bytes on every platform: the octant is exact, and the two
// polynomials are those of fdlibm's __kernel_sin and __kernel_cos on [0, pi / 4].
void unit_root(uint64_t a, uint64_t n, double& re, double& im) {
    const uint64_t octant = 8 * a / n, rest = 8 * a - octant * n;
    const double t = static_cast<double>(octant & 1 ? n - rest : rest) / static_cast<double>(n) * kTurn8, z = t * t;
    const double s =
        t +
        t * z *
            (-1.66666666666666324348e-01 +
             z * (8.33333333332248946124e-03 +
                  z * (-1.98412698298579493134e-04 +
                       z * (2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))));
    const double c = 1.0 - (0.5 * z - z * z *
                                          (4.16666666666666019037e-02 +
                                           z * (-1.38888888888741095749e-03 +
                                                z * (2.48015872894767294178e-05 +
                                                     z * (-2.75573143513906633035e-07 +
                                                          z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11))))));
    const bool swap = ((octant + 1) >> 1) & 1;
    const double x = swap ? s : c, y = swap ? c : s;
    re = octant >= 2 && octant < 6 ? -x : x;
    im = octant >= 4 ? -y : y;
}

uint64_t mix(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    return z ^ z >> 31;
}

// The coins and draws of a block: eight xoshiro256++ generators, made from the state that the fault walk
// leaves.
struct Lanes {
    uint64_t s[4][8];
    explicit Lanes(const uint64_t* after) {
        uint64_t x = after[0];
        for (int r = 0; r < 4; r++)
            for (uint64_t& v : s[r]) v = mix(x) ^ after[r];
    }
};

#if defined(__GNUC__)
typedef uint64_t Eight __attribute__((vector_size(64)));
#endif
// The next n numbers of the lanes, n a multiple of 8.
SDIM_ST_INLINE void fill_body(Lanes& g, uint64_t* out, size_t n) {
#if defined(__GNUC__)
    Eight a, b, c, d;
    std::memcpy(&a, g.s[0], 64);
    std::memcpy(&b, g.s[1], 64);
    std::memcpy(&c, g.s[2], 64);
    std::memcpy(&d, g.s[3], 64);
    for (size_t i = 0; i < n; i += 8) {
        const Eight sum = a + d, value = (sum << 23 | sum >> 41) + a, t = b << 17;
        std::memcpy(out + i, &value, 64);
        c ^= a;
        d ^= b;
        b ^= c;
        a ^= d;
        c ^= t;
        d = d << 45 | d >> 19;
    }
    std::memcpy(g.s[0], &a, 64);
    std::memcpy(g.s[1], &b, 64);
    std::memcpy(g.s[2], &c, 64);
    std::memcpy(g.s[3], &d, 64);
#else
    for (size_t i = 0; i < n; i += 8)
        for (int l = 0; l < 8; l++) {
            uint64_t &a = g.s[0][l], &b = g.s[1][l], &c = g.s[2][l], &d = g.s[3][l];
            out[i + l] = std::rotl(a + d, 23) + a;
            const uint64_t t = b << 17;
            c ^= a;
            d ^= b;
            b ^= c;
            a ^= d;
            c ^= t;
            d = std::rotl(d, 45);
        }
#endif
}

inline uint64_t high_product(uint64_t a, uint64_t q) {  // a q >> 64 for q < 2^32
    return ((a >> 32) * q + ((a & 0xFFFFFFFFu) * q >> 32)) >> 32;
}

// An 8 x 8 matrix of bits, byte r is row r.
inline uint64_t transposed8(uint64_t x) {
    uint64_t t = (x ^ x >> 7) & 0x00AA00AA00AA00AAull;
    x ^= t ^ t << 7;
    t = (x ^ x >> 14) & 0x0000CCCC0000CCCCull;
    x ^= t ^ t << 14;
    t = (x ^ x >> 28) & 0x00000000F0F0F0F0ull;
    return x ^ t ^ t << 28;
}

// Bit i of a byte as byte i.
constexpr auto kSpread = [] {
    std::array<std::array<uint8_t, 8>, 256> t{};
    for (size_t v = 0; v < 256; v++)
        for (size_t i = 0; i < 8; i++) t[v][i] = static_cast<uint8_t>(v >> i & 1);
    return t;
}();

void transpose64(uint64_t* a) {
    uint64_t m = 0x00000000FFFFFFFFull;
    for (int j = 32; j; j >>= 1, m ^= m << j)
        for (int k = 0; k < 64; k = (k + j + 1) & ~j) {
            const uint64_t t = (a[k] >> j ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
        }
}

// ---------------------------------------------------------------------- the plan by levels
// A digit that decides a rotation: a row of the faults, coins and earlier outcomes.
struct Slot {
    int fault = -1;
    sdim_state::Terms coins, outcomes;
};

// i^turn X^x Z^z at q = 2, with bit i for qudit i.
struct Axis {
    uint32_t x = 0, z = 0;
    int turn = 0;
};

struct Rotation {
    bool grow = false;
    uint32_t constant = 0;
    int slot = -1, angle = 0;
    vector<uint32_t> x, z;
    Axis axis;
};

struct Level {
    vector<Rotation> turns;
    vector<Slot> slots;
    vector<uint32_t> x, z;  // of the MEASURE
    Axis axis;
    int before = 0, open = 0, at = 0;  // the open qudits before and after the rotations, the one that closes
    int bits = 0, words = 0;           // of the digits of a shot
    bool dense = false;
};

struct Program {
    uint64_t q = 2;
    int digit_bits = 1, coins = 0, outcomes = 0, width = 0;
    vector<Level> levels;
    vector<Slot> outputs;
    vector<uint32_t> constants;
    vector<int> rows;                                  // the rotation of each row of faults, before the rows of the outputs
    vector<vector<std::pair<int, uint32_t>>> columns;  // of each unit fault, the rows it changes
    vector<std::array<int64_t, 3>> angles;
    double grid = 0;  // 1.5 * 2^(52 - bits)

    explicit Program(const Plan& p, int grid_bits) : q(p.q), coins(p.coins), outcomes(p.outcomes), width(p.width) {
        grid = grid_bits ? std::ldexp(1.5, 52 - grid_bits) : 0;
        while ((uint64_t(1) << digit_bits) < q) digit_bits++;
        std::map<std::array<int64_t, 3>, int> known;
        columns.resize(p.faults);
        const auto reach = [&](const vector<uint32_t>& row, int r) {
            for (int f = 0; f < p.faults; f++)
                if (row[f]) columns[f].emplace_back(r, row[f]);
        };
        int open = 0;
        Level level;
        for (const Step& s : p.steps) {
            if (s.rotate) {
                open += s.grow;
                Rotation t;
                t.grow = s.grow;
                t.constant = s.digit.constant;
                t.x = s.x;
                t.z = s.z;
                t.axis = axis(s.x, s.z);
                const auto [at, fresh] = known.emplace(p.angles[s.index], static_cast<int>(angles.size()));
                if (fresh) angles.push_back(p.angles[s.index]);
                t.angle = at->second;
                const vector<uint32_t>& faults = p.axis_faults[s.index];
                const bool hit = std::any_of(faults.begin(), faults.end(), [](uint32_t v) { return v != 0; });
                if (hit || !s.digit.coins.empty() || !s.digit.outcomes.empty()) {
                    t.slot = static_cast<int>(level.slots.size());
                    level.slots.push_back({hit ? static_cast<int>(rows.size()) : -1, s.digit.coins, s.digit.outcomes});
                }
                if (hit) {
                    reach(faults, static_cast<int>(rows.size()));
                    rows.push_back(s.index);
                }
                level.turns.push_back(std::move(t));
                continue;
            }
            level.x = s.x;
            level.z = s.z;
            level.axis = axis(s.x, s.z);
            level.open = open--;
            const bool flips = std::any_of(s.x.begin(), s.x.end(), [](uint32_t v) { return v != 0; });
            const vector<uint32_t>& by = flips ? s.x : s.z;
            level.at = static_cast<int>(by.size()) - 1;
            while (!by[level.at]) level.at--;
            level.bits = static_cast<int>(level.slots.size()) * digit_bits;
            level.words = (level.bits + 63) / 64;
            level.dense = level.bits <= kDenseBits;
            levels.push_back(std::move(level));
            level = Level();
            level.before = open;
        }
        for (size_t j = 0; j < p.outputs.size(); j++) {
            const int r = static_cast<int>(rows.size() + j);
            outputs.push_back({r, p.outputs[j].coins, p.outputs[j].outcomes});
            constants.push_back(p.outputs[j].constant);
            reach(p.output_faults[j], r);
        }
    }
    static Axis axis(const vector<uint32_t>& x, const vector<uint32_t>& z) {
        Axis a;
        for (size_t i = 0; i < x.size(); i++) {
            a.x |= (x[i] & 1) << i;
            a.z |= (z[i] & 1) << i;
            a.turn += static_cast<int>(x[i] & z[i] & 1);
        }
        a.turn &= 3;
        return a;
    }
    int num_rows() const { return static_cast<int>(rows.size() + outputs.size()); }
};

// Looks for a signal such as Ctrl-C now and then, from inside the long loops. One call can run on several threads, and
// the signal ends all of them: `stops` counts the signals seen by the engine.
class Watch {
public:
    void start(std::atomic<uint64_t>* stops) {
        stops_ = stops;
        seen_ = stops->load();
    }
    void add(uint64_t steps) {
        total_ += steps;
        if ((steps_ += steps) >= uint64_t(1) << 26) look();
    }
    uint64_t steps() const { return total_; }

    void look() {
        steps_ = 0;
        if (!stops_) return;
        if (stops_->load() != seen_) throw std::runtime_error("the call was interrupted");
        nb::gil_scoped_acquire gil;
        if (PyErr_CheckSignals() != 0) {
            ++*stops_;
            throw nb::python_error();
        }
    }

private:
    std::atomic<uint64_t>* stops_ = nullptr;
    uint64_t seen_ = 0, steps_ = 0, total_ = 0;
};

// ---------------------------------------------------------------------- the vectors at q = 2
#if defined(__GNUC__)
typedef double Four __attribute__((vector_size(32)));
#else
struct Four {
    double v[4];
    double& operator[](int i) { return v[i]; }
    double operator[](int i) const { return v[i]; }
    Four& operator+=(const Four& b) { return *this = *this + b; }
    friend Four operator+(Four a, const Four& b) {
        for (int i = 0; i < 4; i++) a.v[i] += b.v[i];
        return a;
    }
    friend Four operator-(Four a, const Four& b) {
        for (int i = 0; i < 4; i++) a.v[i] -= b.v[i];
        return a;
    }
    friend Four operator*(Four a, const Four& b) {
        for (int i = 0; i < 4; i++) a.v[i] *= b.v[i];
        return a;
    }
};
#endif

// The functions below work on pointers, so that no 32-byte vector is passed between functions that are
// compiled for different instruction sets.
SDIM_ST_INLINE void load(Four& v, const double* p) { std::memcpy(&v, p, 32); }
SDIM_ST_INLINE void store(double* p, const Four& v) { std::memcpy(p, &v, 32); }
template <int M>
SDIM_ST_INLINE void load_moved(Four& v, const double* p) {
    Four a;
    load(a, p);
    v = Four{a[0 ^ M], a[1 ^ M], a[2 ^ M], a[3 ^ M]};
}
alignas(32) const double kSigns[8][4] = {{1, 1, 1, 1},     {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1},
                                         {-1, -1, -1, -1}, {-1, 1, -1, 1}, {-1, -1, 1, 1}, {-1, 1, 1, -1}};
// (-1)^(z . (j ^ x) + minus) for the four places from j on. (A v)[j] = i^turn (-1)^(z . (j ^ x)) v[j ^ x].
SDIM_ST_INLINE const double* signs(const Axis& a, uint32_t j, bool minus) {
    const int odd = (std::popcount(a.z & (j ^ (a.x & ~3u))) + std::popcount(a.z & a.x & 3) + minus) & 1;
    return kSigns[(a.z & 3) + 4 * odd];
}

struct Turning {
    const double *re, *im;
    double *out_re, *out_im;
    uint32_t n;
};

// out = (c - i s (-1)^minus A) v
template <int M>
SDIM_ST_INLINE void turn_body(const Turning& v, const Axis& a, bool minus, double c, double s) {
    const bool real = a.turn & 1, flip = minus ^ (a.turn == 0 || a.turn == 3);
    const Four C = {c, c, c, c}, S = {s, s, s, s};
    for (uint32_t j = 0; j < v.n; j += 4) {
        const uint32_t p = j ^ (a.x & ~3u);
        Four g, x, y, u, w;
        load(g, signs(a, j, flip));
        g = g * S;
        load_moved<M>(x, v.re + p);
        load_moved<M>(y, v.im + p);
        load(u, v.re + j);
        load(w, v.im + j);
        if (real) {
            store(v.out_re + j, C * u + g * x);
            store(v.out_im + j, C * w + g * y);
        } else {
            store(v.out_re + j, C * u - g * y);
            store(v.out_im + j, C * w + g * x);
        }
    }
}

// The norm and <v| A |v>.
template <int M>
SDIM_ST_INLINE void mean_body(const double* re, const double* im, uint32_t n, const Axis& a, double* out) {
    const bool real = !(a.turn & 1), flip = a.turn == 2 || a.turn == 1;
    Four N = {0, 0, 0, 0}, E = {0, 0, 0, 0};
    for (uint32_t j = 0; j < n; j += 4) {
        const uint32_t p = j ^ (a.x & ~3u);
        Four g, x, y, u, w;
        load(g, signs(a, j, flip));
        load_moved<M>(x, re + p);
        load_moved<M>(y, im + p);
        load(u, re + j);
        load(w, im + j);
        N += u * u + w * w;
        if (real)
            E += g * (u * x + w * y);
        else
            E += g * (u * y - w * x);
    }
    out[0] = (N[0] + N[2]) + (N[1] + N[3]);
    out[1] = (E[0] + E[2]) + (E[1] + E[3]);
}

// f (1 + (-1)^minus A) v on the places whose bit `low` is 0, for low >= 4.
template <int M>
SDIM_ST_INLINE void half_body(const Turning& v, uint32_t low, const Axis& a, bool minus, double f) {
    const bool real = !(a.turn & 1), flip = (a.turn >= 2) ^ minus;
    const Four G = {f, f, f, f};
    for (uint32_t i = 0; i < v.n; i += 4) {
        const uint32_t j = (i & ~(low - 1)) << 1 | (i & (low - 1)), p = j ^ (a.x & ~3u);
        Four g, x, y, u, w;
        load(g, signs(a, j, flip));
        load_moved<M>(x, v.re + p);
        load_moved<M>(y, v.im + p);
        load(u, v.re + j);
        load(w, v.im + j);
        if (real) {
            store(v.out_re + i, (u + g * x) * G);
            store(v.out_im + i, (w + g * y) * G);
        } else {
            store(v.out_re + i, (u - g * y) * G);
            store(v.out_im + i, (w + g * x) * G);
        }
    }
}

// The fixed form of a vector: the first entry that is not small is a positive number, and all are on the grid.
SDIM_ST_INLINE void settle_body(double* re, double* im, size_t n, double grid) {
    const double least = std::min(0x1p-20, 0.5 / static_cast<double>(n));
    size_t j = 0;
    while (j + 1 < n && re[j] * re[j] + im[j] * im[j] < least) j++;
    const double h = std::sqrt(re[j] * re[j] + im[j] * im[j]), c = re[j] / h, s = im[j] / h;
    for (size_t a = 0; a < n; a++) {
        const double x = re[a] * c + im[a] * s, y = im[a] * c - re[a] * s;
        re[a] = (x + grid) - grid;
        im[a] = (y + grid) - grid;
    }
}

#define SDIM_ST_BY_LOW(f, x, ...)         \
    switch ((x) & 3) {                    \
        case 0: f<0>(__VA_ARGS__); break; \
        case 1: f<1>(__VA_ARGS__); break; \
        case 2: f<2>(__VA_ARGS__); break; \
        default: f<3>(__VA_ARGS__);       \
    }

void fill_plain(Lanes& g, uint64_t* out, size_t n) { fill_body(g, out, n); }

// One entry for each state and set of digits of a level: outcome 1 is drawn where the number is not below `t`, and
// to[m] is where the entries of the next state start, or -1 as long as nobody asked.
struct Entry {
    uint64_t t;
    int32_t to[2];
};
// Goes on with shots first .. last - 1 of a level and returns the first one whose entry is not known yet. Shot s is at
// entry at[s] + key[s * stride], and its outcome is or-ed into bit s & 63 of out[s >> 6].
SDIM_ST_INLINE int follow_body(const Entry* e, const uint64_t* key, size_t stride, const uint64_t* u, int32_t* at, int first,
                               int last, uint64_t* out) {
    for (int s = first; s < last; s++) {
        const Entry& x = e[static_cast<size_t>(at[s]) + key[s * stride]];
        const uint64_t m = std::min(u[s], kNever - 1) >= x.t;
        const int32_t to = x.to[m];
        if (to < 0) return s;
        at[s] = to;
        out[s >> 6] |= m << (s & 63);
    }
    return last;
}
int follow_plain(const Entry* e, const uint64_t* key, size_t stride, const uint64_t* u, int32_t* at, int first, int last,
                 uint64_t* out) {
    return follow_body(e, key, stride, u, at, first, last, out);
}

struct Kernels {
    void (*turn)(const Turning&, const Axis&, bool, double, double);
    void (*mean)(const double*, const double*, uint32_t, const Axis&, double*);
    void (*half)(const Turning&, uint32_t, const Axis&, bool, double);
    void (*settle)(double*, double*, size_t, double);
    void (*fill)(Lanes&, uint64_t*, size_t);
    int (*follow)(const Entry*, const uint64_t*, size_t, const uint64_t*, int32_t*, int, int, uint64_t*);
};
void turn_plain(const Turning& v, const Axis& a, bool minus, double c, double s) {
    SDIM_ST_BY_LOW(turn_body, a.x, v, a, minus, c, s)
}
void mean_plain(const double* re, const double* im, uint32_t n, const Axis& a, double* out) {
    SDIM_ST_BY_LOW(mean_body, a.x, re, im, n, a, out)
}
void half_plain(const Turning& v, uint32_t low, const Axis& a, bool minus, double f) {
    SDIM_ST_BY_LOW(half_body, a.x, v, low, a, minus, f)
}
void settle_plain(double* re, double* im, size_t n, double grid) { settle_body(re, im, n, grid); }
constexpr Kernels kPlain = {turn_plain, mean_plain, half_plain, settle_plain, fill_plain, follow_plain};
#if SDIM_ST_AVX2
SDIM_ST_TARGET void turn_avx2(const Turning& v, const Axis& a, bool minus, double c,
                              double s){SDIM_ST_BY_LOW(turn_body, a.x, v, a, minus, c, s)} SDIM_ST_TARGET
    void mean_avx2(const double* re, const double* im, uint32_t n, const Axis& a,
                   double* out){SDIM_ST_BY_LOW(mean_body, a.x, re, im, n, a, out)} SDIM_ST_TARGET
    void half_avx2(const Turning& v, uint32_t low, const Axis& a, bool minus,
                   double f){SDIM_ST_BY_LOW(half_body, a.x, v, low, a, minus, f)} SDIM_ST_TARGET
    void settle_avx2(double* re, double* im, size_t n, double grid) {
    settle_body(re, im, n, grid);
}
SDIM_ST_TARGET void fill_avx2(Lanes& g, uint64_t* out, size_t n) { fill_body(g, out, n); }
SDIM_ST_TARGET_512 void fill_avx512(Lanes& g, uint64_t* out, size_t n) { fill_body(g, out, n); }
constexpr Kernels kAvx2 = {turn_avx2, mean_avx2, half_avx2, settle_avx2, fill_avx2, follow_plain};
constexpr Kernels kAvx512 = {turn_avx2, mean_avx2, half_avx2, settle_avx2, fill_avx512, follow_plain};
#endif

// Both dimensions below have the same interface. A vector is (re, im), n numbers each.
class Qubits {
public:
    static constexpr bool kBits = true;
    Qubits(const Program& p, const Kernels& k, Watch&) : p_(p), k_(k) {
        for (const auto& e : p.angles) {
            // exp(2 pi i e_k / 8) on the eigenvalues k = 0, 1 is c - i s A up to a phase, of half the angle.
            double c, s;
            unit_root(static_cast<uint64_t>(((e[1] - e[0]) % 8 + 8) % 8), 16, c, s);
            half_.emplace_back(c, s);
        }
    }
    static size_t length(int k) { return std::max<size_t>(4, size_t(1) << k); }
    // The rotations of a level. The state is in `a` with length(before) numbers in each half. Returns the
    // vector of length(open), in `a` or `b`.
    template <class Digit>
    double* rotate(const Level& v, Digit digit, double* a, double* b) {
        const size_t n = length(v.before), m = length(v.open);
        if (m != n) {
            std::memmove(a + m, a + n, n * sizeof(double));
            std::fill(a + n, a + m, 0.0);
            std::fill(a + m + n, a + 2 * m, 0.0);
        }
        int k = v.before;
        for (const Rotation& t : v.turns) {
            k += t.grow;
            const bool minus = (t.constant ^ (t.slot >= 0 ? digit(t.slot) : 0)) & 1;
            const auto [c, s] = half_[t.angle];
            k_.turn({a, a + m, b, b + m, static_cast<uint32_t>(length(k))}, t.axis, minus, c, s);
            std::fill(b + length(k), b + m, 0.0);
            std::fill(b + m + length(k), b + 2 * m, 0.0);
            std::swap(a, b);
        }
        return a;
    }
    // The weight of each outcome.
    void weights(const Level& v, const double* a, double* w) {
        const size_t n = length(v.open);
        double out[2];
        k_.mean(a, a + n, static_cast<uint32_t>(n), v.axis, out);
        w[0] = out[0] + out[1];
        w[1] = out[0] - out[1];
    }
    static double norm(double weight) { return 1 / std::sqrt(2 * weight); }
    // The state after an outcome.
    void close(const Level& v, const double* re, int outcome, double f, double* out) {
        const size_t N = length(v.open), n = length(v.open - 1);
        const double* im = re + N;
        double* oi = out + n;
        const Axis& A = v.axis;
        const uint32_t half = uint32_t(1) << (v.open - 1), low = uint32_t(1) << v.at;
        for (size_t i = half; i < n; i++) out[i] = oi[i] = 0;
        if (!A.x) {
            for (uint32_t i = 0; i < half; i++) {
                uint32_t j = (i & ~(low - 1)) << 1 | (i & (low - 1));
                if ((std::popcount(A.z & j) ^ outcome) & 1) j |= low;
                out[i] = re[j] * (2 * f);
                oi[i] = im[j] * (2 * f);
            }
        } else if (low >= 4) {
            k_.half({re, im, out, oi, half}, low, A, outcome, f);
        } else {
            const bool real = !(A.turn & 1), flip = (A.turn >= 2) ^ outcome;
            for (uint32_t i = 0; i < half; i++) {
                const uint32_t j = (i & ~(low - 1)) << 1 | (i & (low - 1)), t = j ^ A.x;
                const double s = (std::popcount(A.z & t) + flip) & 1 ? -1.0 : 1.0;
                if (real) {
                    out[i] = (re[j] + s * re[t]) * f;
                    oi[i] = (im[j] + s * im[t]) * f;
                } else {
                    out[i] = (re[j] - s * im[t]) * f;
                    oi[i] = (im[j] + s * re[t]) * f;
                }
            }
        }
        k_.settle(out, oi, n, p_.grid);
    }

private:
    const Program& p_;
    const Kernels& k_;
    vector<std::pair<double, double>> half_;
};

// A^t of a Pauli A = w^(x z / 2) X^x Z^z has the entry w^(t^2 x z / 2 + t z . (j - t x)) v[j - t x] at j.
class Qudits {
public:
    static constexpr bool kBits = false;
    Qudits(const Program& p, const Kernels& k, Watch& w) : p_(p), k_(k), watch_(w), q_(p.q), half_((p.q + 1) / 2) {
        // Only a circuit that needs a state needs the tables, and then q is small enough for them.
        if (!p.levels.empty()) {
            roots(q_, wr_, wi_);
            if (q_ == 3) roots(9, nr_, ni_);
        }
        terms_.resize(p.angles.size());
    }
    size_t length(int k) const {
        size_t n = 1;
        while (k--) n *= q_;
        return n;
    }
    template <class Digit>
    double* rotate(const Level& v, Digit digit, double* a, double* b) {
        const size_t m = length(v.open);
        size_t n = length(v.before);
        std::memmove(a + m, a + n, n * sizeof(double));
        for (const Rotation& t : v.turns) {
            const uint64_t d = (t.constant + (t.slot >= 0 ? digit(t.slot) : 0)) % q_;
            if (t.grow) {
                grow(t, d, n, a, a + m, b, b + m);
                n *= q_;
            } else {
                turn(t, d, n, a, a + m, b, b + m);
            }
            std::swap(a, b);
        }
        return a;
    }
    void weights(const Level& v, const double* a, double* w) {
        const size_t n = length(v.open - 1);
        prepare(v);
        for (uint64_t m = 0; m < q_; m++) {
            double s[4] = {0, 0, 0, 0};
            for (size_t i = 0; i < n; i++) {
                if (flips_) watch_.add(q_);
                double x, y;
                part(v, a, i, m, x, y);
                s[i & 3] += x * x + y * y;
            }
            w[m] = (s[0] + s[2]) + (s[1] + s[3]);
        }
    }
    static double norm(double weight) { return 1 / std::sqrt(weight); }
    void close(const Level& v, const double* a, int outcome, double f, double* out) {
        const size_t n = length(v.open - 1);
        prepare(v);
        for (size_t i = 0; i < n; i++) {
            double x, y;
            part(v, a, i, static_cast<uint64_t>(outcome), x, y);
            if (flips_) watch_.add(q_);
            out[i] = x * f;
            out[n + i] = y * f;
        }
        k_.settle(out, out + n, n, p_.grid);
    }

private:
    // The Fourier weights c_t of a rotation, sum_t c_t A^t, and its angles f_k on the eigenvalues.
    struct Weights {
        vector<double> cr, ci, fr, fi;
    };
    static void roots(uint64_t n, vector<double>& re, vector<double>& im) {
        re.resize(n);
        im.resize(n);
        for (uint64_t a = 0; a < n; a++) unit_root(a, n, re[a], im[a]);
    }
    const Weights& weights_of(int angle) {
        Weights& t = terms_[angle];
        if (!t.fr.empty()) return t;
        const uint64_t N = q_ == 3 ? 9 : q_, step = N / q_;
        const vector<double>&re = q_ == 3 ? nr_ : wr_, &im = q_ == 3 ? ni_ : wi_;
        const auto& e = p_.angles[angle];
        vector<uint64_t> power(q_);
        for (uint64_t k = 0; k < q_; k++) {
            if (q_ == 3)
                power[k] = static_cast<uint64_t>(e[k]);
            else
                power[k] = ((((uint64_t(e[0]) * k + uint64_t(e[1])) % q_) * k + uint64_t(e[2])) % q_) * k % q_;
            t.fr.push_back(re[power[k]]);
            t.fi.push_back(im[power[k]]);
        }
        t.cr.resize(q_);
        t.ci.resize(q_);
        for (uint64_t s = 0; s < q_; s++) {
            watch_.add(q_);
            double x = 0, y = 0;
            for (uint64_t k = 0; k < q_; k++) {
                const uint64_t j = (power[k] + N - step * (s * k % q_)) % N;
                x += re[j];
                y += im[j];
            }
            t.cr[s] = x / static_cast<double>(q_);
            t.ci[s] = y / static_cast<double>(q_);
        }
        return t;
    }
    // back[j] = j - x and dot[j] = z . j for the places j of k qudits.
    void walk(const vector<uint32_t>& x, const vector<uint32_t>& z, int k) {
        const size_t n = length(k);
        back_.resize(n);
        dot_.resize(n);
        back_[0] = dot_[0] = 0;
        size_t w = 1;
        for (int i = 0; i < k; i++, w *= q_)
            for (uint64_t d = q_; d-- > 0;)
                for (size_t a = 0; a < w; a++) {
                    back_[d * w + a] = static_cast<uint32_t>((d + q_ - x[i]) % q_ * w + back_[a]);
                    dot_[d * w + a] = static_cast<uint32_t>((dot_[a] + d * z[i]) % q_);
                }
    }
    uint64_t half_dots(const vector<uint32_t>& x, const vector<uint32_t>& z) const {
        uint64_t s = 0;
        for (size_t i = 0; i < x.size(); i++) s = (s + uint64_t(x[i]) * z[i]) % q_;
        return s * half_ % q_;
    }
    static bool none(const vector<uint32_t>& x) {
        return std::all_of(x.begin(), x.end(), [](uint32_t v) { return v == 0; });
    }
    // The factors c_t w^(base + t d) for d = z . j.
    void factors(const Weights& c, uint64_t t, uint64_t base) {
        lr_.resize(q_);
        li_.resize(q_);
        uint64_t e = base;
        for (uint64_t d = 0; d < q_; d++) {
            lr_[d] = c.cr[t] * wr_[e] - c.ci[t] * wi_[e];
            li_[d] = c.cr[t] * wi_[e] + c.ci[t] * wr_[e];
            e += t;
            if (e >= q_) e -= q_;
        }
    }
    void turn(const Rotation& r, uint64_t digit, size_t n, const double* re, const double* im, double* or_, double* oi) {
        const Weights& c = weights_of(r.angle);
        walk(r.x, r.z, static_cast<int>(r.x.size()));
        if (none(r.x)) {
            for (size_t j = 0; j < n; j++) {
                const uint64_t k = (dot_[j] + digit) % q_;
                or_[j] = c.fr[k] * re[j] - c.fi[k] * im[j];
                oi[j] = c.fr[k] * im[j] + c.fi[k] * re[j];
            }
            return;
        }
        const uint64_t dots = half_dots(r.x, r.z);
        from_.resize(n);
        for (size_t j = 0; j < n; j++) from_[j] = static_cast<uint32_t>(j);
        std::fill(or_, or_ + n, 0.0);
        std::fill(oi, oi + n, 0.0);
        for (uint64_t t = 0; t < q_; t++) {
            watch_.add(n + q_);
            factors(c, t, (digit * t + t * t % q_ * dots) % q_);
            for (size_t j = 0; j < n; j++) {
                const uint32_t s = from_[j], d = dot_[s];
                or_[j] += lr_[d] * re[s] - li_[d] * im[s];
                oi[j] += lr_[d] * im[s] + li_[d] * re[s];
                from_[j] = back_[s];
            }
        }
    }
    // The same with a new qudit in |0> as the last one, so each place gets one term.
    void grow(const Rotation& r, uint64_t digit, size_t n, const double* re, const double* im, double* or_, double* oi) {
        const Weights& c = weights_of(r.angle);
        const int k = static_cast<int>(r.x.size()) - 1;
        walk(r.x, r.z, k);
        const uint64_t dots = half_dots(r.x, r.z);
        from_.resize(n);
        for (size_t j = 0; j < n; j++) from_[j] = static_cast<uint32_t>(j);
        uint64_t top = 0;  // t x of the new qudit
        for (uint64_t t = 0; t < q_; t++) {
            watch_.add(n + q_);
            factors(c, t, (digit * t + t * t % q_ * dots) % q_);
            for (size_t j = 0; j < n; j++) {
                const uint32_t s = from_[j], d = dot_[s];
                or_[top * n + j] = lr_[d] * re[s] - li_[d] * im[s];
                oi[top * n + j] = lr_[d] * im[s] + li_[d] * re[s];
                from_[j] = back_[s];
            }
            top = (top + r.x[k]) % q_;
        }
    }
    void prepare(const Level& v) {
        flips_ = !none(v.x);
        walk(v.x, v.z, v.open);
        dots_ = half_dots(v.x, v.z);
        low_ = length(v.at);
        inverse_ = 1;
        while (!flips_ && inverse_ * v.z[v.at] % q_ != 1) inverse_++;
    }
    // Entry i after outcome m, before it gets its norm.
    void part(const Level& v, const double* re, size_t i, uint64_t m, double& x, double& y) const {
        const size_t N = length(v.open);
        const double* im = re + N;
        size_t j = i / low_ * low_ * q_ + i % low_;
        if (!flips_) {
            j += (m + q_ - dot_[j]) % q_ * inverse_ % q_ * low_;
            x = re[j];
            y = im[j];
            return;
        }
        x = y = 0;
        for (uint64_t t = 0; t < q_; t++) {
            const uint64_t e = ((q_ - m) * t + t * t % q_ * dots_ + t * dot_[j]) % q_;
            x += wr_[e] * re[j] - wi_[e] * im[j];
            y += wr_[e] * im[j] + wi_[e] * re[j];
            j = back_[j];
        }
    }

    const Program& p_;
    const Kernels& k_;
    Watch& watch_;
    uint64_t q_, half_;
    vector<double> wr_, wi_, nr_, ni_, lr_, li_;
    vector<Weights> terms_;
    vector<uint32_t> back_, dot_, from_;
    bool flips_ = false;
    uint64_t dots_ = 0, inverse_ = 1;
    size_t low_ = 1;
};

// ---------------------------------------------------------------------- shots
// Hash table from 64-bit tags to numbers. The caller compares the entries.
class Index {
public:
    void clear() {
        if (used_) std::fill(id_.begin(), id_.end(), -1);
        used_ = 0;
    }
    void add(uint64_t tag, int32_t v) {
        if ((used_ + 1) * 2 > id_.size()) {
            vector<int32_t> id(id_.size() * 2, -1);
            vector<uint64_t> tags(id.size());
            id.swap(id_);
            tags.swap(tag_);
            for (size_t i = 0; i < id.size(); i++)
                if (id[i] >= 0) put(tags[i], id[i]);
        }
        put(tag, v);
        used_++;
    }
    template <class Same>
    int32_t find(uint64_t tag, Same same) const {
        const size_t mask = id_.size() - 1;
        for (size_t j = tag >> 20 & mask; id_[j] >= 0; j = (j + 1) & mask)
            if (tag_[j] == tag && same(id_[j])) return id_[j];
        return -1;
    }

private:
    void put(uint64_t tag, int32_t v) {
        const size_t mask = id_.size() - 1;
        size_t j = tag >> 20 & mask;
        while (id_[j] >= 0) j = (j + 1) & mask;
        id_[j] = v;
        tag_[j] = tag;
    }
    vector<int32_t> id_ = vector<int32_t>(1024, -1);
    vector<uint64_t> tag_ = vector<uint64_t>(1024);
    size_t used_ = 0;
};

// What a call reads: the states of its blocks after the faults, and the digits of the faults, or null.
struct Input {
    const uint64_t* after;
    const uint64_t* planes;  // q = 2: 4 words for each row
    const uint32_t* digits;  // odd q: 256 digits for each row
};

struct WorkerBase {
    virtual ~WorkerBase() = default;
    // Shots first .. last - 1 of block b. `out` is the row of shot `first`, for the first `width` outputs, and `more` is
    // that for the others.
    virtual void block(const Input& in, int64_t b, int first, int last, int64_t left, size_t width, void* out, void* more) = 0;
    virtual void law(const uint32_t* digits, const uint32_t* shifts, double* out) = 0;
    virtual void limit(size_t numbers, bool tight, size_t team) = 0;
    virtual uint64_t steps() const = 0;
    virtual size_t memory() const = 0;
    virtual void watch(std::atomic<uint64_t>* stops) = 0;
};

template <class Vectors>
class Worker : public WorkerBase {
public:
    static constexpr bool kBits = Vectors::kBits;
    using Out = std::conditional_t<kBits, uint8_t, uint32_t>;

    Worker(const Program& p, const Kernels& k)
        : p_(p), k_(k), v_(p, k, watch_), q_(p.q), asked_(p.levels.size()), met_(p.levels.size()) {
        const size_t numbers = p.levels.empty() ? 0 : 2 * v_.length(p.width);
        for (auto& b : buffer_) b.resize(numbers);
        // Only the levels use these, and without one q can be too large for them.
        const size_t values = p.levels.empty() ? 0 : p.q;
        weight_.resize(values);
        made_.resize(p.levels.size());
        one_threshold_.resize(values ? values - 1 : 0);
        one_norm_.resize(values);
        if (kBits && std::all_of(p.levels.begin(), p.levels.end(), [](const Level& v) { return v.bits <= kKnownBits; }))
            mode_ = Tables::grow;
    }
    void watch(std::atomic<uint64_t>* stops) override { watch_.start(stops); }
    // With `tight` the worker holds at most `numbers` beyond its two buffers: the nodes that several shots of a block
    // need, up to `kept_`, and saved vectors in the rest.
    void limit(size_t numbers, bool tight, size_t team) override {
        team_ = team;
        if (tight && !p_.levels.empty()) {
            const size_t full = 2 * v_.length(p_.width), first = needs(0);
            size_t kept = std::max({numbers > 8 * full ? numbers - 8 * full : 0, numbers / 2, std::min(numbers, first)});
            kept = std::min(kept, std::max(first, size_t(1) << 23));
            if (!tight_ || kept != kept_ || numbers - kept != spare_) {
                clear();
                for (auto* a : {&vector_, &state_}) vector<double>().swap(*a);
                slot_.clear();
                saved_ = 0;
            }
            kept_ = kept;
            spare_ = numbers - kept;
        }
        // The full tables and the shared prefix count different work.
        // Start a fresh window when a new budget switches between them.
        if (mode_ != Tables::off && ((!tight && numbers >= 8 * kKnown) != (!tight_ && cap_ >= 8 * kKnown))) {
            reset_counts();
            window_ = 4 * kShots;
        }
        if (numbers != cap_ || tight != tight_) on_overflow_ = p_.levels.size();
        cap_ = numbers;
        tight_ = tight;
        if (mode_ == Tables::replay) mode_ = Tables::grow;
        if (mode_ == Tables::paused && !tight && numbers >= 8 * kKnown) {
            if (entry_.empty())
                resume(Tables::grow);
            else
                mode_ = Tables::probe;
        }
    }
    uint64_t steps() const override { return watch_.steps(); }
    size_t memory() const override {
        return vector_.capacity() + state_.capacity() + saved_ + buffer_[0].capacity() + buffer_[1].capacity();
    }

    void block(const Input& in, int64_t b, int first, int last, int64_t left, size_t width, void* out, void* more) override {
        const size_t L = p_.levels.size(), C = static_cast<size_t>(p_.coins), R = static_cast<size_t>(p_.num_rows());
        Lanes lanes(in.after + 4 * b);
        if constexpr (kBits) {
            planes_ = in.planes ? in.planes + static_cast<size_t>(b) * R * kWords : nullptr;
            coin_.resize((C * kWords + 7) & ~size_t(7));
            outcome_.assign(L * kWords, 0);
        } else {
            digits_ = in.digits ? in.digits + static_cast<size_t>(b) * R * kShots : nullptr;
            coin_.resize(C * kShots);
            outcome_.assign(L * kShots, 0);
        }
        k_.fill(lanes, coin_.data(), coin_.size());
        if constexpr (!kBits)
            for (uint64_t& c : coin_) c = high_product(c, q_);
        if (tight_ && L) {
            draws_.resize(L * kShots);
            k_.fill(lanes, draws_.data(), draws_.size());
            together(first, last);
        } else if (draws_.resize(kShots); L && !known(lanes, first, last, left)) {
            if (held() > cap_) clear();
            int32_t node[kShots];
            const size_t shared = std::min(shared_, L);
            for (size_t l = 0; l < shared; l++) {
                if (held() > cap_ && l) compact(node + first, last - first);
                const size_t before = node_state_.size();
                step(static_cast<int>(l), first, last, node);
                made_[l] += node_state_.size() - before;
                k_.fill(lanes, draws_.data(), kShots);
                for (int s = first; s < last; s++) set_outcome(l, s, drawn(node[s], draws_[s]));
            }
            if (shared < L) {
                draws_.resize((L - shared) * kShots);
                k_.fill(lanes, draws_.data(), draws_.size());
                for (int s = first; s < last; s++) {
                    if (shared) {
                        const auto m = static_cast<int>(outcome(shared - 1, s));
                        v_.close(p_.levels[shared - 1], &vector_[vector_at_[node[s]]], m,
                                 norm_[static_cast<size_t>(node[s]) * q_ + m], buffer_[0].data());
                    } else {
                        start(buffer_[0].data());
                    }
                    alone(s, shared);
                }
            }
            visits_ += static_cast<uint64_t>(last - first);
            if (visits_ >= window_) choose();
        }
        write(first, last, 0, width, static_cast<Out*>(out));
        if (width < p_.outputs.size()) write(first, last, width, p_.outputs.size() - width, static_cast<Out*>(more));
        // A run of cache hits need not turn any vectors. Check for
        // interrupts every 16 blocks even on this path.
        if (left > 0 && ((left - 1) / kShots) % 16 == 15) watch_.look();
    }

    // The law of the outputs for given faults, over all coins and outcomes: out has q^outputs numbers, the last
    // output runs fastest.
    void law(const uint32_t* digits, const uint32_t* shifts, double* out) override {
        const size_t L = p_.levels.size();
        clear();
        vector<uint64_t> coin(p_.coins, 0), outcome(L, 0);
        vector<int> used;
        for (int c = 0; c < p_.coins; c++) {
            const auto reads = [&](const Slot& s) {
                return std::any_of(s.coins.begin(), s.coins.end(), [&](const auto& t) { return t.first == c; });
            };
            bool any = std::any_of(p_.outputs.begin(), p_.outputs.end(), reads);
            for (const Level& v : p_.levels) any = any || std::any_of(v.slots.begin(), v.slots.end(), reads);
            if (any) used.push_back(c);
        }
        const auto value = [&](const Slot& s, uint64_t start) {
            uint64_t d = start;
            for (const auto& [c, m] : s.coins) d = (d + coin[c] * m) % q_;
            for (const auto& [o, m] : s.outcomes) d = (d + outcome[o] * m) % q_;
            return d % q_;
        };
        const auto walk = [&](const auto& self, size_t l, int32_t state, double weight) -> void {
            if (l == L) {
                size_t at = 0;
                for (size_t j = 0; j < p_.outputs.size(); j++)
                    at = at * q_ + value(p_.outputs[j], uint64_t(p_.constants[j]) + shifts[j]);
                out[at] += weight;
                return;
            }
            const Level& v = p_.levels[l];
            vector<uint64_t> key(v.words + 1, 0);
            for (size_t k = 0; k < v.slots.size(); k++)
                pack(key.data(), k, value(v.slots[k], v.slots[k].fault >= 0 ? digits[v.slots[k].fault] : 0));
            const int32_t node = look(static_cast<int>(l), state, key.data());
            double before = 0;
            for (uint64_t m = 0; m < q_; m++) {
                const uint64_t t = m + 1 < q_ ? threshold_[node * (q_ - 1) + m] : kNever;
                const double upto = t == kNever ? 1.0 : static_cast<double>(t) * 0x1p-64;
                if (upto > before) {
                    outcome[l] = m;
                    self(self, l + 1, l + 1 < L ? next(static_cast<int>(l + 1), node, static_cast<int>(m)) : 0,
                         weight * (upto - before));
                }
                before = upto;
                if (t == kNever) break;
            }
        };
        double each = 1;
        for (size_t i = 0; i < used.size(); i++) each /= static_cast<double>(q_);
        for (;;) {
            walk(walk, 0, L ? begin() : 0, each);
            size_t i = 0;
            while (i < used.size() && ++coin[used[i]] == q_) coin[used[i++]] = 0;
            if (i == used.size()) break;
        }
        clear();
    }

private:
    // -------------------------------------------------- digits
    uint64_t digit(const Slot& s, int shot, uint64_t start) const {
        uint64_t d = start;
        if constexpr (kBits) {
            const auto bit = [&](const uint64_t* p) { return p[shot >> 6] >> (shot & 63) & 1; };
            if (planes_ && s.fault >= 0) d ^= bit(planes_ + static_cast<size_t>(s.fault) * kWords);
            for (const auto& [c, m] : s.coins) d ^= bit(&coin_[static_cast<size_t>(c) * kWords]);
            for (const auto& [o, m] : s.outcomes) d ^= bit(&outcome_[static_cast<size_t>(o) * kWords]);
            return d & 1;
        } else {
            if (digits_ && s.fault >= 0) d += digits_[static_cast<size_t>(s.fault) * kShots + shot];
            for (const auto& [c, m] : s.coins) d = (d + coin_[static_cast<size_t>(c) * kShots + shot] * m) % q_;
            for (const auto& [o, m] : s.outcomes) d = (d + outcome_[static_cast<size_t>(o) * kShots + shot] * m) % q_;
            return d % q_;
        }
    }
    void set_outcome(size_t l, int shot, uint64_t m) {
        if constexpr (kBits)
            outcome_[l * kWords + (shot >> 6)] |= m << (shot & 63);
        else
            outcome_[l * kShots + shot] = m;
    }
    uint64_t outcome(size_t l, int shot) const {
        if constexpr (kBits) return outcome_[l * kWords + (shot >> 6)] >> (shot & 63) & 1;
        return outcome_[l * kShots + shot];
    }
    void pack(uint64_t* key, size_t k, uint64_t d) const {
        const size_t p = k * p_.digit_bits;
        key[p >> 6] |= d << (p & 63);
        if ((p & 63) + p_.digit_bits > 64) key[(p >> 6) + 1] |= d >> (64 - (p & 63));
    }
    uint64_t unpack(const uint64_t* key, size_t k) const {
        const size_t p = k * p_.digit_bits;
        uint64_t d = key[p >> 6] >> (p & 63);
        if ((p & 63) + p_.digit_bits > 64) d |= key[(p >> 6) + 1] << (64 - (p & 63));
        return d & ((uint64_t(1) << p_.digit_bits) - 1);
    }
    // The digits of a level for all shots of the block, `words` words each. False if all are zero.
    bool keys(const Level& v, int first, int last) {
        const size_t W = v.words, K = v.slots.size();
        if (!K) return false;
        key_.assign((W + 1) * kShots, 0);
        if constexpr (!kBits) {
            uint64_t any = 0, one[2 + 1024 / 64];
            vector<uint64_t> many;
            uint64_t* k = one;
            if (W + 1 > std::size(one)) {
                many.resize(W + 1);
                k = many.data();
            }
            for (int s = first; s < last; s++) {
                std::fill(k, k + W + 1, 0);
                for (size_t i = 0; i < K; i++) pack(k, i, digit(v.slots[i], s, 0));
                for (size_t w = 0; w < W; w++) any |= key_[s * W + w] = k[w];
            }
            return any != 0;
        } else {
            bool some = false;
            uint64_t plane[64][kWords];
            for (size_t w = 0; w < W; w++) {
                const size_t m = std::min<size_t>(64, K - 64 * w);
                uint64_t any = 0;
                for (size_t k = 0; k < m; k++) {
                    const Slot& t = v.slots[64 * w + k];
                    uint64_t* p = plane[k];
                    const auto add = [&](const uint64_t* a) {
                        for (int i = 0; i < kWords; i++) p[i] ^= a[i];
                    };
                    std::fill(p, p + kWords, 0);
                    if (planes_ && t.fault >= 0) add(planes_ + static_cast<size_t>(t.fault) * kWords);
                    for (const auto& [c, one] : t.coins) add(&coin_[static_cast<size_t>(c) * kWords]);
                    for (const auto& [o, one] : t.outcomes) add(&outcome_[static_cast<size_t>(o) * kWords]);
                    for (int i = 0; i < kWords; i++) any |= p[i];
                }
                if (!any) continue;
                some = true;
                for (int i = first >> 6; i <= (last - 1) >> 6; i++) {
                    if (m <= 8) {
                        for (int g = 0; g < 8; g++) {
                            uint64_t x = 0;
                            for (size_t k = 0; k < m; k++) x |= (plane[k][i] >> (8 * g) & 255) << (8 * k);
                            x = transposed8(x);
                            for (int j = 0; j < 8; j++) key_[(i * 64 + g * 8 + j) * W + w] = x >> (8 * j) & 255;
                        }
                    } else {
                        uint64_t a[64] = {};
                        for (size_t k = 0; k < m; k++) a[k] = plane[k][i];
                        transpose64(a);
                        for (int j = 0; j < 64; j++) key_[(i * 64 + j) * W + w] = a[j];
                    }
                }
            }
            return some;
        }
    }

    // -------------------------------------------------- the finished tables
    // A sparse tail pauses growth until the next call can probe for
    // reuse. Only the hard capacity limit turns the tables off for good.
    enum class Tables { grow, paused, probe, replay, off };
    void resume(Tables mode) {
        mode_ = mode;
        shared_ = p_.levels.size();
        window_ = 4 * kShots;
        reset_counts();
    }
    // The start of the entries of a state of level l.
    int32_t entries(int l, int32_t state) {
        if (start_of_.size() <= static_cast<size_t>(state)) start_of_.resize(first_.size(), -1);
        int32_t& at = start_of_[state];
        if (at < 0) {
            at = static_cast<int32_t>(entry_.size());
            starts_.push_back(at);
            owner_.push_back(state);
            entry_.resize(entry_.size() + (size_t(1) << p_.levels[l].bits), Entry{0, {-1, -1}});
        }
        return at;
    }
    void forget_entries() {
        on_overflow_ = p_.levels.size();
        for (auto* a : {&start_of_, &starts_, &owner_}) a->clear();
        entry_.clear();
    }
    // Draws the MEASUREs of a block with one table for all of a state, for circuits with few states. Returns false, with
    // nothing drawn, when there are too many. The block then goes the way below, which gives the same rows.
    bool known(const Lanes& from, int first, int last, int64_t left) {
        if constexpr (!kBits) return false;
        if (mode_ == Tables::off || mode_ == Tables::paused || cap_ < 8 * kKnown) return false;
        Lanes lanes = from;
        if (held() > cap_) clear();
        // After an early cut, try the first block of a new call against
        // the old entries, without adding any. A whole block of hits is
        // evidence of reuse, e.g. a replay of the same shots.
        if (mode_ == Tables::probe) {
            if (entry_.empty()) resume(Tables::grow);
            else if (last - first != kShots) return false;
        }
        const size_t entries_before = entry_.size(), held_before = held();
        const int L = static_cast<int>(p_.levels.size());
        int32_t at[kShots];
        std::fill(at, at + kShots, L ? entries(0, begin()) : 0);
        for (int l = 0; l < L; l++) {
            const Level& v = p_.levels[l];
            const size_t before = node_state_.size();
            const bool some = keys(v, first, last);
            zero_.assign(v.words + 1, 0);
            const uint64_t* key = some ? key_.data() : zero_.data();
            const size_t stride = some ? v.words : 0;
            k_.fill(lanes, draws_.data(), kShots);
            uint64_t* out = &outcome_[static_cast<size_t>(l) * kWords];
            int s = k_.follow(entry_.data(), key, stride, draws_.data(), at, first, last, out);
            if (s == last) continue;  // No state or entry was made.
            do {
                if (mode_ == Tables::probe) {
                    mode_ = Tables::paused;
                    outcome_.assign(outcome_.size(), 0);
                    return false;
                }
                const size_t j = static_cast<size_t>(at[s]) + key[s * stride];
                const int32_t state = owner_[std::upper_bound(starts_.begin(), starts_.end(), at[s]) - starts_.begin() - 1];
                const int32_t node = look(l, state, key + s * stride);
                const auto m = static_cast<int>(drawn(node, draws_[s]));
                int32_t to = 0;
                if (l + 1 < L) {
                    to = child_[static_cast<size_t>(node) * q_ + m];
                    if (to < 0) to = next(l + 1, node, m);
                    to = entries(l + 1, to);
                }
                entry_[j].t = threshold_[node];
                entry_[j].to[m] = to;
                s = k_.follow(entry_.data(), key, stride, draws_.data(), at, s, last, out);
            } while (s < last);
            made_[l] += node_state_.size() - before;
            if (entry_.size() > kKnown || held() > cap_) {
                if (mode_ == Tables::grow && on_overflow_ < p_.levels.size() && held() > cap_) {
                    shared_ = on_overflow_;
                    window_ *= 8;
                }
                reset_counts();
                mode_ = Tables::off;
                forget_entries();
                outcome_.assign(outcome_.size(), 0);
                return false;
            }
        }
        if (mode_ == Tables::probe) {
            resume(Tables::replay);
            return true;
        }
        visits_ += static_cast<uint64_t>(last - first);
        if (visits_ >= (team_ > 1 ? window_ / 2 : window_)) {
            // A worker on its own can keep all the entries that last
            // to the end of this call. Several workers can fill the same
            // budget over successive calls of only a block per task.
            // Project the last block's growth, allowing for it to halve.
            const double blocks = 0.5 * static_cast<double>(left) / kShots;
            // Each thread builds tables of its own. Estimate the size
            // of the whole team's tables when deciding what to share.
            const bool short_space = static_cast<double>(held()) + blocks * static_cast<double>(held() - held_before) >
                                     static_cast<double>(cap_ / team_);
            const double new_entries = blocks * static_cast<double>(entry_.size() - entries_before);
            const bool short_table = static_cast<double>(entry_.size()) + new_entries > static_cast<double>(kKnown / team_);
            // With spare space a small state can be remembered even when
            // its fast table is full. Large vectors cost more to retain.
            const bool full =
                (left > 0 || team_ > 1) && (short_space || (short_table && v_.length(p_.width) > 32));
            size_t cut = p_.levels.size();
            if (mode_ == Tables::grow && held() > (team_ > 1 ? kKnown : 2 * kKnown)) {
                if (full) cut = sparse_tail(short_space);
                // Short calls can fill the same cache over many draws.
                // Remember the sparse levels seen while it filled. Use
                // that split only if the state storage actually runs out.
                if (!full && visits_ >= 4 * kShots && on_overflow_ >= p_.levels.size() && held() > held_before)
                    on_overflow_ = sparse_tail(true);
            }
            reset_counts();
            if (cut < p_.levels.size()) {
                // Allow the prefix to fill before shortening it again.
                // This window measured every level, even if a smaller
                // budget had shared only a shorter prefix.
                shared_ = cut;
                window_ *= 8;
                mode_ = Tables::paused;
            }
        }
        return true;
    }

    // Nodes which most shots use only once cost more to store than to
    // compute. Avoid growing tables for a run of such levels. Give a
    // single busy level time to fill its table, and leave the tables
    // intact if later levels save enough work when the shots meet again.
    size_t sparse_tail(bool short_space) const {
        const size_t end = p_.levels.size();
        size_t cut = end;
        double stored = 0, separate = 0;
        bool sparse = false;
        for (size_t l = end; l-- > 0;) {
            // Bound the draws of the tail by the size of the old table.
            if (end - l > entry_.size() / kShots) break;
            const double work = level_work(p_.levels[l]);
            stored += work * static_cast<double>(made_[l]);
            separate += work * static_cast<double>(visits_);
            const bool missing = 20 * made_[l] > 19 * visits_;
            // Use the same cost as choose(), doubled when the nodes
            // themselves will overflow and have to be made again.
            if (sparse && missing && (short_space ? 3 : 1.5) * stored > separate) cut = l;
            sparse = missing;
        }
        return cut;
    }

    double level_work(const Level& v) const {
        return static_cast<double>(v_.length(v.open)) * static_cast<double>(v.turns.size() + 2) + 64;
    }

    void reset_counts() {
        std::fill(made_.begin(), made_.end(), 0);
        visits_ = 0;
    }

    // -------------------------------------------------- what is kept
    size_t held() const {
        return vector_.size() + state_.size() + table_.size() / 2 + key_of_.size() + 2 * threshold_.size() + child_.size() +
               norm_.size() + 2 * first_.size() + 2 * entry_.size();
    }
    void clear() {
        for (auto* a : {&vector_, &state_, &norm_}) a->clear();
        for (auto* a : {&child_, &node_state_, &table_, &first_, &level_}) a->clear();
        for (auto* a : {&threshold_, &key_of_, &vector_at_, &state_at_, &key_at_}) a->clear();
        nodes_.clear();
        states_.clear();
        forget_entries();
        root_ = -1;
    }
    // Keeps the nodes in `node` alone.
    void compact(int32_t* node, int count) {
        vector<int32_t> number(child_.size() / q_, -1), child;
        vector<double> vectors, norms;
        vector<uint64_t> at;
        int32_t kept = 0;
        for (int s = 0; s < count; s++) {
            int32_t& id = number[node[s]];
            if (id < 0) {
                const size_t a = node[s], from = vector_at_[a],
                             to = a + 1 < vector_at_.size() ? vector_at_[a + 1] : vector_.size();
                id = kept++;
                at.push_back(vectors.size());
                vectors.insert(vectors.end(), vector_.begin() + from, vector_.begin() + to);
                norms.insert(norms.end(), norm_.begin() + a * q_, norm_.begin() + (a + 1) * q_);
            }
            node[s] = id;
        }
        clear();
        vector_ = std::move(vectors);
        norm_ = std::move(norms);
        vector_at_ = std::move(at);
        child_.assign(kept * q_, -1);
        // Nothing asks for these nodes by their digits again.
        node_state_.assign(kept, -1);
        key_at_.assign(kept, 0);
        threshold_.assign(kept * (q_ - 1), 0);
    }
    int32_t new_state(int l, const double* v, size_t numbers) {
        const auto id = static_cast<int32_t>(first_.size());
        state_at_.push_back(state_.size());
        state_.insert(state_.end(), v, v + numbers);
        level_.push_back(l);
        first_.push_back(static_cast<int32_t>(table_.size()));
        if (p_.levels[l].dense) table_.insert(table_.end(), size_t(1) << p_.levels[l].bits, -1);
        return id;
    }
    // The number of the state in v at the start of level l.
    int32_t intern(int l, const double* v, size_t numbers) {
        // Where states hardly ever meet, the search is left out. That changes no row.
        if (asked_[l] >= 256 && met_[l] * 8 <= asked_[l]) return new_state(l, v, numbers);
        asked_[l]++;
        // On a grid of 2^-b the low bits of v + grid are the number in units of it.
        static constexpr uint64_t kMul[4] = {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu};
        uint64_t h[4] = {static_cast<uint64_t>(l) + 1, 2, 3, 4};
        for (size_t a = 0; a < numbers; a++) {
            const int z = a & 3;
            const auto w = std::bit_cast<uint64_t>(v[a] + p_.grid);
            h[z] = (h[z] ^ h[z] >> 29) + (w & 0xFFFFFFFFu) * kMul[z] + (w >> 32) * kMul[(z + 1) & 3];
            h[z] ^= h[z] << 21;
        }
        uint64_t tag = 0;
        for (uint64_t w : h) {
            tag = (tag ^ w) * 0xBF58476D1CE4E5B9ull;
            tag ^= tag >> 32;
        }
        tag *= 0x94D049BB133111EBull;
        const int32_t old = states_.find(tag, [&](int32_t s) {
            return level_[s] == l && std::memcmp(&state_[state_at_[s]], v, numbers * sizeof(double)) == 0;
        });
        if (old >= 0) {
            met_[l]++;
            return old;
        }
        const int32_t id = new_state(l, v, numbers);
        states_.add(tag, id);
        return id;
    }
    int32_t begin() {
        if (root_ < 0) {
            double* v = buffer_[0].data();
            root_ = intern(0, v, start(v));
        }
        return root_;
    }
    size_t start(double* v) const {
        const size_t n = v_.length(0);
        std::fill(v, v + 2 * n, 0.0);
        v[0] = 1;
        return 2 * n;
    }
    // The state at the start of level l, after outcome m of a node.
    int32_t next(int l, int32_t node, int m) {
        double* out = buffer_[0].data();
        const Level& v = p_.levels[l - 1];
        v_.close(v, &vector_[vector_at_[node]], m, norm_[static_cast<size_t>(node) * q_ + m], out);
        const int32_t s = intern(l, out, 2 * v_.length(v.open - 1));
        return child_[static_cast<size_t>(node) * q_ + m] = s;
    }
    // The thresholds and the norms of a vector before the MEASURE of a level.
    void measure(const Level& v, const double* a, uint64_t* threshold, double* norm) {
        double* w = weight_.data();
        v_.weights(v, a, w);
        double total = 0, sum = 0, run = 0;
        for (uint64_t m = 0; m < q_; m++) total += w[m];
        uint64_t last = 0;
        for (uint64_t m = 0; m < q_; m++) {
            if (w[m] < kTiny * total) w[m] = 0;
            if (w[m] > 0) last = m;
            sum += w[m];
            norm[m] = w[m] > 0 ? Vectors::norm(w[m]) : 0;
        }
        for (uint64_t m = 0; m + 1 < q_; m++) {
            run += w[m];
            const double r = run / sum;
            threshold[m] = m >= last || r >= 1 ? kNever : static_cast<uint64_t>(r * 0x1p64);
        }
    }
    int32_t make(int l, int32_t state, const uint64_t* key) {
        const Level& v = p_.levels[l];
        double* a = buffer_[0].data();
        std::memcpy(a, &state_[state_at_[state]], 2 * v_.length(v.before) * sizeof(double));
        a = v_.rotate(v, [&](int k) { return unpack(key, k); }, a, buffer_[1].data());
        watch_.add(2 * v_.length(v.open) * (v.turns.size() + 2));
        const auto id = static_cast<int32_t>(node_state_.size());
        threshold_.resize(threshold_.size() + q_ - 1);
        norm_.resize(norm_.size() + q_);
        child_.insert(child_.end(), q_, -1);
        measure(v, a, threshold_.data() + threshold_.size() - (q_ - 1), norm_.data() + norm_.size() - q_);
        vector_at_.push_back(vector_.size());
        if (l + 1 < static_cast<int>(p_.levels.size())) vector_.insert(vector_.end(), a, a + 2 * v_.length(v.open));
        node_state_.push_back(state);
        key_at_.push_back(key_of_.size());
        if (!v.dense) key_of_.insert(key_of_.end(), key, key + v.words);
        return id;
    }
    // The node of a state at level l with these digits.
    int32_t look(int l, int32_t state, const uint64_t* key, bool create = true) {
        const Level& v = p_.levels[l];
        if (v.dense) {
            const size_t j = static_cast<size_t>(first_[state]) + (v.words ? key[0] : 0);
            if (table_[j] < 0 && create) {
                const int32_t c = make(l, state, key);
                table_[j] = c;
            }
            return table_[j];
        }
        uint64_t h = static_cast<uint64_t>(state + 1) * 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < v.words; i++) {
            h = (h ^ key[i]) * 0xBF58476D1CE4E5B9ull;
            h ^= h >> 32;
        }
        h *= 0x94D049BB133111EBull;
        const int32_t old = nodes_.find(h, [&](int32_t c) {
            return node_state_[c] == state && std::memcmp(&key_of_[key_at_[c]], key, 8 * static_cast<size_t>(v.words)) == 0;
        });
        if (old >= 0 || !create) return old;
        const int32_t c = make(l, state, key);
        nodes_.add(h, c);
        return c;
    }

    // -------------------------------------------------- the levels
    void step(int l, int first, int last, int32_t* node) {
        const Level& v = p_.levels[l];
        const bool some = keys(v, first, last);
        zero_.assign(v.words + 1, 0);
        const uint64_t* key = some ? key_.data() : zero_.data();
        const size_t stride = some ? v.words : 0;
        if (l == 0) {
            const int32_t s0 = begin();
            for (int s = first; s < last; s++) node[s] = look(0, s0, key + s * stride);
            return;
        }
        for (int s = first; s < last; s++) {
            const size_t c = static_cast<size_t>(node[s]) * q_ + outcome(l - 1, s);
            int32_t state = child_[c];
            if (state < 0) state = next(l, node[s], static_cast<int>(c - static_cast<size_t>(node[s]) * q_));
            if (v.dense) {
                const int32_t t = table_[static_cast<size_t>(first_[state]) + key[s * stride]];
                node[s] = t >= 0 ? t : look(l, state, key + s * stride);
            } else {
                node[s] = look(l, state, key + s * stride);
            }
        }
    }
    static uint64_t drawn(const uint64_t* t, uint64_t outcomes, uint64_t u) {
        if constexpr (kBits) return u >= t[0] && t[0] != kNever;
        // The thresholds never go down, and the last ones are kNever.
        const uint64_t* end = t + outcomes - 1;
        const uint64_t* at = std::upper_bound(t, end, std::min(u, kNever - 1));
        return static_cast<uint64_t>(at - t);
    }
    uint64_t drawn(int32_t node, uint64_t u) const { return drawn(&threshold_[static_cast<size_t>(node) * (q_ - 1)], q_, u); }

    // Levels from .. L - 1 of one shot whose state is in buffer_[0], with two vectors and nothing else. The draws start at
    // level `from`.
    void alone(int shot, size_t from) {
        double *a = buffer_[0].data(), *b = buffer_[1].data();
        for (size_t l = from; l < p_.levels.size(); l++) {
            const Level& v = p_.levels[l];
            double* c = v_.rotate(v, [&](int k) { return digit(v.slots[k], shot, 0); }, a, b);
            if (c != a) std::swap(a, b);
            watch_.add(2 * v_.length(v.open) * (v.turns.size() + 2));
            measure(v, a, one_threshold_.data(), one_norm_.data());
            const uint64_t m = drawn(one_threshold_.data(), q_, draws_[(l - from) * kShots + shot]);
            set_outcome(l, shot, m);
            if (l + 1 == p_.levels.size()) break;
            v_.close(v, a, static_cast<int>(m), one_norm_[m], b);
            std::swap(a, b);
        }
    }
    // -------------------------------------------------- with little memory
    // About how many numbers a new node of a level holds.
    size_t needs(size_t l) const {
        return (l + 1 < p_.levels.size() ? 2 * v_.length(p_.levels[l].open) : 0) + 4 * q_ + p_.levels[l].words + 64;
    }
    // Whether so many more numbers fit. An array that grows is there twice, and up to twice as large as needed.
    bool fits(size_t more) const { return node_state_.empty() ? more <= kept_ : 3 * (held() + more) <= kept_; }

    struct Left {
        int32_t level, node, outcome, shot;
        auto operator<=>(const Left&) const = default;
    };
    // Draws the MEASUREs of a block. Nodes that at least two of its shots need are kept, and that of the first level
    // without a digit, as long as there is room. The shots that miss a node leave, and `split` takes those that leave at
    // one place together.
    void together(int first, int last) {
        const int L = static_cast<int>(p_.levels.size());
        int32_t node[kShots], state[kShots];
        vector<int32_t> here(last - first), stay;
        vector<Left> left;
        std::iota(here.begin(), here.end(), first);
        std::fill(node, node + kShots, -1);
        for (int l = 0; l < L && !here.empty(); l++) {
            const Level& v = p_.levels[l];
            const bool some = keys(v, first, last);
            zero_.assign(v.words + 1, 0);
            const auto key = [&](int s) { return some ? &key_[static_cast<size_t>(s) * v.words] : zero_.data(); };
            const auto leave = [&](int s) { left.push_back({l, node[s], l ? static_cast<int32_t>(outcome(l - 1, s)) : 0, s}); };
            // The shots of `here` that get something, in `stay`: `get(shot, false)` is it or -1, and for two shots or
            // more without it `get(shot, true)` makes it if there is room.
            const auto settle = [&](const auto& order, const auto& get, size_t more, bool one) {
                vector<int32_t> miss;
                stay.clear();
                for (int s : here) (get(s, false) < 0 ? miss : stay).push_back(s);
                std::sort(miss.begin(), miss.end(), [&](int a, int b) { return order(a, b) < 0; });
                for (size_t i = 0, j; i < miss.size(); i = j) {
                    for (j = i + 1; j < miss.size() && order(miss[i], miss[j]) == 0;) j++;
                    const bool wanted = j - i >= 2 || (one && !some);
                    if (wanted && fits(more)) {
                        for (; i < j; i++) get(miss[i], true), stay.push_back(miss[i]);
                    } else {
                        for (; i < j; i++) leave(miss[i]);
                    }
                }
                here.swap(stay);
            };
            if (l == 0) {
                std::fill(state, state + kShots, begin());
            } else {
                const auto place = [&](int s) {
                    return static_cast<int64_t>(node[s]) * static_cast<int64_t>(q_) + static_cast<int64_t>(outcome(l - 1, s));
                };
                settle([&](int a, int b) { return place(a) < place(b) ? -1 : place(a) > place(b); },
                       [&](int s, bool create) {
                           state[s] = child_[place(s)];
                           if (state[s] < 0 && create) state[s] = next(l, node[s], static_cast<int>(outcome(l - 1, s)));
                           return state[s];
                       },
                       2 * v_.length(v.before) + (v.dense ? size_t(1) << v.bits : 0) + 64, false);
            }
            int32_t to[kShots];
            settle(
                [&](int a, int b) {
                    if (state[a] != state[b]) return state[a] < state[b] ? -1 : 1;
                    return some ? std::memcmp(key(a), key(b), 8 * static_cast<size_t>(v.words)) : 0;
                },
                [&](int s, bool create) { return to[s] = look(l, state[s], key(s), create); }, needs(l), l == 0);
            for (int s : here) {
                node[s] = to[s];
                set_outcome(l, s, drawn(node[s], draws_[static_cast<size_t>(l) * kShots + s]));
            }
        }
        std::sort(left.begin(), left.end());
        for (size_t i = 0, j; i < left.size(); i = j) {
            const Left at = left[i];
            here.clear();
            for (j = i; j < left.size() &&
                        std::tie(left[j].level, left[j].node, left[j].outcome) == std::tie(at.level, at.node, at.outcome);
                 j++)
                here.push_back(left[j].shot);
            // A shot that finds no room for its vector starts from here again. Each time at least one shot ends.
            while (!here.empty()) {
                if (at.level)
                    v_.close(p_.levels[at.level - 1], &vector_[vector_at_[at.node]], at.outcome,
                             norm_[static_cast<size_t>(at.node) * q_ + at.outcome], buffer_[0].data());
                else
                    start(buffer_[0].data());
                later_.clear();
                split(here.data(), static_cast<int>(here.size()), at.level);
                here.assign(later_.begin(), later_.end());
            }
        }
    }
    // Keeps n numbers. Returns the place, or -1 without room.
    int save(const double* a, size_t n) {
        if (slot_.size() <= used_) slot_.resize(used_ + 1);
        if (slot_[used_].capacity() < n) {
            const auto drop = [&](vector<double>& s) {
                saved_ -= s.capacity();
                vector<double>().swap(s);
            };
            drop(slot_[used_]);
            if (saved_ + n > spare_)
                for (size_t i = used_ + 1; i < slot_.size(); i++) drop(slot_[i]);
            if (saved_ + n > spare_) return -1;
            slot_[used_].reserve(n);
            saved_ += slot_[used_].capacity();
        }
        slot_[used_].assign(a, a + n);
        return static_cast<int>(used_++);
    }
    // Sorts the shots, and calls `one(shots, count)` for each run of equal ones but the longest, if there is room for the
    // n numbers in buffer_[0] that they start from. Else these shots go to `later_`. Then `shot` and `count` are the
    // longest run. The place of the numbers, or -1.
    template <class Order, class One>
    int part(int32_t*& shot, int& count, const Order& order, size_t n, const One& one) {
        std::sort(shot, shot + count, [&](int a, int b) { return order(a, b) < 0; });
        vector<std::pair<int, int>> runs;
        size_t longest = 0;
        for (int i = 0, j; i < count; i = j) {
            for (j = i + 1; j < count && order(shot[i], shot[j]) == 0;) j++;
            runs.push_back({i, j - i});
            if (j - i > runs[longest].second) longest = runs.size() - 1;
        }
        const int at = save(buffer_[0].data(), n);
        for (size_t i = 0; i < runs.size(); i++) {
            if (i == longest) continue;
            if (at < 0)
                later_.insert(later_.end(), shot + runs[i].first, shot + runs[i].first + runs[i].second);
            else
                one(at, shot + runs[i].first, runs[i].second);
        }
        if (at >= 0) used_ = static_cast<size_t>(at);
        shot += runs[longest].first;
        count = runs[longest].second;
        return at;
    }
    // Levels l .. L - 1 of shots with one state, which is in buffer_[0]. They stay together until a digit or an outcome
    // differs. The longest run goes on here and the others are at most half of the shots, so at most 8 vectors are
    // saved at a time.
    void split(int32_t* shot, int count, size_t l) {
        for (; l < p_.levels.size(); l++) {
            const Level& v = p_.levels[l];
            if (count > 1 && !v.slots.empty()) {
                const auto order = [&](int a, int b) {
                    for (const Slot& t : v.slots) {
                        const uint64_t x = digit(t, a, 0), y = digit(t, b, 0);
                        if (x != y) return x < y ? -1 : 1;
                    }
                    return 0;
                };
                if (!std::all_of(shot + 1, shot + count, [&](int s) { return order(*shot, s) == 0; })) {
                    const size_t n = 2 * v_.length(v.before);
                    const int at = part(shot, count, order, n, [&](int from, int32_t* some, int number) {
                        std::copy_n(slot_[from].data(), n, buffer_[0].data());
                        split(some, number, l);
                    });
                    if (at >= 0) std::copy_n(slot_[at].data(), n, buffer_[0].data());
                }
            }
            if (v_.rotate(
                    v, [&](int k) { return digit(v.slots[k], *shot, 0); }, buffer_[0].data(), buffer_[1].data()) !=
                buffer_[0].data())
                buffer_[0].swap(buffer_[1]);
            watch_.add(2 * v_.length(v.open) * (v.turns.size() + 2));
            measure(v, buffer_[0].data(), one_threshold_.data(), one_norm_.data());
            for (int i = 0; i < count; i++)
                set_outcome(l, shot[i], drawn(one_threshold_.data(), q_, draws_[l * kShots + shot[i]]));
            if (l + 1 == p_.levels.size()) return;
            const auto order = [&](int a, int b) {
                const uint64_t x = outcome(l, a), y = outcome(l, b);
                return x < y ? -1 : static_cast<int>(x > y);
            };
            if (!std::all_of(shot + 1, shot + count, [&](int s) { return order(*shot, s) == 0; })) {
                // `split` overwrites the norms.
                double norms[kShots];
                for (int i = 0; i < count; i++) norms[shot[i]] = one_norm_[outcome(l, shot[i])];
                const auto close = [&](int from, int s) {
                    v_.close(v, slot_[from].data(), static_cast<int>(outcome(l, s)), norms[s], buffer_[0].data());
                };
                const int at = part(shot, count, order, 2 * v_.length(v.open), [&](int from, int32_t* some, int number) {
                    close(from, *some);
                    split(some, number, l + 1);
                });
                if (at >= 0) {
                    close(at, *shot);
                    continue;
                }
                one_norm_[outcome(l, *shot)] = norms[*shot];
            }
            const uint64_t m = outcome(l, *shot);
            v_.close(v, buffer_[0].data(), static_cast<int>(m), one_norm_[m], buffer_[1].data());
            buffer_[0].swap(buffer_[1]);
        }
    }

    // The number of levels that shots share from now on. A level costs its vector operations: once for each shot
    // without sharing, and about 1.5 times that for each node made with it. It depends on counts and not on time, and
    // the rows are the same.
    void choose() {
        double best = 0, cost = 0;
        size_t at = std::min(shared_, p_.levels.size());
        for (size_t l = at; l-- > 0;) {
            const double work = level_work(p_.levels[l]);
            cost += work * (1.5 * static_cast<double>(made_[l]) - static_cast<double>(visits_));
            if (cost > best) {
                best = cost;
                at = l;
            }
        }
        if (at < shared_ && at < p_.levels.size()) shared_ = at;
        reset_counts();
        window_ = std::min<uint64_t>(2 * window_, uint64_t(1) << 40);
    }

    // Writes outputs from .. from + width - 1 of the shots to rows of that width.
    void write(int first, int last, size_t from, size_t width, Out* out) {
        if constexpr (!kBits) {
            for (size_t j = 0; j < width; j++)
                for (int s = first; s < last; s++)
                    out[(s - first) * width + j] = static_cast<uint32_t>(digit(p_.outputs[from + j], s, p_.constants[from + j]));
        } else {
            uint64_t plane[8][kWords];
            for (size_t j = 0; j < width; j += 8) {
                const size_t m = std::min<size_t>(8, width - j);
                for (size_t r = 0; r < m; r++) {
                    const Slot& t = p_.outputs[from + j + r];
                    uint64_t* p = plane[r];
                    const auto add = [&](const uint64_t* a) {
                        for (int i = 0; i < kWords; i++) p[i] ^= a[i];
                    };
                    std::fill(p, p + kWords, p_.constants[from + j + r] & 1 ? ~uint64_t(0) : 0);
                    if (planes_) add(planes_ + static_cast<size_t>(t.fault) * kWords);
                    for (const auto& [c, one] : t.coins) add(&coin_[static_cast<size_t>(c) * kWords]);
                    for (const auto& [o, one] : t.outcomes) add(&outcome_[static_cast<size_t>(o) * kWords]);
                }
                // Rows of at most 8 bytes come one after the other, so that a store of 8 may reach into the rows after it.
                const size_t end = static_cast<size_t>(last - first) * width;
                for (int s = first & ~7; s < last; s += 8) {
                    uint64_t x = 0;
                    for (size_t r = 0; r < m; r++) x |= (plane[r][s >> 6] >> (s & 63) & 255) << (8 * r);
                    x = transposed8(x);
                    for (int i = std::max(0, first - s); i < 8 && s + i < last; i++) {
                        const size_t to = static_cast<size_t>(s + i - first) * width + j;
                        const uint8_t* bytes = kSpread[x >> (8 * i) & 255].data();
                        if (m == 8 || (width < 8 && to + 8 <= end)) {
                            std::memcpy(out + to, bytes, 8);
                        } else if (m >= 4) {
                            // At the end of a row, two overlapping stores
                            // write exactly its last four to seven bytes.
                            std::memcpy(out + to, bytes, 4);
                            std::memcpy(out + to + (m - 4), bytes + (m - 4), 4);
                        } else if (m >= 2) {
                            std::memcpy(out + to, bytes, 2);
                            out[to + m - 1] = bytes[m - 1];
                        } else {
                            out[to] = bytes[0];
                        }
                    }
                }
            }
        }
    }

    const Program& p_;
    const Kernels& k_;
    Watch watch_;
    Vectors v_;
    uint64_t q_;
    size_t cap_ = size_t(1) << 21, team_ = 1;
    bool tight_ = false;
    size_t kept_ = 0, spare_ = 0, saved_ = 0, used_ = 0;
    vector<vector<double>> slot_;
    vector<int32_t> later_;
    // Nodes: thresholds, norms, the states after each outcome, the vector, the state and digits it came from.
    vector<uint64_t> threshold_, key_of_, vector_at_, key_at_;
    vector<int32_t> child_, node_state_;
    vector<double> norm_, vector_;
    // States: the vector, the level and the table of its nodes.
    vector<double> state_;
    vector<uint64_t> state_at_;
    vector<int32_t> level_, first_, table_;
    Index nodes_, states_;
    int32_t root_ = -1;
    vector<uint64_t> asked_, met_;
    // Shots and new nodes since the last choice of the levels that are shared.
    uint64_t visits_ = 0, window_ = 4 * kShots;
    vector<uint64_t> made_, one_threshold_;
    vector<double> one_norm_;
    size_t shared_ = ~size_t(0), on_overflow_ = ~size_t(0);
    vector<Entry> entry_;
    vector<int32_t> start_of_, starts_, owner_;  // of each state, and of each run of entries
    Tables mode_ = Tables::off;

    // The block.
    const uint64_t* planes_ = nullptr;
    const uint32_t* digits_ = nullptr;
    vector<uint64_t> coin_, outcome_, draws_, key_, zero_;
    vector<double> buffer_[2], weight_;
};

// ---------------------------------------------------------------------- the Python class
using U64_2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U64_3 = nb::ndarray<const uint64_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
// The time that this thread has worked, or the time of day where the system does not tell.
int64_t clock_ns() {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0) return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
#endif
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

using U32_1 = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U32_3 = nb::ndarray<const uint32_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using Rows8 = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Rows32 = nb::ndarray<uint32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

class StateEngine {
public:
    StateEngine(nb::handle setup, int grid_bits, std::string_view isa, const vector<int64_t>& reference)
        : program_(checked(setup), grid_bits), kernels_(&kPlain) {
        const auto q = static_cast<int64_t>(program_.q);
        if (!reference.empty() && reference.size() != program_.constants.size())
            throw nb::value_error("MagicStateEngine: one reference value for each output");
        for (size_t j = 0; j < reference.size(); j++) {
            if (reference[j] < 0 || reference[j] >= q)
                throw nb::value_error("MagicStateEngine: a reference value is not in 0 .. q - 1");
            program_.constants[j] = static_cast<uint32_t>((program_.constants[j] + q - reference[j]) % q);
        }
        sdim_native::Isa chosen = sdim_native::best_isa();
        if (!isa.empty() && (!sdim_native::isa_from_name(isa, chosen) || !sdim_native::isa_supported(chosen)))
            throw nb::value_error("MagicStateEngine: unknown or unsupported instruction set");
#if SDIM_ST_AVX2
        if (chosen == sdim_native::Isa::avx2) kernels_ = &kAvx2;
        if (chosen == sdim_native::Isa::avx512) kernels_ = &kAvx512;
#endif
    }
    const Program& program() const { return program_; }

    // Shots first .. last - 1, counted from the start of the first block of `after`. `faults` is None, the rows of the
    // faults of these blocks, or a FaultWalk, which starts from `after` and draws them here. Returns the time in ns that
    // the threads worked, together.
    int64_t rows(U64_2 after, int64_t first, int64_t last, nb::object faults, nb::object out, size_t cache, bool tight,
                 nb::object more, int64_t threads) {
        Input in{after.data(), nullptr, nullptr};
        const sdim_faults::FaultWalk* walk = nullptr;
        if (nb::isinstance<sdim_faults::FaultWalk>(faults)) {
            walk = nb::cast<const sdim_faults::FaultWalk*>(faults);
            if (walk->dimension() != static_cast<int64_t>(program_.q) || walk->num_rows() != program_.num_rows())
                throw nb::value_error("MagicStateEngine.rows: the walk is not one of these rows");
        }
        const bool given = !faults.is_none() && !walk;
        const auto blocks = static_cast<int64_t>(after.shape(0));
        const auto R = static_cast<size_t>(program_.num_rows()), O = program_.outputs.size();
        bool ok = after.shape(1) == 4 && first >= 0 && first <= last && last <= blocks * kShots;
        const auto fits = [&](const auto& a, size_t width) {
            ok = ok && static_cast<int64_t>(a.shape(0)) == blocks && a.shape(1) == R && a.shape(2) == width;
        };
        U64_3 planes;
        U32_3 digits;
        // The arrays for the first outputs, and for the others.
        char* data[2] = {nullptr, nullptr};
        size_t width[2] = {O, 0}, unit = program_.q == 2 ? 1 : 4;
        Rows8 bytes_out[2];         // held to the end, as an array can be a copy of the one given
        Rows32 values_out[2];
        const auto target = [&](nb::handle array, int i) {
            const auto take = [&](const auto& a) {
                ok = ok && static_cast<int64_t>(a.shape(0)) == last - first;
                width[i] = a.shape(1);
                data[i] = reinterpret_cast<char*>(a.data());
            };
            if (program_.q == 2)
                take(bytes_out[i] = nb::cast<Rows8>(array, false));
            else
                take(values_out[i] = nb::cast<Rows32>(array, false));
        };
        target(out, 0);
        if (!more.is_none()) target(more, 1);
        ok = ok && width[0] + width[1] == O;
        if (program_.q == 2) {
            if (given) {
                planes = nb::cast<U64_3>(faults, false);
                fits(planes, kWords);
                in.planes = planes.data();
            }
        } else {
            if (given) {
                digits = nb::cast<U32_3>(faults, false);
                fits(digits, kShots);
                in.digits = digits.data();
            }
        }
        if (!ok) throw nb::value_error("MagicStateEngine.rows: the arrays do not fit");
        const int64_t from = first / kShots, count = last > first ? (last - 1) / kShots - from + 1 : 0;
        const int64_t team = std::clamp<int64_t>(threads, 1, std::max<int64_t>(count, 1));
        // Give a worker enough consecutive blocks to learn which
        // states recur before it returns to the pool. Keep extra tasks
        // for load balancing on long runs.
        int64_t tasks = team > 1 ? std::min(count, 4 * team) : 1;
        if (team > 1 && count >= 8 * team && !tight && program_.q == 2 && !program_.levels.empty())
            tasks = std::clamp<int64_t>(count / 32, team, tasks);
        // Only a thread with the GIL takes the lock, so a fork of the process never finds it held.
        vector<std::unique_ptr<WorkerBase>> workers(static_cast<size_t>(team));
        for (auto& w : workers) w = idle();
        std::reverse(workers.begin(), workers.end());  // the one that worked last goes first
        std::atomic<int64_t> spent{0};
        {
            nb::gil_scoped_release release;
            std::mutex pool;
            sdim_native::on_team(tasks, team, [&](int64_t i) {
                std::unique_ptr<WorkerBase> worker;
                {
                    const std::lock_guard<std::mutex> guard(pool);
                    worker = std::move(workers.back());
                    workers.pop_back();
                }
                const int64_t a = i ? (from + count * i / tasks) * kShots : first;
                const int64_t b = i + 1 < tasks ? (from + count * (i + 1) / tasks) * kShots : last;
                char* at[2];
                for (int k = 0; k < 2; k++)
                    at[k] = data[k] ? data[k] + static_cast<size_t>(a - first) * unit * width[k] : nullptr;
                const int64_t start = clock_ns();
                run(worker, walk, in, after.data(), a, b, at, width, unit, cache, tight, static_cast<size_t>(team));
                spent += clock_ns() - start;
                const std::lock_guard<std::mutex> guard(pool);
                workers.push_back(std::move(worker));  // of a size that it had
            });
        }
        // The workers of a call that threw are not used again.
        const std::lock_guard<std::mutex> lock(mutex_);
        for (auto& w : workers)
            if (w && workers_.size() < 64) workers_.push_back(std::move(w));
        return spent;
    }

    // `shots` shots from number `first` of the first block on, on this thread: (the first nd outputs, the others, the time in
    // ns). Word j of the state of block c is output 4 c + j of the SplitMix64 from `base` with the step `gamma`, as in
    // sdim.dem._block_states. The values have `item` bytes, 1, 4 (both unsigned) or 8 (int64).
    nb::object whole(uint64_t base, uint64_t gamma, int64_t first, int64_t shots, const sdim_faults::FaultWalk* walk, int64_t nd,
                     int item, size_t cache) {
        const auto O = static_cast<int64_t>(program_.outputs.size());
        if (first < 0 || first >= kShots || shots < 1 || shots > 64 * kShots - first || nd < 1 || nd >= O || (item != 1 && item != 4 && item != 8) ||
            (walk && (walk->dimension() != static_cast<int64_t>(program_.q) || walk->num_rows() != program_.num_rows())))
            throw nb::value_error("MagicStateEngine.whole: the arguments do not fit");
        if (item == 1) return whole_of<uint8_t>(base, gamma, first, shots, walk, nd, cache);
        if (item == 4) return whole_of<uint32_t>(base, gamma, first, shots, walk, nd, cache);
        return whole_of<int64_t>(base, gamma, first, shots, walk, nd, cache);
    }
    template <typename T>
    nb::object whole_of(uint64_t base, uint64_t gamma, int64_t first, int64_t count, const sdim_faults::FaultWalk* walk,
                        int64_t nd, size_t cache) {
        const int64_t began = clock_ns();       // of this thread, as in `rows`
        std::array<uint64_t, 4 * 64> states;
        for (int64_t k = 0; k < 4 * ((first + count - 1) / kShots + 1); k++) {
            uint64_t z = base + static_cast<uint64_t>(k) * gamma;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            states[static_cast<size_t>(k)] = z ^ (z >> 31);
        }
        const auto shots = static_cast<size_t>(count);
        const size_t unit = program_.q == 2 ? 1 : 4;
        const size_t width[2] = {static_cast<size_t>(nd), program_.outputs.size() - static_cast<size_t>(nd)};
        nb::object made[2];
        T* out[2];
        char* data[2];
        std::unique_ptr<char[]> buffer;         // of rows whose values have another size than the arrays
        for (int k = 0; k < 2; k++) {
            made[k] = sdim_native::numpy_output<T>(shots, width[k], false);
            out[k] = static_cast<T*>(nb::cast<nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(made[k], false).data());
            data[k] = reinterpret_cast<char*>(out[k]);
        }
        if (sizeof(T) != unit) {
            buffer.reset(new char[shots * (width[0] + width[1]) * unit]);
            data[0] = buffer.get();
            data[1] = data[0] + shots * width[0] * unit;
        }
        std::unique_ptr<WorkerBase> worker = idle();
        {
            nb::gil_scoped_release release;
            run(worker, walk, {states.data(), nullptr, nullptr}, states.data(), first, first + count, data, width, unit, cache, false);
            if (buffer)
                for (int k = 0; k < 2; k++) {
                    const size_t n = shots * width[k];
                    if (unit == 1)
                        std::copy_n(reinterpret_cast<const uint8_t*>(data[k]), n, out[k]);
                    else
                        std::transform(reinterpret_cast<const uint32_t*>(data[k]), reinterpret_cast<const uint32_t*>(data[k]) + n,
                                       out[k], [](uint32_t v) { return static_cast<T>(v); });
                }
        }
        {
            // A worker of a call that threw is not used again.
            const std::lock_guard<std::mutex> lock(mutex_);
            if (workers_.size() < 64) workers_.push_back(std::move(worker));
        }
        return nb::make_tuple(made[0], made[1], clock_ns() - began);
    }

    void run(std::unique_ptr<WorkerBase>& worker, const sdim_faults::FaultWalk* walk, Input in, const uint64_t* after,
             int64_t first, int64_t last, char* const* data, const size_t* width, size_t unit, size_t cache, bool tight,
             size_t team = 1) {
        const auto R = static_cast<size_t>(program_.num_rows());
        uint64_t state[4];
        vector<uint64_t> planes_of(walk && program_.q == 2 ? R * kWords : 0);
        vector<uint32_t> digits_of(walk && program_.q != 2 ? R * kShots : 0);
        if (!worker) worker = fresh();
        worker->limit(cache, tight, team);
        worker->watch(&stops_);
        const uint64_t before = worker->steps();
        for (int64_t s = first; s < last;) {
            const int64_t b = s / kShots, end = std::min(last, (b + 1) * kShots);
            int64_t at = b;
            if (walk) {
                if (program_.q == 2)
                    walk->block(after + 4 * b, planes_of.data(), state);
                else
                    walk->block(after + 4 * b, digits_of.data(), state);
                in = {state, planes_of.data(), digits_of.data()};
                at = 0;
            }
            const size_t row = static_cast<size_t>(s - first) * unit;
            worker->block(in, at, static_cast<int>(s - b * kShots), static_cast<int>(end - b * kShots), last - end, width[0],
                          data[0] + row * width[0], data[1] ? data[1] + row * width[1] : nullptr);
            s = end;
        }
        steps_ += worker->steps() - before;
    }

    // Drops the workers that hold more than so many numbers.
    void trim(size_t numbers) {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::erase_if(workers_, [&](const auto& w) { return w->memory() > numbers; });
    }
    uint64_t steps() const { return steps_; }
    // Ends every call of `rows` that runs, with an exception.
    void stop() { ++stops_; }

    nb::object law(U32_1 digits, U32_1 shifts) {
        if (digits.shape(0) != program_.rows.size() || shifts.shape(0) != program_.outputs.size())
            throw nb::value_error("MagicStateEngine.law: one digit for each row of faults and each output");
        double count = 1;
        for (size_t j = 0; j < program_.outputs.size(); j++) count *= static_cast<double>(program_.q);
        if (count > 1e8) throw nb::value_error("MagicStateEngine.law: too many outputs");
        vector<double> out(static_cast<size_t>(count), 0.0);
        {
            nb::gil_scoped_release release;
            const std::unique_ptr<WorkerBase> worker = fresh();
            worker->watch(&stops_);
            worker->law(digits.data(), shifts.data(), out.data());
        }
        return sdim_native::numpy_array<double>(std::move(out));
    }

private:
    static const Plan& checked(nb::handle setup) { return sdim_state::plan_of(setup); }
    std::unique_ptr<WorkerBase> fresh() const {
        if (program_.q == 2) return std::make_unique<Worker<Qubits>>(program_, *kernels_);
        return std::make_unique<Worker<Qudits>>(program_, *kernels_);
    }
    // A worker of an earlier call, or null.
    std::unique_ptr<WorkerBase> idle() {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (workers_.empty()) return nullptr;
        std::unique_ptr<WorkerBase> w = std::move(workers_.back());
        workers_.pop_back();
        return w;
    }

    Program program_;
    const Kernels* kernels_;
    std::mutex mutex_;
    vector<std::unique_ptr<WorkerBase>> workers_;
    std::atomic<uint64_t> stops_{0}, steps_{0};
};

}  // namespace

void sdim_state::register_magic_state(nb::module_& m) {
    nb::class_<StateEngine>(m, "MagicStateEngine", "Draws the shots of a MagicStateSetup.")
        .def(nb::init<nb::handle, int, std::string_view, const vector<int64_t>&>(), "setup"_a, "grid"_a = 40, "isa"_a = "",
             "reference"_a = vector<int64_t>())
        .def("rows", &StateEngine::rows, "after"_a.noconvert(), "first"_a, "last"_a, "faults"_a.none(), "out"_a, "cache"_a,
             "tight"_a, "more"_a.none() = nb::none(), "threads"_a = 1,
             "Writes shots first .. last - 1 of the blocks whose generators start from `after`: all outputs to `out`, or the "
             "first ones there and the others to `more`. Returns the time in ns that its threads worked, together.")
        .def("whole", &StateEngine::whole, "base"_a, "gamma"_a, "first"_a, "shots"_a, "walk"_a.none(), "detectors"_a, "item"_a, "cache"_a,
             "Shots of up to 64 blocks, drawn on this thread: (the first outputs, the others, the time in ns).")
        .def("trim", &StateEngine::trim, "numbers"_a, "Frees the memory of the workers that hold more than so many numbers.")
        .def("stop", &StateEngine::stop, "Ends every call of `rows` that runs on another thread, with a RuntimeError.")
        .def_prop_ro("steps", &StateEngine::steps, "The numbers that all rotations and MEASUREs of `rows` went over.")
        .def("law", &StateEngine::law, "digits"_a.noconvert(), "shifts"_a.noconvert(),
             "The law of the outputs for one set of faults, by a walk over all coins and outcomes.")
        .def_prop_ro(
            "fault_rows",
            [](const StateEngine& e) {
                const auto& r = e.program().rows;
                return sdim_native::numpy_array<int64_t>(vector<int64_t>(r.begin(), r.end()));
            },
            "The rotation of each row of faults. The rows of the outputs follow them.")
        .def(
            "fault_columns",
            [](const StateEngine& e) {
                vector<int64_t> ptr{0}, row, value;
                for (const auto& c : e.program().columns) {
                    for (const auto& [r, v] : c) {
                        row.push_back(r);
                        value.push_back(v);
                    }
                    ptr.push_back(static_cast<int64_t>(row.size()));
                }
                return nb::make_tuple(e.program().num_rows(), sdim_native::numpy_array<int64_t>(std::move(ptr)),
                                      sdim_native::numpy_array<int64_t>(std::move(row)),
                                      sdim_native::numpy_array<int64_t>(std::move(value)));
            },
            "(number of rows, ptr, row, value): the rows that each unit fault changes.");
}
