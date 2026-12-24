// sdim._flip_simulator in C++: what a circuit gives once, and one pass over it.
//
// The kernels draw the same random numbers as the numba ones, in the same order, so the flips are
// the same byte for byte.  CMakeLists.txt compiles this file with -ffp-contract=off.
#include "flip_simulator.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "numpy_out.hpp"
#include "lengths.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using Ints = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Ints2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Doubles = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Words = nb::ndarray<uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using State = nb::ndarray<uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <class T>
using Matrix = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

inline uint64_t next64(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline int64_t below(uint64_t& state, int64_t n) {
    const uint64_t m = static_cast<uint64_t>(n), low = 0xFFFFFFFFULL;
    uint64_t product = (next64(state) >> 32) * m;
    if ((product & low) < m) {
        const uint64_t floor = (1ULL << 32) % m;
        while ((product & low) < floor) product = (next64(state) >> 32) * m;
    }
    return static_cast<int64_t>(product >> 32);
}

inline double unit(uint64_t& state) { return static_cast<double>(next64(state) >> 11) * (1.0 / 9007199254740992.0); }

inline int64_t skip(uint64_t& state, double probability) {
    if (probability >= 1.0) return 0;
    if (probability <= 0.0) return int64_t{1} << 62;
    return static_cast<int64_t>(std::min(std::floor(std::log1p(-unit(state)) / std::log1p(-probability)), 1e18));
}

struct Noise {
    const double* rates;
    int64_t num_rates;
    const int64_t* wires;   // two per noise gate
    const int64_t* which;
    const int64_t* span;    // two per noise gate
    const double* shares;
    const int64_t* values;  // four per table row
};

inline void draw_fault(uint64_t& state, int64_t q, bool two, int64_t start, int64_t stop, const Noise& noise,
                       int64_t* out) {
    if (start == stop) {
        if (q == 2) {
            const int64_t code = 1 + below(state, two ? 15 : 3);
            for (int j = 0; j < 4; ++j) out[j] = (code >> j) & 1;
            return;
        }
        const int size = two ? 4 : 2;
        std::fill(out, out + 4, 0);
        for (;;) {
            bool some = false;
            for (int j = 0; j < size; ++j) {
                out[j] = below(state, q);
                some = some || out[j] != 0;
            }
            if (some) return;
        }
    }
    int64_t row = start;
    if (stop - start > 1) {
        const double u = unit(state);
        while (row < stop - 1 && u >= noise.shares[row]) ++row;
    }
    for (int j = 0; j < 4; ++j) {
        const int64_t v = noise.values[4 * row + j];
        out[j] = v < 0 ? 1 + below(state, q - 1) : v;
    }
}

struct Pass {
    int64_t n;  // gates
    const int64_t *gate, *qa, *qb, *scalar;
    Noise noise;
    uint64_t state;
    int64_t shots;
    bool randomize;
};

// The noise gates of one probability are one long row of trials, shots to a gate.
struct Skips {
    std::vector<int64_t> left;
    Skips(Pass& p) : left(static_cast<size_t>(p.noise.num_rates)) {
        for (int64_t k = 0; k < p.noise.num_rates; ++k) left[k] = skip(p.state, p.noise.rates[k]);
    }
    template <class Apply>
    void gate(Pass& p, int64_t q, bool two, int64_t at, Apply apply) {
        const int64_t rate = p.noise.which[at];
        int64_t s = left[rate];
        int64_t powers[4];
        while (s < p.shots) {
            draw_fault(p.state, q, two, p.noise.span[2 * at], p.noise.span[2 * at + 1], p.noise, powers);
            for (int k = 0; k < (two ? 2 : 1); ++k) apply(p.noise.wires[2 * at + k], s, powers[2 * k], powers[2 * k + 1]);
            s += 1 + skip(p.state, p.noise.rates[rate]);
        }
        left[rate] = s - p.shots;
    }
};

void run_bits(Pass& p, uint64_t* x, uint64_t* z, int64_t words, uint64_t* flips) {
    Skips skips(p);
    int64_t record = 0, noise = 0;
    for (int64_t i = 0; i < p.n; ++i) {
        const int64_t g = p.gate[i];
        if (g == 17 || g == 18) {
            skips.gate(p, 2, g == 18, noise++, [&](int64_t a, int64_t s, int64_t vx, int64_t vz) {
                const uint64_t bit = 1ULL << (s & 63);
                if (vx) x[a * words + (s >> 6)] ^= bit;
                if (vz) z[a * words + (s >> 6)] ^= bit;
            });
            continue;
        }
        uint64_t *xa = x + p.qa[i] * words, *za = z + p.qa[i] * words;
        uint64_t *xb = xa, *zb = za;
        if (g >= 9 && g <= 13) {
            xb = x + p.qb[i] * words;
            zb = z + p.qb[i] * words;
        }
        if (g <= 6) {
            for (int64_t w = 0; w < words; ++w) std::swap(xa[w], za[w]);
        } else if (g <= 8) {
            for (int64_t w = 0; w < words; ++w) za[w] ^= xa[w];
        } else if (g <= 10) {
            for (int64_t w = 0; w < words; ++w) {
                xb[w] ^= xa[w];
                za[w] ^= zb[w];
            }
        } else if (g <= 12) {
            for (int64_t w = 0; w < words; ++w) {
                za[w] ^= xb[w];
                zb[w] ^= xa[w];
            }
        } else if (g == 13) {
            for (int64_t w = 0; w < words; ++w) {
                std::swap(xa[w], xb[w]);
                std::swap(za[w], zb[w]);
            }
        } else if (g == 14 || g == 15) {
            uint64_t* out = flips + record * words;
            std::copy_n(g == 14 ? xa : za, words, out);
            if (p.randomize) {
                uint64_t* other = g == 14 ? za : xa;
                for (int64_t w = 0; w < words; ++w) other[w] ^= next64(p.state);
            }
            ++record;
        } else if (g == 16) {
            std::fill_n(xa, words, 0);
            if (p.randomize)
                for (int64_t w = 0; w < words; ++w) za[w] = next64(p.state);
        }
    }
}

// Two-plane rows at q = 3: words [0, words) mark the ones, [words, 2 words) the twos.
inline void add3(uint64_t* t, const uint64_t* f, int64_t words, bool negate) {
    const uint64_t* one = f + (negate ? words : 0);
    const uint64_t* two = f + (negate ? 0 : words);
    for (int64_t w = 0; w < words; ++w) {
        const uint64_t a0 = t[w], a1 = t[w + words], b0 = one[w], b1 = two[w];
        const uint64_t na = ~(a0 | a1), nb_ = ~(b0 | b1);
        t[w] = (a0 & nb_) | (b0 & na) | (a1 & b1);
        t[w + words] = (a1 & nb_) | (b1 & na) | (a0 & b0);
    }
}

inline void negate3(uint64_t* t, int64_t words) {
    for (int64_t w = 0; w < words; ++w) std::swap(t[w], t[w + words]);
}

inline void trits(uint64_t& state, uint64_t& low, uint64_t& high) {
    low = high = 0;
    uint64_t open = ~0ULL;
    while (open) {
        const uint64_t r0 = next64(state), r1 = next64(state);
        const uint64_t take = open & ~(r0 & r1);
        low |= take & r0;
        high |= take & r1;
        open &= ~take;
    }
}

inline void add_at3(uint64_t* row, int64_t words, int64_t s, int64_t value) {
    if (!value) return;
    const int64_t w = s >> 6;
    const uint64_t bit = 1ULL << (s & 63);
    const int64_t power = (((row[w] & bit) ? 1 : (row[w + words] & bit) ? 2 : 0) + value) % 3;
    row[w] = (row[w] & ~bit) | (power == 1 ? bit : 0);
    row[w + words] = (row[w + words] & ~bit) | (power == 2 ? bit : 0);
}

void run_trits(Pass& p, uint64_t* x, uint64_t* z, int64_t width, uint64_t* flips) {
    const int64_t words = width / 2;
    Skips skips(p);
    int64_t record = 0, noise = 0;
    for (int64_t i = 0; i < p.n; ++i) {
        const int64_t g = p.gate[i];
        if (g == 17 || g == 18) {
            skips.gate(p, 3, g == 18, noise++, [&](int64_t a, int64_t s, int64_t vx, int64_t vz) {
                add_at3(x + a * width, words, s, vx);
                add_at3(z + a * width, words, s, vz);
            });
            continue;
        }
        uint64_t *xa = x + p.qa[i] * width, *za = z + p.qa[i] * width;
        uint64_t *xb = xa, *zb = za;
        if (g >= 9 && g <= 13) {
            xb = x + p.qb[i] * width;
            zb = z + p.qb[i] * width;
        }
        if (g <= 6) {
            for (int64_t w = 0; w < width; ++w) std::swap(xa[w], za[w]);
            negate3(g == 5 ? xa : za, words);
        } else if (g <= 8) {
            add3(za, xa, words, g == 8);
        } else if (g == 22) {
            if (p.scalar[i] % 3 == 2) {
                negate3(xa, words);
                negate3(za, words);
            }
        } else if (g <= 10) {
            add3(xb, xa, words, g == 10);
            add3(za, zb, words, g == 9);
        } else if (g <= 12) {
            add3(za, xb, words, g == 12);
            add3(zb, xa, words, g == 12);
        } else if (g == 13) {
            for (int64_t w = 0; w < width; ++w) {
                std::swap(xa[w], xb[w]);
                std::swap(za[w], zb[w]);
            }
        } else if (g == 14 || g == 15) {
            std::copy_n(g == 14 ? xa : za, width, flips + record * width);
            if (p.randomize) {
                uint64_t* other = g == 14 ? za : xa;
                for (int64_t w = 0; w < words; ++w) {
                    uint64_t b0, b1;
                    trits(p.state, b0, b1);
                    const uint64_t a0 = other[w], a1 = other[w + words];
                    const uint64_t na = ~(a0 | a1), nb_ = ~(b0 | b1);
                    other[w] = (a0 & nb_) | (b0 & na) | (a1 & b1);
                    other[w + words] = (a1 & nb_) | (b1 & na) | (a0 & b0);
                }
            }
            ++record;
        } else if (g == 16) {
            std::fill_n(xa, width, 0);
            if (p.randomize)
                for (int64_t w = 0; w < words; ++w) trits(p.state, za[w], za[w + words]);
        }
    }
}

template <class T>
void run_mod(Pass& p, int64_t q, T* x, T* z, int64_t width, T* flips) {
    Skips skips(p);
    int64_t record = 0, noise = 0;
    const uint64_t m = static_cast<uint64_t>(q);
    const auto add = [m](T a, T b) {
        const uint64_t s = static_cast<uint64_t>(a) + b;
        return static_cast<T>(s >= m ? s - m : s);
    };
    const auto neg = [m](T a) { return static_cast<T>(a ? m - a : 0); };
    for (int64_t i = 0; i < p.n; ++i) {
        const int64_t g = p.gate[i];
        if (g == 17 || g == 18) {
            skips.gate(p, q, g == 18, noise++, [&](int64_t a, int64_t s, int64_t vx, int64_t vz) {
                x[a * width + s] = add(x[a * width + s], static_cast<T>(vx));
                z[a * width + s] = add(z[a * width + s], static_cast<T>(vz));
            });
            continue;
        }
        T *xa = x + p.qa[i] * width, *za = z + p.qa[i] * width;
        T *xb = xa, *zb = za;
        if (g >= 9 && g <= 13) {
            xb = x + p.qb[i] * width;
            zb = z + p.qb[i] * width;
        }
        if (g <= 6) {
            for (int64_t s = 0; s < width; ++s) {
                const T u = xa[s], v = za[s];
                xa[s] = g == 5 ? neg(v) : v;
                za[s] = g == 5 ? u : neg(u);
            }
        } else if (g <= 8) {
            if (g == 7)
                for (int64_t s = 0; s < width; ++s) za[s] = add(za[s], xa[s]);
            else
                for (int64_t s = 0; s < width; ++s) za[s] = add(za[s], neg(xa[s]));
        } else if (g == 22) {
            const uint64_t c = static_cast<uint64_t>(p.scalar[i]);
            int64_t u = q, v = p.scalar[i], x0 = 0, x1 = 1;
            while (v) {
                const int64_t quotient = u / v;
                u -= quotient * v;
                std::swap(u, v);
                x0 -= quotient * x1;
                std::swap(x0, x1);
            }
            const uint64_t inverse = static_cast<uint64_t>(x0 < 0 ? x0 + q : x0);
            for (int64_t s = 0; s < width; ++s) {
                xa[s] = static_cast<T>(xa[s] * c % m);
                za[s] = static_cast<T>(za[s] * inverse % m);
            }
        } else if (g <= 10) {
            for (int64_t s = 0; s < width; ++s) {
                xb[s] = add(xb[s], g == 9 ? xa[s] : neg(xa[s]));
                za[s] = add(za[s], g == 9 ? neg(zb[s]) : zb[s]);
            }
        } else if (g <= 12) {
            for (int64_t s = 0; s < width; ++s) {
                za[s] = add(za[s], g == 11 ? xb[s] : neg(xb[s]));
                zb[s] = add(zb[s], g == 11 ? xa[s] : neg(xa[s]));
            }
        } else if (g == 13) {
            for (int64_t s = 0; s < width; ++s) {
                std::swap(xa[s], xb[s]);
                std::swap(za[s], zb[s]);
            }
        } else if (g == 14 || g == 15) {
            for (int64_t s = 0; s < width; ++s) {
                flips[record * width + s] = g == 14 ? xa[s] : za[s];
                if (p.randomize) {
                    T* other = g == 14 ? za : xa;
                    other[s] = add(other[s], static_cast<T>(below(p.state, q)));
                }
            }
            ++record;
        } else if (g == 16) {
            for (int64_t s = 0; s < width; ++s) {
                xa[s] = 0;
                if (p.randomize) za[s] = static_cast<T>(below(p.state, q));
            }
        }
    }
}

// total[target] += coefficient * records[record] for each row (target, record, coefficient).
void add_up(int64_t q, const int64_t* rows, int64_t count, const uint64_t* records, uint64_t* total, int64_t width) {
    for (int64_t i = 0; i < count; ++i) {
        uint64_t* t = total + rows[3 * i] * width;
        const uint64_t* r = records + rows[3 * i + 1] * width;
        const int64_t value = rows[3 * i + 2];
        if (!value) continue;
        if (q == 2)
            for (int64_t w = 0; w < width; ++w) t[w] ^= r[w];
        else
            add3(t, r, width / 2, value == 2);
    }
}

template <class T>
void add_up_mod(int64_t q, const int64_t* rows, int64_t count, const T* records, T* total, int64_t width) {
    const uint64_t m = static_cast<uint64_t>(q);
    for (int64_t i = 0; i < count; ++i) {
        T* t = total + rows[3 * i] * width;
        const T* r = records + rows[3 * i + 1] * width;
        const uint64_t value = static_cast<uint64_t>(rows[3 * i + 2]);
        for (int64_t w = 0; w < width; ++w) t[w] = static_cast<T>((t[w] + value * r[w]) % m);
    }
}

Pass make_pass(uint64_t state, int64_t shots, bool randomize, const Ints& gate, const Ints& qa, const Ints& qb,
               const Ints& scalar, const Doubles& rates, const Ints2& wires, const Ints& which, const Ints2& span,
               const Doubles& shares, const Ints2& values) {
    require(len_of(qa) == len_of(gate), "flip_run: qa has the wrong length");
    require(len_of(qb) == len_of(gate), "flip_run: qb has the wrong length");
    require(len_of(scalar) == len_of(gate), "flip_run: scalar has the wrong length");
    require(len_of(wires) == len_of(which) && wires.shape(1) == 2, "flip_run: wires has the wrong shape");
    require(len_of(span) == len_of(which) && span.shape(1) == 2, "flip_run: span has the wrong shape");
    require(len_of(values) == len_of(shares) && values.shape(1) == 4, "flip_run: values has the wrong shape");
    return Pass{static_cast<int64_t>(gate.shape(0)), gate.data(), qa.data(), qb.data(), scalar.data(),
                Noise{rates.data(), static_cast<int64_t>(rates.shape(0)), wires.data(), which.data(), span.data(),
                      shares.data(), values.data()},
                state, shots, randomize};
}

// One pass of the gates, then the sums of the records it made: q = 2 and 3.
void flip_run_bits(int64_t q, State state, int64_t shots, bool randomize, Ints gate, Ints qa, Ints qb, Ints scalar,
                   Words x, Words z, Words flips, Doubles rates, Ints2 wires, Ints which, Ints2 span, Doubles shares,
                   Ints2 values, Ints2 rows, Words total) {
    require(len_of(state) >= 1, "flip_run: state has the wrong length");
    require(x.shape(0) == z.shape(0) && x.shape(1) == z.shape(1), "flip_run: z has the wrong shape");
    require(flips.shape(1) == x.shape(1), "flip_run: flips has the wrong shape");
    require(total.shape(1) == x.shape(1), "flip_run: total has the wrong shape");
    require(rows.shape(1) == 3, "flip_run: rows has the wrong shape");
    Pass p = make_pass(state.data()[0], shots, randomize, gate, qa, qb, scalar, rates, wires, which, span, shares,
                       values);
    const int64_t width = static_cast<int64_t>(x.shape(1));
    uint64_t *xs = x.data(), *zs = z.data(), *fs = flips.data(), *ts = total.data();
    const int64_t* r = rows.data();
    const int64_t count = static_cast<int64_t>(rows.shape(0));
    {
        nb::gil_scoped_release release;
        if (q == 2)
            run_bits(p, xs, zs, width, fs);
        else
            run_trits(p, xs, zs, width, fs);
        add_up(q, r, count, fs, ts, width);
    }
    state.data()[0] = p.state;
}

template <class T>
void flip_run_mod(int64_t q, State state, int64_t shots, bool randomize, Ints gate, Ints qa, Ints qb, Ints scalar,
                  Matrix<T> x, Matrix<T> z, Matrix<T> flips, Doubles rates, Ints2 wires, Ints which, Ints2 span,
                  Doubles shares, Ints2 values, Ints2 rows, Matrix<T> total) {
    require(len_of(state) >= 1, "flip_run: state has the wrong length");
    require(x.shape(0) == z.shape(0) && x.shape(1) == z.shape(1), "flip_run: z has the wrong shape");
    require(flips.shape(1) == x.shape(1), "flip_run: flips has the wrong shape");
    require(total.shape(1) == x.shape(1), "flip_run: total has the wrong shape");
    require(rows.shape(1) == 3, "flip_run: rows has the wrong shape");
    Pass p = make_pass(state.data()[0], shots, randomize, gate, qa, qb, scalar, rates, wires, which, span, shares,
                       values);
    const int64_t width = static_cast<int64_t>(x.shape(1));
    T *xs = x.data(), *zs = z.data(), *fs = flips.data(), *ts = total.data();
    const int64_t* r = rows.data();
    const int64_t count = static_cast<int64_t>(rows.shape(0));
    {
        nb::gil_scoped_release release;
        run_mod<T>(p, q, xs, zs, width, fs);
        add_up_mod<T>(q, r, count, fs, ts, width);
    }
    state.data()[0] = p.state;
}

// Uniform powers for every instance of every row, as _fill of sdim._flip_simulator draws them.
void flip_fill(int64_t q, State state, Words out) {
    require(len_of(state) >= 1, "flip_fill: state has the wrong length");
    uint64_t s = state.data()[0];
    uint64_t* data = out.data();
    const int64_t rows = static_cast<int64_t>(out.shape(0)), width = static_cast<int64_t>(out.shape(1));
    for (int64_t a = 0; a < rows; ++a, data += width) {
        if (q == 2)
            for (int64_t w = 0; w < width; ++w) data[w] = next64(s);
        else
            for (int64_t w = 0; w < width / 2; ++w) trits(s, data[w], data[w + width / 2]);
    }
    state.data()[0] = s;
}

// The qudits of the gates counted from 0 in place.  Returns (-1, 0), or the first bad gate and
// 0 (qa outside), 1 (qb outside) or 2 (the same qudit twice).
nb::tuple flip_check_qudits(int64_t n, Ints gate,
                            nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> qa,
                            nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> qb) {
    int64_t *a = qa.data(), *b = qb.data();
    const int64_t count = static_cast<int64_t>(gate.shape(0));
    require(len_of(qa) == count, "flip_check_qudits: qa has the wrong length");
    require(len_of(qb) == count, "flip_check_qudits: qb has the wrong length");
    for (int64_t i = 0; i < count; ++i) {
        const int64_t g = gate.data()[i];
        if ((g < 5 || g > 16) && g != 22) continue;
        if (a[i] < -n || a[i] >= n) return nb::make_tuple(i, 0);
        if (a[i] < 0) a[i] += n;
        if (g >= 9 && g <= 13) {
            if (b[i] < -n || b[i] >= n) return nb::make_tuple(i, 1);
            if (b[i] < 0) b[i] += n;
            if (a[i] == b[i]) return nb::make_tuple(i, 2);
        }
    }
    return nb::make_tuple(-1, 0);
}

// Numbers the params dicts of the noise gates: equal numbers for the same arity, keys and values
// (floats by their bits, strings by their text, other values by identity).  Returns (number of each
// gate, position of the first gate with each number).
nb::tuple flip_number_noise(nb::list params, Ints two) {
    std::unordered_map<std::string, int64_t> number;
    std::vector<int64_t> which, first;
    const Py_ssize_t count = PyList_GET_SIZE(params.ptr());
    which.reserve(static_cast<size_t>(count));
    require(len_of(two) == count, "flip_number_noise: two has the wrong length");
    std::string key;
    const auto bytes = [&key](const void* data, size_t size) { key.append(static_cast<const char*>(data), size); };
    PyObject* previous = nullptr;
    bool previous_two = false;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* entry = PyList_GET_ITEM(params.ptr(), i);
        const bool pair = two.data()[i] != 0;
        if (entry == previous && pair == previous_two) {
            which.push_back(which.back());
            continue;
        }
        key.assign(1, pair ? '2' : '1');
        PyObject *name, *value;
        Py_ssize_t at = 0;
        if (!PyDict_Check(entry)) bytes(&entry, sizeof entry);
        else
            while (PyDict_Next(entry, &at, &name, &value)) {
                bytes(&name, sizeof name);
                if (PyFloat_CheckExact(value)) {
                    const double x = PyFloat_AS_DOUBLE(value);
                    key.push_back('f');
                    bytes(&x, sizeof x);
                } else if (PyUnicode_CheckExact(value)) {
                    Py_ssize_t size = 0;
                    const char* text = PyUnicode_AsUTF8AndSize(value, &size);
                    if (text == nullptr) throw nb::python_error();
                    key.push_back('s');
                    bytes(&size, sizeof size);
                    bytes(text, static_cast<size_t>(size));
                } else {
                    key.push_back('o');
                    bytes(&value, sizeof value);
                }
            }
        const auto [found, added] = number.try_emplace(key, static_cast<int64_t>(first.size()));
        if (added) first.push_back(i);
        which.push_back(found->second);
        previous = entry;
        previous_two = pair;
    }
    return nb::make_tuple(numpy_array<int64_t>(std::move(which)), numpy_array<int64_t>(std::move(first)));
}

// The terms of "rec[-1] - 2*rec[3]" appended as (index, coefficient mod q); false for any other text.
bool parse_sum(std::string_view text, int64_t q, std::vector<std::pair<int64_t, int64_t>>& out) {
    size_t i = 0;
    const auto space = [&] {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) ++i;
    };
    const auto number = [&](int64_t& value) {
        const size_t start = i;
        value = 0;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9' && i - start < 17) value = 10 * value + (text[i++] - '0');
        return i > start && !(i < text.size() && text[i] >= '0' && text[i] <= '9');
    };
    bool first = true;
    for (;;) {
        space();
        if (i == text.size()) return !first;
        bool negative = false;
        if (text[i] == '-' || (!first && text[i] == '+')) {
            negative = text[i++] == '-';
            space();
        } else if (!first) {
            return false;
        }
        int64_t coefficient = 1, index = 0;
        if (i < text.size() && text[i] >= '0' && text[i] <= '9') {
            if (!number(coefficient)) return false;
            space();
            if (i == text.size() || text[i++] != '*') return false;
            space();
        }
        if (text.substr(i, 4) != "rec[") return false;
        i += 4;
        space();
        const bool back = i < text.size() && text[i] == '-';
        if (back) ++i;
        if (!number(index)) return false;
        space();
        if (i == text.size() || text[i++] != ']') return false;
        coefficient %= q;
        out.emplace_back(back ? -index : index, negative ? (q - coefficient) % q : coefficient);
        first = false;
    }
}

// What _sums of sdim._flip_simulator returns, without its two counts: (rows, which records are
// absolute), or None unless every expression is a plain sum.  params and gate at the annotations,
// records[i] is the number of measurements before annotation i.
nb::object flip_sums(nb::list params, Ints gate, Ints records, int64_t q) {
    const Py_ssize_t count = PyList_GET_SIZE(params.ptr());
    require(len_of(gate) == count, "flip_sums: gate has the wrong length");
    require(len_of(records) == count, "flip_sums: records has the wrong length");
    int64_t detectors = 0;
    for (Py_ssize_t i = 0; i < count; ++i) detectors += gate.data()[i] == 19;
    int64_t detector = 0, observable = 0;
    std::vector<int64_t> rows;
    std::vector<uint8_t> absolute;
    std::vector<std::pair<int64_t, int64_t>> terms;
    nb::str key("expr");
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* entry = PyList_GET_ITEM(params.ptr(), i);
        if (!PyDict_Check(entry)) return nb::none();
        PyObject* expression = PyDict_GetItemWithError(entry, key.ptr());
        if (expression == nullptr || !PyUnicode_CheckExact(expression)) {
            PyErr_Clear();
            return nb::none();
        }
        Py_ssize_t size = 0;
        const char* text = PyUnicode_AsUTF8AndSize(expression, &size);
        if (text == nullptr) {
            PyErr_Clear();
            return nb::none();
        }
        terms.clear();
        if (!parse_sum(std::string_view(text, static_cast<size_t>(size)), q, terms)) return nb::none();
        const int64_t target = gate.data()[i] == 20 ? detectors + observable++ : detector++;
        for (const auto& [index, coefficient] : terms) {
            rows.push_back(target);
            rows.push_back(index >= 0 ? index : records.data()[i] + index);
            rows.push_back(coefficient);
            absolute.push_back(index >= 0);
        }
    }
    const size_t length = absolute.size();
    return nb::make_tuple(numpy_array<int64_t>(std::move(rows)).attr("reshape")(length, 3),
                          numpy_array<uint8_t>(std::move(absolute)).attr("astype")("bool"));
}

}  // namespace

void bind_flip_simulator(nb::module_& m) {
    m.def("flip_run_bits", &flip_run_bits);
    m.def("flip_run_mod", &flip_run_mod<uint8_t>);
    m.def("flip_run_mod", &flip_run_mod<uint16_t>);
    m.def("flip_run_mod", &flip_run_mod<uint32_t>);
    m.def("flip_fill", &flip_fill);
    m.def("flip_check_qudits", &flip_check_qudits, "n"_a, "gate"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert());
    m.def("flip_number_noise", &flip_number_noise);
    m.def("flip_sums", &flip_sums);
}

}  // namespace sdim_native
