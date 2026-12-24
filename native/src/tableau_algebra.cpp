// Products of Pauli strings chosen by the bits of others, transposes of bit matrices, and the elimination that
// turns a list of stabilizers into a tableau (see sdim/_clifford_tableau.py).
//
// * Products (q = 2): the images of 4 or 8 generators at a time go into a table of all their products, and each
//   string takes one entry for each group.  X^a Z^b X^c Z^d = (-1)^(b c) X^(a + c) Z^(b + d), so the sign of a
//   string is the parity of b & c over all words and entries, which the words collect with XOR.
// * Elimination: a string goes through the steps of all those before it, and then gives a step that turns what is
//   left of it into Z_i.  A step is a few vectors over the qudits.  The tableau is the generators taken back
//   through the steps.  No phases are needed here, because the caller chooses them.
#include "cpu.hpp"
#include "frame_events_shared.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;

SDIM_FE_INLINE U64 bit(const U64* row, I64 a) { return row[a >> 6] >> (a & 63) & 1; }
SDIM_FE_INLINE void flip(U64* row, I64 a, U64 value) { row[a >> 6] ^= value << (a & 63); }
SDIM_FE_INLINE U64 parity(U64 word) { return static_cast<U64>(std::popcount(word) & 1); }

// ---------------------------------------------------------------------------------------------- products

struct ProductsJob {
    const U64 *mx, *mz;         // which generators, for each string
    I64 strings;
    const U64 *gx, *gz;         // 2 n generators, X_0 .. X_n-1 and then Z_0 .. Z_n-1
    const U8* gphase;
    I64 n, stride;
    U64 *x, *z;                 // out
    U8* phase;                  // in and out, mod 4

    SDIM_FE_INLINE void run() const {
        // Tiles of strings whose output stays in the cache.
        const I64 tile = std::max<I64>(1024, (I64{1} << 20) / (16 * std::max<I64>(stride, 1)));
        for (I64 first = 0; first < strings; first += tile) {
            ProductsJob part = *this;
            part.mx += first * stride;
            part.mz += first * stride;
            part.x += first * stride;
            part.z += first * stride;
            part.phase += first;
            part.strings = std::min(tile, strings - first);
            part.run_tile();
        }
    }

    SDIM_FE_INLINE void run_tile() const {
        const int width = strings >= 700 ? 8 : 4, entries = 1 << width;
        std::vector<U64> table(static_cast<std::size_t>(2 * entries * stride));
        std::vector<U8> phases(static_cast<std::size_t>(entries));
        std::fill(x, x + strings * stride, 0);
        std::fill(z, z + strings * stride, 0);
        for (I64 half = 0; half < 2; ++half) {
            const U64* const chosen = half ? mz : mx;
            for (I64 first = 0; first < n; first += width) {
                const I64 rows = std::min<I64>(width, n - first);
                fill(table.data(), phases.data(), half * n + first, rows);
                const I64 word = first >> 6, shift = first & 63;
                for (I64 s = 0; s < strings; ++s) {
                    const U64 e = chosen[s * stride + word] >> shift & static_cast<U64>(entries - 1);
                    if (!e) continue;
                    const U64 *const tx = table.data() + 2 * e * stride, *const tz = tx + stride;
                    U64 *const ox = x + s * stride, *const oz = z + s * stride;
                    U64 sign = 0;
                    for (I64 w = 0; w < stride; ++w) {
                        sign ^= oz[w] & tx[w];
                        ox[w] ^= tx[w];
                        oz[w] ^= tz[w];
                    }
                    phase[s] = static_cast<U8>((phase[s] + phases[e] + 2 * parity(sign)) & 3);
                }
            }
        }
    }

    // Entry e is the product of the generators in the bits of e, the lowest on the left.
    SDIM_FE_INLINE void fill(U64* table, U8* phases, I64 generator, I64 rows) const {
        std::fill(table, table + 2 * stride, 0);
        phases[0] = 0;
        for (I64 r = 0; r < rows; ++r) {
            const U64 *const rx = gx + (generator + r) * stride, *const rz = gz + (generator + r) * stride;
            for (I64 e = 0; e < I64{1} << r; ++e) {
                const U64 *const ax = table + 2 * e * stride, *const az = ax + stride;
                U64 *const bx = table + 2 * (e + (I64{1} << r)) * stride, *const bz = bx + stride;
                U64 sign = 0;
                for (I64 w = 0; w < stride; ++w) {
                    sign ^= az[w] & rx[w];
                    bx[w] = ax[w] ^ rx[w];
                    bz[w] = az[w] ^ rz[w];
                }
                phases[e + (I64{1} << r)] =
                    static_cast<U8>((phases[e] + gphase[generator + r] + 2 * parity(sign)) & 3);
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------- elimination

// Rows of bits.  The vectors of a step cover the words from that of qudit i on, those before i are zero there.
class BitSteps {
public:
    using Cell = U64;

    BitSteps(I64 n, I64) : n_(n), words_((n + 63) / 64), vectors_(static_cast<std::size_t>(4 * n * words_)) {}

    I64 stride() const { return words_; }
    I64 count() const { return static_cast<I64>(pivot_.size()); }

    SDIM_FE_INLINE void identity(U64* row, I64 a) const { flip(row, a, 1); }

    // Takes a row through the steps first .. end.  Returns the step it does not commute with, or -1.
    SDIM_FE_INLINE I64 forward(U64* x, U64* z, I64 first, I64 end) const {
        for (I64 i = first; i < end; ++i) {
            const U64 *const h = vector(i, 0), *const shear = vector(i, 1), *const cnot = vector(i, 2);
            for (I64 w = i >> 6; w < words_; ++w) {
                const U64 swapped = (x[w] ^ z[w]) & h[w];
                x[w] ^= swapped;
                z[w] ^= swapped ^ (x[w] & shear[w]);
            }
            exchange(x, z, i);
            const U64 all = U64{0} - bit(x, i);
            U64 sum = 0;
            for (I64 w = i >> 6; w < words_; ++w) {
                x[w] ^= all & cnot[w];
                sum ^= z[w] & cnot[w];
            }
            flip(z, i, parity(sum));
            hadamard(x, z, i);
            if (bit(x, i)) return i;
            clear(z, i);
        }
        return -1;
    }

    // Makes the next step from a row that went through the others.  Returns false if nothing is left of it.
    SDIM_FE_INLINE bool append(U64* x, U64* z) {
        const I64 i = count(), low = i >> 6;
        if (i == n_) return false;
        U64 *const h = vector(i, 0), *const shear = vector(i, 1), *const cnot = vector(i, 2), *const powers = vector(i, 3);
        I64 pivot = -1;
        for (I64 w = low; w < words_; ++w) {
            const U64 from = w == low ? ~U64{0} << (i & 63) : ~U64{0};
            h[w] = z[w] & ~x[w] & from;
            shear[w] = z[w] & x[w] & from;
            cnot[w] = (x[w] | z[w]) & from;
            if (pivot < 0 && cnot[w]) pivot = 64 * w + std::countr_zero(cnot[w]);
        }
        if (pivot < 0) return false;
        // Swapping i and the pivot leaves X on i, and nothing on the pivot if i had nothing.
        const U64 here = bit(cnot, i);
        if (!here) flip(cnot, pivot, 1);
        else flip(cnot, i, 1);
        std::copy(z, z + low + 1, powers);
        powers[low] &= (U64{1} << (i & 63)) - 1;
        pivot_.push_back(pivot);
        return true;
    }

    // Takes a row back through the steps first .. end, the last one first.
    SDIM_FE_INLINE void backward(U64* x, U64* z, I64 first, I64 end) const {
        for (I64 i = end; i-- > first;) {
            const U64 *const h = vector(i, 0), *const shear = vector(i, 1), *const cnot = vector(i, 2),
                             *const powers = vector(i, 3);
            clear(z, i);
            U64 sum = 0;
            for (I64 w = 0; w <= i >> 6; ++w) sum ^= x[w] & powers[w];
            flip(x, i, parity(sum));
            hadamard(x, z, i);
            const U64 all = U64{0} - bit(x, i);
            sum = 0;
            for (I64 w = i >> 6; w < words_; ++w) {
                x[w] ^= all & cnot[w];
                sum ^= z[w] & cnot[w];
            }
            flip(z, i, parity(sum));
            exchange(x, z, i);
            for (I64 w = i >> 6; w < words_; ++w) {
                z[w] ^= x[w] & shear[w];
                const U64 swapped = (x[w] ^ z[w]) & h[w];
                x[w] ^= swapped;
                z[w] ^= swapped;
            }
        }
    }

private:
    SDIM_FE_INLINE const U64* vector(I64 i, int k) const { return vectors_.data() + (4 * i + k) * words_; }
    SDIM_FE_INLINE U64* vector(I64 i, int k) { return vectors_.data() + (4 * i + k) * words_; }

    SDIM_FE_INLINE void exchange(U64* x, U64* z, I64 i) const {
        const I64 p = pivot_[static_cast<std::size_t>(i)];
        if (p == i) return;
        for (U64* row : {x, z}) {
            const U64 differ = bit(row, i) ^ bit(row, p);
            flip(row, i, differ);
            flip(row, p, differ);
        }
    }
    SDIM_FE_INLINE void hadamard(U64* x, U64* z, I64 i) const {
        const U64 differ = bit(x, i) ^ bit(z, i);
        flip(x, i, differ);
        flip(z, i, differ);
    }
    SDIM_FE_INLINE void clear(U64* z, I64 i) const {
        if (!bit(z, i)) return;
        const U64* const powers = vector(i, 3);
        for (I64 w = 0; w <= i >> 6; ++w) z[w] ^= powers[w];
    }

    I64 n_, words_;
    std::vector<U64> vectors_;
    std::vector<I64> pivot_;
};

// Rows of residues mod an odd prime q < 2^31.  A product with a fixed factor k takes floor(k 2^s / q) (Shoup),
// s = 16 at q < 2^15 and 32 above, and is right up to one q.
template <class T>
class ResidueSteps {
public:
    using Cell = T;
    using Wide = std::conditional_t<sizeof(T) == 2, U32, U64>;
    static constexpr int kShift = 8 * sizeof(T);

    ResidueSteps(I64 n, I64 q)
        : n_(n), q_(static_cast<Wide>(q)), vectors_(static_cast<std::size_t>(7 * n * n)) {}

    I64 stride() const { return n_; }
    I64 count() const { return static_cast<I64>(pivot_.size()); }

    SDIM_FE_INLINE void identity(T* row, I64 a) const { row[a] = 1; }

    SDIM_FE_INLINE I64 forward(T* x, T* z, I64 first, I64 end) const {
        for (I64 i = first; i < end; ++i) {
            const T *const h = vector(i, 0), *const shear = vector(i, 1), *const cnot = vector(i, 3);
            for (I64 t = i; t < n_; ++t) {
                const T a = x[t], b = z[t], turned = b ? static_cast<T>(q_ - b) : T{0};
                x[t] = h[t] ? turned : a;
                z[t] = h[t] ? a : b;
            }
            add_scaled(z, x, shear, i, n_, false);
            exchange(x, z, i);
            const auto [to, back] = scale_[static_cast<std::size_t>(i)];
            x[i] = times(x[i], to);
            z[i] = times(z[i], back);
            add_multiple(x, cnot, x[i], i + 1, n_);
            const T sum = dot(z, cnot, i + 1, n_);
            const T left = subtract(z[i], sum), right = x[i];
            if (left) return i;         // x_i = -z_i
            x[i] = 0;
            z[i] = right;
            add_multiple(z, vector(i, 5), negative(right), 0, i);
        }
        return -1;
    }

    SDIM_FE_INLINE bool append(T* x, T* z) {
        const I64 i = count();
        if (i == n_) return false;
        T *const h = vector(i, 0), *const shear = vector(i, 1), *const cnot = vector(i, 3), *const powers = vector(i, 5);
        I64 pivot = -1;
        for (I64 t = i; t < n_; ++t) {
            h[t] = x[t] == 0 && z[t] != 0;
            if (h[t]) std::swap(x[t], z[t]), x[t] = negative(x[t]);
            shear[t] = x[t] && z[t] ? negative(times(z[t], inverse(x[t]))) : T{0};
            if (pivot < 0 && x[t]) pivot = t;
        }
        if (pivot < 0) return false;
        std::swap(x[i], x[pivot]);
        const T to = inverse(x[i]);
        scale_.emplace_back(to, x[i]);
        for (I64 t = i + 1; t < n_; ++t) cnot[t] = negative(x[t]);
        cnot[i] = 0;
        std::copy(z, z + i, powers);
        for (int k : {1, 3, 5}) {
            const T* const from = vector(i, k);
            T* const ratio = vector(i, k + 1);
            for (I64 t = 0; t < n_; ++t) ratio[t] = shoup(from[t]);
        }
        pivot_.push_back(pivot);
        return true;
    }

    SDIM_FE_INLINE void backward(T* x, T* z, I64 first, I64 end) const {
        for (I64 i = end; i-- > first;) {
            const T *const h = vector(i, 0), *const cnot = vector(i, 3), *const powers = vector(i, 5);
            add_multiple(z, powers, z[i], 0, i);
            const T turned = subtract(x[i], dot(x, powers, 0, i));
            // H_INV takes x, z to z, -x.
            x[i] = z[i];
            z[i] = negative(turned);
            z[i] = add(z[i], dot(z, cnot, i + 1, n_));
            add_multiple(x, cnot, negative(x[i]), i + 1, n_);
            const auto [to, back] = scale_[static_cast<std::size_t>(i)];
            x[i] = times(x[i], back);
            z[i] = times(z[i], to);
            exchange(x, z, i);
            add_scaled(z, x, vector(i, 1), i, n_, true);
            for (I64 t = i; t < n_; ++t) {
                const T a = x[t], b = z[t], other = a ? static_cast<T>(q_ - a) : T{0};
                x[t] = h[t] ? b : a;
                z[t] = h[t] ? other : b;
            }
        }
    }

private:
    // h, and the factors of P, CNOT and the last CNOT, each followed by their ratios.
    SDIM_FE_INLINE const T* vector(I64 i, int k) const { return vectors_.data() + (7 * i + k) * n_; }
    SDIM_FE_INLINE T* vector(I64 i, int k) { return vectors_.data() + (7 * i + k) * n_; }

    SDIM_FE_INLINE T reduced(Wide a) const { return static_cast<T>(a >= q_ ? a - q_ : a); }
    SDIM_FE_INLINE T add(T a, T b) const { return reduced(Wide{a} + b); }
    SDIM_FE_INLINE T subtract(T a, T b) const { return reduced(Wide{a} + (q_ - b)); }
    SDIM_FE_INLINE T negative(T a) const { return a ? static_cast<T>(q_ - a) : T{0}; }
    SDIM_FE_INLINE T times(T a, T b) const { return static_cast<T>(static_cast<U64>(a) * b % q_); }
    SDIM_FE_INLINE T shoup(T k) const { return static_cast<T>((static_cast<U64>(k) << kShift) / q_); }
    SDIM_FE_INLINE Wide lazy(T a, T k, T ratio) const {
        return Wide{a} * k - (Wide{a} * ratio >> kShift) * q_;      // in [0, 2 q)
    }

    T inverse(T a) const {
        I64 r0 = static_cast<I64>(q_), r1 = a, s0 = 0, s1 = 1;
        while (r1) {
            const I64 quotient = r0 / r1;
            r0 = std::exchange(r1, r0 - quotient * r1);
            s0 = std::exchange(s1, s0 - quotient * s1);
        }
        return static_cast<T>(s0 < 0 ? s0 + static_cast<I64>(q_) : s0);
    }

    // to += from * factors, or -= with `minus`, where the ratios follow the factors.
    SDIM_FE_INLINE void add_scaled(T* to, const T* from, const T* factors, I64 first, I64 end, bool minus) const {
        const T* const ratios = factors + n_;
        const Wide q = q_;
        for (I64 t = first; t < end; ++t) {
            const Wide product = reduced(lazy(from[t], factors[t], ratios[t]));
            to[t] = reduced(minus ? to[t] + (q - product) : to[t] + product);
        }
    }
    // to += c factors.
    SDIM_FE_INLINE void add_multiple(T* to, const T* factors, T c, I64 first, I64 end) const {
        if (!c || first >= end) return;
        const T ratio = shoup(c);
        for (I64 t = first; t < end; ++t) to[t] = add(to[t], reduced(lazy(factors[t], c, ratio)));
    }
    SDIM_FE_INLINE T dot(const T* a, const T* factors, I64 first, I64 end) const {
        const T* const ratios = factors + n_;
        U64 sum = 0;
        for (I64 t = first; t < end; ++t) sum += lazy(a[t], factors[t], ratios[t]);
        return static_cast<T>(sum % q_);
    }
    SDIM_FE_INLINE void exchange(T* x, T* z, I64 i) const {
        const I64 p = pivot_[static_cast<std::size_t>(i)];
        std::swap(x[i], x[p]);
        std::swap(z[i], z[p]);
    }

    I64 n_;
    Wide q_;
    std::vector<T> vectors_;
    std::vector<I64> pivot_;
    std::vector<std::pair<T, T>> scale_;
};

template <class Steps>
struct StabilizersJob {
    using Cell = typename Steps::Cell;
    I64 n, q, strings;
    Cell *x, *z;                // the strings, which change
    I64* kept;                  // the strings that gave a step
    Cell *tx, *tz;              // out: 2 n rows of zeros
    I64 *found, *clash;
    static constexpr I64 kRows = 64;

    SDIM_FE_INLINE void run() const {
        Steps steps(n, q);
        const I64 stride = steps.stride();
        *found = 0;
        *clash = -1;
        // Blocks of steps that stay in the cache, each for many rows.
        const I64 block = std::max<I64>(8, (I64{1} << 17) / (static_cast<I64>(4 * sizeof(Cell)) * std::max<I64>(stride, 1)));
        for (I64 first = 0; first < strings; first += kRows) {
            const I64 end = std::min(strings, first + kRows), before = steps.count();
            for (I64 i = 0; i < before; i += block)
                for (I64 k = first; k < end; ++k)
                    if (steps.forward(x + k * stride, z + k * stride, i, std::min(before, i + block)) >= 0) {
                        *clash = k;
                        return;
                    }
            for (I64 k = first; k < end; ++k) {
                if (steps.forward(x + k * stride, z + k * stride, before, steps.count()) >= 0) {
                    *clash = k;
                    return;
                }
                if (steps.append(x + k * stride, z + k * stride)) kept[(*found)++] = k;
            }
        }
        for (I64 r = 0; r < 2 * n; ++r) steps.identity((r < n ? tx : tz) + r * stride, r % n);
        for (I64 end = steps.count(); end > 0; end -= block)
            for (I64 r = 0; r < 2 * n; ++r)
                steps.backward(tx + r * stride, tz + r * stride, std::max<I64>(0, end - block), end);
    }
};

template <class Job>
void run_plain(const Job& job) {
    job.run();
}
#ifdef SDIM_FE_X86
template <class Job>
SDIM_FE_TARGET("avx2")
void run_avx2(const Job& job) {
    job.run();
}
template <class Job>
SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl")
void run_avx512(const Job& job) {
    job.run();
}
#endif

template <class Job>
void run_job(const Job& job, const char* isa_name) {
    Isa isa;
    if (!isa_from_name(isa_name, isa) || !isa_supported(isa))
        throw std::invalid_argument("this CPU or build has no kernels for this isa");
    nb::gil_scoped_release release;
#ifdef SDIM_FE_X86
    if (isa == Isa::avx512) return run_avx512(job);
    if (isa == Isa::avx2) return run_avx2(job);
#endif
    run_plain(job);
}

template <class T, int D = 1>
using In = nb::ndarray<const T, nb::ndim<D>, nb::c_contig, nb::device::cpu>;
template <class T, int D = 1>
using InOut = nb::ndarray<T, nb::ndim<D>, nb::c_contig, nb::device::cpu>;

template <class Array>
bool has_shape(const Array& array, I64 rows, I64 columns) {
    return static_cast<I64>(array.shape(0)) == rows && static_cast<I64>(array.shape(1)) == columns;
}

// The products of the generators in the bits of each string, times zeta^phase.
void pauli_products_qubits(In<U64, 2> mx, In<U64, 2> mz, In<U64, 2> gx, In<U64, 2> gz, In<U8> gphase, I64 n,
                           InOut<U64, 2> x, InOut<U64, 2> z, InOut<U8> phase, const char* isa) {
    const I64 strings = static_cast<I64>(mx.shape(0)), stride = (n + 63) / 64;
    if (n < 0 || !has_shape(mx, strings, stride) || !has_shape(mz, strings, stride) || !has_shape(gx, 2 * n, stride) ||
        !has_shape(gz, 2 * n, stride) || static_cast<I64>(gphase.shape(0)) != 2 * n || !has_shape(x, strings, stride) ||
        !has_shape(z, strings, stride) || static_cast<I64>(phase.shape(0)) != strings)
        throw std::invalid_argument("the arrays do not belong together");
    run_job(ProductsJob{mx.data(), mz.data(), strings, gx.data(), gz.data(), gphase.data(), n, stride, x.data(),
                        z.data(), phase.data()},
            isa);
}

// The transpose of n rows of n bits.
void transpose(const U64* in, U64* out, I64 n) {
    const I64 stride = (n + 63) / 64;
    for (I64 i = 0; i < stride; ++i) {
        for (I64 j = 0; j < stride; ++j) {
            U64 block[64];
            for (I64 r = 0; r < 64; ++r) block[r] = 64 * i + r < n ? in[(64 * i + r) * stride + j] : 0;
            U64 mask = 0x00000000FFFFFFFF;
            for (int half = 32; half; half >>= 1, mask ^= mask << half) {
                for (int r = 0; r < 64; r = ((r | half) + 1) & ~half) {
                    const U64 differ = (block[r] >> half ^ block[r | half]) & mask;
                    block[r] ^= differ << half;
                    block[r | half] ^= differ;
                }
            }
            for (I64 r = 0; r < 64 && 64 * j + r < n; ++r) out[(64 * j + r) * stride + i] = block[r];
        }
    }
}

// A whole tableau at q = 2: bits of shape (2, 2 n, stride), first x and then z, of the images of X_0 .. X_n-1 and
// Z_0 .. Z_n-1, and their 2 n phases mod 4.
struct TableauShape {
    I64 n, stride, rows;

    template <class Bits_, class Phases>
    void check(const Bits_& bits, const Phases& phases) const {
        if (bits.shape(0) != 2 || static_cast<I64>(bits.shape(1)) != rows ||
            static_cast<I64>(bits.shape(2)) != stride || static_cast<I64>(phases.shape(0)) != rows)
            throw std::invalid_argument("the arrays do not belong together");
    }
};

TableauShape shape_of(I64 n) {
    if (n < 0) throw std::invalid_argument("n must not be negative");
    return {n, (n + 63) / 64, 2 * n};
}

// The operation a and then b.
void tableau_then(In<U64, 3> a, In<U8> a_phase, In<U64, 3> b, In<U8> b_phase, I64 n, InOut<U64, 3> out,
                  InOut<U8> out_phase, const char* isa) {
    const TableauShape shape = shape_of(n);
    shape.check(a, a_phase);
    shape.check(b, b_phase);
    shape.check(out, out_phase);
    const I64 z = shape.rows * shape.stride;
    std::copy(a_phase.data(), a_phase.data() + shape.rows, out_phase.data());
    run_job(ProductsJob{a.data(), a.data() + z, shape.rows, b.data(), b.data() + z, b_phase.data(), n, shape.stride,
                        out.data(), out.data() + z, out_phase.data()},
            isa);
}

void tableau_inverse(In<U64, 3> a, In<U8> a_phase, I64 n, InOut<U64, 3> out, InOut<U8> out_phase, const char* isa) {
    const TableauShape shape = shape_of(n);
    shape.check(a, a_phase);
    shape.check(out, out_phase);
    const I64 z = shape.rows * shape.stride, half = n * shape.stride;
    // [[A, B], [C, D]] becomes [[D^T, B^T], [C^T, A^T]].
    transpose(a.data() + z + half, out.data(), n);
    transpose(a.data() + z, out.data() + z, n);
    transpose(a.data() + half, out.data() + half, n);
    transpose(a.data(), out.data() + z + half, n);
    // a takes each of these to its generator, up to the phase that it needs.
    std::vector<U64> scratch(static_cast<std::size_t>(2 * z));
    U8* const phase = out_phase.data();
    std::fill(phase, phase + shape.rows, U8{0});
    run_job(ProductsJob{out.data(), out.data() + z, shape.rows, a.data(), a.data() + z, a_phase.data(), n, shape.stride,
                        scratch.data(), scratch.data() + z, phase},
            isa);
    for (I64 r = 0; r < shape.rows; ++r) phase[r] = static_cast<U8>(-phase[r] & 3);
}

// The tableau of n independent stabilizers of n qubits, or false if they are not that.
bool tableau_from_stabilizers(In<U64, 2> x, In<U64, 2> z, In<I64> phase, I64 n, InOut<U64, 3> out, InOut<U8> out_phase,
                              const char* isa) {
    const TableauShape shape = shape_of(n);
    const I64 stride = shape.stride, size = n * stride, half = shape.rows * stride;
    shape.check(out, out_phase);
    if (!has_shape(x, n, stride) || !has_shape(z, n, stride) || static_cast<I64>(phase.shape(0)) != n)
        throw std::invalid_argument("the arrays do not belong together");
    const auto letters = [&](const U64* a, const U64* b) {
        int count = 0;
        for (I64 w = 0; w < stride; ++w) count += std::popcount(a[w] & b[w]);
        return count & 3;
    };
    for (I64 k = 0; k < n; ++k)
        if ((phase.data()[k] - letters(x.data() + k * stride, z.data() + k * stride)) & 1) return false;
    std::vector<U64> copies(static_cast<std::size_t>(2 * size));
    std::copy(x.data(), x.data() + size, copies.data());
    std::copy(z.data(), z.data() + size, copies.data() + size);
    std::vector<I64> kept(static_cast<std::size_t>(n));
    U64 *const tx = out.data(), *const tz = tx + half;
    std::fill(tx, tx + 2 * half, U64{0});
    I64 found = 0, clash = -1;
    run_job(StabilizersJob<BitSteps>{n, 2, n, copies.data(), copies.data() + size, kept.data(), tx, tz, &found, &clash},
            isa);
    if (clash >= 0 || found < n) return false;
    for (I64 r = 0; r < shape.rows; ++r)
        out_phase.data()[r] = static_cast<U8>(r < n ? letters(tx + r * stride, tz + r * stride) : phase.data()[r - n] & 3);
    return true;
}

// (independent strings, first string that does not commute with one before it or -1).  Writes the labels of a
// tableau whose Z_k are the independent strings to tx and tz.  A string that is not independent ends in z as
// its powers of the independent ones.
template <class Steps>
nb::tuple stabilizer_tableau(InOut<typename Steps::Cell, 2> x, InOut<typename Steps::Cell, 2> z, InOut<I64> kept,
                             InOut<typename Steps::Cell, 2> tx, InOut<typename Steps::Cell, 2> tz, I64 n, I64 q,
                             const char* isa) {
    using Cell = typename Steps::Cell;
    const I64 strings = static_cast<I64>(x.shape(0)), stride = sizeof(Cell) == 8 ? (n + 63) / 64 : n;
    const bool fits = sizeof(Cell) == 8 ? q == 2 : q > 2 && q < I64{1} << (8 * sizeof(Cell) - 1);
    if (n < 0 || !fits || !has_shape(x, strings, stride) || !has_shape(z, strings, stride) ||
        static_cast<I64>(kept.shape(0)) != n || !has_shape(tx, 2 * n, stride) || !has_shape(tz, 2 * n, stride))
        throw std::invalid_argument("the arrays do not belong together");
    std::fill(tx.data(), tx.data() + 2 * n * stride, Cell{0});
    std::fill(tz.data(), tz.data() + 2 * n * stride, Cell{0});
    I64 found = 0, clash = -1;
    run_job(StabilizersJob<Steps>{n, q, strings, x.data(), z.data(), kept.data(), tx.data(), tz.data(), &found, &clash},
            isa);
    return nb::make_tuple(found, clash);
}

}  // namespace

void bind_tableau_algebra(nb::module_& m) {
    m.def("pauli_products_qubits", &pauli_products_qubits);
    m.def("tableau_then", &tableau_then);
    m.def("tableau_inverse", &tableau_inverse);
    m.def("tableau_from_stabilizers", &tableau_from_stabilizers);
    m.def("stabilizer_tableau", &stabilizer_tableau<BitSteps>);
    m.def("stabilizer_tableau", &stabilizer_tableau<ResidueSteps<std::uint16_t>>);
    m.def("stabilizer_tableau", &stabilizer_tableau<ResidueSteps<U32>>);
}

}  // namespace sdim_native
