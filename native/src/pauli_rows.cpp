// Many chosen Pauli strings through a packed circuit (the words of pauli_run.cpp, see sdim/_pauli_run.py).
//
// The strings go in tiles, each through the whole circuit before the next one, so that the state of a tile
// stays in the cache.  In a tile every qudit has a row of x and a row of z next to each other, over the strings.
//
// * q = 2: a tile is 512 strings and a row one line of bits.  A one-qubit class is a linear map of x and z and
//   a phase in {0, 1, 2, 3} for each of X, Z and XZ, and is applied with masks.  A CNOT has no phase in
//   front of X^x Z^z.
// * q > 2: a row is kLane integers.  The phases are those of Weyl operators, for which H, CNOT, CZ, SWAP and
//   MUL have none.  P adds -x / 2.
#include "cpu.hpp"
#include "frame_events_shared.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_ROWS_LAMBDA __attribute__((always_inline))
#else
#define SDIM_ROWS_LAMBDA
#endif

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;

#if defined(__GNUC__) || defined(__clang__)
typedef U64 Bits __attribute__((vector_size(64)));
SDIM_FE_INLINE void fill(Bits& v, U64 word) { v = Bits{} + word; }
#else
struct Bits {
    U64 v[8];
};
#define SDIM_ROWS_OP(op)                                             \
    SDIM_FE_INLINE Bits operator op(const Bits& a, const Bits& b) {   \
        Bits r;                                                      \
        for (int j = 0; j < 8; ++j) r.v[j] = a.v[j] op b.v[j];        \
        return r;                                                    \
    }
SDIM_ROWS_OP(&)
SDIM_ROWS_OP(^)
#undef SDIM_ROWS_OP
SDIM_FE_INLINE void fill(Bits& v, U64 word) {
    for (U64& w : v.v) w = word;
}
#endif

// Room for `size` values of T at a multiple of 64 bytes.
template <class T>
class Aligned {
public:
    explicit Aligned(I64 size) : store_(new U8[static_cast<std::size_t>(size) * sizeof(T) + 64]) {
        const auto at = reinterpret_cast<std::uintptr_t>(store_.get());
        data_ = reinterpret_cast<T*>(store_.get() + (64 - at % 64) % 64);
    }
    T* data() const { return data_; }

private:
    std::unique_ptr<U8[]> store_;
    T* data_;
};

constexpr I64 kAhead = 12;                  // words between a prefetch and its use, less than PADDING
constexpr I64 kLarge = I64{1} << 19;        // bytes of a tile from which the prefetches pay

// --------------------------------------------------------------------------------------------
// q = 2

constexpr I64 kStrings = 512;

struct BitsJob {
    const U64* words;
    I64 count, n;
    const U8 *last, *table;     // table[4 c + s], the class c on s = x + 2 z
    U64 *x, *z;                 // (strings, stride) words
    U8* phase;
    I64 stride, first, end;     // the strings first .. end
    bool inverse;
};

// x' = x & xx ^ z & xz and so on, and the phase low + 2 high with low = x & lx ^ z & lz ^ x & z & lxz.
struct ClassMasks {
    U64 xx, xz, zx, zz, lx, lz, lxz, hx, hz, hxz;
};

ClassMasks class_masks(const U8* table) {
    const auto mask = [](int bit) { return U64{0} - static_cast<U64>(bit & 1); };
    const int x = table[1], z = table[2], y = table[3];
    return {mask(x),      mask(z),      mask(x >> 1), mask(z >> 1),      mask(x >> 2),
            mask(z >> 2), mask((x ^ z ^ y) >> 2), mask(x >> 3), mask(z >> 3), mask((x ^ z ^ y) >> 3)};
}

SDIM_FE_INLINE void apply_class(Bits& x, Bits& z, Bits& low, Bits& high, const ClassMasks& m) {
    Bits xx, xz, zx, zz, lx, lz, lxz, hx, hz, hxz;
    fill(xx, m.xx), fill(xz, m.xz), fill(zx, m.zx), fill(zz, m.zz);
    fill(lx, m.lx), fill(lz, m.lz), fill(lxz, m.lxz), fill(hx, m.hx), fill(hz, m.hz), fill(hxz, m.hxz);
    const Bits both = x & z;
    const Bits add = (x & lx) ^ (z & lz) ^ (both & lxz);
    high = high ^ (x & hx) ^ (z & hz) ^ (both & hxz) ^ (low & add);
    low = low ^ add;
    const Bits t = (x & xx) ^ (z & xz);
    z = (x & zx) ^ (z & zz);
    x = t;
}

// The 64 x 64 bits of rows 8 i + w for each w, transposed.
SDIM_FE_INLINE void transpose(U64* rows) {
    U64 m = 0x00000000FFFFFFFFull;
    for (int j = 32; j != 0; j >>= 1, m ^= m << j)
        for (int k = 0; k < 64; k += 2 * j)
            for (int i = k; i < k + j; ++i)
                for (int w = 0; w < 8; ++w) {
                    U64 &a = rows[8 * i + w], &b = rows[8 * (i + j) + w];
                    const U64 t = ((a >> j) ^ b) & m;
                    a ^= t << j;
                    b ^= t;
                }
}

SDIM_FE_INLINE void load_bits(const U64* from, I64 stride, I64 strings, I64 n, I64 part, U64* state) {
    alignas(64) U64 square[512];
    for (I64 w = 0; 64 * w < n; ++w) {
        for (I64 s = 0; s < kStrings; ++s) square[8 * (s & 63) + (s >> 6)] = s < strings ? from[s * stride + w] : 0;
        transpose(square);
        for (I64 i = 0; i < std::min<I64>(64, n - 64 * w); ++i)
            std::memcpy(state + 16 * (64 * w + i) + part, square + 8 * i, 64);
    }
}

SDIM_FE_INLINE void store_bits(U64* to, I64 stride, I64 strings, I64 n, I64 part, const U64* state) {
    alignas(64) U64 square[512];
    for (I64 w = 0; 64 * w < n; ++w) {
        const I64 count = std::min<I64>(64, n - 64 * w);
        for (I64 i = 0; i < count; ++i) std::memcpy(square + 8 * i, state + 16 * (64 * w + i) + part, 64);
        std::memset(square + 8 * count, 0, static_cast<std::size_t>(64 * (64 - count)));
        transpose(square);
        for (I64 s = 0; s < strings; ++s) to[s * stride + w] = square[8 * (s & 63) + (s >> 6)];
    }
}

SDIM_FE_INLINE void run_tiles(const BitsJob& J) {
    constexpr U64 kClass = 31, kQubit = (U64{1} << 27) - 1;
    ClassMasks masks[32];
    for (int c = 0; c < 32; ++c) masks[c] = class_masks(J.table + 4 * c);
    const Aligned<Bits> store(2 * J.n);
    Bits* const state = store.data();
    const bool far = 128 * J.n >= kLarge;
    for (I64 tile = J.first; tile < J.end; tile += kStrings) {
        const I64 strings = std::min(kStrings, J.end - tile);
        U64* raw = reinterpret_cast<U64*>(state);
        load_bits(J.x + tile * J.stride, J.stride, strings, J.n, 0, raw);
        load_bits(J.z + tile * J.stride, J.stride, strings, J.n, 8, raw);
        Bits low, high;
        fill(low, 0), fill(high, 0);
        const auto finish = [&]() {
            for (I64 a = 0; a < J.n; ++a)
                if (J.last[a]) apply_class(state[2 * a], state[2 * a + 1], low, high, masks[J.last[a]]);
        };
        if (J.inverse) {
            finish();
            for (I64 i = J.count - 1; i >= 0; --i) {
                const U64 w = J.words[i];
                if (far && i >= kAhead) {
                    const U64 next = J.words[i - kAhead];
                    SDIM_FE_PREFETCH(state + 2 * (next >> 10 & kQubit));
                    SDIM_FE_PREFETCH(state + 2 * (next >> 10 & kQubit) + 1);
                    SDIM_FE_PREFETCH(state + 2 * (next >> 37));
                    SDIM_FE_PREFETCH(state + 2 * (next >> 37) + 1);
                }
                Bits *const a = state + 2 * (w >> 10 & kQubit), *const b = state + 2 * (w >> 37);
                b[0] = b[0] ^ a[0];
                a[1] = a[1] ^ b[1];
                if (w & kClass) apply_class(a[0], a[1], low, high, masks[w & kClass]);
                if (w >> 5 & kClass) apply_class(b[0], b[1], low, high, masks[w >> 5 & kClass]);
            }
        } else {
            for (I64 i = 0; i < J.count; ++i) {
                const U64 w = J.words[i];
                if (far) {
                    const U64 next = J.words[i + kAhead];
                    SDIM_FE_PREFETCH(state + 2 * (next >> 10 & kQubit));
                    SDIM_FE_PREFETCH(state + 2 * (next >> 10 & kQubit) + 1);
                    SDIM_FE_PREFETCH(state + 2 * (next >> 37));
                    SDIM_FE_PREFETCH(state + 2 * (next >> 37) + 1);
                }
                Bits *const a = state + 2 * (w >> 10 & kQubit), *const b = state + 2 * (w >> 37);
                if (w & kClass) apply_class(a[0], a[1], low, high, masks[w & kClass]);
                if (w >> 5 & kClass) apply_class(b[0], b[1], low, high, masks[w >> 5 & kClass]);
                b[0] = b[0] ^ a[0];
                a[1] = a[1] ^ b[1];
            }
            finish();
        }
        store_bits(J.x + tile * J.stride, J.stride, strings, J.n, 0, raw);
        store_bits(J.z + tile * J.stride, J.stride, strings, J.n, 8, raw);
        U64 l[8], h[8];
        std::memcpy(l, &low, 64);
        std::memcpy(h, &high, 64);
        for (I64 s = 0; s < strings; ++s) {
            const U64 gain = (l[s >> 6] >> (s & 63) & 1) + 2 * (h[s >> 6] >> (s & 63) & 1);
            J.phase[tile + s] = static_cast<U8>((J.phase[tile + s] + gain) & 3);
        }
    }
}

// --------------------------------------------------------------------------------------------
// q > 2

template <class T>
struct IntsJob {
    const U64* words;
    I64 count;
    const I64* scalars;         // (scalar, inverse) by the b of a MUL
    I64 n;
    U32 q;
    T *x, *z;                   // (strings, n)
    I64* phase;
    I64 first, end;
    bool inverse;
};

template <class T>
SDIM_FE_INLINE void run_tiles(const IntsJob<T>& J) {
    constexpr I64 kLane = sizeof(T) == 4 ? 64 : 128;
    using Wide = std::conditional_t<sizeof(T) == 1, std::uint16_t, std::conditional_t<sizeof(T) == 2, U32, U64>>;
    constexpr int kBits = 8 * sizeof(T);
    const T q = static_cast<T>(J.q);
    // t mod q for t < 2 q: t - q wraps around to more than t when t < q.
    const auto reduce = [q](T t) SDIM_ROWS_LAMBDA { return std::min<T>(t, static_cast<T>(t - q)); };
    const auto add = [&](T* __restrict d, const T* __restrict s) SDIM_ROWS_LAMBDA {
        for (I64 i = 0; i < kLane; ++i) d[i] = reduce(static_cast<T>(d[i] + s[i]));
    };
    const auto subtract = [&](T* __restrict d, const T* __restrict s) SDIM_ROWS_LAMBDA {
        for (I64 i = 0; i < kLane; ++i) d[i] = reduce(static_cast<T>(d[i] + (q - s[i])));
    };
    const auto scale = [&](T* d, U32 c) SDIM_ROWS_LAMBDA {
        // From the quotient ratio d / 2^kBits, which is at most 1 too small.
        const T ratio = static_cast<T>((U64{c} << kBits) / q), by = static_cast<T>(c);
        for (I64 i = 0; i < kLane; ++i) {
            const T k = static_cast<T>(static_cast<Wide>(static_cast<Wide>(ratio) * d[i]) >> kBits);
            d[i] = reduce(static_cast<T>(static_cast<Wide>(by) * d[i] - static_cast<Wide>(k) * q));
        }
    };
    // (x, z) becomes (-z, x).
    const auto turn = [&](T* __restrict x, T* __restrict z) SDIM_ROWS_LAMBDA {
        for (I64 i = 0; i < kLane; ++i) {
            const T t = x[i];
            x[i] = reduce(static_cast<T>(q - z[i]));
            z[i] = t;
        }
    };
    const U64 half = (U64{J.q} + 1) / 2;
    const Aligned<T> store(2 * kLane * J.n), sums(2 * kLane);
    T *const state = store.data(), *const phase = sums.data(), *const halves = phase + kLane;
    const bool far = static_cast<I64>(sizeof(T)) * 2 * kLane * J.n >= kLarge;
    constexpr U64 kIndex = (U64{1} << 30) - 1;
    for (I64 tile = J.first; tile < J.end; tile += kLane) {
        const I64 strings = std::min(kLane, J.end - tile);
        std::fill_n(state, 2 * kLane * J.n, T{0});
        std::fill_n(phase, 2 * kLane, T{0});
        // Moves the strings in or out, and adds up x z mod q of each.
        const auto move = [&](bool out, U64* dots) SDIM_ROWS_LAMBDA {
            constexpr I64 kBlock = 64;
            for (I64 start = 0; start < J.n; start += kBlock)
                for (I64 s = 0; s < strings; ++s) {
                    T *const x = J.x + (tile + s) * J.n, *const z = J.z + (tile + s) * J.n;
                    for (I64 a = start; a < std::min(J.n, start + kBlock); ++a) {
                        T* const at = state + 2 * kLane * a + s;
                        if (out) {
                            x[a] = at[0];
                            z[a] = at[kLane];
                        } else {
                            at[0] = x[a];
                            at[kLane] = z[a];
                        }
                        dots[s] += U64{x[a]} * z[a] % q;
                    }
                }
        };
        U64 before[kLane] = {}, after[kLane] = {};
        move(false, before);
        for (I64 at = 0; at < J.count; ++at) {
            const I64 i = J.inverse ? J.count - 1 - at : at;
            const U64 w = J.words[i];
            if (far && (!J.inverse || i >= kAhead)) {
                const U64 next = J.words[J.inverse ? i - kAhead : i + kAhead];
                const char* x = reinterpret_cast<const char*>(state + 2 * kLane * (next >> 4 & kIndex));
                SDIM_FE_PREFETCH(x);
                SDIM_FE_PREFETCH(x + kLane * sizeof(T));
            }
            const U32 g = static_cast<U32>(w & 15);
            const U64 other = w >> 34;
            T *const x = state + 2 * kLane * (w >> 4 & kIndex), *const z = x + kLane;
            const bool minus = ((g & 1) != 0) != J.inverse;
            if (g < 2) {
                if (minus) add(phase, z);
                else subtract(phase, z);
            } else if (g < 4) {
                if (minus) subtract(phase, x);
                else add(phase, x);
            } else if (g < 6) {
                if (minus) turn(z, x);
                else turn(x, z);
            } else if (g < 8) {
                if (minus) {
                    subtract(z, x);
                    add(halves, x);
                } else {
                    add(z, x);
                    subtract(halves, x);
                }
            } else if (g < 10) {
                T *const xb = state + 2 * kLane * other, *const zb = xb + kLane;
                if (minus) {
                    subtract(xb, x);
                    add(z, zb);
                } else {
                    add(xb, x);
                    subtract(z, zb);
                }
            } else if (g < 12) {
                T *const xb = state + 2 * kLane * other, *const zb = xb + kLane;
                if (minus) {
                    subtract(z, xb);
                    subtract(zb, x);
                } else {
                    add(z, xb);
                    add(zb, x);
                }
            } else if (g == 12) {
                std::swap_ranges(x, x + 2 * kLane, state + 2 * kLane * other);
            } else {
                scale(x, static_cast<U32>(J.scalars[2 * other + (J.inverse ? 1 : 0)]));
                scale(z, static_cast<U32>(J.scalars[2 * other + (J.inverse ? 0 : 1)]));
            }
        }
        move(true, after);
        for (I64 s = 0; s < strings; ++s) {
            // kappa = Weyl phase + x z / 2.
            const U64 twice = (after[s] + (q - before[s] % q) + halves[s]) % q;
            J.phase[tile + s] = static_cast<I64>((static_cast<U64>(J.phase[tile + s]) + phase[s] + twice * half) % q);
        }
    }
}

template <class Job>
void run_plain(const Job& J) {
    run_tiles(J);
}
#ifdef SDIM_FE_X86
template <class Job>
SDIM_FE_TARGET("avx2")
void run_avx2(const Job& J) {
    run_tiles(J);
}
template <class Job>
SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl")
void run_avx512(const Job& J) {
    run_tiles(J);
}
#endif

template <class Job>
void run_job(const Job& J, const char* isa_name) {
    Isa isa;
    if (!isa_from_name(isa_name, isa) || !isa_supported(isa))
        throw std::invalid_argument("this CPU or build has no kernels for this isa");
    nb::gil_scoped_release release;
#ifdef SDIM_FE_X86
    if (isa == Isa::avx512) return run_avx512(J);
    if (isa == Isa::avx2) return run_avx2(J);
#endif
    run_plain(J);
}

template <class T, int D = 1>
using In = nb::ndarray<const T, nb::ndim<D>, nb::c_contig, nb::device::cpu>;
template <class T, int D = 1>
using InOut = nb::ndarray<T, nb::ndim<D>, nb::c_contig, nb::device::cpu>;

// Takes the strings first .. end in place through the words: bit rows x and z, and phases mod 4.
void pauli_rows_qubits(In<U64> words, I64 count, In<U8> last, In<U8> table, InOut<U64, 2> x, InOut<U64, 2> z,
                       InOut<U8> phase, I64 first, I64 end, bool inverse, const char* isa) {
    const I64 n = static_cast<I64>(last.shape(0)), strings = static_cast<I64>(phase.shape(0)), stride = (n + 63) / 64;
    if (count < 0 || count + kAhead > static_cast<I64>(words.shape(0)) || table.shape(0) != 128 || first < 0 ||
        end > strings || static_cast<I64>(x.shape(0)) != strings || static_cast<I64>(z.shape(0)) != strings ||
        static_cast<I64>(x.shape(1)) != stride || static_cast<I64>(z.shape(1)) != stride)
        throw std::invalid_argument("the arrays do not belong together");
    run_job(BitsJob{words.data(), count, n, last.data(), table.data(), x.data(), z.data(), phase.data(), stride, first,
                    end, inverse},
            isa);
}

// The same at q > 2, with x and z of shape (strings, n) and phases mod q.
template <class T>
void pauli_rows_qudits(In<U64> words, I64 count, In<I64, 2> scalars, InOut<T, 2> x, InOut<T, 2> z, InOut<I64> phase,
                       I64 q, I64 first, I64 end, bool inverse, const char* isa) {
    const I64 strings = static_cast<I64>(phase.shape(0));
    if (count < 0 || count + kAhead > static_cast<I64>(words.shape(0)) || q < 3 ||
        q >= I64{1} << (8 * sizeof(T) - 1) || scalars.shape(1) != 2 || first < 0 || end > strings ||
        static_cast<I64>(x.shape(0)) != strings || static_cast<I64>(z.shape(0)) != strings || x.shape(1) != z.shape(1))
        throw std::invalid_argument("the arrays do not belong together");
    run_job(IntsJob<T>{words.data(), count, scalars.data(), static_cast<I64>(x.shape(1)), static_cast<U32>(q),
                       x.data(), z.data(), phase.data(), first, end, inverse},
            isa);
}

}  // namespace

void bind_pauli_rows(nb::module_& m) {
    m.def("pauli_rows_qubits", &pauli_rows_qubits);
    m.def("pauli_rows_qudits", &pauli_rows_qudits<U8>);
    m.def("pauli_rows_qudits", &pauli_rows_qudits<std::uint16_t>);
    m.def("pauli_rows_qudits", &pauli_rows_qudits<U32>);
}

}  // namespace sdim_native
