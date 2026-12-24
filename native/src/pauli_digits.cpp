// Many Pauli strings through a circuit at q > 3, with one integer for each x and z.  The results are those of
// pauli_rows.cpp, which takes the same words.
//
// A tile is kLane strings, one line or a few.  It goes through the whole circuit before the next one.  A qudit has a row of x and a row
// of z over the strings of the tile, as whole lines of 64 bytes.  The strings come and go in squares of as many
// strings and qudits as a line has integers.
//
// Phases are those of Weyl operators here, for which H, CNOT, CZ, SWAP and MUL have none, and P adds -x / 2.  The
// exponent of zeta in front of X^x Z^z needs x z / 2 of each qudit besides, which a tile adds up once at each end.
#include "cpu.hpp"
#include "frame_events_shared.hpp"
#include "pauli_lines.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using U16 = std::uint16_t;
using U32 = std::uint32_t;

constexpr I64 kAhead = 12;                  // words between a prefetch and its use
constexpr I64 kLarge = I64{1} << 18;        // bytes of a tile from which the prefetches pay

template <class T>
struct Job {
    const U64* words;
    I64 count;
    const I64* scalars;         // (scalar, inverse) by the b of a MUL
    I64 n;
    U32 q;
    T *x, *z;                   // (strings, n)
    I64 *phase, *letters;       // letters: the phases of the Weyl operators, or null
    I64 first, end;
    bool inverse;
    int start;
};

// Integer j of line k <-> integer k of line j, for as many lines as a line has integers.
template <class T>
SDIM_FE_INLINE void turn_lines(Bits* v) {
    constexpr int kWord = 8 / sizeof(T);        // integers in 64 bits
    Bits low;
    if constexpr (sizeof(T) == 1) {
        fill(low, 0x00FF00FF00FF00FFull);
        for (int k = 0; k < 64; k += 2) trade<8>(v[k], v[k + 1], low);
    }
    if constexpr (sizeof(T) <= 2) {
        constexpr int kApart = kWord / 4;
        fill(low, 0x0000FFFF0000FFFFull);
        for (int k = 0; k < 8 * kWord; ++k)
            if (!(k & kApart)) trade<16>(v[k], v[k + kApart], low);
    }
    constexpr int kApart = kWord / 2;
    fill(low, 0x00000000FFFFFFFFull);
    for (int k = 0; k < 8 * kWord; ++k)
        if (!(k & kApart)) trade<32>(v[k], v[k + kApart], low);
    for (int i = 0; i < kWord; ++i) {
        Bits u[8];
        for (int k = 0; k < 8; ++k) u[k] = v[i + kWord * k];
        turn_words(u);
        for (int k = 0; k < 8; ++k) v[i + kWord * k] = u[k];
    }
}

// step(from, s) for the squares at the integers `from` of the rows s, kLine rows at a time and kRun squares along them.
// So few rows are read at once that the processor sees what comes next.
template <I64 kLine, class Step>
SDIM_FE_INLINE void for_squares(I64 n, I64 rows, const Step& step) {
    constexpr I64 kRun = 16;
    for (I64 block = 0; block < n; block += kRun * kLine)
        for (I64 s = 0; s < rows; s += kLine)
            for (I64 from = block; from < std::min(n, block + kRun * kLine); from += kLine) step(from, s);
}

// Moves `strings` rows of n integers to the state, where integer a of string s is state[2 kLane a + s], or back.
// What the last lines of the state have besides is 0.
template <class T, I64 kLane>
SDIM_FE_INLINE void move_in(const T* rows, I64 n, I64 strings, T* state) {
    constexpr I64 kLine = 64 / sizeof(T);
    Bits v[kLine];
    for_squares<kLine>(n, kLane, [&](I64 from, I64 s) SDIM_TILES_LAMBDA {
            const I64 count = std::min(kLine, n - from);
            if (count < kLine || s + kLine > strings) std::memset(v, 0, sizeof(v));
            for (I64 i = 0; i < std::min(kLine, strings - s); ++i) {
                const T* const at = rows + (s + i) * n + from;
                SDIM_TILES_SOON(at + kLine);
                if (count == kLine) std::memcpy(v + i, at, 64);
                else std::memcpy(v + i, at, static_cast<std::size_t>(count) * sizeof(T));
            }
            turn_lines<T>(v);
            for (I64 a = 0; a < count; ++a) std::memcpy(state + 2 * kLane * (from + a) + s, v + a, 64);
        });
}

template <class T, I64 kLane>
SDIM_FE_INLINE void move_out(T* rows, I64 n, I64 strings, const T* state) {
    constexpr I64 kLine = 64 / sizeof(T);
    Bits v[kLine];
    for_squares<kLine>(n, strings, [&](I64 from, I64 s) SDIM_TILES_LAMBDA {
            const I64 count = std::min(kLine, n - from);
            if (count < kLine) std::memset(v, 0, sizeof(v));
            for (I64 a = 0; a < count; ++a) std::memcpy(v + a, state + 2 * kLane * (from + a) + s, 64);
            turn_lines<T>(v);
            for (I64 i = 0; i < std::min(kLine, strings - s); ++i) {
                T* const at = rows + (s + i) * n + from;
                SDIM_TILES_SOON(at + kLine);
                if (count == kLine) std::memcpy(at, v + i, 64);
                else std::memcpy(at, v + i, static_cast<std::size_t>(count) * sizeof(T));
            }
        });
}

// The sum of x z mod q over the qudits, for each of the first `strings`.
template <class T, class Wide, I64 kLane>
SDIM_FE_INLINE void add_products(const T* state, I64 n, I64 strings, U32 q, U64* sums) {
    // Four products fit a Wide.  Those of 32-bit integers go to the sums in two halves.
    alignas(64) Wide some[kLane];
    alignas(64) U64 low[kLane] = {}, high[kLane] = {};
    const auto four = [&](I64 a, I64 count) SDIM_TILES_LAMBDA {
        for (I64 s = 0; s < kLane; ++s) some[s] = 0;
        for (I64 k = a; k < a + count; ++k) {
            const T *const x = state + 2 * kLane * k, *const z = x + kLane;
            for (I64 s = 0; s < kLane; ++s) some[s] = static_cast<Wide>(some[s] + static_cast<Wide>(x[s]) * z[s]);
        }
    };
    if constexpr (sizeof(T) == 1) {
        // 2^15 times four products of 7 bits fit 32 bits.
        alignas(64) U32 more[kLane];
        for (I64 from = 0; from < n; from += I64{1} << 17) {
            const I64 end = std::min(n, from + (I64{1} << 17));
            for (I64 s = 0; s < kLane; ++s) more[s] = 0;
            for (I64 a = from; a < end; a += 4) {
                four(a, std::min<I64>(4, end - a));
                for (I64 s = 0; s < kLane; ++s) more[s] += some[s];
            }
            for (I64 s = 0; s < kLane; ++s) low[s] += more[s];
        }
    } else {
        for (I64 a = 0; a < n; a += 4) {
            four(a, std::min<I64>(4, n - a));
            for (I64 s = 0; s < kLane; ++s) low[s] += some[s] & 0xFFFFFFFFull;
            if constexpr (sizeof(T) == 4)
                for (I64 s = 0; s < kLane; ++s) high[s] += some[s] >> 32;
        }
    }
    const U64 carry = sizeof(T) == 4 ? (U64{1} << 32) % q : 0;
    for (I64 s = 0; s < strings; ++s) {
        sums[s] = low[s] % q;
        if constexpr (sizeof(T) == 4) sums[s] = (sums[s] + high[s] % q * carry) % q;
    }
}

// The strings first .. end of the job.
template <class T, I64 kLane>
SDIM_FE_INLINE void run_part(const Job<T>& J, I64 first, I64 end) {
    using Wide = std::conditional_t<sizeof(T) == 1, U16, std::conditional_t<sizeof(T) == 2, U32, U64>>;
    constexpr int kBits = 8 * sizeof(T);
    const T q = static_cast<T>(J.q);
    // t mod q for t < 2 q: t - q wraps around to more than t when t < q.
    const auto reduce = [q](T t) SDIM_TILES_LAMBDA { return std::min<T>(t, static_cast<T>(t - q)); };
    const auto add = [&](T* __restrict d, const T* __restrict s) SDIM_TILES_LAMBDA {
        for (I64 i = 0; i < kLane; ++i) d[i] = reduce(static_cast<T>(d[i] + s[i]));
    };
    const auto subtract = [&](T* __restrict d, const T* __restrict s) SDIM_TILES_LAMBDA {
        for (I64 i = 0; i < kLane; ++i) d[i] = reduce(static_cast<T>(d[i] + (q - s[i])));
    };
    const auto scale = [&](T* d, U32 c) SDIM_TILES_LAMBDA {
        // From the quotient ratio d / 2^kBits, which is at most 1 too small.
        const T ratio = static_cast<T>((U64{c} << kBits) / q), by = static_cast<T>(c);
        for (I64 i = 0; i < kLane; ++i) {
            const T k = static_cast<T>(static_cast<Wide>(static_cast<Wide>(ratio) * d[i]) >> kBits);
            d[i] = reduce(static_cast<T>(static_cast<Wide>(by) * d[i] - static_cast<Wide>(k) * q));
        }
    };
    // (x, z) becomes (-z, x).
    const auto turn = [&](T* __restrict x, T* __restrict z) SDIM_TILES_LAMBDA {
        for (I64 i = 0; i < kLane; ++i) {
            const T t = x[i];
            x[i] = reduce(static_cast<T>(q - z[i]));
            z[i] = t;
        }
    };
    constexpr I64 kLines = 2 * kLane * static_cast<I64>(sizeof(T)) / 64;      // of a qudit
    constexpr U64 kIndex = (U64{1} << 30) - 1;
    const U64 half = (U64{J.q} + 1) / 2;
    const Lines store(kLines * J.n), sums(kLines);
    T *const state = reinterpret_cast<T*>(store.data()), *const phase = reinterpret_cast<T*>(sums.data()),
             *const halves = phase + kLane;
    const bool far = 64 * kLines * J.n >= kLarge;
    for (I64 tile = first; tile < end; tile += kLane) {
        const I64 strings = std::min(kLane, end - tile);
        U64 before[kLane] = {}, after[kLane];
        std::memset(phase, 0, static_cast<std::size_t>(64 * kLines));
        if (J.start == kGiven) {
            move_in<T, kLane>(J.x + tile * J.n, J.n, strings, state);
            move_in<T, kLane>(J.z + tile * J.n, J.n, strings, state + kLane);
            add_products<T, Wide, kLane>(state, J.n, strings, J.q, before);
        } else {
            std::memset(state, 0, static_cast<std::size_t>(64 * kLines * J.n));
            for (I64 s = 0; s < strings; ++s) state[2 * kLane * (tile + s) + (J.start == kUnitZ ? kLane : 0) + s] = 1;
        }
        for (I64 at = 0; at < J.count; ++at) {
            const I64 i = J.inverse ? J.count - 1 - at : at;
            const U64 w = J.words[i];
            if (far && (!J.inverse || i >= kAhead)) {
                const U64 next = J.words[J.inverse ? i - kAhead : i + kAhead];
                const T *const a = state + 2 * kLane * (next >> 4 & kIndex), *const b = state + 2 * kLane * (next >> 34);
                for (I64 k = 0; k < 2 * kLane; k += 64 / static_cast<I64>(sizeof(T))) {
                    SDIM_FE_PREFETCH(a + k);
                    if ((next & 15) - 8 < 5) SDIM_FE_PREFETCH(b + k);
                }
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
        add_products<T, Wide, kLane>(state, J.n, strings, J.q, after);
        move_out<T, kLane>(J.x + tile * J.n, J.n, strings, state);
        move_out<T, kLane>(J.z + tile * J.n, J.n, strings, state + kLane);
        for (I64 s = 0; s < strings; ++s) {
            // kappa = Weyl phase + x z / 2.
            const U64 twice = (q - before[s]) + halves[s];
            const U64 old = (J.start == kGiven ? static_cast<U64>(J.phase[tile + s]) : 0) + phase[s];
            J.phase[tile + s] = static_cast<I64>((old + (twice + after[s]) % q * half) % q);
            if (J.letters) J.letters[tile + s] = static_cast<I64>((old + twice % q * half) % q);
        }
    }
}

// Most strings in tiles of several lines, which share the reading of the words, and the last few in tiles of one line.
template <class T>
SDIM_FE_INLINE void run_tiles(const Job<T>& J) {
    constexpr I64 kLine = 64 / sizeof(T), kMany = sizeof(T) == 1 ? 2 * kLine : 4 * kLine;
    const I64 left = (J.end - J.first) % kMany, middle = J.end - (left <= 2 * kLine ? left : 0);
    if (middle > J.first) run_part<T, kMany>(J, J.first, middle);
    if (J.end > middle) run_part<T, kLine>(J, middle, J.end);
}

template <class T>
void run_plain(const Job<T>& J) {
    run_tiles(J);
}
#ifdef SDIM_FE_X86
template <class T>
SDIM_FE_TARGET("avx2")
void run_avx2(const Job<T>& J) {
    run_tiles(J);
}
template <class T>
SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl")
void run_avx512(const Job<T>& J) {
    run_tiles(J);
}
#endif

template <class T, int D = 1>
using In = nb::ndarray<const T, nb::ndim<D>, nb::c_contig, nb::device::cpu>;
template <class T, int D = 1>
using InOut = nb::ndarray<T, nb::ndim<D>, nb::c_contig, nb::device::cpu>;

// Takes the strings first .. end in place through the words of pauli_run.cpp, with x and z of shape (strings, n) and
// phases mod q.  With start 1 or 2 string k is X_k or Z_k, and x, z and phase are only written.
// letters gets the phases of the Weyl operators, unless it is empty.
template <class T>
void pauli_tiles_digits(In<U64> words, I64 count, In<I64, 2> scalars, InOut<T, 2> x, InOut<T, 2> z, InOut<I64> phase,
                        I64 q, I64 first, I64 end, bool inverse, int start, const char* isa_name,
                        InOut<I64> letters) {
    const I64 n = static_cast<I64>(x.shape(1));
    if (count < 0 || count + kPadding > static_cast<I64>(words.shape(0)) || q < 3 ||
        q >= I64{1} << (8 * sizeof(T) - 1) || scalars.shape(1) != 2 ||
        !fits(x, z, phase, n, n, first, end, start) || !fits_letters(letters, phase))
        throw std::invalid_argument("the arrays do not belong together");
    const Job<T> J{words.data(), count,        scalars.data(), n,   static_cast<U32>(q), x.data(),
                   z.data(),     phase.data(), letters.shape(0) ? letters.data() : nullptr, first, end, inverse, start};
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

}  // namespace

void bind_pauli_digits(nb::module_& m) {
    m.def("pauli_tiles_digits", &pauli_tiles_digits<U8>);
    m.def("pauli_tiles_digits", &pauli_tiles_digits<U16>);
    m.def("pauli_tiles_digits", &pauli_tiles_digits<U32>);
}

}  // namespace sdim_native
