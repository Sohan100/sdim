// Many Pauli strings through a circuit at q = 2 and q = 3, as bits.  The results are those of pauli_rows.cpp.
//
// A tile is 512 strings.  It goes through the whole circuit before the next one.  A qudit has two lines of
// 512 bits at q = 2, x and z, and four at q = 3: x = 1, x = 2, z = 1, z = 2.  The strings come and go in
// squares of 512 strings by 512 qudits, so that each line of memory is touched once.
//
// Phases are those of Weyl operators here.  Then a CNOT has the sign of x_a z_b (x_b + z_a + 1) at q = 2 and
// none at q = 3, and a class of one-qubit gates has one bit of phase at q = 2.  What the exponent of zeta in
// front of X^x Z^z needs besides is x z of each qudit, which a tile counts once at each end.
//
// At q = 3 the words of pauli_run.cpp are joined first (pauli_trit_words): the gates on one qutrit between two
// CNOTs become one of the 216 Clifford classes, CZ and the inverse CNOT become a CNOT between classes, and a
// SWAP only renames two qutrits.
#include "cpu.hpp"
#include "frame_events_shared.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U8 = std::uint8_t;

#if defined(__GNUC__) || defined(__clang__)
typedef U64 Bits __attribute__((vector_size(64)));
SDIM_FE_INLINE void fill(Bits& v, U64 word) { v = Bits{word, word, word, word, word, word, word, word}; }
#else
struct Bits {
    U64 v[8];
};
#define SDIM_TILES_OP(op)                                            \
    SDIM_FE_INLINE Bits operator op(const Bits& a, const Bits& b) {   \
        Bits r;                                                      \
        for (int j = 0; j < 8; ++j) r.v[j] = a.v[j] op b.v[j];        \
        return r;                                                    \
    }
SDIM_TILES_OP(&)
SDIM_TILES_OP(|)
SDIM_TILES_OP(^)
#undef SDIM_TILES_OP
SDIM_FE_INLINE Bits operator<<(const Bits& a, int k) {
    Bits r;
    for (int j = 0; j < 8; ++j) r.v[j] = a.v[j] << k;
    return r;
}
SDIM_FE_INLINE Bits operator>>(const Bits& a, int k) {
    Bits r;
    for (int j = 0; j < 8; ++j) r.v[j] = a.v[j] >> k;
    return r;
}
SDIM_FE_INLINE void fill(Bits& v, U64 word) {
    for (U64& w : v.v) w = word;
}
#endif

// For lambdas, which do not take the target of the function around them unless they are inlined.
#if defined(__GNUC__) || defined(__clang__)
#define SDIM_TILES_LAMBDA __attribute__((always_inline))
#define SDIM_TILES_SOON(p) __builtin_prefetch(p, 0, 2)
#else
#define SDIM_TILES_LAMBDA
#define SDIM_TILES_SOON(p) ((void)0)
#endif

constexpr I64 kStrings = 512;
constexpr I64 kPadding = 16;                // zeros after the words, sdim._pauli_run.PADDING
constexpr I64 kAhead = 10;                  // words between a prefetch and its use
constexpr I64 kLarge = I64{1} << 15;        // bytes of a tile from which the prefetches pay

// Room for `size` lines of 64 bytes.
class Lines {
public:
    explicit Lines(I64 size) : store_(new U8[static_cast<std::size_t>(size) * 64 + 64]) {
        const auto at = reinterpret_cast<std::uintptr_t>(store_.get());
        data_ = reinterpret_cast<Bits*>(store_.get() + (64 - at % 64) % 64);
    }
    Bits* data() const { return data_; }

private:
    std::unique_ptr<U8[]> store_;
    Bits* data_;
};

// --------------------------------------------------------------------------------------------
// Squares of 512 x 512 bits.  turn_square(read, write, square) takes row k from read(k, line), and gives column k to
// write(k, line).  It uses 512 lines at `square`, which stay in the L1 cache with nothing copied before or after.

#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12)
#define SDIM_TILES_MIX(a, b, ...) __builtin_shufflevector(a, b, __VA_ARGS__)
// Word j of line k <-> word k of line j, for 8 lines.
SDIM_FE_INLINE void turn_words(Bits* v) {
    Bits t[8], u[8];
    for (int k = 0; k < 8; k += 2) {
        t[k] = SDIM_TILES_MIX(v[k], v[k + 1], 0, 8, 2, 10, 4, 12, 6, 14);
        t[k + 1] = SDIM_TILES_MIX(v[k], v[k + 1], 1, 9, 3, 11, 5, 13, 7, 15);
    }
    for (int k = 0; k < 8; k += 4)
        for (int j = 0; j < 2; ++j) {
            u[k + j] = SDIM_TILES_MIX(t[k + j], t[k + j + 2], 0, 1, 8, 9, 4, 5, 12, 13);
            u[k + j + 2] = SDIM_TILES_MIX(t[k + j], t[k + j + 2], 2, 3, 10, 11, 6, 7, 14, 15);
        }
    for (int j = 0; j < 4; ++j) {
        v[j] = SDIM_TILES_MIX(u[j], u[j + 4], 0, 1, 2, 3, 8, 9, 10, 11);
        v[j + 4] = SDIM_TILES_MIX(u[j], u[j + 4], 4, 5, 6, 7, 12, 13, 14, 15);
    }
}
#undef SDIM_TILES_MIX
#else
SDIM_FE_INLINE void turn_words(Bits* v) {
    U64 t[8][8];
    std::memcpy(t, v, 512);
    for (int k = 0; k < 8; ++k)
        for (int j = k + 1; j < 8; ++j) std::swap(t[k][j], t[j][k]);
    std::memcpy(v, t, 512);
}
#endif

// Exchanges the bits `low` << J of a with the bits `low` of b.
template <int J>
SDIM_FE_INLINE void trade(Bits& a, Bits& b, const Bits& low) {
    const Bits t = ((a >> J) ^ b) & low;
    a = a ^ (t << J);
    b = b ^ t;
}

// Three of the six steps that turn the 64 x 64 bits of each word of 64 lines, on 8 lines at a time.
template <int Apart>
SDIM_FE_INLINE void turn_eight(Bits* at, const Bits* low) {
    Bits v[8];
    for (int k = 0; k < 8; ++k) v[k] = at[Apart * k];
    for (int k = 0; k < 4; ++k) trade<4 * Apart>(v[k], v[k + 4], low[0]);
    for (int k : {0, 1, 4, 5}) trade<2 * Apart>(v[k], v[k + 2], low[1]);
    for (int k : {0, 2, 4, 6}) trade<Apart>(v[k], v[k + 1], low[2]);
    for (int k = 0; k < 8; ++k) at[Apart * k] = v[k];
}

template <class Read, class Write>
SDIM_FE_INLINE void turn_square(const Read& read, const Write& write, Bits* to) {
    constexpr U64 kLow[6] = {0x00000000FFFFFFFFull, 0x0000FFFF0000FFFFull, 0x00FF00FF00FF00FFull,
                             0x0F0F0F0F0F0F0F0Full, 0x3333333333333333ull, 0x5555555555555555ull};
    Bits low[6];
    for (int k = 0; k < 6; ++k) fill(low[k], kLow[k]);
    for (int i = 0; i < 64; ++i) {
        Bits v[8];
        for (int w = 0; w < 8; ++w) read(64 * w + i, v[w]);
        turn_words(v);
        for (int c = 0; c < 8; ++c) to[64 * c + i] = v[c];
    }
    for (int c = 0; c < 8; ++c) {
        for (int i = 0; i < 8; ++i) turn_eight<8>(to + 64 * c + i, low);
        for (int i = 0; i < 8; ++i) turn_eight<1>(to + 64 * c + 8 * i, low + 3);
        for (int i = 0; i < 64; ++i) write(64 * c + i, to[64 * c + i]);
    }
}

// --------------------------------------------------------------------------------------------
// The strings in memory

SDIM_FE_INLINE void clear(Bits& v) { fill(v, 0); }

// Bit rows of `stride` words.  A square moves between its rows and lines state[at(a)] of the state.
struct BitRows {
    U64* rows;
    I64 stride, n;

    SDIM_FE_INLINE void line(I64 s, I64 from, Bits& v) const {
        const U64* at = rows + s * stride + from / 64;
        // The rows are too far apart for the processor to see the line that the next square reads.
        SDIM_TILES_SOON(at + 8);
        const I64 count = std::min<I64>(8, stride - from / 64);
        if (count == 8) {
            std::memcpy(&v, at, 64);
        } else {
            U64 words[8] = {};
            for (I64 w = 0; w < count; ++w) words[w] = at[w];
            std::memcpy(&v, words, 64);
        }
    }
    SDIM_FE_INLINE void put(I64 s, I64 from, const Bits& v) const {
        U64* at = rows + s * stride + from / 64;
        SDIM_TILES_SOON(at + 8);
        const I64 count = std::min<I64>(8, stride - from / 64);
        if (count == 8) {
            std::memcpy(at, &v, 64);
        } else {
            U64 words[8];
            std::memcpy(words, &v, 64);
            for (I64 w = 0; w < count; ++w) at[w] = words[w];
        }
    }

    template <class At>
    SDIM_FE_INLINE void move_in(I64 first, I64 count, Bits* state, const At& at, Bits* square) const {
        Bits none;
        clear(none);
        for (I64 from = 0; from < n; from += 512)
            turn_square([&](I64 s, Bits& v) SDIM_TILES_LAMBDA {
                            if (s < count) line(first + s, from, v);
                            else v = none;
                        },
                        [&](I64 k, const Bits& v) SDIM_TILES_LAMBDA {
                            if (from + k < n) state[at(from + k)] = v;
                        },
                        square);
    }
    template <class At>
    SDIM_FE_INLINE void move_out(I64 first, I64 count, const Bits* state, const At& at, Bits* square) const {
        Bits none;
        clear(none);
        for (I64 from = 0; from < n; from += 512)
            turn_square([&](I64 k, Bits& v) SDIM_TILES_LAMBDA { v = from + k < n ? state[at(from + k)] : none; },
                        [&](I64 s, const Bits& v) SDIM_TILES_LAMBDA {
                            if (s < count) put(first + s, from, v);
                        },
                        square);
    }
};

// Rows of n bytes 0, 1 or 2.  The planes "is 1" and "is 2" are in the lines at(a) and at(a) + 1 of the state.
struct TritRows {
    U8* rows;
    I64 n;

    SDIM_FE_INLINE void line(I64 s, I64 from, Bits& is_one, Bits& is_two) const {
        alignas(64) U8 bytes[512];
        const I64 count = std::min<I64>(512, n - from);
        std::memcpy(bytes, rows + s * n + from, static_cast<std::size_t>(count));
        std::memset(bytes + count, 0, static_cast<std::size_t>(512 - count));
        U8 one[64], two[64];
        for (int k = 0; k < 64; ++k) {
            U64 v;
            std::memcpy(&v, bytes + 8 * k, 8);
            constexpr U64 kLow = 0x0101010101010101ull, kGather = 0x0102040810204080ull;
            one[k] = static_cast<U8>((v & kLow) * kGather >> 56);
            two[k] = static_cast<U8>((v >> 1 & kLow) * kGather >> 56);
        }
        std::memcpy(&is_one, one, 64);
        std::memcpy(&is_two, two, 64);
    }
    SDIM_FE_INLINE void put(I64 s, I64 from, const Bits& is_one, const Bits& is_two) const {
        alignas(64) U8 bytes[512];
        U8 one[64], two[64];
        std::memcpy(one, &is_one, 64);
        std::memcpy(two, &is_two, 64);
        for (int k = 0; k < 64; ++k) {
            constexpr U64 kLow = 0x0101010101010101ull, kPick = 0x8040201008040201ull, kUp = 0x7F7F7F7F7F7F7F7Full;
            const U64 a = ((one[k] * kLow & kPick) + kUp) >> 7 & kLow, b = ((two[k] * kLow & kPick) + kUp) >> 7 & kLow;
            const U64 v = a | b << 1;
            std::memcpy(bytes + 8 * k, &v, 8);
        }
        std::memcpy(rows + s * n + from, bytes, static_cast<std::size_t>(std::min<I64>(512, n - from)));
    }

    // square has room for three squares.
    template <class At>
    SDIM_FE_INLINE void move_in(I64 first, I64 count, Bits* state, const At& at, Bits* square) const {
        Bits *const lines = square + 512, none;
        clear(none);
        for (I64 from = 0; from < n; from += 512) {
            for (I64 s = 0; s < count; ++s) line(first + s, from, lines[s], lines[512 + s]);
            for (I64 p = 0; p < 2; ++p)
                turn_square([&](I64 s, Bits& v) SDIM_TILES_LAMBDA { v = s < count ? lines[512 * p + s] : none; },
                            [&](I64 k, const Bits& v) SDIM_TILES_LAMBDA {
                                if (from + k < n) state[at(from + k) + p] = v;
                            },
                            square);
        }
    }
    template <class At>
    SDIM_FE_INLINE void move_out(I64 first, I64 count, const Bits* state, const At& at, Bits* square) const {
        Bits *const lines = square + 512, none;
        clear(none);
        for (I64 from = 0; from < n; from += 512) {
            for (I64 p = 0; p < 2; ++p)
                turn_square([&](I64 k, Bits& v) SDIM_TILES_LAMBDA {
                                v = from + k < n ? state[at(from + k) + p] : none;
                            },
                            [&](I64 s, const Bits& v) SDIM_TILES_LAMBDA { lines[512 * p + s] = v; }, square);
            for (I64 s = 0; s < count; ++s) put(first + s, from, lines[s], lines[512 + s]);
        }
    }
};

// Sets bit s of line width (first + s) + part for each string s: string k is X or Z of qudit k.
SDIM_FE_INLINE void set_units(Bits* state, I64 width, I64 part, I64 first, I64 count, const std::int32_t* where) {
    U64* const words = reinterpret_cast<U64*>(state);
    for (I64 s = 0; s < count; ++s)
        words[8 * (width * (where ? where[first + s] : first + s) + part) + (s >> 6)] |= U64{1} << (s & 63);
}

// What the strings are at the start: those in memory, or X_k or Z_k for string k.
enum Start : int { kGiven = 0, kUnitX = 1, kUnitZ = 2 };

template <class Rows>
struct Job {
    const U64* words;
    I64 count, n;
    const U8 *last, *table;             // q = 2: table[4 c + s], the class c on s = x + 2 z
    const std::uint16_t* last_trits;    // q = 3: the class of each place after the words
    const std::int32_t* where;          // q = 3: the place of each qutrit after the words
    Rows x, z;
    U8* phase_bits;                     // the phases, uint8 at q = 2
    I64* phase_trits;                   //             int64 at q = 3
    I64 first, end;
    bool inverse;
    int start;
};

// --------------------------------------------------------------------------------------------
// q = 2

// x' = x & xx ^ z & xz and so on, and the sign x & lx ^ z & lz ^ x & z & lxz, all of Weyl operators.
// Each mask is a whole line: compilers make eight steps of the broadcast of a word.
struct ClassMasks {
    Bits xx, xz, zx, zz, lx, lz, lxz, unused;
};

std::array<U64, 7> class_masks(const U8* table) {
    const auto mask = [](int bit) { return U64{0} - static_cast<U64>(bit & 1); };
    // zeta^k X^x Z^z is i^(k - x z) times the Weyl operator.
    const auto sign = [&](int s) {
        const int t = table[s] & 3;
        return ((table[s] >> 2) + (s == 3 ? 1 : 0) - (t == 3 ? 1 : 0)) >> 1 & 1;
    };
    const int x = table[1], z = table[2];
    return {mask(x),       mask(z),       mask(x >> 1),
            mask(z >> 1),  mask(sign(1)), mask(sign(2)),
            mask(sign(1) ^ sign(2) ^ sign(3))};
}

SDIM_FE_INLINE void apply_class(Bits& x, Bits& z, Bits& sign, const ClassMasks& m) {
    sign = sign ^ ((x & z & m.lxz) ^ (x & m.lx) ^ (z & m.lz));
    const Bits t = (x & m.xx) ^ (z & m.xz);
    z = (x & m.zx) ^ (z & m.zz);
    x = t;
}

// x z of all qubits of each string, mod 4, in two bits.
SDIM_FE_INLINE void count_both(const Bits* state, I64 n, Bits& low, Bits& high) {
    Bits l = low, h = high;
    for (I64 a = 0; a < n; ++a) {
        const Bits both = state[2 * a] & state[2 * a + 1];
        h = h ^ (l & both);
        l = l ^ both;
    }
    low = l;
    high = h;
}

SDIM_FE_INLINE void run_tiles(const Job<BitRows>& J) {
    constexpr U64 kClass = 31, kQubit = (U64{1} << 27) - 1;
    const Lines mask_lines(32 * 8);
    ClassMasks* const masks = reinterpret_cast<ClassMasks*>(mask_lines.data());
    for (int c = 0; c < 32; ++c) {
        const std::array<U64, 7> words = class_masks(J.table + 4 * c);
        for (int k = 0; k < 7; ++k) fill(mask_lines.data()[8 * c + k], words[static_cast<std::size_t>(k)]);
    }
    const Lines store(2 * J.n), squares(512);
    Bits *const state = store.data(), *const square = squares.data();
    const bool far = 128 * J.n >= kLarge;
    for (I64 tile = J.first; tile < J.end; tile += kStrings) {
        const I64 strings = std::min(kStrings, J.end - tile);
        Bits ones, sign, low0, high0, low1, high1;
        fill(ones, ~U64{0}), fill(sign, 0), fill(low0, 0), fill(high0, 0), fill(low1, 0), fill(high1, 0);
        if (J.start == kGiven) {
            J.x.move_in(tile, strings, state, [](I64 a) SDIM_TILES_LAMBDA { return 2 * a; }, square);
            J.z.move_in(tile, strings, state, [](I64 a) SDIM_TILES_LAMBDA { return 2 * a + 1; }, square);
            count_both(state, J.n, low0, high0);
        } else {
            std::memset(state, 0, static_cast<std::size_t>(128 * J.n));
            set_units(state, 2, J.start == kUnitZ, tile, strings, nullptr);
        }
        const auto finish = [&]() SDIM_TILES_LAMBDA {
            for (I64 a = 0; a < J.n; ++a)
                if (J.last[a]) apply_class(state[2 * a], state[2 * a + 1], sign, masks[J.last[a]]);
        };
        const auto prefetch = [&](U64 w) SDIM_TILES_LAMBDA {
            SDIM_FE_PREFETCH(state + 2 * (w >> 10 & kQubit));
            SDIM_FE_PREFETCH(state + 2 * (w >> 10 & kQubit) + 1);
            SDIM_FE_PREFETCH(state + 2 * (w >> 37));
            SDIM_FE_PREFETCH(state + 2 * (w >> 37) + 1);
        };
        if (J.inverse) {
            finish();
            for (I64 i = J.count - 1; i >= 0; --i) {
                const U64 w = J.words[i];
                if (far && i >= kAhead) prefetch(J.words[i - kAhead]);
                Bits *const a = state + 2 * (w >> 10 & kQubit), *const b = state + 2 * (w >> 37);
                Bits xa = a[0], za = a[1], xb = b[0], zb = b[1];
                sign = sign ^ (xa & zb & (xb ^ za ^ ones));
                xb = xb ^ xa;
                za = za ^ zb;
                apply_class(xa, za, sign, masks[w & kClass]);
                apply_class(xb, zb, sign, masks[w >> 5 & kClass]);
                a[0] = xa, a[1] = za, b[0] = xb, b[1] = zb;
            }
        } else {
            for (I64 i = 0; i < J.count; ++i) {
                const U64 w = J.words[i];
                if (far) prefetch(J.words[i + kAhead]);
                Bits *const a = state + 2 * (w >> 10 & kQubit), *const b = state + 2 * (w >> 37);
                Bits xa = a[0], za = a[1], xb = b[0], zb = b[1];
                apply_class(xa, za, sign, masks[w & kClass]);
                apply_class(xb, zb, sign, masks[w >> 5 & kClass]);
                sign = sign ^ (xa & zb & (xb ^ za ^ ones));
                a[0] = xa, a[1] = za ^ zb, b[0] = xb ^ xa, b[1] = zb;
            }
            finish();
        }
        count_both(state, J.n, low1, high1);
        J.x.move_out(tile, strings, state, [](I64 a) SDIM_TILES_LAMBDA { return 2 * a; }, square);
        J.z.move_out(tile, strings, state, [](I64 a) SDIM_TILES_LAMBDA { return 2 * a + 1; }, square);
        U64 v[5][8];
        const Bits* const parts[5] = {&sign, &low0, &high0, &low1, &high1};
        for (int k = 0; k < 5; ++k) std::memcpy(v[k], parts[k], 64);
        for (I64 s = 0; s < strings; ++s) {
            const auto bit = [&](int k) SDIM_TILES_LAMBDA { return static_cast<int>(v[k][s >> 6] >> (s & 63) & 1); };
            const int gain = 2 * bit(0) + bit(3) + 2 * bit(4) - bit(1) - 2 * bit(2);
            const int before = J.start == kGiven ? J.phase_bits[tile + s] : 0;
            J.phase_bits[tile + s] = static_cast<U8>((before + gain) & 3);
        }
    }
}

// --------------------------------------------------------------------------------------------
// q = 3

// The map x' = m[0] x + m[1] z, z' = m[2] x + m[3] z with the phase l[0] x + l[1] z, all mod 3.
struct TritClass {
    std::array<U8, 4> m;
    std::array<U8, 2> l;
    bool operator==(const TritClass&) const = default;
};

TritClass after(const TritClass& first, const TritClass& then) {
    TritClass r;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            r.m[2 * i + j] = static_cast<U8>((then.m[2 * i] * first.m[j] + then.m[2 * i + 1] * first.m[2 + j]) % 3);
    for (int j = 0; j < 2; ++j)
        r.l[j] = static_cast<U8>((first.l[j] + then.l[0] * first.m[j] + then.l[1] * first.m[2 + j]) % 3);
    return r;
}

TritClass undone(const TritClass& c) {
    // The determinant is 1.
    TritClass r{{c.m[3], static_cast<U8>((3 - c.m[1]) % 3), static_cast<U8>((3 - c.m[2]) % 3), c.m[0]}, {0, 0}};
    for (int j = 0; j < 2; ++j) r.l[j] = static_cast<U8>((6 * 3 - c.l[0] * r.m[j] - c.l[1] * r.m[2 + j]) % 3);
    return r;
}

// The classes, the first one the identity, and compose[c][g], the class of the one-qutrit gate g after c.  g is
// the number of a gate in the words: X, X_INV, Z, Z_INV, H, H_INV, P, P_INV, and 8 is MUL by 2.
struct TritClasses {
    std::vector<TritClass> all;
    std::vector<std::array<std::uint16_t, 9>> compose;
    TritClasses() {
        constexpr std::array<U8, 4> one{1, 0, 0, 1};
        const TritClass gates[9] = {{one, {0, 2}},          {one, {0, 1}},          {one, {1, 0}},
                                    {one, {2, 0}},          {{0, 2, 1, 0}, {0, 0}}, {{0, 1, 2, 0}, {0, 0}},
                                    {{1, 0, 1, 1}, {1, 0}}, {{1, 0, 2, 1}, {2, 0}}, {{2, 0, 0, 2}, {0, 0}}};
        std::vector<int> index(729, -1);
        const auto find = [&](const TritClass& c) {
            int key = 0;
            for (const U8 v : c.m) key = 3 * key + v;
            for (const U8 v : c.l) key = 3 * key + v;
            if (index[static_cast<std::size_t>(key)] < 0) {
                index[static_cast<std::size_t>(key)] = static_cast<int>(all.size());
                all.push_back(c);
            }
            return static_cast<std::uint16_t>(index[static_cast<std::size_t>(key)]);
        };
        find({one, {0, 0}});
        for (std::size_t c = 0; c < all.size(); ++c) {
            std::array<std::uint16_t, 9> row{};
            for (std::size_t g = 0; g < 9; ++g) row[g] = find(after(TritClass(all[c]), gates[g]));
            compose.push_back(row);
        }
    }
};

const TritClasses& trit_classes() {
    static const TritClasses classes;
    return classes;
}

constexpr U64 kTritPlace = (U64{1} << 24) - 1;      // a word is c_a (8 bits), c_b (8), a (24), b (24)

// A line of trits: 1 where `one`, 2 where `two`.
struct Trits {
    Bits one, two;
};
// The coefficients m and l of a class, each as a line of 512 equal ones.
struct TritMasks {
    Trits by[6];
};

SDIM_FE_INLINE Trits plus(const Trits& a, const Trits& b) {
    const Bits t = (a.one | b.two) ^ (a.two | b.one);
    return {(a.two | b.two) ^ t, (a.one | b.one) ^ t};
}
SDIM_FE_INLINE Trits minus(const Trits& a, const Trits& b) { return plus(a, Trits{b.two, b.one}); }
SDIM_FE_INLINE Trits times(const Trits& a, const Trits& b) {
    return {(a.one & b.one) | (a.two & b.two), (a.one & b.two) | (a.two & b.one)};
}
SDIM_FE_INLINE void apply_class(Trits& x, Trits& z, Trits& phase, const TritMasks& m) {
    phase = plus(phase, plus(times(x, m.by[4]), times(z, m.by[5])));
    const Trits t = plus(times(x, m.by[0]), times(z, m.by[1]));
    z = plus(times(x, m.by[2]), times(z, m.by[3]));
    x = t;
}

SDIM_FE_INLINE void run_tiles(const Job<TritRows>& J) {
    const TritClasses& classes = trit_classes();
    const Lines mask_lines(12 * static_cast<I64>(classes.all.size()));
    TritMasks* const masks = reinterpret_cast<TritMasks*>(mask_lines.data());
    for (std::size_t c = 0; c < classes.all.size(); ++c) {
        const TritClass t = J.inverse ? undone(classes.all[c]) : classes.all[c];
        for (std::size_t k = 0; k < 6; ++k) {
            const U8 v = k < 4 ? t.m[k] : t.l[k - 4];
            fill(masks[c].by[k].one, v == 1 ? ~U64{0} : 0);
            fill(masks[c].by[k].two, v == 2 ? ~U64{0} : 0);
        }
    }
    const Lines store(4 * J.n), squares(3 * 512);
    Bits *const lines = store.data(), *const square = squares.data();
    Trits* const state = reinterpret_cast<Trits*>(lines);
    const bool far = 256 * J.n >= kLarge;
    // The state is by place.  At the end of the circuit qutrit a is at where[a], at its start at a.
    const std::int32_t *const in = J.inverse ? J.where : nullptr, *const out = J.inverse ? nullptr : J.where;
    const auto place = [](const std::int32_t* where, I64 part) SDIM_TILES_LAMBDA {
        return [where, part](I64 a) SDIM_TILES_LAMBDA { return 4 * (where ? where[a] : a) + part; };
    };
    for (I64 tile = J.first; tile < J.end; tile += kStrings) {
        const I64 strings = std::min(kStrings, J.end - tile);
        Trits phase, before, now;
        for (Trits* t : {&phase, &before, &now}) fill(t->one, 0), fill(t->two, 0);
        const auto count_both = [&](Trits sum) SDIM_TILES_LAMBDA {
            for (I64 a = 0; a < J.n; ++a) sum = plus(sum, times(state[2 * a], state[2 * a + 1]));
            return sum;
        };
        if (J.start == kGiven) {
            J.x.move_in(tile, strings, lines, place(in, 0), square);
            J.z.move_in(tile, strings, lines, place(in, 2), square);
            before = count_both(before);
        } else {
            std::memset(lines, 0, static_cast<std::size_t>(256 * J.n));
            set_units(lines, 4, J.start == kUnitZ ? 2 : 0, tile, strings, in);
        }
        const auto finish = [&]() SDIM_TILES_LAMBDA {
            for (I64 a = 0; a < J.n; ++a)
                if (J.last_trits[a]) apply_class(state[2 * a], state[2 * a + 1], phase, masks[J.last_trits[a]]);
        };
        if (J.inverse) finish();
        for (I64 k = 0; k < J.count; ++k) {
            const I64 i = J.inverse ? J.count - 1 - k : k;
            const U64 w = J.words[i];
            if (far && (!J.inverse || i >= kAhead)) {
                const U64 next = J.words[J.inverse ? i - kAhead : i + kAhead];
                for (const U64 place : {next >> 16 & kTritPlace, next >> 40}) {
                    const Bits* const at = lines + 4 * place;
                    SDIM_FE_PREFETCH(at), SDIM_FE_PREFETCH(at + 1), SDIM_FE_PREFETCH(at + 2), SDIM_FE_PREFETCH(at + 3);
                }
            }
            Trits *const a = state + 2 * (w >> 16 & kTritPlace), *const b = state + 2 * (w >> 40);
            Trits xa = a[0], za = a[1], xb = b[0], zb = b[1];
            const U64 ca = w & 255, cb = w >> 8 & 255;
            if (J.inverse) {
                xb = minus(xb, xa);
                za = plus(za, zb);
            }
            if (ca) apply_class(xa, za, phase, masks[ca]);
            if (cb) apply_class(xb, zb, phase, masks[cb]);
            if (!J.inverse) {
                xb = plus(xb, xa);
                za = minus(za, zb);
            }
            a[0] = xa, a[1] = za, b[0] = xb, b[1] = zb;
        }
        if (!J.inverse) finish();
        now = count_both(now);
        J.x.move_out(tile, strings, lines, place(out, 0), square);
        J.z.move_out(tile, strings, lines, place(out, 2), square);
        // The exponent in front of X^x Z^z is the Weyl phase + x z / 2, and 1 / 2 = 2.
        const Trits gain = plus(phase, minus(before, now));
        U64 one[8], two[8];
        std::memcpy(one, &gain.one, 64);
        std::memcpy(two, &gain.two, 64);
        for (I64 s = 0; s < strings; ++s) {
            const I64 more = static_cast<I64>((one[s >> 6] >> (s & 63) & 1) + 2 * (two[s >> 6] >> (s & 63) & 1));
            const I64 old = J.start == kGiven ? J.phase_trits[tile + s] : 0;
            J.phase_trits[tile + s] = (old + more) % 3;
        }
    }
}

// --------------------------------------------------------------------------------------------

template <class J>
void run_plain(const J& job) {
    run_tiles(job);
}
#ifdef SDIM_FE_X86
template <class J>
SDIM_FE_TARGET("avx2")
void run_avx2(const J& job) {
    run_tiles(job);
}
template <class J>
SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl")
void run_avx512(const J& job) {
    run_tiles(job);
}
#endif

template <class J>
void run_job(const J& job, const char* isa_name) {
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

template <class X, class P>
bool fits(const X& x, const X& z, const P& phase, I64 width, I64 n, I64 first, I64 end, int start) {
    const I64 strings = static_cast<I64>(phase.shape(0));
    return first >= 0 && end <= strings && static_cast<I64>(x.shape(0)) == strings &&
           static_cast<I64>(z.shape(0)) == strings && static_cast<I64>(x.shape(1)) == width &&
           static_cast<I64>(z.shape(1)) == width && start >= kGiven && start <= kUnitZ &&
           (start == kGiven || strings <= n);
}

// Takes the strings first .. end in place through the words of pauli_run.cpp: bit rows x and z, and phases
// mod 4.  With start 1 or 2 string k is X_k or Z_k, and x, z and phase are only written.
void pauli_tiles_qubits(In<U64> words, I64 count, In<U8> last, In<U8> table, InOut<U64, 2> x, InOut<U64, 2> z,
                        InOut<U8> phase, I64 first, I64 end, bool inverse, int start, const char* isa) {
    const I64 n = static_cast<I64>(last.shape(0)), stride = (n + 63) / 64;
    if (count < 0 || count + kPadding > static_cast<I64>(words.shape(0)) || table.shape(0) != 128 ||
        !fits(x, z, phase, stride, n, first, end, start))
        throw std::invalid_argument("the arrays do not belong together");
    Job<BitRows> job{};
    job.words = words.data(), job.count = count, job.n = n, job.last = last.data(), job.table = table.data();
    job.x = {x.data(), stride, n}, job.z = {z.data(), stride, n}, job.phase_bits = phase.data();
    job.first = first, job.end = end, job.inverse = inverse, job.start = start;
    run_job(job, isa);
}

// Joins the words of pauli_run.cpp at q = 3.  Fills joined (as many words and 16 zeros), last and where (n each),
// and returns the number of words.
I64 pauli_trit_words(In<U64> words_, I64 count, In<I64, 2> scalars, InOut<U64> joined_, InOut<std::uint16_t> last_,
                     InOut<std::int32_t> where_) {
    const I64 n = static_cast<I64>(last_.shape(0));
    if (count < 0 || count > static_cast<I64>(words_.shape(0)) ||
        static_cast<I64>(joined_.shape(0)) < count + kPadding ||
        static_cast<I64>(where_.shape(0)) != n || scalars.shape(1) != 2 || n > static_cast<I64>(kTritPlace))
        throw std::invalid_argument("the arrays do not belong together");
    const auto& compose = trit_classes().compose;
    const U64* words = words_.data();
    U64* joined = joined_.data();
    std::uint16_t* last = last_.data();
    std::int32_t* where = where_.data();
    const U64 pairs = scalars.shape(0), size = static_cast<U64>(n);
    std::fill_n(last, n, std::uint16_t{0});
    for (I64 a = 0; a < n; ++a) where[a] = static_cast<std::int32_t>(a);
    I64 made = 0;
    for (I64 i = 0; i < count; ++i) {
        const U64 w = words[i], g = w & 15, other = w >> 34, first = w >> 4 & ((U64{1} << 30) - 1);
        if (first >= size || g > 13 || (g >= 8 && other >= (g == 13 ? pairs : size)))
            throw std::invalid_argument("the arrays do not belong together");
        const std::int32_t a = where[first];
        if (g < 8) {
            last[a] = compose[last[a]][g];
        } else if (g == 13) {
            if (scalars.data()[2 * other] == 2) last[a] = compose[last[a]][8];
        } else if (g == 12) {
            std::swap(where[first], where[other]);
        } else {
            // CNOT_INV is a CNOT between two times -1 on b, CZ one between H_INV and H, and CZ_INV the reverse.
            constexpr int kBefore[4] = {-1, 8, 5, 4}, kAfter[4] = {-1, 8, 4, 5};
            const std::int32_t b = where[other];
            const int before = kBefore[g - 8], then = kAfter[g - 8];
            const U64 cb = before < 0 ? last[b] : compose[last[b]][static_cast<std::size_t>(before)];
            joined[made++] = last[a] | cb << 8 | static_cast<U64>(a) << 16 | static_cast<U64>(b) << 40;
            last[a] = 0;
            last[b] = then < 0 ? std::uint16_t{0} : compose[0][static_cast<std::size_t>(then)];
        }
    }
    std::fill_n(joined + made, kPadding, U64{0});
    return made;
}

// pauli_tiles_qubits at q = 3, through the words of pauli_trit_words, with x and z as bytes and phases mod 3.
void pauli_tiles_trits(In<U64> words, I64 count, In<std::uint16_t> last, In<std::int32_t> where, InOut<U8, 2> x,
                       InOut<U8, 2> z, InOut<I64> phase, I64 first, I64 end, bool inverse, int start, const char* isa) {
    const I64 n = static_cast<I64>(last.shape(0));
    if (count < 0 || count + kPadding > static_cast<I64>(words.shape(0)) || static_cast<I64>(where.shape(0)) != n ||
        !fits(x, z, phase, n, n, first, end, start))
        throw std::invalid_argument("the arrays do not belong together");
    Job<TritRows> job{};
    job.words = words.data(), job.count = count, job.n = n, job.last_trits = last.data(), job.where = where.data();
    job.x = {x.data(), n}, job.z = {z.data(), n}, job.phase_trits = phase.data();
    job.first = first, job.end = end, job.inverse = inverse, job.start = start;
    run_job(job, isa);
}

}  // namespace

void bind_pauli_tiles(nb::module_& m) {
    m.def("pauli_tiles_qubits", &pauli_tiles_qubits);
    m.def("pauli_trit_words", &pauli_trit_words);
    m.def("pauli_tiles_trits", &pauli_tiles_trits);
}

}  // namespace sdim_native
