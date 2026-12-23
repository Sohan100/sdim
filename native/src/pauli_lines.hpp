// Lines of 64 bytes for the tiles of Pauli strings (pauli_tiles.cpp, pauli_digits.cpp), and steps that transpose them.
#pragma once

#include "frame_events_shared.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>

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

constexpr I64 kPadding = 16;                // zeros after the words, sdim._pauli_run.PADDING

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

// What the strings are at the start: those in memory, or X_k or Z_k for string k.
enum Start : int { kGiven = 0, kUnitX = 1, kUnitZ = 2 };

template <class X, class P>
bool fits(const X& x, const X& z, const P& phase, I64 width, I64 n, I64 first, I64 end, int start) {
    const I64 strings = static_cast<I64>(phase.shape(0));
    return first >= 0 && end <= strings && static_cast<I64>(x.shape(0)) == strings &&
           static_cast<I64>(z.shape(0)) == strings && static_cast<I64>(x.shape(1)) == width &&
           static_cast<I64>(z.shape(1)) == width && start >= kGiven && start <= kUnitZ &&
           (start == kGiven || strings <= n);
}

template <class L, class P>
bool fits_letters(const L& letters, const P& phase) {
    return letters.shape(0) == 0 || letters.shape(0) == phase.shape(0);
}

}  // namespace
}  // namespace sdim_native
