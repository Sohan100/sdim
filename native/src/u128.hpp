// An unsigned 128-bit integer for the compilers that have none (MSVC).
//
// U128 is the compiler's own type where it has one, so nothing changes there, and Portable128
// elsewhere. Define SDIM_PORTABLE_U128 to take Portable128 on a compiler with its own type, which
// is how it is tested. It has the operations that PCG64 and its users need: sum and product modulo
// 2**128, the bit operations, shifts by 0 to 127 and comparison.
#pragma once

#include <cstdint>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace sdim_native {

// a * b = hi * 2**64 + lo, in 64-bit arithmetic on 32-bit halves.
inline uint64_t mul_halves(uint64_t a, uint64_t b, uint64_t& hi) {
    const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, b0 = b & 0xFFFFFFFFu, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return (mid << 32) | (p00 & 0xFFFFFFFFu);
}

// The same product by the processor's instruction where the compiler names it.
inline uint64_t mul_64(uint64_t a, uint64_t b, uint64_t& hi) {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_ARM64) || defined(_M_ARM64EC))
    hi = __umulh(a, b);
    return a * b;
#elif defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
    return _umul128(a, b, &hi);
#else
    return mul_halves(a, b, hi);
#endif
}

struct Portable128 {
    uint64_t lo = 0, hi = 0;

    constexpr Portable128() = default;
    constexpr Portable128(uint64_t low) : lo(low) {}
    constexpr Portable128(uint64_t high, uint64_t low) : lo(low), hi(high) {}
    explicit constexpr operator uint64_t() const { return lo; }

    friend constexpr Portable128 operator|(Portable128 a, Portable128 b) { return {a.hi | b.hi, a.lo | b.lo}; }
    friend constexpr Portable128 operator^(Portable128 a, Portable128 b) { return {a.hi ^ b.hi, a.lo ^ b.lo}; }
    friend constexpr Portable128 operator&(Portable128 a, Portable128 b) { return {a.hi & b.hi, a.lo & b.lo}; }

    friend constexpr Portable128 operator<<(Portable128 a, int n) {
        if (n == 0) return a;
        if (n >= 64) return {a.lo << (n - 64), 0};
        return {(a.hi << n) | (a.lo >> (64 - n)), a.lo << n};
    }
    friend constexpr Portable128 operator>>(Portable128 a, int n) {
        if (n == 0) return a;
        if (n >= 64) return {0, a.hi >> (n - 64)};
        return {a.hi >> n, (a.lo >> n) | (a.hi << (64 - n))};
    }

    friend Portable128 operator+(Portable128 a, Portable128 b) {
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64) && !defined(_M_ARM64EC)
        Portable128 out;
        _addcarry_u64(_addcarry_u64(0, a.lo, b.lo, &out.lo), a.hi, b.hi, &out.hi);
        return out;
#else
        const uint64_t low = a.lo + b.lo;
        return {a.hi + b.hi + (low < a.lo), low};
#endif
    }
    friend Portable128 operator*(Portable128 a, Portable128 b) {
        uint64_t high = 0;
        const uint64_t low = mul_64(a.lo, b.lo, high);
        return {high + a.lo * b.hi + a.hi * b.lo, low};
    }

    friend constexpr bool operator==(Portable128 a, Portable128 b) { return a.hi == b.hi && a.lo == b.lo; }
    friend constexpr bool operator<(Portable128 a, Portable128 b) {
        return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo;
    }
};

#if defined(__SIZEOF_INT128__) && !defined(SDIM_PORTABLE_U128)
using U128 = unsigned __int128;
#else
using U128 = Portable128;
#endif

}  // namespace sdim_native
