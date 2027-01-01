// Whether a dimension is prime. Private.
#pragma once

#include <cstdint>
#include <initializer_list>

namespace sdim_native {

// For n below 2**32, so that a product of residues fits in 64 bits, and exact below 3,215,031,751, the first composite number that
// passes the strong tests to the bases 2, 3, 5 and 7. Trial division would take up to 23,170 steps.
inline bool is_prime(std::uint64_t n) noexcept {
    if (n < 2) return false;
    for (const std::uint64_t p : {2, 3, 5, 7})
        if (n % p == 0) return n == p;
    std::uint64_t odd = n - 1;
    int twos = 0;
    for (; odd % 2 == 0; odd /= 2) ++twos;
    for (const std::uint64_t base : {2, 3, 5, 7}) {
        std::uint64_t x = 1, square = base;
        for (std::uint64_t e = odd; e > 0; e /= 2) {
            if (e % 2 == 1) x = x * square % n;
            square = square * square % n;
        }
        if (x == 1) continue;
        int k = 0;
        for (; k < twos && x != n - 1; ++k) x = x * x % n;
        if (k == twos) return false;
    }
    return true;
}

}  // namespace sdim_native
