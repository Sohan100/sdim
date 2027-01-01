// The two text readers can lower an instruction without calling Circuit.add_gate.
#pragma once

#include <cstdint>

namespace sdim_native {

// Called once per reader, and only if an instruction needs a prime dimension.
// Keep recent primes as in gatedata. Alternating dimensions should not make
// every one-line read try up to 23170 divisors again.
inline bool prime_for_text(std::int64_t q) {
    if (q == 2) return true;
    if (q < 3 || q >= (std::int64_t{1} << 31) || q % 2 == 0) return false;
    static thread_local std::uint32_t primes[256]{};
    static thread_local unsigned next = 0;
    const auto n = static_cast<std::uint32_t>(q);
    for (auto p : primes) {
        if (p == n) return true;
        if (!p) break;
    }
    for (std::uint32_t p = 3; std::uint64_t{p} * p <= n; p += 2) {
        if (n % p == 0) return false;
    }
    primes[next++ % 256] = n;
    return true;
}

}  // namespace sdim_native
