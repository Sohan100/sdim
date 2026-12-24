// What the Clifford gates of one and two qubits do to a Pauli string X^x Z^z, as tables. Private.
#pragma once

#include <cstdint>

namespace sdim_native {

// of[inverse][gate].step[s_a + 4 s_b] = new s_a + 2^8 s_b + 2^16 phase, for s = x + 2 z.  A one-qubit gate leaves s_b.
struct GateSteps {
    alignas(128) std::uint32_t step[16] = {};
    std::uint64_t two = 0;                // all ones for a gate on two qubits
};
struct PauliSteps {
    GateSteps of[2][16];
    constexpr PauliSteps() {
        for (int g = 9; g <= 13; ++g) of[0][g].two = of[1][g].two = ~std::uint64_t{0};
        for (int g = 0; g <= 13; ++g)
            for (int s = 0; s < 16; ++s) {
                int xa = s & 1, za = s >> 1 & 1, xb = s >> 2 & 1, zb = s >> 3, phase = 0;
                if (g == 0) phase = 0;
                else if (g <= 2) phase = 2 * za;
                else if (g <= 4) phase = 2 * xa;
                else if (g <= 6) {
                    phase = 2 * (xa & za);
                    const int t = xa;
                    xa = za;
                    za = t;
                } else if (g <= 8) {
                    phase = g == 7 ? xa : 3 * xa;
                    za ^= xa;
                } else if (g <= 10) {
                    xb ^= xa;
                    za ^= zb;
                } else if (g <= 12) {
                    phase = 2 * (xa & xb);
                    za ^= xb;
                    zb ^= xa;
                } else {
                    const int x = xa, z = za;
                    xa = xb;
                    za = zb;
                    xb = x;
                    zb = z;
                }
                const int t = xa | za << 1 | xb << 2 | zb << 3;
                of[0][g].step[s] = static_cast<std::uint32_t>((t & 3) | (t >> 2) << 8 | phase << 16);
                of[1][g].step[t] = static_cast<std::uint32_t>((s & 3) | (s >> 2) << 8 | (-phase & 3) << 16);
            }
    }
};
inline constexpr PauliSteps kSteps;

}  // namespace sdim_native
