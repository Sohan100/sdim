// The values that one shot of symbol_shots.cpp gives to its symbols, for a run that keeps values in place of
// forms (symbol_run.cpp).
#pragma once

#include <cstdint>
#include <memory>

namespace sdim_native {

class SymbolDraws {
public:
    SymbolDraws(std::uint32_t q, std::uint64_t seed, std::int64_t shot);
    // 0 for every symbol, at q = 2.
    SymbolDraws();
    ~SymbolDraws();
    // The value of the next symbol, from symbol 0 on.
    std::uint32_t next() { return lane_[4] ? next_bit() : next_digit(); }

private:
    struct State;
    std::uint32_t next_digit();
    // At q = 2 a shot is one bit of one of the eight generators, so only that one runs.
    std::uint32_t next_bit() {
        std::uint64_t* const s = lane_;
        const std::uint64_t sum = s[0] + s[3], drawn = ((sum << 23) | (sum >> 41)) + s[0], t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = (s[3] << 45) | (s[3] >> 19);
        return static_cast<std::uint32_t>(drawn >> (lane_[4] - 1) & 1);
    }
    std::uint64_t lane_[5] = {};            // the generator, and 1 + the place of the bit, 0 at q > 2
    std::unique_ptr<State> state_;          // at q > 2
};

}  // namespace sdim_native
