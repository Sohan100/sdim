// The coins of the shots of an xdem file.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

#include "seed_mixer.hpp"
#include "u128.hpp"

#if SIZE_MAX == UINT64_MAX
namespace sdim_native {

// The coins of a block of 256 shots: PCG64 seeded by the child (1, block) of a SeedSequence whose
// pool for the spawn key (1,) is `prefix`. NumPy's uint8 draw in [0, 2) consumes the high bit of each
// byte, low byte first, and starts a fresh stream per block.
class CoinStream {
public:
    CoinStream(const uint32_t* prefix, uint32_t block) {
        SeedMixer mixer;
        // Four entropy words, twelve cross-mixes and four mixes for the first spawn key.
        mixer.hash_const = kAfterTwenty;
        uint32_t pool[4];
        for (int i = 0; i < 4; ++i) pool[i] = mixer.mix(prefix[i], mixer.hashmix(block));
        // SeedSequence.generate_state(4, uint64) pairs successive 32-bit outputs low first.
        uint32_t h = 0x8b51f9ddu;
        uint64_t seed[4] = {};
        for (int i = 0; i < 8; ++i) {
            uint32_t v = pool[i % 4] ^ h;
            h *= 0x58f38dedu;
            v *= h;
            seed[i / 2] |= static_cast<uint64_t>(v ^ (v >> 16)) << (32 * (i % 2));
        }
        inc_ = ((U128{seed[2]} << 64 | seed[3]) << 1) | 1;
        state_ = ((U128{seed[0]} << 64 | seed[1]) + inc_) * kMultiplier + inc_;
    }

    // The next eight coins, the first in the lowest bit.
    uint64_t eight() {
        state_ = state_ * kMultiplier + inc_;
        const auto bits = std::rotr(static_cast<uint64_t>(state_ ^ (state_ >> 64)),
                                    static_cast<int>(static_cast<uint64_t>(state_ >> 122)));
        return (((bits >> 7) & 0x0101010101010101ull) * 0x0102040810204080ull) >> 56;
    }

    // The next `count` coins, at most 56, the first in the lowest bit. Bits above them are unspecified.
    uint64_t take(int count) {
        while (held_ < count) {
            coins_ |= eight() << held_;
            held_ += 8;
        }
        const uint64_t out = coins_;
        coins_ >>= count;
        held_ -= count;
        return out;
    }

private:
    static constexpr U128 kMultiplier = (U128{0x2360ed051fc65da4ULL} << 64) | 0x4385df649fccf645ULL;
    static constexpr uint32_t kAfterTwenty = [] {
        uint32_t h = SeedMixer{}.hash_const;
        for (int i = 0; i < 20; ++i) h *= 0x931e8875u;
        return h;
    }();
    U128 state_, inc_;
    uint64_t coins_ = 0;
    int held_ = 0;
};

inline void fill_coin_bits(const uint32_t* prefix, uint32_t block, uint8_t* out, size_t count) {
    CoinStream coins(prefix, block);
    for (size_t i = 0; i < count;) {
        uint64_t bits = coins.eight();
        for (int j = 0; j < 8 && i < count; ++j, bits >>= 1) out[i++] = bits & 1;
    }
}

}  // namespace sdim_native
#endif
