// The rates and counts of uniform noise in integers, as sdim._frame_forward._plain_rate and _slow_count give them. They need no GIL.
#pragma once

#include <cstdint>

namespace sdim_native {

// What _plain_rate gives. The rate is high * 2**64 + low, in units of 2**-128.
struct UniformRate {
    std::int32_t form = 0, rate_class = 0, rank = 0;
    bool phase = false;
    std::uint64_t low = 0, high = 0;
};
// `none` for noise that never happens, `other` for the False of _plain_rate, `ask` where only Python knows. That is a channel other
// than f, p, d and 2 (N2), and a floor that exact_rate leaves open.
enum class RateFound { none, some, other, ask };
RateFound uniform_rate(char channel, double p, std::int64_t q, UniformRate& out);

// poisson_build.cpp: the count of a Poisson variable for a word, with the mean in units of 2**-128, the low word first. False where
// only Python can decide it.
bool exact_poisson_count(const std::uint64_t* mean, std::uint64_t word, std::int64_t& count);

}  // namespace sdim_native
