// Exact rates of the noise events of docs/design/noise-events.md, the native twin of sdim._poisson_rates.subgroup_rate.
#pragma once

#include <nanobind/nanobind.h>

#include <cstdint>

namespace sdim_native {

constexpr void mul_wide(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) {
#if defined(__GNUC__) && defined(__SIZEOF_INT128__)
    const auto p = static_cast<unsigned __int128>(a) * b;
    lo = static_cast<uint64_t>(p);
    hi = static_cast<uint64_t>(p >> 64);
#else
    const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, b0 = b & 0xFFFFFFFFu, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    lo = (mid << 32) | (p00 & 0xFFFFFFFFu);
    hi = a1 * b1 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

// A rate in units of 2**-128, the lowest limb first.
struct Three {
    uint64_t w[3];
};

// The rate of a mechanism that adds a uniform element of a group with probability p, floor(-2**128 ln(1 - p)). It uses
// integers only. False, with a rate of 0, if p is not in [0, 1) or if 192 bits after the point do not settle the floor.
// Then the caller has to ask Python. Tests set `doubt`, which adds to the possible error in units of 2**-192, since a floor
// that is not settled is too rare to be found.
bool exact_rate(double p, Three& rate, uint64_t doubt = 0);

// The same for x = hi / 2**64 + lo / 2**128, such as a sum of doubles. Also false where x is close to 1.
bool exact_rate(uint64_t hi, uint64_t lo, Three& rate, uint64_t doubt = 0);

// floor(2**128 (ln(1 - b) - ln(1 - a))) for a = a_hi / 2**64 + a_lo / 2**128 and b < a in the same form. False where exact_rate is.
bool exact_rate_between(uint64_t a_hi, uint64_t a_lo, uint64_t b_hi, uint64_t b_lo, Three& rate);

// A number that is at most the rate of exact_rate(p) and less than kClose below it, for p in [2**-30, 2**-7). False for any
// other p. The rates of two such p differ by more than 2**44.
constexpr uint64_t kClose = uint64_t{1} << 34;
bool close_rate(double p, Three& rate);

// floor(rate (q - 1) / q) for q < 2**31, the rate without the events that add zero in a group of q elements.
Three without_zero(const Three& rate, uint64_t q);

// Adds poisson_rates, poisson_sum_rates and poisson_close_rates, exact_rate and close_rate for an array.
void bind_poisson_rate(nanobind::module_& m);

}  // namespace sdim_native
