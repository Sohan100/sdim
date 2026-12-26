// noise_rates.hpp for the noise of a circuit.
#include "noise_rates.hpp"

#include "compile.hpp"
#include "poisson_rate.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <string>

namespace nb = nanobind;

namespace sdim_native {
namespace {

// p / (1 - q**-rank) for 2**-200 < p < 1, the double nearest to the exact number, half to even.
double uniform_share(double p, std::int64_t q, int rank) {
    std::uint64_t others = 1;       // q**rank - 1, or 2**55 for all above it
    constexpr std::uint64_t kMany = std::uint64_t{1} << 55;
    for (int i = 0; i < rank && others < kMany; ++i) {
        others = others > kMany / static_cast<std::uint64_t>(q) ? kMany : others * static_cast<std::uint64_t>(q);
    }
    if (others >= kMany) return p;  // it adds less than a quarter of the last bit
    --others;
    int exponent;
    const auto m = static_cast<std::uint64_t>(std::ldexp(std::frexp(p, &exponent), 53));
    // m * q**rank / others = m + m / others, below 2**54
    std::uint64_t whole = m + m / others;
    const std::uint64_t rest = m % others;
    if (whole >> 53 == 0) {
        whole += 2 * rest > others || (2 * rest == others && (whole & 1));
        return std::ldexp(static_cast<double>(whole), exponent - 53);
    }
    const bool half = whole & 1;
    whole >>= 1;
    whole += half && (rest || (whole & 1));
    return std::ldexp(static_cast<double>(whole), exponent - 52);
}

nb::object rate_for_tests(const std::string& channel, double p, std::int64_t q) {
    UniformRate r;
    switch (uniform_rate(channel.size() == 1 ? channel[0] : 0, p, q, r)) {
        case RateFound::none: return nb::none();
        case RateFound::other: return nb::bool_(false);
        case RateFound::ask: return nb::str("ask");
        default: return nb::make_tuple(r.form, r.low, r.high, r.rate_class, r.rank, r.phase);
    }
}

nb::object count_for_tests(std::uint64_t low, std::uint64_t middle, std::uint64_t high, std::uint64_t word) {
    const std::uint64_t mean[3] = {low, middle, high};
    std::int64_t count = 0;
    return exact_poisson_count(mean, word, count) ? nb::object(nb::int_(count)) : nb::none();
}

}  // namespace

RateFound uniform_rate(char channel, double p, std::int64_t q, UniformRate& out) {
    // FLIP, PHASE, ONE and TWO of sdim._frame_draws
    if (channel == 'f' || channel == 'p') {
        out.form = channel == 'p', out.rank = 1;
    } else if (channel == 'd' || channel == '2') {
        out.form = channel == '2' ? 3 : 2, out.rank = channel == '2' ? 4 : 2;
    } else {
        return RateFound::ask;
    }
    if (q < 2 || q >= std::int64_t{1} << 31) return RateFound::ask;
    if (p <= 0) return RateFound::none;
    if (!(p < 1.0)) return RateFound::other;        // NaN too
    if (p < 0x1p-200) return RateFound::none;       // the rate rounds to 0
    const double share = uniform_share(p, q, out.rank);
    if (share >= 1.0) return RateFound::other;
    Three rate;
    if (!exact_rate(share, rate)) return RateFound::ask;
    if (out.rank == 1) rate = without_zero(rate, static_cast<std::uint64_t>(q));
    if ((rate.w[0] | rate.w[1] | rate.w[2]) == 0) return RateFound::none;
    if (rate.w[2] || rate.w[1] >> 63) return RateFound::other;
    out.phase = channel == 'p';
    out.low = rate.w[0];
    out.high = rate.w[1];
    const std::uint64_t low = out.low - 1, high = out.high - (out.low == 0);        // rate - 1
    out.rate_class = high ? 64 + std::bit_width(high) : std::bit_width(low);
    return RateFound::some;
}

void bind_noise_rates(nb::module_& m) {
    m.def("uniform_rate", &rate_for_tests, nb::arg("channel"), nb::arg("p"), nb::arg("q"));
    m.def("exact_poisson_count", &count_for_tests, nb::arg("low"), nb::arg("middle"), nb::arg("high"), nb::arg("word"));
}

}  // namespace sdim_native
