#include "poisson_rate.hpp"

#include "numpy_out.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

// floor(2**192 ln(128 / r)) for r = 64 .. 128.
constexpr uint64_t kLogs[65][3] = {
    {0x40f343267298b62du, 0xc9e3b39803f2f6afu, 0xb17217f7d1cf79abu},
    {0x55ef849634bc62f7u, 0xd60864fd949b4bd3u, 0xad7a02e1b24efd31u},
    {0x91f861d994a55b5bu, 0x8ba4aea614d05700u, 0xa991713433c2b998u},
    {0xa4fc4173c9fb297du, 0xaf6a62a0dec6e072u, 0xa5b7eb7cb860fb88u},
    {0x6dabf5f2fce39097u, 0x0b7efae08e597e16u, 0xa1ecff97c91e267bu},
    {0x26e478cafa523cdcu, 0x30603d87b6df81adu, 0x9e304061b5fda919u},
    {0xf03153c16a18d70au, 0xe549f9aaea3cb5e0u, 0x9a81456cec642e0fu},
    {0xa18b60f79effe60fu, 0xbe1188fbc94e2f14u, 0x96dfaabd86fa1646u},
    {0x87a486e65aa1bcd5u, 0xdf5bb3b60554e151u, 0x934b1089a6dc93c1u},
    {0xf43e45996f12a735u, 0x9b00bf167e95da66u, 0x8fc31afe30b2c6deu},
    {0x452a3c16f46eba80u, 0xbe2ad19415fe25a5u, 0x8c47720791e53313u},
    {0x75f9b1b17c8e1135u, 0x223111a707b6de2cu, 0x88d7c11e3ad53cdcu},
    {0x6b96cfd074a4cffbu, 0xe21f9f89c1ab80b2u, 0x8573b71682a7d21au},
    {0x44ca197570825f7eu, 0x030d58c3f7e2ea1fu, 0x821b05f3b01d6774u},
    {0xa0346f5701224ce6u, 0x4782c92692c60a62u, 0x7ecd62bde92210bfu},
    {0xd73a89809d8c14e3u, 0x2d2381286a075f47u, 0x7b8a855ad04f93fau},
    {0x798d58b260eaf47cu, 0x7e3375b2047fb219u, 0x785228689c9b3653u},
    {0xce55caa642aac37du, 0xf4d3b3d406b6cbf3u, 0x7524091b7be9add7u},
    {0x009afed0c06c34b2u, 0x1f56db28da4d629du, 0x71ffe71d15532491u},
    {0x60bd93686925d7f6u, 0xfa05333643c21421u, 0x6ee5846e038bec2du},
    {0x3a763e82367ec0f8u, 0x56c45dd3e8677470u, 0x6bd4a5492337419du},
    {0xa6460b7eeb35cee5u, 0xbfcebcfa8ee63980u, 0x68cd100893e9e322u},
    {0xc945d3744ba7641au, 0x16bf4983e3860333u, 0x65ce8d0c4d5ab73bu},
    {0xf95573661ecfda07u, 0x0d0c7dc7cfcf793fu, 0x62d8e6a22cb7d28fu},
    {0xce261e6667547cf0u, 0x9bf6d4cb1225e657u, 0x5febe8ef60546fb7u},
    {0x570c938e7cd78a4bu, 0xa4ee3059582cd305u, 0x5d0761db19eec584u},
    {0xc03e9c7248f3fb24u, 0x93ab75d005e19cbbu, 0x5a2b20fa71a85069u},
    {0x530626f2dcff5109u, 0xbeeb734475d89d81u, 0x5756f77d657cbe9au},
    {0x63123557cd015e71u, 0x40b263acb4351104u, 0x548ab81ce28f5f38u},
    {0x3433772f53afe179u, 0xfb4c14c56eeebf99u, 0x51c63709c7106c18u},
    {0x7ac0c1726d83130eu, 0x2d81af57139d42afu, 0x4f0949dcccc60ed5u},
    {0xa430e55c62f70e4au, 0x966f61a3c2383c1cu, 0x4c53c7874d738ec2u},
    {0xc3d243732d50de6au, 0xefadd9db02aa70a8u, 0x49a58844d36e49e0u},
    {0x212a54fffc0c7143u, 0xa8a3dedb6ee57aceu, 0x46fe658d69ae5376u},
    {0xed47f61e125bc51bu, 0xce2d07f1cb7a078eu, 0x445e3a089f91ef78u},
    {0x14d762264f5d8398u, 0xb16ed4e91387d0fau, 0x41c4e181356189cdu},
    {0xb2276e3e4f3d32cau, 0x328337cc050c6d83u, 0x3f3238d96766f2fbu},
    {0x8c134d369bb3322eu, 0x4ec083e860832524u, 0x3ca61dffce202424u},
    {0xf08af63fb79bb8d4u, 0x314921238d10f80fu, 0x3a206fe4cabcf6b0u},
    {0x9f6518808497650cu, 0xd355f6a516d742aau, 0x37a10e7077b15a1du},
    {0xdc622be3d3d16e7bu, 0x57d4ef4b901b99b9u, 0x3527da7915b3c6deu},
    {0x7310540e24d0ff47u, 0x0b141fede8f42fdau, 0x32b4b5b9ee02fe45u},
    {0xf567b6da3dacfd8eu, 0xe698c7a0c3f4c240u, 0x304782caa3478376u},
    {0x9b1bf1155189405fu, 0x0d31ef0f4c9d43f7u, 0x2de02516ead57739u},
    {0x0a8387331559e512u, 0x0525d9f9040c5b4bu, 0x2b7e80d6a87b63f7u},
    {0xdd0c4995f44dd4f4u, 0xaa7edb3c3b2d046du, 0x29227b06676ac1bcu},
    {0x06c033f255a6bb3fu, 0x504696e512b2a1c2u, 0x26cbf9602b202c5fu},
    {0xc8093c63af26e2bdu, 0xe3f4f7d714b59f9eu, 0x247ae25493840348u},
    {0x76a3fb0f092de28du, 0x671683f8e5bd03c7u, 0x222f1d044fc8f7bcu},
    {0x84137707178c49cdu, 0xd82f7a81b1b2523du, 0x1fe89139dbd56594u},
    {0xee75d01d2f5cf839u, 0x07e9c5ccc062faabu, 0x1da727638446a250u},
    {0x9bac4ae3bb539cc0u, 0xf50225c6b4c1cc6eu, 0x1b6ac88dad5b1bdfu},
    {0x35832ff2f17efb9cu, 0x1d5ea3eccd250897u, 0x19335e5d594988aeu},
    {0x23136fa3bbda7523u, 0x6d4cef69917d845cu, 0x1700d30aeac0e0f4u},
    {0x29db793f725783cdu, 0xa7d0b1e10b2f674du, 0x14d3115d207eac5du},
    {0xa35caddb9378bcf7u, 0xa8b1cb4170238b2eu, 0x12aa04a44717a48bu},
    {0xfc6c58ff1ba31cb9u, 0xa3fd9bf503372c12u, 0x108598b59e3a0688u},
    {0x5b58f9a65c1043b4u, 0x6e09f5fe2058d600u, 0x0e65b9e6eed965c3u},
    {0xd181b14dc350cee9u, 0x8be97660a23cc540u, 0x0c4a550a4fd9a19au},
    {0x8379ff1d7b245cefu, 0x4521016bd904dc96u, 0x0a33576a16f1f4c6u},
    {0x706133bc265f030eu, 0x0b9e3aea6c444ef0u, 0x0820aec4f3a22238u},
    {0xeac183ca3d8f7119u, 0xe6d2f9e6059928edu, 0x0612494a3232afa2u},
    {0xbd553ecef136e936u, 0x7c8e8416e71eee69u, 0x0408159624d611d2u},
    {0x1702f8418af62323u, 0x1998b505f3b401e9u, 0x020202aeb11bce25u},
    {0x0000000000000000u, 0x0000000000000000u, 0x0000000000000000u}};

struct Pair128 {
    uint64_t hi, lo;
};

constexpr int kSeries = 40;

// floor(2**192 / k) for k = 2 .. kSeries.
struct Inverses {
    uint64_t w[kSeries + 1][3] = {};

    constexpr Inverses() {
        for (uint64_t k = 2; k <= kSeries; ++k) {
            uint64_t rest = 1;
            for (int i = 5; i >= 0; --i) {
                const uint64_t part = rest << 32;
                w[k][i / 2] |= part / k << (32 * (i % 2));
                rest = part % k;
            }
        }
    }
};

constexpr Inverses kInverses;

constexpr int kNearBits = 14, kNear = 1 << (kNearBits - 7);

// floor(2**192 ln(1 + j / 2**kNearBits)) for j < kNear, from the series with 64 more bits.
struct Logs {
    uint64_t w[kNear][3] = {};

    constexpr Logs() {
        for (uint64_t j = 1; j < kNear; ++j) {
            uint64_t power[4] = {0, 0, 0, j << (64 - kNearBits)}, sum[4] = {};
            for (uint64_t k = 1; k <= 38; ++k) {
                // power / k, then sum + or - it, then power j / 2**kNearBits.
                uint64_t rest = 0, carry = k % 2 == 0;
                for (int i = 7; i >= 0; --i) {
                    const uint64_t digit = rest << 32 | (power[i / 2] >> (32 * (i % 2)) & 0xFFFFFFFFu);
                    rest = digit % k;
                    term[i / 2] = (i % 2 ? 0 : term[i / 2]) | digit / k << (32 * (i % 2));
                }
                for (int i = 0; i < 4; ++i) {
                    const uint64_t t = k % 2 ? term[i] : ~term[i], u = sum[i] + carry;
                    carry = u < carry;
                    sum[i] = u + t;
                    carry += sum[i] < t;
                }
                carry = 0;
                for (int i = 0; i < 4; ++i) {
                    uint64_t lo = 0, hi = 0;
                    mul_wide(power[i], j << (64 - kNearBits), lo, hi);
                    if (i) {
                        power[i - 1] = lo + carry;
                        hi += power[i - 1] < lo;
                    }
                    carry = hi;
                }
                power[3] = carry;
            }
            for (int i = 0; i < 3; ++i) {
                w[j][i] = sum[i + 1];
            }
        }
    }

private:
    uint64_t term[4] = {};
};

constexpr Logs kLogsNear;

inline void add_to(uint64_t* x, const uint64_t* y) {
    uint64_t carry = 0;
    for (int i = 0; i < 3; ++i) {
        const uint64_t t = x[i] + carry;
        carry = t < carry;
        x[i] = t + y[i];
        carry += x[i] < t;
    }
}

// x = floor(floor(x m / 2**64) / 2**down) for 0 < down < 64.
inline void scale(uint64_t* x, uint64_t m, int down) {
    uint64_t lo, hi, carry;
    mul_wide(x[0], m, lo, carry);
    for (int i = 1; i < 3; ++i) {
        mul_wide(x[i], m, lo, hi);
        x[i - 1] = lo + carry;
        carry = hi + (x[i - 1] < lo);
    }
    x[2] = carry;
    x[0] = x[0] >> down | x[1] << (64 - down);
    x[1] = x[1] >> down | x[2] << (64 - down);
    x[2] >>= down;
}

// -2**192 ln(1 - m 2**-e) for 0 < m 2**-e < 2**-5. It is at most 8 too small and never too large.
Three log_series(uint64_t m, int e) {
    const int shift = std::countl_zero(m), down = e + shift - 64;   // the number is (m << shift) / 2**64 / 2**down
    m <<= shift;
    Three y{};
    if (down >= 192) {
        return y;
    }
    // The number itself, whose lowest bits can be below 2**-192.
    const int low = 128 - down;
    if (low >= 0) {
        y.w[low / 64] = m << (low % 64);
        if (low % 64) {
            y.w[low / 64 + 1] = m >> (64 - low % 64);
        }
    } else {
        y.w[0] = m >> -low;
    }
    if (down >= 64) {
        // The square matters down to 2**-192, and a third of the cube is below that.
        uint64_t lo, hi;
        mul_wide(m, m, lo, hi);
        const int by = 2 * down - 127;      // half of the square is hi / 2**by in units of 2**-192
        const uint64_t square[3] = {by < 64 ? hi >> by : 0, 0, 0};
        add_to(y.w, square);
        return y;
    }
    // x (x (1/2 + x (1/3 + ...))), until a term is below 2**-196. The sum from 1/k on is multiplied by x**k later, so it
    // needs only the bits above 2**(k down - 192), one limb first, then two, then three.
    int k = std::min(kSeries, 196 / down + 1);
    uint64_t sum[3] = {0, 0, kInverses.w[k][2]};
    for (--k; k * down >= 128 && k >= 2; --k) {
        uint64_t lo, hi;
        mul_wide(sum[2], m, lo, hi);
        sum[2] = (hi >> down) + kInverses.w[k][2];
    }
    for (; k * down >= 64 && k >= 2; --k) {
        uint64_t lo, hi, low_hi;
        mul_wide(sum[1], m, lo, low_hi);
        mul_wide(sum[2], m, lo, hi);
        lo += low_hi;
        hi += lo < low_hi;
        const uint64_t part = lo >> down | hi << (64 - down);
        sum[1] = part + kInverses.w[k][1];
        sum[2] = (hi >> down) + kInverses.w[k][2] + (sum[1] < part);
    }
    for (; k >= 2; --k) {
        scale(sum, m, down);
        add_to(sum, kInverses.w[k]);
    }
    scale(sum, m, down);
    scale(sum, m, down);
    add_to(y.w, sum);
    return y;
}

// x = floor(floor(x m / 2**64) / 2**down) for 0 < down < 64.
inline void scale(Pair128& x, uint64_t m, int down) {
    uint64_t lo, hi, low_hi;
    mul_wide(x.lo, m, lo, low_hi);
    mul_wide(x.hi, m, lo, hi);
    lo += low_hi;
    hi += lo < low_hi;
    x.lo = lo >> down | hi << (64 - down);
    x.hi = hi >> down;
}

inline void add_to(Pair128& x, uint64_t hi, uint64_t lo) {
    x.lo += lo;
    x.hi += hi + (x.lo < lo);
}

}  // namespace

bool close_rate(double p, Three& out) {
    if (!(p >= 0x1p-30 && p < 0x1p-7)) {
        return false;
    }
    const auto bits = std::bit_cast<uint64_t>(p);
    uint64_t m = (bits & ((uint64_t{1} << 52) - 1)) | uint64_t{1} << 52;
    int e = 1075 - static_cast<int>(bits >> 52);    // p = m / 2**e
    const int zeros = std::min(std::countr_zero(m), e - kNearBits);
    m >>= zeros;
    e -= zeros;
    Pair128 y{0, 0};
    // The first step of exact_rate, for every p of at least 2**-11, since e <= 63 there. So the series starts below 2**-11.
    if (const uint64_t c = e < 64 ? m >> (e - kNearBits) : 0) {
        m = m * ((uint64_t{1} << kNearBits) + c) - (c << e);
        e += kNearBits;
        y = {kLogsNear.w[c][2], kLogsNear.w[c][1]};
    }
    if (m) {
        // -ln(1 - x) for x = m / 2**e, as in log_series with a limb less. Here 11 <= down <= 64 + 53.
        const int shift = std::countl_zero(m), down = e + shift - 64;
        m <<= shift;
        if (down >= 64) {
            // Half of the square is below 2**-128.
            add_to(y, 0, down < 128 ? m >> (down - 64) : 0);
        } else {
            add_to(y, m >> down, m << (64 - down));
            // x + x (x (1/2 + x (1/3 + ... + x / 8))), where x < 2**-11. One limb does for the sum from 1/3 on: it is at
            // most 3 / 2**64 too small, so the end at most 3 / 2**97, and the terms after the last are below 2**-101. The
            // same steps for every probability cost less than a loop whose end the processor cannot predict.
            uint64_t sum = kInverses.w[8][2], lo, hi;
            for (int k = 7; k >= 3; --k) {
                mul_wide(sum, m, lo, hi);
                sum = (hi >> down) + kInverses.w[k][2];
            }
            mul_wide(sum, m, lo, hi);
            Pair128 rest{hi >> down | uint64_t{1} << 63, lo >> down | hi << (64 - down)};
            scale(rest, m, down);
            scale(rest, m, down);
            add_to(y, rest.hi, rest.lo);
        }
    }
    out = {{y.lo, y.hi, 0}};
    return true;
}

namespace {

// -ln(1 - p) for p in (0, 1): a whole part and `y` in units of 2**-192. The logarithm is at least that and at most `unsure`
// units more. False if the numbers here do not give it.
bool long_rate(double p, Three& y, uint64_t& whole, uint64_t& unsure) {
    const auto bits = std::bit_cast<uint64_t>(p);
    const int field = static_cast<int>(bits >> 52);
    uint64_t m = (bits & ((uint64_t{1} << 52) - 1)) | (field ? uint64_t{1} << 52 : 0);
    int e = 1075 - std::max(field, 1);      // p = m / 2**e
    const int zeros = std::countr_zero(m);
    m >>= zeros;
    e -= zeros;
    whole = 0;
    unsure = 10;        // 8 of the series and 1 of the table
    if (p < 0x1p-7) {
        const int first = e > kNearBits && e < 64 ? static_cast<int>(m >> (e - kNearBits)) : 0;
        if (first) {
            // With c = first / 2**kNearBits <= p, (1 - p)(1 + c) = 1 - x, and x < 2**-13 is a number over
            // 2**(e + kNearBits) of at most 64 bits.
            const auto c = static_cast<uint64_t>(first);
            y = log_series(m * ((uint64_t{1} << kNearBits) + c) - (c << e), e + kNearBits);
            add_to(y.w, kLogsNear.w[c]);
        } else {
            y = log_series(m, e);
        }
    } else {
        // 1 - p = u / 2**s with 1 <= u < 2, and u r = 128 (1 - x) for the largest r that keeps x >= 0. Here e <= 59.
        const uint64_t left = (uint64_t{1} << e) - m;
        const int up = std::countl_zero(left), s = up + e - 63;
        const uint64_t u = left << up;
        uint64_t r = (uint64_t{1} << 38) / ((u >> 32) + 1), lo, hi;
        mul_wide(u, r + 1, lo, hi);
        r += hi < 64 || (hi == 64 && lo == 0);
        const uint64_t rest = uint64_t{0} - u * r;      // x 2**70
        y = rest ? log_series(rest, 70) : Three{};
        // s ln 2 - ln(128 / r) + y, in four limbs of which the highest is the whole part.
        uint64_t carry = 0, borrow = 0, sum[4];
        for (int i = 0; i < 3; ++i) {
            mul_wide(kLogs[0][i], static_cast<uint64_t>(s), lo, hi);
            sum[i] = lo + carry;
            carry = hi + (sum[i] < lo);
        }
        sum[3] = carry;
        for (int i = 0; i < 4; ++i) {
            const uint64_t t = (i < 3 ? kLogs[r - 64][i] : 0) + borrow;
            borrow = t < borrow;
            borrow += sum[i] < t;
            sum[i] -= t;
        }
        const Three before = y;
        std::copy(sum, sum + 3, y.w);
        add_to(y.w, before.w);
        const bool over = y.w[2] != before.w[2] ? y.w[2] < before.w[2]
                                                : y.w[1] != before.w[1] ? y.w[1] < before.w[1] : y.w[0] < before.w[0];
        whole = sum[3] + over;
        unsure = 80;        // s <= 60 floors, and those of the other terms
        if (y.w[0] == 0) {
            return false;   // the second logarithm is too small by less than 1, so y can be too large by that
        }
        --y.w[0];
    }
    return true;
}

// The first 128 bits after the point, if the error cannot change them.
bool floor_of(const Three& y, uint64_t whole, uint64_t unsure, uint64_t doubt, Three& out) {
    if (y.w[0] > ~uint64_t{0} - unsure - std::min(doubt, ~uint64_t{0} - unsure)) {
        return false;
    }
    out = {{y.w[1], y.w[2], whole}};
    return true;
}

// The product of two numbers below 1 in units of 2**-192, rounded down.
Three product(const Three& a, const Three& b) {
    uint64_t sum[6] = {};
    for (int i = 0; i < 3; ++i) {
        uint64_t carry = 0;
        for (int j = 0; j < 3; ++j) {
            uint64_t lo, hi;
            mul_wide(a.w[i], b.w[j], lo, hi);
            lo += carry;
            hi += lo < carry;
            sum[i + j] += lo;
            carry = hi + (sum[i + j] < lo);
        }
        sum[i + 3] = carry;
    }
    return {{sum[3], sum[4], sum[5]}};
}

// a / n rounded down, for n < 2**32.
Three quotient(const Three& a, uint64_t n) {
    Three out{};
    uint64_t rest = 0;
    for (int i = 2; i >= 0; --i) {
        const uint64_t high = rest << 32 | a.w[i] >> 32;
        const uint64_t low = (high % n) << 32 | (a.w[i] & 0xFFFFFFFFu);
        out.w[i] = (high / n) << 32 | low / n;
        rest = low % n;
    }
    return out;
}

}  // namespace

bool exact_rate(double p, Three& out, uint64_t doubt) {
    out = {};
    if (!(p >= 0.0 && p < 1.0)) {
        return false;
    }
    if (p == 0.0) {
        return true;
    }
    Three y;
    uint64_t whole, unsure;
    return long_rate(p, y, whole, unsure) && floor_of(y, whole, unsure, doubt, out);
}

namespace {

// long_rate for x = hi / 2**64 + lo / 2**128 > 0.
bool long_rate(uint64_t hi, uint64_t lo, Three& y, uint64_t& whole, uint64_t& unsure) {
    // x = p + z, where p has the first 53 bits of x. Then 1 - x = (1 - p)(1 - t) with t = z / (1 - p).
    const int zeros = hi ? std::countl_zero(hi) : 64 + std::countl_zero(lo);
    const uint64_t top = zeros >= 64 ? lo << (zeros - 64) : zeros ? hi << zeros | lo >> (64 - zeros) : hi;
    const uint64_t kept = top >> 11 << 11;
    const auto p = std::bit_cast<double>(static_cast<uint64_t>(1022 - zeros) << 52 | (kept << 1) >> 12);
    const uint64_t p_hi = zeros >= 64 ? 0 : kept >> zeros;
    const uint64_t p_lo = zeros >= 64 ? kept >> (zeros - 64) : zeros ? kept << (64 - zeros) : 0;
    uint64_t z_hi = hi - p_hi - (lo < p_lo), z_lo = lo - p_lo;
    if (!long_rate(p, y, whole, unsure)) {
        return false;
    }
    if (z_hi | z_lo) {
        // The 192 bits of t after the point, one at a time. d = 1 - p in units of 2**-128 is below 2**128, since p > 0.
        const uint64_t d_lo = uint64_t{0} - p_lo, d_hi = uint64_t{0} - p_hi - (p_lo != 0);
        Three t{};
        for (int bit = 191; bit >= 0; --bit) {
            const bool over = z_hi >> 63;
            z_hi = z_hi << 1 | z_lo >> 63;
            z_lo <<= 1;
            if (over || z_hi > d_hi || (z_hi == d_hi && z_lo >= d_lo)) {
                z_hi -= d_hi + (z_lo < d_lo);
                z_lo -= d_lo;
                t.w[bit >> 6] |= uint64_t{1} << (bit & 63);
            }
        }
        if (t.w[2] >> 24) {
            return false;       // t is at least 2**-40, which needs x close to 1
        }
        // t + t**2 / 2 + t**3 / 3 + t**4 / 4 and less than 2**-202 more. Every number is rounded down. A power is at most 2
        // units too small, so a quotient is at most 2 and the sum of the four at most 7, and 8 with the rest.
        const Three square = product(t, t), cube = product(square, t);
        uint64_t carry = 0;
        for (const Three& term : {t, quotient(square, 2), quotient(cube, 3), quotient(product(cube, t), 4)}) {
            const uint64_t before = y.w[2];
            add_to(y.w, term.w);
            // The sum of the terms is far below 1, so the highest limb gets smaller only if a whole one is reached.
            carry += y.w[2] < before;
        }
        whole += carry;
        unsure += 8;
    }
    return true;
}

}  // namespace

bool exact_rate(uint64_t hi, uint64_t lo, Three& out, uint64_t doubt) {
    out = {};
    if (!(hi | lo)) {
        return true;
    }
    Three y;
    uint64_t whole, unsure;
    return long_rate(hi, lo, y, whole, unsure) && floor_of(y, whole, unsure, doubt, out);
}

bool exact_rate_between(uint64_t a_hi, uint64_t a_lo, uint64_t b_hi, uint64_t b_lo, Three& out) {
    if (!(b_hi | b_lo)) {
        return exact_rate(a_hi, a_lo, out);
    }
    out = {};
    Three y, less;
    uint64_t whole, unsure, less_whole, less_unsure;
    if (!long_rate(a_hi, a_lo, y, whole, unsure) || !long_rate(b_hi, b_lo, less, less_whole, less_unsure)) {
        return false;
    }
    // The least that the difference can be: y - less - less_unsure.
    uint64_t borrow = less_unsure;
    for (int j = 0; j < 3; ++j) {
        const uint64_t x = y.w[j], part = x - less.w[j];
        y.w[j] = part - borrow;
        borrow = (x < less.w[j]) + (part < borrow);
    }
    if (whole < less_whole + borrow) {
        return false;
    }
    return floor_of(y, whole - less_whole - borrow, unsure + less_unsure, 0, out);
}

Three without_zero(const Three& x, uint64_t q) {
    Three out{};
    if (q == 2) {
        out.w[0] = x.w[0] >> 1 | x.w[1] << 63;
        out.w[1] = x.w[1] >> 1 | x.w[2] << 63;
        out.w[2] = x.w[2] >> 1;
        return out;
    }
    // x - ceil(x / q), digits of 32 bits.
    uint64_t rest = 0, part[3] = {};
    for (int i = 5; i >= 0; --i) {
        const uint64_t digit = rest << 32 | static_cast<uint32_t>(x.w[i / 2] >> (32 * (i % 2)));
        part[i / 2] |= digit / q << (32 * (i % 2));
        rest = digit % q;
    }
    uint64_t borrow = rest != 0;
    for (int i = 0; i < 3; ++i) {
        const uint64_t t = part[i] + borrow;
        borrow = t < borrow;
        borrow += x.w[i] < t;
        out.w[i] = x.w[i] - t;
    }
    return out;
}

void bind_poisson_rate(nb::module_& m) {
    using Doubles = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    m.def("poisson_rates", [](Doubles p, uint64_t doubt) {
        const size_t n = p.shape(0);
        RawArray<uint64_t> limbs(3 * n);
        RawArray<uint8_t> settled(n);
        for (size_t i = 0; i < n; ++i) {
            Three rate;
            settled[i] = exact_rate(p.data()[i], rate, doubt);
            std::copy(rate.w, rate.w + 3, limbs.data.get() + 3 * i);
        }
        return nb::make_tuple(numpy_array<uint64_t>(std::move(limbs), n, 3), numpy_array<uint8_t>(std::move(settled), n));
    }, "probabilities"_a, "doubt"_a = 0);
    // The same for x = x[i][0] / 2**128 + x[i][1] / 2**64, for sums of probabilities that no double holds.
    m.def("poisson_sum_rates", [](nb::ndarray<const uint64_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> x,
                                  uint64_t doubt) {
        const size_t n = x.shape(0);
        RawArray<uint64_t> limbs(3 * n);
        RawArray<uint8_t> settled(n);
        for (size_t i = 0; i < n; ++i) {
            Three rate{};
            settled[i] = exact_rate(x.data()[2 * i + 1], x.data()[2 * i], rate, doubt);
            std::copy(rate.w, rate.w + 3, limbs.data.get() + 3 * i);
        }
        return nb::make_tuple(numpy_array<uint64_t>(std::move(limbs), n, 3), numpy_array<uint8_t>(std::move(settled), n));
    }, "x"_a, "doubt"_a = 0);
    // The same for close_rate. A probability that it does not take is not settled.
    m.def("poisson_close_rates", [](Doubles p) {
        const size_t n = p.shape(0);
        RawArray<uint64_t> limbs(3 * n);
        RawArray<uint8_t> taken(n);
        for (size_t i = 0; i < n; ++i) {
            Three rate{};
            taken[i] = close_rate(p.data()[i], rate);
            std::copy(rate.w, rate.w + 3, limbs.data.get() + 3 * i);
        }
        return nb::make_tuple(numpy_array<uint64_t>(std::move(limbs), n, 3), numpy_array<uint8_t>(std::move(taken), n));
    }, "probabilities"_a);
}

}  // namespace sdim_native
