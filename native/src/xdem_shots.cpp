// The shots of an xdem file whose fired lines hold a rotation or an x field: XdemModel.sample after
// the lines that fire are drawn, with the rows and the coins of the numba kernels of
// sdim/_magic_xdem_kernel.py bit for bit.
//
// A line is three bit sets: its shift of the readout, the axes with an odd exponent, and the axes
// that it turns over (line_masks). The lines of a shot compose with word operations, and the coins
// and the shift by half weights depend on the odd axes of the shot alone. They are worked out in the
// space of the gauges: for gauge k the sum of the images of the odd axes that hold k, the sum of their
// gauge sets, and the set of these axes. All three are linear in the set of odd axes, so a line keeps
// its share and a shot adds the shares of its lines. The reduced echelon form of the coins is unique,
// and a shot is the element of its coset whose pivots equal the drawn coins, so no choice made on the
// way shows in a row.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string_view.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "cpu.hpp"
#include "u128.hpp"
#include "xdem_coins.hpp"
#include "xdem_shots.hpp"

namespace nb = nanobind;

namespace {

// ------------------------------------------------------------------- NumPy's draw without replacement
// bitgen_t of numpy/random/bitgen.h, the public layout behind the capsule of a bit generator.
struct BitGen {
    void* state;
    uint64_t (*next_uint64)(void*);
    uint32_t (*next_uint32)(void*);
    double (*next_double)(void*);
    uint64_t (*next_raw)(void*);

    // random_bounded_uint64 for a bound below 2**32 - 1: a uniform integer in [0, top], by Lemire's method.
    uint64_t upto(uint32_t top) const {
        if (!top) return 0;
        const uint32_t range = top + 1;
        uint64_t m = uint64_t{next_uint32(state)} * range;
        if (static_cast<uint32_t>(m) < range) {
            const uint32_t least = (UINT32_MAX - top) % range;
            while (static_cast<uint32_t>(m) < least) m = uint64_t{next_uint32(state)} * range;
        }
        return m >> 32;
    }

    // Swaps the elements n - 1 down to `from` with one at or before them.
    void shuffle(int64_t* data, int64_t n, int64_t from) const {
        for (int64_t i = n - 1; i >= from; --i) std::swap(data[i], data[upto(static_cast<uint32_t>(i))]);
    }
};

// Generator.choice(shots, size=k, replace=False) into the range of each line of `bad`, one after the other.
void xdem_redraw(nb::capsule generator, nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> hits,
                 nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> first,
                 nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> bad, int64_t shots) {
    if (!generator.name() || std::strcmp(generator.name(), "BitGenerator") || shots < 1 || shots >= int64_t{UINT32_MAX})
        throw nb::value_error("xdem_redraw: invalid generator or shots");
    const BitGen& gen = *static_cast<const BitGen*>(generator.data());
    for (size_t b = 0; b < bad.shape(0); ++b) {
        const int64_t i = bad.data()[b];
        if (i < 0 || static_cast<size_t>(i) + 1 >= first.shape(0)) throw nb::value_error("xdem_redraw: invalid line");
        const int64_t from = first.data()[i], to = first.data()[i + 1];
        if (from < 0 || to < from || static_cast<size_t>(to) > hits.shape(0) || to - from > shots)
            throw nb::value_error("xdem_redraw: invalid range");
    }
    const nb::gil_scoped_release release;
    std::vector<uint64_t> seen;
    std::vector<int64_t> all;
    for (size_t b = 0; b < bad.shape(0); ++b) {
        const int64_t i = bad.data()[b], count = first.data()[i + 1] - first.data()[i];
        int64_t* const out = hits.data() + first.data()[i];
        if (!count) continue;
        if (shots > 10000 && count > shots / 50) {
            all.resize(static_cast<size_t>(shots));
            std::iota(all.begin(), all.end(), int64_t{0});
            gen.shuffle(all.data(), shots, std::max<int64_t>(shots - count, 1));
            std::copy(all.end() - count, all.end(), out);
            continue;
        }
        // Floyd's method with a table of more than 1.2 count places, then a shuffle.
        const uint64_t mask = std::bit_ceil(static_cast<uint64_t>(1.2 * static_cast<double>(count)) + 1) - 1;
        constexpr uint64_t kFree = ~uint64_t{0};
        seen.assign(mask + 1, kFree);
        const auto place = [&](uint64_t v) {
            uint64_t at = v & mask;
            while (seen[at] != kFree && seen[at] != v) at = (at + 1) & mask;
            return at;
        };
        for (int64_t j = shots - count; j < shots; ++j) {
            uint64_t v = gen.upto(static_cast<uint32_t>(j)), at = place(v);
            if (seen[at] == v) at = place(v = static_cast<uint64_t>(j));
            seen[at] = v;
            out[j - shots + count] = static_cast<int64_t>(v);
        }
        gen.shuffle(out, count, 1);
    }
}

// A plain compact model often repeats the same small error rates across many lines.
// Keep the line order of Generator.binomial(shots, p), including its calls to the
// generator. A separate CDF per rate lets many draws reuse the same recurrence.
struct Binomial {
    static constexpr unsigned bins = 512;
    static constexpr int interior = 128;  // The low seven bits hold a count below 86.
    static constexpr double margin = 1e-10;
    double p;
    // With mean < 30 the last inversion step is below 30 + 10 * sqrt(31).
    double cdf[88];
    uint8_t start[bins];
    int last;

    void prepare(int n, double rate) {
        p = rate;
        const double mean = n * p;
        if (mean >= 30) {
            last = -1;  // ask the same generator for the whole draw
            return;
        }
        const double q = 1 - p;
        last = std::min(n, static_cast<int>(mean + 10 * std::sqrt(mean * q + 1)));
        cdf[0] = -1;
        double term = cdf[1] = std::exp(n * std::log(q));
        for (int k = 1; k <= last; ++k) {
            term = ((n - k + 1) * p * term) / (k * q);
            cdf[k + 1] = cdf[k] + term;
        }
        int k = 0;
        for (unsigned b = 0; b < bins; ++b) {
            while (k < last && b * (1. / bins) > cdf[k + 1]) ++k;
            // A bucket wholly inside the safe interval needs no further boundary checks.
            const bool safe = b * (1. / bins) - cdf[k] > margin && cdf[k + 1] - (b + 1) * (1. / bins) > margin;
            start[b] = static_cast<uint8_t>(k | (safe ? interior : 0));
        }
    }

    int bucket(double u) const { return start[static_cast<unsigned>(u * bins)]; }

    int invert(double u) const {
        int k = bucket(u);
        if (k & interior) return k - interior;
        while (k < last && u > cdf[k + 1]) ++k;
        // NumPy subtracts terms from u. Replay in NumPy for a draw close
        // to either rounding boundary, or past its inversion cut-off.
        if ((cdf[k + 1] - u <= margin) | (u - cdf[k] <= margin)) return -1;
        return k;
    }
};

using Probabilities = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Offsets = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Immutable once published. A retained alias can still edit the probability array,
// so compare all its bits before reusing the line IDs. Laws depend on the shot count.
struct RateIndex {
    static constexpr size_t limit = 64;
    uint64_t bits[limit]{};
    size_t used = 0;
    std::vector<uint8_t> which;

    // Count large means during validation. Keeping a histogram on the first
    // draw adds a store per line even for a model sampled only once.
    bool matches(const Probabilities& p, int shots, size_t& delegated) const {
        if (which.size() != p.shape(0)) return false;
        uint8_t large[limit];
        for (size_t i = 0; i < used; ++i)
            large[i] = shots * std::bit_cast<double>(bits[i]) >= 30.;
        uint64_t changed = 0;
        if (std::none_of(large, large + used, [](uint8_t flag) { return flag != 0; })) {
            // No frequency limit to check, but an alias can still have changed any rate.
            for (size_t i = 0; i < which.size(); ++i)
                changed |= std::bit_cast<uint64_t>(p.data()[i]) ^ bits[which[i]];
            return !changed;
        }
        for (size_t i = 0; i < which.size(); ++i) {
            changed |= std::bit_cast<uint64_t>(p.data()[i]) ^ bits[which[i]];
            delegated += large[which[i]];
        }
        return !changed;
    }

    bool build(const Probabilities& p, int shots, Binomial* laws);
};

bool RateIndex::build(const Probabilities& p, int shots, Binomial* laws) {
    // Most visits find a known positive rate. Keep this search independent
    // of the larger inversion tables. The high bit marks a delegated draw.
    double rates[256]{};
    uint8_t indices[256];
    const size_t n = p.shape(0);
    size_t delegated = 0;
    which.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double v = p.data()[i];
        if (!(v > 0 && v <= .5)) return false;
        const uint64_t key = std::bit_cast<uint64_t>(v);
        unsigned slot = static_cast<unsigned>(((key ^ (key >> 31)) * UINT64_C(11400714819323198485)) >> 56);
        while (rates[slot] && rates[slot] != v) slot = (slot + 1) & 255;
        if (!rates[slot]) {
            if (used == limit) return false;
            bits[used] = key;
            laws[used].prepare(shots, v);
            rates[slot] = v;
            indices[slot] = static_cast<uint8_t>(used | (laws[used].last < 0 ? 128 : 0));
            ++used;
        }
        const uint8_t index = indices[slot];
        if ((index & 128) && ++delegated > n / 32) return false;
        which[i] = index & 127;
    }
    return true;
}

bool valid_count_buffers(int shots, Probabilities p, Offsets out) {
    const size_t n = p.shape(0);
    const auto a = reinterpret_cast<uintptr_t>(p.data()), b = reinterpret_cast<uintptr_t>(out.data());
    if (shots < 2 || shots > 12000 || !n || n >= SIZE_MAX / sizeof(int64_t) || n + 1 != out.shape(0) ||
        n > static_cast<uint64_t>(INT64_MAX) / shots || a % alignof(double) || b % alignof(int64_t) ||
        (a <= b ? b - a < n * sizeof(double) : a - b < (n + 1) * sizeof(int64_t))) return false;
    return true;
}

// On a warm, all-inversion table an accepted draw consumes exactly one
// PCG64 word per line. Only boundary buckets need the floating-point uniform.
// Work on a copy of the public state, leaving NumPy to advance on success.
bool pcg_offsets(int shots, Probabilities p, Offsets out, const RateIndex& index,
                 uint64_t lo, uint64_t hi, uint64_t inc_lo, uint64_t inc_hi) {
    if (!valid_count_buffers(shots, p, out)) return false;
    for (size_t i = 0; i < index.used; ++i)
        if (shots * std::bit_cast<double>(index.bits[i]) >= 30) return false;
    size_t delegated = 0;
    if (!index.matches(p, shots, delegated) || delegated) return false;
    std::unique_ptr<Binomial[]> laws(new Binomial[RateIndex::limit]);
    for (size_t i = 0; i < index.used; ++i) {
        laws[i].prepare(shots, std::bit_cast<double>(index.bits[i]));
        if (laws[i].last < 0) return false;
    }
    using U128 = sdim_native::U128;
    constexpr U128 multiplier = (U128{0x2360ed051fc65da4ULL} << 64) | 0x4385df649fccf645ULL;
    U128 state = (U128{hi} << 64) | lo;
    const U128 inc = (U128{inc_hi} << 64) | inc_lo;
    const auto next = [&]() {
        state = state * multiplier + inc;
        return std::rotr(static_cast<uint64_t>(state ^ (state >> 64)), static_cast<int>(static_cast<uint64_t>(state >> 122)));
    };
    const auto unit = [](uint64_t word) { return static_cast<double>(word >> 11) * 0x1p-53; };
    // floor(unit(word) * 512) is exactly the high nine bits.
    static_assert(Binomial::bins == 512);
    const size_t n = p.shape(0);
    const auto& which = index.which;
    int64_t total = 0;
    out.data()[0] = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint64_t words[4] = {next(), next(), next(), next()};
        int k[4];
        for (size_t j = 0; j < 4; ++j) k[j] = laws[which[i + j]].start[words[j] >> 55];
        if (!(k[0] & k[1] & k[2] & k[3] & Binomial::interior)) {
            for (size_t j = 0; j < 4; ++j) {
                if (k[j] & Binomial::interior) continue;
                k[j] = laws[which[i + j]].invert(unit(words[j]));
                if (k[j] < 0) return false;
            }
        }
        for (size_t j = 0; j < 4; ++j) {
            total += k[j] & (Binomial::interior - 1);
            out.data()[i + j + 1] = total;
        }
    }
    for (; i < n; ++i) {
        const int k = laws[which[i]].invert(unit(next()));
        if (k < 0) return false;
        total += k;
        out.data()[i + 1] = total;
    }
    return true;
}

// Both the bit generator and the output are private to this attempt. On
// refusal the caller discards them and uses the untouched original stream.
bool count_offsets(nb::capsule generator, nb::callable binomial, int shots, Probabilities p, Offsets out,
                   RateIndex& fresh, const RateIndex* cached = nullptr) {
    const size_t n = p.shape(0);
    if (!valid_count_buffers(shots, p, out) || !generator.name() ||
        std::strcmp(generator.name(), "BitGenerator")) return false;
    const auto& gen = *static_cast<const BitGen*>(generator.data());
    std::unique_ptr<Binomial[]> laws(new Binomial[RateIndex::limit]);
    size_t delegated = 0;
    if (cached && cached->matches(p, shots, delegated)) {
        if (delegated > n / 32) return false;
        for (size_t i = 0; i < cached->used; ++i)
            laws[i].prepare(shots, std::bit_cast<double>(cached->bits[i]));
    } else {
        if (!fresh.build(p, shots, laws.get())) return false;
        cached = &fresh;
    }
    const auto& which = cached->which;
    // The caller needs line starts only. No temporary array of wide counts.
    int64_t total = 0;
    out.data()[0] = 0;
    size_t i = 0;
    // With no delegated draws every accepted line consumes exactly one uniform.
    // Check the newly prepared laws, since a stale index may have been replaced.
    if (std::all_of(laws.get(), laws.get() + cached->used, [](const Binomial& law) { return law.last >= 0; })) {
        for (; i + 4 <= n; i += 4) {
            const double u[4] = {gen.next_double(gen.state), gen.next_double(gen.state),
                                 gen.next_double(gen.state), gen.next_double(gen.state)};
            bool valid = true;
            for (double r : u) valid &= (r >= 0) & (r < 1);
            if (!valid) return false;
            int k[4];
            for (size_t j = 0; j < 4; ++j) k[j] = laws[which[i + j]].bucket(u[j]);
            // Most buckets are interior. In a boundary group, resolve the same four
            // uniforms individually. A refusal discards this entire private stream.
            if (!(k[0] & k[1] & k[2] & k[3] & Binomial::interior)) {
                for (size_t j = 0; j < 4; ++j) {
                    k[j] = laws[which[i + j]].invert(u[j]);
                    if (k[j] < 0) return false;
                }
            }
            for (size_t j = 0; j < 4; ++j) {
                total += k[j] & (Binomial::interior - 1);
                out.data()[i + j + 1] = total;
            }
        }
    }
    // Mixed laws and the final one to three lines keep the scalar draw order.
    for (; i < n; ++i) {
        const auto& law = laws[which[i]];
        if (law.last < 0) {
            const auto k = nb::cast<int64_t>(binomial(shots, law.p));
            if (k < 0 || k > shots) return false;
            total += k;
        } else {
            const double u = gen.next_double(gen.state);
            if (!((u >= 0) & (u < 1))) return false;
            const int k = law.invert(u);
            if (k < 0) return false;
            total += k;
        }
        out.data()[i + 1] = total;
    }
    return true;
}

bool xdem_count_offsets(nb::capsule generator, nb::callable binomial, int shots, Probabilities p, Offsets out) {
    RateIndex fresh;
    return count_offsets(generator, binomial, shots, p, out, fresh);
}

// Keep the index that the first successful draw already built. The caller holds
// a strong reference to the previous one even across calls into Python.
nb::object indexed_count_offsets(nb::capsule generator, nb::callable binomial, int shots, Probabilities p, Offsets out,
                                 nb::object previous) {
    RateIndex fresh;
    const auto* cached = previous.is_none() ? nullptr : nb::cast<const RateIndex*>(previous);
    if (!count_offsets(generator, binomial, shots, p, out, fresh, cached)) return nb::none();
    return fresh.which.empty() ? previous : nb::cast(std::move(fresh));
}

void register_redraw(nb::module_& m) {
    m.def("xdem_count_offsets", &xdem_count_offsets, nb::arg("generator"), nb::arg("binomial"), nb::arg("shots"),
          nb::arg("p").noconvert(), nb::arg("out").noconvert());
    const nb::object stock = m.attr("xdem_count_offsets");
    m.attr("_stock_xdem_count_offsets") = stock;
    nb::class_<RateIndex>(m, "_XdemRateIndex");
    m.def("xdem_indexed_count_offsets", &indexed_count_offsets, nb::arg("generator"), nb::arg("binomial"),
          nb::arg("shots"), nb::arg("p").noconvert(), nb::arg("out").noconvert(), nb::arg("previous").none());
    m.attr("_stock_xdem_indexed_count_offsets") = m.attr("xdem_indexed_count_offsets");
    m.def("_xdem_pcg_offsets", &pcg_offsets, nb::arg("shots"), nb::arg("p").noconvert(),
          nb::arg("out").noconvert(), nb::arg("index"), nb::arg("lo"), nb::arg("hi"),
          nb::arg("inc_lo"), nb::arg("inc_hi"));
    m.attr("_stock_xdem_pcg_offsets") = m.attr("_xdem_pcg_offsets");
    m.def("xdem_redraw", &xdem_redraw, nb::arg("generator"), nb::arg("hits").noconvert(), nb::arg("first").noconvert(),
          nb::arg("bad").noconvert(), nb::arg("shots"));
}

}  // namespace

#if SIZE_MAX == UINT64_MAX
namespace {

using Ints = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Words = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Prefix = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Rows = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define SDIM_XDEM_AVX2 1
#endif

constexpr int64_t kBlock = 256;  // the shots of one coin stream

template <int W>
using Set = std::array<uint64_t, W>;

template <int W>
void add(Set<W>& a, const Set<W>& b) {
    for (int w = 0; w < W; ++w) a[w] ^= b[w];
}
template <int W>
bool any(const Set<W>& a) {
    uint64_t x = 0;
    for (int w = 0; w < W; ++w) x |= a[w];
    return x != 0;
}
template <int W>
bool same(const Set<W>& a, const Set<W>& b) {
    uint64_t x = 0;
    for (int w = 0; w < W; ++w) x |= a[w] ^ b[w];
    return x == 0;
}
template <int W>
bool has(const Set<W>& a, int64_t i) {
    return (a[i >> 6] >> (i & 63)) & 1;
}
template <int W>
void flip(Set<W>& a, int64_t i) {
    a[i >> 6] ^= uint64_t{1} << (i & 63);
}
// The lowest bit of a set that is not empty.
template <int W>
int lowest(const Set<W>& a) {
    int w = 0;
    while (!a[w]) ++w;
    return 64 * w + std::countr_zero(a[w]);
}
template <int W, typename F>
void each(const Set<W>& a, F&& f) {
    for (int w = 0; w < W; ++w)
        for (uint64_t x = a[w]; x; x &= x - 1) f(64 * w + std::countr_zero(x));
}

constexpr size_t kMostLines = size_t{1} << 16;
constexpr uint32_t kPlain = ~uint32_t{0};

template <int W>
struct Line {
    Set<W> shift, odd, turn;
    uint32_t share;  // the index of its share, or kPlain without an odd exponent
};

template <int W>
struct Axis {
    Set<W> img;
    uint64_t gauge;
};

// What a set of odd axes adds for one gauge.
template <int W>
struct Column {
    Set<W> row;      // the images of the axes that hold it
    Set<W> axes;     // these axes: a column of kappa
    uint64_t gram;   // the sum of their gauge sets: a column of kappa.T kappa
};

// The law of a set of odd axes. A gauge gives at most one coin.
template <int W>
struct Law {
    Set<W> shift;
    int count = 0;
    std::array<uint8_t, 64> pivot;
    std::array<Set<W>, 64> coin;
};

// Works out the law of the sum of some shares.
template <int W>
struct Solver {
    std::array<Column<W>, 64> columns{};
    uint64_t active = 0;

    void add_axis(const Axis<W>& axis, int64_t a) {
        for (uint64_t x = axis.gauge; x; x &= x - 1) {
            Column<W>& c = columns[std::countr_zero(x)];
            add<W>(c.row, axis.img);
            flip<W>(c.axes, a);
            c.gram ^= axis.gauge;
        }
        active |= axis.gauge;
    }

    // Leaves the columns empty for the next law. The eliminations clear a pivot from all later rows without a
    // branch, since a guess about a bit of a row would be wrong half of the time.
    void solve(const std::vector<Axis<W>>& axes, Law<W>& law) {
        std::array<uint64_t, 64> gram, sum;  // sum: the gauges added up in a row
        std::array<Set<W>, 64> row, axes_of;
        int m = 0;
        for (; active; active &= active - 1, ++m) {
            Column<W>& c = columns[std::countr_zero(active)];
            gram[m] = c.gram;
            sum[m] = uint64_t{1} << m;
            row[m] = c.row;
            axes_of[m] = c.axes;
            c = {};
        }
        std::array<Set<W>, 64> coin;
        std::array<uint8_t, 64 * W> coin_of;
        Set<W> pivots{};
        law.count = 0;
        for (int j = 0; j < m; ++j) {
            const Set<W> v = row[j];
            if (!any<W>(v)) continue;
            const int p = lowest<W>(v), word = p >> 6, bit = p & 63;
            const auto clear = [&](Set<W>& u) {
                const uint64_t all = uint64_t{0} - ((u[word] >> bit) & 1);
                for (int w = 0; w < W; ++w) u[w] ^= v[w] & all;
            };
            for (int i = j + 1; i < m; ++i) clear(row[i]);
            for (int i = 0; i < law.count; ++i) clear(coin[i]);
            coin_of[p] = static_cast<uint8_t>(law.count);
            coin[law.count++] = v;
            flip<W>(pivots, p);
        }
        // The coins come in the order of their pivots.
        int n = 0;
        each<W>(pivots, [&](int p) {
            law.pivot[n] = static_cast<uint8_t>(p);
            law.coin[n++] = coin[coin_of[p]];
        });
        // The y of _gauge_half_weight: y.s = |s| / 2 mod 2 for each s of the radical, im(kappa) and ker(kappa.T).
        // Its elements are the sums of columns of kappa by the gauges that add up to zero in kappa.T kappa.
        std::array<Set<W>, 64> radical;
        std::array<int, 64> pivot;
        int found = 0;
        for (int j = 0; j < m; ++j) {
            const uint64_t x = gram[j], u = sum[j];
            if (x) {
                const int p = std::countr_zero(x);
                for (int i = j + 1; i < m; ++i) {
                    const uint64_t all = uint64_t{0} - ((gram[i] >> p) & 1);
                    gram[i] ^= x & all;
                    sum[i] ^= u & all;
                }
                continue;
            }
            Set<W> s{};
            for (uint64_t left = u; left; left &= left - 1) add<W>(s, axes_of[std::countr_zero(left)]);
            for (int i = 0; i < found; ++i) {
                const uint64_t all = uint64_t{0} - ((s[pivot[i] >> 6] >> (pivot[i] & 63)) & 1);
                for (int w = 0; w < W; ++w) s[w] ^= radical[i][w] & all;
            }
            if (!any<W>(s)) continue;
            pivot[found] = lowest<W>(s);
            radical[found++] = s;
        }
        // An element holds no pivot of an earlier one, so from the last to the first each has one unknown.
        Set<W> y{};
        law.shift = {};
        while (found--) {
            const Set<W>& s = radical[found];
            int weight = 0, both = 0;
            for (int w = 0; w < W; ++w) weight += std::popcount(s[w]), both += std::popcount(s[w] & y[w]);
            if (!(((weight >> 1) ^ both) & 1)) continue;
            flip<W>(y, pivot[found]);
            add<W>(law.shift, axes[pivot[found]].img);
        }
    }
};

// What a thread keeps between calls: the laws of the sets that several lines gave, in a table where a
// new set takes the place of the old one, and the memory that groups the lines by shot.
template <int W>
struct Kept {
    static constexpr int kBits = 13, kMost = 6;  // laws with more coins are not kept
    struct Entry {
        Set<W> odd{};  // empty for no law
        Set<W> shift;
        int count;
        std::array<uint8_t, kMost> pivot;
        std::array<Set<W>, kMost> coin;
    };
    std::vector<Entry> table = std::vector<Entry>(size_t{1} << kBits);
    Solver<W> solver;
    std::vector<uint64_t> hit;
    std::vector<uint32_t> end;
    std::vector<uint16_t> order;

    static size_t slot(const Set<W>& a) {
        uint64_t h = 0;
        for (int w = 0; w < W; ++w) h = (h ^ a[w]) * 0x9E3779B97F4A7C15ull, h ^= h >> 32;
        return (h * 0x94D049BB133111EBull) >> (64 - kBits);
    }
};

// Eight bits as eight bytes of 0 and 1.
inline uint64_t spread(uint64_t byte) {
    const uint64_t x = (byte * 0x0101010101010101ull) & 0x8040201008040201ull;
    return ((x + 0x7F7F7F7F7F7F7F7Full) >> 7 | x >> 7) & 0x0101010101010101ull;
}

template <int W>
struct File {
    std::vector<Line<W>> lines;
    std::vector<Axis<W>> axes;
    std::vector<std::vector<std::pair<int, Column<W>>>> shares;  // of the distinct sets of odd axes of the lines
    std::vector<Law<W>> laws;                                    // of each share alone
    int64_t n = 0;
    std::mutex lock;
    std::vector<std::unique_ptr<Kept<W>>> idle;  // one for each thread that draws at the same time

    std::unique_ptr<Kept<W>> take() {
        const std::lock_guard<std::mutex> hold(lock);
        if (idle.empty()) return std::make_unique<Kept<W>>();
        auto out = std::move(idle.back());
        idle.pop_back();
        return out;
    }
    void give(std::unique_ptr<Kept<W>> kept) {
        const std::lock_guard<std::mutex> hold(lock);
        idle.push_back(std::move(kept));
    }

    // Fills `shares` and `laws` once the lines and axes are in place.
    void share() {
        std::map<Set<W>, uint32_t> seen;
        Solver<W> solver;
        for (Line<W>& line : lines) {
            line.share = kPlain;
            if (!any<W>(line.odd)) continue;
            const auto [at, fresh] = seen.try_emplace(line.odd, static_cast<uint32_t>(shares.size()));
            line.share = at->second;
            if (!fresh) continue;
            each<W>(line.odd, [&](int a) { solver.add_axis(axes[a], a); });
            auto& share = shares.emplace_back();
            for (uint64_t x = solver.active; x; x &= x - 1) share.emplace_back(std::countr_zero(x), solver.columns[std::countr_zero(x)]);
            solver.solve(axes, laws.emplace_back());
        }
    }

    // Shifts the row by half weights and by the coins of a law, the first coin in the lowest bit of a take.
    template <typename L>
    static void toss(Set<W>& row, const L& law, sdim_native::CoinStream& stream) {
        add<W>(row, law.shift);
        for (int i = 0; i < law.count;) {
            const int stop = std::min(i + 56, law.count);
            for (uint64_t bits = stream.take(stop - i); i < stop; ++i, bits >>= 1) {
                const int p = law.pivot[i];
                const uint64_t all = uint64_t{0} - (((row[p >> 6] >> (p & 63)) ^ bits) & 1);
                for (int w = 0; w < W; ++w) row[w] ^= law.coin[i][w] & all;
            }
        }
    }

    // Writes the rows [lo, hi) of XdemShots::draw. The AVX2 build has the same code, for wider words, and flatten
    // takes the functions called into it.
    void draw(bool avx2, const int64_t* fs, const int64_t* first, int64_t lo, int64_t hi, const uint32_t* prefix,
              int64_t nd, uint8_t* dets, uint8_t* obs) {
#if SDIM_XDEM_AVX2
        if (avx2) return draw_avx2(fs, first, lo, hi, prefix, nd, dets, obs);
#endif
        draw_body(fs, first, lo, hi, prefix, nd, dets, obs);
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2,popcnt"), flatten))
    void draw_avx2(const int64_t* fs, const int64_t* first, int64_t lo, int64_t hi, const uint32_t* prefix, int64_t nd,
                   uint8_t* dets, uint8_t* obs) {
        draw_body(fs, first, lo, hi, prefix, nd, dets, obs);
    }
#endif

    void draw_body(const int64_t* fs, const int64_t* first, int64_t lo, int64_t hi, const uint32_t* prefix, int64_t nd,
                   uint8_t* dets, uint8_t* obs) {
        const uint64_t shots = static_cast<uint64_t>(hi - lo);
        std::unique_ptr<Kept<W>> kept = take();
        std::vector<uint64_t>& hit = kept->hit;   // the shots with a line, 64 in a word
        std::vector<uint32_t>& ends = kept->end;  // the end of the lines of such a shot in `order`
        std::vector<uint16_t>& order = kept->order;
        hit.assign((shots + 63) / 64, 0);
        if (ends.size() < shots) ends.resize(shots);
        const int64_t firings = first[lines.size()];
        for (int64_t t = 0; t < firings; ++t) {
            const uint64_t s = static_cast<uint64_t>(fs[t] - lo);
            if (s >= shots) continue;
            uint64_t& word = hit[s >> 6];
            ends[s] = (ends[s] & (0 - static_cast<uint32_t>((word >> (s & 63)) & 1))) + 1;
            word |= uint64_t{1} << (s & 63);
        }
        uint32_t total = 0;
        for (size_t w = 0; w < hit.size(); ++w)
            for (uint64_t left = hit[w]; left; left &= left - 1) {
                uint32_t& at = ends[64 * w + std::countr_zero(left)];
                total += std::exchange(at, total);
            }
        if (order.size() < total) order.resize(total);
        // In file order, since the firings are.
        for (size_t i = 0; i < lines.size(); ++i)
            for (int64_t t = first[i]; t < first[i + 1]; ++t) {
                const uint64_t s = static_cast<uint64_t>(fs[t] - lo);
                if (s < shots) order[ends[s]++] = static_cast<uint16_t>(i);
            }
        const uint16_t* next = order.data();
        const int64_t det_bytes = obs ? (nd + 7) / 8 : n, obs_bytes = (n - nd + 7) / 8;
        Law<W> own;
        for (int64_t start = 0; start < hi - lo; start += kBlock) {
            const int64_t stop = std::min(start + kBlock, hi - lo);
            uint8_t* const to = dets + (lo + start) * det_bytes;
            uint8_t* const end = dets + (lo + stop) * det_bytes;
            std::memset(to, 0, static_cast<size_t>(end - to));
            if (obs) std::memset(obs + (lo + start) * obs_bytes, 0, static_cast<size_t>((stop - start) * obs_bytes));
            std::optional<sdim_native::CoinStream> stream;
            const auto coins = [&]() -> sdim_native::CoinStream& {
                if (!stream) stream.emplace(prefix, static_cast<uint32_t>((lo + start) / kBlock));
                return *stream;
            };
            for (int64_t s64 = start; s64 < stop; s64 += 64)
                for (uint64_t left = hit[s64 >> 6]; left; left &= left - 1) {
                    const int64_t s = s64 + std::countr_zero(left);
                    const uint16_t* const from = next;
                    next = order.data() + ends[s];
                    uint32_t share = kPlain;
                    Set<W> row{}, odd{}, turned{}, flips{};
                    int with_share = 0;
                    for (const uint16_t* at = from; at < next; ++at) {
                        const Line<W>& line = lines[*at];
                        const bool shares_axes = line.share != kPlain;
                        share = shares_axes ? line.share : share;
                        with_share += shares_axes;
                        // An odd exponent on one that is odd carries, and one on a turned axis changes its sign.
                        for (int w = 0; w < W; ++w) {
                            row[w] ^= line.shift[w];
                            flips[w] ^= turned[w] & line.odd[w];
                            odd[w] ^= line.odd[w];
                            turned[w] ^= line.turn[w];
                        }
                    }
                    each<W>(flips, [&](int a) { add<W>(row, axes[a].img); });
                    if (with_share == 1) {
                        if (laws[share].count) toss(row, laws[share], coins());
                        else add<W>(row, laws[share].shift);
                    } else if (any<W>(odd)) {
                        auto& entry = kept->table[Kept<W>::slot(odd)];
                        if (same<W>(entry.odd, odd)) {
                            toss(row, entry, coins());
                        } else {
                            for (const uint16_t* at = from; at < next; ++at) {
                                const uint32_t which = lines[*at].share;
                                if (which == kPlain) continue;
                                for (const auto& [k, part] : shares[which]) {
                                    Column<W>& c = kept->solver.columns[k];
                                    add<W>(c.row, part.row);
                                    add<W>(c.axes, part.axes);
                                    c.gram ^= part.gram;
                                    kept->solver.active |= uint64_t{1} << k;
                                }
                            }
                            kept->solver.solve(axes, own);
                            if (own.count <= Kept<W>::kMost) {
                                entry.odd = odd;
                                entry.shift = own.shift;
                                entry.count = own.count;
                                std::copy_n(own.pivot.begin(), own.count, entry.pivot.begin());
                                std::copy_n(own.coin.begin(), own.count, entry.coin.begin());
                            }
                            toss(row, own, coins());
                        }
                    }
                    write(row, nd, to + (s - start) * det_bytes, end, obs ? obs + (lo + s) * obs_bytes : nullptr);
                }
        }
        give(std::move(kept));
    }

    void write(const Set<W>& row, int64_t nd, uint8_t* det, const uint8_t* end, uint8_t* obs) const {
        if (obs) {
            Set<W> low = row, high{};
            for (int w = 0; w < W; ++w) {
                const int64_t kept = std::clamp<int64_t>(nd - 64 * w, 0, 64);
                if (kept < 64) low[w] &= (uint64_t{1} << kept) - 1;
                const int64_t from = w + nd / 64, by = nd % 64;
                if (from < W) high[w] = row[from] >> by;
                if (by && from + 1 < W) high[w] |= row[from + 1] << (64 - by);
            }
            std::memcpy(det, low.data(), static_cast<size_t>((nd + 7) / 8));
            std::memcpy(obs, high.data(), static_cast<size_t>((n - nd + 7) / 8));
            return;
        }
        // The rows after this one are still zero, so whole words may reach into them, up to the end of the block.
        int64_t j = 0;
        for (; j < n && end - det >= j + 8; j += 8) {
            const uint64_t bytes = spread((row[j >> 6] >> (j & 63)) & 255);
            std::memcpy(det + j, &bytes, 8);
        }
        for (; j < n; ++j) det[j] = has<W>(row, j);
    }
};

struct XdemShots {
    std::variant<std::monostate, std::unique_ptr<File<1>>, std::unique_ptr<File<2>>, std::unique_ptr<File<4>>> file;

    // The arrays of XdemModel._kernel_tables, for `n` detectors and observables.
    XdemShots(Ints t_ptr, Ints t_idx, Ints e_ptr, Ints e_axis, Ints e_val, Ints x_ptr, Ints x_axis, Words img,
              Words gauge, Ints sign, int64_t n) {
        const size_t axes = img.shape(0), words = std::max({(static_cast<size_t>(n) + 63) / 64, (axes + 63) / 64, size_t{1}});
        if (n < 0 || words > 4 || t_ptr.shape(0) > kMostLines + 1 || gauge.shape(0) != axes || sign.shape(0) != axes || gauge.shape(1) != 1 ||
            img.shape(1) != std::max<size_t>((static_cast<size_t>(n) + 63) / 64, 1) || !t_ptr.shape(0) ||
            e_ptr.shape(0) != t_ptr.shape(0) || x_ptr.shape(0) != t_ptr.shape(0) || e_val.shape(0) != e_axis.shape(0))
            throw nb::value_error("XdemShots: sizes out of range");
        const auto make = [&]<int W>() {
            auto out = std::make_unique<File<W>>();
            out->n = n;
            out->axes.resize(axes);
            for (size_t a = 0; a < axes; ++a) {
                out->axes[a] = {{}, gauge.data()[a]};
                std::copy_n(img.data() + a * img.shape(1), img.shape(1), out->axes[a].img.begin());
                // A bit after the last column would show in the next row.
                each<W>(out->axes[a].img, [&](int j) {
                    if (j >= n) throw nb::value_error("XdemShots: invalid image");
                });
            }
            const auto range = [](const Ints& ptr, const Ints& values, size_t i, int64_t limit, auto&& f) {
                const int64_t from = ptr.data()[i], to = ptr.data()[i + 1];
                if (from < 0 || to < from || static_cast<uint64_t>(to) > values.shape(0))
                    throw nb::value_error("XdemShots: invalid range");
                for (int64_t k = from; k < to; ++k) {
                    if (values.data()[k] < 0 || values.data()[k] >= limit) throw nb::value_error("XdemShots: invalid index");
                    f(values.data()[k], k);
                }
            };
            out->lines.resize(t_ptr.shape(0) - 1);
            for (size_t i = 0; i < out->lines.size(); ++i) {
                Line<W>& line = out->lines[i];
                line = {};
                range(t_ptr, t_idx, i, n, [&](int64_t t, int64_t) { flip<W>(line.shift, t); });
                range(e_ptr, e_axis, i, static_cast<int64_t>(axes), [&](int64_t a, int64_t k) {
                    const int64_t e = e_val.data()[k] & 3;
                    // An axis that no readout sees has no effect.
                    if (!e || !any<W>(out->axes[a].img)) return;
                    if (e == 2 || ((((4 - e) & 3) >> 1) + sign.data()[a]) & 1) add<W>(line.shift, out->axes[a].img);
                    if (e & 1) flip<W>(line.odd, a);
                });
                line.turn = line.odd;
                range(x_ptr, x_axis, i, static_cast<int64_t>(axes), [&](int64_t a, int64_t) { flip<W>(line.turn, a); });
            }
            out->share();
            return out;
        };
        if (words == 1) file = make.template operator()<1>();
        else if (words == 2) file = make.template operator()<2>();
        else file = make.template operator()<4>();
    }

    // Writes the rows [lo, hi) of `shots`: lines i fired in the shots fs[first[i] .. first[i + 1]). With `obs` the
    // rows are packed, without it `dets` holds a byte for each detector and then each observable.
    void draw(Ints fs, Ints first, int64_t lo, int64_t hi, Prefix prefix, int64_t nd, Rows dets, std::optional<Rows> obs,
              std::string_view isa) {
        const bool avx2 = isa == "avx2" || isa == "avx512";
        if (avx2 && !sdim_native::isa_supported(sdim_native::Isa::avx2)) throw nb::value_error("XdemShots.draw: no AVX2");
        std::visit([&](auto& kept) {
            if constexpr (!std::is_same_v<std::decay_t<decltype(kept)>, std::monostate>) {
                auto& f = *kept;
                const int64_t shots = static_cast<int64_t>(dets.shape(0));
                const int64_t* at = first.data();
                if (prefix.shape(0) != 4 || first.shape(0) != f.lines.size() + 1 || at[0] != 0 ||
                    at[f.lines.size()] != static_cast<int64_t>(fs.shape(0)) || fs.shape(0) >= UINT32_MAX ||
                    lo < 0 || lo % kBlock || hi < lo || hi > shots || hi / kBlock >= int64_t{UINT32_MAX} || nd < 0 ||
                    nd > f.n || static_cast<int64_t>(dets.shape(1)) != (obs ? (nd + 7) / 8 : f.n) ||
                    (obs && (static_cast<int64_t>(obs->shape(0)) != shots ||
                             static_cast<int64_t>(obs->shape(1)) != (f.n - nd + 7) / 8)))
                    throw nb::value_error("XdemShots.draw: inconsistent sizes");
                for (size_t i = 0; i < f.lines.size(); ++i)
                    if (at[i + 1] < at[i]) throw nb::value_error("XdemShots.draw: invalid range");
                const nb::gil_scoped_release release;
                f.draw(avx2, fs.data(), at, lo, hi, prefix.data(), nd, dets.data(), obs ? obs->data() : nullptr);
            }
        }, file);
    }
};

}  // namespace

namespace sdim_native {

void register_xdem_shots(nb::module_& m) {
    register_redraw(m);
    // `write` copies words into rows of bytes. Without the class sdim takes the numba path.
    if constexpr (std::endian::native != std::endian::little) return;
    nb::class_<XdemShots>(m, "XdemShots")
        .def(nb::init<Ints, Ints, Ints, Ints, Ints, Ints, Ints, Words, Words, Ints, int64_t>())
        .def("draw", &XdemShots::draw, nb::arg("fs").noconvert(), nb::arg("first").noconvert(), nb::arg("lo"),
             nb::arg("hi"), nb::arg("prefix").noconvert(), nb::arg("nd"), nb::arg("dets").noconvert(),
             nb::arg("obs").noconvert().none(), nb::arg("isa"));
}

}  // namespace sdim_native
#else
namespace sdim_native {
void register_xdem_shots(nb::module_& m) { register_redraw(m); }
}  // namespace sdim_native
#endif
