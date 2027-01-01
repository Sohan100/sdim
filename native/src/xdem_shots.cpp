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
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#include "cpu.hpp"
#include "fork_lock.hpp"
#include "xdem_coins.hpp"
#include "numpy_out.hpp"
#include "u128.hpp"
#include "xdem_shots.hpp"

namespace nb = nanobind;
using sdim_native::as_given;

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

    void redraw_small(int64_t* out, int64_t shots, int64_t count, std::vector<uint64_t>& seen) const {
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
            uint64_t v = upto(static_cast<uint32_t>(j)), at = place(v);
            if (seen[at] == v) at = place(v = static_cast<uint64_t>(j));
            seen[at] = v;
            out[j - shots + count] = static_cast<int64_t>(v);
        }
        shuffle(out, count, 1);
    }
};

// Generator.choice(shots, size=k, replace=False) into the range of each line of `bad`, one after the other.
void xdem_redraw(nb::capsule generator, nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given> hits,
                 nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given> first,
                 nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given> bad, int64_t shots) {
    if (!generator.name() || std::strcmp(generator.name(), "BitGenerator") || shots < 1 || shots >= int64_t{UINT32_MAX})
        throw nb::value_error("xdem_redraw: invalid generator or shots");
    // The draw reads both validated arrays again after releasing the GIL.
    // Writes to hits must never change a later row number or offset.
    const auto dst = reinterpret_cast<uintptr_t>(hits.data());
    const auto starts = reinterpret_cast<uintptr_t>(first.data()), lines = reinterpret_cast<uintptr_t>(bad.data());
    if ((dst | starts | lines) % alignof(int64_t)) throw nb::value_error("xdem_redraw: unaligned arrays");
    const auto overlaps = [&](uintptr_t src, size_t count) {
        if (!hits.shape(0) || !count) return false;
        // Compare distances in elements without forming an end address.
        return dst <= src ? (src - dst) / sizeof(int64_t) < hits.shape(0) : (dst - src) / sizeof(int64_t) < count;
    };
    if (overlaps(starts, first.shape(0)) || overlaps(lines, bad.shape(0)))
        throw nb::value_error("xdem_redraw: hits overlap input arrays");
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
    std::vector<uint32_t> all;
    for (size_t b = 0; b < bad.shape(0); ++b) {
        const int64_t i = bad.data()[b], count = first.data()[i + 1] - first.data()[i];
        if (!count) continue;
        int64_t* const out = hits.data() + first.data()[i];
        if (shots > 10000 && count > shots / 50) {
            all.resize(static_cast<size_t>(shots));
            // Every identity fits uint32_t by the shots check above.
            // A descending shuffle never reads slot i after its swap.
            // Emit that slot directly and update only the live prefix.
            std::iota(all.begin(), all.end(), uint32_t{0});
            const int64_t lo = shots - count;
            for (int64_t i = shots - 1; i >= std::max<int64_t>(lo, 1); --i) {
                const auto j = gen.upto(static_cast<uint32_t>(i));
                out[i - lo] = all[j];
                all[j] = all[i];
            }
            if (lo == 0) out[0] = all[0];  // A full draw leaves one identity.
            continue;
        }
        gen.redraw_small(out, shots, count, seen);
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

using Probabilities = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given>;
using Offsets = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given>;

// Immutable once published. A retained alias can still edit the probability array,
// so compare all its bits before reusing the line IDs. Laws depend on the shot count.
struct RateIndex {
    static constexpr size_t limit = 64;
    uint64_t bits[limit]{};
    size_t used = 0;
    double mass = 0;  // An admission estimate only. Every current rate must still match.
    std::vector<uint8_t> which;

    // Count large means during validation. Keeping a histogram on the first
    // draw adds a store per line even for a model sampled only once.
    bool matches(const Probabilities& p, int shots, size_t& delegated) const {
        if (used > limit || which.size() != p.shape(0)) return false;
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

    bool build(const Probabilities& p, int shots, Binomial* laws, size_t large_limit);
};

// The high-shot range can spend a slightly larger fraction of the draw
// on delegated large means before a full vector binomial draw wins.
size_t delegated_limit(size_t n, int shots) { return n / (shots > 12000 ? 24 : 32); }

bool RateIndex::build(const Probabilities& p, int shots, Binomial* laws, size_t large_limit) {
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
        mass += v;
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
        if ((index & 128) && ++delegated > large_limit) return false;
        which[i] = index & 127;
    }
    return true;
}

bool valid_count_buffers(int shots, Probabilities p, Offsets out) {
    const size_t n = p.shape(0);
    const auto a = reinterpret_cast<uintptr_t>(p.data()), b = reinterpret_cast<uintptr_t>(out.data());
    if (shots < 2 || shots > (n >= 65536 ? 32768 : 12000) || !n || n >= SIZE_MAX / sizeof(int64_t) || n + 1 != out.shape(0) ||
        n > static_cast<uint64_t>(INT64_MAX) / shots || a % alignof(double) || b % alignof(int64_t) ||
        (a <= b ? b - a < n * sizeof(double) : a - b < (n + 1) * sizeof(int64_t))) return false;
    return true;
}

// On a warm, all-inversion table an accepted draw consumes exactly one
// PCG64 word per line. Only boundary buckets need the floating-point uniform.
// Work on a copy of the public state, leaving NumPy to advance on success.
template <bool compact, bool skip_zeros = false>
bool pcg_inversion(int shots, Probabilities p, const RateIndex& index,
                   uint64_t lo, uint64_t hi, uint64_t inc_lo, uint64_t inc_hi,
                   int64_t* offsets, uint8_t* counts, int64_t& result) {
    if (!index.used || index.used > RateIndex::limit) return false;
    for (size_t i = 0; i < index.used; ++i)
        if (shots * std::bit_cast<double>(index.bits[i]) >= 30) return false;
    if (index.which.size() != p.shape(0)) return false;
    uint64_t changed = 0;
    std::unique_ptr<Binomial[]> laws(new Binomial[index.used]);
    // Read one pointer per rate on the warm path. This keeps the inner
    // loop independent of the stride between the large inversion tables.
    static_assert(!skip_zeros || compact);
    std::array<const uint8_t*, RateIndex::limit> starts;
    std::array<uint64_t, RateIndex::limit> zero_end;
    for (size_t i = 0; i < index.used; ++i) {
        laws[i].prepare(shots, std::bit_cast<double>(index.bits[i]));
        if (laws[i].last < 0) return false;
        starts[i] = laws[i].start;
        if constexpr (skip_zeros) {
            // NumPy uses the top 53 bits. Round the cutoff down, leave
            // twice the inversion safety margin and use a strict comparison.
            const double safe = std::max(0., laws[i].cdf[1] - 2 * Binomial::margin);
            zero_end[i] = static_cast<uint64_t>(safe * 0x1p53);
        }
    }
    using U128 = sdim_native::U128;
    constexpr U128 multiplier = (U128{0x2360ed051fc65da4ULL} << 64) | 0x4385df649fccf645ULL;
    U128 state = (U128{hi} << 64) | lo;
    const U128 inc = (U128{inc_hi} << 64) | inc_lo;
    // Even and odd PCG64 states each follow the same two-step affine recurrence.
    // Interleave their outputs in ordinary draw order. Unsigned arithmetic wraps at 128 bits.
    const U128 jump = multiplier * multiplier;
    const U128 delta = inc * multiplier + inc;
    U128 odd = state * multiplier + inc;
    const auto word_of = [](U128 value) {
        return std::rotr(static_cast<uint64_t>(value ^ (value >> 64)),
                         static_cast<int>(static_cast<uint64_t>(value >> 122)));
    };
    const auto unit = [](uint64_t word) { return static_cast<double>(word >> 11) * 0x1p-53; };
    // floor(unit(word) * 512) is exactly the high nine bits.
    static_assert(Binomial::bins == 512);
    const size_t n = p.shape(0);
    const auto& which = index.which;
    // Keep the running total local. The byte stores may otherwise alias a
    // reference to the result and force a load on the next accumulation.
    int64_t total = 0;
    if constexpr (!compact) offsets[0] = 0;
    const auto put = [&](size_t at, int k) {
        total += k;
        if constexpr (compact) counts[at] = static_cast<uint8_t>(k);
        else offsets[at + 1] = total;
    };
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint64_t a = word_of(odd);
        state = state * jump + delta;
        odd = odd * jump + delta;
        const uint64_t b = word_of(state), c = word_of(odd);
        state = state * jump + delta;
        odd = odd * jump + delta;
        const uint64_t words[4] = {a, b, c, word_of(state)};
        if constexpr (skip_zeros) {
            bool all_zero = true;
            for (size_t j = 0; j < 4; ++j) {
                const auto rate = which[i + j];
                changed |= std::bit_cast<uint64_t>(p.data()[i + j]) ^ index.bits[rate];
                all_zero &= (words[j] >> 11) < zero_end[rate];
            }
            // The fresh byte vector is zero-initialized. All four state
            // transitions and all four rate comparisons have already run.
            if (all_zero) continue;
        }
        int k[4];
        for (size_t j = 0; j < 4; ++j) {
            const auto rate = which[i + j];
            if constexpr (!skip_zeros) changed |= std::bit_cast<uint64_t>(p.data()[i + j]) ^ index.bits[rate];
            k[j] = starts[rate][words[j] >> 55];
        }
        if (!(k[0] & k[1] & k[2] & k[3] & Binomial::interior)) {
            for (size_t j = 0; j < 4; ++j) {
                if (k[j] & Binomial::interior) continue;
                k[j] = laws[which[i + j]].invert(unit(words[j]));
                if (k[j] < 0) return false;
            }
        }
        for (size_t j = 0; j < 4; ++j) put(i + j, k[j] & (Binomial::interior - 1));
    }
    for (; i < n; ++i) {
        changed |= std::bit_cast<uint64_t>(p.data()[i]) ^ index.bits[which[i]];
        state = state * multiplier + inc;
        const int k = laws[which[i]].invert(unit(word_of(state)));
        if (k < 0) return false;
        put(i, k);
    }
    // A retained alias can mutate a probability. Reject the whole private attempt.
    if (changed) return false;
    result = total;
    return true;
}

bool pcg_offsets(int shots, Probabilities p, Offsets out, const RateIndex& index,
                 uint64_t lo, uint64_t hi, uint64_t inc_lo, uint64_t inc_hi) {
    if (!valid_count_buffers(shots, p, out)) return false;
    int64_t total = 0;
    return pcg_inversion<false>(shots, p, index, lo, hi, inc_lo, inc_hi, out.data(), nullptr, total);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// A transient count per line, owned here and never writable by Python.
// An accepted inversion draw has at most 85 hits, even before the shot cap.
struct ByteDraw {
    std::vector<uint8_t> counts;
    int64_t hits = 0;
    int shots = 0;
};

nb::object pcg_bytes(int shots, Probabilities p, const RateIndex& index,
                     uint64_t lo, uint64_t hi, uint64_t inc_lo, uint64_t inc_hi) {
    const size_t n = p.shape(0);
    if (shots < 2 || shots > 1024 || n < 65536 || n > (1u << 22) || index.which.size() != n ||
        reinterpret_cast<uintptr_t>(p.data()) % alignof(double) || index.mass * shots > 0.4 * n ||
        !sdim_native::isa_supported(sdim_native::Isa::avx2)) return nb::none();
    ByteDraw draw;
    draw.shots = shots;
    draw.counts.resize(n, uint8_t{0});
    // Keep both calls direct so the compiler can specialize for these private buffers.
    const bool accepted = index.mass * shots < 0.04 * n
        ? pcg_inversion<true, true>(shots, p, index, lo, hi, inc_lo, inc_hi, nullptr, draw.counts.data(), draw.hits)
        : pcg_inversion<true>(shots, p, index, lo, hi, inc_lo, inc_hi, nullptr, draw.counts.data(), draw.hits);
    if (!accepted || draw.hits > static_cast<int64_t>(n / 2)) return nb::none();
    return nb::cast(std::move(draw));
}

using ByteRows = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ByteIds = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given>;

// An AVX2 block needs two 32-byte loads. Visit nonempty rows in original
// order, so the next collision consumes exactly the next NumPy choice.
template <typename Visit>
__attribute__((target("avx2"))) void active_bytes(const std::vector<uint8_t>& counts, Visit visit) {
    size_t i = 0;
    const auto zero = _mm256_setzero_si256();
    for (; counts.size() - i >= 64; i += 64) {
        const auto* p = counts.data() + i;
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
        const auto low = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, zero)));
        const auto high = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, zero)));
        uint64_t active = ~(low | (uint64_t{high} << 32));
        while (active) {
            const size_t line = i + std::countr_zero(active);
            visit(line, counts[line]);
            active &= active - 1;
        }
    }
    for (; i < counts.size(); ++i) if (counts[i]) visit(i, counts[i]);
}

void apply_bytes(nb::capsule generator, const ByteDraw& draw, ByteIds hits,
                 ByteRows det, ByteRows obs, size_t nd, ByteIds ptr, ByteIds idx) {
    const size_t d = det.shape(1), o = obs.shape(1), shots = det.shape(0);
    if (!generator.name() || std::strcmp(generator.name(), "BitGenerator") ||
        !sdim_native::isa_supported(sdim_native::Isa::avx2) || shots < 2 || shots > 1024 ||
        shots != static_cast<size_t>(draw.shots) || hits.shape(0) != static_cast<size_t>(draw.hits) ||
        reinterpret_cast<uintptr_t>(hits.data()) % alignof(int64_t))
        throw nb::value_error("invalid XDEM byte draw");
    if (d != nd / 8 + (nd % 8 != 0) || shots != obs.shape(0) ||
        ptr.shape(0) != draw.counts.size() + 1 ||
        reinterpret_cast<uintptr_t>(ptr.data()) % alignof(int64_t) ||
        reinterpret_cast<uintptr_t>(idx.data()) % alignof(int64_t) ||
        ptr.data()[0] != 0 || static_cast<uint64_t>(ptr.data()[ptr.shape(0) - 1]) != idx.shape(0))
        throw nb::value_error("inconsistent XDEM target arrays");
    const auto overlaps = [](const ByteRows& rows, const ByteIds& ids) {
        if (!rows.shape(1) || !ids.shape(0)) return false;
        const auto a = reinterpret_cast<uintptr_t>(rows.data()), b = reinterpret_cast<uintptr_t>(ids.data());
        return a <= b ? (b - a) / rows.shape(1) < rows.shape(0) : (a - b) / sizeof(int64_t) < ids.shape(0);
    };
    for (const auto* rows : {&det, &obs}) {
        if (overlaps(*rows, hits) || overlaps(*rows, ptr) || overlaps(*rows, idx))
            throw nb::value_error("XDEM byte outputs overlap inputs");
    }
    const BitGen& gen = *static_cast<const BitGen*>(generator.data());
    nb::gil_scoped_release release;
    std::array<uint32_t, 1024> last{};
    std::array<int64_t, Binomial::interior> redrawn;
    std::vector<uint64_t> seen;
    size_t at = 0;
    const auto shot = [shots](int64_t id) {
        const auto s = static_cast<uint64_t>(id);
        if (s >= shots) throw nb::index_error("XDEM shot out of bounds");
        return s;
    };
    active_bytes(draw.counts, [&](size_t line, size_t k) {
        const int64_t* ids = hits.data() + at;
        at += k;
        if (k > 1) {
            const auto stamp = static_cast<uint32_t>(line + 1);
            bool duplicate = false;
            for (size_t j = 0; j < k; ++j) {
                auto& entry = last[shot(ids[j])];
                duplicate |= entry == stamp;
                entry = stamp;
            }
            if (duplicate) {
                gen.redraw_small(redrawn.data(), draw.shots, static_cast<int64_t>(k), seen);
                ids = redrawn.data();
            }
        }
        const auto lo = static_cast<uint64_t>(ptr.data()[line]);
        const auto hi = static_cast<uint64_t>(ptr.data()[line + 1]);
        if (lo > hi || hi > idx.shape(0)) throw nb::value_error("invalid XDEM target range");
        if (hi - lo == 2) {
            const uint64_t x = idx.data()[lo], y = idx.data()[lo + 1];
            if ((x < nd) & (y < nd)) {
                const auto a = static_cast<uint8_t>(1u << (x & 7));
                const auto b = static_cast<uint8_t>(1u << (y & 7));
                for (size_t j = 0; j < k; ++j) {
                    auto* row = det.data() + d * shot(ids[j]);
                    row[x >> 3] ^= a;
                    row[y >> 3] ^= b;
                }
                return;
            }
        } else if (k == 1 && (hi - lo == 3 || hi - lo == 4)) {
            const uint64_t a = idx.data()[lo], b = idx.data()[lo + 1];
            const uint64_t c = idx.data()[lo + 2], e = idx.data()[hi - 1];
            if ((a < nd) & (b < nd) & (c < nd) & (e < nd)) {
                auto* row = det.data() + d * shot(ids[0]);
                row[a >> 3] ^= static_cast<uint8_t>(1u << (a & 7));
                row[b >> 3] ^= static_cast<uint8_t>(1u << (b & 7));
                row[c >> 3] ^= static_cast<uint8_t>(1u << (c & 7));
                row[e >> 3] ^= static_cast<uint8_t>(unsigned(hi - lo == 4) << (e & 7));
                return;
            }
        }
        // No target will call shot() on empty rows. Larger groups were
        // already checked when looking for duplicates.
        if (lo == hi && k == 1) (void)shot(ids[0]);
        for (size_t j = lo; j < hi; ++j) {
            const auto target = static_cast<uint64_t>(idx.data()[j]);
            const auto bit = target < nd ? target : target - nd;
            const size_t stride = target < nd ? d : o;
            if ((bit >> 3) >= stride) throw nb::index_error("XDEM target out of bounds");
            auto* rows = target < nd ? det.data() : obs.data();
            const auto mask = static_cast<uint8_t>(1u << (bit & 7));
            for (size_t r = 0; r < k; ++r) rows[stride * shot(ids[r]) + (bit >> 3)] ^= mask;
        }
    });
}
#endif

// NumPy draws a bounded int64 below 2**32 using a 32-bit word. A power
// of two has no rejection region. Each PCG64 word supplies two draws,
// low half first. The caller delegates the tail to the live generator.
bool pcg_shot_prefix(uint32_t shots, Offsets out, uint64_t lo, uint64_t hi, uint64_t inc_lo, uint64_t inc_hi) {
    const size_t n = out.shape(0);
    if (shots < 2 || !std::has_single_bit(shots) || n % 4 ||
        reinterpret_cast<uintptr_t>(out.data()) % alignof(int64_t)) return false;
    using U128 = sdim_native::U128;
    constexpr U128 multiplier = (U128{0x2360ed051fc65da4ULL} << 64) | 0x4385df649fccf645ULL;
    U128 even = (U128{hi} << 64) | lo;
    const U128 inc = (U128{inc_hi} << 64) | inc_lo;
    const U128 jump = multiplier * multiplier, delta = inc * multiplier + inc;
    U128 odd = even * multiplier + inc;
    const int shift = 32 - std::countr_zero(shots);
    const auto write = [shift](int64_t* dest, U128 state) {
        const auto word = std::rotr(static_cast<uint64_t>(state ^ (state >> 64)),
                                    static_cast<int>(static_cast<uint64_t>(state >> 122)));
        dest[0] = static_cast<uint32_t>(word) >> shift;
        dest[1] = (word >> 32) >> shift;
    };
    for (size_t i = 0; i < n; i += 4) {
        even = even * jump + delta;
        write(out.data() + i, odd);
        write(out.data() + i + 2, even);
        odd = odd * jump + delta;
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
        if (delegated > delegated_limit(n, shots)) return false;
        for (size_t i = 0; i < cached->used; ++i)
            laws[i].prepare(shots, std::bit_cast<double>(cached->bits[i]));
    } else {
        if (!fresh.build(p, shots, laws.get(), delegated_limit(n, shots))) return false;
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
    m.def("_xdem_pcg_shot_prefix", &pcg_shot_prefix, nb::arg("shots"), nb::arg("out").noconvert(),
          nb::arg("lo"), nb::arg("hi"), nb::arg("inc_lo"), nb::arg("inc_hi"));
    m.attr("_stock_xdem_pcg_shot_prefix") = m.attr("_xdem_pcg_shot_prefix");
    m.def("xdem_redraw", &xdem_redraw, nb::arg("generator"), nb::arg("hits").noconvert(), nb::arg("first").noconvert(),
          nb::arg("bad").noconvert(), nb::arg("shots"));
    m.attr("_stock_xdem_redraw") = m.attr("xdem_redraw");
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    nb::class_<ByteDraw>(m, "_XdemByteDraw").def_ro("hits", &ByteDraw::hits);
    m.def("_xdem_pcg_bytes", &pcg_bytes, nb::arg("shots"), nb::arg("p").noconvert(),
          nb::arg("index"), nb::arg("lo"), nb::arg("hi"), nb::arg("inc_lo"), nb::arg("inc_hi"));
    m.def("_xdem_apply_bytes", &apply_bytes, nb::arg("generator"), nb::arg("draw"), nb::arg("hits").noconvert(),
          nb::arg("det").noconvert(), nb::arg("obs").noconvert(), nb::arg("nd"),
          nb::arg("ptr").noconvert(), nb::arg("idx").noconvert());
    m.attr("_stock_xdem_pcg_bytes") = m.attr("_xdem_pcg_bytes");
    m.attr("_stock_xdem_apply_bytes") = m.attr("_xdem_apply_bytes");
#endif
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
// Stay below the 10,000-shot change in NumPy's collision redraw.
constexpr int kDenseShots = 4096;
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

    static void reduce_coins(std::array<Set<W>, 64>& row, int m, Law<W>& law) {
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
    }

    // Only for files admitting a binary linear map F from gauge labels
    // to readout images. Solve and verify all equations once, before
    // sharing this immutable map between draws. Free columns stay zero.
    using ImageMap = std::array<Set<W>, 64>;

    static std::unique_ptr<ImageMap> image_map(const std::vector<Axis<W>>& axes) {
        std::array<uint64_t, 64> basis{};
        auto map = std::make_unique<ImageMap>();
        for (const Axis<W>& axis : axes) {
            uint64_t g = axis.gauge;
            auto image = axis.img;
            while (g) {
                const int p = std::countr_zero(g);
                if (!basis[p]) {
                    basis[p] = g;
                    (*map)[p] = image;
                    break;
                }
                g ^= basis[p];
                add<W>(image, (*map)[p]);
            }
            if (!g && any<W>(image)) return nullptr;
        }
        for (int p = 63; p >= 0; --p)
            for (uint64_t g = basis[p] & (basis[p] - 1); g; g &= g - 1)
                add<W>((*map)[p], (*map)[std::countr_zero(g)]);
        return map;
    }

    // I = F K^T for the images I and the selected gauge rows K.
    // Let G = K^T K. Every dependent column j yields a basis vector u
    // of ker G with u[j] = 1 and only earlier independent columns besides
    // j. Set w[j] = |Ku|/2 mod 2, zero on independent columns. Thus w
    // and K^T y agree on ker G, so Fw differs from Iy only by a vector
    // in im(FG), precisely the coin space. The same reduced coin basis
    // removes that difference for every draw, including the same seed.
    void solve_projected(const ImageMap& map, Law<W>& law) {
        std::array<uint64_t, 64> gram;
        std::array<Set<W>, 64> support, row;
        int m = 0;
        uint64_t used = 0;
        law.shift = {};
        for (; active; active &= active - 1) {
            const int j = std::countr_zero(active);
            Column<W>& c = columns[j];
            uint64_t x = c.gram;
            Set<W> s = c.axes;
            while (x) {
                const int p = std::countr_zero(x);
                const uint64_t bit = uint64_t{1} << p;
                if (!(used & bit)) {
                    used |= bit;
                    gram[p] = x;
                    support[p] = s;
                    row[m++] = c.row;
                    break;
                }
                x ^= gram[p];
                add<W>(s, support[p]);
            }
            if (!x) {
                int weight = 0;
                for (int w = 0; w < W; ++w) weight += std::popcount(s[w]);
                if (weight & 2) add<W>(law.shift, map[j]);
            }
            c = {};
        }
        reduce_coins(row, m, law);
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
        reduce_coins(row, m, law);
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

// A verified two-word projection with at most 16 low gauges can keep
// just the Gram columns of each share. For net odd set S and gauge j,
// the support is S intersected with the axes carrying j. Its image is
// F applied to the Gram column. Keep the active mask even for a zero
// column, whose support can still contribute a half weight.
struct ProjectedShares {
    struct Part {
        std::array<uint16_t, 16> gram{};
        uint16_t active;
    };
    std::vector<Part> parts;
    std::array<Set<2>, 16> support{};
    std::array<Set<2>, 512> image{};

    ProjectedShares(const std::vector<Axis<2>>& axes, const Solver<2>::ImageMap& map, size_t count) {
        parts.reserve(count);
        for (size_t a = 0; a < axes.size(); ++a) {
            if (!any<2>(axes[a].img)) continue;
            for (uint64_t g = axes[a].gauge; g; g &= g - 1) flip<2>(support[std::countr_zero(g)], static_cast<int>(a));
        }
        for (int half : {0, 1}) {
            auto* table = image.data() + 256 * half;
            for (unsigned i = 1; i < 256; ++i) {
                table[i] = table[i & (i - 1)];
                add<2>(table[i], map[8 * half + std::countr_zero(i)]);
            }
        }
    }

    void keep(const Solver<2>& solver) {
        auto& part = parts.emplace_back();
        part.active = static_cast<uint16_t>(solver.active);
        for (uint64_t g = solver.active; g; g &= g - 1) {
            const int j = std::countr_zero(g);
            part.gram[j] = static_cast<uint16_t>(solver.columns[j].gram);
        }
    }

    void merge(const std::vector<Line<2>>& lines, const uint16_t* from, const uint16_t* end,
               const Set<2>& odd, Solver<2>& solver) const {
        Part sum{};
        for (; from < end; ++from) {
            const uint32_t which = lines[*from].share;
            if (which == kPlain) continue;
            const auto& part = parts[which];
            sum.active |= part.active;
            for (int j = 0; j < 16; ++j) sum.gram[j] ^= part.gram[j];
        }
        solver.active = sum.active;
        for (unsigned g = sum.active; g; g &= g - 1) {
            const int j = std::countr_zero(g);
            const unsigned bits = sum.gram[j];
            auto& column = solver.columns[j];
            column.gram = bits;
            column.row = image[bits & 255];
            add<2>(column.row, image[256 + (bits >> 8)]);
            for (int w = 0; w < 2; ++w) column.axes[w] = odd[w] & support[j][w];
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
    std::vector<Entry> table;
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

// A plan's line count is fixed. Remember one shot count and at most
// 4096 * (8 + 8 + 1) bytes of native arrays, with no borrowed references.
// The bytes of the probabilities, not the address, identify an unchanged law.
struct ShortInversions {
    sdim_native::ForkLock mutex;
    int shots = 0;
    std::vector<double> rates, initial;
    std::vector<uint8_t> last;  // below 86 when the mean is below 30
};

template <int W>
struct File {
    ShortInversions inversions;
    std::unique_ptr<typename Solver<W>::ImageMap> projection;
    std::vector<Line<W>> lines;
    std::vector<Axis<W>> axes;
    std::vector<std::vector<std::pair<int, Column<W>>>> shares;  // of the distinct sets of odd axes of the lines
    std::vector<Law<W>> laws;                                    // of each share alone
    int64_t n = 0;
    sdim_native::ForkLock lock;
    std::vector<std::unique_ptr<Kept<W>>> idle;  // one for each thread that draws at the same time

    [[no_unique_address]] std::conditional_t<W == 2, std::unique_ptr<ProjectedShares>, std::monostate> projected;

    std::unique_ptr<Kept<W>> take() {
        const std::lock_guard<sdim_native::ForkLock> hold(lock);
        if (idle.empty()) return std::make_unique<Kept<W>>();
        auto out = std::move(idle.back());
        idle.pop_back();
        return out;
    }
    void give(std::unique_ptr<Kept<W>> kept) {
        const std::lock_guard<sdim_native::ForkLock> hold(lock);
        idle.push_back(std::move(kept));
    }

    // Apply a net exponent mod 4 once, including when rot and late refer to the same axis.
    void exponent(Line<W>& line, int64_t a, int64_t e, int64_t sign) const {
        if (!e || !any<W>(axes[a].img)) return;
        if (e == 2 || ((((4 - e) >> 1) ^ sign) & 1)) add<W>(line.shift, axes[a].img);
        if (e & 1) flip<W>(line.odd, a);
    }

    // For two-word files with a certified image map, assign distinct
    // masks before allocating their laws. A slot never changes owners.
    // On a hash collision compare the full mask and fall back to the tree.
    void share_projected() requires (W == 2) {
        std::map<Set<W>, uint32_t> collisions;
        std::vector<uint32_t> slot(std::min<size_t>(4096, std::bit_ceil(lines.size())));
        std::vector<uint16_t> first;
        first.reserve(std::min<size_t>(4096, lines.size()));
        for (size_t i = 0; i < lines.size(); ++i) {
            Line<W>& line = lines[i];
            line.share = kPlain;
            if (!any<W>(line.odd)) continue;
            auto& id = slot[Kept<W>::slot(line.odd) & (slot.size() - 1)];
            if (!id) {
                id = static_cast<uint32_t>(i + 1);
            } else if (same<W>(line.odd, lines[id - 1].odd)) {
                line.share = lines[id - 1].share;
                continue;
            } else {
                const auto [it, fresh] = collisions.try_emplace(line.odd, static_cast<uint32_t>(first.size()));
                if (!fresh) {
                    line.share = it->second;
                    continue;
                }
            }
            line.share = static_cast<uint32_t>(first.size());
            first.push_back(static_cast<uint16_t>(i));
        }
        if (first.empty()) return;
        // Amortize the two byte tables over many distinct shares.
        // exponent() never sets an odd bit for an empty image. The
        // projection certificate itself still checks every axis.
        if (first.size() >= 64 && std::all_of(axes.begin(), axes.end(), [](const auto& a) {
                return a.gauge < 65536 || !any<2>(a.img);
            }))
            projected = std::make_unique<ProjectedShares>(axes, *projection, first.size());
        else
            shares.reserve(first.size());
        laws.reserve(first.size());
        Solver<W> solver;
        for (const auto id : first) {
            each<W>(lines[id].odd, [&](int a) { solver.add_axis(axes[a], a); });
            if (projected) {
                projected->keep(solver);
            } else {
                auto& share = shares.emplace_back();
                share.reserve(std::popcount(solver.active));
                for (uint64_t x = solver.active; x; x &= x - 1) {
                    const int j = std::countr_zero(x);
                    share.emplace_back(j, solver.columns[j]);
                }
            }
            solver.solve_projected(*projection, laws.emplace_back());
        }
    }

    // Fills `shares` and `laws` once the lines and axes are in place.
    void share() {
        if constexpr (W == 2) {
            if (!axes.empty()) projection = Solver<W>::image_map(axes);
            if (projection) return share_projected();
        }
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

    void merge(const uint16_t* from, const uint16_t* next, const Set<W>& odd, Solver<W>& solver) const {
        if constexpr (W == 2) {
            if (projected) return projected->merge(lines, from, next, odd, solver);
        }
        for (const uint16_t* at = from; at < next; ++at) {
            const uint32_t which = lines[*at].share;
            if (which == kPlain) continue;
            for (const auto& [k, part] : shares[which]) {
                Column<W>& c = solver.columns[k];
                add<W>(c.row, part.row);
                add<W>(c.axes, part.axes);
                c.gram ^= part.gram;
                solver.active |= uint64_t{1} << k;
            }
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

    // In short sparse packed draws most shots have fewer than three
    // firings. Reserve twelve indices each (24 KiB at 1024 shots) and
    // append them in file order without a count and prefix-sum pass.
    // Overflow must replay the complete input, including duplicate IDs.
    static constexpr uint32_t kInline = 12;
    bool short_order(const int64_t* fs, const int64_t* first, uint32_t shots, Kept<W>& kept) const {
        auto& order = kept.order;
        const uint32_t slots = shots * kInline;
        if (order.size() < slots) order.resize(slots);
        for (uint32_t s = 0; s < shots; ++s) kept.end[s] = s * kInline;
        for (size_t i = 0; i < lines.size(); ++i)
            for (int64_t t = first[i]; t < first[i + 1]; ++t) {
                const uint64_t s = static_cast<uint64_t>(fs[t]);
                if (s >= shots) continue;
                auto& pos = kept.end[s];
                if (pos == (s + 1) * kInline) {
                    std::fill(kept.hit.begin(), kept.hit.end(), uint64_t{0});
                    return false;
                }
                order[pos++] = static_cast<uint16_t>(i);
                kept.hit[s >> 6] |= uint64_t{1} << (s & 63);
            }
        return true;
    }

    // With no odd axes, even exponents have all been folded into the
    // row shifts. No grouping or random coins are needed in this case.
    void plain_short(const int64_t* fs, const int64_t* first, uint64_t shots, int64_t nd,
                     uint8_t* dets, uint8_t* obs) const {
        const size_t bytes = static_cast<size_t>((nd + 7) / 8);
        if (bytes) std::memset(dets, 0, bytes * shots);
        if (nd < n) std::memset(obs, 0, shots);
        const uint64_t mask = (uint64_t{1} << nd) - 1;
        for (size_t i = 0; i < lines.size(); ++i) {
            if (first[i] == first[i + 1]) continue;
            const uint64_t bits = lines[i].shift[0];
            const uint32_t low = static_cast<uint32_t>(bits & mask);
            const uint8_t high = static_cast<uint8_t>(bits >> nd);
            for (int64_t t = first[i]; t < first[i + 1]; ++t) {
                const uint64_t s = static_cast<uint64_t>(fs[t]);
                if (s >= shots) continue;
                for (size_t b = 0; b < bytes; ++b) dets[s * bytes + b] ^= static_cast<uint8_t>(low >> (8 * b));
                if (nd < n) obs[s] ^= high;
            }
        }
    }

    // Private dense draws only, with <= 32 visible bits and no odd
    // axes. Each firing XORs a constant. Accumulate one word per shot
    // (at most 16 KiB) instead of grouping all the line IDs by shot.
    void dense_plain_short(const int64_t* fs, const int64_t* first, size_t shots, uint8_t* out) const {
        const auto width = static_cast<size_t>(n);
        if (!first[lines.size()]) {
            std::memset(out, 0, shots * width);
            return;
        }
        std::vector<uint32_t> rows(shots);
        for (size_t i = 0; i < lines.size(); ++i) {
            if (first[i] == first[i + 1]) continue;
            const auto bits = static_cast<uint32_t>(lines[i].shift[0]);
            for (int64_t t = first[i]; t < first[i + 1]; ++t) {
                const auto s = static_cast<uint64_t>(fs[t]);
                if (s < shots) rows[s] ^= bits;
            }
        }
        // The shared writer may clear padding in later rows. Emit
        // nonzero words in row order and give it the exact buffer end.
        std::memset(out, 0, shots * width);
        Set<W> row{};
        for (size_t s = 0; s < shots; ++s) {
            if (!rows[s]) continue;
            row[0] = rows[s];
            write(row, n, out + s * width, out + shots * width, nullptr);
        }
    }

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
        const bool short_rows = obs && !lo && shots <= 1024 && static_cast<uint64_t>(firings) <= 3 * shots &&
                                short_order(fs, first, static_cast<uint32_t>(shots), *kept);
        if (!short_rows) {
            for (int64_t t = 0; t < firings; ++t) {
                const uint64_t s = static_cast<uint64_t>(fs[t]) - static_cast<uint64_t>(lo);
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
                    const uint64_t s = static_cast<uint64_t>(fs[t]) - static_cast<uint64_t>(lo);
                    if (s < shots) order[ends[s]++] = static_cast<uint16_t>(i);
                }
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
                    const uint16_t* const from = short_rows ? order.data() + s * kInline : next;
                    next = order.data() + ends[s];
                    // The hit mask guarantees at least one line in this range.
                    const Line<W>& head = lines[*from];
                    uint32_t share = head.share;
                    Set<W> row = head.shift, odd = head.odd;
                    int with_share = share != kPlain;
                    if (from + 1 != next) {
                        Set<W> turned = head.turn, flips{};
                        for (const uint16_t* at = from + 1; at < next; ++at) {
                            const Line<W>& line = lines[*at];
                            const bool shares_axes = line.share != kPlain;
                            share = shares_axes ? line.share : share;
                            with_share += shares_axes;
                            // An odd exponent on a turned axis changes its sign.
                            for (int w = 0; w < W; ++w) {
                                row[w] ^= line.shift[w];
                                flips[w] ^= turned[w] & line.odd[w];
                                odd[w] ^= line.odd[w];
                                turned[w] ^= line.turn[w];
                            }
                        }
                        each<W>(flips, [&](int a) { add<W>(row, axes[a].img); });
                    }
                    if (with_share == 1) {
                        if (laws[share].count) toss(row, laws[share], coins());
                        else add<W>(row, laws[share].shift);
                    } else if (any<W>(odd)) {
                        // A plain file or a single shared law needs no table.
                        // For short batches start small. A missed entry only
                        // recomputes a law, with no change to the coin stream.
                        const size_t size = shots <= 1024 ? 64 : size_t{1} << Kept<W>::kBits;
                        if (kept->table.size() < size) kept->table.resize(size);
                        auto& entry = kept->table[Kept<W>::slot(odd) & (kept->table.size() - 1)];
                        if (same<W>(entry.odd, odd)) {
                            toss(row, entry, coins());
                        } else {
                            merge(from, next, odd, kept->solver);
                            if constexpr (W == 2) {
                                if (projection) kept->solver.solve_projected(*projection, own);
                                else kept->solver.solve(axes, own);
                            } else {
                                kept->solver.solve(axes, own);
                            }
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
            // When all observables fit in one byte of the last
            // word, only that word can need splitting or masking.
            if (nd >= 64 * (W - 1) && n - nd <= 8) {
                constexpr size_t prefix = 8 * (W - 1);
                if constexpr (W > 1) std::memcpy(det, row.data(), prefix);
                const int tail = static_cast<int>(nd - 64 * (W - 1));
                uint64_t last = row[W - 1];
                if (nd < n) {  // then tail < 64
                    *obs = static_cast<uint8_t>(last >> tail);
                    last &= (uint64_t{1} << tail) - 1;
                }
                const size_t bytes = static_cast<size_t>((tail + 7) / 8);
                const auto* src = reinterpret_cast<const uint8_t*>(&last);
                if (bytes >= 4) {
                    std::memcpy(det + prefix, src, 4);
                    std::memcpy(det + prefix + bytes - 4, src + bytes - 4, 4);
                } else if (bytes >= 2) {
                    std::memcpy(det + prefix, src, 2);
                    det[prefix + bytes - 1] = src[bytes - 1];
                } else if (bytes) {
                    det[prefix] = src[0];
                }
                return;
            }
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

// The first two children of a stock SeedSequence with a uint64 seed.
// A spawn key pads even a one-word entropy to four words (see xdem_one.cpp).
void short_pool(uint64_t seed, uint32_t key, uint32_t* pool) {
    sdim_native::SeedMixer mixer;
    pool[0] = mixer.hashmix(static_cast<uint32_t>(seed));
    pool[1] = mixer.hashmix(static_cast<uint32_t>(seed >> 32));
    pool[2] = mixer.hashmix(0);
    pool[3] = mixer.hashmix(0);
    for (int src = 0; src < 4; ++src)
        for (int dst = 0; dst < 4; ++dst)
            if (src != dst) pool[dst] = mixer.mix(pool[dst], mixer.hashmix(pool[src]));
    for (int dst = 0; dst < 4; ++dst) pool[dst] = mixer.mix(pool[dst], mixer.hashmix(key));
}

// Private PCG64 for the child-0 stream only. NumPy's 32-bit draws retain the
// unused upper word across the boundary between integers() and choice().
struct ShortPcg {
    using U128 = sdim_native::U128;
    U128 state, inc;
    uint32_t high = 0;
    bool held = false;

    ShortPcg(U128 start, U128 delta) : state(start), inc(delta) {}

    explicit ShortPcg(const uint32_t* pool) {
        uint32_t h = 0x8b51f9ddu;
        uint64_t seed[4] = {};
        for (int i = 0; i < 8; ++i) {
            uint32_t v = pool[i % 4] ^ h;
            h *= 0x58f38dedu;
            v *= h;
            seed[i / 2] |= static_cast<uint64_t>(v ^ (v >> 16)) << (32 * (i % 2));
        }
        inc = ((U128{seed[2]} << 64 | seed[3]) << 1) | 1;
        state = ((U128{seed[0]} << 64 | seed[1]) + inc) * multiplier() + inc;
    }

    static U128 multiplier() { return (U128{0x2360ed051fc65da4ULL} << 64) | 0x4385df649fccf645ULL; }

    uint64_t next() {
        state = state * multiplier() + inc;
        return std::rotr(static_cast<uint64_t>(state ^ (state >> 64)), static_cast<int>(static_cast<uint64_t>(state >> 122)));
    }

    double unit() { return static_cast<double>(next() >> 11) * 0x1p-53; }

    uint32_t next32() {
        if (held) {
            held = false;
            return high;
        }
        const uint64_t pair = next();
        high = static_cast<uint32_t>(pair >> 32);
        held = true;
        return static_cast<uint32_t>(pair);
    }
};

// The BTPE proposal (Kachitvichyanukul and Schmeiser, 1988,
// https://doi.org/10.1145/42372.42381) for 30 < n*p and p <= 1/2.
// Use only decisions shared by the supported generators. NumPy 2.5
// corrected the final Stirling comparison. Defer close calls to the installed version.
// https://numpy.org/doc/stable/release/2.5.0-notes.html#corrections-to-the-btpe-binomial-sampler
// A refusal discards this private stream and replays the entire batch.
int short_btpe(ShortPcg& rng, int n, double p, double mean) {
    constexpr double guard = 1e-8;
    const auto on_edge = [](double x) { return std::abs(x - std::round(x)) <= guard; };
    const double q = 1 - p, variance = mean * q;
    const double peak = (n + 1) * p;
    const int mode = static_cast<int>(peak);
    // A contracted multiply-add and two rounded operations must agree.
    if (static_cast<int>(mean + p) != mode) return -1;
    const double span = 2.195 * std::sqrt(variance) - 4.6 * q;
    if (on_edge(span)) return -1;
    const double center = mode + 0.5, radius = std::floor(span) + 0.5;
    const double left = center - radius, right = center + radius;
    const double height = 0.134 + 20.5 / (mode + 15.3);
    const auto rate = [](double slope) { return slope + 0.5 * slope * slope; };
    const double down = rate((peak - left) / (peak - left * p));
    const double up = rate((right - peak) / (right * q));
    const double box = radius * (1 + 2 * height);
    const double split = box + height / down, area = split + height / up;
    for (int attempt = 0; attempt < 64; ++attempt) {
        const double place = area * rng.unit();
        double v = rng.unit();
        if (v == 0 || std::abs(place - radius) <= guard || std::abs(place - box) <= guard ||
            std::abs(place - split) <= guard) return -1;
        double x;
        if (place < radius) {
            x = center + place - radius * v;
        } else if (place < box) {
            x = left + (place - radius) / height;
            v = 1 - std::abs(x - center) / radius + height * v;
            if (std::abs(v - 1) <= guard) return -1;
            if (v > 1) continue;
        } else {
            const bool low = place < split;
            const double scale = low ? down : up;
            const double distance = -std::log(v) / scale;
            x = low ? left - distance : right + distance;
            v *= (place - (low ? box : split)) * scale;
        }
        if (on_edge(x) || v <= guard) return -1;
        const int k = static_cast<int>(std::floor(x));
        if (k < 0 || k > n) continue;
        if (place < radius) return k;

        const int d = std::abs(mode - k);
        const double limit = variance * 0.5 - 1;
        if (d > 20 && std::abs(d - limit) <= guard) return -1;
        double relative = 0;
        if (d > 20 && d < limit) {
            const double band = (d / variance) * (0.5 + (d * (d / 3.0 + 0.625) + 1.0 / 6) / variance);
            const double side = std::log(v) + d * d / (2 * variance);
            if (std::abs(std::abs(side) - band) <= guard) return -1;
            if (side < -band) return k;
            if (side > band) continue;

            // The squeeze did not decide. Bound both versions' final comparisons
            // around the exact mass ratio instead of reproducing either polynomial.
            // For each factorial z!, the omitted log Stirling term is < 1/(12z)
            // (DLMF 5.11.ii). At z > 20 the truncated correction, even with the
            // older, smaller leading coefficient, is also < 1/(12z) in magnitude.
            // Either sign costs < 1/(6z); use 1/(4z), plus the absolute guard.
            if (std::min({mode, n - mode, k, n - k}) <= 20) return -1;
            relative = 0.25 * (1.0 / mode + 1.0 / (n - mode) + 1.0 / k + 1.0 / (n - k));
        }
        // Walk away from the mode using adjacent binomial mass ratios.
        double mass = 1;
        for (int j = std::min(k, mode) + 1; j <= std::max(k, mode); ++j) {
            const double a = p * (n + 1 - j), b = q * j;
            mass *= k > mode ? a / b : b / a;
        }
        // |mass - v| / max(mass, v) is a lower bound on the absolute log gap.
        if (!(std::abs(mass - v) > guard + relative * std::max(mass, v))) return -1;
        if (v < mass) return k;
    }
    return -1;
}

// Private CPU preparation of a large, ordinary packed GPU draw. Keep
// the caller's PCG64 untouched until every count has been accepted.
// Optional single-line NumPy retries consume only private state. A refusal
// anywhere discards the entire attempt, including all successful retries.
nb::object gpu_firing_offsets(int shots, const Probabilities& p, uint64_t lo, uint64_t hi,
                              uint64_t inc_lo, uint64_t inc_hi, nb::object retry) {
    const size_t n = p.shape(0);
    if (shots < 16384 || shots > 65536 || !std::has_single_bit(static_cast<unsigned>(shots)) ||
        n < 4096 || n > 262144 || !(inc_lo & 1) || reinterpret_cast<uintptr_t>(p.data()) % alignof(double))
        return nb::none();
    RateIndex index;
    std::unique_ptr<Binomial[]> laws(new Binomial[RateIndex::limit]);
    if (!index.build(p, shots, laws.get(), n / 8) || index.mass > 8) return nb::none();
    for (size_t j = 0; j < index.used; ++j) {
        const double rate = laws[j].p;
        const double mean = shots * rate;
        // Stay well inside the respective inversion and BTPE domains.
        if (rate < 0x1p-32 || mean > 256 || std::abs(mean - 30) < 1e-8) return nb::none();
    }
    using U128 = ShortPcg::U128;
    ShortPcg pcg((U128{hi} << 64) | lo, (U128{inc_hi} << 64) | inc_lo);
    std::vector<int64_t> first(n + 1);
    unsigned retries = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& law = laws[index.which[i]];
        int k;
        if (law.last >= 0) {
            k = law.invert(pcg.unit());
            if (k < 0) return nb::none();
        } else {
            const U128 before = pcg.state;
            k = short_btpe(pcg, shots, law.p, shots * law.p);
            if (k < 0) {
                // The proposal may have used several pairs of uniforms.
                // Replay the full line from its *initial* state. No reads
                // of p or writes through caller buffers after calling Python.
                if (retry.is_none() || ++retries > 8) return nb::none();
                const nb::object result = retry(shots, law.p, static_cast<uint64_t>(before),
                                                static_cast<uint64_t>(before >> 64), inc_lo, inc_hi);
                if (!PyTuple_CheckExact(result.ptr())) return nb::none();
                const auto parts = nb::borrow<nb::tuple>(result);
                uint64_t next_lo, next_hi;
                if (parts.size() != 3 || !nb::try_cast(parts[0], k, false) || k < 0 || k > shots ||
                    !nb::try_cast(parts[1], next_lo, false) || !nb::try_cast(parts[2], next_hi, false))
                    return nb::none();
                pcg.state = (U128{next_hi} << 64) | next_lo;
            }
        }
        first[i + 1] = first[i] + k;  // at most 2^18 lines, 2^16 shots
    }
    return nb::make_tuple(sdim_native::numpy_array(std::move(first)),
                          static_cast<uint64_t>(pcg.state), static_cast<uint64_t>(pcg.state >> 64));
}

// Use the same subtractive recurrence on both cold and warm paths. Replay
// the original NumPy stream near either boundary or at the restart cutoff.
int short_invert(int shots, double rate, double u, double mass, int last) {
    int k = 0;
    const double q = 1 - rate;
    while (u > mass) {
        u -= mass;
        if (u <= Binomial::margin || ++k > last) return -1;
        mass = ((shots - k + 1) * rate * mass) / (k * q);
    }
    return mass - u <= Binomial::margin ? -1 : k;
}

bool short_counts(int shots, const double* rates, size_t lines, ShortPcg& pcg,
                  std::vector<int64_t>& starts, ShortInversions& saved) {
    // No dependence on the GIL. Another draw using the entry need not wait.
    // Keep the lock only through the count stage, never across row emission.
    std::unique_lock<sdim_native::ForkLock> hold;
    if (lines >= 128 && lines <= 4096) hold = std::unique_lock(saved.mutex, std::try_to_lock);
    bool remember = hold.owns_lock();
    if (remember) {
        if (saved.shots == shots && saved.rates.size() == lines &&
            !std::memcmp(saved.rates.data(), rates, lines * sizeof(double))) {
            int64_t total = 0;
            for (size_t i = 0; i < lines; ++i) {
                const double mass = saved.initial[i], u = pcg.unit();
                if (mass - u <= Binomial::margin) {
                    const int k = short_invert(shots, saved.rates[i], u, mass, saved.last[i]);
                    if (k < 0) return false;
                    total += k;
                }
                starts[i + 1] = total;
            }
            // At most 4096 * 85 hits fit these inversion laws.
            return true;
        }
        // Invalidate before replacing any part, including on allocation
        // failure. Publish only after a whole eligible draw has succeeded.
        saved.shots = 0;
        saved.rates.resize(lines);
        saved.initial.resize(lines);
        saved.last.resize(lines);
        std::memcpy(saved.rates.data(), rates, lines * sizeof(double));
        rates = saved.rates.data();
    }
    // Keep just the first term of the inversion. Building a whole 512-bin
    // table per distinct rate would dominate small files and short batches.
    struct Entry {
        double rate, first;
        int last;
    };
    Entry cache[16] = {};
    for (size_t i = 0; i < lines; ++i) {
        double p;
        std::memcpy(&p, rates + i, sizeof(p));
        if (!(p >= 0 && p <= 1)) return false;
        starts[i + 1] = starts[i];
        if (p == 0 || p > 0.5) remember = false;
        if (p == 0) continue;
        // NumPy consumes one uniform for p=1, but none for p=0.
        const bool flipped = p > 0.5;
        const double r = flipped ? 1 - p : p;
        const double mean = shots * r;
        int k = 0;
        if (mean >= 30) {
            remember = false;
            if (mean == 30) return false;
            k = short_btpe(pcg, shots, r, mean);
            if (k < 0) return false;
        } else if (r == 0) {
            pcg.next();
        } else {
            const double q = 1 - r;
            const uint64_t bits = std::bit_cast<uint64_t>(r);
            Entry& law = cache[(bits ^ (bits >> 32)) & 15];
            if (law.rate != r) {
                law.rate = r;
                law.first = std::exp(shots * std::log(q));
                law.last = std::min(shots, static_cast<int>(mean + 10 * std::sqrt(mean * q + 1)));
            }
            if (remember) {
                saved.initial[i] = law.first;
                saved.last[i] = static_cast<uint8_t>(law.last);
            }
            k = short_invert(shots, r, pcg.unit(), law.first, law.last);
            if (k < 0) return false;
        }
        starts[i + 1] += flipped ? shots - k : k;
        if (starts[i + 1] > (1 << 20)) return false;
    }
    if (remember) saved.shots = shots;
    return true;
}

// Reproduce _fired(..., ranges=True) for small batches, independently of
// whether a line has special targets. False leaves the caller free to replay
// the entire draw in NumPy. No live generator or output is touched on refusal.
bool short_fired(int shots, const double* rates, size_t lines, ShortPcg& pcg,
                 std::vector<int64_t>& fs, std::vector<int64_t>& first, ShortInversions& saved) {
    if (shots < 2 || shots > kDenseShots || lines > kMostLines || (!rates && lines) || &fs == &first ||
        (shots > 1024 && lines > 4096)) return false;
    std::vector<int64_t> starts(lines + 1);
    if (!short_counts(shots, rates, lines, pcg, starts, saved)) return false;

    // Draw the entire initial hit array before replaying any collisions.
    const BitGen gen{&pcg, nullptr, [](void* p) { return static_cast<ShortPcg*>(p)->next32(); }, nullptr, nullptr};
    std::vector<int64_t> hits(static_cast<size_t>(starts.back()));
    const auto n = static_cast<uint32_t>(shots);
    if (std::has_single_bit(n)) {
        const int shift = 32 - std::countr_zero(n);
        for (auto& hit : hits) hit = pcg.next32() >> shift;
    } else {
        for (auto& hit : hits) hit = static_cast<int64_t>(gen.upto(n - 1));
    }
    if (hits.size() > 1) {
        uint32_t local[1024];
        std::unique_ptr<uint32_t[]> large;
        uint32_t* mark = local;
        if (n <= 1024) {
            std::fill_n(mark, n, 0u);
        } else {
            // Value-initialized stamps on the heap. Keep the existing
            // short draw's stack array even on a worker with a small stack.
            large = std::make_unique<uint32_t[]>(n);
            mark = large.get();
        }
        std::vector<uint64_t> seen;
        for (size_t i = 0; i < lines; ++i) {
            const int64_t start = starts[i], end = starts[i + 1];
            if (end - start < 2) continue;
            const auto stamp = static_cast<uint32_t>(i + 1);
            for (int64_t j = start; j < end; ++j) {
                auto& prev = mark[hits[j]];
                if (prev == stamp) {
                    gen.redraw_small(hits.data() + start, shots, end - start, seen);
                    break;
                }
                prev = stamp;
            }
        }
    }
    fs.swap(hits);
    first.swap(starts);
    return true;
}

bool short_fired(int shots, const double* rates, size_t lines, const uint32_t* pool,
                 std::vector<int64_t>& fs, std::vector<int64_t>& first, ShortInversions& saved) {
    if (!pool) return false;
    ShortPcg pcg(pool);
    return short_fired(shots, rates, lines, pcg, fs, first, saved);
}

// A private GPU host transaction. There is no caller-owned output,
// mutable generator or retained rate index. The existing short sampler
// declines ambiguous probabilities before the caller commits either word.
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_GIL_DISABLED) && !defined(Py_LIMITED_API) && !defined(PYPY_VERSION)
nb::object gpu_short_firings(int shots, const Probabilities& p, uint64_t lo, uint64_t hi,
                             uint64_t inc_lo, uint64_t inc_hi, nb::handle empty) {
    const size_t n = p.shape(0);
    if (shots < 2 || shots > 1024 || n < 128 || n >= 4096 || !(inc_lo & 1) ||
        !p.data() || reinterpret_cast<uintptr_t>(p.data()) % alignof(double))
        return nb::none();
    using U128 = ShortPcg::U128;
    ShortPcg pcg((U128{hi} << 64) | lo, (U128{inc_hi} << 64) | inc_lo);
    ShortInversions scratch;
    std::vector<int64_t> hits, first;
    if (!short_fired(shots, p.data(), n, pcg, hits, first, scratch)) return nb::none();
    auto& np = sdim_native::numpy_out_detail::numpy();
    if (!np.ok() || !np.new_from_descr || np.empty_fn != empty.ptr()) return nb::none();
    return nb::make_tuple(sdim_native::numpy_array(std::move(hits)), sdim_native::numpy_array(std::move(first)),
                          static_cast<uint64_t>(pcg.state), static_cast<uint64_t>(pcg.state >> 64),
                          static_cast<int>(pcg.held), pcg.high);
}
#endif

// Read the native loader's one-dimensional columns without coercions. A
// contiguous view can still be unaligned. Its owner stays pinned until the
// plan owns all its data. The factory is registered only on little endian.
struct ReaderColumn {
    Py_buffer view{};
    int64_t size = 0;

    ReaderColumn() = default;
    ReaderColumn(const ReaderColumn&) = delete;
    ReaderColumn& operator=(const ReaderColumn&) = delete;
    ~ReaderColumn() {
        if (view.obj) PyBuffer_Release(&view);
    }

    void get(nb::handle src, bool real = false) {
        if (PyObject_GetBuffer(src.ptr(), &view, PyBUF_RECORDS_RO)) throw nb::python_error();
        const char* f = view.format;
        if (f && (*f == '@' || *f == '=' || *f == '<')) ++f;
        if (!f || (real ? *f != 'd' : (*f != 'l' && *f != 'q')) || f[1] || view.ndim != 1 || !view.shape ||
            !view.strides || view.suboffsets || view.itemsize != 8 || view.len < 0 || view.len % 8 ||
            view.shape[0] != view.len / 8 || (view.len && !view.buf) || (view.len > 8 && view.strides[0] != 8))
            throw nb::value_error("XdemShots: expected a native contiguous reader column");
        size = view.shape[0];
    }

    int64_t operator[](int64_t i) const {
        if (i < 0 || i >= size) throw nb::value_error("XdemShots: invalid reader offset");
        int64_t value;
        std::memcpy(&value, static_cast<const char*>(view.buf) + 8 * i, 8);
        return value;
    }

    void offsets(int64_t rows, int64_t values) const {
        if (size != rows + 1 || (*this)[0] != 0 || (*this)[rows] != values)
            throw nb::value_error("XdemShots: invalid reader offsets");
        for (int64_t i = 0; i < rows; ++i)
            if ((*this)[i] > (*this)[i + 1]) throw nb::value_error("XdemShots: decreasing reader offsets");
    }
};

// Compare the original bindings in a single call. Use CPython's public
// mapping APIs only while the GIL protects borrowed references. A miss
// takes the normal Python checks, including inherited or replaced hooks.
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_GIL_DISABLED) && !defined(Py_LIMITED_API) && !defined(PYPY_VERSION)
bool same_short_bindings(nb::tuple groups, nb::dict state) {
    if (!PyTuple_CheckExact(groups.ptr()) || !PyDict_CheckExact(state.ptr())) return false;
    // A key can compare equal to e.g. "lines" while raising on a later
    // lookup. Decline before probing any hook, including absent keys the
    // normal Python path may never read. PyDict_Next runs no comparison.
    Py_ssize_t cursor = 0;
    PyObject* entry;
    while (PyDict_Next(state.ptr(), &cursor, &entry, nullptr))
        if (!PyUnicode_CheckExact(entry)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(groups.ptr()); ++i) {
        PyObject* group = PyTuple_GET_ITEM(groups.ptr(), i);
        if (!PyTuple_CheckExact(group)) return false;
        const Py_ssize_t size = PyTuple_GET_SIZE(group);
        if (!(size & 1)) return false;
        PyObject* source = PyTuple_GET_ITEM(group, 0);
        PyObject* dict;
        nb::object owned;
        if (source == Py_None) {
            dict = state.ptr();
        } else if (PyModule_CheckExact(source)) {
            dict = PyModule_GetDict(source);
            if (!dict) throw nb::python_error();
        } else if (PyType_CheckExact(source)) {
            auto* cls = reinterpret_cast<PyTypeObject*>(source);
            if (cls->tp_base != &PyBaseObject_Type) return false;
            // Unlike PyModule_GetDict this returns a new reference.
            owned = nb::steal(PyType_GetDict(cls));
            dict = owned.ptr();
            if (!dict) throw nb::python_error();
        } else if (PyDict_CheckExact(source)) {
            dict = source;
        } else return false;
        for (Py_ssize_t j = 1; j < size; j += 2) {
            PyObject* key = PyTuple_GET_ITEM(group, j);
            if (!PyUnicode_CheckExact(key)) return false;
            PyObject* expected = PyTuple_GET_ITEM(group, j + 1);
            PyObject* found = PyDict_GetItemWithError(dict, key);
            if (!found && PyErr_Occurred()) throw nb::python_error();
            // None stands for a key that must still be absent.
            if (found != (expected == Py_None ? nullptr : expected)) return false;
        }
    }
    return true;
}
#endif

struct XdemShots {
    std::variant<std::monostate, std::unique_ptr<File<1>>, std::unique_ptr<File<2>>, std::unique_ptr<File<4>>> file;

    XdemShots() = default;

    template <typename Fill>
    void assemble(int64_t n, size_t axes, size_t lines, Fill&& fill) {
        const auto make = [&]<int W>() {
            auto out = std::make_unique<File<W>>();
            out->n = n;
            out->axes.resize(axes);
            out->lines.resize(lines, Line<W>{});
            fill.template operator()<W>(*out);
            out->share();
            return out;
        };
        const auto bits = std::max(static_cast<size_t>(n), axes);
        if (bits <= 64) file = make.template operator()<1>();
        else if (bits <= 128) file = make.template operator()<2>();
        else file = make.template operator()<4>();
    }

    // The arrays of XdemModel._kernel_tables, for `n` detectors and observables.
    XdemShots(Ints t_ptr, Ints t_idx, Ints e_ptr, Ints e_axis, Ints e_val, Ints x_ptr, Ints x_axis, Words img,
              Words gauge, Ints sign, int64_t n) {
        const size_t axes = img.shape(0), words = std::max({(static_cast<size_t>(n) + 63) / 64, (axes + 63) / 64, size_t{1}});
        if (n < 0 || words > 4 || t_ptr.shape(0) > kMostLines + 1 || gauge.shape(0) != axes || sign.shape(0) != axes || gauge.shape(1) != 1 ||
            img.shape(1) != std::max<size_t>((static_cast<size_t>(n) + 63) / 64, 1) || !t_ptr.shape(0) ||
            e_ptr.shape(0) != t_ptr.shape(0) || x_ptr.shape(0) != t_ptr.shape(0) || e_val.shape(0) != e_axis.shape(0))
            throw nb::value_error("XdemShots: sizes out of range");
        assemble(n, axes, t_ptr.shape(0) - 1, [&]<int W>(File<W>& out) {
            for (size_t a = 0; a < axes; ++a) {
                out.axes[a] = {{}, gauge.data()[a]};
                std::copy_n(img.data() + a * img.shape(1), img.shape(1), out.axes[a].img.begin());
                // A bit after the last column would show in the next row.
                each<W>(out.axes[a].img, [&](int j) {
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
            for (size_t i = 0; i < out.lines.size(); ++i) {
                Line<W>& line = out.lines[i];
                range(t_ptr, t_idx, i, n, [&](int64_t t, int64_t) { flip<W>(line.shift, t); });
                range(e_ptr, e_axis, i, static_cast<int64_t>(axes), [&](int64_t a, int64_t k) {
                    out.exponent(line, a, e_val.data()[k] & 3, sign.data()[a]);
                });
                line.turn = line.odd;
                range(x_ptr, x_axis, i, static_cast<int64_t>(axes), [&](int64_t a, int64_t) { flip<W>(line.turn, a); });
            }
        });
    }

    // Build from the pristine xdem_read columns. Only the ordinary plan and
    // its reusable workspaces survive this call. Hidden IDs have no readout.
    static XdemShots from_read(nb::handle p, nb::handle ptr, nb::handle idx, nb::handle special, nb::bytes packed,
                               int64_t nd, int64_t no, int64_t gauge) {
        if (nd < 0 || nd > 256 || no < 0 || no > 256 - nd || gauge < 0 || gauge > 64)
            throw nb::value_error("XdemShots: invalid reader dimensions");
        const int64_t n = nd + no;
        ReaderColumn rates, ends, targets, cols[7];
        rates.get(p, true);
        ends.get(ptr);
        targets.get(idx);
        if (rates.size > static_cast<int64_t>(kMostLines)) throw nb::value_error("XdemShots: too many lines");
        const auto& where = cols[0];
        if (!special.is_none()) {
            if (!PyTuple_CheckExact(special.ptr()) || PyTuple_GET_SIZE(special.ptr()) != 7)
                throw nb::value_error("XdemShots: expected seven special columns");
            for (int i = 0; i < 7; ++i) cols[i].get(nb::handle(PyTuple_GET_ITEM(special.ptr(), i)));
            if (where.size > rates.size) throw nb::value_error("XdemShots: too many special lines");
            for (int i : {1, 3, 5}) cols[i].offsets(where.size, cols[i + 1].size);
        }

        ends.offsets(rates.size, targets.size);
        // pack_axes stores sign, then counts and sorted indices for image, gauge and hidden.
        struct ReadAxis {
            Set<4> img{};
            uint64_t gauge = 0;
            int64_t sign;
        };
        std::vector<ReadAxis> axes;
        const char* data = packed.c_str();
        size_t remaining = packed.size();
        const auto next = [&]() {
            if (remaining < 8) throw nb::value_error("XdemShots: truncated axis");
            int64_t value;
            std::memcpy(&value, data, 8);
            data += 8;
            remaining -= 8;
            return value;
        };
        while (remaining) {
            if (axes.size() == 256) throw nb::value_error("XdemShots: too many axes");
            auto& axis = axes.emplace_back();
            axis.sign = next();
            if (axis.sign != 0 && axis.sign != 1) throw nb::value_error("XdemShots: invalid axis sign");
            for (int field = 0; field < 3; ++field) {
                const int64_t size = next(), limit = field == 0 ? n : field == 1 ? gauge : INT32_MAX;
                if (size < 0 || size > limit) throw nb::value_error("XdemShots: invalid axis length");
                int64_t last = -1;
                for (int64_t i = 0; i < size; ++i) {
                    const int64_t j = next();
                    if (j <= last || j >= limit) throw nb::value_error("XdemShots: invalid axis index");
                    if (field == 0) flip<4>(axis.img, j);
                    if (field == 1) axis.gauge |= uint64_t{1} << j;
                    last = j;
                }
            }
        }
        const auto count = static_cast<int64_t>(axes.size());
        XdemShots plan;
        plan.assemble(n, axes.size(), static_cast<size_t>(rates.size), [&]<int W>(File<W>& out) {
            for (size_t i = 0; i < axes.size(); ++i) {
                std::copy_n(axes[i].img.begin(), W, out.axes[i].img.begin());
                out.axes[i].gauge = axes[i].gauge;
            }
            for (int64_t i = 0; i < rates.size; ++i) {
                const double rate = std::bit_cast<double>(rates[i]);
                if (!(rate >= 0 && rate <= 1)) throw nb::value_error("XdemShots: invalid probability");
                for (int64_t k = ends[i]; k < ends[i + 1]; ++k) {
                    const int64_t bit = targets[k];
                    if (bit < 0 || bit >= n) throw nb::value_error("XdemShots: invalid target");
                    flip<W>(out.lines[i].shift, bit);
                }
            }
            for (int64_t i = 0; i < where.size; ++i) {
                const auto id = where[i];
                if (id < 0 || id >= rates.size || (i && id <= where[i - 1]))
                    throw nb::value_error("XdemShots: invalid special line");
                auto& line = out.lines[id];
                int64_t r = cols[3][i], l = cols[5][i], prev = -1;
                const int64_t end_r = cols[3][i + 1], end_l = cols[5][i + 1];
                while (r < end_r || l < end_l) {
                    const auto a = r < end_r ? cols[4][r] >> 1 : INT64_MAX;
                    const auto b = l < end_l ? cols[6][l] >> 1 : INT64_MAX;
                    const auto j = std::min(a, b);
                    if (j <= prev || j >= count) throw nb::value_error("XdemShots: invalid rotation");
                    int e = 0;
                    if (j == a) e += (cols[4][r++] & 1) ? -1 : 1;
                    if (j == b) e += (cols[6][l++] & 1) ? -1 : 1;
                    out.exponent(line, j, e & 3, axes[j].sign);
                    prev = j;
                }
                line.turn = line.odd;
                for (int64_t k = cols[1][i]; k < cols[1][i + 1]; ++k) {
                    const auto j = cols[2][k];
                    if (j < 0 || j >= count) throw nb::value_error("XdemShots: invalid X axis");
                    flip<W>(line.turn, j);
                }
            }
        });
        return plan;
    }

    template <int W>
    static bool write_short(File<W>& f, uint64_t seed, const Probabilities& p, int64_t nd, int64_t shots,
                            bool avx2, uint8_t* dets, uint8_t* obs) {
        std::vector<int64_t> fs, first;
        uint32_t pool[4];
        short_pool(seed, 0, pool);
        if (!short_fired(static_cast<int>(shots), p.data(), p.shape(0), pool, fs, first, f.inversions)) return false;
        short_pool(seed, 1, pool);
        const nb::gil_scoped_release release;
        // Only here are the offsets and firings private. The general draw
        // call also accepts output views over the inputs and groups first.
        if (obs && nd <= 32 && f.n - nd <= 8 && f.laws.empty()) {
            f.plain_short(fs.data(), first.data(), static_cast<uint64_t>(shots), nd, dets, obs);
        } else if (!obs && f.n <= 32 && f.laws.empty()) {
            f.dense_plain_short(fs.data(), first.data(), static_cast<size_t>(shots), dets);
        } else {
            f.draw(avx2, fs.data(), first.data(), 0, shots, pool, nd, dets, obs);
        }
        return true;
    }

    // Make both output arrays directly where they will be filled. False
    // requests the usual caller-allocated pair. None replays the seed.
    nb::object fresh_packed(uint64_t seed, Probabilities p, int64_t nd, int64_t shots,
                            std::string_view isa, nb::handle empty) {
        if (shots < 2 || shots > 1024 || p.shape(0) > kMostLines) return nb::none();
        const bool avx2 = isa == "avx2" || isa == "avx512";
        if (avx2 && !sdim_native::isa_supported(sdim_native::Isa::avx2)) throw nb::value_error("XdemShots: no AVX2");
        auto& np = sdim_native::numpy_out_detail::numpy();
        if (!np.ok() || !np.new_from_descr || np.empty_fn != empty.ptr()) return nb::bool_(false);
        const auto rows = [&](int64_t bits, void*& data) {
            auto* array = np.empty(np.u8, 2, static_cast<size_t>(shots), static_cast<size_t>((bits + 7) / 8), data);
            if (!array) throw nb::python_error();
            return nb::steal(array);
        };
        return std::visit([&](auto& kept) -> nb::object {
            if constexpr (std::is_same_v<std::decay_t<decltype(kept)>, std::monostate>) {
                return nb::none();
            } else {
                auto& f = *kept;
                if (nd < 0 || nd > f.n || f.n == 0 || f.lines.size() != p.shape(0))
                    throw nb::value_error("XdemShots: inconsistent packed sizes");
                void *d = nullptr, *o = nullptr;
                nb::object dets = rows(nd, d), obs = rows(f.n - nd, o);
                if (!d || !o) return nb::bool_(false);
                if (!write_short(f, seed, p, nd, shots, avx2, static_cast<uint8_t*>(d), static_cast<uint8_t*>(o)))
                    return nb::none();
                return nb::make_tuple(dets, obs);
            }
        }, file);
    }

    // The caller owns the same dense matrix as the general reader.
    // Decline before touching it if the private stream cannot be replayed.
    bool draw_dense(uint64_t seed, Probabilities p, Rows out, std::string_view isa) {
        const size_t shots = out.shape(0);
        if (shots < 2 || shots > kDenseShots || p.shape(0) > kMostLines || !out.data()) return false;
        const bool avx2 = isa == "avx2" || isa == "avx512";
        if (avx2 && !sdim_native::isa_supported(sdim_native::Isa::avx2)) throw nb::value_error("XdemShots: no AVX2");
        return std::visit([&](auto& kept) -> bool {
            if constexpr (std::is_same_v<std::decay_t<decltype(kept)>, std::monostate>) {
                return false;
            } else {
                auto& f = *kept;
                if (f.n <= 0 || out.shape(1) != static_cast<size_t>(f.n) || p.shape(0) != f.lines.size())
                    throw nb::value_error("XdemShots: inconsistent dense sizes");
                const auto a = reinterpret_cast<uintptr_t>(p.data()), b = reinterpret_cast<uintptr_t>(out.data());
                if (p.nbytes() && (a <= b ? b - a < p.nbytes() : a - b < out.nbytes()))
                    throw nb::value_error("XdemShots: dense output overlaps probabilities");
                return write_short(f, seed, p, f.n, static_cast<int64_t>(shots), avx2, out.data(), nullptr);
            }
        }, file);
    }

    // A private packed draw on the two children of an integer seed. The
    // fallback starts from that seed again. Refuse before writing either row.
    bool draw_packed(uint64_t seed, Probabilities p, int64_t nd, Rows dets, Rows obs, std::string_view isa) {
        const size_t shots = dets.shape(0);
        if (shots < 2 || shots > 1024 || p.shape(0) > kMostLines || !dets.data() || !obs.data()) return false;
        const bool avx2 = isa == "avx2" || isa == "avx512";
        if (avx2 && !sdim_native::isa_supported(sdim_native::Isa::avx2)) throw nb::value_error("XdemShots: no AVX2");
        return std::visit([&](auto& kept) -> bool {
            if constexpr (std::is_same_v<std::decay_t<decltype(kept)>, std::monostate>) {
                return false;
            } else {
                auto& f = *kept;
                if (nd < 0 || nd > f.n || f.n == 0 || f.lines.size() != p.shape(0) ||
                    dets.shape(1) != static_cast<size_t>((nd + 7) / 8) ||
                    obs.shape(0) != shots || obs.shape(1) != static_cast<size_t>((f.n - nd + 7) / 8))
                    throw nb::value_error("XdemShots: inconsistent packed sizes");
                const auto overlaps = [](const auto& a, const auto& b) {
                    if (!a.nbytes() || !b.nbytes()) return false;
                    const auto x = reinterpret_cast<uintptr_t>(a.data()), y = reinterpret_cast<uintptr_t>(b.data());
                    return x < y ? y - x < a.nbytes() : x - y < b.nbytes();
                };
                if (overlaps(dets, obs) || overlaps(p, dets) || overlaps(p, obs))
                    throw nb::value_error("XdemShots: packed output overlaps another array");
                return write_short(f, seed, p, nd, static_cast<int64_t>(shots), avx2, dets.data(), obs.data());
            }
        }, file);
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
    m.def("_xdem_gpu_firing_offsets", &gpu_firing_offsets, nb::arg("shots"), nb::arg("p").noconvert(),
          nb::arg("lo"), nb::arg("hi"), nb::arg("inc_lo"), nb::arg("inc_hi"), nb::arg("retry") = nb::none());
    m.attr("_stock_xdem_gpu_firing_offsets") = m.attr("_xdem_gpu_firing_offsets");
    m.attr("_stock_xdem_gpu_retry_offsets") = m.attr("_xdem_gpu_firing_offsets");
    // `write` copies words into rows of bytes. Without the class sdim takes the numba path.
    if constexpr (std::endian::native != std::endian::little) return;
    nb::class_<XdemShots>(m, "XdemShots")
        .def(nb::init<Ints, Ints, Ints, Ints, Ints, Ints, Ints, Words, Words, Ints, int64_t>())
#if !defined(Py_GIL_DISABLED)
        .def("_fresh_packed", &XdemShots::fresh_packed, nb::arg("seed"), nb::arg("p").noconvert(), nb::arg("nd"),
             nb::arg("shots"), nb::arg("isa"), nb::arg("empty"))
#endif
        .def("_draw_dense", &XdemShots::draw_dense, nb::arg("seed"), nb::arg("p").noconvert(),
             nb::arg("out").noconvert(), nb::arg("isa"))
        .def("_draw_packed", &XdemShots::draw_packed, nb::arg("seed"), nb::arg("p").noconvert(), nb::arg("nd"),
             nb::arg("dets").noconvert(), nb::arg("obs").noconvert(), nb::arg("isa"))
        .def("draw", &XdemShots::draw, nb::arg("fs").noconvert(), nb::arg("first").noconvert(), nb::arg("lo"),
             nb::arg("hi"), nb::arg("prefix").noconvert(), nb::arg("nd"), nb::arg("dets").noconvert(),
             nb::arg("obs").noconvert().none(), nb::arg("isa"));
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_GIL_DISABLED) && !defined(Py_LIMITED_API) && !defined(PYPY_VERSION)
    m.def("_xdem_gpu_short_firings", &gpu_short_firings, nb::arg("shots").noconvert(), nb::arg("p").noconvert(),
          nb::arg("lo"), nb::arg("hi"), nb::arg("inc_lo"), nb::arg("inc_hi"), nb::arg("empty"));
    m.attr("_stock_xdem_gpu_short_firings") = m.attr("_xdem_gpu_short_firings");
    m.def("_xdem_same_bindings", &same_short_bindings, nb::arg("groups").noconvert(), nb::arg("state").noconvert());
    m.attr("_stock_xdem_same_bindings") = m.attr("_xdem_same_bindings");
#endif
    m.attr("_stock_xdem_shots") = m.attr("XdemShots");
    m.def("_xdem_short_plan", &XdemShots::from_read, nb::arg("p"), nb::arg("ptr"), nb::arg("idx"),
          nb::arg("special").none(), nb::arg("packed").noconvert(), nb::arg("nd").noconvert(),
          nb::arg("no").noconvert(), nb::arg("gauge").noconvert() = 64);
#if !defined(Py_GIL_DISABLED)
    nb::object shots = m.attr("XdemShots");
    if (nb::hasattr(m, "output_array")) m.attr("_stock_xdem_output_array") = m.attr("output_array");
    m.attr("_stock_xdem_draw") = shots.attr("draw");
    m.attr("_stock_xdem_draw_dense") = shots.attr("_draw_dense");
    m.attr("_stock_xdem_short_plan") = m.attr("_xdem_short_plan");
    m.attr("_stock_xdem_draw_packed") = shots.attr("_draw_packed");
    m.attr("_stock_xdem_fresh_packed") = shots.attr("_fresh_packed");
#endif
}

}  // namespace sdim_native
#else
namespace sdim_native {
void register_xdem_shots(nb::module_& m) { register_redraw(m); }
}  // namespace sdim_native
#endif
