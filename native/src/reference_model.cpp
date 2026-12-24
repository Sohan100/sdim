// The model of a reference shot's outcomes (sdim._reference_affine). At q = 2 the elimination of
// _solve_bits, the product and checks of _model_bits, and _apply_rows. At q > 2 the groups of equal records of
// _distinct, _eliminate_mod (eliminate_mod.cpp) and _apply_mod.
//
// At q = 2, with k random records, m = k + 64 shots and n records, in words of 64 bits, the elimination takes
// O(k m (k + m) / 512) word operations and the product O(n m^2 / 512), both by tables of the 256
// combinations of eight rows (the method of four Russians). The model is unique, so the order of the
// pivots does not show in it.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "axpy_mod.hpp"
#include "compile.hpp"
#include "cpu.hpp"
#include "eliminate_mod.hpp"
#include "numpy_out.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#define SDIM_MODEL_INLINE __forceinline
#else
#define SDIM_MODEL_INLINE inline __attribute__((always_inline))
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {

namespace {

using U64 = std::uint64_t;
using I64 = std::int64_t;
using ConstWords = nb::ndarray<const U64, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstInts = nb::ndarray<const I64, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

using ConstRows = nb::ndarray<const I64, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Records = nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

enum class Outcome { made, no_span, not_linear };

SDIM_MODEL_INLINE void add_words(U64* to, const U64* from, I64 count) {
    for (I64 t = 0; t < count; ++t) to[t] ^= from[t];
}

// table[c] = the sum of the rows of the bits of c, `width` words each, for c < 2^size.
template <class Row>
SDIM_MODEL_INLINE void combinations(U64* table, int size, I64 width, Row row) {
    std::fill_n(table, width, U64{0});
    for (int b = 0; b < size; ++b) {
        const U64* from = row(b);
        for (I64 c = I64{1} << b; c < I64{2} << b; ++c)
            for (I64 t = 0; t < width; ++t) table[c * width + t] = table[(c - (I64{1} << b)) * width + t] ^ from[t];
    }
}

// Reduces the first k columns of the m rows of `width` words at `a` to the identity on the first k rows and to
// zero on the others. False where the rows do not span the k columns.
SDIM_MODEL_INLINE bool eliminate(U64* a, I64 m, I64 k, I64 width, U64* table) {
    for (I64 j = 0; j < k; j += 8) {
        const int size = static_cast<int>(std::min<I64>(8, k - j)), shift = static_cast<int>(j & 63);
        const I64 w = j >> 6, left = width - w;
        const auto row = [&](I64 s) { return a + s * width + w; };
        unsigned pivot[8];      // the bits of the block's pivots, the identity on those found so far
        for (int b = 0; b < size; ++b) {
            const unsigned found = (1u << b) - 1;
            I64 p = -1;
            unsigned bits = 0, parts = 0;
            for (I64 s = j + b; s < m; ++s) {
                bits = static_cast<unsigned>(row(s)[0] >> shift) & 0xFF;
                parts = bits & found;
                for (unsigned e = parts; e; e &= e - 1) bits ^= pivot[std::countr_zero(e)];
                if ((bits >> b) & 1) {
                    p = s;
                    break;
                }
            }
            if (p < 0) return false;
            U64* const at = row(j + b);
            if (p != j + b) std::swap_ranges(at, at + left, row(p));
            for (unsigned e = parts; e; e &= e - 1) add_words(at, row(j + std::countr_zero(e)), left);
            pivot[b] = bits;
            for (int e = 0; e < b; ++e)
                if ((pivot[e] >> b) & 1) {
                    pivot[e] ^= bits;
                    add_words(row(j + e), at, left);
                }
        }
        combinations(table, size, left, [&](int b) { return row(j + b); });
        const U64 mask = (U64{1} << size) - 1;
        for (I64 s = 0; s < m; ++s) {
            if (s >= j && s < j + size) continue;
            const U64 c = (row(s)[0] >> shift) & mask;
            if (c) add_words(row(s), table + c * left, left);
        }
    }
    return true;
}

// out (n rows of kw words, zeros) = the model by record.
SDIM_MODEL_INLINE Outcome model(const U64* rec, I64 n, I64 stride, const I64* rows, I64 k, U64* out) {
    const I64 m = k + 64, kw = (k + 63) >> 6, mw = (m + 63) >> 6, width = kw + mw;
    std::vector<U64> a(static_cast<std::size_t>(m * width)), table(static_cast<std::size_t>(256 * width));
    // Row s: the entries of shot s on the random records, then the unit vector of s.
    for (I64 j = 0; j < k; ++j)
        for (I64 t = 0; t < mw; ++t) {
            U64 v = rec[rows[j] * stride + t];
            if (64 * t + 64 > m && (m & 63)) v &= (U64{1} << (m & 63)) - 1;
            for (; v; v &= v - 1) a[static_cast<std::size_t>((64 * t + std::countr_zero(v)) * width + (j >> 6))] |= U64{1} << (j & 63);
        }
    for (I64 s = 0; s < m; ++s) a[static_cast<std::size_t>(s * width + kw + (s >> 6))] = U64{1} << (s & 63);
    if (!eliminate(a.data(), m, k, width, table.data())) return Outcome::no_span;

    // Bit c of row s of the matrix: whether shot s is in combination c. The first k combinations have the unit
    // draws, the others none, so their records have to sum to zero.
    std::vector<U64> matrix(static_cast<std::size_t>(64 * mw * mw));
    for (I64 c = 0; c < m; ++c)
        for (I64 t = 0; t < mw; ++t)
            for (U64 v = a[static_cast<std::size_t>(c * width + kw + t)]; v; v &= v - 1)
                matrix[static_cast<std::size_t>((64 * t + std::countr_zero(v)) * mw + (c >> 6))] |= U64{1} << (c & 63);

    // Each different record once: a stabilizer that is measured again has the same shifts.
    std::vector<I64> first(static_cast<std::size_t>(n)), distinct, slots(std::bit_ceil(static_cast<std::size_t>(2 * n)), -1);
    for (I64 i = 0; i < n; ++i) {
        const U64* const r = rec + i * stride;
        U64 h = 0, any = 0;
        for (I64 t = 0; t < mw; ++t) {
            h = (h ^ r[t]) * 0x9E3779B97F4A7C15u;
            any |= r[t];
        }
        if (!any) {
            first[static_cast<std::size_t>(i)] = -1;
            continue;
        }
        std::size_t pos = static_cast<std::size_t>(h ^ (h >> 29)) & (slots.size() - 1);
        while (slots[pos] >= 0
               && std::memcmp(rec + distinct[static_cast<std::size_t>(slots[pos])] * stride, r, static_cast<std::size_t>(mw) * 8) != 0)
            pos = (pos + 1) & (slots.size() - 1);
        if (slots[pos] < 0) {
            slots[pos] = static_cast<I64>(distinct.size());
            distinct.push_back(i);
        }
        first[static_cast<std::size_t>(i)] = slots[pos];
    }
    // One table at a time over all records, so that it stays in the cache.
    const I64 count = static_cast<I64>(distinct.size());
    std::vector<U64> sums(static_cast<std::size_t>(count * mw));
    for (I64 g = 0; g < 8 * mw; ++g) {
        combinations(table.data(), 8, mw, [&](int b) { return matrix.data() + (8 * g + b) * mw; });
        for (I64 i = 0; i < count; ++i) {
            const U64 c = (rec[distinct[static_cast<std::size_t>(i)] * stride + (g >> 3)] >> (8 * (g & 7))) & 0xFF;
            if (c) add_words(sums.data() + i * mw, table.data() + c * mw, mw);
        }
    }
    const U64 past = (k & 63) ? ~((U64{1} << (k & 63)) - 1) : 0;
    U64 wrong = 0;
    for (I64 i = 0; i < count; ++i) {
        const U64* const s = sums.data() + i * mw;
        wrong |= s[kw - 1] & past;
        for (I64 t = kw; t < mw; ++t) wrong |= s[t];
    }
    if (wrong) return Outcome::not_linear;
    for (I64 i = 0; i < n; ++i)
        if (const I64 from = first[static_cast<std::size_t>(i)]; from >= 0)
            std::copy_n(sums.data() + from * mw, kw, out + i * kw);
    return Outcome::made;
}

using Model = Outcome (*)(const U64*, I64, I64, const I64*, I64, U64*);

Outcome model_base(const U64* rec, I64 n, I64 stride, const I64* rows, I64 k, U64* out) {
    return model(rec, n, stride, rows, k, out);
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
Outcome model_avx2(const U64* rec, I64 n, I64 stride, const I64* rows, I64 k, U64* out) {
    return model(rec, n, stride, rows, k, out);
}
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,prefer-vector-width=512")))
Outcome model_avx512(const U64* rec, I64 n, I64 stride, const I64* rows, I64 k, U64* out) {
    return model(rec, n, stride, rows, k, out);
}
#endif

// base + A draws mod 2 for A by record.
void outcomes(const U64* columns, I64 n, I64 words, const I64* base, const I64* draws, I64 k, I64* out) {
    std::vector<U64> packed(static_cast<std::size_t>(words));
    for (I64 j = 0; j < k; ++j) packed[static_cast<std::size_t>(j >> 6)] |= static_cast<U64>(draws[j] & 1) << (j & 63);
    for (I64 i = 0; i < n; ++i) {
        U64 sum = 0;
        for (I64 t = 0; t < words; ++t) sum ^= columns[i * words + t] & packed[static_cast<std::size_t>(t)];
        out[i] = (base[i] + (std::popcount(sum) & 1)) & 1;
    }
}

Isa chosen(const std::string& isa) {
    Isa kind = best_isa();
    if (!isa.empty() && (!isa_from_name(isa, kind) || !isa_supported(kind))) throw nb::value_error("unknown instruction set");
    return kind;
}

// (A by record, b) from the k + 64 or more noiseless shots of rec, None where the shots do not span the draws, or
// False where the records are not linear in them.
nb::object model_bits(ConstWords rec, ConstInts rows, ConstInts reference, const std::string& isa) {
    const I64 n = static_cast<I64>(rec.shape(0)), stride = static_cast<I64>(rec.shape(1)), k = static_cast<I64>(rows.shape(0));
    if (k < 1 || k > (I64{1} << 20) || stride < (k + 127) >> 6 || static_cast<I64>(reference.shape(0)) != n)
        throw nb::value_error("the shots, the random records and the reference do not fit together");
    for (I64 j = 0; j < k; ++j)
        if (rows.data()[j] < 0 || rows.data()[j] >= n) throw nb::value_error("a random record is out of range");
    [[maybe_unused]] const Isa kind = chosen(isa);
    Model call = model_base;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (kind == Isa::avx512) call = model_avx512;
    else if (kind == Isa::avx2) call = model_avx2;
#endif
    const I64 kw = (k + 63) >> 6;
    std::vector<U64> columns(static_cast<std::size_t>(n * kw));
    const Outcome made = call(rec.data(), n, stride, rows.data(), k, columns.data());
    if (made == Outcome::no_span) return nb::none();
    if (made == Outcome::not_linear) return nb::bool_(false);
    std::vector<I64> draws(static_cast<std::size_t>(k)), base(static_cast<std::size_t>(n));
    for (I64 j = 0; j < k; ++j) draws[static_cast<std::size_t>(j)] = reference.data()[rows.data()[j]];
    // b = o(r0) - A r0 = o(r0) + A r0 over GF(2).
    outcomes(columns.data(), n, kw, reference.data(), draws.data(), k, base.data());
    return nb::make_tuple(numpy_array<U64>(std::move(columns), static_cast<std::size_t>(n), static_cast<std::size_t>(kw)),
                          numpy_array<I64>(std::move(base)));
}

nb::object model_outcomes(ConstWords columns, ConstInts base, ConstInts draws) {
    const I64 n = static_cast<I64>(columns.shape(0)), words = static_cast<I64>(columns.shape(1)), k = static_cast<I64>(draws.shape(0));
    if (static_cast<I64>(base.shape(0)) != n || k > 64 * words) throw nb::value_error("the model and the draws do not fit together");
    std::vector<I64> out(static_cast<std::size_t>(n));
    outcomes(columns.data(), n, words, base.data(), draws.data(), k, out.data());
    return numpy_array<I64>(std::move(out));
}

// (first, index) of _distinct for the rows of records, and with `old` for the rows with equal entries of it too.
// O(n m) for n rows of m entries.
nb::object record_groups(Records records, std::optional<ConstInts> old) {
    const std::size_t n = records.shape(0), m = records.shape(1);
    if (old && old->shape(0) != n) throw nb::value_error("one old group per record");
    const std::int32_t* const data = records.data();
    const I64* const before = old ? old->data() : nullptr;
    std::vector<I64> first, index(n), slots(std::bit_ceil(std::max<std::size_t>(2 * n, 1)), -1);
    for (std::size_t i = 0; i < n; ++i) {
        const std::int32_t* const row = data + i * m;
        // Four sums side by side, of eight bytes each.
        U64 h[4] = {before ? static_cast<U64>(before[i]) : 0, 1, 2, 3};
        std::size_t s = 0;
        for (; s + 8 <= m; s += 8) {
            U64 part[4];
            std::memcpy(part, row + s, 32);
            for (int l = 0; l < 4; ++l) h[l] = (std::rotl(h[l], 23) ^ part[l]) * 0x9E3779B97F4A7C15u;
        }
        for (; s < m; ++s) h[0] = (std::rotl(h[0], 23) ^ static_cast<std::uint32_t>(row[s])) * 0x9E3779B97F4A7C15u;
        U64 mixed = 0;
        for (const U64 part : h) mixed = (std::rotl(mixed, 23) ^ part ^ part >> 32) * 0x9E3779B97F4A7C15u;
        std::size_t pos = static_cast<std::size_t>(mixed ^ mixed >> 32) & (slots.size() - 1);
        for (; slots[pos] >= 0; pos = (pos + 1) & (slots.size() - 1)) {
            const std::size_t j = static_cast<std::size_t>(first[static_cast<std::size_t>(slots[pos])]);
            if ((!before || before[j] == before[i]) && (m == 0 || std::memcmp(data + j * m, row, m * 4) == 0)) break;
        }
        if (slots[pos] < 0) {
            slots[pos] = static_cast<I64>(first.size());
            first.push_back(static_cast<I64>(i));
        }
        index[i] = slots[pos];
    }
    return nb::make_tuple(numpy_array<I64>(std::move(first)), numpy_array<I64>(std::move(index)));
}

// q in [2, 2**31), and every entry of values in [0, q).
void check_entries(const I64* values, std::size_t n, I64 q) {
    if (q < 2 || q >= (I64{1} << 31)) throw nb::value_error("q must be in 2 .. 2**31 - 1");
    U64 bad = 0;
    for (std::size_t i = 0; i < n; ++i) bad |= static_cast<U64>(values[i]) | (static_cast<U64>(q - 1) - static_cast<U64>(values[i]));
    if (bad >> 63) throw nb::value_error("every entry must be in [0, q)");
}

// The first k rows that _eliminate_mod leaves of the shots, or None where it answers False. q is a prime.
nb::object model_mod(ConstRows shots, ConstInts rows, I64 q, const std::string& isa) {
    const Isa kind = chosen(isa);
    const std::size_t m = shots.shape(0), g = shots.shape(1), k = rows.shape(0);
    if (k < 1 || k > m) throw nb::value_error("the shots and the random records do not fit together");
    for (std::size_t j = 0; j < k; ++j)
        if (rows.data()[j] < 0 || static_cast<std::size_t>(rows.data()[j]) >= g) throw nb::value_error("a random record is out of range");
    check_entries(shots.data(), m * g, q);
    std::vector<I64> out(k * g);
    if (!eliminate_mod(shots.data(), static_cast<I64>(m), static_cast<I64>(g), rows.data(), static_cast<I64>(k), q, kind, out.data()))
        return nb::none();
    return numpy_array<I64>(std::move(out), k, g);
}

// _apply_mod for base in [0, q).
nb::object model_outcomes_mod(ConstRows columns, ConstInts index, ConstInts base, ConstInts draws, I64 q, const std::string& isa) {
    const Isa kind = chosen(isa);
    const std::size_t k = columns.shape(0), g = columns.shape(1), n = index.shape(0);
    if (draws.shape(0) != k || base.shape(0) != n) throw nb::value_error("the model and the draws do not fit together");
    check_entries(base.data(), n, q);
    std::vector<I64> shifts(g), out(n);
    for (std::size_t j = 0; j < k; ++j) {
        const I64 left = draws.data()[j] % q, c = left < 0 ? left + q : left;
        if (c && axpy_mod(shifts.data(), columns.data() + j * g, g, static_cast<U64>(c), static_cast<U64>(q), kind))
            throw nb::value_error("every entry of the model must be in [0, q)");
    }
    for (std::size_t i = 0; i < n; ++i) {
        const I64 at = index.data()[i];
        if (at < 0 || static_cast<std::size_t>(at) >= g) throw nb::value_error("a group is out of range");
        const I64 v = base.data()[i] + shifts[static_cast<std::size_t>(at)];
        out[i] = v >= q ? v - q : v;
    }
    return numpy_array<I64>(std::move(out));
}

}  // namespace

void bind_reference_model(nb::module_& m) {
    m.def("reference_groups", &record_groups, "records"_a.noconvert(), "old"_a.noconvert() = nb::none());
    m.def("reference_model_mod", &model_mod, "shots"_a.noconvert(), "rows"_a.noconvert(), "q"_a, "isa"_a = "");
    m.def("reference_model_outcomes_mod", &model_outcomes_mod, "columns"_a.noconvert(), "index"_a.noconvert(), "base"_a.noconvert(),
          "draws"_a.noconvert(), "q"_a, "isa"_a = "");
    m.def("reference_model_bits", &model_bits, "rec"_a.noconvert(), "rows"_a.noconvert(), "reference"_a.noconvert(), "isa"_a = "",
          "sdim._reference_affine's model at q = 2 from packed noiseless shots: (A by record, b), None where the "
          "shots do not span the draws, or False where the records are not linear in them.");
    m.def("reference_model_outcomes", &model_outcomes, "columns"_a.noconvert(), "base"_a.noconvert(), "draws"_a.noconvert());
}

}  // namespace sdim_native
