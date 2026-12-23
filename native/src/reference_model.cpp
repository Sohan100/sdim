// The model of a reference shot's outcomes at q = 2 (sdim._reference_affine): the elimination of
// _solve_bits, the product and checks of _model_bits, and _apply_rows.
//
// With k random records, m = k + 64 shots and n records, in words of 64 bits, the elimination takes
// O(k m (k + m) / 512) word operations and the product O(n m^2 / 512), both by tables of the 256
// combinations of eight rows (the method of four Russians). The model is unique, so the order of the
// pivots does not show in it.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "compile.hpp"
#include "cpu.hpp"
#include "numpy_out.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define SDIM_MODEL_X86 1
#endif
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
#if defined(SDIM_MODEL_X86)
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

// (A by record, b) from the k + 64 or more noiseless shots of rec, None where the shots do not span the draws, or
// False where the records are not linear in them.
nb::object model_bits(ConstWords rec, ConstInts rows, ConstInts reference, const std::string& isa) {
    const I64 n = static_cast<I64>(rec.shape(0)), stride = static_cast<I64>(rec.shape(1)), k = static_cast<I64>(rows.shape(0));
    if (k < 1 || k > (I64{1} << 20) || stride < (k + 127) >> 6 || static_cast<I64>(reference.shape(0)) != n)
        throw nb::value_error("the shots, the random records and the reference do not fit together");
    for (I64 j = 0; j < k; ++j)
        if (rows.data()[j] < 0 || rows.data()[j] >= n) throw nb::value_error("a random record is out of range");
    Isa kind = best_isa();
    if (!isa.empty() && (!isa_from_name(isa, kind) || !isa_supported(kind))) throw nb::value_error("unknown instruction set");
    Model call = model_base;
#if defined(SDIM_MODEL_X86)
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

}  // namespace

void bind_reference_model(nb::module_& m) {
    m.def("reference_model_bits", &model_bits, "rec"_a.noconvert(), "rows"_a.noconvert(), "reference"_a.noconvert(), "isa"_a = "",
          "sdim._reference_affine's model at q = 2 from packed noiseless shots: (A by record, b), None where the "
          "shots do not span the draws, or False where the records are not linear in them.");
    m.def("reference_model_outcomes", &model_outcomes, "columns"_a.noconvert(), "base"_a.noconvert(), "draws"_a.noconvert());
}

}  // namespace sdim_native
