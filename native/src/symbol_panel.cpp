// The kernels of symbol_panel.hpp.
#include "symbol_panel.hpp"

#include "frame_events_shared.hpp"
#include "pauli_lines.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>

namespace sdim_native {
namespace {

SDIM_FE_INLINE const Bits* lines_of(const U64* p) { return reinterpret_cast<const Bits*>(p); }
SDIM_FE_INLINE Bits* lines_of(U64* p) { return reinterpret_cast<Bits*>(p); }

// Whether a word has an odd number of ones, without a popcount instruction.
SDIM_FE_INLINE std::uint32_t odd(U64 t) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<std::uint32_t>(__builtin_parityll(t));
#else
    for (int half = 32; half; half >>= 1) t ^= t >> half;
    return static_cast<std::uint32_t>(t & 1);
#endif
}
SDIM_FE_INLINE std::uint32_t odd(const Bits& v) {
    U64 w[8], t = 0;
    std::memcpy(w, &v, 64);
    for (const U64 part : w) t ^= part;
    return odd(t);
}

struct Kernels {
    template <bool OfAlpha>
    static SDIM_FE_INLINE std::uint32_t add_column(U64* d_, const U64* s_, I64 L) {
        Bits* const d = lines_of(d_);
        const Bits* const s = lines_of(s_);
        Bits sum;
        fill(sum, 0);
        for (I64 k = 0; k < L; ++k) {
            const Bits a = d[k], b = d[L + k], sa = s[k], sb = s[L + k];
            sum = sum ^ (OfAlpha ? a & sb : b & sa);
            d[k] = a ^ sa;
            d[L + k] = b ^ sb;
        }
        return odd(sum);
    }
    static SDIM_FE_INLINE std::uint32_t parity(const U64* x, const U64* y, I64 L) {
        Bits sum;
        fill(sum, 0);
        for (I64 k = 0; k < L; ++k) sum = sum ^ (lines_of(x)[k] & lines_of(y)[k]);
        return odd(sum);
    }
    static SDIM_FE_INLINE void add(U64* d, const U64* s, I64 lines) {
        for (I64 k = 0; k < lines; ++k) lines_of(d)[k] = lines_of(d)[k] ^ lines_of(s)[k];
    }
    static SDIM_FE_INLINE std::uint32_t take_rows(U64* d_, const U64* const* rows, const U64* keep, I64 L) {
        static_assert(SymbolPanel::kGroups == 10);
        const Bits* r[10];
        for (int t = 0; t < 10; ++t) r[t] = lines_of(rows[t]);
        const auto sum_at = [&](I64 k, Bits& v) SDIM_TILES_LAMBDA {
            v = (r[0][k] ^ r[1][k] ^ r[2][k]) ^ (r[3][k] ^ r[4][k] ^ r[5][k]) ^
                (r[6][k] ^ r[7][k] ^ (r[8][k] ^ r[9][k]));
        };
        Bits* const d = lines_of(d_);
        Bits sum;
        fill(sum, 0);
        for (I64 k = 0; k < L; ++k) {
            Bits a, b;
            sum_at(k, a);
            sum_at(L + k, b);
            sum = sum ^ (d[k] & b);
            d[k] = d[k] ^ a;
            d[L + k] = (d[L + k] & lines_of(keep)[k]) ^ b;
        }
        return odd(sum);
    }
};

#define SDIM_PANEL_KERNELS(name, target)                                                                            \
    struct name {                                                                                                   \
        target static std::uint32_t multiply(U64* d, const U64* s, I64 L) {                                         \
            return Kernels::add_column<false>(d, s, L);                                                             \
        }                                                                                                           \
        target static std::uint32_t take(U64* d, const U64* s, I64 L) { return Kernels::add_column<true>(d, s, L); } \
        target static std::uint32_t parity(const U64* x, const U64* y, I64 L) { return Kernels::parity(x, y, L); }  \
        target static void add(U64* d, const U64* s, I64 lines) { Kernels::add(d, s, lines); }                      \
        target static std::uint32_t take_rows(U64* d, const U64* const* rows, const U64* keep, I64 L) {             \
            return Kernels::take_rows(d, rows, keep, L);                                                            \
        }                                                                                                           \
        static constexpr ColumnKernels all{multiply, take, parity, add, take_rows};                                 \
    };
SDIM_PANEL_KERNELS(Plain, )
#ifdef SDIM_FE_X86
SDIM_PANEL_KERNELS(Avx2, SDIM_FE_TARGET("avx2"))
SDIM_PANEL_KERNELS(Avx512, SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl"))
#endif
#undef SDIM_PANEL_KERNELS

SDIM_FE_INLINE U64 bit_of(const U64* row, I64 i) { return row[i >> 6] >> (i & 63) & 1; }
SDIM_FE_INLINE void put_bit(U64* row, I64 i, U64 v) {
    row[i >> 6] = (row[i >> 6] & ~(U64{1} << (i & 63))) | v << (i & 63);
}

}  // namespace

const ColumnKernels& column_kernels(Isa isa) {
#ifdef SDIM_FE_X86
    if (isa == Isa::avx512) return Avx512::all;
    if (isa == Isa::avx2) return Avx2::all;
#endif
    (void)isa;
    return Plain::all;
}

SymbolPanel::SymbolPanel(I64 L, const ColumnKernels& kernels)
    : L_(L), kernels_(&kernels) {}

void SymbolPanel::prepare(const U64* noted, const std::vector<Note>& notes) {
    notes_ = notes;
    const int count = static_cast<int>(notes.size());
    const I64 width = 16 * L_;                  // words of a column
    if (groups_.empty()) {
        tables_ = LineStore(I64{kGroups << kGroup} * 2 * L_);
        keep_ = LineStore(L_);
        groups_.resize(static_cast<std::size_t>(kGroups));
    }
    const auto pivot = [&](int j) { return notes[static_cast<std::size_t>(j)].pivot; };
    const auto alpha = [&](int j) { return noted + width * j; };
    const auto beta = [&](int j) { return noted + width * j + 8 * L_; };
    // The outcome before j with the same pivot row, or -1, and the last one with it.
    int before[kNotes], last[kNotes];
    for (int j = 0; j < count; ++j) {
        before[j] = -1;
        last[j] = j;
        for (int i = 0; i < count; ++i) {
            if (pivot(i) != pivot(j)) continue;
            if (i < j) before[j] = i;
            last[j] = std::max(last[j], i);
        }
    }

    // The set s.  Outcome i, if it is taken, changes the entry that a later one k finds.
    U64 reach[kNotes], set_of[kNotes];
    for (int i = 0; i < count; ++i) {
        reach[i] = 0;
        for (int k = i + 1; k < count; ++k)
            if (i > before[k]) reach[i] |= bit_of(alpha(i), pivot(k)) << k;
    }
    for (int k = 0; k < count; ++k) {
        set_of[k] = U64{1} << k;
        for (int i = k; i < count; ++i)
            if (set_of[k] >> i & 1) set_of[k] ^= reach[i];
    }
    reads_.clear();
    for (int k = 0; k < count; ++k) {
        if (before[k] >= 0) continue;
        const I64 word = pivot(k) >> 6;
        const int shift = static_cast<int>(pivot(k) & 60);
        auto at = std::find_if(reads_.begin(), reads_.end(),
                               [&](const Bits4& r) { return r.word == word && r.shift == shift; });
        if (at == reads_.end()) {
            reads_.push_back(Bits4{word, shift, {}, {}});
            at = reads_.end() - 1;
        }
        for (int v = 0; v < 16; ++v)
            if (v >> (pivot(k) & 3) & 1) {
                at->start[v] ^= U64{1} << k;
                at->set[v] ^= set_of[k];
            }
    }

    // One row for each outcome alone, at the places 1, 2, 4, ... of the tables: a with a 1 in its pivot row, which
    // takes the entry of alpha there to 0, and b with the entry that beta gets.  Beta loses its own in all pivot rows.
    U64* const keep = keep_.data();
    std::fill_n(keep, 8 * L_, ~U64{0});
    for (int k = 0; k < count; ++k) put_bit(keep, pivot(k), 0);
    const auto table = [&](int t, int v) { return tables_.data() + width * ((t << kGroup) + v); };
    for (int j = 0; j < count; ++j) {
        U64* const row = table(j / kGroup, 1 << j % kGroup);
        std::memcpy(row, alpha(j), static_cast<std::size_t>(8 * width));
        put_bit(row, pivot(j), 1);
        before_of_[j] = 0;
        for (int i = 0; i < j; ++i)
            before_of_[j] |= U64{kernels_->parity(beta(j), table(i / kGroup, 1 << i % kGroup), L_)} << i;
        rows_of_[j] = 0;
        for (int k = 0; k < count; ++k) {
            if (before[k] >= 0) continue;
            const U64 has = bit_of(beta(j), pivot(k)), gets = j > last[k] ? has : j == last[k];
            rows_of_[j] |= (has ^ gets) << k;
            put_bit(row + 8 * L_, pivot(k), gets);
        }
    }
}

void SymbolPanel::fill(int t) {
    const int count = static_cast<int>(notes_.size());
    const I64 width = 16 * L_;
    const auto table = [&](int v) { return tables_.data() + width * ((t << kGroup) + v); };
    Group& group = groups_[static_cast<std::size_t>(t)];
    std::memset(table(0), 0, static_cast<std::size_t>(8 * width));
    group.before[0] = group.rows[0] = 0;
    group.phase[0] = 0;
    for (int v = 1; v < 1 << kGroup; ++v) {
        const int rest = v & (v - 1), j = t * kGroup + std::countr_zero(static_cast<unsigned>(v));
        const std::size_t at = static_cast<std::size_t>(v), from = static_cast<std::size_t>(rest);
        if (j >= count) {               // no such outcome
            std::memset(table(v), 0, static_cast<std::size_t>(8 * width));
            group.before[at] = group.rows[at] = 0;
            group.phase[at] = 0;
            continue;
        }
        group.before[at] = group.before[from] ^ before_of_[j];
        group.rows[at] = group.rows[from] ^ rows_of_[j];
        group.phase[at] = group.phase[from] + notes_[static_cast<std::size_t>(j)].phase;
        if (rest) {
            std::memcpy(table(v), table(rest), static_cast<std::size_t>(8 * width));
            kernels_->add(table(v), table(v ^ rest), 2 * L_);
        }
    }
}

void SymbolPanel::apply(U64* column, std::uint32_t& kappa) const {
    U64 start = 0, set = 0;
    for (const Bits4& r : reads_) {
        const std::size_t v = column[r.word] >> r.shift & 15;
        start ^= r.start[v];
        set ^= r.set[v];
    }
    U64* const beta = column + 8 * L_;
    if (set == 0) {
        for (I64 w = 0; w < 8 * L_; ++w) beta[w] &= keep_.data()[w];
        return;
    }
    const U64* rows[kGroups];
    U64 both = 0;
    std::uint32_t phase = 0;
    for (int t = 0; t < kGroups; ++t) {
        const std::size_t v = set >> (kGroup * t) & ((1 << kGroup) - 1);
        const Group& group = groups_[static_cast<std::size_t>(t)];
        rows[t] = tables_.data() + 16 * L_ * ((I64{t} << kGroup) + static_cast<I64>(v));
        both ^= (group.before[v] & set) ^ (group.rows[v] & start);
        phase += group.phase[v];
    }
    kappa = (kappa + phase + 2 * (odd(both) ^ kernels_->take_rows(column, rows, keep_.data(), L_))) & 3;
}

}  // namespace sdim_native
