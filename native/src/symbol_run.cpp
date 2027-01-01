// One run of a circuit with its random outcomes kept as symbols (sdim/tableau/SYMBOLIC.md).  The numbers of
// a column are bits at q = 2, two bit planes at q = 3, and integers of the smallest type that holds 2 q - 1
// at the other q.
//
// * A column has only its cache lines with an entry.  The columns of a code have entries on few qudits, near
//   each other.
// * At odd q the phase of a column is that of its Weyl operator W(alpha, beta).  Commuting columns then
//   multiply without a phase, and a random outcome leaves every phase as it is.
// * A random outcome changes few columns or many.  It is noted, and a column takes the noted ones when a
//   gate or a measurement reads it, or when kPending of them wait, all columns in one pass.  A column with no
//   entry in any of their pivot rows is done after one test.
// * But at q = 3, the columns are flat, all lines in one piece, from the start if a line holds all rows, else once
//   enough of their lines have an entry.  Then a pass takes all noted outcomes at once (symbol_panel.hpp and
//   symbol_digit_panel.hpp).
//
// * One shot needs no forms.  Given draws, a run takes a value for each symbol that a record is, and the
//   constants hold everything but the symbols that no record has yet.
// * Such a run leaves out rounds.  Where the circuit has the same rows again and again and the whole state comes
//   back after one or two rounds without a random outcome, the next rounds give the records of those rounds.
// * Large runs share the gates of a layer and the passes over all columns between threads.  Each thread changes whole
//   columns, so the result doesn't depend on their number (native/threads-in-one-run.md).
//
// sdim/_symbol_run.py has the numba twin.  The forms are the only ones in which each random record is a
// symbol of its own, so any correct run gives the same arrays.
#include "circuit_core.hpp"
#include "core_engines.hpp"
#include "folded_records.hpp"
#include "frame_events_shared.hpp"
#include "held_store.hpp"
#include "kept_frame.hpp"
#include "kept_shots.hpp"
#include "numpy_out.hpp"
#include "repeated_rows.hpp"
#include "run_team.hpp"
#include "signals.hpp"
#include "symbol_digit_panel.hpp"
#include "symbol_draws.hpp"
#include "symbol_panel.hpp"
#include "lengths.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#define SDIM_RESTRICT __restrict
#if defined(__GNUC__) || defined(__clang__)
#define SDIM_LAMBDA_INLINE __attribute__((always_inline))
#define SDIM_APART __attribute__((noinline))        // so that the runs of small circuits stay short
#else
#define SDIM_LAMBDA_INLINE
#define SDIM_APART
#endif

namespace nb = nanobind;

namespace sdim_native {
namespace {

// The rows of a circuit, each a gate id and its operations up to ends[row].  first and second are the
// scalar and its inverse of a MUL, and the units of x and z of a FEEDBACK, whose targets are record numbers.
struct SymbolCircuit {
    std::int64_t n, q;
    RowList list;
    Operands qudits, targets;
    const std::int64_t *first, *second;
    std::int64_t rows;
    bool resets;            // whether a RESET leaves a record
    std::int64_t most_terms;        // the run stops with an error when the records have more terms than this
    SymbolDraws* draws = nullptr;   // for the records of one shot, which are then the constants of SymbolForms
    const RepeatedRows* repeated = nullptr;         // only with draws
    // For a circuit object, instead of the arrays: its runs, which `list` has too, and its kinds.
    const RunPlaces* runs = nullptr;
    const CoreKind* kinds = nullptr;
    FoldedRecords* folded = nullptr;        // takes the values of a long shot with draws, of which SymbolForms then has the last ones
    OutcomeSource* source = nullptr;        // in place of draws, which then only has to be there
    bool handles_signals = false;   // the caller catches Raised, and holds nothing that a handler could wait for
    int threads = 1;                // at most this many, and 1 with runs
    bool weyl = false;      // whether P is |k> to tau^(k^2) |k>, with a phase less at odd q
};

// The operation k of a run: its gate, and its qudits. An M and a RESET take turns in a kMeasureReset.
struct RunStep {
    std::int64_t gate, a, b;
};
SDIM_FE_INLINE RunStep step_of(const CoreRun& run, std::int64_t k) {
    if (run.gate == kMeasureReset) return {k & 1 ? kCoreReset : kCoreM, run.at[k >> 1], 0};
    if (run.gate >= kCoreCnot && run.gate <= kCoreSwap) return {run.gate, run.at[2 * k], run.at[2 * k + 1]};
    return {run.gate, run.at[k], 0};
}

// The records as affine forms: constant, then (symbol, coefficient) for the terms start[r] .. start[r + 1],
// by symbol.  random[r] is the symbol that record r is, or -1.
struct SymbolForms {
    std::vector<std::uint32_t> constant, coef;      // no coef at q = 2, where every coefficient is 1
    std::vector<std::int64_t> start = {0};
    std::vector<std::int32_t> symbol, random;
    std::int64_t left_out = 0;      // operations of repeated rounds that did not run
    std::int64_t gone = 0;          // the values before constant[0], which SymbolCircuit::folded has
};

enum class SymbolError : std::int64_t { none, index, same, record, terms };

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;

constexpr int kPending = SymbolPanel::kNotes;
constexpr I64 kFlatPart = 2;    // the columns become flat when one line in this many has an entry
constexpr I64 kBusyFlatPart = 20;       // the same when the noted outcomes go into many columns
constexpr int kFew = 8;         // a column with more entries than this gives its first one as the pivot
constexpr std::uint32_t kFewColumns = 32;       // a row that no more columns than this have is as good a pivot as any
constexpr I64 kWords = 8;       // the words of a line of 64 bytes
std::atomic<double> shared_work{15000};         // threads share work that takes one of them this many ns
constexpr std::size_t kSignalsAfter = 4096;     // updates of columns between two looks at the clock

SDIM_FE_INLINE U32 add_mod(U32 a, U32 b, U32 q) {
    const U32 t = a + b;
    return t >= q ? t - q : t;
}
// Whether a word has an odd number of ones.  The build has no popcount instruction to count on.
SDIM_FE_INLINE U32 odd(U64 t) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<U32>(__builtin_parityll(t));
#else
    for (int half = 32; half; half >>= 1) t ^= t >> half;
    return static_cast<U32>(t & 1);
#endif
}
SDIM_FE_INLINE U32 negate_mod(U32 a, U32 q) { return a ? q - a : 0; }
SDIM_FE_INLINE U32 mul_mod(U32 a, U32 b, U32 q) { return static_cast<U32>(U64{a} * b % q); }
U32 inverse_mod(U32 a, U32 q) {
    I64 t = 0, next_t = 1, r = q, next_r = a;
    while (next_r != 0) {
        const I64 k = r / next_r;
        t -= k * next_t;
        std::swap(t, next_t);
        r -= k * next_r;
        std::swap(r, next_r);
    }
    return static_cast<U32>(t < 0 ? t + q : t);
}

// A row kind has the numbers mod q of one line, kEntries of them.
//     get, set              one entry
//     mark(s, i)            all bits of an entry
//     add(d, s, factor)     d += c s for the factor of c, and whether d has an entry then
//     each(s, f)            f(i, value) for the entries that are not zero, in order
struct Bits {
    static constexpr bool kQubits = true;
    static constexpr I64 kEntries = 512;
    using Factor = U32;
    explicit Bits(U32) {}
    static SDIM_FE_INLINE Factor factor(U32 c) { return c; }
    static SDIM_FE_INLINE void mark(U64* s, I64 i) { s[i >> 6] |= U64{1} << (i & 63); }
    static SDIM_FE_INLINE U32 get(const U64* s, I64 i) { return static_cast<U32>(s[i >> 6] >> (i & 63)) & 1; }
    static SDIM_FE_INLINE void set(U64* s, I64 i, U32 v) {
        s[i >> 6] = (s[i >> 6] & ~(U64{1} << (i & 63))) | U64{v} << (i & 63);
    }
    SDIM_FE_INLINE bool add(U64* SDIM_RESTRICT d, const U64* SDIM_RESTRICT s, Factor) const {
        U64 any = 0;
        for (I64 k = 0; k < kWords; ++k) any |= d[k] ^= s[k];
        return any != 0;
    }
    SDIM_FE_INLINE void scale(U64*, Factor) const {}
    template <class F>
    static SDIM_FE_INLINE void each(const U64* s, F f) {
        for (I64 k = 0; k < kWords; ++k)
            for (U64 w = s[k]; w; w &= w - 1) f(64 * k + std::countr_zero(w), 1u);
    }
};

// Two planes of 4 words, of the entries that are 1 and of those that are 2.
struct Trits {
    static constexpr bool kQubits = false;
    static constexpr I64 kEntries = 256;
    using Factor = U32;
    explicit Trits(U32) {}
    static SDIM_FE_INLINE Factor factor(U32 c) { return c; }
    static SDIM_FE_INLINE void mark(U64* s, I64 i) {
        s[i >> 6] |= U64{1} << (i & 63);
        s[(i >> 6) + 4] |= U64{1} << (i & 63);
    }
    static SDIM_FE_INLINE U32 get(const U64* s, I64 i) {
        const I64 w = i >> 6;
        return static_cast<U32>((s[w] >> (i & 63) & 1) | (s[w + 4] >> (i & 63) & 1) << 1);
    }
    static SDIM_FE_INLINE void set(U64* s, I64 i, U32 v) {
        const I64 w = i >> 6;
        const U64 keep = ~(U64{1} << (i & 63));
        s[w] = (s[w] & keep) | U64{v & 1} << (i & 63);
        s[w + 4] = (s[w + 4] & keep) | U64{v >> 1} << (i & 63);
    }
    SDIM_FE_INLINE bool add(U64* SDIM_RESTRICT d, const U64* SDIM_RESTRICT s, Factor c) const {
        const U64 *one = s + (c == 1 ? 0 : 4), *two = s + (c == 1 ? 4 : 0);
        U64 any = 0;
        for (I64 j = 0; j < 4; ++j) {
            const U64 a1 = d[j], a2 = d[j + 4], b1 = one[j], b2 = two[j];
            const U64 t = (a1 | b2) ^ (a2 | b1);
            d[j] = (a2 | b2) ^ t;
            d[j + 4] = (a1 | b1) ^ t;
            any |= d[j] | d[j + 4];
        }
        return any != 0;
    }
    SDIM_FE_INLINE void scale(U64* s, Factor c) const {
        if (c == 1) return;
        for (I64 j = 0; j < 4; ++j) {
            const U64 t = s[j];
            s[j] = s[j + 4];
            s[j + 4] = t;
        }
    }
    template <class F>
    static SDIM_FE_INLINE void each(const U64* s, F f) {
        for (I64 j = 0; j < 4; ++j)
            for (U64 w = s[j] | s[j + 4]; w; w &= w - 1) {
                const int bit = std::countr_zero(w);
                f(64 * j + bit, 1u + static_cast<U32>(s[j + 4] >> bit & 1));
            }
    }
};

template <class T, class Wide>
struct Ints {
    static constexpr bool kQubits = false;
    static constexpr I64 kEntries = 64 / sizeof(T);
    static constexpr int kBits = 8 * sizeof(T);
    using Number = T;
    // c s mod q comes from the quotient ratio s / 2^kBits, ratio = c 2^kBits / q, which is at most 1 too small.
    struct Factor {
        T c, ratio;
    };
    U32 q;
    explicit Ints(U32 q_) : q(q_) {}
    SDIM_FE_INLINE Factor factor(U32 c) const {
        return {static_cast<T>(c), c == 1 ? T{0} : static_cast<T>((U64{c} << kBits) / q)};
    }
    static SDIM_FE_INLINE T* of(U64* s) { return reinterpret_cast<T*>(s); }
    static SDIM_FE_INLINE const T* of(const U64* s) { return reinterpret_cast<const T*>(s); }
    static SDIM_FE_INLINE void mark(U64* s, I64 i) { of(s)[i] = static_cast<T>(~T{0}); }
    static SDIM_FE_INLINE U32 get(const U64* s, I64 i) { return of(s)[i]; }
    static SDIM_FE_INLINE void set(U64* s, I64 i, U32 v) { of(s)[i] = static_cast<T>(v); }
    // t mod q for t < 2 q: t - q wraps around to more than t when t < q.
    SDIM_FE_INLINE T reduce(T t) const { return std::min<T>(t, static_cast<T>(t - static_cast<T>(q))); }
    SDIM_FE_INLINE T times(T s, Factor f) const {
        const T k = static_cast<T>(static_cast<Wide>(static_cast<Wide>(f.ratio) * s) >> kBits);
        return reduce(static_cast<T>(static_cast<Wide>(f.c) * s - static_cast<Wide>(k) * static_cast<T>(q)));
    }
    SDIM_FE_INLINE bool add(U64* SDIM_RESTRICT d_, const U64* SDIM_RESTRICT s_, Factor f) const {
        T* SDIM_RESTRICT d = of(d_);
        const T* SDIM_RESTRICT s = of(s_);
        T any = 0;
        if (f.c == 1) {
            for (I64 i = 0; i < kEntries; ++i) any |= d[i] = reduce(static_cast<T>(d[i] + s[i]));
        } else if (f.c == q - 1) {
            for (I64 i = 0; i < kEntries; ++i)
                any |= d[i] = reduce(static_cast<T>(d[i] + static_cast<T>(q) - s[i]));
        } else {
            for (I64 i = 0; i < kEntries; ++i) any |= d[i] = reduce(static_cast<T>(d[i] + times(s[i], f)));
        }
        return any != 0;
    }
    SDIM_FE_INLINE void scale(U64* s_, Factor f) const {
        if (f.c == 1) return;
        T* s = of(s_);
        for (I64 i = 0; i < kEntries; ++i) s[i] = times(s[i], f);
    }
    template <class F>
    static SDIM_FE_INLINE void each(const U64* s, F f) {
        constexpr I64 kWord = 8 / sizeof(T);
        for (I64 k = 0; k < kWords; ++k) {
            if (s[k] == 0) continue;
            for (I64 i = k * kWord; i < (k + 1) * kWord; ++i)
                if (of(s)[i]) f(i, U32{of(s)[i]});
        }
    }
};

// A row of numbers: a mask of its lines that have an entry, and by line where it is in the pool.
struct Handle {
    U64* mask;
    U32* place;
};

// Memory of a row store, or of the one that it is a view of.
struct FreeOwned {
    bool owned = true;
    template <class T>
    void operator()(T* p) const {
        if (owned) delete[] p;
    }
};
template <class T>
using Held = std::unique_ptr<T[], FreeOwned>;
template <class T>
Held<T> view_of(const Held<T>& of) {
    return Held<T>(of.get(), FreeOwned{false});
}

// Rows that store only the lines with an entry.  A line that becomes zero goes back to the pool.
template <class Row>
class Rows {
public:
    static constexpr bool kFlat = false;
    using Handle = sdim_native::Handle;
    Rows(Row row, I64 count, I64 entries)
        : row_(row), lines_((entries + Row::kEntries - 1) / Row::kEntries), words_((lines_ + 63) / 64),
          masks_(new U64[static_cast<std::size_t>(count * words_ + 1)]()),
          places_(new U32[static_cast<std::size_t>(count * lines_ + 1)]) {
        reserve(std::max<I64>(64, count + count / 2));
    }
    // The same rows with room for more entries.
    void widen(I64 count, I64 entries) {
        Rows larger(row_, count, entries);
        for (I64 i = 0; i < count; ++i) {
            const Handle to = larger.at(i), from = at(i);
            for (I64 w = 0; w < words_; ++w) to.mask[w] = from.mask[w];
            for (I64 k = 0; k < lines_; ++k) to.place[k] = from.place[k];
        }
        masks_ = std::move(larger.masks_);
        places_ = std::move(larger.places_);
        lines_ = larger.lines_;
        words_ = larger.words_;
    }
    I64 room() const { return lines_ * Row::kEntries; }

    // The same rows for another thread, with free lines of its own.  It must have enough of them before it changes a
    // row, since only the owner can get more memory.
    Rows view() const { return Rows(*this, 0); }
    void follow(const Rows& owner) {
        pool_ = owner.pool_;
        size_ = owner.size_;
        free_.reserve(static_cast<std::size_t>(size_));
    }
    I64 free_lines() const { return static_cast<I64>(free_.size()); }
    void give(Rows& to, I64 count) {
        to.free_.insert(to.free_.end(), free_.end() - count, free_.end());
        free_.resize(free_.size() - static_cast<std::size_t>(count));
    }
    void grow() { reserve(2 * size_); }
    // The lines with an entry, to their places in a row with all lines.
    void copy_lines(Handle s, U64* to) const {
        each_line(s, [&](I64 k) SDIM_LAMBDA_INLINE { std::memcpy(to + kWords * k, data(s, k), 64); });
    }

    SDIM_FE_INLINE Handle at(I64 i) const { return {masks_.get() + words_ * i, places_.get() + lines_ * i}; }

    SDIM_FE_INLINE U32 get(Handle s, I64 i) const {
        const I64 k = i / Row::kEntries;
        return s.mask[k >> 6] >> (k & 63) & 1 ? Row::get(data(s, k), i % Row::kEntries) : 0;
    }
    SDIM_FE_INLINE void set(Handle s, I64 i, U32 v) {
        const I64 k = i / Row::kEntries;
        if (!(s.mask[k >> 6] >> (k & 63) & 1)) {
            if (v == 0) return;
            std::memset(take(s, k), 0, 64);
        }
        U64* to = data(s, k);
        Row::set(to, i % Row::kEntries, v);
        if (v == 0 && empty(to)) drop(s, k);
    }
    // The line k of a row that has nothing there.
    SDIM_FE_INLINE void put(Handle s, I64 k, const U64* line) {
        if (!empty(line)) std::memcpy(take(s, k), line, 64);
    }
    // At q = 2, the parity of the number of entries in both s and a row with all lines.
    SDIM_FE_INLINE U32 parity_with(Handle s, const U64* all) const {
        U64 t = 0;
        each_line(s, [&](I64 k) SDIM_LAMBDA_INLINE {
            const U64* from = data(s, k);
            for (I64 j = 0; j < kWords; ++j) t ^= from[j] & all[kWords * k + j];
        });
        return odd(t);
    }
    // At q = 2, to += s for a row `to` with all lines.
    SDIM_FE_INLINE void add_to(U64* SDIM_RESTRICT to, Handle s) const {
        each_line(s, [&](I64 k) SDIM_LAMBDA_INLINE {
            const U64* SDIM_RESTRICT from = data(s, k);
            for (I64 j = 0; j < kWords; ++j) to[kWords * k + j] ^= from[j];
        });
    }
    SDIM_FE_INLINE void clear(Handle s) {
        each_line(s, [&](I64 k) SDIM_LAMBDA_INLINE { free_.push_back(s.place[k]); });
        for (I64 w = 0; w < words_; ++w) s.mask[w] = 0;
    }
    // d += c s for the factor of c, where s may be from other rows.
    SDIM_FE_INLINE void add(Handle d, const Rows& other, Handle s, typename Row::Factor factor) {
        for (I64 w = 0; w < words_; ++w)
            for (U64 m = s.mask[w]; m; m &= m - 1) {
                const I64 k = 64 * w + std::countr_zero(m);
                if (d.mask[w] & m & -m) {
                    if (!row_.add(data(d, k), other.data(s, k), factor)) drop(d, k);
                } else {
                    U64* to = take(d, k);
                    std::memcpy(to, other.data(s, k), 64);
                    row_.scale(to, factor);
                }
            }
    }
    SDIM_FE_INLINE void add(Handle d, Handle s, typename Row::Factor factor) { add(d, *this, s, factor); }
    SDIM_FE_INLINE void scale(Handle s, typename Row::Factor factor) {
        each_line(s, [&](I64 k) SDIM_LAMBDA_INLINE { row_.scale(data(s, k), factor); });
    }
    template <class F>
    SDIM_FE_INLINE void each(Handle s, F f) const {
        each_line(s, [&](I64 k) SDIM_LAMBDA_INLINE {
            Row::each(data(s, k), [&](I64 i, U32 v) SDIM_LAMBDA_INLINE { f(k * Row::kEntries + i, v); });
        });
    }
    // The first entry, or -1.
    SDIM_FE_INLINE I64 first(Handle s) const {
        for (I64 w = 0; w < words_; ++w)
            if (s.mask[w]) {
                const I64 k = 64 * w + std::countr_zero(s.mask[w]);
                I64 found = -1;
                Row::each(data(s, k), [&](I64 i, U32) SDIM_LAMBDA_INLINE {
                    if (found < 0) found = i;
                });
                return k * Row::kEntries + found;
            }
        return -1;
    }
    // How many entries there are, with the first kFew in `where`.  Stops early once there are more.
    int few(Handle s, I64* where) const {
        int found = 0;
        for (I64 w = 0; w < words_; ++w)
            for (U64 m = s.mask[w]; m && found <= kFew; m &= m - 1) {
                const I64 k = 64 * w + std::countr_zero(m);
                Row::each(data(s, k), [&](I64 i, U32) SDIM_LAMBDA_INLINE {
                    if (found < kFew) where[found] = k * Row::kEntries + i;
                    ++found;
                });
            }
        return found;
    }
    SDIM_FE_INLINE void mark(Handle s, I64 i) {
        const I64 k = i / Row::kEntries;
        if (!(s.mask[k >> 6] >> (k & 63) & 1)) std::memset(take(s, k), 0, 64);
        Row::mark(data(s, k), i % Row::kEntries);
    }
    // Whether the row s of the other rows has an entry where the row `marks` is marked.
    SDIM_FE_INLINE bool meets(Handle marks, const Rows& other, Handle s) const {
        U64 t = 0;
        for (I64 w = 0; w < words_; ++w)
            for (U64 m = s.mask[w] & marks.mask[w]; m; m &= m - 1) {
                const I64 k = 64 * w + std::countr_zero(m);
                const U64 *a = data(marks, k), *b = other.data(s, k);
                for (I64 j = 0; j < kWords; ++j) t |= a[j] & b[j];
            }
        return t != 0;
    }
    // Adds a row to a list of words, and whether a row is what the list has from `at` on, which moves behind it.
    void save(Handle s, std::vector<U64>& to) const {
        to.insert(to.end(), s.mask, s.mask + words_);
        each_line(s, [&](I64 k) SDIM_LAMBDA_INLINE { to.insert(to.end(), data(s, k), data(s, k) + kWords); });
    }
    bool is_saved(Handle s, const U64*& at) const {
        const std::size_t masks = static_cast<std::size_t>(8 * words_);
        if (std::memcmp(s.mask, at, masks) != 0) return false;
        at += words_;
        for (I64 w = 0; w < words_; ++w)
            for (U64 m = s.mask[w]; m; m &= m - 1, at += kWords)
                if (std::memcmp(data(s, 64 * w + std::countr_zero(m)), at, 64) != 0) return false;
        return true;
    }
    I64 lines() const { return lines_; }
    I64 filled(Handle s) const {
        I64 count = 0;
        for (I64 w = 0; w < words_; ++w) count += std::popcount(s.mask[w]);
        return count;
    }
    // The number of entries of a row at q = 2.
    I64 entries(Handle s) const {
        I64 count = 0;
        each_line(s, [&](I64 k) SDIM_LAMBDA_INLINE {
            for (I64 j = 0; j < kWords; ++j) count += std::popcount(data(s, k)[j]);
        });
        return count;
    }
    bool zero(Handle s) const {
        U64 t = 0;
        for (I64 w = 0; w < words_; ++w) t |= s.mask[w];
        return t == 0;
    }
    // At q = 2, the parity of the number of entries in both a and the row b of the other rows.
    SDIM_FE_INLINE U32 parity(Handle a, const Rows& other, Handle b) const {
        U64 t = 0;
        for (I64 w = 0; w < words_; ++w)
            for (U64 m = a.mask[w] & b.mask[w]; m; m &= m - 1) {
                const I64 k = 64 * w + std::countr_zero(m);
                const U64 *x = data(a, k), *y = other.data(b, k);
                for (I64 j = 0; j < kWords; ++j) t ^= x[j] & y[j];
            }
        return odd(t);
    }

private:
    Rows(const Rows& of, int)
        : row_(of.row_), lines_(of.lines_), words_(of.words_), size_(of.size_), masks_(view_of(of.masks_)),
          store_(view_of(of.store_)), places_(view_of(of.places_)), pool_(of.pool_) {}

    template <class F>
    SDIM_FE_INLINE void each_line(Handle s, F f) const {
        for (I64 w = 0; w < words_; ++w)
            for (U64 m = s.mask[w]; m; m &= m - 1) f(64 * w + std::countr_zero(m));
    }
    static SDIM_FE_INLINE bool empty(const U64* s) {
        U64 t = 0;
        for (I64 j = 0; j < kWords; ++j) t |= s[j];
        return t == 0;
    }

    SDIM_FE_INLINE U64* data(Handle s, I64 k) const { return pool_ + kWords * s.place[k]; }
    // Gives the row the line k, with whatever is in it.  May move the pool.
    SDIM_FE_INLINE U64* take(Handle s, I64 k) {
        if (free_.empty()) reserve(2 * size_);
        s.place[k] = free_.back();
        free_.pop_back();
        s.mask[k >> 6] |= U64{1} << (k & 63);
        return data(s, k);
    }
    SDIM_FE_INLINE void drop(Handle s, I64 k) {
        free_.push_back(s.place[k]);
        s.mask[k >> 6] &= ~(U64{1} << (k & 63));
    }
    void reserve(I64 size) {
        if (!masks_.get_deleter().owned) throw std::logic_error("a view of rows has no free line");
        if (size >= I64{1} << 32) throw std::bad_alloc();
        Held<U64> store(new U64[static_cast<std::size_t>(kWords * (size + 1))]);
        const auto at = reinterpret_cast<std::uintptr_t>(store.get());
        U64* pool = store.get() + ((64 - at % 64) % 64) / 8;
        if (size_) std::memcpy(pool, pool_, static_cast<std::size_t>(64 * size_));
        free_.reserve(static_cast<std::size_t>(size));
        for (I64 k = size - 1; k >= size_; --k) free_.push_back(static_cast<U32>(k));
        store_ = std::move(store);
        pool_ = pool;
        size_ = size;
    }

    Row row_;
    I64 lines_, words_, size_ = 0;
    Held<U64> masks_, store_;
    Held<U32> places_;
    U64* pool_ = nullptr;
    std::vector<U32> free_;
};

// The columns when most lines have an entry: all lines of all rows in one piece, so that the row 2 i + 1 follows
// the row 2 i.
template <class Row>
class FlatRows {
public:
    static constexpr bool kFlat = true;
    using Handle = U64*;
    FlatRows(I64 count, I64 entries)
        : count_(count), lines_((entries + Row::kEntries - 1) / Row::kEntries), store_(count * lines_) {
        std::fill_n(store_.data(), kWords * count * lines_, U64{0});
    }
    FlatRows view() const { return FlatRows(*this, 0); }
    void save(Handle s, std::vector<U64>& to) const { to.insert(to.end(), s, s + kWords * lines_); }
    bool is_saved(Handle s, const U64*& at) const {
        const U64* from = at;
        at += kWords * lines_;
        return std::memcmp(s, from, static_cast<std::size_t>(64 * lines_)) == 0;
    }
    I64 lines() const { return lines_; }
    SDIM_FE_INLINE Handle at(I64 i) const { return store_.data() + kWords * lines_ * i; }
    static SDIM_FE_INLINE U32 get(Handle s, I64 i) {
        return Row::get(s + kWords * (i / Row::kEntries), i % Row::kEntries);
    }
    static SDIM_FE_INLINE void set(Handle s, I64 i, U32 v) {
        Row::set(s + kWords * (i / Row::kEntries), i % Row::kEntries, v);
    }
    template <class F>
    SDIM_FE_INLINE void each(Handle s, F f) const {
        for (I64 k = 0; k < lines_; ++k) {
            const U64* const line = s + kWords * k;
            U64 any = 0;
            for (I64 w = 0; w < kWords; ++w) any |= line[w];
            if (any) Row::each(line, [&](I64 i, U32 v) SDIM_LAMBDA_INLINE { f(k * Row::kEntries + i, v); });
        }
    }
    SDIM_FE_INLINE I64 first(Handle s) const {
        for (I64 w = 0; w < kWords * lines_; ++w) {
            if (s[w] == 0) continue;
            const I64 k = w / kWords;
            I64 found = -1;
            Row::each(s + kWords * k, [&](I64 i, U32) SDIM_LAMBDA_INLINE {
                if (found < 0) found = i;
            });
            return k * Row::kEntries + found;
        }
        return -1;
    }
    // As in Rows.
    int few(Handle s, I64* where) const {
        int found = 0;
        for (I64 k = 0; k < lines_ && found <= kFew; ++k)
            Row::each(s + kWords * k, [&](I64 i, U32) SDIM_LAMBDA_INLINE {
                if (found < kFew) where[found] = k * Row::kEntries + i;
                ++found;
            });
        return found;
    }
    SDIM_FE_INLINE U32 parity_with(Handle s, const U64* all) const {
        U64 t = 0;
        for (I64 w = 0; w < kWords * lines_; ++w) t ^= s[w] & all[w];
        return odd(t);
    }
    SDIM_FE_INLINE void add_to(U64* SDIM_RESTRICT to, Handle s) const {
        const U64* SDIM_RESTRICT from = s;
        for (I64 w = 0; w < kWords * lines_; ++w) to[w] ^= from[w];
    }
    void take(const Rows<Row>& rows) {
        for (I64 i = 0; i < count_; ++i) rows.copy_lines(rows.at(i), at(i));
    }

private:
    FlatRows(const FlatRows& of, int) : count_(of.count_), lines_(of.lines_), store_(of.store_.view()) {}

    I64 count_, lines_;
    LineStore store_;
};

// A number mod q for each row, in one row with all lines at q = 2.
template <class Row>
class Constants {
public:
    explicit Constants(I64 n) {
        const I64 lines = (n + Row::kEntries - 1) / Row::kEntries;
        if constexpr (Row::kQubits) {
            bits_ = LineStore(lines);
            std::fill_n(bits_.data(), kWords * lines, U64{0});
        } else {
            numbers_.assign(static_cast<std::size_t>(n), 0);
        }
    }
    SDIM_FE_INLINE U32 get(I64 i) const {
        if constexpr (Row::kQubits) return Row::get(bits_.data() + kWords * (i / Row::kEntries), i % Row::kEntries);
        else return numbers_[static_cast<std::size_t>(i)];
    }
    SDIM_FE_INLINE void set(I64 i, U32 v) {
        if constexpr (Row::kQubits) Row::set(bits_.data() + kWords * (i / Row::kEntries), i % Row::kEntries, v);
        else numbers_[static_cast<std::size_t>(i)] = v;
    }
    SDIM_FE_INLINE void add(I64 i, U32 v, U32 q) { set(i, add_mod(get(i), v, q)); }
    U64* bits() const { return bits_.data(); }

private:
    LineStore bits_;
    std::vector<U32> numbers_;
};

// What works on flat columns of a kind of row.
template <class Row>
struct FlatKernels {
    using Of = const ColumnKernels*;
    using Panel = SymbolPanel;
    static Of of(Isa isa) { return &column_kernels(isa); }
    static Panel panel(I64 lines, U32, Of kernels) { return {lines, *kernels}; }
};
template <class T, class Wide>
struct FlatKernels<Ints<T, Wide>> {
    using Panel = DigitPanel<T>;
    using Of = typename Panel::Combine;
    static Of of(Isa isa) { return Panel::combine_of(isa); }
    static Panel panel(I64 lines, U32 q, Of combine) { return {lines, q, combine}; }
};

// The last operation on a qudit, the one before it, and whether the last is an M (14) or an M_X (15).
// After the last one nobody reads the columns of the qudit again.  A last M reads only the column of Z once
// the operation before it is done, and a last M_X only that of X.
struct Last {
    I64 at = -1, before = -1, gate = 0;
};
// Of a qudit whose columns must stay those of the state, whether anything uses it again or not.
constexpr Last kInUse{std::numeric_limits<I64>::max(), std::numeric_limits<I64>::max(), 0};

// q = 3 has no panel yet.
template <class Row>
constexpr bool kMayBeFlat = !std::is_same_v<Row, Trits>;

// Lists of entries (at, v), number i from ends[i - 1] to ends[i].
struct Lists {
    struct Entry {
        U32 at, v;
    };
    std::vector<Entry> entries;
    std::vector<std::size_t> ends;
    std::size_t start(std::size_t i) const { return i ? ends[i - 1] : 0; }
};

// The state after some round of a stretch.
struct SavedState {
    bool there = false;
    I64 place = 0, draws = 0;
    std::size_t records = 0, measured = 0;
    std::vector<U32> numbers;       // phases and constants
    std::vector<U64> columns;       // at q = 2
    Lists alphas;                   // at odd q
};

// What one thread needs to change columns.
template <class Columns>
struct Hand {
    template <class... From>
    explicit Hand(std::in_place_t, From&&... from) : columns_(std::forward<From>(from)...) {}
    explicit Hand(Columns columns) : columns_(std::move(columns)) {}
    Columns columns_;               // alpha and beta of column d at 2 d and 2 d + 1
    I64 applies_ = 0;               // since the last flush
    std::size_t updates_ = 0;       // of columns, since the last look for signals
    LineStore scratch_;             // a column
};

template <class Row, class Columns = Rows<Row>>
class Dense : private Hand<Columns> {
    using Own = Hand<Columns>;
    using Own::applies_;
    using Own::columns_;
    using Own::scratch_;
    using Own::updates_;

public:
    static constexpr bool kFlat = Columns::kFlat;
    using Column = typename Columns::Handle;
    using Kernels = FlatKernels<Row>;

    Dense(const SymbolCircuit& circuit, SymbolForms& out)
        : Own(std::in_place, Row(static_cast<U32>(circuit.q)), 4 * circuit.n, circuit.n), c_(circuit), out_(out),
          n_(circuit.n), q_(static_cast<U32>(circuit.q)), row_(q_), noted_(row_, 2 * kPending + 1, circuit.n),
          forms_(row_, circuit.n, 1), outcomes_(row_, 2, 1), kappa_(static_cast<std::size_t>(2 * circuit.n)),
          constants_(circuit.n), slot_(static_cast<std::size_t>(2 * circuit.n)),
          applied_(static_cast<std::size_t>(2 * circuit.n)), last_(static_cast<std::size_t>(circuit.n)),
          weight_(static_cast<std::size_t>(circuit.n), 1) {
        set_start();
    }

    // The same with flat columns from the start.
    Dense(const SymbolCircuit& circuit, SymbolForms& out, typename Kernels::Of kernels)
        requires(kFlat)
        : Own(std::in_place, 4 * circuit.n, circuit.n), c_(circuit), out_(out), n_(circuit.n),
          q_(static_cast<U32>(circuit.q)), row_(q_),
          noted_(2 * kPending, n_), forms_(row_, n_, 1), outcomes_(row_, 2, 1),
          kappa_(static_cast<std::size_t>(2 * n_)),
          constants_(n_), slot_(static_cast<std::size_t>(2 * n_)),
          applied_(static_cast<std::size_t>(2 * n_)), last_(static_cast<std::size_t>(n_)),
          weight_(static_cast<std::size_t>(n_), 1), kernels_(kernels),
          panel_(Kernels::panel(columns_.lines(), q_, kernels)) {
        set_start();
    }

    // Goes on with flat columns where `from` stopped.
    Dense(Dense<Row, Rows<Row>>& from, typename Kernels::Of kernels)
        requires(kFlat)
        : Own(std::in_place, 4 * from.n_, from.n_), c_(from.c_), out_(from.out_), n_(from.n_), q_(from.q_),
          row_(from.row_),
          noted_(2 * kPending, n_), forms_(std::move(from.forms_)), outcomes_(std::move(from.outcomes_)),
          constant_(from.constant_), kappa_(std::move(from.kappa_)), constants_(std::move(from.constants_)),
          slot_(std::move(from.slot_)), applied_(static_cast<std::size_t>(2 * n_)), last_(std::move(from.last_)),
          weight_(std::move(from.weight_)), now_(from.now_), row_now_(from.row_now_),
          hidden_(std::move(from.hidden_)), any_hidden_(from.any_hidden_), in_hidden_(from.in_hidden_),
          measured_(std::move(from.measured_)), kernels_(kernels),
          panel_(Kernels::panel(columns_.lines(), q_, kernels)) {
        columns_.take(from.columns_);
        // The search for repeated rounds goes on, with what it has saved if that has no columns in it.
        stretch_ = from.stretch_;
        round_ = from.round_;
        drawn_ = from.drawn_;
        drawn_before_ = from.drawn_before_;
        failed_ = from.failed_;
        keeps_all_ = from.keeps_all_;
        records_before_ = from.records_before_;
        coins_ = std::move(from.coins_);
        random_ = std::move(from.random_);
        threads_ = from.threads_;
        counted_ = std::move(from.counted_);
        team_ = std::move(from.team_);
        looked_ = from.looked_;
        if constexpr (!Row::kQubits) saved_ = std::move(from.saved_);
    }

    // Whether run() stopped before operation now_, for flat columns to go on.
    bool stopped() const { return stopped_; }

    SymbolError run(I64& where) {
        I64 start = now_;
        const U32 n = static_cast<U32>(n_);
        look_ = n_;
        stopped_ = false;
        next_round(row_now_);
        // Whether the columns should be flat from here on.
        const auto stops = [&](I64 row) SDIM_LAMBDA_INLINE {
            if constexpr (kMayBeFlat<Row> && !kFlat)
                if (look_ <= 0) {
                    look_ = n_;
                    if (is_dense()) {
                        flush();
                        row_now_ = row;
                        stopped_ = true;
                    }
                }
            return stopped_;
        };
        for (I64 row = row_now_; row < c_.rows; ++row) {
            if (row == round_row_ && start == c_.repeated->start(row)) {
                row = at_round(row);
                if (stopped_) return SymbolError::none;
                start = c_.repeated->start(row);
                if (row == c_.rows) break;
            }
            if (threads_ > 1 && row >= alone_until_ && far_apart()) {
                now_ = start;
                if (stops(row)) return SymbolError::none;
                const I64 to = shared_gates(row, start);
                if (to > row) {
                    start = c_.list.end(to - 1);
                    row = to - 1;
                    continue;
                }
            }
            I64 end = 0;
            const CoreRun* const now_run = run_at(row, end);
            I64 g = now_run ? now_run->gate : c_.list.gate(row);
            // A run that goes on with flat columns starts inside of a row.
            const I64 first = now_run ? end - operations_of(*now_run) : 0;
            if (!c_.runs && !((g >= 1 && g <= 16) || g == 22 || g == 33)) {
                start = end;
                continue;
            }
            for (I64 i = start; i < end; ++i) {
                where = now_ = i;
                --look_;
                if (stops(row)) return SymbolError::none;
                I64 a64, b64 = 0;
                if (now_run) {
                    const RunStep now = step_of(*now_run, i - first);
                    g = now.gate, a64 = now.a, b64 = now.b;
                } else {
                    a64 = c_.qudits.at(i);
                    if (a64 < 0) a64 += n_;
                    if (a64 < 0 || a64 >= n_) return SymbolError::index;
                }
                if (!c_.runs && g >= 9 && g <= 13) {
                    b64 = c_.targets.at(i);
                    if (b64 < 0) b64 += n_;
                    if (b64 < 0 || b64 >= n_) return SymbolError::index;
                    if (a64 == b64) return SymbolError::same;
                }
                const U32 a = static_cast<U32>(a64), b = static_cast<U32>(b64), z = a, x = n + a;
                switch (g) {
                    case 14: measure(z, x, true, true); break;
                    case 15:
                        if (i == last_[a].at) {
                            power(*this, slot_[x], q_ - 1);
                            measure(x, z, true, true);
                            break;
                        }
                        hadamard(*this, x, z);
                        measure(z, x, true, true);
                        hadamard(*this, z, x);
                        break;
                    case 16:
                        if (c_.draws && c_.repeated && reset_alone(z, x)) break;
                        measure(z, x, c_.resets, false);
                        shift(slot_[x], q_ - 1);
                        break;
                    case 22:
                        power(*this, slot_[z], now_run ? c_.kinds[now_run->kind].factor % q_ : static_cast<U32>(c_.first[row]));
                        power(*this, slot_[x], now_run ? c_.kinds[now_run->kind].inverse % q_ : static_cast<U32>(c_.second[row]));
                        break;
                    case 33: {
                        const I64 k = c_.targets.at(i);
                        if (k < 0 || k >= static_cast<I64>(measured_.size())) return SymbolError::record;
                        load_record(measured_[static_cast<std::size_t>(k)]);
                        shift(slot_[x], static_cast<U32>(c_.first[row]));
                        shift(slot_[z], static_cast<U32>(c_.second[row]));
                        break;
                    }
                    default: gate(*this, g, a, b);
                }
                if (static_cast<I64>(out_.symbol.size()) > c_.most_terms) return SymbolError::terms;
                look_for_signals();
            }
            start = end;
        }
        finish();
        return SymbolError::none;
    }

private:
    template <class, class>
    friend class Dense;

    // The run of a circuit object at a row, or null for arrays, and where its operations end.
    SDIM_FE_INLINE const CoreRun* run_at(I64 row, I64& end) const {
        if (flat_) {            // most circuits have no loop
            end = flat_ends_[row];
            return flat_ + row;
        }
        if (c_.runs) return &c_.runs->run(row, end);
        end = c_.list.end(row);
        return nullptr;
    }

    void set_start() {
        for (I64 i = 0; i < n_; ++i) {
            columns_.set(beta(static_cast<U32>(i)), i, 1);
            columns_.set(alpha(static_cast<U32>(n_ + i)), i, 1);
        }
        for (I64 i = 0; i < 2 * n_; ++i) slot_[static_cast<std::size_t>(i)] = static_cast<U32>(i);
        // same_stabilizers() needs all columns.  next_round() looks for the last uses when nothing is left to compare.
        keeps_all_ = !Row::kQubits && c_.repeated;
        if (keeps_all_) std::fill(last_.begin(), last_.end(), kInUse);
        else find_last_uses();
    }

    // Whether enough lines have an entry, from one column in 16.
    bool is_dense() const {
        I64 filled = 0, seen = 0;
        for (I64 d = 0; d < 2 * n_; d += 16, seen += 2 * columns_.lines())
            filled += columns_.filled(alpha(static_cast<U32>(d))) + columns_.filled(beta(static_cast<U32>(d)));
        return flat_part_ * filled >= seen;
    }

    void find_last_uses() {
        I64 left = 2 * n_;              // uses to find, from the end of the circuit
        const auto use = [&](I64 a, I64 i, I64 g) SDIM_LAMBDA_INLINE {
            if (a < 0) a += n_;
            if (a < 0 || a >= n_) return;       // run() refuses it
            Last& last = last_[static_cast<std::size_t>(a)];
            if (last.before >= 0) return;
            --left;
            if (last.at < 0) {
                last.at = i;
                last.gate = g;
            } else {
                last.before = i;
            }
        };
        // With repeated rounds most operations do not run, and reading them all would take longer than the rest.
        // Then a qudit without a use for long counts as used at the place where the scan stops.
        const I64 patience = c_.repeated ? 8 * n_ + 64 : std::numeric_limits<I64>::max();
        I64 progress = c_.rows ? c_.list.end(c_.rows - 1) : 0, left_then = left;
        for (I64 row = c_.rows - 1; row >= 0 && left > 0; --row) {
            I64 end = 0;
            const CoreRun* const run = run_at(row, end);
            const I64 g = run ? 0 : c_.list.gate(row), start = run ? end - operations_of(*run) : row ? c_.list.end(row - 1) : 0;
            if (left != left_then) {
                left_then = left;
                progress = end;
            } else if (progress - end > patience) {
                for (Last& last : last_) {
                    if (last.at < 0) last.at = end - 1;
                    if (last.before < 0) last.before = end - 1;
                }
                return;
            }
            if (run) {
                for (I64 i = end - 1; i >= start; --i) {
                    const RunStep now = step_of(*run, i - start);
                    use(now.a, i, now.gate);
                    if (now.gate >= 9 && now.gate <= 13) use(now.b, i, now.gate);
                }
            } else if ((g >= 1 && g <= 16) || g == 22 || g == 33) {
                for (I64 i = end - 1; i >= start; --i) {
                    use(c_.qudits.at(i), i, g);
                    if (g >= 9 && g <= 13) use(c_.targets.at(i), i, g);
                }
            }
        }
    }

    // Whether the column of Z (or of X) of a qudit is read from this operation on.
    SDIM_FE_INLINE bool needs(I64 a, bool of_x) const {
        const Last& last = last_[static_cast<std::size_t>(a)];
        return now_ <= last.at && (now_ <= last.before || last.gate != (of_x ? 14 : 15));
    }

    SDIM_FE_INLINE Column alpha(U32 d) const { return columns_.at(2 * I64{d}); }
    SDIM_FE_INLINE Column beta(U32 d) const { return columns_.at(2 * I64{d} + 1); }

    // One of the gates 1 .. 13.
    SDIM_FE_INLINE void gate(Own& h, I64 g, U32 a, U32 b) {
        const U32 n = static_cast<U32>(n_), z = a, x = n + a;
        switch (g) {
            case 1: turn(slot_[z], 1); break;
            case 2: turn(slot_[z], q_ - 1); break;
            case 3: turn(slot_[x], q_ - 1); break;
            case 4: turn(slot_[x], 1); break;
            case 5: hadamard(h, z, x); break;
            case 6: hadamard(h, x, z); break;
            case 7:
            case 8:
                multiply(h, slot_[x], slot_[z], g == 7);
                // X Z^-1 = omega^(1/2) W(1, -1), and -i X Z at q = 2.
                if constexpr (Row::kQubits)
                    kappa_[slot_[x]] = (kappa_[slot_[x]] + (g == 7 ? 3 : 1)) & 3;
                else if (!c_.weyl)      // Z^((q + 1) / 2) after the P takes this phase away
                    turn(slot_[x], g == 7 ? (q_ + 1) / 2 : (q_ - 1) / 2);
                break;
            case 9:
            case 10:
                multiply(h, slot_[b], slot_[z], g == 10);
                multiply(h, slot_[x], slot_[n + b], g == 9);
                break;
            case 11:
            case 12:
                multiply(h, slot_[x], slot_[b], g == 11);
                multiply(h, slot_[n + b], slot_[z], g == 11);
                break;
            case 13:
                std::swap(slot_[z], slot_[b]);
                std::swap(slot_[x], slot_[n + b]);
                break;
            default: break;
        }
    }

    // The column d times omega^k.
    SDIM_FE_INLINE void turn(U32 d, U32 k) {
        kappa_[d] = Row::kQubits ? (kappa_[d] + 2 * k) & 3 : add_mod(kappa_[d], k, q_);
    }

    // (z, x) becomes (x, z^-1).
    SDIM_FE_INLINE void hadamard(Own& h, U32 z, U32 x) {
        std::swap(slot_[z], slot_[x]);
        if constexpr (!Row::kQubits) power(h, slot_[x], q_ - 1);
    }

    // Column d times column e or its inverse.  Both commute, except for the P gate, which adds its phase.
    void multiply(Own& h, U32 d, U32 e, bool minus) {
        ++h.updates_;
        touch(h, d);
        touch(h, e);
        if constexpr (kFlat && Row::kQubits) {
            kappa_[d] = (kappa_[d] + kappa_[e] + 2 * kernels_->multiply(alpha(d), alpha(e), h.columns_.lines())) & 3;
        } else {
            if constexpr (Row::kQubits)
                kappa_[d] = (kappa_[d] + kappa_[e] + 2 * h.columns_.parity(beta(d), h.columns_, alpha(e))) & 3;
            else
                kappa_[d] = add_mod(kappa_[d], minus ? negate_mod(kappa_[e], q_) : kappa_[e], q_);
            if constexpr (kFlat) {
                add_flat(alpha(d), alpha(e), minus ? q_ - 1 : 1);
            } else {
                const auto factor = row_.factor(minus ? q_ - 1 : 1);
                h.columns_.add(alpha(d), alpha(e), factor);
                h.columns_.add(beta(d), beta(e), factor);
            }
        }
    }

    // Flat columns at q > 2: alpha and beta of d += c times those of s.
    SDIM_FE_INLINE void add_flat(U64* d, const U64* s, U32 c) const {
        using T = typename Row::Number;
        const T by = static_cast<T>(c);
        kernels_(Row::of(d), Row::of(s), 0, &by, 1, 2 * Row::kEntries * columns_.lines(), q_);
    }

    void power(Own& h, U32 d, U32 c) {
        if constexpr (!Row::kQubits) {
            if (c == 1) return;
            touch(h, d);
            if constexpr (kFlat) {
                const std::size_t words = static_cast<std::size_t>(2 * kWords * h.columns_.lines());
                if (h.scratch_.data() == nullptr) h.scratch_ = LineStore(2 * h.columns_.lines());
                std::copy_n(alpha(d), words, h.scratch_.data());
                std::fill_n(alpha(d), words, U64{0});
                add_flat(alpha(d), h.scratch_.data(), c);
            } else {
                h.columns_.scale(alpha(d), row_.factor(c));
                h.columns_.scale(beta(d), row_.factor(c));
            }
            kappa_[d] = mul_mod(kappa_[d], c, q_);
        }
    }

    // --------------------------------------------------------------------------------------------
    // Repeated rounds

    // The entries of the alphas, or of the betas, by place.
    template <class Of>
    Lists entries_of(Of of) const {
        Lists all;
        all.ends.reserve(slot_.size());
        all.entries.reserve(4 * slot_.size());
        for (const U32 d : slot_) {
            columns_.each(of(d), [&](I64 i, U32 v) SDIM_LAMBDA_INLINE {
                all.entries.push_back({static_cast<U32>(i), v});
            });
            all.ends.push_back(all.entries.size());
        }
        return all;
    }

    // Sets round_row_ to the first row from `row` on where a round of a stretch ends, or to -1.
    void next_round(I64 row) {
        round_row_ = -1;
        if (!c_.repeated) return;
        for (; const RepeatedRows::Stretch* const next = c_.repeated->stretch(stretch_);
             ++stretch_, saved_.there = false, failed_ = 0, records_before_ = -1) {
            const RepeatedRows::Stretch& s = *next;
            if (failed_ >= kFailures) continue;
            for (round_ = std::max(round_, s.first + s.period); round_ + s.period <= s.end; round_ += s.period)
                if (c_.repeated->row(round_) >= row) {
                    round_row_ = c_.repeated->row(round_);
                    return;
                }
        }
        if (keeps_all_) {
            keeps_all_ = false;
            std::fill(last_.begin(), last_.end(), Last{});
            find_last_uses();
        }
    }

    // At the end of a round, before `row`.  Returns the row to go on with.
    I64 at_round(I64 row) {
        const RepeatedRows::Stretch& s = *c_.repeated->stretch(stretch_);
        now_ = c_.repeated->start(row);
        if (saved_.there && saved_.draws != drawn_) {
            saved_.there = false;
            ++failed_;
        }
        const bool quiet = drawn_ == drawn_before_;
        drawn_before_ = drawn_;
        // At odd q an ancilla without a reset counts up, and nothing repeats.  Saving the state of a small code costs
        // more than a round then, so a short stretch has to show two equal rounds first.
        const std::size_t size = made();
        const bool likely = Row::kQubits || (s.end - s.first) >= kManyRounds * s.period
                            || (records_before_ >= 0 && same_records(size - static_cast<std::size_t>(records_before_)));
        records_before_ = static_cast<I64>(size);
        if (in_hidden_ != 0) {
            failed_ = kFailures;        // the forms are not empty
        } else if (saved_.there) {
            if (pending_) flush();      // the outcomes of reset_alone()
            const I64 shift = round_ - saved_.place;
            const std::size_t records =
                (made() - saved_.records) / static_cast<std::size_t>(shift / s.period);
            if ((Row::kQubits || same_records(records)) && is_saved(c_.repeated->lookback(saved_.place, round_))) {
                const I64 rounds = (s.end - round_) / shift;
                const I64 same = c_.repeated->same(round_, round_ + rounds * shift, shift) / shift;
                repeat_records(same);
                failed_ = kFailures;
                const I64 to = round_ + same * shift;
                const I64 next = to < s.end ? c_.repeated->row(to) : c_.repeated->row(to - 1) + 1;
                out_.left_out += c_.repeated->start(next) - c_.repeated->start(row);
                row = next;
            } else if (shift >= kMostRounds * s.period) {
                // With coins the first round can still differ from the later ones, so there is a second attempt from here.
                if (++failed_ < kFailures && !coins_.empty() && round_ + 2 * s.period <= s.end) save();
                else failed_ = kFailures;
            }
        } else if (round_ + 2 * s.period > s.end) {
            failed_ = kFailures;        // no round would be left out
        } else if (likely && failed_ < kFailures && (failed_ == 0 || quiet)) {
            if (pending_) flush();
            if constexpr (kMayBeFlat<Row> && !kFlat)
                if (is_dense()) {
                    row_now_ = row;
                    stopped_ = true;
                    return row;
                }
            save();
        }
        next_round(row + 1);
        return row;
    }

    void save() {
        saved_.there = true;
        saved_.place = round_;
        saved_.draws = drawn_;
        saved_.records = made();
        saved_.measured = measured_.size();
        saved_.numbers.clear();
        saved_.numbers.reserve(static_cast<std::size_t>(3 * n_));
        for (const U32 d : slot_) saved_.numbers.push_back(kappa_[d]);
        for (I64 i = 0; i < n_; ++i) saved_.numbers.push_back(constants_.get(i));
        if constexpr (Row::kQubits) {
            saved_.columns.clear();
            if constexpr (kFlat) saved_.columns.reserve(static_cast<std::size_t>(4 * n_ * kWords * columns_.lines()));
            for (const U32 d : slot_) {
                columns_.save(alpha(d), saved_.columns);
                columns_.save(beta(d), saved_.columns);
            }
        } else {
            saved_.alphas = entries_of([&](U32 d) { return alpha(d); });
        }
    }

    // The stabilizers of the saved state.  Number i is the product of (Weyl operator of place `at`)^v for its entries,
    // and it is what the run takes to W(0, -e_i).  It has X_a as often as the alpha of Z_a has an entry i, and Z_a minus
    // as often as the alpha of X_a has one, since the columns are symplectic.  That holds while keeps_all_ does.
    Lists saved_stabilizers() const {
        const Lists& alphas = saved_.alphas;
        Lists made;
        const std::size_t n = static_cast<std::size_t>(n_);
        std::vector<std::size_t>& ends = made.ends;
        ends.assign(n + 1, 0);
        for (const auto& e : alphas.entries) ++ends[e.at + 1];
        for (std::size_t i = 1; i <= n; ++i) ends[i] += ends[i - 1];
        made.entries.resize(alphas.entries.size());
        // ends[i] counts up from the start of i to its end.
        for (std::size_t at = 0; at < 2 * n; ++at)
            for (std::size_t k = alphas.start(at); k < alphas.ends[at]; ++k) {
                const auto [i, v] = alphas.entries[k];
                made.entries[ends[i]++] = {static_cast<U32>(at < n ? at + n : at - n), at < n ? v : negate_mod(v, q_)};
            }
        ends.pop_back();
        return made;
    }

    // Whether the last round gave the records of the one before, but for coins.  If not, the state is hardly back.
    bool same_records(std::size_t records) const {
        const std::size_t size = made();
        if (size < 2 * records) return false;
        const auto coin = [&](std::size_t k) { return std::binary_search(coins_.begin(), coins_.end(), static_cast<I64>(k)); };
        for (std::size_t k = size - records; k < size; ++k)
            if (value_at(k) != value_at(k - records) && !(coin(k) && coin(k - records))) return false;
        return true;
    }

    // Whether everything that a later operation can read is as it was: the state, and the records that a FEEDBACK of
    // the stretch may look back at.  No outcome may wait.
    bool is_saved(I64 lookback) const {
        if constexpr (Row::kQubits) {
            if (!same_columns()) return false;
        } else {
            if (!same_stabilizers()) return false;
        }
        if (lookback > static_cast<I64>(saved_.measured)) return false;
        const auto value = [&](std::size_t k) { return value_at(static_cast<std::size_t>(measured_[k])); };
        for (std::size_t k = 1; k <= static_cast<std::size_t>(std::max<I64>(lookback, 0)); ++k)
            if (value(measured_.size() - k) != value(saved_.measured - k)) return false;
        return true;
    }

    bool same_columns() const {
        const U32* number = saved_.numbers.data();
        for (const U32 d : slot_)
            if (kappa_[d] != *number++) return false;
        for (I64 i = 0; i < n_; ++i)
            if (constants_.get(i) != *number++) return false;
        const U64* at = saved_.columns.data();
        for (const U32 d : slot_)
            if (!columns_.is_saved(alpha(d), at) || !columns_.is_saved(beta(d), at)) return false;
        return true;
    }

    // At odd q.  Whether each saved stabilizer still is one, with the same value.  The columns themselves can differ:
    // those of ancillas in a code do after every round.  Weyl operators multiply here as if they commuted, since the
    // phases of W(v) -> W(M v) are linear in v.
    bool same_stabilizers() const {
        const auto n = static_cast<std::size_t>(n_);
        const Lists of = saved_stabilizers();
        const Lists alphas = entries_of([&](U32 d) { return alpha(d); });
        std::vector<U32> sum(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const auto each = [&](auto f) SDIM_LAMBDA_INLINE {
                for (std::size_t k = of.start(i); k < of.ends[i]; ++k) {
                    const auto [at, by] = of.entries[k];
                    for (std::size_t m = alphas.start(at); m < alphas.ends[at]; ++m) f(alphas.entries[m], by);
                }
            };
            each([&](auto e, U32 by) SDIM_LAMBDA_INLINE { sum[e.at] = add_mod(sum[e.at], mul_mod(by, e.v, q_), q_); });
            U32 any = 0;
            each([&](auto e, U32) SDIM_LAMBDA_INLINE { any |= sum[e.at]; });
            if (any) return false;
        }
        // By place, how much the value of an operator with alpha 0 has changed.
        const U32* const phases = saved_.numbers.data();
        const U32* const constants = phases + 2 * n;
        std::vector<U32> change(2 * n);
        for (std::size_t at = 0; at < 2 * n; ++at) {
            const U32 d = slot_[at];
            U32 now = add_mod(kappa_[d], negate_mod(phases[at], q_), q_);
            columns_.each(beta(d), [&](I64 e, U32 v) SDIM_LAMBDA_INLINE {
                now = add_mod(now, mul_mod(v, constants_.get(e), q_), q_);
            });
            change[at] = now;
        }
        for (std::size_t i = 0; i < n; ++i) {
            U32 value = constants[i];           // it was -constants[i] and the phases
            for (std::size_t k = of.start(i); k < of.ends[i]; ++k)
                value = add_mod(value, mul_mod(of.entries[k].v, change[of.entries[k].at], q_), q_);
            if (value != 0) return false;
        }
        return true;
    }

    // Gives the records since save() again, `times` times, with new values for the coins.
    void repeat_records(I64 times) {
        if (c_.folded) return repeat_folded(times);
        const std::size_t records = out_.constant.size() - saved_.records, measured = measured_.size() - saved_.measured;
        const std::size_t size = out_.constant.size(), listed = measured_.size(), all = static_cast<std::size_t>(times);
        out_.constant.resize(size + records * all);
        measured_.resize(listed + measured * all);
        const auto coins = std::lower_bound(coins_.begin(), coins_.end(), static_cast<I64>(saved_.records));
        for (std::size_t t = 0; t < all; ++t) {
            std::copy_n(out_.constant.data() + size - records, records, out_.constant.data() + size + t * records);
            const I64 later = static_cast<I64>((t + 1) * records);
            const I64* from = measured_.data() + listed - measured;
            I64* to = measured_.data() + listed + t * measured;
            for (std::size_t k = 0; k < measured; ++k) to[k] = from[k] + later;
            for (auto coin = coins; coin != coins_.end(); ++coin)
                out_.constant[static_cast<std::size_t>(*coin + later)] = value_of(*coin + later);
        }
    }

    void repeat_folded(I64 times) {
        const std::size_t records = made() - saved_.records;
        std::vector<U32> round(records);
        for (std::size_t k = 0; k < records; ++k) round[k] = value_at(saved_.records + k);
        const std::vector<I64> coins(std::lower_bound(coins_.begin(), coins_.end(), static_cast<I64>(saved_.records)), coins_.end());
        if (coins.empty()) {
            hand_over(0);
            c_.folded->repeat(round.data(), static_cast<I64>(records), times);
            out_.gone += static_cast<I64>(records) * times;
            return;
        }
        for (I64 t = 1; t <= times; ++t) {
            hand_over(window_);
            const std::size_t from = made();
            out_.constant.insert(out_.constant.end(), round.begin(), round.end());
            for (const I64 coin : coins) {
                const I64 at = coin + t * static_cast<I64>(records);
                out_.constant[static_cast<std::size_t>(coin) - saved_.records + from - static_cast<std::size_t>(out_.gone)] = value_of(at);
            }
        }
    }

    // The values so far, and one of them.
    SDIM_FE_INLINE std::size_t made() const { return static_cast<std::size_t>(out_.gone) + out_.constant.size(); }
    SDIM_FE_INLINE U32 value_at(std::size_t k) const {
        const auto gone = static_cast<std::size_t>(out_.gone);
        return k >= gone ? out_.constant[k - gone] : c_.folded->value(static_cast<I64>(k));
    }

    // Gives all values to c_.folded but the last `keep`, if there are twice as many. The search for repeated rounds reads the last
    // few rounds again and again.
    void hand_over(std::size_t keep) {
        std::vector<U32>& values = out_.constant;
        if (values.size() < 2 * keep || values.size() == keep) return;
        const std::size_t count = values.size() - keep;
        const I64 end = out_.gone + static_cast<I64>(count);
        const auto random = std::lower_bound(random_.begin(), random_.end(), end);
        c_.folded->take(values.data(), static_cast<I64>(count), random_.data(), random - random_.begin());
        random_.erase(random_.begin(), random);
        values.erase(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(count));
        out_.gone = end;
        const I64 needed = saved_.there ? std::min(end, static_cast<I64>(saved_.records)) : end;
        coins_.erase(coins_.begin(), std::lower_bound(coins_.begin(), coins_.end(), needed));
    }

    // --------------------------------------------------------------------------------------------
    // Random outcomes

    struct Note {
        I64 pivot;
        U32 to_one;         // 1 / g
        U32 own, turn;      // at q = 2, for the phases
        U32 entry;          // g
    };

    SDIM_FE_INLINE void touch(Own& h, U32 d) {
        if (applied_[d] == pending_) return;
        catch_up(h, d);
        applied_[d] = static_cast<U8>(pending_);
    }
    SDIM_FE_INLINE void touch(U32 d) { touch(*this, d); }

    void catch_up(Own& h, U32 d) {
        const Column a = alpha(d), b = beta(d);
        const auto take_all = [&]() SDIM_LAMBDA_INLINE {
            for (int j = applied_[d]; j < pending_; ++j)
                if (h.columns_.get(a, notes_[j].pivot) | h.columns_.get(b, notes_[j].pivot)) apply(h, d, j, 0);
        };
        if constexpr (kFlat) {
            take_all();
        } else {
            const Handle marks = noted_.at(2 * kPending);
            if (noted_.meets(marks, h.columns_, a) || noted_.meets(marks, h.columns_, b)) take_all();
        }
    }

    // Column d after the noted outcome j.  w is its alpha in the pivot row afterwards, which is only not zero
    // for the one column that does not commute with the measured one.
    void apply(Own& h, U32 d, int j, U32 w) {
        const Note& note = notes_[j];
        const I64 p = note.pivot;
        const Column a = alpha(d), b = beta(d);
        const U32 at = h.columns_.get(a, p);
        if constexpr (kFlat && !Row::kQubits) {
            if (at != 0) {
                ++h.applies_;
                add_flat(a, noted_.at(2 * j), negate_mod(mul_mod(at, note.to_one, q_), q_));
            }
        } else if constexpr (kFlat) {
            if (at != 0) {
                ++h.applies_;
                const U32 k = kernels_->take(a, noted_.at(2 * j), h.columns_.lines()) ^ note.own ^ w;
                kappa_[d] = (kappa_[d] + 2 * k + 3 * note.turn) & 3;
            }
        } else if (at != 0) {
            ++h.applies_;
            const Handle from_a = noted_.at(2 * j), from_b = noted_.at(2 * j + 1);
            U32 by = 1;
            if constexpr (Row::kQubits) {
                const U32 k = noted_.parity(from_b, h.columns_, a) ^ note.own ^ w;
                kappa_[d] = (kappa_[d] + 2 * k + 3 * note.turn) & 3;
            } else {
                by = negate_mod(mul_mod(at, note.to_one, q_), q_);
            }
            const auto factor = row_.factor(by);
            h.columns_.add(a, noted_, from_a, factor);
            h.columns_.add(b, noted_, from_b, factor);
        }
        h.columns_.set(a, p, w);
        h.columns_.set(b, p, negate_mod(at, q_));
    }

    // For flat columns, the words of a column with pivot rows and the marks of those, and whether column d has an entry
    // there.
    struct Marks {
        std::vector<I64> words;
        std::vector<U64> bits;
    };
    Marks marked_rows() const {
        std::vector<U64> all(static_cast<std::size_t>(kWords * columns_.lines()));
        for (int j = 0; j < pending_; ++j) {
            const I64 p = notes_[j].pivot;
            Row::mark(all.data() + kWords * (p / Row::kEntries), p % Row::kEntries);
        }
        Marks marks;
        for (std::size_t w = 0; w < all.size(); ++w)
            if (all[w]) {
                marks.words.push_back(static_cast<I64>(w));
                marks.bits.push_back(all[w]);
            }
        return marks;
    }
    SDIM_FE_INLINE bool meets(U32 d, const Marks& marks) const {
        const U64 *const a = alpha(d), *const b = beta(d);
        for (std::size_t k = 0; k < marks.words.size(); ++k)
            if ((a[marks.words[k]] | b[marks.words[k]]) & marks.bits[k]) return true;
        return false;
    }
    // On all threads if there is a team.
    void make_panel() {
        std::vector<typename Kernels::Panel::Note> notes;
        for (int j = 0; j < pending_; ++j) {
            const Note& note = notes_[j];
            if constexpr (Row::kQubits) notes.push_back({note.pivot, 2 * note.own + 3 * note.turn});
            else notes.push_back({note.pivot, negate_mod(note.to_one, q_), note.entry});
        }
        if constexpr (Row::kQubits) {
            panel_.prepare(noted_.at(0), notes);
            if (team_) share(SymbolPanel::kGroups, 1, 0, [&](Own&, I64 t) { panel_.fill(static_cast<int>(t)); });
            else for (int t = 0; t < SymbolPanel::kGroups; ++t) panel_.fill(t);
        } else panel_.make(Row::of(noted_.at(0)), notes);
    }

    void flush() {
        updates_ += 2 * static_cast<std::size_t>(n_);
        look_for_signals();
        if (threads_ > 1 && pass_time() >= 8 * shared_work_ && has_threads()) {
            shared_flush();
        } else if constexpr (kFlat) {
            // A panel is worth its tables once the columns take this many outcomes one by one.
            constexpr I64 kSingles = 600;
            bool made = false;
            applies_ = 0;
            const Marks marks = marked_rows();
            for (I64 i = 0; i < 2 * n_; ++i) {
                const U32 d = slot_[static_cast<std::size_t>(i)];
                if (needs(i % n_, i >= n_) && meets(d, marks)) {
                    if (applied_[d] == 0 && pending_ == kPending && applies_ >= kSingles) {
                        if (!made) make_panel();
                        made = true;
                        if constexpr (Row::kQubits) panel_.apply(alpha(d), kappa_[d]);
                        else panel_.apply(Row::of(alpha(d)));
                    } else {
                        touch(d);
                    }
                }
                applied_[d] = 0;
            }
        } else {
            for (I64 i = 0; i < 2 * n_; ++i) {
                const U32 d = slot_[static_cast<std::size_t>(i)];
                if (needs(i % n_, i >= n_)) touch(d);
                applied_[d] = 0;
            }
        }
        if constexpr (!kFlat) {
            for (int j = 0; j <= 2 * kPending; ++j) noted_.clear(noted_.at(j));
            // A panel for all columns costs less than many applies, if the columns are not nearly empty.
            // Not after a pass of a few outcomes, which only the end of a round asks for.
            if (applies_ > n_ && pending_ == kPending) {
                flat_part_ = kBusyFlatPart;
                look_ = 0;
            }
        }
        applies_ = 0;
        pending_ = 0;
    }

    // --------------------------------------------------------------------------------------------
    // Threads

    // About what a pass and a gate take, in ns.  Columns that are not flat have few lines or many, and count as if
    // they had few.  Then most of them have no entry in the pivot rows.
    double pass_time() const {
        const double lines = static_cast<double>(columns_.lines());
        const double column = kFlat ? (Row::kQubits ? 7 : 10) * lines : Row::kQubits ? 10 : 80;
        return 2 * static_cast<double>(n_) * column;
    }
    double gate_time() const { return kFlat ? 23 * static_cast<double>(columns_.lines()) : Row::kQubits ? 100 : 300; }
    // Columns that fit the cache of one core take less time than the way to another core.
    bool far_apart() const {
        return shared_work_ == 0 || (kFlat ? n_ * columns_.lines() >= I64{1} << 14 : !Row::kQubits || n_ >= 6000);
    }

    // Whether there is a thread for this run besides the caller.  Runs at the same time get equal parts of the
    // threads.  A run gives some back when others come, and gets no more when they end.
    SDIM_APART bool has_threads() {
        if (!counted_) counted_ = std::make_unique<CountedRun>();
        threads_ = std::min(threads_, std::max(c_.threads / std::max(CountedRun::count(), 1), 1));
        if (team_ && team_->size() > threads_) team_.reset();
        return threads_ > 1;
    }

    // Calls work(hand, i) for i in 0 .. count, on all threads.  work may change columns so that they have up to
    // `lines` more lines.  Only the caller asks for memory, and does so before the threads start with a part.  When
    // there is none left, a new thread could not even throw, since its first exception needs some.
    template <class Work>
    void share(I64 count, I64 step, I64 lines, const Work& work) {
        if (!team_) team_ = std::make_unique<RunTeam<>>(threads_);
        while (hands_.size() < static_cast<std::size_t>(team_->size())) hands_.emplace_back(columns_.view());
        const auto hand = [&](int thread) -> Own& { return hands_[static_cast<std::size_t>(thread)]; };
        if constexpr (kFlat) {
            if constexpr (!Row::kQubits)
                for (Own& h : hands_)
                    if (h.scratch_.data() == nullptr) h.scratch_ = LineStore(2 * columns_.lines());
            team_->each(count, step, [&](int thread, I64 first, I64 end) {
                for (I64 i = first; i < end; ++i) work(hand(thread), i);
            });
        } else {
            // A thread without enough free lines leaves the rest of its part for after the next growth.
            std::mutex lock;
            std::vector<std::pair<I64, I64>> left, parts;
            const auto run_part = [&](Own& h, I64 i, I64 end) {
                for (; i < end; ++i) {
                    if (h.columns_.free_lines() < lines) {
                        const std::lock_guard<std::mutex> guard(lock);
                        if (columns_.free_lines() < lines) {
                            left.emplace_back(i, end);
                            return;
                        }
                        columns_.give(h.columns_, std::min(columns_.free_lines(), 2 * lines + 256));
                    }
                    work(h, i);
                }
            };
            for (Own& h : hands_) h.columns_.follow(columns_);
            left.reserve(static_cast<std::size_t>(count / step + 1));
            team_->each(count, step, [&](int thread, I64 first, I64 end) { run_part(hand(thread), first, end); });
            while (!left.empty()) {
                columns_.grow();
                for (Own& h : hands_) h.columns_.follow(columns_);
                parts.swap(left);
                left.clear();
                left.reserve(parts.size());
                team_->each(static_cast<I64>(parts.size()), 1, [&](int thread, I64 first, I64 end) {
                    for (I64 k = first; k < end; ++k) {
                        const auto [i, to] = parts[static_cast<std::size_t>(k)];
                        run_part(hand(thread), i, to);
                    }
                });
            }
            for (Own& h : hands_) {
                const I64 more = h.columns_.free_lines() - (4 * lines + 512);
                if (more > 0) h.columns_.give(columns_, more);
            }
        }
        for (Own& h : hands_) {
            applies_ += std::exchange(h.applies_, 0);
            updates_ += std::exchange(h.updates_, 0);
        }
    }

    // The pass of flush() over all columns.
    SDIM_APART void shared_flush() {
        // Most columns have a 0 there, and threads that write to the same line of memory wait for each other.
        const auto finish = [&](U32 d) SDIM_LAMBDA_INLINE {
            if (applied_[d] != 0) applied_[d] = 0;
        };
        const I64 step = std::clamp<I64>(2 * n_ / (16 * threads_), 1, 256);
        if constexpr (kFlat) {
            applies_ = 0;
            const Marks marks = marked_rows();
            // The tables are for all threads, so one column in 16 has to tell whether they are worth it.
            bool panel = false;
            if (pending_ == kPending) {
                I64 met = 0;
                for (I64 i = 0; i < 2 * n_; i += 16) {
                    const U32 d = slot_[static_cast<std::size_t>(i)];
                    met += needs(i % n_, i >= n_) && applied_[d] == 0 && meets(d, marks);
                }
                panel = met >= 4;
            }
            if (panel) make_panel();
            share(2 * n_, step, 0, [&](Own& h, I64 i) SDIM_LAMBDA_INLINE {
                const U32 d = slot_[static_cast<std::size_t>(i)];
                if (needs(i % n_, i >= n_) && meets(d, marks)) {
                    if (panel && applied_[d] == 0) {
                        if constexpr (Row::kQubits) panel_.apply(alpha(d), kappa_[d]);
                        else panel_.apply(Row::of(alpha(d)));
                    } else {
                        catch_up(h, d);
                    }
                }
                finish(d);
            });
        } else {
            share(2 * n_, step, 2 * columns_.lines(), [&](Own& h, I64 i) SDIM_LAMBDA_INLINE {
                const U32 d = slot_[static_cast<std::size_t>(i)];
                if (needs(i % n_, i >= n_) && applied_[d] != pending_) catch_up(h, d);
                finish(d);
            });
        }
    }

    // Threads that write to the same line of memory wait for each other.
    struct alignas(128) Worker : Own {
        using Own::Own;
    };

    struct Gate {
        U32 a, b, inverse;          // for a MUL, b and inverse are the two scalars
        U32 g;
    };
    // What shared_gates() works with.
    struct Layers {
        std::vector<Gate> gates, sorted;            // in order, and by layer
        std::vector<U32> layer, level;              // by gate, and by qudit
        std::vector<std::size_t> starts;            // by layer
    };

    // Runs the rows of gates from `row` on, up to one that is something else, in layers in which no qudit occurs
    // twice.  Returns the row behind them, or `row` if one thread should go on up to alone_until_.
    SDIM_APART I64 shared_gates(I64 row, I64 start) {
        if (!layered_) layered_ = std::make_unique<Layers>();
        auto& [gates, sorted, layer_of, level, starts] = *layered_;
        // Columns that may become flat are looked at after n_ operations.
        const I64 many = std::max<I64>(4 * n_, 1 << 15);
        const std::size_t most = static_cast<std::size_t>(kMayBeFlat<Row> && !kFlat ? look_ : many);
        gates.clear();
        layer_of.clear();
        if (level.empty()) level.assign(static_cast<std::size_t>(n_), 0);
        const I64 first = row;
        U32 deepest = 0;
        for (; row < c_.rows && row != round_row_ && gates.size() < most; ++row) {
            const I64 g = c_.list.gate(row), end = c_.list.end(row);
            if ((g >= 14 && g <= 16) || g == 33) break;
            const std::size_t before = gates.size();
            if ((g >= 1 && g <= 13) || g == 22) {
                bool right = true;
                for (I64 i = start; i < end && right; ++i) {
                    I64 a = c_.qudits.at(i), b = 0;
                    if (a < 0) a += n_;
                    right = a >= 0 && a < n_;
                    if (g >= 9 && g <= 13) {
                        b = c_.targets.at(i);
                        if (b < 0) b += n_;
                        right &= b >= 0 && b < n_ && a != b;
                    }
                    Gate made{static_cast<U32>(a), static_cast<U32>(b), 0, static_cast<U32>(g)};
                    if (g == 22) {
                        made.b = static_cast<U32>(c_.first[row]);
                        made.inverse = static_cast<U32>(c_.second[row]);
                    }
                    if (right) gates.push_back(made);
                }
                if (!right) {               // run() finds the operation that is wrong
                    gates.resize(before);
                    break;
                }
            }
            start = end;
        }
        const double cost = gate_time();
        if (cost * static_cast<double>(gates.size()) < 2 * shared_work_) {
            alone_until_ = std::max(row, first + 1);
            return first;
        }
        if (!has_threads()) return first;
        look_for_signals();
        layer_of.resize(gates.size());
        for (std::size_t k = 0; k < gates.size(); ++k) {
            const Gate& gate = gates[k];
            const bool two = gate.g >= 9 && gate.g <= 13;
            U32 layer = level[gate.a];
            if (two) layer = std::max(layer, level[gate.b]);
            layer_of[k] = layer;
            level[gate.a] = ++layer;
            if (two) level[gate.b] = layer;
            deepest = std::max(deepest, layer);
        }
        starts.assign(static_cast<std::size_t>(deepest) + 2, 0);
        for (const U32 layer : layer_of) ++starts[layer + 2];
        for (std::size_t k = 2; k < starts.size(); ++k) starts[k] += starts[k - 1];
        sorted.resize(gates.size());
        for (std::size_t k = 0; k < gates.size(); ++k) sorted[starts[layer_of[k] + 1]++] = gates[k];
        for (const Gate& gate : gates) {
            level[gate.a] = 0;
            if (gate.g >= 9 && gate.g <= 13) level[gate.b] = 0;
        }
        const auto run_gate = [&](Own& h, const Gate& made) SDIM_LAMBDA_INLINE {
            if (made.g == 22) {
                power(h, slot_[made.a], made.b);
                power(h, slot_[static_cast<std::size_t>(n_) + made.a], made.inverse);
            } else {
                gate(h, made.g, made.a, made.b);
            }
        };
        for (U32 layer = 0; layer < deepest; ++layer) {
            const Gate* const of = sorted.data() + starts[layer];
            const I64 count = static_cast<I64>(starts[layer + 1] - starts[layer]);
            if (cost * static_cast<double>(count) < shared_work_) {
                for (I64 k = 0; k < count; ++k) run_gate(*this, of[k]);
            } else {
                share(count, std::clamp<I64>(count / (8 * threads_), 1, 64), 8 * columns_.lines(),
                      [&](Own& h, I64 k) SDIM_LAMBDA_INLINE { run_gate(h, of[k]); });
            }
        }
        look_ -= static_cast<I64>(gates.size());
        return row;
    }

    // Lets Ctrl+C end a long run.  Only the caller's thread comes here.
    void look_for_signals() {
        if (updates_ < kSignalsAfter) return;
        updates_ = 0;
        if (c_.handles_signals) find_signals();
    }
    SDIM_APART void find_signals() {
        const auto now = std::chrono::steady_clock::now();
        if (now - looked_ < std::chrono::milliseconds(100)) return;
        looked_ = now;
        const nb::gil_scoped_acquire acquire;
        const bool raised = PyErr_CheckSignals() != 0;
        // A handler may call os.fork().  The new process doesn't have the threads of the team, so nobody can end
        // them there.  It leaves the old team in memory, and share() makes a new one.
        if (counted_ && !counted_->at_home()) {
            static_cast<void>(team_.release());
            counted_ = std::make_unique<CountedRun>();
        }
        if (raised) throw Raised{};
    }

    // The outcome is the symbol s, or the value v if s < 0.  `last`: nobody reads the partner again.
    void collapse(U32 column, U32 partner, I64 p, I64 s, U32 v, bool last) {
        if (pending_ == kPending) flush();
        if (!last) touch(partner);
        touch(column);
        const int j = pending_;
        const Column a = noted_.at(2 * j), b = noted_.at(2 * j + 1);
        if constexpr (kFlat) {
            std::memcpy(a, alpha(column), static_cast<std::size_t>(128 * columns_.lines()));
        } else {
            noted_.add(a, columns_, alpha(column), row_.factor(1));
            noted_.add(b, columns_, beta(column), row_.factor(1));
        }
        const U32 g = noted_.get(a, p), to_one = inverse_mod(g, q_), minus = negate_mod(to_one, q_);
        Note& note = notes_[j];
        note = {p, to_one, 0, noted_.get(b, p), g};
        noted_.set(a, p, 0);
        noted_.set(b, p, 0);
        if constexpr (Row::kQubits) {
            if constexpr (kFlat) note.own = kernels_->parity(a, b, columns_.lines());
            else note.own = noted_.parity(a, noted_, b);
            note.turn ^= note.own;
        }

        const Handle pivot = forms_.at(p);
        add_forms(noted_, a, minus, forms_, pivot, constants_.get(p));

        if constexpr (!kFlat) noted_.mark(noted_.at(2 * kPending), p);
        ++pending_;
        apply(*this, column, j, 0);
        applied_[column] = static_cast<U8>(pending_);
        if (!last) {
            apply(*this, partner, j, minus);
            applied_[partner] = static_cast<U8>(pending_);
        }

        forms_.clear(pivot);
        U32 constant = mul_mod(to_one, Row::kQubits ? kappa_[column] >> 1 : kappa_[column], q_);
        if (s >= 0) forms_.set(pivot, s, minus);
        else constant = add_mod(constant, times(minus, v), q_);
        constants_.set(p, constant);
    }

    // --------------------------------------------------------------------------------------------
    // Forms

    // A product mod q, without a division at q = 2.
    SDIM_FE_INLINE U32 times(U32 a, U32 b) const {
        if constexpr (Row::kQubits) return a & b;
        else return mul_mod(a, b, q_);
    }

    // f += c form a, for the entries a of a column.
    template <class Of>
    void add_forms(const Of& columns, typename Of::Handle a, U32 c, const Rows<Row>& forms, Handle form, U32 constant) {
        const bool none = forms.zero(form);
        if constexpr (Row::kQubits) {
            if (constant) columns.add_to(constants_.bits(), a);
            if (none) return;
            columns.each(a, [&](I64 i, U32) SDIM_LAMBDA_INLINE { forms_.add(forms_.at(i), forms, form, 1); });
        } else {
            if (none && constant == 0) return;
            const U32 by = mul_mod(c, constant, q_);
            columns.each(a, [&](I64 i, U32 v) SDIM_LAMBDA_INLINE {
                if (!none) forms_.add(forms_.at(i), forms, form, row_.factor(mul_mod(c, v, q_)));
                constants_.add(i, mul_mod(by, v, q_), q_);
            });
        }
    }

    I64 new_symbol(bool hidden) {
        const I64 s = static_cast<I64>(hidden_.size());
        if (s == forms_.room()) {
            forms_.widen(n_, 2 * s);
            outcomes_.widen(2, 2 * s);
        }
        hidden_.push_back(hidden);
        any_hidden_ |= hidden;
        in_hidden_ += hidden;
        return s;
    }

    SDIM_FE_INLINE Handle outcome() const { return outcomes_.at(0); }

    // f += c outcome alpha, for the alpha of column d.
    void shift(U32 d, U32 c) {
        if (c == 0 || (constant_ == 0 && outcomes_.first(outcome()) < 0)) return;
        touch(d);
        add_forms(columns_, alpha(d), c, outcomes_, outcome(), constant_);
    }

    void record(I64 random, bool numbered) {
        if (numbered && !c_.runs) measured_.push_back(static_cast<I64>(out_.constant.size()));     // no FEEDBACK in runs
        out_.constant.push_back(constant_);
        if (c_.folded && out_.constant.size() >= 2 * window_) hand_over(window_);
        if (c_.draws) return;
        if (Row::kQubits && many_terms_) {
            const std::size_t at = out_.symbol.size(), end = at + static_cast<std::size_t>(outcomes_.entries(outcome()));
            if (end > out_.symbol.capacity()) out_.symbol.reserve(2 * end);
            out_.symbol.resize(end);
            std::int32_t* to = out_.symbol.data() + at;
            outcomes_.each(outcome(), [&](I64 s, U32) SDIM_LAMBDA_INLINE { *to++ = static_cast<std::int32_t>(s); });
        } else {
            outcomes_.each(outcome(), [&](I64 s, U32 v) SDIM_LAMBDA_INLINE {
                out_.symbol.push_back(static_cast<std::int32_t>(s));
                if constexpr (!Row::kQubits) out_.coef.push_back(v);
            });
        }
        many_terms_ = false;
        out_.start.push_back(static_cast<I64>(out_.symbol.size()));
        out_.random.push_back(static_cast<std::int32_t>(random));
    }

    void load_record(I64 r) {
        constant_ = out_.constant[static_cast<std::size_t>(r)];
        outcomes_.clear(outcome());
        if (c_.draws) return;
        for (I64 k = out_.start[static_cast<std::size_t>(r)]; k < out_.start[static_cast<std::size_t>(r) + 1]; ++k)
            outcomes_.set(outcome(), out_.symbol[static_cast<std::size_t>(k)],
                          Row::kQubits ? 1 : out_.coef[static_cast<std::size_t>(k)]);
    }

    void outcome_is(I64 s, U32 v) {
        constant_ = v;
        outcomes_.clear(outcome());
        if (s >= 0) outcomes_.set(outcome(), s, 1);
    }

    // At q = 2, adds the forms of the entries of a column to the empty outcome() and to constant_.  After some of them
    // the rest goes to a row with all lines, which costs less for each.
    void add_up(Column b) {
        constexpr I64 kSingle = 12;
        constant_ ^= columns_.parity_with(b, constants_.bits());
        if (c_.draws && in_hidden_ == 0) return;
        I64 entries = 0;
        U64* sum = nullptr;
        columns_.each(b, [&](I64 i, U32) SDIM_LAMBDA_INLINE {
            if (sum) return forms_.add_to(sum, forms_.at(i));
            outcomes_.add(outcome(), forms_, forms_.at(i), row_.factor(1));
            if (++entries < kSingle || forms_.lines() > kSumLines) return;
            sum = sum_.data();
            std::fill_n(sum, kWords * forms_.lines(), U64{0});
            outcomes_.add_to(sum, outcome());
            outcomes_.clear(outcome());
        });
        many_terms_ = sum != nullptr;
        if (sum)
            for (I64 k = 0; k < forms_.lines(); ++k) outcomes_.put(outcome(), k, sum + kWords * k);
    }

    U32 draw() {
        ++drawn_;
        return value_of(static_cast<I64>(made()));
    }
    // The next value, for a record.
    U32 value_of(I64 record) {
        if (c_.folded) random_.push_back(record);
        return c_.source ? c_.source->outcome(record) : c_.draws->next();
    }

    // The entry of a column whose row the fewest columns have, as far as weight_ knows, among a few entries.  Every
    // column with that row changes.  In a chain of parity checks the first entry has the row of all checks before.
    // In a surface code all rows have few columns, and other pivots than the first give more entries.
    I64 pivot(Column a, I64 first) {
        I64 where[kFew];
        const int entries = columns_.few(a, where);
        if (entries < 2 || entries > kFew) return first;
        const auto weight = [&](I64 i) SDIM_LAMBDA_INLINE -> U32& { return weight_[static_cast<std::size_t>(i)]; };
        I64 p = where[0];
        for (int k = 1; k < entries; ++k)
            if (weight(where[k]) < weight(p)) p = where[k];
        if (weight(first) <= kFewColumns) p = first;
        // The columns with row p get the other rows of this one.
        const U32 most = static_cast<U32>(2 * n_), by = weight(p);
        for (int k = 0; k < entries; ++k)
            if (where[k] != p) weight(where[k]) = std::min(most, weight(where[k]) + by);
        weight(p) = 1;
        return p;
    }

    // Leaves the outcome in outcome() and constant_.
    void measure(U32 z, U32 x, bool keep, bool numbered) {
        updates_ += static_cast<std::size_t>(n_) / 4 + 1;      // for the forms, and on few qudits for the measurement itself
        const U32 d = slot_[z];
        touch(d);
        I64 p = columns_.first(alpha(d));
        if (p >= 0) {
            p = pivot(alpha(d), p);
            const bool drawn = keep && c_.draws;
            const I64 s = drawn ? -1 : new_symbol(!keep);
            const U32 v = drawn ? draw() : 0;
            collapse(d, slot_[x], p, s, v, numbered && now_ == last_[z % n_].at);
            outcome_is(s, v);
            if (keep) record(s, numbered);
            return;
        }
        constant_ = Row::kQubits ? kappa_[d] >> 1 : kappa_[d];
        outcomes_.clear(outcome());
        if constexpr (Row::kQubits) {
            add_up(beta(d));
        } else {
            columns_.each(beta(d), [&](I64 i, U32 v) SDIM_LAMBDA_INLINE {
                if (!c_.draws || in_hidden_) outcomes_.add(outcome(), forms_, forms_.at(i), row_.factor(v));
                constant_ = add_mod(constant_, mul_mod(v, constants_.get(i), q_), q_);
            });
        }
        if (!keep) return;
        if (any_hidden_) {
            I64 h = -1;
            U32 c = 0;
            outcomes_.each(outcome(), [&](I64 s, U32 v) SDIM_LAMBDA_INLINE {
                if (hidden_[static_cast<std::size_t>(s)]) {
                    h = s;
                    c = v;
                }
            });
            if (h >= 0) {
                const I64 s = c_.draws ? -1 : new_symbol(false);
                const U32 v = c_.draws ? draw() : 0;
                replace_hidden(h, c, s, v);
                outcome_is(s, v);
                record(s, numbered);
                return;
            }
        }
        record(-1, numbered);
    }

    // Whether the qudit of the columns d of Z_a and e of X_a is in a state of its own, by their alphas, which are multiples of each
    // other then.  Only looks at columns with a few entries, such as those after an M_X.  false says nothing.
    bool alone(U32 d, U32 e) const {
        I64 at[kFew], with[kFew];
        const int size = columns_.few(alpha(d), at), other = columns_.few(alpha(e), with);
        if (other == 0) return true;
        if (size != other || size > kFew || !std::equal(at, at + size, with)) return false;
        if constexpr (!Row::kQubits) {
            const U32 c = mul_mod(columns_.get(alpha(e), at[0]), inverse_mod(columns_.get(alpha(d), at[0]), q_), q_);
            for (int k = 1; k < size; ++k)
                if (columns_.get(alpha(e), at[k]) != mul_mod(c, columns_.get(alpha(d), at[k]), q_)) return false;
        }
        return true;
    }

    // A RESET with a random outcome that nothing but its record depends on.  The state goes on as after a 0, so it can
    // come back after a round.  Its value is drawn all the same, in the order of the records.
    bool reset_alone(U32 z, U32 x) {
        const U32 d = slot_[z], e = slot_[x];
        touch(d);
        const I64 p = columns_.first(alpha(d));
        if (p < 0) return false;
        touch(e);
        if (!alone(d, e)) return false;
        collapse(d, e, pivot(alpha(d), p), -1, 0, false);
        if (!c_.resets) return true;
        const I64 at = static_cast<I64>(made());
        coins_.push_back(at);
        outcome_is(-1, value_of(at));
        record(-1, false);
        return true;
    }

    // The hidden symbol h, which the outcome has c times, becomes h + (s - outcome) / c everywhere, with v for s if s < 0.
    void replace_hidden(I64 h, U32 c, I64 s, U32 value) {
        --in_hidden_;
        const U32 by = inverse_mod(c, q_), minus = negate_mod(by, q_);
        const Handle change = outcomes_.at(1);
        outcomes_.clear(change);
        outcomes_.add(change, outcome(), row_.factor(minus));
        if (s >= 0) outcomes_.set(change, s, by);
        const U32 constant = mul_mod(by, add_mod(value, negate_mod(constant_, q_), q_), q_);
        for (I64 i = 0; i < n_; ++i) {
            const U32 v = forms_.get(forms_.at(i), h);
            if (v == 0) continue;
            forms_.add(forms_.at(i), outcomes_, change, row_.factor(v));
            constants_.add(i, mul_mod(v, constant, q_), q_);
        }
    }

    // Numbers the symbols that records hold, in the order of their records.
    void finish() {
        if (c_.folded) hand_over(0);
        if (!any_hidden_ || c_.draws) return;
        std::vector<I64> number(hidden_.size());
        I64 count = 0;
        for (std::size_t s = 0; s < hidden_.size(); ++s) number[s] = hidden_[s] ? -1 : count++;
        for (std::int32_t& s : out_.symbol) s = static_cast<std::int32_t>(number[static_cast<std::size_t>(s)]);
        for (std::int32_t& s : out_.random)
            if (s >= 0) s = static_cast<std::int32_t>(number[static_cast<std::size_t>(s)]);
    }

    const SymbolCircuit c_;
    const double shared_work_ = shared_work.load(std::memory_order_relaxed);
    SymbolForms& out_;
    const I64 n_;
    const U32 q_;
    const Row row_;
    Columns noted_;                 // the same of the noted outcomes, without the pivot row,
                                    // then the marks of all pivot rows
    Rows<Row> forms_, outcomes_;
    U32 constant_ = 0;
    std::vector<U32> kappa_;
    Constants<Row> constants_;      // of the forms
    std::vector<U32> slot_;         // the place of the column of Z_a at a, of X_a at n + a
    std::vector<U8> applied_;       // by column, how many of the noted outcomes it has
    std::vector<Last> last_;        // by qudit
    bool keeps_all_ = false;        // whether last_ is kInUse for every qudit
    std::vector<U32> weight_;       // by row, about how many alphas have an entry there
    I64 now_ = 0;                   // the operation that runs
    I64 row_now_ = 0;               // where run() starts, with now_
    I64 look_ = 0;                  // operations until run() looks whether the columns are dense
    I64 flat_part_ = kFlatPart;
    bool stopped_ = false;
    std::vector<U8> hidden_;        // by symbol
    bool any_hidden_ = false;
    I64 in_hidden_ = 0;             // how many of them no record has shown
    int pending_ = 0;
    Note notes_[kPending];
    std::vector<I64> measured_;     // the records of rec[0], rec[1], ...
    typename Kernels::Of kernels_ = nullptr;        // of flat columns
    typename Kernels::Panel panel_;
    static constexpr I64 kSumLines = 64;
    LineStore sum_{kSumLines};      // for add_up()
    static constexpr int kFailures = 2;
    static constexpr I64 kMostRounds = 2;           // after which the state has to be back
    static constexpr I64 kManyRounds = 20;
    SavedState saved_;
    std::vector<I64> coins_;        // the records of reset_alone(), but for those of rounds that were left out
    std::vector<I64> random_;       // with c_.folded, the records with a random outcome that it has not taken yet
    // The runs and their ends, if they have no loop.
    const CoreRun* flat_ = c_.runs && c_.runs->flat() ? c_.runs->list() : nullptr;
    const I64* flat_ends_ = flat_ ? c_.runs->ends() : nullptr;
    // The values that are kept next to c_.folded, at least a few rounds of each loop.
    std::size_t window_ = c_.runs ? static_cast<std::size_t>(std::max<I64>(1 << 14, 3 * c_.runs->most_records())) : 0;
    I64 records_before_ = -1;       // the records before the last round, -1 for a round that was not seen
    std::size_t stretch_ = 0;       // of c_.repeated, the one that runs or comes next
    I64 round_ = 0, round_row_ = -1;                // where its next round ends, a place and a row
    I64 drawn_ = 0, drawn_before_ = 0;              // values so far, and at the end of the round before
    int failed_ = 0;                // attempts in this stretch, kFailures when there is no other
    bool many_terms_ = false;       // whether add_up() used it for the outcome
    int threads_ = c_.threads;      // at most this many, fewer when other runs share work too
    std::unique_ptr<CountedRun> counted_;           // from the first work that it can share, as the team
    std::unique_ptr<RunTeam<>> team_;
    std::vector<Worker> hands_;     // by thread
    std::unique_ptr<Layers> layered_;
    I64 alone_until_ = 0;           // before this row the gates are too few to share
    std::chrono::steady_clock::time_point looked_ = std::chrono::steady_clock::now();       // for signals
};

template <class Row>
SymbolError run_with(const SymbolCircuit& circuit, SymbolForms& out, I64& where, Isa isa) {
    if constexpr (kMayBeFlat<Row>)
        if (circuit.n <= Row::kEntries)
            return Dense<Row, FlatRows<Row>>(circuit, out, FlatKernels<Row>::of(isa)).run(where);
    Dense<Row> dense(circuit, out);
    const SymbolError error = dense.run(where);
    if constexpr (kMayBeFlat<Row>)
        if (dense.stopped()) return Dense<Row, FlatRows<Row>>(dense, FlatKernels<Row>::of(isa)).run(where);
    return error;
}

template <class T>
using In = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

Isa checked_isa(I64 n, I64 q, const char* name) {
    if (n < 0 || n >= (I64{1} << 30) || q < 2 || q >= (I64{1} << 31)) throw nb::value_error("n or q out of range");
    Isa isa;
    if (!isa_from_name(name, isa) || !isa_supported(isa))
        throw nb::value_error("this CPU or build has no kernels for this isa");
    return isa;
}

SymbolCircuit checked_circuit(I64 n, I64 q, const In<I64>& ends, const In<I64>& gates, const In<I64>& qudits,
                              const In<I64>& targets, const In<I64>& first, const In<I64>& second, bool resets,
                              const char* isa_name, Isa& isa) {
    isa = checked_isa(n, q, isa_name);
    const I64 rows = len_of(ends);
    require(len_of(gates) == rows, "symbolic run: gates has the wrong length");
    require(len_of(first) == rows, "symbolic run: first has the wrong length");
    require(len_of(second) == rows, "symbolic run: second has the wrong length");
    require(len_of(targets) == len_of(qudits), "symbolic run: targets has the wrong length");
    require(rows == 0 || len_of(qudits) >= ends.data()[rows - 1], "symbolic run: qudits has the wrong length");
    const auto operands = [](const In<I64>& a) {
        return Operands(reinterpret_cast<const char*>(a.data()), static_cast<Py_ssize_t>(8 * a.shape(0)));
    };
    return {n, q, RowList(ends.data(), gates.data()), operands(qudits), operands(targets), first.data(), second.data(),
            static_cast<I64>(ends.shape(0)), resets, std::numeric_limits<I64>::max()};
}

SymbolError run_circuit(const SymbolCircuit& circuit, SymbolForms& out, I64& where, Isa isa) {
    if (circuit.q == 2) return run_with<Bits>(circuit, out, where, isa);
    if (circuit.q == 3) return run_with<Trits>(circuit, out, where, isa);
    if (circuit.q < 128) return run_with<Ints<std::uint8_t, std::uint16_t>>(circuit, out, where, isa);
    if (circuit.q < 32768) return run_with<Ints<std::uint16_t, std::uint32_t>>(circuit, out, where, isa);
    return run_with<Ints<std::uint32_t, std::uint64_t>>(circuit, out, where, isa);
}

int checked_threads(int threads) {
    if (threads < 1) throw nb::value_error("threads must be at least 1");
    return std::min(threads, 256);
}

// Runs work(), with or without the GIL. What it takes or gives up itself is as before on every way out.
template <class Work>
void unless_interrupted(const Work& work) {
    try {
        work();
    } catch (const Raised&) {
        const nb::gil_scoped_acquire locked;
        throw nb::python_error();
    }
}

// (error, operation, constant, start, symbol, coef, random).  coef is empty at q = 2, where all are 1.
nb::object symbol_run(I64 n, I64 q, In<I64> ends, In<I64> gates, In<I64> qudits, In<I64> targets, In<I64> first,
                      In<I64> second, bool resets, const char* isa_name, I64 most_terms, int threads) {
    Isa isa;
    SymbolCircuit circuit = checked_circuit(n, q, ends, gates, qudits, targets, first, second, resets, isa_name, isa);
    circuit.most_terms = most_terms;
    circuit.handles_signals = true;
    circuit.threads = checked_threads(threads);
    SymbolForms out;
    I64 where = 0;
    SymbolError error;
    std::vector<I64> constant, coef;
    unless_interrupted([&] {
        nb::gil_scoped_release release;
        error = run_circuit(circuit, out, where, isa);
        constant.assign(out.constant.begin(), out.constant.end());
        coef.assign(out.coef.begin(), out.coef.end());
    });
    return nb::make_tuple(static_cast<I64>(error), where, numpy_array(std::move(constant)),
                          numpy_array(std::move(out.start)), numpy_array(std::move(out.symbol)),
                          numpy_array(std::move(coef)), numpy_array(std::move(out.random)));
}

template <class T>
std::vector<U8> bytes_of(const std::vector<U32>& values) {
    std::vector<U8> bytes(values.size() * sizeof(T));
    for (std::size_t i = 0; i < values.size(); ++i) {
        const T value = static_cast<T>(values[i]);
        std::memcpy(bytes.data() + sizeof(T) * i, &value, sizeof(T));
    }
    return bytes;
}

// Runs a shot with its draws.  Where the symbols fill more than one block, the shots from 64 on depend on the number of
// blocks, which the first run finds.
template <class Run>
void run_shot(I64 q, U64 seed, I64 shot, Run&& run) {
    SymbolDraws draws(static_cast<U32>(q), seed, shot);
    run(draws);
    if (shot < 64 || draws.blocks() < 2) return;
    SymbolDraws again(static_cast<U32>(q), seed, shot, draws.blocks());
    run(again);
}

// The records of one shot, or an error at operation `where`.
struct ShotValues {
    SymbolError error;
    I64 where = 0;
    std::vector<U8> bytes;
    I64 left_out = 0;

    // Runs without the GIL.
    ShotValues(SymbolCircuit circuit, Isa isa, U64 seed, I64 shot) {
        const I64 q = circuit.q;
        const RepeatedRows repeated({circuit.list, circuit.qudits, circuit.targets, circuit.first,
                                     circuit.second, circuit.rows});
        if (repeated.stretch(0)) circuit.repeated = &repeated;
        SymbolForms out;
        run_shot(q, seed, shot, [&](SymbolDraws& draws) {
            circuit.draws = &draws;
            out = SymbolForms{};
            error = run_circuit(circuit, out, where, isa);
        });
        bytes = q < 128     ? bytes_of<std::uint8_t>(out.constant)
                : q < 32768 ? bytes_of<std::uint16_t>(out.constant)
                            : bytes_of<std::uint32_t>(out.constant);
        left_out = out.left_out;
    }
};

// (error, operation, records, left out): the bytes of the shot of symbol_shots.cpp, without the forms, and how many
// operations did not run since their rounds repeat earlier ones.
nb::object symbol_values(I64 n, I64 q, In<I64> ends, In<I64> gates, In<I64> qudits, In<I64> targets, In<I64> first,
                         In<I64> second, bool resets, const char* isa_name, U64 seed, I64 shot, int threads) {
    Isa isa;
    SymbolCircuit circuit =
        checked_circuit(n, q, ends, gates, qudits, targets, first, second, resets, isa_name, isa);
    if (shot < 0) throw nb::value_error("shot out of range");
    circuit.handles_signals = true;
    circuit.threads = checked_threads(threads);
    std::optional<ShotValues> made;
    unless_interrupted([&] {
        nb::gil_scoped_release release;
        made.emplace(circuit, isa, seed, shot);
    });
    return nb::make_tuple(static_cast<I64>(made->error), made->where, numpy_array(std::move(made->bytes)),
                          made->left_out);
}

// The gates that a run reads from the store: I, the Clifford gates without a parameter, M, M_X, RESET and annotations.
constexpr U64 kPlainGates = ((U64{1} << 17) - 1) | U64{7} << 19 | U64{3} << 34;

// Whether a run can read all rows from the store.
bool plain_rows(const StoreView& view) {
    bool plain = true;
    for (I64 i = 0; i < view.count; ++i) {
        const std::int32_t gate = view.rows[i].gate;
        plain &= gate >= 0 && gate < 64 && (kPlainGates >> (gate & 63) & 1);
    }
    return plain;
}

nb::object in_capsule(std::unique_ptr<KeptShot> kept) {
    nb::capsule made(kept.get(), "sdim kept shots", [](void* p) noexcept { delete static_cast<KeptShot*>(p); });
    static_cast<void>(kept.release());
    return made;
}

void keep(const SymbolForms& out, I64 q, KeptShots& kept) {
    kept.q = static_cast<U32>(q);
    kept.constant.assign(out.constant.begin(), out.constant.end());
    kept.start.assign(out.start.begin(), out.start.end());
    kept.symbol.assign(out.symbol.begin(), out.symbol.end());
    if (q > 2) kept.coef.assign(out.coef.begin(), out.coef.end());
    for (const auto s : out.random) kept.symbols += s >= 0;
}

// The forms of a circuit's records in a capsule for symbol_kept_shot, or None for a circuit that
// symbol_values_of_store does not take and for records with more terms than most_terms.
nb::object symbol_kept_shots(nb::handle store, I64 n, I64 q, bool resets, const char* isa_name, I64 most_terms,
                             int threads) {
    check_store(store);
    const Isa isa = checked_isa(n, q, isa_name);
    threads = checked_threads(threads);
    const HeldStore held(store.ptr());
    const StoreView& view = held.view;
    auto kept = std::make_unique<KeptShots>();
    bool good = false;
    unless_interrupted([&] {
        nb::gil_scoped_release release;
        if (!plain_rows(view)) return;
        SymbolCircuit circuit{n, q, RowList(view.rows), view.qudits, view.targets, nullptr, nullptr,
                              view.count, resets, std::min<I64>(most_terms, std::numeric_limits<U32>::max())};
        circuit.handles_signals = true;
        circuit.threads = threads;
        SymbolForms out;
        I64 where = 0;
        if (run_circuit(circuit, out, where, isa) != SymbolError::none) return;
        keep(out, q, *kept);
        good = true;
    });
    return good ? in_capsule(std::move(kept)) : nb::none();
}

class AllZero final : public OutcomeSource {
public:
    U32 outcome(I64) override {
        ++asked;
        return 0;
    }
    I64 asked = 0;
};

// The same with a KeptFrame, at q = 2. None for a circuit that it does not take, or not within `most_bytes`, as far
// as a stopped try can tell. If it takes longer than `most_runs` runs of the circuit, about how many runs it takes, as a float.
nb::object symbol_kept_frame(nb::handle store, I64 n, bool resets, const char* isa_name, U64 most_bytes, I64 most_runs,
                             int threads) {
    using Clock = std::chrono::steady_clock;
    check_store(store);
    const Isa isa = checked_isa(n, 2, isa_name);
    threads = checked_threads(threads);
    const HeldStore held(store.ptr());
    const StoreView& view = held.view;
    auto kept = std::make_unique<KeptFrame>();
    auto outcome = KeptFrame::Outcome::refused;
    double price = 0;
    unless_interrupted([&] {
        nb::gil_scoped_release release;
        if (!plain_rows(view) || !KeptFrame::fits(view, n, resets, static_cast<std::size_t>(most_bytes))) return;
        SymbolCircuit circuit{n, 2, RowList(view.rows), view.qudits, view.targets, nullptr, nullptr,
                              view.count, resets, std::numeric_limits<I64>::max()};
        circuit.threads = threads;
        circuit.handles_signals = true;
        AllZero zeros;
        circuit.source = &zeros;
        const auto start = Clock::now();
        const ShotValues reference(circuit, isa, 0, 0);
        if (reference.error != SymbolError::none) return;
        const auto middle = Clock::now();
        // The clock and signals take their time too, so a run counts as 100 us at least.
        const double run = std::max(std::chrono::duration<double>(middle - start).count(), 1e-4), most = static_cast<double>(most_runs) * run;
        double taken = 0;
        Signals signals(1);
        outcome = kept->read(view, n, resets, reference.bytes, static_cast<std::size_t>(most_bytes), [&] {
            signals.work(1);
            taken = std::chrono::duration<double>(Clock::now() - middle).count();
            return taken < most;
        });
        if (outcome != KeptFrame::Outcome::stopped) return;
        const KeptFrame::Whole whole = kept->whole(view, resets, zeros.asked);
        price = 1 + whole.times * taken / run;
        // An estimate, so only a frame that is clearly too large has no other try.
        if (whole.bytes > 2 * static_cast<double>(most_bytes)) outcome = KeptFrame::Outcome::refused;
    });
    if (outcome == KeptFrame::Outcome::stopped) return nb::float_(price);
    return outcome == KeptFrame::Outcome::made ? in_capsule(std::move(kept)) : nb::none();
}

// The records of symbol_values, from what is kept.
nb::object symbol_kept_shot(nb::capsule from, U64 seed, I64 shot) {
    const auto* kept = static_cast<const KeptShot*>(PyCapsule_GetPointer(from.ptr(), "sdim kept shots"));
    if (kept == nullptr) throw nb::python_error();
    if (shot < 0) throw nb::value_error("shot out of range");
    PyObject* bytes = PyByteArray_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(kept->records() * kept->width()));
    if (bytes == nullptr) throw nb::python_error();
    nb::object made = nb::steal(bytes);
    auto* const out = reinterpret_cast<unsigned char*>(PyByteArray_AS_STRING(bytes));
    if (kept->work() < 20000) {         // some 10 us
        kept->write(seed, shot, out);
    } else {
        nb::gil_scoped_release release;
        kept->write(seed, shot, out);
    }
    return made;
}

// The records of symbol_values, straight from the flat arrays of a circuit.  None for a circuit with a loop, with
// any other gate or with an error, which sdim/_symbol_run.py takes from there.
nb::object symbol_values_of_store(nb::handle store, I64 n, I64 q, bool resets, const char* isa_name, U64 seed,
                                  I64 shot, int threads) {
    check_store(store);
    const Isa isa = checked_isa(n, q, isa_name);
    if (shot < 0) throw nb::value_error("shot out of range");
    threads = checked_threads(threads);
    const HeldStore held(store.ptr());
    const StoreView& view = held.view;
    std::optional<ShotValues> made;
    unless_interrupted([&] {
        nb::gil_scoped_release release;
        if (plain_rows(view)) {
            SymbolCircuit circuit{n, q, RowList(view.rows), view.qudits, view.targets, nullptr, nullptr,
                                  view.count, resets, std::numeric_limits<I64>::max()};
            circuit.handles_signals = true;
            circuit.threads = threads;
            made.emplace(circuit, isa, seed, shot);
        }
    });
    if (!made || made->error != SymbolError::none) return nb::none();
    // A bytearray, since the first NumPy array of a process takes as long as the shot of a small circuit.
    PyObject* bytes = PyByteArray_FromStringAndSize(reinterpret_cast<const char*>(made->bytes.data()),
                                                    static_cast<Py_ssize_t>(made->bytes.size()));
    if (bytes == nullptr) throw nb::python_error();
    return nb::steal(bytes);
}

}  // namespace

// The constants of the forms of a run with values. False for a circuit that the other ways have to take.
// Without draws the forms of all records, in a run of every round, or false if they have more than `most_terms` terms.
static bool core_values(const CircuitCore& core, bool resets, Isa isa, SymbolDraws* draws, OutcomeSource* source, SymbolForms& out,
                        U32 part = 0, I64 most_terms = std::numeric_limits<I64>::max(), std::shared_ptr<const FoldedRecords>* folded = nullptr) {
    const I64 q = part ? I64{part} : core.dimension();
    CoreRuns listed;
    // A shot leaves out most rounds of a long loop, and its memory doesn't depend on their number.
    if (!list_runs(core, CoreList::gates, draws ? kMostLooped : kMostRuns, listed, true, kWritten)) return false;
    const RunPlaces places(listed);
    SymbolCircuit circuit{core.qudits(), q, RowList(places, nullptr), {}, {}, nullptr, nullptr, places.size(), resets, most_terms};
    circuit.runs = &places;
    std::shared_ptr<FoldedRecords> made;
    if (folded && core.totals().records >= kFoldedRecords) circuit.folded = (made = std::make_shared<FoldedRecords>(places, static_cast<U32>(q))).get();
    circuit.kinds = core.kinds().data();
    circuit.draws = draws;
    circuit.source = source;
    circuit.weyl = part != 0;
    circuit.handles_signals = true;
    const RepeatedRows repeated(places, !listed.rounds.empty());
    // At odd q the search keeps all columns up to date and starts after two equal rounds, which so few rounds don't pay for.
    const I64 least = q == 2 ? 0 : 6;
    for (std::size_t k = 0; draws && !circuit.repeated; ++k) {
        const RepeatedRows::Stretch* const s = repeated.stretch(k);
        if (!s) break;
        if (s->end - s->first >= least * s->period) circuit.repeated = &repeated;
    }
    I64 where = 0;
    bool good = false;
    unless_interrupted([&] { good = run_circuit(circuit, out, where, isa) == SymbolError::none; });
    if (good && made) *folded = std::move(made);
    return good;
}

bool core_shot(const CircuitCore& core, bool resets, Isa isa, U64 seed, I64 shot, std::vector<U8>& bytes) {
    const I64 q = core.dimension();
    SymbolForms out;
    bool done = false;
    run_shot(q, seed, shot, [&](SymbolDraws& draws) {
        out = SymbolForms{};
        done = core_values(core, resets, isa, &draws, nullptr, out);
    });
    if (!done) return false;
    bytes = q < 128     ? bytes_of<std::uint8_t>(out.constant)
            : q < 32768 ? bytes_of<std::uint16_t>(out.constant)
                        : bytes_of<std::uint32_t>(out.constant);
    return true;
}

bool store_records(const StoreView& store, I64 n, I64 q, Isa isa, U64 seed, int threads, I64 records, std::vector<I64>& values,
                   std::vector<U8>& deterministic) {
    if (!plain_rows(store)) return false;
    SymbolCircuit circuit{n, q, RowList(store.rows), store.qudits, store.targets, nullptr, nullptr, store.count, true,
                          std::numeric_limits<I64>::max()};
    circuit.threads = checked_threads(threads);
    circuit.handles_signals = true;
    const RepeatedRows repeated({circuit.list, circuit.qudits, circuit.targets, circuit.first, circuit.second, circuit.rows});
    if (repeated.stretch(0)) circuit.repeated = &repeated;
    SymbolDraws draws(static_cast<U32>(q), seed, 0);
    deterministic.assign(static_cast<std::size_t>(records), 1);
    MarkedDraws source(draws, deterministic);
    circuit.draws = &draws;
    circuit.source = &source;
    SymbolForms out;
    I64 where = 0;
    bool good = false;
    unless_interrupted([&] { good = run_circuit(circuit, out, where, isa) == SymbolError::none; });
    if (!good) return false;
    if (out.constant.size() != deterministic.size()) throw std::logic_error("a shot has another number of records");
    values.assign(out.constant.begin(), out.constant.end());
    return true;
}

static bool run_records(const CircuitCore& core, Isa isa, OutcomeSource& source, std::vector<U32>& records, I64& left_out, U32 part,
                        std::shared_ptr<const FoldedRecords>* folded) {
    SymbolDraws unread(part ? part : static_cast<U32>(core.dimension()), 0, 0);
    SymbolForms out;
    const std::shared_ptr<const CircuitCore> used = without_idle_qudits(core);
    if (!core_values(used ? *used : core, true, isa, &unread, &source, out, part, std::numeric_limits<I64>::max(), folded)) return false;
    records = std::move(out.constant);
    left_out = out.left_out;
    return true;
}

bool core_records(const CircuitCore& core, Isa isa, OutcomeSource& source, std::vector<U32>& records, I64& left_out, U32 part) {
    return run_records(core, isa, source, records, left_out, part, nullptr);
}

bool whole_shot(Isa isa, OutcomeSource& source, CoreRecords& out) {
    const auto records = static_cast<std::size_t>(out.core->totals().records);
    if (out.core->totals().records < kFoldedRecords) out.deterministic.assign(records, 1);
    std::vector<U32> values;
    if (!run_records(*out.core, isa, source, values, out.left_out, 0, &out.folded)) return false;
    if ((out.folded ? static_cast<std::size_t>(out.folded->size()) : values.size()) != records) throw std::logic_error("a shot has another number of records");
    out.values.assign(values.begin(), values.end());
    return true;
}

nb::object core_kept_shots(const CircuitCore& core, Isa isa, I64 most_terms) {
    most_terms = std::min<I64>(most_terms, std::numeric_limits<U32>::max());
    auto kept = std::make_unique<KeptShots>();
    bool good = false;
    unless_interrupted([&] {
        nb::gil_scoped_release release;
        SymbolForms out;
        good = core_values(core, true, isa, nullptr, nullptr, out, 0, most_terms);
        if (good) keep(out, core.dimension(), *kept);
    });
    return good ? in_capsule(std::move(kept)) : nb::none();
}

void bind_symbol_run(nb::module_& m) {
    m.def("symbol_run", &symbol_run);
    m.def("symbol_values", &symbol_values);
    m.def("symbol_values_of_store", &symbol_values_of_store);
    m.def("symbol_kept_shots", &symbol_kept_shots);
    m.def("symbol_kept_frame", &symbol_kept_frame);
    m.def("symbol_kept_shot", &symbol_kept_shot);
    // For tests: with 0 threads share all that they can.  Returns the number of ns before.
    m.def("symbol_shared_work", [](double ns) { return shared_work.exchange(ns); });
    // For tests: how many runs of this process share work now.
    m.def("symbol_counted_runs", [] { return CountedRun::count(); });
}

}  // namespace sdim_native
