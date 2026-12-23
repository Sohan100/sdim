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
// * At q = 2 the columns of a scrambled circuit take kGroup noted outcomes at once, from a table of their
//   combinations.
//
// sdim/_symbol_run.py has the numba twin.  The forms are the only ones in which each random record is a
// symbol of its own, so any correct run gives the same arrays.
#include "frame_events_shared.hpp"
#include "numpy_out.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#define SDIM_RESTRICT __restrict
#if defined(__GNUC__) || defined(__clang__)
#define SDIM_LAMBDA_INLINE __attribute__((always_inline))
#else
#define SDIM_LAMBDA_INLINE
#endif

namespace nb = nanobind;

namespace sdim_native {
namespace {

// The rows of a circuit, each a gate id and its operations up to ends[row].  first and second are the
// scalar and its inverse of a MUL, and the units of x and z of a FEEDBACK, whose targets are record numbers.
struct SymbolCircuit {
    std::int64_t n, q;
    const std::int64_t *ends, *gates, *qudits, *targets, *first, *second;
    std::int64_t rows;
    bool resets;            // whether a RESET leaves a record
};

// The records as affine forms: constant, then (symbol, coefficient) for the terms start[r] .. start[r + 1],
// by symbol.  random[r] is the symbol that record r is, or -1.
struct SymbolForms {
    std::vector<std::uint32_t> constant, coef;      // no coef at q = 2, where every coefficient is 1
    std::vector<std::int64_t> start = {0};
    std::vector<std::int32_t> symbol, random;
};

enum class SymbolError : std::int64_t { none, index, same, record };

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;

constexpr int kPending = 60;
constexpr int kGroup = 6;       // the noted outcomes that a table joins, a divisor of kPending
constexpr I64 kTableRows = 256; // from this many qudits on
constexpr I64 kWords = 8;       // the words of a line of 64 bytes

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

// Rows that store only the lines with an entry.  A line that becomes zero goes back to the pool.
template <class Row>
class Rows {
public:
    Rows(Row row, I64 count, I64 entries)
        : row_(row), lines_((entries + Row::kEntries - 1) / Row::kEntries), words_((lines_ + 63) / 64),
          masks_(std::make_unique<U64[]>(static_cast<std::size_t>(count * words_ + 1))),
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
    // The same with a row of all lines in one piece, kWords * lines() words.
    I64 lines() const { return lines_; }
    I64 filled(Handle s) const {
        I64 count = 0;
        for (I64 w = 0; w < words_; ++w) count += std::popcount(s.mask[w]);
        return count;
    }
    bool zero(Handle s) const {
        U64 t = 0;
        for (I64 w = 0; w < words_; ++w) t |= s.mask[w];
        return t == 0;
    }
    void copy(Handle s, U64* flat) const {
        std::fill(flat, flat + kWords * lines_, U64{0});
        each_line(s, [&](I64 k) SDIM_LAMBDA_INLINE { std::memcpy(flat + kWords * k, data(s, k), 64); });
    }
    // d += flat.
    SDIM_FE_INLINE void add(Handle d, const U64* flat) {
        for (I64 k = 0; k < lines_; ++k) {
            if (d.mask[k >> 6] >> (k & 63) & 1) {
                if (!row_.add(data(d, k), flat + kWords * k, row_.factor(1))) drop(d, k);
            } else if (!empty(flat + kWords * k)) {
                std::memcpy(take(d, k), flat + kWords * k, 64);
            }
        }
    }
    // Sets an entry to zero, and leaves the line of it even if it is empty then.  tidy() or add() end that.
    SDIM_FE_INLINE void erase(Handle s, I64 i) {
        const I64 k = i / Row::kEntries;
        if (s.mask[k >> 6] >> (k & 63) & 1) Row::set(data(s, k), i % Row::kEntries, 0);
    }
    SDIM_FE_INLINE void tidy(Handle s) {
        each_line(s, [&](I64 k) SDIM_LAMBDA_INLINE {
            if (empty(data(s, k))) drop(s, k);
        });
    }
    SDIM_FE_INLINE U32 parity(Handle a, const U64* flat) const {
        U64 t = 0;
        each_line(a, [&](I64 k) SDIM_LAMBDA_INLINE {
            const U64 *x = data(a, k), *y = flat + kWords * k;
            for (I64 j = 0; j < kWords; ++j) t ^= x[j] & y[j];
        });
        return odd(t);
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
        if (size >= I64{1} << 32) throw std::bad_alloc();
        std::unique_ptr<U64[]> store(new U64[static_cast<std::size_t>(kWords * (size + 1))]);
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
    std::unique_ptr<U64[]> masks_, store_;
    std::unique_ptr<U32[]> places_;
    U64* pool_ = nullptr;
    std::vector<U32> free_;
};

template <class Row>
class Dense {
public:
    Dense(const SymbolCircuit& circuit, SymbolForms& out)
        : c_(circuit), out_(out), n_(circuit.n), q_(static_cast<U32>(circuit.q)), row_(q_),
          columns_(row_, 4 * circuit.n, circuit.n), noted_(row_, 2 * kPending + 1, circuit.n),
          forms_(row_, circuit.n, 1), outcomes_(row_, 2, 1), kappa_(static_cast<std::size_t>(2 * circuit.n)),
          constants_(static_cast<std::size_t>(circuit.n)), slot_(static_cast<std::size_t>(2 * circuit.n)),
          applied_(static_cast<std::size_t>(2 * circuit.n)), last_(static_cast<std::size_t>(circuit.n)) {
        for (I64 i = 0; i < n_; ++i) {
            columns_.set(beta(static_cast<U32>(i)), i, 1);
            columns_.set(alpha(static_cast<U32>(n_ + i)), i, 1);
        }
        for (I64 i = 0; i < 2 * n_; ++i) slot_[static_cast<std::size_t>(i)] = static_cast<U32>(i);
        find_last_uses();
    }

    SymbolError run(I64& where) {
        I64 start = 0;
        const U32 n = static_cast<U32>(n_);
        for (I64 row = 0; row < c_.rows; ++row) {
            const I64 g = c_.gates[row], end = c_.ends[row];
            if (!((g >= 1 && g <= 16) || g == 22 || g == 33)) {
                start = end;
                continue;
            }
            for (I64 i = start; i < end; ++i) {
                where = now_ = i;
                I64 a64 = c_.qudits[i], b64 = 0;
                if (a64 < 0) a64 += n_;
                if (a64 < 0 || a64 >= n_) return SymbolError::index;
                if (g >= 9 && g <= 13) {
                    b64 = c_.targets[i];
                    if (b64 < 0) b64 += n_;
                    if (b64 < 0 || b64 >= n_) return SymbolError::index;
                    if (a64 == b64) return SymbolError::same;
                }
                const U32 a = static_cast<U32>(a64), b = static_cast<U32>(b64), z = a, x = n + a;
                switch (g) {
                    case 1: turn(slot_[z], 1); break;
                    case 2: turn(slot_[z], q_ - 1); break;
                    case 3: turn(slot_[x], q_ - 1); break;
                    case 4: turn(slot_[x], 1); break;
                    case 5: hadamard(z, x); break;
                    case 6: hadamard(x, z); break;
                    case 7:
                    case 8:
                        multiply(slot_[x], slot_[z], g == 7);
                        // X Z^-1 = omega^(1/2) W(1, -1), and -i X Z at q = 2.
                        if constexpr (Row::kQubits)
                            kappa_[slot_[x]] = (kappa_[slot_[x]] + (g == 7 ? 3 : 1)) & 3;
                        else
                            turn(slot_[x], g == 7 ? (q_ + 1) / 2 : (q_ - 1) / 2);
                        break;
                    case 9:
                    case 10:
                        multiply(slot_[b], slot_[z], g == 10);
                        multiply(slot_[x], slot_[n + b], g == 9);
                        break;
                    case 11:
                    case 12:
                        multiply(slot_[x], slot_[b], g == 11);
                        multiply(slot_[n + b], slot_[z], g == 11);
                        break;
                    case 13:
                        std::swap(slot_[z], slot_[b]);
                        std::swap(slot_[x], slot_[n + b]);
                        break;
                    case 14: measure(z, x, true, true); break;
                    case 15:
                        if (i == last_[a].at) {
                            power(slot_[x], q_ - 1);
                            measure(x, z, true, true);
                            break;
                        }
                        hadamard(x, z);
                        measure(z, x, true, true);
                        hadamard(z, x);
                        break;
                    case 16:
                        measure(z, x, c_.resets, false);
                        shift(slot_[x], q_ - 1);
                        break;
                    case 22:
                        power(slot_[z], static_cast<U32>(c_.first[row]));
                        power(slot_[x], static_cast<U32>(c_.second[row]));
                        break;
                    default: {
                        const I64 k = c_.targets[i];
                        if (k < 0 || k >= static_cast<I64>(measured_.size())) return SymbolError::record;
                        load_record(measured_[static_cast<std::size_t>(k)]);
                        shift(slot_[x], static_cast<U32>(c_.first[row]));
                        shift(slot_[z], static_cast<U32>(c_.second[row]));
                    }
                }
            }
            start = end;
        }
        finish();
        return SymbolError::none;
    }

private:
    // The last operation on a qudit, the one before it, and whether the last is an M (14) or an M_X (15).
    // After the last one nobody reads the columns of the qudit again.  A last M reads only the column of Z once
    // the operation before it is done, and a last M_X only that of X.
    struct Last {
        I64 at = -1, before = -1, gate = 0;
    };

    void find_last_uses() {
        I64 start = 0;
        const auto use = [&](I64 a, I64 i, I64 g) SDIM_LAMBDA_INLINE {
            if (a < 0) a += n_;
            if (a < 0 || a >= n_) return;       // run() refuses it
            Last& last = last_[static_cast<std::size_t>(a)];
            last = {i, last.at, g};
        };
        for (I64 row = 0; row < c_.rows; ++row) {
            const I64 g = c_.gates[row], end = c_.ends[row];
            if ((g >= 1 && g <= 16) || g == 22 || g == 33)
                for (I64 i = start; i < end; ++i) {
                    use(c_.qudits[i], i, g);
                    if (g >= 9 && g <= 13) use(c_.targets[i], i, g);
                }
            start = end;
        }
    }

    // Whether the column of Z (or of X) of a qudit is read from this operation on.
    SDIM_FE_INLINE bool needs(I64 a, bool of_x) const {
        const Last& last = last_[static_cast<std::size_t>(a)];
        return now_ <= last.at && (now_ <= last.before || last.gate != (of_x ? 14 : 15));
    }

    SDIM_FE_INLINE Handle alpha(U32 d) const { return columns_.at(2 * I64{d}); }
    SDIM_FE_INLINE Handle beta(U32 d) const { return columns_.at(2 * I64{d} + 1); }

    // The column d times omega^k.
    SDIM_FE_INLINE void turn(U32 d, U32 k) {
        kappa_[d] = Row::kQubits ? (kappa_[d] + 2 * k) & 3 : add_mod(kappa_[d], k, q_);
    }

    // (z, x) becomes (x, z^-1).
    SDIM_FE_INLINE void hadamard(U32 z, U32 x) {
        std::swap(slot_[z], slot_[x]);
        if constexpr (!Row::kQubits) power(slot_[x], q_ - 1);
    }

    // Column d times column e or its inverse.  Both commute, except for the P gate, which adds its phase.
    void multiply(U32 d, U32 e, bool minus) {
        touch(d);
        touch(e);
        if constexpr (Row::kQubits)
            kappa_[d] = (kappa_[d] + kappa_[e] + 2 * columns_.parity(beta(d), columns_, alpha(e))) & 3;
        else
            kappa_[d] = add_mod(kappa_[d], minus ? negate_mod(kappa_[e], q_) : kappa_[e], q_);
        const auto factor = row_.factor(minus ? q_ - 1 : 1);
        columns_.add(alpha(d), alpha(e), factor);
        columns_.add(beta(d), beta(e), factor);
    }

    void power(U32 d, U32 c) {
        if (Row::kQubits || c == 1) return;
        touch(d);
        columns_.scale(alpha(d), row_.factor(c));
        columns_.scale(beta(d), row_.factor(c));
        kappa_[d] = mul_mod(kappa_[d], c, q_);
    }

    // --------------------------------------------------------------------------------------------
    // Random outcomes

    struct Note {
        I64 pivot;
        U32 to_one;         // 1 / g
        U32 own, turn;      // at q = 2, for the phases
    };

    SDIM_FE_INLINE void touch(U32 d) {
        if (applied_[d] != pending_) catch_up(d);
    }

    void catch_up(U32 d) {
        const Handle a = alpha(d), b = beta(d);
        const Handle marks = noted_.at(2 * kPending);
        if (noted_.meets(marks, columns_, a) || noted_.meets(marks, columns_, b))
            for (int j = applied_[d]; j < pending_;) {
                if constexpr (Row::kQubits)
                    if (j % kGroup == 0 && tables_[j / kGroup].ready) {
                        apply_table(d, j / kGroup);
                        j += kGroup;
                        continue;
                    }
                if (columns_.get(a, notes_[j].pivot) | columns_.get(b, notes_[j].pivot)) apply(d, j, 0);
                ++j;
            }
        applied_[d] = static_cast<U8>(pending_);
    }

    // kGroup noted outcomes in a row, at q = 2.  The entries of alpha in their pivot rows say which of the noted
    // columns a column takes, a set s, and all that apply() does with these follows from s, except for one parity.
    struct Table {
        bool ready = false;
        U8 set[1 << kGroup];            // s by these entries
        U8 phase[1 << kGroup];          // by s, mod 4
        std::vector<U64> rows;          // by s, what alpha and then beta change by, once beta is 0 in the pivot rows
    };

    void make_table(int g) {
        Table& table = tables_[g];
        const int first = g * kGroup;
        const I64 width = kWords * noted_.lines(), entries = 1 << kGroup;
        I64 filled = 0;
        for (int j = 0; j < kGroup; ++j) {
            for (int i = 0; i < j; ++i)
                if (notes_[first + i].pivot == notes_[first + j].pivot) return;
            for (int k = 0; k < 2; ++k)
                filled += noted_.filled(noted_.at(2 * (first + j) + k));
        }
        if (2 * filled < kGroup * noted_.lines()) return;
        table.rows.assign(static_cast<std::size_t>(2 * width * entries), 0);
        U64* const rows = table.rows.data();
        const auto row = [&](I64 s) { return rows + 2 * width * s; };
        // The noted columns, their entries in the pivot rows taken out to `in_a` and `in_b`.
        U32 in_a[kGroup] = {}, in_b[kGroup] = {}, between[kGroup] = {};
        I64 ones = 0;
        for (int j = 0; j < kGroup; ++j) {
            U64* const at = row(I64{1} << j);
            noted_.copy(noted_.at(2 * (first + j)), at);
            noted_.copy(noted_.at(2 * (first + j) + 1), at + width);
            for (int i = 0; i < kGroup; ++i) {
                const I64 p = notes_[first + i].pivot;
                in_a[j] |= static_cast<U32>(at[p >> 6] >> (p & 63) & 1) << i;
                in_b[j] |= static_cast<U32>(at[width + (p >> 6)] >> (p & 63) & 1) << i;
                at[p >> 6] &= ~(U64{1} << (p & 63));
                at[width + (p >> 6)] &= ~(U64{1} << (p & 63));
            }
            for (I64 w = 0; w < width; ++w) ones += std::popcount(at[w]);
        }
        if (8 * ones < kGroup * n_) return;
        for (int j = 0; j < kGroup; ++j)
            for (int i = 0; i < j; ++i) {
                U64 t = 0;
                for (I64 w = 0; w < width; ++w) t ^= row(I64{1} << j)[width + w] & row(I64{1} << i)[w];
                between[j] |= odd(t) << i;
            }
        for (I64 s = 1; s < entries; ++s) {
            const I64 rest = s & (s - 1);
            if (rest == 0) continue;
            const U64 *x = row(s ^ rest), *y = row(rest);
            U64* const to = row(s);
            for (I64 w = 0; w < 2 * width; ++w) to[w] = x[w] ^ y[w];
        }
        // apply() for each start of alpha in the pivot rows.
        for (U32 start = 0; start < static_cast<U32>(entries); ++start) {
            U32 a = start, b = 0, s = 0, phase = 0;
            for (int j = 0; j < kGroup; ++j) {
                const U32 at = a >> j & 1;
                if (at) {
                    const Note& note = notes_[first + j];
                    phase += 2 * (odd(in_b[j] & a) ^ odd(between[j] & s) ^ note.own) + 3 * note.turn;
                    a ^= in_a[j];
                    b ^= in_b[j];
                    s |= U32{1} << j;
                }
                a &= ~(U32{1} << j);
                b = (b & ~(U32{1} << j)) | at << j;
            }
            // The parity of the row for beta with alpha counts the pivot rows too, so it goes off here.
            phase += 2 * odd(b & start);
            table.set[start] = static_cast<U8>(s);
            table.phase[s] = static_cast<U8>(phase & 3);
            for (int i = 0; i < kGroup; ++i) {
                const I64 p = notes_[first + i].pivot;
                row(s)[p >> 6] |= U64{(a ^ start) >> i & 1} << (p & 63);
                row(s)[width + (p >> 6)] |= U64{b >> i & 1} << (p & 63);
            }
        }
        table.ready = true;
    }

    void apply_table(U32 d, int g) {
        const Table& table = tables_[g];
        const Handle a = alpha(d), b = beta(d);
        U32 start = 0;
        for (int i = 0; i < kGroup; ++i) {
            const I64 p = notes_[g * kGroup + i].pivot;
            start |= columns_.get(a, p) << i;
            columns_.erase(b, p);
        }
        if (start == 0) return columns_.tidy(b);
        const U32 s = table.set[start];
        const I64 width = kWords * noted_.lines();
        const U64* const row = table.rows.data() + 2 * width * s;
        kappa_[d] = (kappa_[d] + table.phase[s] + 2 * columns_.parity(a, row + width)) & 3;
        columns_.add(a, row);
        columns_.add(b, row + width);
    }

    // Column d after the noted outcome j.  w is its alpha in the pivot row afterwards, which is only not zero
    // for the one column that does not commute with the measured one.
    void apply(U32 d, int j, U32 w) {
        const Note& note = notes_[j];
        const I64 p = note.pivot;
        const Handle a = alpha(d), b = beta(d);
        const U32 at = columns_.get(a, p);
        if (at != 0) {
            const Handle from_a = noted_.at(2 * j), from_b = noted_.at(2 * j + 1);
            U32 by = 1;
            if constexpr (Row::kQubits) {
                const U32 k = noted_.parity(from_b, columns_, a) ^ note.own ^ w;
                kappa_[d] = (kappa_[d] + 2 * k + 3 * note.turn) & 3;
            } else {
                by = negate_mod(mul_mod(at, note.to_one, q_), q_);
            }
            const auto factor = row_.factor(by);
            columns_.add(a, noted_, from_a, factor);
            columns_.add(b, noted_, from_b, factor);
        }
        columns_.set(a, p, w);
        columns_.set(b, p, negate_mod(at, q_));
    }

    void flush() {
        for (I64 i = 0; i < 2 * n_; ++i) {
            const U32 d = slot_[static_cast<std::size_t>(i)];
            if (needs(i % n_, i >= n_)) touch(d);
            applied_[d] = 0;
        }
        for (int j = 0; j <= 2 * kPending; ++j) noted_.clear(noted_.at(j));
        for (Table& table : tables_) table.ready = false;
        pending_ = 0;
    }

    // `last`: nobody reads the partner again.
    void collapse(U32 column, U32 partner, I64 p, I64 s, bool last) {
        if (pending_ == kPending) flush();
        if (!last) touch(partner);
        touch(column);
        const int j = pending_;
        const Handle a = noted_.at(2 * j), b = noted_.at(2 * j + 1);
        noted_.add(a, columns_, alpha(column), row_.factor(1));
        noted_.add(b, columns_, beta(column), row_.factor(1));
        const U32 g = noted_.get(a, p), to_one = inverse_mod(g, q_), minus = negate_mod(to_one, q_);
        Note& note = notes_[j];
        note = {p, to_one, 0, noted_.get(b, p)};
        noted_.set(a, p, 0);
        noted_.set(b, p, 0);
        if constexpr (Row::kQubits) {
            note.own = noted_.parity(a, noted_, b);
            note.turn ^= note.own;
        }

        const Handle pivot = forms_.at(p);
        add_forms(noted_, a, minus, forms_, pivot, constants_[static_cast<std::size_t>(p)]);

        noted_.mark(noted_.at(2 * kPending), p);
        ++pending_;
        apply(column, j, 0);
        applied_[column] = static_cast<U8>(pending_);
        if (!last) {
            apply(partner, j, minus);
            applied_[partner] = static_cast<U8>(pending_);
        }

        if constexpr (Row::kQubits)
            if (pending_ % kGroup == 0 && n_ >= kTableRows) make_table(pending_ / kGroup - 1);

        forms_.clear(pivot);
        forms_.set(pivot, s, minus);
        constants_[static_cast<std::size_t>(p)] =
            mul_mod(to_one, Row::kQubits ? kappa_[column] >> 1 : kappa_[column], q_);
    }

    // --------------------------------------------------------------------------------------------
    // Forms

    // f += c form a, for the entries a of a column.
    void add_forms(const Rows<Row>& columns, Handle a, U32 c, const Rows<Row>& forms, Handle form, U32 constant) {
        if (forms.zero(form)) {
            if (constant == 0) return;
            const U32 by = mul_mod(c, constant, q_);
            columns.each(a, [&](I64 i, U32 v) SDIM_LAMBDA_INLINE {
                U32& own = constants_[static_cast<std::size_t>(i)];
                own = add_mod(own, mul_mod(by, v, q_), q_);
            });
            return;
        }
        columns.each(a, [&](I64 i, U32 v) SDIM_LAMBDA_INLINE {
            const U32 by = mul_mod(c, v, q_);
            forms_.add(forms_.at(i), forms, form, row_.factor(by));
            U32& own = constants_[static_cast<std::size_t>(i)];
            own = add_mod(own, mul_mod(by, constant, q_), q_);
        });
    }

    I64 new_symbol(bool hidden) {
        const I64 s = static_cast<I64>(hidden_.size());
        if (s == forms_.room()) {
            forms_.widen(n_, 2 * s);
            outcomes_.widen(2, 2 * s);
        }
        hidden_.push_back(hidden);
        any_hidden_ |= hidden;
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
        if (numbered) measured_.push_back(static_cast<I64>(out_.constant.size()));
        out_.constant.push_back(constant_);
        outcomes_.each(outcome(), [&](I64 s, U32 v) SDIM_LAMBDA_INLINE {
            out_.symbol.push_back(static_cast<std::int32_t>(s));
            if constexpr (!Row::kQubits) out_.coef.push_back(v);
        });
        out_.start.push_back(static_cast<I64>(out_.symbol.size()));
        out_.random.push_back(static_cast<std::int32_t>(random));
    }

    void load_record(I64 r) {
        constant_ = out_.constant[static_cast<std::size_t>(r)];
        outcomes_.clear(outcome());
        for (I64 k = out_.start[static_cast<std::size_t>(r)]; k < out_.start[static_cast<std::size_t>(r) + 1]; ++k)
            outcomes_.set(outcome(), out_.symbol[static_cast<std::size_t>(k)],
                          Row::kQubits ? 1 : out_.coef[static_cast<std::size_t>(k)]);
    }

    void outcome_is(I64 s) {
        constant_ = 0;
        outcomes_.clear(outcome());
        outcomes_.set(outcome(), s, 1);
    }

    // Leaves the outcome in outcome() and constant_.
    void measure(U32 z, U32 x, bool keep, bool numbered) {
        const U32 d = slot_[z];
        touch(d);
        const I64 p = columns_.first(alpha(d));
        if (p >= 0) {
            const I64 s = new_symbol(!keep);
            collapse(d, slot_[x], p, s, numbered && now_ == last_[z % n_].at);
            outcome_is(s);
            if (keep) record(s, numbered);
            return;
        }
        constant_ = Row::kQubits ? kappa_[d] >> 1 : kappa_[d];
        outcomes_.clear(outcome());
        columns_.each(beta(d), [&](I64 i, U32 v) SDIM_LAMBDA_INLINE {
            outcomes_.add(outcome(), forms_, forms_.at(i), row_.factor(v));
            constant_ = add_mod(constant_, mul_mod(v, constants_[static_cast<std::size_t>(i)], q_), q_);
        });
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
                const I64 s = new_symbol(false);
                replace_hidden(h, c, s);
                outcome_is(s);
                record(s, numbered);
                return;
            }
        }
        record(-1, numbered);
    }

    // The hidden symbol h, which the outcome has c times, becomes h + (s - outcome) / c everywhere.
    void replace_hidden(I64 h, U32 c, I64 s) {
        const U32 by = inverse_mod(c, q_), minus = negate_mod(by, q_);
        const Handle change = outcomes_.at(1);
        outcomes_.clear(change);
        outcomes_.add(change, outcome(), row_.factor(minus));
        outcomes_.set(change, s, by);
        const U32 constant = mul_mod(minus, constant_, q_);
        for (I64 i = 0; i < n_; ++i) {
            const U32 v = forms_.get(forms_.at(i), h);
            if (v == 0) continue;
            forms_.add(forms_.at(i), outcomes_, change, row_.factor(v));
            U32& own = constants_[static_cast<std::size_t>(i)];
            own = add_mod(own, mul_mod(v, constant, q_), q_);
        }
    }

    // Numbers the symbols that records hold, in the order of their records.
    void finish() {
        if (!any_hidden_) return;
        std::vector<I64> number(hidden_.size());
        I64 count = 0;
        for (std::size_t s = 0; s < hidden_.size(); ++s) number[s] = hidden_[s] ? -1 : count++;
        for (std::int32_t& s : out_.symbol) s = static_cast<std::int32_t>(number[static_cast<std::size_t>(s)]);
        for (std::int32_t& s : out_.random)
            if (s >= 0) s = static_cast<std::int32_t>(number[static_cast<std::size_t>(s)]);
    }

    const SymbolCircuit c_;
    SymbolForms& out_;
    const I64 n_;
    const U32 q_;
    const Row row_;
    Rows<Row> columns_;             // alpha and beta of column d at 2 d and 2 d + 1
    Rows<Row> noted_;               // the same of the noted outcomes, without the pivot row,
                                    // then the marks of all pivot rows
    Rows<Row> forms_, outcomes_;
    U32 constant_ = 0;
    std::vector<U32> kappa_, constants_;
    std::vector<U32> slot_;         // the place of the column of Z_a at a, of X_a at n + a
    std::vector<U8> applied_;       // by column, how many of the noted outcomes it has
    std::vector<Last> last_;        // by qudit
    I64 now_ = 0;                   // the operation that runs
    std::vector<U8> hidden_;        // by symbol
    bool any_hidden_ = false;
    int pending_ = 0;
    Note notes_[kPending];
    Table tables_[kPending / kGroup];
    std::vector<I64> measured_;     // the records of rec[0], rec[1], ...
};

template <class Row>
SymbolError run_with(const SymbolCircuit& circuit, SymbolForms& out, I64& where) {
    return Dense<Row>(circuit, out).run(where);
}

template <class T>
using In = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// (error, operation, constant, start, symbol, coef, random)
nb::object symbol_run(I64 n, I64 q, In<I64> ends, In<I64> gates, In<I64> qudits, In<I64> targets, In<I64> first,
                      In<I64> second, bool resets) {
    if (n < 0 || n >= (I64{1} << 30) || q < 2 || q >= (I64{1} << 31)) throw nb::value_error("n or q out of range");
    const SymbolCircuit circuit{n, q, ends.data(), gates.data(), qudits.data(), targets.data(), first.data(),
                                second.data(), static_cast<I64>(ends.shape(0)), resets};
    SymbolForms out;
    I64 where = 0;
    SymbolError error;
    std::vector<I64> constant, coef;
    {
        nb::gil_scoped_release release;
        if (q == 2)
            error = run_with<Bits>(circuit, out, where);
        else if (q == 3)
            error = run_with<Trits>(circuit, out, where);
        else if (q < 128)
            error = run_with<Ints<std::uint8_t, std::uint16_t>>(circuit, out, where);
        else if (q < 32768)
            error = run_with<Ints<std::uint16_t, std::uint32_t>>(circuit, out, where);
        else
            error = run_with<Ints<std::uint32_t, std::uint64_t>>(circuit, out, where);
        constant.assign(out.constant.begin(), out.constant.end());
        coef.assign(out.symbol.size(), 1);
        std::copy(out.coef.begin(), out.coef.end(), coef.begin());
    }
    return nb::make_tuple(static_cast<I64>(error), where, numpy_array(std::move(constant)),
                          numpy_array(std::move(out.start)), numpy_array(std::move(out.symbol)),
                          numpy_array(std::move(coef)), numpy_array(std::move(out.random)));
}

}  // namespace

void bind_symbol_run(nb::module_& m) { m.def("symbol_run", &symbol_run); }

}  // namespace sdim_native
