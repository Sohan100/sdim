// The relations between the records of a circuit without noise, for docs/design/measurement-records.md.
//
// The search goes backwards through the gates. It holds a set of sums of records. For each sum it keeps the factors with
// which the X and Z parts of the frame at this place reach it, as the transposed frame rules give them. A fill must not
// reach a relation. So where the frame gets a fill, one of the sums that it reaches is used up to clear the others. A sum
// that no part of the frame reaches is a relation.
//
// The leading record of a sum is its last one. Every sum starts with one record, earlier than those of all other sums, and
// the sum that is used up has the earliest leading record. So the leading records stay different, and at the end they are the
// records that the earlier ones fix. The rest is about short relations: two sums that the same parts reach differ by
// a relation, which in a memory experiment is a check against its last outcome.
//
// The entries of a sum are also a product of Z^x X^-z over the qudits, which has the value of the sum once its phase is
// known. So the phases give the constants of the relations. All sums commute, since each is cleared at every later
// measurement. At odd q the phases then add up, for powers of w^(xz/2) X^x Z^z, and at q = 2 a product of two sums also
// counts the factors i.
//
// In a random circuit a fill reaches about half of the sums, and each has many records. With sums as lists of records the
// work then grows with n^3 for n qudits. So a long sum is a row with an entry for each record.
//
// The table has a row for each part of the frame and a column for each sum. In a memory experiment with many qudits most
// rows have a few entries in thousands of columns. So the rows of a large table are lists of entries, and only those that
// fill up have all columns. An entry takes one bit at q = 2, two at q = 3, and 8, 16 or 32 at larger q, which matters in a
// random circuit, where the search goes through most of the table at each measurement. This changes no step of the search.
//
// The rounds of a memory experiment soon leave the search in a state like that of the round before, see skip_rounds().
#pragma once
#include "cpu.hpp"
#include "gate_rounds.hpp"
#include "long_run.hpp"
#include "record_plan.hpp"
#include "signals.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

// For what runs a few times in a search, so that the compiler makes the loops of the search as without it.
#if defined(_MSC_VER) && !defined(__clang__)
#define SDIM_SELDOM __declspec(noinline)
#else
#define SDIM_SELDOM __attribute__((noinline))
#endif

namespace sdim_native {
namespace {

enum { kX = 1, kXInv, kZ, kZInv, kH, kHInv, kP, kPInv, kCnot, kCnotInv, kCz, kCzInv, kSwap, kM, kMX, kReset, kMul = 22 };

using Term = std::pair<int32_t, uint32_t>;      // a record and its factor

inline uint64_t mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct Hash {
    uint64_t a = 0, b = 0;
    bool zero() const { return a == 0 && b == 0; }
    bool operator==(const Hash&) const = default;
    void add(uint64_t key) {
        a += mix(key);
        b += mix(~key);
    }
    void add(const Hash& key) {
        a ^= key.a;
        b ^= key.b;
    }
};

int64_t inverse(int64_t a, int64_t q) {
    int64_t t = 0, nt = 1, r = q, nr = a % q;
    while (nr) {
        const int64_t c = r / nr;
        t = std::exchange(nt, t - c * nt);
        r = std::exchange(nr, r - c * nr);
    }
    return t < 0 ? t + q : t;
}

// The loops over whole rows, for each instruction set. Without a set of its own a loop has that of the build.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define SDIM_ROWS_AVX2 __attribute__((target("avx2")))
#define SDIM_ROWS_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,prefer-vector-width=512")))
#endif
#if defined(__GNUC__) || defined(__clang__)
#define SDIM_ROWS_INLINE inline __attribute__((always_inline))
#define SDIM_ROWS_INLINE_CALL __attribute__((always_inline))     // of a lambda
#define SDIM_ROWS_APART __restrict__
#else
#define SDIM_ROWS_INLINE inline
#define SDIM_ROWS_INLINE_CALL
#define SDIM_ROWS_APART
#endif

// f(isa) with the set as a type, so that f's loop is compiled for it.
template <class Loop, class... Args>
void run_generic(Args... args) { Loop::run(args...); }
#ifdef SDIM_ROWS_AVX2
template <class Loop, class... Args>
SDIM_ROWS_AVX2 void run_avx2(Args... args) { Loop::run(args...); }
template <class Loop, class... Args>
SDIM_ROWS_AVX512 void run_avx512(Args... args) { Loop::run(args...); }
#endif
template <class Loop, class... Args>
auto loop_for([[maybe_unused]] Isa isa) -> void (*)(Args...) {
#ifdef SDIM_ROWS_AVX2
    if (isa == Isa::avx512) return run_avx512<Loop, Args...>;
    if (isa == Isa::avx2) return run_avx2<Loop, Args...>;
#endif
    return run_generic<Loop, Args...>;
}

// The bits of a word. Without the instruction for it std::popcount is a call into another library, and the search asks often.
SDIM_ROWS_INLINE size_t ones(uint64_t w) {
    w -= w >> 1 & 0x5555555555555555;
    w = (w & 0x3333333333333333) + (w >> 2 & 0x3333333333333333);
    return static_cast<size_t>(((w + (w >> 4)) & 0x0F0F0F0F0F0F0F0F) * 0x0101010101010101 >> 56);
}

// near[k] = whether blocks[k] has a bit of `in`.
struct NearRows {
    static SDIM_ROWS_INLINE void run(uint8_t* SDIM_ROWS_APART near, const uint64_t* SDIM_ROWS_APART blocks, size_t rows, uint64_t in) {
        for (size_t k = 0; k < rows; ++k) near[k] = (blocks[k] & in) != 0;
    }
};

// Rows with one entry for each sum, as bits at q = 2.
class Bits {
public:
    static constexpr int kEntries = 64;     // of a unit
    static constexpr size_t kBlock = 1;     // the fewest units of a block, see over()
    static constexpr size_t kShare = 1;     // a row of a large table with more than 1 / kShare as many entries as units has all
    using Unit = uint64_t;
    using Item = uint32_t;      // an entry that is not 0, of a list
    Bits(int64_t, Isa isa)
        : steps_{loop_of<false, true>(isa), loop_of<true, false>(isa), loop_of<true, true>(isa)},
          gate_(loop_for<OneGate, int64_t, Unit*, Unit*, Unit*, Unit*, Unit*, size_t>(isa)),
          gates_(loop_for<WholeGates, int64_t, const GatePair*, size_t, size_t, Unit*, Unit*, uint64_t*, size_t, size_t, size_t>(isa)) {}
    static Item item(size_t s, int64_t) { return static_cast<Item>(s); }
    static size_t entry(Item one) { return one; }
    static int64_t value(Item) { return 1; }
    void add(Unit* to, const Unit* from, size_t units, int64_t) const {
        for (size_t i = 0; i < units; ++i) to[i] ^= from[i];
    }
    void scale(Unit*, size_t, int64_t) const {}
    static size_t group(int64_t) { return 4; }
    // Row += each of `count` rows.
    void sum(Unit* to, const Unit* const* from, size_t count, size_t units) const {
        for (size_t k = 0; k < count; ++k) add(to, from[k], units, 1);
    }
    static int64_t get(const Unit* row, size_t s) { return static_cast<int64_t>(row[s / 64] >> (s % 64) & 1); }
    static void set(Unit* row, size_t s, int64_t v) {
        row[s / 64] = (row[s / 64] & ~(uint64_t{1} << (s % 64))) | static_cast<uint64_t>(v) << (s % 64);
    }
    // Sets the entries of `row` to 0 where `mask` has one. Whether any is left.
    static bool erase(Unit& row, const Unit& mask) { return (row &= ~mask) != 0; }

    // Multiplies the Pauli matrix X^x1 Z^z1 of one qudit into the sums of `mask`, whose matrices on it are in the rows xs and
    // zs. low and high are a counter mod 4 for each sum, which gets the power of i in the product.
    using Step = void (*)(Unit* xs, Unit* zs, Unit* low, Unit* high, const Unit* mask, size_t units);

    // The gates pairs[begin] to pairs[end - 1], all of one code and the last one first. f has the phases, and rows the X parts of
    // the frame and then the Z parts, of n qudits with w units each, in blocks as Search::over() has them. One call for a layer
    // takes much less time than one for each gate.
    using Gates = void (*)(int64_t code, const GatePair* pairs, size_t begin, size_t end, Unit* f, Unit* rows, uint64_t* blocks, size_t block,
                           size_t n, size_t w);
    Gates gates() const { return gates_; }
    // The same for one gate of qudits a and b, with a pointer to each row and a word of blocks for each.
    void gate(int64_t code, Unit* f, Unit* za, Unit* xa, Unit* zb, Unit* xb, size_t w) const { gate_(code, f, za, xa, zb, xb, w); }
    static void gate_blocks(int64_t code, uint64_t& za, uint64_t& xa, uint64_t& zb, uint64_t& xb) {
        with_code(code, [&]<int64_t one>(Code<one>) { change_blocks<one>(za, xa, zb, xb); });
    }
    Step step(bool x1, bool z1) const { return steps_[(x1 ? 2 : 0) + (z1 ? 1 : 0) - 1]; }
    template <class F>
    static void each(const Unit* row, size_t units, F&& f) {      // f(entry, value) for those that are not 0
        for (size_t i = 0; i < units; ++i) {
            for (uint64_t w = row[i]; w; w &= w - 1) f(64 * i + static_cast<size_t>(std::countr_zero(w)), int64_t{1});
        }
    }

private:
    using Gate = void (*)(int64_t code, Unit* f, Unit* za, Unit* xa, Unit* zb, Unit* xb, size_t w);
    template <bool x1, bool z1>
    struct Product {
        static SDIM_ROWS_INLINE void run(Unit* SDIM_ROWS_APART xs, Unit* SDIM_ROWS_APART zs, Unit* SDIM_ROWS_APART low,
                                         Unit* SDIM_ROWS_APART high, const Unit* SDIM_ROWS_APART mask, size_t units) {
            for (size_t i = 0; i < units; ++i) {
                const Unit x2 = xs[i], z2 = zs[i], own = low[i];
                const Unit more = x1 ? (z1 ? z2 & ~x2 : z2 & x2) : x2 & ~z2;
                const Unit less = x1 ? (z1 ? x2 & ~z2 : z2 & ~x2) : x2 & z2;
                high[i] ^= (own & more) ^ (~own & less);
                low[i] = own ^ (more | less);
                if (x1) xs[i] = x2 ^ mask[i];
                if (z1) zs[i] = z2 ^ mask[i];
            }
        }
    };
    template <bool x1, bool z1>
    static Step loop_of(Isa isa) { return loop_for<Product<x1, z1>, Unit*, Unit*, Unit*, Unit*, const Unit*, size_t>(isa); }
    Step steps_[3];

    // f(code) with one of each two codes that do the same at q = 2, as a type.
    template <class F>
    static SDIM_ROWS_INLINE void with_code(int64_t code, F&& f) {
        switch (code) {
            case kX:
            case kXInv: return f(Code<kX>{});
            case kZ:
            case kZInv: return f(Code<kZ>{});
            case kH:
            case kHInv: return f(Code<kH>{});
            case kP: return f(Code<kP>{});
            case kPInv: return f(Code<kPInv>{});
            case kCnot:
            case kCnotInv: return f(Code<kCnot>{});
            case kCz:
            case kCzInv: return f(Code<kCz>{});
            case kSwap: return f(Code<kSwap>{});
            default: return;
        }
    }
    template <int64_t code>
    using Code = std::integral_constant<int64_t, code>;

    // One gate, with the X part of the frame, which Z reads, in za and zb, and the Z part in xa and xb. Without another qudit
    // zb and xb are not read. The words of blocks come in the same order.
    template <int64_t code>
    static SDIM_ROWS_INLINE void change(Unit* f, Unit* za, Unit* xa, Unit* zb, Unit* xb, size_t w) {
        for (size_t i = 0; i < w; ++i) {
            const Unit x = xa[i], z = za[i];
            if constexpr (code == kX) f[i] ^= z;
            if constexpr (code == kZ) f[i] ^= x;
            if constexpr (code == kH) {
                f[i] ^= x & z;
                xa[i] = z;
                za[i] = x;
            }
            if constexpr (code == kP || code == kPInv) {
                f[i] ^= x & (code == kP ? ~z : z);
                za[i] = z ^ x;
            }
            if constexpr (code == kCnot) {
                const Unit x2 = xb[i], z2 = zb[i];
                f[i] ^= x & z2 & ~(x2 ^ z);
                za[i] = z ^ z2;
                xb[i] = x2 ^ x;
            }
            if constexpr (code == kCz) {
                const Unit x2 = xb[i], z2 = zb[i];
                f[i] ^= x & x2 & (z ^ z2);
                za[i] = z ^ x2;
                zb[i] = z2 ^ x;
            }
            if constexpr (code == kSwap) {
                za[i] = std::exchange(zb[i], z);
                xa[i] = std::exchange(xb[i], x);
            }
        }
    }
    template <int64_t code>
    static SDIM_ROWS_INLINE void change_blocks(uint64_t& za, uint64_t& xa, uint64_t& zb, uint64_t& xb) {
        if constexpr (code == kH) std::swap(za, xa);
        if constexpr (code == kP || code == kPInv) za |= xa;
        if constexpr (code == kCnot) za |= zb, xb |= xa;
        if constexpr (code == kCz) za |= xb, zb |= xa;
        if constexpr (code == kSwap) std::swap(za, zb), std::swap(xa, xb);
    }
    // The blocks where it changes something.
    template <int64_t code>
    static SDIM_ROWS_INLINE uint64_t changed(uint64_t za, uint64_t xa, uint64_t zb, uint64_t xb) {
        if constexpr (code == kX) return za;
        if constexpr (code == kZ || code == kP || code == kPInv) return xa;
        if constexpr (code == kH) return za | xa;
        if constexpr (code == kCnot) return xa | zb;
        if constexpr (code == kCz) return xa | xb;
        return za | xa | zb | xb;
    }
    struct OneGate {
        static SDIM_ROWS_INLINE void run(int64_t code, Unit* f, Unit* za, Unit* xa, Unit* zb, Unit* xb, size_t w) {
            with_code(code, [&]<int64_t one>(Code<one>) SDIM_ROWS_INLINE_CALL { change<one>(f, za, xa, zb, xb, w); });
        }
    };
    struct WholeGates {
        static SDIM_ROWS_INLINE void run(int64_t code, const GatePair* pairs, size_t begin, size_t end, Unit* f, Unit* rows, uint64_t* blocks,
                                         size_t block, size_t n, size_t w) {
            with_code(code, [&]<int64_t one>(Code<one>) SDIM_ROWS_INLINE_CALL {
                for (size_t i = end; i-- > begin;) {
                    const size_t a = pairs[i].a, b = pairs[i].b;
                    Unit *const za = rows + a * w, *const xa = rows + (n + a) * w, *const zb = rows + b * w, *const xb = rows + (n + b) * w;
                    uint64_t left = w > 8 ? changed<one>(blocks[a], blocks[n + a], blocks[b], blocks[n + b]) : ~uint64_t{0};
                    change_blocks<one>(blocks[a], blocks[n + a], blocks[b], blocks[n + b]);
                    if (w <= 8 || 2 * ones(left) * block >= w) {
                        change<one>(f, za, xa, zb, xb, w);
                        continue;
                    }
                    for (; left; left &= left - 1) {
                        const size_t u = static_cast<size_t>(std::countr_zero(left)) * block;
                        change<one>(f + u, za + u, xa + u, zb + u, xb + u, std::min(block, w - u));
                    }
                }
            });
        }
    };
    Gate gate_;
    Gates gates_;
};

// The same at q = 3, with a bit for the entries 1 and one for the entries 2.
class Trits {
public:
    static constexpr int kEntries = 64;
    static constexpr size_t kBlock = 1, kShare = 1;
    struct Unit {
        uint64_t one = 0, two = 0;
    };
    using Item = uint32_t;
    static constexpr size_t kMostEntries = size_t{1} << 31;
    Trits(int64_t, Isa isa) : plus_(loop_for<Plus, Unit*, const Unit*, size_t>(isa)), minus_(loop_for<Minus, Unit*, const Unit*, size_t>(isa)) {}
    static Item item(size_t s, int64_t v) { return static_cast<Item>(2 * s + static_cast<size_t>(v - 1)); }
    static size_t entry(Item one) { return one >> 1; }
    static int64_t value(Item one) { return 1 + static_cast<int64_t>(one & 1); }
    void add(Unit* to, const Unit* from, size_t units, int64_t c) const { (c == 1 ? plus_ : minus_)(to, from, units); }
    void scale(Unit* row, size_t units, int64_t c) const {
        for (size_t i = 0; c == 2 && i < units; ++i) std::swap(row[i].one, row[i].two);
    }
    static size_t group(int64_t) { return 3; }
    void sum(Unit* to, const Unit* const* from, size_t count, size_t units) const {
        for (size_t k = 0; k < count; ++k) plus_(to, from[k], units);
    }
    static int64_t get(const Unit* row, size_t s) {
        return static_cast<int64_t>((row[s / 64].one >> (s % 64) & 1) + 2 * (row[s / 64].two >> (s % 64) & 1));
    }
    static void set(Unit* row, size_t s, int64_t v) {
        Unit& to = row[s / 64];
        const uint64_t bit = uint64_t{1} << (s % 64);
        to.one = (to.one & ~bit) | static_cast<uint64_t>(v & 1) << (s % 64);
        to.two = (to.two & ~bit) | static_cast<uint64_t>(v >> 1) << (s % 64);
    }
    static bool erase(Unit& row, const Unit& mask) {
        const uint64_t keep = ~(mask.one | mask.two);
        row.one &= keep;
        row.two &= keep;
        return (row.one | row.two) != 0;
    }
    template <class F>
    static void each(const Unit* row, size_t units, F&& f) {
        for (size_t i = 0; i < units; ++i) {
            for (uint64_t w = row[i].one | row[i].two; w; w &= w - 1) {
                const int at = std::countr_zero(w);
                f(64 * i + static_cast<size_t>(at), static_cast<int64_t>(1 + (row[i].two >> at & 1)));
            }
        }
    }

private:
    static SDIM_ROWS_INLINE void add_one(Unit& to, uint64_t one, uint64_t two) {
        const uint64_t mixed = (to.one | two) ^ (to.two | one), ones = to.one | one, twos = to.two | two;
        to.one = twos ^ mixed;
        to.two = ones ^ mixed;
    }
    struct Plus {
        static SDIM_ROWS_INLINE void run(Unit* to, const Unit* from, size_t units) {
            for (size_t i = 0; i < units; ++i) add_one(to[i], from[i].one, from[i].two);
        }
    };
    struct Minus {
        static SDIM_ROWS_INLINE void run(Unit* to, const Unit* from, size_t units) {
            for (size_t i = 0; i < units; ++i) add_one(to[i], from[i].two, from[i].one);
        }
    };
    using Loop = void (*)(Unit*, const Unit*, size_t);
    Loop plus_, minus_;
};

// The same at other q, as unsigned integers that can hold 2 q - 1.
template <class Unit_>
class Values {
public:
    static constexpr int kEntries = 1;
    static constexpr size_t kBlock = 64 / sizeof(Unit_), kShare = 32 / sizeof(Unit_);
    using Unit = Unit_;
    using Item = uint64_t;
    Values(int64_t q, Isa isa)
        : q_(static_cast<Unit>(q)), plus_(loop_for<Plus, Unit*, const Unit*, size_t, Unit>(isa)),
          minus_(loop_for<Minus, Unit*, const Unit*, size_t, Unit>(isa)),
          times_(loop_for<Times, Unit*, const Unit*, size_t, Unit, Unit>(isa)),
          scale_(loop_for<Scale, Unit*, const Unit*, size_t, Unit, Unit>(isa)),
          sum_(loop_for<Sum, Unit*, const Unit* const*, size_t, size_t, Unit>(isa)),
          long_mix_(loop_for<LongMix, Unit*, const Unit* const*, const uint32_t*, size_t, size_t, Unit>(isa)),
          mix_(loop_for<Mix, Unit*, const Unit* const*, const uint32_t*, size_t, size_t, Unit>(isa)) {}
    static Item item(size_t s, int64_t v) { return static_cast<uint64_t>(s) << 32 | static_cast<uint64_t>(v); }
    static size_t entry(Item one) { return static_cast<size_t>(one >> 32); }
    static int64_t value(Item one) { return static_cast<int64_t>(one & 0xFFFFFFFFu); }
    void add(Unit* to, const Unit* from, size_t units, int64_t c) const {
        if (c == 1) {
            plus_(to, from, units, q_);
        } else if (c == static_cast<int64_t>(q_) - 1) {
            minus_(to, from, units, q_);
        } else {
            times_(to, from, units, static_cast<Unit>(c), q_);
        }
    }
    void scale(Unit* row, size_t units, int64_t c) const { scale_(row, row, units, static_cast<Unit>(c), q_); }
    // The most rows whose multiples are worth a table of all sums of one multiple of each, or 0. See add_panel.
    static size_t group(int64_t q) { return q <= 7 ? 2 : 0; }
    // Row += each of `count` rows, at q <= 7.
    void sum(Unit* to, const Unit* const* from, size_t count, size_t units) const { sum_(to, from, count, units, q_); }
    // Row += the sum of c[k] times row k.
    void mix(Unit* to, const Unit* const* from, const uint32_t* c, size_t count, size_t units) const {
        if constexpr (sizeof(Unit) == 4) {
            if (q_ < Unit{1} << 29) {       // 64 products fit in 64 bits
                long_mix_(to, from, c, count, units, q_);
                return;
            }
        }
        const size_t most = std::numeric_limits<Unit>::max() / (2 * static_cast<uint64_t>(q_));
        if (most < 3) {
            for (size_t k = 0; k < count; ++k) {
                if (c[k]) add(to, from[k], units, static_cast<int64_t>(c[k]));
            }
            return;
        }
        for (size_t k = 0; k < count; k += most - 1) mix_(to, from + k, c + k, std::min(most - 1, count - k), units, q_);
    }
    void multiple(Unit* to, const Unit* from, size_t units, int64_t c) const { scale_(to, from, units, static_cast<Unit>(c), q_); }
    static int64_t get(const Unit* row, size_t s) { return row[s]; }
    static void set(Unit* row, size_t s, int64_t v) { row[s] = static_cast<Unit>(v); }
    static bool erase(Unit& row, const Unit& mask) {
        row = mask ? Unit{0} : row;
        return row != 0;
    }
    template <class F>
    static void each(const Unit* row, size_t units, F&& f) {
        for (size_t i = 0; i < units; ++i) {
            if (row[i]) f(i, static_cast<int64_t>(row[i]));
        }
    }

private:
    struct Plus {
        static SDIM_ROWS_INLINE void run(Unit* to, const Unit* from, size_t units, Unit q) {
            for (size_t i = 0; i < units; ++i) {
                const auto sum = static_cast<Unit>(to[i] + from[i]);
                to[i] = std::min(sum, static_cast<Unit>(sum - q));
            }
        }
    };
    struct Minus {
        static SDIM_ROWS_INLINE void run(Unit* to, const Unit* from, size_t units, Unit q) {
            for (size_t i = 0; i < units; ++i) {
                const auto sum = static_cast<Unit>(to[i] - from[i]);
                to[i] = std::min(sum, static_cast<Unit>(sum + q));
            }
        }
    };
    // c x mod q, or q more. With B the number of values of a Unit and b = floor(B c / q) this is c x - floor(b x / B) q, which
    // is below B.
    static SDIM_ROWS_INLINE Unit product(Unit x, Unit c, Unit b, Unit q) {
        using Twice = std::conditional_t<sizeof(Unit) == 1, uint16_t, std::conditional_t<sizeof(Unit) == 2, uint32_t, uint64_t>>;
        const auto over = static_cast<Unit>(static_cast<Twice>(static_cast<Twice>(b) * static_cast<Twice>(x)) >> 8 * sizeof(Unit));
        return static_cast<Unit>(static_cast<Twice>(static_cast<Twice>(c) * static_cast<Twice>(x)) -
                                 static_cast<Twice>(static_cast<Twice>(over) * static_cast<Twice>(q)));
    }
    static SDIM_ROWS_INLINE Unit quotient(Unit c, Unit q) {
        return static_cast<Unit>((static_cast<uint64_t>(c) << 8 * sizeof(Unit)) / q);
    }
    struct Times {
        static SDIM_ROWS_INLINE void run(Unit* to, const Unit* from, size_t units, Unit c, Unit q) {
            const Unit b = quotient(c, q);
            for (size_t i = 0; i < units; ++i) {
                const Unit more = product(from[i], c, b, q);
                const auto sum = static_cast<Unit>(to[i] + std::min(more, static_cast<Unit>(more - q)));
                to[i] = std::min(sum, static_cast<Unit>(sum - q));
            }
        }
    };
    struct Scale {
        static SDIM_ROWS_INLINE void run(Unit* to, const Unit* from, size_t units, Unit c, Unit q) {
            const Unit b = quotient(c, q);
            for (size_t i = 0; i < units; ++i) {
                const Unit made = product(from[i], c, b, q);
                to[i] = std::min(made, static_cast<Unit>(made - q));
            }
        }
    };
    // The sum of 33 numbers below 8 fits in 8 bits.
    struct Sum {
        static SDIM_ROWS_INLINE void run(Unit* to, const Unit* const* from, size_t count, size_t units, Unit q) {
            size_t k = 0;
            for (; k + 4 <= count; k += 4) {
                const Unit *a = from[k], *b = from[k + 1], *c = from[k + 2], *d = from[k + 3];
                for (size_t i = 0; i < units; ++i) to[i] = static_cast<Unit>(to[i] + a[i] + b[i] + c[i] + d[i]);
            }
            for (; k < count; ++k) {
                const Unit* a = from[k];
                for (size_t i = 0; i < units; ++i) to[i] = static_cast<Unit>(to[i] + a[i]);
            }
            for (size_t i = 0; i < units; ++i) {
                Unit x = to[i];
                for (int e = 5; e >= 0; --e) x = std::min(x, static_cast<Unit>(x - static_cast<Unit>(q << e)));
                to[i] = x;
            }
        }
    };
    // The sum of all products in 64 bits. The two halves of the sum then give a number below 4 q.
    struct LongMix {
        static SDIM_ROWS_INLINE void run(Unit* to, const Unit* const* from, const uint32_t* c, size_t count, size_t units, Unit q) {
            if constexpr (sizeof(Unit) == 4) {
                constexpr size_t kAtOnce = 256;
                uint64_t sum[kAtOnce];
                const Unit up = static_cast<Unit>((uint64_t{1} << 32) % q), more = quotient(up, q), one = quotient(1, q);
                for (size_t begin = 0; begin < units; begin += kAtOnce) {
                    const size_t size = std::min(kAtOnce, units - begin);
                    for (size_t i = 0; i < size; ++i) sum[i] = 0;
                    for (size_t k = 0; k < count; ++k) {
                        const uint64_t own = c[k];
                        if (!own) continue;
                        const Unit* a = from[k] + begin;
                        for (size_t i = 0; i < size; ++i) sum[i] += own * a[i];
                    }
                    Unit* out = to + begin;
                    for (size_t i = 0; i < size; ++i) {
                        Unit x = static_cast<Unit>(product(static_cast<Unit>(sum[i]), 1, one, q) +
                                                   product(static_cast<Unit>(sum[i] >> 32), up, more, q));
                        x = std::min(x, static_cast<Unit>(x - 2 * q));
                        x = std::min(x, static_cast<Unit>(x - q));
                        x = static_cast<Unit>(x + out[i]);
                        out[i] = std::min(x, static_cast<Unit>(x - q));
                    }
                }
            }
        }
    };
    // Each product is below 2 q, and the sum of all is made smaller at the end.
    struct Mix {
        static SDIM_ROWS_INLINE void run(Unit* to, const Unit* const* from, const uint32_t* c, size_t count, size_t units, Unit q) {
            for (size_t k = 0; k < count; ++k) {
                if (!c[k]) continue;
                const Unit own = static_cast<Unit>(c[k]), b = quotient(own, q);
                const Unit* a = from[k];
                for (size_t i = 0; i < units; ++i) to[i] = static_cast<Unit>(to[i] + product(a[i], own, b, q));
            }
            const Unit one = quotient(1, q);
            for (size_t i = 0; i < units; ++i) {
                const Unit x = product(to[i], 1, one, q);
                to[i] = std::min(x, static_cast<Unit>(x - q));
            }
        }
    };

    Unit q_;
    void (*plus_)(Unit*, const Unit*, size_t, Unit);
    void (*minus_)(Unit*, const Unit*, size_t, Unit);
    void (*times_)(Unit*, const Unit*, size_t, Unit, Unit);
    void (*scale_)(Unit*, const Unit*, size_t, Unit, Unit);
    void (*sum_)(Unit*, const Unit* const*, size_t, size_t, Unit);
    void (*long_mix_)(Unit*, const Unit* const*, const uint32_t*, size_t, size_t, Unit);
    void (*mix_)(Unit*, const Unit* const*, const uint32_t*, size_t, size_t, Unit);
};

// A row of a large table: the list of its entries that are not 0, in order, or all of its units. A short list is in the
// object itself, which takes one cache line.
template <class Ring>
class alignas(64) WideRow {
    using Unit = typename Ring::Unit;
    using Item = typename Ring::Item;
    static constexpr uint32_t kHere = 48 / sizeof(Item);

public:
    WideRow() = default;
    WideRow(WideRow&& other) noexcept { swap(other); }
    WideRow& operator=(WideRow&& other) noexcept {
        swap(other);
        return *this;
    }
    ~WideRow() { drop(); }
    void swap(WideRow& other) noexcept {
        std::swap(size_, other.size_);
        std::swap(room_, other.room_);
        std::swap(place_, other.place_);
    }
    bool full() const { return room_ == 0; }
    Unit* units() { return place_.units; }
    const Unit* units() const { return place_.units; }
    std::span<Item> items() { return {room_ > kHere ? place_.there : place_.here, size_}; }
    std::span<const Item> items() const { return {room_ > kHere ? place_.there : place_.here, size_}; }
    void clear() {
        if (full()) {
            drop();
            room_ = kHere;
        }
        size_ = 0;
    }
    // Makes the row this list, which is not its own.
    void take(std::span<const Item> list) {
        clear();
        if (list.size() > room_) {
            const size_t room = std::bit_ceil(list.size());
            Item* made = new Item[room];
            drop();
            place_.there = made;
            room_ = static_cast<uint32_t>(room);
        }
        std::copy(list.begin(), list.end(), items().data());
        size_ = static_cast<uint32_t>(list.size());
    }
    // Makes the row like another one, which has `count` units if it has all.
    void copy(const WideRow& from, size_t count) {
        if (!from.full()) return take(from.items());
        Unit* made = new Unit[count];
        std::copy_n(from.units(), count, made);
        drop();
        place_.units = made;
        room_ = 0;
        size_ = 0;
    }
    // Gives the row all of its units, `count` of them. It has at most `old` now.
    void fill(size_t count, size_t old) {
        Unit* made = new Unit[count]();
        if (full()) {
            std::copy_n(place_.units, old, made);
        } else {
            for (const Item one : items()) Ring::set(made, Ring::entry(one), Ring::value(one));
        }
        drop();
        place_.units = made;
        room_ = 0;
    }

private:
    void drop() {
        if (full()) {
            delete[] place_.units;
        } else if (room_ > kHere) {
            delete[] place_.there;
        }
    }
    uint32_t size_ = 0, room_ = kHere;      // of the list. A row with all units has no room for one
    union Place {
        Item here[kHere];
        Item* there;
        Unit* units;
    } place_ = {};
};

constexpr size_t kLarge = size_t{2} << 20;

template <class Ring>
class Search {
    using Unit = typename Ring::Unit;
    using Item = typename Ring::Item;

public:
    // `most_terms` is the most terms of all relations together. `most_solving` is the most entries that the search for sums
    // that more than one other sum clears may write. sdim/_measurement_records_kernel.py goes through the same steps and
    // counts the same, so the relations and the choice to stop are the same there.
    // A table of more than `large` bytes has lists for its rows. That changes how long the search takes and nothing else.
    Search(int64_t n, int64_t q, size_t most_terms, size_t most_solving, size_t most_clearing, size_t large = kLarge,
           Isa isa = best_isa())
        : n_(static_cast<size_t>(n)), q_(q), ring_(q, isa), most_terms_(most_terms), most_solving_(most_solving),
          most_clearing_(most_clearing), large_(large), near_rows_(loop_for<NearRows, uint8_t*, const uint64_t*, size_t, uint64_t>(isa)) {
        // The search of a memory soon has more than n sums, but not twice as many. In a small table the room for them costs less than to
        // grow once. Rows of up to four words are one vector, and those of dense circuits don't get longer than n and a few sums.
        const size_t room = 2 * n_ <= 256 ? 2 * n_ : n_ <= 224 ? 256 : std::max<size_t>(2 * n_, 512);
        grow(std::clamp<size_t>(kBits && n_ <= 512 ? room : n_, 64, 4096));
        if constexpr (kBits) {
            keys_.resize(2 * n_);
            for (size_t i = 0; i < 2 * n_; ++i) keys_[i].add(uint64_t{i});
        }
        fresh_.assign(n_, kNone);
    }

    // False if it stopped at a limit.
    bool run(const GateList& gates, const int64_t* factors, int64_t records) {
        records_ = records;
        if (most_records_ < 0 || guarded_) start_rounds(gates);
        // Most relations of a code have a few terms. A list that grows would take new memory several times. Of a stretch of rounds
        // the search mostly goes through about five.
        size_t runs = gates.run_count;
        for (const GateRounds& one : rounds_) runs -= std::min(runs, std::max(one.end - one.first, 5 * one.size) - 5 * one.size);
        const auto share = gates.run_count ? static_cast<double>(runs) / static_cast<double>(gates.run_count) : 1.0;
        const auto room = static_cast<size_t>(share * static_cast<double>(std::min(records, int64_t{1} << 20))) + 1;
        done_.reserve(room);
        done_terms_.reserve(std::min(4 * room, most_terms_));
        if (guarded_) look_ = [this, &gates, factors] { return Search(*this).goes_on(gates, factors); };
        return go(gates, factors, records, gates.count);
    }

    // Whether the relations have too many terms. Their number only grows, so the run can stop at any point after that.
    bool too_long() const { return full_ || done_terms_.size() + repeated_terms_ > most_terms_; }

private:
    // The run through the gates before number `end`, with `records` records before them.
    bool go(const GateList& gates, const int64_t* factors, int64_t records, size_t end) {
        bool measuring = false;
        size_t r = gates.run_count;
        for (size_t i = end; i-- > 0;) {
            if (i + 1 == boundary_) {
                i = skip_rounds(gates, records) - 1;
                if (i + 1 == 0) break;
            }
            int64_t code, a, b;
            if (gates.rows) {
                code = gates.rows[3 * i], a = gates.rows[3 * i + 1], b = gates.rows[3 * i + 2];
            } else {
                while (r == gates.run_count || (r > 0 && gates.runs[r - 1].end > i)) --r;
                code = gates.runs[r].code, a = gates.pairs[i].a, b = gates.pairs[i].b;
            }
            if (code >= kM && code <= kReset) {
                seen_ = records_ - --records;
                measure(code, static_cast<size_t>(a), records);
                measuring = true;
                if (tangled()) return false;
                if (seen_ == most_records_) {
                    if (!guarded_) return true;
                    end_guard();
                }
                if (too_long() || costly()) return false;
                continue;
            }
            if (measuring) {
                measuring = false;
                flush();
                for (const size_t a : touched_) fresh_[a] = kNone;
                touched_.clear();
                place_ = i;
                if (4 * added_ >= std::max<size_t>(live_ + 32, 192)) settle();
                if (tangled()) return false;
                if (too_long()) return false;
            }
            if constexpr (kBits) {
                if (!gates.rows && !wide_) {
                    // All gates of the run down to the next place between two rounds.
                    size_t begin = std::max(r > 0 ? static_cast<size_t>(gates.runs[r - 1].end) : 0, i > 4096 ? i - 4096 : 0);
                    if (boundary_ <= i) begin = std::max(begin, boundary_);
                    signals_.work((i + 1 - begin) * units_);
                    ring_.gates()(code, gates.pairs, begin, i + 1, phase_.data(), rows_.data(), blocks_.data(), block_, n_, units_);
                    i = begin;
                    continue;
                }
            }
            gate(code, a, b, factors);
        }
        flush();
        // The X parts start at 0, and the Z parts with fills.
        if constexpr (kBits) {
            columns_.clear();
            gather();
            final_ = true;
        }
        for (size_t r = 0; r < n_; ++r) clear_row(r);
        settle();
        solve(n_, 2 * n_);
        return !too_long();
    }

    // The probe alone from where `from` is in solve(). Both have taken the same steps, and what the probe asks depends on the table
    // and on the leading records only. So it goes on without the terms and the phases, and finishes no sums in solve().
    explicit Search(const Search& from)
        : n_(from.n_), q_(from.q_), records_(from.records_), seen_(from.seen_), ring_(from.ring_), most_terms_(kNone), most_solving_(0),
          most_clearing_(kNone), large_(from.large_), reached_sums_(from.reached_sums_), most_reached_(from.most_reached_),
          each_reached_(from.each_reached_), most_records_(from.most_records_), counts_only_(true), block_(from.block_), units_(from.units_),
          live_(from.live_), added_(from.added_), rows_(from.rows_), wide_(from.wide_), most_items_(from.most_items_), phase_(from.units_),
          blocks_(from.blocks_), heads_(from.heads_), free_(from.free_), fresh_(from.fresh_), order_(from.order_), keys_(from.keys_),
          near_rows_(from.near_rows_), place_(from.place_) {
        lists_.resize(from.lists_.size());
        for (size_t r = 0; r < lists_.size(); ++r) {
            lists_[r].copy(from.lists_[r], units_);
        }
    }
    // Whether the probe stops, from the gate on that came before solve().
    bool goes_on(const GateList& gates, const int64_t* factors) {
        return tangled() || !go(gates, factors, records_ - seen_, place_ + 1);
    }

public:
    // Lets the run stop, with no relations, after `records` records, and with false once the measurements whose fill reaches
    // no sum have together reached more than `most` sums and `each` more for every record so far. In a random circuit the
    // fills reach as many sums and use them up, so that the relations stay few.
    void probe(int64_t most, int64_t each, int64_t records) {
        most_reached_ = most;
        each_reached_ = each;
        most_records_ = records;
    }
    // The same next to the search itself, which goes on after these records. Both take the same steps until solve() can finish sums,
    // which the probe keeps. Then the probe runs alone, before the work of solve().
    void guard(int64_t most, int64_t each, int64_t records) {
        probe(most, each, records);
        guarded_ = true;
    }
    // For a search that is a probe and nothing else: it leaves out the terms and the phases, which no answer of it depends on.
    void count_only() { counts_only_ = true; }
    // Whether the search has not come to the end of the probe.
    bool guarded() const { return guarded_; }
    bool tangled() const { return most_records_ >= 0 && reached_sums_ > most_reached_ + each_reached_ * seen_; }

    // Whether the run stopped since its fills cleared more than `most_clearing` entries.
    bool costly() const { return clearing_ > most_clearing_; }

    struct Relation {
        int32_t lead;
        uint32_t constant;
        size_t begin;               // of its terms in terms()
        uint32_t size;
        int32_t stay = 0;           // of the Period that repeats it
    };
    // All of them by their leading records, which are different.
    void write(Relations& out) const {
        struct From {
            uint32_t relation = 0, by = 0;      // the relation plus 1, or 0 for none, and how much earlier than there it is
        };
        std::vector<From> place(static_cast<size_t>(records_));
        for (size_t i = 0; i < done_.size(); ++i) place[static_cast<size_t>(done_[i].lead)] = {static_cast<uint32_t>(i + 1), 0};
        for (const Period& one : periods_) {
            for (size_t k = 1; k <= one.times; ++k) {
                const int64_t by = static_cast<int64_t>(k) * one.shift;
                for (size_t i = one.begin; i < one.end; ++i) {
                    const int64_t lead = done_[i].lead;
                    place[static_cast<size_t>(lead < one.stay ? lead - by : lead)] = {static_cast<uint32_t>(i + 1), static_cast<uint32_t>(by)};
                }
            }
        }
        const size_t count = done_.size() + repeated_, terms = done_terms_.size() + repeated_terms_;
        out.ends.resize(count + 1);
        out.constants.resize(count);
        out.terms.resize(terms);
        int64_t* end = out.ends.data() + 1;
        uint32_t* constant = out.constants.data();
        sum_texts::Term* to = out.terms.data();
        for (const From& from : place) {
            if (!from.relation) continue;
            const Relation& relation = done_[from.relation - 1];
            const int64_t stay = from.by ? relation.stay : 0;
            const Term* own = done_terms_.data() + relation.begin;
            for (size_t t = 0; t < relation.size; ++t) {
                const auto [record, factor] = own[t];
                *to++ = {static_cast<int32_t>(record < stay ? record - from.by : record), static_cast<int32_t>(factor)};
            }
            *end++ = to - out.terms.data();
            *constant++ = static_cast<uint32_t>(relation.constant);
        }
    }
    size_t skipped() const { return skipped_; }     // the gates of the rounds that skip_rounds() wrote

private:
    static constexpr bool kBits = std::is_same_v<Ring, Bits>;

    void end_guard() {
        guarded_ = false;
        most_records_ = -1;
    }

    // The search between two rounds: its sums by their leading records, the last one first, with what later steps depend on. The
    // number of a sum's slot, and whether rows and sums are lists, change no relation.
    struct State {
        size_t run = 0;                                 // the first one that the search has gone through
        int64_t records = 0;                            // before it
        size_t relations = 0, terms = 0, clearing = 0, solving = 0, added = 0;
        int64_t reached = 0;
        std::vector<std::pair<int64_t, int64_t>> sums;  // the leading record, and the phase with whether it is dirty
        std::vector<size_t> ends;
        std::vector<Term> listed;                       // of all sums
        std::vector<size_t> row_ends;
        std::vector<std::pair<uint32_t, uint32_t>> entries;
    };

    SDIM_SELDOM void start_rounds(const GateList& gates) {
        rounds_ = gates.rounds ? *gates.rounds : find_rounds(gates);
        round_ = 0;
        next_rounds(gates);
    }
    // Goes to the next stretch that has a place between two rounds right after a gate, in the order of the search, where no fill
    // waits and no qudit has a mark in fresh_.
    void next_rounds(const GateList& gates) {
        boundary_ = kNone;
        has_state_ = false;
        looks_ = 0;
        for (; round_ < rounds_.size(); ++round_) {
            const GateRounds& now = rounds_[round_];
            for (size_t run = now.end; run-- > now.end - now.size;) {
                if (gates.runs[run].code >= kM && gates.runs[run].code <= kReset) continue;
                run_ = run - now.size;      // the round before has only begun to fill the state
                boundary_ = run_start(gates, run_);
                return;
            }
        }
    }

    // False for sums with rows.
    SDIM_SELDOM bool read_state(State& to, int64_t records) {
        to.run = run_;
        to.records = records;
        to.relations = done_.size();
        to.terms = done_terms_.size();
        to.clearing = clearing_;
        to.solving = most_solving_;
        to.added = added_;
        to.reached = reached_sums_;
        to.sums.clear();
        to.sums.reserve(order_.size());
        to.ends.clear();
        to.ends.reserve(order_.size());
        to.listed.clear();
        to.listed.reserve(4 * order_.size());
        ranks_.resize(slots());
        for (const auto& [s, lead] : order_) {
            Sum& sum = sums_[s];
            if (sum.dense()) return false;
            tidy(sum);
            ranks_[s] = to.sums.size();
            to.sums.emplace_back(lead, 2 * Ring::get(phase_.data(), s) + heads_[s].dirty);
            to.listed.insert(to.listed.end(), sum.terms.begin(), sum.terms.end());
            to.ends.push_back(to.listed.size());
        }
        to.entries.clear();
        to.entries.reserve(4 * n_);
        to.row_ends.clear();
        to.row_ends.reserve(2 * n_);
        for (size_t r = 0; r < 2 * n_; ++r) {
            const size_t begin = to.entries.size();
            each_in(r, [&](size_t s, int64_t v) { to.entries.emplace_back(ranks_[s], v); });
            std::sort(to.entries.begin() + static_cast<std::ptrdiff_t>(begin), to.entries.end());
            to.row_ends.push_back(to.entries.size());
        }
        signals_.work(to.entries.size() + to.listed.size() + 2 * n_);
        return true;
    }

    // Whether `now` is `old` with the records of some sums moved to `shift` earlier and those of the others the same. The records that
    // move must all be before those that stay, so that no step sees them in another order later. `stay` becomes the first that stays.
    static bool moved(const State& old, const State& now, int64_t shift, int64_t& stay) {
        if (old.added != now.added || old.sums.size() != now.sums.size() || old.ends != now.ends || old.row_ends != now.row_ends
            || old.entries != now.entries) {
            return false;
        }
        stay = std::numeric_limits<int64_t>::max();
        int64_t last = -1;
        size_t begin = 0;
        for (size_t j = 0; j < old.sums.size(); ++j) {
            if (old.sums[j].second != now.sums[j].second) return false;
            const int64_t by = old.sums[j].first - now.sums[j].first;
            if (by != 0 && by != shift) return false;
            for (size_t t = begin; t < old.ends[j]; ++t) {
                if (old.listed[t].first - now.listed[t].first != by || old.listed[t].second != now.listed[t].second) return false;
                if (by) {
                    last = std::max<int64_t>(last, old.listed[t].first);
                } else {
                    stay = std::min<int64_t>(stay, old.listed[t].first);
                }
            }
            begin = old.ends[j];
        }
        return last < stay;
    }

    // Between two rounds, with `records` records left. If the search is in the state that it had some rounds ago, but for the numbers of
    // records, then each such period gives the same relations with other numbers. It writes them, for as many periods as fit in the
    // stretch before a limit could end the search, and returns the number of gates that are left.
    SDIM_SELDOM size_t skip_rounds(const GateList& gates, int64_t& records) {
        constexpr size_t kMostLooks = 64;
        const GateRounds now = rounds_[round_];
        size_t left = boundary_;
        // Another number of sums is another state. Then it is only read to be kept, after 1, 2, 4 .. rounds, which finds every period.
        clean();
        const bool like = has_state_ && old_.sums.size() == order_.size() && old_.added == added_, keep = !has_state_ || ++age_ == wait_;
        const bool read = (like || keep) && read_state(state_, records);
        int64_t stay = 0;
        const int64_t shift = has_state_ ? old_.records - records : 0;
        if (read && like && moved(old_, state_, shift, stay)) {
            const size_t size = old_.run - run_;                     // runs of a period
            size_t times = (run_ - now.first) / size;
            const auto most = [&](size_t room, size_t used) {
                if (used) times = std::min(times, room / used);
            };
            const size_t terms = state_.terms - old_.terms, clearing = state_.clearing - old_.clearing, solving = old_.solving - state_.solving;
            most(most_terms_ - state_.terms - repeated_terms_, terms);
            most(most_clearing_ - state_.clearing, clearing);
            most(state_.solving, solving);
            // The guard passes a period again if its sums grow no faster than their limit. If they do, it looks at each round.
            const int64_t reached = state_.reached - old_.reached;
            if (guarded_ && reached > each_reached_ * shift) times = 0;
            if (times && same_gates(gates, run_ - times * size, run_, size)) {
                write_periods(times, shift, stay);
                clearing_ += times * clearing;
                most_solving_ -= times * solving;
                reached_sums_ += static_cast<int64_t>(times) * reached;
                records -= static_cast<int64_t>(times) * shift;
                seen_ = records_ - records;         // a sum that becomes a row makes room by it
                if (guarded_ && seen_ >= most_records_) end_guard();
                run_ -= times * size;
                left = run_start(gates, run_);
                skipped_ += boundary_ - left;
            }
            has_state_ = false;
            looks_ = 0;
            age_ = 0;
            wait_ = 1;
        } else if (keep) {
            std::swap(old_, state_);
            wait_ = has_state_ ? 2 * wait_ : 1;
            has_state_ = read;
            age_ = 0;
        }
        if (++looks_ < kMostLooks && run_ >= now.first + now.size) {
            run_ -= now.size;
            boundary_ = run_start(gates, run_);
        } else {
            ++round_;
            next_rounds(gates);
        }
        return left;
    }

    // Keeps that the relations since old_ come `times` more, with the records before `stay` moved, and moves those of the sums.
    SDIM_SELDOM void write_periods(size_t times, int64_t shift, int64_t stay) {
        const size_t relations = done_.size() - old_.relations, terms = done_terms_.size() - old_.terms;
        periods_.push_back({old_.relations, done_.size(), times, shift, stay});
        for (size_t i = old_.relations; i < done_.size(); ++i) done_[i].stay = static_cast<int32_t>(std::min<int64_t>(stay, std::numeric_limits<int32_t>::max()));
        repeated_ += times * relations;
        repeated_terms_ += times * terms;
        const auto back = [stay](int64_t record, int64_t by) { return record < stay ? record - by : record; };
        const int64_t by = static_cast<int64_t>(times) * shift;
        for (auto& [s, lead] : order_) {
            lead = back(lead, by);
            heads_[s].lead = lead;
            sums_[s].first = first_unit(lead);
            for (Term& term : sums_[s].terms) term.first = back(term.first, by);
        }
    }

    // A list of records becomes a row once that takes at most this many units for each record.
    static constexpr size_t kDense = 64;
    // Open sums with more entries each than this, on average, become full rows when they clear each other. See fills_up.
    static constexpr size_t kFull = 16, kSure = 32;
    // What the probe needs of a sum.
    struct Head {
        int64_t lead = 0;
        bool used = false, dirty = false;       // dirty: a fill has mixed it with another sum
    };
    struct Sum {
        std::vector<Term> terms;
        // A long sum has a row of factors instead. It begins with unit `first` of a row with an entry for every record, the
        // last one of the circuit first, which is that of its leading record.
        std::vector<Unit> row;
        size_t first = 0;
        size_t tidy = 0;                        // the number of terms when equal records were last put together
        bool dense() const { return !row.empty(); }
    };
    // An empty one in a probe, which keeps only the heads.
    Sum& sum_of(size_t s) { return counts_only_ ? none_ : sums_[s]; }
    size_t first_unit(int64_t lead) const { return static_cast<size_t>(records_ - 1 - lead) / Ring::kEntries; }

    size_t slots() const { return heads_.size(); }
    // The units of a row, which has all of them.
    Unit* row(size_t r) { return wide_ ? lists_[r].units() : rows_.data() + r * units_; }
    const Unit* row(size_t r) const { return wide_ ? lists_[r].units() : rows_.data() + r * units_; }
    // The words of a row at q = 2, for what only that q does.
    const uint64_t* bits(size_t r) const {
        if constexpr (kBits) return row(r);
        return nullptr;
    }
    bool is_list(size_t r) const { return wide_ && !lists_[r].full(); }
    // Rows are mostly 0, so each has a word that says which of up to 64 blocks of its units may have entries. f(begin, size)
    // gets the units to go through.
    template <class F>
    void over(uint64_t blocks, F&& f) const {
        if (2 * ones(blocks) * block_ >= units_) {
            f(size_t{0}, units_);
            return;
        }
        for (; blocks; blocks &= blocks - 1) {
            const size_t begin = static_cast<size_t>(std::countr_zero(blocks)) * block_;
            f(begin, std::min(block_, units_ - begin));
        }
    }
    uint64_t block_of(size_t s) const { return uint64_t{1} << (s / static_cast<size_t>(Ring::kEntries) / block_); }
    template <class F>
    void each_in(size_t r, F&& f) const {
        if (is_list(r)) {
            for (const Item one : lists_[r].items()) f(Ring::entry(one), Ring::value(one));
            return;
        }
        const Unit* own = row(r);
        over(blocks_[r], [&](size_t i, size_t size) {
            Ring::each(own + i, size, [&](size_t e, int64_t v) { f(i * Ring::kEntries + e, v); });
        });
    }
    void clear_row(size_t r) {
        if (wide_) {
            lists_[r].clear();
        } else {
            over(blocks_[r], [&](size_t i, size_t size) { std::fill_n(row(r) + i, size, Unit{}); });
        }
        blocks_[r] = 0;
    }

    // Row r of a large table with all of its units.
    void fill_row(size_t r) {
        if (is_list(r)) lists_[r].fill(units_, units_);
    }
    int64_t get(size_t r, size_t s) const {
        if (!is_list(r)) return Ring::get(row(r), s);
        const auto items = lists_[r].items();
        const auto at = std::partition_point(items.begin(), items.end(), [&](Item one) { return Ring::entry(one) < s; });
        return at != items.end() && Ring::entry(*at) == s ? Ring::value(*at) : 0;
    }
    void set(size_t r, size_t s, int64_t v) {
        if (!is_list(r)) {
            Ring::set(row(r), s, v);
            return;
        }
        const auto items = lists_[r].items();
        const auto at = std::partition_point(items.begin(), items.end(), [&](Item one) { return Ring::entry(one) < s; });
        const bool has = at != items.end() && Ring::entry(*at) == s;
        made_.assign(items.begin(), at);
        if (v) made_.push_back(Ring::item(s, v));
        made_.insert(made_.end(), at + has, items.end());
        store(r);
    }
    // Makes made_ row r of a large table.
    void store(size_t r) {
        lists_[r].take(made_);
        if (made_.size() > most_items_) fill_row(r);
    }
    int64_t scaled(int64_t v, int64_t c) const {
        if constexpr (kBits) return 1;
        return c == 1 ? v : c == q_ - 1 ? q_ - v : times(v, c);
    }
    // Row r of a large table += c times a list, which is not its own.
    void add_items(size_t r, std::span<const Item> from, int64_t c) {
        if (from.empty() || c == 0) return;
        if (!is_list(r)) {
            Unit* to = row(r);
            for (const Item one : from) {
                const size_t s = Ring::entry(one);
                Ring::set(to, s, plus(Ring::get(to, s), scaled(Ring::value(one), c)));
            }
            return;
        }
        const auto own = lists_[r].items();
        made_.resize(own.size() + from.size());
        Item* to = made_.data();
        size_t i = 0, k = 0;
        while (i < own.size() && k < from.size()) {
            const size_t s = Ring::entry(own[i]), t = Ring::entry(from[k]);
            if (s < t) {
                *to++ = own[i++];
            } else if (t < s) {
                *to++ = Ring::item(t, scaled(Ring::value(from[k++]), c));
            } else {
                const int64_t v = plus(Ring::value(own[i++]), scaled(Ring::value(from[k++]), c));
                if (v) *to++ = Ring::item(s, v);
            }
        }
        while (i < own.size()) *to++ = own[i++];
        while (k < from.size()) {
            const Item one = from[k++];
            *to++ = Ring::item(Ring::entry(one), scaled(Ring::value(one), c));
        }
        made_.resize(static_cast<size_t>(to - made_.data()));
        store(r);
    }
    // Row r += c times row k.
    void add_row(size_t r, size_t k, int64_t c) {
        if (is_list(k)) {
            add_items(r, lists_[k].items(), c);
            blocks_[r] |= blocks_[k];
            return;
        }
        if (wide_) fill_row(r);
        over(blocks_[k], [&](size_t i, size_t size) { ring_.add(row(r) + i, row(k) + i, size, c); });
        blocks_[r] |= blocks_[k];
    }
    void add_phase(size_t k, int64_t c) {
        if (is_list(k)) {
            for (const Item one : lists_[k].items()) add_phase_of(Ring::entry(one), scaled(Ring::value(one), c));
            return;
        }
        over(blocks_[k], [&](size_t i, size_t size) { ring_.add(phase_.data() + i, row(k) + i, size, c); });
    }
    void add_phase_of(size_t s, int64_t v) { Ring::set(phase_.data(), s, plus(Ring::get(phase_.data(), s), v)); }
    void swap_rows(size_t r, size_t k) {
        if (wide_) {
            lists_[r].swap(lists_[k]);
        } else {
            over(blocks_[r] | blocks_[k], [&](size_t i, size_t size) { std::swap_ranges(row(r) + i, row(r) + i + size, row(k) + i); });
        }
        std::swap(blocks_[r], blocks_[k]);
    }
    void scale_row(size_t r, int64_t c) {
        if (is_list(r)) {       // c has an inverse, so no entry becomes 0
            for (Item& one : lists_[r].items()) one = Ring::item(Ring::entry(one), scaled(Ring::value(one), c));
            return;
        }
        over(blocks_[r], [&](size_t i, size_t size) { ring_.scale(row(r) + i, size, c); });
    }
    int64_t minus(int64_t v) const { return v ? q_ - v : 0; }
    int64_t times(int64_t a, int64_t b) const { return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b) % static_cast<uint64_t>(q_)); }
    int64_t plus(int64_t a, int64_t b) const { return a + b >= q_ ? a + b - q_ : a + b; }

    void grow(size_t slots) {
        slots = (slots + 63) / 64 * 64;
        const size_t units = slots / Ring::kEntries;
        const size_t old = heads_.size();
        if (wide_ || 2 * n_ * units * sizeof(Unit) > large_) {
            if (!wide_) {
                std::vector<WideRow<Ring>> lists(2 * n_);
                for (size_t r = 0; old && r < 2 * n_; ++r) {
                    made_.clear();
                    each_in(r, [&](size_t s, int64_t v) { made_.push_back(Ring::item(s, v)); });
                    lists[r].take(made_);
                }
                lists_ = std::move(lists);
                rows_ = {};
                wide_ = true;
            } else {
                for (auto& one : lists_) {
                    if (one.full()) one.fill(units, units_);
                }
            }
            most_items_ = std::max<size_t>(units / Ring::kShare, 8);
        } else {
            std::vector<Unit> rows(2 * n_ * units);
            for (size_t r = 0; units_ && r < 2 * n_; ++r) std::copy_n(row(r), units_, rows.data() + r * units);
            rows_ = std::move(rows);
        }
        units_ = units;
        phase_.resize(units);
        block_ = std::max<size_t>(Ring::kBlock, (units + 63) / 64);
        blocks_.assign(2 * n_, 0);
        for (size_t r = 0; old && r < 2 * n_; ++r) {
            const auto note = [&](size_t s, int64_t) { blocks_[r] |= block_of(s); };
            if (is_list(r)) {
                each_in(r, note);
            } else {
                Ring::each(row(r), units_, note);
            }
        }
        heads_.resize(slots);
        if (!counts_only_) sums_.resize(slots);
        for (size_t s = slots; s-- > old;) free_.push_back(s);
    }

    // The row of a sum goes from its leading record down, so that a sum with an earlier one adds to the end of it.
    void add_record(Sum& sum, int64_t record, int64_t c) {
        const size_t entry = static_cast<size_t>(records_ - 1 - record) - sum.first * Ring::kEntries;
        if (entry / Ring::kEntries >= sum.row.size()) sum.row.resize(entry / Ring::kEntries + 1);
        Ring::set(sum.row.data(), entry, plus(Ring::get(sum.row.data(), entry), c));
    }
    void make_dense(Sum& sum) {
        sum.row.reserve(static_cast<size_t>(seen_ - 1) / Ring::kEntries + 1 - sum.first);
        sum.row.assign(1, Unit{});
        for (const auto& [record, factor] : sum.terms) add_record(sum, record, factor);
        sum.terms.clear();
    }

    void tidy(Sum& sum) {
        auto& t = sum.terms;
        if (sum.dense() || t.size() == 1) return;
        std::sort(t.begin(), t.end());
        size_t kept = 0;
        for (size_t i = 0; i < t.size();) {
            Term one = t[i++];
            while (i < t.size() && t[i].first == one.first) one.second = plus(one.second, t[i++].second);
            if (one.second) t[kept++] = one;
        }
        t.resize(kept);
        sum.tidy = kept;
    }

    // add(units) adds a multiple of the row of `from` to the units of `to` for the same records.
    template <class Add>
    void add_long(Sum& to, const Sum& from, Add&& add) {
        if (!to.dense()) make_dense(to);
        const size_t skip = from.first - to.first;
        if (skip + from.row.size() > to.row.size()) to.row.resize(skip + from.row.size());
        add(to.row.data() + skip);
    }
    void add_terms(Sum& to, const Sum& from, int64_t c) {
        if (counts_only_) return;
        if (from.dense()) {
            add_long(to, from, [&](Unit* units) { ring_.add(units, from.row.data(), from.row.size(), c); });
            return;
        }
        if (to.dense()) {
            for (const auto& [record, factor] : from.terms) add_record(to, record, times(factor, c));
            return;
        }
        for (const auto& [record, factor] : from.terms) to.terms.emplace_back(record, times(factor, c));
        shorten(to);
    }
    // Puts equal records of a list together once it has grown to twice its size, and makes a row of a long one.
    void shorten(Sum& sum) {
        if (sum.terms.size() <= 2 * sum.tidy + 64) return;
        tidy(sum);
        if (kDense * sum.terms.size() >= static_cast<size_t>(seen_) / Ring::kEntries) make_dense(sum);
    }

    // The sum is a relation. Its column must be 0 already.
    void finish(size_t s) {
        if (counts_only_) {
            Ring::set(phase_.data(), s, 0);
            release(s);
            return;
        }
        Sum& sum = sums_[s];
        if (sum.dense()) {
            Ring::each(sum.row.data(), sum.row.size(), [&](size_t e, int64_t v) {
                sum.terms.emplace_back(records_ - 1 - static_cast<int64_t>(sum.first * Ring::kEntries + e), v);
            });
            std::reverse(sum.terms.begin(), sum.terms.end());
            sum.row.clear();
        }
        tidy(sum);
        const int64_t c = sum.terms.back().second;
        int64_t constant = Ring::get(phase_.data(), s);
        Ring::set(phase_.data(), s, 0);
        if (c != 1) {
            const int64_t back = inverse(c, q_);
            for (Term& t : sum.terms) t.second = times(t.second, back);
            constant = times(constant, back);
        }
        done_.push_back({static_cast<int32_t>(heads_[s].lead), static_cast<uint32_t>(constant), done_terms_.size(), static_cast<uint32_t>(sum.terms.size())});
        done_terms_.insert(done_terms_.end(), sum.terms.begin(), sum.terms.end());
        release(s);
    }

    void release(size_t s) {
        heads_[s].used = false;
        if (!counts_only_) {
            Sum& sum = sums_[s];
            sum.terms.clear();      // the next sum of the slot takes its room
            sum.row.clear();
            if (sum.terms.capacity() > 256) sum.terms = {};
            if (sum.row.capacity() * sizeof(Unit) > 4096) sum.row = {};
        }
        free_.push_back(s);
        --live_;
    }

    // Adds multiples of one row to many rows. At a small q it keeps each multiple that it needs, so that a row takes an
    // addition only.
    class Multiples {
    public:
        // For about `uses` rows.
        void start(const Unit* from, size_t units, size_t uses, int64_t q) {
            from_ = from;
            units_ = units;
            keep_ = kKeeps && uses > 2 * static_cast<size_t>(q);
            if (!keep_) return;
            made_.assign(static_cast<size_t>(q), false);
            if (kept_.size() < static_cast<size_t>(q) * units) kept_.resize(static_cast<size_t>(q) * units);
        }
        void add(const Ring& ring, Unit* to, size_t begin, size_t size, int64_t c) {
            if constexpr (kKeeps) {
                if (keep_ && c != 1) {
                    Unit* own = kept_.data() + static_cast<size_t>(c) * units_;
                    if (!made_[static_cast<size_t>(c)]) {
                        ring.multiple(own, from_, units_, c);
                        made_[static_cast<size_t>(c)] = true;
                    }
                    ring.add(to, own + begin, size, 1);
                    return;
                }
            }
            ring.add(to, from_ + begin, size, c);
        }

    private:
        static constexpr bool kKeeps = Ring::kEntries == 1;
        const Unit* from_ = nullptr;
        size_t units_ = 0;
        bool keep_ = false;
        std::vector<bool> made_;
        std::vector<Unit> kept_;
    };

    // Uses up one sum so that no sum has the entries of `r`, a row of the frame that takes a fill.
    void clear_fill(size_t r) {
        sync_row(r);
        hit_.clear();
        each_in(r, [&](size_t s, int64_t v) { hit_.emplace_back(s, v); });
        if (hit_.empty()) return;
        size_t at = 0;
        for (size_t i = 1; i < hit_.size(); ++i) {
            if (heads_[hit_[i].first].lead < heads_[hit_[at].first].lead) at = i;
        }
        const auto [p, v] = hit_[at];
        signals_.work(hit_.size() * std::max(sum_of(p).row.size(), sum_of(p).terms.size()));
        const int64_t back = q_ == 2 ? 1 : inverse(v, q_);
        if (!kBits && (waiting_ || (live_ >= kFewSums && 4 * hit_.size() > live_))) {
            clear_later(r, p, back);
            return;
        }
        if (wide_ && hit_.size() <= most_items_) {
            clear_few(p, back);
            return;
        }
        mask_.assign(units_, Unit{});
        uint64_t others = 0;
        const Sum& used = sum_of(p);
        multiples_.start(used.row.data(), used.row.size(), used.dense() ? hit_.size() : 0, q_);
        for (const auto& [s, c] : hit_) {
            if (s == p) continue;
            const int64_t f = times(minus(c), back);
            Ring::set(mask_.data(), s, f);
            others |= block_of(s);
            if (used.dense()) {
                add_long(sums_[s], used, [&](Unit* to) { multiples_.add(ring_, to, 0, used.row.size(), f); });
            } else {
                add_terms(sum_of(s), used, f);
            }
            heads_[s].dirty = true;
        }
        [[maybe_unused]] const Unit* mask = mask_.data();
        // The rows with an entry of p, in order.
        const size_t reached = find_reached(p);
        clearing_ += (hit_.size() - 1) * reached;
        multiples_.start(mask_.data(), units_, reached, q_);
        const auto add_mask = [&](Unit* to, int64_t c) {
            over(others, [&](size_t i, size_t size) { multiples_.add(ring_, to + i, i, size, c); });
        };
        const int64_t own = Ring::get(phase_.data(), p);
        if (own) add_mask(phase_.data(), own);
        Ring::set(phase_.data(), p, 0);
        signals_.work(reached * units_ + n_);
        const auto other = [&](size_t k) { return k < n_ ? k + n_ : k - n_; };
        for (size_t t = 0; wide_ && t < reached; ++t) {
            fill_row(reached_[t]);
            if (kBits) fill_row(other(reached_[t]));
        }
        if constexpr (kBits) {
            const bool counts = others && !counts_only_;
            if (counts) count_.assign(2 * units_, 0);
            uint64_t* count = count_.data();
            // Z reads the X part. A qudit with both comes up twice, and the first time does all of it.
            for (size_t t = 0; counts && t < reached; ++t) {
                const size_t k = reached_[t], a = k < n_ ? k : k - n_;
                const bool both = Ring::get(row(other(k)), p);
                if (both && k >= n_) continue;
                uint64_t *zs = row(a), *xs = row(n_ + a);
                const auto step = ring_.step(both || k >= n_, both || k < n_);
                over(others, [&](size_t i, size_t size) { step(xs + i, zs + i, count + i, count + units_ + i, mask + i, size); });
            }
            over(counts ? others : 0, [&](size_t i, size_t size) {
                for (size_t u = i; u < i + size; ++u) phase_[u] ^= count[units_ + u] & mask[u];
            });
        }
        for (size_t t = 0; t < reached; ++t) {
            const size_t k = reached_[t];
            if ((!kBits || counts_only_) && others) add_mask(row(k), Ring::get(row(k), p));
            blocks_[k] |= others;
            Ring::set(row(k), p, 0);
        }
        release(p);
    }

    // At odd q the fills of measurements in a row wait for each other, if they reach many sums. Up to kPanel of them then
    // change the table and the long sums at once. Fill j adds column(j)[k] times mask(j) to row k, and mask(j)[s] times the
    // sum late_[j] to sum s. Until then only the rows and sums that the next measurement reads are brought up to date. The
    // phases and the short sums don't wait. At q = 2 the phases of a product need the rows at each step.
    Unit* late_mask(size_t j) { return masks_.data() + j * units_; }
    Unit* late_column(size_t j) { return late_columns_.data() + j * column_units_; }

    // Row k as it is after the fills that wait.
    void sync_row(size_t k) {
        for (size_t j = 0; j < waiting_; ++j) {
            const int64_t c = Ring::get(late_column(j), k);
            if (!c) continue;
            if (wide_) fill_row(k);
            ring_.add(row(k), late_mask(j), units_, c);
            Ring::set(late_column(j), k, 0);
            blocks_[k] |= spans_[j];
        }
    }
    void sync_sum(size_t s) {
        for (size_t j = 0; j < waiting_; ++j) {
            const int64_t c = Ring::get(late_mask(j), s);
            if (c && late_[j].dense()) add_terms(sum_of(s), late_[j], c);
        }
    }
    // The rest of clear_fill for row r, which is up to date, with sum p used up.
    void clear_later(size_t r, size_t p, int64_t back) {
        const size_t j = waiting_;
        if (j == 0) {
            column_units_ = (2 * n_ + Ring::kEntries - 1) / Ring::kEntries;
            masks_.resize(kPanel * units_);
            late_columns_.resize(kPanel * column_units_);
        }
        signals_.work(2 * n_ + kPanel * units_);
        sync_sum(p);
        Unit* column = late_column(j);
        std::fill_n(column, column_units_, Unit{});
        for (size_t k = 0; k < 2 * n_; ++k) {
            if (!(blocks_[k] & block_of(p))) continue;
            const int64_t v = get(k, p);
            Ring::set(column, k, v);
            if (!wide_ || v) set(k, p, 0);      // no branch on v for most tables
        }
        for (size_t i = 0; i < j; ++i) {
            const int64_t c = Ring::get(late_mask(i), p);
            if (!c) continue;
            ring_.add(column, late_column(i), column_units_, c);
            Ring::set(late_mask(i), p, 0);
        }
        size_t reached = 0;
        Ring::each(column, column_units_, [&](size_t, int64_t) { ++reached; });
        clearing_ += (hit_.size() - 1) * reached;
        Ring::set(column, r, 0);

        // The mask is row r without p, times a number.
        Unit* mask = late_mask(j);
        std::fill_n(mask, units_, Unit{});
        if (is_list(r)) {
            for (const auto& [s, c] : hit_) Ring::set(mask, s, c);
        } else {
            std::copy_n(row(r), units_, mask);
        }
        Ring::set(mask, p, 0);
        if (back != q_ - 1) ring_.scale(mask, units_, minus(back));
        spans_[j] = blocks_[r];
        clear_row(r);
        const Sum& used = sum_of(p);
        for (const auto& [s, c] : hit_) {
            if (!used.dense() && s != p) add_terms(sum_of(s), used, Ring::get(mask, s));
            heads_[s].dirty = true;
        }
        if (const int64_t own = Ring::get(phase_.data(), p)) ring_.add(phase_.data(), mask, units_, own);
        Ring::set(phase_.data(), p, 0);
        late_[j].terms.clear();
        late_[j].row.clear();
        if (used.dense()) std::swap(late_[j], sums_[p]);
        release(p);
        if (++waiting_ == kPanel) flush();
    }

    // Lets the fills that wait change the table and the sums.
    void flush() {
        if (!waiting_) return;
        const size_t count = std::exchange(waiting_, 0);
        const auto gather_rows = [&](size_t end, auto&& factor) {       // the rows with a factor, and their factors
            targets_.clear();
            factors_.clear();
            const size_t taken = sources_.size();
            for (size_t k = 0; k < end; ++k) {
                factors_.resize((targets_.size() + 1) * taken);
                uint32_t any = 0;
                for (size_t t = 0; t < taken; ++t) {
                    any |= factors_[targets_.size() * taken + t] = static_cast<uint32_t>(factor(k, t));
                }
                if (any) targets_.push_back(k);
            }
        };
        sources_.clear();
        uint64_t blocks = 0;
        for (size_t j = 0; j < count; ++j) {
            sources_.push_back(late_mask(j));
            blocks |= spans_[j];
        }
        gather_rows(2 * n_, [&](size_t k, size_t j) { return Ring::get(late_column(j), k); });
        for (const size_t k : targets_) {
            if (wide_) fill_row(k);
            blocks_[k] |= blocks;
        }
        signals_.work(targets_.size() * count * units_ / 4);
        add_panel(targets_.size(), units_, [&](size_t i, size_t u) { return row(targets_[i]) + u; }, [](size_t) { return size_t{0}; });

        // The long sums, as rows that begin with the same record.
        size_t begin = std::numeric_limits<size_t>::max(), end = 0;
        std::array<size_t, kPanel> which;
        size_t taken = 0;
        for (size_t j = 0; j < count; ++j) {
            if (!late_[j].dense()) continue;
            which[taken++] = j;
            begin = std::min(begin, late_[j].first);
            end = std::max(end, late_[j].first + late_[j].row.size());
        }
        if (!taken) return;
        const size_t units = end - begin;
        long_.assign(taken * units, Unit{});
        sources_.clear();
        for (size_t t = 0; t < taken; ++t) {
            Sum& from = late_[which[t]];
            Unit* own = long_.data() + t * units;
            std::copy(from.row.begin(), from.row.end(), own + (from.first - begin));
            sources_.push_back(own);
            from.row.clear();
        }
        gather_rows(slots(), [&](size_t s, size_t t) { return Ring::get(late_mask(which[t]), s); });
        for (const size_t s : targets_) {
            Sum& to = sums_[s];
            if (!to.dense()) make_dense(to);
            if (to.first + to.row.size() < end) to.row.resize(end - to.first);
        }
        signals_.work(targets_.size() * taken * units / 4);
        // A sum may begin after `begin`. Those before it that it takes nothing of have the entries there.
        add_panel(targets_.size(), units, [&](size_t i, size_t u) { return sums_[targets_[i]].row.data() + (begin + u - sums_[targets_[i]].first); },
                  [&](size_t i) { return std::max(begin, sums_[targets_[i]].first) - begin; });
    }

    // The rows with an entry of p, in order, as the first entries of reached_.
    size_t find_reached(size_t p) {
        // Few rows have an entry in its block, so a first pass over the words of all rows leaves out the others.
        const uint64_t in = block_of(p);
        const size_t rows = 2 * n_;
        near_.assign((rows + 7) / 8, 0);
        near_rows_(reinterpret_cast<uint8_t*>(near_.data()), blocks_.data(), rows, in);
        reached_.resize(rows + 1);
        size_t reached = 0;
        const Unit* const column = wide_ ? nullptr : rows_.data() + p / Ring::kEntries;
        for (size_t i = 0; i < near_.size(); ++i) {
            for (uint64_t left = near_[i]; left; left &= left - 1) {
                const auto byte = static_cast<size_t>(std::countr_zero(left)) / 8;
                const size_t k = 8 * i + (std::endian::native == std::endian::little ? byte : 7 - byte);
                reached_[reached] = k;
                reached += (column ? Ring::get(column + k * units_, p % Ring::kEntries) : get(k, p)) != 0;
            }
        }
        return reached;
    }

    // The rest of clear_fill in a large table, for a fill that reaches few sums, those of hit_. It uses up sum p.
    void clear_few(size_t p, int64_t back) {
        others_.clear();
        uint64_t blocks = 0;
        for (const auto& [s, c] : hit_) {
            if (s == p) continue;
            const int64_t f = times(minus(c), back);
            others_.push_back(Ring::item(s, f));
            blocks |= block_of(s);
            add_terms(sum_of(s), sum_of(p), f);
            heads_[s].dirty = true;
        }
        const int64_t own = Ring::get(phase_.data(), p);
        for (const Item one : others_) {
            if (own) add_phase_of(Ring::entry(one), times(Ring::value(one), own));
        }
        Ring::set(phase_.data(), p, 0);
        const size_t reached = find_reached(p);
        clearing_ += others_.size() * reached;
        signals_.work(reached * others_.size() + n_);
        if (kBits && !counts_only_) {
            // As in clear_fill, with a counter for each of the other sums.
            powers_.assign(others_.size(), 0);
            for (size_t t = 0; !others_.empty() && t < reached; ++t) {
                const size_t k = reached_[t], a = k < n_ ? k : k - n_;
                const bool both = get(k < n_ ? k + n_ : k - n_, p);
                if (both && k >= n_) continue;
                const bool x1 = both || k >= n_, z1 = both || k < n_;
                pick(n_ + a, 1);
                pick(a, 2);
                for (size_t i = 0; i < others_.size(); ++i) {
                    const bool x2 = powers_[i] & 1, z2 = powers_[i] & 2;
                    const bool more = x1 ? (z1 ? z2 && !x2 : z2 && x2) : x2 && !z2;
                    const bool less = x1 ? (z1 ? x2 && !z2 : z2 && !x2) : x2 && z2;
                    powers_[i] = static_cast<uint8_t>((powers_[i] & ~3) + 4 * more - 4 * less);
                }
            }
            for (size_t i = 0; i < others_.size(); ++i) add_phase_of(Ring::entry(others_[i]), powers_[i] >> 3 & 1);
        }
        for (size_t t = 0; t < reached; ++t) {
            const size_t k = reached_[t];
            add_items(k, others_, get(k, p));
            blocks_[k] |= blocks;
            set(k, p, 0);
        }
        release(p);
    }
    // Sets this bit of powers_ for each of others_ that row r has.
    void pick(size_t r, uint8_t bit) {
        if (!is_list(r)) {
            for (size_t i = 0; i < others_.size(); ++i) {
                if (Ring::get(row(r), Ring::entry(others_[i]))) powers_[i] |= bit;
            }
            return;
        }
        size_t i = 0;
        for (const Item one : lists_[r].items()) {
            while (i < others_.size() && Ring::entry(others_[i]) < Ring::entry(one)) ++i;
            if (i == others_.size()) return;
            if (Ring::entry(others_[i]) == Ring::entry(one)) powers_[i] |= bit;
        }
    }

    // The rows that reach each sum, one sum after the other. starts_ has their numbers, each one place later.
    void list_columns(size_t entries) {
        for (size_t s = 0; s < slots(); ++s) starts_[s + 1] += starts_[s];
        columns_.resize(entries);
        for (size_t r = 0; r < 2 * n_; ++r) {
            each_in(r, [&](size_t s, int64_t) { columns_[starts_[s]++] = r; });
        }
        for (size_t s = slots(); s > 0; --s) starts_[s] = starts_[s - 1];
        starts_[0] = 0;
    }

    // Keeps the products of all sums, as n bits of X and n of Z for each slot, or as lists of the qudits with a part if those
    // take less room, as in a code.
    void gather(bool lists = false) {
        span_ = (n_ + 63) / 64;
        made_bits_.assign(2 * span_, 0);
        listed_ = lists;
        if (lists) return;          // of leave_bound()
        size_t entries = 0;
        starts_.assign(slots() + 1, 0);
        for (size_t r = 0; r < 2 * n_; ++r) {
            each_in(r, [&](size_t s, int64_t) {
                ++starts_[s + 1];
                ++entries;
            });
        }
        listed_ = entries < 2 * span_ * slots();
        if (listed_) return list_columns(entries);
        columns_.assign(2 * span_ * slots(), 0);
        for (size_t r = 0; r < 2 * n_; ++r) {
            const size_t at = place_of(r);
            each_in(r, [&](size_t s, int64_t) { columns_[2 * span_ * s + at] |= uint64_t{1} << (r % n_ % 64); });
        }
    }
    // The word of row r in a product. A row of the X parts is a Z, and one of the Z parts an X.
    size_t place_of(size_t r) const { return (r < n_ ? span_ : 0) + r % n_ / 64; }

    // The numbers of the rows that reach sum s, first those of the X parts.
    std::span<const uint64_t> list_of(size_t s) const { return {columns_.data() + starts_[s], starts_[s + 1] - starts_[s]}; }

    // Multiplies the kept product of `other`, with its phase, into made_bits_ and `power`, a product and its power of i.
    void multiply(int& power, size_t other) {
        int more = 0, less = 0;
        const auto word = [&](size_t i, uint64_t x2, uint64_t z2) {
            const uint64_t x1 = made_bits_[i], z1 = made_bits_[span_ + i];
            more += std::popcount((x1 & z1 & z2 & ~x2) | (x1 & ~z1 & z2 & x2) | (~x1 & z1 & x2 & ~z2));
            less += std::popcount((x1 & z1 & x2 & ~z2) | (x1 & ~z1 & z2 & ~x2) | (~x1 & z1 & x2 & z2));
            made_bits_[i] ^= x2;
            made_bits_[span_ + i] ^= z2;
        };
        if (listed_) {
            // For one qudit: the power of i by x1, z1, x2 and z2, as word() counts it.
            static constexpr std::array<int8_t, 16> kPower = [] {
                std::array<int8_t, 16> made{};
                for (int v = 0; v < 16; ++v) {
                    const bool x1 = v & 1, z1 = v & 2, x2 = v & 4, z2 = v & 8;
                    const bool up = (x1 && z1 && z2 && !x2) || (x1 && !z1 && z2 && x2) || (!x1 && z1 && x2 && !z2);
                    const bool down = (x1 && z1 && x2 && !z2) || (x1 && !z1 && z2 && !x2) || (!x1 && z1 && x2 && z2);
                    made[static_cast<size_t>(v)] = static_cast<int8_t>(up - down);
                }
                return made;
            }();
            const auto rows = list_of(other);
            const size_t middle = static_cast<size_t>(std::lower_bound(rows.begin(), rows.end(), n_) - rows.begin());
            for (size_t i = 0, k = middle; i < middle || k < rows.size();) {     // qudit by qudit
                const size_t z = i < middle ? rows[i] : n_, x = k < rows.size() ? rows[k] - n_ : n_, a = std::min(x, z);
                const uint64_t x2 = x == a, z2 = z == a;
                uint64_t &xs = made_bits_[a / 64], &zs = made_bits_[span_ + a / 64];
                more += kPower[(xs >> (a % 64) & 1) | (zs >> (a % 64) & 1) << 1 | x2 << 2 | z2 << 3];
                xs ^= x2 << (a % 64);
                zs ^= z2 << (a % 64);
                i += z == a;
                k += x == a;
            }
        } else {
            const uint64_t* own = columns_.data() + 2 * span_ * other;
            for (size_t i = 0; i < span_; ++i) word(i, own[i], own[span_ + i]);
        }
        power += more - less + 2 * static_cast<int>(Ring::get(phase_.data(), other));
    }

    // Adds the phases of sums (slot, factor) to that of sum s.
    void add_phases(size_t s, const std::vector<std::pair<size_t, int64_t>>& others) {
        if constexpr (kBits) {
            int power = 0;
            multiply(power, s);
            for (const auto& [k, c] : others) multiply(power, k);
            Ring::set(phase_.data(), s, power >> 1 & 1);
            // made_bits_ is 0 between the calls.
            if (listed_) {
                for (const uint64_t r : list_of(s)) made_bits_[place_of(r)] = 0;
                for (const auto& [k, c] : others) {
                    for (const uint64_t r : list_of(k)) made_bits_[place_of(r)] = 0;
                }
            } else {
                std::fill(made_bits_.begin(), made_bits_.end(), 0);
            }
        } else {
            int64_t sum = Ring::get(phase_.data(), s);
            for (const auto& [k, c] : others) sum = plus(sum, times(c, Ring::get(phase_.data(), k)));
            Ring::set(phase_.data(), s, sum);
        }
    }

    void measure(int64_t code, size_t a, int64_t record) {
        const size_t read = code == kMX ? n_ + a : a, filled = code == kMX ? a : n_ + a;
        const size_t live = live_;
        clear_fill(filled);
        const bool used_up = live_ < live;
        if (code == kReset) {
            sync_row(read);
            clear_row(read);
        } else {
            // The measured part is the record from here on.
            sync_row(read);
            hit_.clear();
            each_in(read, [&](size_t s, int64_t v) { hit_.emplace_back(s, v); });
            if (!used_up) reached_sums_ += static_cast<int64_t>(hit_.size());
            clear_row(read);
            for (const auto& [s, v] : hit_) {
                if (counts_only_) {
                } else if (Sum& sum = sums_[s]; sum.dense()) {
                    add_record(sum, record, minus(v));
                } else {
                    sum.terms.emplace_back(record, minus(v));
                    shorten(sum);
                }
                // A sum with one part, made since the last gate, is a relation now. No fill that waits has reached it.
                if (code == kM && fresh_[a] == s) finish(s);
            }
        }
        if (free_.empty()) {
            flush();
            grow(2 * slots());
        }
        const size_t s = free_.back();
        free_.pop_back();
        heads_[s] = {record, true, false};
        if (!counts_only_) {
            Sum& sum = sums_[s];
            sum.first = first_unit(record);
            sum.tidy = 1;
            if (sum.terms.capacity() == 0) sum.terms.reserve(4);        // most get a few
            sum.terms.assign(1, Term(record, 1));
        }
        order_.emplace_back(s, record);
        ++live_;
        ++added_;
        set(read, s, 1);
        blocks_[read] |= block_of(s);
        // A fill on the X part could mix the sum with others, so M_X leaves no mark.
        fresh_[a] = code == kMX ? kNone : s;
        touched_.push_back(a);
    }

    // The change of the phases by a gate at q = 2 in a large table, where the rows of the gate are lists.
    void list_phases(int64_t code, size_t a, size_t b) {
        const size_t za = n_ + a, zb = n_ + b;
        // f(sum) says whether the phase of a sum in both rows changes.
        const auto both = [&](size_t r, size_t k, auto&& f) {
            if (!(blocks_[r] & blocks_[k])) return;
            const auto one = lists_[r].items(), two = lists_[k].items();
            for (size_t i = 0, j = 0; i < one.size() && j < two.size();) {
                const size_t s = Ring::entry(one[i]), t = Ring::entry(two[j]);
                if (s == t && f(s)) add_phase_of(s, 1);
                i += s <= t;
                j += t <= s;
            }
        };
        switch (code) {
            case kH:
            case kHInv:
            case kPInv: both(a, za, [](size_t) { return true; }); break;
            case kP:
                for (const Item one : lists_[za].items()) {
                    if (!get(a, Ring::entry(one))) add_phase_of(Ring::entry(one), 1);
                }
                break;
            case kCnot:
            case kCnotInv: both(za, b, [&](size_t s) { return get(zb, s) == get(a, s); }); break;
            case kCz:
            case kCzInv: both(za, zb, [&](size_t s) { return get(a, s) != get(b, s); }); break;
            default: break;
        }
    }

    void gate(int64_t code, int64_t a_, int64_t b_, const int64_t* factors) {
        const size_t a = static_cast<size_t>(a_), b = static_cast<size_t>(b_), za = n_ + a, zb = n_ + b;
        const bool pair = code >= kCnot && code <= kSwap;
        if constexpr (kBits) {
            if (!wide_) {
                const GatePair one{static_cast<uint32_t>(a), static_cast<uint32_t>(pair ? b : a)};
                signals_.work(units_);
                ring_.gates()(code, &one, 0, 1, phase_.data(), rows_.data(), blocks_.data(), block_, n_, units_);
                return;
            }
        }
        bool lists = wide_;
        if (kBits && wide_) {
            lists = is_list(a) && is_list(za) && (!pair || (is_list(b) && is_list(zb)));
            if (lists) {
                list_phases(code, a, b);
            } else {
                for (const size_t r : {a, za, pair ? b : a, pair ? zb : za}) fill_row(r);
            }
        }
        signals_.work(lists ? 16 : units_);
        const int64_t less = q_ - 1, half = (q_ + 1) / 2;
        Unit* f = phase_.data();
        // At q = 2 the phase of a sum also changes with the product of some rows, by f[i] ^= change(i).
        const auto flip = [&](uint64_t blocks, auto&& change) {
            if constexpr (kBits) {
                if (lists) return;      // list_phases did it
                over(blocks, [&](size_t i, size_t size) {
                    for (size_t u = i; u < i + size; ++u) f[u] ^= change(u);
                });
            }
        };
        // Z reads the X part of the frame, and X the Z part.
        const bool two = pair;
        const uint64_t *xa = bits(za), *pa = bits(a), *xb = bits(two ? zb : za), *pb = bits(two ? b : a);
        if constexpr (kBits) {
            const uint64_t blocks = blocks_[a] | blocks_[za] | (two ? blocks_[b] | blocks_[zb] : 0);
            if (!lists && (units_ <= 8 || 2 * ones(blocks) * block_ >= units_)) {
                const size_t c = two ? b : a, zc = n_ + c;
                ring_.gate(code, f, row(a), row(za), row(c), row(zc), units_);
                Bits::gate_blocks(code, blocks_[a], blocks_[za], blocks_[c], blocks_[zc]);
                return;
            }
        }
        switch (code) {
            case kX: add_phase(a, 1); break;
            case kXInv: add_phase(a, less); break;
            case kZ: add_phase(za, 1); break;
            case kZInv: add_phase(za, less); break;
            case kH:            // x takes -z, and z takes x
            case kHInv:
                flip(blocks_[a] & blocks_[za], [&](size_t u) { return xa[u] & pa[u]; });
                swap_rows(a, za);
                if (q_ > 2) scale_row(code == kH ? za : a, less);
                break;
            case kP:
                if (kBits) {
                    flip(blocks_[za], [&](size_t u) { return xa[u] & ~pa[u]; });
                } else {
                    add_phase(za, q_ - half);
                }
                add_row(a, za, 1);
                break;
            case kPInv:
                if (kBits) {
                    flip(blocks_[a] & blocks_[za], [&](size_t u) { return xa[u] & pa[u]; });
                } else {
                    add_phase(za, half);
                }
                add_row(a, za, less);
                break;
            case kCnot:
            case kCnotInv:
                flip(blocks_[za] & blocks_[b], [&](size_t u) { return xa[u] & pb[u] & ~(xb[u] ^ pa[u]); });
                add_row(a, b, code == kCnot ? 1 : less);
                add_row(zb, za, code == kCnot ? less : 1);
                break;
            case kCz:
            case kCzInv:
                flip(blocks_[za] & blocks_[zb], [&](size_t u) { return xa[u] & xb[u] & (pa[u] ^ pb[u]); });
                add_row(a, zb, code == kCz ? 1 : less);
                add_row(b, za, code == kCz ? 1 : less);
                break;
            case kSwap:
                swap_rows(a, b);
                swap_rows(za, zb);
                break;
            case kMul:
                scale_row(a, factors[2 * b]);
                scale_row(za, factors[2 * b + 1]);
                break;
            default: break;
        }
    }

    // Takes the sums that are gone out of order_, which has the last leading record first.
    void clean() {
        std::erase_if(order_, [&](const auto& one) { return !heads_[one.first].used || heads_[one.first].lead != one.second; });
    }

    // Finishes the sums that nothing reaches, and those that the same parts reach as an earlier sum.
    void settle() {
        added_ = 0;
        signals_.work(4 * n_ * units_);
        clean();
        hash_.assign(slots(), {});
        for (size_t r = 0; r < 2 * n_; ++r) {
            if constexpr (kBits) {
                const Hash key = keys_[r];
                each_in(r, [&](size_t s, int64_t) { hash_[s].add(key); });
            } else {
                each_in(r, [&](size_t s, int64_t v) {
                    hash_[s].add(static_cast<uint64_t>(r) << 32 | static_cast<uint64_t>(v));
                });
            }
        }
        // Of equal sums, each minus the one with the leading record before its own. The table has the last one seen.
        const size_t room = std::bit_ceil(2 * order_.size() + 2);
        table_.assign(room, kNone);
        mask_.assign(units_, Unit{});
        bool any = false, dirty = false;
        ready_.clear();
        for (const auto& [s, lead] : order_) {
            if (hash_[s].zero()) {
                ready_.push_back(s);
                continue;
            }
            size_t at = hash_[s].a & (room - 1);
            while (table_[at] != kNone && !(hash_[table_[at]] == hash_[s])) at = (at + 1) & (room - 1);
            const size_t t = std::exchange(table_[at], s);
            if (t == kNone) continue;
            add_terms(sum_of(t), sum_of(s), q_ - 1);
            if (final_ || !kBits) {
                add_phases(t, {{s, q_ - 1}});
            } else {        // equal products have no more factors
                Ring::set(phase_.data(), t, Ring::get(phase_.data(), t) ^ Ring::get(phase_.data(), s));
            }
            Ring::set(mask_.data(), t, 1);
            any = true;
            ready_.push_back(t);
        }
        // Of the sums that stay.
        for (const auto& [s, lead] : order_) dirty = dirty || (heads_[s].dirty && !Ring::get(mask_.data(), s) && !hash_[s].zero());
        if (any) drop_columns();
        for (const size_t s : ready_) {
            if (too_long()) return;
            finish(s);
        }
        if (dirty) solve(0, 2 * n_);
    }

    // Sets the columns of mask_ to 0.
    void drop_columns() {
        for (size_t r = 0; r < 2 * n_; ++r) {
            if (is_list(r)) {
                made_.clear();
                uint64_t left = 0;
                for (const Item one : lists_[r].items()) {
                    if (Ring::get(mask_.data(), Ring::entry(one))) continue;
                    made_.push_back(one);
                    left |= block_of(Ring::entry(one));
                }
                if (made_.size() != lists_[r].items().size()) lists_[r].take(made_);
                blocks_[r] = left;
                continue;
            }
            // The blocks that are 0 now leave the word of the row too.
            uint64_t left = 0;
            for (uint64_t blocks = blocks_[r]; blocks; blocks &= blocks - 1) {
                const size_t begin = static_cast<size_t>(std::countr_zero(blocks)) * block_;
                bool any = false;
                for (size_t i = begin; i < std::min(units_, begin + block_); ++i) any |= Ring::erase(row(r)[i], mask_[i]);
                if (any) left |= blocks & -blocks;
            }
            blocks_[r] = left;
            if (!wide_) continue;
            // Half as many as make a row full, so that it does not change at each call.
            made_.clear();
            each_in(r, [&](size_t s, int64_t v) {
                if (made_.size() <= most_items_ / 2) made_.push_back(Ring::item(s, v));
            });
            if (made_.size() <= most_items_ / 2) lists_[r].take(made_);
        }
    }

    // Row i += the sum of factors_[i * count + t] times row sources_[t], for i < rows and all `count` sources. to(i, u) is unit u
    // of row i, for u from skip(i) on. Before that the sum is 0.
    template <class To, class Skip>
    void add_panel(size_t rows, size_t units, To&& to, Skip&& skip) {
        const size_t count = sources_.size();
        // The rows are 0 before unit `begin`.
        size_t begin = units;
        for (const Unit* from : sources_) {
            for (size_t u = 0; u < begin; ++u) Ring::each(from + u, 1, [&](size_t, int64_t) { begin = u; });
        }
        const size_t some = static_cast<size_t>(std::count_if(factors_.begin(), factors_.begin() + static_cast<std::ptrdiff_t>(rows * count),
                                                              [](uint32_t c) { return c != 0; }));
        size_t group = Ring::group(q_), sums = 1;
        for (size_t t = 0; t < group; ++t) sums *= static_cast<size_t>(q_);
        const size_t tile = std::max<size_t>(1024 / sizeof(Unit), 1);
        if (8 * some < rows * count || (group && rows < 2 * sums)) {
            for (size_t i = 0; i < rows; ++i) {
                const size_t own = std::max(begin, skip(i));
                for (size_t t = 0; own < units && t < count; ++t) {
                    if (const uint32_t c = factors_[i * count + t]) ring_.add(to(i, own), sources_[t] + own, units - own, c);
                }
            }
            return;
        }
        if (group == 0) {
            if constexpr (Ring::kEntries == 1) {
                std::vector<const Unit*> from(count);
                for (; begin < units; begin += tile) {
                    const size_t end = std::min(begin + tile, units);
                    for (size_t i = 0; i < rows; ++i) {
                        const size_t own = std::max(begin, skip(i));
                        if (own >= end) continue;
                        for (size_t t = 0; t < count; ++t) from[t] = sources_[t] + own;
                        ring_.mix(to(i, own), from.data(), factors_.data() + i * count, count, end - own);
                    }
                }
            }
            return;
        }
        // A table for every `group` sources with each sum of their multiples. The factors become the number of the sum.
        const size_t groups = (count + group - 1) / group;
        for (size_t i = 0; i < rows; ++i) {
            for (size_t g = 0; g < groups; ++g) {
                uint32_t number = 0;
                for (size_t t = std::min(count, (g + 1) * group); t-- > g * group;) {
                    number = number * static_cast<uint32_t>(q_) + factors_[i * count + t];
                }
                factors_[i * groups + g] = number;
            }
        }
        combined_.resize(groups * sums * tile);
        std::vector<const Unit*> from(groups);
        for (; begin < units; begin += tile) {
            const size_t size = std::min(tile, units - begin);
            for (size_t g = 0; g < groups; ++g) {
                Unit* own = combined_.data() + g * sums * tile;
                std::fill_n(own, size, Unit{});
                size_t step = 1;
                for (size_t t = g * group; t < std::min(count, (g + 1) * group); ++t, step *= static_cast<size_t>(q_)) {
                    for (size_t k = step; k < step * static_cast<size_t>(q_); ++k) {
                        std::copy_n(own + (k - step) * tile, size, own + k * tile);
                        ring_.add(own + k * tile, sources_[t] + begin, size, 1);
                    }
                }
            }
            for (size_t i = 0; i < rows; ++i) {
                const size_t late = std::max(begin, skip(i)) - begin;
                if (late >= size) continue;
                size_t taken = 0;
                for (size_t g = 0; g < groups; ++g) {
                    if (const uint32_t number = factors_[i * groups + g]) from[taken++] = combined_.data() + (g * sums + number) * tile + late;
                }
                if (taken) ring_.sum(to(i, begin + late), from.data(), taken, size - late);
            }
        }
    }

    // Whether the last step would leave too many terms, for m open sums whose rows are in `work`, `left` units each. If the sums
    // have entries at `reached` places only, at least m - reached of them are combinations of others, each of about as many
    // terms as there are places if the rows are full, and 1 - 1/q of these are not 0. Half more than the limit keeps the
    // circuits near the limit out. Rows with few entries can stay short, so they need kSure times the limit. A memory
    // experiment has no open sum here.
    bool fills_up(const std::vector<Unit>& work, size_t m, size_t left) const {
        if (m * m / 4 <= most_terms_) return false;
        std::vector<char> seen(left * Ring::kEntries, 0);
        size_t entries = 0;
        for (size_t i = 0; i < m; ++i) {
            Ring::each(work.data() + i * left, left, [&](size_t e, int64_t) {
                ++entries;
                seen[e] = 1;
            });
        }
        const auto reached = static_cast<size_t>(std::count(seen.begin(), seen.end(), 1));
        if (reached >= m) return false;
        const size_t whole = (m - reached) * reached, terms = whole - whole / static_cast<size_t>(q_);
        if (entries > kFull * m) return terms > most_terms_ + most_terms_ / 2;
        return entries > most_terms_ && terms / kSure > most_terms_;
    }

    // Takes the sums out of `order` that are in no combination that is 0: one that is the only sum in a row has the factor 0 in
    // each, so the row does not count for the others, and so on. In a memory experiment few sums are left.
    // Returns whether starts_ and columns_ have the lists that gather() would make.
    bool leave_bound(std::vector<size_t>& order) {
        std::vector<uint32_t> count(2 * n_, 0), ready;
        std::vector<size_t> joined(2 * n_, 0);              // the sums of a row that are left, by exclusive or
        size_t entries = 0;
        starts_.assign(slots() + 1, 0);
        for (size_t r = 0; r < 2 * n_; ++r) {
            each_in(r, [&](size_t s, int64_t) {
                ++count[r];
                joined[r] ^= s;
                ++starts_[s + 1];
                ++entries;
            });
            if (count[r] == 1) ready.push_back(static_cast<uint32_t>(r));
        }
        // Rows with many entries have few sums for themselves, and then the lists cost more than they save.
        if (ready.empty() || entries > 16 * (order.size() + count.size())) return false;
        list_columns(entries);
        std::vector<char> bound(slots(), 0);
        while (!ready.empty()) {
            const size_t row = ready.back();
            ready.pop_back();
            if (count[row] != 1) continue;          // its last sum has gone by another row
            const size_t s = joined[row];
            bound[s] = 1;
            for (const uint64_t r : list_of(s)) {
                joined[r] ^= s;
                if (--count[r] == 1) ready.push_back(static_cast<uint32_t>(r));
            }
        }
        std::erase_if(order, [&](size_t s) { return bound[s] != 0; });
        return entries < 2 * ((n_ + 63) / 64) * slots();      // as in gather()
    }

    // Finishes each sum that is a combination of sums with earlier leading records, by the rows begin .. end - 1.
    void solve(size_t begin, size_t end) {
        clean();
        std::vector<size_t> order;
        order.reserve(order_.size());
        for (size_t i = order_.size(); i-- > 0;) order.push_back(order_[i].first);
        size_t m = order.size();
        const size_t high = end - begin;
        const auto round = [](size_t entries) { return (entries + Ring::kEntries - 1) / Ring::kEntries; };
        const size_t left = round(high);
        const bool last = begin > 0;
        bool counted = false;       // in the limit, so that a probe leaves this out
        bool lists = false;
        if (!last) {
            const size_t work = m * m / 2 * (high + m);
            for (const size_t s : order) heads_[s].dirty = false;
            if (work > most_solving_) return;
            most_solving_ -= work;
            counted = work > 0;
            if (final_) {       // the products are those from before the X parts became 0
                std::vector<uint64_t> columns = std::move(columns_);
                std::vector<size_t> starts = std::move(starts_);
                leave_bound(order);
                columns_ = std::move(columns);
                starts_ = std::move(starts);
            } else {
                lists = leave_bound(order);
            }
            m = order.size();
        }
        if (m == 0) return;
        if (guarded_ && counted) {
            if (look_()) {
                reached_sums_ = std::numeric_limits<int64_t>::max();
                return;
            }
            end_guard();
        }
        std::vector<size_t> place(slots(), kNone);
        for (size_t i = 0; i < m; ++i) place[order[i]] = i;
        // Row i has the parts that reach sum i.
        std::vector<Unit> work(m * left);
        for (size_t r = begin; r < end; ++r) {
            each_in(r, [&](size_t s, int64_t v) {
                if (place[s] != kNone) Ring::set(work.data() + place[s] * left, r - begin, v);
            });
        }
        if (last && fills_up(work, m, left)) {
            full_ = true;
            return;
        }
        // Panels of kPanel rows. The rows of a panel clear each other, and then all of them at once the rows after it. `used`
        // has the factors of the rows of the panels before that a row took, by the number of the pivot. `mixed` has the
        // factors that make a cleared row of a panel from the rows of the panel as they came to it.
        struct Pivot {
            size_t row, column;
        };
        std::vector<Pivot> pivots;
        std::vector<size_t> solved, first;      // first: the number of the first pivot of each panel
        pivots.reserve(m);
        const size_t wide = round(m), few = round(kPanel);
        std::vector<Unit> used(m * wide), mixed(m * few);
        const auto part = [&](size_t i) { return work.data() + i * left; };
        const auto made = [&](size_t i) { return mixed.data() + i * few; };
        for (size_t from = 0; from < m; from += kPanel) {
            const size_t to = std::min(m, from + kPanel), old = pivots.size();
            first.push_back(old);
            const auto add = [&](size_t i, size_t k, int64_t c) {
                ring_.add(part(i), part(k), left, c);
                ring_.add(made(i), made(k), few, c);
            };
            signals_.work(kPanel * kPanel * left);
            for (size_t i = from; i < to; ++i) {
                Ring::set(made(i), i - from, 1);
                for (size_t t = old; t < pivots.size(); ++t) {
                    if (const int64_t v = Ring::get(part(i), pivots[t].column)) add(i, pivots[t].row, minus(v));
                }
                size_t column = high;
                int64_t value = 0;
                for (size_t u = 0; u < left && column == high; ++u) {
                    Ring::each(part(i) + u, 1, [&](size_t e, int64_t v) {
                        if (column == high) {
                            column = u * Ring::kEntries + e;
                            value = v;
                        }
                    });
                }
                if (column == high) {
                    solved.push_back(i);
                    continue;
                }
                if (value != 1) {
                    ring_.scale(part(i), left, inverse(value, q_));
                    ring_.scale(made(i), few, inverse(value, q_));
                }
                for (size_t t = old; t < pivots.size(); ++t) {
                    if (const int64_t v = Ring::get(part(pivots[t].row), column)) add(pivots[t].row, i, minus(v));
                }
                pivots.push_back({i, column});
            }
            const size_t count = pivots.size() - old;
            if (to == m || count == 0) continue;
            factors_.resize((m - to) * count);
            if constexpr (kBits) {
                // Most pivots of a panel share a few units, so each of these is read once in a row, and then the entries that are 1.
                places_.clear();
                for (size_t t = 0; t < count; ++t) {
                    const size_t column = pivots[old + t].column, unit = column / Ring::kEntries;
                    auto at = std::find_if(places_.begin(), places_.end(), [&](const Place& place) { return place.unit == unit; });
                    if (at == places_.end()) at = places_.insert(at, Place{unit, 0, {}});
                    at->mask |= Unit{1} << (column % Ring::kEntries);
                    at->pivot[column % Ring::kEntries] = static_cast<uint8_t>(t);
                }
            }
            for (size_t i = to; i < m; ++i) {
                if constexpr (kBits) {
                    uint32_t* const own = factors_.data() + (i - to) * count;
                    std::fill_n(own, count, uint32_t{0});
                    for (const Place& place : places_) {
                        const Unit here = part(i)[place.unit] & place.mask;
                        if (here) {
                            Ring::each(&here, 1, [&](size_t e, int64_t) {
                                own[place.pivot[e]] = 1;
                                Ring::set(used.data() + i * wide, old + place.pivot[e], 1);
                            });
                        }
                    }
                    continue;
                }
                for (size_t t = 0; t < count; ++t) {
                    const int64_t c = minus(Ring::get(part(i), pivots[old + t].column));
                    factors_[(i - to) * count + t] = static_cast<uint32_t>(c);
                    if (c) Ring::set(used.data() + i * wide, old + t, c);
                }
            }
            sources_.clear();
            for (size_t t = 0; t < count; ++t) sources_.push_back(part(pivots[old + t].row));
            signals_.work((m - to) * count * left / 4);
            add_panel(m - to, left, [&](size_t i, size_t u) { return part(to + i) + u; }, [](size_t) { return size_t{0}; });
        }
        if (solved.empty()) return;
        // They are made of sums that are not solved themselves.
        mask_.assign(units_, Unit{});
        if constexpr (kBits) {
            if (!final_) gather(lists);
        }
        std::vector<std::pair<size_t, int64_t>> others;
        std::vector<Unit> open(wide), own(few);
        for (const size_t i : solved) {
            // The factors of a sum in terms of pivot rows, which go back to the sums panel by panel, the last panel first.
            others.clear();
            std::copy_n(made(i), few, own.data());
            size_t panel = i / kPanel, end = wide;
            while (true) {
                const size_t start = others.size();
                Ring::each(own.data(), few, [&](size_t e, int64_t v) {
                    const size_t k = panel * kPanel + e;
                    others.emplace_back(k, v);
                    ring_.add(open.data(), used.data() + k * wide, wide, v);
                });
                std::reverse(others.begin() + static_cast<std::ptrdiff_t>(start), others.end());
                size_t top = 0;
                bool any = false;
                for (; end > 0 && !any; end -= !any) {
                    Ring::each(open.data() + end - 1, 1, [&](size_t e, int64_t) {
                        top = (end - 1) * Ring::kEntries + e;
                        any = true;
                    });
                }
                if (!any) break;
                panel = static_cast<size_t>(std::upper_bound(first.begin(), first.end(), top) - first.begin()) - 1;
                // An empty panel begins with the same pivot as the one after it.
                std::fill(own.begin(), own.end(), Unit{});
                for (size_t t = first[panel]; t <= top; ++t) {
                    const int64_t v = Ring::get(open.data(), t);
                    if (!v) continue;
                    ring_.add(own.data(), made(pivots[t].row), few, v);
                    Ring::set(open.data(), t, 0);
                }
            }
            std::reverse(others.begin(), others.end());
            std::erase_if(others, [&](const auto& one) { return one.first == i; });
            for (auto& [k, v] : others) {
                add_terms(sum_of(order[i]), sum_of(order[k]), v);
                k = order[k];
            }
            add_phases(order[i], others);
            Ring::set(mask_.data(), order[i], 1);
        }
        drop_columns();
        for (const size_t i : solved) {
            if (too_long()) return;
            finish(order[i]);
        }
    }

    Signals signals_;
    size_t n_;
    int64_t q_, records_ = 0, seen_ = 0;        // the records, and those that the search has come to
    Ring ring_;
    size_t most_terms_, most_solving_, most_clearing_, large_;
    int64_t reached_sums_ = 0;  // by the measurements whose fill reaches none, all together
    int64_t most_reached_ = 0, each_reached_ = 0, most_records_ = -1;
    bool guarded_ = false;
    std::function<bool()> look_;                // the probe alone
    bool counts_only_ = false;                  // see count_only()
    bool full_ = false;         // the last step was left out
    size_t clearing_ = 0;       // for each fill, the other sums that it reaches times the rows that reach the sum it uses up
    size_t block_ = 1, units_ = 0, live_ = 0, added_ = 0;
    std::vector<Unit> rows_, mask_;             // the X parts, then the Z parts
    // The table instead of rows_ when that would take more than large_ bytes. A row with more than most_items_ entries gets
    // all of its units.
    bool wide_ = false;
    size_t most_items_ = 0;
    std::vector<WideRow<Ring>> lists_;
    std::vector<Item> made_, others_;
    std::vector<uint8_t> powers_;
    std::vector<Unit> phase_, count_;
    Multiples multiples_;
    static constexpr size_t kPanel = 32, kFewSums = 32;
    // The fills that wait, see clear_later().
    size_t waiting_ = 0, column_units_ = 0;
    std::array<Sum, kPanel> late_;
    std::array<uint64_t, kPanel> spans_{};      // the blocks of each mask
    std::vector<Unit> masks_, late_columns_, long_;
    std::vector<size_t> targets_;
    std::vector<const Unit*> sources_;          // of add_panel()
    std::vector<uint32_t> factors_;
    struct Place {      // a unit with pivots of a panel, and the number of the pivot at each of its entries
        size_t unit;
        uint64_t mask;
        std::array<uint8_t, 64> pivot;
    };
    std::vector<Place> places_;
    std::vector<Unit> combined_;
    std::vector<uint64_t> blocks_;              // of each row, see over()
    std::vector<uint64_t> columns_;             // of gather()
    std::vector<size_t> starts_;                // of the list of each slot in columns_, if it is listed
    std::vector<uint64_t> made_bits_;           // of multiply()
    size_t span_ = 0;
    bool listed_ = false;
    bool final_ = false;
    std::vector<Head> heads_;
    std::vector<Sum> sums_;                     // of the same slots, none for a probe
    Sum none_;
    std::vector<size_t> free_;
    std::vector<std::pair<size_t, int64_t>> hit_;
    static constexpr size_t kNone = ~size_t{0};
    std::vector<size_t> fresh_, touched_;       // the newest sum of a qudit, if it was made since the last gate
    std::vector<Relation> done_;
    std::vector<Term> done_terms_;
    // Relations begin .. end - 1 come `times` more, each time `shift` records earlier where they are before `stay`.
    struct Period {
        size_t begin, end, times;
        int64_t shift, stay;
    };
    std::vector<Period> periods_;
    size_t repeated_ = 0, repeated_terms_ = 0;          // the relations and terms of all periods
    std::vector<std::pair<size_t, int64_t>> order_;     // the sums by their leading records, the last one first
    std::vector<Hash> keys_, hash_;
    std::vector<size_t> table_, ready_, reached_;
    std::vector<uint64_t> near_;                // of find_reached(), a byte for each row
    void (*near_rows_)(uint8_t*, const uint64_t*, size_t, uint64_t);
    // Of skip_rounds(). boundary_ is the number of gates before the next place between two rounds, and run_ that of the runs.
    std::vector<GateRounds> rounds_;
    size_t round_ = 0, run_ = 0, boundary_ = kNone, looks_ = 0, age_ = 0, wait_ = 1, skipped_ = 0;
    bool has_state_ = false;
    State old_, state_;
    std::vector<size_t> ranks_;
    size_t place_ = 0;          // the gate after the measurements that the last settle() was for, in the order of the search
};

// Whether the probe of Search stops, see Search::probe.
template <class Ring>
bool probe_rows(int64_t n, int64_t q, const GateList& gates, const int64_t* factors, int64_t records, int64_t most, int64_t each, int64_t some) {
    if (some == 0) return false;
    constexpr size_t kNoLimit = std::numeric_limits<size_t>::max();
    Search<Ring> s(n, q, kNoLimit, 0, kNoLimit, kLarge, best_isa());
    s.probe(most, each, some);
    s.count_only();
    return !s.run(gates, factors, records);
}

// The relations, or how the search ended. It holds no GIL and throws Raised for a signal. `large` and `isa` are for tests, see Search.
// Neither changes the relations.
template <class Ring>
SearchEnd search_rows(int64_t n, int64_t q, const GateList& gates, const int64_t* factors, int64_t records, const SearchLimits& limits,
                      size_t large, Isa isa, Relations& out, size_t* skipped) {
    out = Relations{};
    Search<Ring> s(n, q, static_cast<size_t>(limits.terms), static_cast<size_t>(limits.solving), static_cast<size_t>(limits.clearing),
                   large, isa);
    if (limits.probed > 0 && records > 0) s.guard(limits.reached, limits.each, std::min(limits.probed, records));
    const bool found = s.run(gates, factors, records);
    if (skipped) *skipped = s.skipped();
    if (found) {
        s.write(out);
        return SearchEnd::found;
    }
    if (s.tangled() || !s.costly()) return SearchEnd::too_long;
    // It stopped at another limit first. The answer of the probe still counts before that.
    const bool tangled = s.guarded() && probe_rows<Ring>(n, q, gates, factors, records, limits.reached, limits.each, std::min(limits.probed, records));
    return tangled ? SearchEnd::too_long : SearchEnd::costly;
}

}  // namespace

// The same for q = 2 (record_search_bits.cpp), but both throw Interrupted. This search is a large part of the first call for a circuit
// of qubits in a new process. In a file of its own its code is in one place of the library, so that the call maps few pages of it.
SearchEnd search_bits(int64_t n, const GateList& gates, const int64_t* factors, int64_t records, const SearchLimits& limits, size_t large, Isa isa,
                      Relations& out, size_t* skipped);
bool probe_bits(int64_t n, const GateList& gates, const int64_t* factors, int64_t records, int64_t most, int64_t each, int64_t some);

}  // namespace sdim_native
