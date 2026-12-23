// The relations between the records of a circuit without noise, for docs/measurement-records.md.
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
#include "compile.hpp"
#include "numpy_out.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <memory>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

enum { kX = 1, kXInv, kZ, kZInv, kH, kHInv, kP, kPInv, kCnot, kCnotInv, kCz, kCzInv, kSwap, kM, kMX, kReset, kMul = 22 };

using Term = std::pair<int64_t, int64_t>;       // a record and its factor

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

// A search can take seconds, and Python runs no signal handler before it returns. So the search says how many units it
// goes through, and about every tenth of a second it lets Python handle the signals that came. Raised says that a handler
// raised, with the error of Python set.
struct Raised {};
class Signals {
public:
    void work(size_t units) {
        done_ += units;
        if (done_ >= kUnits) look();
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr size_t kUnits = size_t{1} << 22;       // a few milliseconds
    void look() {
        done_ = 0;
        const auto now = Clock::now();
        if (now - last_ < std::chrono::milliseconds(100)) return;
        last_ = now;
        nb::gil_scoped_acquire locked;
        if (PyErr_CheckSignals() < 0) throw Raised{};
    }
    size_t done_ = 0;
    Clock::time_point last_ = Clock::now();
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

// Rows with one entry for each sum, as bits at q = 2.
class Bits {
public:
    static constexpr int kEntries = 64;     // of a unit
    using Unit = uint64_t;
    explicit Bits(int64_t) {}
    void add(Unit* to, const Unit* from, size_t units, int64_t) const {
        for (size_t i = 0; i < units; ++i) to[i] ^= from[i];
    }
    void scale(Unit*, size_t, int64_t) const {}
    static int64_t get(const Unit* row, size_t s) { return static_cast<int64_t>(row[s / 64] >> (s % 64) & 1); }
    static void set(Unit* row, size_t s, int64_t v) {
        row[s / 64] = (row[s / 64] & ~(uint64_t{1} << (s % 64))) | static_cast<uint64_t>(v) << (s % 64);
    }
    template <class F>
    static void each(const Unit* row, size_t units, F&& f) {      // f(entry, value) for those that are not 0
        for (size_t i = 0; i < units; ++i) {
            for (uint64_t w = row[i]; w; w &= w - 1) f(64 * i + static_cast<size_t>(std::countr_zero(w)), int64_t{1});
        }
    }
};

// The same at q > 2, as integers.
class Values {
public:
    static constexpr int kEntries = 1;
    using Unit = uint32_t;
    explicit Values(int64_t q) : q_(static_cast<uint32_t>(q)) {}
    void add(Unit* to, const Unit* from, size_t units, int64_t c) const {
        const uint32_t q = q_;
        if (c == 1) {
            for (size_t i = 0; i < units; ++i) {
                const uint32_t sum = to[i] + from[i];
                to[i] = std::min(sum, sum - q);
            }
        } else if (c == static_cast<int64_t>(q) - 1) {
            for (size_t i = 0; i < units; ++i) {
                const uint32_t sum = to[i] - from[i];
                to[i] = std::min(sum, sum + q);
            }
        } else {
            add_times(to, from, units, c);
        }
    }
    void scale(Unit* row, size_t units, int64_t c) const {
        for (size_t i = 0; i < units; ++i) row[i] = static_cast<uint32_t>(static_cast<uint64_t>(row[i]) * static_cast<uint64_t>(c) % q_);
    }
    static int64_t get(const Unit* row, size_t s) { return row[s]; }
    static void set(Unit* row, size_t s, int64_t v) { row[s] = static_cast<uint32_t>(v); }
    template <class F>
    static void each(const Unit* row, size_t units, F&& f) {
        for (size_t i = 0; i < units; ++i) {
            if (row[i]) f(i, static_cast<int64_t>(row[i]));
        }
    }

private:
    // Apart from the short loops of add(), which are in many places.
    NB_NOINLINE void add_times(Unit* to, const Unit* from, size_t units, int64_t c) const {
        const uint32_t q = q_;
        // With b = floor(2^32 c / q), c x - floor(b x / 2^32) q is c x mod q or q more, and below 2^32.
        const uint32_t f = static_cast<uint32_t>(c), b = static_cast<uint32_t>((static_cast<uint64_t>(c) << 32) / q);
        for (size_t i = 0; i < units; ++i) {
            const uint32_t x = from[i], over = static_cast<uint32_t>(static_cast<uint64_t>(b) * x >> 32);
            const uint32_t product = f * x - over * q, sum = to[i] + std::min(product, product - q);
            to[i] = std::min(sum, sum - q);
        }
    }

    uint32_t q_;
};

template <class Ring>
class Search {
    using Unit = typename Ring::Unit;

public:
    // `most_terms` is the most terms of all relations together. `most_solving` is the most entries that the search for sums
    // that more than one other sum clears may write. sdim/_measurement_records_kernel.py goes through the same steps and
    // counts the same, so the relations and the choice to stop are the same there.
    Search(int64_t n, int64_t q, size_t most_terms, size_t most_solving)
        : n_(static_cast<size_t>(n)), q_(q), ring_(q), most_terms_(most_terms), most_solving_(most_solving) {
        grow(std::clamp<size_t>(n_, 64, 4096));
        if constexpr (kBits) {
            keys_.resize(2 * n_);
            for (size_t i = 0; i < 2 * n_; ++i) keys_[i].add(uint64_t{i});
        }
        fresh_.assign(n_, kNone);
    }

    // False if it stopped at a limit.
    bool run(const int64_t* gates, size_t count, const int64_t* factors, int64_t records) {
        records_ = records;
        bool measuring = false;
        for (size_t i = count; i-- > 0;) {
            const int64_t code = gates[3 * i], a = gates[3 * i + 1], b = gates[3 * i + 2];
            if (code >= kM && code <= kReset) {
                seen_ = records_ - --records;
                measure(code, static_cast<size_t>(a), records);
                measuring = true;
                if (done_terms_.size() > most_terms_) return false;
                continue;
            }
            if (measuring) {
                measuring = false;
                for (const size_t a : touched_) fresh_[a] = kNone;
                touched_.clear();
                if (4 * added_ >= std::max<size_t>(live_ + 32, 192)) settle();
            }
            gate(code, a, b, factors);
        }
        // The X parts start at 0, and the Z parts with fills.
        if constexpr (kBits) {
            columns_.clear();
            gather();
            final_ = true;
        }
        for (size_t r = 0; r < n_; ++r) clear_row(r);
        settle();
        solve(n_, 2 * n_);
        return done_terms_.size() <= most_terms_;
    }

    struct Relation {
        int64_t lead, constant;
        size_t begin, size;         // of its terms in terms()
    };
    const std::vector<Relation>& relations() const { return done_; }       // in no order
    const std::vector<Term>& terms() const { return done_terms_; }

private:
    static constexpr bool kBits = Ring::kEntries == 64;
    // A list of records becomes a row once that takes at most this many units for each record.
    static constexpr size_t kDense = 64;
    struct Sum {
        int64_t lead = 0;
        bool used = false, dirty = false;       // dirty: a fill has mixed it with another sum
        size_t tidy = 0;                        // the number of terms when equal records were last put together
        std::vector<Term> terms;
        // A long sum has a row of factors instead. It begins with unit `first` of a row with an entry for every record, the
        // last one of the circuit first.
        std::vector<Unit> row;
        size_t first = 0;
        bool dense() const { return !row.empty(); }
    };

    size_t slots() const { return sums_.size(); }
    Unit* row(size_t r) { return rows_.data() + r * units_; }
    // Rows are mostly 0, so each has a word that says which of up to 64 blocks of its units may have entries. f(begin, size)
    // gets the units to go through.
    template <class F>
    void over(uint64_t blocks, F&& f) const {
        if (2 * static_cast<size_t>(std::popcount(blocks)) * block_ >= units_) {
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
        const Unit* own = rows_.data() + r * units_;
        over(blocks_[r], [&](size_t i, size_t size) {
            Ring::each(own + i, size, [&](size_t e, int64_t v) { f(i * Ring::kEntries + e, v); });
        });
    }
    void clear_row(size_t r) {
        over(blocks_[r], [&](size_t i, size_t size) { std::fill_n(row(r) + i, size, Unit{0}); });
        blocks_[r] = 0;
    }
    // Row r += c times row k.
    void add_row(size_t r, size_t k, int64_t c) {
        over(blocks_[k], [&](size_t i, size_t size) { ring_.add(row(r) + i, row(k) + i, size, c); });
        blocks_[r] |= blocks_[k];
    }
    void add_phase(size_t k, int64_t c) {
        over(blocks_[k], [&](size_t i, size_t size) { ring_.add(phase_.data() + i, row(k) + i, size, c); });
    }
    void swap_rows(size_t r, size_t k) {
        over(blocks_[r] | blocks_[k], [&](size_t i, size_t size) { std::swap_ranges(row(r) + i, row(r) + i + size, row(k) + i); });
        std::swap(blocks_[r], blocks_[k]);
    }
    void scale_row(size_t r, int64_t c) {
        over(blocks_[r], [&](size_t i, size_t size) { ring_.scale(row(r) + i, size, c); });
    }
    int64_t minus(int64_t v) const { return v ? q_ - v : 0; }
    int64_t times(int64_t a, int64_t b) const { return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b) % static_cast<uint64_t>(q_)); }
    int64_t plus(int64_t a, int64_t b) const { return a + b >= q_ ? a + b - q_ : a + b; }

    void grow(size_t slots) {
        slots = (slots + 63) / 64 * 64;
        const size_t units = slots / Ring::kEntries;
        std::vector<Unit> rows(2 * n_ * units, 0);
        for (size_t r = 0; units_ && r < 2 * n_; ++r) std::copy_n(row(r), units_, rows.data() + r * units);
        const size_t old = sums_.size();
        rows_ = std::move(rows);
        units_ = units;
        phase_.resize(units, 0);
        block_ = std::max<size_t>(kBits ? 1 : 16, (units + 63) / 64);
        blocks_.assign(2 * n_, 0);
        for (size_t r = 0; old && r < 2 * n_; ++r) {
            Ring::each(row(r), units_, [&](size_t s, int64_t) { blocks_[r] |= block_of(s); });
        }
        sums_.resize(slots);
        for (size_t s = slots; s-- > old;) free_.push_back(s);
    }

    // The row of a sum goes from its leading record down, so that a sum with an earlier one adds to the end of it.
    void add_record(Sum& sum, int64_t record, int64_t c) {
        const size_t entry = static_cast<size_t>(records_ - 1 - record) - sum.first * Ring::kEntries;
        if (entry / Ring::kEntries >= sum.row.size()) sum.row.resize(entry / Ring::kEntries + 1, 0);
        Ring::set(sum.row.data(), entry, plus(Ring::get(sum.row.data(), entry), c));
    }
    void make_dense(Sum& sum) {
        sum.first = static_cast<size_t>(records_ - 1 - sum.lead) / Ring::kEntries;
        sum.row.reserve(static_cast<size_t>(seen_ - 1) / Ring::kEntries + 1 - sum.first);
        sum.row.assign(1, 0);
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

    void add_terms(Sum& to, const Sum& from, int64_t c) {
        if (from.dense()) {
            if (!to.dense()) make_dense(to);
            const size_t skip = from.first - to.first;
            if (skip + from.row.size() > to.row.size()) to.row.resize(skip + from.row.size(), 0);
            ring_.add(to.row.data() + skip, from.row.data(), from.row.size(), c);
            return;
        }
        if (to.dense()) {
            for (const auto& [record, factor] : from.terms) add_record(to, record, times(factor, c));
            return;
        }
        for (const auto& [record, factor] : from.terms) to.terms.emplace_back(record, times(factor, c));
        if (to.terms.size() > 2 * to.tidy + 64) {
            tidy(to);
            if (kDense * to.terms.size() >= static_cast<size_t>(seen_) / Ring::kEntries) make_dense(to);
        }
    }

    // The sum is a relation. Its column must be 0 already.
    void finish(size_t s) {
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
        done_.push_back({sum.lead, constant, done_terms_.size(), sum.terms.size()});
        done_terms_.insert(done_terms_.end(), sum.terms.begin(), sum.terms.end());
        release(s);
    }

    void release(size_t s) {
        Sum& sum = sums_[s];
        sum.terms.clear();          // the next sum of the slot takes its room
        sum.row.clear();
        if (sum.terms.capacity() > 256) sum.terms = {};
        if (sum.row.capacity() * sizeof(Unit) > 4096) sum.row = {};
        sum.used = false;
        free_.push_back(s);
        --live_;
    }

    // Uses up one sum so that no sum has the entries of `r`, a row of the frame that takes a fill.
    void clear_fill(size_t r) {
        hit_.clear();
        each_in(r, [&](size_t s, int64_t v) { hit_.emplace_back(s, v); });
        if (hit_.empty()) return;
        size_t at = 0;
        for (size_t i = 1; i < hit_.size(); ++i) {
            if (sums_[hit_[i].first].lead < sums_[hit_[at].first].lead) at = i;
        }
        const auto [p, v] = hit_[at];
        signals_.work(hit_.size() * std::max(sums_[p].row.size(), sums_[p].terms.size()));
        const int64_t back = q_ == 2 ? 1 : inverse(v, q_);
        mask_.assign(units_, 0);
        uint64_t others = 0;
        for (const auto& [s, c] : hit_) {
            if (s == p) continue;
            const int64_t f = times(minus(c), back);
            Ring::set(mask_.data(), s, f);
            others |= block_of(s);
            add_terms(sums_[s], sums_[p], f);
            sums_[s].dirty = true;
        }
        const Unit* mask = mask_.data();
        const auto add_mask = [&](Unit* to, int64_t c) {
            over(others, [&](size_t i, size_t size) { ring_.add(to + i, mask + i, size, c); });
        };
        const int64_t own = Ring::get(phase_.data(), p);
        if (own) add_mask(phase_.data(), own);
        Ring::set(phase_.data(), p, 0);
        // The rows with an entry of p, in order.
        reached_.resize(2 * n_ + 1);
        size_t reached = 0;
        const uint64_t in = block_of(p);
        if (units_ > 8) {
            for (size_t k = 0; k < 2 * n_; ++k) {
                reached_[reached] = k;
                reached += blocks_[k] & in && Ring::get(row(k), p);
            }
        } else {
            for (size_t k = 0; k < 2 * n_; ++k) {
                reached_[reached] = k;
                reached += Ring::get(row(k), p) != 0;
            }
        }
        signals_.work(reached * units_ + n_);
        if constexpr (kBits) {
            if (others) count_.assign(2 * units_, 0);
            uint64_t* count = count_.data();
            // Z reads the X part. A qudit with both comes up twice and counts the first time, before its rows change.
            const auto other = [&](size_t k) { return k < n_ ? k + n_ : k - n_; };
            for (size_t t = 0; others && t < reached; ++t) {
                const size_t k = reached_[t], a = k < n_ ? k : k - n_;
                const bool both = Ring::get(row(other(k)), p);
                if (both && k >= n_) continue;
                const uint64_t *zs = row(a), *xs = row(n_ + a);
                over(others, [&](size_t i, size_t size) {
                    count_factors(count + i, count + units_ + i, both || k >= n_, both || k < n_, xs + i, zs + i, size);
                });
            }
            over(others, [&](size_t i, size_t size) {
                for (size_t u = i; u < i + size; ++u) phase_[u] ^= count[units_ + u] & mask[u];
            });
        }
        for (size_t t = 0; t < reached; ++t) {
            const size_t k = reached_[t];
            if (others) add_mask(row(k), Ring::get(row(k), p));
            blocks_[k] |= others;
            Ring::set(row(k), p, 0);
        }
        release(p);
    }

    // Adds to each entry of a counter mod 4, two rows of bits, the power of i in the product of one Pauli matrix with that of
    // each sum.
    static void count_factors(uint64_t* low, uint64_t* high, bool x1, bool z1, const uint64_t* xs, const uint64_t* zs, size_t w) {
        for (size_t i = 0; i < w; ++i) {
            const uint64_t x2 = xs[i], z2 = zs[i];
            const uint64_t more = x1 ? (z1 ? z2 & ~x2 : z2 & x2) : x2 & ~z2;
            const uint64_t less = x1 ? (z1 ? x2 & ~z2 : z2 & ~x2) : x2 & z2;
            high[i] ^= (low[i] & more) ^ (~low[i] & less);
            low[i] ^= more | less;
        }
    }

    // Keeps the products of all sums, as n bits of X and n of Z for each slot.
    void gather() {
        span_ = (n_ + 63) / 64;
        columns_.assign(2 * span_ * slots(), 0);
        for (size_t r = 0; r < 2 * n_; ++r) {
            const size_t a = r % std::max<size_t>(n_, 1), at = (r < n_ ? span_ : 0) + a / 64;
            each_in(r, [&](size_t s, int64_t) { columns_[2 * span_ * s + at] |= uint64_t{1} << (a % 64); });
        }
    }

    // Multiplies the kept product of `other`, with its phase, into `made` and `power`, a product and its power of i.
    void multiply(std::vector<uint64_t>& made, int& power, size_t other) {
        const uint64_t* own = columns_.data() + 2 * span_ * other;
        int more = 0, less = 0;
        for (size_t i = 0; i < span_; ++i) {
            const uint64_t x1 = made[i], z1 = made[span_ + i], x2 = own[i], z2 = own[span_ + i];
            more += std::popcount((x1 & z1 & z2 & ~x2) | (x1 & ~z1 & z2 & x2) | (~x1 & z1 & x2 & ~z2));
            less += std::popcount((x1 & z1 & x2 & ~z2) | (x1 & ~z1 & z2 & ~x2) | (~x1 & z1 & x2 & z2));
            made[i] ^= x2;
            made[span_ + i] ^= z2;
        }
        power += more - less + 2 * static_cast<int>(Ring::get(phase_.data(), other));
    }

    // Adds the phases of sums (slot, factor) to that of sum s.
    void add_phases(size_t s, const std::vector<std::pair<size_t, int64_t>>& others) {
        if constexpr (kBits) {
            std::vector<uint64_t> made(columns_.begin() + static_cast<ptrdiff_t>(2 * span_ * s),
                                       columns_.begin() + static_cast<ptrdiff_t>(2 * span_ * (s + 1)));
            int power = 2 * static_cast<int>(Ring::get(phase_.data(), s));
            for (const auto& [k, c] : others) multiply(made, power, k);
            Ring::set(phase_.data(), s, power >> 1 & 1);
        } else {
            int64_t sum = Ring::get(phase_.data(), s);
            for (const auto& [k, c] : others) sum = plus(sum, times(c, Ring::get(phase_.data(), k)));
            Ring::set(phase_.data(), s, sum);
        }
    }

    void measure(int64_t code, size_t a, int64_t record) {
        const size_t read = code == kMX ? n_ + a : a, filled = code == kMX ? a : n_ + a;
        clear_fill(filled);
        if (code == kReset) {
            clear_row(read);
        } else {
            // The measured part is the record from here on.
            hit_.clear();
            each_in(read, [&](size_t s, int64_t v) { hit_.emplace_back(s, v); });
            clear_row(read);
            for (const auto& [s, v] : hit_) {
                Sum& sum = sums_[s];
                if (sum.dense()) {
                    add_record(sum, record, minus(v));
                } else {
                    sum.terms.emplace_back(record, minus(v));
                }
                // A sum with one part, made since the last gate, is a relation now.
                if (code == kM && fresh_[a] == s) finish(s);
            }
        }
        if (free_.empty()) grow(2 * slots());
        const size_t s = free_.back();
        free_.pop_back();
        Sum& sum = sums_[s];
        sum.lead = record;
        sum.used = true;
        sum.dirty = false;
        sum.tidy = 1;
        sum.terms.assign(1, Term{record, 1});
        order_.emplace_back(s, record);
        ++live_;
        ++added_;
        Ring::set(row(read), s, 1);
        blocks_[read] |= block_of(s);
        // A fill on the X part could mix the sum with others, so M_X leaves no mark.
        fresh_[a] = code == kMX ? kNone : s;
        touched_.push_back(a);
    }

    // A gate at q = 2 in one run through whole rows, for rows that are short or not mostly 0. Z reads the X part of the
    // frame, which is in za and zb, and X the Z part.
    void full_gate(int64_t code, uint64_t* za, uint64_t* xa, uint64_t* zb, uint64_t* xb) {
        const size_t w = units_;
        uint64_t* f = phase_.data();
        switch (code) {
            case kX:
            case kXInv:
                for (size_t i = 0; i < w; ++i) f[i] ^= za[i];
                break;
            case kZ:
            case kZInv:
                for (size_t i = 0; i < w; ++i) f[i] ^= xa[i];
                break;
            case kH:
            case kHInv:
                for (size_t i = 0; i < w; ++i) {
                    f[i] ^= xa[i] & za[i];
                    std::swap(xa[i], za[i]);
                }
                break;
            case kP:
            case kPInv: {
                const uint64_t flip = code == kP ? ~uint64_t{0} : 0;
                for (size_t i = 0; i < w; ++i) {
                    f[i] ^= xa[i] & (za[i] ^ flip);
                    za[i] ^= xa[i];
                }
                break;
            }
            case kCnot:
            case kCnotInv:
                for (size_t i = 0; i < w; ++i) {
                    f[i] ^= xa[i] & zb[i] & ~(xb[i] ^ za[i]);
                    za[i] ^= zb[i];
                    xb[i] ^= xa[i];
                }
                break;
            case kCz:
            case kCzInv:
                for (size_t i = 0; i < w; ++i) {
                    f[i] ^= xa[i] & xb[i] & (za[i] ^ zb[i]);
                    za[i] ^= xb[i];
                    zb[i] ^= xa[i];
                }
                break;
            case kSwap:
                for (size_t i = 0; i < w; ++i) {
                    std::swap(za[i], zb[i]);
                    std::swap(xa[i], xb[i]);
                }
                break;
            default: break;
        }
    }

    void gate(int64_t code, int64_t a_, int64_t b_, const int64_t* factors) {
        signals_.work(units_);
        const size_t a = static_cast<size_t>(a_), b = static_cast<size_t>(b_), za = n_ + a, zb = n_ + b;
        const int64_t less = q_ - 1, half = (q_ + 1) / 2;
        Unit* f = phase_.data();
        // At q = 2 the phase of a sum also changes with the product of some rows, by f[i] ^= change(i).
        const auto flip = [&](uint64_t blocks, auto&& change) {
            if constexpr (kBits) {
                over(blocks, [&](size_t i, size_t size) {
                    for (size_t u = i; u < i + size; ++u) f[u] ^= change(u);
                });
            }
        };
        // Z reads the X part of the frame, and X the Z part.
        const bool two = code >= kCnot && code <= kSwap;
        const Unit *xa = row(za), *pa = row(a), *xb = row(two ? zb : za), *pb = row(two ? b : a);
        if constexpr (kBits) {
            const uint64_t blocks = blocks_[a] | blocks_[za] | (two ? blocks_[b] | blocks_[zb] : 0);
            if (units_ <= 8 || 2 * static_cast<size_t>(std::popcount(blocks)) * block_ >= units_) {
                full_gate(code, row(a), row(za), two ? row(b) : nullptr, two ? row(zb) : nullptr);
                switch (code) {
                    case kH:
                    case kHInv: std::swap(blocks_[a], blocks_[za]); break;
                    case kP:
                    case kPInv: blocks_[a] |= blocks_[za]; break;
                    case kCnot:
                    case kCnotInv:
                        blocks_[a] |= blocks_[b];
                        blocks_[zb] |= blocks_[za];
                        break;
                    case kCz:
                    case kCzInv:
                        blocks_[a] |= blocks_[zb];
                        blocks_[b] |= blocks_[za];
                        break;
                    case kSwap:
                        std::swap(blocks_[a], blocks_[b]);
                        std::swap(blocks_[za], blocks_[zb]);
                        break;
                    default: break;
                }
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
        std::erase_if(order_, [&](const auto& one) { return !sums_[one.first].used || sums_[one.first].lead != one.second; });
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
        mask_.assign(units_, 0);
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
            add_terms(sums_[t], sums_[s], q_ - 1);
            if (final_ || !kBits) {
                add_phases(t, {{s, q_ - 1}});
            } else {        // equal products have no more factors
                Ring::set(phase_.data(), t, Ring::get(phase_.data(), t) ^ Ring::get(phase_.data(), s));
            }
            Ring::set(mask_.data(), t, 1);
            any = true;
            ready_.push_back(t);
        }
        for (const size_t s : table_) dirty |= s != kNone && sums_[s].dirty;
        if (any) drop_columns();
        for (const size_t s : ready_) finish(s);
        if (dirty) solve(0, 2 * n_);
    }

    // Sets the columns of mask_ to 0.
    void drop_columns() {
        for (size_t r = 0; r < 2 * n_; ++r) {
            // The blocks that are 0 now leave the word of the row too.
            uint64_t left = 0;
            for (uint64_t blocks = blocks_[r]; blocks; blocks &= blocks - 1) {
                const size_t begin = static_cast<size_t>(std::countr_zero(blocks)) * block_;
                Unit any = 0;
                for (size_t i = begin; i < std::min(units_, begin + block_); ++i) {
                    if constexpr (kBits) {
                        row(r)[i] &= ~mask_[i];
                    } else {
                        row(r)[i] = mask_[i] ? 0 : row(r)[i];
                    }
                    any |= row(r)[i];
                }
                if (any) left |= blocks & -blocks;
            }
            blocks_[r] = left;
        }
    }

    // Finishes each sum that is a combination of sums with earlier leading records, by the rows begin .. end - 1.
    void solve(size_t begin, size_t end) {
        clean();
        std::vector<size_t> order;
        for (size_t i = order_.size(); i-- > 0;) order.push_back(order_[i].first);
        const size_t m = order.size(), high = end - begin;
        const auto round = [](size_t entries) { return (entries + Ring::kEntries - 1) / Ring::kEntries; };
        const size_t left = round(high), width = left + round(m);
        const bool last = begin > 0;
        if (!last) {
            const size_t work = m * m / 2 * (high + m);
            for (const size_t s : order) sums_[s].dirty = false;
            if (work > most_solving_) return;
            most_solving_ -= work;
        }
        if (m == 0) return;
        std::vector<size_t> place(slots(), 0);
        for (size_t i = 0; i < m; ++i) place[order[i]] = i;
        // Row i has the parts that reach sum i, and then what it is made of.
        std::vector<Unit> work(m * width, 0);
        for (size_t r = begin; r < end; ++r) {
            each_in(r, [&](size_t s, int64_t v) { Ring::set(work.data() + place[s] * width, r - begin, v); });
        }
        std::vector<std::pair<size_t, size_t>> pivots;      // row, column
        std::vector<size_t> solved;
        for (size_t i = 0; i < m; ++i) {
            Unit* own = work.data() + i * width;
            signals_.work(pivots.size() * width);
            Ring::set(own + left, i, 1);
            for (const auto& [k, column] : pivots) {
                const int64_t v = Ring::get(own, column);
                if (v) ring_.add(own, work.data() + k * width, width, minus(v));
            }
            size_t column = high;
            int64_t value = 0;
            for (size_t u = 0; u < left && column == high; ++u) {
                Ring::each(own + u, 1, [&](size_t e, int64_t v) {
                    if (column == high) {
                        column = u * Ring::kEntries + e;
                        value = v;
                    }
                });
            }
            if (column == high) {
                solved.push_back(i);
            } else {
                if (value != 1) ring_.scale(own, width, inverse(value, q_));
                pivots.emplace_back(i, column);
            }
        }
        if (solved.empty()) return;
        // They are made of sums that are not solved themselves.
        mask_.assign(units_, 0);
        if constexpr (kBits) {
            if (!final_) gather();
        }
        std::vector<std::pair<size_t, int64_t>> others;
        for (const size_t i : solved) {
            others.clear();
            Ring::each(work.data() + i * width + left, width - left, [&](size_t k, int64_t v) {
                if (k == i || k >= m) return;
                add_terms(sums_[order[i]], sums_[order[k]], v);
                others.emplace_back(order[k], v);
            });
            add_phases(order[i], others);
            Ring::set(mask_.data(), order[i], 1);
        }
        drop_columns();
        for (const size_t i : solved) finish(order[i]);
    }

    Signals signals_;
    size_t n_;
    int64_t q_, records_ = 0, seen_ = 0;        // the records, and those that the search has come to
    Ring ring_;
    size_t most_terms_, most_solving_;
    size_t block_ = 1, units_ = 0, live_ = 0, added_ = 0;
    std::vector<Unit> rows_, mask_;             // the X parts, then the Z parts
    std::vector<Unit> phase_, count_;
    std::vector<uint64_t> blocks_;              // of each row, see over()
    std::vector<uint64_t> columns_;             // of gather()
    size_t span_ = 0;
    bool final_ = false;
    std::vector<Sum> sums_;
    std::vector<size_t> free_;
    std::vector<std::pair<size_t, int64_t>> hit_;
    static constexpr size_t kNone = ~size_t{0};
    std::vector<size_t> fresh_, touched_;       // the newest sum of a qudit, if it was made since the last gate
    std::vector<Relation> done_;
    std::vector<Term> done_terms_;
    std::vector<std::pair<size_t, int64_t>> order_;     // the sums by their leading records, the last one first
    std::vector<Hash> keys_, hash_;
    std::vector<size_t> table_, ready_, reached_;
};

using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::object as_array(std::vector<int64_t>& v) {
    auto kept = std::make_unique<std::vector<int64_t>>(std::move(v));
    int64_t* data = kept->data();
    const size_t size = kept->size();
    nb::capsule owner(kept.release(), [](void* p) noexcept { delete static_cast<std::vector<int64_t>*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(data, {size}, owner));
}

// The relations as columns (ends, records, factors, constants), each with its leading record last and the factor 1 there,
// for qudits that start in |0>. Or None if they have more than `most_terms` terms. `gates` and `factors` are those of FrameForward.load.
nb::object record_relations(int64_t n, int64_t q, I64 gates, I64 factors, int64_t most_terms, int64_t most_solving) {
    const size_t count = gates.shape(0) / 3;
    const auto inside = [](int64_t v, int64_t end) { return v >= 0 && v < end; };
    bool good = n >= 0 && n < int64_t{1} << 31 && q >= 2 && q < int64_t{1} << 31 && gates.shape(0) % 3 == 0 &&
                factors.shape(0) % 2 == 0 && most_terms >= 0 && most_solving >= 0;
    int64_t records = 0;
    for (size_t i = 0; good && i < count; ++i) {
        const int64_t* g = gates.data() + 3 * i;
        const bool two = g[0] >= kCnot && g[0] <= kSwap;
        good = inside(g[1], n) && inside(g[2], two ? n : g[0] == kMul ? static_cast<int64_t>(factors.shape(0) / 2) : 1) &&
               !(two && g[1] == g[2]);
        records += g[0] >= kM && g[0] <= kReset;
    }
    for (size_t i = 0; good && i < factors.shape(0); ++i) good = inside(factors.data()[i], q);
    if (!good) throw nb::value_error("record_relations: the arguments are not valid");
    std::vector<int64_t> ends{0}, rows, coefs, constants;
    bool found = false;
    try {
        nb::gil_scoped_release unlocked;
        const auto search = [&]<class Ring>(std::type_identity<Ring>) {
            Search<Ring> s(n, q, static_cast<size_t>(most_terms), static_cast<size_t>(most_solving));
            found = s.run(gates.data(), count, factors.data(), records);
            if (!found) return;
            // The leading records are different, so each has a place.
            std::vector<int64_t> place(static_cast<size_t>(records), -1);
            const auto& done = s.relations();
            for (size_t i = 0; i < done.size(); ++i) place[static_cast<size_t>(done[i].lead)] = static_cast<int64_t>(i);
            ends.reserve(done.size() + 1);
            constants.reserve(done.size());
            rows.reserve(s.terms().size());
            coefs.reserve(s.terms().size());
            for (const int64_t i : place) {
                if (i < 0) continue;
                const auto& relation = done[static_cast<size_t>(i)];
                for (size_t t = 0; t < relation.size; ++t) {
                    const auto& [record, factor] = s.terms()[relation.begin + t];
                    rows.push_back(record);
                    coefs.push_back(factor);
                }
                ends.push_back(static_cast<int64_t>(rows.size()));
                constants.push_back(relation.constant);
            }
        };
        if (q == 2) {
            search(std::type_identity<Bits>{});
        } else {
            search(std::type_identity<Values>{});
        }
    } catch (const Raised&) {
        throw nb::python_error();
    }
    if (!found) return nb::none();
    return nb::make_tuple(as_array(ends), as_array(rows), as_array(coefs), as_array(constants));
}

}  // namespace

void bind_record_relations(nb::module_& m) { m.def("record_relations", &record_relations); }

}  // namespace sdim_native
