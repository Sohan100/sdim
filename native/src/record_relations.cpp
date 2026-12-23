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
#include "compile.hpp"
#include "numpy_out.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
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
    auto operator<=>(const Hash&) const = default;
    void add(uint64_t key) {
        a += mix(key);
        b += mix(~key);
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
            for (size_t i = 0; i < units; ++i) {
                if (from[i]) to[i] = static_cast<uint32_t>((to[i] + static_cast<uint64_t>(from[i]) * static_cast<uint64_t>(c)) % q);
            }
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
    uint32_t q_;
};

template <class Ring>
class Search {
    using Unit = typename Ring::Unit;

public:
    // `most_terms` is the most records of all sums together, and `most_solving` the most units that the search for sums that
    // more than one other sum clears may write.
    Search(int64_t n, int64_t q, size_t most_terms, size_t most_solving)
        : n_(static_cast<size_t>(n)), q_(q), ring_(q), most_terms_(most_terms), most_solving_(most_solving) {
        grow(std::max<size_t>(64, std::min<size_t>(2 * n_, 4096)));
        fresh_.assign(n_, kNone);
    }

    // False if it stopped at a limit.
    bool run(const int64_t* gates, size_t count, const int64_t* factors, int64_t records) {
        bool measuring = false;
        for (size_t i = count; i-- > 0;) {
            const int64_t code = gates[3 * i], a = gates[3 * i + 1], b = gates[3 * i + 2];
            if (code >= kM && code <= kReset) {
                measure(code, static_cast<size_t>(a), --records);
                measuring = true;
                if (terms_ > most_terms_) return false;
                continue;
            }
            if (measuring) {
                measuring = false;
                for (const size_t a : touched_) fresh_[a] = kNone;
                touched_.clear();
                if (4 * added_ >= live_ + 32) settle();
            }
            gate(code, a, b, factors);
        }
        // The X parts start at 0, and the Z parts with fills.
        if constexpr (kBits) {
            columns_.clear();
            gather();
            final_ = true;
        }
        std::fill(rows_.begin(), rows_.begin() + static_cast<ptrdiff_t>(n_ * units_), Unit{0});
        settle();
        solve(n_, 2 * n_);
        return terms_ <= most_terms_;
    }

    struct Relation {
        std::vector<Term> terms;
        int64_t constant;
    };

    // The relations by their leading records.
    std::vector<Relation>& relations() {
        std::sort(done_.begin(), done_.end(),
                  [](const auto& x, const auto& y) { return x.terms.back().first < y.terms.back().first; });
        return done_;
    }

private:
    static constexpr bool kBits = Ring::kEntries == 64;
    struct Sum {
        int64_t lead = 0;
        bool used = false, dirty = false;       // dirty: a fill has mixed it with another sum
        size_t tidy = 0;                        // the number of terms when equal records were last put together
        std::vector<Term> terms;
    };

    size_t slots() const { return sums_.size(); }
    Unit* row(size_t r) { return rows_.data() + r * units_; }
    Unit* x(int64_t a) { return row(static_cast<size_t>(a)); }
    Unit* z(int64_t a) { return row(n_ + static_cast<size_t>(a)); }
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
        sums_.resize(slots);
        for (size_t s = slots; s-- > old;) free_.push_back(s);
    }

    void tidy(Sum& sum) {
        auto& t = sum.terms;
        std::sort(t.begin(), t.end());
        size_t kept = 0;
        for (size_t i = 0; i < t.size();) {
            Term one = t[i++];
            while (i < t.size() && t[i].first == one.first) one.second = plus(one.second, t[i++].second);
            if (one.second) t[kept++] = one;
        }
        terms_ -= t.size() - kept;
        t.resize(kept);
        sum.tidy = kept;
    }

    void add_terms(Sum& to, const Sum& from, int64_t c) {
        for (const auto& [record, factor] : from.terms) to.terms.emplace_back(record, times(factor, c));
        terms_ += from.terms.size();
        if (to.terms.size() > 2 * to.tidy + 64) tidy(to);
    }

    // The sum is a relation. Its column must be 0 already.
    void finish(size_t s) {
        Sum& sum = sums_[s];
        tidy(sum);
        const int64_t c = sum.terms.back().second;
        int64_t constant = Ring::get(phase_.data(), s);
        Ring::set(phase_.data(), s, 0);
        if (c != 1) {
            const int64_t back = inverse(c, q_);
            for (Term& t : sum.terms) t.second = times(t.second, back);
            constant = times(constant, back);
        }
        done_.push_back({std::move(sum.terms), constant});
        release(s, false);
    }

    void release(size_t s, bool drop = true) {
        Sum& sum = sums_[s];
        if (drop) terms_ -= sum.terms.size();
        sum.terms = {};
        sum.used = false;
        free_.push_back(s);
        --live_;
    }

    // Uses up one sum so that no sum has the entries of `r`, a row of the frame that takes a fill.
    void clear_fill(size_t r) {
        hit_.clear();
        Ring::each(row(r), units_, [&](size_t s, int64_t v) { hit_.emplace_back(s, v); });
        if (hit_.empty()) return;
        size_t at = 0;
        for (size_t i = 1; i < hit_.size(); ++i) {
            if (sums_[hit_[i].first].lead < sums_[hit_[at].first].lead) at = i;
        }
        const auto [p, v] = hit_[at];
        mask_.assign(units_, 0);
        const int64_t back = q_ == 2 ? 1 : inverse(v, q_);
        for (const auto& [s, c] : hit_) {
            if (s == p) continue;
            const int64_t f = times(minus(c), back);
            Ring::set(mask_.data(), s, f);
            add_terms(sums_[s], sums_[p], f);
            sums_[s].dirty = true;
        }
        const int64_t own = Ring::get(phase_.data(), p);
        // The columns of mask_ take the product with sum p.
        if (own) ring_.add(phase_.data(), mask_.data(), units_, own);
        Ring::set(phase_.data(), p, 0);
        if constexpr (kBits) {
            const bool alone = hit_.size() == 1;
            const size_t w = units_;
            if (!alone) count_.assign(2 * w, 0);
            const uint64_t bit = uint64_t{1} << (p % 64);
            for (size_t a = 0; a < n_; ++a) {
                uint64_t *zs = row(a), *xs = row(n_ + a);         // Z reads the X part
                const bool z1 = zs[p / 64] & bit, x1 = xs[p / 64] & bit;
                if (!z1 && !x1) continue;
                if (!alone) {
                    count_factors(count_.data(), x1, z1, xs, zs, w);
                    if (z1) ring_.add(zs, mask_.data(), w, 1);
                    if (x1) ring_.add(xs, mask_.data(), w, 1);
                }
                zs[p / 64] &= ~bit;
                xs[p / 64] &= ~bit;
            }
            if (!alone) {
                for (size_t i = 0; i < w; ++i) phase_[i] ^= count_[w + i] & mask_[i];
            }
        } else {
            Ring::set(mask_.data(), p, q_ - 1);
            for (size_t k = 0; k < 2 * n_; ++k) {
                const int64_t w = Ring::get(row(k), p);
                if (w) ring_.add(row(k), mask_.data(), units_, w);
            }
        }
        release(p);
    }

    // Adds to each entry of a counter mod 4, two rows of bits, the power of i in the product of one Pauli matrix with that of
    // each sum.
    static void count_factors(uint64_t* count, bool x1, bool z1, const uint64_t* xs, const uint64_t* zs, size_t w) {
        for (size_t i = 0; i < w; ++i) {
            const uint64_t x2 = xs[i], z2 = zs[i];
            const uint64_t more = x1 ? (z1 ? z2 & ~x2 : z2 & x2) : x2 & ~z2;
            const uint64_t less = x1 ? (z1 ? x2 & ~z2 : z2 & ~x2) : x2 & z2;
            count[w + i] ^= (count[i] & more) ^ (~count[i] & less);
            count[i] ^= more | less;
        }
    }

    // Keeps the products of all sums, as n bits of X and n of Z for each slot.
    void gather() {
        span_ = (n_ + 63) / 64;
        columns_.assign(2 * span_ * slots(), 0);
        for (size_t r = 0; r < 2 * n_; ++r) {
            const size_t a = r % std::max<size_t>(n_, 1), at = (r < n_ ? span_ : 0) + a / 64;
            Ring::each(row(r), units_, [&](size_t s, int64_t) { columns_[2 * span_ * s + at] |= uint64_t{1} << (a % 64); });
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
            std::fill_n(row(read), units_, Unit{0});
        } else {
            // The measured part is the record from here on.
            hit_.clear();
            Ring::each(row(read), units_, [&](size_t s, int64_t v) { hit_.emplace_back(s, v); });
            std::fill_n(row(read), units_, Unit{0});
            for (const auto& [s, v] : hit_) {
                Sum& sum = sums_[s];
                sum.terms.emplace_back(record, minus(v));
                ++terms_;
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
        ++terms_;
        ++live_;
        ++added_;
        Ring::set(row(read), s, 1);
        // A fill on the X part could mix the sum with others, so M_X leaves no mark.
        fresh_[a] = code == kMX ? kNone : s;
        touched_.push_back(a);
    }

    void gate(int64_t code, int64_t a, int64_t b, const int64_t* factors) {
        const size_t w = units_;
        const int64_t less = q_ - 1;
        Unit* f = phase_.data();
        if constexpr (kBits) {
            uint64_t *za = x(a), *xa = z(a);        // Z reads the X part of the frame
            switch (code) {
                case kX:
                case kXInv: ring_.add(f, za, w, 1); break;
                case kZ:
                case kZInv: ring_.add(f, xa, w, 1); break;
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
                case kCnotInv: {
                    uint64_t *zb = x(b), *xb = z(b);
                    for (size_t i = 0; i < w; ++i) {
                        f[i] ^= xa[i] & zb[i] & ~(xb[i] ^ za[i]);
                        za[i] ^= zb[i];
                        xb[i] ^= xa[i];
                    }
                    break;
                }
                case kCz:
                case kCzInv: {
                    uint64_t *zb = x(b), *xb = z(b);
                    for (size_t i = 0; i < w; ++i) {
                        f[i] ^= xa[i] & xb[i] & (za[i] ^ zb[i]);
                        za[i] ^= xb[i];
                        zb[i] ^= xa[i];
                    }
                    break;
                }
                case kSwap:
                    std::swap_ranges(za, za + w, x(b));
                    std::swap_ranges(xa, xa + w, z(b));
                    break;
                default: break;
            }
            return;
        }
        const int64_t half = (q_ + 1) / 2;
        switch (code) {
            case kX: ring_.add(f, x(a), w, 1); break;
            case kXInv: ring_.add(f, x(a), w, less); break;
            case kZ: ring_.add(f, z(a), w, 1); break;
            case kZInv: ring_.add(f, z(a), w, less); break;
            case kH:            // x takes -z, and z takes x
            case kHInv:
                std::swap_ranges(x(a), x(a) + w, z(a));
                ring_.scale(code == kH ? z(a) : x(a), w, less);
                break;
            case kP:
                ring_.add(f, z(a), w, q_ - half);
                ring_.add(x(a), z(a), w, 1);
                break;
            case kPInv:
                ring_.add(f, z(a), w, half);
                ring_.add(x(a), z(a), w, less);
                break;
            case kCnot:
                ring_.add(x(a), x(b), w, 1);
                ring_.add(z(b), z(a), w, less);
                break;
            case kCnotInv:
                ring_.add(x(a), x(b), w, less);
                ring_.add(z(b), z(a), w, 1);
                break;
            case kCz:
            case kCzInv: {
                const int64_t c = code == kCz ? 1 : less;
                ring_.add(x(a), z(b), w, c);
                ring_.add(x(b), z(a), w, c);
                break;
            }
            case kSwap:
                std::swap_ranges(x(a), x(a) + w, x(b));
                std::swap_ranges(z(a), z(a) + w, z(b));
                break;
            case kMul:
                ring_.scale(x(a), w, factors[2 * b]);
                ring_.scale(z(a), w, factors[2 * b + 1]);
                break;
            default: break;
        }
    }

    // Finishes the sums that nothing reaches, and those that the same parts reach as an earlier sum.
    void settle() {
        added_ = 0;
        std::vector<Hash> hash(slots());
        for (size_t r = 0; r < 2 * n_; ++r) {
            Ring::each(row(r), units_, [&](size_t s, int64_t v) { hash[s].add(static_cast<uint64_t>(r) << 32 | static_cast<uint64_t>(v)); });
        }
        std::vector<size_t> order;
        for (size_t s = 0; s < slots(); ++s) {
            if (sums_[s].used) order.push_back(s);
        }
        std::sort(order.begin(), order.end(), [&](size_t s, size_t t) {
            return std::tie(hash[s], sums_[s].lead) < std::tie(hash[t], sums_[t].lead);
        });
        // From the last one of equal sums on, each minus the one before it.
        mask_.assign(units_, 0);
        bool any = false, dirty = false;
        std::vector<size_t> ready;
        for (size_t i = order.size(); i-- > 0;) {
            const size_t s = order[i];
            const bool equal = i > 0 && hash[order[i - 1]] == hash[s];
            if (!equal && !hash[s].zero()) {
                dirty |= sums_[s].dirty;
                continue;
            }
            if (!hash[s].zero()) {
                add_terms(sums_[s], sums_[order[i - 1]], q_ - 1);
                if (final_ || !kBits) {
                    add_phases(s, {{order[i - 1], q_ - 1}});
                } else {        // equal products have no more factors
                    Ring::set(phase_.data(), s, Ring::get(phase_.data(), s) ^ Ring::get(phase_.data(), order[i - 1]));
                }
                Ring::set(mask_.data(), s, 1);
                any = true;
            }
            ready.push_back(s);
        }
        if (any) drop_columns();
        for (const size_t s : ready) finish(s);
        if (dirty) solve(0, 2 * n_);
    }

    // Sets the columns of mask_ to 0.
    void drop_columns() {
        for (size_t r = 0; r < 2 * n_; ++r) {
            if constexpr (Ring::kEntries == 64) {
                for (size_t i = 0; i < units_; ++i) row(r)[i] &= ~mask_[i];
            } else {
                for (size_t i = 0; i < units_; ++i) row(r)[i] = mask_[i] ? 0 : row(r)[i];
            }
        }
    }

    // Finishes each sum that is a combination of sums with earlier leading records, by the rows begin .. end - 1.
    void solve(size_t begin, size_t end) {
        std::vector<size_t> order;
        for (size_t s = 0; s < slots(); ++s) {
            if (sums_[s].used) order.push_back(s);
        }
        std::sort(order.begin(), order.end(), [&](size_t s, size_t t) { return sums_[s].lead < sums_[t].lead; });
        const size_t m = order.size(), high = end - begin;
        const auto round = [](size_t entries) { return (entries + Ring::kEntries - 1) / Ring::kEntries; };
        const size_t left = round(high), width = left + round(m);
        const bool last = begin > 0;
        if (!last) {
            const size_t work = m * m / 2 * width;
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
            Ring::each(row(r), units_, [&](size_t s, int64_t v) { Ring::set(work.data() + place[s] * width, r - begin, v); });
        }
        std::vector<std::pair<size_t, size_t>> pivots;      // row, column
        std::vector<size_t> solved;
        for (size_t i = 0; i < m; ++i) {
            Unit* own = work.data() + i * width;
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

    size_t n_;
    int64_t q_;
    Ring ring_;
    size_t most_terms_, most_solving_;
    size_t units_ = 0, live_ = 0, added_ = 0, terms_ = 0;
    std::vector<Unit> rows_, mask_;             // the X parts, then the Z parts
    std::vector<Unit> phase_, count_;
    std::vector<uint64_t> columns_;             // of gather()
    size_t span_ = 0;
    bool final_ = false;
    std::vector<Sum> sums_;
    std::vector<size_t> free_;
    std::vector<std::pair<size_t, int64_t>> hit_;
    static constexpr size_t kNone = ~size_t{0};
    std::vector<size_t> fresh_, touched_;       // the newest sum of a qudit, if it was made since the last gate
    std::vector<Relation> done_;
};

using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::object as_array(const std::vector<int64_t>& v) {
    auto kept = std::make_unique<std::vector<int64_t>>(v);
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
    {
        nb::gil_scoped_release unlocked;
        const auto search = [&]<class Ring>(std::type_identity<Ring>) {
            Search<Ring> s(n, q, static_cast<size_t>(most_terms), static_cast<size_t>(most_solving));
            found = s.run(gates.data(), count, factors.data(), records);
            if (!found) return;
            for (const auto& relation : s.relations()) {
                for (const auto& [record, factor] : relation.terms) {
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
    }
    if (!found) return nb::none();
    return nb::make_tuple(as_array(ends), as_array(rows), as_array(coefs), as_array(constants));
}

}  // namespace

void bind_record_relations(nb::module_& m) { m.def("record_relations", &record_relations); }

}  // namespace sdim_native
