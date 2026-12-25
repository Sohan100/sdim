// The relations between the records of a circuit without noise mod a prime power q = p^e, for docs/design/measurement-records.md.
//
// This is the search of record_relations.cpp over a ring with zero divisors. A sum of records leads with a power p^t of its last
// record. Where a fill reaches sums with the factors v_1, v_2, .. in the order of their leading records, the sums that it no longer
// reaches come out as follows. The first sum is the pivot. A sum whose factor has at least as many factors p as that of the
// pivot takes a multiple of the pivot. A sum with fewer is multiplied by the power of p that is missing, takes a multiple of
// the pivot, and is the pivot from there on as it was before. The first sum stays as the multiple that the fill does not
// reach. A sum is gone once its leading factor is 0 mod q. So there is at most one sum for each leading record, always with
// the smallest power of p, and at most e sums are pivots of a fill (Howell, Linear Multilinear Algebra 19, 293 (1986)).
//
// The rows of the frame are lists of the sums that they reach, and arrays once they are long. So a gate on a code with checks
// of bounded weight costs the same at every number of qudits, and at most O(sums) in general. Sums have lists of records in the
// same way. With m <= 2 e n sums a fill costs O(e m (n + records)) at most, and all of them O(records) times that.
#include "compile.hpp"
#include "long_run.hpp"
#include "numpy_out.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

enum { kH = 5, kHInv, kP, kPInv, kCnot, kCnotInv, kCz, kCzInv, kSwap, kM, kMX, kReset, kMul = 22 };

inline uint64_t mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Entries mod p^e in values of type T.
template <class T>
struct Power {
    uint32_t p, e, q;
    uint32_t magic;     // floor(2^bits / q) for the bits of T

    Power(uint32_t p_, uint32_t e_, uint32_t q_) : p(p_), e(e_), q(q_), magic(static_cast<uint32_t>((uint64_t{1} << 8 * sizeof(T)) / q_)) {}

    uint32_t times(uint32_t a, uint32_t b) const { return static_cast<uint32_t>(uint64_t{a} * b % q); }
    uint32_t minus(uint32_t a) const { return a ? q - a : 0; }
    uint32_t plus(uint32_t a, uint32_t b) const { return static_cast<uint32_t>((uint64_t{a} + b) % q); }
    // v = p^k u for v other than 0.
    std::pair<uint32_t, uint32_t> split(uint32_t v) const {
        uint32_t k = 0;
        while (v % p == 0) {
            v /= p;
            ++k;
        }
        return {k, v};
    }
    uint32_t power(uint32_t k) const {
        uint32_t out = 1;
        while (k--) out *= p;
        return out;
    }
    uint32_t inverse(uint32_t u) const {
        int64_t a = u, b = q, x = 1, y = 0;
        while (b) {
            const int64_t f = a / b;
            a = std::exchange(b, a - f * b);
            x = std::exchange(y, x - f * y);
        }
        return static_cast<uint32_t>((x % q + q) % q);
    }
    // to += c * from
    void add(T* to, const T* from, size_t n, uint32_t c) const {
        if (p == 2) {       // T wraps at a multiple of q
            const auto mask = static_cast<T>(q - 1), f = static_cast<T>(c);
            for (size_t i = 0; i < n; ++i) to[i] = static_cast<T>(to[i] + f * from[i]) & mask;
            return;
        }
        if (c == 1 || c == q - 1) {
            const auto m = static_cast<T>(q);
            // Two entries fit in T unless q is above half its range.
            if (uint64_t{2} * q <= (uint64_t{1} << 8 * sizeof(T))) {
                if (c == 1) {
                    for (size_t i = 0; i < n; ++i) {
                        const T sum = static_cast<T>(to[i] + from[i]);
                        to[i] = std::min(sum, static_cast<T>(sum - m));
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        const T sum = static_cast<T>(to[i] - from[i]);
                        to[i] = std::min(sum, static_cast<T>(sum + m));
                    }
                }
                return;
            }
        }
        if (q <= uint32_t{1} << 4 * sizeof(T)) {
            // The product fits in T, and the quotient is one too small at most.
            using Wide = std::conditional_t<sizeof(T) == 2, uint32_t, uint64_t>;
            const auto m = static_cast<T>(q), f = static_cast<T>(c), high = static_cast<T>(magic);
            for (size_t i = 0; i < n; ++i) {
                const T x = static_cast<T>(to[i] + f * from[i]);
                const T guess = static_cast<T>(Wide{x} * high >> 8 * sizeof(T));
                const T left = static_cast<T>(x - guess * m);
                to[i] = std::min(left, static_cast<T>(left - m));
            }
            return;
        }
        for (size_t i = 0; i < n; ++i) to[i] = static_cast<T>((to[i] + uint64_t{c} * from[i]) % q);
    }
    void scale(T* to, size_t n, uint32_t c) const {
        for (size_t i = 0; i < n; ++i) to[i] = static_cast<T>(uint64_t{c} * to[i] % q);
    }
};

struct Entry {
    uint32_t at, value;     // of a sum in a row, of a record in a sum, or of a row in a column
    bool operator<(const Entry& other) const { return at < other.at; }
};

template <class T>
class Search {
public:
    Search(int64_t n, uint32_t p, uint32_t e, uint32_t q, uint64_t most_terms, uint64_t most_solving)
        : n_(static_cast<size_t>(n)), ring_(p, e, q), most_terms_(most_terms), most_solving_(most_solving), rows_(2 * n_), fresh_(n_, kNone) {}

    // False if it stopped at a limit.
    bool run(const int64_t* gates, size_t count, const int64_t* factors, int64_t records) {
        records_ = records;
        bool measuring = false;
        for (size_t i = count; i-- > 0;) {
            const int64_t code = gates[3 * i];
            const auto a = static_cast<size_t>(gates[3 * i + 1]), b = static_cast<size_t>(gates[3 * i + 2]);
            if (code >= kM && code <= kReset) {
                measure(code, a, static_cast<uint32_t>(--records));
                measuring = true;
                if (done_terms_.size() > most_terms_) return false;
                continue;
            }
            if (measuring) {
                measuring = false;
                for (const size_t t : touched_) fresh_[t] = kNone;
                touched_.clear();
                if (4 * added_ >= std::max<size_t>(live_ + 32, 192)) settle();
            }
            gate(code, a, b, factors);
        }
        // The X parts start at 0, and the Z parts with fills.
        for (size_t a = 0; a < n_; ++a) clear_row(a);
        settle();
        for (size_t a = 0; a < n_; ++a) clear_fill(n_ + a);
        settle();
        return done_terms_.size() <= most_terms_;
    }

    struct Relation {
        uint32_t lead;
        size_t begin, size;         // of its terms in terms()
    };
    const std::vector<Relation>& relations() const { return done_; }       // in no order
    const std::vector<Entry>& terms() const { return done_terms_; }

private:
    static constexpr size_t kNone = ~size_t{0};
    struct Row {
        std::vector<Entry> few;     // in the order of the sums
        std::vector<T> all;         // or an entry for each slot
        bool dense() const { return !all.empty(); }
        bool empty() const { return few.empty() && all.empty(); }
    };
    // The records of a sum with their factors.
    struct Terms {
        std::vector<Entry> few;     // in any order, and a record can come up twice
        std::vector<T> all;         // or an entry for each record, from the leading one down
        size_t tidy = 0;            // the size when equal records were last put together
        bool dense() const { return !all.empty(); }
        size_t size() const { return few.size() + all.size(); }
    };
    struct Sum {
        uint32_t lead = 0, power = 0;       // it leads with p^power
        bool used = false, dirty = false;
        Terms terms;
        std::vector<uint32_t> where;        // each qudit with an entry in a list, and maybe others
        size_t kept = 0;                    // its size when it was last tidied
    };
    struct Pivot {
        uint32_t lead, power, back;         // back is the inverse of its factor without p^power
        Terms terms;
        std::vector<Entry> column, mask;    // the sums that take a multiple of it
    };

    void work(size_t entries) {
        if ((worked_ += entries) < size_t{1} << 22) return;
        worked_ = 0;
        look_();
    }

    // Rows.

    size_t most_few() const { return std::max<size_t>(64, sums_.size() / 16); }
    uint32_t entry(const Row& row, size_t s) const {
        if (row.dense()) return row.all[s];
        const auto at = std::lower_bound(row.few.begin(), row.few.end(), Entry{static_cast<uint32_t>(s), 0});
        return at != row.few.end() && at->at == s ? at->value : 0;
    }
    template <class F>
    static void each(const Row& row, F&& f) {
        for (const Entry& one : row.few) f(size_t{one.at}, one.value);
        for (size_t s = 0; s < row.all.size(); ++s) {
            if (row.all[s]) f(s, uint32_t{row.all[s]});
        }
    }
    void clear_row(size_t r) {
        rows_[r].few.clear();
        if (rows_[r].dense()) {
            rows_[r].all = {};
            std::erase(dense_, r);
        }
    }
    void make_dense(size_t r) {
        Row& row = rows_[r];
        if (row.dense()) return;
        row.all.assign(sums_.size(), 0);
        for (const Entry& one : row.few) row.all[one.at] = static_cast<T>(one.value);
        row.few.clear();
        dense_.push_back(r);
    }
    void swap_rows(size_t r, size_t k) {
        const bool a = rows_[r].dense(), b = rows_[k].dense();
        if (a != b) std::replace(dense_.begin(), dense_.end(), a ? r : k, a ? k : r);
        std::swap(rows_[r], rows_[k]);
    }
    void moved(size_t r) {
        for (const Entry& one : rows_[r].few) note(one.at, r);
    }
    void note(size_t s, size_t r) { sums_[s].where.push_back(static_cast<uint32_t>(r % n_)); }

    // Row r += c times a list of entries in the order of the sums.
    void add_list(size_t r, const std::vector<Entry>& from, uint32_t c) {
        Row& to = rows_[r];
        work(from.size() + to.few.size());
        if (to.dense()) {
            for (const Entry& one : from) to.all[one.at] = static_cast<T>((to.all[one.at] + uint64_t{one.value} * c) % ring_.q);
            return;
        }
        merged_.clear();
        auto a = to.few.begin();
        for (const Entry& one : from) {
            while (a != to.few.end() && a->at < one.at) merged_.push_back(*a++);
            uint32_t v = ring_.times(one.value, c);
            if (a != to.few.end() && a->at == one.at) {
                v = ring_.plus(v, a++->value);
            } else if (v) {
                note(one.at, r);
            }
            if (v) merged_.push_back({one.at, v});
        }
        merged_.insert(merged_.end(), a, to.few.end());
        to.few.swap(merged_);
        if (to.few.size() > most_few()) make_dense(r);
    }
    void add_row(size_t r, size_t k, uint32_t c) {
        if (rows_[k].dense()) {
            make_dense(r);
            work(sums_.size());
            ring_.add(rows_[r].all.data(), rows_[k].all.data(), sums_.size(), c);
        } else if (!rows_[k].few.empty()) {
            add_list(r, rows_[k].few, c);
        }
    }
    void scale_row(size_t r, uint32_t c) {
        for (Entry& one : rows_[r].few) one.value = ring_.times(one.value, c);
        ring_.scale(rows_[r].all.data(), rows_[r].all.size(), c);
    }

    void gate(int64_t code, size_t a, size_t b, const int64_t* factors) {
        const size_t za = n_ + a, zb = n_ + b;
        const uint32_t less = ring_.q - 1;
        switch (code) {
            case kH:
            case kHInv:
                swap_rows(a, za);
                scale_row(code == kH ? za : a, less);
                break;
            case kP: add_row(a, za, 1); break;
            case kPInv: add_row(a, za, less); break;
            case kCnot:
            case kCnotInv:
                add_row(a, b, code == kCnot ? 1 : less);
                add_row(zb, za, code == kCnot ? less : 1);
                break;
            case kCz:
            case kCzInv:
                add_row(a, zb, code == kCz ? 1 : less);
                add_row(b, za, code == kCz ? 1 : less);
                break;
            case kSwap:
                swap_rows(a, b);
                swap_rows(za, zb);
                for (const size_t r : {a, b, za, zb}) moved(r);
                break;
            case kMul:
                scale_row(a, static_cast<uint32_t>(factors[2 * b]));
                scale_row(za, static_cast<uint32_t>(factors[2 * b + 1]));
                break;
            default: break;
        }
    }

    // The rows with an entry of sum s, in any order.
    void column(size_t s, std::vector<Entry>& out) {
        out.clear();
        auto& where = sums_[s].where;
        std::sort(where.begin(), where.end());
        where.erase(std::unique(where.begin(), where.end()), where.end());
        size_t kept = 0;
        for (const uint32_t a : where) {
            bool any = false;
            for (const size_t r : {size_t{a}, n_ + a}) {
                if (rows_[r].dense()) continue;
                if (const uint32_t v = entry(rows_[r], s)) {
                    out.push_back({static_cast<uint32_t>(r), v});
                    any = true;
                }
            }
            if (any) where[kept++] = a;
        }
        where.resize(kept);
        for (const size_t r : dense_) {
            if (const uint32_t v = rows_[r].all[s]) out.push_back({static_cast<uint32_t>(r), v});
        }
        work(kept + dense_.size());
    }
    // Sets column s to 0.
    void drop_column(size_t s) {
        column(s, column_);
        for (const Entry& one : column_) {
            Row& row = rows_[one.at];
            if (row.dense()) {
                row.all[s] = 0;
            } else {
                row.few.erase(std::lower_bound(row.few.begin(), row.few.end(), Entry{static_cast<uint32_t>(s), 0}));
            }
        }
    }

    // Sums.

    void add_record(Terms& to, uint32_t lead, uint32_t record, uint32_t c) {
        if (!to.dense()) {
            to.few.push_back({record, c});
            return;
        }
        const size_t at = lead - record;
        if (at >= to.all.size()) to.all.resize(at + 1, 0);
        to.all[at] = static_cast<T>(ring_.plus(to.all[at], c));
    }
    void tidy(Terms& terms) {
        auto& t = terms.few;
        std::sort(t.begin(), t.end());
        size_t kept = 0;
        for (size_t i = 0; i < t.size();) {
            Entry one = t[i++];
            while (i < t.size() && t[i].at == one.at) one.value = ring_.plus(one.value, t[i++].value);
            if (one.value) t[kept++] = one;
        }
        t.resize(kept);
        terms.tidy = kept;
    }
    void make_dense(Terms& terms, uint32_t lead) {
        if (terms.dense()) return;
        std::vector<Entry> few;
        few.swap(terms.few);
        terms.all.assign(1, 0);
        for (const Entry& one : few) add_record(terms, lead, one.at, one.value);
    }
    void add_terms(Sum& to, const Terms& from, uint32_t lead, uint32_t c) {
        work(from.size());
        if (from.dense()) {
            make_dense(to.terms, to.lead);
            const size_t skip = to.lead - lead;
            if (skip + from.all.size() > to.terms.all.size()) to.terms.all.resize(skip + from.all.size(), 0);
            ring_.add(to.terms.all.data() + skip, from.all.data(), from.all.size(), c);
            return;
        }
        for (const Entry& one : from.few) add_record(to.terms, to.lead, one.at, ring_.times(one.value, c));
        if (to.terms.few.size() > 2 * to.terms.tidy + 64) {
            work(8 * to.terms.few.size());
            tidy(to.terms);
            if (16 * to.terms.few.size() > to.lead - now_) make_dense(to.terms, to.lead);
        }
    }

    void grow() {
        const size_t old = sums_.size(), size = std::max<size_t>(64, 2 * old);
        sums_.resize(size);
        for (const size_t r : dense_) rows_[r].all.resize(size, 0);
        for (size_t s = size; s-- > old;) free_.push_back(s);
    }
    void release(size_t s) {
        Sum& sum = sums_[s];
        sum.terms.few.clear();      // the next sum of the slot takes its room
        sum.terms.all = {};
        if (sum.terms.few.capacity() > 256) sum.terms.few = {};
        sum.where.clear();
        sum.used = false;
        free_.push_back(s);
        --live_;
    }
    // The sum is a relation. Its column must be 0 already.
    void finish(size_t s) {
        Sum& sum = sums_[s];
        if (sum.terms.dense()) {
            for (size_t i = sum.terms.all.size(); i-- > 0;) {
                if (sum.terms.all[i]) sum.terms.few.push_back({static_cast<uint32_t>(sum.lead - i), sum.terms.all[i]});
            }
        }
        tidy(sum.terms);
        done_.push_back({sum.lead, done_terms_.size(), sum.terms.few.size()});
        done_terms_.insert(done_terms_.end(), sum.terms.few.begin(), sum.terms.few.end());
        release(s);
    }

    // Changes the sums that row r reaches so that it reaches none. See the top of the file.
    void clear_fill(size_t r) {
        hits_.clear();
        each(rows_[r], [&](size_t s, uint32_t v) { hits_.push_back({static_cast<uint32_t>(s), v}); });
        if (hits_.empty()) return;
        std::sort(hits_.begin(), hits_.end(), [&](const Entry& a, const Entry& b) { return sums_[a.at].lead < sums_[b.at].lead; });
        size_t used = 0;
        gone_.clear();
        for (const auto& [s, v] : hits_) {
            Sum& sum = sums_[s];
            const auto [k, unit] = ring_.split(v);
            Pivot* last = used ? &pivots_[used - 1] : nullptr;
            sum.dirty = true;
            if (last && k >= last->power) {
                last->mask.push_back({s, ring_.minus(ring_.times(v / ring_.power(last->power), last->back))});
                continue;
            }
            const uint32_t missing = (last ? last->power : ring_.e) - k;
            const uint32_t factor = last ? ring_.minus(ring_.times(unit, last->back)) : 0;
            if (used == pivots_.size()) pivots_.emplace_back();
            last = used ? &pivots_[used - 1] : nullptr;     // it may have moved
            Pivot& own = pivots_[used++];
            own.lead = sum.lead;
            own.power = k;
            own.back = ring_.inverse(unit);
            own.mask.clear();
            column(s, own.column);
            if (sum.power + missing >= ring_.e) {
                own.terms = std::move(sum.terms);
                sum.terms = {};
                own.mask.push_back({s, ring_.q - 1});
                gone_.push_back(s);
                continue;
            }
            own.terms = sum.terms;
            const uint32_t scale = ring_.power(missing);
            sum.power += missing;
            for (Entry& one : sum.terms.few) one.value = ring_.times(one.value, scale);
            ring_.scale(sum.terms.all.data(), sum.terms.all.size(), scale);
            own.mask.push_back({s, scale - 1});
            if (last) last->mask.push_back({s, factor});
        }
        for (size_t i = 0; i < used; ++i) {
            Pivot& own = pivots_[i];
            // The first entry is the change of the pivot itself, whose terms are done.
            for (size_t t = 1; t < own.mask.size(); ++t) add_terms(sums_[own.mask[t].at], own.terms, own.lead, own.mask[t].value);
            std::sort(own.mask.begin(), own.mask.end());
            const bool wide = own.mask.size() > sums_.size() / 16 && !dense_.empty();
            if (wide) {
                wide_.assign(sums_.size(), 0);
                for (const Entry& one : own.mask) wide_[one.at] = static_cast<T>(one.value);
            }
            for (const Entry& one : own.column) {
                if (wide && rows_[one.at].dense()) {
                    work(sums_.size());
                    ring_.add(rows_[one.at].all.data(), wide_.data(), sums_.size(), one.value);
                } else {
                    add_list(one.at, own.mask, one.value);
                }
            }
        }
        for (const size_t s : gone_) release(s);
    }

    void measure(int64_t code, size_t a, uint32_t record) {
        now_ = record;
        const size_t read = code == kMX ? n_ + a : a, filled = code == kMX ? a : n_ + a;
        clear_fill(filled);
        if (code == kReset) {
            clear_row(read);
        } else {
            // The measured part is the record from here on.
            hits_.clear();
            each(rows_[read], [&](size_t s, uint32_t v) { hits_.push_back({static_cast<uint32_t>(s), v}); });
            clear_row(read);
            for (const auto& [s, v] : hits_) {
                add_record(sums_[s].terms, sums_[s].lead, record, ring_.minus(v));
                // A sum with one part, made since the last gate, is a relation now.
                if (code == kM && fresh_[a] == s) finish(s);
            }
        }
        if (free_.empty()) grow();
        const size_t s = free_.back();
        free_.pop_back();
        Sum& sum = sums_[s];
        sum.lead = record;
        sum.power = 0;
        sum.used = true;
        sum.dirty = false;
        sum.terms.few.assign(1, Entry{record, 1});
        sum.terms.tidy = 1;
        order_.emplace_back(s, record);
        ++live_;
        ++added_;
        rows_[read].few.assign(1, Entry{static_cast<uint32_t>(s), 1});
        note(s, read);
        // A fill on the X part could mix the sum with others, so M_X leaves no mark.
        fresh_[a] = code == kMX ? kNone : s;
        touched_.push_back(a);
    }

    // Takes the sums that are gone out of order_, which has the last leading record first.
    void clean() {
        std::erase_if(order_, [&](const auto& one) { return !sums_[one.first].used || sums_[one.first].lead != one.second; });
    }

    // Finishes the sums that nothing reaches, and those that the same parts reach as an earlier sum.
    void settle() {
        added_ = 0;
        clean();
        // Rows that have become short are lists again.
        for (size_t i = dense_.size(); i-- > 0;) {
            const size_t r = dense_[i];
            Row& row = rows_[r];
            const auto count = row.all.size() - static_cast<size_t>(std::count(row.all.begin(), row.all.end(), T{0}));
            if (4 * count > most_few()) continue;
            each(row, [&](size_t s, uint32_t v) { row.few.push_back({static_cast<uint32_t>(s), v}); });
            row.all = {};
            moved(r);
            dense_.erase(dense_.begin() + static_cast<std::ptrdiff_t>(i));
        }
        // Of equal sums, each minus the one with the leading record before its own. The table has the last one seen.
        const size_t room = std::bit_ceil(2 * order_.size() + 2);
        struct Seen {
            size_t s = kNone;
            uint64_t a = 0, b = 0;
        };
        std::vector<Seen> table(room);
        std::vector<size_t> ready, same;
        for (const auto& [s, lead] : order_) {
            column(s, column_);
            if (column_.empty()) {
                ready.push_back(s);
                continue;
            }
            Seen own{s, 0, 0};
            for (const Entry& one : column_) {
                const uint64_t key = uint64_t{one.at} << 32 | one.value;
                own.a += mix(key);
                own.b += mix(~key);
            }
            size_t at = own.a & (room - 1);
            while (table[at].s != kNone && !(table[at].a == own.a && table[at].b == own.b)) at = (at + 1) & (room - 1);
            const size_t t = std::exchange(table[at], own).s;
            if (t == kNone) continue;
            add_terms(sums_[t], sums_[s].terms, sums_[s].lead, ring_.q - 1);
            same.push_back(t);
        }
        bool dirty = false;
        for (const Seen& one : table) dirty |= one.s != kNone && sums_[one.s].dirty;
        for (const size_t s : same) drop_column(s);
        for (const size_t s : ready) finish(s);
        for (const size_t s : same) finish(s);
        if (dirty) solve();
    }

    // Finishes each sum that is a combination of sums with earlier leading records. The rows of `kept` are a basis with one row
    // at most for each leading column. A row that leads with p^k there has its multiple by p^(e - k) in the span of later ones.
    void solve() {
        clean();
        const size_t m = order_.size(), high = 2 * n_, width = high + m;
        for (const auto& [s, lead] : order_) sums_[s].dirty = false;
        const uint64_t needed = static_cast<uint64_t>(m) * m / 2 * width;
        if (needed > most_solving_) return;
        most_solving_ -= needed;
        if (m == 0) return;
        std::vector<std::vector<T>> kept(high);
        std::vector<uint32_t> powers(high);
        std::vector<std::pair<size_t, std::vector<T>>> todo;
        // Takes multiples of the basis off a row from column c on. Returns the first column where that does not work, or `high`.
        const auto reduce = [&](std::vector<T>& own, size_t c) {
            for (; c < high; ++c) {
                const uint32_t v = own[c];
                if (!v) continue;
                if (kept[c].empty()) break;
                const uint32_t lead = ring_.power(powers[c]);
                if (v % lead) break;
                work(width);
                ring_.add(own.data(), kept[c].data(), width, ring_.minus(v / lead));
            }
            return c;
        };
        std::vector<std::pair<size_t, std::vector<T>>> solved;
        std::vector<T> own;
        for (size_t i = 0; i < m; ++i) {
            const size_t s = order_[m - 1 - i].first;
            own.assign(width, 0);
            column(s, column_);
            for (const Entry& one : column_) own[one.at] = static_cast<T>(one.value);
            own[high + i] = 1;
            const size_t c = reduce(own, 0);
            if (c == high) {
                solved.emplace_back(i, std::vector<T>(own.begin() + static_cast<std::ptrdiff_t>(high), own.end()));
                continue;
            }
            todo.emplace_back(c, std::move(own));
            while (!todo.empty()) {
                auto [from, row] = std::move(todo.back());
                todo.pop_back();
                const size_t at = reduce(row, from);
                if (at == high) continue;
                const auto [k, unit] = ring_.split(row[at]);
                if (unit != 1) ring_.scale(row.data(), width, ring_.inverse(unit));
                std::vector<T> old = std::move(kept[at]);
                if (!old.empty()) {
                    ring_.add(old.data(), row.data(), width, ring_.minus(ring_.power(powers[at] - k)));
                    todo.emplace_back(at + 1, std::move(old));
                }
                if (k) {
                    std::vector<T> more = row;
                    ring_.scale(more.data(), width, ring_.power(ring_.e - k));
                    todo.emplace_back(at + 1, std::move(more));
                }
                kept[at] = std::move(row);
                powers[at] = k;
            }
        }
        // They are made of sums that are not solved themselves.
        for (const auto& [i, parts] : solved) {
            Sum& sum = sums_[order_[m - 1 - i].first];
            for (size_t k = 0; k < i; ++k) {
                if (!parts[k]) continue;
                const Sum& other = sums_[order_[m - 1 - k].first];
                add_terms(sum, other.terms, other.lead, parts[k]);
            }
        }
        for (const auto& one : solved) {
            drop_column(order_[m - 1 - one.first].first);
            finish(order_[m - 1 - one.first].first);
        }
    }

    size_t n_;
    Power<T> ring_;
    uint64_t most_terms_, most_solving_;
    int64_t records_ = 0;
    uint32_t now_ = 0;                          // the record that the search has come to
    std::vector<Row> rows_;                     // the X parts, then the Z parts
    std::vector<size_t> dense_;                 // the rows that are arrays
    std::vector<Sum> sums_;
    std::vector<size_t> free_;
    size_t live_ = 0, added_ = 0, worked_ = 0;
    std::vector<size_t> fresh_, touched_;       // the newest sum of a qudit, if it was made since the last gate
    std::vector<std::pair<size_t, uint32_t>> order_;        // the sums by their leading records, the last one first
    std::vector<Entry> hits_, merged_, column_;
    std::vector<Pivot> pivots_;
    std::vector<size_t> gone_;
    std::vector<T> wide_;
    std::vector<Relation> done_;
    std::vector<Entry> done_terms_;
    SignalLook look_;
};

using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::object as_array(const std::vector<int64_t>& v) {
    auto kept = std::make_unique<std::vector<int64_t>>(v);
    int64_t* data = kept->data();
    const size_t size = kept->size();
    nb::capsule owner(kept.release(), [](void* p) noexcept { delete static_cast<std::vector<int64_t>*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(data, {size}, owner));
}

// The relations mod p^e as columns (ends, records, factors), each with its leading record last and a power of p below p^e there,
// for qudits that start in |0>. Or None if they have more than `most_terms` terms.
nb::object power_relations(int64_t n, int64_t p, int64_t e, I64 gates, I64 factors, int64_t most_terms, int64_t most_solving) {
    const size_t count = gates.shape(0) / 3;
    const auto inside = [](int64_t v, int64_t end) { return v >= 0 && v < end; };
    bool good = n >= 0 && n < int64_t{1} << 30 && p >= 2 && e >= 1 && e < 31 && gates.shape(0) % 3 == 0 && factors.shape(0) % 2 == 0 &&
                most_terms >= 0 && most_solving >= 0;
    int64_t q = 1;
    for (int64_t i = 0; good && i < e; ++i) {
        good = p < int64_t{1} << 31;
        q *= p;
        good = good && q < int64_t{1} << 31;
    }
    int64_t records = 0;
    for (size_t i = 0; good && i < count; ++i) {
        const int64_t* g = gates.data() + 3 * i;
        const bool two = g[0] >= kCnot && g[0] <= kSwap;
        good = inside(g[1], n) && inside(g[2], two ? n : g[0] == kMul ? static_cast<int64_t>(factors.shape(0) / 2) : 1) &&
               !(two && g[1] == g[2]);
        records += g[0] >= kM && g[0] <= kReset;
    }
    for (size_t i = 0; good && i < factors.shape(0); ++i) good = inside(factors.data()[i], q);
    if (!good || records >= int64_t{1} << 31) throw nb::value_error("power_relations: the arguments are not valid");
    std::vector<int64_t> ends{0}, rows, coefs;
    bool found = false;
    without_gil([&] {
        const auto search = [&]<class T>(std::type_identity<T>) {
            Search<T> s(n, static_cast<uint32_t>(p), static_cast<uint32_t>(e), static_cast<uint32_t>(q), static_cast<uint64_t>(most_terms),
                        static_cast<uint64_t>(most_solving));
            found = s.run(gates.data(), count, factors.data(), records);
            if (!found) return;
            // The leading records are different, so each has a place.
            std::vector<int64_t> place(static_cast<size_t>(records), -1);
            const auto& done = s.relations();
            for (size_t i = 0; i < done.size(); ++i) place[done[i].lead] = static_cast<int64_t>(i);
            rows.reserve(s.terms().size());
            coefs.reserve(s.terms().size());
            for (const int64_t i : place) {
                if (i < 0) continue;
                const auto& relation = done[static_cast<size_t>(i)];
                for (size_t t = 0; t < relation.size; ++t) {
                    rows.push_back(s.terms()[relation.begin + t].at);
                    coefs.push_back(s.terms()[relation.begin + t].value);
                }
                ends.push_back(static_cast<int64_t>(rows.size()));
            }
        };
        if (q <= 256) {
            search(std::type_identity<uint16_t>{});
        } else {
            search(std::type_identity<uint32_t>{});
        }
    });
    if (!found) return nb::none();
    return nb::make_tuple(as_array(ends), as_array(rows), as_array(coefs));
}

}  // namespace

void bind_power_relations(nb::module_& m) { m.def("power_relations", &power_relations); }

}  // namespace sdim_native
