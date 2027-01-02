// The sources of the mechanisms with a table, from the arrays of a sdim._model_store.TableStore: the native twin of table_parts
// and choice_table of sdim._poisson_rates and sdim._poisson_tables. Everything is done in integers, so every number is
// the one of Python. poisson_build.cpp includes this file once, after its Wide.
#pragma once

#include <nanobind/nanobind.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "poisson_rate.hpp"
#include "poisson_rows.hpp"

namespace sdim_native {
namespace {

inline Pair operator+(Pair x, Pair y) {
    const uint64_t lo = x.lo + y.lo;
    return {x.hi + y.hi + (lo < x.lo), lo};
}
inline Pair operator-(Pair x, Pair y) { return {x.hi - y.hi - (x.lo < y.lo), x.lo - y.lo}; }
inline bool operator<(Pair x, Pair y) { return x.hi != y.hi ? x.hi < y.hi : x.lo < y.lo; }
inline bool operator==(Pair x, Pair y) { return x.hi == y.hi && x.lo == y.lo; }
inline Pair shifted(uint64_t x, int left) {
    return left == 0 ? Pair{0, x} : left < 64 ? Pair{x >> (64 - left), x << left} : Pair{x << (left - 64), 0};
}
inline int trailing_zeros(Pair x) { return x.lo ? std::countr_zero(x.lo) : 64 + std::countr_zero(x.hi); }
inline Pair shifted_right(Pair x, int right) {
    return right == 0 ? x : right < 64 ? Pair{x.hi >> right, x.lo >> right | x.hi << (64 - right)} : Pair{0, x.hi >> (right - 64)};
}

// Lets Python handle a signal once in so many rows of a table.
constexpr size_t kTableLook = size_t{1} << 15;
inline void look_at_signals(size_t row, size_t every = kTableLook) {
    if (row % every == every - 1 && PyErr_CheckSignals() < 0) {
        throw nb::python_error();
    }
}

// The choices of a source whose first event in a shot picks a row: the residues of each, `rank` numbers, and its weight.
struct Choices {
    size_t rank = 0;
    std::vector<uint32_t> residues;
    std::vector<Pair> weights;
    bool operator==(const Choices& o) const { return rank == o.rank && residues == o.residues && weights == o.weights; }
};

// The effects of the rows of a table, each once, in the order of their first row.
class Effects {
public:
    // Adds `weight` to the effect with these residues, and returns its number.
    size_t add(Choices& to, const uint32_t* residues, Pair weight) {
        const size_t n = to.weights.size(), rank = to.rank;
        const auto same = [&](size_t i) { return std::equal(residues, residues + rank, to.residues.data() + i * rank); };
        if (n <= kFew) {
            for (size_t i = 0; i < n; ++i) {
                if (same(i)) {
                    to.weights[i] = to.weights[i] + weight;
                    return i;
                }
            }
        } else {
            if (2 * n >= slots_.size() || filled_ != n) {
                fill(to);
            }
            size_t at = place(residues, rank);
            for (; slots_[at] >= 0; at = (at + 1) & (slots_.size() - 1)) {
                const auto i = static_cast<size_t>(slots_[at]);
                if (same(i)) {
                    to.weights[i] = to.weights[i] + weight;
                    return i;
                }
            }
            slots_[at] = static_cast<int32_t>(n);
            filled_ = n + 1;
        }
        to.residues.insert(to.residues.end(), residues, residues + rank);
        to.weights.push_back(weight);
        return n;
    }
    void clear() { filled_ = 0; }

private:
    size_t place(const uint32_t* residues, size_t rank) const {
        uint64_t h = 0;
        for (size_t p = 0; p < rank; ++p) {
            h = (h ^ residues[p]) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 32;
        }
        return static_cast<size_t>(h) & (slots_.size() - 1);
    }
    void fill(const Choices& from) {
        const size_t n = from.weights.size();
        slots_.assign(std::bit_ceil(4 * n + 4), -1);
        for (size_t i = 0; i < n; ++i) {
            look_at_signals(i);
            size_t at = place(from.residues.data() + i * from.rank, from.rank);
            while (slots_[at] >= 0) {
                at = (at + 1) & (slots_.size() - 1);
            }
            slots_[at] = static_cast<int32_t>(i);
        }
        filled_ = n;
    }

    static constexpr size_t kFew = 16;      // up to so many effects a row is compared with each of them
    std::vector<int32_t> slots_;            // a table has less than 2**31 rows (see TableReader::read)
    size_t filled_ = 0;
};

// The log2 of the number of cells of the alias table of n weights.
inline int choice_bits(size_t n) { return std::max(1, static_cast<int>(std::bit_width(n - 1))); }

// choice_table of sdim._poisson_tables: threshold and alias of each of the 2**choice_bits(n) cells, next to each other.
inline void write_choice_table(const std::vector<Pair>& weights, uint64_t* out) {
    const size_t n = weights.size();
    const int bits = choice_bits(n);
    const size_t cells = size_t{1} << bits;
    const uint64_t room = uint64_t{1} << (64 - bits);
    Pair total{0, 0};
    for (const Pair w : weights) {
        total = total + w;
    }
    Wide divisor(total.lo);
    divisor.w[1] = total.hi;
    std::vector<uint64_t> left(cells, 0);
    std::vector<uint32_t> small, large;
    small.reserve(cells);
    large.reserve(cells);
    Pair partial{0, 0};
    uint64_t last = 0;
    for (size_t i = 0; i < cells; ++i) {
        bool all = false;
        if (i < n) {
            partial = partial + weights[i];
            uint64_t reached = 0;       // 2**64 after the last weight above 0, which is 0 here
            if (partial == total) {
                all = last == 0 && !(weights[i] == Pair{0, 0});
            } else {
                Wide x;
                x.w[1] = partial.lo;
                x.w[2] = partial.hi;
                reached = quotient(x, divisor).w[0];
            }
            left[i] = partial == total && weights[i] == Pair{0, 0} ? 0 : reached - last;
            last = reached;
        }
        look_at_signals(i);
        out[2 * i] = 0;
        out[2 * i + 1] = i;
        // `all` stands for a weight of 2**64. All the others are 0 then, so it gives some away before anyone reads it.
        (left[i] < room && !all ? small : large).push_back(static_cast<uint32_t>(i));
    }
    for (size_t done = 0; !small.empty(); ++done) {
        look_at_signals(done);
        const uint32_t s = small.back(), g = large.back();
        small.pop_back();
        out[2 * s] = left[s];
        out[2 * s + 1] = g;
        left[g] -= room - left[s];
        if (left[g] < room) {
            large.pop_back();
            small.push_back(g);
        }
    }
}

// What a mechanism with a table adds, for each source: the kind, the sum of rows of a FIXED source as bits, and the rate, or
// one event in every shot.
struct TablePart {
    bool once, every;
    uint64_t element;
    Three rate;
    int32_t set;
};

// What the rows of a table do to the `rank` visible rows of a mechanism.
struct Rows {
    Choices found;
    Pair one{0, 0}, total{0, 0};    // 2**bits for a probability of 1, and the sum of the weights
    int bits = 0;
};

// p > 0 as an odd integer times a power of two.
inline std::pair<uint64_t, int> odd_part(double p) {
    const auto word = std::bit_cast<uint64_t>(p);
    const auto high = static_cast<int>(word >> 52);
    const uint64_t m = (word & ((uint64_t{1} << 52) - 1)) | (high ? uint64_t{1} << 52 : 0);
    const int zeros = std::countr_zero(m);
    return {m >> zeros, std::max(high, 1) - 1075 + zeros};
}

// x / 2**bits as x / 2**128, for x below 2**bits.
inline Pair as_fraction(Pair x, int bits) {
    Wide w(x.lo);
    w.w[1] = x.hi;
    return w.shifted(128 - bits).low();
}

// neg_log_ratio of sdim._poisson_rates, floor(-2**128 ln(left / of)) for 0 < left <= of, where exact_rate does not settle it.
inline Three slow_rate(Pair left, Pair of) {
    const auto integer = [](Pair x) { return nb::int_(x.hi) << nb::int_(64) | nb::int_(x.lo); };
    nb::object rate = nb::module_::import_("sdim._poisson_rates").attr("neg_log_ratio")(integer(left), integer(of));
    Three out{};
    for (uint64_t& w : out.w) {
        w = nb::cast<uint64_t>(rate & nb::int_(~uint64_t{0}));
        rate = rate >> nb::int_(64);
    }
    return out;
}

// floor(-2**128 ln(1 - x / 2**bits)) for x below 2**bits.
inline Three rate_of(Pair x, int bits) {
    const Pair at = as_fraction(x, bits), one = shifted(1, bits);
    Three out;
    return exact_rate(at.hi, at.lo, out) ? out : slow_rate(one - x, one);
}

// rate_of, with the last results: the tables of a circuit have a few sums of probabilities in common.
class RatesOf {
public:
    Three operator()(Pair x, int bits) {
        uint64_t h = (x.lo ^ static_cast<uint64_t>(bits)) * 0x9E3779B97F4A7C15ull;
        h = (h ^ h >> 32 ^ x.hi) * 0xD6E8FEB86659FD93ull;
        Known& k = known_[h >> 58];
        if (k.bits != bits || !(k.x == x)) {
            k.rate = rate_of(x, bits);
            k.x = x;
            k.bits = bits;
        }
        return k.rate;
    }

private:
    struct Known {
        Pair x{0, 0};
        int bits = -1;
        Three rate{};
    };
    Known known_[64];
};

class TableReader {
public:
    // Reads table `t` for a mechanism with these coordinates: `responses` has `rank` residues for each of the r generators.
    // see(row, weight, effect) gets every row with a probability above 0, with the number of its effect or -1. False for a
    // table that needs more than 126 bits after the point, and for one that Python refuses.
    template <class See>
    bool read(const TableArrays& tables, size_t t, size_t r, size_t rank, const uint64_t* responses, uint64_t q, Rows& out,
              const See& see) {
        const auto from = static_cast<size_t>(tables.first[t]), rows = static_cast<size_t>(tables.first[t + 1]) - from;
        if (rank > 4 || r > 4 || static_cast<size_t>(tables.width[t]) != r || rows >= size_t{1} << 30) {
            return false;
        }
        const double* p = tables.probability + from;
        const int64_t* c = tables.coefficient + tables.start[t];
        int bits = 0;
        for (size_t k = 0; k < rows; ++k) {
            if (!(p[k] >= 0.0 && p[k] <= 1.0)) {
                return false;
            }
            if (p[k] > 0.0) {
                bits = std::max(bits, -odd_part(p[k]).second);
            }
        }
        if (bits > 126) {
            return false;
        }
        out.bits = bits;
        out.one = shifted(1, bits);
        out.found.rank = rank;
        effects_.clear();
        for (size_t k = 0; k < rows; ++k, c += r) {
            look_at_signals(k);
            if (p[k] == 0.0) {
                continue;
            }
            uint32_t residues[4];
            uint64_t any = 0;
            for (size_t j = 0; j < rank; ++j) {
                uint64_t sum = 0;       // of at most four products below 2**62
                for (size_t g = 0; g < r; ++g) {
                    sum += static_cast<uint64_t>(c[g]) * responses[g * rank + j];
                }
                sum = sum < q ? sum : sum % q;
                residues[j] = static_cast<uint32_t>(sum);
                any |= sum;
            }
            const auto [number, e] = odd_part(p[k]);
            const Pair weight = shifted(number, bits + e);
            if (!any) {
                see(k, weight, int64_t{-1});
                continue;
            }
            out.total = out.total + weight;
            if (out.one < out.total) {
                return false;
            }
            see(k, weight, static_cast<int64_t>(effects_.add(out.found, residues, weight)));
        }
        return true;
    }

    // The rates of the elements 1, 2, ... of Z_2^rank, for a channel at q = 2 that is a Poisson number of independent flips, as
    // _flip_rates. False for another one.
    bool flips(const Rows& rows, Three* rate) {
        const Choices& found = rows.found;
        if (found.weights.empty() || rows.total == rows.one) {
            return false;
        }
        const size_t size = size_t{1} << found.rank;
        Pair value[16]{};
        for (size_t i = 0; i < found.weights.size(); ++i) {
            value[element(found, i)] = found.weights[i];
        }
        value[0] = rows.one - rows.total;
        const auto walsh = [size](auto* v, const auto& step_of) {
            for (size_t step = 1; step < size; step *= 2) {
                for (size_t start = 0; start < size; start += 2 * step) {
                    for (size_t i = start; i < start + step; ++i) {
                        step_of(v[i], v[i + step]);
                    }
                }
            }
        };
        // Every number on the way is at most 2**126 in size, so the top bit is its sign.
        walsh(value, [](Pair& a, Pair& b) {
            const Pair sum = a + b, difference = a - b;
            a = sum;
            b = difference;
        });
        for (size_t i = 0; i < size; ++i) {
            if (value[i].hi >> 63 || value[i] == Pair{0, 0}) {
                return false;
            }
        }
        for (size_t i = 0; i < size; ++i) {
            rate[i] = rates(rows.one - value[i], rows.bits);
        }
        walsh(rate, [](Three& a, Three& b) {
            Three sum, difference;
            uint64_t carry = 0, borrow = 0;
            for (int j = 0; j < 3; ++j) {
                const uint64_t x = a.w[j], y = b.w[j], s = x + y, d = x - y;
                sum.w[j] = s + carry;
                carry = (s < x) + (sum.w[j] < s);
                difference.w[j] = d - borrow;
                borrow = (x < y) + (d < borrow);
            }
            a = sum;
            b = difference;
        });
        // A sum within `size` units of 0 is taken as 0.
        for (size_t i = 1; i < size; ++i) {
            const Three& r = rate[i];
            if (!(r.w[2] >> 63) && (r.w[2] | r.w[1] || r.w[0] > size)) {
                return false;
            }
        }
        const int shift = static_cast<int>(found.rank);
        for (size_t i = 1; i < size; ++i) {
            Three& r = rate[i];
            if (!(r.w[2] >> 63)) {
                r = {};
                continue;
            }
            uint64_t carry = 1;
            for (uint64_t& w : r.w) {
                w = ~w + carry;
                carry = carry && w == 0;
            }
            if (!(r.w[2] | r.w[1]) && r.w[0] <= size) {
                r = {};
                continue;
            }
            for (int j = 0; j < 3; ++j) {
                r.w[j] = r.w[j] >> shift | (j < 2 ? r.w[j + 1] << (64 - shift) : 0);
            }
        }
        return true;
    }

    // The effect i at q = 2 as an element of Z_2^rank.
    static size_t element(const Choices& found, size_t i) {
        size_t bits = 0;
        for (size_t j = 0; j < found.rank; ++j) {
            bits |= size_t{found.residues[i * found.rank + j]} << j;
        }
        return bits;
    }

    RatesOf rates;

private:
    Effects effects_;
};

class TableSources {
public:
    std::vector<Choices> sets;

    // The parts of a mechanism that has table `t` with these coordinates (see TableReader::read). With `share`, for composite
    // q, sources with equal choices share a set. False for a table that read refuses.
    bool parts(const TableArrays& tables, size_t t, size_t r, size_t rank, const uint64_t* responses, uint64_t q, bool share,
               std::vector<TablePart>& out) {
        Rows rows;
        if (!reader_.read(tables, t, r, rank, responses, q, rows, [](size_t, Pair, int64_t) {})) {
            return false;
        }
        Choices& found = rows.found;
        if (found.weights.empty()) {
            return true;
        }
        if (q == 2) {
            Three rate[16];
            if (reader_.flips(rows, rate)) {
                for (size_t i = 1; i < size_t{1} << rank; ++i) {
                    if (rate[i].w[0] | rate[i].w[1] | rate[i].w[2]) {
                        out.push_back({false, false, i, rate[i], -1});
                    }
                }
                return true;
            }
        }
        TablePart made{true, rows.total == rows.one, 0, {}, -1};
        if (!made.every) {
            made.rate = reader_.rates(rows.total, rows.bits);
        }
        int zeros = 128;
        for (const Pair w : found.weights) {
            zeros = std::min(zeros, trailing_zeros(w));
        }
        for (Pair& w : found.weights) {
            w = shifted_right(w, zeros);
        }
        made.set = number(std::move(found), share);
        out.push_back(made);
        return true;
    }

    size_t cells() const {
        size_t n = 0;
        for (const Choices& s : sets) {
            n += size_t{1} << choice_bits(s.weights.size());
        }
        return n;
    }

    // EventPlan.choices, EventPlan.factors and the cells of the sets, which start at the cell `first`.
    void write(int64_t first, uint64_t* cells, std::vector<int64_t>& choices, std::vector<uint64_t>& factors) const {
        size_t n = 0;
        for (const Choices& s : sets) {
            n += s.residues.size();
        }
        choices.reserve(4 * sets.size());
        factors.reserve(n);
        // Sources of other effects often have the same weights.
        std::unordered_multimap<uint64_t, std::pair<const std::vector<Pair>*, const uint64_t*>> known;
        for (const Choices& s : sets) {
            const int bits = choice_bits(s.weights.size());
            choices.insert(choices.end(), {bits, first, static_cast<int64_t>(factors.size()), static_cast<int64_t>(s.rank)});
            factors.insert(factors.end(), s.residues.begin(), s.residues.end());
            const uint64_t h = hash(s.weights);
            const auto [at, end] = known.equal_range(h);
            const auto old = std::find_if(at, end, [&](const auto& k) { return *k.second.first == s.weights; });
            if (old != end) {
                std::copy_n(old->second.second, size_t{2} << bits, cells);
            } else {
                write_choice_table(s.weights, cells);
                known.emplace(h, std::pair{&s.weights, cells});
            }
            cells += size_t{2} << bits;
            first += int64_t{1} << bits;
        }
    }

private:
    static uint64_t hash(const std::vector<Pair>& weights) {
        uint64_t h = weights.size();
        for (const Pair w : weights) {
            h = (h ^ w.lo) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 32;
            h = (h ^ w.hi) * 0xD6E8FEB86659FD93ull;
            h ^= h >> 29;
        }
        return h;
    }

    int32_t number(Choices&& found, bool share) {
        const auto next = static_cast<int32_t>(sets.size());
        if (share) {
            uint64_t h = hash(found.weights);
            for (const uint32_t x : found.residues) {
                h = (h ^ x) * 0x9E3779B97F4A7C15ull;
                h ^= h >> 32;
            }
            const auto [at, end] = numbers_.equal_range(h);
            const auto old = std::find_if(at, end, [&](const auto& k) { return sets[static_cast<size_t>(k.second)] == found; });
            if (old != end) {
                return old->second;
            }
            numbers_.emplace(h, next);
        }
        sets.push_back(std::move(found));
        return next;
    }

    TableReader reader_;
    std::unordered_multimap<uint64_t, int32_t> numbers_;
};

// The parts of a FiredPlan that say which rows of its table an event of a mechanism stands for: the native twin of _Effects of
// sdim._poisson_fired.
class TableEffects {
public:
    std::vector<int64_t> ptr{0}, effects, rows;
    std::vector<uint64_t> cells;
    // Of each table and responses: the rate of its events without effect, whether every shot without an effect has one, and the
    // value steps of an event with and without effect.
    struct Zero {
        Three rate{};
        bool every = false;
        int32_t steps = 0, zero_steps = 0;
    };
    std::vector<Zero> zero;

    bool add(const TableArrays& tables, size_t t, size_t r, size_t rank, const uint64_t* responses, uint64_t q) {
        Rows read;
        std::vector<int64_t> row, effect;
        std::vector<Pair> weight;
        Pair without{0, 0};
        if (!reader_.read(tables, t, r, rank, responses, q, read, [&](size_t k, Pair w, int64_t e) {
                row.push_back(static_cast<int64_t>(k));
                effect.push_back(e);
                weight.push_back(w);
                if (e < 0) {
                    without = without + w;
                }
            })) {
            return false;
        }
        size_t lists = 1 + read.found.weights.size();
        if (q == 2) {
            Three rate[16];
            if (reader_.flips(read, rate)) {
                lists = 1 + (size_t{1} << rank);
                for (int64_t& e : effect) {
                    e = e < 0 ? e : static_cast<int64_t>(TableReader::element(read.found, static_cast<size_t>(e)));
                }
            }
        }
        // The rows by effect, in order.
        std::vector<size_t> start(lists + 1, 0);
        for (size_t i = 0; i < effect.size(); ++i) {
            look_at_signals(i);
            ++start[static_cast<size_t>(effect[i] + 2)];
        }
        for (size_t i = 0; i < lists; ++i) {
            start[i + 1] += start[i];
        }
        std::vector<size_t> order(row.size()), next(start.begin(), start.end() - 1);
        for (size_t i = 0; i < row.size(); ++i) {
            look_at_signals(i);
            order[next[static_cast<size_t>(effect[i] + 1)]++] = i;
        }
        // Rates that are rounded can make an effect that no row has. Any row will do.
        size_t spare = 0;
        while (spare + 1 < lists && start[spare] == start[spare + 1]) {
            ++spare;
        }
        Zero made;
        std::vector<Pair> weights;
        for (size_t i = 0, done = 0; i < lists; ++i) {
            if (done >= kTableLook) {
                look_at_signals(0, 1);
                done = 0;
            }
            const size_t own = start[i + 1] - start[i], of = own || i == 0 ? i : spare, n = start[of + 1] - start[of];
            (i ? made.steps : made.zero_steps) |= own > 1;
            done += n + 1;
            int bits = 0;
            const auto cell = static_cast<int64_t>(cells.size() / 2);
            if (n > 1) {
                weights.clear();
                for (size_t x = start[of]; x < start[of + 1]; ++x) {
                    weights.push_back(weight[order[x]]);
                }
                bits = choice_bits(n);
                cells.resize(cells.size() + (size_t{2} << bits));
                write_choice_table(weights, cells.data() + 2 * cell);
            }
            effects.insert(effects.end(), {bits, cell, static_cast<int64_t>(rows.size())});
            for (size_t x = start[of]; x < start[of + 1]; ++x) {
                rows.push_back(row[order[x]]);
            }
        }
        ptr.push_back(static_cast<int64_t>(effects.size() / 3));
        const Pair rest = read.one - read.total;
        if (!(without == Pair{0, 0})) {
            made.every = !(without < rest);
            if (rest == Pair{0, 0}) {
                return false;
            }
            const Pair all = as_fraction(read.total + without, read.bits), some = as_fraction(read.total, read.bits);
            if (!made.every && !exact_rate_between(all.hi, all.lo, some.hi, some.lo, made.rate)) {
                made.rate = slow_rate(rest - without, rest);
            }
        }
        zero.push_back(made);
        return true;
    }

private:
    TableReader reader_;
};

}  // namespace
}  // namespace sdim_native
