// The faults of a noisy circuit for blocks of 256 shots, summed over the rows of a matrix.
//
// Row r of the matrix gives each unit fault (an X or a Z right after a noise gate) a coefficient mod q. A block
// holds sum_u M[r][u] a_u mod q for each row r and shot, where a_u is how often unit fault u happened in the shot.
// Every noise gate is a mechanism of its own, also where the matrix has nothing for it, so that the draws depend on
// the noise of the circuit and on the state of the block alone and never on the matrix.
//
// A source that includes this header is compiled with -ffp-contract=off, as geo_skip.hpp asks.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "geo_skip.hpp"

namespace sdim_faults {

constexpr int64_t kShots = 256;
constexpr int64_t kWords = 4;  // of a row of a block at q = 2

// xoshiro256**.
struct Rng {
    uint64_t s[4];
    inline uint64_t next() {
        const uint64_t result = std::rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = std::rotl(s[3], 45);
        return result;
    }
};

// Nothing changes after the constructor, so that threads can share a walk. A thread needs nothing else of its own.
class FaultWalk {
public:
    // The tuples of sdim._fault_block: the noise gates (FaultGates.walk), the matrix (matrix_columns) and the tables
    // of the logarithm (skip_tables).
    FaultWalk(const nanobind::tuple& gates, const nanobind::tuple& columns, const nanobind::tuple& logs) {
        namespace nb = nanobind;
        need(gates.size() == 11 && columns.size() == 4 && logs.size() == 7);
        q_ = nb::cast<int64_t>(gates[0]);
        need(q_ >= 2 && q_ < (int64_t{1} << 31) && (q_ == 2 || q_ % 2 == 1));
        const uint64_t q = static_cast<uint64_t>(q_);
        lemire_ = (uint64_t{1} << 32) % q;
        if (q_ != 2) {
            uint32_t inv = 1;  // of q mod 2**32, by Newton's steps
            for (int i = 0; i < 5; ++i) inv *= 2 - static_cast<uint32_t>(q) * inv;
            nprime_ = 0u - inv;
        }
        read_logs(logs);
        read_tables(gates);
        read_columns(columns);
        read_gates(gates);
    }

    int64_t dimension() const { return q_; }
    int64_t num_rows() const { return rows_; }
    int64_t num_unit_faults() const { return static_cast<int64_t>(col_.size()) - 1; }

    // The block whose generator starts at `state`. `after` is the generator past the last draw, and may be `state`.
    // At q = 2, shot s of row r is bit s & 63 of out[4 * r + (s >> 6)].
    void block(const uint64_t* state, uint64_t* out, uint64_t* after) const {
        if (q_ != 2) throw std::logic_error("FaultWalk: bit planes are for q = 2");
        if (rows_) std::memset(out, 0, static_cast<size_t>(rows_ * kWords) * sizeof(uint64_t));
        walk(state, after, Planes{*this, out});
    }

    // The same at the other q, with shot s of row r in out[256 * r + s].
    void block(const uint64_t* state, uint32_t* out, uint64_t* after) const {
        if (q_ == 2) throw std::logic_error("FaultWalk: digits are for q > 2");
        if (rows_) std::memset(out, 0, static_cast<size_t>(rows_ * kShots) * sizeof(uint32_t));
        walk(state, after, Digits{*this, out});
    }

private:
    struct Gate {
        double p;
        uint32_t first, count;  // its unit faults
        int32_t table;          // or -1
    };
    struct Bin {
        int64_t first, size, total;  // its gates, and the coins of a block
        double pmax, lk, inv, per_size;
    };
    struct Table {
        int64_t row0, rows, coef0;
        uint64_t thresh;
    };
    struct Entry {
        uint32_t row, value;  // the value is in Montgomery form at odd q
    };

    struct Planes {
        const FaultWalk& w;
        uint64_t* const out;
        // Unit fault u happened once in shot s.
        void add(uint32_t u, int64_t s, uint64_t) const {
            for (size_t e = w.col_[u]; e < w.col_[u + 1]; ++e)
                out[kWords * static_cast<size_t>(w.entry_[e].row) + static_cast<size_t>(s >> 6)] ^= uint64_t{1} << (s & 63);
        }
        // Each gate of these happened in every shot, and each coefficient is a fair coin.
        void always(Rng& rng, const Gate& g) const {
            for (uint32_t u = g.first; u < g.first + g.count; ++u)
                for (int64_t k = 0; k < kWords; ++k) {
                    const uint64_t bits = rng.next();
                    for (size_t e = w.col_[u]; e < w.col_[u + 1]; ++e)
                        out[kWords * static_cast<size_t>(w.entry_[e].row) + static_cast<size_t>(k)] ^= bits;
                }
        }
        // `free` is the draw of the skip after the gate, whose low 11 bits the skip does not read.
        void uniform(Rng&, const Gate& g, int64_t s, uint64_t free) const {
            for (uint64_t bits = free & ((uint64_t{1} << g.count) - 1); bits; bits &= bits - 1)
                add(g.first + static_cast<uint32_t>(std::countr_zero(bits)), s, 1);
        }
    };

    struct Digits {
        const FaultWalk& w;
        uint32_t* const out;
        void add(uint32_t u, int64_t s, uint64_t a) const {
            const uint32_t q = static_cast<uint32_t>(w.q_);
            for (size_t e = w.col_[u]; e < w.col_[u + 1]; ++e) {
                uint32_t& to = out[kShots * static_cast<size_t>(w.entry_[e].row) + static_cast<size_t>(s)];
                const uint32_t y = to + w.product(a, w.entry_[e].value);
                to = y >= q ? y - q : y;
            }
        }
        void always(Rng& rng, const Gate& g) const {
            for (int64_t s = 0; s < kShots; ++s) uniform(rng, g, s, 0);
        }
        void uniform(Rng& rng, const Gate& g, int64_t s, uint64_t) const {
            bool half = false;
            uint64_t low = 0;
            for (uint32_t u = g.first; u < g.first + g.count; ++u) {
                uint64_t prod;
                do {
                    uint64_t x = low;
                    if (!half) {
                        const uint64_t r = rng.next();
                        x = r >> 32;
                        low = r & 0xFFFFFFFFu;
                    }
                    half = !half;
                    prod = x * static_cast<uint64_t>(w.q_);
                } while ((prod & 0xFFFFFFFFu) < w.lemire_);
                if (const uint64_t a = prod >> 32) add(u, s, a);
            }
        }
    };

    int64_t q_ = 0, rows_ = 0;
    uint64_t lemire_ = 0;
    uint32_t nprime_ = 0;
    sdim_geo::Tables logs_{};
    std::vector<Gate> gates_, always_;
    std::vector<Bin> bins_;
    std::vector<Table> tables_;
    std::vector<uint64_t> keep_;
    std::vector<int64_t> alias_, coef_;
    std::vector<size_t> col_;
    std::vector<Entry> entry_;

    static void need(bool ok) {
        if (!ok) throw nanobind::value_error("FaultWalk: arrays that do not fit together");
    }

    template <typename T>
    static std::vector<T> copy(nanobind::handle a) {
        using View = nanobind::ndarray<const T, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;
        const auto v = nanobind::cast<View>(a);
        return v.shape(0) ? std::vector<T>(v.data(), v.data() + v.shape(0)) : std::vector<T>();
    }

    template <typename Out>
    void walk(const uint64_t* state, uint64_t* after, const Out& to) const {
        Rng rng{{state[0], state[1], state[2], state[3]}};
        for (const Gate& g : always_) {
            if (g.table < 0) to.always(rng, g);
            else
                for (int64_t s = 0; s < kShots; ++s) table(rng, g, s, to);
        }
        for (const Bin& b : bins_) {
            // The coins of a bin in the order of the shots, and in a shot in the order of the gates.
            for (int64_t pos = skip(rng.next(), b, b.total); pos < b.total;) {
                const int64_t s = shot_of(b, pos);
                const Gate& g = gates_[static_cast<size_t>(b.first + pos - s * b.size)];
                const bool fires = !(g.p < b.pmax) ||
                    (static_cast<double>(rng.next() >> 11) + 0.5) * (1.0 / 9007199254740992.0) * b.pmax < g.p;
                const uint64_t r = rng.next();
                pos += 1 + skip(r, b, b.total - 1 - pos);
                if (!fires) continue;
                if (g.table < 0) to.uniform(rng, g, s, r);
                else table(rng, g, s, to);
            }
        }
        std::copy(rng.s, rng.s + 4, after);
    }

    // A row of the table of the gate, by Vose's alias method.
    template <typename Out>
    void table(Rng& rng, const Gate& g, int64_t s, const Out& to) const {
        const Table& t = tables_[static_cast<size_t>(g.table)];
        int64_t row = 0;
        if (t.rows > 1) {
            uint64_t prod;
            do prod = (rng.next() >> 32) * static_cast<uint64_t>(t.rows);
            while ((prod & 0xFFFFFFFFu) < t.thresh);
            row = static_cast<int64_t>(prod >> 32);
            if (rng.next() >= keep_[static_cast<size_t>(t.row0 + row)]) row = alias_[static_cast<size_t>(t.row0 + row)];
        }
        const int64_t* const a = coef_.data() + t.coef0 + row * static_cast<int64_t>(g.count);
        for (uint32_t k = 0; k < g.count; ++k)
            if (a[k]) to.add(g.first + k, s, static_cast<uint64_t>(a[k]));
    }

    int64_t skip(uint64_t r, const Bin& b, int64_t limit) const {
        const uint64_t t = r >> 11;
        const uint64_t n = t < (uint64_t{1} << 52) ? 2 * t + 1 : 2 * (t + (t & 1));
        const double x = sdim_geo::ln_fast(logs_, n) * b.inv;
        const double delta = (x + std::fabs(b.inv)) * sdim_geo::kMargin;
        if (x - delta >= static_cast<double>(limit)) return limit;
        double f = sdim_geo::floor_exact(x);
        if (!(x - f > delta && (f + 1.0) - x > delta)) f = sdim_geo::skip_exact(logs_, n, b.lk);
        return f >= static_cast<double>(limit) ? limit : static_cast<int64_t>(f);
    }

    static int64_t shot_of(const Bin& b, int64_t pos) {
        int64_t s = static_cast<int64_t>(static_cast<double>(pos) * b.per_size);
        while (s * b.size > pos) --s;
        while ((s + 1) * b.size <= pos) ++s;
        return s;
    }

    // a * v / 2**32 mod q.
    uint32_t product(uint64_t a, uint32_t v) const {
        const uint64_t prod = a * v;
        const uint64_t m = static_cast<uint32_t>(static_cast<uint32_t>(prod) * nprime_);
        const uint64_t x = (prod + m * static_cast<uint64_t>(q_)) >> 32;
        return static_cast<uint32_t>(x >= static_cast<uint64_t>(q_) ? x - static_cast<uint64_t>(q_) : x);
    }

    void read_logs(const nanobind::tuple& logs) {
        const auto fill = [&](size_t i, double* to, size_t n) {
            const auto v = copy<double>(logs[i]);
            need(v.size() == n && std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); }));
            std::copy(v.begin(), v.end(), to);
        };
        fill(0, logs_.ln_c, 256);
        fill(1, logs_.ln_c_lo, 256);
        fill(2, logs_.inv_c, 256);
        fill(3, logs_.inv_k_hi, 12);
        fill(4, logs_.inv_k_lo, 12);
        logs_.ln2 = nanobind::cast<double>(logs[5]);
        logs_.ln2_lo = nanobind::cast<double>(logs[6]);
        need(std::isfinite(logs_.ln2) && std::isfinite(logs_.ln2_lo));
    }

    void read_tables(const nanobind::tuple& gates) {
        const auto rows = copy<int64_t>(gates[7]);
        keep_ = copy<uint64_t>(gates[8]);
        alias_ = copy<int64_t>(gates[9]);
        coef_ = copy<int64_t>(gates[10]);
        need(alias_.size() == keep_.size());
        for (int64_t a : coef_) need(a >= 0 && a < q_);
        int64_t slot = 0, coef = 0;
        need(rows.size() % 2 == 0);
        for (size_t t = 0; t < rows.size(); t += 2) {
            const int64_t n = rows[t], width = rows[t + 1];
            need(n >= 1 && n < (int64_t{1} << 32) && n <= static_cast<int64_t>(keep_.size()) - slot && width >= 1 && width <= 4 &&
                 n * width <= static_cast<int64_t>(coef_.size()) - coef);
            for (int64_t k = slot; k < slot + n; ++k) need(alias_[static_cast<size_t>(k)] >= 0 && alias_[static_cast<size_t>(k)] < n);
            tables_.push_back({slot, n, coef, (uint64_t{1} << 32) % static_cast<uint64_t>(n)});
            width_.push_back(width);
            slot += n;
            coef += n * width;
        }
    }

    void read_columns(const nanobind::tuple& columns) {
        rows_ = nanobind::cast<int64_t>(columns[0]);
        const auto ptr = copy<int64_t>(columns[1]), row = copy<int64_t>(columns[2]), value = copy<int64_t>(columns[3]);
        need(rows_ >= 0 && rows_ < (int64_t{1} << 31) && row.size() == value.size());
        need(!ptr.empty() && ptr.size() < std::numeric_limits<uint32_t>::max() && ptr[0] == 0 &&
             std::is_sorted(ptr.begin(), ptr.end()) && ptr.back() == static_cast<int64_t>(row.size()));
        col_.assign(ptr.begin(), ptr.end());
        entry_.reserve(row.size());
        for (size_t e = 0; e < row.size(); ++e) {
            need(row[e] >= 0 && row[e] < rows_ && value[e] > 0 && value[e] < q_);
            const uint64_t v = static_cast<uint64_t>(value[e]);
            entry_.push_back({static_cast<uint32_t>(row[e]), static_cast<uint32_t>(q_ == 2 ? v : (v << 32) % static_cast<uint64_t>(q_))});
        }
    }

    void read_gates(const nanobind::tuple& gates) {
        const auto p = copy<double>(gates[1]);
        const auto first = copy<int64_t>(gates[2]), count = copy<int64_t>(gates[3]), table = copy<int64_t>(gates[4]);
        const auto end = copy<int64_t>(gates[5]);
        const auto lk = copy<double>(gates[6]);
        const size_t n = p.size();
        need(first.size() == n && count.size() == n && table.size() == n && lk.size() == end.size());
        const auto gate = [&](size_t i) {
            need(count[i] >= 1 && count[i] <= 4 && first[i] >= 0 && first[i] <= num_unit_faults() - count[i]);
            need(table[i] >= -1 && table[i] < static_cast<int64_t>(tables_.size()));
            need(table[i] < 0 || width_[static_cast<size_t>(table[i])] == count[i]);
            return Gate{p[i], static_cast<uint32_t>(first[i]), static_cast<uint32_t>(count[i]), static_cast<int32_t>(table[i])};
        };
        int64_t from = 0;
        for (size_t b = 0; b < end.size(); ++b) {
            const int64_t size = end[b] - from;
            need(size > 0 && end[b] <= static_cast<int64_t>(n) && end[b] < (int64_t{1} << 40) && lk[b] < 0.0 && std::isfinite(lk[b]));
            double pmax = 0;
            for (int64_t i = from; i < end[b]; ++i) {
                const Gate g = gate(static_cast<size_t>(i));
                need(g.p > 0.0 && g.p < 1.0);
                pmax = std::max(pmax, g.p);
                gates_.push_back(g);
            }
            bins_.push_back({from, size, size * kShots, pmax, lk[b], 1.0 / lk[b], 1.0 / static_cast<double>(size)});
            from = end[b];
        }
        for (size_t i = static_cast<size_t>(from); i < n; ++i) always_.push_back(gate(i));
    }

    std::vector<int64_t> width_;  // the coefficients in a row of each table
};

}  // namespace sdim_faults
