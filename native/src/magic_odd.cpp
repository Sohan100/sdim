// The walk of sdim.dem._sample_chunks_magic at odd q, for whole blocks of 256 shots: the same draws
// in the same order, so the rows are the same bytes. This file is compiled with -ffp-contract=off,
// as every file that includes geo_skip.hpp.
#include "magic_odd.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "geo_skip.hpp"
#include "numpy_out.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64_2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U64 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U64_2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Rows = nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu>;

constexpr int64_t kShots = 256;
constexpr uint64_t kLow32 = 0xFFFFFFFFull;
constexpr uint32_t kObs = 0x80000000u;

struct Rng {
    uint64_t s0, s1, s2, s3;
    inline uint64_t next() {
        const uint64_t result = std::rotl(s1 * 5, 7) * 9;
        const uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = std::rotl(s3, 45);
        return result;
    }
};

// sdim.dem._open_unit.
inline double open_unit(uint64_t r) { return (static_cast<double>(r >> 11) + 0.5) * (1.0 / 9007199254740992.0); }

struct Mechanism {
    double p;
    uint32_t gen_lo, gen_hi;  // its generators
    int32_t table;            // or -1
};

struct Bin {
    int64_t first, size, total;  // its mechanisms, and the coins of a block
    double pmax, lk, inv, per_size;
};

// The entries lo .. chain of a generator go to the row, those chain .. hi to the chain totals.
struct Generator {
    uint32_t lo, chain, hi;
};

struct Table {
    int64_t row0, rows, coef0, rank;
    uint64_t thresh;
};

struct Term {
    int64_t run, w, a;
};

class OddWalk {
public:
    OddWalk(const nb::tuple& bins, const nb::tuple& walk, const nb::tuple& axes, const nb::tuple& logs, int64_t nd) : nd_(nd) {
        if (bins.size() != 6 || walk.size() != 8 || axes.size() != 18 || logs.size() != 7)
            throw nb::value_error("MagicOddWalk: arguments of the wrong form");
        read_logs(logs);
        read_axes(axes);
        read_walk(bins, walk);
    }

    int64_t num_rows() const { return n_real_; }

    // Whether the arrays can hold blocks lo .. hi - 1 from row 0 on.
    bool fits(const Rows& det, const Rows& obs, int64_t blocks) const {
        const auto a = det.dtype(), b = obs.dtype();
        const auto integer = [](const nb::dlpack::dtype& t) {
            return t.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int) || t.code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt);
        };
        const int top = a.bits - (a.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int));
        return integer(a) && a == b && a.lanes == 1 && (top >= 31 || (q_ - 1) >> top == 0) &&
               static_cast<int64_t>(det.shape(1)) == nd_ && static_cast<int64_t>(obs.shape(1)) == n_real_ - nd_ &&
               static_cast<int64_t>(det.shape(0)) >= blocks * kShots && static_cast<int64_t>(obs.shape(0)) >= blocks * kShots;
    }

    template <typename T>
    void rows(const uint64_t* states, int64_t lo, int64_t hi, T* det, T* obs) const {
        const int64_t no = n_real_ - nd_;
        Scratch at(*this);
        for (int64_t c = lo; c < hi; ++c) {
            T* const d = det + c * kShots * nd_;
            T* const o = obs + c * kShots * no;
            std::memset(d, 0, static_cast<size_t>(kShots * nd_) * sizeof(T));
            std::memset(o, 0, static_cast<size_t>(kShots * no) * sizeof(T));
            block<T, false>(states + 4 * c, at, [&](int64_t s, T** row) {
                row[0] = d + s * nd_;
                row[1] = o + s * no;
            }, [](int64_t, bool, bool) {});
        }
    }

    // The kept shots of blocks lo .. hi - 1: their number, and the places and rows of those in which a fault fired.
    template <typename T>
    int64_t kept(const uint64_t* states, int64_t lo, int64_t hi, const uint8_t* masked, std::vector<int64_t>& places,
                 std::vector<T>& out) const {
        Scratch at(*this);
        at.masks(*this, masked);
        std::vector<T> acc(static_cast<size_t>(n_real_));
        int64_t n = 0;
        for (int64_t c = lo; c < hi; ++c) {
            int64_t next = 0;  // the first shot not counted yet
            block<T, true>(states + 4 * c, at, [&](int64_t, T** row) {
                row[0] = acc.data();
                row[1] = acc.data() + nd_;
            }, [&](int64_t s, bool stays, bool touched) {
                n += s - next;
                next = s + 1;
                if (stays) {
                    if (touched) {
                        places.push_back(n);
                        out.insert(out.end(), acc.begin(), acc.end());
                    }
                    ++n;
                }
                if (touched) std::fill(acc.begin(), acc.end(), T{0});
            });
            n += kShots - next;
        }
        return n;
    }

private:
    int64_t q_ = 0, nd_ = 0, n_real_ = 0;
    uint64_t thresh_ = 0;
    uint32_t nprime_ = 0;
    sdim_geo::Tables logs_{};
    std::vector<Mechanism> mechs_, always_;
    std::vector<Bin> bins_;
    std::vector<Generator> gens_;
    std::vector<uint32_t> target_, value_;  // of the entries: a detector, kObs | an observable, or a chain position
    std::vector<Table> tables_;
    std::vector<uint64_t> tab_keep_, tab_coef_;
    std::vector<int64_t> tab_alias_;
    int64_t inv2_ = 0, lam_ = 0, n_cols_ = 0;
    std::vector<int64_t> ch_end_, run_of_, run_start_, run_end_, prefix_, net_runs_, run_live_, run_phase_, img_ptr_,
        img_tgt_, img_val_, kap_ptr_, kap_col_, kap_val_;

    struct Scratch {
        explicit Scratch(const OddWalk& w)
            : next(w.bins_.size()), words((w.bins_.size() + 63) / 64), active(static_cast<size_t>(kShots) * words),
              total(w.ch_end_.size()), seen(w.ch_end_.size()), touched(w.ch_end_.size()),
              terms(2 * w.ch_end_.size() + w.run_start_.size() + 1), coin(static_cast<size_t>(w.n_cols_)),
              drawn(static_cast<size_t>(w.n_cols_), -1) {}

        // Weight 1 for a masked detector that no axis touches, 2**32 for another masked one.
        void masks(const OddWalk& w, const uint8_t* masked) {
            weight[0].assign(static_cast<size_t>(w.nd_), 0);
            weight[1].assign(static_cast<size_t>(w.n_real_ - w.nd_), 0);
            for (int64_t t = 0; t < w.nd_; ++t) weight[0][t] = masked[t] != 0;
            for (int64_t t : w.img_tgt_)
                if (t < w.nd_ && weight[0][t] == 1) {
                    weight[0][t] = int64_t{1} << 32;
                    moving.push_back(t);
                }
        }

        std::vector<int64_t> next;
        size_t words;
        std::vector<uint64_t> active;  // per shot, the bins whose next candidate is in it
        uint64_t any[kShots / 64]{};   // the shots with such a bin
        std::vector<int64_t> total;
        std::vector<uint8_t> seen;
        std::vector<uint32_t> touched;
        std::vector<Term> terms;
        std::vector<int64_t> coin, drawn;
        std::vector<int64_t> weight[2], moving;
        int64_t shot = 0;
        size_t n_touched = 0;
        int64_t nonzero = 0;

        void visit(int64_t s, size_t b) {
            active[static_cast<size_t>(s) * words + (b >> 6)] |= uint64_t{1} << (b & 63);
            any[s >> 6] |= uint64_t{1} << (s & 63);
        }
    };

    inline int64_t skip(uint64_t r, const Bin& b, int64_t limit) const {
        const uint64_t t = r >> 11;
        const uint64_t n = t < (uint64_t{1} << 52) ? 2 * t + 1 : 2 * (t + (t & 1));
        const double x = sdim_geo::ln_fast(logs_, n) * b.inv;
        const double delta = (x + std::fabs(b.inv)) * sdim_geo::kMargin;
        if (x - delta >= static_cast<double>(limit)) return limit;
        double f = sdim_geo::floor_exact(x);
        if (!(x - f > delta && (f + 1.0) - x > delta)) f = sdim_geo::skip_exact(logs_, n, b.lk);
        return f >= static_cast<double>(limit) ? limit : static_cast<int64_t>(f);
    }

    static inline int64_t shot_of(const Bin& b, int64_t pos) {
        int64_t s = static_cast<int64_t>(static_cast<double>(pos) * b.per_size);
        while (s * b.size > pos) --s;
        while ((s + 1) * b.size <= pos) ++s;
        return s;
    }

    // a * v / 2**32 mod q.
    inline uint32_t product(uint64_t a, uint32_t v) const {
        const uint64_t prod = a * v;
        const uint64_t m = static_cast<uint32_t>(static_cast<uint32_t>(prod) * nprime_);
        const uint64_t x = (prod + m * static_cast<uint64_t>(q_)) >> 32;
        return static_cast<uint32_t>(x >= static_cast<uint64_t>(q_) ? x - static_cast<uint64_t>(q_) : x);
    }

    template <typename T, bool Kept>
    inline void add(Scratch& at, T* const* row, const Generator& g, uint64_t a) const {
        const uint32_t *const tgt = target_.data(), *const val = value_.data();
        const int64_t q = q_;
        for (uint32_t e = g.lo; e < g.chain; ++e) {
            const uint32_t t = tgt[e] & ~kObs, side = tgt[e] >> 31;
            T* const to = row[side] + t;
            const int64_t old = static_cast<int64_t>(*to);
            int64_t y = old + product(a, val[e]);
            y -= y >= q ? q : 0;
            if constexpr (Kept) at.nonzero += at.weight[side][t] * (static_cast<int64_t>(y != 0) - static_cast<int64_t>(old != 0));
            *to = static_cast<T>(y);
        }
        for (uint32_t e = g.chain; e < g.hi; ++e) {
            const uint32_t t = tgt[e];
            if (!at.seen[t]) {
                at.seen[t] = 1;
                at.touched[at.n_touched++] = t;
            }
            int64_t y = at.total[t] + product(a, val[e]);
            at.total[t] = y >= q ? y - q : y;
        }
    }

    template <typename T, bool Kept>
    inline void fire(Scratch& at, Rng& rng, T* const* row, const Mechanism& m) const {
        if (m.table >= 0) [[unlikely]] {
            const Table& tab = tables_[static_cast<size_t>(m.table)];
            int64_t alt = 0;
            if (tab.rows > 1) {
                uint64_t prod;
                do prod = (rng.next() >> 32) * static_cast<uint64_t>(tab.rows);
                while ((prod & kLow32) < tab.thresh);
                alt = static_cast<int64_t>(prod >> 32);
                if (rng.next() >= tab_keep_[static_cast<size_t>(tab.row0 + alt)]) alt = tab_alias_[static_cast<size_t>(tab.row0 + alt)];
            }
            const uint64_t* a = tab_coef_.data() + tab.coef0 + alt * tab.rank;
            for (uint32_t g = m.gen_lo; g < m.gen_hi; ++g, ++a)
                if (*a) add<T, Kept>(at, row, gens_[g], *a);
            return;
        }
        bool half = false;
        uint64_t low = 0;
        for (uint32_t g = m.gen_lo; g < m.gen_hi; ++g) {
            uint64_t prod;
            do {
                uint64_t x;
                if (half) {
                    x = low;
                } else {
                    const uint64_t r = rng.next();
                    x = r >> 32;
                    low = r & kLow32;
                }
                half = !half;
                prod = x * static_cast<uint64_t>(q_);
            } while ((prod & kLow32) < thresh_);
            if (const uint64_t a = prod >> 32) add<T, Kept>(at, row, gens_[g], a);
        }
    }

    // sdim.dem._chain_terms. Sets the totals of the touched positions back to 0.
    size_t chain_terms(Scratch& at) const {
        uint32_t* const list = at.touched.data();
        const size_t nt = at.n_touched;
        std::sort(list, list + nt);
        size_t n = 0;
        for (size_t i = 0; i < nt;) {
            const int64_t end = ch_end_[list[i]];
            int64_t total = 0;
            while (i < nt && list[i] < end) {
                const int64_t a = list[i];
                total += at.total[a];
                if (total >= q_) total -= q_;
                at.total[a] = 0;
                at.seen[a] = 0;
                const int64_t stop = i + 1 < nt && list[i + 1] < end ? list[i + 1] : end;
                ++i;
                if (!total) continue;
                const int64_t first = run_of_[a], last = run_of_[stop - 1];
                const auto put = [&](int64_t r, int64_t w) {
                    w %= q_;
                    if (w < 0) w += q_;
                    if (w && run_live_[r]) at.terms[n++] = {r, w, total};
                };
                put(first, prefix_[first == last ? stop : run_end_[first]] - prefix_[a]);
                if (last == first) continue;
                if (last > first + 1)
                    for (auto r = std::lower_bound(net_runs_.begin(), net_runs_.end(), first + 1); r != net_runs_.end() && *r < last; ++r)
                        put(*r, prefix_[run_end_[*r]] - prefix_[run_start_[*r]]);
                put(last, prefix_[stop] - prefix_[run_start_[last]]);
            }
        }
        at.n_touched = 0;
        return n;
    }

    inline void draw_coins(Scratch& at, Rng& rng, int64_t run) const {
        for (int64_t e = kap_ptr_[run]; e < kap_ptr_[run + 1]; ++e) {
            const int64_t k = kap_col_[e];
            if (at.drawn[k] == at.shot) continue;
            at.drawn[k] = at.shot;
            uint64_t prod;
            do prod = (rng.next() >> 32) * static_cast<uint64_t>(q_);
            while ((prod & kLow32) < thresh_);
            at.coin[k] = static_cast<int64_t>(prod >> 32);
        }
    }

    // sdim.dem._rotate.
    template <typename T>
    void rotate(Scratch& at, Rng& rng, T* const* row) const {
        const size_t n = chain_terms(at);
        const int64_t q = q_;
        for (size_t i = 0; i < n; ++i) {
            const auto [r, w, a] = at.terms[i];
            draw_coins(at, rng, r);
            int64_t acc = (a * inv2_) % q + run_phase_[r];
            if (acc >= q) acc -= q;
            for (int64_t e = kap_ptr_[r]; e < kap_ptr_[r + 1]; ++e) {
                acc += kap_val_[e] * at.coin[kap_col_[e]] % q;
                if (acc >= q) acc -= q;
            }
            const int64_t c = lam_ * w % q * a % q * acc % q;
            if (!c) continue;
            for (int64_t e = img_ptr_[r]; e < img_ptr_[r + 1]; ++e) {
                const int64_t t = img_tgt_[e];
                T* const to = t < nd_ ? row[0] + t : row[1] + (t - nd_);
                const int64_t y = static_cast<int64_t>(*to) + c * img_val_[e] % q;
                *to = static_cast<T>(y >= q ? y - q : y);
            }
        }
    }

    // One block. `start(s, row)` gives the rows of shot s, and `end(s, stays, touched)` takes each shot with a
    // candidate, where `touched` tells whether a fault fired in it.
    template <typename T, bool Kept, typename Start, typename End>
    void block(const uint64_t* state, Scratch& at, Start&& start, End&& end) const {
        Rng rng{state[0], state[1], state[2], state[3]};
        const size_t n_bins = bins_.size();
        for (size_t b = 0; b < n_bins; ++b) {
            const Bin& bin = bins_[b];
            at.next[b] = skip(rng.next(), bin, bin.total);
            if (at.next[b] < bin.total) at.visit(shot_of(bin, at.next[b]), b);
        }
        const bool always = !always_.empty();
        T* row[2];
        for (int64_t s = 0; s < kShots; ++s) {
            if (!always) {
                // The next shot with a candidate.
                size_t w = static_cast<size_t>(s >> 6);
                uint64_t left = at.any[w] >> (s & 63) << (s & 63);
                while (!left && ++w < kShots / 64) left = at.any[w];
                if (!left) break;
                s = static_cast<int64_t>(64 * w) + std::countr_zero(left);
            }
            start(s, row);
            ++at.shot;
            at.nonzero = 0;
            bool touched = always;
            for (const Mechanism& m : always_) fire<T, Kept>(at, rng, row, m);
            uint64_t* const words = at.active.data() + static_cast<size_t>(s) * at.words;
            for (size_t w = 0; w < at.words; ++w) {
                uint64_t bits = words[w];
                words[w] = 0;
                for (; bits; bits &= bits - 1) {
                    const size_t b = 64 * w + static_cast<size_t>(std::countr_zero(bits));
                    const Bin& bin = bins_[b];
                    const int64_t stop = (s + 1) * bin.size;
                    int64_t pos = at.next[b];
                    while (pos < stop) {
                        const Mechanism& m = mechs_[static_cast<size_t>(bin.first + pos - (stop - bin.size))];
                        const bool fires = !(m.p < bin.pmax) || open_unit(rng.next()) * bin.pmax < m.p;
                        pos += 1 + skip(rng.next(), bin, bin.total - 1 - pos);
                        if (!fires) continue;
                        touched = true;
                        fire<T, Kept>(at, rng, row, m);
                    }
                    at.next[b] = pos;
                    if (pos < bin.total) at.visit(shot_of(bin, pos), b);
                }
            }
            bool stays = true;
            if constexpr (Kept) {
                // The value of a detector that no axis touches is final here. A rejected shot still takes its coins.
                stays = at.nonzero == 0;
                if ((at.nonzero & static_cast<int64_t>(kLow32)) && at.n_touched) {
                    const size_t n = chain_terms(at);
                    for (size_t i = 0; i < n; ++i) draw_coins(at, rng, at.terms[i].run);
                }
            }
            if (at.n_touched) {
                rotate(at, rng, row);
                if constexpr (Kept) {
                    stays = true;
                    for (int64_t t : at.moving) stays &= row[0][t] == 0;
                }
            }
            end(s, stays, touched);
        }
        std::fill(at.any, at.any + kShots / 64, 0);
    }

    static void need(bool ok) {
        if (!ok) throw nb::value_error("MagicOddWalk: arrays that do not fit together");
    }

    static std::vector<int64_t> copy(nb::handle a) {
        const auto v = nb::cast<I64>(a);
        return {v.data(), v.data() + v.shape(0)};
    }

    void read_logs(const nb::tuple& logs) {
        const auto fill = [&](size_t i, double* to, size_t n) {
            const auto a = nb::cast<F64>(logs[i]);
            need(a.shape(0) == n);
            std::copy(a.data(), a.data() + n, to);
        };
        fill(0, logs_.ln_c, 256);
        fill(1, logs_.ln_c_lo, 256);
        fill(2, logs_.inv_c, 256);
        fill(3, logs_.inv_k_hi, 12);
        fill(4, logs_.inv_k_lo, 12);
        logs_.ln2 = nb::cast<double>(logs[5]);
        logs_.ln2_lo = nb::cast<double>(logs[6]);
    }

    static void need_ptr(const std::vector<int64_t>& ptr, size_t rows, size_t entries) {
        need(ptr.size() == rows + 1 && ptr[0] == 0 && std::is_sorted(ptr.begin(), ptr.end()) &&
             ptr.back() == static_cast<int64_t>(entries));
    }

    static void need_below(const std::vector<int64_t>& v, int64_t end) {
        for (int64_t x : v) need(x >= 0 && x < end);
    }

    void read_axes(const nb::tuple& axes) {
        n_real_ = nb::cast<int64_t>(axes[0]);
        inv2_ = nb::cast<int64_t>(axes[1]);
        lam_ = nb::cast<int64_t>(axes[2]);
        std::vector<int64_t>* const to[14] = {&ch_end_, &run_of_, &run_start_, &run_end_, &prefix_, &net_runs_, &run_live_,
                                              &run_phase_, &img_ptr_, &img_tgt_, &img_val_, &kap_ptr_, &kap_col_, &kap_val_};
        for (size_t i = 0; i < 14; ++i) *to[i] = copy(axes[i + 3]);
        n_cols_ = nb::cast<int64_t>(axes[17]);
        const int64_t n = static_cast<int64_t>(ch_end_.size()), runs = static_cast<int64_t>(run_start_.size());
        need(nd_ >= 0 && n_real_ >= nd_ && n_real_ < (int64_t{1} << 31) && n < (int64_t{1} << 31) && n_cols_ >= 0);
        need(run_of_.size() == ch_end_.size() && prefix_.size() == ch_end_.size() + 1);
        // Without axes run_end still holds the end of the last run, 0.
        need((run_end_.size() == run_start_.size() || (n == 0 && runs == 0)) && run_live_.size() == run_start_.size() && run_phase_.size() == run_start_.size());
        need_ptr(img_ptr_, static_cast<size_t>(runs), img_tgt_.size());
        need_ptr(kap_ptr_, static_cast<size_t>(runs), kap_col_.size());
        need(img_val_.size() == img_tgt_.size() && kap_val_.size() == kap_col_.size());
        for (int64_t i = 0; i < n; ++i) need(ch_end_[i] > i && ch_end_[i] <= n && run_of_[i] >= 0 && run_of_[i] < runs);
        // A shot has room for two terms per position and one per run, so each run is listed once.
        for (size_t i = 0; i < net_runs_.size(); ++i) need(net_runs_[i] >= 0 && net_runs_[i] < runs && (!i || net_runs_[i] > net_runs_[i - 1]));
        need_below(run_start_, n + 1);
        need_below(run_end_, n + 1);
        need_below(img_tgt_, n_real_);
        need_below(kap_col_, n_cols_);
    }

    void read_walk(const nb::tuple& bins, const nb::tuple& walk) {
        q_ = nb::cast<int64_t>(walk[1]);
        need(q_ >= 3 && q_ % 2 == 1 && q_ < (int64_t{1} << 31));
        thresh_ = nb::cast<uint64_t>(walk[2]);
        const uint64_t nprime = nb::cast<uint64_t>(walk[3]);
        need(thresh_ == (uint64_t{1} << 32) % static_cast<uint64_t>(q_) && nprime <= kLow32 &&
             static_cast<uint32_t>(nprime * static_cast<uint64_t>(q_)) == ~uint32_t{0});
        nprime_ = static_cast<uint32_t>(nprime);
        need(inv2_ >= 0 && inv2_ < q_ && lam_ >= 0 && lam_ < q_);
        need_below(run_phase_, q_);
        need_below(img_val_, q_);
        need_below(kap_val_, q_);

        const auto tab_info = nb::cast<I64_2>(walk[4]);
        const auto keep = nb::cast<U64>(walk[5]);
        const auto coef = nb::cast<U64>(walk[7]);
        tab_keep_.assign(keep.data(), keep.data() + keep.shape(0));
        tab_alias_ = copy(walk[6]);
        tab_coef_.assign(coef.data(), coef.data() + coef.shape(0));
        need(tab_alias_.size() == tab_keep_.size());
        for (size_t i = 0; i < tab_info.shape(0); ++i) {
            need(tab_info.shape(1) == 5);
            const int64_t* const t = tab_info.data() + 5 * i;
            need(t[0] >= 0 && t[1] >= 1 && t[2] >= 0 && t[3] >= 0 && t[1] <= static_cast<int64_t>(kLow32) &&
                 (t[1] == 1 || t[0] + t[1] <= static_cast<int64_t>(tab_keep_.size())) &&
                 t[3] <= static_cast<int64_t>(tab_coef_.size()) && t[2] + t[1] * t[3] <= static_cast<int64_t>(tab_coef_.size()));
            if (t[1] > 1)
                for (int64_t k = 0; k < t[1]; ++k) need(tab_alias_[t[0] + k] >= 0 && tab_alias_[t[0] + k] < t[1]);
            tables_.push_back({t[0], t[1], t[2], t[3], static_cast<uint64_t>(t[4])});
        }
        for (uint64_t a : tab_coef_) need(a < static_cast<uint64_t>(q_));

        const auto ptr = copy(bins[0]);
        const auto pmax = nb::cast<F64>(bins[1]), lk = nb::cast<F64>(bins[2]);
        const auto info = nb::cast<I64_2>(bins[3]);
        const auto always = copy(bins[5]);
        const int64_t n_mech = static_cast<int64_t>(info.shape(0));
        need(ptr.size() == pmax.shape(0) + 1 && lk.shape(0) == pmax.shape(0) && (n_mech == 0 || info.shape(1) == 2));
        need(ptr[0] == 0 && std::is_sorted(ptr.begin(), ptr.end()) && ptr.back() == n_mech && n_mech < (int64_t{1} << 40));
        const auto read = [&](const auto& pack) {
            const auto* const v = pack.data();
            const int64_t size = static_cast<int64_t>(pack.shape(0));
            for (int64_t k = 0; k < n_mech; ++k)
                mechs_.push_back(mechanism(v, size, info.data()[2 * k], std::bit_cast<double>(info.data()[2 * k + 1])));
            for (int64_t off : always) always_.push_back(mechanism(v, size, off, 1.0));
        };
        nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> narrow;
        if (nb::try_cast(walk[0], narrow, false)) read(narrow);
        else read(nb::cast<I64>(walk[0]));
        for (size_t b = 0; b < pmax.shape(0); ++b) {
            const int64_t n = ptr[b + 1] - ptr[b];
            const double l = lk.data()[b];
            need(n > 0 && l < 0.0);
            bins_.push_back({ptr[b], n, n * kShots, pmax.data()[b], l, 1.0 / l, 1.0 / static_cast<double>(n)});
        }
    }

    template <typename V>
    Mechanism mechanism(const V* pack, int64_t size, int64_t at, double p) {
        need(at >= 0 && at < size);
        int64_t count = pack[at++];
        int32_t table = -1;
        if (count < 0) {
            need(-count <= static_cast<int64_t>(tables_.size()));
            table = static_cast<int32_t>(-count - 1);
            count = tables_[static_cast<size_t>(table)].rank;
        }
        const size_t first = gens_.size();
        std::vector<std::pair<uint32_t, uint32_t>> chain;
        for (int64_t g = 0; g < count; ++g) {
            need(at < size);
            const int64_t n = pack[at++];
            need(n >= 0 && n <= (size - at) / 2 && target_.size() + static_cast<size_t>(n) < std::numeric_limits<uint32_t>::max());
            const uint32_t lo = static_cast<uint32_t>(target_.size());
            chain.clear();
            for (int64_t e = 0; e < n; ++e, at += 2) {
                const int64_t t = pack[at], v = pack[at + 1];
                need(t >= 0 && t < n_real_ + static_cast<int64_t>(ch_end_.size()) && v >= 0 && v < q_);
                if (t >= n_real_) {
                    chain.emplace_back(static_cast<uint32_t>(t - n_real_), static_cast<uint32_t>(v));
                    continue;
                }
                target_.push_back(t < nd_ ? static_cast<uint32_t>(t) : kObs | static_cast<uint32_t>(t - nd_));
                value_.push_back(static_cast<uint32_t>(v));
            }
            const uint32_t mid = static_cast<uint32_t>(target_.size());
            for (const auto& [t, v] : chain) {
                target_.push_back(t);
                value_.push_back(v);
            }
            gens_.push_back({lo, mid, static_cast<uint32_t>(target_.size())});
        }
        return {p, static_cast<uint32_t>(first), static_cast<uint32_t>(gens_.size()), table};
    }
};

void check_states(const U64_2& states, int64_t lo, int64_t hi) {
    if (states.shape(1) != 4 || lo < 0 || hi < lo || static_cast<int64_t>(states.shape(0)) < hi)
        throw nb::value_error("MagicOddWalk: the states do not cover the blocks");
}

// Calls f with a zero of the unsigned type of this many bits.
template <typename F>
auto with_type(int bits, F&& f) {
    switch (bits) {
        case 8: return f(uint8_t{0});
        case 16: return f(uint16_t{0});
        case 32: return f(uint32_t{0});
        case 64: return f(uint64_t{0});
        default: throw nb::value_error("MagicOddWalk: rows of a type that it does not write");
    }
}

bool odd_rows(const OddWalk& w, U64_2 states, int64_t lo, int64_t hi, Rows det, Rows obs) {
    check_states(states, lo, hi);
    if (!w.fits(det, obs, hi)) return false;
    with_type(det.dtype().bits, [&](auto zero) {
        using T = decltype(zero);
        T *const d = static_cast<T*>(det.data()), *const o = static_cast<T*>(obs.data());
        nb::gil_scoped_release release;
        w.rows<T>(states.data(), lo, hi, d, o);
        return true;
    });
    return true;
}

nb::object odd_kept(const OddWalk& w, U64_2 states, int64_t lo, int64_t hi,
                    nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> masked, int64_t nd, int bits) {
    check_states(states, lo, hi);
    if (static_cast<int64_t>(masked.shape(0)) != nd) throw nb::value_error("MagicOddWalk: a mask of the wrong size");
    return with_type(bits, [&](auto zero) -> nb::object {
        using T = decltype(zero);
        std::vector<int64_t> places;
        std::vector<T> rows;
        int64_t kept;
        {
            nb::gil_scoped_release release;
            kept = w.kept<T>(states.data(), lo, hi, masked.data(), places, rows);
        }
        const size_t n = places.size();
        return nb::make_tuple(kept, sdim_native::numpy_array<int64_t>(std::move(places)),
                              sdim_native::numpy_array<T>(std::move(rows), n, static_cast<size_t>(w.num_rows())));
    });
}

}  // namespace

void sdim_native::register_magic_odd(nb::module_& m) {
    nb::class_<OddWalk>(m, "MagicOddWalk", "What the walk of a magic model at odd q reads: its mechanisms and axes.")
        .def(nb::init<const nb::tuple&, const nb::tuple&, const nb::tuple&, const nb::tuple&, int64_t>(), "bins"_a, "walk"_a,
             "axes"_a, "logs"_a, "nd"_a)
        .def("rows", &odd_rows, "states"_a.noconvert(), "lo"_a, "hi"_a, "det"_a.noconvert(), "obs"_a.noconvert(),
             "Writes blocks lo .. hi - 1 of 256 shots into rows 256 * lo onwards. False if the arrays do not fit.")
        .def("kept", &odd_kept, "states"_a.noconvert(), "lo"_a, "hi"_a, "masked"_a.noconvert(), "nd"_a, "bits"_a,
             "The shots of blocks lo .. hi - 1 in which every masked detector is 0: (their number, the places among "
             "them of those in which a fault fired, the rows of these).");
}
