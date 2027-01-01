// The walk of sdim.dem._sample_chunks_magic at every q and for a model of any size, for whole blocks of 256 shots: the same draws
// in the same order, so the rows are the same bytes. This file is compiled with -ffp-contract=off,
// as every file that includes geo_skip.hpp.
#include "magic_shots.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#include "dem_walk.hpp"
#include "fork_lock.hpp"
#include "geo_skip.hpp"
#include "magic_correction.hpp"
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
constexpr uint32_t kNone = 0xFFFFFFFFu;
constexpr double kStoreCost = 0.3;  // of an entry that `alone` reads, against one that a shot reads
constexpr int kFreeBits = 11;  // sdim.dem._SKIP_FREE_BITS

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

// The draws of an `Rng`, made some at a time with the logarithm that each one has as a skip. This pays where most draws
// are skips.
class Draws {
public:
    explicit Draws(sdim_walk::Logs logs) : logs_(logs) {}

    void start(const uint64_t* state) {
        if (end_) expect_ = made_ - (end_ - at_);
        rng_ = {state[0], state[1], state[2], state[3]};
        at_ = end_ = made_ = 0;
    }
    inline uint64_t next() {
        if (at_ == end_) [[unlikely]] fill();
        return draw_[at_++];
    }
    void pass(int64_t n) {
        while (n > end_ - at_) {
            n -= end_ - at_;
            fill();
        }
        at_ += n;
    }
    double log() const { return log_[at_ - 1]; }  // of the last draw

private:
    static constexpr int64_t kRoom = 1024, kStep = 64;
    sdim_walk::Logs logs_;
    Rng rng_{};
    int64_t at_ = 0, end_ = 0, made_ = 0;  // `made_` counts the draws of the block
    int64_t expect_ = 0;                   // the draws of the block before
    alignas(sdim_walk::kScalarStackAlignment) uint64_t draw_[kRoom];
    alignas(sdim_walk::kScalarStackAlignment) double log_[kRoom];

    [[gnu::noinline]] void fill() {
        const int64_t left = expect_ + expect_ / 16 - made_;
        end_ = std::clamp((left + 7) & ~int64_t{7}, kStep, kRoom);
        for (int64_t i = 0; i < end_; ++i) draw_[i] = rng_.next();
        logs_(draw_, log_, end_);
        made_ += end_;
        at_ = 0;
    }
};

// sdim.dem._open_unit.
inline double open_unit(uint64_t r) { return (static_cast<double>(r >> 11) + 0.5) * (1.0 / 9007199254740992.0); }

struct Mechanism {
    double p;
    uint32_t gen_lo, gen_hi;  // its generators
    int32_t table;            // or -1
    uint32_t chained;         // bit j: its generator j reaches the chains
};

// A shot in which a masked detector is not 0, from a few words per candidate. Each masked detector has a random word,
// and the key of a generator is the XOR of the words of its detectors. So a shot whose keys do not XOR to 0 has a
// masked detector that is not 0. For a shot whose keys do, the walk makes the row. The low half of a key is that
// of the detectors that no axis touches.
struct Keys {
    static constexpr int kInline = 4;
    using Row = std::array<uint64_t, kInline>;
    std::vector<uint8_t> masked;
    std::vector<Row> row;         // of the first generators of each mechanism
    std::vector<uint64_t> later;  // of every generator, where a mechanism has more of them
};

// How many coins a rejected shot takes at q = 2, for a model with at most 64 coins and short chains. The positions of
// each chain are bits of one word, and a table has the coins that each set of flipped positions reads.
// `chain_terms` also ends a term at a position that two faults flip back. At the start of a run that changes no
// coin. Inside a run it can, so the table does not serve such a shot.
struct Counts {
    struct Chain {
        uint32_t table;      // where its sets start
        uint8_t shift, size;  // its bits
    };
    size_t words = 0;
    std::vector<uint64_t> flips;  // `words` for each generator
    std::vector<uint64_t> inside;  // the bits of the positions that do not start a run
    std::vector<Chain> chain;     // of each bit
    std::vector<uint64_t> coins;
    // The number of a shot in which one mechanism alone reaches the chains, for its first four generators, or
    // kUnknown until a shot has needed it.
    static constexpr uint8_t kUnknown = 255;
    std::unique_ptr<std::atomic<uint8_t>[]> alone;
};

struct Fired {
    uint32_t mechanism, coins;
};

struct Bin {
    int64_t first, size, total;  // its mechanisms, and the coins of a block
    double pmax, lk, inv, per_size;
};

// The entries lo .. chain of a generator go to the row, those chain .. hi to the chain totals.
struct Generator {
    uint32_t lo, chain, hi;
};

// Bit-packed rows: eight values a byte.
struct Packed {
    uint8_t byte;
};

inline void flip_bit(Packed* row, int64_t t) { row[t >> 3].byte ^= static_cast<uint8_t>(1u << (t & 7)); }

struct Table {
    int64_t row0, rows, coef0, rank;
    uint64_t thresh;
};

struct Term {
    int64_t run, w, a;
};

// At q = 2, the rotation of a shot in which one generator alone reaches the chains (section 27 of
// sdim/tableau/MAGIC.md): list 0 has the targets that flip in any case, list 1 + j those that flip with the j-th
// coin that the shot draws.
struct Alone {
    std::vector<uint32_t> end, target;
    size_t coins() const { return end.size() - 1; }
};

class ShotWalk {
public:
    ShotWalk(const nb::tuple& bins, const nb::tuple& walk, const nb::tuple& axes, const nb::tuple& logs, int64_t nd,
             const std::string& isa) : isa_(isa), nd_(nd), batch_(sdim_walk::logs_with(isa)) {
        if (!batch_) throw nb::value_error("MagicShotWalk: call dem_walk_tables first");
        if (bins.size() != 6 || walk.size() != 8 || axes.size() != 18 || logs.size() != 7)
            throw nb::value_error("MagicShotWalk: arguments of the wrong form");
        q_ = nb::cast<int64_t>(walk[1]);
        read_logs(logs);
        read_axes(axes);
        read_walk(bins, walk);
        if (q_ == 2) {
            alone_ = std::make_unique<std::atomic<const Alone*>[]>(gens_.size());
            wait_ = std::make_unique<std::atomic<int64_t>[]>(gens_.size());
        }
    }

    ShotWalk(const sdim_native::TGateRows& a, const std::string& isa)
        : isa_(isa), q_(a.q), nd_(a.nd), n_real_(a.width), batch_(sdim_walk::logs_with(isa)) {
        if (!batch_) throw nb::value_error("MagicShotWalk: call dem_walk_tables first");
        need(q_ >= 3 && q_ % 2 && q_ < (int64_t{1} << 31));
        logs_ = sdim_native::walk_logs();
        // The same constants as _chain_arrays and _packed_arrays. For the
        // qubit walk the axes are bits, so it retains its own constructor.
        inv2_ = (q_ + 1) / 2;
        lam_ = q_ == 3 ? 2 : 1;
        n_cols_ = a.gauges;
        const auto to = axis_arrays();
        for (size_t i = 0; i < to.size(); ++i)
            to[i]->assign(a.axes[i].begin(), a.axes[i].end());
        check_axes();
        uint32_t inverse = 1;
        for (int i = 0; i < 5; ++i) inverse *= 2 - static_cast<uint32_t>(q_) * inverse;
        read_constants((uint64_t{1} << 32) % static_cast<uint64_t>(q_), uint32_t{0} - inverse);
        read_bins(a.ptr, a.pmax, a.keep, a.info, a.always, a.pack);
    }

    ~ShotWalk() {
        if (alone_)
            for (size_t g = 0; g < gens_.size(); ++g) delete alone_[g].load(std::memory_order_relaxed);
    }
    ShotWalk(const ShotWalk&) = delete;
    ShotWalk& operator=(const ShotWalk&) = delete;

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
            }, [](int64_t, bool) {});
        }
    }

    // Whether the lanes of dem_walk.cpp are faster than `rows`. A shot with a term costs more there, since `rows` keeps the
    // rotations of single faults, and a candidate costs less. The faults that alone have a term are about 0.02 of the
    // candidates for surface codes with T gates, and 0.35 for cultivation.
    bool lanes_pay() const {
        if (!lanes_fit()) return false;
        const sdim_walk::WideAxes axes = wide_axes();
        const auto from = sdim_walk::chain_ends(axes);
        const double most = candidates_ / kShots / 8;
        double turning = 0;
        std::array<std::array<uint64_t, 8>, 64> sums{};
        for (const Mechanism& m : mechs_) {
            if (!m.chained) continue;
            const uint32_t gens = m.gen_hi - m.gen_lo;
            if (gens > 6) return false;
            int64_t terms = 0;
            for (uint32_t g = 0; g < gens; ++g) {
                std::array<uint64_t, 8> one{};
                const Generator& e = gens_[m.gen_lo + g];
                for (uint32_t i = e.chain; i < e.hi; ++i) {
                    if (!(value_[i] & 1)) continue;
                    const size_t t = target_[i];
                    for (size_t w = 0; w < 4; ++w) one[w] ^= from[t][w];
                    one[4 + (t >> 6)] |= uint64_t{1} << (t & 63);
                }
                for (uint32_t b = 0; b < 1u << g; ++b) {
                    auto& sum = sums[b | 1u << g];
                    for (size_t w = 0; w < 8; ++w) sum[w] = w < 4 ? sums[b][w] ^ one[w] : sums[b][w] | one[w];
                    terms += axes.turns(sum.data());
                }
            }
            turning += m.p * static_cast<double>(terms) / (1u << gens);
            if (turning > most) return false;
        }
        return true;
    }

    // Lets the lanes draw the rows, `plan` being the DemWalkPlan of the same arrays. False when they do not take the model.
    bool widen(nb::handle plan, const nb::tuple& bins) {
        if (wide_) return true;
        if (!lanes_fit()) return false;
        const auto ptr = nb::cast<I64>(bins[0]);
        const auto pmax = nb::cast<F64>(bins[1]), keep = nb::cast<F64>(bins[2]);
        wide_ = sdim_walk::wide_plan(plan, sdim_walk::span_of<const int64_t, 1>(ptr), sdim_walk::span_of<const double, 1>(pmax),
                                     sdim_walk::span_of<const double, 1>(keep), 0, wide_axes(), nd_, n_real_);
        return wide_ != nullptr;
    }

    // `rows` in lanes, also for bit-packed rows (item = 0).
    void lanes(const uint64_t* states, int64_t n, const sdim_walk::WideRows& rows) const {
        Scratch at(*this);
        struct Self {
            const ShotWalk* walk;
            Scratch* at;
        } self{this, &at};
        const auto turn = [&]<typename T>(T) {
            return sdim_walk::WideTurn{&self, [](void* s, const uint64_t* active, const uint64_t* touched, void* source,
                                                 uint64_t (*next)(void*), uint8_t* det, uint8_t* obs) {
                const Self& me = *static_cast<Self*>(s);
                struct {
                    void* source;
                    uint64_t (*draw)(void*);
                    uint64_t next() { return draw(source); }
                } rng{source, next};
                T* const row[2] = {reinterpret_cast<T*>(det), reinterpret_cast<T*>(obs)};
                me.walk->template rotate_active<T>(*me.at, rng, row, active, touched);
            }};
        };
        const auto draw = [&](auto zero) { sdim_walk::wide_rows(wide_.get(), states, n, rows, turn(zero), isa_); };
        switch (rows.item) {
            case 1: return draw(uint8_t{0});
            case 2: return draw(uint16_t{0});
            case 4: return draw(uint32_t{0});
            case 8: return draw(uint64_t{0});
            default: return draw(Packed{});
        }
    }

    bool has_lanes() const { return wide_ != nullptr; }
    int64_t num_detectors() const { return nd_; }

    // The kept shots of one whole block, for calls that take parts of it.
    struct Tail {
        const ShotWalk* walk;
        int bits;                     // of a value
        uint64_t gone[4];             // the shots that are not kept
        std::vector<int64_t> places;  // of the rows among the kept shots
        std::vector<uint8_t> rows;    // those that are not zero

        // The number of kept shots before shot s.
        int64_t before(int64_t s) const {
            int64_t n = s;
            for (int w = 0; w < 4 && 64 * w < s; ++w) {
                const int64_t left = s - 64 * w;
                n -= std::popcount(left >= 64 ? gone[w] : gone[w] & ((uint64_t{1} << left) - 1));
            }
            return n;
        }
    };

    // The kept shots of blocks lo .. hi - 1: their number, and the places and rows of those that are not zero. It leaves
    // out the first `skip` shots of the first block and the shots from `stop` on of the last one.
    template <typename T>
    int64_t kept(const uint64_t* states, int64_t lo, int64_t hi, const uint8_t* masked, std::vector<int64_t>& places,
                 std::vector<T>& out, int64_t skip, int64_t stop, const Tail* head, Tail* tail) const {
        Scratch at(*this);
        at.masks(*this, masked);
        const std::shared_ptr<const Keys> keys = keys_of(masked, at, hi - lo);
        std::vector<T> acc(static_cast<size_t>(n_real_));
        int64_t n = 0;
        const size_t width = static_cast<size_t>(n_real_);
        if (head) {
            const int64_t from = head->before(skip), to = head->before(hi - lo == 1 ? stop : kShots);
            for (size_t i = 0; i < head->places.size(); ++i) {
                if (head->places[i] < from || head->places[i] >= to) continue;
                places.push_back(head->places[i] - from);
                out.resize(out.size() + width);
                std::memcpy(out.data() + out.size() - width, head->rows.data() + i * width * sizeof(T), width * sizeof(T));
            }
            n = to - from;
        }
        for (int64_t c = head ? lo + 1 : lo; c < hi; ++c) {
            Tail* const whole = c == hi - 1 ? tail : nullptr;
            int64_t stayed = 0, seen = 0;  // of the kept shots of this block, and the shots up to here
            int64_t next = c == lo ? skip : 0;  // the first shot not counted yet
            const int64_t first = next, past = c == hi - 1 ? stop : kShots;
            const auto start = [&](int64_t, T** row) {
                row[0] = acc.data();
                row[1] = acc.data() + nd_;
            };
            const auto end = [&](int64_t s, bool stays) {
                const bool counts = s >= first && s < past;
                if (whole) {
                    stayed += s - seen;
                    seen = s + 1;
                    if (!stays) {
                        whole->gone[s >> 6] |= uint64_t{1} << (s & 63);
                    } else {
                        if (at.filled) {
                            whole->places.push_back(stayed);
                            const auto* const bytes = reinterpret_cast<const uint8_t*>(acc.data());
                            whole->rows.insert(whole->rows.end(), bytes, bytes + sizeof(T) * width);
                        }
                        ++stayed;
                    }
                }
                if (counts) {
                    n += s - next;
                    next = s + 1;
                }
                if (stays && counts) {
                    if (at.filled) {
                        places.push_back(n);
                        out.insert(out.end(), acc.begin(), acc.end());
                    }
                    ++n;
                }
                if (at.filled) std::fill(acc.begin(), acc.end(), T{0});
            };
            if (keys) block<T, true, true>(states + 4 * c, at, start, end, keys.get());
            else block<T, true>(states + 4 * c, at, start, end);
            n += past - next;
        }
        return n;
    }

private:
    std::string isa_;
    std::shared_ptr<const void> wide_;  // the lanes, see `widen`
    int64_t q_ = 0, nd_ = 0, n_real_ = 0;
    sdim_walk::Logs batch_;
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
    std::vector<std::pair<uint32_t, uint32_t>> chain_;  // of the generator that `mechanism` reads
    int64_t inv2_ = 0, lam_ = 0, n_cols_ = 0;
    bool keyed_ = false;     // whether `Keys` can stand for the shots of this model
    mutable std::unique_ptr<const Counts> counts_;  // made with the first keys, null where the model does not fit
    double candidates_ = 0;  // of a block
    mutable sdim_native::ForkLock key_lock_;
    mutable std::shared_ptr<const Keys> keys_;  // of the last mask
    mutable std::vector<uint8_t> key_mask_;     // the mask of the last calls without keys, and their candidates
    mutable double key_work_ = 0;
    sdim_magic::AnyCorrection correction_;  // at q = 2
    std::unique_ptr<std::atomic<const Alone*>[]> alone_;  // for each generator at q = 2, made once that pays
    std::unique_ptr<std::atomic<int64_t>[]> wait_;        // its shots until then, 0 before the first one
    std::vector<int64_t> ch_end_, run_of_, run_start_, run_end_, prefix_, net_runs_, run_live_, run_phase_, img_ptr_,
        img_tgt_, img_val_, kap_ptr_, kap_col_, kap_val_;

    struct Scratch {
        explicit Scratch(const ShotWalk& w)
            : draws(w.batch_), next(w.bins_.size()), words((w.bins_.size() + 63) / 64), active(static_cast<size_t>(kShots) * words),
              total(w.ch_end_.size()), seen(w.ch_end_.size()), touched(w.ch_end_.size()),
              terms(2 * w.ch_end_.size() + w.run_start_.size() + 1), coin(static_cast<size_t>(w.n_cols_)),
              drawn(static_cast<size_t>(w.n_cols_), -1),
              odd(w.q_ == 2 ? terms.size() : 0) {
            if (w.q_ == 2) correction = w.correction_.scratch();
        }

        // Weight 1 for a masked detector that no axis touches, 2**32 for another masked one.
        void masks(const ShotWalk& w, const uint8_t* masked) {
            weight[0].assign(static_cast<size_t>(w.nd_), 0);
            weight[1].assign(static_cast<size_t>(w.n_real_ - w.nd_), 0);
            for (int64_t t = 0; t < w.nd_; ++t) weight[0][t] = masked[t] != 0;
            for (int64_t t : w.img_tgt_)
                if (t < w.nd_ && weight[0][t] == 1) weight[0][t] = int64_t{1} << 32;
        }

        Draws draws;
        std::vector<int64_t> next;
        size_t words;
        std::vector<uint64_t> active;  // per shot, the bins whose next candidate is in it
        uint64_t any[kShots / 64]{};   // the shots with such a bin
        std::vector<int64_t> total;
        std::vector<uint8_t> seen;
        std::vector<uint32_t> touched;
        std::vector<Term> terms;
        std::vector<int64_t> coin, drawn, place;
        std::vector<uint8_t> mark;
        std::vector<Fired> fired;     // of the shot
        std::vector<uint64_t> flips;  // the positions that a rejected shot flips
        std::vector<uint32_t> odd;  // at q = 2, the runs of the odd terms
        sdim_magic::AnyCorrection::Scratch correction;
        std::vector<int64_t> weight[2];
        int64_t shot = 0;
        size_t n_touched = 0;
        uint32_t first = kNone;  // at q = 2, the generator that reached the chains when no other one has. Its entries wait
        int64_t nonzero = 0;  // the masked detectors of the shot that are not 0, with their weights
        int64_t filled = 0;   // its detectors and observables that are not 0

        void changed(int side, int64_t t, int64_t from, int64_t to) {
            const int64_t more = static_cast<int64_t>(to != 0) - static_cast<int64_t>(from != 0);
            nonzero += weight[side][static_cast<size_t>(t)] * more;
            filled += more;
        }

        void visit(int64_t s, size_t b) {
            active[static_cast<size_t>(s) * words + (b >> 6)] |= uint64_t{1} << (b & 63);
            any[s >> 6] |= uint64_t{1} << (s & 63);
        }
    };

    // The keys for a mask, or null where the walk does without. Making them reads every entry of the model once, so
    // the calls with this mask come to that many candidates first.
    std::shared_ptr<const Keys> keys_of(const uint8_t* masked, Scratch& at, int64_t blocks) const {
        if (!keyed_) return nullptr;
        const size_t nd = static_cast<size_t>(nd_);
        const std::lock_guard<sdim_native::ForkLock> hold(key_lock_);
        if (keys_ && std::equal(masked, masked + nd, keys_->masked.begin())) return keys_;
        if (key_mask_.size() != nd || !std::equal(masked, masked + nd, key_mask_.begin())) {
            key_mask_.assign(masked, masked + nd);
            key_work_ = 0;
        }
        key_work_ += static_cast<double>(blocks) * candidates_;
        if (key_work_ < static_cast<double>(target_.size())) return nullptr;
        if (!keys_) counts_ = counts(at);
        auto made = std::make_shared<Keys>();
        made->masked = key_mask_;
        Rng rng{0x9E3779B97F4A7C15ull, 0xBF58476D1CE4E5B9ull, 0x94D049BB133111EBull, 0x2545F4914F6CDD1Dull};
        std::vector<uint64_t> word(nd);
        for (size_t t = 0; t < nd; ++t) {
            const uint64_t x = rng.next();
            word[t] = !at.weight[0][t] ? 0 : at.weight[0][t] == 1 ? x : x & ~kLow32;
        }
        std::vector<uint64_t> key(gens_.size());
        for (size_t g = 0; g < gens_.size(); ++g)
            for (uint32_t e = gens_[g].lo; e < gens_[g].chain; ++e)
                if (!(target_[e] & kObs)) key[g] ^= word[target_[e]];
        bool more = false;
        made->row.resize(mechs_.size());
        for (size_t m = 0; m < mechs_.size(); ++m) {
            const size_t n = mechs_[m].gen_hi - mechs_[m].gen_lo;
            for (size_t j = 0; j < std::min<size_t>(n, Keys::kInline); ++j) made->row[m][j] = key[mechs_[m].gen_lo + j];
            more |= n > Keys::kInline;
        }
        if (more) made->later = std::move(key);
        return keys_ = std::move(made);
    }

    std::unique_ptr<const Counts> counts(Scratch& at) const {
        constexpr int64_t kLongest = 12, kSets = 1 << 14;
        const int64_t n = static_cast<int64_t>(ch_end_.size());
        if (!n || n_cols_ > 64) return nullptr;
        auto made = std::make_unique<Counts>();
        std::vector<int64_t> bit(static_cast<size_t>(n));
        int64_t used = 0;
        for (int64_t a = 0; a < n; a = ch_end_[a]) {
            const int64_t size = ch_end_[a] - a;
            if (size > kLongest) return nullptr;
            if (used % 64 + size > 64) used += 64 - used % 64;
            const size_t table = made->coins.size();
            if (table + (size_t{1} << size) > kSets) return nullptr;
            made->chain.resize(static_cast<size_t>(used + size));
            for (int64_t i = 0; i < size; ++i) {
                if (ch_end_[a + i] != ch_end_[a]) return nullptr;
                bit[a + i] = used + i;
                made->chain[used + i] = {static_cast<uint32_t>(table), static_cast<uint8_t>(used % 64), static_cast<uint8_t>(size)};
            }
            used += size;
            for (uint32_t set = 0; set < uint32_t{1} << size; ++set) {
                for (uint32_t left = set; left; left &= left - 1) {
                    const uint32_t t = static_cast<uint32_t>(a + std::countr_zero(left));
                    at.seen[t] = 1;
                    at.total[t] = 1;
                    at.touched[at.n_touched++] = t;
                }
                uint64_t coins = 0;
                const size_t terms = chain_terms(at);
                for (size_t i = 0; i < terms; ++i)
                    if (at.terms[i].w != 2)
                        for (int64_t e = kap_ptr_[at.terms[i].run]; e < kap_ptr_[at.terms[i].run + 1]; ++e) coins |= uint64_t{1} << kap_col_[e];
                made->coins.push_back(coins);
            }
        }
        made->alone = std::make_unique<std::atomic<uint8_t>[]>(16 * mechs_.size());
        for (size_t i = 0; i < 16 * mechs_.size(); ++i) made->alone[i].store(Counts::kUnknown, std::memory_order_relaxed);
        made->words = (made->chain.size() + 63) / 64;
        // A term that covers a run in the middle reads it only if it is one of `net_runs_`.
        bool whole = true;
        for (size_t r = 0; r < run_start_.size(); ++r)
            whole &= !run_live_[r] || (prefix_[run_end_[r]] - prefix_[run_start_[r]]) % 4 == 0 ||
                     std::binary_search(net_runs_.begin(), net_runs_.end(), static_cast<int64_t>(r));
        made->inside.resize(made->words);
        for (int64_t a = 0; a < n; ++a)
            if (!whole || run_start_[run_of_[a]] != a) made->inside[bit[a] / 64] |= uint64_t{1} << (bit[a] % 64);
        made->flips.resize(gens_.size() * made->words);
        for (size_t g = 0; g < gens_.size(); ++g)
            for (uint32_t e = gens_[g].chain; e < gens_[g].hi; ++e)
                made->flips[g * made->words + bit[target_[e]] / 64] ^= uint64_t{1} << (bit[target_[e]] % 64);
        return made;
    }

    // The number of coins that a shot with these flipped positions reads. Clears them.
    static int64_t coins_of(const Counts& law, uint64_t* flips) {
        uint64_t coins = 0;
        for (size_t w = 0; w < law.words; ++w)
            while (flips[w]) {
                const Counts::Chain& c = law.chain[64 * w + static_cast<size_t>(std::countr_zero(flips[w]))];
                const uint64_t set = (flips[w] >> c.shift) & ((uint64_t{1} << c.size) - 1);
                coins |= law.coins[c.table + set];
                flips[w] ^= set << c.shift;
            }
        return std::popcount(coins);
    }

    // The sum of the keys of a candidate with these coins.
    static inline uint64_t key_of(const Keys& keys, const Mechanism& m, size_t at, uint32_t coins) {
        const Keys::Row& row = keys.row[at];
        const auto on = [coins](uint32_t j) { return uint64_t{0} - ((coins >> j) & 1); };
        uint64_t key = (row[0] & on(0)) ^ (row[1] & on(1)) ^ (row[2] & on(2)) ^ (row[3] & on(3));
        for (uint32_t g = m.gen_lo + Keys::kInline; g < m.gen_hi; ++g) key ^= keys.later[g] & on(g - m.gen_lo);
        return key;
    }

    // Calls f with the index of each generator of the shot among those in `some(mechanism)`.
    template <typename Some, typename F>
    inline void each_fired(const Scratch& at, size_t n, Some&& some, F&& f) const {
        for (size_t i = 0; i < n; ++i) {
            const Mechanism& m = mechs_[at.fired[i].mechanism];
            for (uint32_t coins = at.fired[i].coins & some(m); coins; coins &= coins - 1)
                f(m.gen_lo + static_cast<uint32_t>(std::countr_zero(coins)));
        }
    }

    // Goes past the coins of a rejected shot, or returns false where `counts_` does not serve it.
    inline bool pass(Scratch& at, Draws& rng, size_t n) const {
        const Counts& law = *counts_;
        std::atomic<uint8_t>* known = nullptr;
        size_t reach = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t coins = at.fired[i].coins & mechs_[at.fired[i].mechanism].chained;
            if (!coins) continue;
            ++reach;
            known = coins < 16 ? &law.alone[16 * size_t{at.fired[i].mechanism} + coins] : nullptr;
        }
        if (reach != 1) known = nullptr;
        if (known)
            if (const uint8_t count = known->load(std::memory_order_relaxed); count != Counts::kUnknown) {
                rng.pass(count);
                return true;
            }
        at.flips.assign(law.words, 0);
        uint64_t twice = 0;
        each_fired(at, n, [](const Mechanism& m) { return m.chained; }, [&](uint32_t g) {
            for (size_t w = 0; w < law.words; ++w) {
                twice |= at.flips[w] & law.flips[g * law.words + w] & law.inside[w];
                at.flips[w] ^= law.flips[g * law.words + w];
            }
        });
        if (twice) return false;
        const int64_t count = coins_of(law, at.flips.data());
        if (known) known->store(static_cast<uint8_t>(count), std::memory_order_relaxed);
        rng.pass(count);
        return true;
    }

    // The generator of a block that starts at this state.
    template <bool Keyed>
    static inline std::conditional_t<Keyed, Draws&, Rng> source(Scratch& at, const uint64_t* state) {
        if constexpr (Keyed) {
            at.draws.start(state);
            return at.draws;
        } else {
            return Rng{state[0], state[1], state[2], state[3]};
        }
    }

    static inline uint64_t skip_n(uint64_t r) {
        const uint64_t t = r >> 11;
        return t < (uint64_t{1} << 52) ? 2 * t + 1 : 2 * (t + (t & 1));
    }

    // The skip of a draw r, whose logarithm is `log`.
    inline int64_t skip(uint64_t r, double log, const Bin& b, int64_t limit) const {
        const double x = log * b.inv;
        const double delta = (x + std::fabs(b.inv)) * sdim_geo::kMargin;
        if (x - delta >= static_cast<double>(limit)) return limit;
        double f = sdim_geo::floor_exact(x);
        if (!(x - f > delta && (f + 1.0) - x > delta)) [[unlikely]] {
            f = sdim_geo::skip_exact(logs_, skip_n(r), b.lk);
        }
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
        if (q_ == 2) return v;  // a is 1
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
            if constexpr (Kept) at.changed(side, t, old, y);
            *to = static_cast<T>(y);
        }
        if (g.chain != g.hi) chain(at, g, a);
    }

    // The part of a generator that reaches the chains.
    inline void chain(Scratch& at, const Generator& g, uint64_t a) const {
        if (q_ == 2) {
            if (at.first == kNone && !at.n_touched) {
                at.first = static_cast<uint32_t>(&g - gens_.data());
                return;
            }
            settle(at);
        }
        reach(at, g, a);
    }

    // Adds the generator that waits to the totals.
    inline void settle(Scratch& at) const {
        if (at.first == kNone) return;
        reach(at, gens_[at.first], 1);
        at.first = kNone;
    }

    inline void reach(Scratch& at, const Generator& g, uint64_t a) const {
        const uint32_t *const tgt = target_.data(), *const val = value_.data();
        const int64_t q = q_;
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

    // `free` is the skip draw after the candidate, or null. At q = 2 its low bits are the first coefficients.
    template <typename T, bool Kept, typename Source>
    inline void fire(Scratch& at, Source& rng, T* const* row, const Mechanism& m, const uint64_t* free) const {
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
        uint32_t g = m.gen_lo;
        if (q_ == 2 && free)
            for (int k = 0; k < kFreeBits && g < m.gen_hi; ++k, ++g)
                if ((*free >> k) & 1) add<T, Kept>(at, row, gens_[g], 1);
        for (; g < m.gen_hi; ++g) {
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
                    // At q = 2 a term rotates by a multiple of a quarter turn.
                    const int64_t turn = q_ == 2 ? 4 : q_;
                    w %= turn;
                    if (w < 0) w += turn;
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

    template <typename Source>
    inline void draw_coins(Scratch& at, Source& rng, const Term& term) const {
        if (q_ == 2 && term.w == 2) return;  // it reads no coin
        const int64_t run = term.run;
        for (int64_t e = kap_ptr_[run]; e < kap_ptr_[run + 1]; ++e) {
            const int64_t k = kap_col_[e];
            if (at.drawn[k] == at.shot) continue;
            at.drawn[k] = at.shot;
            if (q_ == 2) {
                at.coin[k] = static_cast<int64_t>(rng.next() >> 63);
                continue;
            }
            uint64_t prod;
            do prod = (rng.next() >> 32) * static_cast<uint64_t>(q_);
            while ((prod & kLow32) < thresh_);
            at.coin[k] = static_cast<int64_t>(prod >> 32);
        }
    }

    // The rotation of generator g alone where it is stored. Else null, with the entries of g on the chains. Storing it
    // costs about as much as `wait_` shots without it, so that many go by first.
    const Alone* stored(Scratch& at, uint32_t g) const {
        if (const Alone* const made = alone_[g].load(std::memory_order_acquire)) return made;
        std::atomic<int64_t>& wait = wait_[g];
        const int64_t left = wait.load(std::memory_order_relaxed);
        if (left == 1) return &alone(at, g);
        if (left) wait.store(left - 1, std::memory_order_relaxed);
        reach(at, gens_[g], 1);
        return nullptr;
    }

    // Sets `wait_` of a generator from its n terms.
    void weigh(const Scratch& at, size_t n, uint32_t g) const {
        double direct = static_cast<double>(n), store = 1;
        for (size_t i = 0; i < n; ++i) {
            const int64_t r = at.terms[i].run;
            const double img = static_cast<double>(img_ptr_[r + 1] - img_ptr_[r]);
            const double kap = at.terms[i].w == 2 ? 0 : static_cast<double>(kap_ptr_[r + 1] - kap_ptr_[r]);
            direct += img + kap;
            store += img * (kap + 1);
        }
        wait_[g].store(2 + static_cast<int64_t>(kStoreCost * store / (direct + 1)), std::memory_order_relaxed);
    }

    // Makes the rotation of generator g alone. When two threads do, the first one stays.
    const Alone& alone(Scratch& at, uint32_t g) const {
        std::atomic<const Alone*>& slot = alone_[g];
        auto made = std::make_unique<Alone>();
        reach(at, gens_[g], 1);
        const size_t n = chain_terms(at);
        std::vector<std::vector<uint32_t>> list(1);  // of the runs whose images flip
        const auto put = [&](size_t j, int64_t r) { list[j].push_back(static_cast<uint32_t>(r)); };
        std::vector<int64_t>& place = at.place;  // of the list of a column
        place.resize(static_cast<size_t>(n_cols_), 0);
        size_t n_odd = 0;
        for (size_t i = 0; i < n; ++i) {
            const int64_t r = at.terms[i].run, eta = (4 - at.terms[i].w) & 3;
            if (eta == 2 || (((eta >> 1) ^ run_phase_[r]) & 1)) put(0, r);
            if (eta == 2) continue;
            at.odd[n_odd++] = static_cast<uint32_t>(r);
            for (int64_t e = kap_ptr_[r]; e < kap_ptr_[r + 1]; ++e) {
                int64_t& j = place[static_cast<size_t>(kap_col_[e])];
                if (!j) {
                    j = static_cast<int64_t>(list.size());
                    list.emplace_back();
                }
                put(static_cast<size_t>(j), r);
            }
        }
        for (size_t i = 0; i < n_odd; ++i)
            for (int64_t e = kap_ptr_[at.odd[i]]; e < kap_ptr_[at.odd[i] + 1]; ++e) place[static_cast<size_t>(kap_col_[e])] = 0;
        correction_(at.odd.data(), n_odd, at.correction, [&](int64_t r) { put(0, r); });
        std::vector<uint8_t>& mark = at.mark;  // 1 for a target that came up an odd number of times, 2 for an even one
        mark.resize(static_cast<size_t>(n_real_), 0);
        std::vector<uint32_t> met;
        for (const auto& runs : list) {
            met.clear();
            for (uint32_t r : runs)
                for (int64_t e = img_ptr_[r]; e < img_ptr_[r + 1]; ++e) {
                    uint8_t& m = mark[static_cast<size_t>(img_tgt_[e])];
                    if (!m) met.push_back(static_cast<uint32_t>(img_tgt_[e]));
                    m = m == 1 ? 2 : 1;
                }
            for (uint32_t t : met) {
                if (mark[t] == 1) made->target.push_back(t < nd_ ? t : kObs | static_cast<uint32_t>(t - nd_));
                mark[t] = 0;
            }
            made->end.push_back(static_cast<uint32_t>(made->target.size()));
        }
        const Alone* old = nullptr;
        if (slot.compare_exchange_strong(old, made.get(), std::memory_order_acq_rel)) return *made.release();
        return *old;
    }

    template <typename T, bool Kept, typename Source>
    void rotate_alone(Scratch& at, Source& rng, T* const* row) const {
        const uint32_t g = at.first;
        at.first = kNone;
        const Alone* const made = stored(at, g);
        if (!made) {
            const size_t n = chain_terms(at);
            if (!wait_[g].load(std::memory_order_relaxed)) weigh(at, n, g);
            return rotate_terms<T, Kept>(at, rng, row, n);
        }
        const Alone& law = *made;
        const auto flip = [&](size_t j) {
            for (uint32_t e = j ? law.end[j - 1] : 0; e < law.end[j]; ++e) {
                const uint32_t t = law.target[e] & ~kObs, side = law.target[e] >> 31;
                T& to = row[side][t];
                to ^= T{1};
                if constexpr (Kept) at.changed(static_cast<int>(side), t, to ^ T{1}, to);
            }
        };
        flip(0);
        for (size_t j = 1; j <= law.coins(); ++j)
            if (rng.next() >> 63) flip(j);
    }

    // sdim.dem._rotate_qubit.
    template <typename T, bool Kept, typename Source>
    void rotate_terms(Scratch& at, Source& rng, T* const* row, size_t n) const {
        const auto flip = [&](int64_t r) {
            for (int64_t e = img_ptr_[r]; e < img_ptr_[r + 1]; ++e) {
                const int64_t t = img_tgt_[e];
                const int side = t >= nd_;
                if constexpr (std::is_same_v<T, Packed>) {
                    flip_bit(row[side], t - side * nd_);
                } else {
                    T& to = row[side][t - side * nd_];
                    to ^= T{1};
                    if constexpr (Kept) at.changed(side, t - side * nd_, to ^ T{1}, to);
                }
            }
        };
        size_t n_odd = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto [r, w, a] = at.terms[i];
            const int64_t eta = (4 - w) & 3;
            int64_t on = 1;
            if (eta != 2) {
                draw_coins(at, rng, at.terms[i]);
                on = (eta >> 1) ^ run_phase_[r];
                for (int64_t e = kap_ptr_[r]; e < kap_ptr_[r + 1]; ++e) on ^= at.coin[kap_col_[e]];
                at.odd[n_odd++] = static_cast<uint32_t>(r);
            }
            if (on & 1) flip(r);
        }
        correction_(at.odd.data(), n_odd, at.correction, flip);
    }

    // The rotation of a shot from the positions where it is active and those that its faults touch, a bit each.
    template <typename T, typename Source>
    [[gnu::noinline]] void rotate_active(Scratch& at, Source& rng, T* const* row, const uint64_t* active, const uint64_t* touched) const {
        ++at.shot;
        int64_t start = 0;  // of the last chain seen, and its end
        int64_t stop = 0;
        const auto on = [&](int64_t i) { return static_cast<int64_t>((active[i >> 6] >> (i & 63)) & 1); };
        for (int64_t w = 0; w < 4; ++w)
            for (uint64_t v = touched[w]; v; v &= v - 1) {
                const int64_t i = 64 * w + std::countr_zero(v);
                while (stop <= i) {
                    start = stop;
                    stop = ch_end_[start];
                }
                at.total[i] = on(i) ^ (i > start ? on(i - 1) : 0);
                at.seen[i] = 1;
                at.touched[at.n_touched++] = static_cast<uint32_t>(i);
            }
        rotate_terms<T, false>(at, rng, row, chain_terms(at));
    }

    // sdim.dem._rotate.
    template <typename T, bool Kept, typename Source>
    void rotate(Scratch& at, Source& rng, T* const* row) const {
        if (q_ == 2) return rotate_terms<T, Kept>(at, rng, row, chain_terms(at));
        const size_t n = chain_terms(at);
        const int64_t q = q_;
        for (size_t i = 0; i < n; ++i) {
            const auto [r, w, a] = at.terms[i];
            draw_coins(at, rng, at.terms[i]);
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
                const int side = t >= nd_;
                T* const to = row[side] + (t - side * nd_);
                const int64_t old = static_cast<int64_t>(*to);
                int64_t y = old + c * img_val_[e] % q;
                y -= y >= q ? q : 0;
                if constexpr (Kept) at.changed(side, t - side * nd_, old, y);
                *to = static_cast<T>(y);
            }
        }
    }

    // One block. `start(s, row)` gives the rows of shot s, and `end(s, stays)` takes each shot with a
    // candidate. With keys, the walk makes the row of a shot only where they do not show that the shot is rejected.
    template <typename T, bool Kept, bool Keyed = false, typename Start, typename End>
    void block(const uint64_t* state, Scratch& at, Start&& start, End&& end, const Keys* keys = nullptr) const {
        std::conditional_t<Keyed, Draws&, Rng> rng = source<Keyed>(at, state);
        const auto log_of = [&](uint64_t r) {
            if constexpr (Keyed) return rng.log();
            else return sdim_geo::ln_fast(logs_, skip_n(r));
        };
        const size_t n_bins = bins_.size();
        for (size_t b = 0; b < n_bins; ++b) {
            const Bin& bin = bins_[b];
            const uint64_t r = rng.next();
            at.next[b] = skip(r, log_of(r), bin, bin.total);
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
            at.filled = 0;
            uint64_t key = 0;
            uint32_t chained = 0;
            size_t n_fired = 0;
            for (const Mechanism& m : always_) fire<T, Kept>(at, rng, row, m, nullptr);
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
                        const size_t which = static_cast<size_t>(bin.first + pos - (stop - bin.size));
                        const Mechanism& m = mechs_[which];
                        const bool fires = !(m.p < bin.pmax) || open_unit(rng.next()) * bin.pmax < m.p;
                        const uint64_t r = rng.next();
                        pos += 1 + skip(r, log_of(r), bin, bin.total - 1 - pos);
                        if (!fires) continue;
                        if constexpr (Keyed) {
                            const uint32_t coins = static_cast<uint32_t>(r);
                            if (n_fired == at.fired.size()) [[unlikely]] at.fired.resize(2 * n_fired + 16);
                            at.fired[n_fired++] = {static_cast<uint32_t>(which), coins};
                            key ^= key_of(*keys, m, which, coins);
                            chained |= coins & m.chained;
                        } else {
                            fire<T, Kept>(at, rng, row, m, &r);
                        }
                    }
                    at.next[b] = pos;
                    if (pos < bin.total) at.visit(shot_of(bin, pos), b);
                }
            }
            if constexpr (Keyed) {
                if (key && !chained) {
                    end(s, false);
                    continue;
                }
                if (key & kLow32) {
                    if (counts_ && pass(at, rng, n_fired)) {
                        end(s, false);
                        continue;
                    }
                    each_fired(at, n_fired, [](const Mechanism& m) { return m.chained; },
                               [&](uint32_t g) { chain(at, gens_[g], 1); });
                    at.nonzero = 1;
                } else {
                    each_fired(at, n_fired, [](const Mechanism& m) { return (uint32_t{1} << (m.gen_hi - m.gen_lo)) - 1; },
                               [&](uint32_t g) { add<T, true>(at, row, gens_[g], 1); });
                }
            }
            bool stays = true;
            if constexpr (Kept) {
                // The value of a detector that no axis touches is final here. A rejected shot still takes its coins.
                stays = at.nonzero == 0;
                if ((at.nonzero & static_cast<int64_t>(kLow32)) && at.first != kNone) {
                    const uint32_t g = at.first;
                    at.first = kNone;
                    if (const Alone* const law = stored(at, g)) {
                        for (size_t left = law->coins(); left; --left) rng.next();
                    } else {
                        const size_t n = chain_terms(at);
                        if (!wait_[g].load(std::memory_order_relaxed)) weigh(at, n, g);
                        for (size_t i = 0; i < n; ++i) draw_coins(at, rng, at.terms[i]);
                    }
                }
                if ((at.nonzero & static_cast<int64_t>(kLow32)) && at.n_touched) {
                    const size_t n = chain_terms(at);
                    for (size_t i = 0; i < n; ++i) draw_coins(at, rng, at.terms[i]);
                }
            }
            if (at.first != kNone) {
                rotate_alone<T, Kept>(at, rng, row);
                if constexpr (Kept) stays = at.nonzero == 0;
            } else if (at.n_touched) {
                rotate<T, Kept>(at, rng, row);
                if constexpr (Kept) stays = at.nonzero == 0;
            }
            end(s, stays);
        }
        std::fill(at.any, at.any + kShots / 64, 0);
    }

    static void need(bool ok) {
        if (!ok) throw nb::value_error("MagicShotWalk: arrays that do not fit together");
    }

    static std::vector<int64_t> copy(nb::handle a) {
        const auto v = nb::cast<I64>(a);
        return {v.data(), v.data() + v.shape(0)};
    }

    void read_logs(const nb::tuple& logs) {
        const auto fill = [&](size_t i, double* to, size_t n) {
            const auto a = nb::cast<F64>(logs[i]);
            need(a.shape(0) == n);
            for (size_t k = 0; k < n; ++k) need(std::isfinite(to[k] = a.data()[k]));
        };
        fill(0, logs_.ln_c, 256);
        fill(1, logs_.ln_c_lo, 256);
        fill(2, logs_.inv_c, 256);
        fill(3, logs_.inv_k_hi, 12);
        fill(4, logs_.inv_k_lo, 12);
        logs_.ln2 = nb::cast<double>(logs[5]);
        logs_.ln2_lo = nb::cast<double>(logs[6]);
        need(std::isfinite(logs_.ln2) && std::isfinite(logs_.ln2_lo));
    }

    static void need_ptr(const std::vector<int64_t>& ptr, size_t rows, size_t entries) {
        need(ptr.size() == rows + 1 && ptr[0] == 0 && std::is_sorted(ptr.begin(), ptr.end()) &&
             ptr.back() == static_cast<int64_t>(entries));
    }

    static void need_below(const std::vector<int64_t>& v, int64_t end) {
        bool bad = false;
        for (int64_t x : v) bad |= static_cast<uint64_t>(x) >= static_cast<uint64_t>(end);
        need(!bad);
    }

    std::array<std::vector<int64_t>*, 14> axis_arrays() {
        return {&ch_end_, &run_of_, &run_start_, &run_end_, &prefix_, &net_runs_, &run_live_,
                &run_phase_, &img_ptr_, &img_tgt_, &img_val_, &kap_ptr_, &kap_col_, &kap_val_};
    }

    void read_axes(const nb::tuple& axes) {
        n_real_ = nb::cast<int64_t>(axes[0]);
        inv2_ = nb::cast<int64_t>(axes[1]);
        lam_ = nb::cast<int64_t>(axes[2]);
        const auto to = axis_arrays();
        // At q = 2 every value is 1 and is not kept.
        const auto ones = [](const I64& v, size_t size) {
            bool one = v.shape(0) == size;
            for (size_t i = 0; i < v.shape(0); ++i) one &= v.data()[i] == 1;
            return one;
        };
        for (size_t i = 0; i < 14; ++i)
            if (q_ != 2 || (to[i] != &img_val_ && to[i] != &kap_val_)) *to[i] = copy(axes[i + 3]);
            else need(ones(nb::cast<I64>(axes[i + 3]), to[i - 1]->size()));
        n_cols_ = nb::cast<int64_t>(axes[17]);
        check_axes();
    }

    void check_axes() const {
        const int64_t n = static_cast<int64_t>(ch_end_.size()), runs = static_cast<int64_t>(run_start_.size());
        need(nd_ >= 0 && n_real_ >= nd_ && n_real_ < (int64_t{1} << 31) && n < (int64_t{1} << 31) && n_cols_ >= 0);
        need(run_of_.size() == ch_end_.size() && prefix_.size() == ch_end_.size() + 1);
        // Without axes run_end still holds the end of the last run, 0.
        need((run_end_.size() == run_start_.size() || (n == 0 && runs == 0)) && run_live_.size() == run_start_.size() && run_phase_.size() == run_start_.size());
        need_ptr(img_ptr_, static_cast<size_t>(runs), img_tgt_.size());
        need_ptr(kap_ptr_, static_cast<size_t>(runs), kap_col_.size());
        need(q_ == 2 || (img_val_.size() == img_tgt_.size() && kap_val_.size() == kap_col_.size()));
        for (int64_t i = 0; i < n; ++i) need(ch_end_[i] > i && ch_end_[i] <= n && run_of_[i] >= 0 && run_of_[i] < runs);
        // A shot has room for two terms per position and one per run, so each run is listed once.
        for (size_t i = 0; i < net_runs_.size(); ++i) need(net_runs_[i] >= 0 && net_runs_[i] < runs && (!i || net_runs_[i] > net_runs_[i - 1]));
        need_below(run_start_, n + 1);
        need_below(run_end_, n + 1);
        need_below(img_tgt_, n_real_);
        need_below(kap_col_, n_cols_);
    }

    void read_constants(uint64_t thresh, uint64_t nprime) {
        need(q_ == 2 || (q_ >= 3 && q_ % 2 == 1 && q_ < (int64_t{1} << 31)));
        thresh_ = thresh;
        need(thresh_ == (uint64_t{1} << 32) % static_cast<uint64_t>(q_) && nprime <= kLow32 &&
             (q_ == 2 || static_cast<uint32_t>(nprime * static_cast<uint64_t>(q_)) == ~uint32_t{0}));
        nprime_ = static_cast<uint32_t>(nprime);
        need(inv2_ >= 0 && inv2_ < q_ && lam_ >= 0 && lam_ < q_);
        need_below(run_phase_, q_);
        need_below(img_val_, q_);
        need_below(kap_val_, q_);
        if (q_ == 2) {
            correction_ = sdim_magic::AnyCorrection(kap_ptr_, kap_col_, n_cols_);
        }
    }

    void read_walk(const nb::tuple& bins, const nb::tuple& walk) {
        read_constants(nb::cast<uint64_t>(walk[2]), nb::cast<uint64_t>(walk[3]));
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
            need(static_cast<uint64_t>(t[4]) == (uint64_t{1} << 32) % static_cast<uint64_t>(t[1]));
            if (t[1] > 1)
                for (int64_t k = 0; k < t[1]; ++k) need(tab_alias_[t[0] + k] >= 0 && tab_alias_[t[0] + k] < t[1]);
            tables_.push_back({t[0], t[1], t[2], t[3], static_cast<uint64_t>(t[4])});
        }
        for (uint64_t a : tab_coef_) need(a < static_cast<uint64_t>(q_));

        const auto ptr = copy(bins[0]);
        const auto pmax = nb::cast<F64>(bins[1]), lk = nb::cast<F64>(bins[2]);
        const auto info = nb::cast<I64_2>(bins[3]);
        const auto always = copy(bins[5]);
        need(info.shape(0) == 0 || info.shape(1) == 2);
        const auto read = [&](const auto& pack) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(pack.data())>>;
            read_bins(ptr, {pmax.data(), pmax.shape(0)}, {lk.data(), lk.shape(0)}, {info.data(), info.shape(0) * 2},
                      always, std::span<const T>(pack.data(), pack.shape(0)));
        };
        nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> narrow;
        if (nb::try_cast(walk[0], narrow, false)) read(narrow);
        else read(nb::cast<I64>(walk[0]));
    }

    template <typename T>
    void read_bins(std::span<const int64_t> ptr, std::span<const double> pmax, std::span<const double> lk,
                   std::span<const int64_t> info, std::span<const int64_t> always, std::span<const T> pack) {
        const int64_t n_mech = static_cast<int64_t>(info.size() / 2);
        need(info.size() % 2 == 0 && ptr.size() == pmax.size() + 1 && lk.size() == pmax.size());
        need(ptr[0] == 0 && std::is_sorted(ptr.begin(), ptr.end()) && ptr.back() == n_mech && n_mech < (int64_t{1} << 40));
        const auto* const v = pack.data();
        const int64_t size = static_cast<int64_t>(pack.size());
        target_.reserve(pack.size() / 2);
        value_.reserve(pack.size() / 2);
        mechs_.reserve(static_cast<size_t>(n_mech));
        gens_.reserve(2 * static_cast<size_t>(n_mech));
        for (int64_t k = 0; k < n_mech; ++k)
            mechs_.push_back(mechanism(v, size, info.data()[2 * k], std::bit_cast<double>(info.data()[2 * k + 1])));
        for (int64_t off : always) always_.push_back(mechanism(v, size, off, 1.0));
        for (size_t b = 0; b < pmax.size(); ++b) {
            const int64_t n = ptr[b + 1] - ptr[b];
            const double l = lk[b];
            need(n > 0 && l < 0.0);
            bins_.push_back({ptr[b], n, n * kShots, pmax[b], l, 1.0 / l, 1.0 / static_cast<double>(n)});
            candidates_ += static_cast<double>(n * kShots) * -std::expm1(l);
        }
        keyed_ = q_ == 2 && always_.empty() && mechs_.size() <= kLow32;
        for (const Mechanism& m : mechs_) keyed_ = keyed_ && m.table < 0 && m.gen_hi - m.gen_lo <= kFreeBits;
    }

    bool lanes_fit() const { return q_ == 2 && tables_.empty() && always_.empty() && ch_end_.size() <= 256; }

    sdim_walk::WideAxes wide_axes() const {
        sdim_walk::WideAxes axes;
        const auto set = [](uint64_t* to, int64_t i) { to[i >> 6] |= uint64_t{1} << (i & 63); };
        const int64_t n = static_cast<int64_t>(ch_end_.size());
        for (int64_t i = 0; i < n; i = ch_end_[i]) set(axes.first, i);
        for (size_t r = 0; r < run_start_.size(); ++r) {
            if (!run_live_[r]) continue;
            const int64_t lo = run_start_[r], hi = std::min(run_end_[r], n);
            const auto turn = [&](int64_t i) { return (prefix_[i + 1] - prefix_[i]) & 3; };
            if (hi - lo == 2 && turn(lo) && !((turn(lo) + turn(lo + 1)) & 3)) {
                set(axes.second, lo + 1);
                continue;
            }
            for (int64_t i = lo; i < hi; ++i)
                if (turn(i)) set(axes.alone, i);
        }
        return axes;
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
        auto& chain = chain_;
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
        uint32_t chained = 0;
        for (size_t g = first; g < gens_.size() && g < first + kFreeBits; ++g)
            chained |= static_cast<uint32_t>(gens_[g].chain != gens_[g].hi) << (g - first);
        return {p, static_cast<uint32_t>(first), static_cast<uint32_t>(gens_.size()), table, chained};
    }
};

void check_states(const U64_2& states, int64_t lo, int64_t hi) {
    if (states.shape(1) != 4 || lo < 0 || hi < lo || static_cast<int64_t>(states.shape(0)) < hi)
        throw nb::value_error("MagicShotWalk: the states do not cover the blocks");
}

// Calls f with a zero of the unsigned type of this many bits.
template <typename F>
auto with_type(int bits, F&& f) {
    switch (bits) {
        case 8: return f(uint8_t{0});
        case 16: return f(uint16_t{0});
        case 32: return f(uint32_t{0});
        case 64: return f(uint64_t{0});
        default: throw nb::value_error("MagicShotWalk: rows of a type that it does not write");
    }
}

bool walk_rows(const ShotWalk& w, U64_2 states, int64_t lo, int64_t hi, Rows det, Rows obs) {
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

// walk_rows from the lanes, with bit-packed rows when `packed`.
bool walk_lanes(const ShotWalk& w, U64_2 states, int64_t lo, int64_t hi, Rows det, Rows obs, bool packed) {
    check_states(states, lo, hi);
    const int64_t no = w.num_rows() - w.num_detectors(), ds = static_cast<int64_t>(det.shape(1)), os = static_cast<int64_t>(obs.shape(1));
    if (packed ? det.dtype() != nb::dtype<uint8_t>() || obs.dtype() != nb::dtype<uint8_t>() || ds != (w.num_detectors() + 7) / 8 ||
                     os != (no + 7) / 8 || static_cast<int64_t>(det.shape(0)) < hi * kShots || static_cast<int64_t>(obs.shape(0)) < hi * kShots
               : !w.fits(det, obs, hi))
        return false;
    if (!w.has_lanes()) return false;
    const int size = det.dtype().bits / 8;
    const sdim_walk::WideRows rows{static_cast<uint8_t*>(det.data()) + lo * kShots * ds * size,
                                   static_cast<uint8_t*>(obs.data()) + lo * kShots * os * size, ds * size, os * size, packed ? 0 : size};
    nb::gil_scoped_release release;
    if (hi > lo) w.lanes(states.data() + 4 * lo, hi - lo, rows);
    return true;
}

nb::object walk_kept(const ShotWalk& w, U64_2 states, int64_t lo, int64_t hi,
                    nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> masked, int64_t nd, int bits,
                    int64_t skip, int64_t stop, const ShotWalk::Tail* head, bool keep) {
    check_states(states, lo, hi);
    if (skip < 0 || skip >= kShots || stop < 1 || stop > kShots || (hi - lo < 2 && skip >= stop))
        throw nb::value_error("MagicShotWalk: wrong shots of a block");
    if (static_cast<int64_t>(masked.shape(0)) != nd) throw nb::value_error("MagicShotWalk: a mask of the wrong size");
    if (head && (head->walk != &w || head->bits != bits || lo == hi))
        throw nb::value_error("MagicShotWalk: a tail of another walk");
    return with_type(bits, [&](auto zero) -> nb::object {
        using T = decltype(zero);
        const bool cut = keep && stop < kShots && lo < hi && !(head && hi - lo == 1);
        ShotWalk::Tail tail{&w, bits, {}, {}, {}};
        std::vector<int64_t> places;
        std::vector<T> rows;
        int64_t kept;
        {
            nb::gil_scoped_release release;
            kept = w.kept<T>(states.data(), lo, hi, masked.data(), places, rows, skip, stop, head, cut ? &tail : nullptr);
        }
        const size_t n = places.size();
        nb::object at = sdim_native::numpy_array<int64_t>(std::move(places));
        nb::object values = sdim_native::numpy_array<T>(std::move(rows), n, static_cast<size_t>(w.num_rows()));
        if (!keep) return nb::make_tuple(kept, at, values);
        return nb::make_tuple(kept, at, values, cut ? nb::cast(std::move(tail)) : nb::none());
    });
}

}  // namespace

nb::object sdim_native::t_gate_walk(const TGateRows& rows, const std::string& isa) {
    return nb::cast(std::make_unique<ShotWalk>(rows, isa));
}

void sdim_native::t_gate_rows(nb::handle walk, const uint64_t* states, int64_t n, uint8_t* det, uint8_t* obs, int item) {
    const auto& w = nb::cast<const ShotWalk&>(walk);
    with_type(8 * item, [&](auto zero) {
        using T = decltype(zero);
        nb::gil_scoped_release release;
        w.rows<T>(states, 0, n, reinterpret_cast<T*>(det), reinterpret_cast<T*>(obs));
        return true;
    });
}

void sdim_native::register_magic_shots(nb::module_& m) {
    nb::class_<ShotWalk::Tail>(m, "MagicWalkTail", "The kept shots of the last block of a MagicShotWalk.kept, for the next one.");
    nb::class_<ShotWalk>(m, "MagicShotWalk", "What the walk of a magic model reads: its mechanisms and axes.")
        .def(nb::init<const nb::tuple&, const nb::tuple&, const nb::tuple&, const nb::tuple&, int64_t, const std::string&>(),
             "bins"_a, "walk"_a, "axes"_a, "logs"_a, "nd"_a, "isa"_a)
        .def("rows", &walk_rows, "states"_a.noconvert(), "lo"_a, "hi"_a, "det"_a.noconvert(), "obs"_a.noconvert(),
             "Writes blocks lo .. hi - 1 of 256 shots into rows 256 * lo onwards. False if the arrays do not fit.")
        .def("widen", &ShotWalk::widen, "plan"_a, "bins"_a,
             "Lets `lanes` draw, from the DemWalkPlan of the same arrays. False when they do not take the model.")
        .def("lanes_pay", &ShotWalk::lanes_pay, "Whether `lanes` would be faster than `rows`.")
        .def("lanes", &walk_lanes, "states"_a.noconvert(), "lo"_a, "hi"_a, "det"_a.noconvert(), "obs"_a.noconvert(), "packed"_a = false,
             "`rows` with several blocks at a time, also into bit-packed rows.")
        .def("kept", &walk_kept, "states"_a.noconvert(), "lo"_a, "hi"_a, "masked"_a.noconvert(), "nd"_a, "bits"_a, "skip"_a = 0, "stop"_a = kShots, "head"_a = nb::none(), "keep"_a = false,
             "The shots of blocks lo .. hi - 1, from shot `skip` of the first to shot `stop` - 1 of the last, in which every masked detector is 0: (their number, the places among "
             "them of those that are not zero, the rows of these). With `keep` a fourth item is the last block as a "
             "MagicWalkTail, which a call with the same mask that starts in it takes as `head`, or None when `stop` is its end.");
}
