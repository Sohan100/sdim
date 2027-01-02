// Union-find decoding over Z_q for models whose edges touch at most two detectors, with the
// predictions of `_decode_batch` in shepherd/src/shepherd/decoders/union_find.py, ties included.
//
// The clusters grow as they do there: the same steps, the same order of the clusters, detectors
// and edges, the same root of a merge. What differs is the linear algebra. An edge that adds
// a * c(u) to detector u and a * c(v) to detector v makes the cluster a graph with a gain on
// each edge (T. Zaslavsky, "Biased graphs", 1989), and H x = s then needs no elimination:
//
//   * Validity. Give each detector t of a cluster a factor y(t) != 0 with y(u) c(u) + y(v) c(v) = 0
//     on the edges that joined it. The rows of H have at most this one relation, and none once a
//     grown edge breaks it or touches one detector only. So the cluster is valid when it has such
//     an edge or when its charge, the sum of y(t) s(t), is 0. A merge scales the smaller cluster.
//   * The solution. The pivot columns of the reduced row echelon form are the columns that are
//     independent of those before them. In a graph these are the edges that Kruskal's algorithm
//     keeps, a forest in which each tree has at most one boundary edge. The first solution pushes
//     the syndrome along the trees, and the entries of the form in a free column are the powers
//     that push the two ends of that edge along the same trees.
//
// The choice among the solutions is that of `_min_weight_from_rref`. Where it tries all of them, the
// kernel rows that share no column are tried apart: the first of the lightest solutions in
// lexicographic order is the first one of each part.
//
// A shot is marked when a cluster has more than `max_cells` cells there. It is left to the other
// kernel when a cluster has more than `limit` cells, where that kernel may have to give up with an
// error, or when a tree would need an edge that closes a loop as its pivot.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "decode_rows.hpp"
#include "folded_unread.hpp"
#include "interrupt.hpp"
#include "light_solution.hpp"
#include "shot_decoder.hpp"
#include "unread_parts.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I32In1 = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64Out1 = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using BoolOut1 = nb::ndarray<bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Out2 = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

uint32_t inverse_mod(uint32_t a, uint32_t q) {
    int64_t t = 0, new_t = 1, r = q, new_r = a;
    while (new_r != 0) {
        const int64_t k = r / new_r;
        t -= k * new_t;
        std::swap(t, new_t);
        r -= k * new_r;
        std::swap(r, new_r);
    }
    return static_cast<uint32_t>(t < 0 ? t + q : t);
}

struct Side {
    int32_t det;         // -1 for the second side of a boundary edge
    uint32_t coef;
    uint32_t inverse;    // of coef
};

struct GrowthEdge {
    Side side[2];
    uint32_t gain;       // -coef[0] / coef[1]: y(1) = gain * y(0)
    uint32_t back;       // its inverse
};

enum class Correction { solve, binary, charge };

struct GrowthTables {
    uint32_t q = 2;
    Correction correction = Correction::solve;
    int64_t detectors = 0;
    int64_t observables = 0;
    std::vector<int64_t> begin;     // by detector, into `incident`
    std::vector<int32_t> incident;
    std::vector<int32_t> across;    // the detector at the other end of each `incident`, or `detectors` at the boundary
    std::vector<GrowthEdge> edges;
    std::vector<uint32_t> moved;    // (edges, observables)
    std::vector<uint8_t> moves;     // whether an edge moves any observable
    std::vector<uint8_t> unread;
    std::vector<uint32_t> unread_factor;
    int64_t unread_cells = 0;
    // Edge lengths and partners (shepherd/decoders/_union_find_weighted.py), empty without them.
    std::vector<int32_t> length;
    std::vector<int64_t> partner_begin;
    std::vector<int32_t> partner;
    bool moves_inside = false;
    bool signed_gains = true;
};

// In a component with inconsistent gains a grown cycle may send the shot
// back to the other decoder. Retain that component even if it moves nothing.
void unread_parts(GrowthTables& t) {
    if (!t.length.empty() || t.edges.empty()) return;
    sdim_native::UnreadPartsBuilder parts(t.detectors);
    bool unit_gains = true;
    for (std::size_t e = 0; e < t.edges.size(); ++e) {
        const auto& edge = t.edges[e];
        parts.add(edge.side[0].det, edge.side[1].det, t.moves[e] != 0);
        unit_gains &= edge.side[1].det < 0 || edge.gain == 1;
    }
    auto result = parts.finish();
    if (result.skip.empty()) return;
    // Opposite coefficients admit the constant factor one in any dimension.
    if (!unit_gains) {
        bool pruned = false;
        std::vector<uint32_t> y(t.detectors, 0);
        std::vector<int32_t> group;
        for (int32_t root = 0; root < t.detectors; ++root) {
            if (!result.skip[root] || y[root]) continue;
            y[root] = 1;
            bool compatible = true;
            group.clear();
            group.push_back(root);
            for (std::size_t j = 0; j < group.size(); ++j) {
                const int32_t u = group[j];
                for (int64_t i = t.begin[u]; i < t.begin[u + 1]; ++i) {
                    const int32_t v = t.across[i];
                    if (v == t.detectors) continue;
                    const auto& edge = t.edges[t.incident[i]];
                    const uint64_t gain = edge.side[0].det == u ? edge.gain : edge.back;
                    const uint32_t want = static_cast<uint32_t>(gain * y[u] % t.q);
                    if (!y[v]) {
                        y[v] = want;
                        group.push_back(v);
                    } else if (y[v] != want) {
                        compatible = false;
                    }
                }
            }
            if (!compatible) {
                parts.keep(root);
                pruned = true;
            }
        }
        if (pruned) {
            // The largest component may now have to stay. Bound the work of
            // the omitted components alone when deciding whether to save rows.
            result = parts.finish();
            if (result.skip.empty()) return;
        }
        t.unread_factor = std::move(y);
    }
    t.unread = std::move(result.skip);
    t.unread_cells = result.max_cells;
}

// The tables, or None for a model that this kernel does not take.
std::unique_ptr<GrowthTables> growth_tables(int64_t q, I64In1 det_ptr, I64In1 det_edge, I64In1 edge_ptr, I64In1 edge_det,
                                            I64In1 edge_coef, I64In2 edge_obs, std::optional<I32In1> length,
                                            std::optional<I64In1> partner_ptr, std::optional<I32In1> partner) {
    const int64_t nd = static_cast<int64_t>(det_ptr.shape(0)) - 1;
    const int64_t ne = static_cast<int64_t>(edge_ptr.shape(0)) - 1;
    const int64_t ends = static_cast<int64_t>(edge_det.shape(0));
    if (nd < 0 || ne < 0 || static_cast<int64_t>(edge_coef.shape(0)) != ends ||
        static_cast<int64_t>(det_edge.shape(0)) != ends || static_cast<int64_t>(edge_obs.shape(0)) != ne)
        throw std::invalid_argument("growth_tables: arrays of the wrong shape");
    if (q < 2 || q >= (int64_t(1) << 31) || nd >= (int64_t(1) << 31) || ne >= (int64_t(1) << 31)) return nullptr;
    const int64_t* dp = det_ptr.data();
    const int64_t* ep = edge_ptr.data();
    if (dp[0] != 0 || dp[nd] != ends || ep[0] != 0 || ep[ne] != ends)
        throw std::invalid_argument("growth_tables: the row pointers do not match");
    auto out = std::make_unique<GrowthTables>();
    out->q = static_cast<uint32_t>(q);
    out->detectors = nd;
    out->observables = static_cast<int64_t>(edge_obs.shape(1));
    out->edges.resize(static_cast<std::size_t>(ne));
    out->moves.assign(static_cast<std::size_t>(ne), 0);
    out->moved.resize(static_cast<std::size_t>(ne * out->observables));
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t size = ep[e + 1] - ep[e];
        if (size < 0 || ep[e] < 0) throw std::invalid_argument("growth_tables: the row pointers do not match");
        if (size == 0 || size > 2) return nullptr;
        GrowthEdge& edge = out->edges[e];
        for (int64_t k = 0; k < 2; ++k) {
            if (k >= size) {
                edge.side[k] = {-1, 0, 0};
                continue;
            }
            const int64_t t = edge_det.data()[ep[e] + k];
            const int64_t c = edge_coef.data()[ep[e] + k];
            if (t < 0 || t >= nd || c <= 0 || c >= q) return nullptr;
            const uint32_t coef = static_cast<uint32_t>(c);
            // Both signs of one are their own inverses, including at composite q.
            uint32_t inverse = coef;
            if (coef != 1 && coef != out->q - 1) {
                inverse = inverse_mod(coef, out->q);
                if (static_cast<uint64_t>(inverse) * coef % out->q != 1) return nullptr;
            }
            edge.side[k] = {static_cast<int32_t>(t), coef, inverse};
        }
        if (size == 2) {
            if (edge.side[0].det == edge.side[1].det) return nullptr;
            const auto& a = edge.side[0];
            const auto& b = edge.side[1];
            if (a.coef + b.coef == out->q) {
                edge.gain = edge.back = 1;
            } else if (a.coef == b.coef) {
                edge.gain = edge.back = out->q - 1;
            } else {
                // Products of units are nonzero, so the negation is already reduced.
                const uint64_t p = out->q;
                edge.gain = static_cast<uint32_t>(p - static_cast<uint64_t>(a.coef) * b.inverse % p);
                edge.back = static_cast<uint32_t>(p - static_cast<uint64_t>(b.coef) * a.inverse % p);
            }
            out->signed_gains &= edge.gain == 1 || edge.gain + 1 == out->q;
        }
        for (int64_t o = 0; o < out->observables; ++o) {
            const int64_t v = edge_obs.data()[e * out->observables + o];
            if (v < 0 || v >= q) throw std::invalid_argument("growth_tables: an observable that is not reduced");
            out->moved[e * out->observables + o] = static_cast<uint32_t>(v);
            out->moves[e] |= v != 0;
            if (v != 0 && size == 2) out->moves_inside = true;
        }
    }
    out->begin.assign(dp, dp + nd + 1);
    out->incident.resize(static_cast<std::size_t>(ends));
    out->across.resize(static_cast<std::size_t>(ends));
    for (int64_t t = 0; t < nd; ++t) {
        if (dp[t + 1] < dp[t]) throw std::invalid_argument("growth_tables: the row pointers do not match");
        for (int64_t k = dp[t]; k < dp[t + 1]; ++k) {
            const int64_t e = det_edge.data()[k];
            if (e < 0 || e >= ne || (out->edges[e].side[0].det != t && out->edges[e].side[1].det != t))
                throw std::invalid_argument("growth_tables: a detector lists an edge that does not touch it");
            out->incident[k] = static_cast<int32_t>(e);
            const int32_t far = out->edges[e].side[out->edges[e].side[0].det == t ? 1 : 0].det;
            out->across[k] = far < 0 ? static_cast<int32_t>(nd) : far;
        }
    }
    if (length || partner_ptr || partner) {
        if (!length || !partner_ptr || !partner || static_cast<int64_t>(length->shape(0)) != ne ||
            static_cast<int64_t>(partner_ptr->shape(0)) != ne + 1)
            throw std::invalid_argument("growth_tables: lengths and partners of the wrong shape");
        const int64_t* pp = partner_ptr->data();
        const int64_t pairs = static_cast<int64_t>(partner->shape(0));
        if (pp[0] != 0 || pp[ne] != pairs) throw std::invalid_argument("growth_tables: the partners do not match");
        for (int64_t e = 0; e < ne; ++e) {
            if (pp[e + 1] < pp[e]) throw std::invalid_argument("growth_tables: the partners do not match");
            const int32_t l = length->data()[e];
            if (l < 1 || l > (int32_t(1) << 29)) throw std::invalid_argument("growth_tables: a length out of range");
        }
        for (int64_t k = 0; k < pairs; ++k)
            if (partner->data()[k] < 0 || partner->data()[k] >= ne)
                throw std::invalid_argument("growth_tables: a partner that is not an edge");
        out->length.assign(length->data(), length->data() + ne);
        out->partner_begin.assign(pp, pp + ne + 1);
        out->partner.assign(partner->data(), partner->data() + pairs);
    }
    // If every edge moves the observable, every cluster spanning two
    // detectors would decline the shortcut at its first internal edge.
    if (out->observables == 1 && out->length.empty() &&
        std::find(out->moves.begin(), out->moves.end(), 0) != out->moves.end())
        out->correction = q == 2 ? Correction::binary : Correction::charge;
    unread_parts(*out);
    return out;
}

// Counts cells in unread components. Their edge gains have a common set of
// factors. Cluster validity therefore needs only a sum of charges and a
// boundary bit (charge == q). There is no need to retain the edge order.
class UnreadCounter {
    struct Vertex {
        int32_t parent;  // Minus the component size at a root.
        int32_t edges, pending, before;
        uint32_t charge;
    };
    enum : uint8_t { kAbsent, kNew, kFresh, kOnce, kDone };
    std::vector<Vertex> det_;
    std::vector<uint8_t> height_;
    std::vector<int32_t> touched_, work_;

  public:
    enum class Next { kGrow, kYes, kNo };
    // What `grow` asks and tells, here for a caller with a budget only: whether it goes on after a round, whether a cluster grows
    // for ever, whether a detector without an event may join one, and which roots become one.
    struct NoWatch {
        static Next next() { return Next::kGrow; }
        static bool endless(int32_t) { return false; }
        static bool enter(int32_t) { return true; }
        static void join(int32_t, int32_t) {}
    };

  private:
    int32_t root(int32_t t) {
        while (det_[t].parent >= 0) {
            const int32_t p = det_[t].parent;
            if (det_[p].parent >= 0) det_[t].parent = det_[p].parent;
            t = p;
        }
        return t;
    }

    void add(int32_t t, uint32_t charge, uint8_t height) {
        det_[t] = {-1, 0, 0, t, charge};
        height_[t] = height;
        touched_.push_back(t);
    }

    static int64_t cells(const Vertex& v) {
        return -static_cast<int64_t>(v.parent) * (static_cast<int64_t>(v.edges) + 1);
    }

    // Every newly full edge can only increase the largest matrix encountered.
    template <class Watch>
    int64_t join(int32_t u, int32_t v, uint32_t q, Watch& watch) {
        int32_t a = root(u), b = root(v);
        if (a != b) {
            if (det_[a].parent > det_[b].parent) std::swap(a, b);
            watch.join(a, b);
            Vertex& big = det_[a];
            Vertex& small = det_[b];
            big.parent += small.parent;
            small.parent = a;
            big.edges += small.edges;
            big.pending += small.pending;
            if (big.charge == q || small.charge == q) {
                big.charge = q;
            } else {
                big.charge += small.charge;
                if (big.charge >= q) big.charge -= q;
            }
        }
        ++det_[a].edges;
        return cells(det_[a]);
    }

  public:
    bool large(const GrowthTables& t, const std::vector<std::pair<int32_t, uint32_t>>& fired, int64_t budget,
               sdim_native::Interrupt* interrupt = nullptr) {
        NoWatch none;
        return !grow(t, fired, budget, interrupt, none);
    }

    // Grows the clusters of `fired` to their end, or until `watch` has its answer. False when that is no, and as soon as a cluster
    // has more cells than `budget`.
    template <class Watch>
    bool grow(const GrowthTables& t, const std::vector<std::pair<int32_t, uint32_t>>& fired, int64_t budget,
              sdim_native::Interrupt* interrupt, Watch& watch) {
        if (height_.empty()) {
            det_.resize(static_cast<std::size_t>(t.detectors));
            height_.resize(det_.size() + 1);
        }
        for (const int32_t u : touched_) height_[u] = kAbsent;
        touched_.clear();
        for (const auto& [u, value] : fired) {
            const uint32_t charge = t.unread_factor.empty() ? value :
                static_cast<uint32_t>(static_cast<uint64_t>(t.unread_factor[u]) * value % t.q);
            add(u, charge, kOnce);
            for (int64_t i = t.begin[u]; i < t.begin[u + 1]; ++i) {
                const int32_t v = t.across[i];
                if (height_[v] == kOnce && join(u, v, t.q, watch) > budget) return false;
            }
        }

        // Each detector grows at most twice. Freeze the roots at the start
        // of a round, as all the invalid clusters grow simultaneously.
        std::size_t done = 0, rounds = 0;
        for (;;) {
            if (const Next next = watch.next(); next != Next::kGrow) return next == Next::kYes;
            if (interrupt && (rounds++ & 63) == 0) (*interrupt)(touched_.size());
            work_.clear();
            for (std::size_t i = done; i < touched_.size(); ++i) {
                const int32_t u = touched_[i];
                if (height_[u] == kDone) {
                    // Keep these vertices for the next row's reset, but never
                    // scan them again on this row. A long path grows one end at a time.
                    std::swap(touched_[done++], touched_[i]);
                    continue;
                }
                if (height_[u] == kFresh) height_[u] = kOnce;
                const int32_t a = root(u);
                Vertex& r = det_[a];
                if ((!r.charge || r.charge == t.q) && !watch.endless(a)) continue;
                if (r.pending) {
                    r.edges += r.pending;
                    r.pending = 0;
                    if (cells(r) > budget) return false;
                }
                det_[u].before = a;
                work_.push_back(u);
            }
            if (work_.empty()) return true;
            for (const int32_t u : work_) {
                if (height_[u] == kNew) {
                    // First advance. Only an end with one advance can now
                    // complete this edge. Two fresh ends of the same root
                    // contributed just once, so their internal edge counts
                    // only if that root grows again.
                    height_[u] = kFresh;
                    for (int64_t i = t.begin[u]; i < t.begin[u + 1]; ++i) {
                        const int32_t v = t.across[i];
                        const uint8_t h = height_[v];
                        if (h != kOnce && h != kFresh) continue;
                        if (h == kFresh && det_[u].before == det_[v].before)
                            ++det_[root(u)].pending;
                        else if (join(u, v, t.q, watch) > budget)
                            return false;
                    }
                } else {
                    // Second advance. Complete all remaining incident edges.
                    height_[u] = kDone;
                    for (int64_t i = t.begin[u]; i < t.begin[u + 1]; ++i) {
                        const int32_t v = t.across[i];
                        if (height_[v] > kNew) continue;
                        if (v == t.detectors) {
                            Vertex& r = det_[root(u)];
                            r.charge = t.q;
                            ++r.edges;
                            if (cells(r) > budget) return false;
                        } else {
                            if (height_[v] == kAbsent) {
                                if (!watch.enter(v)) continue;
                                add(v, 0, kNew);
                            }
                            if (join(u, v, t.q, watch) > budget) return false;
                        }
                    }
                }
            }
        }
    }
};

class Grower {
  public:
    Grower(const GrowthTables& tables, int64_t max_cells, int64_t limit, int64_t cap, bool defer = false)
        : T(tables), q_(tables.q), det_(static_cast<std::size_t>(tables.detectors)),
          edge_(static_cast<std::size_t>(tables.edges.size())),
          active_(static_cast<std::size_t>(tables.detectors) + 1, 0) {
        set_limits(max_cells, limit, cap, defer);
    }

    void begin() {
        large_ = false;
        omitted_ = false;
        if (!T.unread.empty()) fired_.clear();
        start_.clear();
        next_pass();
    }

    void next_pass() {
        // The detectors of the first round are the first ones of the list.
        for (std::size_t k = 0; k < marked_; ++k) active_[created_[k]] = 0;
        marked_ = 0;
        created_.clear();
        if (epoch_ >= UINT32_MAX - 2 || stamp_ >= UINT32_MAX / 2) {
            std::fill(det_.begin(), det_.end(), Det{});
            std::fill(edge_.begin(), edge_.end(), State{});
            std::fill(mark_.begin(), mark_.end(), 0);
            epoch_ = 0;
            stamp_ = 0;
        }
        ++epoch_;
    }

    // Other limits for the next shots.
    void set_limits(int64_t max_cells, int64_t limit, int64_t cap, bool defer = false) {
        // All events of this call share the same mask and counting limits.
        skip_unread_ = !T.unread.empty() && T.unread_cells <= std::max(max_cells, limit);
        count_unread_ = !defer && T.unread_cells > max_cells;
        max_cells_ = max_cells;
        limit_ = limit;
        cap_ = cap;
    }

    void fire(int32_t t, uint32_t value) { create(t, value); }

    // The folded decoder uses fire directly. Its boundary changes with its window.
    void event(int32_t t, uint32_t value) {
        if (!skip_unread_ || !T.unread[t]) {
            create(t, value);
        } else {
            omitted_ = true;
            if (count_unread_) fired_.emplace_back(t, value);
        }
    }

    // Whether a cluster of the shot had more than `max_cells` cells.
    bool large() const { return large_; }
    bool pending() const { return omitted_ && !large_ && T.unread_cells > max_cells_; }

    // Adds the prediction of the fired detectors to `out`, or returns false with `out` untouched.
    bool decode(int64_t* out) {
        const bool empty = created_.empty();
        if (empty) {
            if (!omitted_) return true;
        } else if (!(T.length.empty() ? grow(true) : two_passes())) {
            return false;
        }
        // Unread components cannot change the answer or exceed the native
        // fallback limit. Only their contribution to the sparse flag remains.
        if (omitted_ && !large_ && !fired_.empty())
            large_ = counter_.large(T, fired_, max_cells_);
        if (empty) {
            // The row contained only unread events. Its prediction is zero.
            std::fill_n(out, T.observables, int64_t{0});
        } else {
            for (int64_t o = 0; o < T.observables; ++o) out[o] = static_cast<int64_t>(total_[o]);
        }
        return true;
    }

    // What `Slider` needs beside `decode`: the growth alone, then each cluster on its own.
    bool grow_all() { return created_.empty() || grow(); }
    bool grow_to(int64_t cut) {
        cut_ = static_cast<int32_t>(std::min<int64_t>(cut, INT32_MAX));
        return created_.empty() || grow<true>();
    }

    template <class F>
    void each_cluster(F&& f) const {
        for (const int32_t root : created_)
            if (det_[root].root == root) f(root);
    }

    template <class F>
    void each_member(int32_t root, F&& f) const {
        for (int32_t t = root; t >= 0; t = det_[t].next) f(t, det_[t].value);
    }

    // The other ends of the edges that grew at the detectors of a cluster, up to detector `top`.
    template <class F>
    void each_neighbor(int32_t root, int64_t top, int64_t reach, F&& f) const {
        for (int32_t t = root; t >= 0; t = det_[t].next) {
            if (t - reach > top) continue;
            for (int64_t k = T.begin[t]; k < T.begin[t + 1]; ++k) {
                const int32_t e = T.incident[k];
                const State& s = edge_[e];
                const int32_t u = T.across[k];
                const bool grown = s.epoch == epoch_ ? s.growth != 0 : active_[t] || active_[u];
                if (grown && u < T.detectors && u <= top) f(u);
            }
        }
    }

    bool solve_cluster(int32_t root, uint64_t* total) {
        const Det& d = det_[root];
        total_.assign(static_cast<std::size_t>(T.observables), 0);
        if ((d.full || d.charge == 0) && d.edges > 0 && !solve(root)) return false;
        std::copy(total_.begin(), total_.end(), total);
        return true;
    }

  private:
    // A nonzero mask lets growth stop at any charge. Retain the reason
    // across merges, even if a later active root reaches two stopped roots.
    enum : uint8_t { kPlainWall = 1, kMovedWall = 2, kBadGain = 4 };
    struct Det {
        uint32_t epoch = 0;
        int32_t root = -1;
        uint32_t y = 1;         // its factor in the relation of its cluster, and the inverse
        uint32_t y_inverse = 1;
        uint32_t value = 0;
        int32_t next = -1;      // the next detector of the cluster
        // Of a root:
        int32_t size = 1;
        int32_t tail = -1;
        int32_t first_edge = -1;
        int32_t last_edge = -1;
        int32_t edges = 0;
        uint32_t charge = 0;
        uint8_t full = 0;
        int32_t local = 0;      // its index in `solve`
    };
    struct State {
        uint32_t epoch = 0;
        uint32_t touched = 0;
        uint32_t step = 0;
        uint8_t growth = 0;
        uint8_t inc = 0;
    };

    // With lengths: growth by events, and a second pass when the first correction has partners.
    bool two_passes() {
        fired_.clear();
        for (const int32_t t : created_) fired_.emplace_back(t, det_[t].value);
        used_.clear();
        recording_ = !T.partner.empty();
        if (!grow_events() || !correct()) return false;
        if (!recording_) return true;
        recording_ = false;
        mark_.resize(edge_.size(), 0);
        const uint32_t used = ++stamp_;
        for (const int32_t e : used_) mark_[e] = used;
        const uint32_t started = ++stamp_;
        start_.clear();
        for (const int32_t a : used_) {
            for (int64_t k = T.partner_begin[a]; k < T.partner_begin[a + 1]; ++k) {
                const int32_t b = T.partner[k];
                if (mark_[b] == used || mark_[b] == started) continue;
                mark_[b] = started;
                start_.push_back(b);
            }
        }
        if (start_.empty()) return true;
        next_pass();
        for (const auto& [t, value] : fired_) create(t, value);
        return grow_events() && correct();
    }

    // On every internal edge, y[u] * a + y[v] * b must vanish. Then
    // summing the detector equations with factors y leaves only the walls.
    // If every wall label divided by a * y[u] has the same value w, the
    // shift is w times the cluster charge, independent of the correction.
    template <bool kBinary>
    bool from_charge(const Det& d) {
        // At q = 2 every unit equals one. Store the two possible wall labels as bits.
        uint32_t wall = kBinary ? 0 : T.q;
        for (int32_t e = d.first_edge; e >= 0; e = next_edge_[e]) {
            const GrowthEdge& edge = T.edges[e];
            const Side& side = edge.side[0];
            const int32_t v = edge.side[1].det;
            if (v >= 0) {
                // Check even unlabelled cycles. An inconsistent gain must
                // still reach the ordinary solver and its native fallback.
                if (T.moves[e]) return false;
                if constexpr (!kBinary)
                    if (det_[v].y != mul(det_[side.det].y, edge.gain)) return false;
            } else if constexpr (kBinary) {
                wall |= 1u << T.moves[e];
                if (wall == 3) return false;
            } else {
                const uint32_t w = T.moves[e] ? mul(mul(T.moved[e], side.inverse), det_[side.det].y_inverse) : 0;
                if (wall != T.q && wall != w) return false;
                wall = w;
            }
        }
        if constexpr (kBinary) {
            if (wall == 2) total_[0] ^= d.charge;
        } else {
            if (wall == T.q) return d.charge == 0;
            if (wall) total_[0] = add(static_cast<uint32_t>(total_[0]), mul(wall, d.charge));
        }
        return true;
    }

    // The solutions of the valid clusters, summed into `total_`.
    template <Correction kMethod = Correction::solve>
    bool correct() {
        total_.assign(static_cast<std::size_t>(T.observables), 0);
        for (std::size_t c = 0; c < created_.size(); ++c) {
            const int32_t root = created_[c];
            const Det& d = det_[root];
            if (d.root != root || !(d.full || d.charge == 0) || d.edges == 0) continue;
            if constexpr (kMethod != Correction::solve) {
                if (!T.moves_inside) {
                    if (!d.full || d.full == kPlainWall) continue;
                    if constexpr (kMethod == Correction::binary) {
                        if (d.full == kMovedWall) {
                            total_[0] ^= d.charge;
                            continue;
                        }
                    }
                }
                if (d.edges > 1 && from_charge<kMethod == Correction::binary>(d)) continue;
            }
            if (!solve(root)) return false;
        }
        return true;
    }

    // Growth with lengths. All invalid clusters grow at speed 1, time jumps to the next edge
    // that is full, and the full edges are joined in the order of first touch.
    bool grow_events() {
        if (next_edge_.size() != edge_.size()) next_edge_.assign(edge_.size(), -1);
        grown_.resize(edge_.size(), 0);
        for (const int32_t e : start_) {
            edge_[e].epoch = epoch_;
            grown_[e] = T.length[e] / 2;
        }
        while (true) {
            const uint32_t step = ++stamp_;
            list_.clear();
            for (std::size_t c = 0; c < created_.size(); ++c) {
                const int32_t root = created_[c];
                const Det& r = det_[root];
                if (r.root != root || r.full || r.charge == 0) continue;
                const uint32_t mine = ++stamp_;
                for (int32_t t = root; t >= 0; t = det_[t].next) {
                    for (int64_t k = T.begin[t]; k < T.begin[t + 1]; ++k) {
                        const int32_t e = T.incident[k];
                        State& s = edge_[e];
                        if (s.touched == mine) continue;
                        if (s.epoch != epoch_) {
                            s.epoch = epoch_;
                            grown_[e] = 0;
                        } else if (grown_[e] >= T.length[e]) {
                            continue;
                        }
                        s.touched = mine;
                        if (s.step != step) {
                            s.step = step;
                            s.inc = 1;
                            list_.push_back(e);
                        } else {
                            s.inc = 2;    // an edge has two ends
                        }
                    }
                }
            }
            if (list_.empty()) return true;
            int32_t ahead = INT32_MAX;
            for (const int32_t e : list_) {
                const int32_t need = T.length[e] - grown_[e];
                ahead = std::min(ahead, edge_[e].inc == 2 ? (need + 1) / 2 : need);
            }
            for (const int32_t e : list_) {
                grown_[e] += edge_[e].inc * ahead;
                if (grown_[e] >= T.length[e] && !join<false>(e)) return false;
            }
        }
    }

    std::vector<int32_t> grown_, used_, start_;
    std::vector<uint32_t> mark_;
    std::vector<std::pair<int32_t, uint32_t>> fired_;
    bool recording_ = false;
    bool omitted_ = false;
    bool skip_unread_, count_unread_;
    UnreadCounter counter_;

    const GrowthTables& T;
    const uint64_t q_;
    int64_t max_cells_;
    int64_t limit_;
    int64_t cap_;
    std::vector<Det> det_;
    std::vector<State> edge_;
    std::vector<int32_t> next_edge_;
    bool large_ = false;
    int32_t cut_ = INT32_MAX;
    uint32_t epoch_ = 0;
    uint32_t stamp_ = 0;
    std::vector<int32_t> created_, list_;
    static constexpr uint8_t kDone = 2;
    std::vector<uint8_t> active_;       // by detector, not 0 if it grew in the first round of `grow`, and 0 for the boundary
    std::unique_ptr<int32_t[]> full_;   // the full edges of the first round, and one more place
    std::size_t marked_ = 0;            // how many of `created_` are marked there
    std::vector<uint64_t> total_;

    // Scratch of `solve`, by local detector or by column.
    std::vector<int32_t> members_, columns_, degree_, link_, group_, parent_, depth_, order_, head_, chain_, wall_;
    std::vector<uint64_t> rest_, x_, best_;
    std::vector<int32_t> free_, row_begin_, row_col_, part_, digits_;
    std::vector<uint32_t> row_val_, factor_inverse_;
    std::vector<uint8_t> closed_, pivot_;
    std::vector<uint64_t> steps_;
    std::vector<int32_t> emptied_;

    uint32_t mul(uint32_t a, uint32_t b) const {
        if (a == 1) return b;
        if (b == 1) return a;
        return static_cast<uint32_t>(static_cast<uint64_t>(a) * b % q_);
    }
    uint32_t add(uint32_t a, uint32_t b) const {
        const uint64_t s = static_cast<uint64_t>(a) + b;
        return static_cast<uint32_t>(s >= q_ ? s - q_ : s);
    }
    uint32_t minus(uint32_t a) const { return a == 0 ? 0 : static_cast<uint32_t>(q_ - a); }

    void create(int32_t t, uint32_t value) {
        Det& d = det_[t];
        d.epoch = epoch_;
        d.root = t;
        d.y = 1;
        d.y_inverse = 1;
        d.value = value;
        d.next = -1;
        d.size = 1;
        d.tail = t;
        d.first_edge = -1;
        d.last_edge = -1;
        d.edges = 0;
        d.charge = value;
        d.full = 0;
        created_.push_back(t);
    }

    // `big` takes in `small`, whose factors are scaled by f.
    template <bool kSign = false>
    void merge(int32_t big, int32_t small, uint32_t f, uint32_t f_inverse) {
        Det& a = det_[big];
        const Det b = det_[small];
        for (int32_t t = small; t >= 0; t = det_[t].next) {
            Det& d = det_[t];
            d.root = big;
            if constexpr (kSign) {
                if (f != 1) d.y = d.y_inverse = T.q - d.y;
            } else {
                d.y = mul(d.y, f);
                d.y_inverse = mul(d.y_inverse, f_inverse);
            }
        }
        const uint32_t charge = kSign ? (f == 1 ? b.charge : minus(b.charge)) : mul(b.charge, f);
        a.charge = add(a.charge, charge);
        a.full |= b.full;
        a.size += b.size;
        det_[a.tail].next = small;
        a.tail = b.tail;
        if (b.edges > 0) {
            if (a.edges == 0)
                a.first_edge = b.first_edge;
            else
                next_edge_[a.last_edge] = b.first_edge;
            a.last_edge = b.last_edge;
            a.edges += b.edges;
        }
    }

    // Two active detectors with a unique edge between them need just one incidence
    // list. A second such edge would change both the matrix and the chosen correction.
    bool single_pair() {
        const int32_t u = created_[0], v = created_[1];
        if (!det_[u].value || !det_[v].value || max_cells_ < 4) return false;
        int32_t e = -1;
        for (int64_t i = T.begin[u]; i < T.begin[u + 1]; ++i) {
            if (T.across[i] != v) continue;
            if (e >= 0) return false;
            e = T.incident[i];
        }
        if (e < 0) return false;
        const auto& edge = T.edges[e];
        if (!pair_agrees(edge)) return false;
        total_.assign(static_cast<std::size_t>(T.observables), 0);
        if (T.moves[e]) use(e, mul(det_[edge.side[0].det].value, edge.side[0].inverse));
        return true;
    }

    bool pair_agrees(const GrowthEdge& edge) const {
        const Side& a = edge.side[0];
        const Side& b = edge.side[1];
        const uint32_t x = det_[a.det].value, y = det_[b.det].value;
        return edge.gain == 1 ? x == minus(y) : mul(x, a.inverse) == mul(y, b.inverse);
    }

    // An unweighted first round sometimes leaves only independent one-edge clusters.
    // Each then has size two, four matrix cells and a unique power if the two ends agree.
    // If any end fails, ordinary growth follows. It only uses whether active_ is nonzero
    // after the scan, so changing kDone to 1 is harmless on that path as well.
    bool paired(std::size_t count) {
        if (count == 0 || count * 2 != marked_ || max_cells_ < 4) return false;
        for (std::size_t k = 0; k < count; ++k) {
            const auto& edge = T.edges[full_[k]];
            const Side& a = edge.side[0];
            const Side& b = edge.side[1];
            if (b.det < 0 || active_[a.det] != kDone || active_[b.det] != kDone) return false;
            if (!pair_agrees(edge)) return false;
            active_[a.det] = active_[b.det] = 1;
        }
        total_.assign(static_cast<std::size_t>(T.observables), 0);
        for (std::size_t k = 0; k < count; ++k) {
            const int32_t e = full_[k];
            if (!T.moves[e]) continue;
            const Side& a = T.edges[e].side[0];
            use(e, mul(det_[a.det].value, a.inverse));
        }
        return true;
    }

    enum class First { next, solved, too_large };

    // In the first round every detector that fired grows its edges by a half. Only an edge between two of them is full then, so
    // this looks for those and joins them, in the order in which the detectors list them. It writes nothing for the other
    // edges: `active_` tells a later round which ones have grown.
    template <bool kCut>
    First first_round(bool predict) {
        for (const int32_t t : created_) active_[t] = det_[t].value != 0;
        marked_ = created_.size();
        // Without a branch on what is found, which no processor can predict.
        if (!full_) full_.reset(new int32_t[edge_.size() + 1]);    // left as it is, since few of it are read
        std::size_t found = 0;
        for (const int32_t t : created_) {
            if (!active_[t]) continue;
            active_[t] = kDone;    // its edges are not listed again from their other ends
            for (int64_t k = T.begin[t]; k < T.begin[t + 1]; ++k) {
                full_[found] = T.incident[k];
                found += active_[T.across[k]] == 1;
            }
        }
        if (predict && paired(found)) return First::solved;
        for (std::size_t k = 0; k < found; ++k) {
            State& s = edge_[full_[k]];
            s.epoch = epoch_;
            s.growth = 2;
        }
        for (std::size_t k = 0; k < found; ++k)
            if (!join<kCut>(full_[k])) return First::too_large;
        return First::next;
    }

    template <bool kCut = false>
    bool grow(bool predict = false) {
        if (predict && created_.size() == 2 && single_pair()) return true;
        if (next_edge_.size() != edge_.size()) next_edge_.assign(edge_.size(), -1);
        const auto first = first_round<kCut>(predict);
        if (first != First::next) return first == First::solved;
        while (true) {
            const uint32_t step = ++stamp_;
            list_.clear();
            for (std::size_t c = 0; c < created_.size(); ++c) {
                const int32_t root = created_[c];
                const Det& r = det_[root];
                if (r.root != root || r.full || r.charge == 0) continue;
                const uint32_t mine = ++stamp_;
                for (int32_t t = root; t >= 0; t = det_[t].next) {
                    for (int64_t k = T.begin[t]; k < T.begin[t + 1]; ++k) {
                        const int32_t e = T.incident[k];
                        State& s = edge_[e];
                        if (s.touched == mine) continue;
                        if (s.epoch != epoch_) {
                            s.epoch = epoch_;
                            s.growth = (active_[t] | active_[T.across[k]]) != 0;    // from the first round
                        } else if (s.growth >= 2) {
                            continue;
                        }
                        s.touched = mine;
                        if (s.step != step) {
                            s.step = step;
                            s.inc = 1;
                            list_.push_back(e);
                        } else {
                            s.inc = 2;    // more than two change nothing
                        }
                    }
                }
            }
            if (list_.empty()) {
                // Keep the growth loop shared. Only unweighted predictions
                // with a nontrivial round need to dispatch the correction.
                if (!predict) return true;
                if (T.correction == Correction::solve) return correct();
                if (T.correction == Correction::binary) return correct<Correction::binary>();
                return correct<Correction::charge>();
            }
            for (const int32_t e : list_) {
                State& s = edge_[e];
                s.growth = static_cast<uint8_t>(std::min(2, s.growth + s.inc));
                if (s.growth < 2) continue;
                if (!join<kCut>(e)) return false;
            }
        }
    }

    // With kCut a cluster also ends where it reaches the detector `cut_`, as at a boundary.
    template <bool kCut>
    bool join(int32_t e) {
        const GrowthEdge& edge = T.edges[e];
        const int32_t u = edge.side[0].det;
        const int32_t v = edge.side[1].det;
        if (det_[u].epoch != epoch_) create(u, 0);
        int32_t root = det_[u].root;
        if (v < 0) {
            det_[root].full |= T.moves[e] ? kMovedWall : kPlainWall;
        } else {
            if (det_[v].epoch != epoch_) create(v, 0);
            const int32_t other = det_[v].root;
            // The factor of v's side that keeps the relation on this edge: y(v) = gain * y(u).
            // When all internal gains are signs, so are the factors.
            // Each is its own inverse and equal signs multiply to one.
            const uint32_t want = T.signed_gains ? (det_[u].y == edge.gain ? 1 : T.q - 1)
                                                : mul(det_[u].y, edge.gain);
            if (other == root) {
                if (det_[v].y != want) det_[root].full |= kBadGain;
            } else if (T.signed_gains) {
                const uint32_t f = det_[v].y == want ? 1 : T.q - 1;
                int32_t small = other;
                if (det_[root].size < det_[small].size) std::swap(root, small);
                merge<true>(root, small, f, f);
            } else if (det_[root].size >= det_[other].size) {
                const uint32_t back = mul(det_[u].y_inverse, edge.back);
                merge(root, other, mul(want, det_[v].y_inverse), mul(back, det_[v].y));
            } else {
                const uint32_t mine = mul(det_[v].y, edge.back);
                const uint32_t back = mul(det_[v].y_inverse, edge.gain);
                merge(other, root, mul(mine, det_[u].y_inverse), mul(back, det_[u].y));
                root = other;
            }
        }
        Det& r = det_[root];
        if constexpr (kCut)
            if (std::max(u, v) >= cut_) r.full |= kPlainWall;
        next_edge_[e] = -1;
        if (r.edges == 0)
            r.first_edge = e;
        else
            next_edge_[r.last_edge] = e;
        r.last_edge = e;
        ++r.edges;
        const int64_t cells = static_cast<int64_t>(r.size) * (static_cast<int64_t>(r.edges) + 1);
        large_ = large_ || cells > max_cells_;
        return cells <= max_cells_ || cells <= limit_;
    }

    void use(int32_t e, uint64_t x) {
        if (x == 0) return;
        if (recording_) used_.push_back(e);
        if (!T.moves[e]) return;
        const uint32_t* moved = T.moved.data() + static_cast<int64_t>(e) * T.observables;
        for (int64_t o = 0; o < T.observables; ++o) total_[o] = (total_[o] + x * moved[o]) % q_;
    }

    static const Side& side_at(const GrowthEdge& edge, int32_t t) { return edge.side[edge.side[0].det == t ? 0 : 1]; }

    bool solve(int32_t root) {
        const int32_t m = det_[root].size;
        const int32_t n = det_[root].edges;
        if (n == 1) {
            // One edge: its power follows from either end.
            const int32_t e = det_[root].first_edge;
            const Side& s = T.edges[e].side[0];
            use(e, mul(det_[s.det].value, s.inverse));
            return true;
        }
        members_.clear();
        columns_.clear();
        for (int32_t t = root; t >= 0; t = det_[t].next) {
            det_[t].local = static_cast<int32_t>(members_.size());
            members_.push_back(t);
        }
        int32_t walls = 0;
        for (int32_t e = det_[root].first_edge; e >= 0; e = next_edge_[e]) {
            columns_.push_back(e);
            walls += T.edges[e].side[1].det < 0;
        }
        if (n == m - 1 || (n == m && walls == 1)) {
            peel(m, n);
            return true;
        }
        return with_loops(m, n);
    }

    // A tree, with at most one boundary edge: every leaf fixes the power of its edge.
    void peel(int32_t m, int32_t n) {
        degree_.assign(static_cast<std::size_t>(m), 0);
        link_.assign(static_cast<std::size_t>(m), 0);
        for (int32_t j = 0; j < n; ++j) {
            const GrowthEdge& edge = T.edges[columns_[j]];
            for (const Side& s : edge.side) {
                if (s.det < 0) continue;
                const int32_t i = det_[s.det].local;
                ++degree_[i];
                link_[i] ^= j;
            }
        }
        rest_.resize(static_cast<std::size_t>(m));
        for (int32_t i = 0; i < m; ++i) rest_[i] = det_[members_[i]].value;
        for (int32_t start = 0; start < m; ++start) {
            int32_t i = start;
            while (degree_[i] == 1) {
                const int32_t j = link_[i];
                const int32_t e = columns_[j];
                const GrowthEdge& edge = T.edges[e];
                const Side& near = side_at(edge, members_[i]);
                degree_[i] = 0;
                const Side& far = &near == &edge.side[0] ? edge.side[1] : edge.side[0];
                const uint32_t x = mul(static_cast<uint32_t>(rest_[i]), near.inverse);
                use(e, x);
                if (far.det < 0) break;
                i = det_[far.det].local;
                --degree_[i];
                link_[i] ^= j;
                rest_[i] = add(static_cast<uint32_t>(rest_[i]), minus(mul(x, far.coef)));
            }
        }
    }

    int32_t group(int32_t i) {
        while (group_[i] != i) {
            group_[i] = group_[group_[i]];
            i = group_[i];
        }
        return i;
    }

    // Pushes the residual r of detector i to its parent and returns the power of the edge used.
    uint32_t push(int32_t i, uint32_t r, uint32_t& passed) const {
        const GrowthEdge& edge = T.edges[columns_[link_[i]]];
        const Side& near = side_at(edge, members_[i]);
        const Side& far = &near == &edge.side[0] ? edge.side[1] : edge.side[0];
        const uint32_t x = mul(r, near.inverse);
        passed = far.det < 0 ? 0 : minus(mul(x, far.coef));
        return x;
    }

    bool with_loops(int32_t m, int32_t n) {
        // The pivots, by Kruskal's algorithm. A tree is closed once it has a boundary edge.
        // Without a relation in the cluster an edge can also close a tree by a loop of gain
        // other than 1. The factors of the detectors tell: while every loop agrees with them
        // the only edges that break the relation are boundary edges.
        const std::size_t size = static_cast<std::size_t>(m);
        group_.resize(size);
        closed_.assign(size, 0);
        wall_.assign(size, -1);
        head_.assign(size, -1);
        chain_.resize(static_cast<std::size_t>(2 * n));
        pivot_.assign(static_cast<std::size_t>(n), 0);
        for (int32_t i = 0; i < m; ++i) group_[i] = i;
        free_.clear();
        for (int32_t j = 0; j < n; ++j) {
            const GrowthEdge& edge = T.edges[columns_[j]];
            const int32_t u = edge.side[0].det;
            const int32_t a = det_[u].local;
            const int32_t ga = group(a);
            if (edge.side[1].det < 0) {
                if (closed_[ga]) {
                    free_.push_back(j);
                    continue;
                }
                closed_[ga] = 1;
                wall_[a] = j;
                pivot_[j] = 1;
                continue;
            }
            const int32_t v = edge.side[1].det;
            if (det_[v].y != mul(det_[u].y, edge.gain)) return false;
            const int32_t b = det_[v].local;
            const int32_t gb = group(b);
            if (ga == gb || (closed_[ga] && closed_[gb])) {
                free_.push_back(j);
                continue;
            }
            group_[gb] = ga;
            closed_[ga] |= closed_[gb];
            pivot_[j] = 1;
            chain_[2 * j] = head_[a];
            head_[a] = 2 * j;
            chain_[2 * j + 1] = head_[b];
            head_[b] = 2 * j + 1;
        }
        // Each tree hangs from its boundary edge, or from its first detector.
        parent_.assign(size, -2);
        depth_.resize(size);
        link_.resize(size);
        order_.clear();
        auto hang = [&](int32_t top) {
            parent_[top] = -1;
            depth_[top] = 0;
            link_[top] = wall_[top];
            std::size_t at = order_.size();
            order_.push_back(top);
            for (; at < order_.size(); ++at) {
                const int32_t i = order_[at];
                for (int32_t h = head_[i]; h >= 0; h = chain_[h]) {
                    const int32_t j = h >> 1;
                    const int32_t k = det_[T.edges[columns_[j]].side[(h & 1) ^ 1].det].local;
                    if (k == parent_[i]) continue;
                    parent_[k] = i;
                    depth_[k] = depth_[i] + 1;
                    link_[k] = j;
                    order_.push_back(k);
                }
            }
        };
        for (int32_t i = 0; i < m; ++i)
            if (wall_[i] >= 0) hang(i);
        for (int32_t i = 0; i < m; ++i)
            if (parent_[i] == -2) hang(i);

        // The first solution: the syndrome pushed up the trees.
        x_.assign(static_cast<std::size_t>(n), 0);
        rest_.resize(size);
        int64_t fired = 0;
        for (int32_t i = 0; i < m; ++i) {
            rest_[i] = det_[members_[i]].value;
            fired += rest_[i] != 0;
        }
        int64_t weight = 0;
        for (std::size_t at = order_.size(); at-- > 0;) {
            const int32_t i = order_[at];
            if (rest_[i] == 0 || link_[i] < 0) continue;
            uint32_t passed;
            const uint32_t x = push(i, static_cast<uint32_t>(rest_[i]), passed);
            x_[link_[i]] = x;
            ++weight;
            if (parent_[i] >= 0) rest_[parent_[i]] = add(static_cast<uint32_t>(rest_[parent_[i]]), passed);
        }
        // An edge takes at most two detectors, so no solution is lighter than this.
        const int64_t least = (fired + 1) / 2;
        if (weight > least) lighten(n, weight, least);
        for (int32_t j = 0; j < n; ++j) use(columns_[j], x_[j]);
        return true;
    }

    // The kernel row of free column f: 1 there, and minus the powers that make up its edge.
    void kernel_row(int32_t f) {
        row_col_.push_back(f);
        row_val_.push_back(1);
        const GrowthEdge& edge = T.edges[columns_[f]];
        int32_t i = det_[edge.side[0].det].local;
        uint32_t r = edge.side[0].coef;
        int32_t k = edge.side[1].det < 0 ? -1 : det_[edge.side[1].det].local;
        uint32_t s = edge.side[1].coef;
        auto climb = [&](int32_t& at, uint32_t& rest) {
            uint32_t passed;
            const uint32_t x = push(at, rest, passed);
            row_col_.push_back(link_[at]);
            row_val_.push_back(minus(x));
            at = parent_[at];
            rest = passed;
        };
        while (k >= 0) {
            if (i == k) {
                r = add(r, s);
                break;
            }
            if (i < 0) {
                std::swap(i, k);
                std::swap(r, s);
                break;
            }
            if (depth_[i] >= depth_[k])
                climb(i, r);
            else
                climb(k, s);
        }
        while (i >= 0 && r != 0 && link_[i] >= 0) climb(i, r);
    }

    void add_row(int32_t k, uint64_t times, int64_t& weight) {
        for (int32_t p = row_begin_[k]; p < row_begin_[k + 1]; ++p) {
            uint64_t& x = x_[row_col_[p]];
            const uint64_t to = times == 1 ? add(static_cast<uint32_t>(x), row_val_[p]) : (x + times * row_val_[p]) % q_;
            weight += static_cast<int64_t>(to != 0) - static_cast<int64_t>(x != 0);
            x = to;
        }
    }

    void lighten(int32_t n, int64_t weight, int64_t least) {
        const int32_t rows = static_cast<int32_t>(free_.size());
        if (rows == 0) return;
        row_begin_.clear();
        row_col_.clear();
        row_val_.clear();
        for (const int32_t f : free_) {
            row_begin_.push_back(static_cast<int32_t>(row_col_.size()));
            kernel_row(f);
        }
        row_begin_.push_back(static_cast<int32_t>(row_col_.size()));
        bool all = true;
        int64_t total = 1;
        for (int32_t k = 0; k < rows && all; ++k) {
            total *= static_cast<int64_t>(q_);
            all = total <= cap_;
        }
        if (q_ <= 3 && n <= sdim_native::light::kMostEdges && rows <= (all ? 62 : n)) {
            sdim_native::light::lighten({n, rows, row_begin_.data(), row_col_.data(), row_val_.data(), x_.data(), weight, least, all}, q_ == 3);
            return;
        }
        if (all)
            try_all(n, rows, weight, least);
        else if (q_ == 5)
            descend_five(rows);
        else
            descend(rows, weight);
    }

    // The first multiple of row k that leaves x lightest, and that weight in place of `weight`. A
    // multiple other than 0 fills every column of the row where x is 0, and empties those where it
    // is -x over the row's entry. `factor_inverse_` holds the inverses of the entries, and q <= cap.
    uint32_t best_multiple(int32_t k, int64_t& weight) {
        const int32_t begin = row_begin_[k];
        const int32_t end = row_begin_[k + 1];
        if (emptied_.size() < q_) emptied_.assign(static_cast<std::size_t>(q_), 0);
        steps_.clear();
        int64_t filled = 0;
        for (int32_t p = begin; p < end; ++p) {
            const uint32_t x = static_cast<uint32_t>(x_[row_col_[p]]);
            if (x == 0) {
                ++filled;
                continue;
            }
            const uint32_t times = mul(minus(x), factor_inverse_[p - begin]);
            ++emptied_[times];
            steps_.push_back(times);
        }
        int64_t gain = filled;
        uint32_t best = 0;
        for (const uint64_t times : steps_) {
            const int64_t here = emptied_[times];
            if (here > gain || (here == gain && best != 0 && times < best)) {
                gain = here;
                best = static_cast<uint32_t>(times);
            }
        }
        for (const uint64_t times : steps_) emptied_[times] = 0;
        weight -= gain - filled;
        return best;
    }

    // Every combination of the rows of each part, in lexicographic order; the first lightest stays.
    void try_all(int32_t n, int32_t rows, int64_t weight, int64_t least) {
        // Rows that share a column belong together.
        part_.resize(static_cast<std::size_t>(rows));
        head_.assign(static_cast<std::size_t>(n), -1);
        for (int32_t k = 0; k < rows; ++k) part_[k] = k;
        auto top = [&](int32_t k) {
            while (part_[k] != k) k = part_[k] = part_[part_[k]];
            return k;
        };
        for (int32_t k = 0; k < rows; ++k) {
            for (int32_t p = row_begin_[k]; p < row_begin_[k + 1]; ++p) {
                int32_t& owner = head_[row_col_[p]];
                if (owner < 0) {
                    owner = k;
                } else {
                    const int32_t a = top(owner), b = top(k);
                    if (a != b) part_[std::max(a, b)] = std::min(a, b);
                }
            }
        }
        for (int32_t first = 0; first < rows && weight > least; ++first) {
            if (top(first) != first) continue;
            order_.clear();
            for (int32_t k = first; k < rows; ++k)
                if (top(k) == first) order_.push_back(k);
            const std::size_t size = order_.size();
            digits_.assign(size, 0);
            best_.assign(size, 0);
            // The last row is not stepped through: `best_multiple` gives its best multiple.
            const std::size_t outer = size - 1;
            const int32_t inner = order_[outer];
            factor_inverse_.clear();
            for (int32_t p = row_begin_[inner]; p < row_begin_[inner + 1]; ++p)
                factor_inverse_.push_back(row_val_[p] == 1 ? 1 : inverse_mod(row_val_[p], T.q));
            int64_t lightest = weight;
            while (true) {
                int64_t to = weight;
                const uint32_t times = best_multiple(inner, to);
                if (to < lightest) {
                    lightest = to;
                    for (std::size_t k = 0; k < outer; ++k) best_[k] = static_cast<uint64_t>(digits_[k]);
                    best_[outer] = times;
                    if (lightest <= least) break;
                }
                std::size_t at = outer;
                while (at > 0) {
                    --at;
                    add_row(order_[at], 1, weight);
                    if (static_cast<uint64_t>(++digits_[at]) < q_) break;
                    digits_[at] = 0;
                    if (at == 0) at = size;    // every combination was tried
                    if (at == size) break;
                }
                if (outer == 0 || at == size) break;
            }
            for (std::size_t k = 0; k < size; ++k) {
                const uint64_t to = (best_[k] + q_ - static_cast<uint64_t>(digits_[k])) % q_;
                if (to != 0) add_row(order_[k], to, weight);
            }
        }
    }

    // For a row with nonzero entries, each column vanishes at exactly one
    // multiple. Count them once. Moving by t shifts the histogram by t, so
    // the increasing multipliers make exactly the same choices as descend.
    void descend_five(int32_t rows) {
        constexpr uint32_t inverse[] = {0, 1, 3, 2, 4};
        for (bool improved = true; improved;) {
            improved = false;
            for (int32_t k = 0; k < rows; ++k) {
                int32_t zeros[5]{};
                const int32_t begin = row_begin_[k], end = row_begin_[k + 1];
                for (int32_t p = begin; p < end; ++p) {
                    const uint32_t x = static_cast<uint32_t>(x_[row_col_[p]]);
                    ++zeros[((5 - x) * inverse[row_val_[p]]) % 5];
                }
                uint32_t shift = 0;
                for (uint32_t t = 1; t < 5; ++t) {
                    const uint32_t next = (shift + t) % 5;
                    if (zeros[next] > zeros[shift]) shift = next;
                }
                if (shift == 0) continue;
                improved = true;
                for (int32_t p = begin; p < end; ++p) {
                    uint64_t& x = x_[row_col_[p]];
                    x = (static_cast<uint32_t>(x) + shift * row_val_[p]) % 5;
                }
            }
        }
    }

    // The greedy descent of `_min_weight_from_rref`: for each row the multiples that zero an
    // entry of x, in increasing order, listed again after every step that lowers the weight.
    void descend(int32_t rows, int64_t weight) {
        bool improved = true;
        while (improved) {
            improved = false;
            for (int32_t k = 0; k < rows; ++k) {
                const int32_t begin = row_begin_[k];
                const int32_t end = row_begin_[k + 1];
                factor_inverse_.clear();
                for (int32_t p = begin; p < end; ++p)
                    factor_inverse_.push_back(row_val_[p] == 1 ? 1 : inverse_mod(row_val_[p], T.q));
                uint64_t last = 0;
                while (true) {
                    steps_.clear();
                    for (int32_t p = begin; p < end; ++p) {
                        const uint32_t x = static_cast<uint32_t>(x_[row_col_[p]]);
                        if (x != 0) steps_.push_back(mul(minus(x), factor_inverse_[p - begin]));
                    }
                    std::sort(steps_.begin(), steps_.end());
                    bool accepted = false;
                    for (std::size_t c = 0; c < steps_.size() && !accepted; ++c) {
                        const uint64_t times = steps_[c];
                        if (times <= last || (c > 0 && times == steps_[c - 1])) continue;
                        int64_t to = weight;
                        for (int32_t p = begin; p < end; ++p) {
                            const uint64_t x = x_[row_col_[p]];
                            to += static_cast<int64_t>((x + times * row_val_[p]) % q_ != 0) - static_cast<int64_t>(x != 0);
                        }
                        if (to >= weight) continue;
                        add_row(k, times, weight);
                        improved = accepted = true;
                        last = times;
                    }
                    if (!accepted) break;
                }
            }
        }
    }
};

// Decodes sparse syndromes (`_decode_batch`'s shot_ptr, defect_det, defect_val). The shots it leaves
// are listed in `rest`, with their rows of `out` untouched, and counted in the result. `large` says
// which of the others had a cluster above `max_cells`. If supplied, `pending` marks shots whose
// unread parts may still set that flag. The caller retains these shots for the first read.
int64_t decode_growth(const GrowthTables& tables, I64In1 shot_ptr, I64In1 defect_det, I64In1 defect_val,
                      int64_t max_cells, int64_t limit, int64_t cap, I64Out2 out, I64Out1 rest, BoolOut1 large,
                      std::optional<BoolOut1> pending, bool unread_only) {
    const int64_t shots = static_cast<int64_t>(shot_ptr.shape(0)) - 1;
    const int64_t size = static_cast<int64_t>(defect_det.shape(0));
    if (shots < 0 || static_cast<int64_t>(defect_val.shape(0)) != size || static_cast<int64_t>(out.shape(0)) != shots ||
        static_cast<int64_t>(out.shape(1)) != tables.observables || static_cast<int64_t>(rest.shape(0)) < shots ||
        static_cast<int64_t>(large.shape(0)) < shots || (pending && static_cast<int64_t>(pending->shape(0)) < shots))
        throw std::invalid_argument("decode_growth: arrays of the wrong shape");
    const int64_t* ptr = shot_ptr.data();
    if (ptr[0] != 0 || ptr[shots] != size) throw std::invalid_argument("decode_growth: shot_ptr does not match");
    for (int64_t s = 0; s < shots; ++s)
        if (ptr[s + 1] < ptr[s]) throw std::invalid_argument("decode_growth: shot_ptr does not match");
    for (int64_t k = 0; k < size; ++k)
        if (defect_det.data()[k] < 0 || defect_det.data()[k] >= tables.detectors)
            throw std::invalid_argument("decode_growth: a detector past the tables");
    if (unread_only && pending) throw std::invalid_argument("cannot defer a flag while reading it");
    nb::gil_scoped_release release;
    if (unread_only) {
        // On first access the visible parts are already solved. Reproduce
        // only the events omitted from those rows, stopping at the first
        // cluster whose augmented matrix would need a sparse solve.
        UnreadCounter counter;
        sdim_native::Interrupt interrupt;
        std::vector<std::pair<int32_t, uint32_t>> fired;
        for (int64_t s = 0; s < shots; ++s) {
            fired.clear();
            if (!tables.unread.empty() && tables.unread_cells > max_cells && tables.unread_cells <= limit) {
                for (int64_t k = ptr[s]; k < ptr[s + 1]; ++k) {
                    const auto t = static_cast<int32_t>(defect_det.data()[k]);
                    if (!tables.unread[t]) continue;
                    int64_t v = defect_val.data()[k];
                    if (v < 0 || v >= tables.q) v = (v % tables.q + tables.q) % tables.q;
                    if (v != 0) fired.emplace_back(t, static_cast<uint32_t>(v));
                }
            }
            large.data()[s] = !fired.empty() && counter.large(tables, fired, max_cells, &interrupt);
        }
        return 0;
    }
    bool* later = pending ? pending->data() : nullptr;
    Grower grower(tables, max_cells, limit, cap, later != nullptr);
    const int64_t q = tables.q;
    int64_t left = 0;
    for (int64_t s = 0; s < shots; ++s) {
        if (ptr[s] == ptr[s + 1]) {
            // No event. The row of `out` stays as it is, like one without a cluster.
            large.data()[s] = false;
            if (later) later[s] = false;
            continue;
        }
        grower.begin();
        for (int64_t k = ptr[s]; k < ptr[s + 1]; ++k) {
            int64_t v = defect_val.data()[k];
            if (v < 0 || v >= q) v = (v % q + q) % q;
            if (v != 0) grower.event(static_cast<int32_t>(defect_det.data()[k]), static_cast<uint32_t>(v));
        }
        const bool solved = grower.decode(out.data() + s * tables.observables);
        if (later) later[s] = solved && grower.pending();
        if (solved)
            large.data()[s] = grower.large();
        else
            rest.data()[left++] = s;
    }
    return left;
}

// The non-zero entries mod q of a dense batch, in CSR form (`_dense_to_sparse`).
struct Sparse {
    std::vector<int64_t> ptr, det, val;
};

// `scan` for the rows from s on while they are dense. Returns the first row that it has not read.
// out.ptr has its full length already.
template <class V>
[[gnu::noinline]] int64_t scan_dense(const V* rows, int64_t s, int64_t shots, int64_t nd, int64_t q, Sparse& out, bool boolean) {
    const auto many = (nd + 3) / 4;
    for (int64_t found = many; s < shots && found >= many; ++s) {
        const V* row = rows + s * nd;
        // A dense row is cheaper to compact into a full row of slots.
        // Each iteration consumes at most one slot, even if the caller
        // changes the next row after the previous density was measured.
        const auto first = out.det.size();
        const auto past = first + static_cast<std::size_t>(nd);
        out.det.resize(past);
        out.val.resize(past);
        auto at = first;
        for (int64_t t = 0; t < nd; ++t) {
            const int64_t v = boolean ? row[t] != 0 : sdim_native::residue(row[t], q);
            out.det[at] = t;
            out.val[at] = v;
            at += v != 0;
        }
        out.det.resize(at);
        out.val.resize(at);
        out.ptr[static_cast<std::size_t>(s) + 1] = static_cast<int64_t>(at);
        found = static_cast<int64_t>(at - first);
    }
    return s;
}

template <class V>
void scan(const V* rows, int64_t shots, int64_t nd, int64_t q, Sparse& out, bool boolean = false) {
    constexpr int64_t kChunk = 64 / static_cast<int64_t>(sizeof(V)), kWord = kChunk / 8;
    // Decide from actual emitted residues and bound speculative space
    // to one 32 KiB row per vector. Never size a buffer from an estimate.
    const int64_t many = nd >= 16 && nd <= 4096 ? (nd + 3) / 4 : nd + 1;
    out.ptr.assign(static_cast<std::size_t>(shots) + 1, 0);
    int64_t* const ptr = out.ptr.data();
    // Most rows are short and empty, so the loop leaves the vectors alone until a value comes.
    int64_t total = 0;
    for (int64_t s = 0; s < shots;) {
        const V* row = rows + s * nd;
        const int64_t first = total;
        auto take = [&](int64_t t) {
            if (row[t] == 0) return;
            const int64_t v = boolean ? 1 : sdim_native::residue(row[t], q);
            if (v == 0) return;
            out.det.push_back(t);
            out.val.push_back(v);
            ++total;
        };
        int64_t t = 0;
        for (; t + kChunk <= nd; t += kChunk) {
            uint64_t any = 0;
            for (int64_t k = 0; k < kChunk; k += kWord) {
                uint64_t word;
                std::memcpy(&word, row + t + k, 8);
                any |= word;
            }
            if (any == 0) continue;
            // A mask jumps directly to each nonzero entry, in ascending order.
            for (uint64_t mask = sdim_native::nonzero_mask(row + t); mask != 0; mask &= mask - 1) take(t + std::countr_zero(mask));
        }
        if constexpr (sizeof(V) == 1 && std::endian::native == std::endian::little) {
            for (; t + 8 <= nd; t += 8) {
                uint64_t word;
                std::memcpy(&word, row + t, 8);
                if (word == 0) continue;
                for (word = sdim_native::nonzero_bytes(word); word != 0; word &= word - 1) take(t + (std::countr_zero(word) >> 3));
            }
        }
        for (; t < nd; ++t) take(t);
        ptr[++s] = total;
        if (total - first >= many) {
            s = scan_dense(rows, s, shots, nd, q, out, boolean);
            total = ptr[s];
        }
    }
}

using Owned = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>, nb::c_contig>;

Owned owned(std::vector<int64_t>&& values) {
    auto held = std::make_unique<std::vector<int64_t>>(std::move(values));
    std::vector<int64_t>* p = held.get();
    nb::capsule owner(p, [](void* q) noexcept { delete static_cast<std::vector<int64_t>*>(q); });
    held.release();
    return Owned(p->data(), {p->size()}, owner);
}

nb::tuple fired_detectors(nb::ndarray<nb::ro, nb::ndim<2>, nb::c_contig, nb::device::cpu> rows, int64_t q) {
    if (q < 2) throw std::invalid_argument("fired_detectors: q must be at least 2");
    const int64_t shots = static_cast<int64_t>(rows.shape(0));
    const int64_t nd = static_cast<int64_t>(rows.shape(1));
    const nb::dlpack::dtype type = rows.dtype();
    const void* data = rows.data();
    const bool is_signed = type.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int);
    // A boolean is true whatever its byte is.
    const bool is_boolean = type.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Bool);
    if (!is_signed && !is_boolean && type.code != static_cast<uint8_t>(nb::dlpack::dtype_code::UInt))
        throw std::invalid_argument("fired_detectors: an integer or boolean array is needed");
    Sparse out;
    {
        nb::gil_scoped_release release;
        out.ptr.reserve(static_cast<std::size_t>(shots) + 1);
        switch (type.bits) {
            case 8:
                if (is_signed) scan(static_cast<const int8_t*>(data), shots, nd, q, out);
                else scan(static_cast<const uint8_t*>(data), shots, nd, q, out, is_boolean);
                break;
            case 16:
                if (is_signed) scan(static_cast<const int16_t*>(data), shots, nd, q, out);
                else scan(static_cast<const uint16_t*>(data), shots, nd, q, out);
                break;
            case 32:
                if (is_signed) scan(static_cast<const int32_t*>(data), shots, nd, q, out);
                else scan(static_cast<const uint32_t*>(data), shots, nd, q, out);
                break;
            default:    // uint64 values wrap to int64, as NumPy's conversion does
                scan(static_cast<const int64_t*>(data), shots, nd, q, out);
        }
    }
    return nb::make_tuple(owned(std::move(out.ptr)), owned(std::move(out.det)), owned(std::move(out.val)));
}

// One owned block for the pending shots of a small dense call. Keep only
// the exact entries, with no reference to the input or the grower's pool.
// Unpacking for a flag read makes fresh arrays so retries and concurrent
// readers never share writable storage.
class PendingGrowth {
  public:
    PendingGrowth(const std::vector<int64_t>& shots, const Sparse& csr)
        : rows_(shots.size()), events_(csr.det.size()) {
        data_.reserve(2 * (rows_ + events_) + 1);
        for (const auto* part : {&shots, &csr.ptr, &csr.det, &csr.val})
            data_.insert(data_.end(), part->begin(), part->end());
    }

    nb::object iter() const {
        using sdim_native::numpy_copy;
        const auto* head = data_.data();
        const auto* det = head + 2 * rows_ + 1;
        auto batch = nb::make_tuple(numpy_copy<int64_t>(head + rows_, rows_ + 1),
                                    numpy_copy<int64_t>(det, events_), numpy_copy<int64_t>(det + events_, events_));
        auto pair = nb::make_tuple(numpy_copy<int64_t>(head, rows_), batch);
        nb::object result = nb::steal(PyObject_GetIter(pair.ptr()));
        if (!result.is_valid()) throw nb::python_error();
        return result;
    }

  private:
    std::size_t rows_, events_;
    std::vector<int64_t> data_;
};

// `decode_shots` of a decoder for a few shots, in one call: (predictions, zeros of dtype bool for
// `last_sparse_rows`).  None, with nothing done, for rows that Python must look at (see DetectorRows), for
// shots that decode_growth leaves, and for shots with a cluster above `max_cells`, which Python counts.
class GrowthRows {
  public:
    explicit GrowthRows(const GrowthTables& tables) : T(tables) {}

    template <bool kDefer>
    nb::object decode(nb::handle detections, int64_t max_cells, int64_t limit, int64_t cap) {
        if (T.observables < 1) return nb::none();
        const sdim_native::DetectorRows rows(detections.ptr(), T.detectors, sdim_native::kFewRows);
        if (!rows.ok) return nb::none();
        std::unique_ptr<Work> work = pool_.take();
        if (!work) work = std::make_unique<Work>(T, max_cells, limit, cap);
        // Smallest dense call: the canonical int64 row fits in 16 KiB
        // and the budget covers at least one cell per detector. Use the
        // ordinary reader there, including its refusal of large clusters.
        constexpr int64_t small = (16 * 1024) / sizeof(int64_t);
        const bool defer = kDefer && T.unread_cells > max_cells && T.unread_cells <= limit &&
                           !(rows.shots == 1 && T.detectors <= small && T.detectors <= max_cells);
        work->grower.set_limits(max_cells, limit, cap, defer);
        const auto run = [&] {
            return defer ? solve<true>(rows, *work) : solve<false>(rows, *work);
        };
        bool solved;
        if (rows.bytes() <= sdim_native::kKeepGilBytes) {
            solved = run();
        } else {
            nb::gil_scoped_release release;
            solved = run();
        }
        nb::object out = nb::none();
        if (solved) {
            const auto shots = static_cast<std::size_t>(rows.shots);
            auto& np = sdim_native::numpy_out_detail::numpy();
            void* data = nullptr;
            nb::object predictions = nb::steal(np.empty(np.i64, 2, shots, static_cast<std::size_t>(T.observables), data));
            if (!predictions.is_valid()) throw nb::python_error();
            std::copy(work->out.begin(), work->out.end(), static_cast<int64_t*>(data));
            nb::object sparse = nb::steal(np.empty(np.boolean, 1, shots, 0, data));
            if (!sparse.is_valid()) throw nb::python_error();
            std::fill_n(static_cast<uint8_t*>(data), shots, uint8_t{0});
            if (defer && !work->pending.empty()) {
                auto held = nb::cast(PendingGrowth(work->pending, work->saved), nb::rv_policy::move);
                out = nb::make_tuple(predictions, sparse, held);
            } else {
                out = nb::make_tuple(predictions, sparse);
            }
        }
        pool_.give_back(std::move(work));
        return out;
    }

  private:
    struct Work {
        Work(const GrowthTables& tables, int64_t max_cells, int64_t limit, int64_t cap)
            : grower(tables, max_cells, limit, cap) {}
        Grower grower;
        std::vector<int64_t> out, pending;
        Sparse saved;
    };

    template <bool kDefer>
    bool solve(const sdim_native::DetectorRows& rows, Work& work) const {
        if constexpr (kDefer) {
            work.pending.clear();
            work.saved.ptr.assign(1, 0);
            work.saved.det.clear();
            work.saved.val.clear();
        }
        work.out.assign(static_cast<std::size_t>(rows.shots * T.observables), 0);
        for (int64_t s = 0; s < rows.shots; ++s) {
            work.grower.begin();
            rows.read(s, [&](const auto* row, bool boolean) {
                sdim_native::nonzero_residues(row, boolean, T.detectors, T.q, [&](int64_t t, int64_t v) {
                    work.grower.event(static_cast<int32_t>(t), static_cast<uint32_t>(v));
                    if constexpr (kDefer) {
                        // Keep exactly the entries consumed above, including visible events.
                        work.saved.det.push_back(t);
                        work.saved.val.push_back(v);
                    }
                });
            });
            if (!work.grower.decode(work.out.data() + s * T.observables) || work.grower.large()) return false;
            if constexpr (kDefer) {
                if (work.grower.pending()) {
                    work.pending.push_back(s);
                    work.saved.ptr.push_back(static_cast<int64_t>(work.saved.det.size()));
                } else {
                    const auto keep = static_cast<std::size_t>(work.saved.ptr.back());
                    work.saved.det.resize(keep);
                    work.saved.val.resize(keep);
                }
            }
        }
        return true;
    }

    const GrowthTables& T;
    sdim_native::WorkPool<Work> pool_;
};

// Decoding a model with many equal passes on the tables of the same model with few passes
// (native/folded-decoder-graph.md). `Level` is one such short graph. Its detectors [lo, hi) have the
// edges that they have in the whole model, moved by whole passes. A window at offset o reads the
// detector u of the whole model as u - o * detectors.
struct Level {
    const GrowthTables* tables;
    int64_t passes, lo, hi;
};

struct Folded {
    int64_t passes = 0;       // of the whole model
    int64_t detectors = 0;    // per pass
    int64_t size = 0;         // detectors of the whole model
    int64_t reach = 0;        // the furthest apart that an edge joins two detectors
    int64_t margin = 0;       // passes before the first event of a window
    int64_t keep = 0;         // and further ones whose clusters a window can still meet
};

// One shot in windows. Two sets of events that are decoded apart give what they give together when
// their clusters share no detector and no edge that grew from both ends, since a cluster meets
// others only there. So a window decodes its events. A cluster that reaches the end of its window
// waits for the next one, and any other cluster that a later one can meet keeps a record of its
// detectors. A cluster meets a record when it holds one of these detectors or has grown an edge
// towards one, which is more than needed and never less. Clusters that meet are taken back and
// decoded together, which repeats until none meet.
class Slider {
  public:
    struct Event {
        int64_t det;
        uint32_t value;
    };
    // Clusters left to the other kernel: (shot, level, offset) and events in the detectors of that level.
    struct Pending {
        std::vector<int64_t> shot, level, offset, ptr{0}, det, val;
    };
    // What became of a shot. Only kLonger asks for a longer graph, when a cluster fits in no level.
    // kTooLarge is a cluster with more cells than the limits allow, on any graph.
    enum Status { kDone = 0, kLonger = 1, kTooLarge = 2 };

    Slider(const Folded& folded, const std::vector<Level>& levels, int64_t max_cells, int64_t limit, int64_t cap,
           bool every, const sdim_native::FoldedUnread* unread)
        : every_(every), unread_(unread), F(folded), levels_(levels), no_(levels[0].tables->observables), q_(levels[0].tables->q),
          one_(static_cast<std::size_t>(no_)), sum_(static_cast<std::size_t>(no_)) {
        for (const Level& level : levels)
            growers_.push_back(std::make_unique<Grower>(*level.tables, max_cells, limit, cap));
        slots_.resize(1024);
    }

    // Decodes a shot. The caller decodes one that is not kDone otherwise.
    Status decode(const std::vector<Event>& events, int64_t shot, int64_t* out, Pending& pending) {
        const std::size_t clusters = pending.shot.size(), entries = pending.det.size();
        // Drops the clusters of a run that did not end.
        const auto undo = [&] {
            pending.shot.resize(clusters);
            pending.level.resize(clusters);
            pending.offset.resize(clusters);
            pending.ptr.resize(clusters + 1);
            pending.det.resize(entries);
            pending.val.resize(entries);
        };
        // How far behind its window a run keeps the clusters. A cluster that reaches further back
        // starts a run that keeps more.
        const int64_t longest = 4 * (levels_[0].hi - levels_[0].lo);
        for (const int64_t keep : {F.keep * F.detectors, std::max(longest, F.keep * F.detectors), kAll}) {
            too_far_ = false;
            const Status status = unread_ ? run<true>(events, shot, keep, pending) : run<false>(events, shot, keep, pending);
            if (status != kDone || too_far_) undo();
            if (status != kDone) return status;
            if (too_far_) {
                ++restarts_;
                continue;
            }
            for (int64_t o = 0; o < no_; ++o) out[o] = static_cast<int64_t>(sum_[o]);
            return kDone;
        }
        return kTooLarge;  // not reached, as a run that keeps all is never too far
    }

    int64_t taken_back() const { return taken_back_; }
    int64_t windows() const { return windows_; }
    int64_t again() const { return again_; }
    int64_t restarts() const { return restarts_; }

  private:
    struct Record {
        bool alive;
        int32_t first, last;     // its events, a list in `events_`
        int64_t high;            // its last detector
        int32_t level;           // the level that decoded it, for `open`
        int64_t offset;
        bool open;               // left to the other kernel
    };
    struct Held {
        Event event;
        int32_t next;
    };
    struct Slot {
        int64_t key = 0;
        uint32_t epoch = 0;
        int32_t record = 0;
    };

    static constexpr int64_t kAll = INT64_MAX;
    const bool every_;                 // leaves every cluster to the other kernel
    const sdim_native::FoldedUnread* const unread_;
    const Folded F;
    const std::vector<Level> levels_;
    const int64_t no_;
    const uint64_t q_;
    std::vector<std::unique_ptr<Grower>> growers_;
    std::vector<Record> records_;
    std::vector<uint64_t> moves_;      // (records, observables)
    std::vector<Held> events_;
    std::vector<Slot> slots_;          // open addressing, by detector of the whole model
    std::size_t used_ = 0;
    uint32_t epoch_ = 0;
    std::vector<uint64_t> one_, sum_;
    std::vector<Event> group_;
    std::vector<int32_t> roots_;
    struct Found {
        int32_t root;
        int64_t bottom, top;       // its first and last detector
    };
    std::vector<Found> found_;
    std::vector<Event> window_, wait_;
    std::vector<std::vector<Event>> queue_;
    int64_t live_ = 0;                 // records that end before it are gone
    int64_t high_ = 0;                 // the largest `high` of any record
    bool too_far_ = false;
    int64_t taken_back_ = 0, windows_ = 0, again_ = 0, restarts_ = 0;
    sdim_native::Interrupt interrupt_;

    int64_t last_offset(const Level& level) const { return F.passes - level.passes; }
    int64_t low(const Level& level, int64_t offset) const {
        return offset == 0 ? 0 : level.lo + offset * F.detectors;
    }
    int64_t high(const Level& level, int64_t offset) const {
        return offset == last_offset(level) ? F.size : level.hi + offset * F.detectors;
    }

    static std::size_t hash(int64_t key) {
        const uint64_t h = static_cast<uint64_t>(key) * 0x9E3779B97F4A7C15ULL;
        return static_cast<std::size_t>(h ^ (h >> 32));
    }

    // The living record that holds a detector, or -1.
    int32_t owner(int64_t key) const {
        const std::size_t mask = slots_.size() - 1;
        for (std::size_t i = hash(key) & mask; slots_[i].epoch == epoch_; i = (i + 1) & mask)
            if (slots_[i].key == key) return records_[slots_[i].record].alive ? slots_[i].record : -1;
        return -1;
    }

    void set_owner(int64_t key, int32_t record) {
        if (2 * (used_ + 1) > slots_.size()) rebuild();
        place(key, record);
    }

    void place(int64_t key, int32_t record) {
        const std::size_t mask = slots_.size() - 1;
        std::size_t i = hash(key) & mask;
        while (slots_[i].epoch == epoch_ && slots_[i].key != key) i = (i + 1) & mask;
        used_ += slots_[i].epoch != epoch_;
        slots_[i] = {key, epoch_, record};
    }

    // Drops the keys of dead and past records, and doubles the table when that is not enough.
    void rebuild() {
        std::vector<Slot> kept;
        for (const Slot& s : slots_) {
            if (s.epoch != epoch_) continue;
            const Record& r = records_[s.record];
            if (r.alive && r.high + F.reach >= live_) kept.push_back(s);
        }
        std::size_t size = slots_.size();
        while (size < 4 * kept.size()) size *= 2;
        slots_.assign(size, Slot{});
        used_ = 0;
        for (const Slot& s : kept) place(s.key, s.record);
    }

    void clear() {
        records_.clear();
        moves_.clear();
        events_.clear();
        used_ = 0;
        high_ = -1;
        if (epoch_ == UINT32_MAX) {
            std::fill(slots_.begin(), slots_.end(), Slot{});
            epoch_ = 0;
        }
        ++epoch_;
    }

    void add_move(uint64_t* to, const uint64_t* move, bool back = false) const {
        for (int64_t o = 0; o < no_; ++o) {
            const uint64_t s = to[o] + (back ? (q_ - move[o]) % q_ : move[o]);
            to[o] = s >= q_ ? s - q_ : s;
        }
    }

    int32_t new_record(int32_t level, int64_t offset) {
        const int32_t r = static_cast<int32_t>(records_.size());
        records_.push_back({true, -1, -1, -1, level, offset, false});
        moves_.resize(moves_.size() + static_cast<std::size_t>(no_), 0);
        return r;
    }

    void give_event(int32_t r, Event event) {
        const int32_t at = static_cast<int32_t>(events_.size());
        events_.push_back({event, -1});
        Record& record = records_[r];
        if (record.first < 0) record.first = at;
        else events_[record.last].next = at;
        record.last = at;
    }

    void leave_open(int32_t level, int64_t offset, int64_t shot, std::vector<Event>& events, Pending& pending) const {
        std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) { return a.det < b.det; });
        for (const Event& e : events) {
            pending.det.push_back(e.det - offset * F.detectors);
            pending.val.push_back(e.value);
        }
        pending.shot.push_back(shot);
        pending.level.push_back(level);
        pending.offset.push_back(offset);
        pending.ptr.push_back(static_cast<int64_t>(pending.det.size()));
    }

    void events_of(int32_t r, std::vector<Event>& to) const {
        for (int32_t e = records_[r].first; e >= 0; e = events_[e].next) to.push_back(events_[e].event);
    }

    static void load(Grower& grower, const std::vector<Event>& events, int64_t shift) {
        grower.begin();
        for (const Event& e : events) grower.fire(static_cast<int32_t>(e.det - shift), e.value);
    }

    // Whether no observable can see a cluster, so that it needs no correction. All of its detectors are in one connected part.
    // Without marks the kernel is compiled without the question, as even one more branch made it up to 4 % slower.
    template <bool kMarks>
    bool unseen(int32_t cluster, int64_t shift) const {
        if constexpr (kMarks) return unread_->steps(cluster + shift) != 0;
        return false;
    }

    // Writes a cluster of a decoded window into a record: its events and detectors.
    template <bool kMarks>
    void write(Grower& grower, int32_t cluster, int64_t offset, int32_t r) {
        const int64_t shift = offset * F.detectors;
        Record& record = records_[r];
        // `high` comes first: `set_owner` may drop the detectors of records that end too early.
        grower.each_member(cluster, [&](int32_t t, uint32_t) { record.high = std::max<int64_t>(record.high, t + shift); });
        grower.each_member(cluster, [&](int32_t t, uint32_t value) {
            if (value != 0) give_event(r, {t + shift, value});
            set_owner(t + shift, r);
        });
        high_ = std::max(high_, record.high);
        if (unseen<kMarks>(cluster, shift)) return;
        if (!every_ && grower.solve_cluster(cluster, one_.data())) {
            add_move(moves_.data() + r * no_, one_.data());
            add_move(sum_.data(), one_.data());
        } else {
            record.open = true;
        }
    }

    // Decodes `group_` together with every record that it meets, and records the clusters.
    template <bool kMarks>
    Status settle() {
        while (true) {
            interrupt_(group_.size());
            std::sort(group_.begin(), group_.end(), [](const Event& a, const Event& b) { return a.det < b.det; });
            again_ += static_cast<int64_t>(group_.size());
            const int64_t first = group_.front().det, last = group_.back().det;
            std::size_t at = 0;
            int64_t offset = 0;
            for (;; ++at) {
                if (at == levels_.size()) return kLonger;
                const Level& level = levels_[at];
                // The window with the events in its middle.
                const int64_t spare = first + last - level.lo - level.hi;
                offset = spare <= 0 ? 0 : std::min(spare / (2 * F.detectors), last_offset(level));
                const int64_t lo = low(level, offset), hi = high(level, offset);
                if (first < lo || last >= hi) continue;
                Grower& grower = *growers_[at];
                load(grower, group_, offset * F.detectors);
                if (!grower.grow_all()) return kTooLarge;
                bool inside = true;
                const int64_t shift = offset * F.detectors;
                int64_t bottom = first;
                grower.each_cluster([&](int32_t c) {
                    grower.each_member(c, [&](int32_t t, uint32_t) {
                        inside = inside && t + shift >= lo && t + shift < hi;
                        bottom = std::min<int64_t>(bottom, t + shift);
                    });
                });
                if (!inside) continue;
                if (bottom - F.reach < live_) {
                    too_far_ = true;
                    return kDone;
                }
                break;
            }
            Grower& grower = *growers_[at];
            const int64_t shift = offset * F.detectors;
            bool met = false;
            auto meet = [&](int64_t key) {
                const int32_t r = owner(key);
                if (r < 0) return;
                ++taken_back_;
                met = true;
                events_of(r, group_);
                add_move(sum_.data(), moves_.data() + r * no_, true);
                records_[r].alive = false;
            };
            grower.each_cluster([&](int32_t c) {
                grower.each_member(c, [&](int32_t t, uint32_t) { meet(t + shift); });
                grower.each_neighbor(c, high_ - shift, F.reach, [&](int32_t t) { meet(t + shift); });
            });
            if (met) continue;
            roots_.clear();
            grower.each_cluster([&](int32_t c) { roots_.push_back(c); });
            for (const int32_t c : roots_) write<kMarks>(grower, c, offset, new_record(static_cast<int32_t>(at), offset));
            return kDone;
        }
    }

    template <bool kMarks>
    Status run(const std::vector<Event>& events, int64_t shot, int64_t keep, Pending& pending) {
        const bool keep_all = keep == kAll;
        const Level& level = levels_[0];
        Grower& grower = *growers_[0];
        std::fill(sum_.begin(), sum_.end(), 0);
        clear();
        live_ = keep_all ? INT64_MIN : 0;
        // The offset of the window whose own events start at detector u.
        auto offset_of = [&](int64_t u) {
            const int64_t at = (u - level.lo) / F.detectors - F.margin;
            return std::max<int64_t>(0, std::min(at, last_offset(level)));
        };
        std::size_t next_event = 0;
        wait_.clear();
        while (next_event < events.size() || !wait_.empty()) {
            const int64_t offset = offset_of(wait_.empty() ? events[next_event].det : wait_.front().det);
            const int64_t shift = offset * F.detectors;
            const int64_t lo = low(level, offset), hi = high(level, offset);
            const int64_t cut = hi == F.size ? INT64_MAX : hi;
            window_.swap(wait_);
            wait_.clear();
            while (next_event < events.size() && events[next_event].det < hi) window_.push_back(events[next_event++]);
            if (!keep_all) live_ = std::max(live_, lo - F.reach - keep);
            if (high_ + F.reach < live_ && !keep_all && !records_.empty()) {
                finish(shot, pending);
                clear();
            }
            ++windows_;
            interrupt_(window_.size());
            load(grower, window_, shift);
            if (!grower.grow_to(cut == INT64_MAX ? cut : cut - shift)) return kTooLarge;
            queue_.clear();
            found_.clear();
            auto events_in = [&](int32_t c, std::vector<Event>& to) {
                grower.each_member(c, [&](int32_t t, uint32_t value) {
                    if (value != 0) to.push_back({t + shift, value});
                });
            };
            grower.each_cluster([&](int32_t c) {
                int64_t bottom = INT64_MAX, top = -1, first = INT64_MAX;
                grower.each_member(c, [&](int32_t t, uint32_t value) {
                    bottom = std::min<int64_t>(bottom, t + shift);
                    top = std::max<int64_t>(top, t + shift);
                    if (value != 0) first = std::min<int64_t>(first, t + shift);
                });
                // It waits when the events behind the window may reach it, unless the next window
                // would not start later than this one.
                if (cut != INT64_MAX && top + F.reach >= cut && offset_of(first) > offset) {
                    events_in(c, wait_);
                    return;
                }
                bool meets = bottom < lo || top >= hi;
                if (!meets && bottom - F.reach <= high_) {
                    grower.each_member(c, [&](int32_t t, uint32_t) { meets = meets || owner(t + shift) >= 0; });
                    if (!meets)
                        grower.each_neighbor(c, high_ - shift, F.reach,
                                             [&](int32_t t) { meets = meets || owner(t + shift) >= 0; });
                }
                if (meets) {
                    queue_.emplace_back();
                    events_in(c, queue_.back());
                } else {
                    found_.push_back({c, bottom, top});
                }
            });
            std::sort(wait_.begin(), wait_.end(), [](const Event& a, const Event& b) { return a.det < b.det; });
            // From here on nothing before `next` can be met.
            const int64_t follow = !wait_.empty() ? wait_.front().det
                                   : next_event < events.size() ? events[next_event].det : INT64_MAX;
            const int64_t next = keep_all ? INT64_MIN
                                 : follow == INT64_MAX ? INT64_MAX : low(level, offset_of(follow)) - F.reach - keep;
            for (const Found& found : found_) {
                // A cluster that is decoded again may meet any other one of this window.
                if (!queue_.empty() || found.top + F.reach >= next) {
                    write<kMarks>(grower, found.root, offset, new_record(0, offset));
                } else if (unseen<kMarks>(found.root, shift)) {
                    continue;
                } else if (!every_ && grower.solve_cluster(found.root, one_.data())) {
                    add_move(sum_.data(), one_.data());
                } else {
                    group_.clear();
                    events_in(found.root, group_);
                    leave_open(0, offset, shot, group_, pending);
                }
            }
            for (const std::vector<Event>& events_again : queue_) {
                group_ = events_again;
                const Status status = settle<kMarks>();
                if (status != kDone || too_far_) return status;
            }
        }
        finish(shot, pending);
        return kDone;
    }

    // Hands out the open records.
    void finish(int64_t shot, Pending& pending) {
        for (std::size_t r = 0; r < records_.size(); ++r) {
            const Record& record = records_[r];
            if (!record.alive || !record.open) continue;
            // The other kernel decodes all of its events, so the part that was solved goes.
            add_move(sum_.data(), moves_.data() + static_cast<int64_t>(r) * no_, true);
            group_.clear();
            events_of(static_cast<int32_t>(r), group_);
            leave_open(record.level, record.offset, shot, group_, pending);
        }
    }
};

// Whether a cluster can hold detectors from both sides of a window.
//
// Only the events of the window are grown, all rounds at once as in the whole model. The events outside are not looked at. Instead
// every detector there with an edge into the window is taken for an event of a cluster that never stops, one kind before the window
// and one behind it. A cluster that one of them gets to may have to do with the events outside, so it never stops from then on.
// By induction over the rounds, each other cluster of the window is that of the whole model, and all that the events outside can
// have to do with is in the endless ones. No cluster grows for longer than twice as many rounds as the steps of the farthest
// detector to the boundary. If the two kinds have not met by then, no cluster of the model holds detectors from both sides.
//
// That is right only if no edge jumps over the inside of the window, as it would join the two sides unseen. The last detector before
// the inside and the first one behind it are one more apart than the inside has detectors, and no edge joins detectors that are
// more than `reach` apart. So the inside needs `reach` detectors or more, and the window three times `reach`, with the two ends.
class Separation {
    int32_t low_ = 0, high_ = 0;
    int64_t rounds_ = 0, left_ = 0;
    bool met_ = false;
    std::vector<uint8_t> side_;    // by root: 1 for the endless clusters from before the window, 2 for those from behind
    std::vector<int32_t> outside_;

    bool inside(int32_t t) const { return t >= low_ && t < high_; }

  public:
    // The window is [low, high) of the detectors of `t`, without `reach` at each end, which is the longest way of an edge.
    Separation(const GrowthTables& t, const sdim_native::FoldedUnread& marks, int64_t low, int64_t high)
        : low_(static_cast<int32_t>(low + marks.reach())), high_(static_cast<int32_t>(high - marks.reach())),
          rounds_(2 * marks.farthest()), side_(static_cast<std::size_t>(t.detectors), 0) {
        const auto enters = [&](int32_t u) {
            return std::any_of(t.across.begin() + t.begin[u], t.across.begin() + t.begin[u + 1],
                               [&](int32_t v) { return inside(v); });
        };
        for (auto u = static_cast<int32_t>(low); u < static_cast<int32_t>(high); ++u)
            if (!inside(u) && marks.steps(u) && enters(u)) outside_.push_back(u);
    }

    int32_t low() const { return low_; }
    int32_t high() const { return high_; }

    void begin(std::vector<std::pair<int32_t, uint32_t>>& fired) {
        met_ = false;
        left_ = rounds_;
        for (const auto& event : fired) side_[event.first] = 0;
        for (const int32_t u : outside_) {
            side_[u] = u < low_ ? 1 : 2;
            fired.emplace_back(u, 0);
        }
    }

    UnreadCounter::Next next() {
        if (met_) return UnreadCounter::Next::kNo;
        return --left_ > 0 ? UnreadCounter::Next::kGrow : UnreadCounter::Next::kYes;    // the events had their first round
    }
    bool endless(int32_t root) const { return side_[root] != 0; }
    bool enter(int32_t t) {
        if (!inside(t)) return false;
        side_[t] = 0;
        return true;
    }
    void join(int32_t big, int32_t small) {
        side_[big] |= side_[small];
        met_ |= side_[big] == 3;
    }
};

// The events that decode_growth_folded leaves out because no observable can see them.
//
// A cluster of them may still be one that the whole graph's decoder refuses with an error, when its sparse elimination needs more
// than 2 ** 31 - 1 entries. It holds a matrix with a row and a column for each detector of a cluster, so that takes more than
// 46,340 detectors. Where the marked detectors of the model are more than that, each shot has to show that its clusters stay
// smaller. First by the numbers of its events: in a round of growth a cluster grows by half an edge around each of its events, and
// it stops for good at the boundary. So it never gets further from an event than that event's `steps` to the boundary, and no
// cluster holds two events whose reaches are apart. The events are cut there. In a stretch with room for a larger cluster windows
// are grown that no cluster can cross (`Separation`). Where that fails too, the stretch is decoded with the other events.
class UnreadEvents {
    static constexpr int64_t kMostDetectors = 46340;
    static constexpr int kWindows = 6;   // so many places are tried for a window
    struct Stretch {
        std::size_t first;       // its first event
        int64_t low, high;       // the detectors that its clusters can hold
    };
    const sdim_native::FoldedUnread& marks_;
    const GrowthTables& tables_;
    const Folded& model_;
    const Level& level_;
    const bool small_;
    std::vector<Slider::Event> events_;
    std::vector<Stretch> stretches_;
    std::vector<std::pair<int32_t, uint32_t>> window_;
    std::unique_ptr<UnreadCounter> clusters_;
    std::unique_ptr<Separation> separation_;
    sdim_native::Interrupt interrupt_;

    bool fits(int64_t low, int64_t high) const { return marks_.marked_within(high - low + 1) <= kMostDetectors; }

    // Whether no cluster holds marked detectors from before and from behind the repeated part of the first graph, moved by so many
    // passes. The events of the stretch are first .. past - 1.
    bool separates(int64_t offset, std::size_t first, std::size_t past) {
        if (level_.hi - level_.lo < std::max<int64_t>(1, 3 * marks_.reach())) return false;     // too short (`Separation`)
        if (!clusters_) {
            clusters_ = std::make_unique<UnreadCounter>();
            separation_ = std::make_unique<Separation>(tables_, marks_, level_.lo, level_.hi);
        }
        window_.clear();
        const int64_t shift = offset * model_.detectors;
        const auto before = [](const Slider::Event& e, int64_t t) { return e.det < t; };
        const auto end = events_.begin() + static_cast<std::ptrdiff_t>(past);
        auto e = std::lower_bound(events_.begin() + static_cast<std::ptrdiff_t>(first), end, separation_->low() + shift, before);
        for (; e != end && e->det < separation_->high() + shift; ++e) window_.emplace_back(static_cast<int32_t>(e->det - shift), e->value);
        interrupt_(window_.size());
        separation_->begin(window_);
        return clusters_->grow(tables_, window_, std::numeric_limits<int64_t>::max(), &interrupt_, *separation_);
    }

    // Whether windows cut a stretch into parts with room for small clusters only.
    bool falls_apart(const Stretch& stretch, std::size_t past) {
        const int64_t last = model_.passes - level_.passes, width = level_.hi - level_.lo;
        const int64_t step = std::max<int64_t>(1, width / model_.detectors / 2);
        for (int64_t low = stretch.low; !fits(low, stretch.high);) {
            // The last window whose end is near enough to the start of this part.
            const int64_t room = marks_.span_of(kMostDetectors) + low - level_.hi;
            if (room < 0) return false;
            int64_t offset = std::min(last, room / model_.detectors);
            int tries = 0;
            for (;; offset -= step, ++tries) {
                if (tries == kWindows || offset < 0 || level_.lo + offset * model_.detectors <= low) return false;
                if (separates(offset, stretch.first, past)) break;
            }
            low = level_.lo + offset * model_.detectors;
        }
        return true;
    }

  public:
    UnreadEvents(const sdim_native::FoldedUnread& marks, const Folded& model, const Level& level)
        : marks_(marks), tables_(*level.tables), model_(model), level_(level), small_(marks.marked() <= kMostDetectors) {}

    // Whether the event is left out, for the time being.
    bool take(const Slider::Event& event) {
        const int64_t steps = marks_.steps(event.det);
        if (steps == 0) return false;
        if (small_) return true;
        const int64_t way = steps * marks_.reach();
        Stretch now{events_.size(), event.det - way, event.det + way};
        for (; !stretches_.empty() && stretches_.back().high >= now.low; stretches_.pop_back()) {
            const Stretch& last = stretches_.back();
            now = {last.first, std::min(last.low, now.low), std::max(last.high, now.high)};
        }
        stretches_.push_back(now);
        events_.push_back(event);
        return true;
    }

    // Ends a shot: puts the events of the stretches that may hold a large cluster back into `to`, in their order.
    void give_back(std::vector<Slider::Event>& to) {
        if (stretches_.empty()) return;
        const auto middle = static_cast<std::ptrdiff_t>(to.size());
        for (std::size_t i = 0; i < stretches_.size(); ++i) {
            if (fits(stretches_[i].low, stretches_[i].high)) continue;
            const std::size_t past = i + 1 < stretches_.size() ? stretches_[i + 1].first : events_.size();
            if (falls_apart(stretches_[i], past)) continue;
            to.insert(to.end(), events_.begin() + static_cast<std::ptrdiff_t>(stretches_[i].first),
                      events_.begin() + static_cast<std::ptrdiff_t>(past));
        }
        std::inplace_merge(to.begin(), to.begin() + middle, to.end(),
                           [](const Slider::Event& a, const Slider::Event& b) { return a.det < b.det; });
        events_.clear();
        stretches_.clear();
    }
};

// The marks for the edges of a growth kernel: `place` is (lo, hi, detectors of a pass, passes that the whole graph has more).
// A cluster with a loop of another gain than 1 may go to the other kernel, so a part with such an edge stays.
std::unique_ptr<sdim_native::FoldedUnread> growth_folded_unread(const GrowthTables& t, I64In1 place) {
    if (place.shape(0) != 4) throw std::invalid_argument("growth_folded_unread: four numbers are needed");
    const int64_t* p = place.data();
    auto made = std::make_unique<sdim_native::FoldedUnread>(
        t.detectors, p[0], p[1], p[2], p[3], [&](int64_t u) { return t.begin[u]; }, [&](int64_t k) { return t.across[k]; },
        [&](int64_t k) {
            const int32_t e = t.incident[k];
            return t.moves[e] != 0 || (t.edges[e].side[1].det >= 0 && t.edges[e].gain != 1);
        });
    if (made->empty()) made.reset();
    return made;
}

nb::tuple decode_growth_folded(nb::list tables, I64In2 levels, I64In1 layout, I64In1 shot_ptr, I64In1 defect_det,
                               I64In1 defect_val, int64_t max_cells, int64_t limit, int64_t cap, bool every, I64Out2 out,
                               I64Out1 status, const sdim_native::FoldedUnread* unread) {
    const int64_t shots = static_cast<int64_t>(shot_ptr.shape(0)) - 1;
    const int64_t size = static_cast<int64_t>(defect_det.shape(0));
    if (nb::len(tables) == 0 || levels.shape(0) != nb::len(tables) || levels.shape(1) != 3 || layout.shape(0) != 6 ||
        shots < 0 || static_cast<int64_t>(defect_val.shape(0)) != size || static_cast<int64_t>(out.shape(0)) != shots ||
        static_cast<int64_t>(status.shape(0)) != shots)
        throw std::invalid_argument("decode_growth_folded: arrays of the wrong shape");
    Folded folded;
    const int64_t* l = layout.data();
    folded.passes = l[0], folded.detectors = l[1], folded.size = l[2], folded.reach = l[3], folded.margin = l[4];
    folded.keep = l[5];
    if (folded.passes < 1 || folded.detectors < 1 || folded.reach < 0 || folded.margin < 0 || folded.keep < 0 ||
        folded.passes > (int64_t(1) << 40) || folded.detectors > (int64_t(1) << 31))
        throw std::invalid_argument("decode_growth_folded: a layout that is not valid");
    std::vector<Level> all;
    for (std::size_t i = 0; i < nb::len(tables); ++i) {
        const int64_t* v = levels.data() + 3 * i;
        const Level level{nb::cast<const GrowthTables*>(tables[i]), v[0], v[1], v[2]};
        if (level.tables == nullptr || level.passes < 1 || level.passes > folded.passes || level.lo < 0 ||
            level.hi > level.tables->detectors || level.lo >= level.hi ||
            level.tables->detectors + (folded.passes - level.passes) * folded.detectors != folded.size ||
            level.tables->observables != static_cast<int64_t>(out.shape(1)) || (!all.empty() && level.tables->q != all[0].tables->q))
            throw std::invalid_argument("decode_growth_folded: a level that does not fit the layout");
        all.push_back(level);
    }
    if (unread && unread->size() != folded.size) throw std::invalid_argument("decode_growth_folded: marks of another model");
    // Every window must move on: its first event is at most `margin` + 1 passes behind lo.
    if (all[0].hi - all[0].lo < (folded.margin + 2) * folded.detectors + folded.reach && all[0].passes != folded.passes)
        throw std::invalid_argument("decode_growth_folded: the first level is too short for its margin");
    const int64_t* ptr = shot_ptr.data();
    if (ptr[0] != 0 || ptr[shots] != size) throw std::invalid_argument("decode_growth_folded: shot_ptr does not match");
    for (int64_t s = 0; s < shots; ++s) {
        if (ptr[s + 1] < ptr[s] || ptr[s + 1] > size)
            throw std::invalid_argument("decode_growth_folded: shot_ptr does not match");
        for (int64_t k = ptr[s]; k < ptr[s + 1]; ++k)
            if (defect_det.data()[k] < (k == ptr[s] ? 0 : defect_det.data()[k - 1] + 1) ||
                defect_det.data()[k] >= folded.size)
                throw std::invalid_argument("decode_growth_folded: the detectors of a shot must increase");
    }
    Slider::Pending pending;
    int64_t taken_back = 0, windows = 0, again = 0, restarts = 0;
    {
        nb::gil_scoped_release release;
        if (every) unread = nullptr;
        Slider slider(folded, all, max_cells, limit, cap, every, unread);
        std::optional<UnreadEvents> left_out;
        if (unread) left_out.emplace(*unread, folded, all[0]);
        const int64_t q = all[0].tables->q;
        std::vector<Slider::Event> events;
        for (int64_t s = 0; s < shots; ++s) {
            events.clear();
            for (int64_t k = ptr[s]; k < ptr[s + 1]; ++k) {
                int64_t v = defect_val.data()[k];
                if (v < 0 || v >= q) v = (v % q + q) % q;
                if (v == 0) continue;
                events.push_back({defect_det.data()[k], static_cast<uint32_t>(v)});
                if (left_out && left_out->take(events.back())) events.pop_back();
            }
            if (left_out) left_out->give_back(events);
            status.data()[s] = slider.decode(events, s, out.data() + s * static_cast<int64_t>(out.shape(1)), pending);
        }
        taken_back = slider.taken_back();
        windows = slider.windows();
        again = slider.again();
        restarts = slider.restarts();
    }
    return nb::make_tuple(owned(std::move(pending.shot)), owned(std::move(pending.level)), owned(std::move(pending.offset)), owned(std::move(pending.ptr)),
                          owned(std::move(pending.det)), owned(std::move(pending.val)), taken_back, windows, again,
                          restarts);
}

}  // namespace

namespace sdim_native {
namespace {

class GrowthDecoder final : public ShotDecoder {
public:
    GrowthDecoder(const GrowthTables& tables, int64_t max_cells, int64_t limit, int64_t cap)
        : observables_(tables.observables), grower_(tables, max_cells, limit, cap) {}
    bool decode(const int64_t* detectors, const uint32_t* values, std::size_t n, int64_t* out) override {
        std::fill_n(out, observables_, int64_t{0});
        if (n == 0) {
            large_ = false;
            return true;
        }
        grower_.begin();
        for (std::size_t k = 0; k < n; ++k) grower_.event(static_cast<int32_t>(detectors[k]), values ? values[k] : 1);
        const bool solved = grower_.decode(out);
        large_ = grower_.large();
        return solved;
    }
    bool large() const override { return large_; }

private:
    int64_t observables_;
    bool large_ = false;
    Grower grower_;
};

}  // namespace

bool growth_decoder(nb::handle tables, int64_t max_cells, int64_t limit, int64_t cap, DecoderKind& out) {
    if (!nb::isinstance<GrowthTables>(tables)) return false;
    const auto* const t = nb::cast<const GrowthTables*>(tables);
    out.q = t->q, out.detectors = t->detectors, out.observables = t->observables;
    out.make = [=] { return std::make_unique<GrowthDecoder>(*t, max_cells, limit, cap); };
    return true;
}

void bind_decode_growth(nb::module_& m) {
    nb::class_<GrowthTables>(m, "GrowthTables").def_ro("unread_cells", &GrowthTables::unread_cells);
    nb::class_<PendingGrowth>(m, "_PendingGrowth").def("__iter__", &PendingGrowth::iter);
    nb::class_<GrowthRows>(m, "GrowthRows")
        .def(nb::init<const GrowthTables&>(), nb::keep_alive<1, 2>(), "tables"_a)
        .def("_deferred", &GrowthRows::decode<true>, "detections"_a.none(), "max_cells"_a, "limit"_a, "cap"_a,
             "As for __call__, with a third result in CSR form only if some flags are pending.")
        .def("__call__", &GrowthRows::decode<false>, "detections"_a.none(), "max_cells"_a, "limit"_a, "cap"_a,
             "(predictions, sparse rows) of a few shots from their dense detector values, or None when Python must "
             "decode them.");
    m.def("growth_tables", &growth_tables, "q"_a, "det_ptr"_a.noconvert(), "det_edge"_a.noconvert(),
          "edge_ptr"_a.noconvert(), "edge_det"_a.noconvert(), "edge_coef"_a.noconvert(), "edge_obs"_a.noconvert(),
          "length"_a.noconvert() = nb::none(), "partner_ptr"_a.noconvert() = nb::none(),
          "partner"_a.noconvert() = nb::none(),
          "The tables of decode_growth for shepherd's union_find decoder, or None when an edge touches more than "
          "two detectors.");
    m.def("decode_growth", &decode_growth, "tables"_a, "shot_ptr"_a.noconvert(), "defect_det"_a.noconvert(),
          "defect_val"_a.noconvert(), "max_cells"_a, "limit"_a, "cap"_a, "out"_a.noconvert(), "rest"_a.noconvert(),
          "large"_a.noconvert(), "pending"_a.noconvert() = nb::none(), "unread_only"_a = false,
          "shepherd's union-find kernel `_decode_batch`, with the same predictions; returns the number of shots "
          "left to that kernel.");
    m.def("decode_growth_folded", &decode_growth_folded, "tables"_a, "levels"_a.noconvert(), "layout"_a.noconvert(),
          "shot_ptr"_a.noconvert(), "defect_det"_a.noconvert(), "defect_val"_a.noconvert(), "max_cells"_a, "limit"_a,
          "cap"_a, "every"_a, "out"_a.noconvert(), "status"_a.noconvert(), "unread"_a.none() = nb::none(),
          "decode_growth for a model with many equal passes, on the tables of models with fewer passes.");
    m.def("growth_folded_unread", &growth_folded_unread, "tables"_a, "place"_a.noconvert(),
          "The detectors of a model with many equal passes that no observable can see, from the tables of a few passes, "
          "or None.");
    m.def("fired_detectors", &fired_detectors, "rows"_a.noconvert(), "q"_a,
          "(shot_ptr, detector, value) of the entries of a C-contiguous integer array that are not 0 mod q.");
}

}  // namespace sdim_native
