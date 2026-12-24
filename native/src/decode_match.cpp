// Exact minimum-weight matching of a shot's fired detectors, for shepherd's default "pymatching"
// decoder at q = 2 (`_decode_certified` in pymatching_binarized_qudit_syndromes.py).
//
// `decode_match` solves one linear program per shot, by the primal-dual method of Edmonds: each
// event x has a dual y(x), each blossom a radius, and
//     y(x) + y(z) - 2 * (radii of the blossoms that hold both) <= dist(x, z),    y(x) <= m1(x),
// with m1(x) the distance to the boundary. The events start with half the distance to the nearest
// one. Each event that is left without a partner then grows one tree of tight edges until it
// reaches the boundary or another event that can change its partner. All of this is in int64
// with doubled weights: the events of a tree have duals of one parity, as tight edges of even
// length join them, so half of an even slack is an integer.
//
// `MatchTables` lists the nodes around each node in order of distance (the balls of
// `_certify.tables`). An event x reads its list only up to the distance 2 * y(x): of two events that
// are not known to each other the one with the larger dual has read past the sum of both, so the
// pair is not tight. An event that needs more than its list gets a longer one, which is kept.
//
// The matching itself is not needed. By complementary slackness every correction of minimum
// weight uses tight pairs and tight boundary paths only. When the observables of these tight
// edges are the differences of one mask per event in each connected component, with one mask for
// the component's boundary, every perfect matching of the component moves the same observables, and
// so does the correction that PyMatching finds, whichever it is. A shot where this fails is
// left to PyMatching.
//
// The method is that of J. Edmonds, "Paths, trees, and flowers" (1965). Growing regions around
// detection events is due to O. Higgott and C. Gidney, "Sparse Blossom" (arXiv:2303.15933).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

constexpr int64_t kInf = int64_t(1) << 50;       // `_certify._INF`
constexpr int64_t kFar = int64_t(1) << 40;       // no sum of a shot's lengths below it overflows
constexpr int64_t kFarthest = int64_t(1) << 30;  // the longest distance of a list
constexpr int64_t kMaxEvents = 8192;             // the most events of a shot that is tried
constexpr std::size_t kMostKept = std::size_t(1) << 23;  // the entries of longer lists that a solve starts with
constexpr int32_t kLevels = 3;                   // a longer list has up to 48 * 4^level nodes
constexpr std::size_t kLongest = std::size_t(1) << 22;    // the most entries of the longer lists
constexpr uint64_t kPackMul = 0x0102040810204080ULL;

using U64In2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U64Out2 = nb::ndarray<uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U64In1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Out2 = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64Out1 = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Why a shot is left to PyMatching (`weights` of decode_match).
constexpr int64_t kNoPartner = -1;    // an event without a boundary or a partner, or a search too long
constexpr int64_t kPastLists = -2;    // a dual that reaches past the longest lists
constexpr int64_t kAmbiguous = -3;    // tight edges whose observables do not agree
constexpr int64_t kTooLarge = -4;     // too many events, or tables that cannot be used

struct Entry {
    uint32_t node : 31;   // usable tables have fewer than 2**31 nodes
    uint32_t tied : 1;    // shortest paths differ on at least one observable
    uint32_t dist;     // twice the distance
};

struct Node {
    int64_t m1;        // twice the distance to the boundary
    int64_t reach;     // twice the search radius, prior to filtering by boundary distances
    uint64_t label;    // the observables of a shortest path to the boundary
    uint64_t p;        // with a coboundary: a path from x to y moves p(x) ^ p(y)
    int64_t begin;     // the node's part of `near`
    int32_t size;
    bool tie;          // paths of length m1 may differ in their observables
};

struct Arc {
    int32_t node;
    uint32_t dist;     // twice the weight
    uint64_t mask;
};

// Longer lists for the nodes that needed them. A call borrows one and gives it back.
struct Longer {
    struct List {
        int64_t begin = 0;
        int64_t reach = 0;
        int32_t size = 0;
        int32_t level = 0;
    };
    std::vector<List> lists;
    std::vector<Entry> near;
    std::vector<uint64_t> labels;
    std::vector<int64_t> dist;
    std::vector<uint64_t> label;
    std::vector<uint8_t> tied;
    std::vector<int32_t> touched;
    std::vector<std::pair<int64_t, int32_t>> heap;
};

struct Correction {
    int64_t weight = -1;
    uint64_t mask = 0;
};

struct MatchTables {
    int64_t n = 0;
    bool coboundary = true;
    bool usable = false;
    std::vector<Correction> small;
    std::vector<Node> nodes;
    std::vector<Entry> near;
    std::vector<uint64_t> labels;    // those of `near`, without a coboundary
    std::vector<int64_t> arc_start;
    std::vector<Arc> arcs;
    mutable std::mutex lock;
    mutable std::vector<std::unique_ptr<Longer>> spare;

    // On small graphs an entire row of pair responses fits in a few
    // cache lines. A missing or ambiguous response keeps the general solver.
    void prepare_small() {
        if (n > 64) return;
        small.resize(static_cast<std::size_t>(n * n));
        for (int32_t i = 0; i < n; ++i) {
            const Node& x = nodes[i];
            Correction* row = small.data() + i * n;
            for (int32_t j = 0; j < n; ++j) {
                const Node& z = nodes[j];
                const int64_t apart = x.m1 + z.m1;
                if (!x.tie && !z.tie && apart < kFar && apart < x.reach)
                    row[j] = {apart, x.label ^ z.label};
            }
            for (int32_t j = 0; j < x.size; ++j) {
                const auto& e = near[x.begin + j];
                const auto& z = nodes[e.node];
                const uint64_t mask = coboundary ? x.p ^ z.p : labels[x.begin + j];
                const bool equal = e.dist == x.m1 + z.m1;
                if (e.tied || (equal && (x.tie || z.tie || (x.label ^ z.label) != mask)))
                    row[e.node] = {};
                else
                    row[e.node] = {e.dist, mask};
            }
            // A diagonal element represents one path to the boundary.
            row[i] = !x.tie && x.m1 < kFar ? Correction{x.m1, x.label} : Correction{};
        }
    }

    std::unique_ptr<Longer> borrow() const {
        std::lock_guard<std::mutex> guard(lock);
        if (spare.empty()) return std::make_unique<Longer>();
        auto out = std::move(spare.back());
        spare.pop_back();
        return out;
    }
    void give_back(std::unique_ptr<Longer> longer) const {
        std::lock_guard<std::mutex> guard(lock);
        if (spare.size() < 4) spare.push_back(std::move(longer));
    }
};

MatchTables* make_tables(int64_t n, I64In2 wide, I64In1 ball_ptr, I64In1 ball_node, I64In1 ball_dist,
                         I64In1 radius, int64_t cycle, U64In1 p, U64In1 to_boundary, I64In1 wint, U64In1 masks,
                         I64In1 adj_start, I64In1 adj_other, I64In1 adj_edge) {
    const int64_t entries = static_cast<int64_t>(ball_node.shape(0));
    const int64_t edges = static_cast<int64_t>(wint.shape(0));
    const int64_t arcs = static_cast<int64_t>(adj_other.shape(0));
    if (n < 0 || static_cast<int64_t>(wide.shape(0)) != n || wide.shape(1) < 3 ||
        static_cast<int64_t>(ball_ptr.shape(0)) != n + 1 || static_cast<int64_t>(ball_dist.shape(0)) != entries ||
        static_cast<int64_t>(radius.shape(0)) != n || static_cast<int64_t>(p.shape(0)) != n ||
        static_cast<int64_t>(to_boundary.shape(0)) != n || static_cast<int64_t>(masks.shape(0)) != edges ||
        static_cast<int64_t>(adj_start.shape(0)) < n + 1 || static_cast<int64_t>(adj_edge.shape(0)) != arcs)
        throw std::invalid_argument("match_tables: arrays of the wrong shape");
    const int64_t* bp = ball_ptr.data();
    const int64_t* bn = ball_node.data();
    const int64_t* bd = ball_dist.data();
    const int64_t* as = adj_start.data();
    const int64_t* ao = adj_other.data();
    const int64_t* ae = adj_edge.data();
    if (bp[0] != 0 || bp[n] != entries || as[0] != 0 || as[n] > arcs)
        throw std::invalid_argument("match_tables: the row pointers do not match");
    for (int64_t x = 0; x < n; ++x)
        if (bp[x + 1] < bp[x] || as[x + 1] < as[x])
            throw std::invalid_argument("match_tables: the row pointers do not match");
    for (int64_t e = 0; e < entries; ++e)
        if (bn[e] < 0 || bn[e] >= n) throw std::invalid_argument("match_tables: a ball lists a node past the tables");
    for (int64_t a = 0; a < arcs; ++a)
        if (ao[a] >= n || ae[a] < 0 || ae[a] >= edges)
            throw std::invalid_argument("match_tables: an edge past the tables");

    auto out = std::make_unique<MatchTables>();
    out->n = n;
    out->coboundary = cycle >= kInf;
    if (n >= (int64_t(1) << 31)) return out.release();
    for (int64_t e = 0; e < edges; ++e)
        if (wint.data()[e] <= 0 || wint.data()[e] >= kFarthest) return out.release();
    for (int64_t e = 0; e < entries; ++e)
        if (bd[e] < 0 || bd[e] >= kFarthest) return out.release();

    const int64_t cols = static_cast<int64_t>(wide.shape(1));
    auto m1 = [&](int64_t x) { return wide.data()[x * cols]; };
    out->arc_start.resize(static_cast<std::size_t>(n) + 1);
    out->arcs.reserve(static_cast<std::size_t>(arcs));
    for (int64_t x = 0; x < n; ++x) {
        // Check all boundary distances before adding those of any pair.
        if (m1(x) < 0 || m1(x) > kInf || radius.data()[x] < 0) return out.release();
        out->arc_start[x] = static_cast<int64_t>(out->arcs.size());
        for (int64_t a = as[x]; a < as[x + 1]; ++a)
            if (ao[a] >= 0)
                out->arcs.push_back({static_cast<int32_t>(ao[a]), static_cast<uint32_t>(2 * wint.data()[ae[a]]),
                                     masks.data()[ae[a]]});
    }
    out->arc_start[n] = static_cast<int64_t>(out->arcs.size());

    std::vector<uint64_t> label(static_cast<std::size_t>(n), 0);
    std::vector<int64_t> dist(static_cast<std::size_t>(n), -1);
    std::vector<uint8_t> tied(static_cast<std::size_t>(n), 0);
    out->near.reserve(static_cast<std::size_t>(entries));
    if (!out->coboundary) out->labels.reserve(static_cast<std::size_t>(entries));
    out->nodes.resize(static_cast<std::size_t>(n));
    for (int64_t x = 0; x < n; ++x) {
        const int64_t begin = static_cast<int64_t>(out->near.size());
        const int64_t r = radius.data()[x];
        for (int64_t e = bp[x]; e < bp[x + 1]; ++e) {
            const int64_t y = bn[e];
            if (e > bp[x] && bd[e] < bd[e - 1])
                throw std::invalid_argument("match_tables: a ball that is not in order of distance");
            if (!out->coboundary) {
                // Positive weights put every shortest predecessor before y. Below half
                // the cycle bound one suffices. Otherwise check all shortest paths:
                // a difference at a predecessor also survives the final edge.
                bool found = y == x;
                tied[y] = 0;
                uint64_t mask = 0;
                for (int64_t a = out->arc_start[y]; a < out->arc_start[y + 1]; ++a) {
                    const Arc& arc = out->arcs[a];
                    if (dist[arc.node] < 0 || dist[arc.node] + arc.dist != 2 * bd[e]) continue;
                    const uint64_t next = label[arc.node] ^ arc.mask;
                    if (tied[arc.node] || (found && mask != next)) tied[y] = 1;
                    if (!found) mask = next;
                    found = true;
                    if (2 * bd[e] < cycle || tied[y]) break;
                }
                if (!found) throw std::invalid_argument("match_tables: a ball without shortest paths");
                label[y] = mask;
                dist[y] = 2 * bd[e];
            }
            // Two paths to the boundary are shorter than the path between a pair left out here,
            // and the ball holds only some of the nodes at the distance r.
            if (y == x || bd[e] >= r || bd[e] > m1(x) + m1(y)) continue;
            out->near.push_back({static_cast<uint32_t>(y), tied[y], static_cast<uint32_t>(2 * bd[e])});
            if (!out->coboundary) out->labels.push_back(label[y]);
        }
        if (!out->coboundary)
            for (int64_t e = bp[x]; e < bp[x + 1]; ++e) dist[bn[e]] = -1;
        out->nodes[x] = {2 * m1(x), 2 * std::min(r, kInf), to_boundary.data()[x], p.data()[x], begin,
                         static_cast<int32_t>(static_cast<int64_t>(out->near.size()) - begin),
                         wide.data()[x * cols + 1] <= m1(x)};
    }
    out->prepare_small();
    out->usable = true;
    return out.release();
}

class Matcher {
  public:
    explicit Matcher(const MatchTables& tables)
        : T(tables), fired_(static_cast<std::size_t>(tables.n / 64 + 1), 0),
          slot_(static_cast<std::size_t>(tables.n), 0), longer_(tables.borrow()) {}
    ~Matcher() { T.give_back(std::move(longer_)); }
    Matcher(const Matcher&) = delete;
    Matcher& operator=(const Matcher&) = delete;

    // Lets the longer lists grow until they have every node. A short graph has few of them, and for a
    // shot that this refuses there may be no whole graph to go to.
    void allow_all_nodes() {
        while ((int64_t(48) << (2 * most_levels_)) < T.n) ++most_levels_;
    }

    // The prediction of the events ev[0 .. k), or false when it is left to PyMatching. `weight`
    // is then twice the minimum weight.
    bool solve(int32_t k, const int32_t* ev, uint64_t& mask, int64_t& weight) {
        if (k == 0) {
            mask = 0;
            weight = 0;
            return true;
        }
        if (k <= 4) {
            if (!T.small.empty()) {
                const Correction result = small(k, ev);
                if (result.weight >= 0) {
                    weight = result.weight;
                    mask = result.mask;
                    return true;
                }
            } else if (k <= 2 && few(k, ev, mask, weight)) {
                return true;
            }
        }
        if (static_cast<std::size_t>(k) > vertices_.size()) grow_to(k);
        k_ = k;
        ev_ = ev;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t x = ev[i];
            fired_[x >> 6] |= uint64_t(1) << (x & 63);
            slot_[x] = static_cast<int16_t>(i);
        }
        weight = match(mask);
        for (int32_t i = 0; i < k; ++i) fired_[ev[i] >> 6] = 0;
        return weight >= 0;
    }

    // What `MatchSlider` needs beside `solve`: the duals of the events ev[0 .. k), then the parts
    // that tight edges join, each with its own prediction. 0, or why it fails.
    // No dual grows above the even cap[i], as if a boundary were there.
    int64_t solve_parts(int32_t k, const int32_t* ev, const int64_t* cap) {
        // The lists of earlier solves only save time.
        if (longer_->near.size() > kMostKept) {
            longer_->near.clear();
            longer_->labels.clear();
            longer_->lists.clear();
        }
        if (static_cast<std::size_t>(k) > vertices_.size()) grow_to(k);
        k_ = k;
        ev_ = ev;
        cap_ = cap;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t x = ev[i];
            fired_[x >> 6] |= uint64_t(1) << (x & 63);
            slot_[x] = static_cast<int16_t>(i);
        }
        int64_t failed = start<true>() ? 0 : kNoPartner;
        for (int32_t i = 0; i < k && failed == 0; ++i)
            if (mate_[i].to == kNone) failed = search(i);
        for (int32_t i = 0; i < k && failed == 0; ++i)
            while (2 * vertices_[i].y >= vertices_[i].reach)
                if (!read(i)) {
                    failed = kPastLists;
                    break;
                }
        for (int32_t i = 0; i < k; ++i) fired_[ev[i] >> 6] = 0;
        if (failed == 0) join_parts();
        return failed;
    }
    int64_t dual(int32_t i) const { return vertices_[i].y; }
    // The part of event i, named by one of its events.
    int32_t part(int32_t i) { return find(i); }
    // Whether every correction of least weight of part r moves the observables `mask`.
    bool part_prediction(int32_t r, uint64_t& mask) const {
        mask = part_mask_[r];
        return part_sure_[r] != 0;
    }

    // Calls f(node, distance) for the nodes no further than `upto` from x, but for pairs further
    // apart than their two paths to the boundary. False when the longest list ends before.
    template <class F>
    bool each_near(int32_t x, int64_t upto, F&& f) {
        const Entry* at = T.near.data() + T.nodes[x].begin;
        const Entry* end = at + T.nodes[x].size;
        if (T.nodes[x].reach <= upto) {
            if (longer_->lists.empty()) longer_->lists.resize(static_cast<std::size_t>(T.n));
            while (longer_->lists[x].level == 0 || longer_->lists[x].reach <= upto) {
                if (longer_->lists[x].level >= most_levels_) return false;
                make_longer(x, longer_->lists[x].level + 1);
            }
            at = longer_->near.data() + longer_->lists[x].begin;
            end = at + longer_->lists[x].size;
        }
        for (; at != end && at->dist <= upto; ++at) f(static_cast<int32_t>(at->node), static_cast<int64_t>(at->dist));
        return true;
    }

  private:
    int32_t most_levels_ = kLevels;
    static constexpr int32_t kNone = -1;
    static constexpr int32_t kBoundary = -2;
    static constexpr int8_t kFree = 0, kOuter = 1, kInner = 2, kInside = 3;

    struct Link {
        int64_t dist;
        uint64_t label;
        // j indexes the fired events of a shot. Its unused bits leave room for tied.
        static_assert(kMaxEvents <= (1 << 15));
        int16_t j;
        bool tied;
        int32_t next;
    };
    struct Cursor {
        int32_t vertex;
        std::ptrdiff_t at, remaining;
    };
    std::vector<Cursor> cursors_;
    struct Vertex {
        int64_t y;
        int64_t m1;
        int64_t reach;           // lower bound for unlinked pairs competitive with two boundary paths
        const Entry* at;         // the part of its list that it has not read
        const Entry* end;
        const uint64_t* label;   // the label of `at`, without a coboundary
        int32_t links;           // the last link found, or -1
        int32_t top;             // the outermost blossom that holds it, or itself
        int32_t level;           // 0 with its own list, then the level of the longer one
    };
    struct Edge {
        int32_t from, to;      // events
    };
    struct Blossom {
        int32_t child, children;    // its part of child_ and ring_
        int32_t begin, end;         // its part of held_
        int64_t radius;
    };

    const MatchTables& T;
    std::vector<uint64_t> fired_;
    std::vector<int16_t> slot_;
    std::unique_ptr<Longer> longer_;
    int32_t k_ = 0;
    const int32_t* ev_ = nullptr;
    const int64_t* cap_ = nullptr;
    std::vector<Vertex> vertices_;
    std::vector<Link> links_;
    // By event, then by blossom: the matched edge (from inside, to outside), the edge to the
    // parent of an inner one, the state in the tree, and a mark of the walks to the root.
    std::vector<Edge> mate_, up_;
    std::vector<int8_t> state_;
    std::vector<int32_t> mark_;
    int32_t walk_ = 0;
    std::vector<Blossom> blossoms_;
    std::vector<int32_t> child_, held_, tree_, path_;
    std::vector<Edge> ring_;    // the edge from each child of a blossom to the next one
    std::vector<int32_t> root_;
    std::vector<uint64_t> phase_, wall_;
    std::vector<int8_t> odd_, walled_;
    std::vector<uint64_t> part_mask_;
    std::vector<uint8_t> part_sure_;
    int64_t total_ = 0;

    void grow_to(int32_t k) {
        const std::size_t size = static_cast<std::size_t>(k) + 64;
        vertices_.resize(size);
        root_.resize(size);
        phase_.resize(size);
        wall_.resize(size);
        odd_.resize(size);
        walled_.resize(size);
    }

    // Pair responses already include the two separate paths to the
    // boundary. For four events test the three pairings. For three events
    // the diagonal supplies the remaining singleton in each pairing.
    Correction small(int32_t k, const int32_t* ev) const {
        const Correction* a = T.small.data() + ev[0] * T.n;
        if (k <= 2) return a[ev[k - 1]];
        const int32_t i = ev[0], j = ev[1], p = ev[2];
        const Correction* b = T.small.data() + j * T.n;
        const Correction* c = T.small.data() + p * T.n;
        const int32_t last = k == 3 ? p : ev[3];
        Correction best;
        bool tied = false;
        auto take = [&](Correction x, Correction y) {
            if (x.weight < 0 || y.weight < 0) return false;
            const int64_t cost = x.weight + y.weight;
            const uint64_t mask = x.mask ^ y.mask;
            if (best.weight < 0 || cost < best.weight) {
                best = {cost, mask};
                tied = false;
            } else if (cost == best.weight && mask != best.mask) {
                tied = true;
            }
            return true;
        };
        if (!take(a[j], c[last]) || !take(a[p], b[k == 3 ? j : last]) ||
            !take(a[k == 3 ? i : last], b[p]) || tied)
            return {};
        return best;
    }

    // One or two events, when the first one's list settles it.
    bool few(int32_t k, const int32_t* ev, uint64_t& mask, int64_t& weight) const {
        const Node& x = T.nodes[ev[0]];
        if (k == 1) {
            if (x.tie || x.m1 >= kFar) return false;
            mask = x.label;
            weight = x.m1;
            return true;
        }
        const Node& z = T.nodes[ev[1]];
        const int64_t apart = x.m1 + z.m1;
        const Entry* at = T.near.data() + x.begin;
        const uint32_t other = static_cast<uint32_t>(ev[1]);
        for (int32_t e = 0; e < x.size; ++e) {
            if (at[e].node != other) continue;
            const int64_t dist = at[e].dist;
            if (dist >= apart || at[e].tied) return false;
            mask = T.coboundary ? x.p ^ z.p : T.labels[x.begin + e];
            weight = dist;
            return true;
        }
        // The list leaves out a pair further apart than two paths to the boundary.
        if (x.reach <= apart || x.tie || z.tie || apart >= kFar) return false;
        mask = x.label ^ z.label;
        weight = apart;
        return true;
    }

    int64_t match(uint64_t& mask) {
        if (!start()) return kNoPartner;
        for (int32_t i = 0; i < k_; ++i) {
            if (mate_[i].to != kNone) continue;
            const int64_t failed = search(i);
            if (failed != 0) return failed;
        }
        if (T.coboundary) return boundary_prediction(mask);
        // A pair at the distance 2 * y may be tight as well.
        for (int32_t i = 0; i < k_; ++i)
            while (2 * vertices_[i].y >= vertices_[i].reach)
                if (!read(i)) return kPastLists;
        return prediction(mask) ? total_ : kAmbiguous;
    }

    // Reads the nodes at the next distance of event i's list and links the events among them,
    // or false at the end of the longest list.
    bool read(int32_t i) {
        Vertex& v = vertices_[i];
        if (v.at == v.end && !lengthen(i)) return false;
        if (v.at == v.end) return true;
        const int64_t dist = v.at->dist;
        do {
            const uint32_t y = v.at->node;
            if ((fired_[y >> 6] >> (y & 63)) & 1u) {
                const int32_t j = slot_[y];
                Vertex& w = vertices_[j];
                // An event that has read past this distance has made the link.
                if (w.reach <= dist) {
                    const uint64_t label = T.coboundary ? 0 : *v.label;
                    links_.push_back({dist, label, static_cast<int16_t>(j), bool(v.at->tied), v.links});
                    v.links = static_cast<int32_t>(links_.size()) - 1;
                    links_.push_back({dist, label, static_cast<int16_t>(i), bool(v.at->tied), w.links});
                    w.links = static_cast<int32_t>(links_.size()) - 1;
                }
            }
            ++v.at;
            if (!T.coboundary) ++v.label;
        } while (v.at != v.end && v.at->dist == dist);
        v.reach = v.at != v.end ? v.at->dist : last_reach(i);
        return true;
    }

    int64_t last_reach(int32_t i) const {
        return vertices_[i].level == 0 ? T.nodes[ev_[i]].reach : longer_->lists[ev_[i]].reach;
    }

    // Goes on with the next longer list of event i, from the distance that it has read.
    bool lengthen(int32_t i) {
        Vertex& v = vertices_[i];
        if (v.level >= most_levels_) return false;
        const int32_t x = ev_[i];
        if (longer_->lists.empty()) longer_->lists.resize(static_cast<std::size_t>(T.n));
        if (longer_->lists[x].level <= v.level) {
            // A longer list can move the storage behind every other cursor.
            // Save each offset while the original pointers are still valid.
            cursors_.clear();
            for (int32_t j = 0; j < k_; ++j) {
                const Vertex& w = vertices_[j];
                if (w.level == 0 || j == i) continue;
                cursors_.push_back({j, w.at - longer_->near.data(), w.end - w.at});
            }
            make_longer(x, v.level + 1);
            for (auto [j, at, remaining] : cursors_) {
                Vertex& w = vertices_[j];
                w.at = longer_->near.data() + at;
                w.end = w.at + remaining;
                if (!T.coboundary) w.label = longer_->labels.data() + at;
            }
        }
        const Longer::List& list = longer_->lists[x];
        const Entry* begin = longer_->near.data() + list.begin;
        v.level = list.level;
        v.end = begin + list.size;
        v.at = std::partition_point(begin, v.end, [&](const Entry& e) { return e.dist < v.reach; });
        if (!T.coboundary) v.label = longer_->labels.data() + list.begin + (v.at - begin);
        v.reach = v.at != v.end ? v.at->dist : list.reach;
        return true;
    }

    // Dijkstra's algorithm from the node x, up to the distance 2 * m1(x), which no dual needs more of.
    void make_longer(int32_t x, int32_t level) {
        Longer& L = *longer_;
        if (L.dist.empty()) {
            L.dist.assign(static_cast<std::size_t>(T.n), -1);
            L.label.assign(static_cast<std::size_t>(T.n), 0);
            L.tied.assign(static_cast<std::size_t>(T.n), 0);
        }
        const int64_t size = int64_t(48) << (2 * level);
        const int64_t limit = std::min(2 * T.nodes[x].m1, 2 * kFarthest);
        Longer::List list;
        list.begin = static_cast<int64_t>(L.near.size());
        list.level = level;
        list.reach = limit + 1;
        L.heap.clear();
        L.touched.clear();
        L.heap.push_back({0, x});
        L.dist[x] = 0;
        L.label[x] = 0;
        L.tied[x] = 0;
        L.touched.push_back(x);
        const auto later = std::greater<std::pair<int64_t, int32_t>>();
        int64_t taken = 0;
        while (!L.heap.empty()) {
            std::pop_heap(L.heap.begin(), L.heap.end(), later);
            const auto [d, y] = L.heap.back();
            L.heap.pop_back();
            if (d != L.dist[y]) continue;
            if (d > limit) break;
            if (taken >= size && d > 0) {
                list.reach = d;
                break;
            }
            ++taken;
            if (y != x && d <= T.nodes[x].m1 + T.nodes[y].m1) {
                L.near.push_back({static_cast<uint32_t>(y), L.tied[y], static_cast<uint32_t>(d)});
                if (!T.coboundary) L.labels.push_back(L.label[y]);
            }
            for (int64_t a = T.arc_start[y]; a < T.arc_start[y + 1]; ++a) {
                const Arc& arc = T.arcs[a];
                const int64_t to = d + arc.dist;
                // Equal-distance alternatives arrive before their target leaves the heap.
                if (L.dist[arc.node] == to) {
                    if (L.tied[y] || (L.label[y] ^ arc.mask) != L.label[arc.node]) L.tied[arc.node] = 1;
                    continue;
                }
                if (L.dist[arc.node] >= 0 && L.dist[arc.node] < to) continue;
                if (L.dist[arc.node] < 0) L.touched.push_back(arc.node);
                L.dist[arc.node] = to;
                L.label[arc.node] = L.label[y] ^ arc.mask;
                L.tied[arc.node] = L.tied[y];
                L.heap.push_back({to, arc.node});
                std::push_heap(L.heap.begin(), L.heap.end(), later);
            }
        }
        for (int32_t y : L.touched) L.dist[y] = -1;
        // The nodes at the distance of the first one left out are not all there.
        while (static_cast<int64_t>(L.near.size()) > list.begin && L.near.back().dist >= list.reach) {
            L.near.pop_back();
            if (!T.coboundary) L.labels.pop_back();
        }
        list.size = static_cast<int32_t>(static_cast<int64_t>(L.near.size()) - list.begin);
        L.lists[x] = list;
    }

    // Gives each event half the distance to its nearest one, raises the free ones as far as their
    // links allow, and matches along the tight links.
    template <bool kCap = false>
    bool start() {
        const std::size_t k = static_cast<std::size_t>(k_);
        if (longer_->near.size() > kLongest) {
            longer_->near.clear();
            longer_->labels.clear();
            longer_->lists.clear();
        }
        mate_.assign(k, {kNone, kNone});
        up_.assign(k, {kNone, kNone});
        state_.assign(k, kFree);
        mark_.assign(k, 0);
        walk_ = 0;
        blossoms_.clear();
        child_.clear();
        held_.clear();
        ring_.clear();
        links_.clear();
        total_ = 0;
        for (int32_t i = 0; i < k_; ++i) {
            const Node& x = T.nodes[ev_[i]];
            Vertex& v = vertices_[i];
            v.m1 = x.m1;
            if constexpr (kCap) v.m1 = std::min(v.m1, cap_[i]);
            v.at = T.near.data() + x.begin;
            v.end = v.at + x.size;
            if (!T.coboundary) v.label = T.labels.data() + x.begin;
            v.reach = x.size ? v.at->dist : x.reach;
            v.links = kNone;
            v.top = i;
            v.level = 0;
        }
        for (int32_t i = 0; i < k_; ++i) {
            Vertex& v = vertices_[i];
            v.y = v.m1;
            for (int32_t e = v.links; e >= 0; e = links_[e].next) v.y = std::min(v.y, links_[e].dist >> 1);
            while (2 * v.y > v.reach) {
                if (v.at == v.end) {
                    v.y = v.reach >> 1;    // the search goes on from here
                    break;
                }
                const int64_t dist = v.reach;
                const int32_t before = v.links;
                read(i);
                if (v.links != before) v.y = std::min(v.y, dist >> 1);
            }
        }
        for (int32_t i = 0; i < k_; ++i) {
            Vertex& v = vertices_[i];
            if (mate_[i].to == kNone) {
                int64_t top = std::min(v.m1, v.reach >> 1);
                int32_t by = kNone;
                for (int32_t e = v.links; e >= 0; e = links_[e].next) {
                    const Link& l = links_[e];
                    const int64_t room = l.dist - vertices_[l.j].y;
                    if (room < top || (room == top && mate_[l.j].to == kNone)) {
                        top = room;
                        by = l.j;
                    }
                }
                v.y = top;
                if (by != kNone && mate_[by].to == kNone) {
                    mate_[i] = {i, by};
                    mate_[by] = {by, i};
                } else if (top == v.m1) {
                    mate_[i] = {i, kBoundary};
                }
            }
            // An isolated event can have half the infinite reach as its price.
            // Adding 8192 such markers would overflow before the first search.
            if (v.y >= kFar) return false;
            total_ += v.y;
        }
        return true;
    }

    template <class F>
    void each_event(int32_t b, F&& f) {
        if (b < k_) {
            f(b);
            return;
        }
        const Blossom& B = blossoms_[b - k_];
        for (int32_t q = B.begin; q < B.end; ++q) f(held_[q]);
    }

    void enter(int32_t b, int8_t state) {
        state_[b] = state;
        tree_.push_back(b);
    }

    // Grows the tree of the unmatched event (or blossom) that holds `event`. Returns 0, or why the
    // shot is left to PyMatching.
    int64_t search(int32_t event) {
        tree_.clear();
        enter(vertices_[event].top, kOuter);
        int64_t work = 0;
        const int64_t limit = 4096 + 512 * static_cast<int64_t>(k_);
        while (true) {
            int64_t least = kInf;
            Edge at{kNone, kNone};
            bool past = false;
            for (std::size_t t = 0; t < tree_.size() && least > 0; ++t) {
                const int32_t b = tree_[t];
                if (state_[b] == kInner) {
                    if (b >= k_ && blossoms_[b - k_].radius < least) {
                        least = blossoms_[b - k_].radius;
                        at = {b, kNone};
                    }
                    continue;
                }
                if (state_[b] != kOuter) continue;
                each_event(b, [&](int32_t i) {
                    Vertex& v = vertices_[i];
                    if (v.m1 - v.y < least) {
                        least = v.m1 - v.y;
                        at = {i, kBoundary};
                    }
                    ++work;
                    int32_t seen = kNone;
                    while (true) {
                        const int32_t first = v.links;
                        for (int32_t e = first; e != seen; e = links_[e].next) {
                            const Link& l = links_[e];
                            const Vertex& w = vertices_[l.j];
                            int64_t slack = l.dist - v.y - w.y;
                            ++work;
                            if (slack >= 2 * least) continue;
                            const int32_t c = w.top;
                            if (c == b || state_[c] == kInner) continue;
                            if (state_[c] == kOuter) slack >>= 1;
                            if (slack < least) {
                                least = slack;
                                at = {i, l.j};
                            }
                        }
                        seen = first;
                        if ((v.reach >> 1) - v.y >= least) break;
                        if (!read(i)) {
                            past = true;
                            break;
                        }
                    }
                });
                if (past) return kPastLists;
            }
            // One raise changes at most k_ active terms by less than kFar each.
            // Keep that much room for the intermediate sums as well.
            if (least >= kFar || work > limit || total_ >= kMaxEvents * kFar) return kNoPartner;
            if (least > 0) raise(least);
            if (at.to == kNone) {
                expand(at.from);
                continue;
            }
            if (at.to == kBoundary) {
                augment(at);
                break;
            }
            const int32_t c = vertices_[at.to].top;
            if (state_[c] == kOuter) {
                contract(at);
                continue;
            }
            if (mate_[c].to < 0) {
                mate_[c] = {at.to, at.from};
                augment(at);
                break;
            }
            up_[c] = {at.to, at.from};
            enter(c, kInner);
            enter(vertices_[mate_[c].to].top, kOuter);
        }
        for (int32_t b : tree_)
            if (state_[b] != kInside) state_[b] = kFree;
        return 0;
    }

    void raise(int64_t by) {
        for (int32_t b : tree_) {
            const int8_t s = state_[b];
            if (s != kOuter && s != kInner) continue;
            const int64_t step = s == kOuter ? by : -by;
            each_event(b, [&](int32_t i) { vertices_[i].y += step; });
            if (b >= k_) blossoms_[b - k_].radius += step;
            total_ += step;
        }
    }

    // Matches `at.from` to `at.to` and passes the partners on up to the root.
    void augment(Edge at) {
        while (true) {
            const int32_t b = vertices_[at.from].top;
            const Edge old = mate_[b];
            mate_[b] = at;
            if (old.to < 0) return;
            const int32_t t = vertices_[old.to].top;
            mate_[t] = up_[t];
            at = {up_[t].to, up_[t].from};
        }
    }

    // The outer blossom above the outer one b, or kNone at the root.
    int32_t above(int32_t b) const {
        if (mate_[b].to < 0) return kNone;
        return vertices_[up_[vertices_[mate_[b].to].top].to].top;
    }

    // The odd cycle that the edge `at` closes between two outer ones becomes a blossom.
    void contract(Edge at) {
        const int32_t left = vertices_[at.from].top;
        const int32_t right = vertices_[at.to].top;
        ++walk_;
        for (int32_t a = left; a != kNone; a = above(a)) mark_[a] = walk_;
        int32_t base = right;
        while (mark_[base] != walk_) base = above(base);

        Blossom B;
        B.child = static_cast<int32_t>(child_.size());
        B.begin = static_cast<int32_t>(held_.size());
        B.radius = 0;
        // From the base down to `left`, over the edge, and from `right` back up.
        path_.clear();
        for (int32_t a = left; a != base; a = above(a)) path_.push_back(a);
        child_.push_back(base);
        for (std::size_t q = path_.size(); q-- > 0;) {
            const int32_t a = path_[q];
            const int32_t t = vertices_[mate_[a].to].top;
            ring_.push_back({up_[t].to, up_[t].from});
            child_.push_back(t);
            ring_.push_back({mate_[a].to, mate_[a].from});
            child_.push_back(a);
        }
        ring_.push_back(at);
        for (int32_t a = right; a != base; a = above(a)) {
            const int32_t t = vertices_[mate_[a].to].top;
            child_.push_back(a);
            ring_.push_back(mate_[a]);
            child_.push_back(t);
            ring_.push_back(up_[t]);
        }
        B.children = static_cast<int32_t>(child_.size()) - B.child;
        const int32_t id = k_ + static_cast<int32_t>(blossoms_.size());
        for (int32_t q = 0; q < B.children; ++q) {
            const int32_t c = child_[B.child + q];
            state_[c] = kInside;
            if (c < k_) {
                held_.push_back(c);
            } else {
                const Blossom& C = blossoms_[c - k_];
                for (int32_t h = C.begin; h < C.end; ++h) {
                    const int32_t i = held_[h];
                    held_.push_back(i);
                }
            }
        }
        B.end = static_cast<int32_t>(held_.size());
        for (int32_t h = B.begin; h < B.end; ++h) vertices_[held_[h]].top = id;
        blossoms_.push_back(B);
        mate_.push_back(mate_[base]);
        up_.push_back({kNone, kNone});
        state_.push_back(kFree);
        mark_.push_back(0);
        enter(id, kOuter);
    }

    // Puts the children of the inner blossom b, whose radius is 0, back in its place.
    void expand(int32_t b) {
        const Blossom B = blossoms_[b - k_];
        const int32_t* child = child_.data() + B.child;
        const Edge* ring = ring_.data() + B.child;
        const int32_t m = B.children;
        state_[b] = kInside;
        for (int32_t q = 0; q < m; ++q) {
            const int32_t c = child[q];
            state_[c] = kFree;
            each_event(c, [&](int32_t i) { vertices_[i].top = c; });
        }
        const int32_t base = vertices_[mate_[b].from].top;
        const int32_t entry = vertices_[up_[b].from].top;
        int32_t ib = 0, ie = 0;
        for (int32_t q = 0; q < m; ++q) {
            if (child[q] == base) ib = q;
            if (child[q] == entry) ie = q;
        }
        // The matching inside: the base takes the partner of the blossom, the others pair up.
        mate_[base] = mate_[b];
        for (int32_t s = 1; s < m; s += 2) {
            const int32_t q = (ib + s) % m;
            const Edge e = ring[q];
            mate_[child[q]] = e;
            mate_[child[(q + 1) % m]] = {e.to, e.from};
        }
        // The even way from the entry to the base stays in the tree.
        const bool forward = ((ib - ie + m) % m) % 2 == 0;
        const int32_t step = forward ? 1 : m - 1;
        Edge up = up_[b];
        for (int32_t q = ie;;) {
            up_[child[q]] = up;
            enter(child[q], kInner);
            if (q == ib) break;
            q = (q + step) % m;
            enter(child[q], kOuter);
            const int32_t next = (q + step) % m;
            up = forward ? Edge{ring[q].to, ring[q].from} : ring[next];
            q = next;
        }
    }

    // With detector potentials p, a pair contributes p(x) ^ p(y) on every
    // shortest path. Start with the XOR over all events. Only a tight boundary
    // path can add a further term, its label ^ p(x). If that term is constant,
    // just the parity of the number of boundary paths matters.
    int64_t boundary_prediction(uint64_t& mask) {
        int32_t first = kNone;
        uint64_t wall = 0;
        bool same = true;
        mask = 0;
        for (int32_t i = 0; i < k_; ++i) {
            Vertex& v = vertices_[i];
            const Node& x = T.nodes[ev_[i]];
            mask ^= x.p;
            // The search caps every dual at half its unexplored distance.
            // Equality can only hide another tight pair.
            if (2 * v.y > v.reach) return kPastLists;
            if (v.y != v.m1) continue;
            if (x.tie) return kAmbiguous;
            const uint64_t term = x.label ^ x.p;
            if (first == kNone) {
                first = i;
                wall = term;
            } else if (wall != term) {
                same = false;
            }
        }
        if (same) {
            if (k_ & 1) {
                if (first == kNone) return kAmbiguous;
                mask ^= wall;
            }
            return total_;
        }

        // Traverse only components meeting a tight boundary. Every unlinked
        // tight pair i,j must have 2*y(i) == reach(i) == 2*y(j) == reach(j),
        // so reading the last distance at the visited endpoint suffices.
        std::fill_n(walled_.begin(), k_, 0);
        for (int32_t i = first; i < k_; ++i) {
            if (vertices_[i].y != vertices_[i].m1 || walled_[i]) continue;
            const Node& start = T.nodes[ev_[i]];
            const uint64_t term = start.label ^ start.p;
            int32_t count = 1;
            root_[0] = i;
            walled_[i] = 1;
            for (int32_t at = 0; at < count; ++at) {
                const int32_t j = root_[at];
                const Vertex& v = vertices_[j];
                if (v.y == v.m1) {
                    const Node& x = T.nodes[ev_[j]];
                    if ((x.label ^ x.p) != term) return kAmbiguous;
                }
                while (2 * v.y >= v.reach)
                    if (!read(j)) return kPastLists;
                for (int32_t e = v.links; e >= 0; e = links_[e].next) {
                    const Link& l = links_[e];
                    if (walled_[l.j] || l.dist > v.y + vertices_[l.j].y) continue;
                    root_[count++] = l.j;
                    walled_[l.j] = 1;
                }
            }
            if (count & 1) mask ^= term;
        }
        return total_;
    }

    int32_t find(int32_t i) {
        // Path compression in two passes, with the phase of each event against its root.
        int32_t r = i;
        uint64_t phase = 0;
        while (root_[r] != r) {
            phase ^= phase_[r];
            r = root_[r];
        }
        while (root_[i] != r && i != r) {
            const int32_t next = root_[i];
            const uint64_t mine = phase_[i];
            root_[i] = r;
            phase_[i] = phase;
            phase ^= mine;
            i = next;
        }
        return r;
    }

    // As `prediction`, for each part on its own.
    void join_parts() {
        const std::size_t k = static_cast<std::size_t>(k_);
        part_mask_.assign(k, 0);
        part_sure_.assign(k, 1);
        for (int32_t i = 0; i < k_; ++i) {
            root_[i] = i;
            phase_[i] = 0;
            walled_[i] = 0;
            odd_[i] = 0;
        }
        for (int32_t i = 0; i < k_; ++i) {
            const Vertex& v = vertices_[i];
            for (int32_t e = v.links; e >= 0; e = links_[e].next) {
                const Link& l = links_[e];
                if (l.j < i || l.dist > v.y + vertices_[l.j].y) continue;
                const uint64_t label = T.coboundary ? T.nodes[ev_[i]].p ^ T.nodes[ev_[l.j]].p : l.label;
                const int32_t a = find(i), b = find(l.j);
                const uint64_t phase = (a == i ? 0 : phase_[i]) ^ (b == l.j ? 0 : phase_[l.j]) ^ label;
                if (a == b) {
                    if (phase != 0 || l.tied) part_sure_[a] = 0;
                    continue;
                }
                root_[a] = b;
                phase_[a] = phase;
                if (l.tied || !part_sure_[a]) part_sure_[b] = 0;
            }
        }
        for (int32_t i = 0; i < k_; ++i) {
            const int32_t r = find(i);
            const uint64_t phase = r == i ? 0 : phase_[i];
            part_mask_[r] ^= phase;
            odd_[r] ^= 1;
            const Vertex& v = vertices_[i];
            if (v.y != v.m1) continue;
            const Node& x = T.nodes[ev_[i]];
            const uint64_t wall = x.label ^ phase;
            if (x.tie || (walled_[r] && wall_[r] != wall)) part_sure_[r] = 0;
            walled_[r] = 1;
            wall_[r] = wall;
        }
        for (int32_t i = 0; i < k_; ++i) {
            if (root_[i] != i || !odd_[i]) continue;
            if (walled_[i]) part_mask_[i] ^= wall_[i];
            else part_sure_[i] = 0;
        }
    }

    // The observables that every correction made of tight edges moves, if they agree.
    bool prediction(uint64_t& mask) {
        for (int32_t i = 0; i < k_; ++i) {
            root_[i] = i;
            phase_[i] = 0;
            walled_[i] = 0;
            odd_[i] = 0;
        }
        for (int32_t i = 0; i < k_; ++i) {
            const Vertex& v = vertices_[i];
            for (int32_t e = v.links; e >= 0; e = links_[e].next) {
                const Link& l = links_[e];
                // Inside a blossom this takes in some pairs that are not tight, which is safe.
                if (l.j < i || l.dist > v.y + vertices_[l.j].y) continue;
                if (l.tied) return false;
                const int32_t a = find(i), b = find(l.j);
                const uint64_t phase = (a == i ? 0 : phase_[i]) ^ (b == l.j ? 0 : phase_[l.j]) ^ l.label;
                if (a == b) {
                    if (phase != 0) return false;
                } else {
                    root_[a] = b;
                    phase_[a] = phase;
                }
            }
        }
        uint64_t out = 0;
        for (int32_t i = 0; i < k_; ++i) {
            const int32_t r = find(i);
            const uint64_t phase = r == i ? 0 : phase_[i];
            out ^= phase;
            odd_[r] ^= 1;
            const Vertex& v = vertices_[i];
            if (v.y != v.m1) continue;
            const Node& x = T.nodes[ev_[i]];
            if (x.tie) return false;
            const uint64_t wall = x.label ^ phase;
            if (walled_[r] && wall_[r] != wall) return false;
            walled_[r] = 1;
            wall_[r] = wall;
        }
        for (int32_t i = 0; i < k_; ++i) {
            if (root_[i] != i || !odd_[i]) continue;
            if (!walled_[i]) return false;
            out ^= wall_[i];
        }
        mask = out;
        return true;
    }
};

// Predicts the shots it can and packs the others for PyMatching.
//
// src, keep: `presolve`'s: (shots, >= w) words of eight detector bytes, of which only bit 0
//     counts, and w words of bytes that are 1 at the nodes that are read.
// packed: (>= shots, >= ceil(w / 8)) words; row r gets the bit-packed syndrome of shot rest[r].
// out: (shots, num_observables) predictions, set for the solved shots.
// weights: (shots,) twice the minimum weight of each solved shot and a negative reason for each
//     other one, or an empty array.
// Returns the number of shots in `rest`.
int64_t decode_match(const MatchTables& tables, U64In2 src, U64In1 keep, U64Out2 packed, I64Out2 out, I64Out1 rest,
                     I64Out1 weights) {
    const int64_t shots = static_cast<int64_t>(src.shape(0));
    const int64_t words = static_cast<int64_t>(keep.shape(0));
    const int64_t width = (words + 7) / 8;
    const int64_t no = static_cast<int64_t>(out.shape(1));
    const bool weigh = weights.shape(0) != 0;
    if (static_cast<int64_t>(src.shape(1)) < words || static_cast<int64_t>(packed.shape(0)) < shots ||
        static_cast<int64_t>(packed.shape(1)) < width || static_cast<int64_t>(out.shape(0)) != shots || no > 64 ||
        static_cast<int64_t>(rest.shape(0)) < shots || 8 * words < tables.n ||
        (weigh && static_cast<int64_t>(weights.shape(0)) != shots))
        throw std::invalid_argument("decode_match: arrays of the wrong shape");
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(keep.data());
    for (int64_t x = 0; x < 8 * words; ++x)
        if (bytes[x] > (x < tables.n ? 1 : 0))
            throw std::invalid_argument("decode_match: keep is not 0 or 1 at each node");
    const uint64_t* kp = keep.data();
    nb::gil_scoped_release release;
    Matcher matcher(tables);
    std::vector<int32_t> ev(static_cast<std::size_t>(kMaxEvents));
    int64_t left = 0;
    for (int64_t s = 0; s < shots; ++s) {
        const uint64_t* row = src.data() + s * static_cast<int64_t>(src.shape(1));
        int64_t k = 0;
        int64_t w = 0;
        auto take = [&](int64_t at) {
            uint64_t word = row[at] & kp[at];
            for (; word != 0; word &= word - 1) {
                if (k < kMaxEvents) ev[k] = static_cast<int32_t>(8 * at + (std::countr_zero(word) >> 3));
                ++k;
            }
        };
        for (; w + 8 <= words; w += 8) {
            uint64_t any = 0;
            for (int64_t b = 0; b < 8; ++b) any |= row[w + b] & kp[w + b];
            if (any != 0)
                for (int64_t b = 0; b < 8; ++b) take(w + b);
        }
        for (; w < words; ++w) take(w);
        uint64_t mask = 0;
        int64_t weight = kTooLarge;
        if (tables.usable && k == 0) {
            for (int64_t o = 0; o < no; ++o) out.data()[s * no + o] = 0;
            if (weigh) weights.data()[s] = 0;
            continue;
        }
        if (tables.usable && k <= kMaxEvents && matcher.solve(static_cast<int32_t>(k), ev.data(), mask, weight)) {
            for (int64_t o = 0; o < no; ++o) out.data()[s * no + o] = static_cast<int64_t>((mask >> o) & 1u);
            if (weigh) weights.data()[s] = weight;
            continue;
        }
        uint64_t* to = packed.data() + left * static_cast<int64_t>(packed.shape(1));
        for (int64_t j = 0; j < width; ++j) {
            uint64_t acc = 0;
            const int64_t end = std::min<int64_t>(8, words - 8 * j);
            for (int64_t b = 0; b < end; ++b)
                acc |= (((row[8 * j + b] & kp[8 * j + b]) * kPackMul) >> 56) << (8 * b);
            to[j] = acc;
        }
        if (weigh) weights.data()[s] = weight;
        rest.data()[left++] = s;
    }
    return left;
}

// As in decode_match, but the input already lists the matchable events
// in order. Only unresolved shots need a bit-packed row for PyMatching.
using U8Out2 = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

int64_t decode_match_sparse(const MatchTables& tables, I64In1 offsets, I64In1 events, U8Out2 packed,
                            I64Out2 out, I64Out1 rest) {
    const auto shots = out.shape(0);
    const auto no = out.shape(1);
    const auto width = (static_cast<std::size_t>(tables.n) + 7) / 8;
    const auto count = static_cast<int64_t>(events.shape(0));
    if (!tables.usable || no > 64 || packed.shape(0) < shots || packed.shape(1) != width ||
        rest.shape(0) < shots || offsets.shape(0) != shots + 1 || offsets.data()[0] != 0 ||
        offsets.data()[shots] != count)
        throw std::invalid_argument("decode_match_sparse: invalid tables or array shapes");
    nb::gil_scoped_release release;
    Matcher matcher(tables);
    std::vector<int32_t> ev(static_cast<std::size_t>(std::min(count, kMaxEvents)));
    int64_t left = 0;
    int64_t begin = 0;
    for (std::size_t s = 0; s < shots; ++s) {
        const int64_t end = offsets.data()[s + 1];
        if (end < begin || end > count)
            throw std::invalid_argument("decode_match_sparse: invalid offsets");
        const int64_t k = end - begin;
        int64_t previous = -1;
        for (int64_t i = begin; i < end; ++i) {
            const int64_t x = events.data()[i];
            if (x <= previous || x >= tables.n)
                throw std::invalid_argument("decode_match_sparse: invalid event list");
            previous = x;
            if (k <= kMaxEvents) ev[i - begin] = static_cast<int32_t>(x);
        }
        uint64_t mask = 0;
        int64_t weight = 0;
        if (!k) {
            for (std::size_t o = 0; o < no; ++o) out.data()[s * no + o] = 0;
        } else if (k <= kMaxEvents && matcher.solve(static_cast<int32_t>(k), ev.data(), mask, weight)) {
            for (std::size_t o = 0; o < no; ++o) out.data()[s * no + o] = static_cast<int64_t>((mask >> o) & 1u);
        } else {
            auto* row = packed.data() + left * width;
            std::fill_n(row, width, uint8_t{0});
            for (int64_t i = begin; i < end; ++i) {
                const int64_t x = k <= kMaxEvents ? ev[i - begin] : events.data()[i];
                if (x < 0 || x >= tables.n) throw std::invalid_argument("decode_match_sparse: invalid event");
                row[x >> 3] |= static_cast<uint8_t>(1u << (x & 7));
            }
            rest.data()[left++] = static_cast<int64_t>(s);
        }
        begin = end;
    }
    return left;
}

// Exact matching of a model with many equal passes on the graph of a few of them. At q > 2 it only
// cuts the events into parts, which PyMatching then matches on the short graph.
//
// The events are cut into parts, each with duals y of its own linear program. The parts are of least
// weight together when y(x) + y(z) < dist(x, z) for all x and z of two parts, as their duals are then
// feasible for all events. No tight edge joins two such parts, so they keep their predictions, too.
//
// A window of the events is solved on the short graph, moved by whole passes. Of an event x the
// solution uses distances up to 2 * y(x) only (of a pair the larger dual is at least half of it), so
// they are those of the whole graph when the detectors that do not repeat are further away. A part
// that comes too near to the end of its window waits for the next one. Parts that do not hold
// against each other are taken back and solved together, on a longer graph if they need it.
struct MatchLevel {
    const MatchTables* tables;
    int64_t passes;
    int64_t lo, hi;                 // the detectors whose edges are those of every pass
    std::vector<int64_t> below;     // twice the distance to the detectors before lo
    std::vector<int64_t> above;     // and to those from hi on
    int64_t least = kInf;           // twice the least weight

    MatchLevel(const MatchTables& t, int64_t k, int64_t from, int64_t to)
        : tables(&t), passes(k), lo(from), hi(to), below(away(t, 0, from)), above(away(t, to, t.n)) {
        for (const Arc& arc : t.arcs) least = std::min<int64_t>(least, arc.dist);
    }

    static std::vector<int64_t> away(const MatchTables& t, int64_t begin, int64_t end) {
        std::vector<int64_t> dist(static_cast<std::size_t>(t.n), kInf);
        using At = std::pair<int64_t, int32_t>;
        std::priority_queue<At, std::vector<At>, std::greater<At>> heap;
        for (int64_t x = begin; x < std::min(end, t.n); ++x) {
            dist[x] = 0;
            heap.push({0, static_cast<int32_t>(x)});
        }
        while (!heap.empty()) {
            const auto [d, x] = heap.top();
            heap.pop();
            if (d != dist[x]) continue;
            for (int64_t a = t.arc_start[x]; a < t.arc_start[x + 1]; ++a) {
                const Arc& arc = t.arcs[a];
                if (d + arc.dist >= dist[arc.node]) continue;
                dist[arc.node] = d + arc.dist;
                heap.push({dist[arc.node], arc.node});
            }
        }
        return dist;
    }
};

struct MatchFold {
    int64_t passes, detectors, size;   // of the whole model: passes, detectors of one, all detectors
    int64_t reach;                     // the furthest apart that an edge joins two detectors
    int64_t margin;                    // passes before the first event of a window
};

class MatchSlider {
  public:
    // Parts left to PyMatching: (shot, level, offset), the sum of the duals, which is at least the weight
    // of the matching, and events in the detectors of that level.
    struct Pending {
        std::vector<int64_t> shot, level, offset, weight, ptr{0}, det;
    };
    enum Status { kDone = 0, kLongerGraph = 1, kOther = 2 };

    MatchSlider(const MatchFold& fold, const std::vector<MatchLevel>& levels) : F(fold), levels_(levels) {
        for (const MatchLevel& level : levels) {
            matchers_.push_back(std::make_unique<Matcher>(*level.tables));
            matchers_.back()->allow_all_nodes();
            slots_.emplace_back(static_cast<std::size_t>(level.tables->n), -1);
        }
    }

    // With `every`, all parts are left to PyMatching.
    Status decode(const int64_t* det, int64_t count, int64_t shot, bool every, uint64_t& mask, Pending& pending) {
        det_.clear();
        for (int64_t e = 0; e < count; ++e)
            if (matchable(det[e])) det_.push_back(det[e]);
        const std::size_t n = det_.size();
        if (n >= static_cast<std::size_t>(INT32_MAX)) return kOther;
        dual_.assign(n, 0);
        record_.assign(n, -1);
        records_.clear();
        held_.clear();
        highest_ = -1;
        largest_ = 0;
        const Status status = run();
        if (status != kDone) return status;
        mask = 0;
        for (const Record& record : records_) {
            if (!record.alive) continue;
            if (record.sure && !every) mask ^= record.mask;
            else leave(record, shot, pending);
        }
        return kDone;
    }

    int64_t taken_back() const { return taken_back_; }
    int64_t windows() const { return windows_; }
    int64_t again() const { return again_; }

  private:
    struct Record {
        bool alive, sure;
        int32_t level;
        int32_t begin, end;      // its events, in held_
        int64_t offset;
        uint64_t mask;
    };
    struct Part {
        bool low, high;          // whether it keeps away from the detectors that do not repeat
        bool meets;
        std::vector<int32_t> events;
    };

    const MatchFold F;
    const std::vector<MatchLevel>& levels_;
    std::vector<std::unique_ptr<Matcher>> matchers_;
    std::vector<std::vector<int32_t>> slots_;    // the place in group_ of a detector of a level, or -1
    std::vector<int64_t> det_;
    std::vector<int64_t> dual_;                  // by event, those of its record
    std::vector<int32_t> record_;
    std::vector<Record> records_;
    std::vector<int32_t> held_;
    std::vector<int32_t> group_, wait_, node_, name_;
    std::vector<int64_t> cap_;
    std::vector<Part> parts_;
    int64_t highest_ = -1;       // the last detector of any record
    int64_t largest_ = 0;        // the largest dual of any record
    int32_t read_ = 0;           // the events before it have been in a window
    int64_t taken_back_ = 0, windows_ = 0, again_ = 0;

    int64_t last_offset(const MatchLevel& level) const { return F.passes - level.passes; }
    int64_t low(const MatchLevel& level, int64_t offset) const {
        return offset == 0 ? 0 : level.lo + offset * F.detectors;
    }
    int64_t high(const MatchLevel& level, int64_t offset) const {
        return offset == last_offset(level) ? F.size : level.hi + offset * F.detectors;
    }
    // No path of length `dist` joins detectors further apart than this.
    int64_t span(int64_t dist) const { return (dist / levels_[0].least + 1) * F.reach; }
    int64_t middle(const MatchLevel& level, int64_t first, int64_t last) const {
        const int64_t spare = first + last - level.lo - level.hi;
        return spare <= 0 ? 0 : std::min(spare / (2 * F.detectors), last_offset(level));
    }
    bool clear_below(const MatchLevel& level, int64_t offset, int64_t node, int64_t dist) const {
        return offset == 0 || dist < level.below[node];
    }
    bool clear_above(const MatchLevel& level, int64_t offset, int64_t node, int64_t dist) const {
        return offset == last_offset(level) || dist < level.above[node];
    }

    // PyMatching has no node for a detector without edges, and leaves it out.
    bool matchable(int64_t det) const {
        const MatchLevel& level = levels_[0];
        const int64_t node = det - middle(level, det, det) * F.detectors;
        const MatchTables& T = *level.tables;
        return node < T.n && (T.nodes[node].m1 < kFar || T.arc_start[node + 1] > T.arc_start[node]);
    }

    // Solves the events of group_ at one place of a level, and gives parts_ and dual_.
    bool solve(int32_t at, int64_t offset) {
        parts_.clear();
        if (group_.size() > static_cast<std::size_t>(kMaxEvents)) return false;
        const MatchLevel& level = levels_[at];
        Matcher& matcher = *matchers_[at];
        const int64_t shift = offset * F.detectors;
        node_.clear();
        cap_.clear();
        for (const int32_t e : group_) {
            const int64_t node = det_[e] - shift;
            node_.push_back(static_cast<int32_t>(node));
            // A dual of half the way to the detectors that do not repeat is not used anyway.
            const int64_t half = std::min(offset == 0 ? kInf : level.below[node],
                                          offset == last_offset(level) ? kInf : level.above[node]) / 2;
            cap_.push_back(half + (half & 1));
        }
        const int32_t k = static_cast<int32_t>(group_.size());
        if (matcher.solve_parts(k, node_.data(), cap_.data()) != 0) return false;
        name_.assign(static_cast<std::size_t>(k), -1);
        for (int32_t i = 0; i < k; ++i) {
            int32_t& name = name_[matcher.part(i)];
            if (name < 0) {
                name = static_cast<int32_t>(parts_.size());
                parts_.push_back({true, true, false, {}});
            }
            Part& part = parts_[name];
            part.events.push_back(i);
            const int64_t dual = matcher.dual(i);
            dual_[group_[i]] = dual;
            part.low = part.low && clear_below(level, offset, node_[i], 2 * dual);
            part.high = part.high && clear_above(level, offset, node_[i], 2 * dual);
        }
        return true;
    }

    // Finds the pairs of an event of group_ and one of a living record whose duals do not hold
    // against each other, and calls meet(i, r). The larger dual of such a pair reaches the other
    // event. Where the graph at this place does not have all distances, it takes any near pair. The
    // lists leave out pairs by their paths to the boundary, which are right within 4 * y(x).
    template <class M>
    void each_meeting(int32_t at, int64_t offset, M&& meet) {
        if (highest_ < 0) return;
        const MatchLevel& level = levels_[at];
        const MatchTables& T = *level.tables;
        Matcher& matcher = *matchers_[at];
        std::vector<int32_t>& slots = slots_[at];
        const int64_t shift = offset * F.detectors;
        const int32_t k = static_cast<int32_t>(group_.size());
        const int64_t first = det_[group_.front()], last = det_[group_.back()];
        int64_t top = 0;
        for (const int32_t e : group_) top = std::max(top, dual_[e]);
        const int64_t around = span(2 * std::max(top, largest_));
        if (first - around > highest_) return;
        const auto begin = std::lower_bound(det_.begin(), det_.begin() + read_, first - around);
        const int32_t from = static_cast<int32_t>(begin - det_.begin());
        // The records near the group, at most `around` away, whose events have places in this graph.
        // slots: i + 1 for an event of the group, and -e - 2 for one of a record.
        for (int32_t i = 0; i < k; ++i) slots[node_[i]] = i + 1;
        int32_t to = from;
        for (; to < read_ && det_[to] <= std::min(last + around, highest_); ++to) {
            const int64_t node = det_[to] - shift;
            if (living(to) && node >= 0 && node < T.n) slots[node] = -to - 2;
        }
        for (int32_t i = 0; i < k; ++i) {
            const int64_t dual = dual_[group_[i]], x = det_[group_[i]];
            if (x - span(2 * dual) > highest_) continue;
            const bool whole = clear_below(level, offset, node_[i], 4 * dual) &&
                               clear_above(level, offset, node_[i], 4 * dual) &&
                               matcher.each_near(node_[i], 2 * dual, [&](int32_t u, int64_t dist) {
                                   if (slots[u] > -2) return;
                                   const int32_t e = -slots[u] - 2;
                                   if (dist <= dual + dual_[e]) meet(i, record_[e]);
                               });
            if (whole) continue;
            for (int32_t e = from; e < to; ++e)
                if (living(e) && std::abs(det_[e] - x) <= span(2 * dual)) meet(i, record_[e]);
        }
        for (int32_t e = from; e < to; ++e) {
            if (!living(e)) continue;
            const int64_t dual = dual_[e], z = det_[e], node = z - shift;
            const int64_t wide = span(2 * dual);
            if (z + wide < first || z - wide > last) continue;
            const bool whole = node >= 0 && node < T.n && clear_below(level, offset, node, 4 * dual) &&
                               clear_above(level, offset, node, 4 * dual) &&
                               matcher.each_near(static_cast<int32_t>(node), 2 * dual, [&](int32_t u, int64_t dist) {
                                   if (slots[u] < 1) return;
                                   const int32_t i = slots[u] - 1;
                                   if (dist <= dual + dual_[group_[i]]) meet(i, record_[e]);
                               });
            if (whole) continue;
            for (int32_t i = 0; i < k; ++i)
                if (std::abs(det_[group_[i]] - z) <= wide) meet(i, record_[e]);
        }
        for (int32_t i = 0; i < k; ++i) slots[node_[i]] = -1;
        for (int32_t e = from; e < to; ++e) {
            const int64_t node = det_[e] - shift;
            if (node >= 0 && node < T.n) slots[node] = -1;
        }
    }

    bool living(int32_t e) const { return record_[e] >= 0 && records_[record_[e]].alive; }

    void keep(const Part& part, int32_t at, int64_t offset) {
        Record record{true, true, at, static_cast<int32_t>(held_.size()), 0, offset, 0};
        record.sure = matchers_[at]->part_prediction(matchers_[at]->part(part.events.front()), record.mask);
        for (const int32_t i : part.events) {
            const int32_t e = group_[i];
            record_[e] = static_cast<int32_t>(records_.size());
            held_.push_back(e);
            highest_ = std::max(highest_, det_[e]);
            largest_ = std::max(largest_, dual_[e]);
        }
        record.end = static_cast<int32_t>(held_.size());
        records_.push_back(record);
    }

    // Solves group_ together with every record that it meets, and keeps the parts.
    Status settle() {
        while (true) {
            std::sort(group_.begin(), group_.end());
            again_ += static_cast<int64_t>(group_.size());
            const int64_t first = det_[group_.front()], last = det_[group_.back()];
            int32_t at = 0;
            int64_t offset = 0;
            for (;; ++at) {
                if (at == static_cast<int32_t>(levels_.size()))
                    return levels_.back().passes < F.passes ? kLongerGraph : kOther;
                const MatchLevel& level = levels_[at];
                offset = middle(level, first, last);
                if (first < low(level, offset) || last >= high(level, offset)) continue;
                if (!solve(at, offset)) return kOther;  // a longer graph would not help
                bool inside = true;
                for (const Part& part : parts_) inside = inside && part.low && part.high;
                if (inside) break;
            }
            std::vector<int32_t> met;
            each_meeting(at, offset, [&](int32_t, int32_t r) { met.push_back(r); });
            if (met.empty()) {
                for (const Part& part : parts_) keep(part, at, offset);
                return kDone;
            }
            for (const int32_t r : met) {
                if (!records_[r].alive) continue;
                records_[r].alive = false;
                ++taken_back_;
                group_.insert(group_.end(), held_.begin() + records_[r].begin, held_.begin() + records_[r].end);
            }
        }
    }

    Status run() {
        const MatchLevel& level = levels_[0];
        const int32_t count = static_cast<int32_t>(det_.size());
        auto offset_of = [&](int64_t u) {
            const int64_t at = (u - level.lo) / F.detectors - F.margin;
            return std::max<int64_t>(0, std::min(at, last_offset(level)));
        };
        std::vector<std::vector<int32_t>> again;
        read_ = 0;
        wait_.clear();
        while (read_ < count || !wait_.empty()) {
            const int64_t offset = offset_of(det_[wait_.empty() ? read_ : wait_.front()]);
            const int64_t hi = high(level, offset);
            group_.swap(wait_);
            wait_.clear();
            while (read_ < count && det_[read_] < hi) group_.push_back(read_++);
            ++windows_;
            if (!solve(0, offset)) return kOther;
            each_meeting(0, offset, [&](int32_t i, int32_t) { parts_[name_[matchers_[0]->part(i)]].meets = true; });
            again.clear();
            for (const Part& part : parts_) {
                // The next window has to start later than this one.
                const bool waits = !part.high && offset_of(det_[group_[part.events.front()]]) > offset;
                if (!waits && part.low && part.high && !part.meets) {
                    keep(part, 0, offset);
                    continue;
                }
                if (!waits) again.emplace_back();
                std::vector<int32_t>& to = waits ? wait_ : again.back();
                for (const int32_t i : part.events) to.push_back(group_[i]);
            }
            std::sort(wait_.begin(), wait_.end());
            for (const std::vector<int32_t>& events : again) {
                group_ = events;
                const Status status = settle();
                if (status != kDone) return status;
            }
        }
        return kDone;
    }

    // Hands a part to PyMatching, at a place that depends on its events only if it fits there.
    void leave(const Record& record, int64_t shot, Pending& pending) const {
        std::vector<int32_t> events(held_.begin() + record.begin, held_.begin() + record.end);
        std::sort(events.begin(), events.end());
        int32_t to = record.level;
        int64_t offset = record.offset;
        for (std::size_t at = 0; at < levels_.size(); ++at) {
            const MatchLevel& level = levels_[at];
            const int64_t place = middle(level, det_[events.front()], det_[events.back()]);
            bool inside = det_[events.front()] >= low(level, place) && det_[events.back()] < high(level, place);
            for (std::size_t q = 0; q < events.size() && inside; ++q) {
                const int64_t node = det_[events[q]] - place * F.detectors;
                inside = clear_below(level, place, node, 2 * dual_[events[q]]) &&
                         clear_above(level, place, node, 2 * dual_[events[q]]);
            }
            if (!inside) continue;
            to = static_cast<int32_t>(at);
            offset = place;
            break;
        }
        int64_t weight = 0;
        for (const int32_t e : events) {
            pending.det.push_back(det_[e] - offset * F.detectors);
            weight += dual_[e];
        }
        pending.weight.push_back(weight);
        pending.shot.push_back(shot);
        pending.level.push_back(to);
        pending.offset.push_back(offset);
        pending.ptr.push_back(static_cast<int64_t>(pending.det.size()));
    }
};

nb::ndarray<nb::numpy, int64_t, nb::ndim<1>> owned_match(std::vector<int64_t>&& values) {
    auto* kept = new std::vector<int64_t>(std::move(values));
    nb::capsule owner(kept, [](void* p) noexcept { delete static_cast<std::vector<int64_t>*>(p); });
    return nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(kept->data(), {kept->size()}, owner);
}

// The levels of a folded graph, which every call reads.
struct FoldedMatch {
    MatchFold fold;
    std::vector<MatchLevel> levels;
    std::vector<nb::object> alive;
};

FoldedMatch* make_folded(nb::list tables, I64In2 levels, I64In1 layout) {
    auto out = std::make_unique<FoldedMatch>();
    const std::size_t count = tables.size();
    if (count == 0 || levels.shape(0) != count || levels.shape(1) != 3 || layout.shape(0) != 5)
        throw std::invalid_argument("folded_match: arrays of the wrong shape");
    const int64_t* l = layout.data();
    out->fold = {l[0], l[1], l[2], l[3], l[4]};
    const MatchFold& F = out->fold;
    if (F.passes < 1 || F.detectors < 1 || F.size < F.passes || F.reach < 0 || F.margin < 0)
        throw std::invalid_argument("folded_match: no such model");
    for (std::size_t at = 0; at < count; ++at) {
        const MatchTables& T = nb::cast<const MatchTables&>(tables[at]);
        const int64_t passes = levels.data()[3 * at], lo = levels.data()[3 * at + 1], hi = levels.data()[3 * at + 2];
        const int64_t size = F.size - (F.passes - passes) * F.detectors;
        if (!T.usable || T.arcs.empty() || passes < 1 || passes > F.passes || T.n > size || lo < 0 || hi <= lo ||
            hi > size)
            throw std::invalid_argument("folded_match: a level that does not fit the model");
        // A window must move on: its first event is at most `margin` + 1 passes behind lo.
        if (passes < F.passes && hi - lo < (F.margin + 2) * F.detectors + F.reach)
            throw std::invalid_argument("folded_match: a level with too few passes");
        out->levels.emplace_back(T, passes, lo, hi);
        out->alive.push_back(nb::borrow(tables[at]));
    }
    return out.release();
}

// out: (shots, observables), status: 0 for a shot that is decoded but for its parts in the result, 1
// for one that needs a longer graph and 2 for one that is left to the decoder of the whole graph.
nb::tuple decode_match_folded(const FoldedMatch& folded, I64In1 shot_ptr, I64In1 events, bool every, I64Out2 out,
                             I64Out1 status) {
    const int64_t shots = static_cast<int64_t>(status.shape(0)), no = static_cast<int64_t>(out.shape(1));
    const int64_t count = static_cast<int64_t>(events.shape(0));
    const int64_t* ptr = shot_ptr.data();
    if (static_cast<int64_t>(shot_ptr.shape(0)) != shots + 1 || static_cast<int64_t>(out.shape(0)) != shots ||
        no > 64 || ptr[0] != 0 || ptr[shots] != count)
        throw std::invalid_argument("decode_match_folded: arrays of the wrong shape");
    for (int64_t s = 0; s < shots; ++s) {
        if (ptr[s + 1] < ptr[s] || ptr[s + 1] > count)
            throw std::invalid_argument("decode_match_folded: invalid offsets");
        for (int64_t e = ptr[s]; e < ptr[s + 1]; ++e)
            if (events.data()[e] < (e > ptr[s] ? events.data()[e - 1] + 1 : 0) || events.data()[e] >= folded.fold.size)
                throw std::invalid_argument("decode_match_folded: invalid event list");
    }
    MatchSlider::Pending pending;
    int64_t taken_back = 0, windows = 0, again = 0;
    {
        nb::gil_scoped_release release;
        MatchSlider slider(folded.fold, folded.levels);
        for (int64_t s = 0; s < shots; ++s) {
            uint64_t mask = 0;
            const auto got = slider.decode(events.data() + ptr[s], ptr[s + 1] - ptr[s], s, every, mask, pending);
            status.data()[s] = got;
            for (int64_t o = 0; o < no; ++o) out.data()[s * no + o] = static_cast<int64_t>((mask >> o) & 1u);
        }
        taken_back = slider.taken_back();
        windows = slider.windows();
        again = slider.again();
    }
    return nb::make_tuple(owned_match(std::move(pending.shot)), owned_match(std::move(pending.level)),
                          owned_match(std::move(pending.offset)), owned_match(std::move(pending.weight)),
                          owned_match(std::move(pending.ptr)), owned_match(std::move(pending.det)), taken_back, windows,
                          again);
}

}  // namespace

namespace sdim_native {

void bind_decode_match(nb::module_& m) {
    nb::class_<MatchTables>(m, "MatchTables")
        .def_ro("usable", &MatchTables::usable, "Whether decode_match tries any shot with these tables.")
        .def_prop_ro("entries", [](const MatchTables& t) { return t.near.size(); }, "The length of all lists.");
    m.def("match_tables", &make_tables, "n"_a, "wide"_a.noconvert(), "ball_ptr"_a.noconvert(),
          "ball_node"_a.noconvert(), "ball_dist"_a.noconvert(), "radius"_a.noconvert(), "cycle"_a, "p"_a.noconvert(),
          "to_boundary"_a.noconvert(), "wint"_a.noconvert(), "masks"_a.noconvert(), "adj_start"_a.noconvert(),
          "adj_other"_a.noconvert(), "adj_edge"_a.noconvert(), nb::rv_policy::take_ownership,
          "The tables of decode_match, from those of shepherd's _certify.tables and the decoder's graph.");
    nb::class_<FoldedMatch>(m, "FoldedMatch");
    m.def("folded_match", &make_folded, "tables"_a, "levels"_a.noconvert(), "layout"_a.noconvert(),
          nb::rv_policy::take_ownership, "The graphs of a few passes that decode_match_folded reads.");
    m.def("decode_match_folded", &decode_match_folded, "folded"_a, "shot_ptr"_a.noconvert(), "events"_a.noconvert(),
          "every"_a, "out"_a.noconvert(), "status"_a.noconvert(),
          "Matches the shots of a model with many equal passes on graphs of a few of them; returns the parts "
          "that are left to PyMatching.");
    m.def("decode_match_sparse", &decode_match_sparse, "tables"_a, "offsets"_a.noconvert(),
          "events"_a.noconvert(), "packed"_a.noconvert(), "out"_a.noconvert(), "rest"_a.noconvert(),
          "Solve sorted event lists and pack the unresolved shots for PyMatching.");
    m.def("decode_match", &decode_match, "tables"_a, "src"_a.noconvert(), "keep"_a.noconvert(),
          "packed"_a.noconvert(), "out"_a.noconvert(), "rest"_a.noconvert(), "weights"_a.noconvert(),
          "Predicts every shot whose minimum-weight corrections all move the same observables, and packs the "
          "others for PyMatching; returns the number of those.");
}

}  // namespace sdim_native
