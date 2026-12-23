// Matching in two passes with correlated edges at q = 2 (sdim/_correlated_matching.py has the rule).
//
// A pass solves one linear program per shot, by the primal-dual method of J. Edmonds, "Paths, trees,
// and flowers" (1965). Each event x has a dual y(x), each blossom a radius, and
//     y(x) + y(z) - 2 * (radii of the blossoms that hold both) <= dist(x, z),    y(x) <= m1(x),
// with m1(x) the distance to the boundary. The trees and blossoms are those of decode_match.cpp. The
// distances are not from tables, because the lengths of the second pass differ from shot to shot.
// Every event has a search of its own over the edges, which goes only as far as its dual. Two events
// meet on an edge whose ends the two searches have reached. If the searches have read all nodes
// closer than reach(x) and reach(z), every pair with dist(x, z) < reach(x) + reach(z) has met, at its
// exact distance. Regions that grow around detection events and collide are due to O. Higgott and
// C. Gidney, "Sparse Blossom" (arXiv:2303.15933).
//
// All of it is in int64 with doubled lengths, so that half of an even slack is an integer. An edge
// has a length below 2^40, doubled below 2^41, and with fewer than 2^20 edges no path reaches 2^61.
//
// The answer of a pass must be the only one. Every correction of least length uses tight pairs only,
// a tight way to the boundary being a pair too. An event with one tight option left takes it. The
// groups that are left are small, and all their pairings are listed. Two answers are told apart by
// an identity: the XOR of one 64-bit word per edge in the first pass, where the edges count, and
// the observables in the second. A shot with two answers is left to exact integers in Python.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "numpy_out.hpp"

namespace nb = nanobind;
using namespace nb::literals;

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_MATCH_PREFETCH(p) __builtin_prefetch(p)
#elif defined(_M_X64) || defined(_M_IX86)
#include <xmmintrin.h>
#define SDIM_MATCH_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#else
#define SDIM_MATCH_PREFETCH(p) static_cast<void>(p)
#endif

namespace {

constexpr int64_t kInf = int64_t(1) << 62;
constexpr int64_t kLongest = int64_t(1) << 40;    // the lengths of the edges stay below it
constexpr int64_t kWeightStep = int64_t(1) << 16; // a length is a weight times this, plus a tie number
constexpr int64_t kMaxEdges = int64_t(1) << 20;
constexpr int64_t kMaxEvents = 8192;
constexpr int64_t kMaxSteps = 1 << 14;            // of the list of pairings of one group

constexpr std::size_t kFewChanges = 1 << 16;      // tables of this size stay in the cache

constexpr int32_t kNone = -1;
constexpr int32_t kBoundary = -2;

// The status of a shot.
constexpr int64_t kSolved = 0;
constexpr int64_t kNoCorrection = 1;     // no set of edges flips the events
constexpr int64_t kTied = -1;            // two answers of the same length
constexpr int64_t kTooLarge = -2;        // too many events, or too many pairings

using U8In2 = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U64In1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

using Item = std::pair<int64_t, int32_t>;
constexpr std::greater<Item> kLater{};

uint64_t edge_word(uint64_t e) {
    uint64_t x = (e + 1) * 0x9E3779B97F4A7C15ULL ^ 0x2545F4914F6CDD1DULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct Arc {
    int64_t length;    // doubled
    int32_t node;
    int32_t edge;
};

// An edge in the second pass: its length in the first pass, its length without a partner in the first answer,
// and its two arcs. An edge to the boundary has one arc, which is named twice.
struct Place {
    int64_t length, alone;    // doubled
    int32_t at, back;
};

// What one fired edge adds to the length of a partner, in steps of the weight.
struct Change {
    int32_t weight, edge;
};

// The way from a node to the boundary.
struct Way {
    int64_t dist = kInf;
    uint64_t id = 0;
    int32_t edge = kNone;    // its first edge
    bool tied = false;       // ways of the same length differ in their identity
};

struct Tables {
    int64_t n = 0, edges = 0;
    std::vector<int32_t> u, v;             // v is n at the boundary
    std::vector<uint64_t> word, mask;
    std::vector<int64_t> start;            // the arcs of each node to other nodes
    std::vector<int64_t> wall;             // the arcs of each node to the boundary, after all others
    std::vector<Arc> arcs;                 // each node's from the shortest up. One to the boundary names its own node
    std::vector<Arc> alone;                // the same for the second pass, before any change
    std::vector<Place> place;
    std::vector<int64_t> row;              // the changes for each edge
    std::vector<Change> change;            // what the second pass changes if the row's edge fired
    std::vector<Way> ways;                 // of the first pass
};

// The ways of the first pass, by Dijkstra's algorithm from the boundary.
void find_ways(Tables& T) {
    std::vector<Item> heap;
    auto offer = [&](int32_t x, int64_t dist, uint64_t id, int32_t edge, bool tied) {
        Way& w = T.ways[x];
        if (dist > w.dist) return;
        if (dist == w.dist) {
            // A node is read after all nodes before it, since every length is positive.
            w.tied = w.tied || tied || id != w.id;
            return;
        }
        w = {dist, id, edge, tied};
        heap.push_back({dist, x});
        std::push_heap(heap.begin(), heap.end(), kLater);
    };
    T.ways.assign(static_cast<std::size_t>(T.n), Way{});
    for (int64_t a = T.wall[0]; a < T.wall[T.n]; ++a)
        offer(T.arcs[a].node, T.arcs[a].length, T.word[T.arcs[a].edge], T.arcs[a].edge, false);
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), kLater);
        const auto [d, x] = heap.back();
        heap.pop_back();
        const Way w = T.ways[x];
        if (w.dist != d) continue;
        for (int64_t a = T.start[x]; a < T.start[x + 1]; ++a) {
            const Arc& arc = T.arcs[a];
            offer(arc.node, d + arc.length, w.id ^ T.word[arc.edge], arc.edge, w.tied);
        }
    }
}

void fill_tables(Tables& T, int64_t n, I64In1 u, I64In1 v, I64In1 length, I64In1 alone, U64In1 mask, I64In1 row,
                 I64In1 partner, I64In1 given) {
    const int64_t m = static_cast<int64_t>(u.shape(0));
    const int64_t entries = static_cast<int64_t>(partner.shape(0));
    if (n < 0 || n >= (int64_t(1) << 30) || m >= kMaxEdges || static_cast<int64_t>(v.shape(0)) != m ||
        static_cast<int64_t>(length.shape(0)) != m || static_cast<int64_t>(alone.shape(0)) != m ||
        static_cast<int64_t>(mask.shape(0)) != m ||
        static_cast<int64_t>(row.shape(0)) != m + 1 || static_cast<int64_t>(given.shape(0)) != entries ||
        row.data()[0] != 0 || row.data()[m] != entries)
        throw std::invalid_argument("correlated_tables: arrays of the wrong shape");
    auto good = [](int64_t x) { return x > 0 && x < kLongest; };
    for (int64_t e = 0; e < m; ++e)
        if (u.data()[e] < 0 || u.data()[e] >= v.data()[e] || v.data()[e] > n || !good(length.data()[e]) ||
            !good(alone.data()[e]) ||
            row.data()[e + 1] < row.data()[e])
            throw std::invalid_argument("correlated_tables: an edge out of range");
    for (int64_t k = 0; k < entries; ++k)
        if (partner.data()[k] < 0 || partner.data()[k] >= m || !good(given.data()[k]) ||
            (given.data()[k] - length.data()[partner.data()[k]]) % kWeightStep != 0)
            throw std::invalid_argument("correlated_tables: a partner out of range");

    T.n = n;
    T.edges = m;
    T.start.assign(static_cast<std::size_t>(n) + 1, 0);
    T.wall.assign(static_cast<std::size_t>(n) + 1, 0);
    for (int64_t e = 0; e < m; ++e) {
        T.u.push_back(static_cast<int32_t>(u.data()[e]));
        T.v.push_back(static_cast<int32_t>(v.data()[e]));
        T.word.push_back(edge_word(static_cast<uint64_t>(e)));
        T.mask.push_back(mask.data()[e]);
        if (T.v[e] == n) {
            ++T.wall[T.u[e] + 1];
        } else {
            ++T.start[T.u[e] + 1];
            ++T.start[T.v[e] + 1];
        }
    }
    for (int64_t x = 0; x < n; ++x) T.start[x + 1] += T.start[x];
    T.wall[0] = T.start[n];
    for (int64_t x = 0; x < n; ++x) T.wall[x + 1] += T.wall[x];
    // Fills the arcs with one of the two lengths.
    auto fill = [&](std::vector<Arc>& arcs, const int64_t* lengths) {
        arcs.resize(static_cast<std::size_t>(T.wall[n]));
        std::vector<int64_t> next(T.start.begin(), T.start.end()), next_wall(T.wall.begin(), T.wall.end());
        for (int64_t e = 0; e < m; ++e) {
            const int64_t twice = 2 * lengths[e];
            const int32_t edge = static_cast<int32_t>(e);
            if (T.v[e] == n) {
                arcs[next_wall[T.u[e]]++] = {twice, T.u[e], edge};
            } else {
                arcs[next[T.u[e]]++] = {twice, T.v[e], edge};
                arcs[next[T.v[e]]++] = {twice, T.u[e], edge};
            }
        }
        for (int64_t x = 0; x < n; ++x)
            std::sort(arcs.begin() + T.start[x], arcs.begin() + T.start[x + 1], [](const Arc& a, const Arc& b) {
                return a.length != b.length ? a.length < b.length : a.edge < b.edge;
            });
    };
    fill(T.arcs, length.data());
    fill(T.alone, alone.data());
    for (int64_t e = 0; e < m; ++e)
        T.place.push_back({2 * length.data()[e], 2 * alone.data()[e], kNone, kNone});
    for (std::size_t a = 0; a < T.alone.size(); ++a) {
        Place& p = T.place[T.alone[a].edge];
        if (p.at == kNone) p.at = static_cast<int32_t>(a);
        p.back = static_cast<int32_t>(a);
    }
    T.row.assign(row.data(), row.data() + m + 1);
    for (int64_t k = 0; k < entries; ++k) {
        const int64_t e = partner.data()[k];
        T.change.push_back({static_cast<int32_t>((given.data()[k] - length.data()[e]) / kWeightStep),
                            static_cast<int32_t>(e)});
    }
    find_ways(T);
}

// One pass over one set of events.
class Pass {
  public:
    explicit Pass(const Tables& tables) : T(tables), head_(static_cast<std::size_t>(tables.n), kNone) {}

    struct Choice {
        int32_t from, to;     // events, or kBoundary
        int32_t link;         // or kNone
    };
    std::vector<Choice> chosen;    // the answer
    uint64_t id = 0;               // its identity
    int64_t steps = 0;             // of the last lists of pairings

    // Grows the duals until every event has a partner.
    // With `ways` the ways to the boundary are known. Without them the search of an event finds its own, at
    // no extra cost: it reads all nodes closer than the dual, which never exceeds the way's length.
    // `mixed` marks the nodes whose arcs are no longer in the order of their lengths.
    int64_t match(int32_t k, const int32_t* ev, const Arc* arcs, const uint8_t* mixed, const Way* ways,
                  const uint64_t* ids) {
        k_ = k;
        ev_ = ev;
        arcs_ = arcs;
        mixed_ = mixed;
        ways_ = ways;
        ids_ = ids;
        const bool found = start() && [&] {
            for (int32_t i = 0; i < k_; ++i)
                if (mate_[i].to == kNone && !search(i)) return false;
            return true;
        }();
        return found ? kSolved : kNoCorrection;
    }

    // Finds the answer among the tight pairs and whether it is the only one.
    int64_t choose() {
        // A pair at the distance y + y may be tight and not have met.
        for (int32_t i = 0; i < k_; ++i)
            while (vertices_[i].reach <= vertices_[i].y) read(i);
        chosen.clear();
        id = 0;
        steps = 0;
        const bool plain = blossoms_.empty();
        if (!plain) hold();
        const std::size_t k = static_cast<std::size_t>(k_);
        if (option_.size() < k + links_.size()) option_.resize(2 * (k + links_.size()));
        first_.resize(k + 1);
        count_.resize(k);
        Choice* to = option_.data();
        for (int32_t i = 0; i < k_; ++i) {
            Choice* const from = to;
            first_[i] = static_cast<int32_t>(from - option_.data());
            const Vertex& v = vertices_[i];
            if (v.y == v.m1) *to++ = {i, kBoundary, kNone};
            for (int32_t e = v.links; e >= 0; e = links_[e].next) {
                const int32_t j = links_[e].j;
                const int64_t over = v.y + vertices_[j].y - links_[e].dist;
                if (over == 0 || (!plain && over > 0 && over == shared(i, j))) *to++ = {i, j, e};
            }
            count_[i] = static_cast<int32_t>(to - from);
        }
        first_[k_] = static_cast<int32_t>(to - option_.data());
        taken_.assign(static_cast<std::size_t>(k_), 0);
        stack_.clear();
        for (int32_t i = 0; i < k_; ++i)
            if (count_[i] == 1) stack_.push_back(i);
        while (!stack_.empty()) {
            const int32_t i = stack_.back();
            stack_.pop_back();
            if (taken_[i]) continue;
            for (int32_t o = first_[i]; o < first_[i + 1]; ++o) {
                const Choice c = option_[o];
                if (c.to >= 0 && taken_[c.to]) continue;
                if (tied(c)) return kTied;
                chosen.push_back(c);
                id ^= identity(c);
                taken_[i] = 1;
                if (c.to < 0) break;
                taken_[c.to] = 1;
                for (int32_t p = first_[c.to]; p < first_[c.to + 1]; ++p) {
                    const int32_t j = option_[p].to;
                    if (j >= 0 && !taken_[j] && --count_[j] == 1) stack_.push_back(j);
                }
                break;
            }
        }
        for (int32_t i = 0; i < k_; ++i) {
            if (taken_[i]) continue;
            // The events that are joined to i, in increasing order.
            group_.assign(1, i);
            taken_[i] = 2;
            for (std::size_t at = 0; at < group_.size(); ++at)
                for (int32_t o = first_[group_[at]]; o < first_[group_[at] + 1]; ++o) {
                    const int32_t j = option_[o].to;
                    if (j < 0 || taken_[j]) continue;
                    taken_[j] = 2;
                    group_.push_back(j);
                }
            std::sort(group_.begin(), group_.end());
            for (int32_t j : group_) taken_[j] = 0;
            best_ = kInf;
            best_tied_ = false;
            left_ = kMaxSteps;
            trial_.clear();
            list(0, 0, 0, false);
            steps += kMaxSteps - std::max<int64_t>(left_, 0);
            if (left_ < 0) return kTooLarge;
            if (best_tied_ || best_ == kInf) return kTied;
            chosen.insert(chosen.end(), best_choice_.begin(), best_choice_.end());
            id ^= best_id_;
            for (int32_t j : group_) taken_[j] = 1;
        }
        return kSolved;
    }

    // The edges of the answer, for the first pass.
    void edges(std::vector<int32_t>& out) const {
        out.clear();
        auto back = [&](int32_t r) {
            for (; reached_[r].from >= 0; r = reached_[r].from) out.push_back(reached_[r].edge);
        };
        for (const Choice& c : chosen) {
            if (c.to >= 0) {
                back(links_[c.link].near);
                back(links_[c.link].far);
                out.push_back(links_[c.link].edge);
                continue;
            }
            int32_t x = ev_[c.from];
            while (x != T.n) {
                const int32_t e = ways_[x].edge;
                out.push_back(e);
                x = T.u[e] == x ? T.v[e] : T.u[e];
            }
        }
    }

    void clear() {
        for (const Reached& r : reached_) head_[r.node] = kNone;
        reached_.clear();
    }

  private:
    static constexpr int8_t kFree = 0, kOuter = 1, kInner = 2, kInside = 3;

    // A node that the search of an event has read. The search keeps one way on from each of them, along the
    // shortest arc that it has not taken yet.
    struct Reached {
        int64_t dist;
        uint64_t id;
        int32_t event, node;
        int32_t next;       // the next search that has read the node
        int32_t from;       // the node before, or kNone
        int32_t edge;       // the edge from there
        int32_t arc;        // the arc of the way on
        bool tied;
    };
    struct Link {
        int64_t dist;
        uint64_t id;
        int32_t j, next;
        int32_t near, far, edge;    // where the two searches met
        int32_t twin;               // the link of the other event
        bool tied;
    };
    struct Vertex {
        int64_t y, m1;
        int64_t reach;      // the search has read all nodes closer than this
        int64_t best;       // the distance of the nearest event met so far
        int32_t links, top;
        uint64_t way;       // the identity of the way to the boundary, whose length is m1 if m1 <= reach
        bool tied;
    };
    struct Edge {
        int32_t from, to;
    };
    struct Blossom {
        int32_t child, children;    // its part of child_ and ring_
        int32_t begin, end;         // its part of held_
        int64_t radius;
    };

    const Tables& T;
    const Arc* arcs_ = nullptr;
    const uint8_t* mixed_ = nullptr;
    const uint64_t* ids_ = nullptr;
    const Way* ways_ = nullptr;
    int32_t k_ = 0;
    const int32_t* ev_ = nullptr;
    std::vector<int32_t> head_;
    std::vector<Reached> reached_;
    std::vector<std::vector<Item>> heaps_;
    std::vector<Vertex> vertices_;
    std::vector<Link> links_;
    std::vector<Edge> mate_, up_;
    std::vector<int8_t> state_;
    std::vector<int32_t> mark_;
    int32_t walk_ = 0;
    std::vector<Blossom> blossoms_;
    std::vector<int32_t> child_, held_, tree_, path_;
    std::vector<Edge> ring_;    // the edge from each child of a blossom to the next one
    std::vector<Choice> option_, trial_, best_choice_;
    std::vector<int32_t> first_, count_, stack_, group_, inside_;
    std::vector<uint8_t> taken_;
    int64_t best_ = 0, left_ = 0;
    uint64_t best_id_ = 0;
    bool best_tied_ = false;

    // The blossom right around each event and blossom, or kNone.
    void hold() {
        inside_.assign(static_cast<std::size_t>(k_) + blossoms_.size(), kNone);
        // A blossom is made after its children, and one that was expanded is around nothing.
        for (int32_t i = 0; i < k_; ++i) {
            const int32_t top = vertices_[i].top;
            if (top < k_ || inside_[top] != kNone) continue;
            inside_[top] = top;    // seen
            stack_.assign(1, top);
            while (!stack_.empty()) {
                const int32_t b = stack_.back();
                stack_.pop_back();
                const Blossom& B = blossoms_[b - k_];
                for (int32_t q = 0; q < B.children; ++q) {
                    const int32_t c = child_[B.child + q];
                    inside_[c] = b;
                    if (c >= k_) stack_.push_back(c);
                }
            }
        }
        for (int32_t b = k_; b < static_cast<int32_t>(inside_.size()); ++b)
            if (inside_[b] == b) inside_[b] = kNone;
    }

    // Twice the radii of the blossoms that hold both events.
    int64_t shared(int32_t i, int32_t j) const {
        if (vertices_[i].top != vertices_[j].top) return 0;
        int64_t sum = 0;
        for (int32_t b = inside_[i]; b != kNone; b = inside_[b])
            for (int32_t c = inside_[j]; c != kNone; c = inside_[c])
                if (b == c) sum += 2 * blossoms_[b - k_].radius;
        return sum;
    }

    bool tied(const Choice& c) const { return c.to < 0 ? vertices_[c.from].tied : links_[c.link].tied; }
    uint64_t identity(const Choice& c) const { return c.to < 0 ? vertices_[c.from].way : links_[c.link].id; }

    // All pairings of the group from its member `at` on.
    void list(std::size_t at, int64_t total, uint64_t id, bool tie) {
        if (--left_ < 0) return;
        while (at < group_.size() && taken_[group_[at]]) ++at;
        if (at == group_.size()) {
            if (total < best_) {
                best_ = total;
                best_id_ = id;
                best_tied_ = tie;
                best_choice_ = trial_;
            } else if (total == best_ && (tie || id != best_id_)) {
                best_tied_ = true;
            }
            return;
        }
        const int32_t i = group_[at];
        taken_[i] = 1;
        for (int32_t o = first_[i]; o < first_[i + 1]; ++o) {
            const Choice c = option_[o];
            if (c.to >= 0 && taken_[c.to]) continue;
            if (c.to >= 0) taken_[c.to] = 1;
            trial_.push_back(c);
            list(at + 1, total + (c.to < 0 ? vertices_[i].m1 : links_[c.link].dist), id ^ identity(c), tie || tied(c));
            trial_.pop_back();
            if (c.to >= 0) taken_[c.to] = 0;
        }
        taken_[i] = 0;
    }

    void enter_node(int32_t i, int32_t node, int64_t dist, uint64_t id, int32_t from, int32_t edge, bool tied) {
        reached_.push_back({dist, id, i, node, head_[node], from, edge, kNone, tied});
        head_[node] = static_cast<int32_t>(reached_.size()) - 1;
    }

    // Orders the arcs of a mixed node by (length, place), without branches in the loops that look for the least.
    // A length has 41 bits and a node has fewer than 2^20 arcs.
    int64_t key(int64_t a, int64_t start) const { return arcs_[a].length * kMaxEdges + (a - start); }

    // Puts the way on from r along the arc a into the heap of event i.
    void go_on(int32_t i, int32_t r, int64_t a) {
        reached_[r].arc = static_cast<int32_t>(a);
        heaps_[i].push_back({reached_[r].dist + arcs_[a].length, r});
        std::push_heap(heaps_[i].begin(), heaps_[i].end(), kLater);
    }

    // The next arc of r after its present one, in the order of (length, place).
    void advance(int32_t i, int32_t r) {
        const int32_t x = reached_[r].node;
        const int64_t start = T.start[x], end = T.start[x + 1];
        if (!mixed_[x]) {
            if (reached_[r].arc + 1 < end) go_on(i, r, reached_[r].arc + 1);
            return;
        }
        const int64_t was = key(reached_[r].arc, start);
        int64_t best = kInf;
        for (int64_t a = start; a < end; ++a) {
            const int64_t k = key(a, start);
            best = std::min(best, k > was ? k : kInf);
        }
        if (best != kInf) go_on(i, r, start + (best & (kMaxEdges - 1)));
    }

    // The search of event i has read r: the events it meets there, its ways to the boundary and its way on.
    void look_around(int32_t i, int32_t r) {
        const int32_t x = reached_[r].node;
        if (ways_ == nullptr)
            for (int64_t w = T.wall[x]; w < T.wall[x + 1]; ++w) {
                Vertex& v = vertices_[i];
                const int64_t to = reached_[r].dist + arcs_[w].length;
                const uint64_t id = reached_[r].id ^ ids_[arcs_[w].edge];
                if (to > v.m1) continue;
                v.tied = reached_[r].tied || (to == v.m1 && (v.tied || v.way != id));
                v.m1 = to;
                v.way = id;
            }
        const int64_t start = T.start[x], end = T.start[x + 1];
        for (int64_t a = start; a < end; ++a)
            for (int32_t s = head_[arcs_[a].node]; s >= 0; s = reached_[s].next)
                if (reached_[s].event != i) meet(i, r, s, arcs_[a]);
        int64_t best = kInf;
        if (mixed_[x])
            for (int64_t a = start; a < end; ++a) best = std::min(best, key(a, start));
        else if (start < end)
            best = 0;
        if (best != kInf) go_on(i, r, start + (best & (kMaxEdges - 1)));
    }

    void meet(int32_t i, int32_t r, int32_t s, const Arc& arc) {
        const Reached& a = reached_[r];
        const Reached& b = reached_[s];
        const int64_t dist = a.dist + arc.length + b.dist;
        const uint64_t id = a.id ^ ids_[arc.edge] ^ b.id;
        const bool tie = a.tied || b.tied;
        const int32_t j = b.event;
        int32_t e = vertices_[i].links;
        while (e >= 0 && links_[e].j != j) e = links_[e].next;
        if (e < 0) {
            e = static_cast<int32_t>(links_.size());
            links_.push_back({dist, id, j, vertices_[i].links, r, s, arc.edge, e + 1, tie});
            links_.push_back({dist, id, i, vertices_[j].links, s, r, arc.edge, e, tie});
            vertices_[i].links = e;
            vertices_[j].links = e + 1;
        } else {
            Link& l = links_[e];
            if (dist > l.dist) return;
            Link& t = links_[l.twin];
            if (dist == l.dist) {
                l.tied = t.tied = l.tied || tie || id != l.id;
                return;
            }
            l.dist = t.dist = dist;
            l.id = t.id = id;
            l.tied = t.tied = tie;
            l.near = t.far = r;
            l.far = t.near = s;
            l.edge = t.edge = arc.edge;
        }
        vertices_[i].best = std::min(vertices_[i].best, dist);
        vertices_[j].best = std::min(vertices_[j].best, dist);
    }

    // Reads the nodes at the next distance of the search of event i, if there are any.
    void read(int32_t i) {
        std::vector<Item>& heap = heaps_[i];
        const int64_t d = vertices_[i].reach;
        const std::size_t first = reached_.size();
        // First all ways of this length, so that two of them to one node are seen as a tie.
        while (!heap.empty() && heap.front().first == d) {
            const int32_t r = heap.front().second;
            std::pop_heap(heap.begin(), heap.end(), kLater);
            heap.pop_back();
            const Arc arc = arcs_[reached_[r].arc];
            const uint64_t id = reached_[r].id ^ ids_[arc.edge];
            const bool tied = reached_[r].tied;
            int32_t s = head_[arc.node];
            while (s >= 0 && reached_[s].event != i) s = reached_[s].next;
            if (s < 0) {
                enter_node(i, arc.node, d, id, r, arc.edge, tied);
            } else if (reached_[s].dist == d) {
                Reached& m = reached_[s];
                m.tied = m.tied || tied || id != m.id;
            }
            advance(i, r);
        }
        const std::size_t last = reached_.size();
        for (std::size_t r = first; r < last; ++r) look_around(i, static_cast<int32_t>(r));
        vertices_[i].reach = heap.empty() ? kInf : heap.front().first;
    }

    // Gives each event half the distance to its nearest one, raises the free ones as far as their
    // links allow, and matches along the tight links. False if an event can reach nothing.
    bool start() {
        const std::size_t k = static_cast<std::size_t>(k_);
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
        vertices_.resize(k);
        if (heaps_.size() < k) heaps_.resize(k);
        for (int32_t i = 0; i < k_; ++i) {
            vertices_[i] = {0, kInf, 0, kInf, kNone, i, 0, false};
            if (ways_ != nullptr) {
                const Way& w = ways_[ev_[i]];
                vertices_[i].m1 = w.dist;
                vertices_[i].way = w.id;
                vertices_[i].tied = w.tied;
            }
            heaps_[i].clear();
            enter_node(i, ev_[i], 0, 0, kNone, kNone, false);
        }
        int64_t least = kInf;
        for (int32_t i = 0; i < k_; ++i) {
            look_around(i, i);
            vertices_[i].reach = heaps_[i].empty() ? kInf : heaps_[i].front().first;
            least = std::min(least, vertices_[i].reach);
        }
        // All searches grow together, so that two events meet halfway.
        auto goal = [&](const Vertex& v) { return std::min(v.m1, v.best >> 1); };
        stack_.resize(k);
        for (int32_t i = 0; i < k_; ++i) stack_[i] = i;
        for (int64_t radius = least; !stack_.empty(); radius = std::min(radius + (radius >> 1) + 1, kInf)) {
            std::size_t kept = 0;
            for (int32_t i : stack_) {
                const Vertex& v = vertices_[i];
                while (v.reach < std::min(goal(v), radius)) read(i);
                if (v.reach < goal(v)) stack_[kept++] = i;
            }
            stack_.resize(kept);
        }
        for (int32_t i = 0; i < k_; ++i) vertices_[i].y = std::min(goal(vertices_[i]), vertices_[i].reach);
        for (int32_t i = 0; i < k_; ++i) {
            Vertex& v = vertices_[i];
            if (mate_[i].to != kNone) continue;
            int64_t top = std::min(v.m1, v.reach);
            int32_t by = kNone;
            for (int32_t e = v.links; e >= 0; e = links_[e].next) {
                const Link& l = links_[e];
                const int64_t room = l.dist - vertices_[l.j].y;
                if (room < top || (room == top && mate_[l.j].to == kNone)) {
                    top = room;
                    by = l.j;
                }
            }
            if (top >= kInf / 2) return false;
            v.y = top;
            if (by != kNone && mate_[by].to == kNone) {
                mate_[i] = {i, by};
                mate_[by] = {by, i};
            } else if (top == v.m1) {
                mate_[i] = {i, kBoundary};
            }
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

    // Grows the tree of the unmatched event (or blossom) that holds `event`. False if nothing stops it.
    bool search(int32_t event) {
        tree_.clear();
        enter(vertices_[event].top, kOuter);
        while (true) {
            int64_t least = kInf;
            Edge at{kNone, kNone};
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
                    const Vertex& v = vertices_[i];
                    while (true) {
                        if (v.m1 - v.y < least) {
                            least = v.m1 - v.y;
                            at = {i, kBoundary};
                        }
                        for (int32_t e = v.links; e >= 0; e = links_[e].next) {
                            const Link& l = links_[e];
                            const Vertex& w = vertices_[l.j];
                            int64_t slack = l.dist - v.y - w.y;
                            if (slack >> 1 >= least) continue;
                            const int32_t c = w.top;
                            if (c == b || state_[c] == kInner) continue;
                            if (state_[c] == kOuter) slack >>= 1;
                            if (slack < least) {
                                least = slack;
                                at = {i, l.j};
                            }
                        }
                        // A pair that has not met, or an unknown way, has at least the slack reach - y.
                        if (v.reach - v.y >= least || v.reach == kInf) break;
                        read(i);
                    }
                });
            }
            if (least >= kInf / 2) return false;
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
        return true;
    }

    void raise(int64_t by) {
        for (int32_t b : tree_) {
            const int8_t s = state_[b];
            if (s != kOuter && s != kInner) continue;
            const int64_t step = s == kOuter ? by : -by;
            each_event(b, [&](int32_t i) { vertices_[i].y += step; });
            if (b >= k_) blossoms_[b - k_].radius += step;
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
};

double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Both passes for one shot after another.
class Decoder {
  public:
    explicit Decoder(const Tables& tables)
        : T(tables), pass_(tables), arcs_(tables.alone), mixed_(static_cast<std::size_t>(tables.n) + 1, 0),
          sorted_(static_cast<std::size_t>(tables.n) + 1, 0),
          length_(static_cast<std::size_t>(tables.edges), kUnchanged) {}

    std::vector<int32_t> fired;          // the edges of the first pass
    double spent[5] = {0, 0, 0, 0, 0};    // seconds: pass 1, its check, the changed lengths, pass 2, its check

    int64_t decode(int32_t k, const int32_t* ev, uint64_t& mask, bool timed) {
        double t = timed ? seconds() : 0;
        auto lap = [&](int part) {
            if (!timed) return;
            const double now = seconds();
            spent[part] += now - t;
            t = now;
        };
        mask = 0;
        fired.clear();
        if (k == 0) return kSolved;
        int64_t status = pass_.match(k, ev, T.arcs.data(), sorted_.data(), T.ways.data(), T.word.data());
        lap(0);
        if (status == kSolved) {
            status = pass_.choose();
            if (status == kSolved) pass_.edges(fired);
        }
        lap(1);
        if (status == kSolved) change();
        pass_.clear();
        lap(2);
        if (status != kSolved) return status;
        status = pass_.match(k, ev, arcs_.data(), mixed_.data(), nullptr, T.mask.data());
        lap(3);
        if (status == kSolved) status = pass_.choose();
        mask = pass_.id;
        pass_.clear();
        lap(4);
        restore();
        lap(2);
        return status;
    }

  private:
    const Tables& T;
    Pass pass_;
    static constexpr int64_t kUnchanged = -kInf;

    std::vector<Arc> arcs_;          // T.alone, except between change and restore
    std::vector<uint8_t> mixed_;     // the nodes next to a changed edge
    std::vector<uint8_t> sorted_;    // no node, for the first pass
    std::vector<int64_t> length_;    // of the edges changed so far, else kUnchanged
    std::vector<int32_t> changed_;

    void set(const Place& p, int64_t length, uint8_t mixed) {
        Arc &a = arcs_[p.at], &b = arcs_[p.back];
        a.length = b.length = length;
        mixed_[a.node] = mixed_[b.node] = mixed;
    }

    // The lengths of the second pass.
    void change() {
        changed_.clear();
        // The changes lie all over large tables, so they are fetched ahead, one kind of table after the other.
        const bool large = T.change.size() > kFewChanges;
        if (large) {
            for (int32_t f : fired) SDIM_MATCH_PREFETCH(T.row.data() + f);
            for (int32_t f : fired)
                for (int64_t q = T.row[f]; q < T.row[f + 1]; q += 8) SDIM_MATCH_PREFETCH(T.change.data() + q);
            for (int32_t f : fired)
                for (int64_t q = T.row[f]; q < T.row[f + 1]; ++q) {
                    SDIM_MATCH_PREFETCH(T.place.data() + T.change[q].edge);
                    SDIM_MATCH_PREFETCH(length_.data() + T.change[q].edge);
                }
        }
        for (int32_t f : fired)
            for (int64_t q = T.row[f]; q < T.row[f + 1]; ++q) {
                const Change& c = T.change[q];
                if (length_[c.edge] == kUnchanged) {
                    length_[c.edge] = T.place[c.edge].length;
                    changed_.push_back(c.edge);
                }
                length_[c.edge] += 2 * kWeightStep * c.weight;
            }
        if (large)
            for (int32_t e : changed_) {
                SDIM_MATCH_PREFETCH(arcs_.data() + T.place[e].at);
                SDIM_MATCH_PREFETCH(arcs_.data() + T.place[e].back);
            }
        for (int32_t e : changed_) {
            const Place& p = T.place[e];
            // A weight is at least 1, and the tie number stays.
            set(p, std::max(length_[e], 2 * kWeightStep + p.length % (2 * kWeightStep)), 1);
            length_[e] = kUnchanged;
        }
    }

    void restore() {
        for (int32_t e : changed_) set(T.place[e], T.place[e].alone, 0);
    }
};

// Tables with the decoders of earlier calls, since a new one copies all arcs.
struct Graph {
    Tables tables;
    std::mutex lock;
    std::vector<std::unique_ptr<Decoder>> spare;

    std::unique_ptr<Decoder> borrow() {
        {
            std::lock_guard<std::mutex> guard(lock);
            if (!spare.empty()) {
                auto out = std::move(spare.back());
                spare.pop_back();
                return out;
            }
        }
        return std::make_unique<Decoder>(tables);
    }
    void give_back(std::unique_ptr<Decoder> decoder) {
        std::lock_guard<std::mutex> guard(lock);
        if (spare.size() < 4) spare.push_back(std::move(decoder));
    }
};

Graph* make_graph(int64_t n, I64In1 u, I64In1 v, I64In1 length, I64In1 alone, U64In1 mask, I64In1 row,
                  I64In1 partner, I64In1 given) {
    auto out = std::make_unique<Graph>();
    fill_tables(out->tables, n, u, v, length, alone, mask, row, partner, given);
    return out.release();
}

void read_events(const Tables& T, const uint8_t* row, std::vector<int32_t>& ev) {
    ev.clear();
    int64_t x = 0;
    auto take = [&](int64_t end) {
        for (; x < end; ++x)
            // A detector without an edge has neither an arc nor a way to the boundary.
            if (row[x] && (T.start[x + 1] > T.start[x] || T.ways[x].dist < kInf)) ev.push_back(static_cast<int32_t>(x));
    };
    while (x + 8 <= T.n) {
        uint64_t word;
        std::memcpy(&word, row + x, 8);
        if (word)
            take(x + 8);
        else
            x += 8;
    }
    take(T.n);
}

using U8Out2 = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// Writes the predictions of the rows of `detections` into `out` and returns the list of the shots left to Python,
// whose rows of `out` are 0.
std::vector<int64_t> predict(Graph& graph, U8In2 detections, U8Out2 out) {
    const Tables& T = graph.tables;
    const int64_t shots = static_cast<int64_t>(detections.shape(0)), no = static_cast<int64_t>(out.shape(1));
    if (static_cast<int64_t>(detections.shape(1)) != T.n || static_cast<int64_t>(out.shape(0)) != shots || no > 64)
        throw std::invalid_argument("correlated_predict: arrays of the wrong shape");
    std::vector<int64_t> left;
    nb::gil_scoped_release release;
    std::unique_ptr<Decoder> decoder = graph.borrow();
    std::vector<int32_t> ev;
    for (int64_t s = 0; s < shots; ++s) {
        read_events(T, detections.data() + s * T.n, ev);
        uint64_t mask = 0;
        const int64_t status = static_cast<int64_t>(ev.size()) > kMaxEvents
                                   ? kTooLarge
                                   : decoder->decode(static_cast<int32_t>(ev.size()), ev.data(), mask, false);
        if (status != kSolved) mask = 0;
        if (status < 0) left.push_back(s);
        for (int64_t o = 0; o < no; ++o) out.data()[s * no + o] = static_cast<uint8_t>((mask >> o) & 1u);
    }
    graph.give_back(std::move(decoder));
    return left;
}

// Decodes the rows of `detections` (bytes, 0 or not). Returns (observables as one word per shot,
// status per shot, start of each shot's edges, edges of the first pass, seconds per part). The edges are left
// out without `with_edges`, and the seconds are 0 without `timed`.
nb::tuple decode(Graph& graph, U8In2 detections, bool with_edges, bool timed) {
    const int64_t shots = static_cast<int64_t>(detections.shape(0));
    const Tables& tables = graph.tables;
    const int64_t n = tables.n;
    if (static_cast<int64_t>(detections.shape(1)) != n)
        throw std::invalid_argument("correlated_match: detections of the wrong shape");
    std::vector<uint64_t> masks(static_cast<std::size_t>(shots));
    std::vector<int64_t> status(static_cast<std::size_t>(shots)), ptr{0}, edges;
    std::vector<double> spent;
    {
        nb::gil_scoped_release release;
        // A decoder that a failed allocation interrupted is not given back.
        std::unique_ptr<Decoder> borrowed = graph.borrow();
        Decoder& decoder = *borrowed;
        std::fill_n(decoder.spent, 5, 0.0);
        std::vector<int32_t> ev;
        for (int64_t s = 0; s < shots; ++s) {
            read_events(tables, detections.data() + s * n, ev);
            uint64_t mask = 0;
            status[s] = static_cast<int64_t>(ev.size()) > kMaxEvents
                            ? kTooLarge
                            : decoder.decode(static_cast<int32_t>(ev.size()), ev.data(), mask, timed);
            masks[s] = status[s] == kSolved ? mask : 0;
            if (!with_edges) continue;
            if (status[s] == kSolved) {
                std::sort(decoder.fired.begin(), decoder.fired.end());
                edges.insert(edges.end(), decoder.fired.begin(), decoder.fired.end());
            }
            ptr.push_back(static_cast<int64_t>(edges.size()));
        }
        spent.assign(decoder.spent, decoder.spent + 5);
        graph.give_back(std::move(borrowed));
    }
    return nb::make_tuple(sdim_native::numpy_array(std::move(masks)), sdim_native::numpy_array(std::move(status)),
                          sdim_native::numpy_array(std::move(ptr)), sdim_native::numpy_array(std::move(edges)),
                          sdim_native::numpy_array(std::move(spent)));
}

// The probabilities of the graph, from the arrays of a `SplitModel` at q = 2: the numbered edges, the merged
// probability of each, P(e | none), and for each ordered pair (f, e) of edges in one error P'(e | f)
// with the share s = `reported`.
// Every floating-point step is that of `_probabilities` in sdim/_correlated_matching.py, in its order.
struct Part {
    int64_t u, v;
    uint64_t mask;
    auto operator<=>(const Part&) const = default;
};

using F64In1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

double merged(double* from, double* to) {
    std::sort(from, to);
    double out = 0.0;
    for (; from != to; ++from) out = out + *from - out * *from;
    return out;
}

nb::tuple probabilities(int64_t nd, int64_t no, F64In1 prob, I64In1 error_ptr, I64In1 part_ptr, I64In1 target,
                        double reported) {
    const int64_t errors = static_cast<int64_t>(prob.shape(0));
    const int64_t parts = static_cast<int64_t>(part_ptr.shape(0)) - 1;
    const int64_t entries = static_cast<int64_t>(target.shape(0));
    auto rises = [](I64In1 ptr, int64_t rows, int64_t end) {
        if (static_cast<int64_t>(ptr.shape(0)) != rows + 1 || ptr.data()[0] != 0 || ptr.data()[rows] != end)
            return false;
        for (int64_t i = 0; i < rows; ++i)
            if (ptr.data()[i + 1] < ptr.data()[i]) return false;
        return true;
    };
    if (!(reported >= 0.0 && reported <= 1.0))
        throw std::invalid_argument("correlated_probabilities: a share out of range");
    if (nd < 0 || nd >= (int64_t(1) << 30) || no < 0 || no > 64 || parts < 0 || !rises(error_ptr, errors, parts) ||
        !rises(part_ptr, parts, entries))
        throw std::invalid_argument("correlated_probabilities: arrays of the wrong shape");
    for (int64_t k = 0; k < entries; ++k)
        if (target.data()[k] < 0 || target.data()[k] >= nd + no)
            throw std::invalid_argument("correlated_probabilities: a target out of range");
    std::vector<int64_t> out_u, out_v, out_f, out_e;
    std::vector<uint64_t> out_mask;
    std::vector<double> total, given, alone, pair_c;    // pair_c is the c of each pair
    int64_t left_out = 0;
    {
        nb::gil_scoped_release release;
        // The parts that count, error by error. A part twice in one error cancels.
        std::vector<Part> found;
        std::vector<int64_t> begin{0};
        for (int64_t i = 0; i < errors; ++i) {
            const std::size_t first = found.size();
            for (int64_t j = error_ptr.data()[i]; j < error_ptr.data()[i + 1]; ++j) {
                Part part{nd, -1, 0};
                int64_t dets = 0;
                for (int64_t k = part_ptr.data()[j]; k < part_ptr.data()[j + 1]; ++k) {
                    const int64_t t = target.data()[k];
                    if (t >= nd) {
                        part.mask |= uint64_t(1) << (t - nd);
                        continue;
                    }
                    ++dets;
                    part.u = std::min(part.u, t);
                    part.v = std::max(part.v, t);
                }
                if (dets == 1) part.v = nd;
                left_out += dets > 2;
                if (dets < 1 || dets > 2 || !(prob.data()[i] > 0.0)) continue;
                const auto same = std::find(found.begin() + static_cast<std::ptrdiff_t>(first), found.end(), part);
                if (same == found.end())
                    found.push_back(part);
                else
                    found.erase(same);
            }
            begin.push_back(static_cast<int64_t>(found.size()));
        }
        // Number the edges, one lower detector after the other.
        std::vector<int64_t> at(static_cast<std::size_t>(nd) + 1, 0), order(found.size()), edge(found.size());
        for (const Part& part : found) ++at[part.u + 1];
        for (int64_t x = 0; x < nd; ++x) at[x + 1] += at[x];
        const std::vector<int64_t> start = at;
        for (std::size_t k = 0; k < found.size(); ++k) order[at[found[k].u]++] = static_cast<int64_t>(k);
        std::vector<double> values;
        for (int64_t x = 0; x < nd; ++x) {
            const auto from = order.begin() + start[x], to = order.begin() + start[x + 1];
            std::sort(from, to, [&](int64_t a, int64_t b) { return found[a] < found[b]; });
            for (auto o = from; o != to; ++o) {
                const Part& part = found[*o];
                if (o == from || part != found[*(o - 1)]) {
                    out_u.push_back(part.u);
                    out_v.push_back(part.v);
                    out_mask.push_back(part.mask);
                }
                edge[*o] = static_cast<int64_t>(out_u.size()) - 1;
            }
        }
        for (int64_t i = 0; i < errors; ++i) std::sort(edge.begin() + begin[i], edge.begin() + begin[i + 1]);
        // The errors of each edge, then the pairs (f, e) from the errors of f.
        const std::size_t m = out_u.size();
        std::vector<int64_t> row(m + 1, 0), which(found.size());
        for (int64_t e : edge) ++row[e + 1];
        for (std::size_t e = 0; e < m; ++e) row[e + 1] += row[e];
        at.assign(row.begin(), row.end() - 1);
        for (int64_t i = 0; i < errors; ++i)
            for (int64_t k = begin[i]; k < begin[i + 1]; ++k) which[at[edge[k]]++] = i;
        for (std::size_t e = 0; e < m; ++e) {
            values.clear();
            for (int64_t k = row[e]; k < row[e + 1]; ++k) values.push_back(prob.data()[which[k]]);
            total.push_back(merged(values.data(), values.data() + values.size()));
        }
        std::vector<std::pair<int64_t, double>> pairs;
        std::vector<int64_t> pair_row{0};
        for (std::size_t f = 0; f < m; ++f) {
            pairs.clear();
            for (int64_t k = row[f]; k < row[f + 1]; ++k)
                for (int64_t j = begin[which[k]]; j < begin[which[k] + 1]; ++j)
                    if (edge[j] != static_cast<int64_t>(f)) pairs.push_back({edge[j], prob.data()[which[k]]});
            std::sort(pairs.begin(), pairs.end());
            for (std::size_t a = 0; a < pairs.size();) {
                const int64_t e = pairs[a].first;
                values.clear();
                for (; a < pairs.size() && pairs[a].first == e; ++a) values.push_back(pairs[a].second);
                const double both = merged(values.data(), values.data() + values.size());
                const double rest = both < 1 ? 1 - both : 1.0;
                const double pa = both / 2;
                const double pb = std::clamp((total[e] - both) / rest, 0.0, 1.0) / 2;
                const double pc = std::clamp((total[f] - both) / rest, 0.0, 1.0) / 2;
                out_f.push_back(static_cast<int64_t>(f));
                out_e.push_back(e);
                const double fired = (pa * (1 - pb) * (1 - pc) + (1 - pa) * pb * pc) / (total[f] / 2);
                const double other = ((1 - pa) * pb * (1 - pc) + pa * (1 - pb) * pc) / (1 - total[f] / 2);
                given.push_back(reported * fired + (1 - reported) * other);
                pair_c.push_back(pc);
            }
            pair_row.push_back(static_cast<int64_t>(out_e.size()));
        }
        // P(e | none). The errors on the same set of edges are one group for each of them.
        std::vector<int64_t> group;
        for (int64_t i = 0; i < errors; ++i)
            if (begin[i] < begin[i + 1]) group.push_back(i);
        auto from = [&](int64_t i) { return edge.begin() + begin[i]; };
        std::sort(group.begin(), group.end(), [&](int64_t i, int64_t j) {
            return std::lexicographical_compare(from(i), from(i + 1), from(j), from(j + 1));
        });
        pairs.clear();
        for (std::size_t a = 0; a < group.size();) {
            const int64_t i = group[a];
            values.clear();
            for (; a < group.size() && std::equal(from(i), from(i + 1), from(group[a]), from(group[a] + 1)); ++a)
                values.push_back(prob.data()[group[a]]);
            const double half = merged(values.data(), values.data() + values.size()) / 2;
            for (auto e = from(i); e != from(i + 1); ++e) {
                double odds = half / (1 - half);
                for (auto f = from(i); f != from(i + 1); ++f) {
                    if (f == e) continue;
                    const auto p = std::lower_bound(out_e.begin() + pair_row[*f], out_e.begin() + pair_row[*f + 1], *e);
                    const double c = pair_c[static_cast<std::size_t>(p - out_e.begin())];
                    odds = odds * (c / (1 - c));
                }
                pairs.push_back({*e, 2 * odds / (1 + odds)});
            }
        }
        std::sort(pairs.begin(), pairs.end());
        for (std::size_t a = 0; a < pairs.size();) {
            const std::size_t e = static_cast<std::size_t>(pairs[a].first);
            values.clear();
            for (; a < pairs.size() && pairs[a].first == pairs[a - values.size()].first; ++a)
                values.push_back(pairs[a].second);
            const double all = merged(values.data(), values.data() + values.size()) / 2;
            // The pairs of e are in both orders, so e has partners if its own row has entries.
            alone.push_back(pair_row[e + 1] > pair_row[e] ? all : total[e] / 2);
        }
    }
    using sdim_native::numpy_array;
    return nb::make_tuple(numpy_array(std::move(out_u)), numpy_array(std::move(out_v)),
                          numpy_array(std::move(out_mask)), numpy_array(std::move(total)),
                          numpy_array(std::move(alone)), numpy_array(std::move(out_f)),
                          numpy_array(std::move(out_e)), numpy_array(std::move(given)), left_out);
}

}  // namespace

namespace sdim_native {

void bind_correlated_match(nb::module_& m) {
    nb::class_<Graph>(m, "CorrelatedTables");
    m.def("correlated_probabilities", &probabilities, "nd"_a, "no"_a, "prob"_a.noconvert(), "error_ptr"_a.noconvert(),
          "part_ptr"_a.noconvert(), "target"_a.noconvert(), "reported"_a,
          "The edges of a split model and their probabilities (see sdim/_correlated_matching.py).");
    m.def("correlated_tables", &make_graph, "n"_a, "u"_a.noconvert(), "v"_a.noconvert(), "length"_a.noconvert(),
          "alone"_a.noconvert(), "mask"_a.noconvert(), "row"_a.noconvert(), "partner"_a.noconvert(),
          "given"_a.noconvert(),
          nb::rv_policy::take_ownership, "The graph of sdim/_correlated_matching.py for correlated_match.");
    m.def("correlated_predict", &predict, "tables"_a, "detections"_a.noconvert(), "out"_a.noconvert(),
          "The predictions of correlated_match, written into out.");
    m.def("correlated_match", &decode, "tables"_a, "detections"_a.noconvert(), "with_edges"_a, "timed"_a,
          "Both passes of sdim/_correlated_matching.py (see correlated_match.cpp).");
}

}  // namespace sdim_native
