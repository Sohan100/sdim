// Matching in two passes with correlated edges at q = 2 (shepherd/decoders/_correlated_matching.py has the rule).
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
// The answer of a pass is the correction of least length, and among several the one with the least sum of 2^edge.
// Every correction of least length uses tight pairs only, a tight way to the boundary being a pair too. An event
// with one tight option left takes it. The groups that are left are small, and all their pairings are listed. Two
// answers are told apart by an identity: the XOR of one 64-bit word per edge, or the observables where only those
// count. Events with two answers form a group of their own, since the other events have no choice, and
// Decoder::settle finds the answer of the group by further passes over its few events.
//
// If the two passes flip other observables, a search over the errors of the model decides (class Search). It is an
// A* search over sets of open detectors. The lower bound is a packing of odd sets, as in the dual of Edmonds'
// linear program, here with sets of one detector.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fork_lock.hpp"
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
constexpr int64_t kHeaviest = int64_t(1) << 30;   // the weights of the errors stay below it
constexpr int64_t kMaxEdges = int64_t(1) << 20;
constexpr int64_t kBarred = 4 * kMaxEdges;         // added to the doubled length of an edge that shall not be used
constexpr int64_t kMaxSteps = 1 << 14;            // of the list of pairings of one group

constexpr int32_t kWhole = 8;                     // a shot of at most this many events is searched as one part
constexpr int32_t kExact = 12;                    // edges of a group that is split in the cheapest way

constexpr std::size_t kFewChanges = 1 << 16;      // tables of this size stay in the cache

constexpr int32_t kNone = -1;
constexpr int32_t kBoundary = -2;

// The status of a shot.
constexpr int64_t kSolved = 0;
constexpr int64_t kNoCorrection = 1;     // no set of edges flips the events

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

// The errors of the model as sets of edges. One edge alone always has an entry, in `single`.
struct Sets {
    std::vector<int64_t> single;    // by edge
    std::vector<int64_t> row;       // the larger sets by their lowest edge
    std::vector<int64_t> begin;     // the edges of each of them, in increasing order
    std::vector<int32_t> edge;
    std::vector<int64_t> weight;
};

// The errors on two detectors, `node` and a higher one: the least weight of those on no other detector, and the part
// of Errors::others with the rest.
struct Near {
    int32_t node, weight;
    int32_t begin, end;
};

// The least weight of the errors on four detectors, or on three, where b is Errors::none. The first two are those of
// Near. An error on more has its number as a, and b is -1.
struct Other {
    int32_t a, b, weight;
    auto operator<=>(const Other&) const = default;
};

// An error seen from one of its detectors: its weight and its other nodes, filled up with Errors::none. If it has more
// than three others, the first one is -1.
struct Seen {
    int32_t weight, other[3];
};

// The errors of the model as sets of detectors. Observable o counts as detector n + o.
struct Errors {
    std::vector<int64_t> begin;     // the detectors of each error, in increasing order
    std::vector<int32_t> node;
    std::vector<int32_t> weight;
    std::vector<uint64_t> flips;
    std::vector<int64_t> row;       // the errors on each detector
    std::vector<int32_t> on;
    std::vector<Seen> seen;         // the same errors in the same order
    std::vector<int32_t> sorted;    // their weights, in increasing order for each detector
    std::vector<int64_t> beside;    // for each detector x its part of `near`
    std::vector<Near> near;
    std::vector<Other> others;
    int32_t none = 0;               // a node that is never open
    std::vector<int64_t> flipping;  // for each detector the part of `flips_on` with the errors that flip an observable
    std::vector<int32_t> flips_on;
    std::vector<int64_t> least;     // for each observable the least weight / (number of observables) of an error on it
};

struct Tables {
    int64_t n = 0, edges = 0;
    int64_t limit = 0, small_limit = 0;    // states of a search, and of one in a shot of few events
    Sets sets;
    Errors errors;
    std::vector<int32_t> u, v;             // v is n at the boundary
    std::vector<uint64_t> word, mask;
    std::vector<int64_t> start;            // the arcs of each node to other nodes
    std::vector<int64_t> wall;             // the arcs of each node to the boundary, after all others
    std::vector<Arc> arcs;                 // each node's from the shortest up. One to the boundary names its own node
    std::vector<Arc> alone;                // the same for the second pass, before any change
    std::vector<Place> place;
    std::vector<int64_t> row;              // the changes for each edge
    std::vector<Change> change;            // what the second pass changes if the row's edge fired
    std::vector<int32_t> unsure;           // the same weights if a reported edge is not taken as certain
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
                 I64In1 partner, I64In1 given, I64In1 unsure) {
    const int64_t m = static_cast<int64_t>(u.shape(0));
    const int64_t entries = static_cast<int64_t>(partner.shape(0));
    if (n < 0 || n >= (int64_t(1) << 30) || m >= kMaxEdges || static_cast<int64_t>(v.shape(0)) != m ||
        static_cast<int64_t>(length.shape(0)) != m || static_cast<int64_t>(alone.shape(0)) != m ||
        static_cast<int64_t>(mask.shape(0)) != m ||
        static_cast<int64_t>(row.shape(0)) != m + 1 || static_cast<int64_t>(given.shape(0)) != entries ||
        static_cast<int64_t>(unsure.shape(0)) != entries ||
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
            !good(unsure.data()[k]) || (given.data()[k] - length.data()[partner.data()[k]]) % kWeightStep != 0 ||
            (unsure.data()[k] - length.data()[partner.data()[k]]) % kWeightStep != 0)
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
        T.unsure.push_back(static_cast<int32_t>((unsure.data()[k] - length.data()[e]) / kWeightStep));
    }
    find_ways(T);
}

// Whether `begin` cuts `items` into sets of numbers below `end`, each in increasing order and not empty, with one
// weight per set.
bool are_sets(I64In1 begin, I64In1 items, I64In1 weight, int64_t end) {
    const int64_t sets = static_cast<int64_t>(weight.shape(0)), entries = static_cast<int64_t>(items.shape(0));
    if (static_cast<int64_t>(begin.shape(0)) != sets + 1 || begin.data()[0] != 0 || begin.data()[sets] != entries ||
        sets >= (int64_t(1) << 31))
        return false;
    for (int64_t q = 0; q < sets; ++q) {
        const int64_t from = begin.data()[q], to = begin.data()[q + 1];
        if (from >= to || to > entries || weight.data()[q] < 1 || weight.data()[q] >= kHeaviest) return false;
        for (int64_t k = from; k < to; ++k)
            if (items.data()[k] < (k == from ? 0 : items.data()[k - 1] + 1) || items.data()[k] >= end) return false;
    }
    return true;
}

// The sets have to be in the order of their edges.
void fill_sets(Tables& T, I64In1 begin, I64In1 edge, I64In1 weight) {
    if (!are_sets(begin, edge, weight, T.edges))
        throw std::invalid_argument("correlated_tables: a set of edges out of range");
    Sets& S = T.sets;
    for (const Place& p : T.place) S.single.push_back(p.alone / (2 * kWeightStep));
    S.row.assign(static_cast<std::size_t>(T.edges) + 1, 0);
    S.begin.push_back(0);
    int64_t before = 0;
    for (std::size_t q = 0; q < weight.shape(0); ++q) {
        const int64_t from = begin.data()[q], to = begin.data()[q + 1], lowest = edge.data()[from];
        if (lowest < before) throw std::invalid_argument("correlated_tables: the sets of edges are not in order");
        before = lowest;
        if (to - from == 1) {
            S.single[lowest] = weight.data()[q];
            continue;
        }
        ++S.row[lowest + 1];
        for (int64_t k = from; k < to; ++k) S.edge.push_back(static_cast<int32_t>(edge.data()[k]));
        S.begin.push_back(static_cast<int64_t>(S.edge.size()));
        S.weight.push_back(weight.data()[q]);
    }
    for (int64_t e = 0; e < T.edges; ++e) S.row[e + 1] += S.row[e];
}

void fill_errors(Tables& T, int64_t no, I64In1 begin, I64In1 node, I64In1 weight) {
    if (no < 0 || no > 64 || !are_sets(begin, node, weight, T.n + no))
        throw std::invalid_argument("correlated_tables: an error out of range");
    Errors& E = T.errors;
    E.begin.assign(begin.data(), begin.data() + begin.shape(0));
    E.node.assign(node.data(), node.data() + node.shape(0));
    E.weight.assign(weight.data(), weight.data() + weight.shape(0));
    E.flips.assign(E.weight.size(), 0);
    E.row.assign(static_cast<std::size_t>(T.n + no) + 1, 0);
    E.least.assign(static_cast<std::size_t>(no), kLongest);
    for (int32_t x : E.node) ++E.row[x + 1];
    for (int64_t x = 0; x < T.n + no; ++x) E.row[x + 1] += E.row[x];
    std::vector<int64_t> at(E.row.begin(), E.row.end());
    E.on.resize(E.node.size());
    for (std::size_t m = 0; m < E.weight.size(); ++m) {
        for (int64_t k = E.begin[m]; k < E.begin[m + 1]; ++k) {
            E.on[at[E.node[k]]++] = static_cast<int32_t>(m);
            if (E.node[k] >= T.n) E.flips[m] |= uint64_t(1) << (E.node[k] - T.n);
        }
        for (uint64_t f = E.flips[m]; f; f &= f - 1) {
            int64_t& least = E.least[std::countr_zero(f)];
            least = std::min<int64_t>(least, E.weight[m] / std::popcount(E.flips[m]));
        }
    }
    E.beside.push_back(0);
    E.flipping.push_back(0);
    E.none = static_cast<int32_t>(T.n + no);
    for (int64_t x = 0; x < T.n + no; ++x)
        for (int64_t k = E.row[x]; k < E.row[x + 1]; ++k) {
            const int32_t m = E.on[k];
            Seen seen{E.weight[m], {E.none, E.none, E.none}};
            int others = 0;
            for (int64_t j = E.begin[m]; j < E.begin[m + 1]; ++j) {
                if (E.node[j] == x) continue;
                if (others < 3) seen.other[others] = E.node[j];
                ++others;
            }
            if (others > 3) seen.other[0] = -1;
            E.seen.push_back(seen);
        }
    std::vector<std::pair<int32_t, Other>> pairs;
    for (int64_t x = 0; x < T.n; ++x) {
        pairs.clear();
        for (int64_t k = E.row[x]; k < E.row[x + 1]; ++k) {
            const int32_t m = E.on[k];
            E.sorted.push_back(E.weight[m]);
            if (E.flips[m]) E.flips_on.push_back(m);
            const int64_t from = E.begin[m], dets = E.begin[m + 1] - from - std::popcount(E.flips[m]);
            for (int64_t j = 0; E.node[from + j] < x; ++j) {
                Other other{E.none, E.none, E.weight[m]};
                if (dets > 4) {
                    other = {m, -1, E.weight[m]};
                } else {
                    for (int64_t i = 0; i < dets; ++i)
                        if (i != j && E.node[from + i] != x) (other.a == E.none ? other.a : other.b) = E.node[from + i];
                }
                pairs.push_back({E.node[from + j], other});
            }
        }
        std::sort(E.sorted.begin() + E.row[x], E.sorted.end());
        std::sort(pairs.begin(), pairs.end());
        for (std::size_t j = 0; j < pairs.size(); ++j) {
            const auto& [node, other] = pairs[j];
            const bool fresh = j == 0 || node != pairs[j - 1].first;
            const int32_t at = static_cast<int32_t>(E.others.size());
            if (fresh) E.near.push_back({node, std::numeric_limits<int32_t>::max(), at, at});
            Near& near = E.near.back();
            if (other.a == E.none && other.b == E.none) {
                near.weight = std::min(near.weight, other.weight);
            } else if (fresh || other.a != pairs[j - 1].second.a || other.b != pairs[j - 1].second.b) {
                E.others.push_back(other);
                ++near.end;
            }
        }
        E.beside.push_back(static_cast<int64_t>(E.near.size()));
        E.flipping.push_back(static_cast<int64_t>(E.flips_on.size()));
    }
    if (E.others.size() >= (std::size_t(1) << 31)) throw std::invalid_argument("correlated_tables: too many errors");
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
    std::vector<int32_t> open;     // the events that `chosen` leaves out, one group with several answers after another
    std::vector<std::size_t> open_end;    // where each group ends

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

    // Finds the answer among the tight pairs, except for the groups of events that have several.
    void choose() {
        // A pair at the distance y + y may be tight and not have met.
        for (int32_t i = 0; i < k_; ++i)
            while (vertices_[i].reach <= vertices_[i].y) read(i);
        chosen.clear();
        id = 0;
        open.clear();
        open_end.clear();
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
                if (tied(c)) {
                    open.push_back(ev_[i]);
                    if (c.to >= 0) open.push_back(ev_[c.to]);
                    open_end.push_back(open.size());
                } else {
                    chosen.push_back(c);
                    id ^= identity(c);
                }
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
            if (left_ < 0 || best_tied_) {
                for (int32_t j : group_) open.push_back(ev_[j]);
                open_end.push_back(open.size());
            } else {
                chosen.insert(chosen.end(), best_choice_.begin(), best_choice_.end());
                id ^= best_id_;
            }
            for (int32_t j : group_) taken_[j] = 1;
        }
    }

    // Takes the pairs of the matching itself as the answer, one of possibly several. Returns its length.
    int64_t any() {
        chosen.clear();
        int64_t sum = 0;
        auto take = [&](Edge at) {
            int32_t e = vertices_[at.from].links;
            while (links_[e].j != at.to) e = links_[e].next;
            chosen.push_back({at.from, at.to, e});
            sum += links_[e].dist;
        };
        if (!blossoms_.empty()) hold();
        std::vector<Item>& inner = inner_;    // blossoms, each with the event that is matched outside of it
        inner.clear();
        for (int32_t i = 0; i < k_; ++i) {
            const int32_t b = vertices_[i].top;
            const Edge at = mate_[b];
            if (at.from != i) continue;
            if (at.to < 0) {
                chosen.push_back({i, kBoundary, kNone});
                sum += vertices_[i].m1;
            } else if (at.from < at.to) {
                take(at);
            }
            if (b >= k_) inner.push_back({b, i});
        }
        while (!inner.empty()) {
            const auto [b, i] = inner.back();
            inner.pop_back();
            const Blossom B = blossoms_[b - k_];
            int32_t base = i;
            while (inside_[base] != b) base = inside_[base];
            int32_t ib = 0;
            while (child_[B.child + ib] != base) ++ib;
            if (base >= k_) inner.push_back({base, i});
            for (int32_t s = 1; s < B.children; s += 2) {
                const int32_t q = (ib + s) % B.children;
                const Edge at = ring_[B.child + q];
                take(at);
                const int32_t c = child_[B.child + q], d = child_[B.child + (q + 1) % B.children];
                if (c >= k_) inner.push_back({c, at.from});
                if (d >= k_) inner.push_back({d, at.to});
            }
        }
        return sum;
    }

    // The edges of the answer.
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
            if (ways_ == nullptr) {
                back(vertices_[c.from].last);
                out.push_back(vertices_[c.from].wall);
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
        int32_t last, wall; // the way's last node and its edge to the boundary, if the search found it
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
    std::vector<Item> inner_;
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
                v.last = r;
                v.wall = arcs_[w].edge;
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
            vertices_[i] = {0, kInf, 0, kInf, kNone, i, 0, false, kNone, kNone};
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

// The cheapest split of a set of edges into the sets of the errors, each edge covered once.
class Split {
  public:
    explicit Split(const Tables& tables) : S(tables.sets), where_(static_cast<std::size_t>(tables.edges), kNone) {}

    // The weight of the split. The edges are in increasing order. A group of more than kExact edges is split greedily.
    int64_t cost(const std::vector<int32_t>& edges) {
        const int32_t n = static_cast<int32_t>(edges.size());
        up_.resize(edges.size());
        inside_.clear();
        for (int32_t i = 0; i < n; ++i) where_[edges[i]] = up_[i] = i;
        each(edges, [&](int32_t i, int64_t q) {
            inside_.push_back({i, q});
            for (int64_t k = S.begin[q] + 1; k < S.begin[q + 1]; ++k) up_[root(where_[S.edge[k]])] = root(i);
        });
        int64_t total = 0;
        for (int32_t g = 0; g < n; ++g) {
            if (root(g) != g) continue;
            group_.clear();
            if (inside_.empty()) {
                group_.push_back(edges[g]);
            } else {
                for (int32_t i = 0; i < n; ++i)
                    if (root(i) == g) {
                        where_[edges[i]] = static_cast<int32_t>(group_.size());
                        group_.push_back(edges[i]);
                    }
            }
            total += group_.size() == 1 ? S.single[group_[0]] : group_.size() <= kExact ? exact(g) : greedy(g);
        }
        for (int32_t e : edges) where_[e] = kNone;
        return total;
    }

    // Calls join(first, other) for the edges of every error inside the set.
    template <class Join>
    void join(const std::vector<int32_t>& edges, Join join) {
        for (int32_t e : edges) where_[e] = 0;
        each(edges, [&](int32_t i, int64_t q) {
            for (int64_t k = S.begin[q] + 1; k < S.begin[q + 1]; ++k) join(edges[i], S.edge[k]);
        });
        for (int32_t e : edges) where_[e] = kNone;
    }

  private:
    const Sets& S;
    std::vector<int32_t> where_;    // the place of an edge in the set, then in its group, else kNone
    std::vector<int32_t> up_, group_;
    std::vector<std::pair<int32_t, int64_t>> inside_;    // (place of the lowest edge, error) of errors inside the set
    std::vector<int64_t> best_;
    std::vector<std::pair<uint32_t, int64_t>> choice_[kExact];
    std::vector<std::pair<int64_t, int64_t>> order_;
    std::vector<uint8_t> done_;

    template <class Do>
    void each(const std::vector<int32_t>& edges, Do act) const {
        for (std::size_t i = 0; i < edges.size(); ++i)
            for (int64_t q = S.row[edges[i]]; q < S.row[edges[i] + 1]; ++q) {
                bool in = true;
                for (int64_t k = S.begin[q]; in && k < S.begin[q + 1]; ++k) in = where_[S.edge[k]] != kNone;
                if (in) act(static_cast<int32_t>(i), q);
            }
    }
    int32_t root(int32_t i) {
        while (up_[i] != i) i = up_[i] = up_[up_[i]];
        return i;
    }
    // By dynamic programming over the subsets, always covering the lowest edge that is left.
    int64_t exact(int32_t g) {
        const std::size_t n = group_.size();
        for (std::size_t i = 0; i < n; ++i) choice_[i].assign(1, {uint32_t(1) << i, S.single[group_[i]]});
        for (const auto& [i, q] : inside_) {
            if (root(i) != g) continue;
            uint32_t set = 0;
            for (int64_t k = S.begin[q]; k < S.begin[q + 1]; ++k) set |= uint32_t(1) << where_[S.edge[k]];
            choice_[where_[S.edge[S.begin[q]]]].push_back({set, S.weight[q]});
        }
        const uint32_t all = (uint32_t(1) << n) - 1;
        best_.assign(std::size_t(all) + 1, kInf);
        best_[0] = 0;
        for (uint32_t set = 0; set < all; ++set)
            if (best_[set] < kInf)
                for (const auto& [more, w] : choice_[std::countr_one(set)])
                    if (!(set & more)) best_[set | more] = std::min(best_[set | more], best_[set] + w);
        return best_[all];
    }
    // The error that saves most against single edges first, then the one with the lower number.
    int64_t greedy(int32_t g) {
        order_.clear();
        for (const auto& [i, q] : inside_) {
            if (root(i) != g) continue;
            int64_t save = -S.weight[q];
            for (int64_t k = S.begin[q]; k < S.begin[q + 1]; ++k) save += S.single[S.edge[k]];
            if (save > 0) order_.push_back({-save, q});
        }
        std::sort(order_.begin(), order_.end());
        done_.assign(group_.size(), 0);
        int64_t total = 0;
        for (const auto& [save, q] : order_) {
            bool free = true;
            for (int64_t k = S.begin[q]; k < S.begin[q + 1]; ++k) free = free && !done_[where_[S.edge[k]]];
            if (!free) continue;
            for (int64_t k = S.begin[q]; k < S.begin[q + 1]; ++k) done_[where_[S.edge[k]]] = 1;
            total += S.weight[q];
        }
        for (std::size_t i = 0; i < group_.size(); ++i)
            if (!done_[i]) total += S.single[group_[i]];
        return total;
    }
};

// Which of two sets of observables has the cheaper set of errors that flips given detectors.
//
// A state is a set of open detectors, with the observables that its class still has to flip as detectors of their own.
// Each open detector takes a number y, so that no error has more than its weight on its open detectors. What is left
// of the weight is the slack of the error. Every completion has an error on each open detector, so it costs at least
// the sum of the y. After an error the detectors on it drop out of the sum, so the bound of the new state, with
// the weight of the error, is at least the old bound plus the slack. That prices a child before its set is made.
class Search {
  public:
    explicit Search(const Tables& tables) : E(tables.errors), n_(static_cast<int32_t>(tables.n)),
          share_(static_cast<std::size_t>(tables.errors.none) + 1, 0) {}

    int64_t cost[2] = {0, 0};    // the least cost known of each class, to be set before the call

    // Whether class 1 (observables b) is cheaper than class 0 (observables a). `cut` tells that the limit came first.
    bool second(const std::vector<int32_t>& open, uint64_t a, uint64_t b, int64_t limit, bool& cut) {
        table_.assign(1 << 10, kNone);
        states_.clear();
        nodes_.clear();
        heap_.clear();
        order_ = 0;
        cut = false;
        for (int32_t c = 0; c < 2; ++c) {
            open_ = open;
            for (uint64_t f = c ? b : a; f; f &= f - 1) open_.push_back(n_ + std::countr_zero(f));
            if (open_.empty())
                cost[c] = 0;
            else if (enter(0, c))
                expand(0, 0, c);
        }
        for (int64_t read = 0; !heap_.empty();) {
            const Child x = heap_.front();
            if (!matters(x.bound, x.c)) break;
            std::pop_heap(heap_.begin(), heap_.end(), later);
            heap_.pop_back();
            const State& from = states_[x.from];
            open_.clear();
            std::set_symmetric_difference(nodes_.begin() + from.begin, nodes_.begin() + from.begin + from.size,
                                          E.node.begin() + E.begin[x.error], E.node.begin() + E.begin[x.error + 1],
                                          std::back_inserter(open_));
            if (!enter(x.sum, x.c)) continue;
            if (read++ == limit) {
                cut = true;
                break;
            }
            expand(x.bound, x.sum, x.c);
        }
        return cost[1] < cost[0];
    }

  private:
    struct State {
        int64_t sum, begin;     // its cost so far and its part of nodes_
        uint64_t hash;
        int32_t size, c;        // c is the class
    };
    struct Child {
        int64_t bound, sum;
        uint32_t order;
        int32_t from, error, c;
    };
    static bool later(const Child& x, const Child& y) {
        if (x.bound != y.bound) return x.bound > y.bound;
        if (x.c != y.c) return x.c > y.c;
        return x.order > y.order;
    }

    const Errors& E;
    const int32_t n_;
    std::vector<int32_t> open_, nodes_, table_;
    std::vector<int32_t> share_;    // the number of each open detector and observable, 0 for all others
    std::vector<int64_t> count_;
    std::vector<State> states_;
    std::vector<Child> heap_;
    uint32_t order_ = 0;
    int32_t self_ = 0;

    // Whether a set of errors of class c with this cost would change the result. Class 0 wins on equality.
    bool matters(int64_t sum, int32_t c) const {
        const int64_t best = std::min(cost[0], cost[1]);
        return sum < best || (sum == best && c == 0 && cost[0] > best);
    }

    // Notes the state open_. False if it was there before at no higher cost. Both classes share the states, since what
    // follows costs the same.
    bool enter(int64_t sum, int32_t c) {
        uint64_t hash = open_.size();
        for (int32_t x : open_) hash = edge_word(hash ^ static_cast<uint64_t>(x));
        std::size_t t = hash & (table_.size() - 1);
        for (; table_[t] != kNone; t = (t + 1) & (table_.size() - 1)) {
            State& y = states_[table_[t]];
            if (y.hash != hash || y.size != static_cast<int32_t>(open_.size()) ||
                !std::equal(open_.begin(), open_.end(), nodes_.begin() + y.begin))
                continue;
            if (y.sum < sum || (y.sum == sum && y.c <= c)) return false;
            y.sum = sum;
            y.c = c;
            self_ = table_[t];
            return true;
        }
        self_ = table_[t] = static_cast<int32_t>(states_.size());
        states_.push_back({sum, static_cast<int64_t>(nodes_.size()), hash, static_cast<int32_t>(open_.size()), c});
        nodes_.insert(nodes_.end(), open_.begin(), open_.end());
        if (2 * states_.size() > table_.size()) {
            table_.assign(2 * table_.size(), kNone);
            for (std::size_t j = 0; j < states_.size(); ++j) {
                std::size_t u = states_[j].hash & (table_.size() - 1);
                while (table_[u] != kNone) u = (u + 1) & (table_.size() - 1);
                table_[u] = static_cast<int32_t>(j);
            }
        }
        return true;
    }

    // What the open detectors and observables have left of the weight of an error.
    int64_t slack(int32_t m) const {
        int64_t x = E.weight[m];
        for (int64_t k = E.begin[m]; k < E.begin[m + 1]; ++k) x -= share_[E.node[k]];
        return x;
    }

    // The same for the error at the place k of Errors::on, `own` the number of the detector there.
    int64_t slack_at(int64_t k, int32_t own) const {
        const Seen& e = E.seen[k];
        if (e.other[0] < 0) return slack(E.on[k]);
        return int64_t(e.weight) - own - share_[e.other[0]] - share_[e.other[1]] - share_[e.other[2]];
    }

    void expand(int64_t bound, int64_t sum, int32_t c) {
        const int64_t least = sum + take(sum, c);
        if (matters(least, c)) branch(std::max(bound, least), least, sum, c);
        for (int32_t x : open_) share_[x] = 0;
    }

    // Gives the open detectors and then the observables their numbers in order, each as much as its errors have left.
    // Returns the sum. It stops where the state no longer matters.
    int64_t take(int64_t sum, int32_t c) {
        int64_t all = 0;
        for (int32_t x : open_) {
            if (x < n_) {
                if (E.row[x] == E.row[x + 1]) return kInf / 2;    // nothing flips this detector
                int32_t y = E.sorted[E.row[x]];
                // Only errors on an open detector before this one can have less left than their weight.
                for (int64_t k = E.beside[x]; k < E.beside[x + 1]; ++k) {
                    const Near& near = E.near[k];
                    const int32_t before = share_[near.node];
                    if (before == 0) continue;
                    y = std::min(y, near.weight - before);
                    for (int32_t j = near.begin; j < near.end; ++j) {
                        const Other& other = E.others[j];
                        y = std::min(y, other.b < 0 ? static_cast<int32_t>(slack(other.a))
                                                    : other.weight - before - share_[other.a] - share_[other.b]);
                    }
                }
                share_[x] = y;
                all += y;
                if (!matters(sum + all, c)) return all;
            } else {
                const int32_t o = x - n_;
                int64_t y = E.least[o];
                for (int32_t z : open_) {
                    if (z >= n_) break;
                    for (int64_t k = E.flipping[z]; k < E.flipping[z + 1]; ++k)
                        if (E.flips[E.flips_on[k]] >> o & 1) y = std::min(y, slack(E.flips_on[k]));
                }
                if (y >= kHeaviest) return kInf / 2;    // nothing flips this observable
                share_[x] = static_cast<int32_t>(y);
                all += y;
            }
        }
        return all;
    }

    // Puts the children by the open detector that has the fewest of them into the heap, the lowest one of several.
    // Without an open detector it is the first observable.
    void branch(int64_t bound, int64_t least, int64_t sum, int32_t c) {
        // A child matters if the slack of its error is below `room`.
        const int64_t best = std::min(cost[0], cost[1]);
        const int64_t room = best - least + (c == 0 && cost[0] > best);
        // For each detector the errors whose weight without its number is below `room`. All of them are children.
        count_.clear();
        for (int32_t x : open_) {
            if (x >= n_) break;
            const auto from = E.sorted.begin() + E.row[x], to = E.sorted.begin() + E.row[x + 1];
            count_.push_back(std::lower_bound(from, to, room + share_[x]) - from);
        }
        std::size_t pick = 0;
        if (!count_.empty()) {
            int64_t fewest = kInf;
            auto look = [&](std::size_t i) {
                const int32_t x = open_[i];
                const int32_t own = share_[x];
                int64_t count = 0;
                for (int64_t k = E.row[x], end = E.row[x + 1]; k < end && count <= fewest;)
                    for (const int64_t stop = std::min(k + 8, end); k < stop; ++k) count += slack_at(k, own) < room;
                if (count < fewest || (count == fewest && i < pick)) {
                    fewest = count;
                    pick = i;
                }
            };
            const std::size_t first = static_cast<std::size_t>(std::min_element(count_.begin(), count_.end()) -
                                                               count_.begin());
            look(first);
            for (std::size_t i = 0; i < count_.size(); ++i)
                if (i != first && (count_[i] < fewest || (count_[i] == fewest && i < pick))) look(i);
        }
        const int32_t node = open_[pick], own = share_[node];
        for (int64_t k = E.row[node], end = E.row[node + 1]; k < end; ++k) {
            // A finished set can have lowered the costs since `room`.
            const int64_t child = std::max(bound, least + slack_at(k, own));
            if (!matters(child, c)) continue;
            const int32_t m = E.on[k];
            const int64_t total = sum + E.weight[m];
            if (std::equal(open_.begin(), open_.end(), E.node.begin() + E.begin[m], E.node.begin() + E.begin[m + 1])) {
                cost[c] = std::min(cost[c], total);
                continue;
            }
            heap_.push_back({child, total, order_++, self_, m, c});
            std::push_heap(heap_.begin(), heap_.end(), later);
        }
    }
};

// Both passes for one shot after another.
class Decoder {
  public:
    explicit Decoder(const Tables& tables)
        : T(tables), pass_(tables), arcs_(tables.alone), mixed_(static_cast<std::size_t>(tables.n) + 1, 0),
          sorted_(static_cast<std::size_t>(tables.n) + 1, 0),
          length_(static_cast<std::size_t>(tables.edges), kUnchanged), split_(tables), search_(tables),
          label_(static_cast<std::size_t>(tables.edges + tables.n), kNone) {}

    std::vector<int32_t> fired;    // the edges of the first pass
    // Seconds: pass 1, its check, changed lengths, later passes, their checks, searches, groups with several answers.
    double spent[7] = {};
    int64_t extra = 0;             // passes over groups with several answers in the last shot
    int64_t way = 0;               // how the last shot was decided, kAgree, kSearched or kCut

    static constexpr int64_t kAgree = 0, kSearched = 1, kCut = 2;

    int64_t decode(int32_t k, const int32_t* ev, uint64_t& mask, bool timed) {
        double t = timed ? seconds() : 0;
        auto lap = [&](int part) {
            if (!timed) return;
            const double now = seconds();
            spent[part] += now - t;
            t = now;
        };
        // One later pass. `ids` tells its answers apart. It adds the edges of its answer to `edges` if there is a place
        // for them, and returns the observables that `ids` gives otherwise.
        auto again = [&](bool unsure, const uint64_t* ids, std::vector<int32_t>* edges) {
            change(unsure);
            lap(2);
            const bool found = pass_.match(k, ev, arcs_.data(), mixed_.data(), nullptr, ids) == kSolved;
            lap(3);
            if (found) pass_.choose();
            if (found && edges != nullptr) pass_.edges(*edges);
            pass_.clear();
            uint64_t out = found ? pass_.id : 0;
            lap(4);
            if (found && !pass_.open.empty()) {
                settled_.clear();
                settle(arcs_.data(), mixed_.data(), settled_);
                if (edges != nullptr) edges->insert(edges->end(), settled_.begin(), settled_.end());
                out ^= flips(settled_);
                lap(6);
            }
            restore();
            lap(2);
            return out;
        };
        mask = 0;
        way = kAgree;
        extra = 0;
        fired.clear();
        if (k == 0) return kSolved;
        const int64_t status = pass_.match(k, ev, T.arcs.data(), sorted_.data(), T.ways.data(), T.word.data());
        lap(0);
        if (status == kSolved) pass_.choose();
        if (status == kSolved) pass_.edges(fired);
        pass_.clear();
        lap(1);
        if (status != kSolved) return status;
        if (!pass_.open.empty()) {
            if (first_arcs_.empty()) first_arcs_ = T.arcs;
            settle(first_arcs_.data(), sorted_.data(), fired);
            lap(6);
        }
        // Both passes have the same edges, so the later ones find a correction too.
        again(false, T.word.data(), &second_);
        mask = flips(fired);
        if (flips(second_) == mask) return kSolved;
        way = search(k <= kWhole, mask) ? kSearched : kCut;
        lap(5);
        if (way == kCut) mask = again(true, T.mask.data(), nullptr);
        return kSolved;
    }

  private:
    const Tables& T;
    Pass pass_;
    static constexpr int64_t kUnchanged = -kInf;

    std::vector<Arc> arcs_;          // T.alone, except between change and restore
    std::vector<uint8_t> mixed_;     // the nodes next to a changed edge
    std::vector<uint8_t> sorted_;    // no node, for the first pass, except in `settle`
    std::vector<Arc> first_arcs_;    // a copy of T.arcs for `settle`, made when it is needed
    std::vector<int64_t> length_;    // of the edges changed so far, else kUnchanged
    std::vector<int32_t> changed_;
    std::vector<int32_t> second_;    // the edges of the second pass
    Split split_;
    Search search_;
    std::vector<int32_t> label_;     // of the edges and detectors of both answers, for their parts
    std::vector<int32_t> used_, one_, two_, open_;
    struct Barred {
        int64_t arc, length;
        int32_t node;       // whose mark in `mixed` this arc changes, or kNone
        uint8_t mixed;
    };
    std::vector<Barred> barred_;
    std::vector<int32_t> events_, group_, answer_, trial_, above_, settled_;
    std::vector<std::size_t> group_end_;

    // Makes an edge longer.
    void bar(Arc* arcs, uint8_t* mixed, int32_t e, int64_t by = kBarred) {
        const bool wall = T.v[e] == T.n;
        for (int32_t x : {T.u[e], T.v[e]}) {
            if (x == T.n) break;
            int64_t a = wall ? T.wall[x] : T.start[x];
            while (arcs[a].edge != e) ++a;
            barred_.push_back({a, arcs[a].length, wall ? kNone : x, mixed[x]});
            arcs[a].length += by;
            if (!wall) mixed[x] = 1;
        }
    }

    // Takes back what `bar` did since barred_ had this size.
    void unbar(Arc* arcs, uint8_t* mixed, std::size_t size) {
        for (; barred_.size() > size; barred_.pop_back()) {
            const Barred& b = barred_.back();
            arcs[b.arc].length = b.length;
            if (b.node != kNone) mixed[b.node] = b.mixed;
        }
    }

    // One answer of least length for the group, from its highest edge down, and its length.
    int64_t one_answer(const Arc* arcs, const uint8_t* mixed, std::vector<int32_t>& out) {
        ++extra;
        pass_.match(static_cast<int32_t>(group_.size()), group_.data(), arcs, mixed, nullptr, T.word.data());
        const int64_t length = pass_.any();
        pass_.edges(out);
        pass_.clear();
        std::sort(out.begin(), out.end(), std::greater<int32_t>());
        return length;
    }

    // Whether no other answer has the length of answer_. If each edge of answer_ gets longer by 2, any other answer of
    // that length gets less longer. False says nothing.
    bool alone(Arc* arcs, uint8_t* mixed, int64_t length) {
        const std::size_t before = barred_.size();
        for (int32_t e : answer_) bar(arcs, mixed, e, 2);
        const int64_t longer = one_answer(arcs, mixed, trial_);
        unbar(arcs, mixed, before);
        return longer == length + 2 * static_cast<int64_t>(answer_.size());
    }

    // Adds to `out` the answers of the groups that the last pass left open, of all those of least length the one with
    // the least sum of 2^edge. So from the highest edge down each edge is barred if an answer without it is left.
    // A barred edge only gets longer, so an answer has the least length if and only if it does without all of them.
    void settle(Arc* arcs, uint8_t* mixed, std::vector<int32_t>& out) {
        events_ = pass_.open;
        group_end_ = pass_.open_end;
        std::size_t from = 0;
        for (std::size_t end : group_end_) {
            group_.assign(events_.begin() + static_cast<std::ptrdiff_t>(from),
                          events_.begin() + static_cast<std::ptrdiff_t>(end));
            from = end;
            const int64_t length = one_answer(arcs, mixed, answer_);
            // The first `at` edges are in every answer that is left.
            bool done = alone(arcs, mixed, length);
            for (std::size_t at = 0; !done && at < answer_.size();) {
                const int32_t e = answer_[at];
                const std::size_t before = barred_.size();
                bar(arcs, mixed, e);
                while (true) {
                    if (one_answer(arcs, mixed, trial_) != length) {
                        // Every answer has e. The edges above it that were barred since stay barred, as the present
                        // answer does without them.
                        const std::size_t arcs_of_e = T.v[e] == T.n ? 1 : 2;
                        above_.clear();
                        for (std::size_t b = before + arcs_of_e; b < barred_.size(); ++b)
                            if (above_.empty() || above_.back() != arcs[barred_[b].arc].edge)
                                above_.push_back(arcs[barred_[b].arc].edge);
                        unbar(arcs, mixed, before);
                        for (int32_t f : above_) bar(arcs, mixed, f);
                        ++at;
                        break;
                    }
                    bool higher = false;
                    for (std::size_t i = 0, kept = 0; i < trial_.size() && trial_[i] > e; ++i) {
                        if (kept < at && trial_[i] == answer_[kept]) {
                            ++kept;
                        } else {
                            bar(arcs, mixed, trial_[i]);
                            higher = true;
                        }
                    }
                    if (higher) continue;
                    answer_.swap(trial_);
                    done = alone(arcs, mixed, length);
                    break;
                }
            }
            unbar(arcs, mixed, 0);
            out.insert(out.end(), answer_.begin(), answer_.end());
        }
    }

    uint64_t flips(const std::vector<int32_t>& edges) const {
        uint64_t out = 0;
        for (int32_t e : edges) out ^= T.mask[e];
        return out;
    }

    int32_t root(int32_t x) {
        while (label_[x] != x) x = label_[x] = label_[label_[x]];
        return x;
    }
    void join(int32_t x, int32_t y) {
        x = root(x);
        y = root(y);
        if (x != y) label_[std::max(x, y)] = std::min(x, y);
    }

    // Settles the parts of the shot where the two answers flip other observables. `mask` starts as that of the first
    // answer. False if the limit cut a search off.
    bool search(bool whole, uint64_t& mask) {
        std::sort(fired.begin(), fired.end());
        std::sort(second_.begin(), second_.end());
        used_.clear();
        auto add = [&](int32_t x) {
            if (label_[x] != kNone) return;
            label_[x] = x;
            used_.push_back(x);
        };
        const int32_t base = static_cast<int32_t>(T.edges);
        for (const auto* edges : {&fired, &second_}) {
            for (int32_t e : *edges) {
                add(e);
                for (int32_t x : {T.u[e], T.v[e]}) {
                    if (x == T.n) continue;
                    add(base + x);
                    join(e, base + x);
                }
            }
            split_.join(*edges, [&](int32_t e, int32_t f) { join(e, f); });
        }
        if (whole)
            for (int32_t x : used_) join(x, used_[0]);
        std::sort(used_.begin(), used_.end());
        bool done = true;
        for (std::size_t i = 0; done && i < used_.size(); ++i) {
            const int32_t part = used_[i];
            if (root(part) != part) continue;
            auto pick = [&](const std::vector<int32_t>& from, std::vector<int32_t>& to) {
                to.clear();
                for (int32_t e : from)
                    if (root(e) == part) to.push_back(e);
            };
            pick(fired, one_);
            pick(second_, two_);
            const uint64_t a = flips(one_), b = flips(two_);
            if (a == b) continue;
            // The detectors on an odd number of edges.
            open_.clear();
            for (int32_t e : one_)
                for (int32_t x : {T.u[e], T.v[e]})
                    if (x < T.n) open_.push_back(x);
            std::sort(open_.begin(), open_.end());
            std::size_t kept = 0;
            for (int32_t x : open_) {
                if (kept && open_[kept - 1] == x)
                    --kept;
                else
                    open_[kept++] = x;
            }
            open_.resize(kept);
            search_.cost[0] = split_.cost(one_);
            search_.cost[1] = split_.cost(two_);
            bool cut = false;
            if (search_.second(open_, a, b, whole ? T.small_limit : T.limit, cut)) mask ^= a ^ b;
            done = !cut;
        }
        for (int32_t x : used_) label_[x] = kNone;
        return done;
    }

    void set(const Place& p, int64_t length, uint8_t mixed) {
        Arc &a = arcs_[p.at], &b = arcs_[p.back];
        a.length = b.length = length;
        mixed_[a.node] = mixed_[b.node] = mixed;
    }

    // The lengths of a later pass.
    void change(bool unsure) {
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
                length_[c.edge] += 2 * kWeightStep * (unsure ? T.unsure[q] : c.weight);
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
    sdim_native::ForkLock lock;
    std::vector<std::unique_ptr<Decoder>> spare;

    std::unique_ptr<Decoder> borrow() {
        {
            std::lock_guard<sdim_native::ForkLock> guard(lock);
            if (!spare.empty()) {
                auto out = std::move(spare.back());
                spare.pop_back();
                return out;
            }
        }
        return std::make_unique<Decoder>(tables);
    }
    void give_back(std::unique_ptr<Decoder> decoder) {
        std::lock_guard<sdim_native::ForkLock> guard(lock);
        if (spare.size() < 4) spare.push_back(std::move(decoder));
    }
};

Graph* make_graph(int64_t n, I64In1 u, I64In1 v, I64In1 length, I64In1 alone, U64In1 mask, I64In1 row,
                  I64In1 partner, I64In1 given, I64In1 unsure, I64In1 set_begin, I64In1 set_edge, I64In1 set_weight,
                  int64_t no, I64In1 error_begin, I64In1 error_node, I64In1 error_weight, int64_t limit,
                  int64_t small_limit) {
    if (limit < 0 || small_limit < 0) throw std::invalid_argument("correlated_tables: a limit below 0");
    auto out = std::make_unique<Graph>();
    fill_tables(out->tables, n, u, v, length, alone, mask, row, partner, given, unsure);
    fill_sets(out->tables, set_begin, set_edge, set_weight);
    fill_errors(out->tables, no, error_begin, error_node, error_weight);
    out->tables.limit = limit;
    out->tables.small_limit = small_limit;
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

// Writes the predictions of the rows of `detections` into `out`. Returns how many shots a search left to a third pass
// and how many have no correction.
std::pair<int64_t, int64_t> predict(Graph& graph, U8In2 detections, U8Out2 out) {
    const Tables& T = graph.tables;
    const int64_t shots = static_cast<int64_t>(detections.shape(0)), no = static_cast<int64_t>(out.shape(1));
    if (static_cast<int64_t>(detections.shape(1)) != T.n || static_cast<int64_t>(out.shape(0)) != shots || no > 64)
        throw std::invalid_argument("correlated_predict: arrays of the wrong shape");
    int64_t cut = 0, none = 0;
    nb::gil_scoped_release release;
    std::unique_ptr<Decoder> decoder = graph.borrow();
    std::vector<int32_t> ev;
    for (int64_t s = 0; s < shots; ++s) {
        read_events(T, detections.data() + s * T.n, ev);
        uint64_t mask = 0;
        none += decoder->decode(static_cast<int32_t>(ev.size()), ev.data(), mask, false) != kSolved;
        cut += decoder->way == Decoder::kCut;
        for (int64_t o = 0; o < no; ++o) out.data()[s * no + o] = static_cast<uint8_t>((mask >> o) & 1u);
    }
    graph.give_back(std::move(decoder));
    return {cut, none};
}

// Decodes the rows of `detections` (bytes, 0 or not). Returns (observables as one word per shot,
// status per shot, start of each shot's edges, edges of the first pass, seconds per part, how each shot was
// decided, passes of `settle` per shot). The edges are left out without `with_edges`, and the seconds are 0
// without `timed`.
nb::tuple decode(Graph& graph, U8In2 detections, bool with_edges, bool timed) {
    const int64_t shots = static_cast<int64_t>(detections.shape(0));
    const Tables& tables = graph.tables;
    const int64_t n = tables.n;
    if (static_cast<int64_t>(detections.shape(1)) != n)
        throw std::invalid_argument("correlated_match: detections of the wrong shape");
    std::vector<uint64_t> masks(static_cast<std::size_t>(shots));
    std::vector<int64_t> status(static_cast<std::size_t>(shots)), way(status), extra(status), ptr{0}, edges;
    std::vector<double> spent;
    {
        nb::gil_scoped_release release;
        // A decoder that a failed allocation interrupted is not given back.
        std::unique_ptr<Decoder> borrowed = graph.borrow();
        Decoder& decoder = *borrowed;
        std::fill_n(decoder.spent, 7, 0.0);
        std::vector<int32_t> ev;
        for (int64_t s = 0; s < shots; ++s) {
            read_events(tables, detections.data() + s * n, ev);
            uint64_t mask = 0;
            status[s] = decoder.decode(static_cast<int32_t>(ev.size()), ev.data(), mask, timed);
            masks[s] = mask;
            way[s] = decoder.way;
            extra[s] = decoder.extra;
            if (!with_edges) continue;
            if (status[s] == kSolved) {
                std::sort(decoder.fired.begin(), decoder.fired.end());
                edges.insert(edges.end(), decoder.fired.begin(), decoder.fired.end());
            }
            ptr.push_back(static_cast<int64_t>(edges.size()));
        }
        spent.assign(decoder.spent, decoder.spent + 7);
        graph.give_back(std::move(borrowed));
    }
    return nb::make_tuple(sdim_native::numpy_array(std::move(masks)), sdim_native::numpy_array(std::move(status)),
                          sdim_native::numpy_array(std::move(ptr)), sdim_native::numpy_array(std::move(edges)),
                          sdim_native::numpy_array(std::move(spent)), sdim_native::numpy_array(std::move(way)),
                          sdim_native::numpy_array(std::move(extra)));
}

// The probabilities of the graph, from the arrays of a `SplitModel` at q = 2: the numbered edges, the merged
// probability of each, P(e | none), and for each ordered pair (f, e) of edges in one error P(e | f) and
// P(e | not f). Then the errors with the same edges merged, in the order of the edges, and the errors with the same
// detectors and observables merged, in the order of these from the highest down.
// Every floating-point step is that of `_probabilities` in shepherd/decoders/_correlated_matching.py, in its order.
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

nb::tuple probabilities(int64_t nd, int64_t no, F64In1 prob, I64In1 error_ptr, I64In1 part_ptr, I64In1 target) {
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
    if (nd < 0 || nd >= (int64_t(1) << 30) || no < 0 || no > 64 || parts < 0 || !rises(error_ptr, errors, parts) ||
        !rises(part_ptr, parts, entries))
        throw std::invalid_argument("correlated_probabilities: arrays of the wrong shape");
    for (int64_t k = 0; k < entries; ++k)
        if (target.data()[k] < 0 || target.data()[k] >= nd + no)
            throw std::invalid_argument("correlated_probabilities: a target out of range");
    std::vector<int64_t> out_u, out_v, out_f, out_e;
    std::vector<uint64_t> out_mask;
    std::vector<double> total, given, other, alone, pair_a, pair_c;    // the a and c of each pair
    std::vector<int64_t> set_begin{0}, set_edge, error_begin{0}, error_node;
    std::vector<double> set_prob, error_prob;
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
        std::vector<int64_t> pair_row{0}, on_f;
        for (std::size_t f = 0; f < m; ++f) {
            pairs.clear();
            for (int64_t k = row[f]; k < row[f + 1]; ++k)
                for (int64_t j = begin[which[k]]; j < begin[which[k] + 1]; ++j)
                    if (edge[j] != static_cast<int64_t>(f)) pairs.push_back({edge[j], prob.data()[which[k]]});
            std::sort(pairs.begin(), pairs.end());
            on_f.assign(which.begin() + row[f], which.begin() + row[f + 1]);
            std::sort(on_f.begin(), on_f.end(),
                      [&](int64_t i, int64_t j) { return prob.data()[i] < prob.data()[j]; });
            for (std::size_t a = 0; a < pairs.size();) {
                const int64_t e = pairs[a].first;
                values.clear();
                for (; a < pairs.size() && pairs[a].first == e; ++a) values.push_back(pairs[a].second);
                pair_a.push_back(merged(values.data(), values.data() + values.size()) / 2);
                // The errors on f without e, from the least probability up. Taking `both` out of total[f] instead
                // would lose them near 1/2.
                double c = 0.0;
                for (int64_t i : on_f)
                    if (std::find(edge.begin() + begin[i], edge.begin() + begin[i + 1], e) ==
                        edge.begin() + begin[i + 1])
                        c = c + prob.data()[i] - c * prob.data()[i];
                pair_c.push_back(c / 2);
                out_f.push_back(static_cast<int64_t>(f));
                out_e.push_back(e);
            }
            pair_row.push_back(static_cast<int64_t>(out_e.size()));
        }
        // The entry of the pair (f, e).
        auto pair = [&](int64_t f, int64_t e) {
            const auto first = out_e.begin();
            return static_cast<std::size_t>(
                std::lower_bound(first + pair_row[f], first + pair_row[f + 1], e) - first);
        };
        for (std::size_t k = 0; k < out_e.size(); ++k) {
            const int64_t f = out_f[k];
            const double pa = pair_a[k], pb = pair_c[pair(out_e[k], f)], pc = pair_c[k];
            given.push_back((pa * (1 - pb) * (1 - pc) + (1 - pa) * pb * pc) / (total[f] / 2));
            other.push_back(((1 - pa) * pb * (1 - pc) + pa * (1 - pb) * pc) / (1 - total[f] / 2));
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
            set_edge.insert(set_edge.end(), from(i), from(i + 1));
            set_begin.push_back(static_cast<int64_t>(set_edge.size()));
            set_prob.push_back(half);
            for (auto e = from(i); e != from(i + 1); ++e) {
                double odds = half / (1 - half);
                for (auto f = from(i); f != from(i + 1); ++f) {
                    if (f == e) continue;
                    const double c = pair_c[pair(*f, *e)];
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
        // What each error flips, from the highest down. An error that flips no detector is left out.
        std::vector<int64_t> flip, flip_begin{0};
        group.clear();
        for (int64_t i = 0; i < errors; ++i) {
            const std::size_t first = flip.size();
            if (prob.data()[i] > 0.0)
                flip.insert(flip.end(), target.data() + part_ptr.data()[error_ptr.data()[i]],
                            target.data() + part_ptr.data()[error_ptr.data()[i + 1]]);
            std::sort(flip.begin() + static_cast<std::ptrdiff_t>(first), flip.end(), std::greater<int64_t>{});
            std::size_t kept = first;
            for (std::size_t k = first; k < flip.size(); ++k) {
                if (kept > first && flip[kept - 1] == flip[k])
                    --kept;
                else
                    flip[kept++] = flip[k];
            }
            flip.resize(kept);
            flip_begin.push_back(static_cast<int64_t>(kept));
            if (kept > first && flip.back() < nd) group.push_back(i);
        }
        auto down = [&](int64_t i) { return flip.begin() + flip_begin[i]; };
        std::sort(group.begin(), group.end(), [&](int64_t i, int64_t j) {
            return std::lexicographical_compare(down(i), down(i + 1), down(j), down(j + 1));
        });
        for (std::size_t a = 0; a < group.size();) {
            const int64_t i = group[a];
            values.clear();
            for (; a < group.size() && std::equal(down(i), down(i + 1), down(group[a]), down(group[a] + 1)); ++a)
                values.push_back(prob.data()[group[a]]);
            error_node.insert(error_node.end(), std::make_reverse_iterator(down(i + 1)),
                              std::make_reverse_iterator(down(i)));
            error_begin.push_back(static_cast<int64_t>(error_node.size()));
            error_prob.push_back(merged(values.data(), values.data() + values.size()) / 2);
        }
    }
    using sdim_native::numpy_array;
    return nb::make_tuple(numpy_array(std::move(out_u)), numpy_array(std::move(out_v)),
                          numpy_array(std::move(out_mask)), numpy_array(std::move(total)),
                          numpy_array(std::move(alone)), numpy_array(std::move(out_f)),
                          numpy_array(std::move(out_e)), numpy_array(std::move(given)), numpy_array(std::move(other)),
                          numpy_array(std::move(set_begin)), numpy_array(std::move(set_edge)),
                          numpy_array(std::move(set_prob)), numpy_array(std::move(error_begin)),
                          numpy_array(std::move(error_node)), numpy_array(std::move(error_prob)), left_out);
}

}  // namespace

namespace sdim_native {

void bind_correlated_match(nb::module_& m) {
    nb::class_<Graph>(m, "CorrelatedTables");
    m.def("correlated_probabilities", &probabilities, "nd"_a, "no"_a, "prob"_a.noconvert(), "error_ptr"_a.noconvert(),
          "part_ptr"_a.noconvert(), "target"_a.noconvert(),
          "The edges of a split model and their probabilities (see shepherd/decoders/_correlated_matching.py).");
    m.def("correlated_tables", &make_graph, "n"_a, "u"_a.noconvert(), "v"_a.noconvert(), "length"_a.noconvert(),
          "alone"_a.noconvert(), "mask"_a.noconvert(), "row"_a.noconvert(), "partner"_a.noconvert(),
          "given"_a.noconvert(), "unsure"_a.noconvert(), "set_begin"_a.noconvert(), "set_edge"_a.noconvert(),
          "set_weight"_a.noconvert(), "no"_a, "error_begin"_a.noconvert(), "error_node"_a.noconvert(),
          "error_weight"_a.noconvert(), "limit"_a, "small_limit"_a,
          nb::rv_policy::take_ownership,
          "The graph of shepherd/decoders/_correlated_matching.py for correlated_match.");
    m.def("correlated_predict", &predict, "tables"_a, "detections"_a.noconvert(), "out"_a.noconvert(),
          "The predictions of correlated_match, written into out.");
    m.def("correlated_match", &decode, "tables"_a, "detections"_a.noconvert(), "with_edges"_a, "timed"_a,
          "The rule of shepherd/decoders/_correlated_matching.py (see correlated_match.cpp).");
}

}  // namespace sdim_native
