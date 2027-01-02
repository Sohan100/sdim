// Exact minimum-weight matching of a shot's fired detectors at q = 2: the tables of a graph
// (`MatchTables`) and the solver that reads them (`Matcher`), without Python. decode_match.cpp makes
// the tables and decodes shots with it.
//
// `Matcher::solve` solves one linear program per shot, by the primal-dual method of Edmonds: each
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

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "fork_lock.hpp"

namespace sdim_native::matching {

constexpr int64_t kInf = int64_t(1) << 50;       // `_certify._INF`
constexpr int64_t kFar = int64_t(1) << 40;       // no sum of a shot's lengths below it overflows
constexpr int64_t kFarthest = (int64_t(1) << 31) - 2;  // the longest distance of a list, whose double fits an Entry
constexpr int64_t kMaxEvents = int64_t(1) << 20;  // the most events of a shot that is tried
constexpr std::size_t kLongest = std::size_t(1) << 22;    // the most entries of the longer lists

// Why a shot is left to PyMatching (`weights` of decode_match).
constexpr int64_t kNoPartner = -1;    // an event without a boundary or a partner, or a search too long
constexpr int64_t kPastLists = -2;    // a dual that reaches past the longest lists
constexpr int64_t kAmbiguous = -3;    // tight edges whose observables do not agree
constexpr int64_t kTooLarge = -4;     // too many events, or tables that cannot be used
constexpr int64_t kPastClock = -5;    // a dual so long that PyMatching's 32-bit times may run over

// With no dual as long as this, `Guard` of shepherd's _clock.py finds that PyMatching returns, on a graph
// with n nodes. The guard adds an edge of the length limit = max(2^24 - 1 - n, 2^23 - 1) from each node to the
// boundary, on weights over 2^7 in PyMatching's integers (2^8 in the units here), and looks for one in the
// matching. Take a matching with k > 0 of these edges. The duals are feasible, so its other edges weigh at
// least the least weight without such edges less k times the largest dual. Rounding moves an edge by at most
// one step, and a matching has fewer than n edges, so with a largest dual below limit - 2 n steps it is
// heavier than the matching without them. A shot of a smaller least weight has such duals too.
//
// The guard decides about every other shot, and it takes rounded weights for some. So a shot gets the same
// answer from any tables, before and after they are made.
constexpr int64_t clock_bound(int64_t n) {
    constexpr int64_t longest = (int64_t(1) << 24) - 1;
    return std::max<int64_t>(0, std::max(longest - n, longest / 2) - 2 * n) << 8;
}

struct Entry {
    uint32_t node : 31;   // usable tables have fewer than 2**31 nodes
    uint32_t tied : 1;    // shortest paths differ on at least one observable
    uint32_t dist;     // twice the distance
};

struct Node {
    int64_t m1;        // twice the distance to the boundary
    int64_t reach;     // twice the search radius, prior to filtering by boundary distances
    uint64_t label;    // the observables of a shortest path to the boundary
    mutable uint64_t p;    // with a coboundary: a path from x to y moves p(x) ^ p(y)
    int64_t begin;     // the node's part of `near`
    int32_t size;
    bool tie;          // paths of length m1 may differ in their observables
};

struct Arc {
    int32_t node;
    uint32_t dist;     // twice the weight
    uint64_t mask;
};

// Arrays that stay where they are while more are added.
template <typename T>
struct Blocks {
    static constexpr std::size_t kBlock = std::size_t(1) << 14;
    std::vector<std::unique_ptr<T[]>> blocks;
    std::vector<std::size_t> sizes;
    std::size_t block = 0, used = 0;    // the block that is filled, and how much of it

    // Room for n values.
    T* add(std::size_t n) {
        while (block < blocks.size() && sizes[block] - used < n) {
            ++block;
            used = 0;
        }
        if (block == blocks.size()) {
            const std::size_t size = std::max(n, kBlock);
            sizes.reserve(blocks.size() + 1);
            blocks.push_back(std::unique_ptr<T[]>(new T[size]));
            sizes.push_back(size);
        }
        T* out = blocks[block].get() + used;
        used += n;
        return out;
    }
    void clear() { block = used = 0; }
};

// The nodes of a search in order of distance, then of number, as one heap would give them. The entries lie
// in kBuckets lists by distance, and only the list that is being read is a heap. No entry may be further
// than `longest` from the last one taken.
class Frontier {
  public:
    void reserve() {
        for (auto& list : lists_) list.reserve(16);
    }
    void start(uint32_t longest) {
        shift_ = std::max(0, static_cast<int>(std::bit_width(longest)) - 5) + kNodeBits;
        for (uint64_t left = filled_; left != 0; left &= left - 1) lists_[std::countr_zero(left)].clear();
        filled_ = 0;
        at_ = 0;
    }
    void add(int64_t dist, int32_t node) {
        const uint64_t key = static_cast<uint64_t>(dist) << kNodeBits | static_cast<uint64_t>(node);
        const auto to = static_cast<int>((key >> shift_) % kBuckets);
        auto& list = lists_[to];
        list.push_back(key);
        filled_ |= uint64_t(1) << to;
        if (to == at_) std::push_heap(list.begin(), list.end(), std::greater<uint64_t>());
    }
    // Takes the nearest entry, or returns false when none is left.
    bool take(int64_t& dist, int32_t& node) {
        if (filled_ == 0) return false;
        if ((filled_ >> at_ & 1U) == 0) {
            at_ = (at_ + std::countr_zero(std::rotr(filled_, at_))) % kBuckets;
            std::make_heap(lists_[at_].begin(), lists_[at_].end(), std::greater<uint64_t>());
        }
        auto& list = lists_[at_];
        std::pop_heap(list.begin(), list.end(), std::greater<uint64_t>());
        const uint64_t key = list.back();
        list.pop_back();
        if (list.empty()) filled_ &= ~(uint64_t(1) << at_);
        dist = static_cast<int64_t>(key >> kNodeBits);
        node = static_cast<int32_t>(key & ((uint64_t(1) << kNodeBits) - 1));
        return true;
    }

  private:
    static constexpr int kBuckets = 64, kNodeBits = 31;
    std::array<std::vector<uint64_t>, kBuckets> lists_;
    uint64_t filled_ = 0;    // the lists with entries
    int shift_ = kNodeBits;
    int at_ = 0;             // the list that is a heap
};

// Longer lists for the nodes that needed them. A call borrows one and gives it back.
struct Longer {
    struct List {
        const Entry* near = nullptr;
        const uint64_t* labels = nullptr;    // without a coboundary
        int64_t reach = 0;
        int32_t size = 0;
        int32_t level = 0;
    };
    std::vector<List> lists;
    std::vector<int32_t> listed;       // the nodes with a list
    std::size_t entries = 0;           // of all lists
    bool whole = true;                 // false while a list is made, and after memory ran out there
    Blocks<Entry> kept;
    Blocks<uint64_t> kept_labels;
    std::vector<Entry> near;           // the list that is being made
    std::vector<uint64_t> labels;
    struct Found {
        int64_t dist : 63 = -1;
        uint64_t tied : 1 = 0;
        uint64_t label = 0;
    };
    std::vector<Found> found;          // by node, of the search for that list
    std::vector<int32_t> touched;
    Frontier frontier;
};

struct Correction {
    int64_t weight = -1;
    uint64_t mask = 0;
};

struct MatchTables {
    int64_t n = 0;
    bool coboundary = true;
    bool usable = false;
    // A bounded component with no observable shift can be omitted while certifying a prediction.
    // The decoder first checks that a distant event cannot change the weights of the whole shot.
    std::vector<uint8_t> skip;
    std::atomic<bool> allow_skip{false};
    bool skipping() const { return !skip.empty() && allow_skip.load(std::memory_order_relaxed); }
    // The most nodes of a longer list of level 1, 2 .. levels. The lists of `make_local_tables` are all made
    // while shots wait for them, and most of the time goes into the few long ones, so they grow in small steps.
    // The first one has 4 nodes more than a node has neighbours on average, up to 24, which often settles a shot.
    int64_t list_size(int32_t level) const {
        if (local && level == 1) return std::min<int64_t>(24, 4 + static_cast<int64_t>(arcs.size()) / std::max<int64_t>(n, 1));
        if (local) return int64_t(24) << (level - 1);
        return size << (2 * level);
    }
    int32_t levels = 3;
    int64_t size = 48;
    uint32_t longest = 0;  // the largest `dist` of an arc
    bool local = false;    // from `make_local_tables`
    bool guarded = true;   // whether to leave shots for `clock_bound`, false when the graph needs no guard
    // Of `make_local_tables` only: the longest distance of a node from the boundary, in edges of mean
    // weight (infinite when a node with an edge has no way there), and the number of different edge
    // weights, counted up to kWeights.
    static constexpr int32_t kWeights = 5;
    double depth = 0.0;
    int32_t weights = 0;
    std::vector<Correction> small;
    std::span<Node> nodes;
    std::vector<Entry> near;
    std::vector<uint64_t> labels;    // those of `near`, without a coboundary
    std::vector<int64_t> arc_start;
    std::span<Arc> arcs;
    // Both arrays live as long as the graph. Allocate them together so
    // repeated graph builds can reuse one block. Each arc is written
    // exactly once, without first clearing it.
    std::unique_ptr<std::byte[]> graph;
    std::unique_ptr<Arc[]> separate_arcs;
    void allocate_graph(std::size_t count, std::size_t capacity, bool separate = false) {
        static_assert(std::is_trivial_v<Node> && std::is_trivial_v<Arc>);
        static_assert(sizeof(Node) % alignof(Arc) == 0);
        constexpr auto limit = std::numeric_limits<std::size_t>::max();
        if (count > limit / sizeof(Node) || capacity > (limit - count * sizeof(Node)) / sizeof(Arc))
            throw std::bad_array_new_length();
        const auto offset = count * sizeof(Node);
        graph.reset(new std::byte[offset + (separate ? 0 : capacity * sizeof(Arc))]);
        nodes = {::new (graph.get()) Node[count], count};
        if (separate) {
            // When there is a PyMatching graph, two smaller arrays can
            // reuse the space of its columns.
            separate_arcs.reset(new Arc[capacity]);
            arcs = {separate_arcs.get(), capacity};
        } else {
            arcs = {::new (graph.get() + offset) Arc[capacity], capacity};
        }
    }
    mutable sdim_native::ForkLock lock;
    static constexpr std::size_t kSpare = 4;
    mutable std::vector<std::unique_ptr<Longer>> spare;    // has room for kSpare from the start

    // What `find_potentials` found: 0 before it has looked, 1 potentials, -1 none.
    mutable std::atomic<int32_t> potentials{0};
    mutable sdim_native::ForkLock looking;    // of `find_potentials`. A child of a fork could wait forever for a std::once_flag.

    MatchTables() { spare.reserve(kSpare); }

    // Gives the nodes of `make_local_tables` their p, if every edge has a coboundary. This takes one pass over
    // the arcs, and then saves a part of each shot. Threads may decode meanwhile, and read p only once `potentials` is 1.
    void find_potentials() const {
        const std::lock_guard<sdim_native::ForkLock> guard(looking);
        if (potentials.load(std::memory_order_relaxed) != 0) return;
        std::vector<uint8_t> seen(static_cast<std::size_t>(n), 0);
        std::vector<int32_t> next;
        for (int64_t root = 0; root < n; ++root) {
            if (seen[root]) continue;
            seen[root] = 1;
            nodes[root].p = 0;
            next.push_back(static_cast<int32_t>(root));
            while (!next.empty()) {
                const int32_t x = next.back();
                next.pop_back();
                const uint64_t p = nodes[x].p;
                for (int64_t a = arc_start[x]; a < arc_start[x + 1]; ++a) {
                    const Arc& arc = arcs[a];
                    if (!seen[arc.node]) {
                        seen[arc.node] = 1;
                        nodes[arc.node].p = p ^ arc.mask;
                        next.push_back(arc.node);
                    } else if (nodes[arc.node].p != (p ^ arc.mask)) {
                        potentials.store(-1, std::memory_order_release);
                        return;
                    }
                }
            }
        }
        potentials.store(1, std::memory_order_release);
    }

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
        std::lock_guard<sdim_native::ForkLock> guard(lock);
        if (spare.empty()) return std::make_unique<Longer>();
        auto out = std::move(spare.back());
        spare.pop_back();
        return out;
    }
    // Keeps `longer` for a later call, unless memory ran out while one of its lists was made. Needs no
    // memory itself, since `~Matcher` calls it.
    void give_back(std::unique_ptr<Longer> longer) const noexcept {
        if (!longer->whole) return;
        std::lock_guard<sdim_native::ForkLock> guard(lock);
        if (spare.size() < kSpare) spare.push_back(std::move(longer));
    }
};

// Each file that includes this gets its own copy, so that the compiler can inline all of it.
namespace {

class Matcher {
  public:
    explicit Matcher(const MatchTables& tables)
        : T(tables), fired_(static_cast<std::size_t>(tables.n / 64 + 1), 0),
          slot_(static_cast<std::size_t>(tables.n), 0), longer_(tables.borrow()), levels_(tables.levels) {}
    ~Matcher() { T.give_back(std::move(longer_)); }
    Matcher(const Matcher&) = delete;
    Matcher& operator=(const Matcher&) = delete;

    void allow(int64_t nodes, int64_t links) {
        more_nodes_ = nodes;
        more_links_ = links;
    }
    // What the last shot left of them. It takes its own bounds first.
    std::pair<int64_t, int64_t> allowed() const {
        return {std::clamp<int64_t>(nodes_, 0, more_nodes_), std::clamp<int64_t>(scans_, 0, more_links_)};
    }

    // From now on a shot is left to PyMatching once it has taken much more work than the shots of a noise
    // model do. On surface and repetition codes, and on square and cubic grids, new lists took those at most
    // 38 nodes per event. Few events at random places, for which PyMatching takes less time, take 80 to 900.
    // Where half the nodes fired at random they need few new lists, but look at some 700 to 1,500 links per
    // event on square grids. Surface codes of distance 21 and 31 look at 50 to 510, and PyMatching takes
    // longer there, since a node has more edges. So the links are bounded by the edges per node.
    // `nodes` and `links` are added to the bounds of each shot, for a shot that is worth more work.
    void bound(int64_t nodes = 0, int64_t links = 0) {
        bounded_ = true;
        allow(nodes, links);
        links_per_event_ = 150 * static_cast<int64_t>(T.arcs.size()) / std::max<int64_t>(T.n, 1);
    }

    // For the windows of a long shot, which has no cheap way out when this refuses it: the longer lists may
    // grow until they have every node, of which a short graph has few, and a search may take longer.
    void try_harder() {
        work_ = 1 << 14;
        while (T.list_size(levels_) < T.n) ++levels_;
    }

    // The prediction of the events ev[0 .. k), or false when it is left to PyMatching. `weight`
    // is then twice the minimum weight.
    bool solve(int32_t k, const int32_t* ev, uint64_t& mask, int64_t& weight) {
        if (k == 0) {
            mask = 0;
            weight = 0;
            return true;
        }
        if (looks_) look(k);
        if (k <= 4) {
            if (!T.small.empty()) {
                const Correction result = small(k, ev);
                if (result.weight >= 0 && result.weight < clock_) {
                    weight = result.weight;
                    mask = result.mask;
                    return true;
                }
            } else if (k <= 2 && few(k, ev, mask, weight) && weight < clock_) {
                return true;
            }
        }
        if (static_cast<std::size_t>(k) > vertices_.size()) grow_to(k);
        k_ = k;
        ev_ = ev;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t x = ev[i];
            fired_[x >> 6] |= uint64_t(1) << (x & 63);
            slot_[x] = i;
        }
        nodes_ = bounded_ ? 1000 + more_nodes_ + 40 * static_cast<int64_t>(k) : kUnbounded;
        scans_ = bounded_ ? 20000 + more_links_ + links_per_event_ * static_cast<int64_t>(k) : kUnbounded;
        weight = match(mask);
        for (int32_t i = 0; i < k; ++i) fired_[ev[i] >> 6] = 0;
        return weight >= 0;
    }

    // What `MatchSlider` needs beside `solve`: the duals of the events ev[0 .. k), then the parts
    // that tight edges join, each with its own prediction. 0, or why it fails.
    // No dual grows above the even cap[i], as if a boundary were there.
    int64_t solve_parts(int32_t k, const int32_t* ev, const int64_t* cap) {
        if (static_cast<std::size_t>(k) > vertices_.size()) grow_to(k);
        k_ = k;
        ev_ = ev;
        cap_ = cap;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t x = ev[i];
            fired_[x >> 6] |= uint64_t(1) << (x & 63);
            slot_[x] = i;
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
    // Makes `part_prediction` give the parts whose tight edges disagree the observables of the matching that
    // was found, which has the least weight.
    void read_matching() {
        for (int32_t b = k_ + static_cast<int32_t>(blossoms_.size()); b-- > k_;)
            if (vertices_[held_[blossoms_[b - k_].begin]].top == b) open(b);
        for (int32_t i = 0; i < k_; ++i)
            if (!part_sure_[find(i)]) part_mask_[find(i)] = 0;
        for (int32_t i = 0; i < k_; ++i) {
            const int32_t r = find(i), j = mate_[i].to;
            if (part_sure_[r] || j > i) continue;
            part_mask_[r] ^= j < 0 ? T.nodes[ev_[i]].label : between(i, j);
        }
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
                if (longer_->lists[x].level >= levels_) return false;
                make_longer(x, longer_->lists[x].level + 1);
            }
            at = longer_->lists[x].near;
            end = at + longer_->lists[x].size;
        }
        for (; at != end && at->dist <= upto; ++at) f(static_cast<int32_t>(at->node), static_cast<int64_t>(at->dist));
        return true;
    }

  private:
    static constexpr int32_t kNone = -1;
    static constexpr int32_t kBoundary = -2;
    static constexpr int8_t kFree = 0, kOuter = 1, kInner = 2, kInside = 3;

    struct Link {
        int64_t dist;
        uint64_t label;
        // j indexes the fired events of a shot. Its unused bits leave room for tied.
        static_assert(kMaxEvents <= (int64_t(1) << 30));
        int32_t j : 31;
        uint32_t tied : 1;
        int32_t next;
    };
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
    std::vector<int32_t> slot_;
    std::unique_ptr<Longer> longer_;
    int32_t levels_;           // of the longer lists
    int64_t work_ = 512;       // the steps of a search, for each event of the shot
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
    int64_t total_ = 0;
    // What is left of the work of this shot, as nodes of new lists and as links.
    static constexpr int64_t kUnbounded = int64_t(1) << 62;
    int64_t nodes_ = kUnbounded, scans_ = kUnbounded;
    int64_t links_per_event_ = 0, more_nodes_ = 0, more_links_ = 0;
    const int64_t clock_ = T.guarded ? clock_bound(T.n) : kUnbounded;
    bool bounded_ = false;
    bool potentials_ = T.coboundary;
    bool looks_ = T.local;       // whether `look` is still to decide about them
    int64_t events_ = 0;         // of the shots until then
    std::vector<uint64_t> part_mask_;
    std::vector<uint8_t> part_sure_;

    // Uses the potentials of `make_local_tables`' nodes once they are there. After two events for each node
    // it finds them itself. On graphs of some hundred nodes that takes less time than they save on as many events.
    void look(int32_t k) {
        events_ += k;
        int32_t found = T.potentials.load(std::memory_order_acquire);
        if (found == 0 && events_ >= 2 * T.n) {
            T.find_potentials();
            found = T.potentials.load(std::memory_order_acquire);
        }
        if (found == 0) return;
        potentials_ = found > 0;
        looks_ = false;
    }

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
        if (total_ >= clock_)
            for (int32_t i = 0; i < k_; ++i)
                if (vertices_[i].y >= clock_) return kPastClock;
        if (potentials_) return boundary_prediction(mask);
        // A pair at the distance 2 * y may be tight as well.
        for (int32_t i = 0; i < k_; ++i)
            while (2 * vertices_[i].y >= vertices_[i].reach)
                if (!read(i)) return kPastLists;
        return prediction(mask) ? total_ : kAmbiguous;
    }

    // Reads the nodes at the next distance of event i's list and links the events among them,
    // or false at the end of the longest list.
    [[gnu::always_inline]] bool read(int32_t i) {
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
                    const uint64_t label = potentials_ ? 0 : *v.label;
                    links_.push_back({dist, label, j, v.at->tied, v.links});
                    v.links = static_cast<int32_t>(links_.size()) - 1;
                    links_.push_back({dist, label, i, v.at->tied, w.links});
                    w.links = static_cast<int32_t>(links_.size()) - 1;
                }
            }
            ++v.at;
            if (!potentials_) ++v.label;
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
        if (v.level >= levels_ || nodes_ < 0) return false;
        const int32_t x = ev_[i];
        if (longer_->lists.empty()) longer_->lists.resize(static_cast<std::size_t>(T.n));
        if (longer_->lists[x].level <= v.level) make_longer(x, v.level + 1);
        const Longer::List& list = longer_->lists[x];
        v.level = list.level;
        v.end = list.near + list.size;
        v.at = std::partition_point(list.near, v.end, [&](const Entry& e) { return e.dist < v.reach; });
        if (!T.coboundary) v.label = list.labels + (v.at - list.near);
        v.reach = v.at != v.end ? v.at->dist : list.reach;
        return true;
    }

    // Dijkstra's algorithm from the node x, up to the distance 2 * m1(x), which no dual needs more of.
    void make_longer(int32_t x, int32_t level) {
        Longer& L = *longer_;
        L.whole = false;
        if (L.found.empty()) {
            L.frontier.reserve();
            L.found.resize(static_cast<std::size_t>(T.n));
        }
        const int64_t size = T.list_size(level);
        const int64_t limit = std::min(2 * T.nodes[x].m1, 2 * kFarthest);
        Longer::List list;
        L.near.clear();
        L.labels.clear();
        list.level = level;
        list.reach = limit + 1;
        L.touched.clear();
        L.frontier.start(T.longest);
        L.frontier.add(0, x);
        L.found[x] = {0, 0, 0};
        L.touched.push_back(x);
        int64_t taken = 0;
        int64_t d;
        int32_t y;
        while (L.frontier.take(d, y)) {
            const Longer::Found from = L.found[y];
            if (d != from.dist) continue;
            if (taken >= size && d > 0) {
                list.reach = d;
                break;
            }
            ++taken;
            if (y != x && d <= T.nodes[x].m1 + T.nodes[y].m1) {
                L.near.push_back({static_cast<uint32_t>(y), static_cast<uint32_t>(from.tied), static_cast<uint32_t>(d)});
                if (!T.coboundary) L.labels.push_back(from.label);
            }
            for (int64_t a = T.arc_start[y]; a < T.arc_start[y + 1]; ++a) {
                const Arc& arc = T.arcs[a];
                const int64_t to = d + arc.dist;
                Longer::Found& next = L.found[arc.node];
                if (next.dist >= 0 && next.dist < to) continue;
                const uint64_t label = from.label ^ arc.mask;
                // Equal-distance alternatives arrive before their target is taken.
                if (next.dist == to) {
                    if (from.tied || label != next.label) next.tied = 1;
                    continue;
                }
                if (to > limit) continue;
                if (next.dist < 0) L.touched.push_back(arc.node);
                next = {to, from.tied, label};
                L.frontier.add(to, arc.node);
            }
        }
        for (int32_t z : L.touched) L.found[z].dist = -1;
        // The nodes at the distance of the first one left out are not all there.
        while (!L.near.empty() && L.near.back().dist >= list.reach) {
            L.near.pop_back();
            if (!T.coboundary) L.labels.pop_back();
        }
        nodes_ -= taken;
        list.size = static_cast<int32_t>(L.near.size());
        // An event may still read the shorter list, so that one stays where it is.
        Entry* near = L.kept.add(L.near.size());
        std::copy(L.near.begin(), L.near.end(), near);
        list.near = near;
        if (!T.coboundary) {
            uint64_t* labels = L.kept_labels.add(L.labels.size());
            std::copy(L.labels.begin(), L.labels.end(), labels);
            list.labels = labels;
        }
        if (L.lists[x].level == 0) L.listed.push_back(x);
        L.entries += L.near.size();
        L.lists[x] = list;
        L.whole = true;
    }

    // Gives each event half the distance to its nearest one, raises the free ones as far as their
    // links allow, and matches along the tight links.
    template <bool kCap = false>
    bool start() {
        const std::size_t k = static_cast<std::size_t>(k_);
        if (longer_->entries > kLongest) {
            for (const int32_t x : longer_->listed) longer_->lists[x] = {};
            longer_->listed.clear();
            longer_->entries = 0;
            longer_->kept.clear();
            longer_->kept_labels.clear();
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
            if (x.reach != 0) continue;
            // Tables without lists.
            const Longer::List* list = longer_->lists.empty() ? nullptr : &longer_->lists[ev_[i]];
            if (list == nullptr || list->level == 0) {
                lengthen(i);
                continue;
            }
            v.level = list->level;
            v.at = list->near;
            v.end = v.at + list->size;
            if (!T.coboundary) v.label = list->labels;
            v.reach = list->size ? v.at->dist : list->reach;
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
        const int64_t limit = 4096 + work_ * static_cast<int64_t>(k_);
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
        scans_ -= work;
        if (scans_ < 0) return kNoPartner;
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

    // Puts the children of the blossom b back in its place, and gives the position of its base.
    [[gnu::always_inline]] int32_t open(int32_t b) {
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
        const int32_t ib = static_cast<int32_t>(std::find(child, child + m, base) - child);
        // The matching inside: the base takes the partner of the blossom, the others pair up.
        mate_[base] = mate_[b];
        for (int32_t s = 1; s < m; s += 2) {
            const int32_t q = (ib + s) % m;
            const Edge e = ring[q];
            mate_[child[q]] = e;
            mate_[child[(q + 1) % m]] = {e.to, e.from};
        }
        return ib;
    }

    // Opens the inner blossom b, whose radius is 0, in the tree.
    void expand(int32_t b) {
        const int32_t ib = open(b);
        const Blossom B = blossoms_[b - k_];
        const int32_t* child = child_.data() + B.child;
        const Edge* ring = ring_.data() + B.child;
        const int32_t m = B.children;
        const int32_t entry = vertices_[up_[b].from].top;
        const int32_t ie = static_cast<int32_t>(std::find(child, child + m, entry) - child);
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

    [[gnu::always_inline]] int32_t find(int32_t i) {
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
            if (v.y != x.m1) continue;      // a dual that stops at its cap has no path to the boundary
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

    // The observables of a shortest path between two events with a tight edge.
    uint64_t between(int32_t i, int32_t j) const {
        if (T.coboundary) return T.nodes[ev_[i]].p ^ T.nodes[ev_[j]].p;
        for (int32_t e = vertices_[i].links; e >= 0; e = links_[e].next)
            if (links_[e].j == j) return links_[e].label;
        for (int32_t e = vertices_[j].links; e >= 0; e = links_[e].next)
            if (links_[e].j == i) return links_[e].label;
        return 0;
    }
};

}  // namespace

}  // namespace sdim_native::matching
