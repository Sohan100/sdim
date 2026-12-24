// How long PyMatching can grow its regions on a graph.
//
// PyMatching keeps its times in 32 bits. It may never return once a region has grown past 2**31
// in its integer weights. A region that grows around a free event stops at the boundary at the
// latest, so its time is at most the distance to the boundary. In a component without a boundary
// two free events always lie in different regions, and these have met after half the distance
// between them. So half the largest distance in the component is enough there, when the number
// of events is even. The largest distance from any one node bounds that half. An odd number of
// events has no matching, and PyMatching finds that out only after a region has grown over the
// whole component, so the time can be the whole distance then, which is at most twice that bound.
//
// `match_reach` gives these bounds for the graph. It first takes the lengths along a
// breadth-first tree, which are at least the distances and need no queue. Only when these are
// too long does it search for the distances.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F64In1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> owned(std::vector<T>&& v) {
    auto* p = new std::vector<T>(std::move(v));
    nb::capsule owner(p, [](void* q) noexcept { delete static_cast<std::vector<T>*>(q); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(p->data(), {p->size()}, owner);
}

struct Graph {
    std::vector<int64_t> start, node, length;
};

constexpr int64_t kFree = -1;

// Lengths from the nodes of `from`, which have one already. Reached nodes are added to `from`.
void by_tree(const Graph& G, std::vector<int64_t>& from, std::vector<int64_t>& dist) {
    for (std::size_t i = 0; i < from.size(); ++i) {
        const int64_t x = from[i];
        for (int64_t k = G.start[x]; k < G.start[x + 1]; ++k) {
            const int64_t y = G.node[k];
            if (dist[y] != kFree) continue;
            dist[y] = dist[x] + G.length[k];
            from.push_back(y);
        }
    }
}

using Item = std::pair<int64_t, int64_t>;

// The distances from the pairs (distance, node) of `first`. `dist` is kFree on every node of theirs.
void by_distance(const Graph& G, const std::vector<Item>& first, std::vector<int64_t>& dist) {
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue(std::greater<Item>(), first);
    while (!queue.empty()) {
        const auto [d, x] = queue.top();
        queue.pop();
        if (dist[x] != kFree) continue;
        dist[x] = d;
        for (int64_t k = G.start[x]; k < G.start[x + 1]; ++k)
            if (dist[G.node[k]] == kFree) queue.emplace(d + G.length[k], G.node[k]);
    }
}

nb::tuple match_reach(int64_t n, I64In1 edge_u, I64In1 edge_v, I64In1 length, int64_t limit) {
    const int64_t m = static_cast<int64_t>(edge_u.shape(0));
    if (n < 0 || static_cast<int64_t>(edge_v.shape(0)) != m || static_cast<int64_t>(length.shape(0)) != m)
        throw std::invalid_argument("match_reach: arrays of the wrong shape");
    const int64_t *u = edge_u.data(), *v = edge_v.data(), *w = length.data();
    for (int64_t e = 0; e < m; ++e)
        if (u[e] < 0 || u[e] >= n || v[e] >= n || w[e] < 0) throw std::invalid_argument("match_reach: invalid edge");
    std::vector<int64_t> part(static_cast<std::size_t>(n), kFree);
    std::vector<uint8_t> closed;
    int64_t reach = 0, half = 0;
    {
        nb::gil_scoped_release released;
        Graph G{std::vector<int64_t>(static_cast<std::size_t>(n) + 1, 0), {}, {}};
        for (int64_t e = 0; e < m; ++e)
            if (v[e] >= 0) ++G.start[u[e] + 1], ++G.start[v[e] + 1];
        for (int64_t x = 0; x < n; ++x) G.start[x + 1] += G.start[x];
        G.node.resize(static_cast<std::size_t>(G.start[n]));
        G.length.resize(static_cast<std::size_t>(G.start[n]));
        std::vector<int64_t> to_boundary(static_cast<std::size_t>(n), kFree);
        std::vector<int64_t> at(G.start.begin(), G.start.end() - 1);
        for (int64_t e = 0; e < m; ++e) {
            if (v[e] < 0) {
                if (to_boundary[u[e]] == kFree || w[e] < to_boundary[u[e]]) to_boundary[u[e]] = w[e];
                continue;
            }
            G.node[at[u[e]]] = v[e];
            G.length[at[u[e]]++] = w[e];
            G.node[at[v[e]]] = u[e];
            G.length[at[v[e]]++] = w[e];
        }
        std::vector<int64_t> dist(static_cast<std::size_t>(n), kFree), nodes;
        std::vector<int64_t> tree(dist), back(dist);
        for (int64_t root = 0; root < n; ++root) {
            if (part[root] != kFree) continue;
            const int64_t c = static_cast<int64_t>(closed.size());
            nodes.assign(1, root);
            tree[root] = 0;
            by_tree(G, nodes, tree);
            std::vector<Item> ends;
            for (const int64_t x : nodes) {
                part[x] = c;
                if (to_boundary[x] != kFree) ends.emplace_back(to_boundary[x], x);
            }
            closed.push_back(ends.empty() ? 1 : 0);
            const auto largest = [&](const std::vector<int64_t>& of) {
                int64_t far = nodes[0];
                for (const int64_t x : nodes)
                    if (of[x] > of[far]) far = x;
                return far;
            };
            if (!ends.empty()) {
                // From one end only, the tree gives a bound as well.
                int64_t bound = tree[largest(tree)] + tree[ends[0].second] + ends[0].first;
                if (bound > limit) {
                    by_distance(G, ends, dist);
                    bound = dist[largest(dist)];
                }
                reach = std::max(reach, bound);
                continue;
            }
            int64_t bound = tree[largest(tree)];
            if (bound > limit / 2) {
                // The node that is halfway between two ends has nearly the least such distance.
                by_distance(G, {{0, largest(tree)}}, dist);
                const int64_t other = largest(dist);
                bound = std::min(bound, dist[other]);
                by_distance(G, {{0, other}}, back);
                int64_t middle = root;
                for (const int64_t x : nodes)
                    if (std::max(dist[x], back[x]) < std::max(dist[middle], back[middle])) middle = x;
                for (const int64_t x : nodes) dist[x] = kFree;
                by_distance(G, {{0, middle}}, dist);
                bound = std::min(bound, dist[largest(dist)]);
            }
            half = std::max(half, bound);
        }
    }
    return nb::make_tuple(reach, half, owned(std::move(part)), owned(std::move(closed)));
}

// Whether at most limit / heaviest edges lead from every node to the boundary, where heaviest bounds
// PyMatching's integer weights. Then no shot can pass the limit. One pass, for the graphs of most codes.
bool match_stays_near(int64_t n, I64In1 edge_u, I64In1 edge_v, F64In1 weight, int64_t limit) {
    const auto m = static_cast<int64_t>(edge_u.shape(0));
    if (n < 0 || n > (int64_t(1) << 30) || m > (int64_t(1) << 30) || static_cast<int64_t>(edge_v.shape(0)) != m ||
        static_cast<int64_t>(weight.shape(0)) != m)
        return false;
    const int64_t *u = edge_u.data(), *v = edge_v.data();
    nb::gil_scoped_release released;
    // PyMatching doubles its weights. It scales them to at most 2**24 - 1 unless all are integers.
    double heaviest = 0x1p25;
    std::vector<int32_t> start(static_cast<std::size_t>(n) + 2, 0);
    for (int64_t e = 0; e < m; ++e) {
        if (u[e] < 0 || u[e] >= n || v[e] >= n || !std::isfinite(weight.data()[e])) return false;
        heaviest = std::max(heaviest, 2 * std::fabs(weight.data()[e]));
        if (v[e] >= 0) ++start[u[e] + 2], ++start[v[e] + 2];
    }
    const auto most = static_cast<int64_t>(static_cast<double>(limit) / heaviest);
    std::vector<int32_t> steps(static_cast<std::size_t>(n), 0), nodes;
    nodes.reserve(static_cast<std::size_t>(n));
    for (int64_t e = 0; e < m; ++e)
        if (v[e] < 0 && steps[u[e]] == 0) {
            steps[u[e]] = 1;
            nodes.push_back(static_cast<int32_t>(u[e]));
        }
    int64_t bare = 0;       // nodes without an edge, which no shot matches
    for (int64_t x = 0; x < n; ++x) {
        if (start[x + 2] == 0 && steps[x] == 0) ++bare;
        start[x + 2] += start[x + 1];
    }
    std::vector<int32_t> other(static_cast<std::size_t>(start[n + 1]));
    for (int64_t e = 0; e < m; ++e) {
        if (v[e] < 0) continue;
        other[start[u[e] + 1]++] = static_cast<int32_t>(v[e]);
        other[start[v[e] + 1]++] = static_cast<int32_t>(u[e]);
    }
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const int32_t x = nodes[i];
        if (steps[x] > most) return false;
        for (int32_t k = start[x]; k < start[x + 1]; ++k)
            if (steps[other[k]] == 0) {
                steps[other[k]] = steps[x] + 1;
                nodes.push_back(other[k]);
            }
    }
    return static_cast<int64_t>(nodes.size()) + bare == n;
}

}  // namespace

void bind_match_reach(nb::module_& m) {
    m.def("match_stays_near", &match_stays_near, "n"_a, "edge_u"_a.noconvert(), "edge_v"_a.noconvert(),
          "weight"_a.noconvert(), "limit"_a,
          "True when every node is so few edges from the boundary that no shot can pass the limit.");
    m.def("match_reach", &match_reach, "n"_a, "edge_u"_a.noconvert(), "edge_v"_a.noconvert(), "length"_a.noconvert(),
          "limit"_a,
          "(the longest distance to a boundary, a bound on half the longest distance in a component without one, the "
          "component of each node, whether each component has no boundary).");
}

}  // namespace sdim_native
