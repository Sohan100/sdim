// Exact minimum-weight matching of a shot's fired detectors, for shepherd's default "pymatching"
// decoder at q = 2 (`_decode_certified` in pymatching_binarized_qudit_syndromes.py).
//
// `decode_match` predicts the shots whose minimum-weight corrections all move the same observables
// with the exact solver of match_kernel.hpp, and leaves the others to PyMatching.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "decode_rows.hpp"
#include "match_kernel.hpp"
#include "numpy_out.hpp"
#include "shot_decoder.hpp"
#include "unread_parts.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace sdim_native::matching;

namespace {

constexpr uint64_t kPackMul = 0x0102040810204080ULL;

using U64In2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U64Out2 = nb::ndarray<uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U64In1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U8In1 = nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U8In2 = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F64In1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Out2 = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64Out1 = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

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

    sdim_native::UnreadPartsBuilder parts(n);
    const int64_t cols = static_cast<int64_t>(wide.shape(1));
    auto m1 = [&](int64_t x) { return wide.data()[x * cols]; };
    out->arc_start.resize(static_cast<std::size_t>(n) + 1);
    out->allocate_graph(static_cast<std::size_t>(n), static_cast<std::size_t>(arcs));
    std::size_t used = 0;
    for (int64_t x = 0; x < n; ++x) {
        // Check all boundary distances before adding those of any pair.
        if (m1(x) < 0 || m1(x) > kInf || radius.data()[x] < 0) return out.release();
        out->arc_start[x] = static_cast<int64_t>(used);
        for (int64_t a = as[x]; a < as[x + 1]; ++a) {
            // Each internal edge occurs in both lists. A boundary is not a shared vertex.
            if (ao[a] < 0 || x <= ao[a]) parts.add(x, ao[a] < 0 ? -1 : ao[a], masks.data()[ae[a]] != 0);
            if (ao[a] >= 0)
                out->arcs[used++] = {static_cast<int32_t>(ao[a]), static_cast<uint32_t>(2 * wint.data()[ae[a]]),
                                     masks.data()[ae[a]]};
        }
    }
    out->skip = parts.finish().skip;
    out->arcs = out->arcs.first(used);
    out->arc_start[n] = static_cast<int64_t>(used);
    for (const Arc& arc : out->arcs) out->longest = std::max(out->longest, arc.dist);

    std::vector<uint64_t> label(static_cast<std::size_t>(n), 0);
    std::vector<int64_t> dist(static_cast<std::size_t>(n), -1);
    std::vector<uint8_t> tied(static_cast<std::size_t>(n), 0);
    out->near.reserve(static_cast<std::size_t>(entries));
    if (!out->coboundary) out->labels.reserve(static_cast<std::size_t>(entries));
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

// Pack the low bits of a row. Only one variable shift per group of
// eight, including on targets without a vector mask instruction.
uint64_t binary_label(const int64_t* row, int64_t n) {
    uint64_t mask = 0;
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const uint64_t byte = (row[j] & 1) | ((row[j + 1] & 1) << 1) | ((row[j + 2] & 1) << 2) |
                              ((row[j + 3] & 1) << 3) | ((row[j + 4] & 1) << 4) | ((row[j + 5] & 1) << 5) |
                              ((row[j + 6] & 1) << 6) | ((row[j + 7] & 1) << 7);
        mask |= byte << j;
    }
    for (; j < n; ++j) mask |= static_cast<uint64_t>(row[j] & 1) << j;
    return mask;
}

// The graph can be ready before a solver is requested. Snapshot only
// its labels here, so the first call need not read the full matrix again.
nb::object matching_masks(I64In2 obs) {
    const auto n = obs.shape(0), no = obs.shape(1);
    if (no == 0 || no > 64) throw std::invalid_argument("matching_masks: expected 1 to 64 observables");
    sdim_native::RawArray<uint64_t> masks(n);
    {
        nb::gil_scoped_release release;
        for (size_t e = 0; e < n; ++e)
            masks[e] = no == 1 ? (obs.data()[e] & 1) : binary_label(obs.data() + e * no, no);
    }
    return sdim_native::numpy_array(std::move(masks), n);
}

struct SavedEdges {
    std::optional<sdim_native::RawArray<uint64_t>> words;
    std::vector<double> weights;
    bool compact = false;
};

// Tables with the distances to the boundary only. The Matcher makes the list of a node when an event
// of a shot needs it, from the arcs, so these take one pass over the graph. Every shot is solved or
// left as with the tables of `make_tables`, up to which shots are left.
//
// The distances are Dijkstra's with buckets as wide as the shortest edge: no node of a bucket can
// improve another one of it, so the nodes of one are taken in the order in which they came.
template <bool kCheckParts, typename Labels = I64In2>
MatchTables* local_tables(int64_t n, I64In1 edge_u, I64In1 edge_v, F64In1 weight, Labels edge_obs, SavedEdges* saved) {
    const auto m = static_cast<int64_t>(edge_u.shape(0));
    int64_t no = 64;
    if constexpr (std::is_same_v<Labels, I64In2>) no = static_cast<int64_t>(edge_obs.shape(1));
    if (n < 0 || no > 64 || static_cast<int64_t>(edge_v.shape(0)) != m ||
        static_cast<int64_t>(weight.shape(0)) != m || static_cast<int64_t>(edge_obs.shape(0)) != m)
        throw std::invalid_argument("match_tables_local: arrays of the wrong shape");
    const int64_t *u = edge_u.data(), *v = edge_v.data();
    for (int64_t e = 0; e < m; ++e)
        if (u[e] < 0 || u[e] >= n || v[e] < -1 || v[e] >= n)
            throw std::invalid_argument("match_tables_local: an edge past the tables");
    nb::gil_scoped_release release;
    auto out = std::make_unique<MatchTables>();
    out->n = n;
    out->coboundary = false;
    out->local = true;
    out->levels = 8;
    if (n >= (int64_t(1) << 31)) return out.release();
    // PyMatching's integers, as `_certify.integer_weights` has them.
    double top = 0.0;
    bool whole = true, uniform = m > 0 && m <= (int64_t{1} << 24);
    for (int64_t e = 0; e < m; ++e) {
        const double x = weight.data()[e];
        if (!(x > 0.0 && x < 1e300)) return out.release();
        top = std::max(top, x);
        uniform = uniform && x == weight.data()[0];
        whole = whole && x == std::nearbyint(x);
    }
    const double scale = whole ? 1.0 : static_cast<double>((1 << 24) - 1) / top;
    if (!(top * scale < static_cast<double>(1 << 28))) return out.release();
    std::unique_ptr<uint32_t[]> w;
    int64_t least = kFarthest, most = 0;
    uint32_t seen[MatchTables::kWeights];
    double sum = 0.0;
    if (uniform) {
        // All edges have the same integer length. With at most 2^24 edges
        // and each below 2^29, the product is exact like the running sum.
        least = most = 2 * static_cast<uint32_t>(std::round(top * scale));
        if (least == 0) return out.release();
        out->weights = 1;
        sum = static_cast<double>(m * least);
    } else {
        w.reset(new uint32_t[static_cast<std::size_t>(m)]);
        for (int64_t e = 0; e < m; ++e) {
            // For 0 <= x < 2^28, truncating 2*x and then rounding
            // the integer up to even is exactly 2*round(x).
            const auto twice = static_cast<uint32_t>(2 * (weight.data()[e] * scale));
            w[e] = (twice + 1) & ~uint32_t{1};
            if (w[e] == 0) return out.release();
            least = std::min<int64_t>(least, w[e]);
            most = std::max<int64_t>(most, w[e]);
            sum += w[e];
            if (out->weights < MatchTables::kWeights && std::find(seen, seen + out->weights, w[e]) == seen + out->weights)
                seen[out->weights++] = w[e];
        }
    }
    if (most / least > (int64_t(1) << 16)) return out.release();       // too many buckets
    out->longest = static_cast<uint32_t>(2 * most);

    uint64_t* keep = nullptr;
    if (saved) {
        // One word can hold two 16-bit ends and up to 32 labels.
        // Copy weights in bulk, only once when all are the same.
        saved->compact = n <= 65535 && no <= 32;
        if (m) saved->weights.assign(weight.data(), weight.data() + (uniform ? 1 : m));
        saved->words.emplace(saved->compact ? m : 2 * m);
        keep = saved->words->data.get();
    }

    // The edges of each node in edge order.
    auto& start = out->arc_start;
    start.assign(static_cast<std::size_t>(n) + 2, 0);
    for (int64_t e = 0; e < m; ++e) {
        if (v[e] < 0) continue;
        ++start[u[e] + 2];
        ++start[v[e] + 2];
    }
    for (int64_t x = 0; x < n; ++x) start[x + 2] += start[x + 1];
    out->allocate_graph(static_cast<std::size_t>(n), static_cast<std::size_t>(start[n + 1]),
                        std::is_same_v<Labels, U64In1>);
    std::fill(out->nodes.begin(), out->nodes.end(), Node{2 * kInf, 0, 0, 0, 0, 0, false});
    std::vector<std::vector<int32_t>> buckets(static_cast<std::size_t>(most / least) + 2);
    const auto wheel = static_cast<int64_t>(buckets.size());
    sdim_native::UnreadPartsBuilder parts(kCheckParts ? n : 0);
    int64_t waiting = 0;
    for (int64_t e = 0; e < m; ++e) {
        uint64_t mask;
        if constexpr (std::is_same_v<Labels, U64In1>)
            mask = edge_obs.data()[e];
        else
            mask = no == 1 ? static_cast<uint64_t>(edge_obs.data()[e] & 1)
                           : no ? binary_label(edge_obs.data() + e * no, no) : 0;
        if (keep) {
            if (saved->compact) {
                *keep++ = static_cast<uint64_t>(u[e]) << 48 | static_cast<uint64_t>(v[e] + 1) << 32 | mask;
            } else {
                *keep++ = static_cast<uint64_t>(u[e]) << 32 | static_cast<uint32_t>(v[e]);
                *keep++ = mask;
            }
        }
        if constexpr (kCheckParts) parts.add(u[e], v[e], mask != 0);
        const uint32_t dist = 2 * (uniform ? static_cast<uint32_t>(least) : w[e]);
        if (v[e] >= 0) {
            out->arcs[start[u[e] + 1]++] = {static_cast<int32_t>(v[e]), dist, mask};
            out->arcs[start[v[e] + 1]++] = {static_cast<int32_t>(u[e]), dist, mask};
            continue;
        }
        Node& x = out->nodes[u[e]];
        if (dist > x.m1) continue;
        if (dist == x.m1) {
            x.tie = x.tie || x.label != mask;
            continue;
        }
        x.m1 = dist;
        x.label = mask;
        x.tie = false;
        buckets[(dist / (2 * least)) % wheel].push_back(static_cast<int32_t>(u[e]));
        ++waiting;
    }
    // PyMatching omits edges above its weight limit. Such a boundary would be spurious.
    if (kCheckParts && top <= 0x1p24 - 1) out->skip = parts.finish().skip;
    start.pop_back();
    const int64_t width = 2 * least;
    std::vector<int32_t> now;
    for (int64_t b = 0; waiting > 0; ++b) {
        now.clear();
        now.swap(buckets[b % wheel]);
        waiting -= static_cast<int64_t>(now.size());
        // If the longest edge is less than twice the shortest, only
        // the next two buckets are possible, even with unequal weights.
        const auto next = (b + 1) % 3, later = (b + 2) % 3;
        const int64_t split = (b + 2) * width;
        for (const int32_t y : now) {
            // An improved node in an earlier bucket was already
            // visited there. In this bucket visit its first entry.
            Node& from = out->nodes[y];
            // At a single edge length this is a breadth-first search.
            // A node enters the next bucket just once.
            if (!uniform) {
                if (from.size != 0) continue;
                from.size = 1;
            }
            for (int64_t a = start[y]; a < start[y + 1]; ++a) {
                const Arc& arc = out->arcs[a];
                Node& to = out->nodes[arc.node];
                const int64_t dist = from.m1 + arc.dist;
                if (dist > to.m1) continue;
                const uint64_t label = from.label ^ arc.mask;
                if (dist == to.m1) {
                    to.tie = to.tie || from.tie || label != to.label;
                    continue;
                }
                to.m1 = dist;
                to.label = label;
                to.tie = from.tie;
                const auto bucket = wheel == 3 ? (dist < split ? next : later) : (dist / width) % wheel;
                buckets[bucket].push_back(arc.node);
                ++waiting;
            }
        }
    }
    int64_t deepest = 0;
    for (int64_t x = 0; x < n; ++x) {
        if (!uniform) out->nodes[x].size = 0;
        if (out->nodes[x].m1 < kFar || start[x] < start[x + 1]) deepest = std::max(deepest, out->nodes[x].m1);
    }
    if (deepest >= kFar)
        out->depth = std::numeric_limits<double>::infinity();
    else if (m > 0)
        out->depth = static_cast<double>(deepest) * static_cast<double>(m) / (2 * sum);
    out->usable = true;
    return out.release();
}

template <bool kCheckParts>
MatchTables* make_local_tables(int64_t n, I64In1 u, I64In1 v, F64In1 w, I64In2 obs) {
    return local_tables<kCheckParts>(n, u, v, w, obs, nullptr);
}

MatchTables* local_from_masks(int64_t n, I64In1 u, I64In1 v, F64In1 w, U64In1 masks, bool parts) {
    const auto make = parts ? local_tables<true, U64In1> : local_tables<false, U64In1>;
    return make(n, u, v, w, masks, nullptr);
}

// The snapshot has its own lifetime. Recovery can discard all the tables
// without losing the inputs of the running decoder.
nb::tuple saved_local_tables(int64_t n, I64In1 u, I64In1 v, F64In1 w, I64In2 obs, bool parts) {
    const size_t m = u.shape(0);
    if (m > std::numeric_limits<size_t>::max() / (2 * sizeof(uint64_t)))
        throw std::length_error("too many matching edges");
    SavedEdges saved;
    const auto make = parts ? local_tables<true, I64In2> : local_tables<false, I64In2>;
    std::unique_ptr<MatchTables> tables(make(n, u, v, w, obs, &saved));
    nb::object data = nb::none();
    if (tables->usable) {
        auto words = saved.compact ? sdim_native::numpy_array(std::move(*saved.words), m)
                                   : sdim_native::numpy_array(std::move(*saved.words), m, 2);
        data = nb::make_tuple(std::move(words), sdim_native::numpy_array(std::move(saved.weights)));
    }
    return nb::make_tuple(nb::cast(tables.release(), nb::rv_policy::take_ownership), std::move(data));
}

// Predicts the shots it can and packs the others for PyMatching.
//
// src, keep: `presolve`'s: (shots, >= w) words of eight detector bytes, of which only bit 0
//     counts, or, with `booleans`, whether they are 0, and w words of bytes that are 1 at the nodes that are read.
// packed: (>= shots, >= ceil(w / 8)) words; row r gets the bit-packed syndrome of shot rest[r].
// out: (shots, num_observables) predictions, set for the solved shots.
// weights: (shots,) twice the minimum weight of each solved shot and a negative reason for each
//     other one, or an empty array.
// Returns the number of shots in `rest`.
int64_t decode_match(const MatchTables& tables, U64In2 src, U64In1 keep, U64Out2 packed, I64Out2 out, I64Out1 rest,
                     I64Out1 weights, bool booleans) {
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
    const uint64_t* const full = keep.data();
    const uint64_t* kp = full;
    nb::gil_scoped_release release;
    // Only the solver sees the reduced row. An exact weight includes every component.
    std::vector<uint64_t> active;
    if (!weigh && tables.skipping()) {
        active.assign(full, full + words);
        auto* selected = reinterpret_cast<uint8_t*>(active.data());
        for (int64_t x = 0; x < tables.n; ++x) selected[x] &= static_cast<uint8_t>(tables.skip[x] == 0);
        kp = active.data();
    }
    Matcher matcher(tables);
    std::vector<int32_t> ev(static_cast<std::size_t>(std::min(8 * words, kMaxEvents)));
    int64_t left = 0;
    for (int64_t s = 0; s < shots; ++s) {
        const uint64_t* row = src.data() + s * static_cast<int64_t>(src.shape(1));
        // Bit 0 of the eight bytes of a word at the nodes that are read.
        auto bits_at = [&](int64_t at) { return booleans ? sdim_native::nonzero_bytes(row[at]) : row[at]; };
        auto word_at = [&](int64_t at) { return bits_at(at) & kp[at]; };
        int64_t k = 0;
        int64_t w = 0;
        auto take = [&](int64_t at) {
            uint64_t word = word_at(at);
            for (; word != 0; word &= word - 1) {
                if (k < kMaxEvents) ev[k] = static_cast<int32_t>(8 * at + (std::countr_zero(word) >> 3));
                ++k;
            }
        };
        for (; w + 8 <= words; w += 8) {
            uint64_t any = 0;
            for (int64_t b = 0; b < 8; ++b) any |= word_at(w + b);
            if (any != 0)
                for (int64_t b = 0; b < 8; ++b) take(w + b);
        }
        for (; w < words; ++w) take(w);
        if (kp != full && tables.n > kMaxEvents && k <= kMaxEvents) {
            // Like the sparse and few-shot calls, apply the row limit before projection.
            int64_t total = 0;
            for (int64_t at = 0; at < words && total <= kMaxEvents; ++at)
                total += std::popcount(bits_at(at) & full[at]);
            if (total > kMaxEvents) k = total;
        }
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
            // A tie can depend on the other events. Pack all of them for PyMatching.
            for (int64_t b = 0; b < end; ++b) {
                const int64_t at = 8 * j + b;
                acc |= (((bits_at(at) & full[at]) * kPackMul) >> 56) << (8 * b);
            }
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

constexpr int64_t kNodesPerEdge = 10, kLinksPerEdge = 200;

int64_t decode_match_sparse(const MatchTables& tables, I64In1 offsets, I64In1 events, U8Out2 packed,
                            I64Out2 out, I64Out1 rest, bool predictions) {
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
    if (tables.local) {
        // PyMatching would first make its graph for the shot, in about 1.5 us per edge. A node of a new
        // list takes some 0.1 to 0.2 us and a link some 5 ns, so a shot that is left after all this work
        // takes about twice as long as with PyMatching alone, on a graph of any size and shape.
        const auto edges = static_cast<int64_t>(tables.arcs.size() / 2);
        matcher.bound(kNodesPerEdge * edges, kLinksPerEdge * edges);
    }
    std::vector<int32_t> ev(static_cast<std::size_t>(std::min(count, kMaxEvents)));
    int64_t left = 0;
    int64_t begin = 0;
    const bool reduce = predictions && tables.skipping();
    for (std::size_t s = 0; s < shots; ++s) {
        const int64_t end = offsets.data()[s + 1];
        if (end < begin || end > count)
            throw std::invalid_argument("decode_match_sparse: invalid offsets");
        int64_t k = end - begin;
        int64_t previous = -1;
        for (int64_t i = begin; i < end; ++i) {
            const int64_t x = events.data()[i];
            if (x <= previous || x >= tables.n)
                throw std::invalid_argument("decode_match_sparse: invalid event list");
            previous = x;
            if (k <= kMaxEvents) ev[i - begin] = static_cast<int32_t>(x);
        }
        // Validate every event, including those outside the prediction.
        if (reduce && k <= kMaxEvents) {
            int64_t active = 0;
            for (int64_t i = 0; i < k; ++i)
                if (!tables.skip[ev[i]]) ev[active++] = ev[i];
            k = active;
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
                const int64_t x = !reduce && k <= kMaxEvents ? ev[i - begin] : events.data()[i];
                if (x < 0 || x >= tables.n) throw std::invalid_argument("decode_match_sparse: invalid event");
                row[x >> 3] |= static_cast<uint8_t>(1u << (x & 7));
            }
            rest.data()[left++] = static_cast<int64_t>(s);
        }
        begin = end;
    }
    return left;
}

// `decode_shots` of a decoder at q = 2 for a few shots, in one call: reads the caller's rows, solves them
// and makes the result.  The shots that the tables leave, or all of them without tables, are packed for one
// `matching.decode_batch`.  None, with nothing done, for rows that Python must look at (see DetectorRows).
class MatchRows {
  public:
    // most: the tables leave the shots with more events than this. graph: whether PyMatching's graph is
    // there already. If not, the shots together may take as much more work as making it would.
    MatchRows(nb::object tables, U8In1 matchable, int64_t detectors, int64_t observables, int64_t most, bool graph)
        : held_(std::move(tables)), T(held_.is_none() ? nullptr : nb::cast<const MatchTables*>(held_)),
          matchable_(matchable.data(), matchable.data() + matchable.shape(0)), detectors_(detectors),
          observables_(static_cast<std::size_t>(observables)), most_(std::min(most, kMaxEvents)), name_(nb::steal(PyUnicode_InternFromString("decode_batch"))),
          keywords_(nb::make_tuple("bit_packed_shots")) {
        const auto n = static_cast<int64_t>(matchable_.size());
        if (n == 0 || detectors < n || observables < 1 || (T != nullptr && (!T->usable || T->n != n || observables > 64)))
            throw std::invalid_argument("MatchRows: tables that cannot be used, or sizes that do not match");
        if (T != nullptr && !graph) {
            const auto edges = static_cast<int64_t>(T->arcs.size() / 2);
            more_nodes_ = kNodesPerEdge * edges;
            more_links_ = kLinksPerEdge * edges;
        }
    }

    // `owner` is the decoder. Its `_rows_graph` is read only when a shot is left.
    nb::object decode(nb::handle detections, nb::handle owner) {
        const sdim_native::DetectorRows rows(detections.ptr(), detectors_, sdim_native::kMoreRows);
        if (!rows.ok) return nb::none();
        const auto shots = static_cast<std::size_t>(rows.shots);
        auto& np = sdim_native::numpy_out_detail::numpy();
        void* data = nullptr;
        nb::object out = nb::steal(np.empty(np.i64, 2, shots, observables_, data));
        if (!out.is_valid()) throw nb::python_error();
        auto* predicted = static_cast<int64_t*>(data);
        std::unique_ptr<Work> work = pool_.take();
        if (!work) work = std::make_unique<Work>(T);
        if (rows.bytes() <= sdim_native::kKeepGilBytes) {
            solve(rows, *work, predicted);
        } else {
            nb::gil_scoped_release release;
            solve(rows, *work, predicted);
        }
        shots_.fetch_add(rows.shots, std::memory_order_relaxed);
        left_.fetch_add(static_cast<int64_t>(work->left.size()), std::memory_order_relaxed);
        bool done = true;
        if (!work->left.empty()) {
            done = ask(owner.attr("_rows_graph"), *work, predicted);
            more_nodes_.store(0, std::memory_order_relaxed);
            more_links_.store(0, std::memory_order_relaxed);
        }
        pool_.give_back(std::move(work));
        return done ? out : nb::none();
    }

    // The share of all shots so far that were left to PyMatching.
    double share() const {
        const int64_t shots = shots_.load(std::memory_order_relaxed);
        return shots > 0 ? static_cast<double>(left_.load(std::memory_order_relaxed)) / static_cast<double>(shots) : 0.0;
    }

    // Whether the last shots were left to PyMatching, so that the next ones go there at once.
    bool leaves() const { return in_a_row_.load(std::memory_order_relaxed) >= kInARow; }

  private:
    // After so many left shots in a row only one shot of kEvery is tried. Every way predicts the same,
    // so it does not matter how threads share the counts.
    static constexpr int32_t kInARow = 3;
    static constexpr uint32_t kEvery = 32;
    mutable std::atomic<int32_t> in_a_row_{0};
    mutable std::atomic<uint32_t> passed_{0};
    mutable std::atomic<int64_t> shots_{0}, left_{0};    // so far, and those left to PyMatching
    // What is left of the work that PyMatching's graph is worth, for the shots that pass their own bounds.
    mutable std::atomic<int64_t> more_nodes_{0}, more_links_{0};

    bool tries() const { return !leaves() || passed_.fetch_add(1, std::memory_order_relaxed) % kEvery == kEvery - 1; }

    struct Work {
        explicit Work(const MatchTables* tables) {
            if (tables == nullptr) return;
            matcher.emplace(*tables);
            matcher->bound();
        }
        std::optional<Matcher> matcher;
        std::vector<int32_t> events, active;
        std::vector<int64_t> left;      // the shots for PyMatching
        std::vector<uint8_t> packed;    // and their bit-packed rows
    };

    std::size_t width() const { return (matchable_.size() + 7) / 8; }

    void solve(const sdim_native::DetectorRows& rows, Work& work, int64_t* predicted) const {
        work.left.clear();
        work.packed.clear();
        const bool reduce = T != nullptr && T->skipping();
        // Most rows have no event and predict zero.
        std::fill_n(predicted, static_cast<std::size_t>(rows.shots) * observables_, int64_t{0});
        for (int64_t s = 0; s < rows.shots; ++s, predicted += observables_) {
            work.events.clear();
            rows.read(s, [&](const auto* row, bool boolean) {
                sdim_native::nonzero_residues(row, boolean, static_cast<int64_t>(matchable_.size()), 2, [&](int64_t t, int64_t) {
                    if (matchable_[t] != 0) work.events.push_back(static_cast<int32_t>(t));
                });
            });
            if (work.events.empty()) continue;
            uint64_t mask = 0;
            int64_t weight = 0;
            // Keep the complete list for ask(), even if a retained part has a tie.
            // The full event count still chooses between the local solver and PyMatching.
            const bool project = reduce && static_cast<int64_t>(work.events.size()) <= most_;
            if (project) {
                work.active.clear();
                for (const int32_t t : work.events)
                    if (!T->skip[t]) work.active.push_back(t);
            }
            const auto& events = project ? work.active : work.events;
            const auto k = static_cast<int64_t>(events.size());
            bool solved = k == 0;
            if (!solved && T != nullptr && k <= most_ && tries()) {
                const int64_t nodes = more_nodes_.load(std::memory_order_relaxed), links = more_links_.load(std::memory_order_relaxed);
                work.matcher->allow(nodes, links);
                solved = work.matcher->solve(static_cast<int32_t>(k), events.data(), mask, weight);
                if ((nodes | links) != 0) {
                    const auto [node_left, link_left] = work.matcher->allowed();
                    if (node_left < nodes) more_nodes_.store(node_left, std::memory_order_relaxed);
                    if (link_left < links) more_links_.store(link_left, std::memory_order_relaxed);
                }
                if (!solved)
                    in_a_row_.fetch_add(1, std::memory_order_relaxed);
                else if (in_a_row_.load(std::memory_order_relaxed) != 0)
                    in_a_row_.store(0, std::memory_order_relaxed);
            }
            if (solved) {
                for (std::size_t o = 0; o < observables_; ++o) predicted[o] = o < 64 ? static_cast<int64_t>((mask >> o) & 1u) : 0;
                continue;
            }
            work.left.push_back(s);
            work.packed.resize(work.packed.size() + width(), 0);
            uint8_t* to = work.packed.data() + work.packed.size() - width();
            for (const int32_t t : work.events) to[t >> 3] = static_cast<uint8_t>(to[t >> 3] | (1u << (t & 7)));
        }
    }

    // PyMatching's predictions of the left shots begin .. end - 1.  False when it returned something else.
    bool ask(nb::handle matching, const Work& work, int64_t* predicted, std::size_t begin, std::size_t end) const {
        auto& np = sdim_native::numpy_out_detail::numpy();
        void* data = nullptr;
        nb::object packed = nb::steal(np.empty(np.u8, 2, end - begin, width(), data));
        if (!packed.is_valid()) throw nb::python_error();
        std::copy_n(work.packed.data() + begin * width(), (end - begin) * width(), static_cast<uint8_t*>(data));
        PyObject* args[3] = {matching.ptr(), packed.ptr(), Py_True};
        nb::object found = nb::steal(PyObject_VectorcallMethod(name_.ptr(), args, 2, keywords_.ptr()));
        if (!found.is_valid()) {
            if (!PyErr_ExceptionMatches(PyExc_ValueError)) throw nb::python_error();
            PyErr_Clear();
            // Odd parity in a component without a boundary: that shot predicts no shift.
            if (end - begin == 1) {
                std::fill_n(predicted + static_cast<std::size_t>(work.left[begin]) * observables_, observables_, int64_t{0});
                return true;
            }
            for (std::size_t i = begin; i < end; ++i)
                if (!ask(matching, work, predicted, i, i + 1)) return false;
            return true;
        }
        U8In2 bits;
        if (!nb::try_cast(found, bits, false) || bits.shape(0) != end - begin || bits.shape(1) < observables_) return false;
        for (std::size_t i = begin; i < end; ++i)
            for (std::size_t o = 0; o < observables_; ++o)
                predicted[static_cast<std::size_t>(work.left[i]) * observables_ + o] = bits.data()[(i - begin) * bits.shape(1) + o];
        return true;
    }
    bool ask(nb::handle matching, const Work& work, int64_t* predicted) const {
        return ask(matching, work, predicted, 0, work.left.size());
    }

    nb::object held_;
    const MatchTables* T;
    std::vector<uint8_t> matchable_;
    int64_t detectors_;
    std::size_t observables_;
    int64_t most_;
    nb::object name_, keywords_;
    sdim_native::WorkPool<Work> pool_;
};

// The tables of a decoder at q = 2 for the loop of sample_decode.cpp.
struct MatchShots {
    nb::object held;
    const MatchTables* tables;
    std::vector<uint8_t> matchable;     // by node, whether its events count
    int64_t detectors, observables;

    MatchShots(nb::object of, U8In1 nodes, int64_t detectors, int64_t observables)
        : held(std::move(of)), tables(nb::cast<const MatchTables*>(held)), matchable(nodes.data(), nodes.data() + nodes.shape(0)),
          detectors(detectors), observables(observables) {
        const auto n = static_cast<int64_t>(matchable.size());
        if (!tables->usable || tables->n != n || detectors < n || observables < 1 || observables > 64)
            throw std::invalid_argument("MatchShots: tables that cannot be used, or sizes that do not match");
        // Only our native attempt uses this copy. Discards and shots left to
        // PyMatching still see the entire row drawn by sample_decode.
        if (tables->skipping()) {
            for (std::size_t i = 0; i < matchable.size(); ++i) {
                if (tables->skip[i]) matchable[i] = 0;
            }
        }
    }
};

// Predicts what decode_match_sparse does.
class MatchDecoder final : public sdim_native::ShotDecoder {
  public:
    explicit MatchDecoder(const MatchShots& shots)
        : S(shots), matcher_(*shots.tables), all_(std::all_of(shots.matchable.begin(), shots.matchable.end(), [](uint8_t x) { return x != 0; })) {}
    bool decode(const int64_t* detectors, const uint32_t*, std::size_t n, int64_t* out) override {
        if (n > static_cast<std::size_t>(kMaxEvents)) return false;
        if (events_.size() < n) events_.resize(n);
        const auto nodes = static_cast<int64_t>(S.matchable.size());
        std::size_t k = 0;
        for (std::size_t i = 0; i < n && detectors[i] < nodes; ++i) {
            events_[k] = static_cast<int32_t>(detectors[i]);
            k += all_ || S.matchable[static_cast<std::size_t>(detectors[i])] != 0;
        }
        uint64_t mask = 0;
        int64_t weight = 0;
        if (k != 0 && !matcher_.solve(static_cast<int32_t>(k), events_.data(), mask, weight)) return false;
        for (int64_t o = 0; o < S.observables; ++o) out[o] = static_cast<int64_t>((mask >> o) & 1u);
        return true;
    }

  private:
    const MatchShots& S;
    Matcher matcher_;
    bool all_;
    std::vector<int32_t> events_;
};

}  // namespace

namespace sdim_native {

bool match_decoder(nb::handle tables, DecoderKind& out) {
    if (!nb::isinstance<MatchShots>(tables)) return false;
    const auto* const shots = nb::cast<const MatchShots*>(tables);
    out.q = 2, out.detectors = shots->detectors, out.observables = shots->observables;
    out.make = [shots] { return std::make_unique<MatchDecoder>(*shots); };
    return true;
}

void bind_decode_match(nb::module_& m) {
    nb::class_<MatchShots>(m, "MatchShots")
        .def(nb::init<nb::object, U8In1, int64_t, int64_t>(), "tables"_a, "matchable"_a.noconvert(), "detectors"_a, "observables"_a);
    nb::class_<MatchTables>(m, "MatchTables")
        .def_prop_ro("has_unread", [](const MatchTables& t) { return !t.skip.empty(); })
        .def("_allow_unread", [](MatchTables& t) { t.allow_skip.store(true, std::memory_order_relaxed); })
        .def_ro("usable", &MatchTables::usable, "Whether decode_match tries any shot with these tables.")
        .def_rw("guarded", &MatchTables::guarded, "Whether shots that PyMatching may not return from are left. Set it before the first shot.")
        .def_ro("depth", &MatchTables::depth, "The longest distance from the boundary, in mean edge weights, inf without a way there.")
        .def_ro("weights", &MatchTables::weights, "The number of different edge weights, at most 5.")
        .def_prop_ro("entries", [](const MatchTables& t) { return t.near.size(); }, "The length of all lists.");
    nb::class_<MatchRows>(m, "MatchRows")
        .def(nb::init<nb::object, U8In1, int64_t, int64_t, int64_t, bool>(), "tables"_a.none(), "matchable"_a.noconvert(),
             "num_detectors"_a, "num_observables"_a, "most"_a = kMaxEvents, "graph"_a = true)
        .def_prop_ro("leaves", &MatchRows::leaves, "Whether the last shots were all left to PyMatching.")
        .def_prop_ro("share", &MatchRows::share, "The share of the shots so far that were left to PyMatching.")
        .def("__call__", &MatchRows::decode, "detections"_a.none(), "owner"_a,
             "The predictions of a few shots from their dense detector values, or None when Python must decode them.");
    m.def("match_tables", &make_tables, "n"_a, "wide"_a.noconvert(), "ball_ptr"_a.noconvert(),
          "ball_node"_a.noconvert(), "ball_dist"_a.noconvert(), "radius"_a.noconvert(), "cycle"_a, "p"_a.noconvert(),
          "to_boundary"_a.noconvert(), "wint"_a.noconvert(), "masks"_a.noconvert(), "adj_start"_a.noconvert(),
          "adj_other"_a.noconvert(), "adj_edge"_a.noconvert(), nb::rv_policy::take_ownership,
          "The tables of decode_match, from those of shepherd's _certify.tables and the decoder's graph.");
    m.def("_matching_masks", &matching_masks, "edge_obs"_a.noconvert(),
          "The low bits of each row as one word.");
    m.def("_match_tables_masks", &local_from_masks, "n"_a, "edge_u"_a.noconvert(), "edge_v"_a.noconvert(),
          "weight"_a.noconvert(), "masks"_a.noconvert(), "parts"_a, nb::rv_policy::take_ownership,
          "Local tables from the labels of an existing graph.");
    m.def("_saved_match_tables", &saved_local_tables, "n"_a, "edge_u"_a.noconvert(), "edge_v"_a.noconvert(),
          "weight"_a.noconvert(), "edge_obs"_a.noconvert(), "parts"_a,
          "Local tables with a packed copy of the binary edges, or None for the copy if unusable.");
    m.def("_match_tables_first", &make_local_tables<false>, "n"_a, "edge_u"_a.noconvert(), "edge_v"_a.noconvert(),
          "weight"_a.noconvert(), "edge_obs"_a.noconvert(), nb::rv_policy::take_ownership,
          "Local tables without a component search, for short calls.");
    m.def("match_tables_local", &make_local_tables<true>, "n"_a, "edge_u"_a.noconvert(), "edge_v"_a.noconvert(),
          "weight"_a.noconvert(), "edge_obs"_a.noconvert(), nb::rv_policy::take_ownership,
          "Tables of decode_match whose lists are made around the events of a shot, for the first shots.");
    m.def("decode_match_sparse", &decode_match_sparse, "tables"_a, "offsets"_a.noconvert(),
          "events"_a.noconvert(), "packed"_a.noconvert(), "out"_a.noconvert(), "rest"_a.noconvert(),
          "predictions"_a = false,
          "Solve sorted event lists and pack the unresolved shots for PyMatching.");
    m.def("decode_match", &decode_match, "tables"_a, "src"_a.noconvert(), "keep"_a.noconvert(),
          "packed"_a.noconvert(), "out"_a.noconvert(), "rest"_a.noconvert(), "weights"_a.noconvert(), "booleans"_a = false,
          "Predicts every shot whose minimum-weight corrections all move the same observables, and packs the "
          "others for PyMatching; returns the number of those.");
}

}  // namespace sdim_native
