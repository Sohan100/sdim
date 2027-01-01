// The events that can have a say in a tie of PyMatching's (shepherd/decoders/_folded.py, native/folded-decoder-graph.md).
//
// All regions of PyMatching grow at once, and one that gets to the boundary stops there. So a region never reaches further from an
// event than the boundary is. The detectors within that distance are the reach of the event. A region looks at the detectors that
// it covers and at the other ends of their edges. So two events have nothing to do with each other when no detector is in both
// reaches and no edge goes from one to the other, however long that edge is. The events that a tie depends on are those that can be
// got to from it by such steps. The search looks for them on the graph of a few passes. It gives up on a tie when it comes to a
// detector whose edges there may not be those of the whole graph.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "interrupt.hpp"
#include "numpy_out.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// (passes to move, offsets, detectors): the events for each tie, as detectors of the graph, and how many passes to move them by.
// -1 is a tie that this graph is too short for.
//
// `start`, `other` and `length` are the graph's edges by detector, with their lengths in PyMatching's whole numbers. An `other`
// outside of the detectors is the boundary. Row 0 of `near` has the distances to the boundary of a graph that begins with the
// whole one, row 2 of one that ends with it and row 1 of one between, -1 where there is none. No detector is further away than `most`.
// `place` is (detectors of a pass, passes that the whole graph has more, lo, hi): the detectors lo to hi stand for those of every pass.
// Shot s has the detectors ptr[s] to ptr[s + 1] of `det`, and tie t is in shot[t] and has tie_ptr[t] to tie_ptr[t + 1] of `tie_det`.
nb::tuple tie_events(I64In1 start, I64In1 other, I64In1 length, I64In2 near, int64_t most, I64In1 place, I64In1 ptr, I64In1 det,
                     I64In1 shot, I64In1 tie_ptr, I64In1 tie_det) {
    const auto n = static_cast<int64_t>(start.shape(0)) - 1;
    if (n < 1 || near.shape(0) != 3 || static_cast<int64_t>(near.shape(1)) != n || place.shape(0) != 4 || place(0) < 1 || place(1) < 0 ||
        other.shape(0) != length.shape(0) || start(static_cast<std::size_t>(n)) != static_cast<int64_t>(other.shape(0)) || ptr.shape(0) < 1 ||
        tie_ptr.shape(0) != shot.shape(0) + 1)
        throw std::invalid_argument("tie_events: the arrays do not fit together");
    const int64_t step = place(0), further = place(1), lo = place(2), hi = place(3);
    std::vector<int64_t> moved, offsets{0}, out;
    {
        nb::gil_scoped_release released;
        Interrupt interrupt;
        constexpr int64_t kNone = std::numeric_limits<int64_t>::min();
        // Twice what an event has left of its way to the boundary at each detector, for the event with the most. The detectors
        // from 0 on are in reach, and one next to them has at least -1.
        std::vector<int64_t> left(static_cast<std::size_t>(n), kNone), seen;
        std::vector<char> in(static_cast<std::size_t>(n), 0);
        for (std::size_t t = 0; t < shot.shape(0); ++t) {
            const int64_t *tie = tie_det.data() + tie_ptr(t), *tie_end = tie_det.data() + tie_ptr(t + 1);
            const auto s = static_cast<std::size_t>(shot(t));
            const int64_t *from = det.data() + ptr(s), *to = det.data() + ptr(s + 1);
            const std::size_t base = out.size();
            int64_t passes = -1;
            if (tie != tie_end) {
                const int64_t middle = tie[0] + (tie_end[-1] - tie[0]) / 2;
                passes = std::clamp<int64_t>((middle - n / 2) / step, 0, further);
                const int64_t shift = passes * step, low = passes == 0 ? 0 : lo, high = passes == further ? n : hi;
                const int64_t* const way = near.data() + n * (passes == 0 ? 0 : passes == further ? 2 : 1);
                std::priority_queue<std::pair<int64_t, int64_t>> queue;
                const auto reach = [&](int64_t v, int64_t value) {
                    int64_t& held = left[static_cast<std::size_t>(v)];
                    if (value <= held) return;
                    if (held == kNone) seen.push_back(v);
                    held = value;
                    queue.emplace(value, v);
                };
                bool fits = true;
                const auto add = [&](int64_t v) {
                    if (v < low || v >= high || way[v] < 0) {
                        fits = false;
                    } else if (!in[static_cast<std::size_t>(v)]) {
                        in[static_cast<std::size_t>(v)] = 1;
                        out.push_back(v);
                        reach(v, 2 * way[v]);
                    }
                };
                for (const int64_t* e = tie; e != tie_end && fits; ++e) add(*e - shift);
                while (fits && !queue.empty() && queue.top().first >= -2 * most - 1) {
                    const auto [value, v] = queue.top();
                    queue.pop();
                    if (value != left[static_cast<std::size_t>(v)]) continue;
                    if (v < low || v >= high) {
                        fits = false;
                        break;
                    }
                    if (!in[static_cast<std::size_t>(v)] && std::binary_search(from, to, v + shift) && (way[v] < 0 || value + 2 * way[v] >= -1)) {
                        add(v);
                        if (!fits) break;
                    }
                    const int64_t now = left[static_cast<std::size_t>(v)];
                    const auto first = static_cast<std::size_t>(start(static_cast<std::size_t>(v)));
                    const auto past = static_cast<std::size_t>(start(static_cast<std::size_t>(v) + 1));
                    for (std::size_t k = first; k < past; ++k) {
                        if (other(k) < 0 || other(k) >= n) continue;
                        const int64_t next = now - 2 * length(k);
                        reach(other(k), now >= 0 ? std::max<int64_t>(next, -1) : next);
                    }
                }
                interrupt(seen.size() + 1);
                for (const int64_t v : seen) left[static_cast<std::size_t>(v)] = kNone, in[static_cast<std::size_t>(v)] = 0;
                seen.clear();
                if (!fits) {
                    passes = -1;
                    out.resize(base);
                }
                std::sort(out.begin() + static_cast<std::ptrdiff_t>(base), out.end());
            }
            moved.push_back(passes);
            offsets.push_back(static_cast<int64_t>(out.size()));
        }
    }
    return nb::make_tuple(numpy_array<int64_t>(std::move(moved)), numpy_array<int64_t>(std::move(offsets)), numpy_array<int64_t>(std::move(out)));
}

}  // namespace

void bind_tie_events(nb::module_& m) {
    m.def("tie_events", &tie_events, "start"_a, "other"_a, "length"_a, "near"_a, "most"_a, "place"_a, "ptr"_a, "det"_a, "shot"_a,
          "tie_ptr"_a, "tie_det"_a);
}

}  // namespace sdim_native
