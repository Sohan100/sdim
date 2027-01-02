// Exact matching on the graph of a few passes, for shepherd's `FoldedMatching`
// (shepherd/src/shepherd/decoders/_folded.py): `MatchSlider`, with the solver of match_kernel.hpp.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#include "folded_unread.hpp"
#include "interrupt.hpp"
#include "match_kernel.hpp"
#include "numpy_out.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace sdim_native::matching;
using sdim_native::FoldedUnread;
using sdim_native::Interrupt;

namespace {

using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64Out1 = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Out2 = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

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
    int64_t most = 0;               // and twice the largest

    MatchLevel(const MatchTables& t, int64_t k, int64_t from, int64_t to)
        : tables(&t), passes(k), lo(from), hi(to), below(away(t, 0, from)), above(away(t, to, t.n)) {
        for (const Arc& arc : t.arcs) {
            least = std::min<int64_t>(least, arc.dist);
            most = std::max<int64_t>(most, arc.dist);
        }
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
        std::vector<int64_t> shot, level, offset, weight, mask, ptr{0}, det;
    };
    // What became of a shot. Only kLongerGraph asks for a longer graph. The others are for the caller to
    // decode otherwise: a distance or a search past the integers of `Matcher`, lists that end before
    // a dual, too many events in one solve, and an event without a partner or a boundary in the model.
    enum Status { kDone = 0, kLongerGraph = 1, kTooFar = 2, kListsEnd = 3, kTooManyEvents = 4, kAlone = 5 };

    // The events that `unread` marks are left out, for a caller that needs the predictions only.
    MatchSlider(const MatchFold& fold, const std::vector<MatchLevel>& levels, const FoldedUnread* unread)
        : F(fold), levels_(levels), unread_(unread) {
        for (const MatchLevel& level : levels) {
            matchers_.push_back(std::make_unique<Matcher>(*level.tables));
            matchers_.back()->try_harder();
            slots_.emplace_back(static_cast<std::size_t>(level.tables->n), -1);
        }
    }

    // Parts of the weight `leaves` or more are left to the caller even if one class is proven. 0 leaves all of them.
    Status decode(const int64_t* det, int64_t count, int64_t shot, int64_t leaves, uint64_t& mask, Pending& pending) {
        det_.clear();
        for (int64_t e = 0; e < count; ++e)
            if (!(unread_ && unread_->steps(det[e])) && matchable(det[e])) det_.push_back(det[e]);
        const std::size_t n = det_.size();
        if (n >= static_cast<std::size_t>(INT32_MAX)) return kTooManyEvents;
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
            if (record.sure && !weighs(record, leaves)) mask ^= record.mask;
            else leave(record, shot, pending);
        }
        return kDone;
    }

    int64_t taken_back() const { return taken_back_; }
    int64_t windows() const { return windows_; }
    int64_t again() const { return again_; }

  private:
    // Parts from this weight on have the observables of a matching even if they are not proven, for a caller
    // that cannot leave them to PyMatching, whose clock ends at 2 ** 31.
    static constexpr int64_t kHeavy = int64_t(1) << 30;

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
        bool past;               // whether a dual got as far as `solve` lets it
        bool open;               // whether an event may still be without a partner
        bool reaches;            // whether one of its events has a path to the boundary (`solve`)
        int32_t count;
        std::vector<int32_t> events;
    };

    const MatchFold F;
    const std::vector<MatchLevel>& levels_;
    const FoldedUnread* const unread_;
    std::vector<std::unique_ptr<Matcher>> matchers_;
    std::vector<std::vector<int32_t>> slots_;    // the place in group_ of a detector of a level, or -1
    std::vector<int64_t> det_;
    std::vector<int64_t> dual_;                  // by event, those of its record
    std::vector<int32_t> record_;
    std::vector<Record> records_;
    std::vector<int32_t> held_;
    std::vector<int32_t> group_, wait_, node_, name_;
    std::vector<std::vector<int32_t>> again_groups_;    // of this window, still to be decoded again
    std::vector<int64_t> cap_;
    std::vector<uint8_t> reaches_;
    std::vector<Part> parts_;
    int64_t highest_ = -1;       // the last detector of any record
    int64_t largest_ = 0;        // the largest dual of any record
    bool gathers_ = true;        // whether `gather` may take the events that wait
    int32_t read_ = 0;           // the events before it have been in a window
    int64_t taken_back_ = 0, windows_ = 0, again_ = 0;
    Interrupt interrupt_;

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

    // Solves the events of group_ at one place of a level, and gives parts_ and dual_. No failure of it
    // would end on a longer graph, whose ends the duals do not reach here either.
    // No dual grows above kFarthest, half of the longest list, and without a boundary not above `radius`.
    Status solve(int32_t at, int64_t offset, int64_t radius) {
        parts_.clear();
        if (group_.size() > static_cast<std::size_t>(kMaxEvents)) return kTooManyEvents;
        interrupt_(group_.size());
        const MatchLevel& level = levels_[at];
        Matcher& matcher = *matchers_[at];
        const int64_t shift = offset * F.detectors;
        const int64_t none_below = offset == 0 ? kInf : 0, none_above = offset == last_offset(level) ? kInf : 0;
        const int32_t k = static_cast<int32_t>(group_.size());
        node_.resize(group_.size());
        cap_.resize(group_.size());
        reaches_.resize(group_.size());
        for (int32_t i = 0; i < k; ++i) {
            const int64_t node = det_[group_[i]] - shift;
            node_[i] = static_cast<int32_t>(node);
            // A dual of half the way to the detectors that do not repeat is not used anyway.
            const int64_t clear = std::min(std::max(none_below, level.below[node]),
                                           std::max(none_above, level.above[node]));
            const int64_t half = clear / 2;
            // Whether the event has a path to the boundary in the whole model, as far as this graph can tell. A
            // path through detectors that do not repeat may not be there in the model, or not at this place.
            reaches_[i] = level.tables->nodes[node].m1 < std::min(clear, kFar);
            cap_[i] = std::min(half + (half & 1), reaches_[i] ? kFarthest : radius);
        }
        const int64_t failed = matcher.solve_parts(k, node_.data(), cap_.data());
        if (failed != 0) return failed == kPastLists ? kListsEnd : kTooFar;
        name_.assign(static_cast<std::size_t>(k), -1);
        for (int32_t i = 0; i < k; ++i) {
            int32_t& name = name_[matcher.part(i)];
            if (name < 0) {
                name = static_cast<int32_t>(parts_.size());
                parts_.push_back({true, true, false, false, false, false, 0, {}});
            }
            Part& part = parts_[name];
            part.events.push_back(i);
            part.count += 1;
            part.reaches = part.reaches || reaches_[i];
            const int64_t dual = matcher.dual(i);
            dual_[group_[i]] = dual;
            part.past = part.past || dual >= (reaches_[i] ? kFarthest : radius);
            part.low = part.low && !part.past && clear_below(level, offset, node_[i], 2 * dual);
            part.high = part.high && !part.past && clear_above(level, offset, node_[i], 2 * dual);
        }
        // A dual that stopped at the radius may leave two events of a part without a partner, so an even number
        // of them does not mean that the part is done.
        for (Part& part : parts_) part.open = part.past || (!part.reaches && part.count % 2 == 1);
        return kDone;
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

    bool weighs(const Record& record, int64_t least) const {
        if (least == INT64_MAX) return false;
        int64_t weight = 0;
        for (int32_t k = record.begin; k < record.end; ++k) weight += dual_[held_[k]];
        return weight >= least;
    }

    bool living(int32_t e) const { return record_[e] >= 0 && records_[record_[e]].alive; }

    void keep(const Part& part, int32_t at, int64_t offset) {
        Record record{true, true, at, static_cast<int32_t>(held_.size()), 0, offset, 0};
        Matcher& matcher = *matchers_[at];
        record.sure = matcher.part_prediction(matcher.part(part.events.front()), record.mask);
        for (const int32_t i : part.events) {
            const int32_t e = group_[i];
            record_[e] = static_cast<int32_t>(records_.size());
            held_.push_back(e);
            highest_ = std::max(highest_, det_[e]);
            largest_ = std::max(largest_, dual_[e]);
        }
        if (!record.sure) {
            int64_t weight = 0;
            for (const int32_t i : part.events) weight += dual_[group_[i]];
            if (weight >= kHeavy) {
                matcher.read_matching();
                matcher.part_prediction(matcher.part(part.events.front()), record.mask);
            }
        }
        record.end = static_cast<int32_t>(held_.size());
        records_.push_back(record);
    }

    // Takes back the records that group_ meets and adds their events to it. False when it meets none.
    bool take_back(int32_t at, int64_t offset) {
        std::vector<int32_t> met;
        each_meeting(at, offset, [&](int32_t, int32_t r) { met.push_back(r); });
        for (const int32_t r : met) {
            if (!records_[r].alive) continue;
            records_[r].alive = false;
            ++taken_back_;
            group_.insert(group_.end(), held_.begin() + records_[r].begin, held_.begin() + records_[r].end);
        }
        return !met.empty();
    }

    int64_t first_radius() const { return std::min(4 * levels_[0].most, kFarthest); }

    // Solves group_ together with every record that it meets, and keeps the parts. An odd part without a path to
    // a boundary has its partner elsewhere, and its duals would grow until they reach the ends of the graph. So
    // the duals of such events stop at a radius. If a part is open then, it takes in what is near, and only if
    // that is nothing the radius grows. `late(det)` says whether a part that starts at a detector may wait for
    // the next window.
    template <class L>
    Status settle(L&& late) {
        int64_t radius = first_radius();
        int32_t from = 0;
        bool defers = true;
        // Every round adds events, puts some off, doubles the radius, or starts again, once for the events that
        // wait and once for each longer graph. So this bound is never reached. It is there so that an error in
        // these rules costs time and does not take forever.
        const int64_t rounds = 4 * static_cast<int64_t>(det_.size()) + 128 * static_cast<int64_t>(levels_.size() + 1);
        for (int64_t round = 0; round < rounds; ++round) {
            std::sort(group_.begin(), group_.end());
            again_ += static_cast<int64_t>(group_.size());
            const int64_t first = det_[group_.front()], last = det_[group_.back()];
            int32_t at = from;
            int64_t offset = 0;
            bool open = false;
            for (;; ++at) {
                if (at == static_cast<int32_t>(levels_.size())) return kLongerGraph;
                const MatchLevel& level = levels_[at];
                offset = middle(level, first, last);
                if (first < low(level, offset) || last >= high(level, offset)) continue;
                const Status status = solve(at, offset, radius);
                if (status != kDone) return status;
                bool inside = true;
                open = false;
                for (const Part& part : parts_) {
                    if (part.past && part.reaches && radius == kFarthest) return kListsEnd;
                    inside = inside && (part.past || (part.low && part.high));
                    open = open || part.open;
                }
                if (inside) break;
            }
            if (take_back(at, offset)) continue;
            if (!open) {
                for (const Part& part : parts_) keep(part, at, offset);
                return kDone;
            }
            if (gather(first, last, span(2 * radius))) continue;
            // An open part that starts late waits for events that have not been read.
            std::vector<int32_t> left;
            bool waits = false;
            for (const Part& part : parts_) {
                const bool goes = defers && read_ < static_cast<int32_t>(det_.size()) && part.open &&
                                  late(det_[group_[part.events.front()]]);
                for (const int32_t i : part.events) (goes ? wait_ : left).push_back(group_[i]);
                waits = waits || goes;
            }
            if (waits) {
                std::sort(wait_.begin(), wait_.end());
                group_.swap(left);
                if (group_.empty()) return kDone;
                gathers_ = false;
                continue;
            }
            if (radius < kFarthest) {
                radius = std::min(2 * radius, kFarthest);
                continue;
            }
            // The partner may be among the events that wait.
            if (!wait_.empty() && defers) {
                defers = false;
                gathers_ = true;
                radius = first_radius();
                continue;
            }
            // An open part may have its partner in another one, or among the events that are not in this group,
            // further away than the lists reach. An even one has its partners inside, but further apart.
            const auto open_parts = std::count_if(parts_.begin(), parts_.end(), [](const Part& p) { return p.open; });
            const bool even = std::any_of(parts_.begin(), parts_.end(),
                                          [](const Part& p) { return p.past && p.count % 2 == 0; });
            const bool others = !wait_.empty() || read_ < static_cast<int32_t>(det_.size()) ||
                                std::any_of(again_groups_.begin(), again_groups_.end(),
                                            [](const std::vector<int32_t>& events) { return !events.empty(); });
            if (open_parts > 1 || even || others) return kListsEnd;
            // Only an end of the model may join the event to its partner, so a longer graph can help.
            if (levels_[at].passes == F.passes) return kAlone;
            radius = first_radius();
            from = at + 1;
        }
        return kTooFar;
    }

    // Adds the events within `around` of the detectors first .. last that have no record to group_: those that
    // wait, those of the other groups of this window, and the next ones. False when there are none.
    bool gather(int64_t first, int64_t last, int64_t around) {
        const std::size_t before = group_.size();
        const auto take = [&](std::vector<int32_t>& events) {
            const bool near = std::any_of(events.begin(), events.end(), [&](int32_t e) {
                return det_[e] >= first - around && det_[e] <= last + around;
            });
            if (!near) return;
            group_.insert(group_.end(), events.begin(), events.end());
            events.clear();
        };
        if (gathers_) take(wait_);
        for (std::vector<int32_t>& events : again_groups_) take(events);
        const int32_t count = static_cast<int32_t>(det_.size());
        while (read_ < count && det_[read_] <= last + around) group_.push_back(read_++);
        return group_.size() > before;
    }

    Status run() {
        const MatchLevel& level = levels_[0];
        const int32_t count = static_cast<int32_t>(det_.size());
        auto offset_of = [&](int64_t u) {
            const int64_t at = (u - level.lo) / F.detectors - F.margin;
            return std::max<int64_t>(0, std::min(at, last_offset(level)));
        };
        read_ = 0;
        wait_.clear();
        while (read_ < count || !wait_.empty()) {
            const int64_t offset = offset_of(det_[wait_.empty() ? read_ : wait_.front()]);
            const int64_t hi = high(level, offset);
            group_.swap(wait_);
            wait_.clear();
            // `gather` may have read events behind this window.
            if (!group_.empty() && det_[group_.back()] >= hi) {
                const auto behind = std::find_if(group_.begin(), group_.end(), [&](int32_t e) { return det_[e] >= hi; });
                wait_.assign(behind, group_.end());
                group_.erase(behind, group_.end());
            }
            while (read_ < count && det_[read_] < hi) group_.push_back(read_++);
            ++windows_;
            const Status solved = solve(0, offset, first_radius());
            if (solved != kDone) return solved;
            each_meeting(0, offset, [&](int32_t i, int32_t) { parts_[name_[matchers_[0]->part(i)]].meets = true; });
            again_groups_.clear();
            for (const Part& part : parts_) {
                // The next window has to start later than this one.
                const bool waits = !part.high && offset_of(det_[group_[part.events.front()]]) > offset;
                if (!waits && part.low && part.high && !part.meets) {
                    keep(part, 0, offset);
                    continue;
                }
                if (!waits) again_groups_.emplace_back();
                std::vector<int32_t>& to = waits ? wait_ : again_groups_.back();
                for (const int32_t i : part.events) to.push_back(group_[i]);
            }
            std::sort(wait_.begin(), wait_.end());
            for (std::size_t i = 0; i < again_groups_.size(); ++i) {
                if (again_groups_[i].empty()) continue;    // another group took its events
                group_.swap(again_groups_[i]);
                again_groups_[i].clear();
                gathers_ = true;
                const Status status = settle([&](int64_t u) { return offset_of(u) > offset; });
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
        int64_t weight = 0, farthest = 0;
        for (const int32_t e : events) {
            const int64_t node = det_[e] - offset * F.detectors;
            pending.det.push_back(node);
            weight += dual_[e];
            farthest = std::max(farthest, levels_[to].tables->nodes[node].m1);
        }
        pending.weight.push_back(std::min(weight, farthest));
        pending.mask.push_back(static_cast<int64_t>(record.mask));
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

// out: (shots, observables), status: 0 for a shot that is decoded but for its parts in the result, and
// `MatchSlider::Status` for the others.
nb::tuple decode_match_folded(const FoldedMatch& folded, I64In1 shot_ptr, I64In1 events, int64_t leaves, I64Out2 out,
                             I64Out1 status, const FoldedUnread* unread) {
    const int64_t shots = static_cast<int64_t>(status.shape(0)), no = static_cast<int64_t>(out.shape(1));
    const int64_t count = static_cast<int64_t>(events.shape(0));
    const int64_t* ptr = shot_ptr.data();
    if (static_cast<int64_t>(shot_ptr.shape(0)) != shots + 1 || static_cast<int64_t>(out.shape(0)) != shots ||
        no > 64 || ptr[0] != 0 || ptr[shots] != count)
        throw std::invalid_argument("decode_match_folded: arrays of the wrong shape");
    if (unread && unread->size() != folded.fold.size)
        throw std::invalid_argument("decode_match_folded: marks of another model");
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
        MatchSlider slider(folded.fold, folded.levels, unread);
        for (int64_t s = 0; s < shots; ++s) {
            uint64_t mask = 0;
            const auto got = slider.decode(events.data() + ptr[s], ptr[s + 1] - ptr[s], s, leaves, mask, pending);
            status.data()[s] = got;
            for (int64_t o = 0; o < no; ++o) out.data()[s * no + o] = static_cast<int64_t>((mask >> o) & 1u);
        }
        taken_back = slider.taken_back();
        windows = slider.windows();
        again = slider.again();
    }
    return nb::make_tuple(owned_match(std::move(pending.shot)), owned_match(std::move(pending.level)),
                          owned_match(std::move(pending.offset)), owned_match(std::move(pending.weight)),
                          owned_match(std::move(pending.mask)),
                          owned_match(std::move(pending.ptr)), owned_match(std::move(pending.det)), taken_back, windows,
                          again);
}

// The marks for a matching graph: `place` is (lo, hi, detectors of a pass, passes that the whole graph has more).
std::unique_ptr<FoldedUnread> match_folded_unread(I64In1 start, I64In1 other, I64In1 edge, I64In2 obs, I64In1 place) {
    const auto n = static_cast<int64_t>(start.shape(0)) - 1;
    const auto arcs = static_cast<int64_t>(other.shape(0)), edges = static_cast<int64_t>(obs.shape(0));
    if (n < 1 || place.shape(0) != 4 || edge.shape(0) != other.shape(0) || start.data()[0] != 0 || start.data()[n] != arcs)
        throw std::invalid_argument("match_folded_unread: arrays of the wrong shape");
    for (int64_t t = 0; t < n; ++t)
        if (start.data()[t] > start.data()[t + 1]) throw std::invalid_argument("match_folded_unread: invalid offsets");
    for (int64_t k = 0; k < arcs; ++k)
        if (edge.data()[k] < 0 || edge.data()[k] >= edges) throw std::invalid_argument("match_folded_unread: no such edge");
    const int64_t* p = place.data();
    const auto no = static_cast<int64_t>(obs.shape(1));
    auto made = std::make_unique<FoldedUnread>(
        n, p[0], p[1], p[2], p[3], [&](int64_t t) { return start.data()[t]; }, [&](int64_t k) { return other.data()[k]; },
        [&](int64_t k) {
            const int64_t* row = obs.data() + edge.data()[k] * no;
            return std::any_of(row, row + no, [](int64_t x) { return x != 0; });
        });
    if (made->empty()) made.reset();
    return made;
}

// The events of shots in sets that matching above two can decode one by one, for a caller that needs the predictions only: a
// shot is cut between two events that are more than `gap` apart. Those that `unread` marks are left out. Returns
// (offsets, shot, first detector, last detector) of the sets, and the detectors and values that are left.
nb::tuple match_regions(I64In1 shot_ptr, I64In1 events, I64In1 values, int64_t gap, const FoldedUnread* unread) {
    const int64_t shots = static_cast<int64_t>(shot_ptr.shape(0)) - 1, count = static_cast<int64_t>(events.shape(0));
    const int64_t* ptr = shot_ptr.data();
    if (shots < 0 || values.shape(0) != events.shape(0) || ptr[0] != 0 || ptr[shots] != count)
        throw std::invalid_argument("match_regions: arrays of the wrong shape");
    sdim_native::RawArray<int64_t> det(static_cast<std::size_t>(count)), val(static_cast<std::size_t>(count));
    std::vector<int64_t> at{0}, shot, first, last;
    const int64_t size = unread ? unread->size() : std::numeric_limits<int64_t>::max();
    int64_t left = 0;
    {
        nb::gil_scoped_release release;
        for (int64_t s = 0; s < shots; ++s) {
            if (ptr[s + 1] < ptr[s] || ptr[s + 1] > count) throw std::invalid_argument("match_regions: invalid offsets");
            const int64_t begin = left;
            for (int64_t e = ptr[s]; e < ptr[s + 1]; ++e) {
                const int64_t t = events.data()[e];
                if (t < 0 || t >= size) throw std::invalid_argument("match_regions: invalid event list");
                if (unread && unread->steps(t)) continue;
                if (left == begin || t - det[left - 1] > gap) {
                    if (left != begin) last.push_back(det[left - 1]), at.push_back(left);
                    shot.push_back(s);
                    first.push_back(t);
                }
                det[left] = t;
                val[left++] = values.data()[e];
            }
            if (left != begin) last.push_back(det[left - 1]), at.push_back(left);
        }
    }
    return nb::make_tuple(owned_match(std::move(at)), owned_match(std::move(shot)), owned_match(std::move(first)),
                          owned_match(std::move(last)), sdim_native::numpy_array(std::move(det), static_cast<std::size_t>(left)),
                          sdim_native::numpy_array(std::move(val), static_cast<std::size_t>(left)));
}

// The events of shots that `unread` does not mark, as (offsets, detectors, values).
nb::tuple match_read_events(I64In1 shot_ptr, I64In1 events, I64In1 values, const FoldedUnread& unread) {
    const int64_t shots = static_cast<int64_t>(shot_ptr.shape(0)) - 1, count = static_cast<int64_t>(events.shape(0));
    const int64_t* ptr = shot_ptr.data();
    if (shots < 0 || values.shape(0) != events.shape(0) || ptr[0] != 0 || ptr[shots] != count)
        throw std::invalid_argument("match_read_events: arrays of the wrong shape");
    sdim_native::RawArray<int64_t> det(static_cast<std::size_t>(count)), val(static_cast<std::size_t>(count));
    sdim_native::RawArray<int64_t> at(static_cast<std::size_t>(shots) + 1);
    int64_t left = 0;
    {
        nb::gil_scoped_release release;
        at[0] = 0;
        for (int64_t s = 0; s < shots; ++s) {
            if (ptr[s + 1] < ptr[s] || ptr[s + 1] > count) throw std::invalid_argument("match_read_events: invalid offsets");
            for (int64_t e = ptr[s]; e < ptr[s + 1]; ++e) {
                const int64_t t = events.data()[e];
                if (t < 0 || t >= unread.size()) throw std::invalid_argument("match_read_events: invalid event list");
                det[left] = t;
                val[left] = values.data()[e];
                left += unread.steps(t) == 0;
            }
            at[s + 1] = left;
        }
    }
    return nb::make_tuple(sdim_native::numpy_array(std::move(at), static_cast<std::size_t>(shots) + 1),
                          sdim_native::numpy_array(std::move(det), static_cast<std::size_t>(left)),
                          sdim_native::numpy_array(std::move(val), static_cast<std::size_t>(left)));
}

}  // namespace

namespace sdim_native {

void bind_decode_match_folded(nb::module_& m) {
    nb::class_<FoldedMatch>(m, "FoldedMatch");
    nb::class_<FoldedUnread>(m, "FoldedUnread")
        .def_prop_ro("farthest", &FoldedUnread::farthest)
        .def_prop_ro("marked", &FoldedUnread::marked)
        .def("steps", [](const FoldedUnread& marks, int64_t t) {
            if (t < 0 || t >= marks.size()) throw std::out_of_range("FoldedUnread.steps: no such detector");
            return marks.steps(t);
        }, "detector"_a);
    m.def("match_folded_unread", &match_folded_unread, "start"_a.noconvert(), "other"_a.noconvert(), "edge"_a.noconvert(),
          "obs"_a.noconvert(), "place"_a.noconvert(),
          "The detectors of a model with many equal passes that no observable can see, from a matching graph of a few "
          "passes, or None.");
    m.def("match_regions", &match_regions, "shot_ptr"_a.noconvert(), "events"_a.noconvert(), "values"_a.noconvert(),
          "gap"_a, "unread"_a.none() = nb::none(), "The events of shots in sets with more than `gap` detectors between them.");
    m.def("match_read_events", &match_read_events, "shot_ptr"_a.noconvert(), "events"_a.noconvert(),
          "values"_a.noconvert(), "unread"_a, "The events of shots without those that no observable can see.");
    m.def("folded_match", &make_folded, "tables"_a, "levels"_a.noconvert(), "layout"_a.noconvert(),
          nb::rv_policy::take_ownership, "The graphs of a few passes that decode_match_folded reads.");
    m.def("decode_match_folded", &decode_match_folded, "folded"_a, "shot_ptr"_a.noconvert(), "events"_a.noconvert(),
          "leaves"_a, "out"_a.noconvert(), "status"_a.noconvert(), "unread"_a.none() = nb::none(),
          "Matches the shots of a model with many equal passes on graphs of a few of them; returns the parts "
          "that are left to PyMatching.");
}

}  // namespace sdim_native
