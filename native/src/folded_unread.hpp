// The detectors that no observable can see in a model with many equal passes, found on the graph of a few of them.
//
// A prediction is a sum over the connected parts of the decoder graph. A part whose edges move no observable adds zero to it, so
// calls that need predictions only can leave its events out (unread_parts.hpp does so for a graph that is written out). Here the
// whole graph G has K passes and only the graph S of k passes is at hand. `certified` in shepherd's _folded.py has checked that
// each detector of G has its edges on S: [lo, hi) of S stands for the detectors of the passes, everything before for the start
// of G and everything behind for its end. A part of S says nothing about G on its own. It may end at the end of S and go on in
// G, and it may come to an observable only after many passes, or only in the last one.
//
// So the marks are made for classes of detectors of G. Each detector of the start and of the end is a class of its own, and the
// detectors of the passes that are a whole number of passes apart are one class. Join two classes when an edge of S joins two of
// their detectors. Three facts make a mark right for every K:
//
// 1. Every edge of G joins two detectors of one joined set. Say that the edge has its ends u < v, which are at most `reach`
//    apart, and that hi - lo >= 2 * passes + reach. Move S by whole passes so that u comes into [lo, lo + pass), or as far as it
//    goes, or not at all if u is in the start. Then u and v lie in the part of S that stands for them there, the edge is an edge
//    of S, and its ends in S have the classes of u and v. So each connected part of G lies in one joined set.
// 2. If no edge of a joined set moves an observable, no edge of a part of G inside it does, by the same move.
// 3. A part without a boundary has to stay, as its events can make a shot unsolvable. That a class has an edge to the boundary in
//    some joined set does not say that every detector of G can get there. So each detector has to have a path of its own. Take a
//    pass in the middle of [lo, hi). Paths that stay inside [lo, hi) are there for this pass wherever S is moved to. The
//    detectors before it need a path that stays before hi, with S at the start, and those behind it one that stays behind lo,
//    with S at the end. That covers every detector of G. A joined set with a detector that has no such path stays.
//
// The sets can be larger than the parts of G, for example where a chain runs through all passes and two of its copies never
// meet. Then a detector stays that could go, and the prediction is right all the same.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "u128.hpp"

namespace sdim_native {

class FoldedUnread {
  public:
    // The steps from the detector to the boundary, or 0 when its events have to stay. No detector of its class is further away.
    uint8_t steps(int64_t t) const {
        if (t < front_) return steps_[static_cast<std::size_t>(t)];
        if (t >= end_) return steps_[static_cast<std::size_t>(t - end_ + front_ + pass_)];
        const auto x = static_cast<uint64_t>(t - front_);
        // The remainder of 32-bit numbers by two products (Lemire, Kaser and Kurz, 2019).
        const uint64_t r = x >> 32 ? x % static_cast<uint64_t>(pass_)
                                   : static_cast<uint64_t>((U128(factor_ * x) * U128(static_cast<uint64_t>(pass_))) >> 64);
        return steps_[static_cast<std::size_t>(front_) + static_cast<std::size_t>(r)];
    }
    bool empty() const { return steps_.empty(); }
    // The detectors of G.
    int64_t size() const { return size_; }
    // No more detectors of G than this are marked, counted in whole passes, and no more of `span` detectors in a row.
    int64_t marked() const { return marked_; }
    int64_t marked_within(int64_t span) const { return std::min(marked_, (span / pass_ + 2) * per_pass_ + at_ends_); }
    // So many detectors in a row have no more than `marked` of them.
    int64_t span_of(int64_t marked) const { return std::max<int64_t>(0, (marked - at_ends_) / std::max<int64_t>(per_pass_, 1) - 2) * pass_; }
    // The furthest apart that an edge joins two detectors.
    int64_t reach() const { return reach_; }
    int64_t farthest() const { return farthest_; }

    // The graph S: the other ends across[begin[t] .. begin[t + 1]) of the edges of detector t, outside of [0, n) for the
    // boundary, and moves(k) says whether the edge at place k moves an observable or has to stay for another reason.
    // `passes` is how many passes G has more than S.
    template <class Begin, class Across, class Moves>
    FoldedUnread(int64_t n, int64_t lo, int64_t hi, int64_t pass, int64_t passes, const Begin& begin, const Across& across,
                 Moves&& moves) {
        if (n < 1 || n > std::numeric_limits<int32_t>::max() || lo < 0 || hi > n || lo >= hi || pass < 1 || passes < 0 ||
            passes > (std::numeric_limits<int64_t>::max() / 4 - n) / pass)
            throw std::invalid_argument("folded_unread: no such graph");
        size_ = n + passes * pass;
        if (passes == 0) lo = n, hi = n, pass = 1;      // all of G is at hand, and each detector is a class
        front_ = lo, pass_ = pass, end_ = hi + passes * pass;
        factor_ = std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(pass) + 1;
        const bool folds = passes > 0;
        if (folds && pass > (hi - lo) / 2) return;      // too short for fact 1, before anything is made for each class
        const auto class_of = [&](int64_t t) {
            return static_cast<int32_t>(t < lo ? t : t >= hi ? t - hi + lo + pass : lo + (t - lo) % pass);
        };
        // The joined sets: the next class on the way to the root, and for a root minus the number of its classes.
        const std::size_t classes = static_cast<std::size_t>(lo + (folds ? pass : 0) + n - hi);
        std::vector<int32_t> above(classes, -1);
        std::vector<uint8_t> stays(classes, 0);
        const auto root = [&](int32_t c) {
            while (above[c] >= 0) {
                if (above[above[c]] >= 0) above[c] = above[above[c]];
                c = above[c];
            }
            return c;
        };
        std::vector<int32_t> name(static_cast<std::size_t>(n));
        for (int64_t t = 0; t < n; ++t) name[t] = class_of(t);
        for (int64_t t = 0; t < n; ++t) {
            for (int64_t k = begin(t); k < begin(t + 1); ++k) {
                const int64_t v = across(k);
                const bool inner = v >= 0 && v < n;
                if (inner && v < t) continue;           // the other end has it
                int32_t a = root(name[t]);
                if (inner) {
                    reach_ = std::max(reach_, v - t);
                    int32_t b = root(name[v]);
                    if (a != b) {
                        if (above[a] > above[b]) std::swap(a, b);
                        above[a] += above[b];
                        above[b] = a;
                        stays[a] |= stays[b];
                    }
                }
                if (!stays[a] && moves(k)) stays[a] = 1;
            }
        }
        if (folds && hi - lo < 2 * pass + reach_) return;
        bool any = false;
        for (std::size_t c = 0; c < classes && !any; ++c) any = !stays[root(static_cast<int32_t>(c))];
        if (!any) return;

        // Fact 3, as the numbers of steps.
        std::vector<uint8_t> found(classes, 0);
        const int64_t middle = folds ? lo + (hi - lo) / pass / 2 * pass : n;
        std::vector<int32_t> step(static_cast<std::size_t>(n)), queue;
        const auto walk = [&](int64_t first, int64_t last, int64_t from, int64_t to) {
            std::fill(step.begin() + first, step.begin() + last, 0);
            queue.clear();
            for (int64_t t = first; t < last; ++t) {
                if (stays[root(name[t])]) continue;
                for (int64_t k = begin(t); k < begin(t + 1); ++k) {
                    const int64_t v = across(k);
                    if (v >= 0 && v < n) continue;
                    step[t] = 1;
                    queue.push_back(static_cast<int32_t>(t));
                    break;
                }
            }
            for (std::size_t i = 0; i < queue.size(); ++i) {
                const int32_t t = queue[i];
                for (int64_t k = begin(t); k < begin(t + 1); ++k) {
                    const int64_t v = across(k);
                    if (v < first || v >= last || step[v]) continue;
                    step[v] = step[t] + 1;
                    queue.push_back(static_cast<int32_t>(v));
                }
            }
            for (int64_t t = from; t < to; ++t) {
                const int32_t c = name[t], r = root(c);
                if (stays[r]) continue;
                if (step[t] == 0 || step[t] > kMostSteps) stays[r] = 1;
                else found[c] = std::max(found[c], static_cast<uint8_t>(step[t]));
            }
        };
        if (folds) {
            walk(0, hi, 0, middle);
            walk(lo, hi, middle, middle + pass);
            walk(lo, n, middle, n);
        } else {
            walk(0, n, 0, n);
        }
        any = false;
        for (std::size_t c = 0; c < classes; ++c) {
            if (stays[root(static_cast<int32_t>(c))]) found[c] = 0;
            if (!found[c]) continue;
            any = true;
            farthest_ = std::max<int64_t>(farthest_, found[c]);
            const bool repeats = folds && static_cast<int64_t>(c) >= lo && static_cast<int64_t>(c) < lo + pass;
            ++(repeats ? per_pass_ : at_ends_);
        }
        if (!any) return;
        marked_ = at_ends_ + per_pass_ * ((end_ - front_) / pass_ + 1);
        steps_ = std::move(found);
    }

  private:
    static constexpr int32_t kMostSteps = 255;
    std::vector<uint8_t> steps_;    // by class, empty when every detector stays
    int64_t size_ = 0, front_ = 0, pass_ = 1, end_ = 0;
    uint64_t factor_ = 0;
    int64_t reach_ = 0, farthest_ = 0;
    int64_t per_pass_ = 0, at_ends_ = 0, marked_ = 0;
};

}  // namespace sdim_native
