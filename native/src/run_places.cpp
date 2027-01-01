// The runs of a circuit with its loops folded (run_places.hpp).
#include "run_places.hpp"

#include <algorithm>
#include <utility>

namespace sdim_native {

using I64 = std::int64_t;

RunPlaces::RunPlaces(const CoreRuns& folded) : list_(folded.runs.data()), ends_(folded.runs.size()) {
    loops_.push_back({0, static_cast<I64>(folded.runs.size()), 1, 0, 0, 0, 0, 0, 0, {}});
    read(0);
}

void RunPlaces::read(std::int32_t loop) {
    const auto here = static_cast<std::size_t>(loop);       // loops_ moves while the loops inside are read
    I64 places = 0, operations = 0, records = 0;
    std::vector<std::int32_t> inside;
    for (I64 at = loops_[here].first; at < loops_[here].stop; ++at) {
        const CoreRun& run = list_[at];
        if (run.gate == kRunLoop) {
            const auto inner = static_cast<std::int32_t>(loops_.size());
            loops_.push_back({at + 1, at + 1 + run.row, run.count, places, operations, records, 0, 0, 0, {}});
            inside.push_back(inner);
            read(inner);
            const Loop& done = loops_[static_cast<std::size_t>(inner)];
            places += done.rounds * done.places;
            operations += done.rounds * done.operations;
            records += done.rounds * done.records;
            at += run.row;
            continue;
        }
        const I64 size = operations_of(run);
        ++places;
        operations += size;
        if ((run.gate >= kCoreM && run.gate <= kCoreReset) || run.gate == kMeasureReset) records += size;
        ends_[static_cast<std::size_t>(at)] = operations;
    }
    Loop& out = loops_[here];
    out.places = places;
    out.operations = operations;
    out.records = records;
    if (inside.empty() && loop) most_records_ = std::max(most_records_, records);
    out.inside = std::move(inside);
}

void RunPlaces::find(I64 place) const {
    if (place >= inner_.place && place < inner_end_) return find_round(place);
    if (place < around_.place || place >= around_.end) around_ = {0, 0, 0, loops_[0].places};
    I64 start = around_.place, before = around_.operation;              // the places and operations before the round
    const Loop* loop = &loops_[around_.loop];
    while (true) {
        const I64 in_round = place - start;
        // The last loop in this round that starts here or earlier.
        const auto next = std::upper_bound(loop->inside.begin(), loop->inside.end(), in_round, [&](I64 p, std::int32_t l) {
            return p < loops_[static_cast<std::size_t>(l)].place;
        });
        const I64 stop = next == loop->inside.end() ? loop->places : loops_[static_cast<std::size_t>(*next)].place;
        I64 from = 0, at = loop->first;
        if (next != loop->inside.begin()) {
            const Loop& last = loops_[static_cast<std::size_t>(next[-1])];
            from = last.place + last.rounds * last.places;
            if (in_round < from && last.inside.empty()) {
                inner_.first = last.first;
                inner_.places = last.places;
                inner_.operations = last.operations;
                inner_.place = start + last.place;
                inner_.operation = before + last.operation;
                inner_end_ = start + from;
                return find_round(place);
            }
            if (in_round < from) {
                const I64 round = (in_round - last.place) / last.places;
                start += last.place + round * last.places;
                before += last.operation + round * last.operations;
                loop = &last;
                around_ = {static_cast<std::size_t>(next[-1]), start, before, start + last.places};
                continue;
            }
            at = last.stop;
        }
        low_ = start + from;
        high_ = start + stop;
        shift_ = low_ - at;
        before_ = before;
        return;
    }
}

void RunPlaces::find_round(I64 place) const {
    const I64 round = (place - inner_.place) / inner_.places;
    low_ = inner_.place + round * inner_.places;
    high_ = low_ + inner_.places;
    shift_ = low_ - inner_.first;
    before_ = inner_.operation + round * inner_.operations;
}

bool RunPlaces::rounds_in(std::int32_t loop, I64 from, I64 start, Rounds& out) const {
    const std::vector<std::int32_t>& inside = loops_[static_cast<std::size_t>(loop)].inside;
    // Without the loops that end at `from` or earlier. A text can have many loops one after the other.
    auto next = std::partition_point(inside.begin(), inside.end(), [&](std::int32_t l) {
        const Loop& inner = loops_[static_cast<std::size_t>(l)];
        return start + inner.place + inner.rounds * inner.places <= from;
    });
    for (; next != inside.end(); ++next) {
        const Loop& inner = loops_[static_cast<std::size_t>(*next)];
        const I64 first = start + inner.place;
        if (inner.inside.empty()) {
            if (from > first) continue;
            out = {first, inner.places, first + inner.rounds * inner.places};
            return true;
        }
        // The round that `from` is in may have none left, and then the next one has.
        for (I64 round = from <= first ? 0 : (from - first) / inner.places; round < inner.rounds; ++round)
            if (rounds_in(*next, from, first + round * inner.places, out)) return true;
    }
    return false;
}

}  // namespace sdim_native
