// The runs of a circuit whose loops are folded (list_runs of circuit_core.hpp), read as if every round was written out. Private.
#pragma once

#include "circuit_core.hpp"
#include "frame_events_shared.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sdim_native {

// The operations of a run.
inline std::int64_t operations_of(const CoreRun& run) { return run.gate == kMeasureReset ? 2 * run.count : run.count; }

// Place p is the p-th run of the list with all rounds. The list itself has each body once, so its size doesn't depend on the rounds.
// The calls remember where the last one was, so they are fast for places in a row, and one object serves one thread.
class RunPlaces {
public:
    // A loop, or the whole circuit for number 0, which has one round.
    struct Loop {
        std::int64_t first, stop;                       // its body in the folded list
        std::int64_t rounds;
        std::int64_t place, operation, record;          // what is before it in the round around it
        std::int64_t places, operations, records;       // in one of its rounds
        std::vector<std::int32_t> inside;               // the loops right inside of it, in order
    };
    // All rounds of a loop that has no loop inside.
    struct Rounds {
        std::int64_t first, size, end;                  // places
    };

    explicit RunPlaces(const CoreRuns& folded);

    std::int64_t size() const { return loops_[0].places; }
    SDIM_FE_INLINE const CoreRun& run(std::int64_t place) const { return list_[look(place)]; }
    // The same, and its end().
    SDIM_FE_INLINE const CoreRun& run(std::int64_t place, std::int64_t& end) const {
        const std::size_t at = look(place);
        end = ends_[at] + before_;
        return list_[at];
    }
    // The operations of all runs before the end of this one.
    SDIM_FE_INLINE std::int64_t end(std::int64_t place) const {
        const std::size_t at = look(place);
        return ends_[at] + before_;
    }
    // Without a loop the places are the runs of the list, and ends() is end() of each.
    bool flat() const { return loops_.size() == 1; }
    const CoreRun* list() const { return list_; }
    const std::int64_t* ends() const { return ends_.data(); }
    const std::vector<Loop>& loops() const { return loops_; }
    // The first such loop that starts at `place` or later. False if there is none.
    bool rounds_from(std::int64_t place, Rounds& out) const { return rounds_in(0, place, 0, out); }
    // The most records in a round of a loop without a loop inside.
    std::int64_t most_records() const { return most_records_; }

private:
    void read(std::int32_t loop);
    bool rounds_in(std::int32_t loop, std::int64_t from, std::int64_t start, Rounds& out) const;
    SDIM_FE_INLINE std::size_t look(std::int64_t place) const {
        if (place < low_ || place >= high_) find(place);
        return static_cast<std::size_t>(place - shift_);
    }
    void find(std::int64_t place) const;
    void find_round(std::int64_t place) const;

    const CoreRun* list_;
    std::vector<std::int64_t> ends_;        // by run of the list, the operations up to its end in the round around it
    std::vector<Loop> loops_;
    std::int64_t most_records_ = 0;
    // The places low_ .. high_ - 1 are the runs low_ - shift_, ... of the list, and before_ operations are before their round.
    mutable std::int64_t low_ = 0, high_ = 0, shift_ = 0, before_ = 0;
    // The last loop without a loop inside that was looked at, with the place and operation where it starts in the circuit and its end.
    struct Inner {
        std::int64_t first = 0, place = 0, operation = 0, places = 1, operations = 0;
    };
    // The round with a loop inside that was looked at last.
    struct Around {
        std::size_t loop = 0;
        std::int64_t place = 0, operation = 0, end = 0;
    };
    mutable Around around_;
    mutable Inner inner_;
    mutable std::int64_t inner_end_ = 0;
};

}  // namespace sdim_native
