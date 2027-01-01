// Stretches of a circuit's rows that look like the same few rows again and again, for a run that can leave some
// of them out (symbol_run.cpp).
#pragma once

#include "circuit_core.hpp"
#include "circuit_store.hpp"
#include "run_places.hpp"

#include <cstdint>
#include <vector>

namespace sdim_native {

// The gates of rows and where their operations end, from two arrays or from the rows of a circuit store. The ends also from the runs of a
// circuit object.
class RowList {
public:
    RowList(const std::int64_t* ends, const std::int64_t* gates) : ends_(ends), gates_(gates) {}
    explicit RowList(const StoreRow* rows) : rows_(rows) {}
    RowList(const RunPlaces& places, const std::int64_t* gates) : ends_(places.ends()), gates_(gates), places_(places.flat() ? nullptr : &places) {}
    std::int64_t gate(std::int64_t row) const { return rows_ ? rows_[row].gate : gates_[row]; }
    SDIM_FE_INLINE std::int64_t end(std::int64_t row) const { return places_ ? places_->end(row) : rows_ ? rows_[row].end : ends_[row]; }

private:
    const std::int64_t *ends_ = nullptr, *gates_ = nullptr;
    const StoreRow* rows_ = nullptr;
    const RunPlaces* places_ = nullptr;
};

// The rows of a circuit as symbol_run.cpp has them.
struct RowArrays {
    RowList list;
    Operands qudits, targets;
    const std::int64_t *first, *second;
    std::int64_t rows;
};

// Places 0, 1, ... are the rows whose gate the run knows.  The others do nothing.
class RepeatedRows {
public:
    // A guess: from `first` on, before `end`, the rows may repeat after `period` places.  Only same() is sure.
    struct Stretch {
        std::int64_t first, period, end;
    };

    explicit RepeatedRows(const RowArrays& arrays);
    // The runs of a circuit object. Its loops without a loop inside are the stretches if it has any.
    // With `loops` the circuit had loops, and only those that are left count.
    RepeatedRows(const RunPlaces& runs, bool loops);

    // Stretch number k, or null after the last one. Those of loops are found one after the other, as a loop around them can have any
    // number of rounds, so a pointer is good up to the next call.
    const Stretch* stretch(std::size_t k) const {
        if (!loops_) return k < stretches_.size() ? &stretches_[k] : nullptr;
        return k + 1 == walked_ ? &walk_ : find_loop(k);
    }
    std::int64_t row(std::int64_t place) const {
        return rows_.empty() ? place : rows_[static_cast<std::size_t>(place)];
    }
    std::int64_t start(std::int64_t row) const { return row ? a_.list.end(row - 1) : 0; }
    // How many places from `from` on, and before `to`, are the same operations as those `shift` places before.
    std::int64_t same(std::int64_t from, std::int64_t to, std::int64_t shift) const;
    // How many records of M and M_X a FEEDBACK at the places from .. to looks back at most.
    std::int64_t lookback(std::int64_t from, std::int64_t to) const;

private:
    void find();
    const Stretch* find_loop(std::size_t k) const;
    struct Layer {
        std::int64_t place;
        std::uint64_t key;
    };
    std::uint64_t key(std::int64_t place) const;
    bool equal(std::int64_t i, std::int64_t j) const;
    bool all_equal(std::int64_t from, std::int64_t to, std::int64_t shift) const;

    RowArrays a_;
    const CoreRun* list_ = nullptr;             // the runs if there is no loop
    const RunPlaces* runs_ = nullptr;           // instead of the arrays but gates and ends
    bool loops_ = false;                        // whether the stretches are those of its loops
    mutable Stretch walk_{0, 1, 0};             // the last one that was asked for
    mutable std::int64_t loop_first_ = 0;       // where its loop starts, maybe after equal rounds before it
    mutable std::size_t walked_ = 0;            // and its number + 1
    mutable std::int64_t loop_at_ = 0;          // where the loop after it is looked for
    std::vector<std::int64_t> gates_;           // of runs_
    bool scalars_ = false;                      // whether a row has a `first` and `second`
    std::vector<std::int64_t> rows_;            // by place, if some row does nothing
    std::vector<std::int64_t> measured_;        // by place, the M and M_X before it, if there is a FEEDBACK
    std::vector<Stretch> stretches_;
};

}  // namespace sdim_native
