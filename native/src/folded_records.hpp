// The records of one long shot, with equal rounds of a loop kept once. Private.
#pragma once

#include "noisy_shot.hpp"
#include "run_places.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

namespace sdim_native {

// The values and flags of the records in order. A value has the fewest of 1, 2 and 4 bytes that hold it and its flag.
//
// The records come in blocks, a few rounds of a loop each, or what is between two loops. A block that is like an earlier one of the same
// loop, but for a few records, keeps only those. So a long loop takes one block and the records that change from round to round.
// Where many change, as in a round that is all random, the block is kept whole.
class FoldedRecords {
public:
    // For a circuit of so many records in all that the caller wants them folded.
    FoldedRecords(const RunPlaces& places, std::uint32_t q);

    // The next `count` records. `random` are the numbers of those with a random outcome, in order.
    void take(const std::uint32_t* values, std::int64_t count, const std::int64_t* random, std::int64_t randoms);
    // These `count` records `times` in a row, none of them random.
    void repeat(const std::uint32_t* values, std::int64_t count, std::int64_t times);

    std::int64_t size() const { return size_; }
    std::int64_t randoms() const { return randoms_; }
    std::uint32_t value(std::int64_t record) const;
    std::size_t bytes() const { return bytes_; }
    // All values. Every record has to be there.
    void write(std::int64_t* out) const;

    // The records one after the other.
    class Reader {
    public:
        explicit Reader(const FoldedRecords& of) : of_(of) {}
        // False after the last one.
        bool next(std::uint32_t& value, bool& random);

    private:
        const FoldedRecords& of_;
        std::size_t piece_ = 0, change_ = 0;
        std::int64_t at_ = 0;
    };

private:
    struct Piece {
        std::int64_t first, end, period;        // record first + k is number k % period from `at` on
        const std::uint8_t* at;
    };
    struct Change {
        std::int64_t record;
        std::uint32_t symbol;
    };
    // The blocks of a loop: groups of its rounds, or if a long loop is inside, what is before, between and after the long ones.
    struct Layout {
        std::int64_t rounds, records, group;
        std::vector<std::int32_t> inside;
        std::vector<std::int64_t> parts;
        std::size_t id;                         // of its first kind of block
    };
    struct Open {
        std::int32_t loop;
        std::int64_t round;
        std::size_t step;
    };
    void next_block();
    std::int64_t equal_blocks() const;          // after this one, that have its kind and size
    void seal(bool whole);
    template <class T>
    void put(const std::uint32_t* values, std::int64_t count);
    template <class T>
    std::int64_t changed(const std::uint8_t* from, std::int64_t most);
    std::uint32_t symbol(const std::uint8_t* at, std::int64_t k) const;

    std::uint32_t flag_;                        // the bit of a symbol that says random
    std::size_t width_;
    std::vector<Layout> layouts_;
    std::vector<Open> open_;
    // The block that fills up.
    std::unique_ptr<std::uint8_t[]> block_;
    std::int64_t room_ = 0, block_size_ = 0, filled_ = 0;
    std::size_t kind_ = 0;
    std::vector<const std::uint8_t*> latest_;   // by kind of block, the last one that was kept whole
    std::vector<std::unique_ptr<std::uint8_t[]>> kept_;
    std::vector<Piece> pieces_;
    std::deque<Change> changes_;
    std::int64_t size_ = 0, randoms_ = 0;
    std::size_t bytes_ = 0;
};

// From so many records on, a shot keeps them folded.
constexpr std::int64_t kFoldedRecords = std::int64_t{1} << 16;

// The records of a CoreRecords one after the other, in whichever form it has them.
class ShotReader {
public:
    explicit ShotReader(const CoreRecords& of) : of_(of) {
        if (of.folded) folded_ = std::make_unique<FoldedRecords::Reader>(*of.folded);
    }
    bool next(std::int64_t& value, bool& deterministic) {
        if (!folded_) {
            if (at_ == of_.values.size()) return false;
            value = of_.values[at_];
            deterministic = of_.deterministic[at_++] != 0;
            return true;
        }
        std::uint32_t v = 0;
        bool random = false;
        if (!folded_->next(v, random)) return false;
        value = v;
        deterministic = !random;
        return true;
    }

private:
    const CoreRecords& of_;
    std::size_t at_ = 0;
    std::unique_ptr<FoldedRecords::Reader> folded_;
};

}  // namespace sdim_native
