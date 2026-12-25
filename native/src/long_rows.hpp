// Sets that reach many columns at q > 2, as rows of a residue for every column. A shot adds up the rows of its events in one pass
// over the columns, which takes less time than one entry after the other. The sums are those of the entries.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cpu.hpp"

namespace sdim_native {

// factor * (row `row` of a LongRows) for a shot
struct LongAdd {
    uint32_t shot, row, factor;
};

class LongRows {
public:
    static constexpr int64_t kFewEntries = 16;
    static constexpr int64_t kColumnsPerEntry = 4;
    // The time of an entry in units of 1/16 ns, in which a value of a row takes its bytes. Measured with AVX2.
    static constexpr int64_t kEntry = 20;

    LongRows(uint64_t q, int64_t width, size_t sets)
        : q_(q), width_(width), bytes_(q <= 128 ? 1 : q <= 1 << 15 ? 2 : 4), words_((width + 63) / 64 * 8 * bytes_), number_(sets, -1) {}

    // Whether a set with so many entries gets a row.
    bool takes(int64_t entries) const { return entries >= kFewEntries && entries * kColumnsPerEntry >= width_; }

    // Gives a set a row of zeros, for entries that `put` adds to it.
    void start(size_t set, int64_t entries) {
        number_[set] = static_cast<int32_t>(entries_.size());
        sets_.push_back(static_cast<uint32_t>(set));
        entries_.push_back(entries);
        values_.resize(values_.size() + static_cast<size_t>(words_));
    }
    // Adds a value below q to a column of the row that `start` made last. A set may have several entries for a column.
    void put(int64_t column, uint64_t value) {
        uint64_t* const row = values_.data() + values_.size() - words_;
        if (bytes_ == 1) add(reinterpret_cast<uint8_t*>(row)[column], value);
        if (bytes_ == 2) add(reinterpret_cast<uint16_t*>(row)[column], value);
        if (bytes_ == 4) add(reinterpret_cast<uint32_t*>(row)[column], value);
    }

    bool empty() const { return entries_.empty(); }
    int32_t number(size_t set) const { return number_[set]; }       // of the row of a set, or -1
    uint32_t set(uint32_t row) const { return sets_[row]; }
    int64_t entries(uint32_t row) const { return entries_[row]; }
    const uint64_t* row(uint32_t number) const { return values_.data() + static_cast<size_t>(number) * static_cast<size_t>(words_); }
    uint64_t q() const { return q_; }
    int64_t width() const { return width_; }
    int bytes() const { return bytes_; }        // of a value
    size_t held() const { return 8 * (values_.capacity() + entries_.capacity()) + 4 * (number_.capacity() + sets_.capacity()); }

    // Whether `count` rows with so many entries in all are faster for a shot than their entries.
    bool pays(int64_t count, int64_t entries) const {
        const int64_t once = bytes_ == 1 ? 6 : bytes_ == 2 ? 12 : 20;
        return width_ * (once + bytes_ * count) < kEntry * entries;
    }

    // What a set with so many entries costs an event at q, in entries, when a shot has several rows to add.
    static int64_t cost(uint64_t q, int64_t width, int64_t entries) {
        const int64_t each = q <= 128 ? 1 : q <= 1 << 15 ? 2 : 4;
        return entries < kFewEntries ? entries : std::min(entries, std::max(kFewEntries, 2 * width * each / kEntry));
    }

private:
    template <class T>
    void add(T& to, uint64_t value) const {
        const uint64_t sum = to + value;
        to = static_cast<T>(sum >= q_ ? sum - q_ : sum);
    }

    uint64_t q_;
    int64_t width_;
    int bytes_;
    int64_t words_;     // of a row, for a multiple of 64 values
    std::vector<int32_t> number_;
    std::vector<uint32_t> sets_;
    std::vector<int64_t> entries_;
    std::vector<uint64_t> values_;
};

// row = (row + the sum of the additions first .. last - 1) mod q for one shot, whose row has values of `item` bytes, 1, 2 or 4.
// `space` is memory for the sums.
void add_long_rows(const LongRows& rows, const LongAdd* first, const LongAdd* last, void* row, int item, std::vector<uint64_t>& space,
                   Isa isa);

// The additions of some shots, until `flush` brings them to their rows.
class LongAdds {
public:
    void add(uint64_t shot, int64_t row, uint64_t factor) {
        adds_.push_back({static_cast<uint32_t>(shot), static_cast<uint32_t>(row), static_cast<uint32_t>(factor)});
    }
    bool full() const { return adds_.size() >= kMost; }

    // The row of shot s is at rows + s * stride. one(add, row) adds the entries of an addition one after the other.
    template <class T, class One>
    void flush(const LongRows& long_rows, T* rows, int64_t stride, Isa isa, const One& one) {
        if (adds_.empty()) return;
        uint32_t shots = 0;
        for (const LongAdd& a : adds_) shots = std::max(shots, a.shot + 1);
        by_shot(shots, [&](uint32_t s, const LongAdd* first, const LongAdd* last) {
            if (first == last) return;
            T* const row = rows + s * stride;
            int64_t entries = 0;
            for (const LongAdd* a = first; a < last; ++a) entries += long_rows.entries(a->row);
            if (long_rows.pays(last - first, entries)) {
                add_long_rows(long_rows, first, last, row, sizeof(T), space_, isa);
            } else {
                for (const LongAdd* a = first; a < last; ++a) one(*a, row);
            }
        });
    }

    // each(shot, first, last) with the additions of every shot below `shots`, in order. No addition is left then.
    template <class Each>
    void by_shot(uint32_t shots, const Each& each) {
        ends_.assign(shots + 1, 0);
        for (const LongAdd& a : adds_) ++ends_[a.shot + 1];
        for (uint32_t s = 0; s < shots; ++s) ends_[s + 1] += ends_[s];
        sorted_.resize(adds_.size());
        for (const LongAdd& a : adds_) sorted_[ends_[a.shot]++] = a;      // now ends_[s] is the end of shot s
        adds_.clear();
        for (uint32_t s = 0, at = 0; s < shots; at = ends_[s++]) each(s, sorted_.data() + at, sorted_.data() + ends_[s]);
    }

private:
    static constexpr size_t kMost = size_t{1} << 16;
    std::vector<LongAdd> adds_, sorted_;
    std::vector<uint32_t> ends_;
    std::vector<uint64_t> space_;
};

}  // namespace sdim_native
