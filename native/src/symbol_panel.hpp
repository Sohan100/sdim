// Dense columns of a symbolic run at q = 2, and many random outcomes in one step (see symbol_run.cpp).
//
// A column is 2 L lines of 64 bytes, L for the bits of alpha and then L for those of beta.  A noted outcome j has a
// pivot row p, a column (a, b) with 0 in row p, and a phase.  A column takes it as follows, if alpha has a 1 in row p:
//     kappa += phase + 2 (b . alpha),  alpha += a,  beta += b,
// and then alpha gets 0 and beta the old entry of alpha in row p, also if that was 0.
#pragma once

#include "cpu.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace sdim_native {

// Words at a multiple of 64 bytes.
class LineStore {
public:
    LineStore() = default;
    explicit LineStore(std::int64_t lines)
        : store_(new std::uint64_t[static_cast<std::size_t>(8 * lines + 8)]) {
        const auto at = reinterpret_cast<std::uintptr_t>(store_.get());
        data_ = store_.get() + ((64 - at % 64) % 64) / 8;
    }
    std::uint64_t* data() const { return data_; }
    // The same words, which have to live longer than the view.
    LineStore view() const {
        LineStore made;
        made.data_ = data_;
        return made;
    }

private:
    std::unique_ptr<std::uint64_t[]> store_;
    std::uint64_t* data_ = nullptr;
};

// The kernels of one instruction set.  L counts the lines of alpha.
struct ColumnKernels {
    // d += s for whole columns, and the parity of beta of d with alpha of s before that.
    std::uint32_t (*multiply)(std::uint64_t* d, const std::uint64_t* s, std::int64_t L);
    // The same with the parity of alpha of d with beta of s.
    std::uint32_t (*take)(std::uint64_t* d, const std::uint64_t* s, std::int64_t L);
    // The parity of L lines with L others.
    std::uint32_t (*parity)(const std::uint64_t* x, const std::uint64_t* y, std::int64_t L);
    // d += s for `lines` lines.
    void (*add)(std::uint64_t* d, const std::uint64_t* s, std::int64_t lines);
    // d += the sum of the 10 rows, with beta & keep in place of beta.  The parity of alpha of d with beta of the sum.
    std::uint32_t (*take_rows)(std::uint64_t* d, const std::uint64_t* const* rows, const std::uint64_t* keep,
                               std::int64_t L);
};
const ColumnKernels& column_kernels(Isa isa);

// Up to kNotes noted outcomes, made ready for columns that have none of them.
//
// Which outcomes a column takes, the set s, is linear in the bits of alpha in the pivot rows at the start.  Then
// alpha and beta change by sums over s, which come from a table of 64 rows for each 6 outcomes, and kappa by a
// quadratic form in s.
class SymbolPanel {
public:
    static constexpr int kGroup = 6, kGroups = 10, kNotes = kGroup * kGroups;
    struct Note {
        std::int64_t pivot;
        std::uint32_t phase;
    };

    SymbolPanel() = default;
    SymbolPanel(std::int64_t L, const ColumnKernels& kernels);
    // Takes the columns of the outcomes, one after the other.  Then fill() has to make each of the kGroups tables, in
    // any order and also at once on several threads.
    void prepare(const std::uint64_t* noted, const std::vector<Note>& notes);
    void fill(int t);
    void apply(std::uint64_t* column, std::uint32_t& kappa) const;

private:
    struct Bits4 {              // four neighbouring rows, some of them pivot rows
        std::int64_t word;
        int shift;
        std::uint64_t start[16], set[16];       // by their bits: the outcomes with a 1 at the start, and the part of s
    };
    struct Group {              // by the six bits of s
        std::uint64_t before[1 << kGroup], rows[1 << kGroup];
        std::uint32_t phase[1 << kGroup];
    };
    std::int64_t L_ = 0;
    const ColumnKernels* kernels_ = nullptr;
    LineStore tables_, keep_;
    std::vector<Bits4> reads_;
    std::vector<Group> groups_;
    std::vector<Note> notes_;
    std::uint64_t rows_of_[kNotes], before_of_[kNotes];     // for each outcome alone, as in Group
};

}  // namespace sdim_native
