// symbol_panel.hpp for odd q, where a column is 2 L lines of integers mod q, L for alpha and then L for beta.
//
// A noted outcome j has a pivot row p, a column (a, b) with 0 in row p, and a factor f.  A column takes it as
//     s = f alpha[p],  alpha += s a,  beta += s b,  alpha[p] = 0,  beta[p] = -(the old alpha[p]).
// Phases are those of Weyl operators and do not change.
#pragma once

#include "cpu.hpp"
#include "symbol_panel.hpp"

#include <cstdint>
#include <vector>

namespace sdim_native {

// T is uint8 for q < 2^7, uint16 for q < 2^15 and uint32 for q < 2^31.
template <class T>
class DigitPanel {
public:
    static constexpr int kNotes = SymbolPanel::kNotes;
    struct Note {
        std::int64_t pivot;
        std::uint32_t factor;           // -1 / g for the entry g that (a, b) had in row p
        std::uint32_t entry;            // g
    };
    // d += the sum of c[j] rows[j] over the k rows, for `count` integers, whole lines, all reduced mod q.
    using Combine = void (*)(T* d, const T* rows, std::int64_t stride, const T* c, int k, std::int64_t count,
                             std::uint32_t q);

    static Combine combine_of(Isa isa);

    DigitPanel() = default;
    DigitPanel(std::int64_t L, std::uint32_t q, Combine combine) : L_(L), q_(q), combine_(combine) {}
    void make(const T* noted, const std::vector<Note>& notes);
    void apply(T* column) const;

private:
    static constexpr std::int64_t kSets = 64;       // kNotes in whole lines
    std::int64_t L_ = 0;
    std::uint32_t q_ = 0;
    Combine combine_ = nullptr;
    std::vector<Note> notes_;
    std::vector<int> firsts_;           // the outcomes that are the first with their pivot row
    LineStore rows_, sets_;             // the columns to add, and for each of firsts_ its part of all s
};

extern template class DigitPanel<std::uint8_t>;
extern template class DigitPanel<std::uint16_t>;
extern template class DigitPanel<std::uint32_t>;

}  // namespace sdim_native
