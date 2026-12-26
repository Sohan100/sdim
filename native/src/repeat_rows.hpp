// The rows that a loop of a circuit gives, written for some rounds and repeated for the others. Private.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sdim_native {

// Appends the rows from `begin` on `times` more. of(row, k) gives the row for the k-th time, from 1 on.
template <class T, class F>
void repeat_rows(std::vector<T>& rows, std::size_t begin, std::int64_t times, F&& of) {
    if (begin == rows.size() || times < 1) return;
    const std::vector<T> round(rows.begin() + static_cast<std::ptrdiff_t>(begin), rows.end());
    rows.reserve(rows.size() + round.size() * static_cast<std::size_t>(times));
    for (std::int64_t k = 1; k <= times; ++k) {
        for (const T& row : round) rows.push_back(of(row, k));
    }
}
// The same rows each time.
template <class T>
void repeat_rows(std::vector<T>& rows, std::size_t begin, std::int64_t times) {
    if (begin == rows.size() || times < 1) return;
    const std::vector<T> round(rows.begin() + static_cast<std::ptrdiff_t>(begin), rows.end());
    rows.reserve(rows.size() + round.size() * static_cast<std::size_t>(times));
    for (std::int64_t k = 0; k < times; ++k) rows.insert(rows.end(), round.begin(), round.end());
}

}  // namespace sdim_native
