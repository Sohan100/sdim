// The kernel of pauli_run.cpp for one string at q > 2, for other files.
#pragma once

#include <cstdint>

namespace sdim_native {

// Takes the n pairs (x, z) of state through the words, which have 16 zeros behind them, and returns the phase
// that the string gains, mod q.  Nothing is checked.
std::uint64_t run_qudit_words(const std::uint64_t* words, std::int64_t count, const std::int64_t* scalars,
                              std::uint32_t* state, std::int64_t n, std::uint32_t q, bool inverse);

}  // namespace sdim_native
