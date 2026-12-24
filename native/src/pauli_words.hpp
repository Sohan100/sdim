// What the files of the Pauli strings share.
#pragma once

#include <cstdint>

namespace sdim_native {

// The 24 classes of one-qubit gates up to a phase, as in sdim._pauli_run._qubit_tables.
struct QubitClasses {
    std::uint8_t compose[36 * 32] = {};             // [32 g + c]: the class of gate id g after class c
    std::uint8_t last[128] = {}, last_inv[128] = {};    // [4 c + s]: the new s + 4 phase after class c, for s = x + 2 z
    int count = 0;
};
const QubitClasses& qubit_classes();                // pauli_store.cpp

// Takes the n pairs (x, z) of state through the words, which have 16 zeros behind them, and returns the phase
// that the string gains, mod q.  Nothing is checked.
std::uint64_t run_qudit_words(const std::uint64_t* words, std::int64_t count, const std::int64_t* scalars,
                              std::uint32_t* state, std::int64_t n, std::uint32_t q, bool inverse);

}  // namespace sdim_native
