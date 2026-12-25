// The values that one shot of symbol_shots.cpp gives to its symbols, for a run that keeps values in place of
// forms (symbol_run.cpp).
#pragma once

#include <cstdint>
#include <memory>

namespace sdim_native {

class SymbolDraws {
public:
    // `blocks` is the number of blocks of 1024 symbols that the circuit has.  Shots below 64 do not depend on it.
    SymbolDraws(std::uint32_t q, std::uint64_t seed, std::int64_t shot, std::int64_t blocks = 1);
    ~SymbolDraws();
    // The value of the next symbol, from symbol 0 on.
    std::uint32_t next();
    // The blocks that the values drawn so far fill.
    std::int64_t blocks() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace sdim_native
