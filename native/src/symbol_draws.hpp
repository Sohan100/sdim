// The values that one shot of symbol_shots.cpp gives to its symbols, for a run that keeps values in place of
// forms (symbol_run.cpp).
#pragma once

#include <cstdint>
#include <memory>

namespace sdim_native {

class SymbolDraws {
public:
    SymbolDraws(std::uint32_t q, std::uint64_t seed, std::int64_t shot);
    ~SymbolDraws();
    // The value of the next symbol, from symbol 0 on.
    std::uint32_t next();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace sdim_native
