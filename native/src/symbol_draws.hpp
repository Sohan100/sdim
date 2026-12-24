// The values that one shot of symbol_shots.cpp gives to its symbols, for a run that keeps values in place of
// forms (symbol_run.cpp).
#pragma once

#include <cstdint>
#include <memory>

namespace sdim_native {

class SymbolDraws {
public:
    // From shot 64 on the values depend on how many symbols the circuit has.
    SymbolDraws(std::uint32_t q, std::uint64_t seed, std::int64_t shot, std::int64_t symbols = 0);
    ~SymbolDraws();
    // The value of the next symbol, from symbol 0 on.
    std::uint32_t next();
    // How many there have been.
    std::int64_t count() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace sdim_native
