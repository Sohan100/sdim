// One noiseless shot of FlatOps for its records only, on a tableau that keeps a phase per qudit operator.
#pragma once

#include "cpu.hpp"
#include "flat_ops.hpp"
#include "phase_log.hpp"

#include <cstdint>
#include <vector>

namespace sdim_native {

// What a random measurement asks: 0 or 1. It may throw, and the shot is then dropped.
struct ColumnDraw {
    int (*call)(void* self);
    void* self;
};

// Runs ops (d = 2) from |0...0> and appends the outcome and the deterministic flag of each measurement, in
// circuit order. draw is called once per random measurement, in the same order. The outcomes and flags do not
// depend on isa, nor on pext, whether the AVX2 version uses PEXT, PDEP and the other instructions of BMI1, BMI2 and
// LZCNT (has_fast_pext).
//
// For the circuit U so far, the state is the 2n strings U^-1 Z_a U and U^-1 X_a U of 2n bits, and a phase of
// each. With w = n / 64 words, a gate costs O(w) or O(1), a deterministic measurement O(w), and a random one
// O(n w) at worst, in passes over the state that each apply 64 of them. The memory is n^2 / 2 bytes.
// Up to kSmallColumns qudits every random measurement is a pass of its own, over one to three words per half.
void column_shot(const FlatOps& ops, const std::uint8_t* live, Isa isa, bool pext, ColumnDraw draw,
                 std::vector<std::int64_t>& values, std::vector<std::uint8_t>& deterministic);

// Up to this many qudits column_shot reads no liveness (`live` may be null).
constexpr std::int64_t kSmallColumns = 192;

// The same at an odd prime d < 2^31, on n entries mod d per string. A gate costs O(n) or O(1) additions mod d, a
// deterministic measurement O(n) and a random one O(n^2) at worst, whatever d is. An entry takes 2 bits at d = 3,
// 2 bytes below 2^15 and 4 above. Returns how many blocks of 64 bytes the additions took, which depends on neither isa
// nor the draws. With a log it also notes there what happens to the phases.
std::int64_t residue_shot(const FlatOps& ops, const std::uint8_t* live, Isa isa, ColumnDraw draw,
                  std::vector<std::int64_t>& values, std::vector<std::uint8_t>& deterministic, PhaseLog* log = nullptr);

// Which strings something reads after each operation, one byte per operand of ops and then one per qudit for
// the start: bits 0 and 1 for the Z and X strings of the qudit, 2 and 3 for those of the target. O(G + n).
std::vector<std::uint8_t> column_liveness(const FlatOps& ops);

}  // namespace sdim_native
