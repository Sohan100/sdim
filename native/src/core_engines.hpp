// The engines that run a circuit object (circuit_core.hpp) as it is, without arrays of its operations. Private.
#pragma once

#include "circuit_core.hpp"
#include "cpu.hpp"

#include <nanobind/nanobind.h>

#include <cstdint>
#include <vector>

namespace sdim_native {

constexpr std::int64_t kMostRuns = std::int64_t{1} << 26;       // rows that run, the rounds of loops counted

// symbol_run.cpp: the records of shot `shot` of the noiseless circuit, noise left out, as symbol_values gives them. False for a
// circuit that the other ways have to take. Needs no GIL.
bool core_shot(const CircuitCore& core, bool resets, Isa isa, std::uint64_t seed, std::int64_t shot, std::vector<std::uint8_t>& bytes);

// Where the random outcomes of a noiseless run come from, in the order of the circuit.
class OutcomeSource {
public:
    virtual ~OutcomeSource() = default;
    // The value in [0, q) of record `record`, with those of RESET counted, whose outcome is random.
    virtual std::uint32_t outcome(std::int64_t record) = 0;
};
// The records of the noiseless circuit, those of RESET too, for these random outcomes. False as in core_shot.
bool core_records(const CircuitCore& core, Isa isa, OutcomeSource& source, std::vector<std::uint32_t>& records);

// frame_forward.cpp: the detectors and observables of shots 0 .. count - 1, the rows that FrameForward gives for the key of a
// seed. rate_of and slow_count are sdim._frame_forward._plain_rate and _slow_count. The rows have `item` bytes for a value, or
// packed bits with item = 0. share is sdim._circuit_core._share_shots, which spreads a large call over threads. A call of many shots
// writes the loops out if that is at most `most_written` operations. False for noise or a circuit that the other ways have to take. The caller holds the GIL.
bool core_frame(const CircuitCore& core, nanobind::handle rate_of, nanobind::object slow_count, nanobind::handle share,
                std::int64_t per_word, std::int64_t fill_width, std::int64_t most_work, std::int64_t most_written, std::uint64_t start, std::uint64_t gamma, std::int64_t count,
                std::uint8_t* det, std::uint8_t* obs, int item, Isa isa);

}  // namespace sdim_native
