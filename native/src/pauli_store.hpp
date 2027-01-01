// The words of a sdim._pauli_run.PauliRun and single strings, straight from what a circuit holds (pauli_store.cpp). The caller holds
// the GIL, except where it says otherwise.
#pragma once

#include "circuit_core.hpp"
#include "core_parts.hpp"
#include "cpu.hpp"
#include "held_array.hpp"

#include <nanobind/nanobind.h>

#include <cstdint>

namespace sdim_native {

// (words, count, last, scalars) of the circuit of an object, or of a store that is all in its arrays. words and last are buffers.
// None for one that the other ways have to take, such as one with a gate that isn't Clifford. `parts` is that of read_loops at q = 2.
nanobind::object core_words(const CircuitCore& core, const core_parts::Parts* parts, Isa isa);
nanobind::object store_words(nanobind::handle store, std::int64_t n, std::int64_t q);

// core_string (core_parts.hpp) at q > 2 for the pairs (x, z) in [0, q) of each qudit, with the phase as a power of
// exp(2 pi i / q). Runs without the GIL.
std::int64_t core_string_qudits(const CircuitCore& core, std::uint32_t* state, bool inverse);

// The same for a store. With letters the phase is that in front of the letters I, X, Y and Z.
std::int64_t store_string_qubits(nanobind::handle store, HeldArray<std::uint8_t> state, bool inverse, bool letters);
std::int64_t store_string_qudits(nanobind::handle store, HeldArray<std::uint32_t, 2, 2> state, std::int64_t q, bool inverse);

}  // namespace sdim_native
