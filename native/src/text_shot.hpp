// A noiseless shot of a circuit that has only been read from a text, for program_shot of tableau_run.cpp. Private.
#pragma once

#include "circuit_core.hpp"
#include "cpu.hpp"
#include "noisy_shot.hpp"

#include <nanobind/nanobind.h>

#include <memory>

namespace sdim_native {

// What the store of such a circuit has, `unread` of sdim.circuit._OperationStore.
struct UnreadText {
    std::shared_ptr<const CircuitCore> core;    // null for a store without one
    nanobind::object object;                    // the _CircuitCore
    nanobind::object read;                      // the function that reads the text into arrays
    nanobind::object known;                     // the dict of what has been found out about the object
};
UnreadText unread_text(PyObject* unread);

// Whether no gate of the circuit is noise. A circuit has only the kinds of gates that it uses or has used.
bool without_noise(const CircuitCore& core);

// The most qubits for which a shot runs by columns. They take n^2 / 2 bytes. Only a text with rewritten gates and mostly random outcomes
// runs by columns above it.
inline constexpr std::int64_t kMostColumns = 8192;

// A shot of out.core by symbols, with its noise left out, whose random outcomes are those of random.choice(range(q)) for a generator with
// this `getrandbits`. False, with nothing drawn, for a circuit that other ways have to take. Needs the GIL.
bool coin_shot(Isa isa, PyObject* getrandbits, CoreRecords& out);

// The shot of sdim._object_shot.noisy_records for a circuit without noise. `getrandbits` is that of the generator which
// random.choice(range(q)) reads. False, with nothing drawn, for a circuit that the other ways have to take. Needs the GIL. `object` is
// the _CircuitCore of out.core. The `first` shot chooses its way by the text, and it leaves behind what the later ones choose by.
bool text_shot(nanobind::handle object, bool first, Isa isa, PyObject* getrandbits, CoreRecords& out);

}  // namespace sdim_native
