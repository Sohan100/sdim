// The time reverse of a Clifford circuit, for sdim._time_reverse (time_reverse.cpp). Private.
#pragma once

#include "circuit_core.hpp"

#include <nanobind/nanobind.h>

#include <memory>

namespace sdim_native {

// Writes the reverse of a circuit into the store `out` of a new one with the gate table `gate_data`, and gives the records of
// each flow as a dict. `core` is the object of `store`, which has the same operations and also their parameters. copied(value)
// copies parameters that can change. None, with `out` to be thrown away, where sdim._time_reverse has to answer, errors
// included. The caller holds the GIL.
nanobind::object time_reverse(std::shared_ptr<const CircuitCore> core, nanobind::handle store, nanobind::handle out,
                              nanobind::handle gate_data, nanobind::list flows, bool keep_measurements, nanobind::handle copied);

}  // namespace sdim_native
