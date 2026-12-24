// The error model of a circuit object (core_errors.cpp). Private.
#pragma once

#include "circuit_core.hpp"

#include <nanobind/nanobind.h>

#include <memory>

namespace sdim_native {

// (detectors, observables, detector labels, observable labels, the columns of a ModelStore) of the circuit's model, or None
// for a circuit that sdim.dem has to take, errors included. `objects` are those of the HeldCircuit, for the labels,
// class_names is sdim.dem._CLASS_NAME_LIST, and `resolve` is sdim._core_errors._text_terms at this q. The caller holds the GIL.
nanobind::object core_error_model(std::shared_ptr<const CircuitCore> core, nanobind::list objects, nanobind::handle class_names,
                                  nanobind::handle resolve, bool merge);

}  // namespace sdim_native
