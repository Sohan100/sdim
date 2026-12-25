// Flows of a Clifford circuit on the circuit object (flows.cpp). Private.
#pragma once

#include "circuit_core.hpp"

#include <nanobind/nanobind.h>

#include <memory>

namespace sdim_native {

// Each gives None where sdim._flows has to answer, errors included. The caller holds the GIL.

// Whether every flow of a list of sdim._flows.Flow holds.
nanobind::object flows_hold(std::shared_ptr<const CircuitCore> core, nanobind::list flows, bool is_unsigned);
// The list of sdim._flows.flow_generators. `flow` and `pauli` are the classes.
nanobind::object flow_generators(std::shared_ptr<const CircuitCore> core, nanobind::handle flow, nanobind::handle pauli);
// The list of sdim._flows.solve_flow_measurements.
nanobind::object solve_flows(std::shared_ptr<const CircuitCore> core, nanobind::list flows);

}  // namespace sdim_native
