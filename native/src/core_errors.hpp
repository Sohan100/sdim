// The error model of a circuit object (core_errors.cpp). Private.
#pragma once

#include "circuit_core.hpp"
#include "dem_parts.hpp"

#include <nanobind/nanobind.h>

#include <memory>

namespace sdim_native {

// (detectors, observables, detector labels, observable labels, the columns of a ModelStore) of the circuit's model, or None
// for a circuit that sdim.dem has to take, errors included. `objects` are those of the HeldCircuit, for the labels,
// class_names is sdim.dem._CLASS_NAME_LIST, `resolve` is sdim._core_errors._text_terms at this q, `table_rows` is that of
// sdim._core_errors._table_rows, and the probes are sdim.dem._PROBE_*. The last value of the result is whether a gate has a
// PauliTable, and then the columns are the arrays of its rows and responses instead. The caller holds the GIL.
nanobind::object core_error_model(std::shared_ptr<const CircuitCore> core, nanobind::list objects, nanobind::handle class_names,
                                  nanobind::handle resolve, nanobind::list table_rows, DemInt64 probe_count,
                                  DemInt64 probe_qudit, DemInt64 probe_kind, bool merge, bool fold);

}  // namespace sdim_native
