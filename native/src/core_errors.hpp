// The error model of a circuit object (core_errors.cpp). Private.
#pragma once

#include "circuit_core.hpp"
#include "dem_parts.hpp"
#include "error_walk.hpp"

#include <nanobind/nanobind.h>

#include <memory>

namespace sdim_native {

// The walk backwards over the object, with alike rounds of its loops walked once, or None for a circuit that sdim.dem has to
// take, errors included. `objects` are those of the HeldCircuit, `resolve` is sdim._core_errors._text_terms at this q,
// `table_rows` is that of sdim._core_errors._table_rows, and the probes are sdim.dem._PROBE_*. The result is a _CoreErrorWalk,
// whose columns(objects, sdim.dem._CLASS_NAME_LIST, merge) gives (detectors, observables, detector labels, observable labels,
// the columns of a ModelStore, False), or None. Where a gate has a PauliTable the last value is True and the columns are the
// arrays of its rows and responses instead. The caller holds the GIL.
nanobind::object core_error_walk(std::shared_ptr<const CircuitCore> core, nanobind::list objects, nanobind::handle resolve,
                                 nanobind::list table_rows, DemInt64 probe_count, DemInt64 probe_qudit, DemInt64 probe_kind,
                                 bool fold, uint32_t uncompared);

// Fills Walk::texts: the texts of detectors and observables that have no words in the object, read by `resolve`.
// False where it can't read one, which the walk gives up at.
bool read_texts(const CircuitCore& core, nanobind::list objects, nanobind::handle resolve, Walk& walk);

void bind_core_errors(nanobind::module_& m);

}  // namespace sdim_native
