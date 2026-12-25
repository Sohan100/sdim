// The faults of a circuit that cause given errors (error_explain.cpp). Private.
#pragma once

#include "circuit_core.hpp"
#include "error_walk.hpp"

#include <nanobind/nanobind.h>

#include <memory>

namespace sdim_native {

// The noise gates of a walk with what each of their unit errors flips, ready to be looked up by detector and observable.
// `tables` has (2 * slot + qudits - 1, True, the masks of the listed classes) for a gate with class keys and (.., False, the
// powers of its Paulis, one after another) for another table. None for a circuit with too many detectors. The caller holds the GIL.
nanobind::object error_index(std::shared_ptr<const CircuitCore> core, const Walk& walk, nanobind::list tables);

void bind_error_explain(nanobind::module_& m);

}  // namespace sdim_native
