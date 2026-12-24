// The detecting regions of a circuit object (regions.cpp). Private.
#pragma once

#include "circuit_core.hpp"

#include <nanobind/nanobind.h>

#include <memory>

namespace sdim_native {

// The regions of a circuit, or None for a circuit that sdim._regions has to take, errors included. `objects` and `resolve` are
// those of core_error_walk. `chosen` is None for all targets, or else the wanted ones in rising order, detectors first and then
// observables. `all_detectors` says that all detectors are among them. `drop_random` leaves out what a random outcome reaches.
// The caller holds the GIL.
nanobind::object detecting_regions(std::shared_ptr<const CircuitCore> core, nanobind::list objects, nanobind::handle resolve,
                                   nanobind::object chosen, bool all_detectors, bool drop_random);

void bind_regions(nanobind::module_& m);

}  // namespace sdim_native
