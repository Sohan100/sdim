// Batches of shots of an xdem file with rotations.
#pragma once

#include <nanobind/nanobind.h>

namespace sdim_native {

void register_xdem_shots(nanobind::module_& m);

}  // namespace sdim_native
