// write_event_rows, from the rows of a GPU to the arrays of a caller.
#pragma once

#include <nanobind/nanobind.h>

namespace sdim_native {
void bind_gpu_out(nanobind::module_& m);
}
