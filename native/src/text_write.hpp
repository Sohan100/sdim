#pragma once

#include <nanobind/nanobind.h>

namespace sdim_native {

// dem_text and stim_text: the native writers of text_write.cpp.
void bind_text_write(nanobind::module_& m);

}  // namespace sdim_native
