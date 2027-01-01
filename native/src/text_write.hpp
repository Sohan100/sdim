#pragma once

#include <nanobind/nanobind.h>

namespace sdim_native {

// dem_text and dem_text_columns: the native writers of text_write.cpp.
void bind_text_write(nanobind::module_& m);
// LoopText: the text of a model with a long loop, piece by piece, of loop_text.cpp.
void bind_loop_text(nanobind::module_& m);
// stim_text: the native writer of stim_write.cpp.
void bind_stim_write(nanobind::module_& m);
// read_dem: the native reader of text_read.cpp.
void bind_text_read(nanobind::module_& m);
// read_stim_model: the native reader of Stim's error model text, of dem_text_read.cpp.
void bind_dem_text_read(nanobind::module_& m);

}  // namespace sdim_native
