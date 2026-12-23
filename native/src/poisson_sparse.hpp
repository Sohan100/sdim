// Adds row_nonzeros (poisson_sparse.cpp) and poisson_marks (poisson_marks.cpp).
#pragma once

#include <nanobind/nanobind.h>

namespace sdim_native {

void bind_poisson_sparse(nanobind::module_& m);
void bind_poisson_marks(nanobind::module_& m);

}  // namespace sdim_native
