// Adds poisson_sparse, packed_nonzeros and rows_nonzeros (poisson_sparse.cpp).
#pragma once

#include <nanobind/nanobind.h>

namespace sdim_native {

void bind_poisson_sparse(nanobind::module_& m);

}  // namespace sdim_native
