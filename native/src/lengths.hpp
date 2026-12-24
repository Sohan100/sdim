// Checks of the lengths of the arrays a kernel is given, made at its entry.  They take constant time: a
// shape, or one element of an array of running totals.  They do not check the single elements of an array.
#pragma once

#include <nanobind/nanobind.h>

#include <cstdint>

namespace sdim_native {

// The first dimension of an array.
template <class Array>
inline int64_t len_of(const Array& array) {
    return static_cast<int64_t>(array.shape(0));
}

// Raises ValueError with this message, which names the argument.
inline void require(bool ok, const char* message) {
    if (!ok) throw nanobind::value_error(message);
}

}  // namespace sdim_native
