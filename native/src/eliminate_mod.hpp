// Gauss-Jordan elimination modulo a prime, for the model of a reference shot at q > 2 (sdim._reference_affine).
#pragma once

#include <cstdint>

#include "cpu.hpp"

namespace sdim_native {

// From m shots by shot, `shots` (m, g) with entries in [0, q): writes to out (k, g) the rows with the unit draws, row j
// having 1 in column pivots[j] and 0 in the other columns of `pivots`. False, with out unspecified, where the shots do
// not span those columns, or where a combination of shots that is zero there is not zero in every column.
//
// Requires a prime q < 2**31, 1 <= k <= m and every pivot in [0, g). The rows are unique, so they do not depend on isa.
// Takes O(k m (g - k / 2)) additions of a product, in blocks of 32 pivots that are reduced once.
bool eliminate_mod(const std::int64_t* shots, std::int64_t m, std::int64_t g, const std::int64_t* pivots, std::int64_t k,
                   std::int64_t q, Isa isa, std::int64_t* out);

}  // namespace sdim_native
