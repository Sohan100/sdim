// FaultWalk of fault_block.hpp as the tests call it.
#include "compile.hpp"
#include "fault_block.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using sdim_faults::FaultWalk;
using States = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Out = nb::ndarray<T, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

// Fills out[c] with the block of states[c] and after[c] with its generator past the last draw.
template <typename T>
void blocks(const FaultWalk& walk, States states, Out<T> out,
            nb::ndarray<uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> after) {
    const size_t n = states.shape(0), rows = static_cast<size_t>(walk.num_rows());
    const size_t width = static_cast<size_t>(sizeof(T) == 8 ? sdim_faults::kWords : sdim_faults::kShots);
    if ((walk.dimension() == 2) != (sizeof(T) == 8) || states.shape(1) != 4 || after.shape(0) != n || after.shape(1) != 4 ||
        out.shape(0) != n || out.shape(1) != rows || out.shape(2) != width)
        throw nb::value_error("FaultWalk: arrays of the wrong shape");
    nb::gil_scoped_release release;
    for (size_t c = 0; c < n; ++c) walk.block(states.data() + 4 * c, out.data() + c * rows * width, after.data() + 4 * c);
}

}  // namespace

void bind_fault_checks(nb::module_& m) {
    nb::class_<FaultWalk>(m, "FaultWalk", "The faults of a circuit in blocks of 256 shots, for the tests of fault_block.hpp.")
        .def(nb::init<const nb::tuple&, const nb::tuple&, const nb::tuple&>(), "gates"_a, "columns"_a, "logs"_a)
        .def("blocks", &blocks<uint64_t>, "states"_a.noconvert(), "out"_a.noconvert(), "after"_a.noconvert())
        .def("blocks", &blocks<uint32_t>, "states"_a.noconvert(), "out"_a.noconvert(), "after"_a.noconvert());
}

}  // namespace sdim_native
