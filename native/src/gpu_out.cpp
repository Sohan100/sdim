// The rows that come back from a GPU, as the arrays of a caller (sdim/_gpu_events.py). The kernels of a GPU are in gpu/.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "cpu.hpp"
#include "gpu_out.hpp"
#include "poisson_rows.hpp"

namespace sdim_native {
namespace {

namespace nb = nanobind;
using namespace nb::literals;

using Rows = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Values = nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// Writes the columns of `rows` to det and obs: bits at from = 0, and residues of `from` bytes otherwise. The arrays have one
// type of 1, 2, 4 or 8 bytes that holds a residue, or packed bits in uint8.
void write_event_rows(Rows rows, int from, Values det, Values obs, int64_t detectors, int64_t observables, bool packed,
                      bool around, const std::string& isa_text) {
    Isa isa;
    if (!isa_from_name(isa_text, isa) || !isa_supported(isa)) throw nb::value_error("this CPU does not have the instruction set");
    const auto n = static_cast<int64_t>(rows.shape(0)), stride = static_cast<int64_t>(rows.shape(1));
    const int bits = det.dtype().bits, item = packed ? 0 : bits / 8;
    if (from != 0 && from != 1 && from != 2 && from != 4) throw nb::value_error("rows have bits or values of 1, 2 or 4 bytes");
    const int64_t columns = from ? stride / from : std::min(stride, INT64_MAX / 8) * 8;
    const auto width = [&](int64_t c) { return static_cast<size_t>(packed ? (c + 7) / 8 : c); };
    if (detectors < 0 || observables < 0 || detectors > columns || observables > columns - detectors ||
        det.dtype() != obs.dtype() || (bits != 8 && bits != 16 && bits != 32 && bits != 64) || (packed && (from || bits != 8)) ||
        (!packed && item < from) || det.shape(0) != rows.shape(0) || obs.shape(0) != rows.shape(0) ||
        det.shape(1) != width(detectors) || obs.shape(1) != width(observables)) {
        throw nb::value_error("the arrays do not fit the rows");
    }
    const uint8_t* at = rows.data();
    const Write how = around ? Write::stream : Write::all;
    const auto put = [&](int64_t begin, int64_t some, void* to) {
        if (!some || !n) return;
        if (from) {
            write_residues(at, from, stride, n, begin, some, item, static_cast<uint8_t*>(to), how, isa);
        } else {
            write_columns(at, stride, n, begin, some, item, static_cast<uint8_t*>(to), how, isa);
        }
    };
    nb::gil_scoped_release release;
    put(0, detectors, det.data());
    put(detectors, observables, obs.data());
    if (around) write_fence();
}

}  // namespace

void bind_gpu_out(nb::module_& m) {
    // Without noconvert an array with strides would be copied, and the rows written to the copy.
    m.def("write_event_rows", &write_event_rows, "rows"_a.noconvert(), "from"_a, "det"_a.noconvert(), "obs"_a.noconvert(),
          "detectors"_a, "observables"_a, "packed"_a, "around"_a, "isa"_a);
}

}  // namespace sdim_native
