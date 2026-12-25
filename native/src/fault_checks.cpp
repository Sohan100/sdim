// The noise gates of a circuit for FaultWalk of fault_block.hpp, and FaultWalk as the tests call it.
#include "compile.hpp"
#include "fault_block.hpp"
#include "numpy_out.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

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

using Table64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Places = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// Appends the ints of a list in [low, high) to `out`. False where there is another item.
bool read_ints(PyObject* list, size_t n, int64_t low, int64_t high, std::vector<int64_t>& out) {
    if (!PyList_CheckExact(list) || static_cast<size_t>(PyList_GET_SIZE(list)) != n) return false;
    out.resize(n);
    for (size_t i = 0; i < n; ++i)
        if (!instruction_int64(PyList_GET_ITEM(list, static_cast<Py_ssize_t>(i)), out[i]) || out[i] < low || out[i] >= high)
            return false;
    return true;
}

// sdim._fault_block.fault_gates from the lists of sdim.dem._noise_rows and the rows (instruction, op, IR index) of
// the sweep's noise gates: (the argument `gates` of FaultWalk, instruction, qudit, kind). None for a circuit with a
// table of Paulis, a probability that is NaN or a list that holds something else, and Python then reads them.
nb::object fault_gates(nb::list codes, nb::list q0s, nb::list q1s, nb::list pis, nb::list gate_rows, Places places,
                       int64_t d, Table64 probe_count, Table64 probe_qudit, Table64 probe_kind, int64_t first_table,
                       int64_t last_table, nb::handle log_keep) {
    const size_t n = nb::len(codes);
    const int64_t n_codes = static_cast<int64_t>(probe_count.shape(0)), any = INT64_MAX;
    std::vector<int64_t> code, q0, q1, row;
    if (places.shape(1) != 3 || probe_qudit.shape(0) != static_cast<size_t>(4 * n_codes) ||
        probe_kind.shape(0) != static_cast<size_t>(4 * n_codes) || !read_ints(codes.ptr(), n, 0, n_codes, code) ||
        !read_ints(q0s.ptr(), n, -any, any, q0) || !read_ints(q1s.ptr(), n, -any, any, q1) ||
        !read_ints(gate_rows.ptr(), n, 0, static_cast<int64_t>(places.shape(0)), row) || nb::len(pis) != n)
        return nb::none();
    std::vector<double> p(n);
    std::vector<int64_t> start(n + 1, 0);
    std::vector<std::pair<int64_t, int64_t>> live;  // (the bin's key, the gate)
    std::vector<int64_t> always;
    for (size_t i = 0; i < n; ++i) {
        PyObject* x = PyList_GET_ITEM(pis.ptr(), static_cast<Py_ssize_t>(i));
        if (!PyFloat_CheckExact(x) || std::isnan(p[i] = PyFloat_AS_DOUBLE(x)) || (code[i] >= first_table && code[i] <= last_table))
            return nb::none();
        start[i + 1] = start[i] + probe_count.data()[code[i]];
        if (p[i] >= 1.0) always.push_back(static_cast<int64_t>(i));
        else if (p[i] > 0.0) live.emplace_back(std::bit_cast<int64_t>(p[i]) >> 49, static_cast<int64_t>(i));
    }
    const size_t probes = static_cast<size_t>(start[n]);
    std::vector<int64_t> instruction(probes), qudit(probes), kind(probes);
    for (size_t i = 0; i < n; ++i)
        for (int64_t k = start[i]; k < start[i + 1]; ++k) {
            const int64_t at = 4 * code[i] + k - start[i];
            const size_t to = static_cast<size_t>(k);
            instruction[to] = places.data()[3 * row[i]];
            qudit[to] = probe_qudit.data()[at] == 0 ? q0[i] : q1[i];
            kind[to] = probe_kind.data()[at];
        }
    // Gates with probabilities within a factor 9/8 share a geometric walk, in the order of the circuit.
    std::sort(live.begin(), live.end());
    std::vector<double> prob, keep;
    std::vector<int64_t> first, count, ends;
    prob.reserve(n), first.reserve(n), count.reserve(n);
    const auto add = [&](int64_t gate) {
        const size_t i = static_cast<size_t>(gate);
        prob.push_back(p[i]);
        first.push_back(start[i]);
        count.push_back(start[i + 1] - start[i]);
    };
    for (size_t a = 0, b; a < live.size(); a = b) {
        double pmax = 0.0;
        for (b = a; b < live.size() && live[b].first == live[a].first; ++b) {
            add(live[b].second);
            pmax = std::max(pmax, prob.back());
        }
        ends.push_back(static_cast<int64_t>(b));
        keep.push_back(nb::cast<double>(log_keep(pmax)));
    }
    for (const int64_t i : always) add(i);
    std::vector<int64_t> index(prob.size(), -1);
    const auto none = [] { return numpy_array(std::vector<int64_t>{}); };
    const nb::tuple walk = nb::make_tuple(d, numpy_array(std::move(prob)), numpy_array(std::move(first)),
                                          numpy_array(std::move(count)), numpy_array(std::move(index)),
                                          numpy_array(std::move(ends)), numpy_array(std::move(keep)), none(),
                                          numpy_array(std::vector<uint64_t>{}), none(), none());
    return nb::make_tuple(walk, numpy_array(std::move(instruction)), numpy_array(std::move(qudit)),
                          numpy_array(std::move(kind)));
}

}  // namespace

void bind_fault_checks(nb::module_& m) {
    m.def("fault_gates", &fault_gates, "codes"_a, "q0s"_a, "q1s"_a, "pis"_a, "gate_rows"_a, "places"_a.noconvert(),
          "d"_a, "probe_count"_a.noconvert(), "probe_qudit"_a.noconvert(), "probe_kind"_a.noconvert(), "first_table"_a,
          "last_table"_a, "log_keep"_a, "sdim._fault_block.fault_gates of a circuit without tables of Paulis, or None.");
    nb::class_<FaultWalk>(m, "FaultWalk", "The faults of a circuit in blocks of 256 shots, for the tests of fault_block.hpp.")
        .def(nb::init<const nb::tuple&, const nb::tuple&, const nb::tuple&>(), "gates"_a, "columns"_a, "logs"_a)
        .def("blocks", &blocks<uint64_t>, "states"_a.noconvert(), "out"_a.noconvert(), "after"_a.noconvert())
        .def("blocks", &blocks<uint32_t>, "states"_a.noconvert(), "out"_a.noconvert(), "after"_a.noconvert());
}

}  // namespace sdim_native
