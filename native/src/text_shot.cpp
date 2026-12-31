// A noiseless shot of a circuit that has only been read from a text (text_shot.hpp).
#include "text_shot.hpp"

#include "compile.hpp"
#include "core_engines.hpp"
#include "long_run.hpp"
#include "numpy_out.hpp"
#include "record_plan.hpp"

#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

// random.choice(range(q)) for each random record, whose flag it clears.
class PythonDraws final : public OutcomeSource {
public:
    PythonDraws(PyObject* getrandbits, std::uint32_t q, std::vector<std::uint8_t>& deterministic)
        : getrandbits_(getrandbits), q_(q), bits_(nb::steal(PyLong_FromLong(std::bit_width(q)))), deterministic_(deterministic) {
        if (!bits_.is_valid()) throw nb::python_error();
    }
    std::uint32_t outcome(std::int64_t record) override {
        deterministic_.at(static_cast<std::size_t>(record)) = 0;
        for (;;) {
            const nb::object drawn = nb::steal(PyObject_CallOneArg(getrandbits_, bits_.ptr()));
            if (!drawn.is_valid()) throw nb::python_error();
            const long long value = PyLong_AsLongLong(drawn.ptr());
            if (value == -1 && PyErr_Occurred()) throw nb::python_error();
            if (value < static_cast<long long>(q_)) return static_cast<std::uint32_t>(value);
        }
    }

private:
    PyObject* getrandbits_;
    std::uint32_t q_;
    nb::object bits_;
    std::vector<std::uint8_t>& deterministic_;
};

// Random outcomes that are all 0. It counts the terms that the forms of the records have at most: a random record has one, and
// any other at most one for each random record before it.
class CountedTerms final : public OutcomeSource {
public:
    std::uint32_t outcome(std::int64_t record) override {
        terms_ += (record - at_) * random_++ + 1;
        at_ = record + 1;
        return 0;
    }
    std::int64_t terms(std::int64_t records) const { return terms_ + (records - at_) * random_; }

private:
    std::int64_t terms_ = 0, at_ = 0, random_ = 0;
};

using RowLimits = std::tuple<std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t>;

// Whether sdim._measurement_records surely makes a plan for the records of a noiseless circuit on qubits, whose first row has the
// outcomes of core_records then. False says nothing.
bool has_plan(const CircuitCore& core, Isa isa, const RowLimits& limits, RecordFrame* frame) {
    const auto& [longest, work, usual, for_gate, reached, fewest, probed, probed_per] = limits;
    const std::int64_t records = core.totals().records, n = core.qudits();
    if (core.totals().operations > longest || records < 1 || records > 8 * work / std::max<std::int64_t>(n, 1)) return false;
    {
        CoreRuns runs;      // so that the detectors and observables are sums too
        if (!list_runs(core, CoreList::frames, kMostRuns, runs, true)) return false;
    }
    if (n >= fewest) {
        if (!frame->read_gates(core, nb::handle())) return false;
        const std::int64_t last = std::min(records, n + probed + n / probed_per);
        if (tangled_gates(n, 2, frame->gate_list(), frame->gate_factors().data(), records, reached, 1, last)) return false;
    }
    // Each record is of one gate at least. With r random records the forms have r terms and at most r for each of the others.
    const std::int64_t most = usual + for_gate * records, half = records / 2 + 1;
    if (half < std::int64_t{1} << 31 && half * half + records <= most) return true;
    CountedTerms source;
    std::vector<std::uint32_t> values;
    std::int64_t left_out = 0;
    return core_records(core, isa, source, values, left_out) && source.terms(records) <= most;
}

// text_row(core, limits, isa, draw, wide): the row of the first shot of sdim._measurement_records as uint8, or int64 if `wide`, for a
// circuit on qubits without noise, once it is sure that the circuit has a plan. `draw` gives the seed. None, with nothing drawn, for
// any other circuit.
nb::object text_row(nb::handle object, const RowLimits& limits, const char* isa_text, nb::handle draw, bool wide) {
    const std::shared_ptr<const CircuitCore> core = core_of(object);
    Isa isa;
    if (!isa_from_name(isa_text, isa) || !isa_supported(isa)) throw nb::value_error("this CPU or build has no kernels for this isa");
    if (core->in_loop() || core->dimension() != 2 || !without_noise(*core)) return nb::none();
    RecordFrame* frame = nullptr;
    nb::object frame_owner;
    if (core->qudits() >= std::get<5>(limits)) frame_owner = new_record_frame(core->qudits(), 2, frame);
    bool sure = false;
    without_gil([&] { sure = has_plan(*core, isa, limits, frame); });
    if (!sure) return nb::none();
    const std::uint64_t seed = nb::cast<std::uint64_t>(draw());
    std::vector<std::uint8_t> bytes;
    bool done = false;
    without_gil([&] { done = core_shot(*core, true, isa, seed, 0, bytes); });
    if (!done) throw std::logic_error("a shot has no records");
    void* data = nullptr;
    auto& np = numpy_out_detail::numpy();
    if (!np.ok()) throw nb::python_error();
    nb::object out = nb::steal(np.empty(wide ? np.i64 : np.u8, 2, 1, bytes.size(), data));
    if (!out.is_valid()) throw nb::python_error();
    if (wide) std::copy(bytes.begin(), bytes.end(), static_cast<std::int64_t*>(data));
    else std::memcpy(data, bytes.data(), bytes.size());
    return out;
}

// The records of a noiseless shot, a byte for each, without NumPy. None for a circuit that the other ways have to take.
nb::object text_bytes(nb::handle object, std::uint64_t seed) {
    const std::shared_ptr<const CircuitCore> core = core_of(object);
    if (!core || core->in_loop() || core->dimension() >= 128 || !without_noise(*core)) return nb::none();
    std::vector<std::uint8_t> bytes;
    bool done = false;
    without_gil([&] { done = core_shot(*core, false, best_isa(), seed, 0, bytes); });
    if (!done) return nb::none();
    return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

}  // namespace

UnreadText unread_text(PyObject* unread) {
    if (!PyTuple_CheckExact(unread) || PyTuple_GET_SIZE(unread) != 2) return {};
    PyObject* const found = PyTuple_GET_ITEM(unread, 1);
    if (!PyTuple_CheckExact(found) || PyTuple_GET_SIZE(found) != 3 || !PyDict_CheckExact(PyTuple_GET_ITEM(found, 2))) return {};
    return {core_of(PyTuple_GET_ITEM(found, 0)), nb::borrow(PyTuple_GET_ITEM(found, 0)), nb::borrow(PyTuple_GET_ITEM(unread, 0)), nb::borrow(PyTuple_GET_ITEM(found, 2))};
}

bool without_noise(const CircuitCore& core) {
    return std::none_of(core.kinds().begin(), core.kinds().end(),
                        [](const CoreKind& kind) { return kind.gate == kCoreN1 || kind.gate == kCoreN2; });
}

bool text_shot(Isa isa, PyObject* getrandbits, CoreRecords& out) {
    const CircuitCore& core = *out.core;
    if (core.in_loop()) return false;
    out.deterministic.assign(static_cast<std::size_t>(core.totals().records), 1);
    PythonDraws draws(getrandbits, static_cast<std::uint32_t>(core.dimension()), out.deterministic);
    std::vector<std::uint32_t> values;
    if (!core_records(core, isa, draws, values, out.left_out)) return false;
    if (values.size() != out.deterministic.size()) throw std::logic_error("a shot has another number of records");
    out.values.assign(values.begin(), values.end());
    return true;
}

void bind_text_shot(nb::module_& m) {
    m.def("text_row", &text_row, nb::arg("core"), nb::arg("limits"), nb::arg("isa"), nb::arg("draw"), nb::arg("wide"));
    m.def("text_bytes", &text_bytes, nb::arg("core"), nb::arg("seed"));
}

}  // namespace sdim_native
