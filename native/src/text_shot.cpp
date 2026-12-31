// A noiseless shot of a circuit that has only been read from a text (text_shot.hpp).
#include "text_shot.hpp"

#include "column_shot.hpp"
#include "compile.hpp"
#include "core_engines.hpp"
#include "flat_ops.hpp"
#include "long_run.hpp"
#include "numpy_out.hpp"
#include "record_plan.hpp"

#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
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
        return draw();
    }
    std::uint32_t draw() {
        if (++drawn_ % 16 == 0) let_others_run();
        for (;;) {
            const nb::object drawn = nb::steal(PyObject_CallOneArg(getrandbits_, bits_.ptr()));
            if (!drawn.is_valid()) throw nb::python_error();
            const long long value = PyLong_AsLongLong(drawn.ptr());
            if (value == -1 && PyErr_Occurred()) throw nb::python_error();
            if (value < static_cast<long long>(q_)) return static_cast<std::uint32_t>(value);
        }
    }

private:
    // The run holds the GIL for its draws. Every 5 ms, Python's own interval, another thread gets it, and Ctrl+C can end the run.
    void let_others_run() {
        const auto now = std::chrono::steady_clock::now();
        if (now - looked_ < std::chrono::milliseconds(5)) return;
        {
            const nb::gil_scoped_release unlocked;
            std::this_thread::sleep_for(std::chrono::microseconds(20));     // or this thread has it again before another one wakes up
        }
        if (PyErr_CheckSignals() != 0) throw nb::python_error();
        looked_ = std::chrono::steady_clock::now();
    }

    PyObject* getrandbits_;
    std::uint32_t q_, drawn_ = 0;
    std::chrono::steady_clock::time_point looked_ = std::chrono::steady_clock::now();
    nb::object bits_;
    std::vector<std::uint8_t>& deterministic_;
};

// The operations of a text for the tableau by columns (column_shot.hpp), and the operands that they name. Null for a circuit with
// other gates.
struct ColumnOps {
    FlatOps flat;
    std::vector<std::int64_t> qudits, targets;
};
std::unique_ptr<ColumnOps> column_ops(const CircuitCore& core, const CoreRuns& runs) {
    static constexpr Op ops[] = {Op::pauli, Op::pauli, Op::pauli, Op::pauli, Op::pauli, Op::h, Op::h_inv, Op::p, Op::p_inv,
                                 Op::cnot, Op::cnot_inv, Op::cz, Op::cz_inv, Op::swap, Op::measure, Op::measure_x, Op::reset};
    auto made = std::make_unique<ColumnOps>();
    FlatOps& flat = made->flat;
    std::size_t size = 0;
    for (const CoreRun& run : runs.runs) size += static_cast<std::size_t>(run.count);
    made->qudits.reserve(size);
    made->targets.reserve(size);
    flat.blocks.reserve(runs.runs.size());
    flat.n = core.qudits();
    flat.d = core.dimension();
    for (const CoreRun& run : runs.runs) {
        const std::int32_t* const w = run.at;
        const auto first = static_cast<std::int64_t>(made->qudits.size()), end = first + run.count;
        const bool pairs = run.gate >= kCoreCnot && run.gate < kCoreM;
        if (run.gate != kMeasureReset && (run.gate < 1 || run.gate > kCoreReset)) return nullptr;
        for (std::int64_t k = 0; k < run.count; ++k) {
            made->qudits.push_back(pairs ? w[2 * k] : w[k]);
            made->targets.push_back(pairs ? w[2 * k + 1] : w[k]);
        }
        if (run.gate == kMeasureReset) {
            for (std::int64_t k = first; k < end; ++k) {
                flat.blocks.push_back({Op::measure, 0, 0, k, k + 1});
                flat.blocks.push_back({Op::reset, 0, 0, k, k + 1});
            }
            flat.measurements += 2 * run.count;
            continue;
        }
        const auto power = static_cast<std::int32_t>(run.gate & 1 ? 1 : flat.d - 1);
        const bool pauli = run.gate <= 4, x = run.gate <= 2;
        flat.blocks.push_back({ops[run.gate], pauli && x ? power : 0, pauli && !x ? power : 0, first, end});
        if (run.gate >= kCoreM) flat.measurements += run.count;
    }
    flat.count = static_cast<std::int64_t>(size);
    flat.qudits = made->qudits.data();
    flat.targets = made->targets.data();
    return made;
}

// Counts the terms that the forms of the records have at most: a random record has one, and any other at most one for each random
// record before it. The run ends with TooMany above `most`, or once four random records for each qudit, or kSample, say that it will get there. The outcomes
// are those of `draws`, or all 0 without it.
struct TooMany {};
constexpr std::int64_t kSample = 512;
class CountedTerms final : public OutcomeSource {
public:
    CountedTerms(std::int64_t records, std::int64_t n, std::int64_t most, SymbolDraws* draws)
        : records_(records), sample_(std::clamp<std::int64_t>(4 * n, 128, kSample)), most_(most), draws_(draws) {}
    std::uint32_t outcome(std::int64_t record) override {
        terms_ += (record - at_) * random_++ + 1;
        at_ = record + 1;
        if (terms_ > most_) throw TooMany{};
        if (random_ == sample_) {       // the same share of random records up to the end
            const double share = static_cast<double>(sample_) / static_cast<double>(at_), all = static_cast<double>(records_);
            if (share * (1 - share) * all * all / 2 > static_cast<double>(most_)) throw TooMany{};
        }
        return draws_ ? draws_->next() : 0;
    }
    bool few() const { return terms_ + (records_ - at_) * random_ <= most_; }

private:
    std::int64_t records_, sample_, most_, terms_ = 0, at_ = 0, random_ = 0;
    SymbolDraws* draws_;
};

// Whether the run gave `values` with few enough terms.
bool counted_records(const CircuitCore& core, Isa isa, std::int64_t most, SymbolDraws* draws, std::vector<std::uint32_t>& values) {
    CountedTerms source(core.totals().records, core.qudits(), most, draws);
    std::int64_t left_out = 0;
    try {
        return core_records(core, isa, source, values, left_out) && source.few();
    } catch (const TooMany&) {
        return false;
    }
}

using RowLimits = std::tuple<std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t>;

// sdim._measurement_records makes a plan for the records of a noiseless circuit on qubits, whose first row has the outcomes of
// core_records then, if the two functions say so and the forms of the records have at most `most` terms.
bool may_have_plan(const CircuitCore& core, const RowLimits& limits) {
    const std::int64_t records = core.totals().records;
    return core.totals().operations <= std::get<0>(limits) && records >= 1
        && records <= 8 * std::get<1>(limits) / std::max<std::int64_t>(core.qudits(), 1);
}
bool has_plan(const CircuitCore& core, const RowLimits& limits, RecordFrame* frame) {
    const std::int64_t reached = std::get<4>(limits), probed = std::get<6>(limits), probed_per = std::get<7>(limits), n = core.qudits();
    CoreRuns runs;      // so that the detectors and observables are sums too
    if (!list_runs(core, CoreList::frames, kMostRuns, runs, true)) return false;
    if (!frame) return true;
    if (!frame->read_gates(core, nb::handle())) return false;
    const std::int64_t last = std::min(core.totals().records, n + probed + n / probed_per);
    return !tangled_gates(n, 2, frame->gate_list(), frame->gate_factors().data(), core.totals().records, reached, 1, last);
}

constexpr std::int64_t kWide = 1024;      // qubits from which a shot in vain costs too much

// What the runs of a text say about the terms of its records. A random record needs an H or an M_X of its own before it.
struct Guess {
    bool sure = false;      // they are at most `most`
    bool late = true;       // the first kSample random records can only come in the second half of the operations, if at all
};
Guess guess_terms(const CircuitCore& core, std::int64_t most) {
    CoreRuns runs;
    if (!list_runs(core, CoreList::gates, kMostRuns, runs)) return {};
    std::int64_t all = 0, before = 0, open = 0, measured = 0;
    for (const CoreRun& run : runs.runs) all += run.count;
    double terms = 0;
    bool late = true;
    for (const CoreRun& run : runs.runs) {
        before += run.count;
        if (run.gate == 5 || run.gate == 6 || run.gate == kCoreMX) open += run.count;
        if (run.gate != kCoreM && run.gate != kCoreMX && run.gate != kCoreReset && run.gate != kMeasureReset) continue;
        const std::int64_t made = run.gate == kMeasureReset ? 2 * run.count : run.count;
        measured += made;
        const std::int64_t random = std::min(open, measured);
        terms += static_cast<double>(made) * static_cast<double>(random + 1);
        if (late && random >= kSample) late = 2 * before > all;
        if (!late && terms > static_cast<double>(most)) break;
    }
    return {terms <= static_cast<double>(most), late};
}

// text_row(core, limits, isa, draw, wide): the row of the first shot of sdim._measurement_records as uint8, or int64 if `wide`, for a
// circuit on qubits without noise, once it is sure that the circuit has a plan. `draw` gives the seed. None for any other circuit, with
// nothing drawn, or with a seed drawn if `free`, which says that a draw leaves no trace.
nb::object text_row(nb::handle object, const RowLimits& limits, const char* isa_text, nb::handle draw, bool free, bool wide) {
    const std::shared_ptr<const CircuitCore> core = core_of(object);
    Isa isa;
    if (!isa_from_name(isa_text, isa) || !isa_supported(isa)) throw nb::value_error("this CPU or build has no kernels for this isa");
    if (core->in_loop() || core->dimension() != 2 || !without_noise(*core)) return nb::none();
    RecordFrame* frame = nullptr;
    nb::object frame_owner;
    if (core->qudits() >= std::get<5>(limits)) frame_owner = new_record_frame(core->qudits(), 2, frame);
    if (!may_have_plan(*core, limits)) return nb::none();
    // Each record is of one gate at least. With r random records the forms have r terms and at most r for each of the others.
    const std::int64_t records = core->totals().records, most = std::get<2>(limits) + std::get<3>(limits) * records, half = records / 2 + 1;
    const bool few = half < std::int64_t{1} << 31 && half * half + records <= most;
    std::vector<std::uint32_t> values;
    // A text of which that isn't sure has its terms counted, by the shot itself or by a run before it that has no seed. The run stops
    // early if there are too many. A wide text, or one where they come late, would lose too much time with it.
    bool sure = few, done = true;
    without_gil([&] {
        if (!few) {
            const Guess guess = guess_terms(*core, most);
            sure = guess.sure;
            done = sure || (core->qudits() < kWide && !guess.late);
        }
        done = done && has_plan(*core, limits, frame);
        if (done && !sure && !free) done = sure = counted_records(*core, isa, most, nullptr, values);
    });
    if (!done) return nb::none();
    SymbolDraws draws(2, nb::cast<std::uint64_t>(draw()), 0);
    without_gil([&] { done = counted_records(*core, isa, sure ? std::numeric_limits<std::int64_t>::max() : most, &draws, values); });
    if (!done) {
        if (sure) throw std::logic_error("a shot has no records");
        return nb::none();
    }
    void* data = nullptr;
    auto& np = numpy_out_detail::numpy();
    if (!np.ok()) throw nb::python_error();
    nb::object out = nb::steal(np.empty(wide ? np.i64 : np.u8, 2, 1, values.size(), data));
    if (!out.is_valid()) throw nb::python_error();
    if (wide) std::copy(values.begin(), values.end(), static_cast<std::int64_t*>(data));
    else std::copy(values.begin(), values.end(), static_cast<std::uint8_t*>(data));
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

// The numbers of qubits for which a shot may run by columns. They take n^2 / 2 bytes.
constexpr std::int64_t kLeastColumns = 32, kMostColumns = 8192;
constexpr std::int64_t kWideColumns = 1500;     // above it, one measurement of each qubit at most

// Whether most measured qubits had an H before that no other H, measurement or reset has undone. Most outcomes are random then, and
// the tableau by columns takes less time than the symbols of core_records, which are for codes. The other gates don't
// count. In a wide text the columns take longer for each layer of measurements, so nearly all of its records have to be such.
bool mostly_random(const CoreRuns& runs, std::int64_t n, std::int64_t records) {
    std::vector<std::uint8_t> open(static_cast<std::size_t>(n));
    std::int64_t random = 0;
    for (const CoreRun& run : runs.runs) {
        if (run.gate == 5 || run.gate == 6) {
            for (std::int64_t k = 0; k < run.count; ++k) open[static_cast<std::size_t>(run.at[k])] ^= 1;
        } else if (run.gate == kCoreM || run.gate == kMeasureReset) {
            for (std::int64_t k = 0; k < run.count; ++k) random += std::exchange(open[static_cast<std::size_t>(run.at[k])], 0);
        } else if (run.gate == kCoreMX) {
            for (std::int64_t k = 0; k < run.count; ++k) random += !std::exchange(open[static_cast<std::size_t>(run.at[k])], 1);
        } else if (run.gate == kCoreReset) {
            for (std::int64_t k = 0; k < run.count; ++k) open[static_cast<std::size_t>(run.at[k])] = 0;
        }
    }
    if (n > kWideColumns) return 10 * random >= 9 * records && records <= n && 2 * records >= n;
    return 4 * random >= records && random;
}

// The shot of text_shot for a circuit on qubits by columns, or false, with nothing drawn, for one that core_records should run.
bool by_columns(const CircuitCore& core, Isa isa, PythonDraws& draws, CoreRecords& out) {
    std::unique_ptr<ColumnOps> ops;
    std::vector<std::uint8_t> live;
    {
        const nb::gil_scoped_release unlocked;
        CoreRuns runs;
        if (list_runs(core, CoreList::gates, kMostRuns, runs) && mostly_random(runs, core.qudits(), core.totals().records)) {
            ops = column_ops(core, runs);
        }
        if (ops && core.qudits() > kSmallColumns) live = column_liveness(ops->flat);
    }
    if (!ops) return false;
    const FlatOps& flat = ops->flat;
    out.deterministic.clear();
    const ColumnDraw draw{[](void* from) { return static_cast<int>(static_cast<PythonDraws*>(from)->draw()); }, &draws};
    column_shot(flat, live.data(), isa, has_fast_pext(), draw, out.values, out.deterministic);
    return true;
}

bool text_shot(Isa isa, PyObject* getrandbits, CoreRecords& out) {
    const CircuitCore& core = *out.core;
    if (core.in_loop()) return false;
    out.deterministic.assign(static_cast<std::size_t>(core.totals().records), 1);
    PythonDraws draws(getrandbits, static_cast<std::uint32_t>(core.dimension()), out.deterministic);
    if (core.dimension() == 2 && core.qudits() >= kLeastColumns && core.qudits() <= kMostColumns
            && by_columns(core, isa, draws, out)) return true;
    std::vector<std::uint32_t> values;
    if (!core_records(core, isa, draws, values, out.left_out)) return false;
    if (values.size() != out.deterministic.size()) throw std::logic_error("a shot has another number of records");
    out.values.assign(values.begin(), values.end());
    return true;
}

void bind_text_shot(nb::module_& m) {
    m.def("text_row", &text_row, nb::arg("core"), nb::arg("limits"), nb::arg("isa"), nb::arg("draw"), nb::arg("free"), nb::arg("wide"));
    m.def("text_bytes", &text_bytes, nb::arg("core"), nb::arg("seed"));
}

}  // namespace sdim_native
