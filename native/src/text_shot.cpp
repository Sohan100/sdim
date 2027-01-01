// A noiseless shot of a circuit that has only been read from a text (text_shot.hpp).
#include "text_shot.hpp"

#include "column_shot.hpp"
#include "compile.hpp"
#include "core_engines.hpp"
#include "flat_ops.hpp"
#include "frame_small.hpp"
#include "kept_shots.hpp"
#include "long_run.hpp"
#include "noise_rates.hpp"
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
        if (--until_look_ == 0) let_others_run();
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
        // Reading the clock can take as long as some draws, so quick draws are looked at less often.
        const auto now = std::chrono::steady_clock::now();
        stride_ = now - last_ < std::chrono::microseconds(50) ? std::min(2 * stride_, 512U) : 16;
        until_look_ = stride_;
        last_ = now;
        if (now - looked_ < std::chrono::milliseconds(5)) return;
        {
            const nb::gil_scoped_release unlocked;
            std::this_thread::sleep_for(std::chrono::microseconds(20));     // or this thread has it again before another one wakes up
        }
        if (PyErr_CheckSignals() != 0) throw nb::python_error();
        looked_ = std::chrono::steady_clock::now();
    }

    PyObject* getrandbits_;
    std::uint32_t q_, stride_ = 16, until_look_ = 16;
    std::chrono::steady_clock::time_point looked_ = std::chrono::steady_clock::now(), last_ = looked_;
    nb::object bits_;
    std::vector<std::uint8_t>& deterministic_;
};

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

constexpr std::int64_t kWide = 1024;      // qubits from which a shot in vain, or one with noise, costs too much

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

// Takes the values of the RESET records out of the records of a shot.
template <class T>
void leave_out_resets(const CircuitCore& core, std::vector<T>& values) {
    CoreRuns runs;
    if (!list_runs(core, CoreList::gates, kMostRuns, runs, true)) throw std::logic_error("a shot has unknown gates");
    std::size_t from = 0, to = 0;
    RunWalk walk(runs);
    while (const CoreRun* const run = walk.next()) {
        const auto count = static_cast<std::size_t>(run->count);
        if (run->gate == kMeasureReset) {
            for (std::size_t i = 0; i < count; ++i, from += 2) values[to++] = values.at(from);
        } else if (run->gate == kCoreM || run->gate == kCoreMX) {
            for (std::size_t i = 0; i < count; ++i) values[to++] = values.at(from++);
        } else if (run->gate == kCoreReset) {
            from += count;
        }
    }
    if (from != values.size()) throw std::logic_error("a shot has another number of records");
    values.resize(to);
}

// The values as an array of one row.
template <class T>
nb::object one_row(const std::vector<T>& values, bool wide) {
    void* data = nullptr;
    auto& np = numpy_out_detail::numpy();
    if (!np.ok()) throw nb::python_error();
    nb::object out = nb::steal(np.empty(wide ? np.i64 : np.u8, 2, 1, values.size(), data));
    if (!out.is_valid()) throw nb::python_error();
    if (wide) std::copy(values.begin(), values.end(), static_cast<std::int64_t*>(data));
    else std::copy(values.begin(), values.end(), static_cast<std::uint8_t*>(data));
    return out;
}

// text_row(core, limits, isa, draw, free, wide, resets): the row of the first shot of sdim._measurement_records as uint8, or int64 if `wide`, for a
// circuit on qubits without noise, once it is sure that the circuit has a plan. `draw` gives the seed. None for any other circuit, with
// nothing drawn, or with a seed drawn if `free`, which says that a draw leaves no trace. Without `resets` it has no column for a RESET.
nb::object text_row(nb::handle object, const RowLimits& limits, const char* isa_text, nb::handle draw, bool free, bool wide, bool resets) {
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
    without_gil([&] {
        done = counted_records(*core, isa, sure ? std::numeric_limits<std::int64_t>::max() : most, &draws, values);
        if (done && !resets) leave_out_resets(*core, values);
    });
    if (!done) {
        if (sure) throw std::logic_error("a shot has no records");
        return nb::none();
    }
    return one_row(values, wide);
}

// Up to this many operations a shot on qubits takes less time than the search for the relations, on any circuit and on one of `has_checks`.
constexpr std::int64_t kAnyShot = 1 << 8, kCheckShot = 2500;

// The most runs of a circuit that takes the shot. One with random gates, or a code whose gates are ordered by check, has nearly as many
// runs as operations.
constexpr std::int64_t most_runs(std::int64_t operations) { return std::max(kAnyShot, operations / 3); }

// store_fits_shot(store, n): whether shot_row may take a circuit on n qubits that was made gate by gate, by the runs of its rows. The caller
// has looked at its size. False for a loop. The runs are those of CoreList::frames, or a few more where equal noise has params of its own.
bool store_fits_shot(nb::handle store, std::int64_t n) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    if (n >= kWide) return false;
    std::int64_t operations = 0, runs = 0, param = 0;
    std::int32_t gate = kNoGate;       // of the run that the next row may go on with
    for (std::int64_t row = 0; row < view.count; ++row) {
        const StoreRow& at = view.rows[row];
        if (at.gate == kLoopGate) return false;
        const std::int64_t count = at.end - view.start(row);
        operations += count;
        if (count == 0 || at.gate == 0 || at.gate == kCoreTick || at.gate == kCoreOutput || at.gate == kCoreDecision) continue;
        if (at.gate >= 1 && at.gate <= 4) {      // a Pauli moves no error
            gate = kNoGate;
            continue;
        }
        const bool sum = at.gate == kCoreDetector || at.gate == kCoreObservable;
        if (at.gate == gate && (sum || at.param == param)) continue;
        gate = at.gate;
        param = at.param;
        ++runs;
    }
    return runs <= most_runs(operations);
}

// Whether the gates on two qubits join a check with a qubit of a code, but for one in eight. A check has a record after at most six of
// these gates, and the other qubit has more than six or 1.5 times as many between its records. The rows of the tableau stay short then,
// and in a circuit with random gates many pairs are not like that.
bool has_checks(const CircuitCore& core, const CoreRuns& runs) {
    constexpr std::int32_t kMostOfCheck = 6;
    std::vector<std::int32_t> part(static_cast<std::size_t>(core.qudits())), gates(part.size(), 0), pairs;   // from one record of a qudit to the next
    for (std::size_t a = 0; a < part.size(); ++a) part[a] = static_cast<std::int32_t>(a);
    RunWalk walk(runs);
    while (const CoreRun* const run = walk.next()) {
        if (run->gate >= 9 && run->gate <= kCoreSwap) {
            for (std::int64_t k = 0; k < 2 * run->count; ++k) {
                const std::int32_t own = part[static_cast<std::size_t>(run->at[k])];
                ++gates[static_cast<std::size_t>(own)];
                pairs.push_back(own);
            }
        } else if (run->gate == kMeasureReset || run->gate == kCoreM || run->gate == kCoreMX || run->gate == kCoreReset) {
            for (std::int64_t k = 0; k < run->count; ++k) {
                part[static_cast<std::size_t>(run->at[k])] = static_cast<std::int32_t>(gates.size());
                gates.push_back(0);
            }
        }
    }
    std::size_t others = 0;
    for (std::size_t k = 0; k < pairs.size(); k += 2) {
        const auto [few, many] = std::minmax(gates[static_cast<std::size_t>(pairs[k])], gates[static_cast<std::size_t>(pairs[k + 1])]);
        others += few > kMostOfCheck || (many <= kMostOfCheck && 2 * many < 3 * few);
    }
    return 16 * others <= pairs.size();
}

// shot_row(core, ways, isa, draw, wide): the first row of a call without the columns of RESET, as uint8 or int64 (`wide`), from a tableau shot
// for a small circuit on qubits with or without noise. It is the row of related_row, which needs the relations. `ways` are (_plain_rate, _slow_count,
// *_digits(q), MAX_BLOCK_WORK) of sdim._frame_forward and `draw` gives the seed. None, with nothing drawn, for any other circuit. The call
// after it has to search. With the columns of RESET the two calls would take longer together than with the search in the first.
nb::object shot_row(nb::handle object, const nb::tuple& ways, const char* isa_text, nb::handle draw, bool wide) {
    CoreRecords out;
    out.core = core_of(object);
    const CircuitCore& core = *out.core;
    const std::int64_t operations = core.totals().operations;
    // The tableau of a wide circuit takes more time and memory than the search, 48 MiB for 40,000 qubits.
    if (core.in_loop() || core.dimension() != 2 || operations > kCheckShot || core.qudits() >= kWide) return nb::none();
    Isa isa;
    if (!isa_from_name(isa_text, isa) || !isa_supported(isa)) throw nb::value_error("this CPU or build has no kernels for this isa");
    for (const CoreKind& kind : core.kinds()) {
        if (kind.gate != kCoreN1 && kind.gate != kCoreN2) continue;
        const bool two = kind.gate == kCoreN2;
        UniformRate rate;
        if (kind.channel == 't' || (!two && kind.channel == '2')) return nb::none();
        const RateFound found = uniform_rate(two ? '2' : kind.channel, kind.p, 2, rate);
        if (found != RateFound::none && found != RateFound::some) return nb::none();
    }
    CoreRuns runs;      // so that the detectors and observables are sums
    if (!list_runs(core, CoreList::frames, most_runs(operations), runs, true)) return nb::none();
    if (operations > kAnyShot && !has_checks(core, runs)) return nb::none();
    std::uint64_t start, gamma;
    stream_key_of(nb::cast<std::uint64_t>(draw()), start, gamma);
    const auto words = nb::cast<std::int64_t>(ways[3]);
    std::vector<CoreRecords::Error> errors;
    runs = {};
    if (!core_events(core, runs, ways[0], ways[1], nb::cast<std::int64_t>(ways[2]), words, nb::cast<std::int64_t>(ways[4]), start, gamma, errors))
        throw std::logic_error("a shot has no events");
    CounterDraws draws(std::move(errors), start, gamma, words);
    bool done = false;
    without_gil([&] {
        done = noisy_records(isa, draws, out, &runs);
        if (done) leave_out_resets(core, out.values);
    });
    if (!done) throw std::logic_error("a shot has no records");
    return one_row(out.values, wide);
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

nb::object related_row(const std::shared_ptr<const CircuitCore>& object, const Relations& relations, const nb::tuple& ways, nb::handle draw, bool wide,
                       bool resets) {
    CoreRecords out;
    out.core = object;
    const CircuitCore& core = *object;
    if (!wide && core.dimension() > 256) throw nb::value_error("a byte doesn't hold the values");
    CoreRuns runs;
    // The events of a shot have the rounds of a loop written out, and a plan doesn't. With a loop this row takes as long as the rest of the
    // plan, which the next call would need as well.
    for (std::int64_t row = 0; row < core.rows(); ++row) {
        if (core.body(row) >= 0) return nb::none();
    }
    std::uint64_t start, gamma;
    stream_key_of(nb::cast<std::uint64_t>(draw()), start, gamma);
    const auto words = nb::cast<std::int64_t>(ways[3]);
    std::vector<CoreRecords::Error> errors;
    if (!core_events(core, runs, ways[0], ways[1], nb::cast<std::int64_t>(ways[2]), words, nb::cast<std::int64_t>(ways[4]), start, gamma, errors))
        throw std::logic_error("the noise of a plan is unknown");
    CounterDraws draws(std::move(errors), start, gamma, words);
    without_gil([&] {
        related_records(relations, draws, out, runs);
        if (!resets) leave_out_resets(core, out.values);
    });
    return one_row(out.values, wide);
}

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
constexpr std::int64_t kWideColumns = 1500;     // above it, one measurement of each qubit at most, as each layer costs more
// Fewer for a text with a loop, as in on_columns. A long text on 257 qubits, with 12 operations for each of its words, took 191 ms and 200 MB
// by columns and 20 ms and 55 MB by symbols.
constexpr std::int64_t kLoopColumns = 256;
// A layer with one random record takes the columns about as long as one with many. With one in each, 1,000 layers on 600 qubits took 2.3 ms
// by columns and 2.0 by symbols, 4,000 took 8.1 and 4.6. With four in each of 4,000 on 256 qubits it was 7.6 and 9.6.
constexpr std::int64_t kLayers = 512, kPerLayer = 4;

// How many measured qubits had an H before that no other H, measurement or reset has undone. Their outcomes are mostly random. If most
// are, the tableau by columns takes less time than the symbols of core_records, which are for codes. The other gates don't count.
// `layers` gets the number of runs with such a measurement.
std::int64_t likely_random(const CoreRuns& runs, std::int64_t n, std::int64_t& layers) {
    std::vector<std::uint8_t> open(static_cast<std::size_t>(n));
    std::int64_t random = 0;
    for (const CoreRun& run : runs.runs) {
        const std::int64_t before = random;
        if (run.gate == 5 || run.gate == 6) {
            for (std::int64_t k = 0; k < run.count; ++k) open[static_cast<std::size_t>(run.at[k])] ^= 1;
        } else if (run.gate == kCoreM || run.gate == kMeasureReset) {
            for (std::int64_t k = 0; k < run.count; ++k) random += std::exchange(open[static_cast<std::size_t>(run.at[k])], 0);
        } else if (run.gate == kCoreMX) {
            for (std::int64_t k = 0; k < run.count; ++k) random += !std::exchange(open[static_cast<std::size_t>(run.at[k])], 1);
        } else if (run.gate == kCoreReset) {
            for (std::int64_t k = 0; k < run.count; ++k) open[static_cast<std::size_t>(run.at[k])] = 0;
        }
        layers += random != before;
    }
    return random;
}

// Whether the first tableau shot of a circuit on qubits runs by columns. Needs no GIL.
bool first_by_columns(const CircuitCore& core) {
    const std::int64_t n = core.qudits();
    if (n < kLeastColumns) return false;
    const bool few_rounds = core.totals().operations <= 12 * core.word_count();
    // Texts with gates such as Y run by columns in every shot (tableau_columns of circuit_core_calls.cpp).
    if (core.rewritten()) return few_rounds;
    if (n > kMostColumns) return false;
    // Columns write out all rounds of a loop, and symbols leave out what repeats. So a text with a loop only goes to columns where its
    // later shots do so too, as on_columns of circuit_core_calls.cpp says. This bounds the memory.
    if (!few_rounds || n >= kLoopColumns)
        for (std::int64_t row = 0; row < core.rows(); ++row)
            if (core.body(row) >= 0) return false;
    CoreRuns runs;
    if (!list_runs(core, CoreList::gates, kMostRuns, runs)) return false;
    std::int64_t layers = 0;
    const std::int64_t records = core.totals().records, random = likely_random(runs, n, layers);
    if (layers > kLayers && random < kPerLayer * layers) return false;
    if (n > kWideColumns) return 10 * random >= 9 * records && records <= n && 2 * records >= n;
    return 4 * random >= records && random;
}

bool text_shot(nb::handle object, bool first, Isa isa, PyObject* getrandbits, CoreRecords& out) {
    const std::shared_ptr<const CircuitCore> held = out.core;
    const CircuitCore& core = *held;
    if (core.in_loop()) return false;
    PythonDraws draws(getrandbits, static_cast<std::uint32_t>(core.dimension()), out.deterministic);
    std::shared_ptr<const FlatOps> ops;
    if (core.dimension() == 2) {
        bool columns = !first && tableau_columns(object);
        ops = shot_operations(object);
        if (!ops && (first || columns)) {
            const nb::gil_scoped_release unlocked;
            if (columns || first_by_columns(core)) ops = column_operations(core);
        }
    }
    if (ops) {
        const ColumnDraw draw{[](void* from) { return static_cast<int>(static_cast<PythonDraws*>(from)->draw()); }, &draws};
        out.values.reserve(static_cast<std::size_t>(ops->measurements));
        out.deterministic.reserve(static_cast<std::size_t>(ops->measurements));
        column_shot(*ops, ops->live.data(), isa, has_fast_pext(), draw, out.values, out.deterministic);
    } else {
        out.deterministic.assign(static_cast<std::size_t>(core.totals().records), 1);
        std::vector<std::uint32_t> values;
        if (!core_records(core, isa, draws, values, out.left_out)) return false;
        if (values.size() != out.deterministic.size()) throw std::logic_error("a shot has another number of records");
        out.values.assign(values.begin(), values.end());
    }
    keep_of_shot(object, out, std::move(ops));
    return true;
}

void bind_text_shot(nb::module_& m) {
    m.def("store_fits_shot", &store_fits_shot, nb::arg("store"), nb::arg("n"));
    m.def("shot_row", &shot_row, nb::arg("core"), nb::arg("ways"), nb::arg("isa"), nb::arg("draw"), nb::arg("wide"));
    m.def("text_row", &text_row, nb::arg("core"), nb::arg("limits"), nb::arg("isa"), nb::arg("draw"), nb::arg("free"), nb::arg("wide"),
          nb::arg("resets") = true);
    m.def("text_bytes", &text_bytes, nb::arg("core"), nb::arg("seed"));
}

}  // namespace sdim_native
