// A noiseless shot of a circuit that has only been read from a text (text_shot.hpp).
#include "text_shot.hpp"

#include "column_shot.hpp"
#include "compile.hpp"
#include "core_engines.hpp"
#include "flat_ops.hpp"
#include "kept_shots.hpp"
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
        if (!deterministic_.empty()) deterministic_.at(static_cast<std::size_t>(record)) = 0;       // or FoldedRecords has the flags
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

constexpr std::int64_t kLeastColumns = 32;      // the fewest qubits for which the first shot of a short text may run by columns
constexpr std::int64_t kWideColumns = 1500;     // above it, one measurement of each qubit at most, as each layer costs more
// Fewer for a text with a loop, as in on_columns. A long text on 257 qubits, with 12 operations for each of its words, took 191 ms and 200 MB
// by columns and 20 ms and 55 MB by symbols.
constexpr std::int64_t kLoopColumns = 256;
// For long texts. Up to kSmallColumns qubits, each layer with a random record takes the columns less time, whatever else the text has. With
// 600 layers of one random record each on 192 qubits it was 0.2 to 0.7 ms by columns and 0.5 to 4 by symbols.
// Above kSmallColumns, texts with few random records in each layer are harder to tell. There the columns collect up to 64 random measurements and
// apply them in one pass over all strings. A second one of the same qubit needs that pass at once. So they are slow where such qubits
// come back soon: with MX and M of one qubit at a time, 2,000 layers on 512 qubits took 10.3 ms by columns and 0.9 by symbols, and with
// the qubits in turn 0.7 and 1.1.
constexpr std::int64_t kLayers = 512, kPerLayer = 4, kBatch = 64;
// The most passes, times the qubits in use, for a random record, in a text with a gate on two qubits for each random record and in any other.
constexpr std::int64_t kPasses = 21, kPassesAlone = 10;

// What a text shows of the random records of its shot.
struct LikelyRandom {
    std::int64_t records = 0;
    std::int64_t layers = 0;        // runs with such a record
};

// Counts the measured qubits which had an H before that no other H, measurement or reset has undone. Their outcomes are mostly random. If
// most are, the tableau by columns takes less time than the symbols of core_records, which are for codes. The other gates don't count.
LikelyRandom likely_random(const CoreRuns& runs, std::int64_t n) {
    std::vector<std::uint8_t> open(static_cast<std::size_t>(n));
    LikelyRandom out;
    for (const CoreRun& run : runs.runs) {
        const std::int64_t before = out.records;
        if (run.gate == 5 || run.gate == 6) {
            for (std::int64_t k = 0; k < run.count; ++k) open[static_cast<std::size_t>(run.at[k])] ^= 1;
        } else if (run.gate == kCoreM || run.gate == kMeasureReset) {
            for (std::int64_t k = 0; k < run.count; ++k) out.records += std::exchange(open[static_cast<std::size_t>(run.at[k])], 0);
        } else if (run.gate == kCoreMX) {
            for (std::int64_t k = 0; k < run.count; ++k) out.records += !std::exchange(open[static_cast<std::size_t>(run.at[k])], 1);
        } else if (run.gate == kCoreReset) {
            for (std::int64_t k = 0; k < run.count; ++k) open[static_cast<std::size_t>(run.at[k])] = 0;
        }
        out.layers += out.records != before;
    }
    return out;
}

// What the columns of more than kSmallColumns qubits take for the records of likely_random().
struct WideCost {
    std::int64_t passes = 0;        // over all strings, before a qubit that is measured again and after each batch
    std::int64_t used = 0;          // qubits with an H, MX or gate on two qubits
    std::int64_t pairs = 0;         // gates on two qubits
};

WideCost wide_cost(const CoreRuns& runs, std::int64_t n) {
    std::vector<std::uint8_t> open(static_cast<std::size_t>(n)), used(static_cast<std::size_t>(n));
    std::vector<std::int64_t> waits(static_cast<std::size_t>(n), -1);       // the batch of the last random record of a qubit
    WideCost out;
    std::int64_t waiting = 0;
    for (const CoreRun& run : runs.runs) {
        const bool two = run.gate >= 9 && run.gate <= 12, h = run.gate == 5 || run.gate == 6, x = run.gate == kCoreMX;
        if (two) out.pairs += run.count;
        if (two || h || x)
            for (std::int64_t k = 0, all = two ? 2 * run.count : run.count; k < all; ++k)
                out.used += !std::exchange(used[static_cast<std::size_t>(run.at[k])], 1);
        if (!h && !x && run.gate != kCoreM && run.gate != kMeasureReset && run.gate != kCoreReset) continue;
        for (std::int64_t k = 0; k < run.count; ++k) {
            const auto qubit = static_cast<std::size_t>(run.at[k]);
            if (h) {
                open[qubit] ^= 1;
                continue;
            }
            const std::uint8_t after = x;
            if (std::exchange(open[qubit], after) == after || run.gate == kCoreReset) continue;
            if (waits[qubit] == out.passes || waiting == kBatch) {
                ++out.passes;
                waiting = 0;
            }
            waits[qubit] = out.passes;
            ++waiting;
        }
    }
    return out;
}

bool measures(const CoreKind& kind) { return kind.gate == kCoreM || kind.gate == kCoreMX || kind.gate == kMeasureReset; }
// Whether so few of the first `measured` rows with a measurement had a random record that the rest of the text isn't worth a look.
bool few_random(std::int64_t layers, std::int64_t measured) { return measured % 16 == 0 && 8 * layers <= measured; }

// Whether more than kLayers rows have a measurement. Without them no look for that many random layers can find them.
bool measures_often(const CircuitCore& core) {
    if (core.totals().records <= kLayers) return false;
    std::int64_t measured = 0;
    for (std::int64_t row = 0; row < core.rows() && measured <= kLayers; ++row) measured += measures(core.kind(row));
    return measured > kLayers;
}

// The random records of a row on one qubit each. `open` says which qubits had an odd number of H since their last measurement.
inline std::int64_t likely_of_row(const CircuitCore& core, std::int64_t row, std::vector<std::uint8_t>& open) {
    const CoreKind& kind = core.kind(row);
    const std::int32_t gate = kind.gate, *const first = core.words() + core.start(row), *const end = core.words() + core.end(row);
    const auto at = [&](const std::int32_t* w) -> std::uint8_t& { return open[static_cast<std::size_t>(*w)]; };
    std::int64_t random = 0;
    if (gate == 5 || gate == 6) {
        for (const std::int32_t* w = first; w != end; ++w) at(w) ^= 1;
    } else if (gate == kCoreReset) {
        for (const std::int32_t* w = first; w != end; ++w) at(w) = 0;
    } else if (measures(kind)) {
        const std::uint8_t after = gate == kCoreMX;
        for (const std::int32_t* w = first; w != end; ++w) random += std::exchange(at(w), after) != after;
    }
    return random;
}

// The same records and layers from the rows of a circuit, without a list of its runs and without the passes. Neighbouring rows of one
// kind are one layer, as in that list, since many programs write a line for each gate. False if the circuit has a loop.
bool likely_in_rows(const CircuitCore& core, LikelyRandom& out) {
    std::vector<std::uint8_t> open(static_cast<std::size_t>(core.qudits()));
    std::int64_t last = -1, end = -1;
    bool counted = false;           // the layer of the row before
    for (std::int64_t row = 0; row < core.rows(); ++row) {
        const CoreKind& kind = core.kind(row);
        if (kind.shape == CoreShape::two) {
            last = -1;              // the next row begins a layer
            continue;
        }
        if (kind.shape == CoreShape::loop) return false;
        if (core.end(row) == core.start(row)) continue;
        if (core.kind_of(row) != last || core.start(row) != end) counted = false;
        last = core.kind_of(row);
        end = core.end(row);
        if (kind.shape != CoreShape::one) continue;
        const std::int64_t random = likely_of_row(core, row, open);
        out.records += random;
        if (random && !std::exchange(counted, true)) ++out.layers;
    }
    return true;
}

// Tells for the rows of a circuit whether they have a record that is surely random, with the gates on two qubits counted, which the
// count above leaves out. So it also sees parity checks with a random outcome, but not those that a code repeats.
// Each measurement and reset begins a stabilizer, and a measured Pauli that anticommutes with one is random and ends it.
class SurelyRandom {
public:
    explicit SurelyRandom(const CircuitCore& core) : core_(core), qubits_(static_cast<std::size_t>(core.qudits())) {
        for (Qubit& one : qubits_) one.x = begun();
    }

    bool operator()(std::int64_t row) {
        const CoreKind& kind = core_.kind(row);
        const std::int32_t* const words = core_.words();
        const std::int64_t first = core_.start(row), last = core_.end(row);
        bool random = false;
        if (kind.shape == CoreShape::one) {
            for (std::int64_t k = first; k < last; ++k) {
                Qubit& one = qubits_[static_cast<std::size_t>(words[k])];
                if (kind.gate == 5 || kind.gate == 6) std::swap(one.z, one.x);
                else if (kind.gate == 7 || kind.gate == 8) times(one.x, one.z);
                else if (kind.gate == kCoreM || kind.gate == kMeasureReset) random |= measure(one.z, one.x);
                else if (kind.gate == kCoreMX) random |= measure(one.x, one.z);
                else if (kind.gate == kCoreReset) measure(one.z, one.x);
            }
        } else if (kind.shape == CoreShape::two && kind.gate >= kCoreCnot && kind.gate <= kCoreSwap) {
            for (std::int64_t k = first; k + 1 < last; k += 2) {
                Qubit &a = qubits_[static_cast<std::size_t>(words[k])], &b = qubits_[static_cast<std::size_t>(words[k + 1])];
                if (kind.gate == kCoreSwap) {
                    std::swap(a, b);
                } else if (kind.gate <= 10) {
                    times(b.z, a.z);
                    times(a.x, b.x);
                } else {
                    times(a.x, b.z);
                    times(b.x, a.z);
                }
            }
        }
        return random;
    }

private:
    // The stabilizers that anticommute with a Pauli, as far as they are known: the number of the newest one that can be there, and
    // whether it surely is. Numbers grow with each new stabilizer, so an old one can't hide that a newer one is there.
    struct Anticommuting {
        std::int32_t newest = 0;
        bool sure = false;
    };
    struct Qubit {
        Anticommuting z, x;
    };

    Anticommuting begun() {
        alive_.push_back(1);
        return {static_cast<std::int32_t>(alive_.size() - 1), true};
    }
    void look(Anticommuting& of) const {
        if (!of.sure || (of.newest > floor_ && alive_[static_cast<std::size_t>(of.newest)])) return;
        // A random outcome multiplies the older ones by the one that it ends.
        of = {of.newest > floor_ ? of.newest - 1 : of.newest, false};
    }
    // What anticommutes with both of two Paulis commutes with their product.
    void times(Anticommuting& to, Anticommuting& by) const {
        look(to);
        look(by);
        if (to.newest < by.newest) to = by;
        else if (to.newest == by.newest) to = {to.newest - (to.sure && by.sure), false};
    }
    bool measure(Anticommuting& measured, Anticommuting& other) {
        look(measured);
        if (measured.sure) alive_[static_cast<std::size_t>(measured.newest)] = 0;
        else floor_ = std::max(floor_, measured.newest);
        other = begun();
        return std::exchange(measured, {}).sure;
    }

    const CircuitCore& core_;
    std::vector<std::uint8_t> alive_{0};
    std::int32_t floor_ = 0;            // only newer ones are surely still there
    std::vector<Qubit> qubits_;
};

// Whether more than kLayers rows of a circuit without a loop have a random record, as `random` says for each row in turn. Returns early
// where few measurements do, or too few for that many in the whole circuit.
template <class Random>
bool many_random_rows(const CircuitCore& core, Random&& random) {
    const std::int64_t all = core.totals().records;
    std::int64_t layers = 0, measured = 0, records = 0;
    // The same where `measured` was the last power of two. The first layers can have fewer random records than the later ones, so the
    // rest of the circuit is taken to be like the rows since then.
    std::int64_t layers_then = 0, records_then = 0;
    for (std::int64_t row = 0; row < core.rows() && layers <= kLayers; ++row) {
        if (measures(core.kind(row))) {
            if (few_random(layers, ++measured)) return false;
            if (measured >= 64 && !(measured & (measured - 1))) {
                const std::int64_t most = (9 * kLayers / 8 - layers) * (records - records_then);
                if (8 * records >= all && (layers - layers_then) * (all - records) < most) return false;
                layers_then = layers;
                records_then = records;
            }
            records += core.end(row) - core.start(row);
        }
        layers += random(row);
    }
    return layers > kLayers;
}

// Whether that many random layers are all over the circuit and not only at its start. Symbols leave out what a code repeats after it.
// Looks at a few rows in eight places, as if the rows between them weren't there, and compares the records of the places with and without
// random layers.
bool random_all_over(const CircuitCore& core) {
    constexpr std::int64_t kPlaces = 8, kRows = 40, kLeast = 3;
    SurelyRandom random(core);
    std::int64_t with = 0, without = 0, places = 0;
    for (std::int64_t place = 0; place < kPlaces; ++place) {
        const std::int64_t begin = core.rows() * place / kPlaces, end = std::min(begin + kRows, core.rows() * (place + 1) / kPlaces);
        std::int64_t layers = 0, measured = 0, records = 0;
        for (std::int64_t row = begin; row < end; ++row) {
            if (measures(core.kind(row))) {
                ++measured;
                records += core.end(row) - core.start(row);
            }
            layers += random(row);
        }
        const bool most = 8 * layers > measured;
        (most ? with : without) += records;
        places += most;
    }
    return with >= without && places >= kLeast;         // a code with wide checks has few records in each place
}

// Whether the first tableau shot of a circuit on qubits runs by columns. Needs no GIL.
bool first_by_columns(const CircuitCore& core) {
    const std::int64_t n = core.qudits();
    const auto loops = [&] {
        for (std::int64_t row = 0; row < core.rows(); ++row)
            if (core.body(row) >= 0) return true;
        return false;
    };
    // Most of these texts have shots of a few microseconds, so the checks that take the least time come first.
    if (n < kLeastColumns)
        return !core.rewritten() && core.totals().operations > 2 * kLayers && measures_often(core) && random_all_over(core) &&
               (many_random_rows(core, [&, open = std::vector<std::uint8_t>(static_cast<std::size_t>(n))](std::int64_t row) mutable {
                    return core.kind(row).shape == CoreShape::one && likely_of_row(core, row, open) > 0;
                }) || many_random_rows(core, SurelyRandom(core))) && !loops();
    const bool few_rounds = core.totals().operations <= 12 * core.word_count();
    // Texts with gates such as Y run by columns in every shot (tableau_columns of circuit_core_calls.cpp). Where those take much memory,
    // only the texts with mostly random outcomes do. Without any, 40,000 qubits took 144 ms and 780 MB by columns and 29 ms and 65 MB by
    // symbols.
    const bool rewritten = core.rewritten();
    if (rewritten ? !few_rounds || n <= kMostColumns : n > kMostColumns) return rewritten && few_rounds;
    // Columns write out all rounds of a loop, and symbols leave out what repeats. So a text with a loop only goes to columns where its
    // later shots do so too, as on_columns of circuit_core_calls.cpp says. This bounds the memory.
    if (!rewritten && (!few_rounds || n >= kLoopColumns) && loops()) return false;
    LikelyRandom likely;
    const bool rows = n <= kSmallColumns && likely_in_rows(core, likely);       // it has no loop
    CoreRuns runs;
    if (!rows) {
        if (!list_runs(core, CoreList::gates, kMostRuns, runs)) return false;
        likely = likely_random(runs, n);
    }
    const std::int64_t records = core.totals().records, random = likely.records;
    const bool mostly = 4 * random >= records && random;
    if (rewritten) return mostly;
    // Whatever the places below say, such a text goes to the columns.
    if (n <= kSmallColumns && mostly && (likely.layers <= kLayers || random >= kPerLayer * likely.layers)) return true;
    // The look at the places takes less time than many_random_rows, which can go through the whole text.
    if (n <= kSmallColumns && (likely.layers > kLayers || (rows && measures_often(core))) && random_all_over(core) &&
        (likely.layers > kLayers || (rows && many_random_rows(core, SurelyRandom(core))))) return true;
    if (n <= kSmallColumns && likely.layers > kLayers && random < kPerLayer * likely.layers) return false;
    if (n > kSmallColumns && likely.layers > kLayers && random < kPerLayer * likely.layers) {
        const WideCost cost = wide_cost(runs, n);
        if (cost.passes * cost.used > (cost.pairs >= random ? kPasses : kPassesAlone) * random || !random_all_over(core)) return false;
    }
    if (n > kWideColumns) return 10 * random >= 9 * records && records <= n && 2 * records >= n;
    return mostly;
}

bool coin_shot(Isa isa, PyObject* getrandbits, CoreRecords& out) {
    PythonDraws draws(getrandbits, static_cast<std::uint32_t>(out.core->dimension()), out.deterministic);
    return whole_shot(isa, draws, out);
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
        if (!whole_shot(isa, draws, out)) return false;
    }
    keep_of_shot(object, out, std::move(ops));
    return true;
}

void bind_text_shot(nb::module_& m) {
    m.def("text_row", &text_row, nb::arg("core"), nb::arg("limits"), nb::arg("isa"), nb::arg("draw"), nb::arg("free"), nb::arg("wide"));
    m.def("text_bytes", &text_bytes, nb::arg("core"), nb::arg("seed"));
    // The way of the first tableau shot of a circuit on qubits, for the tests.
    m.def("first_by_columns", [](nb::handle object) { return first_by_columns(*core_of(object)); });
}

}  // namespace sdim_native
