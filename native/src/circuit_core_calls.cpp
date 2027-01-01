// What Python calls of the circuit object (circuit_core.hpp): the class _CircuitCore, whose methods are one call each. Private.
#include "compile.hpp"
#include "core_engines.hpp"
#include "core_errors.hpp"
#include "circuit_store.hpp"
#include "column_shot.hpp"
#include "cpu.hpp"
#include "flows.hpp"
#include "folded_records.hpp"
#include "text_shot.hpp"
#include "time_reverse.hpp"
#include "frame_small.hpp"
#include "long_run.hpp"
#include "held_array.hpp"
#include "kept_shots.hpp"
#include "noisy_shot.hpp"
#include "numpy_out.hpp"
#include "pauli_store.hpp"
#include "regions.hpp"
#include "utf8_of.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I32 = std::int32_t;
using I64 = std::int64_t;
using U64 = std::uint64_t;

// The object of Python. Copies of a circuit share it until one of them changes, and an engine that runs holds it too, so a
// circuit never changes under a reader. The members change with the GIL only.
struct Handle {
    std::shared_ptr<CircuitCore> core;
    // The frame sampler of `core`, made by the first call for shots. `shots` have been drawn since. Once they are worth a table, it is
    // made again with one, or without one if that would be too large, and `full` is set.
    std::shared_ptr<const CoreFrame> frame = nullptr;
    I64 shots = 0;
    bool full = false;
    I64 ancilla_uses = 0;       // from_text: the operations on the last qudit, if that is an ancilla
    // The loops of `core`, made by the first Pauli string or PauliRun at q = 2.
    mutable std::shared_ptr<const core_parts::Parts> parts = nullptr;
    // The calls of noiseless_records so far, the one before which sdim._symbol_run.keep_forms is asked for, 0 for none, and the capsule
    // with the forms or the frame that it found.
    mutable I64 noiseless = 0, forms_at = 4;
    mutable nb::object forms;
    mutable std::shared_ptr<std::vector<I64>> measured;     // CoreRecords::measured
    mutable std::shared_ptr<const FlatOps> ops;             // what a shot on columns reads
    // Of the last noiseless shot with symbols, once one ran: the operations of repeated rounds that it left out, and its random outcomes.
    mutable I64 left_out = -1, random = 0;

    CircuitCore& own() {
        frame.reset();      // it holds the circuit too
        parts.reset();
        shots = 0;
        full = false;
        noiseless = 0;
        forms_at = 4;
        forms.reset();
        measured.reset();
        ops.reset();
        left_out = -1;
        if (core.use_count() > 1) core = std::make_shared<CircuitCore>(*core);
        std::atomic_thread_fence(std::memory_order_acquire);    // after a reader without the GIL let go of it
        return *core;
    }
};

// Whatever can run Python code comes before own() or outside of it: reading ints and lists, and making or freeing objects. That
// code can copy, change or drop this circuit.

// The ints of a list or tuple, or one int, to every `step`-th word from `at` on. The number of them. It can run Python code.
std::size_t take(nb::handle from, std::vector<I32>& words, std::size_t at, std::size_t step, I64 n) {
    const auto one = [&](PyObject* v) {
        int over = 0;
        long long x = PyLong_AsLongLongAndOverflow(v, &over);
        if (x == -1 && PyErr_Occurred()) throw nb::python_error();
        if (x < 0) x += n;
        if (over || x < 0 || x >= n) throw nb::index_error("a qudit isn't in the circuit");
        return static_cast<I32>(x);
    };
    if (PyLong_Check(from.ptr())) {
        if (words.size() < at + 1) words.resize(at + 1);
        words[at] = one(from.ptr());
        return 1;
    }
    const nb::object fast = nb::steal(PySequence_Fast(from.ptr(), "qudits are an int or a list of them"));
    if (!fast) throw nb::python_error();
    std::size_t i = 0;
    // An __index__ can change the list.
    for (; static_cast<Py_ssize_t>(i) < PySequence_Fast_GET_SIZE(fast.ptr()); ++i) {
        const nb::object item = nb::borrow(PySequence_Fast_GET_ITEM(fast.ptr(), static_cast<Py_ssize_t>(i)));
        const I32 v = one(item.ptr());
        if (words.size() < at + i * step + 1) words.resize(at + i * step + 1);
        words[at + i * step] = v;
    }
    return i;
}

char channel_of(const char* text) {
    if (text[0] && text[1]) throw nb::value_error("a channel is one letter");
    return text[0];
}

void append(Handle& self, I32 gate, nb::handle control, nb::handle target, const char* channel, double p) {
    CoreKind kind;
    kind.gate = gate;
    kind.channel = channel_of(channel);
    kind.p = p;
    const bool two = (gate >= kCoreCnot && gate <= kCoreSwap) || gate == kCoreN2;
    if (gate < 0 || gate > kCoreTick || gate == kCoreDetector || gate == kCoreObservable || (gate == kCoreTick) != control.is_none() ||
        two == target.is_none()) {
        throw nb::value_error("the gate doesn't take these arguments");
    }
    std::vector<I32> words;
    if (gate != kCoreTick) {
        kind.shape = two ? CoreShape::two : CoreShape::one;
        const I64 qudits = self.core->qudits();
        const std::size_t n = take(control, words, 0, two ? 2 : 1, qudits);
        if (two && take(target, words, 1, 2, qudits) != n) throw nb::value_error("each control needs a target");
    }
    CircuitCore& core = self.own();
    core.append(core.kind_index(kind), words.data(), static_cast<I64>(words.size()));
}

// A DETECTOR or LOGICAL_OBSERVABLE from lookbacks and coefficients in [1, q), increasing.
void append_sum(Handle& self, bool logical, nb::sequence records, nb::sequence coefs) {
    CoreKind kind;
    kind.gate = logical ? kCoreObservable : kCoreDetector;
    kind.shape = CoreShape::records;
    std::vector<I32> pairs, words;
    const std::size_t n = nb::len(records);
    if (nb::len(coefs) != n) throw nb::value_error("each record needs a coefficient");
    for (std::size_t i = 0; i < n; ++i) {
        const I32 coef = nb::cast<I32>(coefs[i]);
        pairs.push_back(nb::cast<I32>(records[i]));
        words.push_back(pairs.back());
        pairs.push_back(coef);
        if (coef != 1) kind.shape = CoreShape::terms;
    }
    const std::vector<I32>& from = kind.shape == CoreShape::terms ? pairs : words;
    CircuitCore& core = self.own();
    core.append(core.kind_index(kind), from.data(), static_cast<I64>(from.size()));
}

// A row that sdim._circuit_core has checked against the gate table. The words are ints of the shape.
void append_row(Handle& self, I32 gate, int shape, nb::sequence values, nb::handle channel, double p, I64 scalar, I64 inverse, I32 slot,
                I32 head, bool own, nb::handle tag) {
    const auto channel_text = utf8_of(channel.ptr()), tag_text = utf8_of(tag.ptr());
    if (!channel_text || !tag_text) throw nb::value_error("the text can't be written as UTF-8");
    if (gate < 0 || gate > kCoreDecision || shape < 0 || shape > static_cast<int>(CoreShape::qudits)) throw nb::value_error("no such gate");
    std::vector<I32> words;
    for (nb::handle v : values) words.push_back(nb::cast<I32>(v));
    CoreKind kind;
    kind.gate = gate;
    kind.shape = static_cast<CoreShape>(shape);
    kind.channel = channel_of(channel_text->data());
    kind.p = p;
    if (gate == kCoreMul) {
        const auto q = static_cast<U64>(self.core->dimension());
        if (scalar < 1 || inverse < 1 || static_cast<U64>(scalar) >= q || static_cast<U64>(inverse) >= q ||
            static_cast<U64>(scalar) * static_cast<U64>(inverse) % q != 1) {
            throw nb::value_error("the factor and its inverse aren't those of the dimension");
        }
        kind.factor = static_cast<std::uint32_t>(scalar);
        kind.inverse = static_cast<std::uint32_t>(inverse);
    } else if (gate == kCoreObservable) {
        if (scalar < 0 || scalar > std::numeric_limits<I32>::max()) throw nb::value_error("the number of an observable is out of range");
        kind.factor = static_cast<std::uint32_t>(scalar);
    }
    kind.slot = slot;
    kind.head = head;
    kind.own = own;
    CircuitCore& core = self.own();
    kind.tag = core.tag_index(*tag_text);
    core.append(core.kind_index(kind), words.data(), static_cast<I64>(words.size()));
}

// (gate, shape, words, channel, p, factor, slot, head, own, tag) of a row, or (-1, rounds, rows of the body, own) of a loop.
nb::tuple row(const Handle& self, I64 at) {
    const std::shared_ptr<CircuitCore> held = self.core;
    const CircuitCore& c = *held;
    if (at < 0 || at >= c.rows()) throw nb::index_error("the row isn't there");
    const CoreKind& k = c.kind(at);
    if (k.shape == CoreShape::loop) return nb::make_tuple(-1, c.rounds(at), c.body(at), k.own);
    nb::list words;
    for (I64 i = c.start(at); i < c.end(at); ++i) words.append(c.words()[i]);
    const std::string tag = k.tag < 0 ? std::string() : c.tags()[static_cast<std::size_t>(k.tag)];
    return nb::make_tuple(k.gate, static_cast<int>(k.shape), words, nb::str(&k.channel, k.channel ? 1 : 0), k.p, k.factor, k.slot, k.head,
                          k.own, tag);
}

// The operations with the loops written out: (gate id, qudit or None, target or None, channel, p, lookbacks, coefficients). A
// gate on three qudits, a Pauli product, a decision and OUTPUT_QUBITS have their words in place of the lookbacks.
nb::list operations(const Handle& self) {
    const std::shared_ptr<CircuitCore> held = self.core;
    const CircuitCore& c = *held;
    struct Visit {
        const CircuitCore& c;
        nb::list out;
        bool round(I64, I64) const { return true; }
        void put(I32 gate, const CoreKind& k, nb::object a, nb::object b, nb::list records, nb::list coefs) {
            out.append(nb::make_tuple(gate, a, b, nb::str(&k.channel, k.channel ? 1 : 0), k.p, records, coefs));
        }
        void call(I64 row) {
            const CoreKind& k = c.kind(row);
            const I32 *w = c.words() + c.start(row), *end = c.words() + c.end(row);
            nb::list records, coefs;
            if (k.shape == CoreShape::records || k.shape == CoreShape::terms) {
                const bool pairs = k.shape == CoreShape::terms;
                for (; w != end; w += pairs ? 2 : 1) {
                    records.append(*w);
                    coefs.append(pairs ? w[1] : 1);
                }
            }
            if (k.shape == CoreShape::feedback) {
                for (; w != end; w += 2) {
                    nb::list one, coef;
                    one.append(*w);
                    coef.append(1);
                    put(k.gate, k, nb::int_(w[1]), nb::none(), one, coef);
                }
                return;
            }
            if (k.shape >= CoreShape::three) {
                const I64 step = k.shape == CoreShape::three ? 3 : std::max<I64>(end - w, 1);
                do {
                    nb::list all;
                    for (I64 i = 0; i < step && w != end; ++i) all.append(*w++);
                    put(k.gate, k, nb::none(), nb::none(), all, nb::list());
                } while (w != end);
                return;
            }
            if (k.shape != CoreShape::one && k.shape != CoreShape::two) return put(k.gate, k, nb::none(), nb::none(), records, coefs);
            for (; w != end; w += core_step(k.shape)) {
                const nb::object a = nb::int_(*w), b = k.shape == CoreShape::two ? nb::object(nb::int_(w[1])) : nb::none();
                if (k.gate == kMeasureReset) {
                    put(kCoreM, k, a, b, records, coefs);
                    put(kCoreReset, k, a, b, records, coefs);
                } else {
                    put(k.gate, k, a, b, records, coefs);
                }
            }
        }
    } visit{c, nb::list()};
    walk_circuit(c, 0, c.rows(), visit);
    return visit.out;
}

Isa isa_of(const char* name) {
    Isa isa;
    if (!isa_from_name(name, isa) || !isa_supported(isa)) throw nb::value_error("this CPU or build has no kernels for this isa");
    return isa;
}

nb::object new_array(PyObject* dtype, std::size_t rows, std::size_t columns, void*& data) {
    PyObject* made = numpy_out_detail::numpy().empty(dtype, 2, rows, columns, data);
    if (made == nullptr) throw nb::python_error();
    return nb::steal(made);
}

// The records of a noiseless shot as uint8, uint16 or uint32, a row of the array that SymbolRun.sample gives. None if the other
// ways have to take the circuit.
nb::object noiseless_shot(const Handle& self, U64 seed, I64 shot, bool resets, const char* isa_name) {
    const Isa isa = isa_of(isa_name);
    const std::shared_ptr<CircuitCore> held = self.core;
    auto& np = numpy_out_detail::numpy();
    if (shot < 0 || held->in_loop() || !np.ok()) return nb::none();
    std::vector<std::uint8_t> bytes;
    bool done;
    {
        nb::gil_scoped_release unlocked;
        done = core_shot(*held, resets, isa, seed, shot, bytes);
    }
    if (!done) return nb::none();
    const I64 q = held->dimension();
    PyObject* dtype = q < 128 ? np.u8 : q < 32768 ? np.u16 : np.u32;
    const std::size_t item = q < 128 ? 1 : q < 32768 ? 2 : 4;
    void* data = nullptr;
    nb::object out = new_array(dtype, 1, bytes.size() / item, data);
    if (!bytes.empty()) std::memcpy(data, bytes.data(), bytes.size());
    return out;
}

// Whether a row is a noise gate, or one on two qudits with `two`.
bool has_noise(const CircuitCore& core, bool two = false) {
    const auto noise = [&](const CoreKind& kind) { return kind.gate == kCoreN2 || (kind.gate == kCoreN1 && !two); };
    if (std::none_of(core.kinds().begin(), core.kinds().end(), noise)) return false;
    for (I64 row = 0; row < core.rows(); ++row)
        if (noise(core.kind(row))) return true;
    return false;
}

// Whether a way that runs all rounds, and may take `times` as long for an operation, is worth it after a shot that left out so many
// operations of repeated rounds.
bool worth_all_rounds(const CircuitCore& core, I64 left_out, I64 times) {
    const I64 operations = core.totals().operations;
    return operations <= times * (operations - left_out);
}
// The same for the arrays of a circuit, up to a size where they take some hundred MB for a moment.
bool worth_arrays(const CircuitCore& core, I64 left_out, I64 times) {
    return core.totals().operations <= I64{1} << 24 && worth_all_rounds(core, left_out, times);
}

// Whether a noiseless shot runs on columns of values, as sdim._symbol_run does below the same number of qudits. Symbols are faster for
// many rounds, of which they run a few.
bool on_columns(const CircuitCore& core) {
    return core.dimension() == 2 && core.qudits() > 0 && core.qudits() < 256 && core.totals().operations <= 12 * core.word_count();
}

// Whether columns and the operations that they read take at most 10 MB.
bool small_columns(const CircuitCore& core) {
    const I64 n = core.qudits();
    return n <= 4096 && n * n / 2 + 40 * core.totals().operations <= 10'000'000;
}

// Whether columns, which run all rounds, are worth it after a shot with symbols.
//
// The rounds. The more qudits, the less an operation gains from columns. A text with rewritten gates has always run on them, so it goes
// to symbols where those are clearly faster, and another one to columns where these are.
//
// The qudits. Columns take n^2 / 2 bytes and about n^2 / 50 ns for them, and symbols about 15 ns more than columns for each operation and
// n / 8 ns more for each random outcome, or far more in deep circuits. The operations that columns read take up to 40 bytes each. Both
// may take 10 MB, but for texts with rewritten gates, whose shots have always taken it.
bool worth_columns(const Handle& self) {
    const CircuitCore& core = *self.core;
    const I64 n = core.qudits(), operations = core.totals().operations;
    if (self.left_out < 0) return false;
    if (core.rewritten()) return worth_all_rounds(core, self.left_out, n > 128 ? 2 : n > 64 || operations > 10000 ? 3 : 4);
    if (!worth_all_rounds(core, self.left_out, n > 64 ? 2 : 3)) return false;
    if (!small_columns(core)) return false;
    return n * n / 50 < 15 * operations + n * self.random / 8;
}

// Whether a tableau shot without noise runs on columns.
bool tableau_columns(const Handle& self) {
    const CircuitCore& core = *self.core;
    if (core.dimension() != 2 || core.qudits() == 0) return false;
    // Symbols take less time and far less memory for so wide a text with few random outcomes, which one shot has shown.
    if (core.rewritten() && core.qudits() > kMostColumns && self.left_out >= 0 && 4 * self.random < core.totals().records) return false;
    return on_columns(core) || (core.rewritten() && core.totals().operations <= 12 * core.word_count()) || worth_columns(self);
}

// The records of the shot without noise on columns, whose random outcomes `next` gives in order. False, with nothing drawn, for a
// circuit that they can't run. `ops` are the operations that an earlier shot has read, or null.
template <class Next>
bool column_records(const CircuitCore& core, Isa isa, Next& next, std::shared_ptr<const FlatOps>& ops, CoreRecords& out) {
    if (!ops && !(ops = column_operations(core))) return false;
    ColumnDraw draw{[](void* from) { return static_cast<int>((*static_cast<Next*>(from))()); }, &next};
    out.values.reserve(static_cast<std::size_t>(ops->measurements));
    out.deterministic.reserve(static_cast<std::size_t>(ops->measurements));
    column_shot(*ops, ops->live.data(), isa, has_fast_pext(), draw, out.values, out.deterministic);
    return true;
}

// The place where the first of several shots of one circuit writes the qudits of the records.
std::shared_ptr<std::vector<I64>> shared_measured(const Handle& self) {
    if (!self.measured) self.measured = std::make_shared<std::vector<I64>>();
    return self.measured;
}

// What worth_columns wants to know of a noiseless shot with symbols.
void keep_counts(const Handle& self, const CoreRecords& out) {
    self.left_out = out.left_out;
    self.random = out.folded ? out.folded->randoms() : std::count(out.deterministic.begin(), out.deterministic.end(), 0);
}

// The CoreRecords of the shot at q = 2 on columns, whose random outcomes Python's `random` makes of `getrandbits`, or a null object for a
// circuit that they can't run. Noise gates are left out.
nb::object coin_records(const Handle& self, Isa isa, nb::handle getrandbits) {
    CoreRecords out;
    out.core = self.core;
    std::shared_ptr<const FlatOps> ops = self.ops;
    const nb::object two = nb::int_(2);
    auto next = [&] {       // random.Random._randbelow(2)
        for (;;) {
            const nb::object bits = nb::steal(PyObject_CallOneArg(getrandbits.ptr(), two.ptr()));
            const long value = bits.is_valid() ? PyLong_AsLong(bits.ptr()) : -1;
            if (value == -1 && PyErr_Occurred()) throw nb::python_error();
            if (value == 0 || value == 1) return value;
        }
    };
    if (!column_records(*out.core, isa, next, ops, out)) return {};
    if (self.core == out.core) {        // a signal handler may have changed the circuit
        out.measured = shared_measured(self);
        self.ops = std::move(ops);
    }
    return nb::cast(std::move(out), nb::rv_policy::move);
}

// The CoreRecords of the same shot, with the flags. None also for a circuit with noise.
nb::object noiseless_records(const Handle& self, U64 seed, const char* isa_name) {
    const Isa isa = isa_of(isa_name);
    CoreRecords out;
    out.core = self.core;
    const CircuitCore& core = *out.core;
    if (core.in_loop() || has_noise(core)) return nb::none();
    if (self.forms.is_valid()) {
        const auto* kept = static_cast<const KeptShot*>(PyCapsule_GetPointer(self.forms.ptr(), "sdim kept shots"));
        if (kept == nullptr) throw nb::python_error();
        kept_records(*kept, seed, out.values, out.deterministic);
        out.measured = shared_measured(self);
        return nb::cast(std::move(out), nb::rv_policy::move);
    }
    bool done = false, symbols = false;
    std::shared_ptr<const FlatOps> ops = self.ops;
    const bool columns = on_columns(core) || (core.dimension() == 2 && core.qudits() < 256 && worth_columns(self));
    without_gil([&] {
        SymbolDraws draws(static_cast<std::uint32_t>(core.dimension()), seed, 0);
        auto next = [&] { return draws.next(); };
        if (columns && (done = column_records(core, isa, next, ops, out))) return;
        symbols = true;
        MarkedDraws source(draws, out.deterministic);
        done = whole_shot(isa, source, out);
    });
    if (!done) return nb::none();
    ++self.noiseless;
    if (self.core == out.core) {        // else the circuit has changed while other threads ran
        out.measured = shared_measured(self);
        if (ops && !self.forms.is_valid()) self.ops = std::move(ops);
        if (symbols) keep_counts(self, out);
        if (!worth_all_rounds(core, self.left_out, 8)) self.forms_at = 0;
    }
    return nb::cast(std::move(out), nb::rv_policy::move);
}

constexpr I64 kEnoughShots = 1 << 20;      // for a table in every dimension

// The frame sampler of a circuit for a call of so many shots, which stays with the object. facts is what sdim._circuit_core keeps
// for a dimension. Without `drawn` the shots are asked for again by the call that draws them. Null for noise that needs a plan, which
// comes with the next call.
std::shared_ptr<const CoreFrame> frame_for(Handle& self, I64 shots, const nb::tuple& facts, nb::handle plan, double expected, bool drawn) {
    const std::shared_ptr<CircuitCore> held = self.core;
    std::shared_ptr<const CoreFrame> frame = self.frame;
    const bool table = !self.full && wants_table(*held, std::min(shots, kEnoughShots) + std::min(self.shots, kEnoughShots));
    if (!frame || table) {
        if (!plan.is_none()) frame = core_frame_of(held, nb::borrow(plan), expected, nb::cast<I64>(facts[6]), table);
        else frame = make_core_frame(held, facts[0], facts[1], nb::cast<I64>(facts[3]), nb::cast<I64>(facts[4]), nb::cast<I64>(facts[5]),
                                nb::cast<I64>(facts[6]), table);
        if (!frame) return nullptr;
        if (self.core == held && !self.full) {      // Python code has run, which can have changed the circuit
            self.frame = frame;
            self.full = table;
        }
    }
    if (drawn && self.core == held && !self.full) self.shots += std::min(shots, kEnoughShots);
    return frame;
}

// (detectors, observables) of shots 0 .. shots - 1, the rows of the forward frame sampler for this seed, packed for item = 0. None if
// the other ways have to take the circuit, False for noise that needs a plan.
nb::object frame_shots(Handle& self, I64 shots, U64 seed, nb::handle dtype, int item, nb::tuple facts, const char* isa_name,
                       nb::handle plan, double expected) {
    const Isa isa = isa_of(isa_name);
    if (shots < 1 || self.core->in_loop() || !numpy_out_detail::numpy().ok()) return nb::none();
    U64 start, gamma;
    stream_key_of(seed, start, gamma);
    const std::shared_ptr<const CoreFrame> frame = frame_for(self, shots, facts, plan, expected, true);
    if (!frame) return nb::bool_(false);
    const CoreTotals& all = core_frame_circuit(*frame).totals();
    const auto width = [&](I64 columns) { return static_cast<std::size_t>(item ? columns : (columns + 7) / 8); };
    PyObject* const type = item ? dtype.ptr() : numpy_out_detail::numpy().u8;
    void *det = nullptr, *obs = nullptr;
    const nb::object to_det = new_array(type, static_cast<std::size_t>(shots), width(all.detectors), det);
    const nb::object to_obs = new_array(type, static_cast<std::size_t>(shots), width(all.observables), obs);
    draw_core_frame(*frame, facts[2], start, gamma, 0, shots, static_cast<std::uint8_t*>(det), static_cast<std::uint8_t*>(obs), item, isa);
    return nb::make_tuple(to_det, to_obs);
}

// A CoreFrame for sdim._circuit_core.CoreShots. It never changes, and holds its circuit.
struct HeldFrame {
    std::shared_ptr<const CoreFrame> frame;
};

nb::object held_frame(Handle& self, I64 shots, nb::tuple facts, nb::handle plan, double expected, bool drawn) {
    if (self.core->in_loop()) return nb::none();
    std::shared_ptr<const CoreFrame> frame = frame_for(self, shots, facts, plan, expected, drawn);
    if (!frame) return nb::bool_(false);
    return nb::cast(HeldFrame{std::move(frame)});
}

// Writes shots first .. first + count - 1 to the first rows of two C-contiguous arrays.
void fill_frame(const HeldFrame& self, U64 start, U64 gamma, I64 first, I64 count, nb::handle det, nb::handle obs, bool packed,
                nb::handle share, const char* isa_name) {
    const Isa isa = isa_of(isa_name);
    const CircuitCore& core = core_frame_circuit(*self.frame);
    struct Views {
        Py_buffer all[2];
        int held = 0;
        ~Views() {
            while (held) PyBuffer_Release(&all[--held]);
        }
    } views;
    const nb::handle arrays[2] = {det, obs};
    const I64 columns[2] = {core.totals().detectors, core.totals().observables};
    for (int part = 0; part < 2; ++part) {
        Py_buffer& v = views.all[part];
        if (PyObject_GetBuffer(arrays[part].ptr(), &v, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) throw nb::python_error();
        ++views.held;
        // One letter is an aligned integer in the byte order of the machine. NumPy writes '<', '>' or '=' before the others.
        const char* const format = v.format ? v.format : "B";
        if (!format[0] || format[1] || !std::strchr("bBhHiIlLqQ", format[0]) || v.ndim != 2 || count < 0 || v.shape[0] < count
            || v.shape[1] != (packed ? (columns[part] + 7) / 8 : columns[part]) || (packed ? v.itemsize != 1 || core.dimension() != 2
                                                                                    : v.itemsize != views.all[0].itemsize)) {
            throw nb::value_error("an array has the wrong shape or type");
        }
    }
    draw_core_frame(*self.frame, share, start, gamma, first, count, static_cast<std::uint8_t*>(views.all[0].buf),
                    static_cast<std::uint8_t*>(views.all[1].buf), packed ? 0 : static_cast<int>(views.all[0].itemsize), isa);
}

// The places of the M and M_X outcomes among those with the RESET ones, as int64, with the loops written out. None for a circuit with
// gates that no engine knows.
nb::object measured_columns(const Handle& self) {
    if (self.core->in_loop() || !numpy_out_detail::numpy().ok()) return nb::none();
    const std::shared_ptr<const CircuitCore> core = self.core;
    std::vector<I64> places;
    bool known = false;
    without_gil([&] {
        CoreRuns runs;
        known = list_runs(*core, CoreList::gates, kMostRuns, runs, true);
        if (!known) return;
        places.reserve(static_cast<std::size_t>(core->totals().measured));
        I64 column = 0;
        RunWalk walk(runs);
        while (const CoreRun* const run = walk.next()) {
            const bool both = run->gate == kMeasureReset;
            if (both || run->gate == kCoreM || run->gate == kCoreMX) {
                for (I64 i = 0; i < run->count; ++i, column += 1 + both) places.push_back(column);
            } else if (run->gate == kCoreReset) {
                column += run->count;
            }
        }
    });
    if (!known) return nb::none();
    void* data = nullptr;
    numpy_out_detail::Numpy& np = numpy_out_detail::numpy();
    nb::object out = nb::steal(np.empty(np.i64, 1, places.size(), 0, data));
    if (!out.is_valid()) throw nb::python_error();
    if (!places.empty()) std::memcpy(data, places.data(), 8 * places.size());
    return out;
}

// Python's random or NumPy's global generator, by the function that gives so many bytes.
class Generator final : public TwisterOwner {
public:
    explicit Generator(nb::handle bytes) : bytes_(nb::borrow(bytes)) {}
    void draw(std::uint32_t* to, I64 count) override {
        const nb::object got = bytes_(4 * count);
        if (!PyBytes_CheckExact(got.ptr()) || PyBytes_GET_SIZE(got.ptr()) != 4 * count) throw nb::type_error("these aren't the bytes");
        const auto* from = reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(got.ptr()));
        if constexpr (std::endian::native == std::endian::little) {
            std::memcpy(to, from, static_cast<std::size_t>(4 * count));
        } else {
            for (I64 i = 0; i < count; ++i, from += 4) to[i] = from[0] | std::uint32_t{from[1]} << 8 | std::uint32_t{from[2]} << 16 | std::uint32_t{from[3]} << 24;
        }
    }

private:
    nb::object bytes_;
};

// The CoreRecords of one noisy shot with the draws of the tableau. None, with nothing drawn, if other ways
// have to take the circuit.
// `tables` has None or (bounds, powers, uniform) for each slot (NoiseTable), as bytes of uint64 and uint32 numbers.
// With `noise` false the shot is that of the circuit without its noise, which draws nothing from `numpy`.
// `getrandbits` is that of the generator of `python`, which costs less than its bytes for a shot without noise.
nb::object noisy_shot(const Handle& self, nb::handle python, nb::handle numpy, nb::list tables, const char* isa_name, bool noise,
                      nb::handle getrandbits) {
    const Isa isa = isa_of(isa_name);
    if (self.core->in_loop()) return nb::none();
    const bool noiseless = !noise || !has_noise(*self.core);
    if (noiseless && !getrandbits.is_none() && tableau_columns(self)) {
        if (nb::object made = coin_records(self, isa, getrandbits); made.is_valid()) return made;
    }
    if (noiseless && !getrandbits.is_none()) {
        CoreRecords out;
        out.core = self.core;
        if (!coin_shot(isa, getrandbits.ptr(), out)) return nb::none();
        if (self.core == out.core) {
            out.measured = shared_measured(self);
            keep_counts(self, out);
        }
        return nb::cast(std::move(out), nb::rv_policy::move);
    }
    Generator python_owner(python), numpy_owner(numpy);
    ShotDraws draws(python_owner, numpy_owner);
    std::vector<NoiseTable> held(nb::len(tables));
    for (std::size_t i = 0; i < held.size(); ++i) {
        if (tables[i].is_none()) continue;
        const nb::tuple from = nb::cast<nb::tuple>(tables[i]);
        const auto bounds = nb::cast<nb::bytes>(from[0]), powers = nb::cast<nb::bytes>(from[1]);
        const std::size_t size = bounds.size() / 8;
        if (bounds.size() != 8 * size || powers.size() != 16 * size) throw nb::value_error("a table has four powers for each bound");
        held[i].bounds.resize(size);
        held[i].powers.resize(4 * size);
        if (size) std::memcpy(held[i].bounds.data(), bounds.data(), bounds.size());
        if (size) std::memcpy(held[i].powers.data(), powers.data(), powers.size());
        held[i].uniform = nb::cast<bool>(from[2]);
    }
    draws.set_tables(held);
    CoreRecords out;
    out.core = self.core;
    CoreRuns gates;
    if (!noise && !list_runs(*self.core, CoreList::gates, kMostRuns, gates)) return nb::none();
    // With the GIL, since the generators need it.
    if (!noisy_records(isa, draws, out, noise ? nullptr : &gates)) return nb::none();
    if (self.core == out.core) {
        out.measured = shared_measured(self);
        if (noiseless) keep_counts(self, out);
    }
    return nb::cast(std::move(out), nb::rv_policy::move);
}

// The same shot with counter based numbers, the ones of shot 0 of a batch with this seed. `facts` is that of frame_shots. `plan` is
// None, or a FrameForward that read_kinds() and its finish() have made ready. False if the noise needs one, and None where the
// other ways have to run.
nb::object counted_shot(const Handle& self, U64 seed, nb::tuple facts, nb::handle plan, const char* isa_name) {
    const Isa isa = isa_of(isa_name);
    CoreRecords out;
    out.core = self.core;
    if (out.core->in_loop()) return nb::none();
    U64 start, gamma;
    stream_key_of(seed, start, gamma);
    const I64 words = nb::cast<I64>(facts[4]);
    std::vector<CoreRecords::Error> errors;
    CoreRuns runs;
    if (!plan.is_none()) {
        if (!core_events_of(*out.core, plan, runs, start, gamma, errors)) return nb::none();
    } else if (!core_events(*out.core, runs, facts[0], facts[1], nb::cast<I64>(facts[3]), words, nb::cast<I64>(facts[5]), start, gamma, errors)) {
        return nb::bool_(false);
    }
    CounterDraws draws(std::move(errors), start, gamma, words);
    bool done;
    {
        nb::gil_scoped_release unlocked;
        done = noisy_records(isa, draws, out, &runs);
    }
    if (!done) return nb::none();
    return nb::cast(std::move(out), nb::rv_policy::move);
}

std::vector<CompositePart> parts_of(nb::list parts) {
    std::vector<CompositePart> made;
    for (const nb::handle each : parts) {
        const auto [p, e, own, words] = nb::cast<std::tuple<std::uint32_t, int, U64, I64>>(each);
        CompositePart part{p, e, 0, 0, words};
        stream_key_of(own, part.start, part.gamma);
        made.push_back(part);
    }
    return made;
}

// The shot of composite_shot.cpp without errors. None if the other ways have to run.
nb::object parted_reference(const Handle& self, nb::list parts, const char* isa_name) {
    const Isa isa = isa_of(isa_name);
    CoreRecords out;
    out.core = self.core;
    if (out.core->in_loop()) return nb::none();
    const std::vector<CompositePart> made = parts_of(parts);
    bool done = false;
    without_gil([&] { done = composite_records(isa, made, out); });
    if (!done) return nb::none();
    return nb::cast(std::move(out), nb::rv_policy::move);
}

// The shot of composite_shot.cpp, with the errors that counted_shot has for this seed and `facts`. `parts` are tuples (p, e, seed
// of the outcomes, words of a fill).
nb::object parted_shot(const Handle& self, U64 seed, nb::tuple facts, nb::handle plan, nb::list parts, const char* isa_name) {
    const Isa isa = isa_of(isa_name);
    CoreRecords out;
    out.core = self.core;
    if (out.core->in_loop()) return nb::none();
    const std::vector<CompositePart> made = parts_of(parts);
    U64 start, gamma;
    stream_key_of(seed, start, gamma);
    CoreRuns runs;
    if (!plan.is_none()) {
        if (!core_events_of(*out.core, plan, runs, start, gamma, out.errors)) return nb::none();
    } else if (!core_events(*out.core, runs, facts[0], facts[1], nb::cast<I64>(facts[3]), nb::cast<I64>(facts[4]), nb::cast<I64>(facts[5]),
                            start, gamma, out.errors)) {
        return nb::bool_(false);
    }
    bool done = false;
    without_gil([&] { done = composite_records(isa, made, out); });
    if (!done) return nb::none();
    return nb::cast(std::move(out), nb::rv_policy::move);
}

nb::object from_text(nb::handle text, I64 q, I64 most) {
    const auto bytes = utf8_of(text.ptr());
    if (!bytes) return nb::none();
    I64 uses = 0;
    std::shared_ptr<CircuitCore> core = read_core(*bytes, q, most, uses);
    if (!core) return nb::none();
    Handle made{std::move(core)};
    made.ancilla_uses = uses;
    return nb::cast(std::move(made));
}

// circuit_of_text: what sdim.stim_io gives it, a tuple in this order, made when that module is imported.
enum TextPart : Py_ssize_t {
    kModules,       // (globals, names, values) of each module: the names that from_stim uses there, and their values
    kClasses,       // (class, names, values): the methods that the code below does the work of, or that it relies on
    kReader,        // the class of the reader in Python and a copy of its __dict__
    kCircuit, kTable, kStore,           // Circuit, GateData and _OperationStore
    kLock, kPartial, kStoreOfText,      // RLock, functools.partial and sdim.stim_io._store_of_text
    kLimits,                            // (MAX_INSTRUCTIONS, MAX_OBSERVABLES)
    kFirstTable, kDefaultGates, kGate,  // of sdim.gatedata
    kStrings,
    kFirstCopy,                         // sdim.gatedata._first_copy_table
    kNative, kBackend, kExtension,      // this module, the globals of sdim._backend and those of sdim._extension
    kAsksNative,                        // sdim._backend._native
    kState,                             // from text_state
    kParts
};
// The names in kStrings.
enum TextString : Py_ssize_t {
    sNumQudits, sDimension, sOperations, sGateData, sRunLock, sUnreadList,
    sVersion, sLayout, sReaders, sTaken, sLock, sClosed, sMade, sKeptCore, sShotForms, sUnread, sGateMap, sAliasMap, sNumGates,
    sCopyTable, sTemplates, sAliases,
    sAsksNative, sNativeModule, sFallbackThreads, sUsed, sModule, sStrings
};

PyObject* item(PyObject* tuple, Py_ssize_t i) { return PyTuple_GET_ITEM(tuple, i); }

unsigned int version_of(PyObject* type, PyObject* any_name) {
    auto* const t = reinterpret_cast<PyTypeObject*>(type);
    if (t->tp_version_tag == 0) _PyType_Lookup(t, any_name);     // gives the class one
    return t->tp_version_tag;
}

// Whether everything that from_stim uses for a plain text is what sdim defines. Then circuit_of_text makes the circuit that the Python
// code makes. Looking all of it up takes 10 us in a first call. So from Python 3.12 a dict watcher tells of a change in the modules, and
// the version of a class of a change there, since no version is used twice. The parts own this object, which holds nothing itself.
struct TextState {
    static constexpr Py_ssize_t kMost = 4;      // classes, with the reader's as the last one
    std::uint64_t changes = 0;                  // module_changes when the parts were last found to be there, or 0
    bool table_kept = false;                    // the table recorded by sdim.gatedata was there then, with the default table not edited
    unsigned int versions[kMost] = {};
};
constexpr const char* kStateName = "sdim._native.text_state";
std::uint64_t module_changes = 1;

#if PY_VERSION_HEX >= 0x030C0000
int on_module_change(PyDict_WatchEvent, PyObject*, PyObject*, PyObject*) {
    ++module_changes;
    return 0;
}
#endif

nb::object text_state() {
    auto state = std::make_unique<TextState>();
    PyObject* const made = PyCapsule_New(state.get(), kStateName, [](PyObject* capsule) {
        delete static_cast<TextState*>(PyCapsule_GetPointer(capsule, kStateName));
    });
    if (made == nullptr) throw nb::python_error();
    state.release();
    return nb::steal(made);
}

TextState& state_of(PyObject* parts) {
    void* const state = PyCapsule_GetPointer(item(parts, kState), kStateName);
    if (state == nullptr) throw nb::python_error();
    return *static_cast<TextState*>(state);
}

bool unchanged(PyObject* parts, const TextState& state) {
    if (state.changes != module_changes) return false;
    PyObject* const classes = item(parts, kClasses);
    unsigned int differ = 0;
    const Py_ssize_t n = PyTuple_GET_SIZE(classes);
    for (Py_ssize_t i = 0; i < n; ++i) differ |= state.versions[i] ^ reinterpret_cast<PyTypeObject*>(item(item(classes, i), 0))->tp_version_tag;
    return !(differ | (state.versions[n] ^ reinterpret_cast<PyTypeObject*>(item(item(parts, kReader), 0))->tp_version_tag));
}

PyObject* of_table_module(PyObject* parts, TextString name) {
    PyObject* const found = PyDict_GetItemWithError(item(item(item(parts, kModules), 2), 0), item(item(parts, kStrings), name));
    if (found == nullptr && PyErr_Occurred()) throw nb::python_error();
    return found;
}

// Whether the table that sdim.gatedata recorded is what its default table gives now.
bool not_edited(PyObject* recorded, PyObject* templates, PyObject* aliases) {
    if (item(recorded, 2) != templates || PyList_GET_ITEM(item(recorded, 3), 0) != aliases) return false;
    const int same = PyObject_RichCompareBool(item(recorded, 3), item(recorded, 4), Py_EQ);
    if (same < 0) throw nb::python_error();
    return same != 0;
}

// The parts have just been found in the modules and classes.
void remember([[maybe_unused]] PyObject* parts, [[maybe_unused]] TextState& state) {
#if PY_VERSION_HEX >= 0x030C0000
    static int watcher = -1;
    state.changes = 0;      // until everything below is known
    PyObject *const modules = item(parts, kModules), *const classes = item(parts, kClasses);
    const Py_ssize_t n = PyTuple_GET_SIZE(classes);
    if (n >= TextState::kMost) return;
    if (watcher < 0) watcher = PyDict_AddWatcher(&on_module_change);
    bool all = watcher >= 0;
    for (Py_ssize_t i = 0; all && i < PyTuple_GET_SIZE(modules); ++i) all = PyDict_Watch(watcher, item(item(modules, i), 0)) == 0;
    if (!all) {             // there are 8 watchers for all extensions
        PyErr_Clear();
        return;
    }
    const nb::object recorded = nb::borrow(PyDict_GetItemWithError(item(parts, kFirstTable), item(parts, kGate)));
    if (!recorded.is_valid() && PyErr_Occurred()) throw nb::python_error();
    if (recorded.is_valid()) {      // an edit of the default table counts as a change too
        PyObject* const edited = item(recorded.ptr(), 3);
        for (Py_ssize_t i = 0; all && i < PyList_GET_SIZE(edited); ++i) all = PyDict_Watch(watcher, PyList_GET_ITEM(edited, i)) == 0;
    }
    if (!all) {
        PyErr_Clear();
        return;
    }
    PyObject* const name = item(item(parts, kStrings), 0);
    for (Py_ssize_t i = 0; i <= n; ++i) {
        state.versions[i] = version_of(i < n ? item(item(classes, i), 0) : item(item(parts, kReader), 0), name);
        if (state.versions[i] == 0) return;     // a class gets no new version after about 1,000 changes
    }
    const std::uint64_t changes = module_changes;
    state.table_kept = recorded.is_valid() && of_table_module(parts, sCopyTable) == item(parts, kFirstCopy)
                       && not_edited(recorded.ptr(), of_table_module(parts, sTemplates), of_table_module(parts, sAliases));
    state.changes = changes;
#endif
}

void check_parts(PyObject* parts) {
    if (!PyTuple_CheckExact(parts) || PyTuple_GET_SIZE(parts) != kParts || PyTuple_GET_SIZE(item(parts, kStrings)) != sStrings) {
        throw nb::type_error("not the parts that sdim.stim_io makes");
    }
}

// Whether objects of the class are made and changed without code of the class.
bool plain_class(PyObject* type) {
    const auto* const t = reinterpret_cast<PyTypeObject*>(type);
    return t->tp_new == PyBaseObject_Type.tp_new && t->tp_setattro == PyObject_GenericSetAttr;
}

// Runs no Python code: the values are compared as pointers, and those of the reader's class are functions.
bool all_original(PyObject* parts) {
    TextState& state = state_of(parts);
    if (unchanged(parts, state)) return true;
    PyObject *const modules = item(parts, kModules), *const classes = item(parts, kClasses);
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(modules); ++i) {
        PyObject *const globals = item(item(modules, i), 0), *const names = item(item(modules, i), 1), *const values = item(item(modules, i), 2);
        for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(names); ++k) {
            PyObject* const found = PyDict_GetItemWithError(globals, item(names, k));
            if (found == nullptr && PyErr_Occurred()) throw nb::python_error();
            if (found != item(values, k)) return false;
        }
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(classes); ++i) {
        PyObject *const type = item(item(classes, i), 0), *const names = item(item(classes, i), 1), *const values = item(item(classes, i), 2);
        if (!plain_class(type)) return false;
        for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(names); ++k) {
            if (_PyType_Lookup(reinterpret_cast<PyTypeObject*>(type), item(names, k)) != item(values, k)) return false;
        }
    }
    PyObject* const reader = item(parts, kReader);
    const int same = PyObject_RichCompareBool(reinterpret_cast<PyTypeObject*>(item(reader, 0))->tp_dict, item(reader, 1), Py_EQ);
    if (same < 0) throw nb::python_error();
    if (same) remember(parts, state);
    return same;
}

// At the import of sdim.stim_io, so that the first text finds the state set.
void keep_text_parts(nb::handle parts) {
    check_parts(parts.ptr());
    all_original(parts.ptr());
}

// What Circuit(core.num_qudits, dimension, store, GateData(dimension)) makes, with a store that reads its arrays when they are asked for.
class CircuitOfText {
public:
    explicit CircuitOfText(PyObject* parts) : parts_(parts), strings_(item(parts, kStrings)) {}

    nb::object make(PyObject* module, const nb::object& core, PyObject* text, PyObject* dimension, I64 qudits) const {
        const nb::object table = gate_table(dimension), lock = checked(call(part(kLock)));
        const nb::object read = checked(call(part(kPartial), part(kStoreOfText), module, core.ptr(), text, dimension, part(kLimits), table.ptr()));
        const nb::object objects = checked(PyList_New(0)), known = checked(PyDict_New());
        const nb::object held = checked(PyTuple_Pack(3, core.ptr(), objects.ptr(), known.ptr()));
        const nb::object unread = checked(PyTuple_Pack(2, read.ptr(), held.ptr()));
        const nb::object number = checked(PyLong_FromLongLong(qudits)), zero = checked(PyLong_FromLong(0));
        // As in _OperationStore.of_text.
        const nb::object store = empty(part(kStore));
        for (const TextString s : {sVersion, sLayout, sReaders, sTaken}) set(store, s, zero.ptr());
        set(store, sLock, lock.ptr());
        set(store, sClosed, Py_False);
        for (const TextString s : {sMade, sKeptCore, sShotForms}) set(store, s, Py_None);
        set(store, sUnread, unread.ptr());
        // As in Circuit.__init__, whose `operations` is a property that sets _unread too.
        nb::object circuit = empty(part(kCircuit));
        set(circuit, sNumQudits, number.ptr());
        set(circuit, sDimension, dimension);
        const nb::object fields = checked(PyObject_GenericGetDict(circuit.ptr(), nullptr));
        if (PyDict_SetItem(fields.ptr(), item(strings_, sOperations), store.ptr()) < 0) throw nb::python_error();
        set(circuit, sUnreadList, Py_False);
        set(circuit, sRunLock, lock.ptr());
        set(circuit, sGateData, table.ptr());
        return circuit;
    }

private:
    PyObject* part(TextPart i) const { return item(parts_, i); }
    static nb::object checked(PyObject* made) {
        if (made == nullptr) throw nb::python_error();
        return nb::steal(made);
    }
    template <typename... Args>
    static PyObject* call(PyObject* what, Args... args) {
        PyObject* const given[] = {args..., nullptr};
        return PyObject_Vectorcall(what, given, sizeof...(Args), nullptr);
    }
    static nb::object empty(PyObject* type) {
        auto* const t = reinterpret_cast<PyTypeObject*>(type);
        return checked(t->tp_alloc(t, 0));
    }
    void set(const nb::object& object, TextString name, PyObject* value) const {
        if (PyObject_GenericSetAttr(object.ptr(), item(strings_, name), value) < 0) throw nb::python_error();
    }
    // GateData(dimension), whose own code does the same: the first one takes the table that sdim.gatedata made at its import, if the
    // default table hasn't been edited since, and a later one is filled by gate_table_copy.
    nb::object gate_table(PyObject* dimension) const {
        PyObject *const first = part(kFirstTable), *const defaults = part(kDefaultGates);
        if (PyList_GET_SIZE(defaults) == 0) return checked(call(part(kTable), dimension));
        const nb::object count = checked(PyLong_FromSsize_t(PyList_GET_SIZE(defaults)));
        nb::object table = empty(part(kTable));
        if (PyDict_GET_SIZE(first)) {
            const nb::object recorded = nb::borrow(PyDict_GetItemWithError(first, part(kGate)));
            if (!recorded.is_valid() && PyErr_Occurred()) throw nb::python_error();
            const TextState& state = state_of(parts_);
            const bool same = recorded.is_valid() && ((state.table_kept && state.changes == module_changes) || still_first(recorded.ptr()));
            // Python code may have run since, for a value of the table or in a collection, and have taken it.
            if (same && PyDict_GetItemWithError(first, part(kGate)) == recorded.ptr()) {
                if (PyDict_DelItem(first, part(kGate)) < 0) throw nb::python_error();
                set(table, sGateMap, item(recorded.ptr(), 0));
                set(table, sAliasMap, item(recorded.ptr(), 1));
                set(table, sDimension, dimension);
                set(table, sNumGates, count.ptr());
                return table;
            }
            if (PyErr_Occurred()) throw nb::python_error();
        }
        const nb::object copy = nb::borrow(of_table_module(parts_, sCopyTable)), templates = nb::borrow(of_table_module(parts_, sTemplates)),
                         aliases = nb::borrow(of_table_module(parts_, sAliases));
        if (!(copy.ptr() == part(kFirstCopy) || is_gate_table_copy(copy.ptr())) || !templates.is_valid() || !aliases.is_valid()) {
            return checked(call(part(kTable), dimension));
        }
        const nb::object gates = checked(PyDict_New()), names = checked(PyDict_New());
        set(table, sGateMap, gates.ptr());
        set(table, sAliasMap, names.ptr());
        set(table, sDimension, dimension);
        fill_gate_table(table.ptr(), part(kGate), templates.ptr(), aliases.ptr(), count.ptr());
        return table;
    }
    bool still_first(PyObject* recorded) const {
        return of_table_module(parts_, sCopyTable) == part(kFirstCopy)
               && not_edited(recorded, of_table_module(parts_, sTemplates), of_table_module(parts_, sAliases));
    }

    PyObject *parts_, *strings_;
};

// Whether sdim._backend._native_for_text() is this module. If nothing has used the extension yet, this counts as its first use, as in
// sdim._extension.loaded. False, maybe with an error set, for all cases that the Python code is to decide.
bool may_run(PyObject* parts) {
    PyObject *const native = item(parts, kNative), *const backend = item(parts, kBackend), *const extension = item(parts, kExtension);
    const auto get = [&](PyObject* globals, TextString name) { return PyDict_GetItemWithError(globals, item(item(parts, kStrings), name)); };
    if (get(backend, sAsksNative) != item(parts, kAsksNative)) return false;
    PyObject* const threads = get(backend, sFallbackThreads);
    if (threads == nullptr || !PyDict_CheckExact(threads) || PyDict_GET_SIZE(threads) != 0) return false;
    PyObject* const module = get(backend, sNativeModule);
    if (module != Py_None) return module == native;
    PyObject* const used = get(extension, sUsed);
    if (used != Py_None) return used == native;
#ifdef _WIN32
    return false;       // where os.environ is not what getenv reads
#else
    if (get(extension, sModule) != native || std::getenv("SDIM_NO_NATIVE") != nullptr) return false;
    return PyDict_SetItem(extension, item(item(parts, kStrings), sUsed), native) == 0;
#endif
}

// from_stim for a text that the object takes: the Circuit, or the object alone if the text needs an ancilla. None for a text that is left
// to the other readers, and False, with nothing read, when something that from_stim uses isn't what sdim defines.
nb::object circuit_of_text(nb::handle text, nb::handle dimension, nb::handle parts) {
    check_parts(parts.ptr());
    I64 q = 0;
    // Python refuses the other dimensions.
    if (!PyLong_CheckExact(dimension.ptr()) || !nb::try_cast<I64>(dimension, q) || !may_run(parts.ptr()) || !all_original(parts.ptr())) {
        if (PyErr_Occurred()) throw nb::python_error();
        return nb::bool_(false);
    }
    const auto bytes = utf8_of(text.ptr());
    if (!bytes) return nb::none();
    const I64 most = PyLong_AsLongLong(item(item(parts.ptr(), kLimits), 0));
    if (most == -1 && PyErr_Occurred()) throw nb::python_error();
    I64 uses = 0;
    std::shared_ptr<CircuitCore> core = read_core(*bytes, q, most, uses);
    if (!core) return nb::none();
    const I64 qudits = core->qudits();
    Handle made{std::move(core)};
    made.ancilla_uses = uses;
    nb::object object = nb::cast(std::move(made));
    if (uses != 0) return object;
    return CircuitOfText(parts.ptr()).make(item(parts.ptr(), kNative), object, text.ptr(), dimension.ptr(), qudits);
}

nb::object from_store(nb::handle store, I64 n, I64 q, nb::handle kind_of, bool labels) {
    return core_object(core_of_store(store, n, q, kind_of, labels));
}

nb::tuple totals(const Handle& self) {
    const CoreTotals t = self.core->totals();
    return nb::make_tuple(t.operations, t.measured, t.records, t.detectors, t.observables);
}

Isa named_isa(std::string_view name) {
    Isa isa;
    if (!isa_from_name(name, isa) || !isa_supported(isa)) throw nb::value_error("no such instruction set");
    return isa;
}

// read_loops of the circuit that `self` has, which is `core`, kept until it changes.
std::shared_ptr<const core_parts::Parts> loops_of(const Handle& self, const std::shared_ptr<const CircuitCore>& core) {
    if (self.parts) return self.parts;
    std::shared_ptr<const core_parts::Parts> made;
    {
        nb::gil_scoped_release release;
        made = std::make_shared<const core_parts::Parts>(core_parts::read_loops(*core));
    }
    if (self.core == core) self.parts = made;       // else another thread has changed the circuit
    return made;
}

// core_words of the circuit that `self` has.
nb::object pauli_words(const Handle& self, Isa isa) {
    const std::shared_ptr<const CircuitCore> core = self.core;
    if (core->in_loop()) return nb::none();
    return core_words(*core, core->dimension() == 2 ? loops_of(self, core).get() : nullptr, isa);
}

// core_string on a NumPy array. With letters the phase is that in front of the letters I, X, Y and Z, where Y = i X Z.
I64 pauli_string(const Handle& self, const HeldArray<std::uint8_t>& state, bool inverse, bool letters, Isa isa) {
    const std::shared_ptr<const CircuitCore> core = self.core;
    std::uint8_t* const s = state.data();
    const std::size_t n = state.shape(0);
    if (core->dimension() != 2 || core->in_loop()) return -1;
    if (static_cast<I64>(n) != core->qudits()) throw nb::value_error("the string has another number of qubits");
    std::uint8_t all = 0;
    for (std::size_t a = 0; a < n; ++a) all |= s[a];
    if (all > 3) throw nb::value_error("the state of a qubit is 0, 1, 2 or 3");
    const std::shared_ptr<const core_parts::Parts> parts = loops_of(self, core);
    nb::gil_scoped_release release;
    const auto count_y = [&] {
        std::size_t found = 0;
        for (std::size_t a = 0; letters && a < n; ++a) found += s[a] == 3;
        return static_cast<I64>(found);
    };
    const I64 before = count_y(), phase = core_string(*core, *parts, s, inverse, isa);
    return phase < 0 ? phase : (phase + before - count_y()) & 3;
}

// core_string_qudits on a NumPy array.
I64 pauli_string_qudits(const Handle& self, const HeldArray<std::uint32_t, 2, 2>& state, bool inverse) {
    const std::shared_ptr<const CircuitCore> core = self.core;
    std::uint32_t* const s = state.data();
    const std::size_t n = state.shape(0);
    if (core->dimension() == 2) return -1;
    if (static_cast<I64>(n) != core->qudits()) throw nb::value_error("the string has another number of qudits");
    for (std::size_t a = 0; a < 2 * n; ++a)
        if (s[a] >= core->dimension()) throw nb::value_error("the state must be reduced mod q");
    nb::gil_scoped_release release;
    return core_string_qudits(*core, s, inverse);
}

PyObject* ready_names[6];

// What can be read of a circuit at once, without Python: the object that its store has already for the circuit as it is now, or the
// store if everything is in its arrays. Neither is a circuit for other code, such as one that has given its instructions away.
struct Ready {
    nb::object core, store;
};

// Python code for this would take a sixth of the first call that sends a string through 100 qubits. With `only_unread` an object
// counts only while the text of the circuit has not been read further.
Ready ready_circuit(nb::handle circuit, bool only_unread = false) {
    enum { dict, operations, unread, kept_core, num_qudits, dimension };
    const auto get = [](nb::handle from, int name) {
        PyObject* const value = PyObject_GetAttr(from.ptr(), ready_names[name]);
        if (value == nullptr) throw nb::python_error();
        return nb::steal(value);
    };
    const auto equal = [](nb::handle value, I64 number) {
        const int same = PyObject_RichCompareBool(value.ptr(), nb::int_(number).ptr(), Py_EQ);
        if (same < 0) throw nb::python_error();
        return same == 1;
    };
    const nb::object holds = nb::steal(PyObject_GetAttr(circuit.ptr(), ready_names[dict]));
    if (!holds.is_valid()) {        // an object with slots that has the fields of a circuit
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) throw nb::python_error();
        PyErr_Clear();
        return {};
    }
    const nb::object store = nb::borrow(PyDict_GetItemWithError(holds.ptr(), ready_names[operations]));
    if (!store.is_valid() || reinterpret_cast<PyObject*>(Py_TYPE(store.ptr())) != store_class) return {};
    const auto has = [&](const SlotOffset& slot) {      // whether it is true or missing
        PyObject* const value = store_slot(store.ptr(), slot);
        return value == nullptr || PyObject_IsTrue(value) != 0;
    };
    if (has(store_slots.closed)) return {};
    nb::object found = get(store, unread);
    const bool open = found.is_none();
    if (!open) {
        found = found[1];
    } else {
        if (has(store_slots.pending)) return {};
        const nb::object kept = get(store, kept_core);
        found = nb::none();
        if (!only_unread && !kept.is_none() && kept[0].equal(nb::handle(store_slot(store.ptr(), store_slots.version))) &&
            equal(kept[1], static_cast<I64>(nb::len(nb::handle(store_slot(store.ptr(), store_slots.rows))))))
            found = kept[2];
    }
    if (!found.is_none()) {
        const nb::object core = found[0];
        const CircuitCore& held = *nb::cast<const Handle&>(core).core;
        if (equal(get(circuit, num_qudits), held.qudits()) && equal(get(circuit, dimension), held.dimension())) return {core, {}};
    }
    if (open && !has(store_slots.nodes) && !has(store_slots.folded) && !has(store_slots.odd)) return {{}, store};
    return {};
}

// The instruction set for a call, from the one that sdim._backend has chosen or None. A wrong name in SDIM_NATIVE_ISA is no error here,
// as not every kind of circuit needs the name.
Isa chosen_isa(nb::handle isa) {
    if (isa.is_none() && std::getenv("SDIM_NATIVE_ISA") == nullptr) return best_isa();
    try {
        return named_isa(nb::cast<std::string_view>(isa.is_none() ? nb::module_::import_("sdim._backend").attr("native_isa")() : nb::borrow(isa)));
    } catch (nb::python_error& error) {
        if (!error.matches(PyExc_ValueError)) throw;
        return Isa::scalar;
    }
}

// The phase of a string that goes through a circuit that is ready. None for another circuit or array, and -1 as from core_string.
// `isa` is None before the first call of native_isa.
nb::object circuit_string(nb::handle circuit, nb::handle dimension, nb::handle state, bool inverse, bool letters, nb::handle isa) {
    if (!PyLong_CheckExact(dimension.ptr())) return nb::none();
    int over = 0;
    const I64 q = PyLong_AsLongLongAndOverflow(dimension.ptr(), &over);
    if (over != 0) return nb::none();
    // At q > 2 the arrays, once they are there, are as fast as an object, and they need no memory for words.
    const Ready ready = ready_circuit(circuit, q > 2);
    if (!ready.core.is_valid() && !ready.store.is_valid()) return nb::none();
    const Handle* const self = ready.core.is_valid() ? &nb::cast<const Handle&>(ready.core) : nullptr;
    const auto fits = [&](const auto& array) { return self == nullptr || static_cast<I64>(array.shape(0)) == self->core->qudits(); };
    if (q == 2) {
        HeldArray<std::uint8_t> bytes;
        if (!bytes.read(state.ptr()) || !fits(bytes)) return nb::none();
        if (self == nullptr) return nb::int_(store_string_qubits(ready.store, std::move(bytes), inverse, letters));
        return nb::int_(pauli_string(*self, bytes, inverse, letters, chosen_isa(isa)));
    }
    HeldArray<std::uint32_t, 2, 2> digits;
    if (!digits.read(state.ptr()) || !fits(digits)) return nb::none();
    return nb::int_(self == nullptr ? store_string_qudits(ready.store, std::move(digits), q, inverse) : pauli_string_qudits(*self, digits, inverse));
}

// (words, count, last, scalars) as in pauli_store.hpp for a circuit that is ready, else None.
nb::object circuit_words(nb::handle circuit, I64 n, I64 q, nb::handle isa) {
    const Ready ready = ready_circuit(circuit);
    if (ready.core.is_valid()) return pauli_words(nb::cast<const Handle&>(ready.core), chosen_isa(isa));
    return ready.store.is_valid() ? store_words(ready.store, n, q) : nb::none();
}

}  // namespace

nb::object core_object(std::shared_ptr<CircuitCore> core) {
    if (!core) return nb::none();
    return nb::cast(Handle{std::move(core)});
}

std::shared_ptr<const CircuitCore> core_of(nb::handle object) { return nb::cast<const Handle&>(object).core; }

HeldCore held_core(nb::handle circuit) {
    const nb::object found = nb::module_::import_("sdim._circuit_object").attr("circuit_core")().attr("held_core")(circuit);
    if (found.is_none()) return {};
    return {nb::cast<const Handle&>(nb::object(found[0])).core, nb::object(found[1])};
}

bool tableau_columns(nb::handle object) { return tableau_columns(nb::cast<const Handle&>(object)); }

std::shared_ptr<const FlatOps> shot_operations(nb::handle object) { return nb::cast<const Handle&>(object).ops; }

std::shared_ptr<const FlatOps> column_operations(const CircuitCore& core) {
    auto made = std::make_shared<FlatOps>();
    const std::shared_ptr<const CircuitCore> used = without_idle_qudits(core);
    if (!made->read(used ? *used : core)) return {};
    if (made->n > kSmallColumns) made->live = column_liveness(*made);
    return made;
}

void keep_of_shot(nb::handle object, CoreRecords& out, std::shared_ptr<const FlatOps> ops) {
    const Handle& self = nb::cast<const Handle&>(object);
    if (self.core != out.core) return;      // a signal handler may have changed the circuit
    out.measured = shared_measured(self);
    if (!ops) return keep_counts(self, out);
    if (self.forms.is_valid() || (!tableau_columns(self) && !small_columns(*self.core))) return;
    self.ops = std::move(ops);
}

void bind_circuit_core(nb::module_& m) {
    const char* const names[] = {"__dict__", "operations", "unread", "kept_core", "num_qudits", "dimension"};
    for (std::size_t k = 0; k < std::size(names); ++k) ready_names[k] = PyUnicode_InternFromString(names[k]);
    m.def("ready_core", [](nb::handle circuit) {
        const Ready ready = ready_circuit(circuit);
        return ready.core.is_valid() ? ready.core : nb::none();
    });
    m.def("circuit_words", &circuit_words, nb::arg("circuit"), nb::arg("n"), nb::arg("q"), nb::arg("isa").none());
    m.def("circuit_string", &circuit_string, nb::arg("circuit"), nb::arg("dimension"), nb::arg("state"), nb::arg("inverse"), nb::arg("letters"),
          nb::arg("isa").none());
    nb::class_<HeldFrame>(m, "_CoreFrame")
        .def_prop_ro("shots", [](const HeldFrame& f) { return core_frame_tile(*f.frame); })
        .def_prop_ro("pairs", [](const HeldFrame& f) { return core_frame_pairs(*f.frame); })
        .def_prop_ro("q", [](const HeldFrame& f) { return core_frame_circuit(*f.frame).dimension(); })
        .def("fill", &fill_frame);
    m.def("circuit_of_text", &circuit_of_text);
    m.def("text_state", &text_state);
    m.def("keep_text_parts", &keep_text_parts);
    nb::class_<Handle>(m, "_CircuitCore")
        .def("__init__", [](Handle* at, I64 n, I64 q) { new (at) Handle{std::make_shared<CircuitCore>(n, q)}; })
        .def_static("from_text", &from_text)
        .def_ro("ancilla_uses", &Handle::ancilla_uses)
        .def_static("of_circuit", [](nb::handle circuit) -> nb::object {      // held_core for the tests
            const HeldCore held = held_core(circuit);
            if (!held.core) return nb::none();
            return nb::make_tuple(core_object(std::const_pointer_cast<CircuitCore>(held.core)), held.objects);
        })
        .def_static("from_store", &from_store, nb::arg("store"), nb::arg("n"), nb::arg("q"), nb::arg("kind_of"), nb::arg("labels") = false)
        .def_static("from_chp", &core_of_chp)
        .def_prop_ro("num_qudits", [](const Handle& h) { return h.core->qudits(); })
        .def_prop_ro("dimension", [](const Handle& h) { return h.core->dimension(); })
        .def("rows", [](const Handle& h) { return h.core->rows(); })
        .def("bytes", [](const Handle& h) { return h.core->bytes(); })
        .def("table_bytes", [](const Handle& h) { return h.frame ? core_frame_bytes(*h.frame) : 0; })
        .def("totals", &totals)
        .def("has_gate", [](const Handle& h, const nb::bytes& gates) {      // one byte for each gate id, not 0 for those asked for
            const auto* asked = static_cast<const std::uint8_t*>(gates.data());
            for (const CoreKind& kind : h.core->kinds()) {
                if (kind.gate >= 0 && static_cast<std::size_t>(kind.gate) < gates.size() && asked[kind.gate]) return true;
            }
            return false;
        })
        .def("append", &append, nb::arg("gate"), nb::arg("control").none() = nb::none(), nb::arg("target").none() = nb::none(),
             nb::arg("channel") = "", nb::arg("p") = 0.0)
        .def("append_sum", &append_sum)
        .def("append_row", &append_row, nb::arg("gate"), nb::arg("shape"), nb::arg("words"), nb::arg("channel") = "", nb::arg("p") = 0.0,
             nb::arg("scalar") = 0, nb::arg("inverse") = 0, nb::arg("slot") = -1, nb::arg("head") = -1,
             nb::arg("own") = false, nb::arg("tag") = "")
        .def("row", &row)
        .def("open_loop", [](Handle& h, I64 rounds, bool own) { h.own().open_loop(rounds, own); }, nb::arg("rounds"), nb::arg("own") = false)
        .def("close_loop", [](Handle& h) { h.own().close_loop(); })
        .def("copy", [](const Handle& h) { return h; })
        .def("join", [](Handle& h, const Handle& other, I64 times) {
            const std::shared_ptr<CircuitCore> held = other.core;
            h.own().join(h.core.get() == held.get() ? *h.core : *held, times);
        }, nb::arg("other"), nb::arg("times") = 1)
        // The rows first .. end - 1 of another circuit, `times` in a row, with `slots` added to their slots and without their heads.
        .def("join_rows", [](Handle& h, const Handle& other, I64 first, I64 end, I64 times, I32 slots) {
            const std::shared_ptr<CircuitCore> held = other.core;
            h.own().join(h.core.get() == held.get() ? *h.core : *held, first, end, times, slots, false);
        })
        // A new circuit of the rows first .. end - 1.
        .def("part", [](const Handle& h, I64 first, I64 end) {
            const std::shared_ptr<CircuitCore> held = h.core;
            if (first == 0 && end == held->rows()) return Handle{held};
            auto made = std::make_shared<CircuitCore>(held->qudits(), held->dimension());
            made->join(*held, first, end, 1, 0, true);
            return Handle{std::move(made)};
        })
        .def("operations", &operations)
        .def("noiseless_shot", &noiseless_shot)
        .def("has_noise", [](const Handle& self, bool two) { return has_noise(*self.core, two); }, nb::arg("two") = false)
        .def("noiseless_records", &noiseless_records)
        .def("wants_forms", [](const Handle& h) { return !h.forms.is_valid() && h.noiseless + 1 == h.forms_at ? h.forms_at : 0; })
        .def("keep_forms", [](const Handle& h, nb::object forms, I64 next) {
            h.forms = forms.is_none() ? nb::object() : std::move(forms);
            h.forms_at = next;
            if (h.forms.is_valid()) h.ops.reset();
        }, nb::arg("forms").none(), nb::arg("next"))
        .def("kept_shots", [](const Handle& h, I64 most_terms, const char* isa) {
            const std::shared_ptr<CircuitCore> held = h.core;
            return held->in_loop() ? nb::none() : core_kept_shots(*held, isa_of(isa), most_terms);
        })
        .def("tableau_columns", [](const Handle& self) { return tableau_columns(self); })
        .def("worth_arrays", [](const Handle& h, I64 left_out, I64 times) { return worth_arrays(*h.core, left_out, times); })
        .def("pauli_string", [](const Handle& self, HeldArray<std::uint8_t> state, bool inverse, bool letters, const char* isa) {
            return pauli_string(self, state, inverse, letters, named_isa(isa));
        }, nb::arg("state").noconvert(), nb::arg("inverse"), nb::arg("letters"), nb::arg("isa"))
        .def("pauli_words", [](const Handle& self, const char* isa) {
            return pauli_words(self, named_isa(isa));
        }, nb::arg("isa"))
        .def("frame_shots", &frame_shots, nb::arg("shots"), nb::arg("seed"), nb::arg("dtype"), nb::arg("item"), nb::arg("facts"),
             nb::arg("isa"), nb::arg("plan").none(), nb::arg("expected"))
        .def("frame", &held_frame, nb::arg("shots"), nb::arg("facts"), nb::arg("plan").none(), nb::arg("expected"),
             nb::arg("drawn"))
        .def("measured_columns", &measured_columns)
        .def("noisy_shot", &noisy_shot, nb::arg("python"), nb::arg("numpy"), nb::arg("tables"), nb::arg("isa"), nb::arg("noise") = true,
             nb::arg("getrandbits") = nb::none())
        .def("parted_reference", &parted_reference, nb::arg("parts"), nb::arg("isa"))
        .def("parted_shot", &parted_shot, nb::arg("seed"), nb::arg("facts"), nb::arg("plan").none(), nb::arg("parts"), nb::arg("isa"))
        .def("counted_shot", &counted_shot, nb::arg("seed"), nb::arg("facts"), nb::arg("plan").none(), nb::arg("isa"))
        .def("read_kinds", [](const Handle& h, nb::handle frame, bool frames, nb::handle kind_of) {
            const std::shared_ptr<CircuitCore> held = h.core;
            return !held->in_loop() && core_read_kinds(held, frame, frames, kind_of);
        })
        // (slot, qudits) of each kind of noise gate with a table.
        .def("tables", [](const Handle& h) {
            const std::shared_ptr<CircuitCore> held = h.core;
            nb::list out;
            for (const CoreKind& kind : held->kinds()) {
                if (kind.channel == 't' && (kind.gate == kCoreN1 || kind.gate == kCoreN2)) out.append(nb::make_tuple(kind.slot, kind.gate == kCoreN2 ? 2 : 1));
            }
            return out;
        })
        .def("error_walk", [](const Handle& h, nb::list objects, nb::handle resolve, nb::list table_rows, DemInt64 probe_count,
                              DemInt64 probe_qudit, DemInt64 probe_kind, bool fold,
                              uint32_t uncompared) -> nb::object {
            const std::shared_ptr<CircuitCore> held = h.core;
            if (held->in_loop()) return nb::none();
            return core_error_walk(held, objects, resolve, table_rows, probe_count, probe_qudit, probe_kind, fold, uncompared);
        })
        .def("regions", [](const Handle& h, nb::list objects, nb::handle resolve, nb::object chosen, bool all_detectors,
                           bool drop_random) -> nb::object {
            const std::shared_ptr<CircuitCore> held = h.core;
            if (held->in_loop()) return nb::none();
            return detecting_regions(held, objects, resolve, chosen, all_detectors, drop_random);
        }, nb::arg("objects"), nb::arg("resolve"), nb::arg("chosen").none(), nb::arg("all_detectors"), nb::arg("drop_random"))
        .def("time_reverse", [](const Handle& h, nb::handle store, nb::handle out, nb::handle gate_data, nb::list flows, bool keep, nb::handle copied) {
            check_store(store);
            return time_reverse(h.core, store, out, gate_data, flows, keep, copied);
        })
        .def("flows_hold", [](const Handle& h, nb::list flows, bool is_unsigned) { return flows_hold(h.core, flows, is_unsigned); })
        .def("flow_generators", [](const Handle& h, nb::handle flow, nb::handle pauli) { return flow_generators(h.core, flow, pauli); })
        .def("solve_flows", [](const Handle& h, nb::list flows) { return solve_flows(h.core, flows); });
    bind_core_errors(m);
}

}  // namespace sdim_native
