// Reads the calls of a store (circuit_store.hpp) into a circuit object that the engines run. sdim/_circuit_core.py calls it for
// circuits that add_gate has built. The object is only for running: it doesn't keep what the instructions need besides. It has every
// gate that an object can hold, also those that an engine refuses then, such as T gates.
#include "circuit_core.hpp"
#include "circuit_store.hpp"
#include "core_engines.hpp"
#include "scratch_lease.hpp"
#include "sum_texts.hpp"
#include "utf8_of.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string_view.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I32 = std::int32_t;
using I64 = std::int64_t;
using U64 = std::uint64_t;

// The working memory, which a thread keeps for its next circuit.
struct Room {
    struct Seen {       // the kind of a noise gate or MUL by its head and params
        I32 head, kind;
        I64 slot;               // -1 for params that `text` and `bits` give
        PyObject* text;         // borrowed, compared only
        U64 bits;
    };
    sum_texts::Texts texts;
    std::vector<I32> words;
    std::vector<sum_texts::Term> terms;
    std::vector<Seen> seen;

    void trim() {
        texts.trim();
        if (words.capacity() > size_t{1} << 18) words = {};
    }
};

// Whether a text names a record by its number from the start, such as rec[3]. In a loop that is another lookback in each round.
bool from_start(std::string_view text) {
    for (std::size_t at = text.find("rec["); at != text.npos; at = text.find("rec[", at + 4)) {
        if (at + 4 < text.size() && text[at + 4] != '-') return true;
    }
    return false;
}

class Reader {
public:
    Reader(nb::handle store, CircuitCore& core, nb::handle kind_of, bool labels) : store_(store), core_(core), kind_of_(kind_of), labels_(labels) {
        std::fill(std::begin(plain_), std::end(plain_), -1);
    }

    bool read() {
        if (!view_.read(store_.ptr())) throw nb::python_error();
        room_->texts.start(view_.count / 2, core_.dimension());
        room_->words.clear();
        room_->seen.clear();
        std::vector<I64> ends;      // of the open loops
        for (I64 row = 0; row < view_.count || !ends.empty(); ++row) {
            while (!ends.empty() && ends.back() == row) {
                flush();
                core_.close_loop();
                ends.pop_back();
            }
            if (row >= view_.count) break;
            const StoreRow r = view_.rows[row];
            if (r.gate == kLoopGate) {
                if (r.param > 0 && r.body > 0) {
                    flush();
                    core_.open_loop(r.param, !(r.kind & kSharedRounds));
                    ends.push_back(row + 1 + r.body);
                } else {
                    row += r.body;
                }
                continue;
            }
            if (!take(r, view_.start(row))) return false;
        }
        flush();
        return true;
    }

private:
    bool take(const StoreRow& r, I64 from) {
        const I32 g = r.gate;
        if (g < 0 || g > kCoreDecision || (r.kind & kOddRow)) return false;
        if (g == kCoreDetector || g == kCoreObservable) return sum(r, r.end - from);
        if (g == kCoreTick) {                   // no engine reads it, but it counts as an instruction
            flush();
            CoreKind tick;
            tick.gate = g;
            const I32 index = core_.kind_index(tick);
            for (I64 i = from; i < r.end; ++i) core_.append(index, nullptr, 0);
            return true;
        }
        // An empty dict says as much as no params. sdim._repeat.of_lists gives gates one that they share.
        const bool plain = r.param < 0 ? !(r.kind & kRecordTerms) : is_empty_dict(PyList_GET_ITEM(view_.params, r.param));
        if (g == kCoreCCZ || g >= kCoreTPP) return other(r, from);
        const bool two = (g >= kCoreCnot && g <= kCoreSwap) || g == kCoreN2 || g == kCoreCS || g == kCoreCSInv || g == kCoreCH;
        if (!(r.kind & kHasQudits) || two != ((r.kind & kHasTargets) != 0)) return false;
        I32 kind;
        if (g == kCoreN1 || g == kCoreN2 || g == kCoreMul || !plain) {
            kind = kind_with_params(r);
            if (kind < 0) return false;
        } else {
            if (plain_[g] < 0) {
                CoreKind made;
                made.gate = g;
                made.shape = two ? CoreShape::two : CoreShape::one;
                plain_[g] = core_.kind_index(made);
            }
            kind = plain_[g];
        }
        // add_gate makes a row for each call. Neighbours of one kind become one row.
        if (kind != kind_) {
            flush();
            kind_ = kind;
        }
        std::vector<I32>& words = room_->words;
        const std::size_t old = words.size(), size = static_cast<std::size_t>(r.end - from);
        words.resize(old + size * (two ? 2 : 1));
        I32* to = words.data() + old;
        I64 all = 0;        // too large or negative for an entry that has no int32
        if (two) {
            for (std::size_t i = 0; i < size; ++i) {
                const I64 a = view_.qudits.at(from + static_cast<I64>(i)), b = view_.targets.at(from + static_cast<I64>(i));
                all |= a | b;
                to[2 * i] = static_cast<I32>(a);
                to[2 * i + 1] = static_cast<I32>(b);
            }
        } else {
            for (std::size_t i = 0; i < size; ++i) {
                const I64 a = view_.qudits.at(from + static_cast<I64>(i));
                all |= a;
                to[i] = static_cast<I32>(a);
            }
        }
        return all >= 0 && all <= std::numeric_limits<I32>::max();
    }

    void flush() {
        if (!room_->words.empty()) core_.append(kind_, room_->words.data(), static_cast<I64>(room_->words.size()));
        room_->words.clear();
        kind_ = -1;
    }

    static bool is_empty_dict(PyObject* value) { return PyDict_CheckExact(value) && PyDict_GET_SIZE(value) == 0; }

    static bool is(PyObject* key, const char* name) {
        return PyUnicode_CheckExact(key) && PyUnicode_CompareWithASCIIString(key, name) == 0;
    }

    // sum_texts::read_value for the dict of a row whose head has no keys.
    static bool read_dict(PyObject* params, PyObject*& text, std::uint64_t& bits) {
        PyObject *key = nullptr, *value = nullptr, *p = nullptr;
        Py_ssize_t at = 0;
        while (PyDict_Next(params, &at, &key, &value)) {
            if (is(key, "prob") && PyFloat_CheckExact(value)) {
                p = value;
            } else if (is(key, "noise_channel") && PyUnicode_CheckExact(value)) {
                text = value;
            } else {
                return false;
            }
        }
        if (p == nullptr) return false;
        const double x = PyFloat_AS_DOUBLE(p);
        std::memcpy(&bits, &x, 8);
        return true;
    }

    // Whether a text that read_value has found is the "noise_channel" and the float the "prob".
    static bool usual_names(PyObject* keys, PyObject* value) {
        if (PyDict_CheckExact(value)) {
            PyObject *text = nullptr;
            std::uint64_t bits = 0;
            return read_dict(value, text, bits);
        }
        if (!PyTuple_CheckExact(value)) return PyTuple_GET_SIZE(keys) == 1 && is(PyTuple_GET_ITEM(keys, 0), "prob");
        if (PyTuple_GET_SIZE(value) != 2 || PyTuple_GET_SIZE(keys) != 2) return false;
        const int at = PyUnicode_CheckExact(PyTuple_GET_ITEM(value, 0)) ? 0 : 1;
        return is(PyTuple_GET_ITEM(keys, at), "noise_channel") && is(PyTuple_GET_ITEM(keys, 1 - at), "prob");
    }

    PyObject* head(const StoreRow& r) const { return PyList_GET_ITEM(view_.heads, r.head); }

    // The kind of a noise gate or a MUL, or -1. kind_of(gate, head, value) in Python gives (channel, p, factor, inverse, slot).
    I32 kind_with_params(const StoreRow& r) {
        PyObject* value = r.param >= 0 ? PyList_GET_ITEM(view_.params, r.param) : Py_None;
        PyObject* text = nullptr;
        U64 bits = 0;
        PyObject* keys = PyTuple_GET_ITEM(head(r), 4);
        const bool number = (r.gate == kCoreN1 || r.gate == kCoreN2) && r.param >= 0 &&
                            (PyTuple_GET_SIZE(keys) == 0 && PyDict_CheckExact(value) ? read_dict(value, text, bits)
                                                                                     : sum_texts::read_value(keys, value, text, bits));
        const I64 slot = number ? -1 : r.param;
        for (auto s = room_->seen.rbegin(); s != room_->seen.rend(); ++s) {
            if (s->head == r.head && s->slot == slot && (!number || (s->text == text && s->bits == bits))) return s->kind;
        }
        CoreKind kind;
        kind.gate = r.gate;
        kind.shape = r.kind & kHasTargets ? CoreShape::two : CoreShape::one;
        const bool two = r.gate == kCoreN2;
        nb::object made;
        // What kind_of says for a float "prob" and a text, without the call.
        if (!number || (!two && !text) || !usual_names(keys, value)) {
            made = kind_of_(r.gate, nb::handle(head(r)), nb::handle(value));
            if (made.is_none()) return -1;
        }
        if (const nb::object from = made.is_valid() ? nb::object(made[0]) : nb::borrow(two ? nullptr : text); from.is_valid()) {
            const auto channel = utf8_of(from.ptr());
            if (!channel || channel->size() > 1) return -1;
            kind.channel = channel->empty() ? 0 : (*channel)[0];
        }
        if (made.is_valid()) {
            kind.p = nb::cast<double>(made[1]);
            kind.factor = nb::cast<std::uint32_t>(made[2]);
            kind.inverse = nb::cast<std::uint32_t>(made[3]);
            kind.slot = nb::cast<I32>(made[4]);
        } else {
            std::memcpy(&kind.p, &bits, 8);
        }
        if (!read_again()) return -1;
        const I32 index = core_.kind_index(kind);
        // Where each gate has params of its own, only the last ones are looked through.
        if (room_->seen.size() >= 32) room_->seen.erase(room_->seen.begin(), room_->seen.begin() + 16);
        room_->seen.push_back({r.head, index, slot, text, bits});
        return index;
    }

    // After Python code has run, as the arrays can have moved. False if the circuit has changed.
    bool read_again() {
        const I64 count = view_.count;
        if (!view_.read(store_.ptr())) throw nb::python_error();
        return view_.count == count;
    }

    // Gates whose operands are in their params: feedback, CCZ, products, OUTPUT_QUBITS and DECISION.
    bool other(const StoreRow& r, I64 from) {
        const bool feedback = r.gate == kCoreFeedback;
        if (feedback != ((r.kind & kHasQudits) != 0) || (r.kind & kHasTargets)) return false;
        std::vector<I32>& words = room_->words;
        CoreKind kind;
        kind.gate = r.gate;
        const I64 count = r.end - from;
        if (feedback && r.param <= -2) {        // CX rec[-1] 1 of a text: the record is a term, and the head has the Pauli
            const I64 t = -2 - r.param;
            if (!(r.kind & kRecordTerms) || t >= view_.term_blocks) return false;
            const I64 at = t ? view_.term_ends[t - 1] : 0, record = view_.terms[2 * at];
            PyObject* values = PyTuple_GET_ITEM(head(r), 5);
            if (view_.term_ends[t] != at + 1 || PyTuple_GET_SIZE(values) != 2) return false;
            PyObject* pauli = PyTuple_GET_ITEM(values, 1);
            kind.channel = is(pauli, "X") ? 'X' : is(pauli, "Z") ? 'Z' : is(pauli, "Y") ? 'Y' : 0;
            if (!kind.channel || record < std::numeric_limits<I32>::min() || record > std::numeric_limits<I32>::max()) return false;
            kind.shape = CoreShape::feedback;
            return feedback_words(core_.kind_index(kind), static_cast<I32>(record), from, r.end);
        }
        if (r.param < 0) return false;
        // (channel, p, factor, inverse, slot, shape, words, tag)
        const nb::object made = kind_of_(r.gate, nb::handle(head(r)), nb::handle(PyList_GET_ITEM(view_.params, r.param)));
        if (made.is_none()) return false;
        const auto channel = utf8_of(nb::object(made[0]).ptr()), tag = utf8_of(nb::object(made[7]).ptr());
        if (!channel || !tag) return false;
        kind.channel = channel->empty() ? 0 : (*channel)[0];
        kind.slot = nb::cast<I32>(made[4]);
        kind.shape = static_cast<CoreShape>(nb::cast<int>(made[5]));
        if (!tag->empty()) kind.tag = core_.tag_index(*tag);
        if (!read_again()) return false;
        const I32 index = core_.kind_index(kind);
        if (feedback) return feedback_words(index, nb::cast<I32>(made[6][0]), from, r.end);
        // CCZ gates next to each other are one row, and each of the others has its own.
        if (index != kind_ || kind.shape != CoreShape::three) flush();
        kind_ = index;
        const std::size_t old = words.size();
        for (nb::handle x : nb::object(made[6])) words.push_back(nb::cast<I32>(x));
        if (kind.shape == CoreShape::three && count == 1) return true;
        const std::vector<I32> one(words.begin() + static_cast<std::ptrdiff_t>(old), words.end());
        flush();
        for (I64 i = 1; i < count; ++i) core_.append(index, one.data(), static_cast<I64>(one.size()));
        return true;
    }

    bool feedback_words(I32 index, I32 record, I64 from, I64 end) {
        if (index != kind_) {
            flush();
            kind_ = index;
        }
        for (I64 i = from; i < end; ++i) {
            const I64 qudit = view_.qudits.at(i);
            if (qudit < 0 || qudit > std::numeric_limits<I32>::max()) return false;
            room_->words.push_back(record);
            room_->words.push_back(static_cast<I32>(qudit));
        }
        return true;
    }

    // A detector or observable. One whose text isn't a sum gets no words, and the frames leave the circuit to Python then.
    bool sum(const StoreRow& r, I64 count) {
        flush();
        std::vector<I32>& words = room_->words;
        std::vector<sum_texts::Term>& terms = room_->terms;
        const I64 q = core_.dimension(), seen = core_.measured();
        bool known = true, ones = true, labelled = false;
        terms.clear();
        if (r.param <= -2) {
            const I64 t = -2 - r.param;
            if (!(r.kind & kRecordTerms) || t >= view_.term_blocks) return false;
            for (I64 i = t ? view_.term_ends[t - 1] : 0; i < view_.term_ends[t]; ++i) {
                const I64 back = view_.terms[2 * i], coef = (view_.terms[2 * i + 1] % q + q) % q;
                known &= back < 0 && back + seen >= 0;
                if (coef && known) terms.push_back({static_cast<I32>(back + seen), static_cast<I32>(coef)});
            }
        } else {
            if (r.param < 0 || seen > std::numeric_limits<I32>::max()) return false;
            PyObject* keys = PyTuple_GET_ITEM(head(r), 4);
            PyObject* value = PyList_GET_ITEM(view_.params, r.param);
            if (PyDict_CheckExact(value)) {     // of a row that somebody has read, or that read_circuit made
                PyObject* key = nullptr;
                Py_ssize_t at = 0;
                if (PyDict_GET_SIZE(value) != 1 || !PyDict_Next(value, &at, &key, &value) || !is(key, "expr")) return false;
            } else if (labels_ && PyTuple_GET_SIZE(keys) == 2) {
                const Py_ssize_t at = is(PyTuple_GET_ITEM(keys, 0), "expr") ? 0 : 1;
                if (!is(PyTuple_GET_ITEM(keys, at), "expr") || !is(PyTuple_GET_ITEM(keys, 1 - at), "label") || !PyTuple_CheckExact(value) ||
                    PyTuple_GET_SIZE(value) != 2)
                    return false;
                value = PyTuple_GET_ITEM(value, at);
                labelled = true;
            } else if (PyTuple_GET_SIZE(keys) != 1 || !is(PyTuple_GET_ITEM(keys, 0), "expr")) {
                return false;
            }
            if (!PyUnicode_CheckExact(value) || !PyUnicode_IS_ASCII(value)) return false;
            const std::string_view text(reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(value)), static_cast<std::size_t>(PyUnicode_GET_LENGTH(value)));
            if (core_.in_loop() && from_start(text)) return false;
            known = room_->texts.read(text.data(), static_cast<I64>(text.size()), q, sum_texts::AllRecords{seen}, terms);
        }
        CoreKind kind;
        kind.gate = r.gate;
        kind.factor = static_cast<std::uint32_t>(std::max(r.body, 0));
        kind.shape = CoreShape::none;
        if (known) {
            for (const sum_texts::Term& t : terms) ones &= t.coef == 1;
            for (const sum_texts::Term& t : terms) {
                words.push_back(static_cast<I32>(t.row - seen));
                if (!ones) words.push_back(t.coef);
            }
            kind.shape = ones ? CoreShape::records : CoreShape::terms;
        }
        if ((!known || labelled) && r.param >= 0) {
            // Whoever needs the text or the label finds it at the slot.
            const nb::object made = kind_of_(r.gate, nb::handle(head(r)), nb::handle(PyList_GET_ITEM(view_.params, r.param)));
            if (made.is_none() || !read_again()) return false;
            kind.slot = nb::cast<I32>(made[4]);
        }
        const I32 index = core_.kind_index(kind);
        for (I64 i = 0; i < count; ++i) core_.append(index, words.data(), static_cast<I64>(words.size()));
        words.clear();
        return true;
    }

    nb::handle store_;
    CircuitCore& core_;
    nb::handle kind_of_;
    bool labels_;
    StoreView view_;
    ScratchLease<Room> room_;
    I32 kind_ = -1;                 // of the words that wait for flush()
    I32 plain_[kCoreFeedback];      // the kinds of gates without params, or -1
};

}  // namespace

std::shared_ptr<CircuitCore> core_of_store(nb::handle store, I64 n, I64 q, nb::handle kind_of, bool labels) {
    check_store(store);
    if (n < 0 || n > CircuitCore::kMostQudits || q < 2 || q >= I64{1} << 31) return nullptr;
    auto core = std::make_shared<CircuitCore>(n, q);
    try {
        if (!Reader(store, *core, kind_of, labels).read()) return nullptr;
    } catch (const std::logic_error&) {        // a qudit or record that isn't there, or a rate that is none
        return nullptr;
    } catch (const std::overflow_error&) {
        return nullptr;
    }
    return core;
}

}  // namespace sdim_native
