// Reads the calls of a store (circuit_store.hpp) into a circuit object that the engines run. sdim/_circuit_core.py calls it for
// circuits that add_gate has built. The object is only for running: it doesn't keep what the instructions need besides.
#include "circuit_core.hpp"
#include "circuit_store.hpp"
#include "core_engines.hpp"
#include "scratch_lease.hpp"
#include "sum_texts.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string_view.h>

#include <cstring>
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
    std::vector<I32> records;       // 0, 1, 2, ..., as many as there were measurements
    std::vector<I32> words;
    std::vector<sum_texts::Term> terms;
    std::vector<Seen> seen;

    void trim() {
        texts.trim();
        if (records.capacity() > size_t{1} << 18) records = {};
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
    Reader(nb::handle store, CircuitCore& core, nb::handle kind_of) : store_(store), core_(core), kind_of_(kind_of) {}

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
        if (g < 0 || g > kCoreMul || (r.kind & kOddRow)) return false;
        if (g == kCoreDetector || g == kCoreObservable) return sum(r, r.end - from);
        if (g == kCoreTick) return true;        // no engine reads it
        const bool two = (g >= kCoreCnot && g <= kCoreSwap) || g == kCoreN2;
        if (!(r.kind & kHasQudits) || two != ((r.kind & kHasTargets) != 0)) return false;
        I32 kind;
        if (g == kCoreN1 || g == kCoreN2 || g == kCoreMul) {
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

    PyObject* head(const StoreRow& r) const { return PyList_GET_ITEM(view_.heads, r.head); }

    // The kind of a noise gate or a MUL, or -1. kind_of(gate, head, value) in Python gives (channel, p, factor, inverse, slot).
    I32 kind_with_params(const StoreRow& r) {
        PyObject* value = r.param >= 0 ? PyList_GET_ITEM(view_.params, r.param) : Py_None;
        PyObject* text = nullptr;
        U64 bits = 0;
        PyObject* keys = PyTuple_GET_ITEM(head(r), 4);
        const bool number = r.gate != kCoreMul && r.param >= 0 &&
                            (PyTuple_GET_SIZE(keys) == 0 && PyDict_CheckExact(value) ? read_dict(value, text, bits)
                                                                                     : sum_texts::read_value(keys, value, text, bits));
        const I64 slot = number ? -1 : r.param;
        for (auto s = room_->seen.rbegin(); s != room_->seen.rend(); ++s) {
            if (s->head == r.head && s->slot == slot && (!number || (s->text == text && s->bits == bits))) return s->kind;
        }
        const nb::object made = kind_of_(r.gate, nb::handle(head(r)), nb::handle(value));
        if (made.is_none()) return -1;
        CoreKind kind;
        kind.gate = r.gate;
        kind.shape = r.gate == kCoreN2 ? CoreShape::two : CoreShape::one;
        const std::string_view channel = nb::cast<std::string_view>(made[0]);
        if (channel.size() > 1) return -1;
        kind.channel = channel.empty() ? 0 : channel[0];
        kind.p = nb::cast<double>(made[1]);
        kind.factor = nb::cast<std::uint32_t>(made[2]);
        kind.inverse = nb::cast<std::uint32_t>(made[3]);
        kind.slot = nb::cast<I32>(made[4]);
        // Python code has run, so the arrays can have moved.
        const I64 count = view_.count;
        if (!view_.read(store_.ptr())) throw nb::python_error();
        if (view_.count != count) return -1;
        const I32 index = core_.kind_index(kind);
        // Where each gate has params of its own, only the last ones are looked through.
        if (room_->seen.size() >= 32) room_->seen.erase(room_->seen.begin(), room_->seen.begin() + 16);
        room_->seen.push_back({r.head, index, slot, text, bits});
        return index;
    }

    // A detector or observable. One whose text isn't a sum gets no words, and the frames leave the circuit to Python then.
    bool sum(const StoreRow& r, I64 count) {
        flush();
        std::vector<I32>& words = room_->words;
        std::vector<sum_texts::Term>& terms = room_->terms;
        const I64 q = core_.dimension(), seen = core_.measured();
        bool known = true, ones = true;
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
            } else if (PyTuple_GET_SIZE(keys) != 1 || !is(PyTuple_GET_ITEM(keys, 0), "expr")) {
                return false;
            }
            if (!PyUnicode_CheckExact(value) || !PyUnicode_IS_ASCII(value)) return false;
            const std::string_view text(reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(value)), static_cast<std::size_t>(PyUnicode_GET_LENGTH(value)));
            if (core_.in_loop() && from_start(text)) return false;
            std::vector<I32>& records = room_->records;
            if (static_cast<I64>(records.size()) > seen) {
                records.resize(static_cast<std::size_t>(seen));
            } else {
                records.reserve(static_cast<std::size_t>(seen));
                for (auto k = static_cast<I32>(records.size()); k < seen; ++k) records.push_back(k);
            }
            known = room_->texts.read(text.data(), static_cast<I64>(text.size()), q, records, terms);
        }
        CoreKind kind;
        kind.gate = r.gate;
        kind.shape = CoreShape::none;
        if (known) {
            for (const sum_texts::Term& t : terms) ones &= t.coef == 1;
            for (const sum_texts::Term& t : terms) {
                words.push_back(static_cast<I32>(t.row - seen));
                if (!ones) words.push_back(t.coef);
            }
            kind.shape = ones ? CoreShape::records : CoreShape::terms;
        }
        const I32 index = core_.kind_index(kind);
        for (I64 i = 0; i < count; ++i) core_.append(index, words.data(), static_cast<I64>(words.size()));
        words.clear();
        return true;
    }

    nb::handle store_;
    CircuitCore& core_;
    nb::handle kind_of_;
    StoreView view_;
    ScratchLease<Room> room_;
    I32 kind_ = -1;                 // of the words that wait for flush()
    I32 plain_[kCoreMul + 1] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
};

}  // namespace

std::shared_ptr<CircuitCore> core_of_store(nb::handle store, I64 n, I64 q, nb::handle kind_of) {
    check_store(store);
    if (n < 0 || n > CircuitCore::kMostQudits || q < 2 || q >= I64{1} << 31) return nullptr;
    auto core = std::make_shared<CircuitCore>(n, q);
    try {
        if (!Reader(store, *core, kind_of).read()) return nullptr;
    } catch (const std::logic_error&) {        // a qudit or record that isn't there, or a rate that is none
        return nullptr;
    } catch (const std::overflow_error&) {
        return nullptr;
    }
    return core;
}

}  // namespace sdim_native
