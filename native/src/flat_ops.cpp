// See flat_ops.hpp.
#include "flat_ops.hpp"

#include "circuit_core.hpp"
#include "circuit_store.hpp"
#include "compile.hpp"

#include <algorithm>

namespace nb = nanobind;

namespace sdim_native {

namespace {

// The gate ids of sdim.gatedata (tests/test_tableau_shot.py holds them against its table).
enum : std::int32_t {
    kI = 0, kX = 1, kXInv = 2, kZ = 3, kZInv = 4, kH = 5, kHInv = 6, kP = 7, kPInv = 8, kCnot = 9, kCnotInv = 10,
    kCz = 11, kCzInv = 12, kSwap = 13, kM = 14, kMX = 15, kReset = 16, kN1 = 17, kN2 = 18, kDetector = 19,
    kObservable = 20, kTick = 21
};

// Whether the operands [start, end) are all in [0, n). Unsigned, so that a negative one is too large.
bool in_range(const std::int64_t* v, std::int64_t start, std::int64_t end, std::int64_t n) {
    std::uint64_t bad = 0;
    for (std::int64_t i = start; i < end; ++i) bad |= static_cast<std::uint64_t>(v[i]) >= static_cast<std::uint64_t>(n);
    return !bad;
}

// The records that a text such as "rec[-1] - 2*rec[-5]" or "rec[3] + rec[7]" needs before it, as sdim.program's
// _records_needed counts them, or -1 for any other spelling.
SDIM_HOT std::int64_t plain_records_needed(const char* s, Py_ssize_t size) {
    const char* end = s + size;
    std::int64_t needed = 0;
    while (s != end) {
        const char c = *s;
        if (c == ' ' || c == '+' || c == '-' || c == '*') {
            ++s;
        } else if (c >= '0' && c <= '9') {
            // A coefficient. A letter right after it would make another word of "rec".
            while (s != end && *s >= '0' && *s <= '9') ++s;
            if (s != end && *s == 'r') return -1;
        } else if (end - s >= 6 && s[0] == 'r' && s[1] == 'e' && s[2] == 'c' && s[3] == '[') {
            s += 4;
            const bool back = *s == '-';
            if (back) ++s;
            // A zero in front only as rec[0]: any other spelling goes to Python.
            if (s == end || *s < '0' || *s > '9' || (*s == '0' && (back || s + 1 == end || s[1] != ']'))) return -1;
            std::int64_t k = 0;
            const char* limit = std::min(end, s + 18);
            while (s != limit && *s >= '0' && *s <= '9') k = 10 * k + (*s++ - '0');
            if (s == end || *s != ']') return -1;
            ++s;
            needed = std::max(needed, back ? k : k + 1);
        } else {
            return -1;
        }
    }
    return needed;
}

}  // namespace

FlatOps::~FlatOps() { release(); }

void FlatOps::release() {
    for (Py_buffer& view : views_)
        if (view.obj) PyBuffer_Release(&view);
    Py_CLEAR(rows_);
    for (DictText& held : dict_texts_) Py_CLEAR(held.text);
    dict_texts_.clear();
}

SDIM_HOT int store_has_gate(PyObject* store, const bool* gates, std::int64_t size) {
    PyObject* pending = store_slot(store, store_slots.pending);
    PyObject* odd = store_slot(store, store_slots.odd);
    if (pending == nullptr || !PyList_CheckExact(pending) || PyList_GET_SIZE(pending) || odd == nullptr
        || !PyDict_CheckExact(odd) || PyDict_GET_SIZE(odd))
        return -1;
    StoreView view;
    if (!view.read(store)) throw nb::python_error();
    for (std::int64_t r = 0; r < view.count; ++r) {
        const std::int32_t gate = view.rows[r].gate;
        if (gate == kLoopGate) continue;
        if (gate < 0) return -1;
        if (gate < size && gates[gate]) return 1;
    }
    return 0;
}

SDIM_HOT bool noise_among_first(PyObject* store, std::int64_t most) {
    StoreView view;
    if (!view.read(store)) throw nb::python_error();
    for (std::int64_t r = 0; r < std::min(view.count, most); ++r)
        if (view.rows[r].gate == kN1 || view.rows[r].gate == kN2) return true;
    return false;
}

// The interned "expr", the key of a detector's text.
static PyObject* expr_key() {
    static PyObject* key = PyUnicode_InternFromString("expr");
    if (!key) throw nb::python_error();
    return key;
}

SDIM_HOT bool FlatOps::current(PyObject* store) const {
    PyObject* rows = store_slot(store, store_slots.rows);
    PyObject* params = store_slot(store, store_slots.params);
    PyObject* pending = store_slot(store, store_slots.pending);
    PyObject* odd = store_slot(store, store_slots.odd);
    // The params dict of a call, which code can change, is a new entry of params when it is made.
    if (rows_ == nullptr || rows != rows_ || PyByteArray_GET_SIZE(rows) != row_bytes_
        || !params || !PyList_CheckExact(params) || PyList_GET_SIZE(params) != params_
        || !pending || !PyList_CheckExact(pending) || PyList_GET_SIZE(pending) != 0
        || !odd || !PyDict_CheckExact(odd) || PyDict_GET_SIZE(odd) != 0
        || store_slot(store, store_slots.folded) != Py_False)
        return false;
    for (const DictText& held : dict_texts_) {
        if (held.slot >= PyList_GET_SIZE(params)) return false;
        PyObject* value = PyList_GET_ITEM(params, held.slot);
        if (!PyDict_CheckExact(value)) return false;
        value = PyDict_GetItemWithError(value, expr_key());
        if (value == nullptr && PyErr_Occurred()) throw nb::python_error();
        if (value != held.text) return false;
    }
    return true;
}

SDIM_HOT bool FlatOps::read(PyObject* store, std::int64_t n_, std::int64_t d_, PyObject* needed, bool noiseless, PyObject* key) {
    if (!key) key = expr_key();
    n = n_;
    d = d_;
    PyObject* pending = store_slot(store, store_slots.pending);
    PyObject* odd = store_slot(store, store_slots.odd);
    if (pending == nullptr || !PyList_CheckExact(pending) || PyList_GET_SIZE(pending) || odd == nullptr
        || !PyDict_CheckExact(odd) || PyDict_GET_SIZE(odd) || store_slot(store, store_slots.folded) != Py_False)
        return false;
    StoreView view;
    if (!view.read(store)) throw nb::python_error();
    if (view.count == 0) return false;
    std::int64_t gates = 0, noises = 0;
    for (std::int64_t r = 0; r < view.count; ++r) {     // about 1 ns a row, where the loop below takes 100
        const std::int32_t gate = view.rows[r].gate;
        gates += gate < kDetector;
        noises += gate == kN1 || gate == kN2;
    }
    if (noiseless && noises) return false;
    // The operands and the rows are held from here on, so that Python code below (a detector's text of an
    // unusual kind) and later appends leave them as they are.
    rows_ = Py_NewRef(store_slot(store, store_slots.rows));
    row_bytes_ = PyByteArray_GET_SIZE(rows_);
    params_ = PyList_GET_SIZE(view.params);
    if (PyObject_GetBuffer(store_slot(store, store_slots.qudits), &views_[0], PyBUF_SIMPLE) < 0
        || PyObject_GetBuffer(store_slot(store, store_slots.targets), &views_[1], PyBUF_SIMPLE) < 0)
        throw nb::python_error();
    static const std::int64_t none = 0;
    qudits = views_[0].len ? static_cast<const std::int64_t*>(views_[0].buf) : &none;
    targets = views_[1].len ? static_cast<const std::int64_t*>(views_[1].buf) : &none;

    // Whether the records that a detector reads are there, `seen` of them. `later` where the answer may run
    // Python code, which is only allowed after the gates.
    enum class Text { good, bad, later };
    std::int64_t last_slot = -1, last_need = 0;
    bool ran_python = false;
    const auto check_text = [&](const StoreRow& row, std::int64_t seen, bool python) SDIM_HOT {
        if (row.param <= -2) {
            const std::int64_t t = -2 - row.param;
            if (t >= view.term_blocks) return Text::bad;
            for (std::int64_t i = t ? view.term_ends[t - 1] : 0; i < view.term_ends[t]; ++i) {
                const std::int64_t record = view.terms[2 * i];
                if (record >= seen || record < -seen) return Text::bad;
            }
            return Text::good;
        }
        if (row.param < 0 || row.param >= PyList_GET_SIZE(view.params) || row.head < 0
            || row.head >= PyList_GET_SIZE(view.heads))
            return Text::bad;
        if (row.param == last_slot) {
            if (last_need > seen) return Text::bad;
            return Text::good;
        }
        PyObject* value = PyList_GET_ITEM(view.params, row.param);
        if (PyDict_CheckExact(value)) {
            if (!python) return Text::later;
            value = PyDict_GetItemWithError(value, key);
            if (value == nullptr) {
                if (PyErr_Occurred()) throw nb::python_error();
                return Text::bad;
            }
            if (!PyUnicode_CheckExact(value)) return Text::bad;
            dict_texts_.push_back({row.param, nullptr});
            dict_texts_.back().text = Py_NewRef(value);
        } else {
            PyObject* head = PyList_GET_ITEM(view.heads, row.head);
            PyObject* keys = PyTuple_CheckExact(head) && PyTuple_GET_SIZE(head) == 6 ? PyTuple_GET_ITEM(head, 4) : nullptr;
            if (keys == nullptr || !PyTuple_CheckExact(keys)) return Text::bad;
            const Py_ssize_t size = PyTuple_GET_SIZE(keys);
            Py_ssize_t k = 0;
            while (k < size && PyTuple_GET_ITEM(keys, k) != key) ++k;
            if (k == size) return Text::bad;
            if (PyTuple_CheckExact(value)) {
                if (PyTuple_GET_SIZE(value) != size) return Text::bad;
                value = PyTuple_GET_ITEM(value, k);
            } else if (size != 1) {
                return Text::bad;
            }
        }
        if (!PyUnicode_CheckExact(value)) return Text::bad;
        std::int64_t need = -1;
        if (PyUnicode_IS_COMPACT_ASCII(value))
            need = plain_records_needed(reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(value)),
                                        PyUnicode_GET_LENGTH(value));
        if (need < 0) {
            if (!python) return Text::later;
            nb::object held = nb::borrow(value);
            ran_python = true;
            nb::object asked = nb::steal(PyObject_CallOneArg(needed, held.ptr()));
            if (!asked.is_valid()) throw nb::python_error();
            if (!instruction_int64(asked.ptr(), need) || need < 0) return Text::bad;
        }
        if (need > seen) return Text::bad;
        last_slot = dict_texts_.empty() ? row.param : -1;
        last_need = need;
        return Text::good;
    };
    struct Waiting { std::int64_t row, seen; };
    std::vector<Waiting> texts;
    std::int64_t records = 0, start = 0;
    blocks.reserve(static_cast<std::size_t>(std::min<std::int64_t>(gates, 4096)));
    for (std::int64_t r = 0; r < view.count; ++r) {
        const StoreRow& row = view.rows[r];
        const std::int64_t end = row.end, at = start;
        if (end < at || row.gate < 0) return false;
        start = end;
        const bool on_qudits = row.kind & kHasQudits, on_targets = row.kind & kHasTargets;
        OpBlock block{Op::pauli, 0, 0, at, end};
        bool pair = false, skip = false;
        const std::int32_t down = static_cast<std::int32_t>(d - 1);
        switch (row.gate) {
            case kI: skip = true; break;
            case kX: block.a = 1; break;
            case kXInv: block.a = down; break;
            case kZ: block.b = 1; break;
            case kZInv: block.b = down; break;
            case kH: block.op = Op::h; break;
            case kHInv: block.op = Op::h_inv; break;
            case kP: block.op = Op::p; break;
            case kPInv: block.op = Op::p_inv; break;
            case kCnot: block.op = Op::cnot; pair = true; break;
            case kCnotInv: block.op = Op::cnot_inv; pair = true; break;
            case kCz: block.op = Op::cz; pair = true; break;
            case kCzInv: block.op = Op::cz_inv; pair = true; break;
            case kSwap: block.op = Op::swap; pair = true; break;
            case kM: block.op = Op::measure; break;
            case kMX: block.op = Op::measure_x; break;
            case kReset: block.op = Op::reset; break;
            case kN1: skip = true; break;
            case kN2: skip = pair = true; break;
            case kDetector:
            case kObservable:
            case kTick:
                if (on_qudits || on_targets) return false;
                if (row.gate == kTick || end == at) continue;
                if (const Text text = texts.empty() ? check_text(row, records, false) : Text::later; text != Text::good) {
                    if (text == Text::bad) return false;
                    texts.push_back({r, records});
                }
                continue;
            default: return false;
        }
        if (end == at) continue;
        if (!on_qudits || on_targets != pair || !in_range(qudits, at, end, n)) return false;
        if (pair) {
            if (!in_range(targets, at, end, n)) return false;
            bool same = false;
            for (std::int64_t i = at; i < end; ++i) same |= qudits[i] == targets[i];
            if (same) return false;
        }
        if (row.gate == kN1 || row.gate == kN2) noise = true;
        if (row.gate == kM || row.gate == kMX) records += end - at;
        if (row.gate == kM || row.gate == kMX || row.gate == kReset) measurements += end - at;
        if (skip) continue;
        // A call on one qudit after another, as a loop over add_gate makes them, is one block too.
        if (!blocks.empty()) {
            OpBlock& last = blocks.back();
            if (last.op == block.op && last.a == block.a && last.b == block.b && last.end == at) {
                last.end = end;
                continue;
            }
        }
        blocks.push_back(block);
    }
    count = start;

    for (const Waiting& text : texts) {
        if (ran_python) {
            // It may have appended to the store, which moves what the view points to.
            if (!view.read(store) || view.count * static_cast<std::int64_t>(sizeof(StoreRow)) != row_bytes_) {
                if (PyErr_Occurred()) throw nb::python_error();
                return false;
            }
            ran_python = false;
        }
        if (check_text(view.rows[text.row], text.seen, true) != Text::good) return false;
    }
    return true;
}

bool FlatOps::read(const CircuitCore& core) {
    static constexpr Op kOps[] = {Op::pauli, Op::pauli, Op::pauli, Op::pauli, Op::pauli, Op::h, Op::h_inv, Op::p, Op::p_inv,
                                  Op::cnot, Op::cnot_inv, Op::cz, Op::cz_inv, Op::swap, Op::measure, Op::measure_x, Op::reset};
    CoreRuns listed;
    if (!list_runs(core, CoreList::gates, core.totals().operations, listed)) return false;
    n = core.qudits(), d = core.dimension(), measurements = core.totals().records;
    std::int64_t size = 0;
    for (const CoreRun& run : listed.runs) {
        if (run.gate != kMeasureReset && (run.gate < 0 || run.gate > kCoreReset)) return false;
        size += run.gate == kMeasureReset ? 2 * run.count : run.count;
    }
    own_.resize(static_cast<std::size_t>(2 * size));
    std::int64_t *first = own_.data(), *second = first + size;
    qudits = first, targets = second;
    blocks.reserve(listed.runs.size());
    const std::int32_t down = static_cast<std::int32_t>(d - 1);
    for (const CoreRun& run : listed.runs) {
        const std::int32_t* const w = run.at;
        const std::int64_t start = count;
        if (run.gate == kMeasureReset) {
            for (std::int64_t i = 0; i < run.count; ++i, count += 2) {
                first[count] = first[count + 1] = w[i];
                blocks.push_back({Op::measure, 0, 0, count, count + 1});
                blocks.push_back({Op::reset, 0, 0, count + 1, count + 2});
            }
            continue;
        }
        count += run.count;
        if (run.gate >= kCoreCnot && run.gate <= kCoreSwap) {
            for (std::int64_t i = 0; i < run.count; ++i) first[start + i] = w[2 * i], second[start + i] = w[2 * i + 1];
        } else {
            std::copy_n(w, run.count, first + start);
        }
        if (run.gate == kI) continue;
        const std::int32_t a = run.gate == kX ? 1 : run.gate == kXInv ? down : 0, b = run.gate == kZ ? 1 : run.gate == kZInv ? down : 0;
        if (!blocks.empty()) {
            OpBlock& last = blocks.back();
            if (last.op == kOps[run.gate] && last.a == a && last.b == b && last.end == start) {
                last.end = count;
                continue;
            }
        }
        blocks.push_back({kOps[run.gate], a, b, start, count});
    }
    return true;
}

std::vector<std::int64_t> FlatOps::measured() const {
    std::vector<std::int64_t> out;
    out.reserve(static_cast<std::size_t>(measurements));
    for (const OpBlock& block : blocks)
        if (block.op == Op::measure || block.op == Op::measure_x || block.op == Op::reset)
            out.insert(out.end(), qudits + block.start, qudits + block.end);
    return out;
}

}  // namespace sdim_native
