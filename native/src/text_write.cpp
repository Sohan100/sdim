// Native writers for the text forms of a detector error model and of a Stim circuit.
//
// sdim.dem.DetectorErrorModel.__str__ and sdim.stim_io.to_stim call these, and keep their Python
// loops for everything else. Both writers give the same text as those loops, and return None for any
// input they are not certain of (another type, a value out of range, an expression of another form),
// so the Python loop then runs and raises or writes what it always did. They hold the GIL, since
// they read Python objects.
#include <nanobind/nanobind.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "model_store.hpp"
#include "text_write.hpp"

namespace nb = nanobind;

namespace sdim_native {
namespace {

// repr(value) of a Python float.
bool append_repr(std::string& out, double value) {
    char* text = PyOS_double_to_string(value, 'r', 0, Py_DTSF_ADD_DOT_0, nullptr);
    if (!text) {
        PyErr_Clear();
        return false;
    }
    out += text;
    PyMem_Free(text);
    return true;
}

void append_int(std::string& out, long long value) {
    char buffer[24];
    char* end = buffer + sizeof(buffer);
    char* p = end;
    unsigned long long v = value < 0 ? 0ULL - static_cast<unsigned long long>(value)
                                     : static_cast<unsigned long long>(value);
    do {
        *--p = static_cast<char>('0' + v % 10);
        v /= 10;
    } while (v);
    if (value < 0) *--p = '-';
    out.append(p, static_cast<std::size_t>(end - p));
}

// An exact Python int that fits int64.
bool exact_int(PyObject* object, long long& value) {
    if (!object || !PyLong_CheckExact(object)) return false;
    int overflow = 0;
    value = PyLong_AsLongLongAndOverflow(object, &overflow);
    return !overflow;
}

// An exact Python str as UTF-8 (False for surrogates, which UTF-8 cannot hold).
bool exact_str(PyObject* object, const char*& data, Py_ssize_t& size) {
    if (!object || !PyUnicode_CheckExact(object)) return false;
    data = PyUnicode_AsUTF8AndSize(object, &size);
    if (!data) {
        PyErr_Clear();
        return false;
    }
    return true;
}

// Whether str.splitlines would split this UTF-8 text.
bool has_line_break(const char* data, Py_ssize_t size) {
    const auto* s = reinterpret_cast<const unsigned char*>(data);
    for (Py_ssize_t i = 0; i < size; ++i) {
        const unsigned char c = s[i];
        if (c == '\n' || c == '\r' || c == 0x0B || c == 0x0C || c == 0x1C || c == 0x1D || c == 0x1E)
            return true;
        if (c == 0xC2 && i + 1 < size && s[i + 1] == 0x85) return true;
        if (c == 0xE2 && i + 2 < size && s[i + 1] == 0x80 && (s[i + 2] == 0xA8 || s[i + 2] == 0xA9))
            return true;
    }
    return false;
}

nb::object to_str(const std::string& text) {
    PyObject* out = PyUnicode_DecodeUTF8(text.data(), static_cast<Py_ssize_t>(text.size()), nullptr);
    if (!out) throw nb::python_error();
    return nb::steal(out);
}

struct Names {
    PyObject *probability, *generators, *source, *table;
    Names()
        : probability(PyUnicode_InternFromString("probability")),
          generators(PyUnicode_InternFromString("generators")),
          source(PyUnicode_InternFromString("source")),
          table(PyUnicode_InternFromString("table")) {}
    ~Names() {
        Py_XDECREF(probability);
        Py_XDECREF(generators);
        Py_XDECREF(source);
        Py_XDECREF(table);
    }
};

// The ERROR lines of DetectorErrorModel.__str__, each ending in "\n".
nb::object dem_text(nb::handle mechanisms, int64_t num_detectors, nb::handle table_names, nb::handle cls) {
    PyObject* list = mechanisms.ptr();
    if (!PyList_CheckExact(list) || !PyDict_CheckExact(table_names.ptr()) || num_detectors < 0) return nb::none();
    const Names names;
    std::string out;
    std::vector<std::pair<long long, long long>> items;
    const Py_ssize_t count = PyList_GET_SIZE(list);
    out.reserve(static_cast<std::size_t>(count) * 64);
    for (Py_ssize_t index = 0; index < PyList_GET_SIZE(list); ++index) {
        nb::object mechanism = nb::borrow(PyList_GET_ITEM(list, index));
        if (reinterpret_cast<PyObject*>(Py_TYPE(mechanism.ptr())) != cls.ptr()) return nb::none();
        nb::object generators = nb::steal(PyObject_GetAttr(mechanism.ptr(), names.generators));
        nb::object source = nb::steal(PyObject_GetAttr(mechanism.ptr(), names.source));
        nb::object table = nb::steal(PyObject_GetAttr(mechanism.ptr(), names.table));
        if (!generators.is_valid() || !source.is_valid() || !table.is_valid()) {
            PyErr_Clear();
            return nb::none();
        }
        if (!PyList_CheckExact(generators.ptr())) return nb::none();
        const bool has_table = !table.is_none();
        if (has_table) {
            nb::object key = nb::steal(PyLong_FromVoidPtr(table.ptr()));
            if (!key.is_valid()) throw nb::python_error();
            PyObject* name = PyDict_GetItemWithError(table_names.ptr(), key.ptr());
            const char* data;
            Py_ssize_t size;
            if (!name) {
                PyErr_Clear();
                return nb::none();
            }
            if (!exact_str(name, data, size)) return nb::none();
            out += "ERROR[";
            out.append(data, static_cast<std::size_t>(size));
            out += "] ";
        } else {
            nb::object probability = nb::steal(PyObject_GetAttr(mechanism.ptr(), names.probability));
            if (!probability.is_valid()) {
                PyErr_Clear();
                return nb::none();
            }
            if (!PyFloat_CheckExact(probability.ptr())) return nb::none();
            out += "ERROR(";
            if (!append_repr(out, PyFloat_AS_DOUBLE(probability.ptr()))) return nb::none();
            out += ") ";
        }
        for (Py_ssize_t g = 0; g < PyList_GET_SIZE(generators.ptr()); ++g) {
            if (g) out += " | ";
            PyObject* generator = PyList_GET_ITEM(generators.ptr(), g);
            if (!PyDict_CheckExact(generator)) return nb::none();
            items.clear();
            PyObject *key, *value;
            Py_ssize_t position = 0;
            while (PyDict_Next(generator, &position, &key, &value)) {
                long long t, v;
                if (!exact_int(key, t) || !exact_int(value, v)) return nb::none();
                items.emplace_back(t, v);
            }
            std::sort(items.begin(), items.end());
            bool first = true;
            for (const auto& [t, v] : items) {
                if (!first) out += ' ';
                first = false;
                if (t < num_detectors) {
                    out += 'D';
                    append_int(out, t);
                } else {
                    out += 'L';
                    append_int(out, t - num_detectors);
                }
                out += '=';
                append_int(out, v);
            }
            if (items.empty() && has_table) out += '0';
        }
        const int truth = PyObject_IsTrue(source.ptr());
        if (truth < 0) {
            PyErr_Clear();
            return nb::none();
        }
        if (truth) {
            const char* data;
            Py_ssize_t size;
            if (!exact_str(source.ptr(), data, size) || has_line_break(data, size)) return nb::none();
            out += " # ";
            out.append(data, static_cast<std::size_t>(size));
        }
        out += '\n';
    }
    return to_str(out);
}

// dem_text of the arrays of a sdim._model_store.ModelStore, whose sources hold no line break.
nb::object dem_text_columns(ConstDoubleVector probability, ConstInt64Vector first_in, ConstInt64Vector offset_in,
                            ConstInt64Vector target_in, ConstInt64Vector value_in, int64_t num_detectors,
                            ConstInt64Vector source_first, nb::handle source_rows, nb::handle names,
                            std::optional<ConstInt64Vector> pick_first, std::optional<ConstInt64Vector> pick) {
    const std::size_t m = probability.shape(0);
    const I64Span first{first_in.data(), first_in.shape(0)}, offset{offset_in.data(), offset_in.shape(0)};
    const int64_t *target = target_in.data(), *value = value_in.data();
    if (offset.n == 0 || value_in.shape(0) != target_in.shape(0) || !splits(first, m, offset.n - 1) ||
        !splits(offset, offset.n - 1, target_in.shape(0)))
        throw nb::value_error("the columns of the model do not fit together");
    const SourceTexts sources(m, source_first, source_rows, names, pick_first, pick);
    std::string out;
    out.reserve(m * 64);
    // The texts of the last few distinct probabilities: a model repeats a handful over its lines.
    std::vector<std::pair<uint64_t, std::string>> written;
    std::size_t next = 0;
    std::vector<std::pair<int64_t, int64_t>> items;
    auto put = [&](int64_t t, int64_t v) {
        char text[48];
        char* at = text;
        *at++ = t < num_detectors ? 'D' : 'L';
        write_int(at, t < num_detectors ? t : t - num_detectors);
        *at++ = '=';
        write_int(at, v);
        out.append(text, static_cast<std::size_t>(at - text));
    };
    for (std::size_t i = 0; i < m; ++i) {
        uint64_t bits;
        std::memcpy(&bits, probability.data() + i, sizeof bits);
        std::size_t k = 0;
        while (k < written.size() && written[k].first != bits) ++k;
        if (k == written.size()) {
            std::string text = "ERROR(";
            if (!append_repr(text, probability.data()[i])) return nb::none();
            text += ") ";
            if (written.size() < 16) {
                written.emplace_back(bits, std::move(text));
            } else {
                k = next;
                next = (next + 1) % written.size();
                written[k] = {bits, std::move(text)};
            }
        }
        out += written[k].second;
        for (int64_t g = first.p[i]; g < first.p[i + 1]; ++g) {
            if (g != first.p[i]) out += " | ";
            const int64_t lo = offset.p[g], hi = offset.p[g + 1];
            if (std::is_sorted(target + lo, target + hi)) {
                for (int64_t e = lo; e < hi; ++e) {
                    if (e != lo) out += ' ';
                    put(target[e], value[e]);
                }
                continue;
            }
            items.clear();
            for (int64_t e = lo; e < hi; ++e) items.emplace_back(target[e], value[e]);
            std::sort(items.begin(), items.end());
            for (std::size_t e = 0; e < items.size(); ++e) {
                if (e != 0) out += ' ';
                put(items[e].first, items[e].second);
            }
        }
        // An empty source has no comment.
        const std::size_t before = out.size();
        out += " # ";
        sources.append(out, i);
        if (out.size() == before + 3) out.resize(before);
        out += '\n';
    }
    return to_str(out);
}

// ------------------------------------------------------------------ Stim circuit text

// An expression as from_stim writes it, "0" or a sum of [c*]rec[k]: the records it reads, with
// their coefficients mod 2, into `records` (absolute indices, sorted, odd ones only). False for any
// other text, so that the Python route decides it.
bool parse_expression(const char* s, Py_ssize_t size, long long seen, std::vector<long long>& records) {
    records.clear();
    if (size == 1 && s[0] == '0') return true;
    Py_ssize_t i = 0;
    auto spaces = [&] {
        while (i < size && s[i] == ' ') ++i;
    };
    auto digits = [&](long long& value) {
        const Py_ssize_t start = i;
        value = 0;
        while (i < size && s[i] >= '0' && s[i] <= '9') {
            if (i - start >= 15) return false;
            value = value * 10 + (s[i] - '0');
            ++i;
        }
        return i > start;
    };
    // The compiled form of a longer sum can be refused for its depth, which the Python route says.
    for (int term = 0; term < 500; ++term) {
        long long coefficient = 1;
        if (i < size && s[i] >= '0' && s[i] <= '9') {
            const Py_ssize_t start = i;
            if (!digits(coefficient) || (s[start] == '0' && i - start > 1)) return false;
            spaces();
            if (i >= size || s[i] != '*') return false;
            ++i;
            spaces();
        }
        if (i + 4 > size || std::memcmp(s + i, "rec[", 4) != 0) return false;
        i += 4;
        spaces();
        bool negative = false;
        if (i < size && (s[i] == '-' || s[i] == '+')) {
            negative = s[i] == '-';
            ++i;
            spaces();
        }
        long long k;
        if (!digits(k)) return false;
        if (negative) k = -k;
        spaces();
        if (i >= size || s[i] != ']') return false;
        ++i;
        if (k < -seen || k >= seen) return false;
        if (coefficient % 2) records.push_back(k < 0 ? seen + k : k);
        if (i == size) {
            std::sort(records.begin(), records.end());
            std::size_t kept = 0;
            for (std::size_t j = 0; j < records.size();) {
                std::size_t end = j;
                while (end < records.size() && records[end] == records[j]) ++end;
                if ((end - j) % 2) records[kept++] = records[j];
                j = end;
            }
            records.resize(kept);
            return true;
        }
        spaces();
        if (i >= size || s[i] != '+') return false;
        ++i;
        spaces();
    }
    return false;
}

// _coords_text of one coordinate: integral values without a decimal point, the others by repr.
bool append_coordinate(std::string& out, PyObject* x) {
    double value;
    if (PyFloat_CheckExact(x)) {
        value = PyFloat_AS_DOUBLE(x);
    } else {
        long long whole;
        if (!exact_int(x, whole) || whole > (1LL << 52) || whole < -(1LL << 52)) return false;
        value = static_cast<double>(whole);
    }
    if (std::isfinite(value) && std::floor(value) == value) {
        if (std::fabs(value) >= 9.2e18) return false;
        append_int(out, static_cast<long long>(value));
        return true;
    }
    return append_repr(out, value);
}

// The kinds of instruction, in the order of the names sdim.stim_io passes.
enum Kind { SKIP, TICK, DETECTOR, OBSERVABLE, ONE, TWO, CCZ, PRODUCT, OUTPUT, DECISION, FEEDBACK, N1, N2 };

struct Fields {
    PyObject *name, *gate_id, *qudit_index, *target_index, *params;
    Fields()
        : name(PyUnicode_InternFromString("name")),
          gate_id(PyUnicode_InternFromString("gate_id")),
          qudit_index(PyUnicode_InternFromString("qudit_index")),
          target_index(PyUnicode_InternFromString("target_index")),
          params(PyUnicode_InternFromString("params")) {}
    ~Fields() {
        Py_XDECREF(name);
        Py_XDECREF(gate_id);
        Py_XDECREF(qudit_index);
        Py_XDECREF(target_index);
        Py_XDECREF(params);
    }
};

// params[key], or nullptr when it is missing. A lookup that raises is missing too.
PyObject* get(PyObject* dict, const char* key) {
    PyObject* value = PyDict_GetItemString(dict, key);
    return value;
}

// A float or int parameter as float(x) gives it.
bool number(PyObject* object, double& value) {
    if (PyFloat_CheckExact(object)) {
        value = PyFloat_AS_DOUBLE(object);
        return true;
    }
    long long whole;
    if (!exact_int(object, whole) || whole > (1LL << 52) || whole < -(1LL << 52)) return false;
    value = static_cast<double>(whole);
    return true;
}

// The body of to_stim: the lines after QUBIT_COORDS, each ending in "\n". `gates` maps a name to
// (kind, gate id, text). `coords` is a list of per-detector coordinate tuples (or None). Tables of
// pauli_probs are appended to `tables` as (table, qudits) for the caller to check as _build_ir does.
nb::object stim_text(nb::handle operations, int64_t num_qudits, nb::handle gates, nb::handle coords,
                     nb::handle tables) {
    PyObject* list = operations.ptr();
    if (!PyList_CheckExact(list) || !PyDict_CheckExact(gates.ptr()) || !PyList_CheckExact(tables.ptr()) ||
        num_qudits <= 0 || (!coords.is_none() && !PyList_CheckExact(coords.ptr())))
        return nb::none();
    const Fields fields;
    std::string out;
    out.reserve(static_cast<std::size_t>(PyList_GET_SIZE(list)) * 16);
    long long seen = 0;
    Py_ssize_t detector = 0;
    std::vector<std::vector<long long>> observables;
    std::vector<long long> records;
    std::vector<PyObject*> checked;

    for (Py_ssize_t index = 0; index < PyList_GET_SIZE(list); ++index) {
        nb::object op = nb::borrow(PyList_GET_ITEM(list, index));
        nb::object name = nb::steal(PyObject_GetAttr(op.ptr(), fields.name));
        nb::object gate_id = nb::steal(PyObject_GetAttr(op.ptr(), fields.gate_id));
        nb::object qudit = nb::steal(PyObject_GetAttr(op.ptr(), fields.qudit_index));
        nb::object target = nb::steal(PyObject_GetAttr(op.ptr(), fields.target_index));
        nb::object params = nb::steal(PyObject_GetAttr(op.ptr(), fields.params));
        if (!name.is_valid() || !gate_id.is_valid() || !qudit.is_valid() || !target.is_valid() ||
            !params.is_valid()) {
            PyErr_Clear();
            return nb::none();
        }
        if (!PyUnicode_CheckExact(name.ptr())) return nb::none();
        PyObject* gate = PyDict_GetItemWithError(gates.ptr(), name.ptr());
        if (!gate || !PyTuple_CheckExact(gate) || PyTuple_GET_SIZE(gate) != 3) {
            PyErr_Clear();
            return nb::none();
        }
        long long kind, expected, id;
        if (!exact_int(PyTuple_GET_ITEM(gate, 0), kind) || !exact_int(PyTuple_GET_ITEM(gate, 1), expected) ||
            !exact_int(gate_id.ptr(), id) || id != expected)
            return nb::none();
        const char* text;
        Py_ssize_t text_size;
        if (!exact_str(PyTuple_GET_ITEM(gate, 2), text, text_size)) return nb::none();

        long long q = 0, t = 0;
        const bool has_q = !qudit.is_none(), has_t = !target.is_none();
        if (has_q && !exact_int(qudit.ptr(), q)) return nb::none();
        if (has_t && !exact_int(target.ptr(), t)) return nb::none();
        if (has_q && q < 0) q += num_qudits;
        if (has_t && t < 0) t += num_qudits;
        const bool one = kind == ONE || kind == FEEDBACK || kind == N1;
        const bool two = kind == TWO || kind == N2;
        if ((one && !has_q) || (two && (!has_q || !has_t))) return nb::none();
        const bool needs_params = kind == DETECTOR || kind == OBSERVABLE || kind == CCZ || kind == PRODUCT ||
                                  kind == OUTPUT || kind == DECISION || kind == FEEDBACK || kind == N1 || kind == N2;
        if (needs_params && !PyDict_CheckExact(params.ptr())) return nb::none();

        switch (kind) {
        case SKIP:
            break;
        case TICK:
            out += "TICK\n";
            break;
        case DETECTOR:
        case OBSERVABLE: {
            PyObject* expression = get(params.ptr(), "expr");
            const char* data;
            Py_ssize_t size;
            if (!expression || !exact_str(expression, data, size) ||
                !parse_expression(data, size, seen, records))
                return nb::none();
            if (kind == OBSERVABLE) {
                observables.push_back(records);
                break;
            }
            out += "DETECTOR";
            if (!coords.is_none() && detector < PyList_GET_SIZE(coords.ptr())) {
                PyObject* place = PyList_GET_ITEM(coords.ptr(), detector);
                const bool tuple = PyTuple_CheckExact(place);
                if (!tuple && !PyList_CheckExact(place)) return nb::none();
                const Py_ssize_t n = tuple ? PyTuple_GET_SIZE(place) : PyList_GET_SIZE(place);
                if (n) {
                    out += '(';
                    for (Py_ssize_t i = 0; i < n; ++i) {
                        if (i) out += ", ";
                        PyObject* x = tuple ? PyTuple_GET_ITEM(place, i) : PyList_GET_ITEM(place, i);
                        if (!append_coordinate(out, x)) return nb::none();
                    }
                    out += ')';
                }
            }
            ++detector;
            for (const long long k : records) {
                out += " rec[";
                append_int(out, k - seen);
                out += ']';
            }
            out += '\n';
            break;
        }
        case ONE:
        case TWO: {
            out.append(text, static_cast<std::size_t>(text_size));
            out += ' ';
            // "None" for a missing index, as an f-string writes it.
            if (has_q) append_int(out, q);
            else out += "None";
            if (kind == TWO) {
                out += ' ';
                append_int(out, t);
            }
            out += '\n';
            if (id == 14 || id == 15) ++seen;
            break;
        }
        case CCZ:
        case OUTPUT: {
            PyObject* qudits = get(params.ptr(), "qudits");
            if (!qudits || (!PyTuple_CheckExact(qudits) && !PyList_CheckExact(qudits))) return nb::none();
            const bool tuple = PyTuple_CheckExact(qudits);
            const Py_ssize_t n = tuple ? PyTuple_GET_SIZE(qudits) : PyList_GET_SIZE(qudits);
            if (kind == CCZ) {
                out += "CCZ ";
            } else {
                PyObject* register_name = get(params.ptr(), "name");
                const char* data;
                Py_ssize_t size;
                if (!register_name || !exact_str(register_name, data, size)) return nb::none();
                out += "OUTPUT_QUBITS ";
                out.append(data, static_cast<std::size_t>(size));
                out += ' ';
            }
            for (Py_ssize_t i = 0; i < n; ++i) {
                long long x;
                if (!exact_int(tuple ? PyTuple_GET_ITEM(qudits, i) : PyList_GET_ITEM(qudits, i), x))
                    return nb::none();
                x %= num_qudits;
                if (x < 0) x += num_qudits;
                if (i) out += ' ';
                append_int(out, x);
            }
            out += '\n';
            break;
        }
        case PRODUCT: {
            PyObject* pauli = get(params.ptr(), "pauli");
            const char* data;
            Py_ssize_t size;
            if (!pauli || !exact_str(pauli, data, size)) return nb::none();
            out.append(text, static_cast<std::size_t>(text_size));
            out += ' ';
            out.append(data, static_cast<std::size_t>(size));
            out += '\n';
            break;
        }
        case DECISION: {
            PyObject *rec = get(params.ptr(), "rec"), *which = get(params.ptr(), "index");
            long long k, n;
            if (!rec || !which || !exact_int(rec, k) || !exact_int(which, n)) return nb::none();
            out += "DECISION(";
            append_int(out, n);
            out += ") rec[";
            append_int(out, k < 0 ? k : k - seen);
            out += "]\n";
            break;
        }
        case FEEDBACK: {
            PyObject *rec = get(params.ptr(), "rec"), *pauli = get(params.ptr(), "pauli");
            long long k;
            const char* data;
            Py_ssize_t size;
            if (!rec || !pauli || !exact_int(rec, k) || !exact_str(pauli, data, size)) return nb::none();
            const std::string_view letter(data, static_cast<std::size_t>(size));
            if (letter == "X" || letter == "X_INV") out += "CX";
            else if (letter == "Z" || letter == "Z_INV") out += "CZ";
            else if (letter == "Y") out += "CY";
            else return nb::none();
            out += " rec[";
            append_int(out, k < 0 ? k : k - seen);
            out += "] ";
            append_int(out, q);
            out += '\n';
            break;
        }
        case N1:
        case N2: {
            PyObject* table = get(params.ptr(), "pauli_probs");
            if (table == Py_None) table = nullptr;
            const int width = kind == N1 ? 1 : 2;
            double sums[16] = {0.0};
            if (table) {
                if (!PyDict_CheckExact(table)) return nb::none();
                if (std::find(checked.begin(), checked.end(), table) == checked.end()) {
                    checked.push_back(table);
                    nb::object entry = nb::make_tuple(nb::borrow(table), width);
                    if (PyList_Append(tables.ptr(), entry.ptr())) throw nb::python_error();
                }
                PyObject *key, *value;
                Py_ssize_t position = 0;
                while (PyDict_Next(table, &position, &key, &value)) {
                    if (!PyFloat_CheckExact(value) || !PyTuple_CheckExact(key) ||
                        PyTuple_GET_SIZE(key) != 2 * width)
                        return nb::none();
                    int bits[4] = {0, 0, 0, 0};
                    for (int i = 0; i < 2 * width; ++i) {
                        PyObject* part = PyTuple_GET_ITEM(key, i);
                        long long x;
                        if (exact_int(part, x)) bits[i] = x != 0;
                        else if (PyUnicode_CheckExact(part)) bits[i] = PyUnicode_GET_LENGTH(part) != 0;
                        else return nb::none();
                    }
                    // I, X, Y, Z for the bits (x, z): (0, 0), (1, 0), (1, 1), (0, 1).
                    const int first = bits[0] ? (bits[1] ? 2 : 1) : (bits[1] ? 3 : 0);
                    const int second = bits[2] ? (bits[3] ? 2 : 1) : (bits[3] ? 3 : 0);
                    const int slot = width == 1 ? first : 4 * first + second;
                    if (slot) sums[slot] += PyFloat_AS_DOUBLE(value);
                }
                out += width == 1 ? "PAULI_CHANNEL_1(" : "PAULI_CHANNEL_2(";
                for (int slot = 1; slot < (width == 1 ? 4 : 16); ++slot) {
                    if (slot > 1) out += ", ";
                    if (!append_repr(out, sums[slot])) return nb::none();
                }
                out += ") ";
            } else if (width == 1) {
                // _build_ir reads noise_channel, then channel, and needs prob.
                PyObject* channel = get(params.ptr(), "noise_channel");
                if (!channel) channel = get(params.ptr(), "channel");
                const char* data = "d";
                Py_ssize_t size = 1;
                if (channel && !exact_str(channel, data, size)) return nb::none();
                PyObject* prob = get(params.ptr(), "prob");
                double p;
                if (size != 1 || !prob || !number(prob, p)) return nb::none();
                if (data[0] == 'd') out += "DEPOLARIZE1(";
                else if (data[0] == 'f') out += "X_ERROR(";
                else if (data[0] == 'p') out += "Z_ERROR(";
                else return nb::none();
                if (!append_repr(out, p)) return nb::none();
                out += ") ";
            } else {
                if (PyObject* distribution = get(params.ptr(), "prob_dist"); distribution && distribution != Py_None)
                    return nb::none();
                PyObject* prob = get(params.ptr(), "prob");
                double p = 0.01;
                if (prob && !number(prob, p)) return nb::none();
                out += "DEPOLARIZE2(";
                if (!append_repr(out, p)) return nb::none();
                out += ") ";
            }
            append_int(out, q);
            if (width == 2) {
                out += ' ';
                append_int(out, t);
            }
            out += '\n';
            break;
        }
        default:
            return nb::none();
        }
    }
    for (std::size_t k = 0; k < observables.size(); ++k) {
        out += "OBSERVABLE_INCLUDE(";
        append_int(out, static_cast<long long>(k));
        out += ')';
        for (const long long record : observables[k]) {
            out += " rec[";
            append_int(out, record - seen);
            out += ']';
        }
        out += '\n';
    }
    return to_str(out);
}

}  // namespace

void bind_text_write(nb::module_& m) {
    m.def("dem_text", &dem_text);
    m.def("dem_text_columns", &dem_text_columns, nb::arg("probability").noconvert(), nb::arg("first").noconvert(),
          nb::arg("offset").noconvert(), nb::arg("target").noconvert(), nb::arg("coefficient").noconvert(),
          nb::arg("num_detectors"), nb::arg("source_first").noconvert(), nb::arg("source_rows"),
          nb::arg("names").none(), nb::arg("pick_first").noconvert().none(), nb::arg("pick").noconvert().none());
    m.def("stim_text", &stim_text);
}

}  // namespace sdim_native
