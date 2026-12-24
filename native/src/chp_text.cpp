// The loops of sdim.circuit_io's write_circuit and read_circuit over the lines of a .chp file.
//
// The writer goes over the rows of a circuit's store, without making its instructions; the parameters of a
// row are formatted by Python. The reader splits the lines that are plain enough to need no judgement.
// Every other line, every parameter value, every check and every error message stay in Python.
#include "chp_text.hpp"
#include "circuit_store.hpp"

#include <nanobind/nanobind.h>

#include <charconv>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace nb = nanobind;

namespace sdim_native {
namespace {

nb::object take(PyObject* object) {
    if (object == nullptr) throw nb::python_error();
    return nb::steal(object);
}

nb::object text_of(std::string_view s) {
    return take(PyUnicode_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size())));
}

void append_int(std::string& out, std::int64_t value) {
    char digits[24];
    const auto end = std::to_chars(digits, digits + sizeof(digits), value).ptr;
    out.append(digits, end);
}

// The gate lines of a store, as write_circuit writes them, or None when one of them takes the general
// loop: a loop row, or a gate whose line is made from its parameters. suffix(row) gives the parameters
// of a row as the text after its qudits.
nb::object write_chp(nb::handle store, nb::handle suffix) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    std::string out;
    std::string name;
    std::int32_t named = -1;
    for (std::int64_t b = 0; b < view.count; ++b) {
        const StoreRow row = view.rows[b];
        if (row.gate < 0 || (row.kind & kOddRow) || row.head < 0 || row.head >= PyList_GET_SIZE(view.heads))
            return nb::none();
        if (row.head != named) {
            PyObject* head = PyList_GET_ITEM(view.heads, row.head);     // (.., .., gate table's name, gate name, ..)
            // _magic_gate_words makes the lines of these gates.
            for (const char* special : {"CCZ", "TPP", "TPP_INV", "SPP", "SPP_INV", "FEEDBACK", "OUTPUT_QUBITS",
                                        "DECISION", "PAULI_EXPECTATION"})
                if (PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(head, 2), special) == 0) return nb::none();
            nb::object upper = take(PyObject_CallMethod(PyTuple_GET_ITEM(head, 3), "upper", nullptr));
            Py_ssize_t size = 0;
            const char* data = PyUnicode_AsUTF8AndSize(upper.ptr(), &size);
            if (data == nullptr) throw nb::python_error();
            name.assign(data, static_cast<std::size_t>(size));
            named = row.head;
        }
        const std::int64_t from = view.start(b);
        nb::object params;
        std::string_view tail;
        if (row.param != kNoParams) {
            params = take(PyObject_CallFunction(suffix.ptr(), "L", static_cast<long long>(b)));
            Py_ssize_t size = 0;
            const char* data = PyUnicode_AsUTF8AndSize(params.ptr(), &size);
            if (data == nullptr) {
                PyErr_Clear();
                return nb::none();
            }
            tail = {data, static_cast<std::size_t>(size)};
            // Python code ran: read the store again.
            if (!view.read(store.ptr())) throw nb::python_error();
            if (b >= view.count) throw nb::value_error("the store changed");
        }
        for (std::int64_t i = from; i < row.end; ++i) {
            out += name;
            if (row.kind & kHasTargets) {
                out += ' ';
                if (row.kind & kHasQudits) append_int(out, view.qudits.at(i));
                else out += "None";
                out += ' ';
                append_int(out, view.targets.at(i));
            } else if (row.kind & kHasQudits) {
                out += ' ';
                append_int(out, view.qudits.at(i));
            }
            out += tail;
            out += '\n';
        }
    }
    return text_of(out);
}

// ------------------------------------------------------------------ reading

bool is_blank(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

// A character of a word of sdim.circuit_io._TOKEN: [^\s"'\\=].
bool is_word(char c) { return !is_blank(c) && c != '"' && c != '\'' && c != '\\' && c != '='; }

struct Token {
    std::string_view word, value;
    bool has_value = false, quoted = false, escaped = false;
};

// The token at i as _TOKEN matches it, or false.
bool token_at(std::string_view line, std::size_t& i, Token& t) {
    const std::size_t n = line.size();
    const std::size_t start = i;
    while (i < n && is_word(line[i])) ++i;
    if (i == start) return false;
    t = Token{};
    t.word = line.substr(start, i - start);
    if (i < n && line[i] == '=') {
        t.has_value = true;
        ++i;
        if (i < n && line[i] == '"') {
            const std::size_t from = ++i;
            while (i < n && line[i] != '"') {
                if (line[i] == '\\') {
                    if (i + 1 >= n || line[i + 1] == '\n') return false;
                    t.escaped = true;
                    ++i;
                }
                ++i;
            }
            if (i >= n) return false;
            t.quoted = true;
            t.value = line.substr(from, i - from);
            ++i;
        } else {
            const std::size_t from = i;
            while (i < n && !is_blank(line[i]) && line[i] != '"' && line[i] != '\'' && line[i] != '\\') ++i;
            t.value = line.substr(from, i - from);
        }
    }
    return i == n || is_blank(line[i]);
}

// A qudit index: -?[0-9]{1,18}.
bool index_of(std::string_view word, std::int64_t& value) {
    const std::size_t sign = !word.empty() && word[0] == '-';
    if (word.size() <= sign || word.size() - sign > 18) return false;
    std::int64_t v = 0;
    for (std::size_t i = sign; i < word.size(); ++i) {
        if (word[i] < '0' || word[i] > '9') return false;
        v = v * 10 + (word[i] - '0');
    }
    value = sign ? -v : v;
    return true;
}

nb::object token_value(const Token& t) {
    if (!t.escaped) return text_of(t.value);
    // As re.sub(r'\\(["\\])', r"\1", ...): only a quote and a backslash lose their backslash.
    std::string out;
    out.reserve(t.value.size());
    for (std::size_t i = 0; i < t.value.size(); ++i) {
        if (t.value[i] == '\\' && i + 1 < t.value.size() && (t.value[i + 1] == '"' || t.value[i + 1] == '\\')) ++i;
        out += t.value[i];
    }
    return text_of(out);
}

// (gate name, qudit indices, tokens or None, the stripped line) of a line that read_circuit's loop reads
// without an error up to its parameters, or None for a line that the loop is to read itself. tokens is
// what _line_params takes: a first entry it passes over, then (key, value, quoted) of each parameter.
nb::object read_line(nb::handle text) {
    Py_ssize_t size = 0;
    const char* data = PyUnicode_AsUTF8AndSize(text.ptr(), &size);
    if (data == nullptr) {
        PyErr_Clear();
        return nb::none();
    }
    const std::string_view line(data, static_cast<std::size_t>(size));
    // str.split and str.isspace know more spaces than these, all outside this range.
    for (char c : line)
        if (static_cast<unsigned char>(c) >= 0x80 || (c >= 0x1c && c <= 0x1f)) return nb::none();
    std::size_t i = 0;
    const std::size_t n = line.size();
    std::string gate;
    nb::object qudits = take(PyList_New(0));
    nb::object tokens;
    bool first = true;
    while (true) {
        while (i < n && is_blank(line[i])) ++i;
        if (i == n || line[i] == '#') break;
        Token t;
        if (!token_at(line, i, t)) return nb::none();
        if (first) {
            gate.assign(t.word);
            for (char& c : gate)
                if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
            for (const char* other : {"OUTPUT_QUBITS", "DECISION", "D", "TPP", "TPP_INV", "TPP_DAG", "SPP", "SPP_INV",
                                      "SPP_DAG"})
                if (gate == other) return nb::none();
            first = false;
            continue;
        }
        if (!t.has_value) {
            std::int64_t index = 0;
            if (!index_of(t.word, index) || PyList_GET_SIZE(qudits.ptr()) == 2) return nb::none();
            nb::object value = take(PyLong_FromLongLong(index));
            if (PyList_Append(qudits.ptr(), value.ptr()) < 0) throw nb::python_error();
            continue;
        }
        if (!tokens.is_valid()) {
            tokens = take(PyList_New(0));
            if (PyList_Append(tokens.ptr(), Py_None) < 0) throw nb::python_error();
        }
        nb::object word = text_of(t.word), value = token_value(t);
        nb::object entry = take(PyTuple_Pack(3, word.ptr(), value.ptr(), t.quoted ? Py_True : Py_False));
        if (PyList_Append(tokens.ptr(), entry.ptr()) < 0) throw nb::python_error();
    }
    if (first) return nb::none();
    std::size_t from = 0, to = n;
    while (from < to && is_blank(line[from])) ++from;
    while (to > from && is_blank(line[to - 1])) --to;
    nb::object name = text_of(gate), stripped = text_of(line.substr(from, to - from));
    return take(PyTuple_Pack(4, name.ptr(), qudits.ptr(), tokens.is_valid() ? tokens.ptr() : Py_None, stripped.ptr()));
}

nb::object read_chp_lines(nb::handle lines) {
    if (!PyList_CheckExact(lines.ptr())) throw nb::type_error("read_chp_lines needs a list");
    nb::object out = take(PyList_New(0));
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(lines.ptr()); ++i) {
        nb::object made = read_line(PyList_GET_ITEM(lines.ptr(), i));
        if (PyList_Append(out.ptr(), made.ptr()) < 0) throw nb::python_error();
    }
    return out;
}

}  // namespace

void bind_chp_text(nb::module_& m) {
    m.def("write_chp", &write_chp);
    m.def("read_chp_lines", &read_chp_lines);
}

}  // namespace sdim_native
