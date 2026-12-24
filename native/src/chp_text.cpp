// The loops of sdim.circuit_io's write_circuit and read_circuit over the lines of a .chp file.
//
// The writer goes over the rows of a circuit's store, without making its instructions, and once over the body of
// a loop. Python makes the lines of the gates that are written in another way than the rest, and formats the
// parameters that are not plain numbers or text. The reader keeps the lines that are plain enough to need no judgement as
// records and appends them as add_gate's C++ path does. Every other line, every parameter value, every check
// and every error message stay in Python.
#include "chp_text.hpp"
#include "circuit_text.hpp"
#include "circuit_store.hpp"
#include "compile.hpp"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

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

// The UTF-8 of a str. False for one with surrogates, which has none.
bool utf8_of(PyObject* text, std::string_view& out) {
    if (!PyUnicode_Check(text)) return false;
    Py_ssize_t size = 0;
    const char* data = PyUnicode_AsUTF8AndSize(text, &size);
    if (data == nullptr) {
        if (!PyErr_ExceptionMatches(PyExc_UnicodeEncodeError)) throw nb::python_error();
        PyErr_Clear();
        return false;
    }
    out = {data, static_cast<std::size_t>(size)};
    return true;
}

// The gate lines of a store that nobody changes, as write_circuit writes them, with the loops as loops: every
// round has the same lines. Python code can run in between, and other threads then add to the arrays that the
// store shares with its circuit, so the view is read again after each call of Python and no buffer is held.
class ChpLines {
public:
    // names: per head the gate name of its lines, or None where Python makes them. lines(row) gives the whole
    // lines of a row, and param(key, value) one parameter as key=text.
    ChpLines(nb::handle store, nb::handle names, nb::handle lines, nb::handle param)
        : store_(store), names_(names), lines_(lines), param_(param) {}

    LoopText text;

    // False where the loop over the instructions has to write the lines, or to raise its error.
    bool read() {
        view();
        if (!PyList_CheckExact(names_.ptr()) || PyList_GET_SIZE(names_.ptr()) != PyList_GET_SIZE(view_.heads)) return false;
        struct Open { std::int64_t last, times, calls; };
        std::vector<Open> open;
        std::int64_t calls = 0, operands = 0;
        std::int32_t named = -1;
        std::string name;
        for (std::int64_t b = 0;; ++b) {
            while (!open.empty() && b > open.back().last) {
                const Open loop = open.back();
                open.pop_back();
                if (calls && loop.times > kMaxRows / calls) return false;
                calls = loop.calls + calls * loop.times;
                text.close_loop();
            }
            if (b >= view_.count) break;
            if (b % 65536 == 65535 && PyErr_CheckSignals()) throw nb::python_error();
            const StoreRow row = view_.rows[b];
            const std::int64_t from = view_.start(b);
            if (row.gate == kLoopGate) {
                if (row.body < 0 || row.body > view_.count - b - 1 || row.param < 0
                    || (!open.empty() && b + row.body > open.back().last))
                    return false;
                if (row.param == 0) {
                    b += row.body;
                    continue;
                }
                open.push_back({b + row.body, row.param, calls});
                calls = 0;
                text.open_loop(row.param);
                continue;
            }
            operands = row.end - from;
            if (operands < 0 || row.end > view_.qudits.size() || row.end > view_.targets.size()) return false;
            calls += operands;
            if (calls > kMaxRows) return false;
            const bool odd = row.gate < 0 || (row.kind & kOddRow);
            if (!odd && (row.head < 0 || row.head >= PyList_GET_SIZE(names_.ptr()))) return false;
            if (odd || PyList_GET_ITEM(names_.ptr(), row.head) == Py_None) {
                nb::object made = take(PyObject_CallFunction(lines_.ptr(), "L", static_cast<long long>(b)));
                std::string_view whole;
                if (!utf8_of(made.ptr(), whole)) return false;
                text.pool += whole;
                view();
                if (b >= view_.count) throw nb::value_error("the store changed");
                continue;
            }
            if (row.head != named) {
                std::string_view upper;
                if (!utf8_of(PyList_GET_ITEM(names_.ptr(), row.head), upper)) return false;
                name = upper;
                named = row.head;
                known_ = nullptr;
            }
            if (row.param != kNoParams && !parameters(b, row)) return false;
            std::string& out = text.pool;
            const std::string_view tail = row.param == kNoParams ? std::string_view() : *known_;
            for (std::int64_t i = from; i < row.end; ++i) {
                out += name;
                if (row.kind & kHasTargets) {
                    out += ' ';
                    if (row.kind & kHasQudits) append_int(out, view_.qudits.at(i));
                    else out += "None";
                    out += ' ';
                    append_int(out, view_.targets.at(i));
                } else if (row.kind & kHasQudits) {
                    out += ' ';
                    append_int(out, view_.qudits.at(i));
                }
                out += tail;
                out += '\n';
            }
        }
        text.finish();
        return true;
    }

private:
    void view() {
        if (!view_.read(store_.ptr())) throw nb::python_error();
    }

    // Lets known_ be the text of the parameters of row b, each with a space before it.
    bool parameters(std::int64_t b, const StoreRow& row) {
        if (row.param >= 0) {
            if (known_ == &slot_text_ && slot_ == row.param) return true;
            if (row.param >= PyList_GET_SIZE(view_.params)) return false;
        } else if (-2 - row.param >= view_.term_blocks) {
            return false;
        }
        nb::object head = nb::borrow(PyList_GET_ITEM(view_.heads, row.head));    // (.., .., .., .., keys, fixed values)
        PyObject* keys = PyTuple_GET_ITEM(head.ptr(), 4);
        known_ = &slot_text_;
        slot_ = row.param;
        slot_text_.clear();
        if (row.param < 0) {
            PyObject* fixed = PyTuple_GET_ITEM(head.ptr(), 5);
            const std::int64_t block = -2 - row.param, from = block ? view_.term_ends[block - 1] : 0,
                               to = view_.term_ends[block];
            // Python code may run for a fixed value, and the terms may have moved then.
            terms_.assign(view_.terms + 2 * from, view_.terms + 2 * to);
            if (PyTuple_GET_SIZE(keys) != PyTuple_GET_SIZE(fixed)) return false;
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(keys); ++i) {
                PyObject* value = PyTuple_GET_ITEM(fixed, i);
                if (value == Py_None ? !sum(PyTuple_GET_ITEM(keys, i)) : !parameter(PyTuple_GET_ITEM(keys, i), value))
                    return false;
            }
        } else {
            nb::object value = nb::borrow(PyList_GET_ITEM(view_.params, row.param));
            if (PyDict_CheckExact(value.ptr())) {
                // A list of the items, since Python code may change the dict.
                nb::object items = take(PyDict_Items(value.ptr()));
                for (Py_ssize_t i = 0; i < PyList_GET_SIZE(items.ptr()); ++i) {
                    PyObject* item = PyList_GET_ITEM(items.ptr(), i);
                    if (!parameter(PyTuple_GET_ITEM(item, 0), PyTuple_GET_ITEM(item, 1))) return false;
                }
            } else if (PyTuple_CheckExact(value.ptr())) {
                if (PyTuple_GET_SIZE(keys) != PyTuple_GET_SIZE(value.ptr())) return false;
                for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(keys); ++i)
                    if (!parameter(PyTuple_GET_ITEM(keys, i), PyTuple_GET_ITEM(value.ptr(), i))) return false;
            } else if (PyTuple_GET_SIZE(keys) != 1 || !parameter(PyTuple_GET_ITEM(keys, 0), value.ptr())) {
                return false;
            }
        }
        if (called_) {
            called_ = false;
            view();
            if (b >= view_.count) throw nb::value_error("the store changed");
        }
        return true;
    }

    // The parameter made of the terms: a sum of records for "expr", else the number of the record.
    bool sum(PyObject* key) {
        std::string_view name;
        if (!utf8_of(key, name)) return false;
        std::string& out = slot_text_;
        out += ' ';
        out += name;
        out += '=';
        if (name != "expr") {
            if (terms_.empty()) return false;
            append_int(out, terms_[0]);
            return true;
        }
        out += '"';
        for (std::size_t i = 0; i + 1 < terms_.size(); i += 2) {
            if (i) out += " + ";
            if (terms_[i + 1] != 1) {
                append_int(out, terms_[i + 1]);
                out += '*';
            }
            out += "rec[";
            append_int(out, terms_[i]);
            out += ']';
        }
        if (terms_.empty()) out += '0';
        out += '"';
        return true;
    }

    // As sdim.circuit_io._format_param, which is asked for all but the plainest values.
    bool parameter(PyObject* key, PyObject* value) {
        std::string_view name, words;
        if (!utf8_of(key, name)) return false;
        std::string& out = slot_text_;
        out += ' ';
        int overflow = 0;
        if (value == Py_None) {
            out += name;
            out += "=None";
            return true;
        }
        if (PyUnicode_CheckExact(value)) {
            if (!utf8_of(value, words)) return false;
            if (words.find_first_of("\r\n") == std::string_view::npos) {
                out += name;
                out += "=\"";
                for (const char c : words) {
                    if (c == '\\' || c == '"') out += '\\';
                    out += c;
                }
                out += '"';
                return true;
            }
        } else if (name != "prob_dist" && PyFloat_CheckExact(value)) {
            out += name;
            out += '=';
            if (!append_float(out, PyFloat_AS_DOUBLE(value))) throw std::bad_alloc();
            return true;
        } else if (name != "prob_dist" && PyLong_CheckExact(value)) {
            const long long number = PyLong_AsLongLongAndOverflow(value, &overflow);
            if (!overflow) {
                out += name;
                out += '=';
                append_int(out, number);
                return true;
            }
        }
        called_ = true;
        nb::object made = take(PyObject_CallFunctionObjArgs(param_.ptr(), key, value, nullptr));
        if (!utf8_of(made.ptr(), words)) return false;
        out += words;
        return true;
    }

    nb::handle store_, names_, lines_, param_;
    StoreView view_;
    std::string slot_text_;                 // the parameters of slot_ under the head of the last row
    const std::string* known_ = nullptr;    // &slot_text_ while it is of use
    std::int64_t slot_ = kNoParams;
    std::vector<std::int64_t> terms_;
    bool called_ = false;                   // Python code ran since the view was read
};

// The text that write_chp made, to be written out.
struct ChpText {
    LoopText text;
    void to(nb::handle write) const { text_to(text, write); }
};

// The gate lines of a store that nobody changes as a ChpText, or None (see ChpLines).
nb::object write_chp(nb::handle store, nb::handle names, nb::handle lines, nb::handle param) {
    check_store(store);
    ChpLines made(store, names, lines, param);
    if (!made.read()) return nb::none();
    return nb::cast(ChpText{std::move(made.text)});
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

// A gate line that read_circuit reads without an error up to its parameters.
struct Plain {
    std::string gate;                       // the gate name in upper case
    int qudits = 0;
    std::int64_t qudit[2] = {0, 0};
    std::vector<Token> parameters;
    std::string written;                    // the parameters as written, which decide what they mean
};

// str.split and str.isspace know more spaces than is_blank, all outside this range.
bool ascii_spaces_only(std::string_view line) {
    for (char c : line)
        if (static_cast<unsigned char>(c) >= 0x80 || (c >= 0x1c && c <= 0x1f)) return false;
    return true;
}

std::string_view stripped(std::string_view line) {
    std::size_t from = 0, to = line.size();
    while (from < to && is_blank(line[from])) ++from;
    while (to > from && is_blank(line[to - 1])) --to;
    return line.substr(from, to - from);
}

// False for a line that Python is to read itself.
bool read_plain(std::string_view line, Plain& out) {
    std::size_t i = 0;
    const std::size_t n = line.size();
    out.gate.clear();
    out.qudits = 0;
    out.parameters.clear();
    out.written.clear();
    bool first = true;
    while (true) {
        while (i < n && is_blank(line[i])) ++i;
        if (i == n || line[i] == '#') break;
        const std::size_t from = i;
        Token t;
        if (!token_at(line, i, t)) return false;
        if (first) {
            out.gate.assign(t.word);
            for (char& c : out.gate)
                if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
            for (const char* other : {"OUTPUT_QUBITS", "DECISION", "D", "I_ERROR", "II_ERROR", "TPP", "TPP_INV", "TPP_DAG",
                                      "SPP", "SPP_INV", "SPP_DAG"})
                if (out.gate == other) return false;
            first = false;
            continue;
        }
        if (!t.has_value) {
            std::int64_t index = 0;
            if (!index_of(t.word, index) || out.qudits == 2) return false;
            out.qudit[out.qudits++] = index;
            continue;
        }
        out.parameters.push_back(t);
        out.written += line.substr(from, i - from);
        out.written += ' ';
    }
    return !first;
}

// The gate lines of a .chp file, held as one record each instead of as Python objects.
//
// read_circuit reads in two passes, and so does this: scan reads every line, in order, and calls Python for
// the lines that are not plain (other) and once for each text of parameters (params_of), so that the errors
// are those of the Python reader, in its order. append then adds the gates to the circuit, a plain one as
// add_gate's C++ path does it, and every other through Python (apply).
struct Record {
    std::int32_t name;       // index into names, -1 for a line that Python read (index into others)
    std::int32_t qudits;
    std::int64_t qudit[2];
    std::int64_t params;     // index into params or others, -1 for none
    std::int64_t from, size; // the stripped line in the text
};

class ChpScan {
public:
    // skip: the lines of the header, already read. declared: whether the file names its number of qudits.
    ChpScan(nb::str text, std::int64_t skip, bool declared, nb::handle params_of, nb::handle other)
        : text_(std::move(text)) {
        Py_ssize_t size = 0;
        const char* data = PyUnicode_AsUTF8AndSize(text_.ptr(), &size);
        if (data == nullptr) throw nb::python_error();
        data_ = std::string_view(data, static_cast<std::size_t>(size));
        std::unordered_map<std::string, std::int32_t> known_names;
        std::unordered_map<std::string, std::int64_t> known_params;
        // Sized once: a growing vector would hold its records twice while it moves them.
        records_.reserve(static_cast<std::size_t>(std::count(data_.begin(), data_.end(), '\n')) + 1);
        Plain plain;
        std::size_t next = 0;
        for (std::int64_t number = 0; next < data_.size(); ++number) {
            const std::size_t at = next;
            const std::size_t newline = data_.find('\n', at);
            next = newline == std::string_view::npos ? data_.size() : newline + 1;
            if (number < skip) continue;
            const std::string_view line = data_.substr(at, next - at);
            const bool simple = ascii_spaces_only(line);
            const std::string_view body = stripped(line);
            if (simple && (body.empty() || body[0] == '#')) continue;
            if (!simple || !read_plain(line, plain)) {
                nb::object whole = text_of(line);
                nb::object made = take(PyObject_CallOneArg(other.ptr(), whole.ptr()));
                if (made.is_none()) continue;
                records_.push_back({-1, 0, {0, 0}, PyList_GET_SIZE(others_.ptr()), 0, 0});
                others_.append(made);
                continue;
            }
            const auto name = known_names.try_emplace(plain.gate, static_cast<std::int32_t>(names_.size()));
            if (name.second) names_.push_back(text_of(plain.gate));
            std::int64_t params = -1;
            if (!plain.parameters.empty()) {
                const auto found = known_params.find(plain.written);
                if (found != known_params.end()) {
                    params = found->second;
                } else {
                    // What _line_params takes: a first entry it passes over, then (key, value, quoted).
                    nb::list tokens;
                    tokens.append(nb::none());
                    for (const Token& t : plain.parameters)
                        tokens.append(nb::make_tuple(text_of(t.word), token_value(t), nb::bool_(t.quoted)));
                    nb::object whole = text_of(line);
                    nb::object made = take(PyObject_CallFunctionObjArgs(params_of.ptr(), tokens.ptr(), whole.ptr(),
                                                                        nullptr));
                    if (!PyDict_CheckExact(made.ptr())) throw nb::type_error("params_of gives a dict");
                    params = PyList_GET_SIZE(params_.ptr());
                    params_.append(made);
                    known_params.emplace(plain.written, params);
                }
            }
            for (int k = 0; k < plain.qudits; ++k) {
                const std::int64_t q = plain.qudit[k];
                const std::int64_t needs = q >= 0 ? q + 1 : (declared ? 0 : -q);
                if (needs > qudits_) qudits_ = needs;
            }
            records_.push_back({name.first->second, plain.qudits, {plain.qudit[0], plain.qudit[1]}, params,
                                static_cast<std::int64_t>(body.data() - data_.data()),
                                static_cast<std::int64_t>(body.size())});
        }
    }

    // The qudits that the plain lines need.
    std::int64_t qudits() const { return qudits_; }
    // What `other` made of the other lines.
    nb::list others() const { return others_; }

    // is_measurement(name) -> bool; apply(gate, records) -> bool adds one gate, gate a tuple as `other` makes,
    // and says whether it is a measurement.
    void append(nb::handle circuit, nb::handle is_measurement, nb::handle apply) {
        std::vector<signed char> measures(names_.size(), -1);
        const nb::str table("pauli_probs");
        std::int64_t measured = 0;
        for (const Record& r : records_) {
            if (r.name < 0) {
                measured += call_apply(apply, PyList_GET_ITEM(others_.ptr(), r.params), measured);
                continue;
            }
            PyObject* name = names_[static_cast<std::size_t>(r.name)].ptr();
            PyObject* params = r.params < 0 ? nullptr : PyList_GET_ITEM(params_.ptr(), r.params);
            nb::object first = r.qudits > 0 ? take(PyLong_FromLongLong(r.qudit[0])) : nb::none();
            nb::object second = r.qudits > 1 ? take(PyLong_FromLongLong(r.qudit[1])) : nb::none();
            int done = 0;
            // A pauli_probs table is shared by its gates, which Python sees to.
            const bool shared = params != nullptr && PyDict_GetItemWithError(params, table.ptr()) != nullptr;
            if (PyErr_Occurred()) throw nb::python_error();
            if (!shared) {
                nb::object kwargs = take(params == nullptr ? PyDict_New() : PyDict_Copy(params));
                done = append_call(circuit.ptr(), name, first.ptr(), second.ptr(), kwargs.ptr());
                if (done < 0) {
                    // Nothing was appended: add_gate raises it again, and apply names the line.
                    if (!PyErr_ExceptionMatches(PyExc_ValueError) && !PyErr_ExceptionMatches(PyExc_TypeError))
                        throw nb::python_error();
                    PyErr_Clear();
                    done = 0;
                }
            }
            if (done) {
                signed char& known = measures[static_cast<std::size_t>(r.name)];
                if (known < 0) {
                    nb::object answer = take(PyObject_CallOneArg(is_measurement.ptr(), name));
                    known = PyObject_IsTrue(answer.ptr()) != 0;
                }
                measured += known;
                continue;
            }
            nb::list qudits;
            if (r.qudits > 0) qudits.append(first);
            if (r.qudits > 1) qudits.append(second);
            nb::object own = params == nullptr ? nb::none() : take(PyDict_Copy(params));
            nb::object line = text_of(data_.substr(static_cast<std::size_t>(r.from), static_cast<std::size_t>(r.size)));
            nb::object gate = nb::make_tuple(nb::borrow(name), qudits, own, line);
            measured += call_apply(apply, gate.ptr(), measured);
        }
    }

private:
    static std::int64_t call_apply(nb::handle apply, PyObject* gate, std::int64_t measured) {
        nb::object count = take(PyLong_FromLongLong(measured));
        nb::object answer = take(PyObject_CallFunctionObjArgs(apply.ptr(), gate, count.ptr(), nullptr));
        return PyObject_IsTrue(answer.ptr()) != 0;
    }

    nb::str text_;
    std::string_view data_;
    std::vector<Record> records_;
    std::vector<nb::object> names_;
    nb::list params_, others_;
    std::int64_t qudits_ = 0;
};

}  // namespace

void bind_chp_text(nb::module_& m) {
    nb::class_<ChpText>(m, "ChpText").def("to", &ChpText::to);
    m.def("write_chp", &write_chp);
    nb::class_<ChpScan>(m, "ChpScan")
        .def(nb::init<nb::str, std::int64_t, bool, nb::handle, nb::handle>())
        .def_prop_ro("qudits", &ChpScan::qudits)
        .def_prop_ro("others", &ChpScan::others)
        .def("append", &ChpScan::append);
}

}  // namespace sdim_native
