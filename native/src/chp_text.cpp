// The loops of sdim.circuit_io's write_circuit and read_circuit over the lines of a .chp file.
//
// The writer goes over the rows of a circuit's store, without making its instructions; the parameters of a
// row are formatted by Python. The reader keeps the lines that are plain enough to need no judgement as
// records and appends them as add_gate's C++ path does. Every other line, every parameter value, every check
// and every error message stay in Python.
#include "chp_text.hpp"
#include "circuit_store.hpp"
#include "compile.hpp"
#include "core_engines.hpp"
#include "sum_texts.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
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
                                        "DECISION"})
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

    // The gates as a circuit object that the engines run, or None if there is one that it can't hold or that Python
    // has to look at, such as one that is refused. kind_of(name, qudits, params), called once for each kind of line,
    // gives (gate id, channel, p, factor, inverse) after add_gate's checks, or None.
    nb::object core(std::int64_t n, std::int64_t q, nb::handle kind_of) const {
        if (n > CircuitCore::kMostQudits || PyList_GET_SIZE(others_.ptr()) != 0) return nb::none();
        auto made = std::make_shared<CircuitCore>(n, q);
        // By name, parameters and qudits: the index of the kind, or one of these.
        constexpr std::int32_t kNew = -1, kDetectorSum = -2, kObservableSum = -3, kNothing = -4;
        const std::size_t sets = static_cast<std::size_t>(PyList_GET_SIZE(params_.ptr())) + 1;
        std::unordered_map<std::uint64_t, std::int32_t> known;
        std::vector<std::int32_t> plain(names_.size() * 3, kNew), words, records;
        std::vector<sum_texts::Term> terms;
        sum_texts::Texts texts;
        texts.start(static_cast<std::int64_t>(sets), q);
        std::int32_t open = kNew;       // the kind of the words that wait
        const auto flush = [&] {
            if (!words.empty()) made->append(open, words.data(), static_cast<std::int64_t>(words.size()));
            words.clear();
            open = kNew;
        };
        try {
            for (const Record& r : records_) {
                std::int32_t* kind = nullptr;
                if (r.params < 0) {
                    kind = &plain[static_cast<std::size_t>(r.name) * 3 + static_cast<std::size_t>(r.qudits)];
                } else {
                    const auto at = (static_cast<std::uint64_t>(r.params) * names_.size() + static_cast<std::uint64_t>(r.name)) * 3 +
                                    static_cast<std::uint64_t>(r.qudits);
                    kind = &known.try_emplace(at, kNew).first->second;
                }
                PyObject* params = r.params < 0 ? Py_None : PyList_GET_ITEM(params_.ptr(), r.params);
                if (*kind == kNew) {
                    const nb::object found = kind_of(names_[static_cast<std::size_t>(r.name)], r.qudits, nb::handle(params));
                    if (found.is_none()) return nb::none();
                    CoreKind k;
                    k.gate = nb::cast<std::int32_t>(found[0]);
                    if (k.gate == kCoreDetector || k.gate == kCoreObservable) {
                        *kind = k.gate == kCoreDetector ? kDetectorSum : kObservableSum;
                    } else if (k.gate == kCoreTick) {
                        *kind = kNothing;
                    } else {
                        k.shape = r.qudits == 2 ? CoreShape::two : CoreShape::one;
                        const std::string channel = nb::cast<std::string>(nb::str(nb::handle(found[1].ptr())));
                        if (channel.size() > 1) return nb::none();
                        k.channel = channel.empty() ? char{0} : channel[0];
                        k.p = nb::cast<double>(found[2]);
                        k.factor = nb::cast<std::uint32_t>(found[3]);
                        k.inverse = nb::cast<std::uint32_t>(found[4]);
                        *kind = made->kind_index(k);
                    }
                }
                if (*kind == kNothing) continue;
                if (*kind >= 0) {
                    if (*kind != open) {
                        flush();
                        open = *kind;
                    }
                    for (int i = 0; i < r.qudits; ++i) {
                        if (r.qudit[i] < 0 || r.qudit[i] >= n) return nb::none();
                        words.push_back(static_cast<std::int32_t>(r.qudit[i]));
                    }
                    continue;
                }
                flush();
                PyObject* text = PyDict_GetItemString(params, "expr");
                const std::int64_t seen = made->measured();
                if (text == nullptr || !PyUnicode_CheckExact(text) || !PyUnicode_IS_ASCII(text) || seen >= CircuitCore::kMostQudits)
                    return nb::none();
                for (auto k = static_cast<std::int32_t>(records.size()); k < seen; ++k) records.push_back(k);
                terms.clear();
                if (!texts.read(reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(text)), PyUnicode_GET_LENGTH(text), q, records, terms))
                    return nb::none();
                const bool ones = std::all_of(terms.begin(), terms.end(), [](const sum_texts::Term& t) { return t.coef == 1; });
                CoreKind k;
                k.gate = *kind == kDetectorSum ? kCoreDetector : kCoreObservable;
                k.shape = ones ? CoreShape::records : CoreShape::terms;
                std::vector<std::int32_t> sum;
                for (const sum_texts::Term& t : terms) {
                    sum.push_back(static_cast<std::int32_t>(t.row - seen));
                    if (!ones) sum.push_back(t.coef);
                }
                made->append(made->kind_index(k), sum.data(), static_cast<std::int64_t>(sum.size()));
            }
            flush();
        } catch (const std::logic_error&) {     // a qudit that isn't there, or one gate on the same qudit twice
            return nb::none();
        } catch (const std::overflow_error&) {
            return nb::none();
        }
        return core_object(std::move(made));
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
    m.def("write_chp", &write_chp);
    nb::class_<ChpScan>(m, "ChpScan")
        .def(nb::init<nb::str, std::int64_t, bool, nb::handle, nb::handle>())
        .def_prop_ro("qudits", &ChpScan::qudits)
        .def_prop_ro("others", &ChpScan::others)
        .def("append", &ChpScan::append)
        .def("core", &ChpScan::core);
}

}  // namespace sdim_native
