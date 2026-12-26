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
#include <nanobind/stl/pair.h>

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

// The store keeps the values of a call without its dict only when their names are interned.
nb::object interned(std::string_view s) {
    PyObject* made = text_of(s).release().ptr();
    PyUnicode_InternInPlace(&made);
    return nb::steal(made);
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
            for (const char* other : {"OUTPUT_QUBITS", "DECISION", "PAULI_EXPECTATION", "D", "I_ERROR", "II_ERROR",
                                      "TPP", "TPP_INV", "TPP_DAG", "SPP", "SPP_INV", "SPP_DAG"})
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

// Lines that differ in their qudit indices only, one after another, or a loop around the runs behind it.
struct Run {
    std::int32_t name;       // index into names, kOther for a line that Python read, kLoop for a loop
    std::int32_t qudits;     // the qudit indices of a line, kUneven for one line of another form than ShapedLine's
    std::int64_t params;     // index into params (or others), -1 for none; for a loop the runs in it
    std::int64_t from;       // where the first line starts in the text
    std::int64_t lines;      // for a loop its rounds
};
constexpr std::int32_t kOther = -1, kLoop = -2, kUneven = -1;

// The form that write_circuit gives a line: the gate name, up to two qudit indices with a space before each, and
// the rest of the line, which begins with a space or the line break. Other lines of the form differ from the
// first in the indices alone.
class ShapedLine {
public:
    bool valid() const { return valid_; }
    void clear() { valid_ = false; }

    // Takes the form of the line at `at`, which has `qudits` indices. False where it has another form.
    bool take(std::string_view text, std::size_t at, int qudits) {
        valid_ = false;
        std::size_t i = at;
        while (i < text.size() && !is_blank(text[i])) ++i;
        word_ = text.substr(at, i - at);
        qudits_ = qudits;
        std::int64_t index[2];
        if (!indices(text, i, index)) return false;
        const std::size_t end = text.find('\n', i);
        if (end == std::string_view::npos) return false;
        rest_ = text.substr(i, end + 1 - i);
        return valid_ = true;
    }

    // Reads a line of this form at i and moves i behind it, or leaves i where it is.
    bool next(std::string_view text, std::size_t& i, std::int64_t* index) const {
        const std::size_t left = text.size() - i;
        if (left < word_.size() || std::memcmp(text.data() + i, word_.data(), word_.size()) != 0) return false;
        std::size_t at = i + word_.size();
        if (!indices(text, at, index)) return false;
        if (text.size() - at < rest_.size() || std::memcmp(text.data() + at, rest_.data(), rest_.size()) != 0) return false;
        i = at + rest_.size();
        return true;
    }

private:
    bool indices(std::string_view text, std::size_t& i, std::int64_t* index) const {
        for (int k = 0; k < qudits_; ++k) {
            if (i >= text.size() || text[i] != ' ') return false;
            ++i;
            const bool minus = i < text.size() && text[i] == '-';
            i += minus;
            const std::size_t first = i;
            std::int64_t value = 0;
            while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
                if (i - first == 18) return false;      // one digit more could overflow, and no index has it
                value = value * 10 + (text[i++] - '0');
            }
            if (i == first) return false;
            index[k] = minus ? -value : value;
        }
        return true;
    }

    std::string_view word_, rest_;
    int qudits_ = 0;
    bool valid_ = false;
};

// Finds text that repeats what stands right before it. A file of many rounds has them written out, and only the
// first ones have to be read.
class Repeats {
public:
    // No loop is made in a text of less than `whole` bytes, nor one that saves less than `least`.
    Repeats(std::string_view text, std::size_t whole, std::size_t least) : text_(text), least_(least) {
        if (text.size() < whole) return;
        std::size_t buckets = 1024;
        while (buckets < text.size() / 2048 && buckets < (std::size_t(1) << 18)) buckets *= 2;
        seen_.resize(kWays * buckets);
        budget_ = 4 * text.size();
    }

    // No loop holds the runs up to this one: they mean something else the second time.
    void fix(std::size_t run) { fixed_ = run + 1; }

    // At the start of a run at `at`: closes a loop around the last runs if their text comes again there. Gives
    // the end of the repeated text, or `at`.
    std::size_t close(std::vector<Run>& runs, std::size_t at) {
        if (seen_.empty()) return at;
        const std::size_t end = std::min(text_.find('\n', at), text_.size());
        const std::uint64_t hash = std::hash<std::string_view>{}(text_.substr(at, end - at));
        Place* const bucket = seen_.data() + kWays * ((hash * 0x9E3779B97F4A7C15ull) >> 20) % seen_.size();
        // The latest place first: the shortest text that repeats.
        for (int k = 0; k < kWays; ++k) {
            const Place place = bucket[k];
            if (!starts(runs, place)) continue;
            const std::size_t size = at - place.at;
            if (size > text_.size() - at) continue;
            std::size_t times = 0;
            while (size <= text_.size() - at - times * size && same(place.at, at + times * size, size)) ++times;
            if (times == 0 || times * size < least_) continue;
            const Run loop{kLoop, 0, static_cast<std::int64_t>(runs.size() - place.run),
                           static_cast<std::int64_t>(place.at), static_cast<std::int64_t>(times + 1)};
            runs.insert(runs.begin() + static_cast<std::ptrdiff_t>(place.run), loop);
            while (!loops_.empty() && loops_.back().first >= place.run) loops_.pop_back();
            loops_.push_back({place.run, runs.size()});
            return at + times * size;
        }
        std::memmove(bucket + 1, bucket, (kWays - 1) * sizeof(Place));
        bucket[0] = {at, runs.size()};
        return at;
    }

private:
    static constexpr int kWays = 4;
    struct Place { std::size_t at = 0, run = ~std::size_t(0); };

    // Whether a run outside the loops still starts at this place.
    bool starts(const std::vector<Run>& runs, const Place& place) const {
        if (place.run >= runs.size() || place.run < fixed_ || runs[place.run].from != static_cast<std::int64_t>(place.at))
            return false;
        auto after = std::upper_bound(loops_.begin(), loops_.end(), place.run,
                                      [](std::size_t run, const auto& loop) { return run < loop.first; });
        if (after == loops_.begin()) return true;
        --after;
        return after->first == place.run || after->second <= place.run;
    }

    // memcmp in blocks. What it reads for texts that differ late is limited, so the time stays linear.
    bool same(std::size_t a, std::size_t b, std::size_t size) {
        constexpr std::size_t block = 1 << 16;
        for (std::size_t i = 0; i < size; i += block) {
            const std::size_t n = std::min(block, size - i);
            if (std::memcmp(text_.data() + a + i, text_.data() + b + i, n) == 0) continue;
            if (i >= budget_) {
                seen_.clear();
                seen_.resize(kWays);
                budget_ = 0;
            } else {
                budget_ -= i;
            }
            return false;
        }
        return true;
    }

    std::string_view text_;
    std::vector<Place> seen_;
    std::vector<std::pair<std::size_t, std::size_t>> loops_;    // the runs [from, to) of the outermost loops
    std::size_t least_, fixed_ = 0, budget_ = 0;
};

// The gate lines of a .chp file, held as runs instead of as Python objects.
//
// read_circuit reads in two passes, and so does this: the first reads every line, in order, and calls Python for
// the lines that are not plain (other) and once for each text of parameters (params_of), so that the errors are
// those of the Python reader, in its order. append then adds the gates to the circuit. The first line with a gate
// name and parameters goes through add_gate, in C++ where that takes it, and the lines after it share its row or
// the entries that it made. Text that repeats is read once and appended as a loop.
class ChpScan {
public:
    // data: the text as UTF-8. skip: the lines of the header, already read. declared: whether the file names its
    // number of qudits. kind_of(name): 1 for a measurement, 2 for a gate that no loop holds, else 0. loops: the
    // bytes of a text that gets loops, and of the text that one of them has to save.
    ChpScan(nb::bytes data, std::int64_t skip, bool declared, nb::handle params_of, nb::handle other, nb::handle kind_of,
            std::pair<std::size_t, std::size_t> loops)
        : data_(std::move(data)), text_(data_.c_str(), data_.size()) {
        std::size_t next = 0;
        for (; skip > 0 && next < text_.size(); --skip) next = line_end(next);
        Repeats repeats(text_, loops.first, loops.second);
        ShapedLine shape;
        Plain plain;
        std::unordered_map<std::string, std::int32_t> known_names;
        std::unordered_map<std::string, std::int64_t> known_params;
        for (std::int64_t turn = 1; next < text_.size(); ++turn) {
            if (turn % 65536 == 0 && PyErr_CheckSignals()) throw nb::python_error();
            std::int64_t index[2];
            if (shape.valid() && shape.next(text_, next, index)) {
                Run& run = runs_.back();
                ++run.lines;
                need(index, run.qudits, declared);
                continue;
            }
            const std::size_t at = repeats.close(runs_, next);
            shape.clear();
            if (at != next) {
                next = at;
                continue;
            }
            next = line_end(at);
            const std::string_view line = text_.substr(at, next - at);
            const bool simple = ascii_spaces_only(line);
            const std::string_view body = stripped(line);
            if (simple && (body.empty() || body[0] == '#')) continue;
            if (!simple || !read_plain(line, plain)) {
                nb::object whole = text_of(line);
                nb::object made = take(PyObject_CallOneArg(other.ptr(), whole.ptr()));
                if (made.is_none()) continue;
                if (!PyTuple_CheckExact(made.ptr())) throw nb::type_error("other gives a tuple or None");
                nb::object kind = take(PyObject_CallOneArg(kind_of.ptr(), PyTuple_GET_ITEM(made.ptr(), 0)));
                if (nb::cast<int>(kind) == 2 || counts_from_the_start(line)) repeats.fix(runs_.size());
                runs_.push_back({kOther, kUneven, PyList_GET_SIZE(others_.ptr()), static_cast<std::int64_t>(at), 1});
                others_.append(made);
                continue;
            }
            const auto name = known_names.try_emplace(plain.gate, static_cast<std::int32_t>(names_.size()));
            if (name.second) {
                names_.push_back(text_of(plain.gate));
                kinds_.push_back(nb::cast<int>(take(PyObject_CallOneArg(kind_of.ptr(), names_.back().ptr()))));
            }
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
                        tokens.append(nb::make_tuple(interned(t.word), token_value(t), nb::bool_(t.quoted)));
                    nb::object whole = text_of(line);
                    nb::object made = take(PyObject_CallFunctionObjArgs(params_of.ptr(), tokens.ptr(), whole.ptr(),
                                                                        nullptr));
                    if (!PyDict_CheckExact(made.ptr())) throw nb::type_error("params_of gives a dict");
                    params = PyList_GET_SIZE(params_.ptr());
                    params_.append(made);
                    known_params.emplace(plain.written, params);
                }
            }
            need(plain.qudit, plain.qudits, declared);
            if (kinds_[static_cast<std::size_t>(name.first->second)] == 2 || counts_from_the_start(plain.written))
                repeats.fix(runs_.size());
            const bool shaped = shape.take(text_, at, plain.qudits);
            runs_.push_back({name.first->second, shaped ? plain.qudits : kUneven, params, static_cast<std::int64_t>(at), 1});
        }
    }

    // The qudits that the plain lines need.
    std::int64_t qudits() const { return qudits_; }
    // What `other` made of the other lines.
    nb::list others() const { return others_; }

    // Adds the gates to a circuit, whose operations are the empty `store`. apply(gate, records) adds one gate, a
    // tuple as `other` makes, after so many measurements and says whether it is a measurement.
    void append(nb::handle circuit, nb::handle store, nb::handle apply) {
        check_store(store);
        circuit_ = circuit;
        store_ = store;
        apply_ = apply;
        measured_ = 0;
        calls_.assign(static_cast<std::size_t>(PyList_GET_SIZE(params_.ptr())), Call{});
        bare_.assign(3 * names_.size(), Call{});
        append_runs(0, runs_.size());
    }

private:
    // The row of an earlier line, whose head and entry of the parameters later lines take.
    struct Call {
        std::int32_t name = -1, qudits = 0, gate = 0, head = -1;
        std::int64_t param = 0;
        bool shares = false;        // a table of the parameters is one object for all lines
    };

    std::size_t line_end(std::size_t at) const {
        const std::size_t newline = text_.find('\n', at);
        return newline == std::string_view::npos ? text_.size() : newline + 1;
    }

    void need(const std::int64_t* index, int qudits, bool declared) {
        for (int k = 0; k < qudits; ++k) {
            const std::int64_t q = index[k];
            qudits_ = std::max(qudits_, q >= 0 ? q + 1 : (declared ? 0 : -q));
        }
    }

    // Whether these parameters may name a record by its number from the start, as rec[3].
    static bool counts_from_the_start(std::string_view written) {
        for (std::size_t i = written.find('['); i != std::string_view::npos; i = written.find('[', i + 1)) {
            std::size_t k = i + 1;
            while (k < written.size() && is_blank(written[k])) ++k;
            if (i >= 3 && written.substr(i - 3, 3) == "rec" && (k == written.size() || written[k] != '-')) return true;
        }
        return false;
    }

    void append_runs(std::size_t from, std::size_t to) {
        for (std::size_t i = from; i < to; ++i) {
            const Run& run = runs_[i];
            if (run.name == kLoop) {
                const std::size_t end = i + 1 + static_cast<std::size_t>(run.params);
                const std::int64_t before = measured_;
                StoreWriter writer(store_.ptr());
                if (!writer.open_loop(run.lines)) throw nb::python_error();
                append_runs(i + 1, end);
                if (!writer.close_loop()) throw nb::python_error();
                measured_ = before + (measured_ - before) * run.lines;
                i = end - 1;
            } else if (run.name == kOther) {
                measured_ += call_apply(PyList_GET_ITEM(others_.ptr(), run.params));
            } else {
                append_run(run);
            }
        }
    }

    void append_run(const Run& run) {
        std::size_t at = static_cast<std::size_t>(run.from);
        if (run.qudits == kUneven) {
            Plain plain;
            const std::string_view line = text_.substr(at, line_end(at) - at);
            if (!read_plain(line, plain)) throw nb::value_error("a line changed");
            if (!append_known(run, plain.qudits, plain.qudit, 1)) append_line(run, plain.qudits, plain.qudit, line);
            return;
        }
        ShapedLine shape;
        if (!shape.take(text_, at, run.qudits)) throw nb::value_error("a line changed");
        constexpr std::int64_t most = 1 << 16;
        bool refused = false;       // then line by line, up to the one that raises
        for (std::int64_t left = run.lines; left > 0;) {
            if (PyErr_CheckSignals()) throw nb::python_error();
            const std::size_t first = at;
            const Call& call = call_of(run, run.qudits);
            const std::int64_t n = call.name == run.name && call.qudits == run.qudits && !refused ? std::min(left, most) : 1;
            index_.resize(static_cast<std::size_t>(2 * n));
            std::int64_t read = 0;
            for (; read < n; ++read)
                if (!shape.next(text_, at, &index_[static_cast<std::size_t>(2 * read)])) throw nb::value_error("a line changed");
            if (!append_known(run, run.qudits, index_.data(), n)) {
                // The first line of its kind, or there is one that add_gate refuses.
                refused = n > 1;
                at = first;
                std::int64_t index[2];
                shape.next(text_, at, index);
                append_line(run, run.qudits, index, text_.substr(first, at - first));
                --left;
                continue;
            }
            left -= n;
        }
    }

    Call& call_of(const Run& run, int qudits) {
        return run.params < 0 ? bare_[static_cast<std::size_t>(3 * run.name + qudits)]
                              : calls_[static_cast<std::size_t>(run.params)];
    }

    // Appends n lines whose indices are pairs in `index`, as add_gate does once it has taken a line with this name
    // and these parameters. It keeps an index as it is given, also a negative one. False, with nothing appended,
    // where it has not, or for a line whose two qudits are one, which it refuses.
    bool append_known(const Run& run, int qudits, const std::int64_t* index, std::int64_t n) {
        const Call& call = call_of(run, qudits);
        if (call.name != run.name || call.qudits != qudits) return false;
        StoreWriter writer(store_.ptr());
        if (!writer.ready()) return false;
        const std::size_t count = static_cast<std::size_t>(n);
        first_.assign(count, 0);
        second_.assign(count, 0);
        for (std::size_t i = 0; i < count; ++i) {
            if (qudits > 0) first_[i] = index[2 * i];
            if (qudits < 2) continue;
            second_[i] = index[2 * i + 1];
            if (first_[i] == second_[i]) return false;
        }
        bool done;
        if (qudits > 0 && !call.shares) {
            done = writer.line_row(call.head, call.gate, first_.data(), qudits == 2 ? second_.data() : nullptr, n, call.param);
        } else {
            const StoreRow row{call.gate, call.head, 1, call.param,
                               (qudits > 0 ? kHasQudits : 0) | (qudits == 2 ? kHasTargets : 0), 0};
            rows_.assign(count, row);
            done = writer.append_rows(rows_.data(), n, first_.data(), second_.data(), n);
        }
        if (!done) throw nb::python_error();
        if (kinds_[static_cast<std::size_t>(run.name)] == 1) measured_ += n;
        return true;
    }

    // One line through add_gate.
    void append_line(const Run& run, int qudits, const std::int64_t* index, std::string_view line) {
        PyObject* name = names_[static_cast<std::size_t>(run.name)].ptr();
        PyObject* params = run.params < 0 ? nullptr : PyList_GET_ITEM(params_.ptr(), run.params);
        nb::object first = qudits > 0 ? take(PyLong_FromLongLong(index[0])) : nb::none();
        nb::object second = qudits > 1 ? take(PyLong_FromLongLong(index[1])) : nb::none();
        // A pauli_probs table is shared by its gates, which Python sees to.
        const nb::str table("pauli_probs");
        const bool shared = params != nullptr && PyDict_GetItemWithError(params, table.ptr()) != nullptr;
        if (PyErr_Occurred()) throw nb::python_error();
        const std::int64_t before = rows_now();
        int done = 0;
        if (!shared) {
            nb::object kwargs = take(params == nullptr ? PyDict_New() : PyDict_Copy(params));
            done = append_call(circuit_.ptr(), name, first.ptr(), second.ptr(), kwargs.ptr());
            if (done < 0) {
                // Nothing was appended: add_gate raises it again, and apply names the line.
                if (!PyErr_ExceptionMatches(PyExc_ValueError) && !PyErr_ExceptionMatches(PyExc_TypeError))
                    throw nb::python_error();
                PyErr_Clear();
                done = 0;
            }
        }
        if (done) {
            measured_ += kinds_[static_cast<std::size_t>(run.name)] == 1;
        } else {
            nb::list taken;
            if (qudits > 0) taken.append(first);
            if (qudits > 1) taken.append(second);
            nb::object own = params == nullptr ? nb::none() : take(PyDict_Copy(params));
            nb::object gate = nb::make_tuple(nb::borrow(name), taken, own, text_of(stripped(line)));
            measured_ += call_apply(gate.ptr());
        }
        keep(run, qudits, before, shared);
    }

    std::int64_t rows_now() {
        StoreView view;
        if (!view.read(store_.ptr())) throw nb::python_error();
        return view.count;
    }

    // Keeps the row that a line has made, if later lines can have one like it.
    void keep(const Run& run, int qudits, std::int64_t before, bool shared) {
        StoreView view;
        if (!view.read(store_.ptr())) throw nb::python_error();
        if (view.count != before + 1) return;
        const StoreRow& row = view.rows[before];
        const std::int32_t plain = (qudits > 0 ? kHasQudits : 0) | (qudits == 2 ? kHasTargets : 0);
        if (row.gate < 0 || row.end - view.start(before) != 1 || (row.kind & ~kRecordTerms) != plain) return;
        // A dict in the entry itself is the one of that operation.
        if (row.param >= 0
            && (row.param >= PyList_GET_SIZE(view.params) || PyDict_CheckExact(PyList_GET_ITEM(view.params, row.param))))
            return;
        call_of(run, qudits) = Call{run.name, qudits, row.gate, row.head, row.param, shared};
    }

    bool call_apply(PyObject* gate) {
        nb::object count = take(PyLong_FromLongLong(measured_));
        nb::object answer = take(PyObject_CallFunctionObjArgs(apply_.ptr(), gate, count.ptr(), nullptr));
        return PyObject_IsTrue(answer.ptr()) != 0;
    }

    nb::bytes data_;
    std::string_view text_;
    std::vector<Run> runs_;
    std::vector<nb::object> names_;
    std::vector<int> kinds_;                        // per name what kind_of says
    nb::list params_, others_;
    std::int64_t qudits_ = 0;

    // While append runs.
    nb::handle circuit_, store_, apply_;
    std::int64_t measured_ = 0;
    std::vector<Call> calls_, bare_;                // per entry of params, and three per name for lines without
    std::vector<std::int64_t> index_, first_, second_;
    std::vector<StoreRow> rows_;
};

}  // namespace

void bind_chp_text(nb::module_& m) {
    nb::class_<ChpText>(m, "ChpText").def("to", &ChpText::to);
    m.def("write_chp", &write_chp);
    nb::class_<ChpScan>(m, "ChpScan")
        .def(nb::init<nb::bytes, std::int64_t, bool, nb::handle, nb::handle, nb::handle,
                      std::pair<std::size_t, std::size_t>>())
        .def_prop_ro("qudits", &ChpScan::qudits)
        .def_prop_ro("others", &ChpScan::others)
        .def("append", &ChpScan::append);
}

}  // namespace sdim_native
