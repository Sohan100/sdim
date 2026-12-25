// The native reader of a detector error model's text (the format of DetectorErrorModel.__str__).
//
// sdim.dem.DetectorErrorModel.read_from_file runs this first. It reads the lines that sdim writes and
// returns None for anything it is not certain of, after which the Python loop reads the whole text
// again and accepts or refuses it with its own message and line number. A line is therefore accepted
// here only when that loop accepts it with the same result. The two lines whose rules are Python code,
// DIMENSION (primality) and TABLE (PauliTable's checks), call back into that code, which raises
// exactly what the loop would, since every earlier line was accepted.
#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "grown.hpp"
#include "numpy_out.hpp"
#include "text_write.hpp"

namespace nb = nanobind;

namespace sdim_native {
namespace {

// The ASCII characters that str.split and str.strip treat as space and that do not end a line.
bool space(char c) { return c == ' ' || c == '\t' || c == '\x1f'; }

// Whether str.splitlines would split at a byte other than "\n". read_text has turned "\r" into "\n".
bool other_line_break(std::string_view text) {
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c >= 0x20 && c < 0x80) continue;
        if (c == '\r' || c == 0x0B || c == 0x0C || c == 0x1C || c == 0x1D || c == 0x1E) return true;
        if (c == 0xC2 && i + 1 < text.size() && static_cast<unsigned char>(text[i + 1]) == 0x85) return true;
        if (c == 0xE2 && i + 2 < text.size() && static_cast<unsigned char>(text[i + 1]) == 0x80 &&
            (static_cast<unsigned char>(text[i + 2]) == 0xA8 || static_cast<unsigned char>(text[i + 2]) == 0xA9))
            return true;
    }
    return false;
}

std::string_view strip(std::string_view s) {
    while (!s.empty() && space(s.front())) s.remove_prefix(1);
    while (!s.empty() && space(s.back())) s.remove_suffix(1);
    return s;
}

// The next token of s, which is left holding the rest; empty when none is left.
std::string_view token(std::string_view& s) {
    while (!s.empty() && space(s.front())) s.remove_prefix(1);
    std::size_t n = 0;
    while (n < s.size() && !space(s[n])) ++n;
    const std::string_view out = s.substr(0, n);
    s.remove_prefix(n);
    return out;
}

// Whether s is all printable ASCII or the space characters above.
bool plain(std::string_view s) {
    for (const char c : s) {
        const auto u = static_cast<unsigned char>(c);
        if (u >= 0x7F || (u < 0x20 && !space(c))) return false;
    }
    return true;
}

// A string of 1 to 18 ASCII digits.
bool digits(std::string_view s, int64_t& value) {
    if (s.empty() || s.size() > 18) return false;
    value = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
        value = value * 10 + (c - '0');
    }
    return true;
}

// _read_probability of a text this reader is sure of.
bool probability_of(std::string_view s, double& value) {
    s = strip(s);
    if (s.empty() || s.size() > 100) return false;
    char buffer[101];
    std::memcpy(buffer, s.data(), s.size());
    buffer[s.size()] = '\0';
    char* end = nullptr;
    value = PyOS_string_to_double(buffer, &end, nullptr);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    return end == buffer + s.size();
}

nb::object new_str(std::string_view s) {
    PyObject* out = PyUnicode_DecodeUTF8(s.data(), static_cast<Py_ssize_t>(s.size()), nullptr);
    if (!out) throw nb::python_error();
    return nb::steal(out);
}

nb::object steal_checked(PyObject* object) {
    if (!object) throw nb::python_error();
    return nb::steal(object);
}

nb::object interned(const char* name) { return steal_checked(PyUnicode_InternFromString(name)); }

nb::object made_int(std::vector<nb::object>& made, int64_t value) {
    if (value >= (int64_t{1} << 20)) return steal_checked(PyLong_FromLongLong(value));
    if (static_cast<std::size_t>(value) >= made.size()) made.resize(static_cast<std::size_t>(value) * 2 + 1);
    nb::object& slot = made[static_cast<std::size_t>(value)];
    if (!slot.is_valid()) slot = steal_checked(PyLong_FromLongLong(value));
    return slot;
}

// The dimensions and targets below these can go into a ModelStore.
constexpr int64_t kStoreDimension = int64_t{1} << 31, kStoreTargets = int64_t{1} << 26;

struct Table {
    std::string name;
    nb::object table, probability;
    int64_t width;
};

struct Reader {
    nb::handle cls, on_dimension, on_table;
    int64_t dimension = 0, num_detectors = 0, num_observables = 0, max_detector = -1, max_observable = -1;
    bool has_dimension = false, has_detectors = false, has_observables = false, approximate = false;
    bool any_mechanism = false;
    nb::list labels, mechanisms;
    std::vector<Table> tables;
    nb::object empty_args = steal_checked(PyTuple_New(0));
    nb::object empty_source = new_str("");
    // Interned, so that the instances share their keys as ones made by __init__ do.
    nb::object fields[4] = {interned("probability"), interned("generators"), interned("source"), interned("table")};
    // The ints of the targets and of the small coefficients, made once each.
    std::vector<nb::object> targets_made, values_made;
    // The floats of the last few distinct probability texts: a model repeats a handful over its lines.
    struct Parsed {
        std::string text;
        nb::object made;
        double value;
    };
    std::vector<Parsed> parsed;
    std::size_t next_parsed = 0;
    std::vector<std::pair<int64_t, int64_t>> entries;
    // Whether the mechanisms go into the arrays of a sdim._model_store.ModelStore, whose sources are
    // the UTF-8 bytes source_first[i] .. source_first[i + 1] - 1 of source_text, and not into the list.
    // A model that a store does not hold sets no_store, and is read again into the list.
    bool arrays = false, no_store = false;
    Grown<double> probabilities;
    Grown<int64_t> first, offset, entry_target, entry_value, source_first;
    Grown<uint8_t> source_text;

    Reader() {
        for (Grown<int64_t>* starts : {&first, &offset, &source_first}) starts->push_back(0);
    }

    // Targets ascend in the text sdim writes, so an earlier entry is looked for only once one does not.
    int64_t last_target = -1;
    bool ascending = true;

    bool target(std::string_view item) {
        const std::size_t equals = item.find('=');
        if (equals == std::string_view::npos || equals < 2) return false;
        const char letter = item[0];
        int64_t index;
        if ((letter != 'D' && letter != 'L') || !digits(item.substr(1, equals - 1), index)) return false;
        std::string_view value_text = item.substr(equals + 1);
        const bool negative = !value_text.empty() && value_text.front() == '-';
        if (negative) value_text.remove_prefix(1);
        int64_t value;
        if (!digits(value_text, value)) return false;
        if (index >= (letter == 'D' ? num_detectors : num_observables)) return false;
        const int64_t t = letter == 'D' ? index : num_detectors + index;
        value %= dimension;
        if (negative && value) value = dimension - value;
        if (ascending && t > last_target) {
            last_target = t;
        } else {
            ascending = false;
            for (auto& [seen_target, sum] : entries)
                if (seen_target == t) {
                    sum = (sum + value) % dimension;
                    return true;
                }
        }
        entries.emplace_back(t, value);
        return true;
    }

    // Reads one generator into `entries`; false for a bad target.
    bool read_generator(std::string_view chunk) {
        entries.clear();
        last_target = -1;
        ascending = true;
        for (std::string_view rest = chunk, item = token(rest); !item.empty(); item = token(rest))
            if (!target(item)) return false;
        return true;
    }

    // The dict of `entries`, without those that are 0.
    nb::object generator() {
        nb::object out = steal_checked(PyDict_New());
        for (const auto& [t, v] : entries) {
            if (!v) continue;
            const nb::object key = made_int(targets_made, t);
            const nb::object value = made_int(values_made, v);
            if (PyDict_SetItem(out.ptr(), key.ptr(), value.ptr())) throw nb::python_error();
        }
        return out;
    }

    // Puts `entries` in the arrays, without those that are 0.
    void store_generator() {
        for (const auto& [t, v] : entries) {
            if (!v) continue;
            if (t >= kStoreTargets) no_store = true;
            entry_target.push_back(t);
            entry_value.push_back(v);
        }
        if (offset.back() != static_cast<int64_t>(entry_target.size()))
            offset.push_back(static_cast<int64_t>(entry_target.size()));
    }

    // The number of the text between "ERROR(" and ")" if it is one in [0, 1], else null.
    const Parsed* probability_value(std::string_view text) {
        for (const Parsed& seen : parsed)
            if (seen.text == text) return &seen;
        double p;
        if (!probability_of(text, p) || !(p >= 0.0 && p <= 1.0)) return nullptr;
        nb::object made = arrays ? nb::object() : steal_checked(PyFloat_FromDouble(p));
        if (parsed.size() < 16) {
            parsed.push_back({std::string(text), made, p});
            return &parsed.back();
        }
        Parsed& slot = parsed[next_parsed];
        slot = {std::string(text), made, p};
        next_parsed = (next_parsed + 1) % parsed.size();
        return &slot;
    }

    // The "|" of the generators after "ERROR(...)", read into the arrays.
    bool store_mechanism(std::string_view rest, double p, std::string_view source) {
        any_mechanism = true;
        for (std::size_t start = 0;;) {
            const std::size_t bar = rest.find('|', start);
            if (!read_generator(rest.substr(start, bar == std::string_view::npos ? bar : bar - start))) return false;
            store_generator();
            if (bar == std::string_view::npos) break;
            start = bar + 1;
        }
        const auto generators = static_cast<int64_t>(offset.size()) - 1;
        if (generators == first.back()) return true;     // read_from_file drops it
        first.push_back(generators);
        probabilities.push_back(p);
        source_text.append(reinterpret_cast<const uint8_t*>(source.data()), source.size());
        source_first.push_back(static_cast<int64_t>(source_text.size()));
        return true;
    }

    // A line "ERROR(p) D1=1 D2=1 | L0=1 # source" as sdim writes it, read into the arrays in one pass.
    // False, with nothing changed, for a line that takes any other form: `line` then reads it.
    bool written_mechanism(std::string_view raw) {
        const char *at = raw.data() + 6, *const end = raw.data() + raw.size();
        const auto* closed = static_cast<const char*>(std::memchr(at, ')', static_cast<std::size_t>(end - at)));
        if (closed == nullptr) return false;
        const Parsed* found = probability_value({at, static_cast<std::size_t>(closed - at)});
        if (found == nullptr) return false;
        const double p = found->value;
        at = closed + 1;
        // An entry takes at least five characters, " D0=1", and a generator one entry.
        const std::size_t most = static_cast<std::size_t>(end - at) / 5 + 1;
        int64_t* const targets = entry_target.extend(most);
        int64_t* const values = entry_value.extend(most);
        int64_t* const ends = offset.extend(most);
        const auto held = static_cast<int64_t>(entry_target.size());
        std::size_t entries_read = 0, generators = 0, from = 0;
        std::string_view source;
        int64_t last = -1;
        while (at != end) {
            if (*at++ != ' ' || at == end) return false;
            const char letter = *at++;
            if (letter == 'D' || letter == 'L') {
                int64_t number[2];
                for (int k = 0; k < 2; ++k) {
                    const char* const start = at;
                    int64_t value = 0;
                    for (; at != end && *at >= '0' && *at <= '9'; ++at) {
                        if (at - start == 18) return false;
                        value = value * 10 + (*at - '0');
                    }
                    if (at == start) return false;
                    number[k] = value;
                    if (k == 0 && (at == end || *at++ != '=')) return false;
                }
                if (number[0] >= (letter == 'D' ? num_detectors : num_observables)) return false;
                const int64_t t = letter == 'D' ? number[0] : num_detectors + number[0];
                if (t <= last || t >= kStoreTargets || number[1] == 0 || number[1] >= dimension) return false;
                last = t;
                targets[entries_read] = t;
                values[entries_read++] = number[1];
            } else if (letter == '|') {
                if (entries_read == from) return false;
                ends[generators++] = held + static_cast<int64_t>(entries_read);
                from = entries_read;
                last = -1;
            } else if (letter == '#') {
                if (at == end || *at++ != ' ' || at == end) return false;
                source = {at, static_cast<std::size_t>(end - at)};
                for (const char c : {source.front(), source.back()})
                    if (static_cast<unsigned char>(c) <= 0x20 || static_cast<unsigned char>(c) >= 0x7F) return false;
                at = end;
            } else {
                return false;
            }
        }
        if (entries_read == from) return false;
        ends[generators++] = held + static_cast<int64_t>(entries_read);
        // Room first, so that nothing is half done when memory runs out.
        probabilities.extend(1);
        first.extend(1);
        source_first.extend(1);
        source_text.append(reinterpret_cast<const uint8_t*>(source.data()), source.size());
        entry_target.grew(entries_read);
        entry_value.grew(entries_read);
        offset.grew(generators);
        probabilities.push_back(p);
        first.push_back(static_cast<int64_t>(offset.size()) - 1);
        source_first.push_back(static_cast<int64_t>(source_text.size()));
        any_mechanism = true;
        return true;
    }

    bool mechanism(std::string_view code, std::string_view source) {
        const Table* table = nullptr;
        nb::object probability;
        std::string_view rest;
        if (code.substr(0, 6) == "ERROR(") {
            const std::string_view inside = code.substr(6);
            const std::size_t closed = inside.find(')');
            if (closed == std::string_view::npos) return false;
            const Parsed* found = probability_value(inside.substr(0, closed));
            if (found == nullptr) return false;
            rest = inside.substr(closed + 1);
            if (arrays) return store_mechanism(rest, found->value, source);
            probability = found->made;
        } else {
            const std::string_view inside = code.substr(6);
            const std::size_t closed = inside.find(']');
            if (closed == std::string_view::npos) return false;
            const std::string_view name = inside.substr(0, closed);
            for (const Table& t : tables)
                if (t.name == name) table = &t;
            if (!table) return false;
            probability = table->probability;
            rest = inside.substr(closed + 1);
        }
        const auto bars = static_cast<Py_ssize_t>(std::count(rest.begin(), rest.end(), '|'));
        nb::object generators = steal_checked(PyList_New(bars + 1));
        Py_ssize_t kept = 0;
        int64_t chunks = 0;
        for (std::size_t start = 0;;) {
            const std::size_t bar = rest.find('|', start);
            std::string_view chunk = rest.substr(start, bar == std::string_view::npos ? bar : bar - start);
            if (table && strip(chunk) == "0") chunk = std::string_view();
            ++chunks;
            if (!read_generator(chunk)) return false;
            nb::object g = generator();
            if (table || PyDict_GET_SIZE(g.ptr())) PyList_SET_ITEM(generators.ptr(), kept++, g.release().ptr());
            if (bar == std::string_view::npos) break;
            start = bar + 1;
        }
        if (table && chunks != table->width) return false;
        any_mechanism = true;
        if (kept <= bars && PyList_SetSlice(generators.ptr(), kept, bars + 1, nullptr)) throw nb::python_error();
        if (!PyList_GET_SIZE(generators.ptr())) return true;     // read_from_file drops it
        auto* type = reinterpret_cast<PyTypeObject*>(cls.ptr());
        nb::object out = steal_checked(type->tp_new(type, empty_args.ptr(), nullptr));
        nb::object text = source.empty() ? empty_source : new_str(source);
        PyObject* values[4] = {probability.ptr(), generators.ptr(), text.ptr(), table ? table->table.ptr() : Py_None};
        for (int f = 0; f < 4; ++f)
            if (PyObject_SetAttr(out.ptr(), fields[f].ptr(), values[f])) throw nb::python_error();
        if (PyList_Append(mechanisms.ptr(), out.ptr())) throw nb::python_error();
        return true;
    }

    bool line(int64_t number, std::string_view raw) {
        if (arrays && has_dimension && raw.substr(0, 6) == "ERROR(" && written_mechanism(raw)) return true;
        const std::string_view stripped = strip(raw);
        if (stripped.empty() || stripped.front() == '#') return true;
        // Unicode spaces are spaces to str.strip and str.split, so only comments hold other characters.
        std::string_view rest = stripped;
        const std::string_view head = token(rest);
        if (!plain(head)) return false;
        if (head != "DIMENSION" && !has_dimension) return false;
        if (head == "DETECTOR" || head == "LOGICAL_OBSERVABLE") {
            const bool detector = head == "DETECTOR";
            const std::string_view name = token(rest);
            int64_t index;
            if (name.size() < 2 || name[0] != (detector ? 'D' : 'L') || !digits(name.substr(1), index))
                return false;
            const std::string_view label = strip(rest);
            if (!label.empty() && (static_cast<unsigned char>(label.front()) >= 0x80 ||
                                   static_cast<unsigned char>(label.back()) >= 0x80 ||
                                   (static_cast<unsigned char>(label.back()) < 0x20 && !space(label.back()))))
                return false;
            int64_t& largest = detector ? max_detector : max_observable;
            if (index > largest) largest = index;
            nb::object entry = nb::make_tuple(detector, index, new_str(label));
            if (PyList_Append(labels.ptr(), entry.ptr())) throw nb::python_error();
            return true;
        }
        const std::size_t hash = raw.find('#');
        const std::string_view code = strip(raw.substr(0, hash));
        if (!plain(code)) return false;
        if (head == "DIMENSION" || head == "DETECTORS" || head == "OBSERVABLES") {
            std::string_view fields_of = code;
            const std::string_view name = token(fields_of), value_text = token(fields_of);
            int64_t value;
            if (name != head || !token(fields_of).empty() || !digits(value_text, value)) return false;
            bool& seen = head == "DIMENSION" ? has_dimension : head == "DETECTORS" ? has_detectors
                                                                                   : has_observables;
            if (seen) return false;
            seen = true;
            if (head == "DIMENSION") {
                if (value < 2) return false;
                on_dimension(number, value);
                dimension = value;
                if (dimension >= kStoreDimension) no_store = true;
            } else if (head == "DETECTORS") {
                if (value > (int64_t{1} << 40)) return false;
                num_detectors = value;
            } else {
                if (value > (int64_t{1} << 40)) return false;
                num_observables = value;
            }
            return true;
        }
        if (head == "APPROXIMATE") {
            if (code != "APPROXIMATE" || approximate) return false;
            approximate = true;
            return true;
        }
        if (head == "TABLE") {
            no_store = true;
            if (arrays) return true;
            nb::object result = on_table(number, new_str(code), any_mechanism);
            nb::tuple t = nb::cast<nb::tuple>(result);
            tables.push_back({nb::cast<std::string>(t[0]), nb::object(t[1]), nb::object(t[2]),
                              nb::cast<int64_t>(t[3])});
            return true;
        }
        if (head.substr(0, 6) != "ERROR(" && head.substr(0, 6) != "ERROR[") return false;
        std::string_view source;
        if (hash != std::string_view::npos) {
            source = strip(raw.substr(hash + 1));
            // str.strip also removes Unicode spaces at the ends.
            if (!source.empty() && (static_cast<unsigned char>(source.front()) >= 0x80 ||
                                    static_cast<unsigned char>(source.back()) >= 0x80))
                return false;
        }
        return code.substr(0, 6) == head.substr(0, 6) && mechanism(code, source);
    }
};

// Reads the lines of `all`, the first of which is line `number` + 1. False where the Python loop has to
// read the text, or where reader.no_store is set.
bool read_lines(Reader& reader, std::string_view all, int64_t& number) {
    for (std::size_t start = 0; start < all.size();) {
        std::size_t end = all.find('\n', start);
        if (end == std::string_view::npos) end = all.size();
        if (!reader.line(++number, all.substr(start, end - start))) return false;
        if (reader.arrays && reader.no_store) return false;
        start = end + 1;
    }
    return true;
}

bool finished(const Reader& reader) {
    return reader.has_dimension && reader.max_detector < reader.num_detectors &&
           reader.max_observable < reader.num_observables;
}

nb::object result_of(Reader& reader, const nb::object& mechanisms) {
    return nb::make_tuple(reader.dimension, reader.num_detectors, reader.num_observables, reader.approximate,
                          reader.labels, mechanisms);
}

nb::object columns_of(Reader& reader) {
    // One after the other, so that each block is cut to its size before the next one is.
    nb::object made[7] = {reader.probabilities.numpy(), reader.first.numpy(),        reader.offset.numpy(),
                          reader.entry_target.numpy(),  reader.entry_value.numpy(), reader.source_first.numpy(),
                          reader.source_text.numpy()};
    return nb::make_tuple(made[0], made[1], made[2], made[3], made[4], made[5], made[6]);
}

// With `arrays`, the mechanisms are a tuple of the arrays of a ModelStore where one holds them.
nb::object read_dem(nb::handle text, nb::handle cls, nb::handle on_dimension, nb::handle on_table, bool arrays) {
    Py_ssize_t size = 0;
    const char* data = PyUnicode_AsUTF8AndSize(text.ptr(), &size);
    if (!data) {
        PyErr_Clear();
        return nb::none();
    }
    const std::string_view all(data, static_cast<std::size_t>(size));
    if (!PyType_Check(cls.ptr()) || other_line_break(all)) return nb::none();
    for (const bool stored : {true, false}) {
        if (stored && !arrays) continue;
        Reader reader;
        reader.cls = cls;
        reader.on_dimension = on_dimension;
        reader.on_table = on_table;
        reader.arrays = stored;
        int64_t number = 0;
        if (!read_lines(reader, all, number) || !finished(reader)) {
            if (stored && reader.no_store) continue;
            return nb::none();
        }
        return result_of(reader, stored ? columns_of(reader) : nb::object(reader.mechanisms));
    }
    return nb::none();
}

// Whether every byte is ASCII, and none but "\n" ends a line for str.splitlines.
bool ascii_lines(const char* data, std::size_t size) {
    unsigned bad = 0;
    for (std::size_t i = 0; i < size; ++i) {
        const auto c = static_cast<unsigned char>(data[i]);
        bad |= static_cast<unsigned>(c >= 0x80) | static_cast<unsigned>(c == '\r') |
               static_cast<unsigned>(c == 0x0B) | static_cast<unsigned>(c == 0x0C) |
               static_cast<unsigned>(static_cast<unsigned char>(c - 0x1C) < 3);
    }
    return bad == 0;
}

// `read_dem` with `arrays` of an open binary file, which is read block by block with its readinto, so
// that the text is never in memory as a whole. Returns (the first line, what read_dem returns), or None
// for all that is not ASCII, that a ModelStore does not hold or that `read_dem` returns None for.
nb::object read_dem_file(nb::handle file, nb::handle on_dimension) {
    const nb::object readinto = file.attr("readinto");
    Reader reader;
    reader.on_dimension = on_dimension;
    reader.arrays = true;
    std::vector<char> buffer(std::size_t{1} << 20);
    std::size_t held = 0;
    int64_t number = 0;
    nb::object first_line;
    for (bool more = true; more;) {
        if (PyErr_CheckSignals()) throw nb::python_error();
        if (held == buffer.size()) buffer.resize(2 * buffer.size());      // a line longer than the buffer
        const nb::object view = steal_checked(PyMemoryView_FromMemory(
            buffer.data() + held, static_cast<Py_ssize_t>(buffer.size() - held), PyBUF_WRITE));
        const nb::object got = readinto(view);
        // Python code must not write to the buffer through the view later.
        view.attr("release")();
        const auto n = nb::cast<int64_t>(got);
        if (n < 0 || static_cast<std::size_t>(n) > buffer.size() - held) return nb::none();
        if (!ascii_lines(buffer.data() + held, static_cast<std::size_t>(n))) return nb::none();
        more = n > 0;
        held += static_cast<std::size_t>(n);
        std::size_t whole = held;                                          // the bytes up to the last line break
        while (more && whole > 0 && buffer[whole - 1] != '\n') --whole;
        if (whole == 0) continue;
        const std::string_view text(buffer.data(), whole);
        if (!first_line.is_valid()) first_line = new_str(text.substr(0, text.find('\n')));
        if (!read_lines(reader, text, number)) return nb::none();
        held -= whole;
        std::memmove(buffer.data(), buffer.data() + whole, held);
    }
    if (!finished(reader)) return nb::none();
    return nb::make_tuple(first_line, result_of(reader, columns_of(reader)));
}

}  // namespace

void bind_text_read(nb::module_& m) { 
    m.def("read_dem", &read_dem, nb::arg("text"), nb::arg("cls"), nb::arg("on_dimension"), nb::arg("on_table"),
          nb::arg("arrays") = false);
    m.def("read_dem_file", &read_dem_file, nb::arg("file"), nb::arg("on_dimension"));
 }

}  // namespace sdim_native
