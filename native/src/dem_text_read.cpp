// The native reader of Stim's detector error model text, for sdim._dem_files.read_model.
//
// One pass over the bytes fills the arrays of a sdim._model_store.ModelStore. An instruction is written out where
// it stands, and the "}" of a repeat block copies the rows that the block wrote, with its detectors shifted. The
// reader returns None for any text it is not certain of. The Python loop then reads the whole text again and takes
// it or refuses it with its own message and line number, so no error is worded here, and a line is taken here only
// if that loop takes it with the same result.
#include <nanobind/nanobind.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "numpy_out.hpp"
#include "signals.hpp"
#include "text_write.hpp"
#include "xdem_text.hpp"

namespace nb = nanobind;

namespace sdim_native {
namespace {

// A text for the Python loop.
struct Bail {};

// An observable's entry until the number of detectors is known. Detectors sort before it.
constexpr int64_t kObservable = int64_t{1} << 40;
// An error with more targets than this is left to the Python loop, since its sort could not be interrupted.
constexpr std::size_t kMaxTargets = std::size_t{1} << 20;
// Rows copied between two calls of Signals::work.
constexpr std::size_t kPiece = std::size_t{1} << 16;

// The ASCII characters that str.strip and str.split take as space, without the rare ones: at those the text bails.
bool space(char c) { return c == ' ' || c == '\t' || c == '\r'; }
bool digit(char c) { return c >= '0' && c <= '9'; }
bool letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; }

enum class Name { Error, Detector, Observable, Shift, Repeat };

// The rows and the tags as they are written out.
struct Rows {
    std::vector<double> probability;      // of the mechanism, 2 min(p, 1 - p)
    std::vector<uint8_t> invert;
    std::vector<int64_t> offset{0};
    std::vector<int64_t> target;
    std::vector<int32_t> tag;             // of each error, empty while no error has one; -1 for none
    struct Label {
        int64_t index;                    // with kObservable for an observable
        int32_t tag;
    };
    std::vector<Label> labels;            // the tags of the detector and logical_observable lines, in their order
    std::vector<std::string> tags;
};

class Reader {
public:
    Reader(std::string_view text, int64_t limit) : at_(text.data()), end_(at_ + text.size()), limit_(limit) {
        // Most lines of a large model are errors of two or three targets.
        const std::size_t rows = text.size() / 40;
        rows_.probability.reserve(rows);
        rows_.invert.reserve(rows);
        rows_.offset.reserve(rows + 1);
        rows_.target.reserve(text.size() / 12);
    }

    void read() {
        const char* seen = at_;
        while (at_ != end_) {
            const char c = *at_;
            if (c == '\n' || space(c)) {
                ++at_;
            } else if (c == '#') {
                skip_comment();
            } else if (c == '}') {
                ++at_;
                close();
            } else {
                instruction();
            }
            signals_.work(static_cast<std::size_t>(at_ - seen));
            seen = at_;
        }
        if (!open_.empty()) throw Bail{};
        const int64_t detectors = num_detectors();
        for (std::size_t i = 0; i < rows_.target.size(); i += kPiece) {
            const std::size_t stop = std::min(rows_.target.size(), i + kPiece);
            for (std::size_t j = i; j < stop; ++j) {
                int64_t& t = rows_.target[j];
                t = (t & (kObservable - 1)) + (t & kObservable ? detectors : 0);
            }
            signals_.work(stop - i);
        }
    }

    int64_t num_detectors() const { return largest_detector_ + 1; }
    int64_t num_observables() const { return largest_observable_ + 1; }
    Rows& rows() { return rows_; }

private:
    // A repeat block that is open: its count, and what stood before it.
    struct Block {
        int64_t count, instructions, shift, largest_detector;
        std::size_t errors, targets, labels;
    };

    void skip_comment() {
        const void* stop = std::memchr(at_, '\n', static_cast<std::size_t>(end_ - at_));
        at_ = stop ? static_cast<const char*>(stop) : end_;
    }

    void skip_space() {
        while (at_ != end_ && space(*at_)) ++at_;
    }

    Name name() {
        const char* start = at_;
        while (at_ != end_ && letter(*at_)) ++at_;
        const std::string_view word(start, static_cast<std::size_t>(at_ - start));
        auto is = [&](std::string_view other) {
            return word.size() == other.size() &&
                   std::equal(word.begin(), word.end(), other.begin(), [](char a, char b) { return lower(a) == b; });
        };
        if (is("error")) return Name::Error;
        if (is("detector")) return Name::Detector;
        if (is("shift_detectors")) return Name::Shift;
        if (is("logical_observable")) return Name::Observable;
        if (is("repeat")) return Name::Repeat;
        throw Bail{};
    }

    // The tag at "[", or -1 for an empty one, as sdim._tags._unescaped reads it.
    int32_t tag() {
        const char* start = ++at_;
        while (at_ != end_ && *at_ != ']' && *at_ != '\n') ++at_;
        if (at_ == end_ || *at_ != ']') throw Bail{};
        const std::string_view raw(start, static_cast<std::size_t>(at_++ - start));
        if (raw.empty()) return -1;
        const auto found = tag_of_.find(raw);
        if (found != tag_of_.end()) return found->second;
        std::string text;
        for (std::size_t i = 0; i < raw.size(); ++i) {
            if (raw[i] != '\\') {
                text.push_back(raw[i]);
                continue;
            }
            if (++i == raw.size()) throw Bail{};
            switch (raw[i]) {
                case 'n': text.push_back('\n'); break;
                case 'r': text.push_back('\r'); break;
                case 'B': text.push_back('\\'); break;
                case 'C': text.push_back(']'); break;
                default: throw Bail{};
            }
        }
        rows_.tags.push_back(std::move(text));
        const auto made = static_cast<int32_t>(rows_.tags.size() - 1);
        tag_of_.emplace(raw, made);
        return made;
    }

    // Moves past a decimal number that float() takes: an optional sign, digits with at most one point, and an exponent.
    std::string_view number() {
        const char* start = at_;
        auto digits = [&] {
            const char* first = at_;
            while (at_ != end_ && digit(*at_)) ++at_;
            return at_ != first;
        };
        auto sign = [&] {
            if (at_ != end_ && (*at_ == '+' || *at_ == '-')) ++at_;
        };
        sign();
        bool any = digits();
        if (at_ != end_ && *at_ == '.') {
            ++at_;
            any |= digits();
        }
        if (!any) throw Bail{};
        if (at_ != end_ && (*at_ == 'e' || *at_ == 'E')) {
            ++at_;
            sign();
            if (!digits()) throw Bail{};
        }
        return {start, static_cast<std::size_t>(at_ - start)};
    }

    // float() of a text that number() gave.
    double value_of(std::string_view text) {
        auto& slot = seen_.slots[std::hash<std::string_view>{}(text) % seen_.slots.size()];
        if (slot.token == text) return slot.value;
        double value = 0;
        if (text.size() > 100) throw Bail{};
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
        const std::string_view plain = text.front() == '+' ? text.substr(1) : text;
        const auto parsed = std::from_chars(plain.data(), plain.data() + plain.size(), value);
        if (parsed.ec != std::errc{} || parsed.ptr != plain.data() + plain.size()) throw Bail{};
#else
        const std::string copy(text);
        nb::gil_scoped_acquire locked;
        value = PyOS_string_to_double(copy.c_str(), nullptr, nullptr);
        if (value == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            throw Bail{};
        }
#endif
        slot = {text, value};
        return value;
    }

    // The numbers at "(": how many there are, and the text of the first.
    std::size_t numbers(std::string_view& first) {
        ++at_;
        skip_space();
        if (at_ != end_ && *at_ == ')') {
            ++at_;
            return 0;
        }
        for (std::size_t n = 1;; ++n) {
            skip_space();
            const std::string_view one = number();
            if (n == 1) first = one;
            skip_space();
            if (at_ == end_ || (*at_ != ',' && *at_ != ')')) throw Bail{};
            if (*at_++ == ')') return n;
        }
    }

    // Moves to the next target of the instruction. False at its end: a line break, a comment, a brace or the text's end.
    bool target() {
        const char* before = at_;
        skip_space();
        if (at_ == end_ || *at_ == '\n' || *at_ == '#' || *at_ == '{' || *at_ == '}') return false;
        if (at_ == before) throw Bail{};
        return true;
    }

    // The whole number at the cursor, which ends its target.
    int64_t whole() {
        const char* start = at_;
        int64_t value = 0;
        while (at_ != end_ && digit(*at_)) {
            if (at_ - start == 18) throw Bail{};
            value = value * 10 + (*at_++ - '0');
        }
        if (at_ == start) throw Bail{};
        return value;
    }

    // The detector, with the shift, or the observable at the cursor.
    int64_t index() {
        const char kind = lower(*at_++);
        const int64_t value = whole();
        if (kind == 'l') {
            if (value >= limit_) throw Bail{};
            largest_observable_ = std::max(largest_observable_, value);
            return value | kObservable;
        }
        if (kind != 'd' || value >= limit_ - shift_) throw Bail{};
        largest_detector_ = std::max(largest_detector_, value + shift_);
        return value + shift_;
    }

    void instruction() {
        const Name what = name();
        int32_t label = -1;
        if (at_ != end_ && *at_ == '[') {
            label = tag();
            const char* after = at_;
            skip_space();
            if (at_ == end_ || *at_ != '(') at_ = after;
        }
        const bool given = at_ != end_ && *at_ == '(';
        std::string_view first;
        const std::size_t count = given ? numbers(first) : 0;
        if (what == Name::Error) {
            if (!given || count > 1) throw Bail{};
            error(count ? value_of(first) : 0.0, label);
        } else {
            if (given && (what == Name::Observable || what == Name::Repeat)) throw Bail{};
            if (!target()) throw Bail{};
            if (what == Name::Shift || what == Name::Repeat) {
                const int64_t value = whole();
                if (target()) throw Bail{};
                if (what == Name::Repeat) {
                    if (at_ == end_ || *at_ != '{') throw Bail{};
                    ++at_;
                    if (value == 0) ++never_;
                    open_.push_back({value, instructions_, shift_, largest_detector_, rows_.probability.size(),
                                     rows_.target.size(), rows_.labels.size()});
                    // From here the largest detector of the block.
                    largest_detector_ = -1;
                    return;
                }
                // At the limit no detector is taken any more, so a larger shift says nothing else.
                shift_ = std::min(limit_, shift_ + value);
            } else {
                const int64_t one = index();
                if ((one >= kObservable) != (what == Name::Observable) || target()) throw Bail{};
                if (label >= 0) rows_.labels.push_back({one, label});
            }
        }
        if (at_ != end_ && *at_ != '\n' && *at_ != '#') throw Bail{};
        if (++instructions_ > limit_) throw Bail{};
    }

    void error(double p, int32_t label) {
        if (!(p >= 0 && p <= 1)) throw Bail{};
        const std::size_t before = rows_.target.size();
        bool separated = true;                 // whether a target must come next for "^" to stand between two
        bool any = false;
        while (target()) {
            if (*at_ == '^') {
                if (separated) throw Bail{};
                separated = true;
                ++at_;
            } else {
                rows_.target.push_back(index());
                if (rows_.target.size() - before > kMaxTargets) throw Bail{};
                separated = false;
            }
            any = true;
        }
        if (any && separated) throw Bail{};
        settle(before);
        rows_.offset.push_back(static_cast<int64_t>(rows_.target.size()));
        rows_.probability.push_back(2.0 * std::min(p, 1.0 - p));
        rows_.invert.push_back(p > 0.5);
        if (label >= 0 && rows_.tag.empty()) rows_.tag.assign(rows_.probability.size() - 1, -1);
        if (label >= 0 || !rows_.tag.empty()) rows_.tag.push_back(label);
    }

    // Sorts the targets of one error and drops those that it flips an even number of times.
    void settle(std::size_t before) {
        auto& t = rows_.target;
        const auto start = t.begin() + static_cast<std::ptrdiff_t>(before);
        if (std::adjacent_find(start, t.end(), [](int64_t a, int64_t b) { return a >= b; }) == t.end()) return;
        std::sort(start, t.end());
        auto out = start;
        for (auto i = start; i != t.end();) {
            auto j = i;
            while (j != t.end() && *j == *i) ++j;
            if ((j - i) % 2) *out++ = *i;
            i = j;
        }
        t.erase(out, t.end());
    }

    // The "}" of a block: its rows are there once, and are copied count - 1 times or dropped.
    void close() {
        if (open_.empty()) throw Bail{};
        const Block block = open_.back();
        open_.pop_back();
        const int64_t written = instructions_ - block.instructions, moved = shift_ - block.shift;
        if (block.count == 0) {
            --never_;
            instructions_ = block.instructions;
            shift_ = block.shift;
            largest_detector_ = block.largest_detector;
            rows_.probability.resize(block.errors);
            rows_.invert.resize(block.errors);
            rows_.offset.resize(block.errors + 1);
            rows_.target.resize(block.targets);
            rows_.labels.resize(block.labels);
            if (!rows_.tag.empty()) rows_.tag.resize(block.errors);
            return;
        }
        if (written != 0 && block.count > 1) {
            if (block.count > limit_ || written > (limit_ - block.instructions) / block.count) throw Bail{};
            const int64_t more = block.count - 1;
            if (largest_detector_ >= 0) {
                largest_detector_ += more * moved;
                if (largest_detector_ >= limit_) throw Bail{};
            }
            instructions_ += more * written;
            shift_ = std::min(limit_, shift_ + more * moved);
            // An open block with count 0 drops these rows at its end, so they are only counted.
            if (never_ == 0) copy(block, static_cast<std::size_t>(more), moved);
        }
        largest_detector_ = std::max(largest_detector_, block.largest_detector);
    }

    // `write` of each row from `from` to `size`, `more` times over: (new row, old row, number of the copy).
    template <typename T, typename Write>
    void repeat(std::vector<T>& column, std::size_t from, std::size_t more, Write write) {
        const std::size_t size = column.size(), rows = size - from;
        if (rows == 0) return;
        if (more > (column.max_size() - size) / rows) throw std::bad_alloc();
        column.reserve(size + rows * more);
        for (std::size_t k = 1; k <= more; ++k)
            for (std::size_t i = 0; i < rows; i += kPiece) {
                const std::size_t stop = std::min(rows, i + kPiece);
                for (std::size_t j = i; j < stop; ++j) column.push_back(write(column[from + j], static_cast<int64_t>(k)));
                signals_.work((stop - i) * sizeof(T));
            }
    }

    void copy(const Block& block, std::size_t more, int64_t moved) {
        const auto entries = static_cast<int64_t>(rows_.target.size() - block.targets);
        auto same = [](auto value, int64_t) { return value; };
        auto shifted = [moved](int64_t t, int64_t k) { return t >= kObservable ? t : t + k * moved; };
        repeat(rows_.probability, block.errors, more, same);
        repeat(rows_.invert, block.errors, more, same);
        repeat(rows_.offset, block.errors + 1, more, [entries](int64_t v, int64_t k) { return v + k * entries; });
        repeat(rows_.target, block.targets, more, shifted);
        if (!rows_.tag.empty()) repeat(rows_.tag, block.errors, more, same);
        repeat(rows_.labels, block.labels, more,
               [&](Rows::Label l, int64_t k) { return Rows::Label{shifted(l.index, k), l.tag}; });
    }

    const char* at_;
    const char* end_;
    int64_t limit_;
    int64_t instructions_ = 0, shift_ = 0;
    int64_t largest_detector_ = -1;            // of the innermost open block
    int64_t largest_observable_ = -1;          // Stim counts those of blocks that are never run too
    std::vector<Block> open_;
    std::size_t never_ = 0;  // open blocks with count 0
    std::unordered_map<std::string_view, int32_t> tag_of_;
    XdemProbabilities seen_;
    Signals signals_;
    Rows rows_;
};

void check(int code) {
    if (code < 0) throw nb::python_error();
}

nb::object steal_checked(PyObject* object) {
    if (!object) throw nb::python_error();
    return nb::steal(object);
}

// (detectors, observables, the columns of the store, invert, the tag of each error or None for no tags,
// detector_tags, observable_tags), or None for a text that the Python loop has to read.
nb::object read_stim_model(nb::handle text, int64_t limit) {
    if (!PyUnicode_Check(text.ptr()) || limit < 1 || limit > int64_t{1} << 31) return nb::none();
    Py_ssize_t size = 0;
    const char* data = PyUnicode_AsUTF8AndSize(text.ptr(), &size);
    if (!data) {
        if (PyErr_ExceptionMatches(PyExc_MemoryError)) throw nb::python_error();
        PyErr_Clear();                         // a lone surrogate
        return nb::none();
    }
    try {
        Reader reader({data, static_cast<std::size_t>(size)}, limit);
        std::vector<int64_t> first;
        {
            nb::gil_scoped_release released;
            reader.read();
            first.resize(reader.rows().probability.size() + 1);
            for (std::size_t i = 0; i < first.size(); ++i) first[i] = static_cast<int64_t>(i);
        }
        Rows& rows = reader.rows();
        std::vector<nb::object> strings;
        for (const std::string& tag : rows.tags) {
            strings.push_back(steal_checked(PyUnicode_DecodeUTF8(tag.data(), static_cast<Py_ssize_t>(tag.size()), nullptr)));
            if (strings.size() % kPiece == 0) check(PyErr_CheckSignals());
        }
        nb::object tags = nb::none();
        if (!rows.tag.empty()) {
            tags = steal_checked(PyList_New(static_cast<Py_ssize_t>(rows.tag.size())));
            for (std::size_t i = 0; i < rows.tag.size(); ++i) {
                const int32_t k = rows.tag[i];
                PyList_SET_ITEM(tags.ptr(), static_cast<Py_ssize_t>(i),
                                (k < 0 ? nb::none() : strings[static_cast<std::size_t>(k)]).release().ptr());
            }
        }
        nb::dict detector_tags, observable_tags;
        for (std::size_t i = 0; i < rows.labels.size(); ++i) {
            const auto [index, k] = rows.labels[i];
            nb::object key = steal_checked(PyLong_FromLongLong(index & (kObservable - 1)));
            check(PyDict_SetItem((index >= kObservable ? observable_tags : detector_tags).ptr(), key.ptr(),
                                 strings[static_cast<std::size_t>(k)].ptr()));
            if (i % kPiece == kPiece - 1) check(PyErr_CheckSignals());
        }
        const int64_t detectors = reader.num_detectors(), observables = reader.num_observables();
        return nb::make_tuple(detectors, observables, numpy_array(std::move(rows.probability)),
                              numpy_array(std::move(first)), numpy_array(std::move(rows.offset)),
                              numpy_array(std::move(rows.target)), numpy_bools(std::move(rows.invert)), tags,
                              detector_tags, observable_tags);
    } catch (const Bail&) {
        return nb::none();
    } catch (const Raised&) {
        nb::raise_python_error();
    } catch (const std::length_error&) {
        throw std::bad_alloc();
    }
}

}  // namespace

void bind_dem_text_read(nb::module_& m) { m.def("read_stim_model", &read_stim_model, nb::arg("text"), nb::arg("limit")); }

}  // namespace sdim_native
