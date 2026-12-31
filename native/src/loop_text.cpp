// The ERROR lines of a model with a long loop, piece by piece, for a hash of its text (sdim._core_errors). They are read off the
// texts of the same circuit with a few passes of the loop and with one more: one pass of lines, whose numbers of detectors and
// of operations grow by the same amount with each pass. native/core-error-model.md says why more passes go on like that.
#include <nanobind/nanobind.h>
#include <nanobind/stl/string_view.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "model_store.hpp"
#include "text_write.hpp"

namespace nb = nanobind;

namespace sdim_native {
namespace {

using Lines = std::vector<std::string_view>;    // each without its line break

// A stretch of text with the numbers in it that grow. They are those behind a D before the comment of a line, which are
// detectors, and those between the @ and the : of a source, which count operations.
struct Pattern {
    struct Number {
        std::size_t text;       // the bytes in front of it since the last number
        int64_t value;
        bool detector;
    };
    std::string bytes;          // everything but the numbers
    std::vector<Number> numbers;
    std::size_t behind = 0;     // the bytes behind the last number

    // False for a text that this can't move: a number of more than 18 digits, or one that is not written as write_int does.
    bool add(std::string_view line) {
        const std::size_t comment = std::min(line.find(" # "), line.size());
        for (std::size_t i = 0; i < line.size();) {
            const char c = line[i++];
            bytes.push_back(c);
            ++behind;
            const bool detector = i <= comment;
            if (c != (detector ? 'D' : '@')) continue;
            std::size_t end = i;
            int64_t value = 0;
            for (; end < line.size() && line[end] >= '0' && line[end] <= '9' && end - i < 19; ++end) value = 10 * value + (line[end] - '0');
            const char next = end < line.size() ? line[end] : '\0';
            if (end == i || end - i > 18 || (line[i] == '0' && end > i + 1) || next != (detector ? '=' : ':')) return false;
            numbers.push_back({behind, value, detector});
            behind = 0;
            i = end;
        }
        return true;
    }

    void write(std::string& out, int64_t detectors, int64_t operations) const {
        const std::size_t before = out.size();
        out.resize(before + bytes.size() + 20 * numbers.size());
        char* at = out.data() + before;
        const char* from = bytes.data();
        for (const Number& number : numbers) {
            at = std::copy_n(from, number.text, at);
            from += number.text;
            write_int(at, number.value + (number.detector ? detectors : operations));
        }
        at = std::copy_n(from, behind, at);
        out.resize(static_cast<std::size_t>(at - out.data()));
    }
};

// The number between an @ and a : that is the largest of these lines, or -1.
int64_t last_operation(const Lines& lines) {
    int64_t most = -1;
    for (const std::string_view line : lines) {
        for (std::size_t i = line.find('@'); i != std::string_view::npos; i = line.find('@', i + 1)) {
            int64_t value = 0;
            std::size_t end = i + 1;
            for (; end < line.size() && line[end] >= '0' && line[end] <= '9' && end - i < 19; ++end) value = 10 * value + (line[end] - '0');
            if (end > i + 1) most = std::max(most, value);
        }
    }
    return most;
}

Lines lines_of(std::string_view text) {
    Lines out;
    for (std::size_t at = 0; at < text.size();) {
        const std::size_t end = std::min(text.find('\n', at), text.size());
        out.push_back(text.substr(at, end - at));
        at = end + 1;
    }
    return out;
}

// Appends a line and its line break as they stand inside a JSON string. False for a character that json.dumps writes otherwise.
bool escaped(std::string_view line, std::string& out) {
    for (const char c : line)
        if (c < 0x20 || c > 0x7E || c == '"' || c == '\\') return false;
    out.append(line).append("\\n");
    return true;
}

class LoopText {
public:
    // `few` and `more` are the ERROR lines of the model with some passes and with one more, which has `detectors` more
    // detectors. `passes` is how many passes the whole model has more than `few`.
    LoopText(std::string_view few, std::string_view more, int64_t detectors, int64_t passes)
        : detectors_(detectors), passes_(passes) {
        fits = passes >= 1 && detectors >= 0 && detectors < kMost / passes && make(lines_of(few), lines_of(more));
        parts_.resize(fits ? parts_.size() : 0);
    }

    bool fits = false;

    // The next bytes of the text, at least `size` of them unless it ends. Empty at the end.
    std::string next(std::size_t size) {
        std::string out;
        while (out.size() < size && part_ < parts_.size()) {
            const Part& part = parts_[part_];
            if (pass_ < 0) {
                out += part.before;
                pass_ = 0;
            } else if (pass_ < passes_ && !part.period.bytes.empty()) {
                part.period.write(out, pass_ * detectors_, pass_ * operations_);
                ++pass_;
            } else {
                part.behind.write(out, passes_ * detectors_, passes_ * operations_);
                pass_ = -1;
                ++part_;
            }
        }
        return out;
    }

private:
    static constexpr int64_t kMost = int64_t{1} << 40;
    struct Part {
        std::string before;
        Pattern period, behind;
    };

    bool make(const Lines& few, const Lines& more) {
        const int64_t last = last_operation(few), later = last_operation(more);
        operations_ = last < 0 ? 0 : later - last;
        if (operations_ < 0 || operations_ >= kMost / passes_) return false;
        // from_circuit writes the lines with one generator first and those with several behind them.
        const auto wide = [](std::string_view line) { return line.substr(0, line.find(" # ")).find('|') != std::string_view::npos; };
        const auto cut = [&](const Lines& lines) {
            return static_cast<std::size_t>(std::find_if(lines.begin(), lines.end(), wide) - lines.begin());
        };
        const std::size_t a = cut(few), b = cut(more);
        return stretch({few.begin(), few.begin() + static_cast<std::ptrdiff_t>(a)}, {more.begin(), more.begin() + static_cast<std::ptrdiff_t>(b)}) &&
               stretch({few.begin() + static_cast<std::ptrdiff_t>(a), few.end()}, {more.begin() + static_cast<std::ptrdiff_t>(b), more.end()});
    }

    // Finds the pass that `more` has more than `few`, and checks that it is like the two before it and the rest is the rest of
    // `few`, all moved by one pass.
    bool stretch(const Lines& few, const Lines& more) {
        if (more.size() < few.size()) return false;
        const std::size_t added = more.size() - few.size();
        const auto same = static_cast<std::size_t>(std::mismatch(few.begin(), few.end(), more.begin()).first - few.begin());
        Part part;
        std::string line;
        const auto put = [&](std::string_view text, Pattern& to) {
            line.clear();
            return escaped(text, line) && to.add(line);
        };
        for (std::size_t i = 0; i < same; ++i)
            if (!escaped(few[i], part.before)) return false;
        for (std::size_t i = same; i < same + added; ++i)
            if (!put(more[i], part.period)) return false;
        std::string want, got;
        if (added) {
            // The two passes before it have to be the same, one pass earlier each.
            if (same < 2 * added) return false;
            Pattern before;
            for (std::size_t i = same - 2 * added; i < same; ++i)
                if (!put(few[i], before) || !escaped(more[i + added], want)) return false;
            before.write(got, detectors_, operations_);
            if (got != want) return false;
            got.clear();
            want.clear();
        }
        for (std::size_t i = same; i < few.size(); ++i)
            if (!put(few[i], part.behind) || !escaped(more[i + added], want)) return false;
        part.behind.write(got, detectors_, operations_);
        if (got != want) return false;
        parts_.push_back(std::move(part));
        return true;
    }

    int64_t detectors_, passes_, operations_ = 0;
    std::vector<Part> parts_;
    std::size_t part_ = 0;
    int64_t pass_ = -1;
};

}  // namespace

void bind_loop_text(nb::module_& m) {
    nb::class_<LoopText>(m, "LoopText")
        .def(nb::init<std::string_view, std::string_view, int64_t, int64_t>())
        .def_ro("fits", &LoopText::fits)
        .def("next", [](LoopText& self, std::size_t size) {
            std::string out;
            {
                nb::gil_scoped_release released;
                out = self.next(size);
            }
            return nb::bytes(out.data(), out.size());
        });
}

}  // namespace sdim_native
