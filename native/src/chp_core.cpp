// The circuit object of the engines from the text of a .chp file, in one pass and without a Python object for each gate.
//
// A line is a gate name, up to two indices and the rest. Lines of one kind differ only in the indices, and Python reads one
// line of each kind, with the reader and the checks of read_circuit. A sum of records is read here. Everything else, such as
// a line that is refused, leaves the file to read_circuit's way through the store.
#include "circuit_core.hpp"
#include "core_engines.hpp"
#include "sum_texts.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I32 = std::int32_t;
using I64 = std::int64_t;

struct Line {
    std::string_view whole, name, rest;     // without the newline. rest: from the first word that isn't an index
    int qudits = 0;
    I32 qudit[2] = {0, 0};
};

// The next line. False if it isn't laid out like the others; an empty name is a line with nothing in it.
bool next_line(const char*& p, const char* end, Line& line) {
    const char* const start = p;
    const auto* stop = static_cast<const char*>(std::memchr(p, '\n', static_cast<std::size_t>(end - p)));
    if (stop == nullptr) stop = end;
    p = stop == end ? end : stop + 1;
    line.whole = {start, static_cast<std::size_t>(stop - start)};
    line.name = line.rest = {};
    line.qudits = 0;
    if (start == stop || *start == '#') return true;
    const char* at = start;
    while (at < stop && ((*at >= 'A' && *at <= 'Z') || *at == '_' || (*at >= '0' && *at <= '9'))) ++at;
    if (at == start || (at < stop && *at != ' ')) return false;
    line.name = {start, static_cast<std::size_t>(at - start)};
    while (at < stop) {
        ++at;       // the space
        const char* digit = at;
        I32 value = 0;
        while (digit < stop && *digit >= '0' && *digit <= '9' && digit - at < 9) value = 10 * value + (*digit++ - '0');
        if (digit == at || (digit < stop && *digit != ' ')) {
            line.rest = {at, static_cast<std::size_t>(stop - at)};
            return true;
        }
        if (line.qudits == 2) return false;
        line.qudit[line.qudits++] = value;
        at = digit;
    }
    return true;
}

class Kinds {
public:
    static constexpr I32 kNew = -1, kDetector = -2, kObservable = -3, kNothing = -4;
    struct Entry {
        std::string_view name, rest;
        int qudits;
        I32 kind = kNew;
        std::size_t next = 0;   // the entry of the line that came after it the last time
    };

    Kinds() : slots_(256, 0) { entries_.reserve(64); }

    // The entry of a line, with kNew if it is the first one. The rest of a sum counts up to its text only.
    Entry& of(const Line& line, std::string_view rest) {
        if (last_ < entries_.size()) {
            const std::size_t guess = entries_[last_].next;
            if (same(entries_[guess], line, rest)) {
                last_ = guess;
                return entries_[guess];
            }
        }
        if (2 * entries_.size() >= slots_.size()) grow();
        std::size_t slot = hash(line.name, rest, line.qudits) & (slots_.size() - 1);
        while (slots_[slot] != 0 && !same(entries_[slots_[slot] - 1], line, rest)) slot = (slot + 1) & (slots_.size() - 1);
        if (slots_[slot] == 0) {
            entries_.push_back({line.name, rest, line.qudits});
            entries_.back().next = entries_.size() - 1;
            slots_[slot] = entries_.size();
        }
        const std::size_t found = slots_[slot] - 1;
        if (last_ < entries_.size()) entries_[last_].next = found;
        last_ = found;
        return entries_[found];
    }

private:
    static bool same(const Entry& e, const Line& line, std::string_view rest) {
        return e.qudits == line.qudits && e.name == line.name && e.rest == rest;
    }
    static std::uint64_t hash(std::string_view name, std::string_view rest, int qudits) {
        auto h = static_cast<std::uint64_t>(qudits);
        for (const std::string_view part : {name, rest}) {
            for (std::size_t i = 0; i < part.size(); i += 8) {
                std::uint64_t word = 0;
                std::memcpy(&word, part.data() + i, std::min<std::size_t>(8, part.size() - i));
                h = sum_texts::mix(h ^ word);
            }
            h = sum_texts::mix(h ^ part.size());
        }
        return h;
    }
    void grow() {
        slots_.assign(2 * slots_.size(), 0);
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            std::size_t slot = hash(e.name, e.rest, e.qudits) & (slots_.size() - 1);
            while (slots_[slot] != 0) slot = (slot + 1) & (slots_.size() - 1);
            slots_[slot] = i + 1;
        }
    }

    std::vector<Entry> entries_;
    std::vector<std::size_t> slots_;        // the index of an entry plus one, 0 for none
    std::size_t last_ = static_cast<std::size_t>(-1);
};

constexpr std::string_view kSum = "expr=\"";

// 1 + the largest index, at least `least`, or -1 for text that has other lines.
I64 qudits_of(const char* p, const char* end, I64 least) {
    Line line;
    while (p < end) {
        if (!next_line(p, end, line)) return -1;
        for (int i = 0; i < line.qudits; ++i) least = std::max<I64>(least, I64{line.qudit[i]} + 1);
    }
    return least;
}

// The object, or null. `short_of` says that an index is beyond n.
std::shared_ptr<CircuitCore> read(const char* p, const char* end, I64 n, I64 q, nb::handle kind_of, bool& short_of) {
    auto core = std::make_shared<CircuitCore>(n, q);
    Kinds kinds;
    thread_local sum_texts::Texts texts;
    texts.start(1 << 11, q);
    std::vector<sum_texts::Term> terms;
    std::vector<I32> words, records, sum;
    I32 open = Kinds::kNew;     // the kind of the words that wait
    const auto flush = [&] {
        if (!words.empty()) core->append(open, words.data(), static_cast<I64>(words.size()));
        words.clear();
        open = Kinds::kNew;
    };
    Line line;
    while (p < end) {
        if (!next_line(p, end, line)) return nullptr;
        if (line.name.empty()) continue;
        // A sum is one text in quotes and nothing behind it.
        const bool quoted = line.qudits == 0 && line.rest.size() > kSum.size() && line.rest.substr(0, kSum.size()) == kSum;
        std::string_view text;
        if (quoted) {
            text = line.rest.substr(kSum.size());
            if (text.back() != '"') return nullptr;
            text.remove_suffix(1);
        }
        Kinds::Entry& entry = kinds.of(line, quoted ? kSum : line.rest);
        if (entry.kind == Kinds::kNew) {
            const nb::object whole = nb::steal(PyUnicode_DecodeUTF8(line.whole.data(), static_cast<Py_ssize_t>(line.whole.size()), nullptr));
            if (!whole.is_valid()) throw nb::python_error();
            const nb::object found = kind_of(whole);
            if (found.is_none()) return nullptr;
            CoreKind k;
            k.gate = nb::cast<I32>(found[0]);
            if (nb::cast<int>(found[2]) != line.qudits) return nullptr;       // an index in the rest
            const bool is_sum = k.gate == kCoreDetector || k.gate == kCoreObservable;
            if (is_sum != quoted) return nullptr;
            if (is_sum) {
                entry.kind = k.gate == kCoreDetector ? Kinds::kDetector : Kinds::kObservable;
            } else if (k.gate == kCoreTick) {
                entry.kind = Kinds::kNothing;
            } else {
                if (line.qudits == 0) return nullptr;
                k.shape = line.qudits == 2 ? CoreShape::two : CoreShape::one;
                const nb::object rest = found[1];
                const auto channel = nb::cast<std::string>(rest[0]);
                k.channel = channel.empty() ? char{0} : channel[0];
                k.p = nb::cast<double>(rest[1]);
                k.factor = nb::cast<std::uint32_t>(rest[2]);
                k.inverse = nb::cast<std::uint32_t>(rest[3]);
                k.slot = nb::cast<I32>(rest[4]);
                entry.kind = core->kind_index(k);
            }
        }
        for (int i = 0; i < line.qudits; ++i) {
            if (line.qudit[i] >= n) {
                short_of = true;
                return nullptr;
            }
        }
        if (entry.kind >= 0) {
            if (entry.kind != open) {
                flush();
                open = entry.kind;
            }
            words.insert(words.end(), line.qudit, line.qudit + line.qudits);
        } else if (entry.kind == Kinds::kNothing) {      // a TICK, which no engine reads, but it counts as an instruction
            flush();
            CoreKind tick;
            tick.gate = kCoreTick;
            core->append(core->kind_index(tick), nullptr, 0);
        } else {
            flush();
            const I64 seen = core->totals().measured;
            if (seen > CircuitCore::kMostQudits) return nullptr;
            for (auto k = static_cast<I32>(records.size()); k < seen; ++k) records.push_back(k);
            terms.clear();
            if (!texts.read(text.data(), static_cast<I64>(text.size()), q, records, terms)) return nullptr;
            CoreKind k;
            k.gate = entry.kind == Kinds::kDetector ? kCoreDetector : kCoreObservable;
            const bool ones = std::all_of(terms.begin(), terms.end(), [](const sum_texts::Term& t) { return t.coef == 1; });
            k.shape = ones ? CoreShape::records : CoreShape::terms;
            sum.clear();
            for (const sum_texts::Term& t : terms) {
                sum.push_back(static_cast<I32>(t.row - seen));
                if (!ones) sum.push_back(t.coef);
            }
            core->append(core->kind_index(k), sum.data(), static_cast<I64>(sum.size()));
        }
    }
    flush();
    return core;
}

}  // namespace

// The object of the lines behind the first `skip` ones and its number of qudits, or (None, 0). declared: the number of qudits
// that the file names, or 0. kind_of(line) -> (gate id, (channel, p, factor, inverse, slot), number of
// indices) or None.
nb::object core_of_chp(nb::str text, I64 skip, I64 declared, I64 q, nb::handle kind_of) {
    Py_ssize_t size = 0;
    const char* p = PyUnicode_AsUTF8AndSize(text.ptr(), &size);
    if (p == nullptr) throw nb::python_error();
    const char* const end = p + size;
    for (; skip > 0 && p < end; --skip) {
        const void* stop = std::memchr(p, '\n', static_cast<std::size_t>(end - p));
        p = stop == nullptr ? end : static_cast<const char*>(stop) + 1;
    }
    const nb::object nothing = nb::make_tuple(nb::none(), 0);
    I64 n = declared > 0 ? declared : qudits_of(p, end, 1);
    try {
        for (int tries = 0; tries < 2; ++tries) {
            if (n < 1 || n > CircuitCore::kMostQudits) return nothing;
            bool short_of = false;
            std::shared_ptr<CircuitCore> core = read(p, end, n, q, kind_of, short_of);
            if (core) return nb::make_tuple(core_object(std::move(core)), n);
            if (!short_of) return nothing;
            n = qudits_of(p, end, n);
        }
    } catch (const std::logic_error&) {         // one gate on the same qudit twice
    } catch (const std::overflow_error&) {      // too long
    }
    return nothing;
}

}  // namespace sdim_native
