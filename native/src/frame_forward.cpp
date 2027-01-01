// The frame sampler of docs/design/frame-events.md, forwards through the gates of a circuit.
//
// FrameForward reads the operations of a circuit once, from the flat arrays of its store or from the arrays that
// sdim._frame_forward makes of any circuit. It keeps a list of gates of 8 bytes each, the noise gates that can fire and
// the linear detectors, and looks at nothing backwards. A run draws the events of a few tiles, sorts them by their place
// in the list and takes 64 shots or more through the gates at a time.
//
// A row of the frame is held in one of three ways: a bit for each shot at q = 2, two bits at q = 3, and an integer of 1,
// 2 or 4 bytes otherwise. The kernel is the same for all of them.
#include "frame_forward.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
using namespace frame_detail;

namespace {

// The arrays of the last circuit that a thread has let go of, empty, for the next one. The first touch of a page of new memory
// takes longer than to write it, and that would be a fourth of the time to the first shot at distance 21.
class Room {
public:
    static void take(Circuit& c) {
        c = std::move(kept());
        kept() = Circuit{};
    }
    static void give(Circuit&& c) {
        if (c.bytes() > kMost || c.bytes() < kept().bytes()) return;
        try {
            c.clear();
        } catch (const std::bad_alloc&) {       // a destructor calls this, and the memory is only kept to save time
            return;
        }
        kept() = std::move(c);
    }

private:
    static constexpr size_t kMost = size_t{16} << 20;
    static Circuit& kept() {
        thread_local Circuit circuit;
        return circuit;
    }
};

// A number below 2**192, in units of 2**-128 for rates and means. (MSVC has no unsigned __int128.)
struct Big {
    uint64_t w[3] = {0, 0, 0};      // the low word first

    Big times(uint64_t m) const {      // for m < 2**32
        Big out;
        uint64_t carry = 0;
        for (int i = 0; i < 3; ++i) {
            out.w[i] = w[i] * m + carry;
            carry = high(w[i], m) + (out.w[i] < carry);
        }
        return out;
    }
    void add(const Big& other) {
        uint64_t carry = 0;
        for (int i = 0; i < 3; ++i) {
            const uint64_t t = other.w[i] + carry;
            carry = t < carry;
            w[i] += t;
            carry += w[i] < t;
        }
    }
    void subtract(const Big& other) {       // at most *this
        uint64_t borrow = 0;
        for (int i = 0; i < 3; ++i) {
            const uint64_t t = other.w[i] + borrow, own = w[i];
            borrow = (t < borrow) + (own < t);
            w[i] = own - t;
        }
    }
    bool operator<(const Big& other) const {
        return w[2] != other.w[2] ? w[2] < other.w[2] : w[1] != other.w[1] ? w[1] < other.w[1] : w[0] < other.w[0];
    }
    // The double nearest to it * 2**-128, half to even.
    double value() const {
        int at = 2;
        while (at >= 0 && !w[at]) --at;
        if (at < 0) return 0.0;
        const int shift = std::countl_zero(w[at]);
        uint64_t top = w[at] << shift, rest = 0;
        if (at > 0) {
            if (shift) top |= w[at - 1] >> (64 - shift);
            rest = w[at - 1] << shift;
        }
        if (at > 1) rest |= w[at - 2];
        // The last bit stands for all below it. It is far below the last bit of a double.
        return std::ldexp(static_cast<double>(top | (rest != 0)), 64 * (at - 2) - shift);
    }
};

// The kind of noise gates that apply a uniform Pauli, see sdim._frame_forward._plain_rate.
struct Plain {
    int32_t form, rate_class, rank;
    bool phase;
    int64_t group;
    Big rate;                   // below 2**127
    int64_t count = 0;          // of the gates
};

// What sdim._frame_forward._plain_rate says about a channel, 2 for two qudits, with the probability of these bits. rate_of is that
// function, for the few cases that uniform_rate leaves to it, and no other needs the GIL. A thread keeps the last answers, since
// each circuit asks for a few and most ask for the same.
struct PlainRate {
    enum Found : int32_t { none, some, other } found = none;
    Plain plain{};
};

SDIM_FIRST_CALL PlainRate plain_rate(nb::handle rate_of, char channel, uint64_t bits, int64_t q) {
    struct Kept {
        uint64_t bits = 0;
        int64_t q = 0;      // 0 for nothing
        char channel = 0;
        PlainRate rate;
    };
    thread_local std::array<Kept, 64> kept;
    Kept& own = kept[mix(bits ^ static_cast<uint64_t>(q) << 8 ^ static_cast<uint64_t>(channel)) >> 58];
    if (own.q == q && own.bits == bits && own.channel == channel) return own.rate;
    double p;
    std::memcpy(&p, &bits, 8);
    PlainRate rate;
    Plain& to = rate.plain;
    UniformRate found;
    switch (uniform_rate(channel, p, q, found)) {
        case RateFound::none: break;
        case RateFound::other: rate.found = PlainRate::other; break;
        case RateFound::some:
            rate.found = PlainRate::some;
            to.form = found.form;
            to.rate.w[0] = found.low;
            to.rate.w[1] = found.high;
            to.rate_class = found.rate_class;
            to.rank = found.rank;
            to.phase = found.phase;
            break;
        case RateFound::ask: {
            const nb::gil_scoped_acquire held;
            const nb::object made = rate_of(nb::str(&channel, 1), p, q);
            if (made.is(nb::handle(Py_False))) {
                rate.found = PlainRate::other;
            } else if (!made.is_none()) {
                rate.found = PlainRate::some;
                to.form = nb::cast<int32_t>(made[0]);
                to.rate.w[0] = nb::cast<uint64_t>(made[1]);
                to.rate.w[1] = nb::cast<uint64_t>(made[2]);
                to.rate_class = nb::cast<int32_t>(made[3]);
                to.rank = nb::cast<int32_t>(made[4]);
                to.phase = nb::cast<bool>(made[5]);
            }
        }
    }
    kept[mix(bits ^ static_cast<uint64_t>(q) << 8 ^ static_cast<uint64_t>(channel)) >> 58] = {bits, q, channel, rate};
    return rate;
}

// The same for a channel from Python, null for two qudits.
PlainRate plain_rate(nb::handle rate_of, PyObject* text, uint64_t bits, int64_t q) {
    if (text && (!PyUnicode_IS_ASCII(text) || PyUnicode_GET_LENGTH(text) != 1)) return {PlainRate::other, {}};
    const char channel = text ? static_cast<char>(*PyUnicode_1BYTE_DATA(text)) : '2';
    if (text && channel == '2') return {PlainRate::other, {}};
    return plain_rate(rate_of, channel, bits, q);
}

// Writes the entries from .. end - 1 of the qudits, with b, and returns whether all qudits are below n. The loops here and in
// take_pairs have no branches, so that compilers use vectors.
bool take_qudits(const StoreView& view, int64_t from, int64_t end, int64_t n, int64_t b, Group::Pair* to) {
    int64_t bad = 0;        // negative if a qudit is negative or above n - 1
    for (int64_t i = 0; i < end - from; ++i) {
        const int64_t a = view.qudits.at(from + i);
        bad |= a | (n - 1 - a);
        to[i] = {static_cast<uint32_t>(a), static_cast<uint32_t>(b)};
    }
    return bad >= 0;
}

// The same for the qudits and targets of gates on two qudits, which have to differ.
bool take_pairs(const StoreView& view, int64_t from, int64_t end, int64_t n, Group::Pair* to) {
    int64_t bad = 0;
    for (int64_t i = 0; i < end - from; ++i) {
        const int64_t a = view.qudits.at(from + i), b = view.targets.at(from + i);
        bad |= a | (n - 1 - a) | b | (n - 1 - b) | ((a ^ b) - 1);       // the last one is negative for a = b >= 0
        to[i] = {static_cast<uint32_t>(a), static_cast<uint32_t>(b)};
    }
    return bad >= 0;
}

// The working memory of read_store.
struct ReadRoom {
    struct Seen {       // a kind by the values of its parameters, for those that are a float, or a string and a float
        int32_t head;
        PyObject* text;
        uint64_t bits;
        int64_t group;
        uint32_t kind;
    };
    Texts texts;
    std::vector<int32_t> measured;
    std::vector<Term> obs_terms;
    std::vector<int64_t> obs_ends;
    std::vector<Seen> seen;

    void trim() {
        texts.trim();
        trim_vectors(size_t{1} << 20, measured, obs_terms, obs_ends, seen);
    }
};

// A flat store can spell out many identical rounds. After the first set of detectors, try one interval
// ending in detectors. The ordinary reader reads that interval, including validation of its operands
// and expressions. Only copy it when every row and operand matches and no Python call can be skipped.
struct FlatRounds {
    int64_t at = -1;
    int64_t first = -1, records = 0;
    size_t gates = 0, runs = 0, measures = 0, ends = 0, terms = 0;
    std::vector<std::pair<size_t, size_t>> groups;
    std::vector<int64_t> counts;

    static int64_t after(const StoreView& view, int64_t start) {
        const int64_t limit = std::min(view.count, start + 512);
        int64_t i = start;
        while (i < limit && view.rows[i].gate != kDetector) ++i;
        while (i < limit && view.rows[i].gate == kDetector) ++i;
        return i < limit ? i : -1;
    }

    // The template must use only rates that the ordinary read has already seen. No parameter
    // lookup in a dict, user-defined key, factor, or new rate can then move the store.
    bool begin(const StoreView& view, const Circuit& c, const ReadRoom& room, const std::vector<Plain>& plain,
               int64_t row, uint64_t last_key) {
        const int64_t stop = after(view, row);
        if (stop < 0 || view.count - row < 5 * (stop - row) || plain.empty() || plain.size() > 16) return false;
        int64_t before = view.start(row);
        if (before < 0 || view.qudits.size() > (1 << 20)) return false;
        int32_t expr = -1;
        bool noise = false;
        for (int64_t i = row; i < stop; ++i) {
            const StoreRow& r = view.rows[i];
            if (r.gate < kH || r.gate > kTick || r.gate == kObservable || (r.kind & kOddRow) ||
                r.end <= before || r.end > view.qudits.size() || r.end > view.targets.size()) return false;
            before = r.end;
            if (r.gate != kN1 && r.gate != kN2 && r.gate != kDetector) continue;
            if (r.head < 0 || r.head >= PyList_GET_SIZE(view.heads) || r.param < 0 || r.param >= PyList_GET_SIZE(view.params)) return false;
            PyObject* head = PyList_GET_ITEM(view.heads, r.head);
            if (!PyTuple_CheckExact(head) || PyTuple_GET_SIZE(head) < 5) return false;
            PyObject* keys = PyTuple_GET_ITEM(head, 4);
            PyObject* value = PyList_GET_ITEM(view.params, r.param);
            if (!PyTuple_CheckExact(keys) || PyDict_CheckExact(value)) return false;
            if (r.gate == kDetector) {
                if ((expr >= 0 && expr != r.head) || PyTuple_GET_SIZE(keys) != 1 ||
                    !PyUnicode_CheckExact(PyTuple_GET_ITEM(keys, 0)) ||
                    !PyUnicode_CheckExact(value) || !PyUnicode_IS_ASCII(value)) return false;
                expr = r.head;
                // Only lookbacks can be translated to the records of a later round.
                const auto* text = PyUnicode_1BYTE_DATA(value);
                for (Py_ssize_t j = 0; j < PyUnicode_GET_LENGTH(value); ++j) {
                    if (text[j] == '[' && (j + 1 == PyUnicode_GET_LENGTH(value) || text[j + 1] != '-')) return false;
                }
            } else {
                const uint64_t key = static_cast<uint64_t>(r.head) << 33 | static_cast<uint64_t>(r.param + 1);
                if (!noise && key == last_key) return false;
                noise = true;
                PyObject* text = nullptr;
                uint64_t bits = 0;
                if (!read_value(keys, value, text, bits)) return false;
                const auto same = [&](const ReadRoom::Seen& s) { return s.head == r.head && s.text == text && s.bits == bits; };
                if (std::none_of(room.seen.begin(), room.seen.end(), same)) return false;
            }
        }
        if (!noise || expr < 0) return false;
        // Snapshot only bounded metadata. On allocation failure keep reading the original rows.
        if (c.groups.size() > plain.size()) return false;
        try {
            groups.reserve(c.groups.size());
            counts.reserve(plain.size());
        } catch (const std::bad_alloc&) {
            return false;
        }
        first = row;
        at = stop;
        gates = c.gates.size();
        runs = c.gate_runs.size();
        measures = room.measured.size();
        records = c.records;
        ends = c.ends.size();
        terms = c.terms.size();
        for (const Group& g : c.groups) groups.emplace_back(g.pairs.size(), g.runs.size());
        for (const Plain& p : plain) counts.push_back(p.count);
        return true;
    }

    bool same(const StoreView& view, int64_t stop, int64_t start) const {
        const int64_t from = view.start(first), there = view.start(start), width = view.start(stop) - from;
        if (there > view.qudits.size() - width || there > view.targets.size() - width) return false;
        const int64_t delta = there - from;
        for (int64_t j = 0; j < stop - first; ++j) {
            const StoreRow& a = view.rows[first + j];
            const StoreRow& b = view.rows[start + j];
            if (a.gate != b.gate || a.head != b.head || a.kind != b.kind || a.body != b.body || a.end + delta != b.end) return false;
            if (a.param == b.param) continue;
            if (a.gate != kDetector || b.param < 0 || b.param >= PyList_GET_SIZE(view.params)) return false;
            PyObject* x = PyList_GET_ITEM(view.params, a.param);
            PyObject* y = PyList_GET_ITEM(view.params, b.param);
            if (!PyUnicode_CheckExact(y) || !PyUnicode_IS_ASCII(y) || PyUnicode_GET_LENGTH(x) != PyUnicode_GET_LENGTH(y) ||
                std::memcmp(PyUnicode_1BYTE_DATA(x), PyUnicode_1BYTE_DATA(y), static_cast<size_t>(PyUnicode_GET_LENGTH(x)))) return false;
        }
        const auto bytes = static_cast<size_t>(width) * 8;
        return !std::memcmp(view.qudits.data() + 8 * from, view.qudits.data() + 8 * there, bytes) &&
               !std::memcmp(view.targets.data() + 8 * from, view.targets.data() + 8 * there, bytes);
    }

    int64_t append(const StoreView& view, Circuit& c, std::vector<int32_t>& measured, std::vector<Plain>& plain, int64_t row) const {
        const size_t width = c.gates.size() - gates;
        const size_t m = measured.size() - measures;
        const int64_t record = c.records - records;
        const int64_t step = static_cast<int64_t>(c.terms.size() - terms);
        if (!width || !m || measures < m || c.groups.size() != groups.size() || plain.size() != counts.size() ||
            c.gate_runs.size() == runs || (runs && c.gate_runs[runs - 1].end != gates) ||
            c.gate_runs[runs].code == c.gate_runs.back().code || c.terms.size() - terms > 4 * (c.ends.size() - ends)) return row;
        // Lookbacks may reach the preceding round. Its measurements must have exactly the same
        // record spacing through resets, and no term may reach farther.
        for (size_t i = measures - m; i < measures; ++i) {
            if (measured[i] + record != measured[i + m]) return row;
        }
        for (size_t i = terms; i < c.terms.size(); ++i) {
            if (c.terms[i].row < measured[measures - m]) return row;
        }
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto [pairs, start] = groups[i];
            const Group& g = c.groups[i];
            if (pairs == g.pairs.size()) continue;
            if (g.runs.size() == start || g.runs[start].first != static_cast<int64_t>(pairs)) return row;
            // Group::add joins adjacent runs with the same kind and position. Preserve that
            // representation at the boundary between consecutive copies of the round.
            const auto& initial = g.runs[start];
            if (initial.at + width == g.runs.back().at && initial.kind == g.runs.back().kind) return row;
        }
        const int64_t length = row - first;
        int64_t next = row;
        while (next + length <= view.count && same(view, row, next)) next += length;
        const int64_t times = (next - row) / length;
        if (times < 4) return row;
        repeat_rows(c.gates, gates, times);
        repeat_rows(c.gate_runs, runs, times, [&](const GateRun& r, int64_t k) {
            return GateRun{r.code, r.end + static_cast<size_t>(k) * width};
        });
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto [pairs, start] = groups[i];
            Group& g = c.groups[i];
            if (pairs == g.pairs.size()) continue;
            // A uniform group has the same kind at every site, including every later copy.
            // Keep only the source period and let Group::site translate the position of a hit.
            if (times >= 64 && static_cast<size_t>(times) * (g.pairs.size() - pairs) >= 4096 &&
                std::all_of(g.runs.begin(), g.runs.end(), [&](const Group::Run& r) { return r.kind == g.runs.front().kind; })) {
                g.fold(pairs, start, times, static_cast<int64_t>(width));
                continue;
            }
            const auto extra = static_cast<size_t>(times + 1);
            try {
                g.pairs.reserve(g.pairs.size() + extra * (g.pairs.size() - pairs));
                g.runs.reserve(g.runs.size() + extra * (g.runs.size() - start));
            } catch (const std::bad_alloc&) {
                // Space for one extra round is a hint for the unrepeated tail.
            }
            g.repeat(pairs, start, times, static_cast<int64_t>(width));
        }
        for (size_t i = 0; i < counts.size(); ++i) plain[i].count += times * (plain[i].count - counts[i]);
        repeat_rows(measured, measures, times, [&](int32_t x, int64_t k) { return static_cast<int32_t>(x + k * record); });
        repeat_rows(c.terms, terms, times, [&](const Term& t, int64_t k) {
            return Term{static_cast<int32_t>(t.row + k * record), t.coef};
        });
        repeat_rows(c.ends, ends, times, [&](int64_t x, int64_t k) { return x + k * step; });
        c.records += times * record;
        return next;
    }
};

enum class Reading { left_to_python, done, needs_kinds };

// Reads the operations of a store. kind_of(head, value, gate id) gives (group, kind) of a noise gate, or None if it never
// fires, and factor_of(head, value) the factor of a MUL and its inverse. left_to_python stands for a circuit that Python
// reads, which also raises for what is not valid.
//
// With `plain`, kind_of is sdim._frame_forward._plain_rate instead. For the noise that it leaves out, for parameters of
// another form and for a MUL for which factor_of gives None, the result is needs_kinds.
//
// Without `sums` the detectors and observables are left out, whatever they are.
Reading read_store(nb::handle store, Circuit& c, nb::handle kind_of, nb::handle factor_of, std::vector<Plain>* plain,
                   bool sums = true) {
    constexpr Reading kNo = Reading::left_to_python;
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    const int64_t n = c.n, q = c.q;
    if (n >= kMaxIndex || view.qudits.size() >= kMaxIndex) return kNo;
    ScratchLease<ReadRoom> room;
    std::vector<int32_t>& measured = room->measured;
    std::vector<Term>& obs_terms = room->obs_terms;
    std::vector<int64_t>& obs_ends = room->obs_ends;
    std::vector<ReadRoom::Seen>& seen = room->seen;
    measured.clear();
    obs_terms.clear();
    obs_ends.clear();
    seen.clear();
    FlatRounds flat;
    // The validated terms already carry their coefficients modulo this circuit's dimension.
    // Copies translate record numbers only, including at composite dimensions.
    if (plain && plain->empty() && sums && !c.gates.capacity() && view.count >= 16384 &&
        view.count <= (1 << 18) && view.qudits.size() <= (1 << 20)) flat.at = FlatRounds::after(view, 0);
    // Keep the growth budget of all noise groups together below the number of operand slots.
    // Use a quarter at most for each of the first four groups, and only on a large cold read.
    const size_t noise_hint = plain && c.gates.capacity() == 0 && view.count >= 1024 &&
                              view.qudits.size() >= (1 << 16) && view.qudits.size() <= (1 << 21)
                                  ? static_cast<size_t>(view.qudits.size()) / 4
                                  : 0;
    c.gates.reserve(static_cast<size_t>(view.count ? view.rows[view.count - 1].end : 0) / 2 + 16);
    const auto rows = static_cast<size_t>(view.count);
    c.gate_runs.reserve(rows / 2 + 4);
    c.ends.reserve(rows / 2 + 4);
    if (noise_hint && n > 4) {
        // Final checks can add a term per wire to a near-full buffer. Allow at most
        // one extra 4 KiB page so the last few checks need no full-array copy.
        try {
            c.terms.reserve(rows + std::min(static_cast<size_t>(n), size_t{512}));
        } catch (const std::bad_alloc&) {
            c.terms.reserve(rows + 4);
        }
    } else {
        c.terms.reserve(rows + 4);
    }
    measured.reserve(rows + 16);
    c.ends.push_back(0);
    struct Made {
        int64_t group;
        uint32_t kind;
    };
    std::unordered_map<uint64_t, Made> known;       // by head and slot
    std::map<std::pair<int32_t, int32_t>, int64_t> plain_groups;    // by form and rate class, with `plain`
    Texts& texts = room->texts;
    texts.start(view.count / 2, q);
    int32_t expr_head = -1;     // the last head seen whose only key is "expr"
    uint64_t last_key = ~uint64_t{0};
    Made last{-1, 0};
    int64_t start = 0;
    for (int64_t row = 0; row < view.count; ++row) {
        if (row == flat.at) {
            flat.at = -1;
            if (flat.first < 0) {
                if (start == view.start(row)) flat.begin(view, c, *room, *plain, row, last_key);
            } else {
                row = flat.append(view, c, measured, *plain, row);
                if (row == view.count) break;
                start = view.start(row);
            }
        }
        const StoreRow r = view.rows[row];
        const int64_t from = start, end = r.end;
        start = end;
        if (r.gate < 0 || (r.kind & kOddRow)) return kNo;
        const int code = r.gate;
        const bool two = (code >= kCnot && code <= kSwap) || code == kN2;
        if (code == kDetector || code == kObservable) {
            if (!sums) continue;
#if defined(__GNUC__) || defined(__clang__)
            // The texts are strings all over the memory.
            constexpr int64_t kAhead = 12;
            if (row + kAhead < view.count && view.rows[row + kAhead].param >= 0) {
                const char* next = reinterpret_cast<const char*>(PyList_GET_ITEM(view.params, view.rows[row + kAhead].param));
                __builtin_prefetch(next);
                __builtin_prefetch(next + 64);
            }
#endif
            const bool logical = code == kObservable;
            std::vector<Term>& terms = logical ? obs_terms : c.terms;
            if (r.param <= -2) {
                const int64_t t = -2 - r.param;
                if (!(r.kind & kRecordTerms) || t >= view.term_blocks) return kNo;
                for (int64_t i = t ? view.term_ends[t - 1] : 0; i < view.term_ends[t]; ++i) {
                    // A record is stored as a lookback.
                    const int64_t record = view.terms[2 * i] + static_cast<int64_t>(measured.size());
                    const int64_t factor = view.terms[2 * i + 1];
                    if (record < 0 || record >= static_cast<int64_t>(measured.size())) return kNo;
                    const int64_t v = (factor % q + q) % q;
                    if (v) {
                        terms.push_back({measured[static_cast<size_t>(record)], static_cast<int32_t>(v)});
                    }
                }
                for (int64_t i = from; i < end; ++i) (logical ? obs_ends : c.ends).push_back(static_cast<int64_t>(terms.size()));
                if (end - from != 1) return kNo;
                continue;
            }
            if (r.param < 0) return kNo;
            PyObject* keys = PyTuple_GET_ITEM(PyList_GET_ITEM(view.heads, r.head), 4);
            PyObject* value = PyList_GET_ITEM(view.params, r.param);
            if (PyDict_CheckExact(value)) {     // the params of a row that somebody has read
                value = PyDict_GetItemWithError(value, PyTuple_GET_SIZE(keys) == 1 ? PyTuple_GET_ITEM(keys, 0) : Py_None);
                if (value == nullptr) {
                    PyErr_Clear();
                    return kNo;
                }
            }
            if (!PyUnicode_CheckExact(value) || !PyUnicode_IS_ASCII(value)) return kNo;
            if (r.head != expr_head) {
                if (PyTuple_GET_SIZE(keys) != 1 ||
                    PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(keys, 0), "expr") != 0) {
                    return kNo;
                }
                expr_head = r.head;
            }
            const char* text = reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(value));
            for (int64_t i = from; i < end; ++i) {
                if (!texts.read(text, PyUnicode_GET_LENGTH(value), q, measured, terms)) return kNo;
                (logical ? obs_ends : c.ends).push_back(static_cast<int64_t>(terms.size()));
            }
            continue;
        }
        // OUTPUT_QUBITS, DECISION, I_ERROR, II_ERROR and PAULI_EXPECTATION do nothing either (sdim/gatedata.py).
        if (code == 34 || code == 35 || code == 37 || code == 38 || code == 40) continue;
        if (code == kTick || code == 0) {
            if (code == 0) {
                for (int64_t i = from; i < end; ++i) {
                    if (view.qudits.at(i) < 0 || view.qudits.at(i) >= n) return kNo;
                }
            }
            continue;
        }
        if (code > kMul || !(r.kind & kHasQudits) || (two && !(r.kind & kHasTargets))) return kNo;
        if (code == kN1 || code == kN2) {
            const uint64_t key = static_cast<uint64_t>(r.head) << 33 | static_cast<uint64_t>(r.param + 1);
            if (key != last_key) {
                nb::handle value = r.param >= 0 ? nb::handle(PyList_GET_ITEM(view.params, r.param)) : nb::none();
                PyObject* text = nullptr;
                uint64_t bits = 0;
                const bool short_key = read_value(PyTuple_GET_ITEM(PyList_GET_ITEM(view.heads, r.head), 4), value.ptr(), text, bits);
                const ReadRoom::Seen* before = nullptr;
                if (short_key) {
                    for (const ReadRoom::Seen& s : seen) {
                        if (s.head == r.head && s.text == text && s.bits == bits) before = &s;
                    }
                }
                std::unordered_map<uint64_t, Made>::const_iterator found;
                if (before) {
                    last = Made{before->group, before->kind};
                } else if (!short_key && (found = known.find(key)) != known.end()) {
                    last = found->second;
                } else {
                    if (plain && !short_key) return Reading::needs_kinds;
                    if (plain) {
                        if (!text && !two) return Reading::needs_kinds;
                        const PlainRate rate = plain_rate(kind_of, two ? nullptr : text, bits, q);
                        last = Made{-1, 0};
                        if (rate.found == PlainRate::other) return Reading::needs_kinds;
                        if (rate.found == PlainRate::some) {
                            Plain now = rate.plain;
                            const auto [place, is_new] = plain_groups.try_emplace(
                                std::pair{now.form, now.rate_class}, static_cast<int64_t>(c.groups.size()));
                            now.group = place->second;
                            if (is_new) c.add_group();
                            last = Made{now.group, static_cast<uint32_t>(plain->size())};
                            plain->push_back(now);
                        }
                    } else {
                        const nb::object made = kind_of(nb::handle(PyList_GET_ITEM(view.heads, r.head)), value, code);
                        last = Made{-1, 0};
                        if (!made.is_none()) {
                            last.group = nb::cast<int64_t>(made[0]);
                            last.kind = nb::cast<uint32_t>(made[1]);
                        }
                    }
                    if (short_key && seen.size() < 32) {
                        seen.push_back({r.head, text, bits, last.group, last.kind});
                    } else if (!short_key) {
                        known.emplace(key, last);
                    }
                    // Python code has run, so the arrays can have moved.
                    const int64_t count = view.count;
                    if (!view.read(store.ptr())) throw nb::python_error();
                    if (view.count != count) return kNo;
                }
                last_key = key;
            }
            if (last.group < 0) {       // no noise, but its qudits have to be there
                std::vector<Group::Pair> unused(static_cast<size_t>(end - from));
                if (!(two ? take_pairs(view, from, end, n, unused.data()) : take_qudits(view, from, end, n, 0, unused.data()))) return kNo;
                continue;
            }
            while (c.groups.size() <= static_cast<size_t>(last.group)) c.add_group();
            if (end == from) continue;
            if (plain) (*plain)[last.kind].count += end - from;
            Group& group = c.groups[static_cast<size_t>(last.group)];
            // counts() can take the size of a uniform group directly. Write its repeated runs
            // out before adding a different kind from the irregular tail.
            if (!group.folds.empty() && group.runs.front().kind != last.kind) group = group.written();
            Group::Pair* to = group.add(end - from, static_cast<uint32_t>(c.gates.size()), last.kind,
                                        last.group < 4 ? noise_hint : 0);
            if (!(two ? take_pairs(view, from, end, n, to) : take_qudits(view, from, end, n, 0, to))) return kNo;
            continue;
        }
        int64_t factor = 0;
        if (code == kMul) {
            nb::handle value = r.param >= 0 ? nb::handle(PyList_GET_ITEM(view.params, r.param)) : nb::none();
            const nb::object made = factor_of(nb::handle(PyList_GET_ITEM(view.heads, r.head)), value);
            if (plain && made.is_none()) return Reading::needs_kinds;
            factor = static_cast<int64_t>(c.factors.size() / 2);
            c.factors.push_back(nb::cast<uint64_t>(made[0]));
            c.factors.push_back(nb::cast<uint64_t>(made[1]));
            const int64_t count = view.count;
            if (!view.read(store.ptr())) throw nb::python_error();
            if (view.count != count || factor >= kMaxIndex) return kNo;
        }
        Group::Pair* const gate = c.add(static_cast<uint32_t>(code), end - from);
        if (!(two ? take_pairs(view, from, end, n, gate) : take_qudits(view, from, end, n, factor, gate))) return kNo;
        if (code >= kM && code <= kReset) {
            if (code != kReset) {
                for (int64_t i = from; i < end; ++i) measured.push_back(static_cast<int32_t>(c.records + i - from));
            }
            c.records += end - from;
        }
    }
    c.detectors = static_cast<int64_t>(c.ends.size()) - 1;
    const auto base = static_cast<int64_t>(c.terms.size());
    c.terms.insert(c.terms.end(), obs_terms.begin(), obs_terms.end());
    for (const int64_t e : obs_ends) c.ends.push_back(base + e);
    return Reading::done;
}

// The detectors and observables of a list of operations, as (ends, rows, coefs) with the detectors first. at are their
// positions, seen the records before each of them (which never decrease), and measured the rows of all records. None if one
// is not a sum, as in read_store.
nb::object read_list_sums(nb::list operations, I64 at, I64 seen, I64 measured, int64_t observable, int64_t q) {
    const auto n = static_cast<int64_t>(at.shape(0)), records = static_cast<int64_t>(measured.shape(0));
    if (static_cast<int64_t>(seen.shape(0)) != n || q < 2 || q >= int64_t{1} << 31) {
        throw nb::value_error("read_list_sums: inconsistent arguments");
    }
    std::vector<int32_t> before;
    before.reserve(static_cast<size_t>(records));
    std::vector<Term> terms[2];
    std::vector<int64_t> ends[2];
    ScratchLease<ReadRoom> room;
    Texts& texts = room->texts;
    texts.start(n, q);
    const nb::str params_name("params"), expr("expr"), gate_name("gate_id");
    for (int64_t i = 0; i < n; ++i) {
        const int64_t position = at.data()[i], count = seen.data()[i];
        if (position < 0 || position >= static_cast<int64_t>(nb::len(operations)) || count > records ||
            count < static_cast<int64_t>(before.size())) {
            throw nb::value_error("read_list_sums: an index is out of range");
        }
        while (static_cast<int64_t>(before.size()) < count) {
            const int64_t row = measured.data()[before.size()];
            if (row < 0 || row >= kMaxIndex) return nb::none();
            before.push_back(static_cast<int32_t>(row));
        }
        const nb::object op = nb::borrow(PyList_GET_ITEM(operations.ptr(), position));
        const nb::object params = op.attr(params_name);
        if (!PyDict_CheckExact(params.ptr())) return nb::none();
        PyObject* text = PyDict_GetItemWithError(params.ptr(), expr.ptr());
        if (!text) {
            if (PyErr_Occurred()) throw nb::python_error();
            return nb::none();
        }
        if (!PyUnicode_CheckExact(text) || !PyUnicode_IS_ASCII(text)) return nb::none();
        const bool logical = nb::cast<int64_t>(op.attr(gate_name)) == observable;
        if (!texts.read(reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(text)), PyUnicode_GET_LENGTH(text), q, before,
                        terms[logical])) {
            return nb::none();
        }
        ends[logical].push_back(static_cast<int64_t>(terms[logical].size()));
    }
    std::vector<int64_t> all{0}, rows, coefs;
    for (int part = 0; part < 2; ++part) {
        const auto base = static_cast<int64_t>(rows.size());
        for (const int64_t e : ends[part]) all.push_back(base + e);
        for (const Term& t : terms[part]) {
            rows.push_back(t.row);
            coefs.push_back(t.coef);
        }
    }
    const auto detectors = static_cast<int64_t>(ends[0].size());
    return nb::make_tuple(numpy_array<int64_t>(std::move(all)), numpy_array<int64_t>(std::move(rows)),
                          numpy_array<int64_t>(std::move(coefs)), detectors);
}

// Sets the last two for the runs of a plan. A loop counts as one run here.
SDIM_FIRST_CALL void find_quiet(Plan& p) {
    const std::vector<CoreRun>& runs = p.runs.runs;
    size_t quiet = 0;
    for (size_t i = 0, next; i < runs.size(); i = next) {
        next = i + 1 + (runs[i].gate == kRunLoop ? static_cast<size_t>(runs[i].row) : 0);
        for (size_t k = i; k < next; ++k) {
            const int32_t gate = runs[k].gate;
            if (gate == kH || gate == kHInv || gate == kMX) quiet = next;
        }
    }
    p.quiet = static_cast<int64_t>(quiet);
    p.live_fills = quiet ? p.circuit.n : 0;
    RunWalk walk(p.runs);
    while (const CoreRun* const run = walk.next()) {
        if (run - runs.data() >= p.quiet) break;
        if (run->gate == kM || run->gate == kMX || run->gate == kReset) p.live_fills += run->count;
        if (run->gate == kMeasureReset) p.live_fills += 2 * run->count;
    }
}

// The limits of a table: the numbers in it, those of its fills, and the mean number of places of a set.
struct Limits {
    size_t size;
    int64_t fills, mean;
};

// Makes a Table, or stops at a limit. The sets are places at q = 2 or above, or rows of bits.
enum class Sets { bits, places, values };
template <Sets kSets>
class Sweep {
    static constexpr bool kBits = kSets != Sets::values, kRows = kSets == Sets::bits;

public:
    // `groups` are those of the circuit with no folds.
    Sweep(const Plan& p, const std::vector<Group>& groups, Table& t, const Limits& most) : p_(p), c_(p.circuit), groups_(groups), t_(t), q_(static_cast<uint64_t>(p.circuit.q)), most_(most) {
        if (kRows) t.words = words_ = static_cast<size_t>(std::max<int64_t>(1, row_words(c_)));
    }

    bool run() {
        const auto n = static_cast<size_t>(c_.n);
        read_records();
        if constexpr (!kBits) used_ = t_.places.size();
        std::vector<Stop> stops;
        // At most four groups can be merged as we walk backwards. Their
        // runs are already in circuit order. Skip the copy and global sort.
        constexpr size_t kFew = 4;
        std::array<size_t, kFew> cursors{};
        const bool few = groups_.size() <= kFew && std::all_of(groups_.begin(), groups_.end(), [](const Group& g) {
            return std::is_sorted(g.runs.begin(), g.runs.end(), [](const Group::Run& a, const Group::Run& b) { return a.at < b.at; });
        });
        find_sources(stops, few);
        if (few) {
            for (size_t i = 0; i < groups_.size(); ++i) {
                if (t_.groups[i].rank) cursors[i] = groups_[i].runs.size();
            }
        }
        std::vector<Reach> f(2 * n);    // of X and Z of each qudit, before the gates that are done
        int64_t record = c_.records;
        std::vector<Table::Fill>& fills = t_.fills;
        const auto fill = [&](int64_t index, Reach& r) {
            if (r.set) {
                fills.push_back({index, r});
                const int64_t size = kRows ? static_cast<int64_t>(words_) : t_.ends[r.set + 1] - t_.ends[r.set];
                t_.fill_places += kBits ? size : LongRows::cost(q_, static_cast<int64_t>(c_.ends.size()) - 1, size);
            }
            r = {};
        };
        size_t next = c_.gates.size();
        const auto take = [&](size_t at) {
            if (!few) {
                while (!stops.empty() && stops.back().at >= at) {
                    keep(stops.back(), f.data());
                    stops.pop_back();
                }
                next = stops.empty() ? 0 : stops.back().at;
                return;
            }
            next = 0;
            for (size_t i = 0; i < groups_.size(); ++i) {
                const Group& group = groups_[i];
                auto& r = cursors[i];
                while (r && group.runs[r - 1].at >= at) {
                    const int64_t end = r < group.runs.size() ? group.runs[r].first : group.size();
                    const Group::Run& run = group.runs[--r];
                    keep({run.at, static_cast<uint32_t>(i), run.first, end}, f.data());
                }
                if (r) next = std::max(next, static_cast<size_t>(group.runs[r - 1].at));
            }
        };
        size_t g = c_.gates.size();
        for (size_t r = c_.gate_runs.size(); r-- > 0;) {
            const uint32_t code = c_.gate_runs[r].code;
            const size_t begin = r ? c_.gate_runs[r - 1].end : 0;
            if (code < kH) {        // a Pauli changes nothing
                g = begin;
                continue;
            }
            while (g > begin) {
                if (next >= g) take(g);
                --g;
                const Group::Pair& pair = c_.gates[g];
                Reach *a = f.data() + size_t{2} * pair.a, &x = a[0], &z = a[1];
                Reach* b = f.data() + (code >= kCnot && code <= kSwap ? size_t{2} * pair.b : 0);
                switch (code) {
                    case kH: std::swap(x, z), negate(z); break;
                    case kHInv: std::swap(x, z), negate(x); break;
                    case kP: x = sum(x, z, false); break;
                    case kPInv: x = sum(x, z, true); break;
                    case kCnot: x = sum(x, b[0], false), b[1] = sum(b[1], z, true); break;
                    case kCnotInv: x = sum(x, b[0], true), b[1] = sum(b[1], z, false); break;
                    case kCz: x = sum(x, b[1], false), b[0] = sum(b[0], z, false); break;
                    case kCzInv: x = sum(x, b[1], true), b[0] = sum(b[0], z, true); break;
                    case kSwap: std::swap(x, b[0]), std::swap(z, b[1]); break;
                    case kM:
                        fill(c_.n + --record, z);
                        x = sum(x, of_record(record), false);
                        break;
                    case kMX:
                        fill(c_.n + --record, x);
                        z = sum(z, of_record(record), false);
                        break;
                    case kReset:
                        fill(c_.n + --record, z);
                        x = of_record(record);
                        break;
                    case kMul:
                        scale(x, c_.factors[2 * size_t{pair.b}]);
                        scale(z, c_.factors[2 * size_t{pair.b} + 1]);
                        break;
                    default: break;
                }
                if (too_large()) return false;
            }
        }
        take(0);
        for (size_t a = n; a-- > 0;) fill(static_cast<int64_t>(a), f[2 * a + 1]);
        if (too_large()) return false;
        std::reverse(fills.begin(), fills.end());
        if constexpr (!kBits) t_.coefs.resize(used_);
        if (!kRows) t_.places.resize(place_count() + 4);     // a reader copies four places at once
        return true;
    }

private:
    struct Stop {       // a run of a group
        uint32_t at, group;
        int64_t first, end;
    };

    size_t place_count() const { return kBits ? t_.places.size() : used_; }

    bool too_large() const {
        if (t_.fill_places > most_.fills) return true;
        if (kRows) return t_.bits.size() > most_.size;
        return place_count() > most_.size ||
               static_cast<int64_t>(place_count()) > 4096 + most_.mean * static_cast<int64_t>(t_.ends.size());
    }

    // The sets of the records, from the terms of the columns.
    void read_records() {
        const auto records = static_cast<size_t>(c_.records);
        if (kRows) {
            t_.bits.assign((records + 1) * words_, 0);
            for (size_t column = 0; column + 1 < c_.ends.size(); ++column) {
                const uint32_t to = place(c_, static_cast<int64_t>(column));
                for (int64_t i = c_.ends[column]; i < c_.ends[column + 1]; ++i) {
                    const auto row = static_cast<size_t>(c_.terms[static_cast<size_t>(i)].row) + 1;
                    t_.bits[row * words_ + (to >> 6)] ^= uint64_t{1} << (to & 63);
                }
            }
            return;
        }
        // Set 1 + r is the one of record r. Count into the final
        // offsets directly, including the empty set at the beginning.
        // Leave space for the first sums without copying a long table.
        // Limit speculative storage when a circuit has many terms.
        const size_t gates = c_.gates.size();
        const size_t terms = c_.terms.size();
        if (records >= 1024 && gates > records && terms >= records / 2) {
            constexpr size_t cap = 1u << 20;
            const size_t extra = std::min({gates - records, 4 * records, cap});
            t_.ends.reserve(records + 2 + extra + extra / 2);
            const size_t room = std::min(most_.size, terms + std::min({11 * terms, 4 * (gates - records), 2 * cap}));
            t_.places.reserve(room + 4);
            if constexpr (!kBits) t_.coefs.reserve(room);
        }
        t_.ends.resize(records + 2);
        uint32_t* const at = t_.ends.data() + 1;
        for (const Term& term : c_.terms) ++at[static_cast<size_t>(term.row) + 1];
        for (size_t r = 0; r < records; ++r) at[r + 1] += at[r];
        std::vector<uint32_t> next(at, at + records);
        t_.places.resize(c_.terms.size());
        if (!kBits) t_.coefs.resize(c_.terms.size());
        bool twice = false;
        for (size_t column = 0; column + 1 < c_.ends.size(); ++column) {
            const uint32_t to = place(c_, static_cast<int64_t>(column));
            for (int64_t i = c_.ends[column]; i < c_.ends[column + 1]; ++i) {
                const Term& term = c_.terms[static_cast<size_t>(i)];
                const uint32_t k = next[static_cast<size_t>(term.row)]++;
                twice = twice || (k > at[static_cast<size_t>(term.row)] && t_.places[k - 1] == to);
                t_.places[k] = to;
                if (!kBits) t_.coefs[k] = static_cast<uint32_t>(term.coef);
            }
        }
        if (twice) join(at, records);
    }
    // Adds up the entries of a record for the same place, which stand side by side, and leaves out the sums that are 0 mod q.
    // Set r begins at at[r].
    void join(uint32_t* at, size_t records) {
        uint32_t out = 0;
        for (size_t r = 0; r < records; ++r) {
            const uint32_t end = at[r + 1];
            uint32_t k = at[r];
            at[r] = out;
            while (k < end) {
                const uint32_t to = t_.places[k];
                uint64_t sum = 0;
                for (; k < end && t_.places[k] == to; ++k) sum += kBits ? 1 : t_.coefs[k];
                sum %= q_;
                if (sum == 0) continue;
                t_.places[out] = to;
                if (!kBits) t_.coefs[out] = static_cast<uint32_t>(sum);
                ++out;
            }
        }
        at[records] = out;
        t_.places.resize(out);
        if (!kBits) t_.coefs.resize(out);
    }
    Reach of_record(int64_t r) const {
        const auto set = static_cast<uint32_t>(1 + r);
        if (kRows) {
            const uint64_t* row = t_.bits.data() + set * words_;
            return {std::any_of(row, row + words_, [](uint64_t w) { return w != 0; }) ? set : 0, 1};
        }
        return {t_.ends[set] == t_.ends[set + 1] ? 0 : set, 1};
    }

    // The runs of all groups by their place.
    void find_sources(std::vector<Stop>& stops, bool few) {
        t_.groups.resize(groups_.size());
        // Absent H and X-basis measurements, Z starts with empty
        // reach and stays empty backwards, also through P, CZ and MUL.
        // Keep the same event draws, storing only X_a and (if present) X_b.
        const bool x_only = !kBits && p_.quiet == 0;
        for (const Block& b : p_.blocks) {
            auto& sources = t_.groups[static_cast<size_t>(b.group)];
            sources.step = x_only ? 2 : 1;
            sources.rank = (b.form == kTwo || b.form >= kFirstEvent ? 4 : 2) / sources.step;
        }
        bool sorted = true;
        for (size_t i = 0; i < groups_.size(); ++i) {
            const Group& group = groups_[i];
            Table::Sources& s = t_.groups[i];
            if (!s.rank) continue;
            s.sets.resize(static_cast<size_t>(group.size() * s.rank));
            if (few) continue;
            for (size_t r = 0; r < group.runs.size(); ++r) {
                const int64_t end = r + 1 < group.runs.size() ? group.runs[r + 1].first : group.size();
                sorted = sorted && (stops.empty() || stops.back().at <= group.runs[r].at);
                stops.push_back({group.runs[r].at, static_cast<uint32_t>(i), group.runs[r].first, end});
            }
        }
        if (!sorted) std::sort(stops.begin(), stops.end(), [](const Stop& a, const Stop& b) { return a.at < b.at; });
    }

    // Leaves what the gates of a run reach.
    void keep(const Stop& stop, const Reach* f) {
        Table::Sources& s = t_.groups[stop.group];
        const Group::Pair* pairs = groups_[stop.group].pairs.data();
        if constexpr (!kBits) {
            if (s.step == 2) {
                const auto x = [&](size_t at, uint32_t qudit) {
                    const Reach value = f[size_t{2} * qudit];
                    s.sets[at] = value.set;
                    if (value.set && value.scale != 1) s.multiplier(at, value.scale, q_);
                };
                if (s.rank == 1) {
                    for (int64_t i = stop.first; i < stop.end; ++i) x(static_cast<size_t>(i), pairs[i].a);
                } else {
                    for (int64_t i = stop.first; i < stop.end; ++i) {
                        x(static_cast<size_t>(2 * i), pairs[i].a);
                        x(static_cast<size_t>(2 * i + 1), pairs[i].b);
                    }
                }
                return;
            }
        }
        // Otherwise keep both components at once.
        const auto pair = [&](size_t at, uint32_t qudit) {
            const Reach* of = f + size_t{2} * qudit;
            s.sets[at] = of[0].set;
            s.sets[at + 1] = of[1].set;
            if constexpr (!kBits) {
                // Most groups need only the set numbers. Empty sets
                // contribute nothing, whatever scale they have.
                if (of[0].set && of[0].scale != 1) s.multiplier(at, of[0].scale, q_);
                if (of[1].set && of[1].scale != 1) s.multiplier(at + 1, of[1].scale, q_);
            }
        };
        if (s.rank == 2) {
            for (int64_t i = stop.first; i < stop.end; ++i) pair(static_cast<size_t>(2 * i), pairs[i].a);
        } else {
            for (int64_t i = stop.first; i < stop.end; ++i) {
                pair(static_cast<size_t>(4 * i), pairs[i].a);
                pair(static_cast<size_t>(4 * i + 2), pairs[i].b);
            }
        }
    }

    void negate(Reach& r) const {
        if (!kBits) r.scale = static_cast<uint32_t>(q_ - r.scale);      // a scale is never 0
    }
    void scale(Reach& r, uint64_t factor) const {
        // The factor is a unit.
        if (!kBits) r.scale = static_cast<uint32_t>(times_mod(r.scale, factor, q_, inverse_));
    }

    // a + b, or a - b. Most gates propagate at least one empty
    // reach. Leave the general merge out of their inner loop.
    SDIM_FF_INLINE Reach sum(Reach a, Reach b, bool minus) {
        if (!b.set) return a;
        if (minus) negate(b);
        if (!a.set) return b;
        return merge(a, b);
    }

    Reach merge(Reach a, Reach b) {
        if (a.set == b.set) {
            const uint64_t sum = uint64_t{a.scale} + b.scale;
            const uint64_t s = kBits ? 0 : std::min(sum, sum - q_);
            // The multiple of a set can be 0 in part when q is not a prime, and is made below.
            if (s == 0) return {};
            if (std::gcd(s, q_) == 1) return {a.set, static_cast<uint32_t>(s)};
        }
        if (kRows) {
            const size_t end = t_.bits.size();
            if (t_.bits.capacity() < end + words_) t_.bits.reserve(2 * end + words_);
            t_.bits.resize(end + words_);
            uint64_t *to = t_.bits.data() + end, some = 0;
            const uint64_t *u = t_.bits.data() + a.set * words_, *v = t_.bits.data() + b.set * words_;
            for (size_t w = 0; w < words_; ++w) some |= to[w] = u[w] ^ v[w];
            if (!some) {
                t_.bits.resize(end);
                return {};
            }
            return {static_cast<uint32_t>(end / words_), 1};
        }
        const size_t old = place_count();
        size_t i = t_.ends[a.set], j = t_.ends[b.set], k = old;
        const size_t i1 = t_.ends[a.set + 1], j1 = t_.ends[b.set + 1];
        const size_t need = old + (i1 - i) + (j1 - j);
        if constexpr (kBits) {
            t_.places.resize(need);
        } else if (t_.places.size() < need) {
            // Keep room for other sums. A cancellation can leave spare entries,
            // so the table size and the next sum start at used_.
            // Grow logical size in chunks within an existing reservation. Doubling here
            // can move both arrays even when the rest of the sweep would fit.
            const size_t capacity = std::min(t_.places.capacity(), t_.coefs.capacity());
            const size_t room = need <= capacity && capacity >= 4096 ?
                std::min(capacity, std::max(need, old + 4096)) :
                std::max(need, std::min(2 * old, most_.size));
            t_.places.resize(room);
            t_.coefs.resize(room);
        }
        uint32_t* to = t_.places.data();
        if constexpr (kBits) {
            while (i < i1 && j < j1) {
                const uint32_t u = to[i], v = to[j];
                to[k] = std::min(u, v);
                k += u != v;
                i += u <= v;
                j += v <= u;
            }
            while (i < i1) to[k++] = to[i++];
            while (j < j1) to[k++] = to[j++];
        } else {
            uint32_t* c = t_.coefs.data();
            // A reach is scaled only by units. A place in just one
            // input stays nonzero, including at composite dimensions.
            const auto take_one = [&](size_t& pos, uint32_t factor) {
                to[k] = to[pos];
                const uint32_t v = c[pos++];
                c[k] = factor == 1 ? v : factor == q_ - 1 ? static_cast<uint32_t>(q_ - v) :
                       static_cast<uint32_t>(times_mod(factor, v, q_, inverse_));
                k += v != 0;
            };
            while (i < i1 && j < j1) {
                if (to[i] < to[j]) {
                    take_one(i, a.scale);
                } else if (to[j] < to[i]) {
                    take_one(j, b.scale);
                } else {
                    // The sum of the two products is below 2 * (2^31)^2.
                    to[k] = to[i];
                    const uint64_t value = uint64_t{a.scale} * c[i++] + uint64_t{b.scale} * c[j++];
                    c[k] = static_cast<uint32_t>(reduce_mod(value, q_, inverse_));
                    if (c[k]) ++k;
                }
            }
            while (i < i1) take_one(i, a.scale);
            while (j < j1) take_one(j, b.scale);
            used_ = k;
        }
        if constexpr (kBits) t_.places.resize(k);
        if (k == old) return {};
        t_.ends.push_back(static_cast<uint32_t>(k));
        return {static_cast<uint32_t>(t_.ends.size() - 2), 1};
    }

    const Plan& p_;
    const Circuit& c_;
    const std::vector<Group>& groups_;
    Table& t_;
    uint64_t q_;
    const uint64_t inverse_ = inverse_64(q_);
    Limits most_;
    size_t words_ = 1, used_ = 0;
};

class FrameForward final : public SmallFrame, public RecordFrame {
public:
    SDIM_FIRST_CALL FrameForward(int64_t n, int64_t q) {
        if (n < 0 || q < 2 || q >= int64_t{1} << 31) throw nb::value_error("FrameForward: a size is out of range");
        Room::take(plan_.circuit);
        plan_.circuit.n = n;
        plan_.circuit.q = q;
    }

    ~FrameForward() override { Room::give(std::move(plan_.circuit)); }
    FrameForward(const FrameForward&) = delete;
    FrameForward& operator=(const FrameForward&) = delete;

    // Whether it could read the store, see read_store. finish() comes next.
    bool read(nb::handle store, nb::handle kind_of, nb::handle factor_of) {
        return read_store(store, plan_.circuit, kind_of, factor_of, nullptr, sums_) == Reading::done;
    }

    void leave_sums() { sums_ = false; }    // before read() or read_plain(), see read_store

    // The same for a circuit whose noise is all uniform Paulis. 1 if it could read the store, 0 if not, and 2 if the noise
    // needs read(), on a new object. prepare() comes next.
    int read_plain(nb::handle store, nb::handle rate_of, nb::handle factor_of) override {
        plain_.reserve(8);      // more than most circuits have
        return static_cast<int>(read_store(store, plan_.circuit, rate_of, factor_of, &plain_, sums_));
    }

    // The same for a circuit object, which has to stay as it is as long as this one. Whether it could, and prepare() comes next.
    // `what` is `frames`, or `noise` for the events alone.
    SDIM_FIRST_CALL bool read_core(const CircuitCore& core, CoreList what, nb::handle rate_of) {
        const int64_t q = core.dimension();
        Plan& p = plan_;
        p.core = &core;
        p.circuit.records = core.totals().records;
        p.circuit.detectors = core.totals().detectors;
        // A tile has blocks of fills for all of them.
        if (core.totals().records >= int64_t{1} << 40 || !list_runs(core, what, kMostRuns, p.runs, what != CoreList::noise)) return false;
        const std::vector<CoreKind>& kinds = core.kinds();
        p.noise.assign(kinds.size(), {-1, 0});
        std::vector<char> known(kinds.size(), 0);
        RunWalk walk(p.runs);
        while (const CoreRun* const now_run = walk.next()) {
            const CoreRun& run = *now_run;
            if (run.gate != kN1 && run.gate != kN2) continue;
            const auto k = static_cast<size_t>(run.kind);
            auto& [group, own] = p.noise[k];
            if (!known[k]) {
                known[k] = 1;
                const char channel = kinds[k].channel;
                if (channel == 't') return false;
                if (run.gate == kN1 && channel == '2') return false;
                uint64_t bits;
                std::memcpy(&bits, &kinds[k].p, 8);
                const PlainRate rate = plain_rate(rate_of, run.gate == kN1 ? channel : '2', bits, q);
                if (rate.found == PlainRate::other) return false;
                if (rate.found == PlainRate::some) {
                    Plain now = rate.plain;
                    now.group = static_cast<int64_t>(p.group_sizes.size());
                    for (const Plain& before : plain_) {
                        if (before.form == now.form && before.rate_class == now.rate_class) now.group = before.group;
                    }
                    if (now.group == static_cast<int64_t>(p.group_sizes.size())) {
                        p.circuit.add_group();
                        p.group_sizes.push_back(0);
                    }
                    group = static_cast<int32_t>(now.group);
                    own = static_cast<uint32_t>(plain_.size());
                    plain_.push_back(now);
                }
            }
            if (group < 0) continue;
            plain_[own].count += run.count;
            if ((p.group_sizes[static_cast<size_t>(group)] += run.count) >= int64_t{1} << 40) return false;
        }
        find_quiet(p);
        return true;
    }

    // The same for noise of any kind, with finish() to come next, from ForwardPlan. kind_of(gate, channel, p, slot) gives (group,
    // kind), or None for noise that never happens. This object holds the circuit from then on. False as in read_core.
    bool read_core_kinds(std::shared_ptr<const CircuitCore> held, CoreList what, nb::handle kind_of) {
        const CircuitCore& core = *held;
        Plan& p = plan_;
        if (ready_ || p.core || core.qudits() != p.circuit.n || core.dimension() != p.circuit.q ||
            core.totals().records >= int64_t{1} << 40 || !list_runs(core, what, kMostRuns, p.runs, what != CoreList::noise)) {
            return false;
        }
        p.circuit.records = core.totals().records;
        p.circuit.detectors = core.totals().detectors;
        p.noise.assign(core.kinds().size(), {-1, 0});
        std::vector<char> known(core.kinds().size(), 0);
        RunWalk walk(p.runs);
        while (const CoreRun* const now_run = walk.next()) {
            const CoreRun& run = *now_run;
            if (run.gate != kN1 && run.gate != kN2) continue;
            const auto k = static_cast<size_t>(run.kind);
            if (!known[k]) {
                known[k] = 1;
                const CoreKind& kind = core.kinds()[k];
                const nb::object made = kind_of(run.gate, std::string(kind.channel ? 1 : 0, kind.channel), kind.p, kind.slot);
                if (!made.is_none()) {
                    const auto group = nb::cast<int64_t>(made[0]);
                    if (group < 0 || group >= kMaxIndex) throw nb::value_error("FrameForward: a group is out of range");
                    p.noise[k] = {static_cast<int32_t>(group), nb::cast<uint32_t>(made[1])};
                    while (p.circuit.groups.size() <= static_cast<size_t>(group)) p.circuit.add_group();
                    p.group_sizes.resize(p.circuit.groups.size(), 0);
                }
            }
            const auto [group, kind] = p.noise[k];
            if (group < 0) continue;
            int64_t& size = p.group_sizes[static_cast<size_t>(group)];
            p.circuit.groups[static_cast<size_t>(group)].add_run(size, run.count, kind);
            if ((size += run.count) >= int64_t{1} << 40) return false;
        }
        p.by_run = true;
        find_quiet(p);
        held_core_ = std::move(held);
        p.core = held_core_.get();
        return true;
    }
    bool of_core(const CircuitCore& core) const { return ready_ && plan_.core == &core; }

    // The errors of shot 0, by the number of their noise gate in the circuit object.
    void core_events(uint64_t start, uint64_t gamma, std::vector<CoreRecords::Error>& out) const {
        if (!ready_ || !plan_.core) throw nb::value_error("FrameForward: there is no plan yet");
        if (plan_.circuit.q == 2) {
            Run<Bits>(plan_, Bits{}, start, gamma, slow_count_, false).first_events(plan_.runs, out);
        } else {
            const Residues<uint32_t> ring{static_cast<uint64_t>(plan_.circuit.q)};
            Run<Residues<uint32_t>>(plan_, ring, start, gamma, slow_count_, false).first_events(plan_.runs, out);
        }
    }
    const CoreRuns& runs() const { return plan_.runs; }
    uint64_t pairs() const { return plan_pairs(plan_); }
    CoreRuns take_runs() { return std::move(plan_.runs); }
    // What sdim._frame_forward.ForwardPlan does before finish(), for the kinds of read_plain. slow_count(three limbs of the
    // mean, word) is the number of candidates that quick_count leaves open. Returns the expected number of events in a shot.
    double prepare(int64_t per_word, int64_t fill_width, int64_t least_events, int64_t most_work, int64_t most_events,
                   nb::object slow_count) override {
        const double expected = make_ready(per_word, fill_width, least_events, most_work, most_events);
        slow_count_ = std::move(slow_count);
        return expected;
    }
    // The same without the GIL.
    SDIM_FIRST_CALL double make_ready(int64_t per_word, int64_t fill_width, int64_t least_events, int64_t most_work, int64_t most_events) {
        Plan& p = plan_;
        const int64_t q = p.circuit.q;
        if (per_word < 1 || fill_width < 1 || fill_width > 64 || (fill_width == 1) != (q == 2) || least_events != 256 ||
            most_work < 1 || most_work > int64_t{1} << 32 || most_events != int64_t{1} << 14 || ready_) {
            throw nb::value_error("FrameForward: the plan is not valid");
        }
        Big total;
        for (const Plain& k : plain_) total.add(k.rate.times(static_cast<uint64_t>(k.count)));
        // The fewest shots with 2**8 events: shots * total >= 2**136.
        p.shots = 64;
        while (p.shots < 1024 && total.times(static_cast<uint64_t>(p.shots)).w[2] < uint64_t{1} << 8) p.shots *= 2;
        p.per_word = per_word;
        p.fill_width = fill_width;
        p.kinds.resize(plain_.size());
        p.blocks.reserve(p.circuit.groups.size() + 4);
        p.means.reserve(p.circuit.groups.size() + 4);
        const auto size_of = [&](int64_t g) {
            return p.core ? p.group_sizes[static_cast<size_t>(g)] : p.circuit.groups[static_cast<size_t>(g)].size();
        };
        std::vector<int64_t> order;
        order.reserve(p.circuit.groups.size());
        for (int64_t g = 0; g < static_cast<int64_t>(p.circuit.groups.size()); ++g) {
            if (size_of(g)) order.push_back(g);
        }
        const auto key = [&](int64_t g) {
            for (const Plain& k : plain_) {
                if (k.group == g) return std::pair{k.form, -k.rate_class};
            }
            return std::pair{0, 0};
        };
        std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return key(a) < key(b); });
        for (const int64_t g : order) {
            Big largest;
            const Plain* first = nullptr;
            for (const Plain& k : plain_) {
                if (k.group != g || !k.count) continue;
                if (!first) first = &k;
                if (largest < k.rate) largest = k.rate;
            }
            bool equal = true;
            for (size_t i = 0; i < plain_.size(); ++i) {
                const Plain& k = plain_[i];
                p.kinds[i].phase = k.phase;
                if (k.group != g || !k.count || !(k.rate < largest)) continue;
                equal = false;
                uint64_t keep = 0;      // rate * 2**64 / largest
                Big rest = k.rate;
                for (int bit = 0; bit < 64; ++bit) {
                    rest = rest.times(2);
                    const bool one = !(rest < largest);
                    keep = keep << 1 | static_cast<uint64_t>(one);
                    if (one) rest.subtract(largest);
                }
                p.kinds[i].all = false;
                p.kinds[i].keep = keep;
            }
            // The most sources, at least one, with shots * sources * largest <= 2**142 and shots * sources <= most_work.
            const auto fits = [&](int64_t sources) {
                return !(Big{{0, 0, uint64_t{1} << 14}} < largest.times(static_cast<uint64_t>(p.shots * sources)));
            };
            int64_t step = std::max<int64_t>(most_work / p.shots, 1);
            if (!fits(step)) {
                int64_t low = 1, high = step;       // high does not fit
                while (high - low > 1) {
                    const int64_t middle = (low + high) / 2;
                    (fits(middle) ? low : high) = middle;
                }
                step = low;
            }
            const int64_t size = size_of(g);
            for (int64_t i = 0; i < size; i += step) {
                const int64_t count = std::min(step, size - i);
                const Big mean = largest.times(static_cast<uint64_t>(p.shots * count));
                Block made;
                made.form = first->form;
                made.words = q == 2 ? 0 : static_cast<int32_t>((first->rank + per_word - 1) / per_word);
                made.group = g;
                made.first = i;
                made.count = count;
                made.every = false;
                made.equal = equal;
                made.mean = mean.value();
                p.blocks.push_back(made);
                p.means.push_back({mean.w[0], mean.w[1], mean.w[2]});
            }
        }
        mark_ready();
        return total.value();
    }

    // The blocks and kinds as finish() takes them, for tests.
    nb::tuple parts() const {
        nb::list blocks, kinds;
        for (const Block& b : plan_.blocks) {
            blocks.append(nb::make_tuple(b.form, b.words, b.group, b.first, b.count, b.every, b.equal, b.mean));
        }
        for (const Kind& k : plan_.kinds) {
            nb::object keep = nb::none();
            if (!k.all) keep = nb::int_(k.keep);
            kinds.append(nb::make_tuple(keep, k.rank, k.phase, k.stars, k.bits, k.cell, k.row));
        }
        return nb::make_tuple(blocks, kinds);
    }
    int64_t block_count() const { return static_cast<int64_t>(plan_.blocks.size()); }

    // The same from arrays: the gates as (code, a, b), the sites as (group, place, a, b, kind) and the columns.
    void load(I64 gates, I64 factors, I64 sites, I64 ends, I64 rows, I64 coefs, int64_t detectors) {
        Circuit& c = plan_.circuit;
        const int64_t n = c.n;
        const auto index = [](int64_t v, int64_t end) {
            if (v < 0 || v >= end) throw nb::value_error("FrameForward: an index is out of range");
            return v;
        };
        if (gates.shape(0) % 3 || sites.shape(0) % 5 || factors.shape(0) % 2 || n >= kMaxIndex || !ends.shape(0) ||
            rows.shape(0) != coefs.shape(0) || detectors < 0 || detectors >= static_cast<int64_t>(ends.shape(0))) {
            throw nb::value_error("FrameForward: inconsistent arrays");
        }
        for (size_t i = 0; i < factors.shape(0); ++i) c.factors.push_back(static_cast<uint64_t>(index(factors.data()[i], c.q)));
        for (size_t i = 0; i < gates.shape(0); i += 3) {
            const int64_t* g = gates.data() + i;
            const int64_t code = index(g[0], 64);
            const bool two = code >= kCnot && code <= kSwap;
            index(g[1], n);
            index(g[2], two ? n : code == kMul ? static_cast<int64_t>(factors.shape(0) / 2) : 1);
            if (two && g[1] == g[2]) throw nb::value_error("FrameForward: a gate acts on one qudit twice");
            *c.add(static_cast<uint32_t>(code), 1) = {static_cast<uint32_t>(g[1]), static_cast<uint32_t>(g[2])};
            c.records += code >= kM && code <= kReset;
        }
        for (size_t i = 0; i < sites.shape(0); i += 5) {
            const int64_t* s = sites.data() + i;
            const auto group = static_cast<size_t>(index(s[0], static_cast<int64_t>(sites.shape(0))));
            while (c.groups.size() <= group) c.add_group();
            const auto at = static_cast<uint32_t>(index(s[1], static_cast<int64_t>(c.gates.size()) + 1));
            const auto kind = static_cast<uint32_t>(index(s[4], int64_t{1} << 31));
            const Group::Pair pair{static_cast<uint32_t>(index(s[2], n)), static_cast<uint32_t>(index(s[3], n))};
            *c.groups[group].add(1, at, kind) = pair;
        }
        for (size_t i = 0; i < rows.shape(0); ++i) {
            c.terms.push_back({static_cast<int32_t>(index(rows.data()[i], c.records)),
                               static_cast<int32_t>(index(coefs.data()[i], c.q))});
        }
        for (size_t i = 0; i < ends.shape(0); ++i) {
            const int64_t e = ends.data()[i];
            if (e < (i ? c.ends.back() : 0) || e > static_cast<int64_t>(rows.shape(0))) {
                throw nb::value_error("FrameForward: the ends of the columns are not in order");
            }
            c.ends.push_back(e);
        }
        c.detectors = detectors;
    }

    // The gates in order, as (code, a, b) in runs of one code: code, then the lists of a and b.
    nb::list gates() const {
        nb::list out;
        const Circuit& c = plan_.circuit;
        size_t at = 0;
        for (const GateRun& run : c.gate_runs) {
            nb::list a, b;
            for (; at < run.end; ++at) {
                a.append(c.gates[at].a);
                b.append(c.gates[at].b);
            }
            out.append(nb::make_tuple(run.code, a, b));
        }
        return out;
    }
    std::vector<int64_t> factors() const { return {plan_.circuit.factors.begin(), plan_.circuit.factors.end()}; }

    // Makes every record a column of its own, in the place of the detectors and the observables.
    void take_records() {
        Circuit& c = plan_.circuit;
        c.terms.clear();
        c.ends.assign(1, 0);
        for (int64_t r = 0; r < c.records; ++r) {
            c.terms.push_back({static_cast<int32_t>(r), 1});
            c.ends.push_back(r + 1);
        }
        c.detectors = c.records;
    }

    // The gates that act, in order, as rows (code, a, b) of one array. The b of a MUL is its number in factors().
    nb::object gate_rows() const {
        const Circuit& c = plan_.circuit;
        auto kept = std::make_unique<std::vector<int64_t>>(3 * c.gates.size());
        int64_t* to = kept->data();
        size_t at = 0;
        for (const GateRun& run : c.gate_runs) {
            for (; at < run.end; ++at, to += 3) {
                to[0] = static_cast<int64_t>(run.code);
                to[1] = c.gates[at].a;
                to[2] = c.gates[at].b;
            }
        }
        int64_t* data = kept->data();
        const size_t size = kept->size();
        nb::capsule owner(kept.release(), [](void* p) noexcept { delete static_cast<std::vector<int64_t>*>(p); });
        return nb::cast(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(data, {size}, owner));
    }

    // Puts sums of records in the place of the detectors and the observables: column i has the records
    // rows[ends[i] .. ends[i + 1]) with their factors. constant says that without noise each sum is a constant for a start in |0>,
    // as record_relations finds them. The fills cancel then, and the run leaves them out.
    void take_relations(I64 ends, I64 rows, I64 factors, bool constant) {
        Circuit& c = plan_.circuit;
        const size_t n = ends.shape(0), terms = rows.shape(0);
        bool good = !ready_ && n > 0 && factors.shape(0) == terms && ends.data()[0] == 0 &&
                    ends.data()[n - 1] == static_cast<int64_t>(terms) && n <= size_t{1} << 31;
        for (size_t i = 1; good && i < n; ++i) good = ends.data()[i - 1] <= ends.data()[i];
        for (size_t i = 0; good && i < terms; ++i) {
            good = rows.data()[i] >= 0 && rows.data()[i] < c.records && factors.data()[i] >= 0 && factors.data()[i] < c.q;
        }
        if (!good) throw nb::value_error("FrameForward: the relations are not valid");
        c.terms.clear();
        c.terms.reserve(terms);
        for (size_t i = 0; i < terms; ++i) {
            c.terms.push_back({static_cast<int32_t>(rows.data()[i]), static_cast<int32_t>(factors.data()[i])});
        }
        c.ends.assign(ends.data(), ends.data() + n);
        c.detectors = static_cast<int64_t>(n) - 1;
        c.only_relations = constant;
    }

    // The gates and the noise of a circuit object with its loops written out, and no detectors. The object isn't needed after this.
    // take() and prepare() come next. False as in read_core.
    SDIM_FIRST_CALL bool read_gates(const CircuitCore& core, nb::handle rate_of) override { return read_core(core, CoreList::all, rate_of) && only_gates(true); }
    // For noise of any kind as in read_core_kinds, with take() and finish() to come next.
    bool read_gates_kinds(std::shared_ptr<const CircuitCore> core, nb::handle kind_of) override {
        return read_core_kinds(std::move(core), CoreList::all, kind_of) && only_gates(false);
    }
    SDIM_FIRST_CALL void take(Relations&& relations) override {
        Circuit& c = plan_.circuit;
        c.terms = std::move(relations.terms);
        c.ends = std::move(relations.ends);
        c.detectors = static_cast<int64_t>(c.ends.size()) - 1;
        c.only_relations = true;
    }
    SDIM_FIRST_CALL double get_ready(int64_t per_word, int64_t fill_width, int64_t most_work) override {
        return make_ready(per_word, fill_width, kEvents, most_work, int64_t{1} << 14);
    }
    SDIM_FIRST_CALL void ask_for_counts(nb::object slow_count) override { slow_count_ = std::move(slow_count); }
    SDIM_FIRST_CALL std::vector<int64_t> gate_factors() const override { return factors(); }
    SDIM_FIRST_CALL GateList gate_list() const override {
        const Circuit& c = plan_.circuit;
        GateList out;
        out.count = c.gates.size();
        out.pairs = c.gates.data();
        out.runs = c.gate_runs.data();
        out.run_count = c.gate_runs.size();
        if (c.loops) out.rounds = &c.rounds;
        return out;
    }

private:
    bool only_gates(bool fold) {
        write_out(false, fold);
        plan_.core = nullptr;
        plan_.by_run = false;
        plan_.runs = CoreRuns{};
        plan_.circuit.detectors = 0;
        held_core_.reset();
        return true;
    }

public:
    // The number of sites of each kind.
    int64_t group_size(int64_t g) const {
        return plan_.core ? plan_.group_sizes[static_cast<size_t>(g)] : plan_.circuit.groups[static_cast<size_t>(g)].size();
    }
    nb::list counts(int64_t kinds) const {
        std::vector<int64_t> found(static_cast<size_t>(std::max<int64_t>(kinds, 0)), 0);
        for (const Group& g : plan_.circuit.groups) {
            for (size_t r = 0; r < g.runs.size(); ++r) {
                if (g.runs[r].kind >= found.size()) throw nb::value_error("FrameForward: a kind is out of range");
                found[g.runs[r].kind] += (r + 1 < g.runs.size() ? g.runs[r + 1].first : group_size(&g - plan_.circuit.groups.data())) - g.runs[r].first;
            }
        }
        nb::list out;
        for (const int64_t n : found) out.append(n);
        return out;
    }

    // blocks: (form, value words, group, first, count, every, equal, mean). kinds: (keep or None, rank, phase, stars, bits,
    // cell, row).
    void finish(int64_t shots, int64_t fill_width, int64_t per_word, nb::list blocks, nb::list kinds, U64 cells, I64 choices,
                nb::object slow_count) {
        Plan& p = plan_;
        if (shots < 64 || shots > 1024 || (shots & (shots - 1)) || fill_width < 1 || fill_width > 64 || per_word < 1 ||
            (fill_width == 1) != (p.circuit.q == 2)) {
            throw nb::value_error("FrameForward: the plan is not valid");
        }
        p.shots = shots;
        p.fill_width = fill_width;
        p.per_word = per_word;
        for (const nb::handle b : blocks) {
            Block made;
            made.form = nb::cast<int32_t>(b[0]);
            made.words = nb::cast<int32_t>(b[1]);
            made.group = nb::cast<int64_t>(b[2]);
            made.first = nb::cast<int64_t>(b[3]);
            made.count = nb::cast<int64_t>(b[4]);
            made.every = nb::cast<bool>(b[5]);
            made.equal = nb::cast<bool>(b[6]);
            made.mean = nb::cast<double>(b[7]);
            if (made.group < 0 || made.group >= static_cast<int64_t>(p.circuit.groups.size()) || made.first < 0 ||
                made.count < 1 || made.words < 0 || made.words > 8 ||
                made.first + made.count > group_size(made.group)) {
                throw nb::value_error("FrameForward: a block is out of range");
            }
            p.blocks.push_back(made);
        }
        for (const nb::handle k : kinds) {
            Kind made;
            made.all = k[0].is_none();
            if (!made.all) made.keep = nb::cast<uint64_t>(k[0]);
            made.rank = nb::cast<int32_t>(k[1]);
            made.phase = nb::cast<bool>(k[2]);
            made.stars = nb::cast<bool>(k[3]);
            made.bits = nb::cast<int32_t>(k[4]);
            made.cell = nb::cast<int64_t>(k[5]);
            made.row = nb::cast<int64_t>(k[6]);
            p.kinds.push_back(made);
        }
        for (const Group& g : p.circuit.groups) {
            for (const Group::Run& r : g.runs) {
                if (r.kind >= p.kinds.size()) throw nb::value_error("FrameForward: a kind is out of range");
            }
        }
        p.cells.assign(cells.data(), cells.data() + cells.shape(0));
        p.choices.assign(choices.data(), choices.data() + choices.shape(0));
        slow_count_ = std::move(slow_count);
        mark_ready();
    }

    // Makes the table that sample() needs with `from_table`, and returns whether there is one now. It would not be made with
    // more than `most` places or words, with more than `most_fills` for the fills, or with more than `mean` places for a
    // set. At q = 2 long sets become rows of bits if a row has at most `most_words` words. One thread at a time.
    bool make_table(int64_t most, int64_t most_fills, int64_t mean, int64_t most_words) {
        if (!ready_ || most < 0 || most >= int64_t{1} << 31) throw nb::value_error("FrameForward: there is no plan yet");
        std::unique_ptr<Table> made;
        // Other threads can draw from the groups of the plan, so these stay as they are.
        std::vector<Group> written;
        const std::vector<Group>& kept = plan_.circuit.groups;
        const bool folded = std::any_of(kept.begin(), kept.end(), [](const Group& g) { return !g.folds.empty(); });
        const std::vector<Group>& groups = folded ? written : kept;
        {
            nb::gil_scoped_release unlocked;
            if (folded) {
                for (const Group& g : kept) written.push_back(g.written());
            }
            const bool by_cost = mean < 0;
            if (by_cost && plan_.circuit.q == 2) {
                // Rows of a few words are faster than places, also for sets with few columns.
                const int64_t words = row_words(plan_.circuit);
                mean = words <= 4 ? 0 : std::min(words, kMeanPlaces);
            } else if (by_cost) {
                mean = mean_places();
            }
            const Limits limits{static_cast<size_t>(most), most_fills, mean};
            const auto sweep = [&](auto kind) {
                made = std::make_unique<Table>();
                if (!Sweep<kind.value>(plan_, groups, *made, limits).run()) made.reset();
            };
            if (plan_.circuit.q > 2) {
                sweep(std::integral_constant<Sets, Sets::values>{});
                if (made) {
                    // A set too small for a row always costs exactly its entries.
                    // Test the set lengths once instead of walking every source again.
                    const uint32_t* ends = made->ends.data();
                    bool small = true;
                    for (size_t i = 1; i < made->ends.size(); ++i) {
                        if (ends[i] - ends[i - 1] >= LongRows::kFewEntries) {
                            small = false;
                            break;
                        }
                    }
                    if (by_cost) {
                        const double run = run_cost();
                        if ((!small || !small_fits(*made, run)) && table_cost(*made, small) > run) made.reset();
                    }
                    if (made && !small) set_long_rows(*made, plan_.circuit);
                }
            } else {
                if (mean > 0) sweep(std::integral_constant<Sets, Sets::places>{});
                if (!made && row_words(plan_.circuit) <= most_words) sweep(std::integral_constant<Sets, Sets::bits>{});
            }
        }
        if (made && made->words && !has_observables()) list_places(*made);
        if (made && plan_.circuit.q == 2) {
            made->paulis.resize(plan_.choices.size() / 4);
            for (size_t i = 0; i < plan_.choices.size(); ++i) made->paulis[i / 4] |= static_cast<uint8_t>((plan_.choices[i] != 0) << (i % 4));
            double candidates = 0, sites_per_shot = 0;
            for (const Block& block : plan_.blocks) {
                Table::Sources& sources = made->groups[static_cast<size_t>(block.group)];
                std::vector<uint64_t>& bounds = sources.bounds;
                const Group& sites = groups[static_cast<size_t>(block.group)];
                if (block.every) continue;
                candidates += block.mean;
                sites_per_shot += static_cast<double>(block.count);
                if (block.form >= kFirstEvent && sources.kinds.empty()) {
                    const auto uniform = [&](const Group::Run& run) { return plan_.kinds[run.kind].rank != 0; };
                    if (std::none_of(sites.runs.begin(), sites.runs.end(), uniform)) {
                        sources.kinds.reserve(static_cast<size_t>(sites.size()));
                        for (size_t r = 0; r < sites.runs.size(); ++r) {
                            const int64_t end = r + 1 < sites.runs.size() ? sites.runs[r + 1].first : sites.size();
                            sources.kinds.resize(static_cast<size_t>(end), sites.runs[r].kind);
                        }
                        if (!sources.kinds.empty() && sources.rank == 4) {
                            const uint32_t first = sources.kinds.front();
                            if (std::all_of(sources.kinds.begin(), sources.kinds.end(), [first](uint32_t k) { return k == first; }))
                                sources.common = first;
                            uint32_t live = 0;
                            for (size_t i = 0; i < sources.sets.size() && live != 15; ++i)
                                live |= static_cast<uint32_t>(sources.sets[i] != 0) << (i & 3);
                            sources.active = live;
                        }
                    }
                }
                if (block.equal || !bounds.empty()) continue;
                bounds.reserve(static_cast<size_t>(sites.size()));
                for (size_t r = 0; r < sites.runs.size(); ++r) {
                    const Kind& kind = plan_.kinds[sites.runs[r].kind];
                    const int64_t end = r + 1 < sites.runs.size() ? sites.runs[r + 1].first : sites.size();
                    // The rates of a group are more than half of the largest one, so `keep` is not 0.
                    bounds.resize(static_cast<size_t>(end), kind.all ? ~uint64_t{0} : kind.keep - 1);
                }
            }
            // block.mean counts proposals per tile before rejection. The threshold
            // of two candidates per thousand sites is a cost estimate only.
            made->frequent_paulis = plan_.shots == 64 && sites_per_shot > 0
                                    && candidates >= 0.002 * 64 * sites_per_shot;
            made->set_combine(candidates, sites_per_shot, plan_.shots);
        }
        table_ = std::move(made);
        return table_ != nullptr;
    }
    // What a kept one of a circuit object holds.
    size_t bytes() const {
        size_t all = plan_.circuit.bytes() + plan_.runs.runs.capacity() * sizeof(CoreRun);
        if (table_) {
            const Table& t = *table_;
            all += t.combination_bytes.load(std::memory_order_relaxed);
            all += 4 * (t.ends.capacity() + t.places.capacity() + t.coefs.capacity()) + 8 * t.bits.capacity() + (t.long_rows ? t.long_rows->held() : 0) + t.fills.capacity() * sizeof(Table::Fill);
            for (const Table::Sources& g : t.groups) {
                all += 4 * (g.sets.capacity() + g.scales.capacity() + g.kinds.capacity());
                all += 8 * (g.bounds.capacity() + g.signs.capacity());
            }
        }
        return all;
    }
    int64_t gate_count() const { return static_cast<int64_t>(plan_.circuit.gates.size()); }

    // For a circuit object after prepare(): the table for a call of many shots, from the circuit with its loops written out.
    // False if the circuit has more than `most_written` operations or the table is too large, and then the run goes through the gates.
    bool make_core_table(int64_t most_written) {
        if (plan_.core->totals().operations > most_written) return false;
        write_out();
        const int64_t gates = gate_count();
        const bool made = make_table(std::min((int64_t{1} << 31) - 1, kTableSize + 32 * gates), gates / kGatesPerFill, -1, kRowWords);
        // The run from the table needs the noise only, and the other one reads the circuit object.
        Circuit& c = plan_.circuit;
        const auto drop = [](auto&... all) { ((all = std::remove_reference_t<decltype(all)>{}), ...); };
        drop(c.gates, c.gate_runs, c.factors, c.terms, c.ends);
        if (made) {
            drop(plan_.runs.runs, plan_.runs.rounds);
        } else {
            for (Group& g : c.groups) drop(g.pairs);
        }
        return made;
    }

    // Shots first .. first + count - 1 of the stream of a key, to the first rows of det and obs.
    void sample(uint64_t start, uint64_t gamma, int64_t first, int64_t count, nb::handle det, nb::handle obs, bool packed,
                const std::string& isa_text, bool from_table, int write) const {
        const Circuit& c = plan_.circuit;
        Isa isa;
        if (!ready_ || (from_table && !table_) || !isa_from_name(isa_text, isa) || !isa_supported(isa) || first < 0 || count < 0 ||
            (packed && c.q != 2) || (write != static_cast<int>(Write::all) && write != static_cast<int>(Write::stream) && write != static_cast<int>(Write::clear))) {
            throw nb::value_error("FrameForward: the arguments of a draw are not valid");
        }
        check_end(first, count);
        const int64_t columns = static_cast<int64_t>(c.ends.size()) - 1;
        Py_buffer views[2];
        int held = 0;
        const auto release = [&] {
            while (held) PyBuffer_Release(&views[--held]);
        };
        Target out{};
        out.width[0] = c.detectors;
        out.width[1] = columns - c.detectors;
        bool good = true;
        const nb::handle arrays[2] = {det, obs};
        for (int part = 0; part < 2 && good; ++part) {
            Py_buffer& v = views[part];
            if (PyObject_GetBuffer(arrays[part].ptr(), &v, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
                release();
                throw nb::python_error();
            }
            ++held;
            const int64_t width = packed ? (out.width[part] + 7) / 8 : out.width[part];
            const auto item = static_cast<int>(v.itemsize);
            // One letter is an aligned integer in the byte order of the machine. NumPy writes '<', '>' or '=' before the others.
            const char* const format = v.format ? v.format : "B";
            good = format[0] && !format[1] && std::strchr("bBhHiIlLqQ", format[0]) && v.ndim == 2 && v.shape[0] >= count && v.shape[1] == width && (!packed || item == 1) &&
                   (item == 1 || item == 2 || item == 4 || item == 8) && (part == 0 || packed || item == out.item);
            out.item = packed ? 0 : item;
            out.data[part] = static_cast<uint8_t*>(v.buf);
        }
        if (!good) {
            release();
            throw nb::value_error("FrameForward: an array has the wrong shape or type");
        }
        out.how = static_cast<Write>(write);
        try {
            run(start, gamma, first, count, out, isa, from_table);
        } catch (...) {
            release();
            throw;
        }
        release();
    }

    SDIM_FIRST_CALL bool sizes(int64_t& detectors, int64_t& observables, int64_t& q) const override {
        const Circuit& c = plan_.circuit;
        detectors = c.detectors;
        observables = static_cast<int64_t>(c.ends.size()) - 1 - c.detectors;
        q = c.q;
        return ready_;
    }

    SDIM_FIRST_CALL int64_t column_words(bool from_table) const override {
        if (!ready_ || plan_.circuit.q != 2 || has_observables() || (from_table && (!table_ || table_->places.empty()))) return 0;
        return std::max<int64_t>(8, plan_.shots / 64);
    }
    void draw_columns(uint64_t start, uint64_t gamma, int64_t first, int64_t count, uint64_t* columns, int64_t words, Isa isa, bool from_table,
                      const ColumnReader& reader) const override {
        check_end(first, count);
        const int64_t block = column_words(from_table);
        const bool few = !from_table && words > 0 && words < block && std::has_single_bit(static_cast<uint64_t>(words)) && count <= 64 * words;
        if (!block || first % (64 * block) || (words != block && !few)) {
            throw nb::value_error("FrameForward: the arguments of a draw are not valid");
        }
        Target out{};
        out.width[0] = plan_.circuit.detectors;
        out.columns = columns;
        out.column_shift = std::countr_zero(static_cast<uint64_t>(64 * words));
        run(start, gamma, first, count, out, isa, from_table, &reader);
    }

    void draw(uint64_t start, uint64_t gamma, int64_t count, uint8_t* det, uint8_t* obs, int item, Isa isa,
              bool from_table) const override {
        if (!ready_ || (from_table && !table_) || count < 0 || (!item && plan_.circuit.q != 2)) {
            throw nb::value_error("FrameForward: the arguments of a draw are not valid");
        }
        int64_t q = 0;
        Target out{};
        sizes(out.width[0], out.width[1], q);
        out.data[0] = det;
        out.data[1] = obs;
        out.item = item;
        out.how = Write::all;
        run(start, gamma, 0, count, out, isa, from_table);
    }

    // The rows from .. to - 1 of the arrays of a call of `count` shots, whose first row is shot `first`.
    void draw_core(uint64_t start, uint64_t gamma, int64_t first, int64_t from, int64_t to, int64_t count, uint8_t* det, uint8_t* obs,
                   int item, Isa isa, bool from_table, double expected) const {
        Target out{};
        // With more events than _MOST_EVENTS of sdim._frame_forward, a run takes fewer shots together.
        out.most_words = static_cast<int>(std::clamp(static_cast<double>(int64_t{1} << 22) / (64 * expected + 1), 1.0, 8.0));
        out.width[0] = plan_.core->totals().detectors;
        out.width[1] = plan_.core->totals().observables;
        const auto row = [&](int part) { return item ? out.width[part] * item : (out.width[part] + 7) / 8; };
        out.data[0] = det + from * row(0);
        out.data[1] = obs + from * row(1);
        out.item = item;
        // As sdim._backend.write_of decides.
        const auto large = [&](int64_t least) { return row(0) + row(1) >= least / std::max<int64_t>(count, 1); };
        out.how = row(0) <= kSharedRow ? (large(kSharedStreamBytes) ? Write::stream : Write::all)
                  : large(kSparseStreamBytes) ? Write::stream : large(kStreamBytes) ? Write::clear : Write::all;
        run(start, gamma, first + from, to - from, out, isa, from_table);
    }

    // Shots first .. first + count - 1 of a circuit object. Without `obs` the columns of `det` are the M, M_X and RESET outcomes as
    // shifts from the reference shot, or with `reference` their values.
    void sample_object(uint64_t start, uint64_t gamma, int64_t first, int64_t count, nb::handle det, nb::handle obs, bool packed,
                       int most_words, const std::string& isa_text, std::optional<I64> reference) const {
        Isa isa;
        if (!ready_ || !plan_.core || !isa_from_name(isa_text, isa) || !isa_supported(isa) || first < 0 || count < 0 || (packed && plan_.circuit.q != 2)) {
            throw nb::value_error("FrameForward: the arguments of a draw are not valid");
        }
        struct Views {
            Py_buffer all[2];
            int held = 0;
            ~Views() {
                while (held) PyBuffer_Release(&all[--held]);
            }
        } views;
        Target out{};
        out.raw = obs.is_none();
        out.most_words = std::max(most_words, 1);
        out.width[0] = out.raw ? plan_.circuit.records : plan_.core->totals().detectors;
        out.width[1] = out.raw ? 0 : plan_.core->totals().observables;
        for (int part = 0; part < (out.raw ? 1 : 2); ++part) {
            Py_buffer& view = views.all[part];
            if (PyObject_GetBuffer((part ? obs : det).ptr(), &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) throw nb::python_error();
            ++views.held;
            const auto item = static_cast<int>(view.itemsize);
            if (view.ndim != 2 || view.shape[0] < count || view.shape[1] != (packed ? (out.width[part] + 7) / 8 : out.width[part]) ||
                !(item == 1 || (!packed && (item == 2 || item == 4 || item == 8))) || (part && item != views.all[0].itemsize)) {
                throw nb::value_error("FrameForward: an array has the wrong shape or type");
            }
            out.item = packed ? 0 : item;
            out.data[part] = static_cast<uint8_t*>(view.buf);
        }
        if (reference) {
            const auto q = static_cast<uint64_t>(plan_.circuit.q);
            const int64_t *from = reference->data(), *to = from + reference->size();
            if (!out.raw || to - from != out.width[0] || std::any_of(from, to, [&](int64_t v) { return static_cast<uint64_t>(v) >= q; })) {
                throw nb::value_error("FrameForward: a reference shot needs a value below q for each record");
            }
            out.reference = from;
        }
        run(start, gamma, first, count, out, isa, false);
    }

    int64_t shots() const { return plan_.shots; }
    int64_t records() const { return plan_.circuit.records; }
    nb::tuple widths() const {
        const auto columns = static_cast<int64_t>(plan_.circuit.ends.size()) - 1;
        return nb::make_tuple(plan_.circuit.detectors, columns - plan_.circuit.detectors);
    }

private:
    // What the run through the gates takes for a gate or a term and a shot, and for an event beyond what the table takes for one,
    // in units of what a place of the table takes. Of q = 3, up to 128, up to 2^15 and above. Measured with AVX2.
    static constexpr double kGateCost[4] = {0.047, 0.076, 0.144, 0.238}, kEventCost[4] = {7, 3, 4, 4};
    // As in sdim._frame_forward, where they have the same names.
    static constexpr int64_t kTableSize = int64_t{1} << 22, kGatesPerFill = 16, kMeanPlaces = 16, kRowWords = 64,
                             kStreamBytes = int64_t{1} << 22, kSparseStreamBytes = int64_t{1} << 26, kSharedStreamBytes = int64_t{48} << 20;

    // At q > 2 the most places of a set, on average, with which the table can be faster than the run through the gates. The table
    // adds some sets for each event and the run goes through every gate and every term of a detector. No limit if the events
    // are cheap also with a row of every column. table_cost() decides, and this stops tables sooner that are far too large.
    int64_t mean_places() const {
        const Circuit& c = plan_.circuit;
        const auto q = static_cast<uint64_t>(c.q);
        double sets = 0;        // of a shot
        for (const Block& b : plan_.blocks) {
            const int rank = b.form == kTwo || b.form >= kFirstEvent ? 4 : 2;
            sets += (b.every ? static_cast<double>(plan_.shots) : b.mean) * rank;
        }
        sets *= (1 - 1 / static_cast<double>(q)) / static_cast<double>(plan_.shots);
        const auto columns = static_cast<int64_t>(c.ends.size()) - 1;
        const double most = 4 * run_cost() / std::max(sets, 1e-9);
        if (most >= static_cast<double>(LongRows::cost(q, columns, columns))) return INT64_MAX >> 32;
        return static_cast<int64_t>(most);
    }

    // The time of a shot in the run through the gates, in places of a table.
    double run_cost() const {
        const Circuit& c = plan_.circuit;
        const auto steps = static_cast<double>(gate_count() + c.records + static_cast<int64_t>(c.terms.size()));
        double events = 0;
        for (const Block& b : plan_.blocks) events += b.every ? 1 : b.mean / static_cast<double>(plan_.shots);
        const int size = c.q == 3 ? 0 : c.q <= 128 ? 1 : c.q <= 1 << 15 ? 2 : 3;
        return kGateCost[size] * steps + kEventCost[size] * events;
    }

    // Bound the cost of a table with only short sets, without reading the
    // source indices again. Include every component of every drawn event,
    // even zeros. Leave a wide margin for rounding or use the exact sum.
    bool small_fits(const Table& t, double run) const {
        double bound = static_cast<double>(t.fill_places);
        for (const Block& b : plan_.blocks) {
            const int rank = t.groups[static_cast<size_t>(b.group)].rank;
            bound += LongRows::kFewEntries * rank * (b.every ? 1 : b.mean / static_cast<double>(plan_.shots));
        }
        return 2 * bound < run;
    }

    // The mean time of a shot from this table, in places.
    double table_cost(const Table& t, bool small) const {
        const auto columns = static_cast<int64_t>(plan_.circuit.ends.size()) - 1;
        const auto q = static_cast<uint64_t>(plan_.circuit.q);
        const auto cost = [&](uint32_t set) { return static_cast<double>(LongRows::cost(q, columns, int64_t{t.ends[set + 1]} - t.ends[set])); };
        double all = 0;
        for (const Block& b : plan_.blocks) {
            const Table::Sources& sources = t.groups[static_cast<size_t>(b.group)];
            const int64_t first = b.first * sources.rank, end = (b.first + b.count) * sources.rank;
            double places = 0;
            // Keep exactly the same sum as the double loop, up to 2^53.
            if (small && end - first <= (int64_t{1} << 53) / LongRows::kFewEntries) {
                uint64_t entries = 0;
                for (int64_t i = first; i < end; ++i) {
                    const uint32_t set = sources.sets[static_cast<size_t>(i)];
                    entries += t.ends[set + 1] - t.ends[set];
                }
                places = static_cast<double>(entries);
            } else {
                for (int64_t i = first; i < end; ++i) places += cost(sources.sets[static_cast<size_t>(i)]);
            }
            all += places / static_cast<double>(b.count) * (b.every ? 1 : b.mean / static_cast<double>(plan_.shots));
        }
        for (const Table::Fill& f : t.fills) all += cost(f.reach.set);
        return all * (1 - 1 / static_cast<double>(q));
    }

    // The rows of the sets that reach many columns, for those that the noise or a fill uses.
    static void set_long_rows(Table& t, const Circuit& c) {
        const auto columns = static_cast<int64_t>(c.ends.size()) - 1;
        auto rows = std::make_unique<LongRows>(static_cast<uint64_t>(c.q), columns, t.ends.size() - 1);
        const auto need = [&](uint32_t set) {
            const uint32_t begin = t.ends[set], end = t.ends[set + 1];
            if (rows->number(set) >= 0 || !rows->takes(int64_t{end} - begin)) return;
            rows->start(set, int64_t{end} - begin);
            for (uint32_t k = begin; k < end; ++k) rows->put(t.places[k], t.coefs[k]);
        };
        for (const Table::Sources& group : t.groups) {
            for (const uint32_t set : group.sets) need(set);
        }
        for (const Table::Fill& f : t.fills) need(f.reach.set);
        if (!rows->empty()) t.long_rows = std::move(rows);
    }

    // What a loop has written so far.
    struct Written {
        size_t gates = 0, runs = 0, last_end = 0, measured = 0;
        int64_t record = 0;
        std::vector<std::pair<size_t, size_t>> groups;      // the gates and runs of each
    };
    // A loop in write_out(). The rounds after the second one are copies of it, unless `whole`.
    struct OpenLoop {
        const CoreRun *body, *stop;
        int64_t left, done;
        bool whole;
        size_t first = 0;       // of its gate runs, the first one that is its own
        Written before = {};    // the second round
    };

    // The gates of the runs of a circuit object with its loops written out, and at least as many as they have runs. An array that
    // grows as it is written touches new pages for each of its sizes, which takes longer than to write it.
    struct WrittenSizes {
        size_t gates = 0, runs = 0;
        std::vector<std::pair<size_t, size_t>> noise;       // the gates and runs of each group
    };
    static WrittenSizes written_sizes(const Plan& p) {
        const std::vector<CoreRun>& all = p.runs.runs;
        WrittenSizes out;
        out.noise.resize(p.circuit.groups.size());
        std::vector<std::pair<const CoreRun*, int64_t>> open;       // the end of each loop, and the rounds of those around it
        int64_t times = 1;
        for (const CoreRun *at = all.data(), *const stop = at + all.size(); at != stop; ++at) {
            while (!open.empty() && open.back().first == at) {
                times = open.back().second;
                open.pop_back();
            }
            if (at->gate == kRunLoop) {
                open.emplace_back(at + 1 + at->row, times);
                times *= at->count;
            } else if (at->gate == kN1 || at->gate == kN2) {
                const auto group = p.noise[static_cast<size_t>(at->kind)].first;
                if (group < 0) continue;
                auto& [gates, runs] = out.noise[static_cast<size_t>(group)];
                gates += static_cast<size_t>(times * at->count);
                runs += static_cast<size_t>(times);
            } else if (at->gate != kDetector && at->gate != kObservable) {
                const size_t each = at->gate == kMeasureReset ? 2 : 1;
                out.gates += static_cast<size_t>(times * at->count) * each;
                out.runs += static_cast<size_t>(times) * (each == 2 ? 2 * static_cast<size_t>(at->count) : 1);
            }
        }
        return out;
    }

    // The gates, noise and sums of the circuit object, as read_store() leaves them. Without `sums` it has none.
    // With `fold` the groups of noise keep the rounds of a loop as folds.
    SDIM_FIRST_CALL void write_out(bool sums = true, bool fold = false) {
        Plan& p = plan_;
        Circuit& c = p.circuit;
        const CircuitCore& core = *p.core;
        std::vector<int32_t> measured;      // the row of each record that lookbacks count
        if (sums) measured.reserve(static_cast<size_t>(core.totals().measured));
        std::vector<Term> logical;
        std::vector<int64_t> logical_ends;
        int64_t record = 0;
        for (Group& g : c.groups) g = Group{};
        c.ends.assign(1, 0);
        const WrittenSizes sizes = written_sizes(p);
        c.gates.reserve(sizes.gates);
        c.gate_runs.reserve(sizes.runs);
        for (size_t g = 0; !fold && g < c.groups.size(); ++g) {
            c.groups[g].pairs.reserve(sizes.noise[g].first);
            c.groups[g].runs.reserve(sizes.noise[g].second);
            c.groups[g].guide.reserve((sizes.noise[g].first >> Group::kGuide) + 1);
        }
        const auto take = [](Group::Pair* to, const uint32_t* w, int64_t count, bool two, uint32_t second) {
            if (two) {
                std::memcpy(to, w, static_cast<size_t>(count) * sizeof(Group::Pair));
            } else {
                for (int64_t i = 0; i < count; ++i) to[i] = {w[i], second};
            }
        };
        const auto written = [&] {
            Written now{c.gates.size(), c.gate_runs.size(), c.gates.size(), measured.size(), record, {}};
            for (const Group& g : c.groups) now.groups.emplace_back(g.pairs.size(), g.runs.size());
            return now;
        };
        size_t known = 0;           // the gates of c.rounds
        // Writes the rounds after the second one.
        const auto repeat = [&](const OpenLoop& loop) SDIM_FIRST_CALL {
            const Written& old = loop.before;
            const int64_t times = loop.left, gates = static_cast<int64_t>(c.gates.size() - old.gates), records = record - old.record;
            const size_t runs = c.gate_runs.size() - old.runs;
            repeat_rows(c.gates, old.gates, times);
            // A round can begin with more gates of the last run.
            const size_t joined = old.runs ? c.gate_runs[old.runs - 1].end - old.last_end : 0;
            if (runs == 0) {
                if (gates) c.gate_runs.back().end = c.gates.size();
            } else {
                const std::vector<GateRun> round(c.gate_runs.begin() + static_cast<std::ptrdiff_t>(old.runs), c.gate_runs.end());
                c.gate_runs.reserve(c.gate_runs.size() + runs * static_cast<size_t>(times));
                for (int64_t k = 1; k <= times; ++k) {
                    c.gate_runs.back().end += joined;
                    for (const GateRun& r : round) c.gate_runs.push_back({r.code, r.end + static_cast<size_t>(k * gates)});
                }
                const size_t end = c.gate_runs.size() - 1, first = loop.first + (joined > 0);    // the last run can still get longer
                if (end > first && end - first >= 3 * runs) {
                    c.rounds.push_back({first, runs, end});
                    known += static_cast<size_t>(times + 2) * static_cast<size_t>(gates);
                }
            }
            for (size_t g = 0; g < c.groups.size(); ++g) {
                const auto [pairs, noise_runs] = old.groups[g];
                if (fold) c.groups[g].fold(pairs, noise_runs, times, gates);
                else c.groups[g].repeat(pairs, noise_runs, times, gates);
            }
            repeat_rows(measured, old.measured, times, [&](int32_t row, int64_t k) { return static_cast<int32_t>(row + k * records); });
            record += times * records;
        };
        std::vector<OpenLoop> open;
        bool nested = false;
        const CoreRun *at = p.runs.runs.data(), *const stop = at + p.runs.runs.size();
        while (true) {
            if (!open.empty() && at == open.back().stop) {
                OpenLoop& loop = open.back();
                ++loop.done;
                --loop.left;
                if (loop.left > 0 && !loop.whole) {
                    if (loop.done == 1) loop.before = written();
                    if (loop.done == 2) {
                        repeat(loop);
                        loop.left = 0;
                    }
                }
                if (loop.left > 0) at = loop.body;
                else open.pop_back();
                continue;
            }
            if (at == stop) break;
            const CoreRun& run = *at++;
            if (run.gate == kRunLoop) {
                // Lookbacks can leave a round, and each MUL has a number of its own.
                const CoreRun* const end = at + run.row;
                const bool whole = std::any_of(at, end, [](const CoreRun& r) {
                    return r.gate == kRunLoop || r.gate == kDetector || r.gate == kObservable || r.gate == kMul;
                });
                nested = nested || !open.empty();
                open.push_back({at, end, run.count, 0, whole, c.gate_runs.size()});
                continue;
            }
            const auto* words = reinterpret_cast<const uint32_t*>(run.at);
            const int32_t code = run.gate;
            if (run.count == 0) continue;
            if (code == kN1 || code == kN2) {
                const auto [group, kind] = p.noise[static_cast<size_t>(run.kind)];
                if (group < 0) continue;
                take(c.groups[static_cast<size_t>(group)].add(run.count, static_cast<uint32_t>(c.gates.size()), kind), words, run.count,
                     code == kN2, 0);
            } else if (code == kDetector || code == kObservable) {
                std::vector<Term>& terms = code == kDetector ? c.terms : logical;
                std::vector<int64_t>& ends = code == kDetector ? c.ends : logical_ends;
                for (int64_t row = run.row; row < run.row + run.count; ++row) {
                    const int32_t *w = core.words() + core.start(row), *end = core.words() + core.end(row);
                    const int step = core.kind(row).shape == CoreShape::records ? 1 : 2;
                    for (; w != end; w += step) terms.push_back({measured[measured.size() + static_cast<size_t>(int64_t{*w})], step == 1 ? 1 : w[1]});
                    ends.push_back(static_cast<int64_t>(terms.size()));
                }
            } else if (code == kMeasureReset) {
                for (int64_t i = 0; i < run.count; ++i) {
                    *c.add(kM, 1) = {words[i], 0};
                    *c.add(kReset, 1) = {words[i], 0};
                    if (sums) measured.push_back(static_cast<int32_t>(record));
                    record += 2;
                }
            } else {
                uint32_t second = 0;
                if (code == kMul) {
                    const CoreKind& kind = core.kinds()[static_cast<size_t>(run.kind)];
                    second = static_cast<uint32_t>(c.factors.size() / 2);
                    c.factors.push_back(kind.factor);
                    c.factors.push_back(kind.inverse);
                }
                take(c.add(static_cast<uint32_t>(code), run.count), words, run.count, code >= kCnot && code <= kSwap, second);
                if (sums && (code == kM || code == kMX)) {
                    for (int64_t i = 0; i < run.count; ++i) measured.push_back(static_cast<int32_t>(record + i));
                }
                if (code >= kM && code <= kReset) record += run.count;
            }
        }
        // Other stretches that repeat are found in the gates, if they can matter next to the loops.
        c.loops = !nested && known > 0 && c.gates.size() - known <= std::max(known, kLeastGates);
        std::reverse(c.rounds.begin(), c.rounds.end());
        const auto base = static_cast<int64_t>(c.terms.size());
        c.terms.insert(c.terms.end(), logical.begin(), logical.end());
        for (const int64_t e : logical_ends) c.ends.push_back(base + e);
    }

    // The run of sample() and draw(), without the GIL.
    bool has_observables() const { return static_cast<int64_t>(plan_.circuit.ends.size()) - 1 != plan_.circuit.detectors; }

    // The places of sets that are rows of bits, which draw_columns() needs. None for sets with many places, which are slow one by one.
    static void list_places(Table& t) {
        const auto words = static_cast<size_t>(t.words), sets = t.bits.size() / words;
        size_t all = 0;
        for (const uint64_t w : t.bits) all += static_cast<size_t>(std::popcount(w));
        if (all > sets * (8 + 4 * words)) return;
        t.ends.assign(1, 0);
        t.ends.reserve(sets + 1);
        t.places.clear();
        t.places.reserve(all + 4);
        for (size_t i = 0; i < t.bits.size(); ++i) {
            for (uint64_t w = t.bits[i]; w; w &= w - 1) t.places.push_back(static_cast<uint32_t>(i % words * 64) + static_cast<uint32_t>(std::countr_zero(w)));
            if (i % words == words - 1) t.ends.push_back(static_cast<uint32_t>(t.places.size()));
        }
        t.places.resize(all + 4);       // a reader copies four places at once
    }

    // A stream has 2^56 pair numbers (sdim/_poisson_plan.py), and a shot has a number below 2^63.
    void check_end(int64_t first, int64_t count) const {
        const uint64_t end = static_cast<uint64_t>(first) + static_cast<uint64_t>(count);
        if (end >> 63 || end / static_cast<uint64_t>(plan_.shots) + 1 > (uint64_t{1} << 56) / std::max<uint64_t>(1, plan_pairs(plan_)))
            throw nb::value_error("the stream of this seed has no more shots");
    }

    void run(uint64_t start, uint64_t gamma, int64_t first, int64_t count, const Target& out, Isa isa, bool from_table,
             const ColumnReader* reader = nullptr) const {
        // The sums cost as much as some ten counts without them.
        const bool kept_counts = count > kFewTiles * plan_.shots;
        if (kept_counts) std::call_once(counted_, [&] { set_counts(); });
        const auto as = [&](auto ring) {
            nb::gil_scoped_release unlocked;
            sample_as(plan_, from_table ? table_.get() : nullptr, ring, start, gamma, slow_count_, kept_counts, first, count, out, isa, reader);
            if (out.how != Write::all) write_fence();
        };
        const int64_t q = plan_.circuit.q;
        if (count == 0) return;
        if (first == 0 && count == 1 && !from_table && !reader && !plan_.core && !out.columns && !out.raw &&
            (q == 2 || (out.item && plan_.fill_width % kLanes == 0))) {
            nb::gil_scoped_release unlocked;
            if (q == 2) {
                Run<Bits> single(plan_, {}, start, gamma, slow_count_, kept_counts);
                single.first_row(out);
            } else {
                Run<Residues<uint32_t>> single(plan_, {static_cast<uint64_t>(q), isa}, start, gamma, slow_count_, kept_counts);
                single.first_row(out);
            }
            if (out.how != Write::all) write_fence();
            return;
        }
        if (q == 2) {
            as(Bits{});
        } else if (q == 3) {
            as(Trits{3, isa});
        } else if (q <= 128) {
            as(Residues<uint8_t>{static_cast<uint64_t>(q), isa});
        } else if (q <= 1 << 15) {
            as(Residues<uint16_t>{static_cast<uint64_t>(q), isa});
        } else {
            as(Residues<uint32_t>{static_cast<uint64_t>(q), isa});
        }
    }

    mutable Plan plan_;     // only `counts` changes once it is ready
    std::vector<Plain> plain_;
    bool sums_ = true;
    std::unique_ptr<Table> table_;
    // The full blocks of a group have one mean, so there are few tables. Threads can draw meanwhile, without them.
    void set_counts() const {
        for (Block& b : plan_.blocks) {
            if (b.every) continue;
            if (plan_.counts.empty() || plan_.counts.back().mean() != b.mean) plan_.counts.emplace_back(b.mean);
            b.counts = plan_.counts.size() - 1;
        }
    }

    nb::object slow_count_;
    mutable std::once_flag counted_;     // only under the GIL, so no fork of Python finds it taken
    // The object reader has already found its quiet suffix. With flat
    // gates, check once whether no Z component can reach any record.
    // Then the forwards pass can also skip the initial and reset fills.
    void mark_ready() {
        Circuit& c = plan_.circuit;
        if (!plan_.core && std::none_of(c.gate_runs.begin(), c.gate_runs.end(), [](const auto& run) {
                return run.code == kH || run.code == kHInv || run.code == kMX;
            })) {
            plan_.quiet = 0;
            c.only_relations = true;
        }
        ready_ = true;
    }
    bool ready_ = false;
    std::shared_ptr<const CircuitCore> held_core_;      // of read_core_kinds()
};

// The next 64 bits of a NumPy BitGenerator, from its capsule, whose struct NumPy documents in numpy/random/bitgen.h. The
// caller holds the lock of the generator.
uint64_t next_uint64(nb::handle capsule) {
    struct BitGen {
        void* state;
        uint64_t (*next_uint64)(void*);
    };
    const auto* bits = static_cast<const BitGen*>(PyCapsule_GetPointer(capsule.ptr(), "BitGenerator"));
    if (bits == nullptr) throw nb::python_error();
    return bits->next_uint64(bits->state);
}

}  // namespace

// _TABLE_SHOTS of sdim._frame_forward.
static constexpr int64_t kTableShots = 256, kTableShotsAbove = 64;

struct CoreFrame {
    std::shared_ptr<const CircuitCore> core;
    std::unique_ptr<FrameForward> own;
    nb::object plan;                // or the FrameForward of a ForwardPlan
    FrameForward* frame = nullptr;
    double expected = 0.0;          // events in a shot
    bool from_table = false;
};

bool wants_table(const CircuitCore& core, int64_t shots) { return shots >= (core.dimension() == 2 ? kTableShots : kTableShotsAbove); }

size_t core_frame_bytes(const CoreFrame& f) { return f.frame->bytes(); }
int64_t core_frame_tile(const CoreFrame& f) { return f.frame->shots(); }
uint64_t core_frame_pairs(const CoreFrame& f) { return f.frame->pairs(); }
const CircuitCore& core_frame_circuit(const CoreFrame& f) { return *f.core; }
nb::tuple core_frame_work(const CoreFrame& f) {
    const CoreTotals& all = f.core->totals();
    return nb::make_tuple(f.core->dimension() > 2, all.records, all.detectors + all.observables, f.expected, f.from_table);
}

std::shared_ptr<const CoreFrame> make_core_frame(std::shared_ptr<const CircuitCore> core, nb::handle rate_of, nb::object slow_count,
                                                 int64_t per_word, int64_t fill_width, int64_t most_work, int64_t most_written, bool table) {
    auto made = std::make_shared<CoreFrame>();
    made->own = std::make_unique<FrameForward>(core->qudits(), core->dimension());
    made->frame = made->own.get();
    made->core = std::move(core);
    if (!made->frame->read_core(*made->core, CoreList::frames, rate_of)) return nullptr;
    made->expected = made->frame->prepare(per_word, fill_width, kEvents, most_work, int64_t{1} << 14, std::move(slow_count));
    made->from_table = table && made->frame->make_core_table(most_written);
    return made;
}

std::shared_ptr<const CoreFrame> core_frame_of(std::shared_ptr<const CircuitCore> core, nb::object plan, double expected,
                                               int64_t most_written, bool table) {
    auto made = std::make_shared<CoreFrame>();
    made->frame = &nb::cast<FrameForward&>(plan);
    if (!made->frame->of_core(*core)) return nullptr;
    made->plan = std::move(plan);
    made->core = std::move(core);
    made->expected = expected;
    made->from_table = table && made->frame->make_core_table(most_written);
    return made;
}

void draw_core_frame(const CoreFrame& f, nb::handle share, uint64_t start, uint64_t gamma, int64_t first, int64_t count, uint8_t* det,
                     uint8_t* obs, int item, Isa isa) {
    // As FrameForward::sample says.
    const uint64_t stop = static_cast<uint64_t>(first) + static_cast<uint64_t>(count);
    if (first < 0 || count < 0 || stop >> 63 ||
        stop / static_cast<uint64_t>(f.frame->shots()) + 1 > (uint64_t{1} << 56) / std::max<uint64_t>(1, f.frame->pairs()))
        throw nb::value_error("the stream of this seed has no more shots");
    const auto draw = [&](int64_t from, int64_t to) {
        if (from < 0 || to > count || from > to) throw nb::value_error("these aren't shots of the call");
        f.frame->draw_core(start, gamma, first, from, to, count, det, obs, item, isa, f.from_table, f.expected);
    };
    // The parts meet at multiples of `size`, so that no tile is drawn twice.
    const int64_t size = std::max<int64_t>(f.frame->shots(), 512);
    if (count <= size) {
        draw(0, count);
    } else {        // it has called `draw` for all shots, and no thread is in it any more, when it returns or raises
        const CoreTotals& all = f.core->totals();
        share(nb::cpp_function(draw), count, size, f.core->dimension() > 2, all.records, all.detectors + all.observables, f.expected,
              f.from_table);
    }
}

bool core_events(const CircuitCore& core, CoreRuns& runs, nb::handle rate_of, nb::object slow_count, int64_t per_word, int64_t fill_width,
                 int64_t most_work, uint64_t start, uint64_t gamma, std::vector<CoreRecords::Error>& out) {
    FrameForward frame(core.qudits(), core.dimension());
    if (!frame.read_core(core, CoreList::noise, rate_of)) return false;
    frame.prepare(per_word, fill_width, kEvents, most_work, int64_t{1} << 14, std::move(slow_count));
    frame.core_events(start, gamma, out);
    runs = frame.take_runs();
    return true;
}

bool core_read_kinds(std::shared_ptr<const CircuitCore> core, nb::handle frame, bool frames, nb::handle kind_of) {
    return nb::cast<FrameForward&>(frame).read_core_kinds(std::move(core), frames ? CoreList::frames : CoreList::noise, kind_of);
}

bool core_events_of(const CircuitCore& core, nb::handle frame, CoreRuns& runs, uint64_t start, uint64_t gamma,
                    std::vector<CoreRecords::Error>& out) {
    const auto& plan = nb::cast<const FrameForward&>(frame);
    if (!plan.of_core(core)) return false;
    plan.core_events(start, gamma, out);
    runs = plan.runs();
    return true;
}

nb::object new_small_frame(int64_t n, int64_t q, SmallFrame*& made) {
    auto own = std::make_unique<FrameForward>(n, q);
    FrameForward* frame = own.get();
    nb::object object = nb::cast(own.release(), nb::rv_policy::take_ownership);
    made = frame;
    return object;
}

SDIM_FIRST_CALL nb::object new_record_frame(int64_t n, int64_t q, RecordFrame*& made) {
    auto own = std::make_unique<FrameForward>(n, q);
    made = own.get();
    return nb::cast(own.release(), nb::rv_policy::take_ownership);
}

SmallFrame* small_frame_of(nb::handle plan) {
    return nb::isinstance<FrameForward>(plan) ? nb::inst_ptr<FrameForward>(plan) : nullptr;
}

void bind_frame_forward(nb::module_& m) {
    m.def("next_uint64", &next_uint64);
    m.def("read_list_sums", &read_list_sums);
    m.def("forward_kernel_from_cpuid", [](const std::string& isa, uint32_t max_leaf, uint32_t leaf1_ecx, uint32_t leaf1_edx,
                                          uint32_t leaf7_ebx, uint32_t max_ext_leaf, uint32_t ext1_ecx, uint64_t xcr0, bool os_zmm) {
        Isa asked;
        if (!isa_from_name(isa, asked)) throw nb::value_error("unknown instruction set");
        return std::string(isa_name(kernel_of(asked, {max_leaf, leaf1_ecx, leaf1_edx, leaf7_ebx, max_ext_leaf, ext1_ecx, xcr0, os_zmm})));
    }, "The kernel (\"scalar\", \"avx2\" or \"avx512\") that FrameForward.sample runs for `isa` on an x86-64 CPU with these CPUID "
       "words and XCR0. Always \"scalar\" in a build without those kernels. For tests.");
    nb::class_<FrameForward>(m, "FrameForward")
        .def(nb::init<int64_t, int64_t>())
        .def("read", &FrameForward::read)
        .def("leave_sums", &FrameForward::leave_sums, "Makes read() and read_plain() leave out the detectors and observables.")
        .def("read_plain", &FrameForward::read_plain)
        .def("prepare", &FrameForward::prepare)
        .def("parts", &FrameForward::parts)
        .def("block_count", &FrameForward::block_count)
        .def("load", &FrameForward::load)
        .def("counts", &FrameForward::counts)
        .def("gates", &FrameForward::gates)
        .def("factors", &FrameForward::factors)
        .def("take_records", &FrameForward::take_records)
        .def("sample_object", &FrameForward::sample_object, "start"_a, "gamma"_a, "first"_a, "count"_a, "det"_a, "obs"_a.none(), "packed"_a,
             "most_words"_a, "isa"_a, "reference"_a.noconvert().none() = nb::none())
        .def("bytes", &FrameForward::bytes)
        .def("gate_rows", &FrameForward::gate_rows)
        .def("take_relations", &FrameForward::take_relations, "ends"_a, "rows"_a, "factors"_a, "constant"_a = false)
        .def("finish", &FrameForward::finish, "shots"_a, "fill_width"_a, "per_word"_a, "blocks"_a, "kinds"_a, "cells"_a,
             "choices"_a, "slow_count"_a.none())
        .def("make_table", &FrameForward::make_table)
        .def("gate_count", &FrameForward::gate_count)
        .def("sample", &FrameForward::sample)
        .def("shots", &FrameForward::shots)
        .def("records", &FrameForward::records)
        .def("widths", &FrameForward::widths);
}

}  // namespace sdim_native
