// sdim.stim_io.to_stim: the Stim text of a circuit, from its arrays with their loops or from its list.
//
// It gives the text of the Python loop in sdim.stim_io, and None for any input it is not certain of (another type, a
// value out of range, an expression of another form), so that the Python loop then runs and raises or writes what it
// always did. It holds the GIL, since it reads Python objects, and runs no Python code while it reads the arrays.
#include "circuit_text.hpp"
#include "signals.hpp"
#include "text_write.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <optional>

namespace nb = nanobind;

namespace sdim_native {
namespace {

// An exact Python int that fits int64.
bool exact_int(PyObject* object, long long& value) {
    if (!object || !PyLong_CheckExact(object)) return false;
    int overflow = 0;
    value = PyLong_AsLongLongAndOverflow(object, &overflow);
    return !overflow;
}

// An exact Python str as UTF-8 (False for surrogates, which UTF-8 cannot hold).
bool exact_str(PyObject* object, std::string_view& text) {
    if (!object || !PyUnicode_CheckExact(object)) return false;
    Py_ssize_t size = 0;
    const char* data = PyUnicode_AsUTF8AndSize(object, &size);
    if (!data) {
        PyErr_Clear();
        return false;
    }
    text = {data, static_cast<std::size_t>(size)};
    return true;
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

// The records of an expression mod 2, one with an even coefficient twice, as from_stim and the code circuits write it: "0" or a sum of
// [c*]rec[k] with + and - between the terms. False for any other text, so that the Python route decides it.
bool parse_expression(std::string_view s, std::vector<long long>& records) {
    records.clear();
    if (s == "0") return true;
    const std::size_t size = s.size();
    std::size_t i = 0;
    auto spaces = [&] {
        while (i < size && s[i] == ' ') ++i;
    };
    auto digits = [&](long long& value) {
        const std::size_t start = i;
        value = 0;
        while (i < size && s[i] >= '0' && s[i] <= '9') {
            if (i - start >= 15) return false;
            value = value * 10 + (s[i] - '0');
            ++i;
        }
        return i > start;
    };
    if (i < size && s[i] == '-') {
        ++i;
        spaces();
    }
    // The compiled form of a longer sum can be refused for its depth, which the Python route says.
    for (int term = 0; term < 500; ++term) {
        long long coefficient = 1;
        if (i < size && s[i] >= '0' && s[i] <= '9') {
            const std::size_t start = i;
            if (!digits(coefficient) || (s[start] == '0' && i - start > 1)) return false;
            spaces();
            if (i >= size || s[i] != '*') return false;
            ++i;
            spaces();
        }
        if (s.substr(i, 4) != "rec[") return false;
        i += 4;
        spaces();
        bool negative = false;
        if (i < size && (s[i] == '-' || s[i] == '+')) {
            negative = s[i] == '-';
            ++i;
            spaces();
        }
        long long k;
        const std::size_t start = i;
        if (!digits(k) || (s[start] == '0' && i - start > 1)) return false;
        if (negative) k = -k;
        spaces();
        if (i >= size || s[i] != ']') return false;
        ++i;
        records.push_back(k);
        if (coefficient % 2 == 0) records.push_back(k);         // it cancels, but its record has to exist
        if (i == size) return true;
        spaces();
        if (i >= size || (s[i] != '+' && s[i] != '-')) return false;
        ++i;
        spaces();
    }
    return false;
}

// Sorts the records and takes out pairs of equal ones.
void cancel_pairs(std::vector<long long>& records) {
    std::sort(records.begin(), records.end());
    std::size_t kept = 0;
    for (std::size_t j = 0; j < records.size();) {
        std::size_t end = j;
        while (end < records.size() && records[end] == records[j]) ++end;
        if ((end - j) % 2) records[kept++] = records[j];
        j = end;
    }
    records.resize(kept);
}

// The kinds of instruction, in the order of the names sdim.stim_io passes.
enum Kind { SKIP, TICK, DETECTOR, OBSERVABLE, ONE, TWO, CCZ, PRODUCT, OUTPUT, DECISION, FEEDBACK, N1, N2, KINDS };

// The parameters of a call: a dict, or the names and values that a row of a store has, or the numbers of a sum.
struct Params {
    PyObject* dict = nullptr;
    PyObject *keys = nullptr, *values = nullptr;    // tuples of one length
    PyObject* only = nullptr;                       // the value of the one key
    const std::int64_t* terms = nullptr;            // pairs, in the place of the None in values
    std::int64_t count = 0;

    // params[key], or nullptr when it is missing. A lookup that raises is missing too.
    PyObject* get(const char* key) const {
        if (dict != nullptr) return PyDict_GetItemString(dict, key);
        if (keys == nullptr) return nullptr;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(keys); ++i)
            if (PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(keys, i), key) == 0)
                return only != nullptr ? only : PyTuple_GET_ITEM(values, i);
        return nullptr;
    }
    // Whether key is the parameter that the terms give.
    bool summed(const char* key) const { return terms != nullptr && get(key) == Py_None; }
};

struct Gate {
    Kind kind = SKIP;
    std::string_view text;
    bool known = false;
};

class StimLines {
public:
    StimLines(std::int64_t num_qudits, nb::handle coordinates, std::int64_t ancilla)
        : num_qudits_(num_qudits), ancilla_(ancilla), has_places_(!coordinates.is_none()) {
        text.coordinates = nb::borrow(coordinates);
    }

    LoopText text;
    std::vector<std::pair<PyObject*, int>> tables;      // the pauli_probs, for the caller to check as _build_ir does

    // The calls that follow until the next begin. `cached` names the parameters of noise calls, or is -1.
    bool begin(const Gate& gate, const Params& params, bool measures, std::pair<std::int64_t, std::int64_t> cached) {
        kind_ = gate.kind;
        measures_ = measures;
        line_.clear();
        switch (kind_) {
        case SKIP:
        case TICK:
            return true;
        case DETECTOR:
        case OBSERVABLE:
            return sum(params);
        case ONE:
        case TWO:
            line_ = gate.text;
            line_ += ' ';
            return true;
        case CCZ:
        case OUTPUT: {
            PyObject* qudits = params.get("qudits");
            if (!qudits || (!PyTuple_CheckExact(qudits) && !PyList_CheckExact(qudits))) return false;
            const bool tuple = PyTuple_CheckExact(qudits);
            const Py_ssize_t n = tuple ? PyTuple_GET_SIZE(qudits) : PyList_GET_SIZE(qudits);
            line_ = "CCZ ";
            if (kind_ == OUTPUT) {
                std::string_view name;
                if (!exact_str(params.get("name"), name)) return false;
                line_ = "OUTPUT_QUBITS ";
                line_ += name;
                line_ += ' ';
            }
            for (Py_ssize_t i = 0; i < n; ++i) {
                long long x;
                if (!exact_int(tuple ? PyTuple_GET_ITEM(qudits, i) : PyList_GET_ITEM(qudits, i), x)) return false;
                x %= num_qudits_;
                if (x < 0) x += num_qudits_;
                if (i) line_ += ' ';
                append_number(line_, x);
            }
            line_ += '\n';
            return true;
        }
        case PRODUCT: {
            std::string_view pauli;
            if (!exact_str(params.get("pauli"), pauli)) return false;
            line_ = gate.text;
            line_ += ' ';
            line_ += pauli;
            line_ += '\n';
            return true;
        }
        case DECISION: {
            long long which;
            if (!record_of(params) || !exact_int(params.get("index"), which)) return false;
            line_ = "DECISION(";
            append_number(line_, which);
            line_ += ") rec[";
            return true;
        }
        case FEEDBACK: {
            std::string_view letter;
            if (!record_of(params) || !exact_str(params.get("pauli"), letter)) return false;
            if (letter == "X" || letter == "X_INV") line_ = "CX rec[";
            else if (letter == "Z" || letter == "Z_INV") line_ = "CZ rec[";
            else if (letter == "Y") line_ = "CY rec[";
            else return false;
            return true;
        }
        case N1:
        case N2: {
            if (cached.second < 0) return noise(params, noise_);
            const auto [found, fresh] = noises_.try_emplace(cached);
            if (fresh && !noise(params, found->second)) return false;
            noise_ = found->second;
            return true;
        }
        default:
            return false;
        }
    }

    // One operation of the call. q and t count for the kinds that have them.
    bool put(bool has_q, long long q, bool has_t, long long t) {
        if (has_q && q < 0) q += num_qudits_;
        if (has_t && t < 0) t += num_qudits_;
        const bool one = kind_ == ONE || kind_ == FEEDBACK || kind_ == N1, two = kind_ == TWO || kind_ == N2;
        if ((one && !has_q) || (two && (!has_q || !has_t))) return false;
        std::string& out = text.pool;
        const std::size_t from = out.size();
        bool herald = false, uses = (one || two) && q == ancilla_;
        uses = uses || (two && t == ancilla_);
        switch (kind_) {
        case SKIP:
            return true;
        case TICK:
            out += "TICK\n";
            break;
        case DETECTOR:
            if (!detector()) return false;
            break;
        case OBSERVABLE:
            events_.push_back({Event::kObservable, static_cast<std::int64_t>(sums_.size()), 0});
            sums_.push_back(records_);
            return true;
        case ONE:
        case TWO:
            out += line_;
            append_number(out, q);
            if (kind_ == TWO) {
                out += ' ';
                append_number(out, t);
            }
            out += '\n';
            if (measures_) measured();
            break;
        case CCZ:
        case OUTPUT:
        case PRODUCT:
            out += line_;
            uses = ancilla_ >= 0 && names_ancilla(std::string_view(line_).substr(line_.find(' ') + 1));
            break;
        case DECISION:
        case FEEDBACK:
            out += line_;
            if (record_ < 0) append_number(out, record_);
            else if (text.depth() == 0) append_number(out, record_ - text.records);
            else text.add_record(record_);
            out += ']';
            if (kind_ == FEEDBACK) {
                out += ' ';
                append_number(out, q);
            }
            out += '\n';
            break;
        case N1:
        case N2:
            out += noise_.text;
            append_number(out, q);
            if (kind_ == N2) {
                out += ' ';
                append_number(out, t);
                herald = noise_.herald;
                heralds_ = heralds_ || herald;
            }
            out += '\n';
            break;
        default:
            return false;
        }
        if (ancilla_ >= 0) follow(from, uses, herald, q, t);
        return true;
    }

    void open_loop(std::int64_t times, bool shared) {
        if (near_) broken_ = true;
        text.open_loop(times);
        loops_.push_back({events_.size(), scope_, sums_.size(), text.records, text.pool.size(), 0});
        events_.push_back({Event::kLoop, times, 0});
        if (shared) scope_ = text.records;
    }

    void close_loop() {
        if (near_) broken_ = true;
        const Loop loop = loops_.back();
        loops_.pop_back();
        const std::int64_t times = events_[loop.event].value;
        text.close_loop();
        scope_ = loop.scope;
        if (sums_.size() == loop.sums) {
            // No observable in it, so only its records count.
            events_.resize(loop.event);
            closed_ = std::min(closed_, loop.event);
            events_.push_back({Event::kRecords, text.records - loop.records, 0});
        } else {
            events_[loop.event].size = static_cast<std::int64_t>(events_.size() - loop.event - 1);
            closed_ = events_.size();
        }
        // What comes after the last use of the ancilla in a round is the first use of the next round.
        if (pending_ && pending_from_ >= loop.from && times > 1) {
            if (needs_ && needs_ != loop.first) broken_ = true;
            needs_ = loop.first;
        }
    }

    // The lines of the observables, which stand at the end, and the heralded noise.  False if it is left to Python.
    bool finish() {
        std::vector<std::vector<long long>> all;
        std::int64_t seen = 0;
        expand(0, events_.size(), seen, all);
        std::string& out = text.pool;
        for (std::size_t k = 0; k < all.size(); ++k) {
            out += "OBSERVABLE_INCLUDE(";
            append_number(out, static_cast<long long>(k));
            out += ')';
            append_records(all[k], text.records);
            out += '\n';
        }
        text.finish();
        settle(kReset);
        if (broken_ && heralds_) return false;
        if (!broken_) text.replace(changes_);
        return true;
    }

private:
    struct Noise {
        std::string text;               // up to the qudits
        bool herald = false;            // PAULI_CHANNEL_2 with an X on the first qudit in all its cases
        std::string heralded;
    };
    struct Event {
        enum What { kRecords, kObservable, kLoop } what;
        std::int64_t value, size;
    };
    // from: where it starts in the pool. first: what the first line of a round that names the ancilla does with it.
    struct Loop {
        std::size_t event;
        std::int64_t scope;
        std::size_t sums;
        std::int64_t records;
        std::size_t from;
        int first;
    };
    enum { kReset = 1, kUse = 2 };

    void measured() {
        ++text.records;
        if (events_.size() > closed_ && events_.back().what == Event::kRecords) ++events_.back().value;
        else events_.push_back({Event::kRecords, 1, 0});
    }

    void expand(std::size_t from, std::size_t to, std::int64_t& seen, std::vector<std::vector<long long>>& all) const {
        for (std::size_t i = from; i < to; ++i) {
            const Event& event = events_[i];
            if (event.what == Event::kRecords) {
                seen += event.value;
            } else if (event.what == Event::kObservable) {
                all.push_back(sums_[static_cast<std::size_t>(event.value)]);
                for (long long& k : all.back())
                    if (k < 0) k += seen;
                cancel_pairs(all.back());
            } else {
                const std::size_t end = i + 1 + static_cast<std::size_t>(event.size);
                for (std::int64_t k = 0; k < event.value; ++k) expand(i + 1, end, seen, all);
                i = end - 1;
            }
        }
    }

    static void append_records(std::string& out, const std::vector<long long>& records, std::int64_t seen) {
        for (const long long k : records) {
            out += " rec[";
            append_number(out, k - seen);
            out += ']';
        }
    }
    void append_records(const std::vector<long long>& records, std::int64_t seen) {
        append_records(text.pool, records, seen);
    }

    bool in_reach(long long k, bool scoped) const {
        return k < text.records && k >= (scoped ? scope_ : 0) - text.records;
    }

    // The sum of a DETECTOR or LOGICAL_OBSERVABLE, whose records have to be there in the first round.
    bool sum(const Params& params) {
        records_.clear();
        const bool numbers = params.summed("expr");
        if (numbers) {
            for (std::int64_t i = 0; i < params.count; ++i)
                for (int k = params.terms[2 * i + 1] % 2 ? 1 : 2; k; --k) records_.push_back(params.terms[2 * i]);
        } else {
            std::string_view expression;
            if (params.terms != nullptr || !exact_str(params.get("expr"), expression)
                || !parse_expression(expression, records_))
                return false;
        }
        return std::all_of(records_.begin(), records_.end(), [&](long long k) { return in_reach(k, numbers); });
    }

    bool record_of(const Params& params) {
        if (params.summed("rec")) {
            if (params.count < 1) return false;
            record_ = params.terms[0];
            return in_reach(record_, true);
        }
        return params.terms == nullptr && exact_int(params.get("rec"), record_);
    }

    bool detector() {
        std::string& out = text.pool;
        std::vector<long long> records = records_;
        const auto back = std::count_if(records.begin(), records.end(), [](long long k) { return k < 0; });
        const bool relative = text.depth() == 0 || back == static_cast<std::ptrdiff_t>(records.size());
        // The order of the two kinds of records can change from round to round.
        if (!relative && back) return false;
        if (relative)
            for (long long& k : records)
                if (k >= 0) k -= text.records;
        cancel_pairs(records);
        out += "DETECTOR";
        if (has_places_ && text.depth()) text.add_coordinates();
        else if (has_places_) append_place(out, text.coordinates.ptr(), text.detectors);
        ++text.detectors;
        if (relative) {
            append_records(records, 0);
        } else {
            for (const long long k : records) {
                out += " rec[";
                text.add_record(k);
                out += ']';
            }
        }
        out += '\n';
        return true;
    }

    // The text of a noise call before its qudits.
    bool noise(const Params& params, Noise& made) {
        std::string& out = made.text;
        out.clear();
        made.herald = false;
        PyObject* table = params.get("pauli_probs");
        if (table == Py_None) table = nullptr;
        const int width = kind_ == N1 ? 1 : 2;
        if (table) {
            double sums[16] = {0.0};
            if (!PyDict_CheckExact(table)) return false;
            if (std::none_of(tables.begin(), tables.end(), [&](const auto& known) { return known.first == table; }))
                tables.emplace_back(table, width);
            PyObject *key, *value;
            Py_ssize_t position = 0;
            while (PyDict_Next(table, &position, &key, &value)) {
                if (!PyFloat_CheckExact(value) || !PyTuple_CheckExact(key) || PyTuple_GET_SIZE(key) != 2 * width)
                    return false;
                int bits[4] = {0, 0, 0, 0};
                for (int i = 0; i < 2 * width; ++i) {
                    PyObject* part = PyTuple_GET_ITEM(key, i);
                    long long x;
                    if (exact_int(part, x)) bits[i] = x != 0;
                    else if (PyUnicode_CheckExact(part)) bits[i] = PyUnicode_GET_LENGTH(part) != 0;
                    else return false;
                }
                // I, X, Y, Z for the bits (x, z): (0, 0), (1, 0), (1, 1), (0, 1).
                const int first = bits[0] ? (bits[1] ? 2 : 1) : (bits[1] ? 3 : 0);
                const int second = bits[2] ? (bits[3] ? 2 : 1) : (bits[3] ? 3 : 0);
                const int slot = width == 1 ? first : 4 * first + second;
                if (slot) sums[slot] += PyFloat_AS_DOUBLE(value);
            }
            out = width == 1 ? "PAULI_CHANNEL_1(" : "PAULI_CHANNEL_2(";
            const int slots = width == 1 ? 4 : 16;
            std::string words[16];
            for (int slot = 1; slot < slots; ++slot) {
                if (slot > 1) out += ", ";
                if (!append_float(words[slot], sums[slot])) return false;
                out += words[slot];
            }
            out += ") ";
            if (width == 2 && words[1] == "0.0" && words[2] == "0.0" && words[3] == "0.0"
                && std::all_of(sums + 8, sums + 16, [](double p) { return p == 0.0; })) {
                made.herald = true;
                if (words[4] == words[5] && words[4] == words[6] && words[4] == words[7] && sums[4] * 4 <= 1) {
                    made.heralded = "HERALDED_ERASE(";
                    if (!append_float(made.heralded, sums[4] * 4)) return false;
                } else {
                    made.heralded = "HERALDED_PAULI_CHANNEL_1(" + words[4] + ", " + words[5] + ", " + words[6] + ", "
                                    + words[7];
                }
                made.heralded += ") ";
            } else if (width == 2 && words[1] == "0.0" && words[2] == "0.0" && words[3] == "0.0") {
                heralds_ = true;        // The text looks like one until its last cases.
            }
            return true;
        }
        double p = 0.01;
        if (width == 1) {
            // _build_ir reads noise_channel, then channel, and needs prob.
            PyObject* channel = params.get("noise_channel");
            if (!channel) channel = params.get("channel");
            std::string_view letter = "d";
            if (channel && !exact_str(channel, letter)) return false;
            PyObject* prob = params.get("prob");
            if (letter.size() != 1 || !prob || !number(prob, p)) return false;
            if (letter == "d") out = "DEPOLARIZE1(";
            else if (letter == "f") out = "X_ERROR(";
            else if (letter == "p") out = "Z_ERROR(";
            else return false;
        } else {
            if (PyObject* distribution = params.get("prob_dist"); distribution && distribution != Py_None) return false;
            PyObject* prob = params.get("prob");
            if (prob && !number(prob, p)) return false;
            out = "DEPOLARIZE2(";
        }
        if (!append_float(out, p)) return false;
        out += ") ";
        return true;
    }

    // ---- the ancilla of heralded noise, as sdim.stim_io._with_heralds reads its lines from the last one back.
    //
    // The three lines R a, PAULI_CHANNEL_2 a q, M a become one if the next line that names a resets it, or none does.

    // Whether sdim.stim_io._QUBITS_IN_TARGETS finds the ancilla in the targets of a line.
    bool names_ancilla(std::string_view s) const {
        const auto word = [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'
                   || static_cast<signed char>(c) < 0;
        };
        const auto digit = [&](std::size_t i) { return i < s.size() && s[i] >= '0' && s[i] <= '9'; };
        for (std::size_t i = 0; i < s.size();) {
            if (i && (word(s[i - 1]) || s[i - 1] == '.' || s[i - 1] == '[' || s[i - 1] == '-')) {
                ++i;
                continue;
            }
            std::size_t j = i + (s[i] == '!');
            if (j < s.size() && s[j] >= 'X' && s[j] <= 'Z') ++j;
            if (!digit(j)) {
                ++i;
                continue;
            }
            std::int64_t value = 0;
            for (; digit(j); ++j) value = std::min<std::int64_t>(value * 10 + (s[j] - '0'), 1LL << 50);
            if (value == ancilla_) return true;
            i = j;
        }
        return false;
    }

    void first_use(int what) {
        for (auto loop = loops_.rbegin(); loop != loops_.rend(); ++loop) {
            if (loop->first) break;
            loop->first = what;
        }
    }

    // The next line that names the ancilla has come, or the end.
    void settle(int what) {
        if (pending_) {
            if (needs_ && needs_ != what) broken_ = true;
            if (what == kReset) changes_.push_back(change_);
            pending_ = false;
            needs_ = 0;
        }
    }

    // After each line, which starts at `from`.
    void follow(std::size_t from, bool uses, bool herald, long long q, long long t) {
        const auto at = static_cast<std::int64_t>(from);
        if (kind_ == ONE && uses && line_ == "R ") {
            settle(kReset);
            first_use(kReset);
            near_ = 1;
            change_from_ = at;
            return;
        }
        if (uses) {
            settle(kUse);
            first_use(kUse);
        }
        if (near_ == 1 && herald && q == ancilla_) {
            near_ = 2;
            heralded_ = noise_.heralded;
            append_number(heralded_, t);
            heralded_ += '\n';
            return;
        }
        if (near_ == 2 && uses && kind_ == ONE && line_ == "M ") {
            change_ = {change_from_, static_cast<std::int64_t>(text.pool.size()), heralded_};
            pending_ = true;
            needs_ = 0;
            pending_from_ = static_cast<std::size_t>(change_from_);
        }
        near_ = 0;
    }

    std::int64_t num_qudits_, ancilla_, scope_ = 0;
    bool has_places_;
    Kind kind_ = SKIP;
    bool measures_ = false;
    std::string line_;
    Noise noise_;
    std::map<std::pair<std::int64_t, std::int64_t>, Noise> noises_;
    std::vector<long long> records_;            // of the sum
    long long record_ = 0;
    std::vector<Event> events_;
    std::size_t closed_ = 0;                    // the events of closed loops, which stay as they are
    std::vector<std::vector<long long>> sums_;
    std::vector<Loop> loops_;

    bool heralds_ = false, broken_ = false, pending_ = false;
    int near_ = 0, needs_ = 0;
    std::int64_t change_from_ = 0;
    std::size_t pending_from_ = 0;
    std::string heralded_;
    LoopText::Change change_{0, 0, {}};
    std::vector<LoopText::Change> changes_;
};

// What `gates` of sdim.stim_io says of a name: (kind, gate id, text). False where the id is another one.
bool gate_of(PyObject* gates, PyObject* name, long long id, Gate& gate) {
    if (!PyUnicode_CheckExact(name)) return false;
    PyObject* entry = PyDict_GetItemWithError(gates, name);
    if (!entry || !PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 3) {
        PyErr_Clear();
        return false;
    }
    long long kind, expected;
    if (!exact_int(PyTuple_GET_ITEM(entry, 0), kind) || !exact_int(PyTuple_GET_ITEM(entry, 1), expected)
        || id != expected || kind < 0 || kind >= KINDS || !exact_str(PyTuple_GET_ITEM(entry, 2), gate.text))
        return false;
    gate.kind = static_cast<Kind>(kind);
    return true;
}

bool needs_params(Kind kind) {
    return kind == DETECTOR || kind == OBSERVABLE || kind == CCZ || kind == PRODUCT || kind == OUTPUT
           || kind == DECISION || kind == FEEDBACK || kind == N1 || kind == N2;
}

struct Fields {
    nb::object name, gate_id, qudit_index, target_index, params;
    Fields() {
        const auto interned = [](const char* text) {
            PyObject* made = PyUnicode_InternFromString(text);
            if (!made) throw nb::python_error();
            return nb::steal(made);
        };
        name = interned("name"), gate_id = interned("gate_id"), qudit_index = interned("qudit_index");
        target_index = interned("target_index"), params = interned("params");
    }
};

bool measures(long long id) { return id == 14 || id == 15; }

bool read_list(PyObject* list, PyObject* gates, StimLines& lines) {
    const Fields fields;
    lines.text.pool.reserve(static_cast<std::size_t>(PyList_GET_SIZE(list)) * 16);
    for (Py_ssize_t index = 0; index < PyList_GET_SIZE(list); ++index) {
        nb::object op = nb::borrow(PyList_GET_ITEM(list, index));
        nb::object name = nb::steal(PyObject_GetAttr(op.ptr(), fields.name.ptr()));
        nb::object gate_id = nb::steal(PyObject_GetAttr(op.ptr(), fields.gate_id.ptr()));
        nb::object qudit = nb::steal(PyObject_GetAttr(op.ptr(), fields.qudit_index.ptr()));
        nb::object target = nb::steal(PyObject_GetAttr(op.ptr(), fields.target_index.ptr()));
        nb::object params = nb::steal(PyObject_GetAttr(op.ptr(), fields.params.ptr()));
        if (!name.is_valid() || !gate_id.is_valid() || !qudit.is_valid() || !target.is_valid() || !params.is_valid()) {
            if (!sdim_native::drop_expected_error()) throw nb::python_error();
            return false;
        }
        long long id, q = 0, t = 0;
        Gate gate;
        if (!exact_int(gate_id.ptr(), id) || !gate_of(gates, name.ptr(), id, gate)) return false;
        const bool has_q = !qudit.is_none(), has_t = !target.is_none();
        if ((has_q && !exact_int(qudit.ptr(), q)) || (has_t && !exact_int(target.ptr(), t))) return false;
        Params given;
        if (PyDict_CheckExact(params.ptr())) given.dict = params.ptr();
        else if (needs_params(gate.kind)) return false;
        if (!lines.begin(gate, given, measures(id), {0, -1}) || !lines.put(has_q, q, has_t, t)) return false;
    }
    return true;
}

// Keeps the bytes of a bytearray where they are: one that is viewed cannot grow.
class Held {
public:
    explicit Held(PyObject* bytes) {
        if (PyObject_GetBuffer(bytes, &view_, PyBUF_SIMPLE) < 0) throw nb::python_error();
    }
    ~Held() { PyBuffer_Release(&view_); }
    Held(const Held&) = delete;
    Held& operator=(const Held&) = delete;

private:
    Py_buffer view_;
};

bool read_store(PyObject* store, PyObject* gates, StimLines& lines) {
    const Held rows(store_slot(store, store_slots.rows)), qudits(store_slot(store, store_slots.qudits)),
        targets(store_slot(store, store_slots.targets)), terms(store_slot(store, store_slots.terms)),
        ends(store_slot(store, store_slots.term_ends));
    StoreView view;
    if (!view.read(store)) throw nb::python_error();
    std::vector<std::optional<Gate>> known(static_cast<std::size_t>(PyList_GET_SIZE(view.heads)));
    // Per open loop its last row, its repetitions and the calls before it. The Python route refuses too many calls.
    struct Open { std::int64_t last, times, calls; };
    std::vector<Open> open;
    std::int64_t calls = 0;
    for (std::int64_t b = 0;; ++b) {
        while (!open.empty() && b > open.back().last) {
            const Open loop = open.back();
            open.pop_back();
            if (calls && loop.times > kMaxRows / calls) return false;
            calls = loop.calls + calls * loop.times;
            if (calls > kMaxRows) return false;
            lines.close_loop();
        }
        if (b >= view.count) break;
        const StoreRow& row = view.rows[b];
        if (row.end < view.start(b) || row.end > view.qudits.size() || row.end > view.targets.size()) return false;
        if (row.gate == kLoopGate) {
            if (row.body < 0 || row.body > view.count - b - 1 || row.param < 0) return false;
            if (!open.empty() && b + row.body > open.back().last) return false;
            if (row.param == 0) {
                b += row.body;
                continue;
            }
            open.push_back({b + row.body, row.param, calls});
            calls = 0;
            lines.open_loop(row.param, row.kind & kSharedRounds);
            continue;
        }
        if (row.gate < 0 || (row.kind & kOddRow) || row.head < 0 || row.head >= PyList_GET_SIZE(view.heads)) return false;
        if (++calls > kMaxRows) return false;
        PyObject* head = PyList_GET_ITEM(view.heads, row.head);     // (.., gate id, name, .., keys, fixed values)
        auto& gate = known[static_cast<std::size_t>(row.head)];
        if (!gate) {
            Gate found;
            if (!gate_of(gates, PyTuple_GET_ITEM(head, 2), row.gate, found)) return false;
            gate = found;
        }
        Params params;
        if (row.param != kNoParams) {
            params.keys = PyTuple_GET_ITEM(head, 4);
            if (row.param <= -2) {
                const std::int64_t t = -2 - row.param;
                if (t >= view.term_blocks) return false;
                const std::int64_t start = t ? view.term_ends[t - 1] : 0;
                params.values = PyTuple_GET_ITEM(head, 5);
                params.terms = view.terms + 2 * start;
                params.count = view.term_ends[t] - start;
            } else {
                if (row.param >= PyList_GET_SIZE(view.params)) return false;
                PyObject* value = PyList_GET_ITEM(view.params, row.param);
                if (PyDict_CheckExact(value)) params.dict = value;
                else if (PyTuple_CheckExact(value)) params.values = value;
                else params.only = value;
            }
            const Py_ssize_t values = params.values ? PyTuple_GET_SIZE(params.values) : 1;
            if (!params.dict && PyTuple_GET_SIZE(params.keys) != values) return false;
        }
        if (!lines.begin(*gate, params, measures(row.gate), {row.head, row.param < 0 ? -1 : row.param})) return false;
        const bool has_q = row.kind & kHasQudits, has_t = row.kind & kHasTargets;
        for (std::int64_t i = view.start(b); i < row.end; ++i)
            if (!lines.put(has_q, view.qudits.at(i), has_t, view.targets.at(i))) return false;
    }
    return true;
}

// The body of to_stim after `head`, for a list of instructions or a store that nobody changes, with the heralded
// noise on the qudit `ancilla` (-1 for none). `gates` maps a name to (kind, gate id, text). `coordinates` is a list of
// per-detector tuples, or None. Tables of pauli_probs are appended to `tables` as (table, qudits) for the caller to
// check. Gives (text, number of detectors), or None. With `blocks` the loops are REPEAT blocks.
nb::object stim_text(nb::handle operations, std::int64_t num_qudits, nb::handle gates, nb::handle coordinates,
                     nb::handle tables, std::int64_t ancilla, std::string_view head, bool blocks) {
    const bool list = PyList_CheckExact(operations.ptr());
    if (!PyDict_CheckExact(gates.ptr()) || !PyList_CheckExact(tables.ptr()) || num_qudits <= 0
        || (!coordinates.is_none() && !PyList_CheckExact(coordinates.ptr())))
        return nb::none();
    if (!list) check_store(operations);
    StimLines lines(num_qudits, coordinates, ancilla);
    lines.text.pool = head;
    if (!(list ? read_list(operations.ptr(), gates.ptr(), lines) : read_store(operations.ptr(), gates.ptr(), lines))
        || !lines.finish())
        return nb::none();
    for (const auto& [table, width] : lines.tables) {
        nb::object entry = nb::make_tuple(nb::borrow(table), width);
        if (PyList_Append(tables.ptr(), entry.ptr())) throw nb::python_error();
    }
    return nb::make_tuple(text_str(lines.text, blocks), lines.text.detectors);
}

}  // namespace

void bind_stim_write(nb::module_& m) {
    m.def("stim_text", [](nb::handle operations, std::int64_t num_qudits, nb::handle gates, nb::handle coordinates,
                          nb::handle tables, std::int64_t ancilla, nb::str head, bool blocks) {
        std::string_view before;
        if (!exact_str(head.ptr(), before)) return nb::object(nb::none());
        return stim_text(operations, num_qudits, gates, coordinates, tables, ancilla, before, blocks);
    }, nb::arg("operations"), nb::arg("num_qudits"), nb::arg("gates"), nb::arg("coordinates").none(), nb::arg("tables"),
       nb::arg("ancilla") = -1, nb::arg("head") = "", nb::arg("blocks") = false);
}

}  // namespace sdim_native
