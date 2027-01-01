// Stim circuit text into a new sdim Circuit (sdim.stim_io.from_stim), with REPEAT blocks kept as loops
// of the circuit's store.
//
// The text is read in two steps. The first turns it into a list of steps and finds the largest qubit
// index, which the ancilla follows. The second makes the circuit and appends the rows. This reads only
// text that Python reads without an error: for anything else, and for forms it does not know, it gives
// None and the Python reader starts again, so the errors and their line numbers are that reader's.
#include "circuit_store.hpp"
#include "core_engines.hpp"
#include "stim_dimension.hpp"
#include "stim_read.hpp"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

constexpr std::int64_t kMaxQubit = (1 << 24) - 1;
constexpr std::int64_t kBig = std::int64_t{1} << 40;      // bounds that keep sums and products in int64
constexpr std::int32_t kAncilla = -1;
constexpr int kMaxDepth = 64;
constexpr std::int64_t kMaxObservableTerms = 20000000;
constexpr std::int64_t kMaxReplay = 200000000;

struct Bail {};      // Python reads the text
struct Raised {};    // a Python error is set

enum class Kind : std::uint8_t {
    Gate1, Gate2, Noise1, Feedback, Rotation, Ccz, Output, Decision, Detector,
    Observable, Coords, Shift, Open, Close,
    // One gate on each of a list of qubits, or of pairs: ints holds the controls and then the targets.
    Run1, Run2, NoiseRun1, NoiseRun2, TableRun1, TableRun2,
};

struct Step {
    Kind kind;
    std::uint16_t gate = 0;          // index into the gate names; Noise1: the channel 'f', 'p' or 'd'
    std::int32_t a = 0, b = 0;       // qubits
    std::int64_t x = 0;              // a lookback, a repetition count, an index or a third qubit
    std::int64_t y = 0;              // Decision: the decision index
    double p = 0;
    std::uint32_t first = 0, size = 0;   // a range of one of the pools
    std::uint32_t args = 0, nargs = 0;   // a range of the numbers, for coordinates
};

struct Program {
    std::vector<Step> steps;
    std::vector<std::int64_t> ints;                       // lookbacks and qubits
    std::vector<double> numbers;                          // coordinates
    std::vector<std::pair<int, double>> entries;          // Pauli tables: key index and probability
    std::vector<std::string> words;                       // Pauli products and register names
    std::int64_t max_qubit = -1;
    bool ancilla = false;
    std::int64_t records = 0;
    std::int64_t executed = 0;                            // steps once the loops are written out
};

// ---------------------------------------------------------------------------- the tables of sdim.stim_io

struct WordStep {
    std::uint16_t gate;
    int first, second;    // indices of the Stim gate's qubits; second < 0 for a one-qubit gate
};

struct Tables {
    std::vector<std::string> gates;                       // sdim gate names
    std::unordered_map<std::string, std::uint16_t> gate_index;
    std::unordered_map<std::string, std::vector<WordStep>> one, two;
    std::unordered_map<std::string, std::string> aliases;
    std::unordered_map<std::string, int> qudit_ok, no_arguments, refused;
    std::vector<std::int32_t> by_id;                      // the index of a gate by its id in sdim, or -1

    std::uint16_t gate(const std::string& name) {
        auto found = gate_index.find(name);
        if (found != gate_index.end()) return found->second;
        const auto at = static_cast<std::uint16_t>(gates.size());
        gates.push_back(name);
        gate_index.emplace(name, at);
        return at;
    }
};

std::string utf8(nb::handle text) {
    Py_ssize_t size = 0;
    const char* data = PyUnicode_AsUTF8AndSize(text.ptr(), &size);
    if (data == nullptr) throw Raised{};
    return std::string(data, static_cast<std::size_t>(size));
}

void read_set(nb::handle names, std::unordered_map<std::string, int>& out) {
    for (nb::handle name : names) out.emplace(utf8(name), 1);
}

void read_words(Tables& tables, nb::handle words, std::unordered_map<std::string, std::vector<WordStep>>& out) {
    for (auto item : nb::borrow<nb::dict>(words)) {
        std::vector<WordStep> word;
        for (nb::handle entry : item.second) {
            WordStep step{tables.gate(utf8(entry[0])), 0, -1};
            if (PyTuple_Check(entry[1].ptr())) {
                step.first = nb::cast<int>(entry[1][0]);
                if (PyTuple_GET_SIZE(entry[1].ptr()) == 2) step.second = nb::cast<int>(entry[1][1]);
            } else {
                step.first = nb::cast<int>(entry[1]);
            }
            word.push_back(step);
        }
        out.emplace(utf8(item.first), std::move(word));
    }
}

void read_tables(nb::handle given, nb::handle ids, Tables& tables) {
    read_words(tables, given[0], tables.one);
    read_words(tables, given[1], tables.two);
    for (auto item : nb::borrow<nb::dict>(given[2])) tables.aliases.emplace(utf8(item.first), utf8(item.second));
    read_set(given[3], tables.qudit_ok);
    read_set(given[4], tables.no_arguments);
    read_set(given[5], tables.refused);
    for (auto item : nb::borrow<nb::dict>(ids)) {
        const std::uint16_t at = tables.gate(utf8(item.first));
        const auto id = nb::cast<std::size_t>(item.second[0]);
        if (id >= tables.by_id.size()) tables.by_id.resize(id + 1, -1);
        tables.by_id[id] = at;
    }
}

// The tables of sdim.stim_io, converted once. They hold every gate name, so a read does not change them.
// A read keeps the tables it was given until its end: another thread gets the turn while they are made or
// read (make_circuit runs Python), and may then put new ones here.
std::shared_ptr<Tables> tables_of(nb::handle given, nb::handle ids) {
    static std::shared_ptr<Tables> kept;
    static PyObject* from = nullptr;
    if (from != given.ptr()) {
        auto made = std::make_shared<Tables>();
        read_tables(given, ids, *made);
        kept = made;
        Py_XSETREF(from, Py_NewRef(given.ptr()));
        return made;
    }
    return kept;
}

// ---------------------------------------------------------------------------- text to steps

bool is_space(char c) { return c == ' ' || c == '\t'; }
bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_word_start(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
bool is_word(char c) { return is_word_start(c) || is_digit(c); }

std::string_view strip(std::string_view s) {
    while (!s.empty() && is_space(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_space(s.back())) s.remove_suffix(1);
    return s;
}

// The bytes split_lines passes over: all but the controls, '#' and the bytes of non-ASCII text.
constexpr auto kPlainByte = [] {
    std::array<bool, 256> plain{};
    for (int c = 0x20; c < 0x80; ++c) plain[static_cast<std::size_t>(c)] = c != '#';
    plain['\t'] = true;
    return plain;
}();

// The text's lines without comments and surrounding space, the empty ones left out. Only the line ends
// and the spaces that every line of Stim text uses are read here.
std::vector<std::string_view> split_lines(std::string_view text) {
    std::vector<std::string_view> lines;
    std::size_t i = 0;
    const std::size_t n = text.size();
    while (i < n) {
        const std::size_t start = i;
        std::size_t comment = std::string_view::npos;
        for (; i < n; ++i) {
            const auto c = static_cast<unsigned char>(text[i]);
            if (kPlainByte[c]) continue;
            if (c == '\n' || c == '\r') break;
            if (c < 0x20 && c != '\t') throw Bail{};
            if (c >= 0x80) {
                // str.splitlines ends a line at U+0085, U+2028 and U+2029, also inside a comment.
                if (c == 0xc2 && i + 1 < n && static_cast<unsigned char>(text[i + 1]) == 0x85) throw Bail{};
                if (c == 0xe2 && i + 2 < n && static_cast<unsigned char>(text[i + 1]) == 0x80
                    && (static_cast<unsigned char>(text[i + 2]) & 0xfe) == 0xa8)
                    throw Bail{};
                if (comment == std::string_view::npos) throw Bail{};
            } else if (c == '#' && comment == std::string_view::npos) {
                comment = i;
            }
        }
        const std::size_t end = comment == std::string_view::npos ? i : comment;
        const std::string_view line = strip(text.substr(start, end - start));
        if (!line.empty()) lines.push_back(line);
        if (i < n) i += text[i] == '\r' && i + 1 < n && text[i + 1] == '\n' ? 2 : 1;
    }
    return lines;
}

std::int64_t natural(std::string_view s, std::int64_t limit) {
    if (s.empty() || s.size() > 18) throw Bail{};
    std::int64_t v = 0;
    for (char c : s) {
        if (!is_digit(c)) throw Bail{};
        v = v * 10 + (c - '0');
    }
    if (v > limit) throw Bail{};
    return v;
}

// float() of a field of the arguments, for the fields that hold a plain number.
double number(std::string_view field) {
    field = strip(field);
    if (field.empty()) return 0.0;
    // A short whole number, which most coordinates are, needs no general conversion.
    const bool minus = field.front() == '-';
    const std::string_view digits = field.substr(minus ? 1 : 0);
    if (!digits.empty() && digits.size() <= 15 && std::all_of(digits.begin(), digits.end(), is_digit)) {
        std::int64_t whole = 0;
        for (char c : digits) whole = whole * 10 + (c - '0');
        return minus ? -static_cast<double>(whole) : static_cast<double>(whole);
    }
    for (char c : field)
        if (!(is_digit(c) || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')) throw Bail{};
    const std::string copy(field);
    const double v = PyOS_string_to_double(copy.c_str(), nullptr, nullptr);
    if (v == -1.0 && PyErr_Occurred()) {
        PyErr_Clear();
        throw Bail{};
    }
    return v;
}

struct Factor {
    bool inverted;
    char letter;
    std::int64_t qubit;
};

class Parser {
public:
    Parser(Tables& tables, Program& out, std::int64_t d, std::int64_t max_instructions, std::int64_t max_observables)
        : t_(tables), out_(out), d_(d), max_instructions_(max_instructions), max_observables_(max_observables),
          h_(tables.gate("H")), h_inv_(tables.gate("H_INV")), p_(tables.gate("P")), p_inv_(tables.gate("P_INV")),
          x_(tables.gate("X")), z_(tables.gate("Z")), m_(tables.gate("M")), m_x_(tables.gate("M_X")),
          reset_(tables.gate("RESET")), cnot_(tables.gate("CNOT")), cz_(tables.gate("CZ")),
          tick_(tables.gate("TICK")) {}

    void parse(const std::vector<std::string_view>& lines, bool braces) {
        out_.steps.reserve(lines.size());
        std::size_t at = 0;
        block(lines, at, 0, braces);
    }

private:
    // The lines of one block, up to its "}". Gives the number of instructions once unrolled, as
    // sdim.stim_io._lines counts them.
    std::int64_t block(const std::vector<std::string_view>& lines, std::size_t& at, int depth, bool braces) {
        std::int64_t size = 0;
        while (at < lines.size()) {
            const std::string_view line = lines[at++];
            if (braces && line == "}") {
                if (depth == 0) throw Bail{};
                return std::max<std::int64_t>(size, 1);
            }
            if (line.find_first_of("{}") != std::string_view::npos) {
                const std::int64_t count = repeat_count(line);
                if (depth >= kMaxDepth) throw Bail{};
                const std::size_t open = out_.steps.size();
                out_.steps.push_back(Step{Kind::Open});
                out_.steps[open].x = count;
                const std::int64_t records = out_.records, executed = out_.executed;
                const std::int64_t body = block(lines, at, depth + 1, braces);
                if (body > (max_instructions_ - size) / count) throw Bail{};
                size += count * body;
                const std::int64_t added = out_.records - records, ran = out_.executed - executed;
                if (added > kBig / count || ran > kBig / count) throw Bail{};
                out_.records = records + added * count;
                out_.executed = executed + ran * count;
                out_.steps.push_back(Step{Kind::Close});
                continue;
            }
            instruction(line);
            ++size;
        }
        if (depth) throw Bail{};
        return size;
    }

    // The count of "REPEAT n {".
    static std::int64_t repeat_count(std::string_view line) {
        if (line.size() < 8 || line.compare(0, 6, "REPEAT") != 0 || !is_space(line[6]) || line.back() != '{')
            throw Bail{};
        const std::int64_t count = natural(strip(line.substr(6, line.size() - 7)), kBig);
        if (count == 0) throw Bail{};
        return count;
    }

    void add(const Step& step) {
        out_.steps.push_back(step);
        if (++out_.executed > kBig) throw Bail{};
    }

    void gate1(std::uint16_t gate, std::int32_t a) {
        Step s{Kind::Gate1};
        s.gate = gate;
        s.a = a;
        add(s);
        if (gate == m_ || gate == m_x_) ++out_.records;
    }

    void gate2(std::uint16_t gate, std::int32_t a, std::int32_t b) {
        Step s{Kind::Gate2};
        s.gate = gate;
        s.a = a;
        s.b = b;
        add(s);
    }

    // The step of one gate over qubits (a Run1 or NoiseRun1), or over pairs given as a b a b ...
    void run(Step s, const std::vector<std::int32_t>& qubits, bool pairs, bool swapped = false) {
        const std::size_t n = pairs ? qubits.size() / 2 : qubits.size();
        if (n == 0) return;
        s.first = static_cast<std::uint32_t>(out_.ints.size());
        s.size = static_cast<std::uint32_t>(n);
        if (pairs) {
            for (std::size_t i = 0; i < n; ++i) out_.ints.push_back(qubits[2 * i + (swapped ? 1 : 0)]);
            for (std::size_t i = 0; i < n; ++i) out_.ints.push_back(qubits[2 * i + (swapped ? 0 : 1)]);
        } else {
            out_.ints.insert(out_.ints.end(), qubits.begin(), qubits.end());
        }
        out_.steps.push_back(s);
        out_.executed += static_cast<std::int64_t>(n);
        if (out_.executed > kBig) throw Bail{};
    }

    void run_gate(std::uint16_t gate, bool pairs, bool swapped = false) {
        Step s{pairs ? Kind::Run2 : Kind::Run1};
        s.gate = gate;
        run(s, qubits_, pairs, swapped);
        if (!pairs && (gate == m_ || gate == m_x_)) out_.records += static_cast<std::int64_t>(qubits_.size());
    }

    void run_noise(char channel, double p, bool pairs) {
        Step s{pairs ? Kind::NoiseRun2 : Kind::NoiseRun1};
        s.gate = static_cast<std::uint16_t>(channel);
        s.p = p;
        run(s, qubits_, pairs);
    }

    std::int32_t see(std::int64_t q) {
        if (q > out_.max_qubit) out_.max_qubit = q;
        return static_cast<std::int32_t>(q);
    }

    std::int32_t qubit(std::string_view token) { return see(natural(token, kMaxQubit)); }

    std::int32_t ancilla() {
        out_.ancilla = true;
        return kAncilla;
    }

    // rec[-k], as the lookback -k.
    std::int64_t record(std::string_view token) const {
        if (token.size() < 7 || token.compare(0, 5, "rec[-") != 0 || token.back() != ']') throw Bail{};
        const std::int64_t k = natural(token.substr(5, token.size() - 6), kBig);
        if (k == 0 || k > out_.records) throw Bail{};
        return -k;
    }

    void qubit_list(std::vector<std::int32_t>& out) {
        out.clear();
        for (std::string_view t : targets_) out.push_back(qubit(t));
    }

    void pair_list(std::vector<std::int32_t>& out) {
        qubit_list(out);
        if (out.size() % 2) throw Bail{};
        for (std::size_t i = 0; i < out.size(); i += 2)
            if (out[i] == out[i + 1]) throw Bail{};
    }

    // The factors of a Pauli product written without spaces, on different qubits.
    void product(std::string_view word, std::vector<Factor>& out) {
        out.clear();
        std::size_t i = 0;
        while (true) {
            const std::size_t star = std::min(word.find('*', i), word.size());
            std::string_view part = word.substr(i, star - i);
            Factor f{false, 0, 0};
            if (!part.empty() && part[0] == '!') {
                f.inverted = true;
                part.remove_prefix(1);
            }
            if (part.size() < 2 || (part[0] != 'X' && part[0] != 'Y' && part[0] != 'Z')) throw Bail{};
            f.letter = part[0];
            f.qubit = see(natural(part.substr(1), kMaxQubit));
            for (const Factor& g : out)
                if (g.qubit == f.qubit) throw Bail{};
            if (out.size() >= 4096) throw Bail{};
            out.push_back(f);
            if (star == word.size()) break;
            i = star + 1;
        }
    }

    void to_z(char letter, std::int32_t q) {
        if (letter == 'X') gate1(d_ == 2 ? h_ : h_inv_, q);
        else if (letter == 'Y') {
            gate1(p_inv_, q);
            gate1(h_, q);
        }
    }

    void from_z(char letter, std::int32_t q) {
        if (letter == 'X') gate1(h_, q);
        else if (letter == 'Y') {
            gate1(h_, q);
            gate1(p_, q);
        }
    }

    // A Pauli channel on each of the qubits, or on the pairs a b a b ...
    void run_table(const std::vector<std::int32_t>& qubits, bool pairs,
                   const std::vector<std::pair<int, double>>& table) {
        Step s{pairs ? Kind::TableRun2 : Kind::TableRun1};
        s.x = static_cast<std::int64_t>(out_.entries.size());
        s.y = static_cast<std::int64_t>(table.size());
        out_.entries.insert(out_.entries.end(), table.begin(), table.end());
        run(s, qubits, pairs);
    }

    void flip(std::int32_t q, char channel, double p) {
        if (d_ == 2 && p > 0.5) {
            run_table({q}, false, {{channel == 'f' ? 1 : 3, p}});    // "X" or "Z"
        } else if (p != 0) {
            Step s{Kind::Noise1};
            s.gate = static_cast<std::uint16_t>(channel);
            s.a = q;
            s.p = p;
            add(s);
        }
    }

    void pauli_error(char letter, std::int32_t q, double p) {
        if (letter == 'X') flip(q, 'f', p);
        else if (letter == 'Z') flip(q, 'p', p);
        else {
            gate1(p_inv_, q);
            flip(q, 'f', p);
            gate1(p_, q);
        }
    }

    void measure_product(const std::vector<Factor>& factors, double p, bool inverted) {
        const std::int32_t a = ancilla();
        gate1(reset_, a);
        for (const Factor& f : factors) {
            const auto q = static_cast<std::int32_t>(f.qubit);
            to_z(f.letter, q);
            gate2(cnot_, q, a);
            from_z(f.letter, q);
        }
        if (inverted) gate1(x_, a);
        flip(a, 'f', p);
        gate1(m_, a);
    }

    void measure_one(char letter, std::int32_t q, double p, bool inverted) {
        if (p != 0) {
            one_.assign(1, Factor{false, letter, q});
            measure_product(one_, p, inverted);
            return;
        }
        const std::uint16_t pauli = letter == 'Z' ? x_ : z_;
        if (inverted) gate1(pauli, q);
        if (letter == 'Z') gate1(m_, q);
        else if (letter == 'X') gate1(m_x_, q);
        else {
            gate1(p_inv_, q);
            gate1(m_x_, q);
            gate1(p_, q);
        }
        if (inverted) gate1(pauli, q);
    }

    void reset(char letter, std::int32_t q) {
        gate1(reset_, q);
        if (letter == 'X') gate1(h_, q);
        else if (letter == 'Y') {
            gate1(h_, q);
            gate1(p_, q);
        }
    }

    void coords(Step& s) {
        s.args = static_cast<std::uint32_t>(out_.numbers.size());
        s.nargs = static_cast<std::uint32_t>(args_.size());
        out_.numbers.insert(out_.numbers.end(), args_.begin(), args_.end());
    }

    bool below(double p, double limit) const { return p <= limit - 1e-9; }

    void instruction(std::string_view line) {
        std::size_t i = 0;
        if (!is_word_start(line[0])) throw Bail{};
        while (i < line.size() && is_word(line[i])) ++i;
        const Name& named = resolve(line.substr(0, i));
        args_.clear();
        std::string_view rest = line.substr(i);
        if (!rest.empty() && rest[0] == '(') {
            const std::size_t close = rest.find(')');
            if (close == std::string_view::npos) throw Bail{};
            const std::string_view inside = rest.substr(1, close - 1);
            std::size_t from = 0;
            while (true) {
                const std::size_t comma = std::min(inside.find(',', from), inside.size());
                args_.push_back(number(inside.substr(from, comma - from)));
                if (args_.size() > 64) throw Bail{};
                if (comma == inside.size()) break;
                from = comma + 1;
            }
            rest.remove_prefix(close + 1);
        } else if (!rest.empty() && !is_space(rest[0])) {
            throw Bail{};
        }
        if (rest.find('(') != std::string_view::npos) throw Bail{};
        targets_.clear();
        for (std::size_t j = 0; j < rest.size();) {
            if (is_space(rest[j])) {
                ++j;
                continue;
            }
            std::size_t k = j;
            while (k < rest.size() && !is_space(rest[k])) ++k;
            targets_.push_back(rest.substr(j, k - j));
            j = k;
        }
        // Half the lines of a flat circuit are detectors, which none of the tables below name.
        if (named.detector) {
            detector();
            return;
        }
        lower(named);
    }

    // What an instruction's word names: the same for every line that starts with it.
    struct Name {
        std::string name;        // upper case, an alias replaced
        bool detector = false, refused = false, qudit_ok = false, no_arguments = false;
        std::uint8_t magic_qudits = 0;
        std::uint16_t magic_gate = 0;
        const std::vector<WordStep>* one = nullptr;
        const std::vector<WordStep>* two = nullptr;
    };

    const Name& resolve(std::string_view word) {
        if (word == last_word_) return *last_name_;
        auto found = names_.find(word);
        if (found == names_.end()) {
            Name n;
            n.name.assign(word);
            for (char& c : n.name)
                if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
            n.detector = n.name == "DETECTOR";
            const auto alias = t_.aliases.find(n.name);
            if (alias != t_.aliases.end()) n.name = alias->second;
            n.refused = t_.refused.count(n.name) != 0;
            n.qudit_ok = t_.qudit_ok.count(n.name) != 0;
            n.no_arguments = t_.no_arguments.count(n.name) != 0;
            const auto one = t_.one.find(n.name);
            if (one != t_.one.end()) n.one = &one->second;
            else if (const auto two = t_.two.find(n.name); two != t_.two.end()) n.two = &two->second;
            else {
                if (n.name == "T" || n.name == "T_INV") n.magic_qudits = 1;
                if (n.name == "CS" || n.name == "CS_INV" || n.name == "CH") n.magic_qudits = 2;
                if (n.magic_qudits) {
                    require_prime();
                    n.magic_gate = t_.gate(n.name);
                }
            }
            found = names_.emplace(word, std::move(n)).first;
        }
        last_word_ = found->first;
        last_name_ = &found->second;
        return found->second;
    }

    void detector() {
        Step s{Kind::Detector};
        coords(s);
        s.first = static_cast<std::uint32_t>(out_.ints.size());
        s.size = static_cast<std::uint32_t>(targets_.size());
        for (std::string_view t : targets_) out_.ints.push_back(record(t));
        add(s);
    }

    void require_prime() {
        if (!checked_prime_) {
            if (!prime_for_text(d_)) throw Bail{};
            checked_prime_ = true;
        }
    }

    void lower(const Name& named) {
        current_ = &named;
        const std::string& name = named.name;
        if (name == "E") {
            require_prime();
            // A lone E. A chain goes on with ELSE_CORRELATED_ERROR, which Python reads.
            if (args_.size() != 1 || !(args_[0] >= 0 && args_[0] <= 1)) throw Bail{};
            factors_.clear();
            for (std::string_view word : targets_) {
                product(word, part_);
                for (const Factor& f : part_) {
                    if (f.inverted) throw Bail{};
                    for (const Factor& g : factors_)
                        if (g.qubit == f.qubit) throw Bail{};
                    if (factors_.size() >= 4096) throw Bail{};
                    factors_.push_back(f);
                }
            }
            const double p = args_[0];
            if (p == 0) return;
            if (factors_.size() == 1) {
                pauli_error(factors_[0].letter, static_cast<std::int32_t>(factors_[0].qubit), p);
                return;
            }
            const std::int32_t a = ancilla();
            gate1(reset_, a);
            flip(a, 'f', p);
            for (const Factor& f : factors_) {
                if (f.letter != 'X') gate2(cz_, a, static_cast<std::int32_t>(f.qubit));
                if (f.letter != 'Z') gate2(cnot_, a, static_cast<std::int32_t>(f.qubit));
            }
            return;
        }
        if (named.refused) throw Bail{};
        if (d_ != 2 && !named.qudit_ok) throw Bail{};
        if (!args_.empty() && named.no_arguments) throw Bail{};
        const std::vector<WordStep>* const one = named.one;
        const std::vector<WordStep>* const two = named.two;
        if (one != nullptr || two != nullptr) {
            for (std::string_view t : targets_)
                if (t.compare(0, 4, "rec[") == 0) {
                    feedback();
                    return;
                }
            if (one != nullptr && (*one).size() <= 1 && !(d_ != 2 && (name == "S" || name == "S_DAG"))) {
                qubit_list(qubits_);
                if (!(*one).empty()) run_gate((*one)[0].gate, false);
            } else if (one == nullptr && (*two).size() == 1 && (*two)[0].second >= 0) {
                pair_list(qubits_);
                run_gate((*two)[0].gate, true, (*two)[0].first == 1);
            } else if (one != nullptr) {
                const bool qudit_phase = d_ != 2 && (name == "S" || name == "S_DAG");
                for (std::string_view t : targets_) {
                    const std::int32_t q = qubit(t);
                    if (qudit_phase) gate1(name == "S" ? p_ : p_inv_, q);
                    else
                        for (const WordStep& w : (*one)) gate1(w.gate, q);
                }
            } else {
                pair_list(qubits_);
                for (std::size_t i = 0; i < qubits_.size(); i += 2)
                    for (const WordStep& w : (*two)) {
                        if (w.second < 0) gate1(w.gate, qubits_[i + w.first]);
                        else gate2(w.gate, qubits_[i + w.first], qubits_[i + w.second]);
                    }
            }
            return;
        }
        if (named.magic_qudits) {
            if (named.magic_qudits == 1) {
                for (std::string_view t : targets_) gate1(named.magic_gate, qubit(t));
            } else {
                pair_list(qubits_);
                for (std::size_t i = 0; i < qubits_.size(); i += 2) gate2(named.magic_gate, qubits_[i], qubits_[i + 1]);
            }
            return;
        }
        if (name == "TICK") {
            Step s{Kind::Gate1};
            s.gate = tick_;
            add(s);
            return;
        }
        if (name == "QUBIT_COORDS") {
            Step s{Kind::Coords};
            coords(s);
            s.first = static_cast<std::uint32_t>(out_.ints.size());
            s.size = static_cast<std::uint32_t>(targets_.size());
            for (std::string_view t : targets_) out_.ints.push_back(qubit(t));
            add(s);
            return;
        }
        if (name == "SHIFT_COORDS") {
            Step s{Kind::Shift};
            coords(s);
            add(s);
            return;
        }
        if (name == "OBSERVABLE_INCLUDE") {
            if (args_.size() != 1 || !(args_[0] >= 0) || args_[0] != std::floor(args_[0])
                || !(args_[0] < static_cast<double>(max_observables_)) || args_[0] >= 1e7)
                throw Bail{};
            Step s{Kind::Observable};
            s.x = static_cast<std::int64_t>(args_[0]);
            s.first = static_cast<std::uint32_t>(out_.ints.size());
            s.size = static_cast<std::uint32_t>(targets_.size());
            for (std::string_view t : targets_) out_.ints.push_back(record(t));
            add(s);
            return;
        }
        if (name == "OUTPUT_QUBITS") {
            if (targets_.empty()) throw Bail{};
            Step s{Kind::Output};
            s.first = static_cast<std::uint32_t>(out_.ints.size());
            s.size = static_cast<std::uint32_t>(targets_.size() - 1);
            for (std::size_t i = 1; i < targets_.size(); ++i) {
                const std::int32_t q = qubit(targets_[i]);
                for (std::size_t j = s.first; j < out_.ints.size(); ++j)
                    if (out_.ints[j] == q) throw Bail{};
                if (i > 4096) throw Bail{};
                out_.ints.push_back(q);
            }
            s.x = static_cast<std::int64_t>(out_.words.size());
            out_.words.emplace_back(targets_[0]);
            add(s);
            return;
        }
        if (name == "DECISION") {
            if (args_.size() != 1 || targets_.size() != 1 || !(args_[0] >= 0) || args_[0] != std::floor(args_[0])
                || !(args_[0] < 1e15))
                throw Bail{};
            Step s{Kind::Decision};
            s.x = record(targets_[0]);
            s.y = static_cast<std::int64_t>(args_[0]);
            add(s);
            return;
        }
        if (name == "I_ERROR" || name == "II_ERROR") {
            // No effect, but its qubits count.
            double sum = 0;
            for (double a : args_) {
                if (!(a >= 0 && a <= 1)) throw Bail{};
                sum += a;
            }
            if (sum > 1.0000001) throw Bail{};
            if (name == "I_ERROR") qubit_list(qubits_);
            else pair_list(qubits_);
            return;
        }
        if (name == "CCZ") {
            require_prime();
            qubit_list(qubits_);
            if (qubits_.size() % 3) throw Bail{};
            for (std::size_t i = 0; i < qubits_.size(); i += 3) {
                Step s{Kind::Ccz};
                s.a = qubits_[i];
                s.b = qubits_[i + 1];
                s.x = qubits_[i + 2];
                if (s.a == s.b || s.a == s.x || s.b == s.x) throw Bail{};
                add(s);
            }
            return;
        }
        if (name == "TPP" || name == "TPP_INV" || name == "SPP" || name == "SPP_INV") {
            const std::uint16_t gate = t_.gate(name);
            for (std::string_view word : targets_) {
                product(word, part_);
                std::string text;
                for (const Factor& f : part_) {
                    if (!text.empty()) text += '*';
                    if (f.inverted) text += '!';
                    text += f.letter;
                    text += std::to_string(f.qubit);
                }
                Step s{Kind::Rotation};
                s.gate = gate;
                s.x = static_cast<std::int64_t>(out_.words.size());
                out_.words.push_back(std::move(text));
                add(s);
            }
            return;
        }
        noise_and_measurements();
    }

    void noise_and_measurements() {
        const std::string& name = current_->name;
        const bool one_probability = name == "X_ERROR" || name == "Y_ERROR" || name == "Z_ERROR"
                                     || name == "DEPOLARIZE1" || name == "DEPOLARIZE2";
        const bool single = name == "M" || name == "MX" || name == "MY" || name == "MR" || name == "MRX"
                            || name == "MRY";
        const bool pairs = name == "MXX" || name == "MYY" || name == "MZZ";
        const bool measurement = single || pairs || name == "MPP" || name == "MPAD";
        const bool channel = name == "PAULI_CHANNEL_1" || name == "PAULI_CHANNEL_2";
        const bool erase = name == "HERALDED_ERASE", heralded = erase || name == "HERALDED_PAULI_CHANNEL_1";
        if (one_probability && args_.size() != 1) throw Bail{};
        if (measurement && args_.size() > 1) throw Bail{};
        if (one_probability || measurement || channel || heralded)
            for (double a : args_)
                if (!(a >= 0 && a <= 1)) throw Bail{};
        const double p = args_.empty() ? 0.0 : args_[0];
        if (single) {
            const char letter = name.size() >= 2 && name.back() == 'X' ? 'X' : name.back() == 'Y' ? 'Y' : 'Z';
            const bool then_reset = name.size() >= 2 && name[1] == 'R';
            if (p == 0 && letter != 'Y' && !then_reset
                && std::none_of(targets_.begin(), targets_.end(),
                                [](std::string_view t) { return !t.empty() && t[0] == '!'; })) {
                qubit_list(qubits_);
                run_gate(letter == 'Z' ? m_ : m_x_, false);
                return;
            }
            for (std::string_view t : targets_) {
                const bool inverted = !t.empty() && t[0] == '!';
                if (inverted && d_ != 2) throw Bail{};
                const std::int32_t q = qubit(inverted ? t.substr(1) : t);
                measure_one(letter, q, p, inverted);
                if (then_reset) reset(letter, q);
            }
            return;
        }
        if (name == "R" || name == "RX" || name == "RY") {
            const char letter = name == "R" ? 'Z' : name[1];
            if (letter == 'Z') {
                qubit_list(qubits_);
                run_gate(reset_, false);
            } else {
                for (std::string_view t : targets_) reset(letter, qubit(t));
            }
            return;
        }
        if (name == "MPP") {
            for (std::string_view word : targets_) {
                product(word, part_);
                bool negated = false;
                for (const Factor& f : part_) negated ^= f.inverted;
                measure_product(part_, p, negated);
            }
            return;
        }
        if (pairs) {
            const char letter = name[1];
            qubits_.clear();
            for (std::string_view t : targets_) {
                while (!t.empty() && t[0] == '!') t.remove_prefix(1);
                qubits_.push_back(qubit(t));
            }
            if (qubits_.size() % 2) throw Bail{};
            for (std::size_t i = 0; i < qubits_.size(); i += 2) {
                if (qubits_[i] == qubits_[i + 1]) throw Bail{};
                const bool negated = (targets_[i][0] == '!') != (targets_[i + 1][0] == '!');
                part_.assign({Factor{false, letter, qubits_[i]}, Factor{false, letter, qubits_[i + 1]}});
                measure_product(part_, p, negated);
            }
            return;
        }
        if (name == "MPAD") {
            for (std::string_view t : targets_) {
                if (t != "0" && t != "1") throw Bail{};
                const std::int32_t a = ancilla();
                gate1(reset_, a);
                if (t == "1") gate1(x_, a);
                flip(a, 'f', p);
                gate1(m_, a);
            }
            return;
        }
        if (heralded) {
            if (args_.size() != (erase ? 1u : 4u)) throw Bail{};
            // The words X,I  X,X  X,XZ  X,Z on (ancilla, qubit).
            table_.clear();
            double sum = 0;
            for (int i = 0; i < 4; ++i) {
                const double v = erase ? p / 4 : args_[static_cast<std::size_t>(i)];
                sum += v;
                if (v != 0) table_.emplace_back(4 + i, v);
            }
            if (!(sum <= 1.0 - 1e-9 || sum == 1.0)) throw Bail{};
            qubit_list(qubits_);
            for (std::int32_t q : qubits_) {
                const std::int32_t a = ancilla();
                gate1(reset_, a);
                if (!table_.empty()) run_table({a, q}, true, table_);
                gate1(m_, a);
            }
            return;
        }
        const double d = static_cast<double>(d_);
        if (name == "X_ERROR" || name == "Z_ERROR" || name == "Y_ERROR" || name == "DEPOLARIZE1") {
            const bool depolarize = name[0] == 'D';
            qubit_list(qubits_);
            if (depolarize && !below(p, 1 - 1 / (d * d))) throw Bail{};
            if (!depolarize && d_ != 2 && !below(p, 1 - 1 / d)) throw Bail{};
            if (p == 0) return;
            if (depolarize) {
                run_noise('d', p, false);
                return;
            }
            if (name[0] != 'Y' && !(d_ == 2 && p > 0.5)) {
                run_noise(name[0] == 'X' ? 'f' : 'p', p, false);
                return;
            }
            for (std::int32_t q : qubits_) {
                pauli_error(name[0], q, p);
            }
            return;
        }
        if (name == "DEPOLARIZE2") {
            pair_list(qubits_);
            if (!below(p, 1 - 1 / (d * d * d * d))) throw Bail{};
            if (p != 0) run_noise(0, p, true);
            return;
        }
        if (channel) {
            const bool two = name.back() == '2';
            if (args_.size() != (two ? 15u : 3u)) throw Bail{};
            double sum = 0;
            for (double a : args_) sum += a;
            if (!(sum <= 1.0 - 1e-9 || sum == 1.0)) throw Bail{};
            table_.clear();
            for (std::size_t i = 0; i < args_.size(); ++i)
                if (args_[i] != 0) table_.emplace_back(static_cast<int>(i) + 1, args_[i]);
            if (two) pair_list(qubits_);
            else qubit_list(qubits_);
            if (table_.empty()) return;
            run_table(qubits_, two, table_);
            return;
        }
        throw Bail{};
    }

    void feedback() {
        require_prime();
        if (current_->name != "CX" && current_->name != "CY" && current_->name != "CZ") throw Bail{};
        if (targets_.size() % 2) throw Bail{};
        const std::vector<WordStep>& word = t_.two.at(current_->name);
        for (std::size_t i = 0; i < targets_.size(); i += 2) {
            std::string_view control = targets_[i], target = targets_[i + 1];
            const bool control_record = control.compare(0, 4, "rec[") == 0;
            const bool target_record = target.compare(0, 4, "rec[") == 0;
            if (control_record && target_record) throw Bail{};
            if (target_record) {
                if (current_->name != "CZ") throw Bail{};
                std::swap(control, target);
            } else if (!control_record) {
                const std::int32_t pair[2] = {qubit(control), qubit(target)};
                if (pair[0] == pair[1]) throw Bail{};
                for (const WordStep& w : word) {
                    if (w.second < 0) gate1(w.gate, pair[w.first]);
                    else gate2(w.gate, pair[w.first], pair[w.second]);
                }
                continue;
            }
            Step s{Kind::Feedback};
            s.x = record(control);
            s.a = qubit(target);
            s.gate = static_cast<std::uint16_t>(current_->name[1]);
            add(s);
        }
    }

    Tables& t_;
    Program& out_;
    std::int64_t d_, max_instructions_, max_observables_;
    bool checked_prime_ = false;
    std::uint16_t h_, h_inv_, p_, p_inv_, x_, z_, m_, m_x_, reset_, cnot_, cz_, tick_;
    const Name* current_ = nullptr;
    std::map<std::string, Name, std::less<>> names_;
    std::string_view last_word_;
    const Name* last_name_ = nullptr;
    std::vector<double> args_;
    std::vector<std::string_view> targets_;
    std::vector<std::int32_t> qubits_;
    std::vector<Factor> factors_, part_, one_;
    std::vector<std::pair<int, double>> table_;
};

// ---------------------------------------------------------------------------- a circuit object to steps

// The steps that Parser makes of the text of an object from read_core, without Coords and Shift. The sums of the observables, which
// the object has at its end, go to `observables` as pairs (first, end) of the ints. Bails for rows of the rarer kinds.
class CoreSteps {
public:
    CoreSteps(const Tables& tables, const CircuitCore& core, Program& out, std::vector<std::pair<std::size_t, std::size_t>>& observables)
        : t_(tables), c_(core), out_(out), observables_(observables) {
        out_.steps.reserve(static_cast<std::size_t>(core.rows()) + 16);
        rows(0, core.rows(), 0);
    }

private:
    std::uint16_t gate(std::int32_t id) const {
        if (id < 0 || static_cast<std::size_t>(id) >= t_.by_id.size() || t_.by_id[static_cast<std::size_t>(id)] < 0) throw Bail{};
        return static_cast<std::uint16_t>(t_.by_id[static_cast<std::size_t>(id)]);
    }

    Step& add(Kind kind) { return out_.steps.emplace_back(Step{kind}); }

    void run(Step& s, const std::int32_t* w, std::int64_t words, bool pairs) {
        s.first = static_cast<std::uint32_t>(out_.ints.size());
        s.size = static_cast<std::uint32_t>(pairs ? words / 2 : words);
        if (out_.ints.size() + static_cast<std::size_t>(words) > UINT32_MAX) throw Bail{};
        if (!pairs) {
            out_.ints.insert(out_.ints.end(), w, w + words);
            return;
        }
        for (std::int64_t i = 0; i < words; i += 2) out_.ints.push_back(w[i]);
        for (std::int64_t i = 1; i < words; i += 2) out_.ints.push_back(w[i]);
    }

    void rows(std::int64_t from, std::int64_t to, int depth) {
        if (depth > kMaxDepth) throw Bail{};
        for (std::int64_t row = from; row < to; ++row) {
            const CoreKind& k = c_.kind(row);
            const std::int32_t* const w = c_.words() + c_.start(row);
            const std::int64_t n = c_.end(row) - c_.start(row);
            if (k.tag >= 0) throw Bail{};
            switch (k.shape) {
                case CoreShape::loop: {
                    const std::int64_t body = c_.body(row);
                    add(Kind::Open).x = c_.rounds(row);
                    rows(row + 1, row + 1 + body, depth + 1);
                    add(Kind::Close);
                    row += body;
                    break;
                }
                case CoreShape::none:
                    add(Kind::Gate1).gate = gate(k.gate);
                    break;
                case CoreShape::one:
                    if (k.gate == kMeasureReset) {
                        const std::uint16_t m = gate(kCoreM), r = gate(kCoreReset);
                        for (std::int64_t i = 0; i < 2 * n; ++i) {
                            Step& s = add(Kind::Gate1);
                            s.gate = i & 1 ? r : m;
                            s.a = w[i >> 1];
                        }
                    } else if (k.gate == kCoreN1) {
                        Step& s = add(Kind::NoiseRun1);
                        s.gate = static_cast<std::uint16_t>(k.channel);
                        s.p = k.p;
                        run(s, w, n, false);
                    } else if (k.gate == kCoreT || k.gate == kCoreTInv || (c_.dimension() != 2 && (k.gate == 7 || k.gate == 8))) {
                        for (std::int64_t i = 0; i < n; ++i) {
                            Step& s = add(Kind::Gate1);
                            s.gate = gate(k.gate);
                            s.a = w[i];
                        }
                    } else {
                        Step& s = add(Kind::Run1);
                        s.gate = gate(k.gate);
                        run(s, w, n, false);
                    }
                    break;
                case CoreShape::two:
                    if (k.gate == kCoreN2) {
                        Step& s = add(Kind::NoiseRun2);
                        s.p = k.p;
                        run(s, w, n, true);
                    } else if (k.gate <= kCoreSwap) {
                        Step& s = add(Kind::Run2);
                        s.gate = gate(k.gate);
                        run(s, w, n, true);
                    } else {
                        for (std::int64_t i = 0; i < n; i += 2) {
                            Step& s = add(Kind::Gate2);
                            s.gate = gate(k.gate);
                            s.a = w[i];
                            s.b = w[i + 1];
                        }
                    }
                    break;
                case CoreShape::records: {
                    const std::size_t first = out_.ints.size();
                    if (k.gate == kCoreObservable) {
                        out_.ints.insert(out_.ints.end(), w, w + n);
                        observables_.emplace_back(first, first + static_cast<std::size_t>(n));
                    } else {
                        run(add(Kind::Detector), w, n, false);
                    }
                    break;
                }
                case CoreShape::feedback:
                    for (std::int64_t i = 0; i < n; i += 2) {
                        Step& s = add(Kind::Feedback);
                        s.gate = static_cast<std::uint16_t>(k.channel);
                        s.x = w[i];
                        s.a = w[i + 1];
                    }
                    break;
                case CoreShape::three:
                    for (std::int64_t i = 0; i < n; i += 3) {
                        Step& s = add(Kind::Ccz);
                        s.a = w[i];
                        s.b = w[i + 1];
                        s.x = w[i + 2];
                    }
                    break;
                default: throw Bail{};
            }
        }
    }

    const Tables& t_;
    const CircuitCore& c_;
    Program& out_;
    std::vector<std::pair<std::size_t, std::size_t>>& observables_;
};

// ---------------------------------------------------------------------------- steps to a circuit

nb::object take(PyObject* made) {
    if (made == nullptr) throw Raised{};
    return nb::steal(made);
}
nb::object text_object(const std::string& s) {
    return take(PyUnicode_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size())));
}
nb::object interned(const char* s) { return take(PyUnicode_InternFromString(s)); }
nb::object int_object(std::int64_t v) { return take(PyLong_FromLongLong(v)); }
void set_item(nb::handle dict, nb::handle key, nb::handle value) {
    if (PyDict_SetItem(dict.ptr(), key.ptr(), value.ptr()) < 0) throw Raised{};
}
void append(nb::handle list, nb::handle value) {
    if (PyList_Append(list.ptr(), value.ptr()) < 0) throw Raised{};
}
void check(bool ok) {
    if (!ok) throw Raised{};
}

struct Gate {
    nb::object id, name, given;
    std::int32_t number = 0;
    std::int32_t records = 0;       // records per operation of a gate without parameters
    bool qudits = true;
    std::int64_t head = -1;
    StoreHint hint;
};

class Writer {
public:
    Writer(const Tables& tables, const Program& program, std::int64_t d, nb::handle ids, nb::handle gate_data,
           nb::handle operations, nb::handle canonical, nb::handle parse_product, std::int64_t num_qudits,
           std::int64_t n_stim)
        : t_(tables), p_(program), d_(d), ids_(ids), gate_data_(gate_data), store_(operations.ptr()),
          canonical_(canonical), parse_product_(parse_product), num_qudits_(num_qudits),
          ancilla_(static_cast<std::int64_t>(n_stim)), gates_(tables.gates.size()) {
        if (!store_.ready()) throw Bail{};
        empty_keys_ = take(PyTuple_New(0));
    }

    // The rows of steps [from, to). records is the number of measurement records before them.
    void rows(std::size_t from, std::size_t to, std::int64_t& records) {
        for (std::size_t i = from; i < to; ++i) {
            const Step& s = p_.steps[i];
            if (s.kind == Kind::Open) {
                const std::size_t end = close_of(i);
                const std::int64_t before = records;
                check(store_.open_loop(s.x));
                rows(i + 1, end, records);
                check(store_.close_loop());
                records = before + (records - before) * s.x;
                i = end;
                continue;
            }
            if (s.kind == Kind::Detector) {
                // The detectors up to the next step that adds a row go in together.
                lookbacks_.clear();
                ends_.clear();
                for (;; ++i) {
                    const Step& t = p_.steps[i];
                    if (t.kind == Kind::Detector) {
                        lookbacks_.insert(lookbacks_.end(), p_.ints.begin() + t.first, p_.ints.begin() + t.first + t.size);
                        ends_.push_back(static_cast<std::int64_t>(lookbacks_.size()));
                    } else if (t.kind != Kind::Coords && t.kind != Kind::Shift && t.kind != Kind::Observable) {
                        break;
                    }
                    if (i + 1 == to) {
                        ++i;
                        break;
                    }
                }
                --i;
                detectors(records);
                continue;
            }
            if (s.kind == Kind::Gate1 || s.kind == Kind::Gate2) {
                i = gates(i, to, records) - 1;
                continue;
            }
            row(s, records);
        }
    }

    // LOGICAL_OBSERVABLE number `index` over the records of terms, absolute record numbers.
    void observable(std::int64_t index, const std::vector<std::int64_t>& terms, std::int64_t records) {
        lookbacks_.clear();
        for (std::int64_t r : terms) lookbacks_.push_back(r - records);
        terms_row("LOGICAL_OBSERVABLE", observable_head_, records, static_cast<std::int32_t>(index) + 1);
    }

    // The same with lookbacks from the end of the circuit.
    void observable(std::int64_t index, const std::int64_t* first, const std::int64_t* end, std::int64_t records) {
        lookbacks_.assign(first, end);
        terms_row("LOGICAL_OBSERVABLE", observable_head_, records, static_cast<std::int32_t>(index) + 1);
    }

private:
    std::size_t close_of(std::size_t open) const {
        int depth = 0;
        for (std::size_t i = open;; ++i) {
            if (p_.steps[i].kind == Kind::Open) ++depth;
            else if (p_.steps[i].kind == Kind::Close && --depth == 0) return i;
        }
    }

    Gate& gate(std::uint16_t index) {
        Gate& g = gates_[index];
        if (!g.id.is_valid()) fill(g, t_.gates[index].c_str());
        return g;
    }

    Gate& named(const char* name, Gate& g) {
        if (!g.id.is_valid()) fill(g, name);
        return g;
    }

    void fill(Gate& g, const char* name) {
        g.given = interned(name);
        PyObject* entry = PyDict_GetItemWithError(ids_.ptr(), g.given.ptr());
        if (entry == nullptr) {
            if (PyErr_Occurred()) throw Raised{};
            throw Bail{};
        }
        g.id = nb::borrow(PyTuple_GET_ITEM(entry, 0));
        g.name = nb::borrow(PyTuple_GET_ITEM(entry, 1));
        g.number = nb::cast<std::int32_t>(g.id);
        const std::string_view word(name);
        g.qudits = word != "TICK";
        g.records = word == "M" || word == "M_X";
    }

    // The rows of the one-operation steps from `from` on, appended together. Returns the step after them.
    std::size_t gates(std::size_t from, std::size_t to, std::int64_t& records) {
        batch_.clear();
        batch_qudits_.clear();
        batch_targets_.clear();
        std::size_t i = from;
        for (; i < to; ++i) {
            const Step& s = p_.steps[i];
            if (s.kind != Kind::Gate1 && s.kind != Kind::Gate2) break;
            Gate& g = gate(s.gate);
            if (g.head < 0) {
                g.head = store_.head(gate_data_.ptr(), g.id.ptr(), g.name.ptr(), g.given.ptr(), empty_keys_.ptr());
                check(g.head >= 0);
            }
            const bool two = s.kind == Kind::Gate2;
            // A gate without qudits, TICK, has its entry too, holding 0.
            batch_.push_back(StoreRow{g.number, static_cast<std::int32_t>(g.head), 1, kNoParams,
                                      (g.qudits ? kHasQudits : 0) | (two ? kHasTargets : 0), 0});
            batch_qudits_.push_back(g.qudits ? qubit(s.a) : 0);
            batch_targets_.push_back(two ? qubit(s.b) : 0);
            records += g.records;
        }
        check(store_.append_rows(batch_.data(), static_cast<std::int64_t>(batch_.size()), batch_qudits_.data(),
                                 batch_targets_.data(), static_cast<std::int64_t>(batch_.size())));
        return i;
    }

    void call(Gate& g, nb::handle params, const std::int64_t* qudits, const std::int64_t* targets) {
        check(store_.call(gate_data_.ptr(), g.id.ptr(), g.number, g.name.ptr(), g.given.ptr(), params.ptr(), qudits,
                          targets, 1, g.hint));
    }

    std::int64_t qubit(std::int32_t q) const { return q == kAncilla ? ancilla_ : q; }

    std::int64_t terms_head(Gate& g, std::int64_t& head) {
        if (head < 0) {
            nb::object keys = take(PyTuple_Pack(1, interned("expr").ptr()));
            nb::object fixed = take(PyTuple_Pack(1, Py_None));
            head = store_.head(gate_data_.ptr(), g.id.ptr(), g.name.ptr(), g.given.ptr(), keys.ptr(), -1, fixed.ptr());
            check(head >= 0);
        }
        return head;
    }

    void detectors(std::int64_t records) {
        Gate& g = named("DETECTOR", detector_);
        check(store_.terms_rows(terms_head(g, detector_head_), g.number, lookbacks_.data(), ends_.data(),
                                static_cast<std::int64_t>(ends_.size()), d_, records));
    }

    void terms_row(const char* name, std::int64_t& head, std::int64_t records, std::int32_t body = 0) {
        Gate& g = named(name, name[0] == 'D' ? detector_ : observable_);
        terms_head(g, head);
        coefs_.assign(lookbacks_.size(), 1);
        check(store_.terms_row(head, g.number, lookbacks_.data(), coefs_.data(),
                               static_cast<std::int64_t>(lookbacks_.size()), d_, records, body));
    }

    void row(const Step& s, std::int64_t& records) {
        const std::int64_t a = qubit(s.a), b = qubit(s.b);
        switch (s.kind) {
            case Kind::Run1:
            case Kind::Run2: {
                Gate& g = gate(s.gate);
                if (g.head < 0) {
                    g.head = store_.head(gate_data_.ptr(), g.id.ptr(), g.name.ptr(), g.given.ptr(), empty_keys_.ptr());
                    check(g.head >= 0);
                }
                const std::int64_t* first = p_.ints.data() + s.first;
                check(store_.line_row(g.head, g.number, first, s.kind == Kind::Run2 ? first + s.size : nullptr, s.size,
                                  kNoParams));
                if (s.kind == Kind::Run1 && (t_.gates[s.gate] == "M" || t_.gates[s.gate] == "M_X")) records += s.size;
                return;
            }
            case Kind::NoiseRun1:
            case Kind::NoiseRun2: {
                const bool two = s.kind == Kind::NoiseRun2;
                Gate& g = named(two ? "N2" : "N1", two ? n2_ : n1_);
                Noise& noise = noise_rows_[{static_cast<int>(s.gate), bits(s.p)}];
                if (noise.head < 0) {
                    nb::object keys, value;
                    if (two) {
                        keys = take(PyTuple_Pack(1, interned("prob").ptr()));
                        value = take(PyFloat_FromDouble(s.p));
                    } else {
                        const char channel[2] = {static_cast<char>(s.gate), 0};
                        keys = take(PyTuple_Pack(2, interned("noise_channel").ptr(), interned("prob").ptr()));
                        value = take(PyTuple_Pack(2, interned(channel).ptr(), take(PyFloat_FromDouble(s.p)).ptr()));
                    }
                    noise.head = store_.head(gate_data_.ptr(), g.id.ptr(), g.name.ptr(), g.given.ptr(), keys.ptr());
                    check(noise.head >= 0);
                    noise.slot = store_.param(value.ptr());
                    check(noise.slot >= 0);
                }
                const std::int64_t* first = p_.ints.data() + s.first;
                check(store_.line_row(noise.head, g.number, first, two ? first + s.size : nullptr, s.size, noise.slot));
                return;
            }
            case Kind::Noise1: {
                nb::object& params = noise_[{static_cast<int>(s.gate), bits(s.p)}];
                if (!params.is_valid()) {
                    params = take(PyDict_New());
                    const char channel[2] = {static_cast<char>(s.gate), 0};
                    set_item(params, interned("noise_channel"), interned(channel));
                    set_item(params, interned("prob"), take(PyFloat_FromDouble(s.p)));
                }
                call(named("N1", n1_), params, &a, nullptr);
                return;
            }
            case Kind::TableRun1:
            case Kind::TableRun2: {
                // The gates of one channel share its table, as the gates of one add_gate call do. Each
                // still has a params dict of its own.
                const bool two = s.kind == Kind::TableRun2;
                Gate& g = named(two ? "N2" : "N1", two ? n2_ : n1_);
                const auto* entries = p_.entries.data() + s.x;
                std::string key(1, two ? '2' : '1');
                for (std::int64_t i = 0; i < s.y; ++i) {
                    key.append(reinterpret_cast<const char*>(&entries[i].first), sizeof(int));
                    key.append(reinterpret_cast<const char*>(&entries[i].second), sizeof(double));
                }
                Noise& noise = tables_[key];
                if (noise.head < 0) {
                    static const char* one_keys[] = {"I", "X", "XZ", "Z"};
                    nb::object table = take(PyDict_New());
                    for (std::int64_t i = 0; i < s.y; ++i) {
                        const int k = entries[i].first;
                        const std::string word = two ? std::string(one_keys[k / 4]) + "," + one_keys[k % 4]
                                                     : std::string(one_keys[k]);
                        set_item(table, text_object(word), take(PyFloat_FromDouble(entries[i].second)));
                    }
                    nb::object made = canonical_(table, int_object(d_), int_object(two ? 2 : 1),
                                                 text_object(two ? "N2 pauli_probs" : "N1 pauli_probs"));
                    nb::object keys = take(PyTuple_Pack(1, interned("pauli_probs").ptr()));
                    nb::object value = take(PyTuple_Pack(1, made.ptr()));
                    noise.head = store_.head(gate_data_.ptr(), g.id.ptr(), g.name.ptr(), g.given.ptr(), keys.ptr());
                    check(noise.head >= 0);
                    noise.slot = store_.param(value.ptr());
                    check(noise.slot >= 0);
                }
                const std::int64_t* first = p_.ints.data() + s.first;
                // A flip of the ancilla and a herald are the runs that can name it, first and alone.
                const std::int64_t alone = s.size == 1 && first[0] == kAncilla ? ancilla_ : -1;
                check(store_.line_row(noise.head, g.number, alone >= 0 ? &alone : first, two ? first + s.size : nullptr,
                                  s.size, noise.slot, true));
                return;
            }
            case Kind::Feedback: {
                const int which = s.gate == 'X' ? 0 : s.gate == 'Y' ? 1 : 2;
                Gate& g = named("FEEDBACK", feedback_[which]);
                if (g.head < 0) {
                    const char letter[2] = {static_cast<char>(s.gate), 0};
                    nb::object keys = take(PyTuple_Pack(2, interned("rec").ptr(), interned("pauli").ptr()));
                    nb::object fixed = take(PyTuple_Pack(2, Py_None, interned(letter).ptr()));
                    g.head = store_.head(gate_data_.ptr(), g.id.ptr(), g.name.ptr(), g.given.ptr(), keys.ptr(), -1,
                                         fixed.ptr());
                    check(g.head >= 0);
                }
                check(store_.record_row(g.head, g.number, &a, nullptr, 1, s.x, records));
                return;
            }
            case Kind::Decision: {
                Gate& g = named("DECISION", decision_);
                std::int64_t& head = decision_heads_.emplace(s.y, -1).first->second;
                if (head < 0) {
                    nb::object keys = take(PyTuple_Pack(2, interned("index").ptr(), interned("rec").ptr()));
                    nb::object fixed = take(PyTuple_Pack(2, int_object(s.y).ptr(), Py_None));
                    head = store_.head(gate_data_.ptr(), g.id.ptr(), g.name.ptr(), g.given.ptr(), keys.ptr(), -1,
                                       fixed.ptr());
                    check(head >= 0);
                }
                check(store_.record_row(head, g.number, nullptr, nullptr, 1, s.x, records));
                return;
            }
            case Kind::Rotation: {
                Gate& g = gate(s.gate);
                nb::object text = parse_product_(text_object(p_.words[static_cast<std::size_t>(s.x)]), int_object(d_),
                                                 int_object(num_qudits_)).attr("text");
                nb::object params = take(PyDict_New());
                set_item(params, interned("pauli"), text);
                call(g, params, nullptr, nullptr);
                return;
            }
            case Kind::Ccz: {
                nb::object qudits = take(PyTuple_Pack(3, int_object(s.a).ptr(), int_object(s.b).ptr(),
                                                      int_object(s.x).ptr()));
                nb::object params = take(PyDict_New());
                set_item(params, interned("qudits"), qudits);
                call(named("CCZ", ccz_), params, nullptr, nullptr);
                return;
            }
            case Kind::Output: {
                nb::object qudits = take(PyTuple_New(static_cast<Py_ssize_t>(s.size)));
                for (std::uint32_t i = 0; i < s.size; ++i)
                    PyTuple_SET_ITEM(qudits.ptr(), static_cast<Py_ssize_t>(i),
                                     int_object(p_.ints[s.first + i]).release().ptr());
                nb::object params = take(PyDict_New());
                set_item(params, interned("name"), text_object(p_.words[static_cast<std::size_t>(s.x)]));
                set_item(params, interned("qudits"), qudits);
                call(named("OUTPUT_QUBITS", output_), params, nullptr, nullptr);
                return;
            }
            default:
                return;      // Coords, Shift and Observable add no row where they stand
        }
    }

    static std::uint64_t bits(double p) {
        std::uint64_t out;
        std::memcpy(&out, &p, 8);
        return out;
    }

    const Tables& t_;
    const Program& p_;
    std::int64_t d_;
    nb::handle ids_, gate_data_;
    StoreWriter store_;
    nb::handle canonical_, parse_product_;
    std::int64_t num_qudits_, ancilla_;
    std::vector<Gate> gates_;
    Gate n1_, n2_, ccz_, output_, decision_, detector_, observable_, feedback_[3];
    std::map<std::pair<int, std::uint64_t>, nb::object> noise_;
    struct Noise {
        std::int64_t head = -1, slot = -1;
    };
    std::map<std::pair<int, std::uint64_t>, Noise> noise_rows_;
    std::unordered_map<std::string, Noise> tables_;
    std::unordered_map<std::int64_t, std::int64_t> decision_heads_;
    std::int64_t detector_head_ = -1, observable_head_ = -1;
    std::vector<std::int64_t> lookbacks_, coefs_, ends_, batch_qudits_, batch_targets_;
    std::vector<StoreRow> batch_;
    nb::object empty_keys_;
};

// What sdim.stim_io.StimInfo holds, and the records of the observables: the steps with the loops run.
struct Info {
    const Program& p;
    nb::object qubit_coords, detector_coords, output_qubits, decisions;
    bool want_info = true;
    std::int64_t detectors = 0, records = 0, num_observables = 0, terms = 0;
    std::int64_t ancilla_uses = 0;      // the operations on the ancilla
    std::map<std::int64_t, std::vector<std::int64_t>> observables;
    std::vector<double> shift;
    std::vector<std::uint8_t> records_of_gate;      // 1 for M and M_X

    nb::object coords(const Step& s) const {
        nb::object out = take(PyTuple_New(static_cast<Py_ssize_t>(s.nargs)));
        for (std::uint32_t i = 0; i < s.nargs; ++i) {
            double v = p.numbers[s.args + i];
            if (i < shift.size()) v += shift[i];
            PyTuple_SET_ITEM(out.ptr(), static_cast<Py_ssize_t>(i), take(PyFloat_FromDouble(v)).release().ptr());
        }
        return out;
    }

    void run(std::size_t from, std::size_t to) {
        for (std::size_t i = from; i < to; ++i) {
            const Step& s = p.steps[i];
            switch (s.kind) {
                case Kind::Open: {
                    int depth = 0;
                    std::size_t end = i;
                    for (;; ++end) {
                        if (p.steps[end].kind == Kind::Open) ++depth;
                        else if (p.steps[end].kind == Kind::Close && --depth == 0) break;
                    }
                    // Without the info, rounds without an observable differ only in their records.
                    if (!want_info && std::none_of(p.steps.begin() + i, p.steps.begin() + end, [](const Step& t) {
                            return t.kind == Kind::Observable;
                        })) {
                        const std::int64_t before = records, uses = ancilla_uses;
                        run(i + 1, end);
                        records = before + (records - before) * s.x;
                        ancilla_uses = uses + (ancilla_uses - uses) * s.x;
                        i = end;
                        break;
                    }
                    for (std::int64_t r = 0; r < s.x; ++r) {
                        run(i + 1, end);
                        if ((r & 1023) == 1023 && PyErr_CheckSignals() < 0) throw Raised{};
                    }
                    i = end;
                    break;
                }
                case Kind::Gate1:
                    records += records_of_gate[s.gate];
                    ancilla_uses += s.a == kAncilla;
                    break;
                case Kind::Gate2:
                    ancilla_uses += s.a == kAncilla || s.b == kAncilla;
                    break;
                case Kind::Noise1:
                    ancilla_uses += s.a == kAncilla;
                    break;
                case Kind::TableRun1:
                case Kind::TableRun2:           // of a herald, with the ancilla first
                    ancilla_uses += s.size == 1 && p.ints[s.first] == kAncilla;
                    break;
                case Kind::Run1:
                    records += records_of_gate[s.gate] * static_cast<std::int64_t>(s.size);
                    break;
                case Kind::Coords: {
                    if (!want_info) break;
                    nb::object value = coords(s);
                    for (std::uint32_t j = 0; j < s.size; ++j)
                        set_item(qubit_coords, int_object(p.ints[s.first + j]), value);
                    break;
                }
                case Kind::Shift:
                    if (!want_info) break;
                    if (shift.size() < s.nargs) shift.resize(s.nargs, 0.0);
                    for (std::uint32_t j = 0; j < s.nargs; ++j) shift[j] += p.numbers[s.args + j];
                    break;
                case Kind::Detector:
                    if (want_info) append(detector_coords, coords(s));
                    ++detectors;
                    break;
                case Kind::Observable: {
                    auto& list = observables[s.x];
                    terms += s.size;
                    if (terms > kMaxObservableTerms) throw Bail{};
                    for (std::uint32_t j = 0; j < s.size; ++j) list.push_back(records + p.ints[s.first + j]);
                    break;
                }
                case Kind::Output: {
                    if (!want_info) break;
                    nb::object list = take(PyList_New(static_cast<Py_ssize_t>(s.size)));
                    for (std::uint32_t j = 0; j < s.size; ++j)
                        PyList_SET_ITEM(list.ptr(), static_cast<Py_ssize_t>(j),
                                        int_object(p.ints[s.first + j]).release().ptr());
                    set_item(output_qubits, text_object(p.words[static_cast<std::size_t>(s.x)]), list);
                    break;
                }
                case Kind::Decision:
                    if (want_info) set_item(decisions, int_object(s.y), int_object(records + s.x));
                    break;
                default:
                    break;
            }
        }
    }
};

bool observable_in_a_loop(const std::vector<Step>& steps) {
    int depth = 0;
    for (const Step& s : steps) {
        if (s.kind == Kind::Open) ++depth;
        else if (s.kind == Kind::Close) --depth;
        else if (depth && s.kind == Kind::Observable) return true;
    }
    return false;
}

// from_stim of a str: (circuit, qubit_coords, detector_coords, num_detectors, output_qubits, decisions,
// stim qubits, ancilla or None, the operations on the ancilla, records, observables), or None for text that Python is
// to read, as text with tags is.
nb::object read_stim(nb::handle text, std::int64_t d, nb::handle tables_given, nb::handle ids,
                     std::int64_t max_instructions, std::int64_t max_observables, nb::handle make_circuit,
                     nb::handle canonical, nb::handle parse_product, bool want_info) {
    try {
        Py_ssize_t size = 0;
        const char* data = PyUnicode_AsUTF8AndSize(text.ptr(), &size);
        if (data == nullptr) {
            PyErr_Clear();
            return nb::none();
        }
        const std::string_view view(data, static_cast<std::size_t>(size));
        const std::shared_ptr<Tables> held = tables_of(tables_given, ids);
        Tables& tables = *held;
        Program program;
        {
            const bool braces = view.find_first_of("{}") != std::string_view::npos;
            const std::vector<std::string_view> lines = split_lines(view);
            Parser parser(tables, program, d, max_instructions, max_observables);
            parser.parse(lines, braces);
        }
        // Info runs the rounds of every loop for the info, and of the loops with observables without it.
        if (program.executed > kMaxReplay && (want_info || observable_in_a_loop(program.steps))) throw Bail{};
        Info info{program};
        info.want_info = want_info;
        info.qubit_coords = take(PyDict_New());
        info.detector_coords = take(PyList_New(0));
        info.output_qubits = take(PyDict_New());
        info.decisions = take(PyDict_New());
        info.records_of_gate.assign(tables.gates.size(), 0);
        for (const char* name : {"M", "M_X"}) info.records_of_gate[tables.gate(name)] = 1;
        info.run(0, program.steps.size());

        const std::int64_t n_stim = program.max_qubit + 1;
        const std::int64_t num_qudits = std::max<std::int64_t>(n_stim + (program.ancilla ? 1 : 0), 1);
        nb::object circuit = make_circuit(int_object(num_qudits));
        if (circuit.is_none()) return nb::none();
        nb::object fields = circuit.attr("__dict__");
        nb::object operations = fields[nb::str("operations")];
        nb::object gate_data = fields[nb::str("gate_data")];
        Writer writer(tables, program, d, ids, gate_data, operations, canonical, parse_product, num_qudits, n_stim);
        std::int64_t records = 0;
        writer.rows(0, program.steps.size(), records);
        const std::int64_t num_observables = info.observables.empty() ? 0 : info.observables.rbegin()->first + 1;
        const std::vector<std::int64_t> none;
        for (std::int64_t k = 0; k < num_observables; ++k) {
            const auto found = info.observables.find(k);
            writer.observable(k, found == info.observables.end() ? none : found->second, records);
        }
        nb::object ancilla = program.ancilla ? int_object(n_stim) : nb::none();
        return nb::make_tuple(circuit, info.qubit_coords, info.detector_coords, info.detectors, info.output_qubits,
                              info.decisions, n_stim, ancilla, info.ancilla_uses, records, num_observables);
    } catch (const Bail&) {
        return nb::none();
    } catch (const Raised&) {
        nb::raise_python_error();
    }
}

// The circuit of read_stim for a text, from the object that read_core made of the text. None for an object with rows that CoreSteps leaves.
nb::object read_core_arrays(nb::handle object, nb::handle tables_given, nb::handle ids, nb::handle make_circuit, nb::handle canonical,
                            nb::handle parse_product) {
    try {
        const std::shared_ptr<const CircuitCore> core = core_of(object);
        const std::shared_ptr<Tables> held = tables_of(tables_given, ids);
        Tables& tables = *held;
        Program program;
        std::vector<std::pair<std::size_t, std::size_t>> observables;
        CoreSteps(tables, *core, program, observables);
        nb::object circuit = make_circuit(int_object(core->qudits()));
        if (circuit.is_none()) return nb::none();
        nb::object fields = circuit.attr("__dict__");
        nb::object operations = fields[nb::str("operations")];
        nb::object gate_data = fields[nb::str("gate_data")];
        Writer writer(tables, program, core->dimension(), ids, gate_data, operations, canonical, parse_product, core->qudits(), core->qudits());
        std::int64_t records = 0;
        writer.rows(0, program.steps.size(), records);
        // The object has the observables 0, 1, 2, ... of the text in this order.
        std::int64_t index = 0;
        for (const auto& [first, end] : observables) {
            writer.observable(index++, program.ints.data() + first, program.ints.data() + end, records);
        }
        return circuit;
    } catch (const Bail&) {
        return nb::none();
    } catch (const Raised&) {
        nb::raise_python_error();
    }
}

}  // namespace

void bind_stim_read(nb::module_& m) {
    m.attr("_checks_composite_gates") = true;
    m.def("read_core_arrays", &read_core_arrays);
    m.def("read_stim", &read_stim, "text"_a, "dimension"_a, "tables"_a, "ids"_a, "max_instructions"_a,
          "max_observables"_a, "make_circuit"_a, "canonical"_a, "parse_product"_a, "want_info"_a);
}

}  // namespace sdim_native
