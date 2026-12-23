// The circuit object (circuit_core.hpp): appending, joining, loops, the list of runs and the reader of Stim's text.
#include "circuit_core.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <iterator>
#include <limits>

namespace sdim_native {
namespace {

using I32 = std::int32_t;
using I64 = std::int64_t;
using U64 = std::uint64_t;

constexpr I64 kMost = std::numeric_limits<I64>::max();
constexpr I64 kMostWords = I64{1} << (64 - CircuitCore::kKindBits);
constexpr std::size_t kFewKinds = 16;       // up to here a kind is found by looking at all of them
constexpr std::size_t kMostOpen = 256;      // loops inside each other

I64 plus(I64 a, I64 b) {
    if (a > kMost - b) throw std::overflow_error("the circuit is too long");
    return a + b;
}

I64 times(I64 a, I64 b) {       // of two numbers that are not negative
    if (a != 0 && b > kMost / a) throw std::overflow_error("the circuit is too long");
    return a * b;
}

// before + rounds * (now - before)
CoreTotals repeated(const CoreTotals& before, const CoreTotals& now, I64 rounds) {
    const auto of = [&](I64 CoreTotals::*field) { return plus(before.*field, times(now.*field - before.*field, rounds)); };
    return {of(&CoreTotals::operations), of(&CoreTotals::measured), of(&CoreTotals::records), of(&CoreTotals::detectors),
            of(&CoreTotals::observables)};
}

U64 hash_of(const CoreKind& k) {
    U64 h = 0;
    const auto add = [&](U64 x) {
        h = (h ^ x) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 32;
    };
    add(static_cast<U64>(static_cast<std::uint32_t>(k.gate)) << 16 | static_cast<U64>(k.shape) << 8 |
        static_cast<unsigned char>(k.channel));
    add(std::bit_cast<U64>(k.p));
    add(static_cast<U64>(k.factor) << 32 | static_cast<std::uint32_t>(k.tag));
    return h;
}

}  // namespace

// --------------------------------------------------------------------------
// Appending.

I32 CircuitCore::kind_index(const CoreKind& kind) {
    if (kinds_.size() <= kFewKinds) {
        for (std::size_t i = 0; i < kinds_.size(); ++i) {
            if (kinds_[i] == kind) return static_cast<I32>(i);
        }
    }
    if (kinds_.size() >= std::size_t{1} << kKindBits) throw std::overflow_error("the circuit has too many kinds of gates");
    if (kinds_.size() == kFewKinds && known_.empty()) {
        for (std::size_t i = 0; i < kinds_.size(); ++i) known_[hash_of(kinds_[i])].push_back(static_cast<I32>(i));
    }
    if (kinds_.size() < kFewKinds) {
        kinds_.push_back(kind);
        return static_cast<I32>(kinds_.size() - 1);
    }
    std::vector<I32>& same = known_[hash_of(kind)];
    for (const I32 i : same) {
        if (kinds_[static_cast<std::size_t>(i)] == kind) return i;
    }
    same.reserve(same.size() + 1);
    kinds_.push_back(kind);
    same.push_back(static_cast<I32>(kinds_.size() - 1));
    return same.back();
}

I32 CircuitCore::tag_index(std::string_view tag) {
    if (tag.empty()) return -1;
    for (std::size_t i = 0; i < tags_.size(); ++i) {
        if (tags_[i] == tag) return static_cast<I32>(i);
    }
    tags_.emplace_back(tag);
    return static_cast<I32>(tags_.size() - 1);
}

void CircuitCore::check(const CoreKind& kind, const I32* words, I64 count) const {
    I64 bad = 0;        // negative for a word that is not valid. No branches, so that compilers use vectors.
    const I64 n = n_;
    switch (kind.shape) {
        case CoreShape::none: bad = -count; break;
        case CoreShape::one:
            for (I64 i = 0; i < count; ++i) bad |= I64{words[i]} | (n - 1 - words[i]);
            break;
        case CoreShape::two:
            if (count & 1) throw std::invalid_argument("a gate on two qudits needs pairs");
            for (I64 i = 0; i < count; i += 2) {
                const I64 a = words[i], b = words[i + 1];
                bad |= a | (n - 1 - a) | b | (n - 1 - b) | ((a ^ b) - 1);
            }
            break;
        case CoreShape::records:
            for (I64 i = 0; i < count; ++i) bad |= (-1 - I64{words[i]}) | (words[i] + totals_.measured);
            break;
        case CoreShape::terms:
            if (count & 1) throw std::invalid_argument("a sum needs a coefficient for each record");
            for (I64 i = 0; i < count; i += 2) {
                bad |= (-1 - I64{words[i]}) | (words[i] + totals_.measured) | (I64{words[i + 1]} - 1) | (q_ - 1 - words[i + 1]);
            }
            break;
        case CoreShape::loop: throw std::invalid_argument("a loop is made with open_loop");
    }
    if (bad < 0) throw std::out_of_range("a qudit or a record isn't there, or a gate acts on one qudit twice");
}

void CircuitCore::count(const CoreKind& kind, I64 words) {
    CoreTotals now = totals_;
    const I64 n = kind.shape == CoreShape::one ? words : kind.shape == CoreShape::two ? words / 2 : 1;
    now.operations = plus(now.operations, kind.gate == kMeasureReset ? 2 * n : n);
    if (kind.gate == kCoreM || kind.gate == kCoreMX || kind.gate == kMeasureReset) now.measured = plus(now.measured, n);
    if (kind.gate >= kCoreM && kind.gate <= kCoreReset) now.records = plus(now.records, n);
    if (kind.gate == kMeasureReset) now.records = plus(now.records, 2 * n);
    if (kind.gate == kCoreDetector) now.detectors = plus(now.detectors, 1);
    if (kind.gate == kCoreObservable) now.observables = plus(now.observables, 1);
    totals_ = now;
}

void CircuitCore::append(I32 kind, const I32* words, I64 count_of) {
    const CoreKind& k = kinds_.at(static_cast<std::size_t>(kind));
    check(k, words, count_of);
    const std::size_t old = words_.size();
    if (static_cast<I64>(old) + count_of >= kMostWords) throw std::overflow_error("the circuit is too long");
    if (rows_.size() == rows_.capacity()) rows_.reserve(std::max<std::size_t>(16, 2 * rows_.size()));
    words_.insert(words_.end(), words, words + count_of);
    try {
        count(k, count_of);
    } catch (...) {
        words_.resize(old);
        throw;
    }
    rows_.push_back(static_cast<U64>(words_.size()) << kKindBits | static_cast<U64>(kind));
}

void CircuitCore::open_loop(I64 rounds) {
    if (rounds < 1) throw std::invalid_argument("a loop needs a round");
    if (open_.size() >= kMostOpen) throw std::overflow_error("there are too many loops inside each other");
    CoreKind kind;
    kind.gate = kCoreLoop;
    kind.shape = CoreShape::loop;
    const I32 k = kind_index(kind);
    if (static_cast<I64>(words_.size()) + 3 >= kMostWords) throw std::overflow_error("the circuit is too long");
    rows_.reserve(rows_.size() + 1);
    open_.push_back({static_cast<I64>(rows_.size()), rounds, totals_});
    const auto bits = static_cast<U64>(rounds);
    const I32 head[3] = {static_cast<I32>(static_cast<std::uint32_t>(bits)), static_cast<I32>(static_cast<std::uint32_t>(bits >> 32)), 0};
    try {
        words_.insert(words_.end(), head, head + 3);
    } catch (...) {
        open_.pop_back();
        throw;
    }
    rows_.push_back(static_cast<U64>(words_.size()) << kKindBits | static_cast<U64>(k));
}

void CircuitCore::close_loop() {
    if (open_.empty()) throw std::logic_error("there is no open loop");
    const Open& now = open_.back();
    const I64 body = rows() - now.row - 1;
    if (body > std::numeric_limits<I32>::max()) throw std::overflow_error("a loop is too long");
    totals_ = repeated(now.before, totals_, now.rounds);
    words_[static_cast<std::size_t>(start(now.row)) + 2] = static_cast<I32>(body);
    open_.pop_back();
}

void CircuitCore::join(const CircuitCore& other, I64 count_of) {
    if (other.q_ != q_) throw std::invalid_argument("the circuits have different dimensions");
    if (!other.open_.empty() || (this == &other && in_loop())) throw std::logic_error("a loop is open");
    if (count_of < 1 || other.rows_.empty()) return;
    const std::size_t rows = other.rows_.size(), size = other.words_.size(), old_rows = rows_.size(), old_words = words_.size();
    const CoreTotals all = other.totals_, before = totals_;
    const std::size_t opened = open_.size();
    std::vector<I32> kinds(other.kinds_.size());
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        CoreKind k = other.kinds_[i];
        if (k.tag >= 0) k.tag = tag_index(std::string(other.tags_[static_cast<std::size_t>(k.tag)]));
        kinds[i] = kind_index(k);
    }
    if (static_cast<I64>(old_words + size) + 3 >= kMostWords) throw std::overflow_error("the circuit is too long");
    try {
        rows_.reserve(old_rows + rows + 1);
        words_.reserve(old_words + size + 3);
        if (count_of > 1) open_loop(count_of);
        const std::size_t base = words_.size();
        // `other` may be this circuit, whose arrays have their room now.
        words_.insert(words_.end(), other.words_.data(), other.words_.data() + size);
        for (std::size_t r = 0; r < rows; ++r) {
            const U64 row = other.rows_[r];
            rows_.push_back(((row >> kKindBits) + base) << kKindBits | static_cast<U64>(kinds[row & ((1u << kKindBits) - 1)]));
        }
        totals_ = {plus(totals_.operations, all.operations), plus(totals_.measured, all.measured), plus(totals_.records, all.records),
                   plus(totals_.detectors, all.detectors), plus(totals_.observables, all.observables)};
        if (count_of > 1) close_loop();
    } catch (...) {
        rows_.resize(old_rows);
        words_.resize(old_words);
        open_.resize(opened);
        totals_ = before;
        throw;
    }
    widen(other.n_);
}

// --------------------------------------------------------------------------
// The runs.

namespace {

class Lister {
public:
    Lister(const CircuitCore& core, bool frames, I64 most, CoreRuns& out) : c_(core), frames_(frames), most_(most), out_(out) {}

    bool list(I64 first, I64 end) {
        std::size_t begin = out_.runs.size();       // a run of detectors stays in its round
        for (I64 row = first; row < end; ++row) {
            const CoreKind& kind = c_.kind(row);
            if (kind.shape == CoreShape::loop) {
                const I64 body = c_.body(row);
                if (!loop(row, body)) return false;
                row += body;
                begin = out_.runs.size();
                continue;
            }
            const I64 from = c_.start(row), size = c_.end(row) - from;
            const I32 gate = kind.gate;
            if (gate == kCoreDetector || gate == kCoreObservable) {
                if (!frames_) continue;
                if (out_.runs.size() > begin && out_.runs.back().gate == gate && out_.runs.back().row + out_.runs.back().count == row) {
                    ++out_.runs.back().count;
                    continue;
                }
                out_.runs.push_back({gate, c_.kind_of(row), c_.words() + from, 1, row});
                continue;
            }
            const bool noise = gate == kCoreN1 || gate == kCoreN2;
            if (gate == kCoreTick || gate == 0 || size == 0 || (frames_ ? gate <= 4 : noise)) continue;
            out_.runs.push_back({gate, c_.kind_of(row), c_.words() + from, size / core_step(kind.shape), row});
        }
        return static_cast<I64>(out_.runs.size()) <= most_;
    }

private:
    bool loop(I64 row, I64 body) {
        const std::size_t first = out_.runs.size(), inner = out_.rounds.size();
        if (!list(row + 1, row + 1 + body)) return false;
        const std::size_t size = out_.runs.size() - first, loops = out_.rounds.size() - inner;
        const I64 rounds = c_.rounds(row);
        if (size == 0) return true;
        if (rounds > (most_ - static_cast<I64>(first)) / static_cast<I64>(size)) return false;
        const auto all = static_cast<std::size_t>(rounds);
        out_.runs.resize(first + all * size);
        for (std::size_t k = 1; k < all; ++k) std::copy_n(out_.runs.begin() + static_cast<I64>(first), size, out_.runs.begin() + static_cast<I64>(first + k * size));
        if (loops == 0) {
            out_.rounds.push_back({static_cast<I64>(first), static_cast<I64>(size), static_cast<I64>(first + all * size)});
            return true;
        }
        for (std::size_t k = 1; k < all; ++k) {
            for (std::size_t i = 0; i < loops; ++i) {
                CoreRuns::Rounds r = out_.rounds[inner + i];
                r.first += static_cast<I64>(k * size);
                r.end += static_cast<I64>(k * size);
                out_.rounds.push_back(r);
            }
        }
        return true;
    }

    const CircuitCore& c_;
    bool frames_;
    I64 most_;
    CoreRuns& out_;
};

}  // namespace

bool list_runs(const CircuitCore& core, bool frames, I64 most, CoreRuns& out) {
    out.runs.clear();
    out.rounds.clear();
    return Lister(core, frames, most, out).list(0, core.rows());
}

// --------------------------------------------------------------------------
// Stim's text.

namespace {

struct Leave {};        // for the reader of sdim.stim_io

struct Name {
    std::string_view text;
    enum What : std::uint8_t { gate, noise1, noise2, measure_reset, reset_x, detector, observable, coordinates, repeat } what;
    I32 id = 0;
    CoreShape shape = CoreShape::one;
    char channel = 0;
    bool tagged = true;     // whether a tag has no meaning
};

constexpr Name kNames[] = {
    {"CX", Name::gate, 9, CoreShape::two}, {"DEPOLARIZE2", Name::noise2, kCoreN2, CoreShape::two},
    {"DETECTOR", Name::detector}, {"TICK", Name::gate, kCoreTick, CoreShape::none},
    {"H", Name::gate, 5}, {"DEPOLARIZE1", Name::noise1, kCoreN1, CoreShape::one, 'd'},
    {"X_ERROR", Name::noise1, kCoreN1, CoreShape::one, 'f'}, {"Z_ERROR", Name::noise1, kCoreN1, CoreShape::one, 'p'},
    {"M", Name::gate, kCoreM}, {"MR", Name::measure_reset, kMeasureReset}, {"R", Name::gate, kCoreReset},
    {"QUBIT_COORDS", Name::coordinates}, {"SHIFT_COORDS", Name::coordinates}, {"OBSERVABLE_INCLUDE", Name::observable},
    {"REPEAT", Name::repeat}, {"CZ", Name::gate, 11, CoreShape::two}, {"S", Name::gate, 7, CoreShape::one, 0, false},
    {"S_DAG", Name::gate, 8, CoreShape::one, 0, false}, {"X", Name::gate, 1}, {"Z", Name::gate, 3},
    {"SWAP", Name::gate, 13, CoreShape::two}, {"MX", Name::gate, kCoreMX}, {"RX", Name::reset_x},
    {"CNOT", Name::gate, 9, CoreShape::two}, {"MZ", Name::gate, kCoreM}, {"RZ", Name::gate, kCoreReset},
    {"MRZ", Name::measure_reset, kMeasureReset}, {"ZCX", Name::gate, 9, CoreShape::two}, {"ZCZ", Name::gate, 11, CoreShape::two},
};

constexpr std::size_t kSlots = 128;

constexpr std::size_t slot_of(std::string_view s) {
    std::uint32_t h = static_cast<std::uint32_t>(s.size());
    for (const char c : s) h = (h ^ static_cast<unsigned char>(c)) * 0x01000193u;
    return (h ^ h >> 15) % kSlots;
}

constexpr auto kTable = [] {
    std::array<std::int8_t, kSlots> table{};
    for (auto& t : table) t = -1;
    for (std::size_t i = 0; i < std::size(kNames); ++i) {
        std::size_t s = slot_of(kNames[i].text);
        while (table[s] >= 0) s = (s + 1) % kSlots;
        table[s] = static_cast<std::int8_t>(i);
    }
    return table;
}();

const Name& name_of(std::string_view s) {
    for (std::size_t at = slot_of(s); kTable[at] >= 0; at = (at + 1) % kSlots) {
        const Name& n = kNames[static_cast<std::size_t>(kTable[at])];
        if (n.text == s) return n;
    }
    throw Leave{};
}

class TextReader {
public:
    TextReader(std::string_view text, CircuitCore& out) : p_(text.data()), end_(p_ + text.size()), c_(out), q_(out.dimension()) {}

    void read() {
        while (true) {
            spaces();
            if (p_ == end_) break;
            if (line_end()) continue;
            if (*p_ == '}') {
                ++p_;
                finish_line();
                if (!c_.in_loop()) throw Leave{};
                close();
                continue;
            }
            instruction();
        }
        if (c_.in_loop()) throw Leave{};
        write_observables();
    }

private:
    static bool digit(char c) { return c >= '0' && c <= '9'; }

    void spaces() {
        while (p_ != end_ && (*p_ == ' ' || *p_ == '\t')) ++p_;
    }
    // Takes a comment and the end of the line, if the line ends here.
    bool line_end() {
        if (p_ == end_) return true;
        if (*p_ == '#') {
            for (; p_ != end_ && *p_ != '\n'; ++p_) {
                if (static_cast<unsigned char>(*p_) >= 0x80 || (static_cast<unsigned char>(*p_) < 0x20 && *p_ != '\t')) throw Leave{};
            }
            if (p_ == end_) return true;
        }
        if (*p_ == '\r' && p_ + 1 != end_ && p_[1] == '\n') ++p_;
        if (*p_ != '\n') return false;
        ++p_;
        return true;
    }
    void finish_line() {
        spaces();
        if (!line_end()) throw Leave{};
    }

    I64 whole(I64 most) {
        if (p_ == end_ || !digit(*p_)) throw Leave{};
        I64 v = 0;
        for (; p_ != end_ && digit(*p_); ++p_) {
            v = v * 10 + (*p_ - '0');
            if (v > most) throw Leave{};
        }
        return v;
    }

    // A plain decimal number up to 2**53 with at most 22 digits behind the point is exact with one division. Others are left.
    double number() {
        spaces();
        const bool minus = p_ != end_ && *p_ == '-';
        if (minus) ++p_;
        static constexpr double kTens[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                                           1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
        U64 digits = 0;
        int after = 0, seen = 0;
        bool point = false;
        for (; p_ != end_ && (digit(*p_) || (*p_ == '.' && !point)); ++p_) {
            if (*p_ == '.') {
                point = true;
                continue;
            }
            digits = digits * 10 + static_cast<U64>(*p_ - '0');
            ++seen;
            after += point;
            if (digits > U64{1} << 53 || after > 22) throw Leave{};
        }
        if (seen == 0) throw Leave{};
        int exponent = 0;
        if (p_ != end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            const bool down = p_ != end_ && *p_ == '-';
            if (p_ != end_ && (*p_ == '-' || *p_ == '+')) ++p_;
            exponent = static_cast<int>(whole(400));
            if (down) exponent = -exponent;
        }
        exponent -= after;
        if (exponent < -22 || exponent > 22) throw Leave{};
        const double v = exponent < 0 ? static_cast<double>(digits) / kTens[-exponent] : static_cast<double>(digits) * kTens[exponent];
        spaces();
        return minus ? -v : v;
    }

    // The numbers in parentheses, of which the first is kept.
    int arguments(double& first) {
        if (p_ == end_ || *p_ != '(') return 0;
        ++p_;
        int n = 0;
        while (true) {
            const double v = number();
            if (n++ == 0) first = v;
            if (p_ == end_) throw Leave{};
            const char c = *p_++;
            if (c == ')') return n;
            if (c != ',') throw Leave{};
        }
    }

    void qudits() {
        words_.clear();
        I64 most = -1;
        while (true) {
            if (p_ == end_ || (*p_ != ' ' && *p_ != '\t')) break;
            spaces();
            if (p_ == end_ || !digit(*p_)) break;
            I64 v = *p_++ - '0';
            while (p_ != end_ && digit(*p_)) {
                v = v * 10 + (*p_++ - '0');
                if (v > 16777215) throw Leave{};
            }
            words_.push_back(static_cast<I32>(v));
            most = std::max(most, v);
        }
        if (!line_end()) throw Leave{};     // an inverted target, a record or a product
        c_.widen(most + 1);
    }

    // The lookbacks rec[-k] of the line, positive.
    void lookbacks() {
        words_.clear();
        while (true) {
            spaces();
            if (line_end()) return;
            if (end_ - p_ < 7 || std::memcmp(p_, "rec[-", 5) != 0) throw Leave{};
            p_ += 5;
            const I64 k = whole(std::numeric_limits<I32>::max());
            if (k < 1 || k > c_.measured() || p_ == end_ || *p_ != ']') throw Leave{};
            ++p_;
            words_.push_back(static_cast<I32>(-k));
        }
    }

    I32 kind(I32 gate, CoreShape shape, I32 tag, char channel = 0, double p = 0.0) {
        CoreKind k;
        k.gate = gate;
        k.shape = shape;
        k.channel = channel;
        k.p = p;
        k.tag = tag;
        return c_.kind_index(k);
    }

    // The sum of the words, which are lookbacks in any order with repeats, as a row.
    void sum(I32 gate, I32 tag) {
        const std::size_t n = words_.size();
        if (n > 1 && !std::is_sorted(words_.begin(), words_.end())) std::sort(words_.begin(), words_.end());
        bool twice = false;
        for (std::size_t i = 1; i < n; ++i) twice |= words_[i] == words_[i - 1];
        if (!twice) return c_.append(kind(gate, CoreShape::records, tag), words_.data(), static_cast<I64>(n));
        std::vector<I32> pairs;
        for (std::size_t i = 0; i < n;) {
            std::size_t j = i;
            while (j < n && words_[j] == words_[i]) ++j;
            const I64 factor = static_cast<I64>(j - i) % q_;
            if (factor) pairs.insert(pairs.end(), {words_[i], static_cast<I32>(factor)});
            i = j;
        }
        c_.append(kind(gate, CoreShape::terms, tag), pairs.data(), static_cast<I64>(pairs.size()));
    }

    void close() {
        c_.close_loop();
        if (c_.totals().operations > kMostOperations) throw Leave{};
    }

    void instruction() {
        const char* const from = p_;
        while (p_ != end_ && ((*p_ >= 'A' && *p_ <= 'Z') || *p_ == '_' || digit(*p_))) ++p_;
        if (p_ == from) throw Leave{};
        const Name& name = name_of({from, static_cast<std::size_t>(p_ - from)});
        I32 tag = -1;
        if (p_ != end_ && *p_ == '[') {
            const char* const first = ++p_;
            while (p_ != end_ && *p_ != ']') {
                const auto c = static_cast<unsigned char>(*p_++);
                if (c < 0x20 || c >= 0x80 || c == '\\' || c == '[') throw Leave{};
            }
            if (p_ == end_ || !name.tagged || name.what == Name::repeat) throw Leave{};
            tag = c_.tag_index({first, static_cast<std::size_t>(p_ - first)});
            ++p_;
        }
        if (name.what == Name::repeat) {
            spaces();
            const I64 rounds = whole(I64{1} << 60);
            spaces();
            if (rounds == 0 || p_ == end_ || *p_ != '{') throw Leave{};
            ++p_;
            finish_line();
            return c_.open_loop(rounds);
        }
        double value = 0.0;
        const int values = arguments(value);
        const bool noise = name.what == Name::noise1 || name.what == Name::noise2;
        if (values != (noise || name.what == Name::observable ? 1 : 0) && name.what != Name::coordinates && name.what != Name::detector) {
            throw Leave{};
        }
        switch (name.what) {
            case Name::coordinates:
                return qudits();
            case Name::detector:
                lookbacks();
                return sum(kCoreDetector, tag);
            case Name::observable: {
                if (c_.in_loop() || !(value >= 0 && value < kMostObservables) || value != static_cast<double>(static_cast<int>(value))) {
                    throw Leave{};
                }
                lookbacks();
                const auto k = static_cast<std::size_t>(value);
                if (observables_.size() <= k) observables_.resize(k + 1);
                for (const I32 back : words_) observables_[k].push_back(c_.measured() + back);
                return;
            }
            default: break;
        }
        if (name.shape == CoreShape::none) {
            finish_line();
            return c_.append(kind(name.id, name.shape, tag), nullptr, 0);
        }
        qudits();
        if (noise) {
            const auto q = static_cast<double>(q_);
            const double most = name.what == Name::noise2 ? 1.0 - 1.0 / (q * q * q * q) : name.channel == 'd' ? 1.0 - 1.0 / (q * q) : 1.0 - 1.0 / q;
            if (!(value >= 0.0 && value <= most)) throw Leave{};
        }
        if (words_.empty()) return;
        if (name.what == Name::reset_x) {       // each RESET with its H, in the order of the other reader
            const I32 reset = kind(kCoreReset, CoreShape::one, tag), h = kind(5, CoreShape::one, tag);
            for (const I32 a : words_) {
                c_.append(reset, &a, 1);
                c_.append(h, &a, 1);
            }
            return;
        }
        c_.append(kind(name.id, name.shape, tag, name.channel, value), words_.data(), static_cast<I64>(words_.size()));
    }

    // Each observable as the sum of all its lines, at the end of the circuit.
    void write_observables() {
        for (const std::vector<I64>& records : observables_) {
            words_.clear();
            for (const I64 r : records) {
                const I64 back = r - c_.measured();
                if (back < std::numeric_limits<I32>::min()) throw Leave{};
                words_.push_back(static_cast<I32>(back));
            }
            sum(kCoreObservable, -1);
        }
    }

    static constexpr I64 kMostOperations = 100000000;
    static constexpr double kMostObservables = 4096;
    const char *p_, *end_;
    CircuitCore& c_;
    I64 q_;
    std::vector<I32> words_;
    std::vector<std::vector<I64>> observables_;     // records from the start
};

}  // namespace

std::shared_ptr<CircuitCore> read_core(std::string_view text, I64 q) {
    auto core = std::make_shared<CircuitCore>(0, q);
    try {
        TextReader(text, *core).read();
    } catch (const Leave&) {
        return nullptr;
    } catch (const std::logic_error&) {     // a pair that isn't one, or a qudit twice in it
        return nullptr;
    } catch (const std::overflow_error&) {
        return nullptr;
    }
    return core;
}

}  // namespace sdim_native
