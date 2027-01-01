// The circuit object (circuit_core.hpp): appending, joining, loops, the list of runs and the reader of Stim's text.
#include "circuit_core.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <iterator>
#include <limits>
#include <unordered_set>
#include <utility>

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
    add(static_cast<U64>(static_cast<std::uint32_t>(k.slot)) << 32 | (static_cast<std::uint32_t>(k.head) << 1 | (k.own ? 1u : 0u)));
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
    if (kinds_.size() >= std::size_t{1} << kKindBits) throw std::overflow_error("the circuit has too many kinds of gates");
    same.reserve(same.size() + 1);
    kinds_.push_back(kind);
    same.push_back(static_cast<I32>(kinds_.size() - 1));
    return same.back();
}

I32 CircuitCore::tag_index(std::string_view tag) {
    if (tag.empty()) return -1;
    constexpr std::size_t kFewTags = 16;
    if (tags_.size() <= kFewTags) {
        for (std::size_t i = 0; i < tags_.size(); ++i) {
            if (tags_[i] == tag) return static_cast<I32>(i);
        }
        tags_.emplace_back(tag);
        return static_cast<I32>(tags_.size() - 1);
    }
    for (std::size_t i = known_tags_.size(); i < tags_.size(); ++i) known_tags_.emplace(tags_[i], static_cast<I32>(i));
    const auto [at, made] = known_tags_.try_emplace(std::string(tag), static_cast<I32>(tags_.size()));
    if (made) {
        try {
            tags_.emplace_back(tag);
        } catch (...) {
            known_tags_.erase(at);
            throw;
        }
    }
    return at->second;
}

// Whether an engine finds the words that it reads for the gate.
static bool fits(const CoreKind& k) {
    const I32 g = k.gate;
    switch (k.shape) {
        case CoreShape::none: return g == kCoreTick || g == kCoreDetector || g == kCoreObservable;
        case CoreShape::one: return (g >= 0 && g <= 8) || (g >= kCoreM && g <= kCoreN1) || g == kCoreMul || g == 23 || g == 24 || g == kMeasureReset;
        case CoreShape::two: return (g >= kCoreCnot && g <= kCoreSwap) || g == kCoreN2 || g == 25 || g == 26 || g == 28;
        case CoreShape::records:
        case CoreShape::terms: return g == kCoreDetector || g == kCoreObservable;
        case CoreShape::three: return g == 27;
        case CoreShape::product: return g >= kCoreTPP && g <= kCoreSPPInv;
        case CoreShape::feedback: return g == kCoreFeedback;
        case CoreShape::qudits: return g == kCoreOutput;
        case CoreShape::decision: return g == kCoreDecision;
        case CoreShape::loop: return true;      // check() refuses it
    }
    return false;
}
static bool channel_fits(const CoreKind& k) {
    const auto is = [&](std::string_view letters) { return k.channel && letters.find(k.channel) != letters.npos; };
    if (k.gate == kCoreN1 || k.gate == kCoreN2) return (is("t") || (k.gate == kCoreN1 ? is("fpd") : !k.channel)) && k.p >= 0.0 && k.p <= 1.0;
    return k.gate == kCoreFeedback ? is("XYZxz") : !k.channel;
}

void CircuitCore::check(const CoreKind& kind, const I32* words, I64 count) const {
    if (!fits(kind)) throw std::invalid_argument("the gate has other operands");
    if (!channel_fits(kind)) throw std::invalid_argument("the gate has no such channel or probability");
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
        case CoreShape::three:
            if (count % 3) throw std::invalid_argument("a gate on three qudits needs three");
            for (I64 i = 0; i < count; i += 3) {
                const I64 a = words[i], b = words[i + 1], c = words[i + 2];
                bad |= a | (n - 1 - a) | b | (n - 1 - b) | c | (n - 1 - c) | ((a ^ b) - 1) | ((a ^ c) - 1) | ((b ^ c) - 1);
            }
            break;
        case CoreShape::product: {
            if (count < 4 || count % 3 != 1) throw std::invalid_argument("a Pauli product needs its sign and three numbers for each factor");
            bad |= I64{words[0]} | (1 - words[0]) | (q_ == 2 ? 0 : -I64{words[0]});
            std::vector<I32> seen;
            for (I64 i = 1; i < count; i += 3) {
                const I64 a = words[i], x = words[i + 1], z = words[i + 2];
                bad |= a | (n - 1 - a) | x | (q_ - 1 - x) | z | (q_ - 1 - z) | ((x | z) - 1);
                seen.push_back(words[i]);
            }
            std::sort(seen.begin(), seen.end());
            if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) bad = -1;
            break;
        }
        case CoreShape::feedback:
            if (count & 1) throw std::invalid_argument("feedback needs a record for each qudit");
            for (I64 i = 0; i < count; i += 2) bad |= (I64{words[i]} + totals_.measured) | I64{words[i + 1]} | (n - 1 - words[i + 1]);
            break;
        case CoreShape::decision:
            if (count != 2) throw std::invalid_argument("a decision has an index and a record");
            bad |= I64{words[0]} | (I64{words[1]} + totals_.measured);
            break;
        case CoreShape::qudits: {
            for (I64 i = 0; i < count; ++i) bad |= I64{words[i]} | (n - 1 - words[i]);
            std::vector<I32> seen(words, words + count);
            std::sort(seen.begin(), seen.end());
            if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) bad = -1;
            break;
        }
    }
    if (bad < 0) throw std::out_of_range("a qudit or a record isn't there, or a gate acts on one qudit twice");
}

void CircuitCore::count(const CoreKind& kind, I64 words) {
    CoreTotals now = totals_;
    const bool many = kind.shape == CoreShape::one || kind.shape == CoreShape::two || kind.shape == CoreShape::three ||
                      kind.shape == CoreShape::feedback;
    const I64 n = many ? words / core_step(kind.shape) : 1;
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

void CircuitCore::open_loop(I64 rounds, bool own) {
    if (rounds < 1) throw std::invalid_argument("a loop needs a round");
    if (open_.size() >= kMostOpen) throw std::overflow_error("there are too many loops inside each other");
    CoreKind kind;
    kind.gate = kCoreLoop;
    kind.shape = CoreShape::loop;
    kind.own = own;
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

void CircuitCore::join(const CircuitCore& other, I64 first, I64 last, I64 count_of, I32 slots, bool heads) {
    if (other.q_ != q_) throw std::invalid_argument("the circuits have different dimensions");
    if (!other.open_.empty() || (this == &other && in_loop())) throw std::logic_error("a loop is open");
    if (first < 0 || first > last || last > other.rows() || slots < 0) throw std::out_of_range("the rows aren't there");
    if (count_of < 0) throw std::invalid_argument("a circuit can't be there fewer than 0 times");
    if (count_of == 0) return;
    rewritten_ = rewritten_ || other.rewritten_;
    if (first == last) return widen(other.n_);
    const bool all = first == 0 && last == other.rows();
    const I64 from = other.start(first), size = other.end(last - 1) - from;
    const auto rows = static_cast<std::size_t>(last - first);
    const std::size_t old_rows = rows_.size(), old_words = words_.size(), opened = open_.size();
    const CoreTotals of_other = other.totals_, before = totals_;
    if (static_cast<I64>(old_words) + size + 3 >= kMostWords) throw std::overflow_error("the circuit is too long");
    std::vector<I32> kinds(other.kinds_.size(), -1);
    const auto kind_here = [&](std::size_t i) {
        CoreKind k = other.kinds_[i];
        if (k.tag >= 0) k.tag = tag_index(std::string(other.tags_[static_cast<std::size_t>(k.tag)]));
        if (k.slot >= 0) {
            if (k.slot > std::numeric_limits<I32>::max() - slots) throw std::overflow_error("the circuit has too many parameters");
            k.slot += slots;
        }
        if (!heads) k.head = -1;
        return kind_index(k);
    };
    try {
        rows_.reserve(old_rows + rows + 1);
        words_.reserve(old_words + static_cast<std::size_t>(size) + 3);
        if (count_of > 1) open_loop(count_of);
        const auto base = static_cast<I64>(words_.size()) - from;
        // `other` may be this circuit, whose arrays have their room now.
        words_.resize(words_.size() + static_cast<std::size_t>(size));
        std::copy_n(other.words_.data() + from, size, words_.data() + base + from);
        for (std::size_t r = 0; r < rows; ++r) {
            const U64 row = other.rows_[static_cast<std::size_t>(first) + r];
            I32& kind = kinds[row & ((1u << kKindBits) - 1)];
            if (kind < 0) kind = kind_here(static_cast<std::size_t>(row & ((1u << kKindBits) - 1)));
            rows_.push_back(static_cast<U64>(static_cast<I64>(row >> kKindBits) + base) << kKindBits | static_cast<U64>(kind));
        }
        if (all) {
            totals_ = {plus(totals_.operations, of_other.operations), plus(totals_.measured, of_other.measured),
                       plus(totals_.records, of_other.records), plus(totals_.detectors, of_other.detectors),
                       plus(totals_.observables, of_other.observables)};
        } else {
            count_rows(static_cast<I64>(rows_.size() - rows), static_cast<I64>(rows_.size()));
        }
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

void CircuitCore::move_last(I32 from, I32 to) {
    if (I64{from} != n_ - 1 || to < 0 || to > from) throw std::invalid_argument("this isn't the last qudit");
    for (I64 row = 0; row < rows(); ++row) {
        const CoreShape shape = kind(row).shape;
        if (shape == CoreShape::one || shape == CoreShape::two) {
            std::replace(words_.begin() + start(row), words_.begin() + end(row), from, to);
        }
    }
    n_ = I64{to} + 1;
}

// Adds the rows first .. last - 1 to the totals.
void CircuitCore::count_rows(I64 first, I64 last) {
    struct Visit {
        CircuitCore& c;
        std::vector<CoreTotals> before;
        void open(I64) { before.push_back(c.totals_); }
        void close(I64 loop) {
            c.totals_ = repeated(before.back(), c.totals_, c.rounds(loop));
            before.pop_back();
        }
        void call(I64 row) { c.count(c.kind(row), c.end(row) - c.start(row)); }
    };
    walk_stored(*this, first, last, Visit{*this, {}});
}

// --------------------------------------------------------------------------
// The runs.

namespace {

class Lister {
public:
    Lister(const CircuitCore& core, CoreList what, I64 most, CoreRuns& out, bool folded, I64 written)
        : c_(core), frames_(what == CoreList::frames), noise_(what != CoreList::gates),
          paulis_(what == CoreList::gates || what == CoreList::all), most_(most), out_(out), folded_(folded), written_(written) {}

    bool list(I64 first, I64 end) {
        std::size_t begin = out_.runs.size();       // a run stays in its round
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
                if (kind.shape == CoreShape::none) return false;
                if (gate == kCoreObservable && kind.factor && (repeats_ || !numbers_.insert(kind.factor).second)) return false;
                if (out_.runs.size() > begin && out_.runs.back().gate == gate && out_.runs.back().row + out_.runs.back().count == row) {
                    ++out_.runs.back().count;
                    continue;
                }
                out_.runs.push_back({gate, c_.kind_of(row), c_.words() + from, 1, row});
                continue;
            }
            const bool noise = gate == kCoreN1 || gate == kCoreN2;
            if (gate == kCoreOutput || gate == kCoreDecision) continue;     // annotations
            if (size && gate > kCoreMul && gate != kMeasureReset) return false;
            if (gate == kCoreTick || gate == 0 || size == 0 || (noise && !noise_) || (gate <= 4 && !paulis_)) continue;
            const I64 step = core_step(kind.shape), count = size / step;
            const I32* at = c_.words() + from;
            if (out_.runs.size() > begin) {     // add_gate makes a row for each operation
                CoreRun& last = out_.runs.back();
                if (last.kind == c_.kind_of(row) && last.at + step * last.count == at) {
                    last.count += count;
                    continue;
                }
            }
            out_.runs.push_back({gate, c_.kind_of(row), at, count, row});
        }
        return static_cast<I64>(out_.runs.size()) + more_ <= most_;
    }

private:
    bool loop(I64 row, I64 body) {
        const bool repeats = std::exchange(repeats_, repeats_ || c_.rounds(row) > 1);
        const bool listed = folded_ ? fold(row, body) : unroll(row, body);
        repeats_ = repeats;
        return listed;
    }

    bool unroll(I64 row, I64 body) {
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

    bool fold(I64 row, I64 body) {
        const std::size_t first = out_.runs.size();
        const I64 before = more_, rounds = c_.rounds(row);
        out_.runs.push_back({kRunLoop, 0, nullptr, rounds, 0});
        if (!list(row + 1, row + 1 + body)) return false;
        const I64 size = static_cast<I64>(out_.runs.size() - first) - 1, all = size + more_ - before;
        if (size == 0) {
            out_.runs.pop_back();
            return true;
        }
        if (rounds > most_ / all) return false;
        if (size == all && rounds <= written_ / size && short_loop(first, rounds)) return true;
        more_ += all * (rounds - 1);
        out_.runs[first].row = size;
        return true;
    }

    // Writes out the rounds of the loop at run `first`, whose body is the rest of the list, if that has no loop and few operations.
    bool short_loop(std::size_t first, I64 rounds) {
        // A shot can leave out measurements that repeat, but only in a loop, so each counts as seven. After an odd number of H on a
        // qubit its outcome is mostly random, and then no round is left out.
        I64 operations = 0, measured = 0;
        bool random = false;
        open_.clear();
        for (std::size_t i = first + 1; i < out_.runs.size(); ++i) {
            const CoreRun& run = out_.runs[i];
            operations += run.count;
            if (run.gate == kRunLoop || operations > written_ / rounds) return false;
            const bool measures = (run.gate >= kCoreM && run.gate <= kCoreReset) || run.gate == kMeasureReset;
            if (measures) measured += run.count;
            if (!measures && run.gate != 5 && run.gate != 6) continue;          // H and its inverse
            for (I64 k = 0; k < run.count; ++k) {
                const auto at = std::find(open_.begin(), open_.end(), run.at[k]);
                if (at != open_.end()) {
                    random |= measures;
                    open_.erase(at);
                } else if (!measures) {
                    open_.push_back(run.at[k]);
                }
            }
        }
        if (!random && operations + 6 * measured > written_ / rounds) return false;
        out_.runs.erase(out_.runs.begin() + static_cast<I64>(first));
        const std::size_t size = out_.runs.size() - first, all = static_cast<std::size_t>(rounds) * size;
        if (out_.rounds.empty()) out_.rounds.push_back({static_cast<I64>(first), static_cast<I64>(size), static_cast<I64>(first + all)});      // says that there was one
        out_.runs.resize(first + all);
        for (std::size_t k = size; k < all; ++k) out_.runs[first + k] = out_.runs[first + k - size];
        return true;
    }

    const CircuitCore& c_;
    bool frames_, noise_, paulis_;
    bool repeats_ = false;                      // inside a loop of several rounds
    std::vector<std::int32_t> open_;            // of short_loop()
    std::unordered_set<std::uint32_t> numbers_; // of the observables so far
    I64 most_;
    CoreRuns& out_;
    bool folded_;
    I64 written_;
    I64 more_ = 0;      // the runs of the rounds that are not in the list
};

}  // namespace

bool list_runs(const CircuitCore& core, CoreList what, I64 most, CoreRuns& out, bool folded, I64 written) {
    out.runs.clear();
    out.rounds.clear();
    return Lister(core, what, most, out, folded, written).list(0, core.rows());
}

// --------------------------------------------------------------------------
// Stim's text.

namespace {

struct Leave {};        // for the reader of sdim.stim_io

struct Name {
    std::string_view text;
    enum What : std::uint8_t { gate, noise1, noise2, measure_reset, word, detector, observable, coordinates, shift, repeat, product, output, decision, measure_product, nothing } what;
    std::int16_t id = 0;
    CoreShape shape = CoreShape::one;
    char channel = 0;
    bool tagged = true;     // whether a tag has no meaning
    char record = 0;        // the Pauli that a record in place of the first qubit controls
    bool every_q = false;   // whether a word has a meaning at q > 2
    std::array<std::uint8_t, 7> steps{};        // of a word, up to the first 0
};
static_assert(sizeof(Name) == 32);

// A word is a gate of Stim as gates of sdim, the ones of `ONE_QUBIT`, `TWO_QUBIT` and `_Reader` in sdim.stim_io. A step is a gate
// plus its place, the second qubit of a pair, both, or both the other way round. Without one it is on the first.
constexpr int X = 1, Z = 3, H = 5, P = 7, PInv = 8, CX = kCoreCnot, CZ = 11, SWAP = kCoreSwap;
constexpr int kSecond = 64, kPair = 128, kBack = 192;

constexpr Name one(std::string_view text, std::array<std::uint8_t, 7> steps, bool every_q = false) {
    return {text, Name::word, 0, CoreShape::one, 0, true, 0, every_q, steps};
}
constexpr Name two(std::string_view text, std::array<std::uint8_t, 7> steps, char record = 0) {
    return {text, Name::word, 0, CoreShape::two, 0, true, record, false, steps};
}

constexpr Name kNames[] = {
    {"CX", Name::gate, CX, CoreShape::two, 0, true, 'X'}, {"DEPOLARIZE2", Name::noise2, kCoreN2, CoreShape::two},
    {"DETECTOR", Name::detector}, {"TICK", Name::gate, kCoreTick, CoreShape::none},
    {"H", Name::gate, 5}, {"DEPOLARIZE1", Name::noise1, kCoreN1, CoreShape::one, 'd'},
    {"X_ERROR", Name::noise1, kCoreN1, CoreShape::one, 'f'}, {"Z_ERROR", Name::noise1, kCoreN1, CoreShape::one, 'p'},
    {"M", Name::gate, kCoreM}, {"MR", Name::measure_reset, kMeasureReset}, {"R", Name::gate, kCoreReset},
    {"QUBIT_COORDS", Name::coordinates}, {"SHIFT_COORDS", Name::shift}, {"OBSERVABLE_INCLUDE", Name::observable},
    {"REPEAT", Name::repeat}, {"CZ", Name::gate, CZ, CoreShape::two, 0, true, 'Z'}, {"S", Name::gate, 7, CoreShape::one, 0, false},
    {"S_DAG", Name::gate, 8, CoreShape::one, 0, false}, {"X", Name::gate, 1}, {"Z", Name::gate, 3},
    {"SWAP", Name::gate, 13, CoreShape::two}, {"MX", Name::gate, kCoreMX}, one("RX", {kCoreReset, H}, true),
    {"CNOT", Name::gate, CX, CoreShape::two, 0, true, 'X'}, {"MZ", Name::gate, kCoreM}, {"RZ", Name::gate, kCoreReset},
    {"MRZ", Name::measure_reset, kMeasureReset}, {"ZCX", Name::gate, CX, CoreShape::two, 0, true, 'X'}, {"ZCZ", Name::gate, CZ, CoreShape::two, 0, true, 'Z'},
    {"T", Name::gate, kCoreT}, {"T_DAG", Name::gate, kCoreTInv}, {"T_INV", Name::gate, kCoreTInv}, {"CS", Name::gate, kCoreCS, CoreShape::two},
    {"CS_DAG", Name::gate, kCoreCSInv, CoreShape::two}, {"CS_INV", Name::gate, kCoreCSInv, CoreShape::two},
    {"CH", Name::gate, kCoreCH, CoreShape::two}, {"CCZ", Name::gate, kCoreCCZ, CoreShape::three},
    {"TPP", Name::product, kCoreTPP, CoreShape::product, 0, false}, {"TPP_DAG", Name::product, kCoreTPPInv, CoreShape::product, 0, false},
    {"TPP_INV", Name::product, kCoreTPPInv, CoreShape::product, 0, false}, {"SPP", Name::product, kCoreSPP, CoreShape::product, 0, false},
    {"SPP_DAG", Name::product, kCoreSPPInv, CoreShape::product, 0, false}, {"SPP_INV", Name::product, kCoreSPPInv, CoreShape::product, 0, false},
    {"I", Name::nothing, 0, CoreShape::none, 0, false}, {"OUTPUT_QUBITS", Name::output}, {"DECISION", Name::decision},
    {"MPP", Name::measure_product}, {"Y_ERROR", Name::noise1, kCoreN1, CoreShape::one, 'y'},
    one("Y", {X, Z}), one("H_XY", {PInv, X}), one("H_YZ", {PInv, H, P}), one("H_NXY", {P, X}),
    one("H_NXZ", {H, X, Z}), one("H_NYZ", {P, H, PInv}), {"H_XZ", Name::gate, H},
    one("SQRT_X", {H, P, H}), one("SQRT_X_DAG", {H, PInv, H}), one("SQRT_Y", {H, X}), one("SQRT_Y_DAG", {H, Z}),
    {"SQRT_Z", Name::gate, P, CoreShape::one, 0, false}, {"SQRT_Z_DAG", Name::gate, PInv, CoreShape::one, 0, false},
    one("C_XYZ", {PInv, H}), one("C_ZYX", {H, P}), one("C_NXYZ", {PInv, H, Z}), one("C_XNYZ", {P, H}),
    one("C_XYNZ", {P, H, Z}), one("C_NZYX", {H, P, X}), one("C_ZNYX", {H, PInv}), one("C_ZYNX", {H, PInv, X}),
    one("MY", {PInv, kCoreMX, P}), one("RY", {kCoreReset, H, P}), one("MRY", {PInv, kCoreMX, P, kCoreReset, H, P}),
    one("MRX", {kCoreMX, kCoreReset, H}, true),
    two("CY", {P, CZ | kPair, CX | kPair}, 'Y'), two("ZCY", {P, CZ | kPair, CX | kPair}, 'Y'),
    two("XCX", {H, CX | kPair, H}), two("XCY", {H, P, CZ | kPair, CX | kPair, H}), two("XCZ", {CX | kBack}),
    two("YCX", {PInv, H, CX | kPair, H, P}), two("YCY", {H, P, H, CX | kPair, H, CX | kBack, P}),
    two("YCZ", {PInv, CX | kBack, P}), two("ISWAP", {P, P | kSecond, CZ | kPair, SWAP | kPair}),
    two("ISWAP_DAG", {PInv, PInv | kSecond, CZ | kPair, SWAP | kPair}),
    two("SQRT_XX", {PInv, CX | kPair, H, PInv, CX | kPair}), two("SQRT_XX_DAG", {P, CX | kPair, H, P, CX | kPair}),
    two("SQRT_YY", {P, CX | kBack, Z, H | kSecond, CX | kBack, P}),
    two("SQRT_YY_DAG", {P, Z | kSecond, CX | kBack, H | kSecond, CX | kBack, PInv}),
    two("SQRT_ZZ", {P, P | kSecond, CZ | kPair}), two("SQRT_ZZ_DAG", {PInv, PInv | kSecond, CZ | kPair}),
    two("CXSWAP", {CX | kPair, SWAP | kPair}), two("SWAPCX", {CX | kPair, CX | kBack}),
    two("CZSWAP", {CZ | kPair, SWAP | kPair}), two("SWAPCZ", {CZ | kPair, SWAP | kPair}), two("II", {}),
};

constexpr std::size_t kSlots = 256;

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

// From Y on the names of the table are gates that sdim writes as others.
constexpr std::size_t kRewritten = [] {
    std::size_t i = 0;
    while (kNames[i].text != "Y") ++i;
    return i;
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
    TextReader(std::string_view text, CircuitCore& out, I64 most)
        : p_(text.data()), end_(p_ + text.size()), c_(out), q_(out.dimension()), most_(most) {}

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
            ++lines_.back().lines;
            instruction();
        }
        if (c_.in_loop()) throw Leave{};
        write_observables();
        if (ancilla_uses() != 0) c_.move_last(kAncilla, static_cast<I32>(n_));
        c_.widen(1);
    }
    I64 ancilla_uses() const { return lines_.back().uses; }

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
                const unsigned char c = static_cast<unsigned char>(*p_);
                if (c >= 0x20 && c < 0x80) continue;
                if (c < 0x20 && c != '\t') throw Leave{};
                // str.splitlines ends a line at U+0085, U+2028 and U+2029.
                if (c == 0xc2 && end_ - p_ > 1 && static_cast<unsigned char>(p_[1]) == 0x85) throw Leave{};
                if (c == 0xe2 && end_ - p_ > 2 && static_cast<unsigned char>(p_[1]) == 0x80 &&
                    (static_cast<unsigned char>(p_[2]) & 0xfe) == 0xa8) {
                    throw Leave{};
                }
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

    // Every limit here leaves room for one more digit in uint64_t.
    // Test the new value itself, including on very long strings of zeros.
    template <U64 Limit>
    I64 whole() {
        static_assert(Limit <= (std::numeric_limits<U64>::max() - 9) / 10);
        if (p_ == end_ || !digit(*p_)) throw Leave{};
        U64 v = 0;
        do {
            v = v * 10 + static_cast<U64>(*p_++ - '0');
            if (v > Limit) throw Leave{};
        } while (p_ != end_ && digit(*p_));
        return static_cast<I64>(v);
    }

    // A plain decimal number up to 2**53 with at most 22 digits behind the point is exact with one division. Others are left.
    double number() {
        spaces();
        // Small, unsigned coordinates terminated by a comma or the
        // closing parenthesis need no exponent or decimal point logic.
        if (end_ - p_ >= 2 && digit(p_[0])) {
            if (p_[1] == ',' || p_[1] == ')') return *p_++ - '0';
            if (end_ - p_ >= 3 && digit(p_[1]) && (p_[2] == ',' || p_[2] == ')')) {
                const int v = (p_[0] - '0') * 10 + (p_[1] - '0');
                p_ += 2;
                return v;
            }
        }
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
            exponent = static_cast<int>(whole<400>());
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
        see(most);
    }
    void see(I64 qudit) {
        if (qudit < n_) return;
        n_ = qudit + 1;
        c_.widen(n_);
    }

    // A record rec[-k].
    I32 lookback() {
        if (!record_next()) throw Leave{};
        p_ += 5;
        const I64 k = whole<std::numeric_limits<I32>::max()>();
        if (k < 1 || k > c_.measured() || p_ == end_ || *p_ != ']') throw Leave{};
        ++p_;
        return static_cast<I32>(-k);
    }
    bool record_next() const { return end_ - p_ >= 7 && std::memcmp(p_, "rec[-", 5) == 0; }

    // The lookbacks of the line.
    void lookbacks() {
        words_.clear();
        while (true) {
            spaces();
            if (line_end()) return;
            words_.push_back(lookback());
            if (p_ != end_ && *p_ != ' ' && *p_ != '\t' && *p_ != '#' && *p_ != '\r' && *p_ != '\n') throw Leave{};
        }
    }

    I32 qudit() {
        const I64 v = whole<16777215>();
        see(v);
        return static_cast<I32>(v);
    }

    // Pairs of a record and a qudit, for a CZ in either order. Lines with two qudits in a pair are left.
    void records_and_qudits(I32 tag, char pauli) {
        words_.clear();
        while (true) {
            spaces();
            if (line_end()) break;
            const bool behind = pauli == 'Z' && !record_next();
            const I32 first = behind ? qudit() : lookback();
            if (p_ == end_ || (*p_ != ' ' && *p_ != '\t')) throw Leave{};
            spaces();
            const I32 second = behind ? lookback() : qudit();
            words_.push_back(behind ? second : first);
            words_.push_back(behind ? first : second);
            if (p_ != end_ && *p_ != ' ' && *p_ != '\t' && *p_ != '#' && *p_ != '\r' && *p_ != '\n') throw Leave{};
        }
        if (pauli == 'Y' && q_ != 2) throw Leave{};
        if (!words_.empty()) c_.append(kind(kCoreFeedback, CoreShape::feedback, tag, pauli), words_.data(), static_cast<I64>(words_.size()));
    }

    // The Pauli products of the line, such as X0*!Y1, for q = 2. A product has its sign and (qudit, x, z) for each factor, and `ends_`
    // where it ends in `factors_`.
    void read_products() {
        if (q_ != 2) throw Leave{};
        std::vector<I32>& all = factors_;
        all.clear();
        ends_.clear();
        while (true) {
            spaces();
            if (line_end()) break;
            const std::size_t sign = all.size();
            all.push_back(0);
            while (true) {
                if (p_ != end_ && *p_ == '!') {
                    all[sign] ^= 1;
                    ++p_;
                }
                const char letter = p_ == end_ ? '\0' : *p_++;
                if (letter != 'X' && letter != 'Y' && letter != 'Z') throw Leave{};
                const I32 at = qudit();
                all.insert(all.end(), {at, letter != 'Z', letter != 'X'});
                const char* const factor = p_;
                spaces();
                if (p_ == end_ || *p_ != '*') {
                    p_ = factor;
                    break;
                }
                ++p_;
                spaces();
            }
            if (p_ != end_ && *p_ != ' ' && *p_ != '\t' && *p_ != '#' && *p_ != '\r' && *p_ != '\n') throw Leave{};
            ends_.push_back(all.size());
        }
    }

    // Each product as one gate.
    void products(I32 gate, I32 tag) {
        read_products();
        std::size_t from = 0;
        for (const std::size_t to : ends_) {
            c_.append(kind(gate, CoreShape::product, tag), factors_.data() + from, static_cast<I64>(to - from));
            from = to;
        }
    }

    // Measurements through the ancilla, with the same gates as in sdim.stim_io: RESET, the factors, the sign, a flip with probability p, M.
    // The number of qudits is known at the end of the text. Until then the ancilla is qudit kAncilla, which no text can name.
    class Through {
    public:
        Through(TextReader& reader, I32 tag, double p) : r_(reader), tag_(tag), p_(p) {
            std::fill(std::begin(kinds_), std::end(kinds_), -1);
            r_.c_.widen(I64{kAncilla} + 1);
        }
        // The Pauli X^x Z^z on qudit a.
        void factor(I32 a, bool x, bool z) {
            const bool y = x && z;
            if (y) gate(kPhaseInv, a);
            if (x) gate(y || r_.q_ == 2 ? kHadamard : kHadamardInv, a);
            const I32 pair[2] = {a, kAncilla};
            r_.c_.append(index(kCoreCnot, CoreShape::two), pair, 2);
            ++uses_;
            if (x) gate(kHadamard, a);
            if (y) gate(kPhase, a);
        }
        void start() { own(kCoreReset); }
        void finish(bool negated) {
            if (negated) own(kPauliX);
            if (p_ != 0.0) {
                if (noise_ < 0) noise_ = r_.kind(kCoreN1, CoreShape::one, tag_, 'f', p_);
                r_.c_.append(noise_, &kAncilla, 1);
                ++uses_;
            }
            own(kCoreM);
            r_.lines_.back().uses = plus(r_.lines_.back().uses, uses_);
            uses_ = 0;
        }

    private:
        static constexpr I32 kPauliX = 1, kHadamard = 5, kHadamardInv = 6, kPhase = 7, kPhaseInv = 8;
        I32 index(I32 id, CoreShape shape) {
            I32& known = kinds_[id];
            if (known < 0) known = r_.kind(id, shape, tag_);
            return known;
        }
        void gate(I32 id, I32 a) { r_.c_.append(index(id, CoreShape::one), &a, 1); }
        void own(I32 id) {
            gate(id, kAncilla);
            ++uses_;
        }
        TextReader& r_;
        I32 tag_;
        double p_;
        I32 kinds_[kCoreReset + 1];
        I32 noise_ = -1;
        I64 uses_ = 0;
    };

    void measure_products(I32 tag, double p) {
        read_products();
        if (ends_.empty()) return;
        Through ancilla(*this, tag, p);
        std::size_t from = 0;
        for (const std::size_t to : ends_) {
            // Paulis on one qudit multiply, which is left to the other reader.
            words_.clear();
            for (std::size_t i = from + 1; i < to; i += 3) words_.push_back(factors_[i]);
            std::sort(words_.begin(), words_.end());
            if (std::adjacent_find(words_.begin(), words_.end()) != words_.end()) throw Leave{};
            ancilla.start();
            for (std::size_t i = from + 1; i < to; i += 3) ancilla.factor(factors_[i], factors_[i + 1] != 0, factors_[i + 2] != 0);
            ancilla.finish(factors_[from] != 0);
            from = to;
        }
    }

    // M(p) and MX(p) of the words.
    void measure_noisily(bool x, I32 tag, double p) {
        Through ancilla(*this, tag, p);
        for (const I32 a : words_) {
            ancilla.start();
            ancilla.factor(a, x, !x);
            ancilla.finish(false);
        }
    }

    I32 kind(I32 gate, CoreShape shape, I32 tag, char channel = 0, double p = 0.0, std::uint32_t factor = 0) {
        CoreKind k;
        k.factor = factor;
        k.gate = gate;
        k.shape = shape;
        k.channel = channel;
        k.p = p;
        k.tag = tag;
        k.own = true;       // as a call for each operation
        return c_.kind_index(k);
    }

    // The kind of a detector that is a list of records, kept for each tag.
    I32 detector_kind(I32 tag) {
        const auto at = static_cast<std::size_t>(tag + 1);
        if (at >= detector_kinds_.size()) detector_kinds_.resize(at + 1, -1);
        I32& known = detector_kinds_[at];
        if (known < 0) known = kind(kCoreDetector, CoreShape::records, tag);
        return known;
    }

    // The sum of the words, which are lookbacks in any order with repeats, as a row. `number` is the one of an observable + 1.
    void sum(I32 gate, I32 tag, std::uint32_t number = 0) {
        const std::size_t n = words_.size();
        bool twice = false;
        if (n == 2) {
            if (words_[0] > words_[1]) std::swap(words_[0], words_[1]);
            twice = words_[0] == words_[1];
        } else if (n > 2) {
            if (!std::is_sorted(words_.begin(), words_.end())) std::sort(words_.begin(), words_.end());
            for (std::size_t i = 1; i < n; ++i) twice |= words_[i] == words_[i - 1];
        }
        if (!twice) {
            if (gate == kCoreDetector) return c_.append(detector_kind(tag), words_.data(), static_cast<I64>(n));
            return c_.append(kind(gate, CoreShape::records, tag, 0, 0.0, number), words_.data(), static_cast<I64>(n));
        }
        std::vector<I32> pairs;
        for (std::size_t i = 0; i < n;) {
            std::size_t j = i;
            while (j < n && words_[j] == words_[i]) ++j;
            const I64 factor = static_cast<I64>(j - i) % q_;
            if (factor) pairs.insert(pairs.end(), {words_[i], static_cast<I32>(factor)});
            i = j;
        }
        c_.append(kind(gate, CoreShape::terms, tag, 0, 0.0, number), pairs.data(), static_cast<I64>(pairs.size()));
    }

    // A loop with nothing in it counts as one line for each round, as in from_stim, so that no text has an endless walk.
    void close() {
        c_.close_loop();
        const Level inside = lines_.back();
        lines_.pop_back();
        const I64 all = std::max<I64>(inside.lines, 1);
        if (inside.rounds > most_ / all) throw Leave{};
        lines_.back().lines += inside.rounds * all - 1;     // without the line of the REPEAT
        if (lines_.back().lines > most_) throw Leave{};
        lines_.back().uses = plus(lines_.back().uses, times(inside.uses, inside.rounds));
    }

    void instruction() {
        const char* const from = p_;
        while (p_ != end_ && ((*p_ >= 'A' && *p_ <= 'Z') || *p_ == '_' || digit(*p_))) ++p_;
        if (p_ == from) throw Leave{};
        const Name& name = name_of({from, static_cast<std::size_t>(p_ - from)});
        if (&name >= kNames + kRewritten) c_.set_rewritten();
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
        if (p_ != end_ && *p_ != '(' && *p_ != ' ' && *p_ != '\t' && *p_ != '#' && *p_ != '\r' && *p_ != '\n') throw Leave{};
        if (name.what == Name::repeat) {
            spaces();
            const I64 rounds = whole<(U64{1} << 60)>();
            spaces();
            if (rounds == 0 || p_ == end_ || *p_ != '{') throw Leave{};
            ++p_;
            finish_line();
            lines_.push_back({rounds});
            return c_.open_loop(rounds, true);
        }
        double value = 0.0;
        const int values = arguments(value);
        const bool noise = name.what == Name::noise1 || name.what == Name::noise2;
        const bool measures = name.what == Name::measure_product || (name.what == Name::gate && (name.id == kCoreM || name.id == kCoreMX));
        if (measures && values == 1) {
            // A larger p is a table for the other reader, or an error.
            if (!(value >= 0.0 && value <= 1.0 - 1.0 / static_cast<double>(q_))) throw Leave{};
        } else if (values != (noise || name.what == Name::observable || name.what == Name::decision ? 1 : 0) && name.what != Name::coordinates && name.what != Name::shift && name.what != Name::detector) {
            throw Leave{};
        }
        if (name.record) {
            const auto left = static_cast<std::size_t>(end_ - p_);
            const void* const stop = std::memchr(p_, '\n', left);
            std::string_view line(p_, stop ? static_cast<std::size_t>(static_cast<const char*>(stop) - p_) : left);
            const bool record = line.substr(0, line.find('#')).find('[') != line.npos;
            if (record) return records_and_qudits(tag, name.record);
        }
        switch (name.what) {
            case Name::gate:
                if (value != 0.0) break;        // a measurement with noise
                if (name.shape == CoreShape::none) {
                    finish_line();
                    return c_.append(kind(name.id, name.shape, tag), nullptr, 0);
                }
                qudits();
                if (words_.empty()) return;
                return c_.append(kind(name.id, name.shape, tag), words_.data(), static_cast<I64>(words_.size()));
            case Name::nothing:
            case Name::coordinates:
                return qudits();
            case Name::shift:
                return finish_line();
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
            case Name::product:
                return products(name.id, tag);
            case Name::measure_product:
                return measure_products(tag, value);
            case Name::output: {
                spaces();
                const char* const first = p_;
                while (p_ != end_ && *p_ > ' ' && *p_ < 0x7f && *p_ != '#' && *p_ != '{' && *p_ != '}') ++p_;
                if (p_ == first || (p_ != end_ && (*p_ == '{' || *p_ == '}')) || tag >= 0 || q_ != 2) throw Leave{};
                const I32 register_name = c_.tag_index({first, static_cast<std::size_t>(p_ - first)});
                qudits();
                return c_.append(kind(kCoreOutput, CoreShape::qudits, register_name), words_.data(), static_cast<I64>(words_.size()));
            }
            case Name::decision: {
                if (q_ != 2 || !(value >= 0 && value < 2147483648.0) || value != static_cast<double>(static_cast<I64>(value))) throw Leave{};
                spaces();
                const I32 words[2] = {static_cast<I32>(value), lookback()};
                finish_line();
                return c_.append(kind(kCoreDecision, CoreShape::decision, tag), words, 2);
            }
            default: break;
        }
        qudits();
        if (q_ != 2 && (name.channel == 'y' || (name.what == Name::word && !name.every_q))) throw Leave{};
        if (noise) {
            const auto q = static_cast<double>(q_);
            const double most = name.what == Name::noise2 ? 1.0 - 1.0 / (q * q * q * q) : name.channel == 'd' ? 1.0 - 1.0 / (q * q) : 1.0 - 1.0 / q;
            if (!(value >= 0.0 && value <= most)) throw Leave{};
            if (value == 0.0) {     // no gate, but the targets have to be right
                if (name.shape == CoreShape::two) check_pairs();
                return;
            }
        }
        if (words_.empty()) return;
        if (measures) return measure_noisily(name.id == kCoreMX, tag, value);
        if (name.what == Name::word) return write_word(name, tag);
        if (name.channel == 'y') {              // a flip between P_INV and P, qudit by qudit
            const I32 before = kind(8, CoreShape::one, tag), flip = kind(kCoreN1, CoreShape::one, tag, 'f', value), after = kind(7, CoreShape::one, tag);
            for (const I32 a : words_) {
                for (const I32 k : {before, flip, after}) c_.append(k, &a, 1);
            }
            return;
        }
        c_.append(kind(name.id, name.shape, tag, name.channel, value), words_.data(), static_cast<I64>(words_.size()));
    }

    void check_pairs() const {
        if (words_.size() & 1) throw Leave{};
        for (std::size_t i = 0; i < words_.size(); i += 2) {
            if (words_[i] == words_[i + 1]) throw Leave{};
        }
    }

    // All gates of a word on one target or pair and then those on the next, in the order of the other reader.
    void write_word(const Name& name, I32 tag) {
        const std::size_t width = name.shape == CoreShape::two ? 2 : 1;
        if (width == 2) check_pairs();
        struct {
            I32 kind;
            int place;
        } steps[std::tuple_size_v<decltype(name.steps)>];
        std::size_t count = 0;
        for (; count < name.steps.size() && name.steps[count]; ++count) {
            const int place = name.steps[count] & kBack;
            steps[count] = {kind(name.steps[count] & ~kBack, place >= kPair ? CoreShape::two : CoreShape::one, tag), place};
        }
        if (count == 1 && steps[0].place == kBack) {        // XCZ, one gate for all pairs
            for (std::size_t i = 0; i < words_.size(); i += 2) std::swap(words_[i], words_[i + 1]);
            return c_.append(steps[0].kind, words_.data(), static_cast<I64>(words_.size()));
        }
        for (std::size_t i = 0; i < words_.size(); i += width) {
            const I32* const at = words_.data() + i;
            for (std::size_t k = 0; k < count; ++k) {
                const int place = steps[k].place;
                if (place == kBack) {
                    const I32 back[2] = {at[1], at[0]};
                    c_.append(steps[k].kind, back, 2);
                } else {
                    c_.append(steps[k].kind, at + (place == kSecond), place == kPair ? 2 : 1);
                }
            }
        }
    }

    // Each observable as the sum of all its lines, at the end of the circuit.
    void write_observables() {
        std::uint32_t number = 0;
        for (const std::vector<I64>& records : observables_) {
            words_.clear();
            for (const I64 r : records) {
                const I64 back = r - c_.measured();
                if (back < std::numeric_limits<I32>::min()) throw Leave{};
                words_.push_back(static_cast<I32>(back));
            }
            sum(kCoreObservable, -1, ++number);
        }
    }

    static constexpr double kMostObservables = 4096;
    const char *p_, *end_;
    CircuitCore& c_;
    I64 q_, most_;
    std::vector<I32> detector_kinds_;               // by the number of the tag + 1, -1 for one without a kind yet
    std::vector<I32> words_;
    static constexpr I32 kAncilla = 1 << 24;        // above every qudit of a text
    I64 n_ = 0;                                     // the qudits of the text so far
    std::vector<I32> factors_;                      // of read_products
    std::vector<std::size_t> ends_;
    struct Level {
        I64 rounds, lines = 0, uses = 0;            // lines and operations on the ancilla so far
    };
    std::vector<Level> lines_{{1}};                 // of the circuit and the open loops
    std::vector<std::vector<I64>> observables_;     // records from the start
};

}  // namespace

std::shared_ptr<CircuitCore> read_core(std::string_view text, I64 q, I64 most, I64& ancilla_uses) {
    auto core = std::make_shared<CircuitCore>(0, q);
    try {
        TextReader reader(text, *core, std::clamp<I64>(most, 0, I64{1} << 61));
        reader.read();
        ancilla_uses = reader.ancilla_uses();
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
