// A circuit as one C++ object that the engines run as it is. native/circuit-core.md describes it. Private.
#pragma once

#include "circuit_walk.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sdim_native {

// Gate ids of sdim, and kMeasureReset, which is an M and a RESET for each qudit in turn and stays inside of this object.
enum CoreGate : std::int32_t {
    kCoreCnot = 9, kCoreSwap = 13, kCoreM = 14, kCoreMX = 15, kCoreReset = 16, kCoreN1 = 17, kCoreN2 = 18, kCoreDetector = 19,
    kCoreObservable = 20, kCoreTick = 21, kCoreMul = 22, kCoreLoop = -1, kMeasureReset = 1000
};

// What the words of a row are.
enum class CoreShape : std::uint8_t {
    none,           // nothing
    one,            // a qudit for each operation
    two,            // two qudits for each operation
    records,        // lookbacks (negative) of a sum whose coefficients are 1
    terms,          // pairs of a lookback and a coefficient in [1, q)
    loop            // the rounds, low half first, and the rows of the body
};

// What the rows of one kind share. A row names its kind, so there are few of them.
struct CoreKind {
    std::int32_t gate = 0;
    CoreShape shape = CoreShape::none;
    char channel = 0;               // of an N1: 'f', 'p' or 'd'
    double p = 0.0;                 // of an N1 or N2
    std::uint32_t factor = 0, inverse = 0;      // of a MUL
    std::int32_t tag = -1;          // index into the tags

    bool operator==(const CoreKind&) const = default;
};

// How often things happen in a run, with the rounds of all loops.
struct CoreTotals {
    std::int64_t operations = 0;    // as sdim counts them, an M and a RESET for each qudit of a kMeasureReset
    std::int64_t measured = 0;      // records of M and M_X, which lookbacks count
    std::int64_t records = 0;       // with those of RESET
    std::int64_t detectors = 0, observables = 0;
};

class CircuitCore {
public:
    static constexpr int kKindBits = 24;
    static constexpr std::int64_t kMostQudits = std::int64_t{1} << 29;

    CircuitCore(std::int64_t n, std::int64_t q) : n_(n), q_(q) {
        if (n < 0 || n > kMostQudits || q < 2 || q >= std::int64_t{1} << 31) throw std::invalid_argument("a size is out of range");
    }

    std::int64_t qudits() const { return n_; }
    std::int64_t dimension() const { return q_; }
    const CoreTotals& totals() const { return totals_; }

    std::int64_t rows() const { return static_cast<std::int64_t>(rows_.size()); }
    std::int64_t start(std::int64_t row) const { return row ? end(row - 1) : 0; }
    std::int64_t end(std::int64_t row) const { return static_cast<std::int64_t>(rows_[static_cast<std::size_t>(row)] >> kKindBits); }
    std::int32_t kind_of(std::int64_t row) const {
        return static_cast<std::int32_t>(rows_[static_cast<std::size_t>(row)] & ((1u << kKindBits) - 1));
    }
    const CoreKind& kind(std::int64_t row) const { return kinds_[static_cast<std::size_t>(kind_of(row))]; }
    const std::vector<CoreKind>& kinds() const { return kinds_; }
    const std::vector<std::string>& tags() const { return tags_; }
    const std::int32_t* words() const { return words_.data(); }
    // For walk_circuit.
    std::int64_t body(std::int64_t row) const { return kind(row).shape == CoreShape::loop ? words_[static_cast<std::size_t>(start(row)) + 2] : -1; }
    std::int64_t rounds(std::int64_t row) const {
        const std::int32_t* w = words_.data() + start(row);
        return static_cast<std::int64_t>(static_cast<std::uint64_t>(static_cast<std::uint32_t>(w[1])) << 32 | static_cast<std::uint32_t>(w[0]));
    }

    // Appending. A call that throws leaves the circuit as it was. The words are read before anything is written.
    // The qudits have to be in [0, n), and the two of an operation have to differ.
    std::int32_t kind_index(const CoreKind& kind);
    std::int32_t tag_index(std::string_view tag);
    void append(std::int32_t kind, const std::int32_t* words, std::int64_t count);
    void open_loop(std::int64_t rounds);
    void close_loop();
    bool in_loop() const { return !open_.empty(); }
    // The records of M and M_X before the next row, in the first round of the loops that are open.
    std::int64_t measured() const { return totals_.measured; }
    // The rows of another circuit with the same q, `times` in a row, as one loop when that is more than once. It may be this one.
    void join(const CircuitCore& other, std::int64_t times = 1);
    void widen(std::int64_t n) {
        if (n > kMostQudits) throw std::invalid_argument("a size is out of range");
        if (n > n_) n_ = n;
    }
    std::size_t bytes() const { return 8 * rows_.capacity() + 4 * words_.capacity() + sizeof(CoreKind) * kinds_.capacity(); }

private:
    struct Open {
        std::int64_t row, rounds;
        CoreTotals before;
    };
    void check(const CoreKind& kind, const std::int32_t* words, std::int64_t count) const;
    void count(const CoreKind& kind, std::int64_t words);

    std::int64_t n_, q_;
    std::vector<std::uint64_t> rows_;       // the end of the row's words, and its kind in the low bits
    std::vector<std::int32_t> words_;
    std::vector<CoreKind> kinds_;
    std::unordered_map<std::uint64_t, std::vector<std::int32_t>> known_;    // kinds by a hash, once there are more than a few
    std::vector<std::string> tags_;
    std::vector<Open> open_;
    CoreTotals totals_;
};

// Reads Stim's text for a prime q. Returns null for text that the reader of sdim.stim_io has to look at, which also words the
// errors.
std::shared_ptr<CircuitCore> read_core(std::string_view text, std::int64_t q);

// A row as an engine runs it. A loop gives the rows of its body again for each round, with the same pointers.
struct CoreRun {
    std::int32_t gate, kind;
    const std::int32_t* at;         // the first word
    std::int64_t count;             // operations, or for detectors and observables rows
    std::int64_t row;               // the first row, whose neighbours with detectors are in the same run
};
struct CoreRuns {
    struct Rounds {
        std::int64_t first, size, end;      // runs first .. end - 1 are rounds of `size` runs each
    };
    std::vector<CoreRun> runs;
    std::vector<Rounds> rounds;     // of the loops without a loop inside, in order
};
// The runs of a circuit: with `frames`, of everything but TICK and the gates that act as I, else of the gates alone, without
// noise too. False with more than `most` runs.
bool list_runs(const CircuitCore& core, bool frames, std::int64_t most, CoreRuns& out);

// The words of an operation.
inline std::int64_t core_step(CoreShape shape) { return shape == CoreShape::two || shape == CoreShape::terms ? 2 : 1; }

// The object of Python that holds a circuit, or null for another object. Copies share the circuit until one of them changes.
struct CoreHandle {
    std::shared_ptr<CircuitCore> core;
};

}  // namespace sdim_native
