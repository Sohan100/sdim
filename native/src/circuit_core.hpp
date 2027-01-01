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
    kCoreObservable = 20, kCoreTick = 21, kCoreMul = 22, kCoreT = 23, kCoreTInv = 24, kCoreCS = 25, kCoreCSInv = 26, kCoreCCZ = 27,
    kCoreCH = 28, kCoreTPP = 29, kCoreTPPInv = 30, kCoreSPP = 31, kCoreSPPInv = 32, kCoreFeedback = 33, kCoreOutput = 34,
    kCoreDecision = 35, kCoreLoop = -1, kMeasureReset = 1000
};

// What the words of a row are.
enum class CoreShape : std::uint8_t {
    none,           // nothing
    one,            // a qudit for each operation
    two,            // two qudits for each operation
    records,        // lookbacks (negative) of a sum whose coefficients are 1
    terms,          // pairs of a lookback and a coefficient in [1, q)
    loop,           // the rounds, low half first, and the rows of the body
    three,          // three qudits for each operation, of a CCZ
    product,        // 1 for a negated Pauli product or 0, then a qudit and the powers of X and Z of each factor
    feedback,       // a record as the params give it and a qudit for each operation. The channel is the Pauli: X, Y, Z, or x and z
                    // for X_INV and Z_INV.
    decision,       // the index and the record as the params give it
    qudits          // qudits of one operation, of an OUTPUT_QUBITS, whose name is the tag
};

// What the rows of one kind share. A row names its kind, so there are few of them.
struct CoreKind {
    std::int32_t gate = 0;
    CoreShape shape = CoreShape::none;
    char channel = 0;               // of an N1: 'f', 'p' or 'd'. 't' for a noise gate with a table, which only Python has.
    double p = 0.0;                 // of an N1 or N2
    std::uint32_t factor = 0, inverse = 0;      // of a MUL. For an observable, factor is its number in Stim's text + 1, or 0.
                                                // All lines of one number are one observable. Joined circuits can have several.
                                                // Every reader adds them up or refuses the circuit, as list_runs does.
    std::int32_t tag = -1;          // index into the tags
    // What sdim._circuit_core needs to make the instructions, and no engine reads.
    std::int32_t slot = -1;         // of the params in a list in Python, when the fields and words don't say them
    std::int32_t head = -1;         // of the gate table and the names in a list in Python, when they aren't the usual ones
    bool own = false;               // each operation has a params dict of its own, and each round of a loop its own instructions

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
    std::int64_t word_count() const { return static_cast<std::int64_t>(words_.size()); }
    const std::uint64_t* row_data() const { return rows_.data(); }
    // For walk_circuit.
    std::int64_t body(std::int64_t row) const { return kind(row).shape == CoreShape::loop ? words_[static_cast<std::size_t>(start(row)) + 2] : -1; }
    std::int64_t rounds(std::int64_t row) const {
        const std::int32_t* w = words_.data() + start(row);
        return static_cast<std::int64_t>(static_cast<std::uint64_t>(static_cast<std::uint32_t>(w[1])) << 32 | static_cast<std::uint32_t>(w[0]));
    }

    // Appending. A call that throws leaves the circuit as it was. The words are read before anything is written.
    // The qudits have to be in [0, n), and the two of an operation have to differ. The shape and channel have to be the gate's.
    std::int32_t kind_index(const CoreKind& kind);
    std::int32_t tag_index(std::string_view tag);
    void append(std::int32_t kind, const std::int32_t* words, std::int64_t count);
    void open_loop(std::int64_t rounds, bool own = false);
    void close_loop();
    bool in_loop() const { return !open_.empty(); }
    // Whether the text had gates such as Y or SQRT_XX, see worth_columns of circuit_core_calls.cpp. A copy or a joined circuit keeps it.
    bool rewritten() const { return rewritten_; }
    void set_rewritten() { rewritten_ = true; }
    // The records of M and M_X before the next row, in the first round of the loops that are open.
    std::int64_t measured() const { return totals_.measured; }
    // The rows of another circuit with the same q, `times` in a row, as one loop when that is more than once. It may be this one.
    void join(const CircuitCore& other, std::int64_t times = 1) { join(other, 0, other.rows(), times, 0, true); }
    // Its rows first .. end - 1, which hold whole loops. The width grows to that of `other` too. `slots` is added to their slots. Without `heads` they lose their heads.
    void join(const CircuitCore& other, std::int64_t first, std::int64_t end, std::int64_t times, std::int32_t slots, bool heads);
    void widen(std::int64_t n) {
        if (n > kMostQudits) throw std::invalid_argument("a size is out of range");
        if (n > n_) n_ = n;
    }
    // Qudit `from`, the last one, becomes qudit `to`, which is then the last one. No row may name a qudit in between, and `from`
    // may only be in gates on one or two qudits.
    void move_last(std::int32_t from, std::int32_t to);
    std::size_t bytes() const { return 8 * rows_.capacity() + 4 * words_.capacity() + sizeof(CoreKind) * kinds_.capacity(); }

private:
    struct Open {
        std::int64_t row, rounds;
        CoreTotals before;
    };
    void check(const CoreKind& kind, const std::int32_t* words, std::int64_t count) const;
    void count(const CoreKind& kind, std::int64_t words);
    void count_rows(std::int64_t first, std::int64_t last);

    std::int64_t n_, q_;
    std::vector<std::uint64_t> rows_;       // the end of the row's words, and its kind in the low bits
    std::vector<std::int32_t> words_;
    std::vector<CoreKind> kinds_;
    std::unordered_map<std::uint64_t, std::vector<std::int32_t>> known_;    // kinds by a hash, once there are more than a few
    std::vector<std::string> tags_;
    std::unordered_map<std::string, std::int32_t> known_tags_;              // once there are more than a few
    std::vector<Open> open_;
    CoreTotals totals_;
    bool rewritten_ = false;
};

// Reads Stim's text for a prime q. Returns null for text that the reader of sdim.stim_io has to look at, which also words the
// errors. A noisy measurement or an MPP goes through an ancilla, the qudit after the last one of the text. `ancilla_uses` gets the number of
// operations on it.
std::shared_ptr<CircuitCore> read_core(std::string_view text, std::int64_t q, std::int64_t most, std::int64_t& ancilla_uses);

// A row as an engine runs it, or several that follow each other with the same kind. A loop gives the rows of its body again for each round, with the same pointers.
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
// The runs of a circuit, without TICK and annotations: `gates` leaves out noise, detectors and observables. `noise` has the noise,
// and leaves out the detectors, observables and Paulis, which move no error. `all` is `noise` with the Paulis. `frames` is
// `noise` with the detectors and observables.
// False with more than `most` runs, and for a gate, a sum or a noise table that no engine knows. `frames` also gives false when an
// observable has several lines, or stands in a loop, with one number of Stim's text (see CoreKind::factor).
enum class CoreList { gates, noise, all, frames };
// With `folded` a loop is one run of gate kRunLoop, whose count is the number of rounds and whose row that of the runs after it that are its
// body, and `most` still counts the runs of all rounds. RunWalk gives such a list in order.
// A loop without a loop inside that has at most `written` operations in all its rounds is still written out.
bool list_runs(const CircuitCore& core, CoreList what, std::int64_t most, CoreRuns& out, bool folded = false,
               std::int64_t written = 0);
constexpr std::int32_t kRunLoop = -1;

class RunWalk {
public:
    explicit RunWalk(const CoreRuns& runs) : at_(runs.runs.data()), end_(at_ + runs.runs.size()) {}
    // The next run, or null at the end.
    const CoreRun* next() {
        while (true) {
            if (!open_.empty() && at_ == open_.back().stop) {
                if (--open_.back().left > 0) at_ = open_.back().body;
                else open_.pop_back();
                continue;
            }
            if (at_ == end_) return nullptr;
            const CoreRun* const run = at_++;
            if (run->gate != kRunLoop) return run;
            open_.push_back({at_, at_ + run->row, run->count});
        }
    }

private:
    struct Loop {
        const CoreRun *body, *stop;
        std::int64_t left;
    };
    const CoreRun *at_, *end_;
    std::vector<Loop> open_;
};

// The words of an operation.
inline std::int64_t core_step(CoreShape shape) {
    if (shape == CoreShape::three) return 3;
    return shape == CoreShape::two || shape == CoreShape::terms || shape == CoreShape::feedback ? 2 : 1;
}

}  // namespace sdim_native
