// One shot of a circuit object with its noise: the noiseless run of symbol_run.cpp, and the errors as one Pauli that goes
// through the circuit next to it. Pauli errors don't change which outcomes are random. Private.
#pragma once

#include "circuit_core.hpp"
#include "cpu.hpp"

#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sdim_native {

// A Mersenne Twister that somebody else owns, Python's or NumPy's.
class TwisterOwner {
public:
    virtual ~TwisterOwner() = default;
    // Draws the next `count` words.
    virtual void draw(std::uint32_t* to, std::int64_t count) = 0;
};

// The words of a generator. A shot knows how many words it needs at least. It draws these in blocks, and more only when it needs
// more, so the generator ends where the shot does. It never sets a state, since another thread can draw between two calls.
class Twister {
public:
    explicit Twister(TwisterOwner& owner) : owner_(owner) {}

    // Before the first word: fraction() will be called `fractions` times.
    void begin(std::int64_t fractions) { needed_ = 2 * fractions; }

    // The next number k < 2^53, for which random.random() is k / 2^53.
    std::uint64_t fraction() {
        const std::uint64_t a = word() >> 5, b = word() >> 6;
        return a << 26 | b;
    }
    // Reads fractions until one is below `bound`, or not below it with kAbove, but at most `most`. Returns how many weren't. The
    // one that is has been read too, and goes into `hit`.
    template <bool kAbove>
    std::int64_t skip(std::uint64_t bound, std::int64_t most, std::uint64_t& hit);
    // random.Random._randbelow for n in [1, 2^64).
    std::uint64_t below(std::uint64_t n) {
        const int bits = std::bit_width(n);
        while (true) {
            std::uint64_t v = bits > 32 ? extra() : extra() >> (32 - bits);
            if (bits > 32) v |= std::uint64_t{extra() >> (64 - bits)} << 32;
            if (v < n) return v;
        }
    }
    // numpy.random.randint(0, n) for n in [1, 2^31), as RandomState draws it.
    std::uint32_t masked(std::uint32_t n) {
        if (n == 1) return 0;
        const std::uint32_t mask = ~std::uint32_t{0} >> std::countl_zero(n - 1);
        while (true) {
            const std::uint32_t v = extra() & mask;
            if (v < n) return v;
        }
    }

private:
    std::uint32_t word() {
        if (at_ == end_) more();
        return *at_++;
    }
    // One that begin() didn't count.
    std::uint32_t extra() {
        ++needed_;
        return word();
    }
    void more();

    TwisterOwner& owner_;
    std::vector<std::uint32_t> words_;
    const std::uint32_t *at_ = nullptr, *end_ = nullptr;        // in words_
    std::int64_t needed_ = 0, drawn_ = 0;       // words so far, with those of begin()
};

// The error of a noise gate, X^x Z^z on its first qudit and on its second.
struct ShotError {
    std::uint32_t x[2], z[2];
};

// What a shot leaves. With the errors it can run again without a draw, for the tableau at its end.
struct CoreRecords {
    struct Error {
        std::int64_t gate;      // which noise gate of the circuit in order, loops counted
        ShotError error;
    };
    std::shared_ptr<const CircuitCore> core;
    std::vector<std::int64_t> values;           // with those of RESET, in order
    std::vector<std::uint8_t> deterministic;    // for each value
    std::vector<Error> errors;                  // in order
    std::int64_t left_out = 0;                  // operations of repeated rounds that did not run
    std::shared_ptr<std::vector<std::int64_t>> measured;    // the qudit of each value, for many shots of one circuit. The first use fills it.
};

// A table of Paulis of a noise gate. Entry i is the error for a fraction in [bounds[i - 1], bounds[i]), and its powers of
// x1, z1, x2, z2 are at 4 i. With `uniform` these are 0 or 1, and a 1 stands for a power drawn from 1 .. q - 1.
struct NoiseTable {
    std::vector<std::uint64_t> bounds;
    std::vector<std::uint32_t> powers;
    bool uniform = false;
};

// Where a shot reads its numbers. This one makes the draws of sdim 2.0's tableau in sdim/tableau/tableau_gates.py, N1 and outcomes
// from Python's generator and N2 from NumPy's. It is for the tests against 2.0 and not fast, with one call into Python for each
// random outcome. CounterDraws below takes its place in noisy_records for the calls of users.
class ShotDraws {
public:
    ShotDraws(TwisterOwner& python_owner, TwisterOwner& numpy_owner) : python(python_owner), numpy(numpy_owner) {}
    // Before and after a shot with so many N1 and N2.
    void begin(std::int64_t ones, std::int64_t twos) {
        python.begin(ones);
        numpy.begin(twos);
    }
    void end() {}
    // What a kind of noise gate needs.
    struct Rate {
        std::uint64_t bound = 0;
        char channel = 0;       // of an N1 without a table
        bool two = false;
        const NoiseTable* table = nullptr;
    };
    // The tables of the kinds with channel 't', by their slots. They have to outlive the shot.
    void set_tables(const std::vector<NoiseTable>& tables) { tables_ = &tables; }
    bool knows(const CoreKind& kind) const;
    Rate rate(const CoreKind& kind) const;
    // How many of the next `gates` noise gates pass without an error before one has one.
    std::int64_t skip(const Rate& rate, std::int64_t gates);
    ShotError error(const Rate& rate, std::uint32_t q);
    std::uint32_t outcome(std::uint32_t q) { return static_cast<std::uint32_t>(python.below(q)); }

private:
    ShotError from_table(const Rate& rate, std::uint32_t q);
    Twister python, numpy;
    const std::vector<NoiseTable>* tables_ = nullptr;
    std::uint64_t hit_ = 0;             // the fraction of the last error
};

// Numbers that depend on a key and their place only: the errors of shot 0 of the forward frame sampler, which come here ready,
// and for random outcome f of the circuit fill f of docs/design/measurement-records.md. So the shot is row 0 of a batch with this key.
class CounterDraws {
public:
    // What ends a shot that has more random outcomes than `stop_after` allows.
    struct TooRandom {};
    // `words` hold the 64 values of a fill at q > 2.
    CounterDraws(std::vector<CoreRecords::Error> errors, std::uint64_t start, std::uint64_t gamma, std::int64_t words)
        : errors_(std::move(errors)), start_(start), gamma_(gamma), steps_(words / kLanes) {}
    void begin(std::int64_t, std::int64_t) {}
    void end() const {
        if (next_ != errors_.size()) throw std::logic_error("an error has no gate");
    }
    struct Rate {};
    bool knows(const CoreKind&) const { return true; }
    Rate rate(const CoreKind&) const { return {}; }
    std::int64_t skip(const Rate&, std::int64_t gates) {
        if (next_ < errors_.size() && errors_[next_].gate - gate_ < gates) {
            const std::int64_t passed = errors_[next_].gate - gate_;
            gate_ += passed + 1;
            return passed;
        }
        gate_ += gates;
        return gates;
    }
    ShotError error(const Rate&, std::uint32_t) { return errors_[next_++].error; }
    std::uint32_t outcome(std::uint32_t q);
    // A shot ends with more than `again` random outcomes on qudits that had a measurement or a random outcome before.
    void stop_after(std::int64_t again) { again_ = again; }
    void count_again() {
        if (--again_ < 0) throw TooRandom{};
    }

private:
    static constexpr int kLanes = 8, kBlock = 1024;
    std::int64_t again_ = std::numeric_limits<std::int64_t>::max();
    void seed(std::uint64_t block);
    std::vector<CoreRecords::Error> errors_;
    std::size_t next_ = 0;
    std::int64_t gate_ = 0;
    std::uint64_t start_, gamma_;
    std::int64_t steps_;
    std::uint64_t fill_ = 0, state_[4][kLanes], words_[kLanes];
};

// The shot of out.core. False, with nothing drawn, for a circuit that the other ways have to take. `runs` are the `noise` of the
// circuit, if the caller has them. `part` is that of core_records, and then the draws give errors mod part.
template <class Draws>
bool noisy_records(Isa isa, Draws& draws, CoreRecords& out, const CoreRuns* runs = nullptr, std::uint32_t part = 0);
extern template bool noisy_records<ShotDraws>(Isa, ShotDraws&, CoreRecords&, const CoreRuns*, std::uint32_t);
extern template bool noisy_records<CounterDraws>(Isa, CounterDraws&, CoreRecords&, const CoreRuns*, std::uint32_t);

}  // namespace sdim_native
