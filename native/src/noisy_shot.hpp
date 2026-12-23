// One shot of a circuit object with its noise: the noiseless run of symbol_run.cpp, and the errors as one Pauli that goes
// through the circuit next to it. Pauli errors don't change which outcomes are random. Private.
#pragma once

#include "circuit_core.hpp"
#include "cpu.hpp"

#include <bit>
#include <cstdint>
#include <vector>

namespace sdim_native {

// A Mersenne Twister that somebody else owns, Python's or NumPy's.
class TwisterOwner {
public:
    static constexpr int kWords = 624;
    virtual ~TwisterOwner() = default;
    // Draws the next `count` words.
    virtual void draw(std::uint32_t* to, std::int64_t count) = 0;
    // The state, and how many words of its block have been read.
    virtual int state(std::uint32_t* key) = 0;
    virtual void set_state(const std::uint32_t* key, int place) = 0;
    // With more words than this a copy of the state costs less than draw().
    virtual std::int64_t most_drawn() const = 0;
};

// The words of a generator. A shot knows how many words it needs at least. With few, it draws just these, and more only when
// it needs more, so the generator ends where the shot does. With many, it works on a copy of the state and gives that back.
class Twister {
public:
    static constexpr int kWords = TwisterOwner::kWords;
    explicit Twister(TwisterOwner& owner) : owner_(owner) {}

    // Before the first word: fraction() will be called `fractions` times.
    void begin(std::int64_t fractions);
    // After the last one.
    void end() {
        if (copied_) owner_.set_state(key_.data(), kWords - static_cast<int>(end_ - at_));
    }

    // The next number k < 2^53, for which random.random() is k / 2^53.
    std::uint64_t fraction() {
        const std::uint64_t a = word() >> 5, b = word() >> 6;
        return a << 26 | b;
    }
    // Reads fractions until one is below `bound`, or not below it with kAbove, but at most `most`. Returns how many weren't. The
    // one that is has been read too.
    template <bool kAbove>
    std::int64_t skip(std::uint64_t bound, std::int64_t most);
    // random.Random._randbelow for n in [1, 2^64).
    std::uint64_t below(std::uint64_t n) {
        const int bits = std::bit_width(n);
        while (true) {
            std::uint64_t v = bits > 32 ? extra() : extra() >> (32 - bits);
            if (bits > 32) v |= std::uint64_t{extra() >> (64 - bits)} << 32;
            if (v < n) return v;
        }
    }
    // numpy.random.randint(0, n) for n in [2, 2^31), as RandomState draws it.
    std::uint32_t masked(std::uint32_t n) {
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
    void advance();
    void temper();

    TwisterOwner& owner_;
    std::vector<std::uint32_t> words_, key_;
    const std::uint32_t *at_ = nullptr, *end_ = nullptr;        // in words_
    std::int64_t needed_ = 0, drawn_ = 0;       // words so far, with those of begin(), without a copy
    bool copied_ = false;
};

// The error of a noise gate, X^x Z^z on its first qudit and on its second.
struct ShotError {
    std::uint32_t x[2], z[2];
};

// Where a shot reads its numbers. This one makes the draws of the tableau in sdim/tableau/tableau_gates.py, N1 and outcomes
// from Python's generator and N2 from NumPy's. Another class with these functions can take its place in noisy_records, such as
// one that jumps from error to error.
class ShotDraws {
public:
    ShotDraws(TwisterOwner& python_owner, TwisterOwner& numpy_owner) : python(python_owner), numpy(numpy_owner) {}
    // Before and after a shot with so many N1 and N2.
    void begin(std::int64_t ones, std::int64_t twos) {
        python.begin(ones);
        numpy.begin(twos);
    }
    void end() {
        python.end();
        numpy.end();
    }
    // What a kind of noise gate needs.
    struct Rate {
        std::uint64_t bound;
        char channel;           // of an N1, or 0 for an N2
    };
    Rate rate(const CoreKind& kind) const;
    // How many of the next `gates` noise gates pass without an error before one has one.
    std::int64_t skip(const Rate& rate, std::int64_t gates);
    ShotError error(const Rate& rate, std::uint32_t q);
    std::uint32_t outcome(std::uint32_t q) { return static_cast<std::uint32_t>(python.below(q)); }

private:
    Twister python, numpy;
};

// The records, with those of RESET, in order. False, with nothing drawn, for a circuit that the other ways have to take.
template <class Draws>
bool noisy_records(const CircuitCore& core, Isa isa, Draws& draws, std::vector<std::uint32_t>& records);
extern template bool noisy_records<ShotDraws>(const CircuitCore&, Isa, ShotDraws&, std::vector<std::uint32_t>&);

}  // namespace sdim_native
