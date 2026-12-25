// A noiseless qubit circuit made ready for one shot after the other, where its records have too many terms to keep them as sums
// (kept_shots.hpp).
//
// It keeps the records of one shot whose random outcomes are all 0, and for each random outcome a Pauli string that commutes with
// the state before it and turns the outcome over. A shot takes a Pauli frame, the difference to that shot, through all gates.
// A random outcome is drawn. If the frame gives the other value, it takes in the string. All other records follow from the frame.
#pragma once

#include "circuit_store.hpp"
#include "kept_shots.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace sdim_native {

class KeptFrame final : public KeptShot {
public:
    enum class Outcome { made, refused, stopped };

    // Whether the gates and records of the rows, which are those of plain_rows() in symbol_run.cpp, leave room for strings within
    // `most_bytes`. It takes a look at each row and no more.
    static bool fits(const StoreView& store, std::int64_t n, bool resets, std::size_t most_bytes);

    // Reads rows that fit and whose qubits are in range. `reference` has the records with all outcomes 0. `refused` is for a random
    // RESET that leaves no record, and for a frame that keeps more than `most_bytes`. While it reads, it asks go_on() about every
    // 50 us, and `stopped` says that the answer was no.
    Outcome read(const StoreView& store, std::int64_t n, bool resets, std::vector<std::uint8_t> reference, std::size_t most_bytes,
                 const std::function<bool()>& go_on);
    // After read() stopped, about, for a circuit with `random` random outcomes: how many times the work until then the whole
    // reading takes, and the bytes that the frame keeps, 0 if too few strings were there to tell. The strings that it has not
    // come to are taken to go on growing, or shrinking, as those until then.
    struct Whole {
        double times, bytes;
    };
    Whole whole(const StoreView& store, bool resets, std::int64_t random) const;

    std::size_t records() const override { return reference_.size(); }
    std::size_t width() const override { return 1; }
    std::size_t work() const override { return gates_.size() + qubits_.size() + strings_.size() + dense_.size(); }
    void write(std::uint64_t seed, std::int64_t shot, unsigned char* out) const override;
    void flags(unsigned char* out) const override;

private:
    enum Kind : std::uint32_t { kGate, kMeasure, kRandom, kReset, kResetRecord, kResetRandom };
    struct Run {
        std::uint32_t kind, count;
    };
    struct String {
        std::uint64_t first;        // in strings_, or in dense_
        std::uint32_t size;         // entries, or kDense
    };
    static constexpr std::uint32_t kDense = 0xFFFFFFFF;

    void add(Kind kind);
    std::size_t bytes() const;
    void turn(std::uint8_t* frame, const String& string) const;

    std::int64_t n_ = 0;
    double work_ = 0;                       // of read()
    double entries_ = 0, moment_ = 0;       // of the strings, and the sum of each number of entries times that of its string
    std::vector<std::uint8_t> reference_;
    std::vector<Run> runs_;                 // steps of one kind after each other
    std::vector<std::uint64_t> gates_;      // qubit a, the gate from bit 29 on, and qubit b from bit 32 on
    std::vector<std::uint32_t> qubits_;     // of the other steps
    std::vector<String> flips_;             // of the random outcomes
    std::vector<std::uint32_t> strings_;    // 4 times a qubit, and x + 2 z
    std::vector<std::uint8_t> dense_;       // x + 2 z of four qubits in a byte
};

}  // namespace sdim_native
