// Where an operation of a circuit object (circuit_core.hpp) stands: its number among all instructions, the TICKs in front of it,
// and the measurement that reads a qudit next. Loops stay loops, so a circuit with many rounds takes no more room. Private.
#pragma once

#include "circuit_core.hpp"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace sdim_native {

class CircuitPlaces {
public:
    explicit CircuitPlaces(const CircuitCore& core);

    struct Place {
        std::int64_t row = 0, word = 0;         // the row, and the first word of the operation in the words of the circuit
        std::int64_t instruction = 0, tick = 0;
        // For each qudit of a noise gate the measurement that is the next operation on it: 'Z' for an M, 'X' for an M_X, 0 for
        // another operation or none, and its record.
        char basis[2] = {0, 0};
        std::int64_t record[2] = {-1, -1};
    };
    // The place of operation `number`, counted without the identity over all rounds, as the error model counts them.
    Place at(std::int64_t number) const;

private:
    // What comes next on a qudit: 0 for nothing in the rest of the body, 1 for an operation that isn't a measurement, and else
    // 4 * r + 2 for an M or 4 * r + 3 for an M_X with record r of the body.
    using Next = std::int64_t;
    using NextOf = std::vector<std::pair<std::int32_t, Next>>;     // by qudit, in rising order

    // The rows of a body, or of the whole circuit. The counts are those of one round.
    struct Body {
        std::vector<std::int64_t> rows, numbers, instructions, ticks, records;      // before each row
        std::vector<std::int32_t> inner;                                            // of a loop, else -1
        std::int64_t rounds = 1, number = 0, instruction = 0, tick = 0, record = 0;
        NextOf first;       // the first operation on each qudit
        NextOf after;       // what follows the loop, for the qudits that a noise gate in it needs
    };
    // The state of the pass from the end, for one body at a time.
    struct Pass {
        std::vector<Next> next;
        std::vector<std::int32_t> body;     // the body that wrote it
        std::vector<char> asked;
    };

    std::int32_t count(std::int64_t first, std::int64_t end, std::int64_t rounds);
    void look_ahead(std::int32_t body, Pass& pass, std::vector<std::int32_t>& open);
    static Next find(const NextOf& list, std::int32_t qudit);

    const CircuitCore& core_;
    std::vector<Body> bodies_;          // the first one is the circuit
    std::vector<Next> next_;            // for each word of a noise gate
};

}  // namespace sdim_native
