// The records of a noiseless circuit as sums of its random outcomes, kept small for one shot after the other
// (sdim._symbol_run.one_shot).
#pragma once

#include "symbol_draws.hpp"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace sdim_native {

class CircuitCore;
class FlatOps;
struct CoreRecords;
enum class Isa;

// symbol_run.cpp: what symbol_kept_shots keeps of a store, for a noiseless circuit object whose loops are closed. Every round runs, on
// one thread. None for more than `most_terms` terms. Needs the GIL.
nanobind::object core_kept_shots(const CircuitCore& core, Isa isa, std::int64_t most_terms);

// circuit_core_calls.cpp, about the tableau shots without noise of a circuit object. Whether one on qubits runs on columns, the
// operations that an earlier shot has read for them or null, and those operations of a circuit, or null where columns can't run it.
bool tableau_columns(nanobind::handle object);
std::shared_ptr<const FlatOps> shot_operations(nanobind::handle object);
std::shared_ptr<const FlatOps> column_operations(const CircuitCore& core);      // needs no GIL
// What the object keeps of a shot for the next ones. `ops` are the operations that it ran on, or null for one with symbols.
void keep_of_shot(nanobind::handle object, CoreRecords& out, std::shared_ptr<const FlatOps> ops);

// What a circuit keeps for its next shots.
class KeptShot {
public:
    virtual ~KeptShot() = default;
    virtual std::size_t records() const = 0;
    virtual std::size_t width() const = 0;          // bytes a record
    virtual std::size_t work() const = 0;           // of a shot, in some ns
    // Writes shot `shot` of the seed, the one of symbol_shots.cpp.
    virtual void write(std::uint64_t seed, std::int64_t shot, unsigned char* out) const = 0;
    // Writes 1 for each record that the earlier ones fix and 0 for a random one. For a circuit whose RESETs all have a record.
    virtual void flags(unsigned char* out) const = 0;
};

// The values and flags of shot 0 of the seed. The caller has checked that the circuit has as many records.
template <class Values>
void kept_records(const KeptShot& from, std::uint64_t seed, Values& values, std::vector<std::uint8_t>& deterministic) {
    const std::size_t records = from.records(), width = from.width();
    values.resize(records);
    deterministic.resize(records);
    std::vector<std::uint8_t> bytes(records * width);
    from.write(seed, 0, bytes.data());
    from.flags(deterministic.data());
    for (std::size_t r = 0; r < records; ++r) {
        std::uint32_t value = 0;
        if (width == 1) {
            value = bytes[r];
        } else if (width == 2) {
            std::uint16_t half;
            std::memcpy(&half, bytes.data() + 2 * r, 2);
            value = half;
        } else {
            std::memcpy(&value, bytes.data() + 4 * r, 4);
        }
        values[r] = value;
    }
}

// Record r is constant[r] plus the terms start[r] .. start[r + 1].  coef is empty at q = 2.
struct KeptShots final : KeptShot {
    std::uint32_t q = 0, symbols = 0;
    std::vector<std::uint32_t> constant, start, symbol, coef;

    std::size_t records() const override { return constant.size(); }
    std::size_t width() const override { return q < 128 ? 1 : q < 32768 ? 2 : 4; }
    std::size_t work() const override { return records() + symbol.size() + (q == 2 ? 1 : 300) * std::size_t{symbols}; }

    // A random record is the next symbol and nothing else, and a fixed one has earlier symbols only.
    void flags(unsigned char* out) const override {
        std::uint32_t next = 0;
        for (std::size_t r = 0; r < records(); ++r) {
            const bool random = start[r + 1] == start[r] + 1 && symbol[start[r]] == next;
            next += random;
            out[r] = !random;
        }
    }

    void write(std::uint64_t seed, std::int64_t shot, unsigned char* out) const override {
        constexpr std::size_t kFew = 256;
        std::uint32_t few[kFew];
        std::unique_ptr<std::uint32_t[]> many;
        if (symbols > kFew) many.reset(new std::uint32_t[symbols]);
        std::uint32_t* const value = many ? many.get() : few;
        // The blocks that the whole circuit has, as in run_shot of symbol_run.cpp.
        SymbolDraws draws(q, seed, shot, std::max<std::int64_t>(1, (std::int64_t{symbols} + 1023) / 1024));
        for (std::uint32_t s = 0; s < symbols; ++s) value[s] = draws.next();
        const std::uint32_t* const terms = symbol.data();
        std::uint32_t k = 0;
        for (std::size_t r = 0; r < records(); ++r) {
            const std::uint32_t end = start[r + 1];
            if (q == 2) {
                std::uint32_t sum = constant[r];
                for (; k < end; ++k) sum ^= value[terms[k]];
                out[r] = static_cast<unsigned char>(sum);
                continue;
            }
            std::uint64_t sum = constant[r];
            for (; k < end; ++k) sum = (sum + std::uint64_t{coef[k]} * value[terms[k]]) % q;
            const auto shown = static_cast<std::uint32_t>(sum);
            if (q < 128) {
                out[r] = static_cast<unsigned char>(shown);
            } else if (q < 32768) {
                const auto half = static_cast<std::uint16_t>(shown);
                std::memcpy(out + 2 * r, &half, 2);
            } else {
                std::memcpy(out + 4 * r, &shown, 4);
            }
        }
    }
};

}  // namespace sdim_native
