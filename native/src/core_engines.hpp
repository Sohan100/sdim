// The engines that run a circuit object (circuit_core.hpp) as it is, without arrays of its operations. Private.
#pragma once

#include "circuit_core.hpp"
#include "cpu.hpp"
#include "circuit_store.hpp"
#include "noisy_shot.hpp"
#include "symbol_draws.hpp"

#include <nanobind/nanobind.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace sdim_native {

constexpr std::int64_t kMostRuns = std::int64_t{1} << 26;       // rows that run, the rounds of loops counted
constexpr std::int64_t kMostLooped = std::int64_t{1} << 40;     // the same where the list keeps its loops and most rounds are left out
// The most operations of a loop, all rounds together, that that list still has written out. Keeping such a loop takes longer than its rounds.
// A measurement or reset counts as seven if none is likely random.
constexpr std::int64_t kWritten = 64;

// symbol_run.cpp: the records of shot `shot` of the noiseless circuit, noise left out, as symbol_values gives them. False for a
// circuit that the other ways have to take. Needs no GIL.
bool core_shot(const CircuitCore& core, bool resets, Isa isa, std::uint64_t seed, std::int64_t shot, std::vector<std::uint8_t>& bytes);

// core_of_store.cpp: the calls of a store (sdim.circuit._OperationStore) as an object that the engines run, with the loops that it has.
// kind_of(gate, head, value) gives (channel, p, factor, inverse, slot) of a gate with params, or None, and for a gate whose operands
// are in its params (shape, words, tag) too. Null for a circuit that an object can't hold. An engine refuses the gates it doesn't know. The caller holds the GIL.
// With `labels` a detector or observable can have a label next to its text, whose params kind_of then puts into a slot.
std::shared_ptr<CircuitCore> core_of_store(nanobind::handle store, std::int64_t n, std::int64_t q, nanobind::handle kind_of, bool labels);
// chp_core.cpp: the object of the text of a .chp file.
nanobind::object core_of_chp(nanobind::str text, std::int64_t skip, std::int64_t declared, std::int64_t q, nanobind::handle kind_of);
// circuit_core_calls.cpp: the object of Python for a circuit, None for null.
nanobind::object core_object(std::shared_ptr<CircuitCore> core);
// The circuit of a _CircuitCore.
std::shared_ptr<const CircuitCore> core_of(nanobind::handle object);
// circuit_core_calls.cpp: the object that a Circuit (sdim.circuit.Circuit) keeps, made at the first call, with no array of its
// operations between. The one of sdim._circuit_core.held_core. A null `core` for a circuit that no object can hold. It can
// have gates that an engine refuses, such as T. Params that the fields of a kind don't say are in the list `objects`, at the slot of the
// kind: the table of a noise gate, a weight, or the text of a detector that isn't a sum. Somebody can change them between two calls. The object
// never changes while a caller holds it, as a change of the circuit makes another one. The caller holds the GIL, and may read
// `core` without it.
struct HeldCore {
    std::shared_ptr<const CircuitCore> core;
    nanobind::object objects;
};
HeldCore held_core(nanobind::handle circuit);

// Where the random outcomes of a noiseless run come from, in the order of the circuit.
class OutcomeSource {
public:
    virtual ~OutcomeSource() = default;
    // The value in [0, q) of record `record`, with those of RESET counted, whose outcome is random.
    virtual std::uint32_t outcome(std::int64_t record) = 0;
};
// The outcomes of a shot of symbol_shots.cpp. Clears the flag of each record that it is asked for, in one byte for each record.
class MarkedDraws final : public OutcomeSource {
public:
    MarkedDraws(SymbolDraws& draws, std::vector<std::uint8_t>& deterministic) : draws_(draws), deterministic_(deterministic) {}
    std::uint32_t outcome(std::int64_t record) override {
        if (!deterministic_.empty()) deterministic_.at(static_cast<std::size_t>(record)) = 0;       // or FoldedRecords has the flags
        return draws_.next();
    }

private:
    SymbolDraws& draws_;
    std::vector<std::uint8_t>& deterministic_;
};
// symbol_run.cpp: the outcomes and flags of shot 0 of the seed, those of RESET too, for the rows of a store whose qudits have been checked.
// `records` is their number. False for a circuit that the other ways have to take. Needs no GIL.
bool store_records(const StoreView& store, std::int64_t n, std::int64_t q, Isa isa, std::uint64_t seed, int threads, std::int64_t records,
                   std::vector<std::int64_t>& values, std::vector<std::uint8_t>& deterministic);
// The records of the noiseless circuit, those of RESET too, for these random outcomes, and how many operations did not run
// since their rounds repeat earlier ones. False as in core_shot. With a prime factor `part` of q the run is mod part, which gives the
// records mod part if part^2 does not divide q, and P is the one of WeylTableau, |k> to tau^(k^2) |k>.
bool core_records(const CircuitCore& core, Isa isa, OutcomeSource& source, std::vector<std::uint32_t>& records, std::int64_t& left_out,
                  std::uint32_t part = 0);

// The shot of out.core without noise, with the flags. `source` clears those in out.deterministic if that isn't empty. A long shot
// gives out.folded instead. False as in core_shot.
bool whole_shot(Isa isa, OutcomeSource& source, CoreRecords& out);
// idle_qudits.cpp: the circuit without noise, detectors and the qudits that stay |0>, which become one qudit, with the same records. Null if most
// qudits are in use, or if it has a gate that the engines refuse.
std::shared_ptr<const CircuitCore> without_idle_qudits(const CircuitCore& core);

// composite_shot.cpp: a prime power p^e of q, with the stream of its random outcomes. `words` hold the 64 values of a fill, see
// CounterDraws. With `words` 0 every random outcome is the least one that its part allows.
struct CompositePart {
    std::uint32_t p;
    int e;
    std::uint64_t start, gamma;
    std::int64_t words;
};
// The shot of out.core with out.errors, from the parts of its q. False for a circuit that the other ways have to take. Needs no GIL.
bool composite_records(Isa isa, const std::vector<CompositePart>& parts, CoreRecords& out);

// weyl_replay.cpp: (z_block, x_block, phase_vector) of the WeylTableau after this shot from |0...0>, int64. None for a circuit that
// the other ways have to take. The caller holds the GIL.
nanobind::object weyl_blocks(const CoreRecords& records);

// frame_forward.cpp: a circuit ready for its detectors and observables. It holds the circuit, and never changes, so threads can
// share it. rate_of and slow_count are sdim._frame_forward._plain_rate and _slow_count. With `table` it writes the loops out for the
// table of a call of many shots, if that is at most `most_written` operations and the table isn't too large. Null for noise that
// needs a plan, see core_frame_of, or a circuit that the other ways have to take. The caller holds the GIL here and when it lets go of one.
struct CoreFrame;
std::shared_ptr<const CoreFrame> make_core_frame(std::shared_ptr<const CircuitCore> core, nanobind::handle rate_of,
                                                 nanobind::object slow_count, std::int64_t per_word, std::int64_t fill_width,
                                                 std::int64_t most_work, std::int64_t most_written, bool table);
// The same from the FrameForward of a ForwardPlan, which core_read_kinds has filled. It takes noise of every kind. `expected` are the
// events in a shot. Null if it has read another circuit.
std::shared_ptr<const CoreFrame> core_frame_of(std::shared_ptr<const CircuitCore> core, nanobind::object plan, double expected,
                                               std::int64_t most_written, bool table);
// Fills an empty FrameForward with the sizes and noise of a circuit, whose detectors come too with `frames`.
// sdim._circuit_core._plan_of makes the plan from it. False for a circuit that the other ways have to take.
bool core_read_kinds(std::shared_ptr<const CircuitCore> core, nanobind::handle frame, bool frames, nanobind::handle kind_of);
// Whether a call of so many shots is worth the table.
bool wants_table(const CircuitCore& core, std::int64_t shots);
std::size_t core_frame_bytes(const CoreFrame& frame);
// The shots of a tile, and the pair numbers that a tile takes from the stream.
std::int64_t core_frame_tile(const CoreFrame& frame);
std::uint64_t core_frame_pairs(const CoreFrame& frame);
const CircuitCore& core_frame_circuit(const CoreFrame& frame);
// Shots first .. first + count - 1, the rows that FrameForward gives for this key, the same with and without the table. The rows
// have `item` bytes for a value, or packed bits with item = 0. share is sdim._circuit_core._share_shots, which spreads a large call
// over threads. `first` is a multiple of the larger of a tile and 512, or some tiles are drawn twice. Raises value_error if the
// stream ends before. The caller holds the GIL.
void draw_core_frame(const CoreFrame& frame, nanobind::handle share, std::uint64_t start, std::uint64_t gamma, std::int64_t first,
                     std::int64_t count, std::uint8_t* det, std::uint8_t* obs, int item, Isa isa);

// frame_forward.cpp: the errors of shot 0 of FrameForward for this key, by the number of their noise gate, and the `noise` runs of
// the circuit. The arguments after `runs` are those of make_core_frame. False for noise that needs a plan,
// from which core_events_of draws. That is false for the plan of another circuit. The caller holds the GIL.
bool core_events(const CircuitCore& core, CoreRuns& runs, nanobind::handle rate_of, nanobind::object slow_count, std::int64_t per_word,
                 std::int64_t fill_width, std::int64_t most_work, std::uint64_t start, std::uint64_t gamma,
                 std::vector<CoreRecords::Error>& out);
bool core_events_of(const CircuitCore& core, nanobind::handle frame, CoreRuns& runs, std::uint64_t start, std::uint64_t gamma,
                    std::vector<CoreRecords::Error>& out);

}  // namespace sdim_native
