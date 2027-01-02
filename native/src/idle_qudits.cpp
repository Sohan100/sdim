// A circuit without the qudits that stay |0>, for the engines whose memory grows with the number of qudits.
#include "core_engines.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace sdim_native {
namespace {

using I32 = std::int32_t;
using I64 = std::int64_t;

constexpr I64 kLeastQudits = 64;        // smaller circuits don't take much memory
// Writing a row again takes as long as about 600 of the n * n entries that a state of n qudits needs, so a long text on few qudits
// with few random outcomes stays as it is. Each random outcome takes longer with more qudits. From kManyQudits on it is for the memory, which is 128 MB there.
constexpr I64 kEntriesPerRow = 600, kManyQudits = 16384;
constexpr I64 kLeastSymbols = 192;      // from here on a random outcome of q > 2 takes longer with the idle qudits

// Whether the gate leaves a |0> as it is, up to a phase: I, Z, Z_INV, P, P_INV, M and RESET.
bool keeps_zero(I32 gate) {
    return gate == 0 || gate == 3 || gate == 4 || gate == 7 || gate == 8 || gate == kCoreM || gate == kCoreReset || gate == kMeasureReset;
}
bool is_left_out(I32 gate) {
    return gate == kCoreTick || gate == kCoreN1 || gate == kCoreN2 || gate == kCoreDetector || gate == kCoreObservable;
}

// Whether an eighth of the measurements in a few hundred rows, from eight places of the circuit, come after an odd number of H on
// their qudit, so that their outcome is mostly random.
bool often_random(const CircuitCore& core) {
    constexpr I64 kPlaces = 8, kRows = 32;
    std::vector<std::uint8_t> open(static_cast<std::size_t>(core.qudits()));
    I64 measured = 0, random = 0;
    for (I64 place = 0; place < kPlaces; ++place) {
        const I64 begin = core.rows() * place / kPlaces, end = std::min(begin + kRows, core.rows() * (place + 1) / kPlaces);
        for (I64 row = begin; row < end; ++row) {
            const I32 gate = core.kind(row).gate;
            const bool turns = gate == 5 || gate == 6, across = gate == kCoreMX;            // H and its inverse
            if (!turns && !across && gate != kCoreM && gate != kCoreReset && gate != kMeasureReset) continue;
            for (const I32 *w = core.words() + core.start(row), *const last = core.words() + core.end(row); w != last; ++w) {
                std::uint8_t& one = open[static_cast<std::size_t>(*w)];
                if (turns) {
                    one ^= 1;
                    continue;
                }
                if (gate != kCoreReset) {
                    ++measured;
                    random += one != across;
                }
                one = across;
            }
        }
    }
    return random && 8 * random >= measured;
}

}  // namespace

std::shared_ptr<const CircuitCore> without_idle_qudits(const CircuitCore& core) {
    const I64 n = core.qudits();
    if (n < kLeastQudits || core.in_loop()) return {};
    if (n < kManyQudits && n * n < kEntriesPerRow * core.rows() && core.totals().operations <= 12 * core.word_count() &&
        ((core.dimension() != 2 && n < kLeastSymbols) || !often_random(core))) return {};
    const I64 most = 3 * n / 4 - 1;             // the qudits in use, or it isn't worth it
    std::vector<I32> place(static_cast<std::size_t>(n), 0);
    I64 used = 0;
    for (I64 row = 0; row < core.rows(); ++row) {
        const CoreKind& kind = core.kind(row);
        if (kind.shape == CoreShape::loop || is_left_out(kind.gate) || core.end(row) == core.start(row)) continue;
        if (kind.shape != CoreShape::one && kind.shape != CoreShape::two) return {};
        if (keeps_zero(kind.gate)) continue;
        for (const I32 *w = core.words() + core.start(row), *const end = core.words() + core.end(row); w != end; ++w) {
            I32& one = place[static_cast<std::size_t>(*w)];
            used += !one;
            one = 1;
        }
        if (used > most) return {};
    }
    // The others become one qudit, the last. All their records are 0 and not random, as is the record of that qudit.
    I32 next = 0;
    for (I32& p : place) p = p ? next++ : static_cast<I32>(used);
    auto made = std::make_shared<CircuitCore>(used + 1, core.dimension());
    std::vector<I64> ends;                      // of the loops that are open
    std::vector<I32> words;
    for (I64 row = 0; row < core.rows() || !ends.empty(); ++row) {
        while (!ends.empty() && ends.back() == row) {
            made->close_loop();
            ends.pop_back();
        }
        if (row == core.rows()) break;
        const CoreKind& kind = core.kind(row);
        if (kind.shape == CoreShape::loop) {
            made->open_loop(core.rounds(row), kind.own);
            ends.push_back(row + 1 + core.body(row));
            continue;
        }
        if (is_left_out(kind.gate) || core.end(row) == core.start(row)) continue;
        words.assign(core.words() + core.start(row), core.words() + core.end(row));
        for (I32& w : words) w = place[static_cast<std::size_t>(w)];
        CoreKind plain = kind;
        plain.tag = plain.slot = plain.head = -1;
        made->append(made->kind_index(plain), words.data(), static_cast<I64>(words.size()));
    }
    return made;
}

}  // namespace sdim_native
