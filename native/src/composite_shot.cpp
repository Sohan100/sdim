// One shot of a circuit object at any q, by the prime powers of q. Each part runs the whole circuit mod p^e with the errors of the
// shot and a stream of outcomes of its own, and the Chinese remainder theorem gives the records mod q at the end. So the parts
// share nothing but the errors.
#include "core_engines.hpp"
#include "long_run.hpp"
#include "prime_power_frame.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace sdim_native {

using I32 = std::int32_t;
using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;

namespace {

// The outcomes of a part, and in `fixed` a 0 for the random ones.
void run_part(const CircuitCore& core, const std::vector<CoreRun>& runs, const std::vector<CoreRecords::Error>& errors,
              const CompositePart& part, Isa isa, std::vector<U32>& values, std::vector<std::uint8_t>& fixed) {
    U64 q = 1;
    for (int i = 0; i < part.e; ++i) q *= part.p;
    const U64 D = part.p == 2 ? 2 * q : q;
    const std::unique_ptr<PrimePowerFrame> made = PrimePowerFrame::make(core.qudits(), part.p, part.e, isa);
    PrimePowerFrame& frame = *made;
    CounterDraws draws({}, part.start, part.gamma, std::max<I64>(part.words, 1));
    values.reserve(static_cast<std::size_t>(core.totals().records));
    SignalLook look;
    const auto measure = [&](I64 a) {
        look();
        const PrimePowerFrame::Values v = frame.values(a);
        U64 m = v.kappa;
        if (v.s > 1) {
            fixed.at(values.size()) = 0;
            if (part.words) m += q / v.s * (draws.outcome(static_cast<U32>(q)) % v.s);
            frame.collapse(a, m);
        }
        values.push_back(static_cast<U32>(m));
        return m;
    };
    std::vector<I64> next;
    std::size_t error = 0;
    I64 gates = 0;          // noise gates so far
    for (const CoreRun& run : runs) {
        const I32* const w = run.at;
        const I64 n = run.count;
        look();
        const auto each = [&](auto gate) { for (I64 k = 0; k < n; ++k) gate(I64{w[k]}); };
        const auto pairs = [&](auto gate) { for (I64 k = 0; k < n; ++k) gate(I64{w[2 * k]}, I64{w[2 * k + 1]}); };
        const auto expect = [&] {
            next.assign(w, w + n);
            frame.expect(next.data(), n);
        };
        switch (run.gate) {
            case 1: each([&](I64 a) { frame.pauli(a, 1, 0); }); break;
            case 2: each([&](I64 a) { frame.pauli(a, q - 1, 0); }); break;
            case 3: each([&](I64 a) { frame.pauli(a, 0, 1); }); break;
            case 4: each([&](I64 a) { frame.pauli(a, 0, q - 1); }); break;
            case 5: case 6: each([&](I64 a) { frame.hadamard(a, run.gate == 6); }); break;
            case 7: case 8: each([&](I64 a) { frame.phase(a, run.gate == 8); }); break;
            case 9: case 10: pairs([&](I64 a, I64 b) { frame.cnot(a, b, run.gate == 10); }); break;
            case 11: case 12: pairs([&](I64 a, I64 b) { frame.cz(a, b, run.gate == 12); }); break;
            case kCoreSwap: pairs([&](I64 a, I64 b) { frame.swap(a, b); }); break;
            case kCoreMul: {
                const U64 k = core.kinds()[static_cast<std::size_t>(run.kind)].factor % D, inverse = inverse_mod(k, D);
                each([&](I64 a) { frame.multiply(a, k, inverse); });
                break;
            }
            case kCoreM:
                expect();
                each(measure);
                break;
            case kCoreMX:
                each([&](I64 a) {
                    frame.hadamard(a, true);
                    measure(a);
                    frame.hadamard(a, false);
                });
                break;
            case kCoreReset:
                expect();
                each([&](I64 a) { frame.pauli(a, (q - measure(a)) % q, 0); });
                break;
            case kMeasureReset:
                each([&](I64 a) {
                    const U64 m = measure(a);
                    values.push_back(static_cast<U32>(m));      // the RESET right after it
                    frame.pauli(a, (q - m) % q, 0);
                });
                break;
            case kCoreN1:
            case kCoreN2: {
                const int size = run.gate == kCoreN2 ? 2 : 1;
                for (; error < errors.size() && errors[error].gate < gates + n; ++error) {
                    const I64 k = errors[error].gate - gates;
                    const ShotError& e = errors[error].error;
                    for (int i = 0; i < size; ++i) frame.pauli(w[size * k + i], e.x[i] % q, e.z[i] % q);
                }
                gates += n;
                break;
            }
            default: throw std::logic_error("the parts don't know this gate");
        }
    }
    if (error != errors.size()) throw std::logic_error("an error has no gate");
}

// The outcomes 0 of a shot without errors.
class Zeros final : public OutcomeSource {
public:
    explicit Zeros(std::vector<std::uint8_t>& fixed) : fixed_(fixed) {}
    U32 outcome(I64 record) override {
        fixed_.at(static_cast<std::size_t>(record)) = 0;
        return 0;
    }

private:
    std::vector<std::uint8_t>& fixed_;
};

// The same for a part p, on the columns of the prime tableau. False for a circuit that the other ways have to take.
bool run_prime(const std::shared_ptr<const CircuitCore>& core, const std::vector<CoreRecords::Error>& errors, const CompositePart& part,
               Isa isa, std::vector<U32>& values, std::vector<std::uint8_t>& fixed) {
    if (!part.words) {
        if (!errors.empty()) throw std::logic_error("a shot with errors draws its outcomes");
        Zeros zeros(fixed);
        I64 left_out = 0;
        return core_records(*core, isa, zeros, values, left_out, part.p);
    }
    std::vector<CoreRecords::Error> own = errors;
    for (CoreRecords::Error& e : own) {
        for (int i = 0; i < 2; ++i) {
            e.error.x[i] %= part.p;
            e.error.z[i] %= part.p;
        }
    }
    CounterDraws draws(std::move(own), part.start, part.gamma, part.words);
    CoreRecords out;
    out.core = core;
    if (!noisy_records(isa, draws, out, nullptr, part.p)) return false;
    values.assign(out.values.begin(), out.values.end());
    for (std::size_t i = 0; i < fixed.size(); ++i) fixed[i] &= out.deterministic.at(i);
    return true;
}

}  // namespace

bool composite_records(Isa isa, const std::vector<CompositePart>& parts, CoreRecords& out) {
    const CircuitCore& core = *out.core;
    CoreRuns listed;
    const U64 q = static_cast<U64>(core.dimension());
    const auto records = static_cast<std::size_t>(core.totals().records);
    out.values.assign(records, 0);
    out.deterministic.assign(records, 1);
    U64 product = 1;
    for (const CompositePart& part : parts) {
        U64 size = 1;
        for (int i = 0; i < part.e; ++i) size *= part.p;
        product *= size;
        if (q % size) throw std::invalid_argument("a part does not divide q");
        std::vector<U32> values;
        if (part.e == 1) {
            if (!run_prime(out.core, out.errors, part, isa, values, out.deterministic)) return false;
        } else {
            if (listed.runs.empty() && !list_runs(core, CoreList::all, kMostRuns, listed)) return false;
            run_part(core, listed.runs, out.errors, part, isa, values, out.deterministic);
        }
        if (values.size() != records) throw std::logic_error("a part has another number of records");
        // 1 mod this part and 0 mod the others.
        const U64 rest = q / size, unit = size == q ? 1 : rest * inverse_mod(rest % size, size) % q;
        for (std::size_t i = 0; i < records; ++i) out.values[i] = static_cast<I64>((static_cast<U64>(out.values[i]) + values[i] * unit) % q);
    }
    if (product != q) throw std::invalid_argument("the parts do not make q");
    return true;
}

}  // namespace sdim_native
