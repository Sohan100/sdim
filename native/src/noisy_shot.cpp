// The noisy shot (noisy_shot.hpp).
#include "noisy_shot.hpp"

#include "core_engines.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sdim_native {

using I32 = std::int32_t;
using I64 = std::int64_t;
using U8 = std::uint8_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

// --------------------------------------------------------------------------
// The generators.

void Twister::begin(I64 fractions) {
    needed_ = 2 * fractions;
    copied_ = needed_ > owner_.most_drawn();
    if (!copied_) return;
    key_.resize(kWords);
    words_.resize(kWords);
    const int place = owner_.state(key_.data());
    if (place < 0 || place > kWords) throw std::invalid_argument("the place of a generator is out of range");
    if (place < kWords) temper();
    at_ = words_.data() + place;
    end_ = words_.data() + kWords;
}

void Twister::more() {
    if (copied_) return advance();
    const I64 count = needed_ - drawn_;
    if (count < 1) throw std::logic_error("a shot reads more words than it needs");
    words_.resize(static_cast<std::size_t>(count));
    owner_.draw(words_.data(), count);
    drawn_ = needed_;
    at_ = words_.data();
    end_ = at_ + count;
}

void Twister::temper() {
    for (int i = 0; i < kWords; ++i) {
        U32 y = key_[static_cast<std::size_t>(i)];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        words_[static_cast<std::size_t>(i)] = y ^ y >> 18;
    }
}

void Twister::advance() {
    U32* const key = key_.data();
    constexpr int kFar = 397, kNear = kWords - kFar;
    const auto mix = [](U32 a, U32 b) {
        const U32 y = (a & 0x80000000u) | (b & 0x7fffffffu);
        return y >> 1 ^ ((~(b & 1) + 1) & 0x9908b0dfu);
    };
    for (int i = 0; i < kNear; ++i) key[i] = key[i + kFar] ^ mix(key[i], key[i + 1]);
    for (int i = kNear; i < kWords - 1; ++i) key[i] = key[i - kNear] ^ mix(key[i], key[i + 1]);
    key[kWords - 1] = key[kFar - 1] ^ mix(key[kWords - 1], key[0]);
    temper();
    at_ = words_.data();
}

template <bool kAbove>
I64 Twister::skip(U64 bound, I64 most) {
    constexpr int kPairs = 16;
    const auto hit = [&](U64 v) { return kAbove ? v >= bound : v < bound; };
    // A fraction whose first word is on the wrong side of this isn't one.
    const auto high = static_cast<U32>((kAbove || bound == 0 ? bound : bound - 1) >> 26);
    I64 passed = 0;
    while (passed < most) {
        if (end_ - at_ >= 2 * kPairs && most - passed >= kPairs) {
            U32 maybe = 0;
            const U32* const w = at_;
            for (int i = 0; i < kPairs; ++i) maybe |= kAbove ? U32{w[2 * i] >> 5 >= high} : U32{w[2 * i] >> 5 <= high};
            if (!maybe) {
                at_ += 2 * kPairs;
                passed += kPairs;
                continue;
            }
        }
        // One by one, up to the end of these pairs.
        for (I64 end = std::min<I64>(most, passed + kPairs); passed < end; ++passed) {
            if (hit(fraction())) return passed;
        }
    }
    return passed;
}

ShotDraws::Rate ShotDraws::rate(const CoreKind& kind) const {
    // u < t for u = k / 2^53 is k < ceil(2^53 t). Python's N1 has an error for u >= 1.0 - p and N2 for u < p. The product is
    // exact, since it only changes the exponent.
    const double t = kind.gate == kCoreN1 ? 1.0 - kind.p : kind.p;
    return {static_cast<U64>(std::ceil(std::ldexp(std::clamp(t, 0.0, 1.0), 53))), kind.gate == kCoreN1 ? kind.channel : '\0'};
}

I64 ShotDraws::skip(const Rate& rate, I64 gates) {
    if (rate.channel) return python.skip<true>(rate.bound, gates);
    return numpy.skip<false>(rate.bound, gates);
}

ShotError ShotDraws::error(const Rate& rate, U32 q) {
    ShotError e{};
    if (rate.channel == 'd') {
        const U64 v = 1 + python.below(U64{q} * q - 1);
        e.x[0] = static_cast<U32>(v % q);
        e.z[0] = static_cast<U32>(v / q);
    } else if (rate.channel) {
        (rate.channel == 'f' ? e.x : e.z)[0] = static_cast<U32>(1 + python.below(q - 1));
    } else {
        do {
            for (int i = 0; i < 2; ++i) {
                e.x[i] = numpy.masked(q);
                e.z[i] = numpy.masked(q);
            }
        } while (!(e.x[0] | e.z[0] | e.x[1] | e.z[1]));
    }
    return e;
}

// --------------------------------------------------------------------------
// The errors, as X^x Z^z on each qudit.

namespace {

// Numbers mod q, bits at q = 2.
template <bool kQubits>
struct Ring {
    using T = std::conditional_t<kQubits, U8, U32>;
    U32 q;
    T add(T a, U32 b) const {
        if constexpr (kQubits) return static_cast<T>(a ^ b);
        const U32 s = a + b;
        return static_cast<T>(s >= q ? s - q : s);
    }
    T minus(T a) const { return kQubits || a == 0 ? a : static_cast<T>(q - a); }
    T times(T a, U32 b) const { return kQubits ? a : static_cast<T>(U64{a} * b % q); }
};

// Goes through the circuit as far as the noiseless run has to know the errors, and gives it the outcomes. A random outcome of the
// shot is the number drawn. The noiseless run goes on with that number without the shift by the errors, so that records behind
// it that depend on it come out right.
template <class Draws, bool kQubits>
class Errors final : public OutcomeSource {
    using R = Ring<kQubits>;
    using T = typename R::T;

public:
    Errors(const CircuitCore& core, const std::vector<CoreRun>& runs, Draws& draws)
        : kinds_(core.kinds()), runs_(runs), draws_(draws), r_{static_cast<U32>(core.dimension())},
          f_(static_cast<std::size_t>(2 * core.qudits())), rates_(kinds_.size()) {
        shifts_.reserve(static_cast<std::size_t>(core.totals().records));
        for (std::size_t k = 0; k < kinds_.size(); ++k) {
            if (kinds_[k].gate == kCoreN1 || kinds_[k].gate == kCoreN2) rates_[k] = draws.rate(kinds_[k]);
        }
    }

    U32 outcome(I64 record) override {
        go(record);
        return r_.add(static_cast<T>(draws_.outcome(r_.q)), r_.minus(static_cast<T>(shifts_.back())));
    }

    // The records of the shot from those of the noiseless run.
    void finish(std::vector<U32>& records) {
        go(-1);
        if (records.size() != shifts_.size()) throw std::logic_error("the runs have different records");
        for (std::size_t i = 0; i < records.size(); ++i) records[i] = r_.add(static_cast<T>(records[i]), shifts_[i]);
    }

private:
    // Up to and with record `last`, or to the end for -1.
    void go(I64 last) {
        T* const f = f_.data();
        const R r = r_;
        const auto wanted = static_cast<std::size_t>(last + 1);
        for (; run_ < runs_.size(); ++run_, k_ = 0) {
            const CoreRun& run = runs_[run_];
            const I32* const w = run.at;
            const I64 n = run.count;
            const auto each = [&](auto gate) {
                for (I64 k = 0; k < n; ++k) gate(f + 2 * std::size_t(w[k]));
            };
            const auto pairs = [&](auto gate) {
                for (I64 k = 0; k < n; ++k) gate(f + 2 * std::size_t(w[2 * k]), f + 2 * std::size_t(w[2 * k + 1]));
            };
            switch (run.gate) {
                case 5: each([&](T* a) { const T x = a[0]; a[0] = r.minus(a[1]); a[1] = x; }); break;
                case 6: each([&](T* a) { const T x = a[0]; a[0] = a[1]; a[1] = r.minus(x); }); break;
                case 7: each([&](T* a) { a[1] = r.add(a[1], a[0]); }); break;
                case 8: each([&](T* a) { a[1] = r.add(a[1], r.minus(a[0])); }); break;
                case 9: pairs([&](T* a, T* b) { b[0] = r.add(b[0], a[0]); a[1] = r.add(a[1], r.minus(b[1])); }); break;
                case 10: pairs([&](T* a, T* b) { b[0] = r.add(b[0], r.minus(a[0])); a[1] = r.add(a[1], b[1]); }); break;
                case 11: pairs([&](T* a, T* b) { b[1] = r.add(b[1], a[0]); a[1] = r.add(a[1], b[0]); }); break;
                case 12: pairs([&](T* a, T* b) { b[1] = r.add(b[1], r.minus(a[0])); a[1] = r.add(a[1], r.minus(b[0])); }); break;
                case kCoreSwap: pairs([&](T* a, T* b) { std::swap(a[0], b[0]); std::swap(a[1], b[1]); }); break;
                case kCoreMul: {
                    const CoreKind& kind = kinds_[static_cast<std::size_t>(run.kind)];
                    each([&](T* a) { a[0] = r.times(a[0], kind.factor); a[1] = r.times(a[1], kind.inverse); });
                    break;
                }
                case kCoreN1:
                case kCoreN2: noise(run); break;
                case kCoreM:
                case kCoreMX:
                case kCoreReset:
                case kMeasureReset: {
                    const I64 size = run.gate == kMeasureReset ? 2 * n : n;
                    while (k_ < size) {
                        if (shifts_.size() == wanted && last >= 0) return;
                        T* const a = f + 2 * std::size_t(w[run.gate == kMeasureReset ? k_ >> 1 : k_]);
                        shifts_.push_back(a[run.gate == kCoreMX]);
                        if (run.gate == kCoreReset || (run.gate == kMeasureReset && (k_ & 1))) a[0] = a[1] = 0;
                        ++k_;
                    }
                    if (shifts_.size() == wanted && last >= 0) return;
                    break;
                }
                default: throw std::logic_error("the errors don't know this gate");
            }
        }
    }

    void noise(const CoreRun& run) {
        const auto& rate = rates_[static_cast<std::size_t>(run.kind)];
        const int size = run.gate == kCoreN2 ? 2 : 1;
        for (I64 k = 0; (k += draws_.skip(rate, run.count - k)) < run.count; ++k) {
            const ShotError e = draws_.error(rate, r_.q);
            for (int i = 0; i < size; ++i) {
                T* const a = f_.data() + 2 * std::size_t(run.at[size * k + i]);
                a[0] = r_.add(a[0], e.x[i]);
                a[1] = r_.add(a[1], e.z[i]);
            }
        }
    }

    const std::vector<CoreKind>& kinds_;
    const std::vector<CoreRun>& runs_;
    Draws& draws_;
    const R r_;
    std::vector<T> f_;                  // x and z of each qudit
    std::vector<typename Draws::Rate> rates_;
    std::vector<T> shifts_;             // of the records so far
    std::size_t run_ = 0;               // where it stands, a run and a record in it
    I64 k_ = 0;
};

template <bool kQubits, class Draws>
bool shot(const CircuitCore& core, const std::vector<CoreRun>& runs, Isa isa, Draws& draws, std::vector<U32>& records) {
    I64 noise[2] = {};
    for (const CoreRun& run : runs) {
        if (run.gate == kCoreN1 || run.gate == kCoreN2) noise[run.gate == kCoreN2] += run.count;
    }
    draws.begin(noise[0], noise[1]);
    Errors<Draws, kQubits> errors(core, runs, draws);
    if (!core_records(core, isa, errors, records)) throw std::logic_error("the noiseless run stopped");
    errors.finish(records);
    draws.end();
    return true;
}

}  // namespace

template <class Draws>
bool noisy_records(const CircuitCore& core, Isa isa, Draws& draws, std::vector<U32>& records) {
    CoreRuns listed;
    if (!list_runs(core, CoreList::noise, kMostRuns, listed)) return false;
    return core.dimension() == 2 ? shot<true>(core, listed.runs, isa, draws, records) : shot<false>(core, listed.runs, isa, draws, records);
}
template bool noisy_records<ShotDraws>(const CircuitCore&, Isa, ShotDraws&, std::vector<U32>&);

}  // namespace sdim_native
