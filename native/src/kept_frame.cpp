#include "kept_frame.hpp"

#include "symbol_draws.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;

enum Gate : U32 { kH, kS, kCX, kCZ, kSwap };
constexpr int kGateAt = 29;
constexpr U32 kQubit = (U32{1} << kGateAt) - 1;
constexpr I64 kMostQubits = I64{1} << 14;    // for the stabilizers, which take n^2 / 4 bytes while the circuit is read
constexpr I64 kSearch = 8;       // the look for the entries of a string takes as long as so many operations a qubit
constexpr I64 kLookAfter = I64{1} << 18;     // operations on 64 bits between two questions to go_on()

// [16 gate + s_a + 4 s_b] = new s_a + 2^8 s_b, for s = x + 2 z.  A gate on one qubit has b = a, and its s_a counts.
struct Table {
    alignas(64) U32 to[5 * 16] = {};
    constexpr Table() {
        for (U32 g = 0; g < 5; ++g)
            for (U32 k = 0; k < 16; ++k) {
                U32 a = k & 3, b = k >> 2;
                if (g == kH) a = (a >> 1) | (a & 1) << 1;
                if (g == kS) a ^= (a & 1) << 1;
                if (g == kCX) {
                    const U32 xa = a & 1, zb = b & 2;
                    b ^= xa;
                    a ^= zb;
                }
                if (g == kCZ) {
                    const U32 xa = a & 1, xb = b & 1;
                    a ^= xb << 1;
                    b ^= xa << 1;
                }
                if (g == kSwap) {
                    const U32 t = a;
                    a = b;
                    b = t;
                }
                to[16 * g + k] = a | b << 8;
            }
    }
};
constexpr Table kTable;

// The four states of a byte of dense_, in the order of memory.
struct Spread {
    U8 of[256][4] = {};
    constexpr Spread() {
        for (int k = 0; k < 256; ++k)
            for (int j = 0; j < 4; ++j) of[k][j] = static_cast<U8>(k >> 2 * j & 3);
    }
};
constexpr Spread kSpread;

// The stabilizers of the state without their signs, by qubit: bit k of x(a) and z(a) is what stabilizer k has there.
class Signless {
public:
    explicit Signless(I64 n) : n_(n), words_((n + 63) / 64), bits_(static_cast<std::size_t>(2 * n * words_)), others_(static_cast<std::size_t>(words_)) {
        for (I64 a = 0; a < n; ++a) z(a)[a >> 6] = U64{1} << (a & 63);
    }

    I64 words() const { return words_; }

    void gate(U32 g, I64 a, I64 b) {
        U64 *const xa = x(a), *const za = z(a), *const xb = x(b), *const zb = z(b);
        for (I64 w = 0; w < words_; ++w) {
            switch (g) {
                case kH: std::swap(xa[w], za[w]); break;
                case kS: za[w] ^= xa[w]; break;
                case kCX:
                    xb[w] ^= xa[w];
                    za[w] ^= zb[w];
                    break;
                case kCZ:
                    za[w] ^= xb[w];
                    zb[w] ^= xa[w];
                    break;
                default:
                    std::swap(xa[w], xb[w]);
                    std::swap(za[w], zb[w]);
            }
        }
    }

    // A stabilizer that does not commute with Z of the qubit, or -1.
    I64 other(I64 a) {
        const U64* const xa = x(a);
        for (I64 w = 0; w < words_; ++w)
            if (xa[w])
                for (I64 k = 64 * w;; ++k)
                    if (xa[w] >> (k & 63) & 1) return k;
        return -1;
    }

    // The state after a measurement of the qubit, where stabilizer k was that of other(). Adds 4 b + x + 2 z of each qubit b of
    // stabilizer k to `string`.
    void measure(I64 a, I64 k, std::vector<U32>& string) {
        std::copy_n(x(a), words_, others_.data());
        const I64 at = k >> 6;
        const U64 bit = U64{1} << (k & 63);
        others_[static_cast<std::size_t>(at)] &= ~bit;
        for (I64 b = 0; b < n_; ++b) {
            U64 *const xb = x(b), *const zb = z(b);
            const bool has_x = xb[at] & bit, has_z = zb[at] & bit;
            if (!has_x && !has_z) continue;
            string.push_back(static_cast<U32>(4 * b + has_x + 2 * has_z));
            if (has_x)
                for (I64 w = 0; w < words_; ++w) xb[w] ^= others_[static_cast<std::size_t>(w)];
            if (has_z)
                for (I64 w = 0; w < words_; ++w) zb[w] ^= others_[static_cast<std::size_t>(w)];
            xb[at] &= ~bit;
            zb[at] &= ~bit;
        }
        z(a)[at] |= bit;
    }

private:
    U64* x(I64 a) { return bits_.data() + 2 * a * words_; }
    U64* z(I64 a) { return bits_.data() + (2 * a + 1) * words_; }
    I64 n_, words_;
    std::vector<U64> bits_, others_;
};

}  // namespace

void KeptFrame::add(Kind kind) {
    if (runs_.empty() || runs_.back().kind != kind || runs_.back().count == std::numeric_limits<U32>::max()) runs_.push_back({kind, 0});
    ++runs_.back().count;
}

std::size_t KeptFrame::bytes() const {
    return reference_.size() + sizeof(Run) * runs_.size() + sizeof(U64) * gates_.size() + sizeof(String) * flips_.size() +
           sizeof(U32) * (qubits_.size() + strings_.size()) + dense_.size();
}

// What a frame keeps for the gates and the records, without the strings.
static U64 bytes_of_steps(const StoreView& store, bool resets) {
    U64 bytes = 0;
    I64 start = 0;
    for (I64 row = 0; row < store.count; ++row) {
        const I64 g = store.rows[row].gate, end = store.rows[row].end;
        const U64 kept = g < 5 || g > 16 ? 0 : g <= 13 ? 8 : g == 14 ? 5 : g == 15 ? 21 : resets ? 5 : 4;
        bytes += kept * static_cast<U64>(end - start);
        start = end;
    }
    return bytes;
}

bool KeptFrame::fits(const StoreView& store, I64 n, bool resets, std::size_t most_bytes) {
    return n <= kMostQubits && bytes_of_steps(store, resets) <= most_bytes;
}

KeptFrame::Whole KeptFrame::whole(const StoreView& store, bool resets, I64 random) const {
    double steps = 0;
    I64 start = 0;
    for (I64 row = 0; row < store.count; ++row) {
        const I64 g = store.rows[row].gate, end = store.rows[row].end;
        if (g >= 5 && g <= 16) steps += static_cast<double>(end - start) * (g == 15 ? 3 : 1);
        start = end;
    }
    const double words = static_cast<double>((n_ + 63) / 64), n = static_cast<double>(n_);
    // The line through the numbers of entries of strings 0 .. seen - 1.
    const I64 seen = static_cast<I64>(flips_.size());
    const double count = static_cast<double>(seen), middle = (count - 1) / 2;
    const double mean = seen ? entries_ / count : n / 2;
    const double slope = seen < 2 ? 0 : (moment_ - middle * entries_) / (count * (count * count - 1) / 12);
    double entries = entries_, bytes = static_cast<double>(4 * strings_.size() + dense_.size());
    for (I64 k = seen; k < random; ++k) {
        const double size = std::clamp(mean + slope * (static_cast<double>(k) - middle), 1.0, n);
        entries += size;
        bytes += size > n / 16 ? n / 4 : 4 * size;
    }
    bytes += static_cast<double>(bytes_of_steps(store, resets)) + static_cast<double>(sizeof(String)) * static_cast<double>(random);
    const double times = std::max(1.0, (steps * words + entries * words + static_cast<double>(random) * static_cast<double>(kSearch * n_)) / std::max(1.0, work_));
    return {times, seen < 16 ? 0 : bytes};
}

KeptFrame::Outcome KeptFrame::read(const StoreView& store, I64 n, bool resets, std::vector<U8> reference, std::size_t most_bytes,
                                   const std::function<bool()>& go_on) {
    const I64 words = (n + 63) / 64;
    n_ = n;
    reference_ = std::move(reference);
    Signless state(n);
    std::vector<U32> string;
    I64 work = 0, start = 0;
    const auto may_go_on = [&] {
        if (work < kLookAfter) return true;
        work_ += static_cast<double>(work);
        work = 0;
        return go_on();
    };
    const auto gate = [&](U32 g, I64 a, I64 b) {
        gates_.push_back(static_cast<U64>(b) << 32 | g << kGateAt | static_cast<U64>(a));
        add(kGate);
        state.gate(g, a, b);
        work += words;
    };
    for (I64 row = 0; row < store.count; ++row) {
        const I64 g = store.rows[row].gate, end = store.rows[row].end;
        if (g < 5 || g > 16) {      // a Pauli changes signs only
            start = end;
            continue;
        }
        for (I64 i = start; i < end; ++i) {
            I64 a = store.qudits.at(i), b = a;
            if (g >= 9 && g <= 13) b = store.targets.at(i);
            if (a < 0) a += n;
            if (b < 0) b += n;
            if (g <= 13) {
                gate(g <= 6 ? kH : g <= 8 ? kS : g <= 10 ? kCX : g <= 12 ? kCZ : kSwap, a, b);
                if (!may_go_on()) return Outcome::stopped;
                continue;
            }
            if (g == 15) gate(kH, a, a);
            const I64 k = state.other(a);
            const bool shown = g != 16 || resets;
            work += words;
            if (k >= 0) {
                if (!shown) return Outcome::refused;
                string.clear();
                state.measure(a, k, string);
                work += static_cast<I64>(string.size()) * words + kSearch * n;
                entries_ += static_cast<double>(string.size());
                moment_ += static_cast<double>(flips_.size()) * static_cast<double>(string.size());
                if (static_cast<I64>(string.size()) > n / 16) {
                    flips_.push_back({dense_.size(), kDense});
                    dense_.resize(dense_.size() + static_cast<std::size_t>((n + 3) / 4));
                    U8* const to = dense_.data() + flips_.back().first;
                    for (const U32 s : string) to[s >> 4] |= static_cast<U8>((s & 3) << 2 * (s >> 2 & 3));
                } else {
                    flips_.push_back({strings_.size(), static_cast<U32>(string.size())});
                    strings_.insert(strings_.end(), string.begin(), string.end());
                }
            }
            qubits_.push_back(static_cast<U32>(a));
            add(g != 16 ? (k >= 0 ? kRandom : kMeasure) : k >= 0 ? kResetRandom : shown ? kResetRecord : kReset);
            if (g == 15) gate(kH, a, a);
            if (bytes() > most_bytes) return Outcome::refused;
            if (!may_go_on()) return Outcome::stopped;
        }
        start = end;
    }
    for (auto* v : {&strings_, &qubits_}) v->shrink_to_fit();
    dense_.shrink_to_fit();
    gates_.shrink_to_fit();
    flips_.shrink_to_fit();
    runs_.shrink_to_fit();
    return Outcome::made;
}

void KeptFrame::turn(U8* frame, const String& string) const {
    if (string.size != kDense) {
        const U32* const s = strings_.data() + string.first;
        for (U32 k = 0; k < string.size; ++k) frame[s[k] >> 2] ^= static_cast<U8>(s[k] & 3);
        return;
    }
    const U8* const s = dense_.data() + string.first;
    for (I64 k = 0; k < (n_ + 3) / 4; ++k) {
        U32 now, by;
        std::memcpy(&now, frame + 4 * k, 4);
        std::memcpy(&by, kSpread.of[s[k]], 4);
        now ^= by;
        std::memcpy(frame + 4 * k, &now, 4);
    }
}

void KeptFrame::flags(unsigned char* out) const {
    for (const Run& run : runs_) {
        if (run.kind == kGate || run.kind == kReset) continue;
        std::memset(out, run.kind == kMeasure || run.kind == kResetRecord, run.count);
        out += run.count;
    }
}

void KeptFrame::write(U64 seed, I64 shot, unsigned char* out) const {
    constexpr std::size_t kFew = 1024;
    U8 few[kFew];
    const std::size_t size = static_cast<std::size_t>((n_ + 3) / 4 * 4);
    std::unique_ptr<U8[]> many;
    if (size > kFew) many.reset(new U8[size]);
    U8* const s = many ? many.get() : few;
    std::memset(s, 0, size);
    // The blocks that the whole circuit has, as in run_shot of symbol_run.cpp.
    SymbolDraws draws(2, seed, shot, std::max<I64>(1, (static_cast<I64>(flips_.size()) + 1023) / 1024));
    const U64* gate = gates_.data();
    const U32* qubit = qubits_.data();
    const U8* reference = reference_.data();
    const String* flip = flips_.data();
    for (const Run& run : runs_) {
        if (run.kind == kGate) {
            for (const U64* const end = gate + run.count; gate < end; ++gate) {
                const U32 low = static_cast<U32>(*gate), a = low & kQubit;
                const U64 b = *gate >> 32;
                const U32 to = kTable.to[(low >> kGateAt) * 16 + s[a] + 4 * U32{s[b]}];
                // With b = a the second byte is the old state, and the new one is written over it.
                s[b] = static_cast<U8>(to >> 8);
                s[a] = static_cast<U8>(to);
            }
            continue;
        }
        const U32* const end = qubit + run.count;
        switch (run.kind) {
            case kMeasure:
                for (; qubit < end; ++qubit) *out++ = *reference++ ^ (s[*qubit] & 1);
                break;
            case kReset:
                for (; qubit < end; ++qubit) s[*qubit] = 0;
                break;
            case kResetRecord:
                for (; qubit < end; ++qubit) {
                    *out++ = *reference++ ^ (s[*qubit] & 1);
                    s[*qubit] = 0;
                }
                break;
            default:
                for (; qubit < end; ++qubit, ++flip, ++reference) {
                    const U32 drawn = draws.next();
                    *out++ = static_cast<U8>(drawn);
                    if (drawn != (s[*qubit] & 1u)) turn(s, *flip);
                    if (run.kind == kResetRandom) s[*qubit] = 0;
                }
        }
    }
}

}  // namespace sdim_native
