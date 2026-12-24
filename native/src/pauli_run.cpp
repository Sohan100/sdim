// One Pauli string through the gates of a circuit, the native twin of sdim/_pauli_run.py: the same words
// and the same results.  That file describes the words.

#include "pauli_words.hpp"
#include "lengths.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_PAULI_PREFETCH(p) __builtin_prefetch(p, 1)
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#define SDIM_PAULI_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#else
#define SDIM_PAULI_PREFETCH(p) static_cast<void>(p)
#endif

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;
template <class T>
using In = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <class T>
using Out = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Compose = nb::ndarray<const U8, nb::shape<-1, 32>, nb::c_contig, nb::device::cpu>;
using Pairs = nb::ndarray<const I64, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;
using State = nb::ndarray<U32, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;

constexpr U64 kMask27 = (U64{1} << 27) - 1, kMask30 = (U64{1} << 30) - 1;
// How many words ahead a prefetch looks (sdim._pauli_run.PADDING).
constexpr I64 kAhead = 16;
// Above this many qubits a string has two bits per qubit and not a byte.  A byte costs less work, and two
// bits stay in the second level cache for longer.
constexpr I64 kByteQubits = I64{1} << 21;
// From this many qudits on the kernels prefetch, at q = 2 and at q > 2.
constexpr I64 kPrefetchQubits = I64{1} << 18, kPrefetchQudits = I64{1} << 15;

inline bool wrap(I64& a, I64 n) {
    if (a < 0) a += n;
    return a >= 0 && a < n;
}

I64 pack_qubits(In<I64> ends_, In<I64> gates_, In<I64> qudits_, In<I64> targets_, I64 n, Compose compose_,
                Out<U64> words_, Out<U8> last_) {
    require(len_of(gates_) == len_of(ends_), "pauli_pack_qubits: gates has the wrong length");
    require(len_of(targets_) == len_of(qudits_), "pauli_pack_qubits: targets has the wrong length");
    require(len_of(ends_) == 0 || len_of(qudits_) >= ends_.data()[len_of(ends_) - 1],
            "pauli_pack_qubits: qudits has the wrong length");
    require(compose_.size() >= 32 * 9, "pauli_pack_qubits: compose has the wrong length");
    require(static_cast<I64>(last_.size()) == n, "pauli_pack_qubits: last has the wrong length");
    const I64 *ends = ends_.data(), *gates = gates_.data(), *qudits = qudits_.data(), *targets = targets_.data();
    const U8* compose = compose_.data();
    U64* words = words_.data();
    U8* last = last_.data();
    const I64 rows = static_cast<I64>(ends_.shape(0));
    nb::gil_scoped_release release;
    I64 count = 0, start = 0;
    const U8* hadamard = compose + 32 * 5;
    for (I64 row = 0; row < rows; ++row) {
        const I64 g = gates[row], end = ends[row];
        if (g >= 1 && g < 9) {
            const U8* next = compose + 32 * g;
            for (I64 i = start; i < end; ++i) {
                I64 a = qudits[i];
                if (!wrap(a, n)) return -1 - i;
                last[a] = next[last[a]];
            }
        } else if (g >= 9 && g <= 13) {
            const bool cz = g == 11 || g == 12;
            for (I64 i = start; i < end; ++i) {
                I64 a = qudits[i], b = targets[i];
                if (!wrap(a, n) || !wrap(b, n) || a == b) return -1 - i;
                if (cz) last[b] = hadamard[last[b]];
                words[count++] = U64{last[a]} | U64{last[b]} << 5 | static_cast<U64>(a) << 10 |
                                 static_cast<U64>(b) << 37;
                last[a] = 0;
                last[b] = cz ? hadamard[0] : U8{0};
                if (g == 13) {
                    words[count++] = static_cast<U64>(b) << 10 | static_cast<U64>(a) << 37;
                    words[count++] = static_cast<U64>(a) << 10 | static_cast<U64>(b) << 37;
                }
            }
        }
        start = end;
    }
    return count;
}

I64 pack_qudits(In<I64> ends_, In<I64> gates_, In<I64> qudits_, In<I64> targets_, In<I64> scalar_rows_, I64 n,
                Out<U64> words_) {
    require(len_of(gates_) == len_of(ends_), "pauli_pack_qudits: gates has the wrong length");
    require(len_of(targets_) == len_of(qudits_), "pauli_pack_qudits: targets has the wrong length");
    require(len_of(ends_) == 0 || len_of(qudits_) >= ends_.data()[len_of(ends_) - 1],
            "pauli_pack_qudits: qudits has the wrong length");
    require(len_of(scalar_rows_) == len_of(ends_), "pauli_pack_qudits: scalar_rows has the wrong length");
    const I64 *ends = ends_.data(), *gates = gates_.data(), *qudits = qudits_.data(), *targets = targets_.data(),
              *scalar_rows = scalar_rows_.data();
    U64* words = words_.data();
    const I64 rows = static_cast<I64>(ends_.shape(0));
    nb::gil_scoped_release release;
    I64 count = 0, start = 0;
    for (I64 row = 0; row < rows; ++row) {
        const I64 g = gates[row], end = ends[row];
        if ((g >= 1 && g <= 13) || g == 22) {
            const U64 number = g == 22 ? 13 : static_cast<U64>(g - 1);
            for (I64 i = start; i < end; ++i) {
                I64 a = qudits[i];
                if (!wrap(a, n)) return -1 - i;
                I64 b = a;
                if (g == 22) {
                    b = scalar_rows[row];
                } else if (g >= 9) {
                    b = targets[i];
                    if (!wrap(b, n) || a == b) return -1 - i;
                }
                words[count++] = number | static_cast<U64>(a) << 4 | static_cast<U64>(b) << 34;
            }
        }
        start = end;
    }
    return count;
}

// ------------------------------------------------------------------------------------------------
// q = 2

// The state of qubit a, x + 2 z, in a byte of its own or in two bits of one.
struct Bytes {
    U8* s;
    const U8* at(U64 a) const { return s + a; }
    U32 get(U64 a) const { return s[a]; }
    void put(U64 a, U32, U32 value) const { s[a] = static_cast<U8>(value); }
};
struct Pairs2 {
    U8* s;
    const U8* at(U64 a) const { return s + (a >> 2); }
    U32 get(U64 a) const { return (U32{s[a >> 2]} >> (2 * (a & 3))) & 3; }
    // a and b can share a byte, so that a put only changes its own two bits.
    void put(U64 a, U32 old, U32 value) const {
        s[a >> 2] = static_cast<U8>(s[a >> 2] ^ ((old ^ value) << (2 * (a & 3))));
    }
};

template <bool Inverse, bool Prefetch, class S>
U32 qubit_words(const U64* words, I64 count, const U8* table, S state) {
    U32 phase = 0;
    for (I64 i = 0; i < count; ++i) {
        const I64 k = Inverse ? count - 1 - i : i;
        if constexpr (Prefetch) {
            // The zeros after the words serve the forward run.
            const U64 ahead = Inverse ? (k >= kAhead ? words[k - kAhead] : 0) : words[k + kAhead];
            SDIM_PAULI_PREFETCH(state.at(ahead >> 10 & kMask27));
            SDIM_PAULI_PREFETCH(state.at(ahead >> 37));
        }
        const U64 w = words[k], a = w >> 10 & kMask27, b = w >> 37;
        const U32 sa = state.get(a), sb = state.get(b);
        const U32 t = table[(w & 1023) << 4 | sb << 2 | sa];
        state.put(a, sa, t & 3);
        state.put(b, sb, t >> 2 & 3);
        phase += t >> 4;
    }
    return phase;
}

template <class S>
U32 qubit_last(const U8* last, const U8* table, S state, I64 n) {
    U32 phase = 0;
    for (I64 a = 0; a < n; ++a) {
        const U32 old = state.get(static_cast<U64>(a)), t = table[4 * U32{last[a]} + old];
        state.put(static_cast<U64>(a), old, t & 3);
        phase += t >> 2;
    }
    return phase;
}

template <bool Prefetch, class S>
U32 qubit_run(const U64* words, I64 count, const U8* last, const U8* table, const U8* last_table, S state, I64 n,
              bool inverse) {
    if (!inverse) {
        const U32 phase = qubit_words<false, Prefetch>(words, count, table, state);
        return phase + qubit_last(last, last_table, state, n);
    }
    const U32 phase = qubit_last(last, last_table, state, n);
    return phase + qubit_words<true, Prefetch>(words, count, table, state);
}

I64 run_qubits(In<U64> words_, I64 count, In<U8> last_, In<U8> table_, In<U8> last_table_, Out<U8> state_,
               bool inverse) {
    const U64* words = words_.data();
    const U8 *last = last_.data(), *table = table_.data(), *last_table = last_table_.data();
    U8* state = state_.data();
    const I64 n = static_cast<I64>(state_.shape(0));
    require(table_.size() == 32 * 32 * 16, "pauli_run_qubits: table has the wrong length");
    require(last_table_.size() == 32 * 4, "pauli_run_qubits: last_table has the wrong length");
    if (count < 0 || static_cast<std::size_t>(count + kAhead) > words_.shape(0) || last_.shape(0) != state_.shape(0))
        throw nb::value_error("arrays of the wrong size");
    nb::gil_scoped_release release;
    if (n < kPrefetchQubits)
        return qubit_run<false>(words, count, last, table, last_table, Bytes{state}, n, inverse) & 3;
    if (n <= kByteQubits)
        return qubit_run<true>(words, count, last, table, last_table, Bytes{state}, n, inverse) & 3;
    std::vector<U8> packed(static_cast<std::size_t>(n + 3) / 4);
    for (I64 a = 0; a < n; ++a) packed[a >> 2] = static_cast<U8>(packed[a >> 2] | (state[a] & 3) << (2 * (a & 3)));
    const Pairs2 pairs{packed.data()};
    const U32 phase = qubit_run<true>(words, count, last, table, last_table, pairs, n, inverse);
    for (I64 a = 0; a < n; ++a) state[a] = static_cast<U8>(pairs.get(static_cast<U64>(a)));
    return phase & 3;
}

// ------------------------------------------------------------------------------------------------
// q > 2

// What gate g does, as masks (all ones or zero), so that no step branches on the gate:
//     phase +-= u v or x (x - 1) / 2,   z_a +-= one of x_a, z_b, x_b,   x_b +-= x_a,   z_b +-= x_a,
// and for H the exchange of x_a and z_a, with one of them negated.  An addend is negated as q - t, which
// is q for t = 0, and the sum is then reduced once like any other.
struct Rule {
    U32 z_from_xa, z_from_zb, z_from_xb, xb_from_xa, zb_from_xa, minus_a, minus_b, minus_x, minus_z, swap, u_xa, v_za,
        v_xa, v_xb, half, side;
};

struct Rules {
    Rule rule[14] = {};
    constexpr Rules() {
        constexpr U32 on = ~U32{0};
        for (U32 k = 0; k < 2; ++k) {
            const U32 minus = k ? on : 0;
            Rule &x = rule[k], &z = rule[2 + k], &h = rule[4 + k], &p = rule[6 + k], &c = rule[8 + k],
                 &cz = rule[10 + k];
            x.v_za = on;
            x.side = 1 - k;
            z.v_xa = on;
            z.side = k;
            h.swap = h.u_xa = h.v_za = on;
            h.minus_x = ~minus;
            h.minus_z = minus;
            h.side = 1;
            p.z_from_xa = p.u_xa = p.v_xa = on;
            p.minus_a = minus;
            p.half = 1;
            p.side = k;
            c.xb_from_xa = c.z_from_zb = on;
            c.minus_b = minus;
            c.minus_a = ~minus;
            cz.z_from_xb = cz.zb_from_xa = cz.u_xa = cz.v_xb = on;
            cz.minus_a = cz.minus_b = minus;
            cz.side = k;
        }
    }
};
constexpr Rules kRules;

inline U32 add(U32 a, U32 b, U32 q) {
    const U32 t = a + b;        // below 2 q, and q < 2^31
    return t >= q ? t - q : t;
}
inline U32 signed_part(U32 t, U32 minus, U32 q) { return (t ^ minus) + ((q + 1) & minus); }
inline U32 negate_if(U32 t, U32 minus, U32 q) {
    const U32 other = t ? q - t : 0;
    return (t & ~minus) | (other & minus);
}

// A sum of numbers below 2^62, kept as the sums of their halves.
struct Sum {
    U64 low = 0, high = 0;
    void add(U64 p) {
        low += p & 0xFFFFFFFFu;
        high += p >> 32;
    }
    U64 mod(U64 q) const { return ((high % q) * ((U64{1} << 32) % q) + low % q) % q; }
};

template <bool Inverse, bool Prefetch>
U64 qudit_words(const U64* words, I64 count, const I64* scalars, U32* state, U32 q) {
    Sum sums[2];
    for (I64 i = 0; i < count; ++i) {
        const I64 k = Inverse ? count - 1 - i : i;
        const U64 w = words[k], a = w >> 4 & kMask30, b = w >> 34;
        U64 g = w & 15;
        if constexpr (Prefetch) {
            const U64 ahead = Inverse ? (k >= kAhead ? words[k - kAhead] : 0) : words[k + kAhead];
            SDIM_PAULI_PREFETCH(state + 2 * (ahead >> 4 & kMask30));
            if ((ahead & 15) != 13) SDIM_PAULI_PREFETCH(state + 2 * (ahead >> 34));
        }
        U32* sa = state + 2 * a;
        if (g >= 12) [[unlikely]] {
            if (g == 12) {
                U32* sb = state + 2 * b;
                const U32 x = sa[0], z = sa[1];
                sa[0] = sb[0];
                sa[1] = sb[1];
                sb[0] = x;
                sb[1] = z;
            } else {
                const U64 c = static_cast<U64>(scalars[2 * b + (Inverse ? 1 : 0)]),
                          d = static_cast<U64>(scalars[2 * b + (Inverse ? 0 : 1)]);
                sa[0] = static_cast<U32>(sa[0] * c % q);
                sa[1] = static_cast<U32>(sa[1] * d % q);
            }
            continue;
        }
        if constexpr (Inverse) g ^= 1;
        const Rule& r = kRules.rule[g];
        U32* sb = state + 2 * b;
        const U32 xa = sa[0], za = sa[1], xb = sb[0], zb = sb[1];
        const U64 u = (xa & r.u_xa) | (1 & ~r.u_xa);
        const U32 v = (za & r.v_za) | (xa & r.v_xa) | (xb & r.v_xb);
        sums[r.side].add((u * (v - (U32{v != 0} & r.half))) >> r.half);
        const U32 z = add(za, signed_part((xa & r.z_from_xa) | (zb & r.z_from_zb) | (xb & r.z_from_xb), r.minus_a, q),
                          q);
        // A one-qudit gate has b = a.  It writes b first, unchanged, and then a.
        sb[0] = add(xb, signed_part(xa & r.xb_from_xa, r.minus_b, q), q);
        sb[1] = add(zb, signed_part(xa & r.zb_from_xa, r.minus_b, q), q);
        sa[0] = negate_if((xa & ~r.swap) | (z & r.swap), r.minus_x, q);
        sa[1] = negate_if((z & ~r.swap) | (xa & r.swap), r.minus_z, q);
    }
    return (sums[0].mod(q) + q - sums[1].mod(q)) % q;
}

U64 run_qudits(In<U64> words_, I64 count, Pairs scalars_, State state_, I64 q_, bool inverse) {
    const U64* words = words_.data();
    const I64* scalars = scalars_.data();
    U32* state = state_.data();
    const U32 q = static_cast<U32>(q_);
    if (count < 0 || static_cast<std::size_t>(count + kAhead) > words_.shape(0))
        throw nb::value_error("arrays of the wrong size");
    nb::gil_scoped_release release;
    return run_qudit_words(words, count, scalars, state, static_cast<I64>(state_.shape(0)), q, inverse);
}

}  // namespace

U64 run_qudit_words(const U64* words, I64 count, const I64* scalars, U32* state, I64 n, U32 q, bool inverse) {
    const bool far = n >= kPrefetchQudits;
    if (inverse)
        return far ? qudit_words<true, true>(words, count, scalars, state, q)
                   : qudit_words<true, false>(words, count, scalars, state, q);
    return far ? qudit_words<false, true>(words, count, scalars, state, q)
               : qudit_words<false, false>(words, count, scalars, state, q);
}

void bind_pauli_run(nb::module_& m) {
    m.def("pauli_pack_qubits", &pack_qubits);
    m.def("pauli_pack_qudits", &pack_qudits);
    m.def("pauli_run_qubits", &run_qubits);
    m.def("pauli_run_qudits", &run_qudits);
}

}  // namespace sdim_native
