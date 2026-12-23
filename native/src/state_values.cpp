// Expectation values of Paulis in a stabilizer state whose rows are kept packed, and gates on these rows
// (see sdim/_state_values.py).
//
// The rows go by qudit: X and Z powers of the n stabilizers, then those of the n destabilizers.  A gate changes the
// rows of its qudits and the phases.  The commutators of a Pauli with all generators are a sum of rows.
#include "cpu.hpp"
#include "frame_events_shared.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

// Lambdas have to be inlined too, for the instruction set of the function around them.
#if defined(__GNUC__) || defined(__clang__)
#define SDIM_VALUES_LAMBDA __attribute__((always_inline))
#else
#define SDIM_VALUES_LAMBDA
#endif

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;

template <class Job>
void run_plain(const Job& job) {
    job.run();
}
#ifdef SDIM_FE_X86
template <class Job>
SDIM_FE_TARGET("avx2")
void run_avx2(const Job& job) {
    job.run();
}
template <class Job>
SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl")
void run_avx512(const Job& job) {
    job.run();
}
#endif

template <class Job>
void run_job(const Job& job, const char* isa_name) {
    Isa isa;
    if (!isa_from_name(isa_name, isa) || !isa_supported(isa))
        throw std::invalid_argument("this CPU or build has no kernels for this isa");
    nb::gil_scoped_release release;
#ifdef SDIM_FE_X86
    if (isa == Isa::avx512) return run_avx512(job);
    if (isa == Isa::avx2) return run_avx2(job);
#endif
    run_plain(job);
}

// ---------------------------------------------------------------------------------------------- q = 2
// rows[4 a + part] has ceil(n / 64) words, for part = x, z of the stabilizers, x, z of the destabilizers.
// phases has the bits 0 and 1 of the phases of the stabilizers, and then those of the destabilizers.

struct PackBits {
    const I64* blocks[4];
    const I64* phase[2];
    I64 n;
    U64 *rows, *phases;

    SDIM_FE_INLINE void pack(const I64* in, U64* out, int shift) const {
        for (I64 first = 0; first < n; first += 64) {
            const I64 count = std::min<I64>(64, n - first);
            U64 word = 0;
            for (I64 i = 0; i < count; ++i) word |= (static_cast<U64>(in[first + i]) >> shift & 1) << i;
            out[first >> 6] = word;
        }
    }

    SDIM_FE_INLINE void run() const {
        const I64 words = (n + 63) / 64;
        for (I64 a = 0; a < n; ++a)
            for (I64 part = 0; part < 4; ++part) pack(blocks[part] + a * n, rows + (4 * a + part) * words, 0);
        for (I64 half = 0; half < 2; ++half)
            for (int plane = 0; plane < 2; ++plane) pack(phase[half], phases + (2 * half + plane) * words, plane);
    }
};

struct BitValues {
    const U64 *rows, *phases;
    I64 n;
    const U64 *px, *pz;         // the Paulis, qubit a at bit a
    const I64* phase;
    I64 count;
    I64* out;

    SDIM_FE_INLINE void run() const {
        const I64 words = (n + 63) / 64;
        std::vector<U64> space(static_cast<std::size_t>(4 * words));
        U64 *const anti = space.data(), *const chosen = anti + words, *const pairs = chosen + words,
            *const prefix = pairs + words;
        for (I64 k = 0; k < count; ++k) {
            const U64 *const x = px + k * words, *const z = pz + k * words;
            std::fill(space.begin(), space.end(), 0);
            for (I64 v = 0; v < words; ++v)
                for (U64 left = x[v] | z[v]; left; left &= left - 1) {
                    const int b = std::countr_zero(left);
                    const U64 *const row = rows + 4 * (64 * v + b) * words;
                    const U64 has_x = U64{0} - (x[v] >> b & 1), has_z = U64{0} - (z[v] >> b & 1);
                    for (I64 w = 0; w < words; ++w) anti[w] ^= (row[w] & has_z) ^ (row[words + w] & has_x);
                    for (I64 w = 0; w < words; ++w)
                        chosen[w] ^= (row[2 * words + w] & has_z) ^ (row[3 * words + w] & has_x);
                }
            U64 any = 0;
            for (I64 w = 0; w < words; ++w) any |= anti[w];
            if (any) {
                out[k] = -1;
                continue;
            }
            // The product of the chosen stabilizers in their order.  Its sign has the pairs g < h with a Z of g and
            // an X of h on the same qubit.
            U64 total = 0, odd = 0;
            for (I64 w = 0; w < words; ++w) {
                total += static_cast<U64>(std::popcount(phases[w] & chosen[w]));
                total += 2 * static_cast<U64>(std::popcount(phases[words + w] & chosen[w]));
            }
            for (I64 a = 0; a < n; ++a) {
                const U64 *const row = rows + 4 * a * words;
                for (I64 w = 0; w < words; ++w) {
                    U64 y = row[words + w] & chosen[w];
                    y ^= y << 1;
                    y ^= y << 2;
                    y ^= y << 4;
                    y ^= y << 8;
                    y ^= y << 16;
                    y ^= y << 32;
                    prefix[w] = y;
                    pairs[w] ^= row[w] & chosen[w] & (y << 1);
                }
                U64 before = 0;
                for (I64 w = 0; w < words; ++w) {
                    odd ^= row[w] & chosen[w] & before;
                    before ^= U64{0} - (prefix[w] >> 63);
                }
            }
            for (I64 w = 0; w < words; ++w) odd ^= pairs[w];
            total += 2 * static_cast<U64>(std::popcount(odd) & 1);
            out[k] = static_cast<I64>((static_cast<U64>(phase[k]) - total) & 3);
        }
    }
};

struct GateList {
    const I64 *ends, *kinds, *qudits, *targets;     // rows of operations with one kind each
    I64 count;
    const I64* pair;                                // per kind, 1 for a gate on two qudits
};

// table[16 kind + p] is what a gate makes of the pattern p = x_a + 2 z_a + 4 x_b + 8 z_b, plus 16 times the phase.
struct BitGates {
    GateList gates;
    const U8* table;
    I64 n;
    U64 *rows, *phases;

    SDIM_FE_INLINE void run() const {
        const I64 words = (n + 63) / 64;
        for (I64 r = 0, i = 0; r < gates.count; ++r) {
            const I64 kind = gates.kinds[r];
            for (; i < gates.ends[r]; ++i)
                for (I64 half = 0; half < 2; ++half) {
                    U64 *const a = rows + (4 * gates.qudits[i] + 2 * half) * words, *const p = phases + 2 * half * words;
                    if (gates.pair[kind])
                        apply<4>(table + 16 * kind, a, rows + (4 * gates.targets[i] + 2 * half) * words, p, words);
                    else
                        apply<2>(table + 16 * kind, a, a, p, words);
                }
        }
    }

    template <int kParts>
    static SDIM_FE_INLINE void apply(const U8* table, U64* a, U64* b, U64* phase, I64 words) {
        U64 made[1 << kParts][kParts + 2];
        for (int p = 0; p < 1 << kParts; ++p) {
            for (int j = 0; j < kParts; ++j) made[p][j] = U64{0} - (table[p] >> j & U64{1});
            for (int j = 0; j < 2; ++j) made[p][kParts + j] = U64{0} - (table[p] >> (4 + j) & U64{1});
        }
        for (I64 w = 0; w < words; ++w) {
            U64 old[4] = {a[w], a[words + w], 0, 0};
            if constexpr (kParts == 4) {
                old[2] = b[w];
                old[3] = b[words + w];
            }
            U64 now[kParts + 2] = {};
            for (int p = 1; p < 1 << kParts; ++p) {
                U64 here = ~U64{0};
                for (int j = 0; j < kParts; ++j) here &= p >> j & 1 ? old[j] : ~old[j];
                for (int j = 0; j < kParts + 2; ++j) now[j] |= here & made[p][j];
            }
            a[w] = now[0];
            a[words + w] = now[1];
            if constexpr (kParts == 4) {
                b[w] = now[2];
                b[words + w] = now[3];
            }
            const U64 carry = phase[w] & now[kParts];
            phase[w] ^= now[kParts];
            phase[words + w] ^= now[kParts + 1] ^ carry;
        }
    }
};

// ---------------------------------------------------------------------------------------------- odd q
// The same rows with a number for each generator.  phases counts from the Weyl operators.

// c v mod q for v < 2^32, with a quotient that is at most one too small.
struct Times {
    U64 c, quotient, q;
    Times(U64 c_, U64 q_) : c(c_), quotient((c_ << 32) / q_), q(q_) {}
    SDIM_FE_INLINE U64 operator()(U64 v) const {
        const U64 r = v * c - (v * quotient >> 32) * q;
        return r >= q ? r - q : r;
    }
};

template <class T>
struct PackResidues {
    const I64* blocks[4];
    const I64* phase[2];
    I64 n;
    U64 q;
    T* rows;
    I64* phases;

    SDIM_FE_INLINE void run() const {
        const I64 modulus = static_cast<I64>(q);
        for (I64 a = 0; a < n; ++a)
            for (I64 part = 0; part < 4; ++part) {
                const I64* const in = blocks[part] + a * n;
                T* const out = rows + (4 * a + part) * n;
                U64 bad = 0;
                for (I64 g = 0; g < n; ++g) {
                    out[g] = static_cast<T>(in[g]);
                    bad |= static_cast<U64>(static_cast<U64>(in[g]) >= q);
                }
                if (!bad) continue;
                for (I64 g = 0; g < n; ++g) {
                    const I64 r = in[g] % modulus;
                    out[g] = static_cast<T>(r < 0 ? r + modulus : r);
                }
            }
        std::vector<U64> low(static_cast<std::size_t>(n)), high(static_cast<std::size_t>(n));
        for (I64 half = 0; half < 2; ++half) {
            std::fill(low.begin(), low.end(), 0);
            std::fill(high.begin(), high.end(), 0);
            for (I64 a = 0; a < n; ++a) {
                const T *const x = rows + (4 * a + 2 * half) * n, *const z = x + n;
                for (I64 g = 0; g < n; ++g) {
                    const U64 product = static_cast<U64>(x[g]) * z[g];
                    low[g] += product & 0xFFFFFFFFu;
                    high[g] += product >> 32;
                }
            }
            for (I64 g = 0; g < n; ++g) {
                const U64 sum = (low[g] % q + (high[g] % q << 32) % q) % q;
                I64 p = phase[half][g] % modulus;
                if (p < 0) p += modulus;
                phases[half * n + g] = static_cast<I64>((static_cast<U64>(p) + (q - sum) * ((q + 1) / 2)) % q);
            }
        }
    }
};

template <class T>
struct ResidueValues {
    const T* rows;
    const I64* phases;
    I64 n;
    U64 q;
    const T *px, *pz;
    const I64* phase;           // from the Weyl operators
    I64 count;
    I64* out;

    using Sum = std::conditional_t<sizeof(T) == 1, U32, U64>;
    static constexpr U64 kSmall = 32;

    // The commutators b x - a z with the generators of one half, mod q.
    SDIM_FE_INLINE void large_commutators(const T* x, const T* z, I64 half, Sum* low, Sum* high, U64* made) const {
        std::fill(low, low + n, Sum{0});
        std::fill(high, high + n, Sum{0});
        I64 since = 0;
        for (I64 a = 0; a < n; ++a) {
            if (!x[a] && !z[a]) continue;
            const T *const rx = rows + (4 * a + 2 * half) * n, *const rz = rx + n;
            const Sum b = z[a], c = static_cast<Sum>(x[a] ? q - x[a] : 0);
            if constexpr (sizeof(T) < 4) {
                for (I64 g = 0; g < n; ++g) low[g] += b * rx[g] + c * rz[g];
                if (sizeof(T) == 1 && ++since == 100000) {
                    for (I64 g = 0; g < n; ++g) low[g] = static_cast<Sum>(low[g] % q);
                    since = 0;
                }
            } else {
                for (I64 g = 0; g < n; ++g) {
                    const U64 one = b * rx[g], two = c * rz[g];
                    low[g] += (one & 0xFFFFFFFFu) + (two & 0xFFFFFFFFu);
                    high[g] += (one >> 32) + (two >> 32);
                }
            }
        }
        for (I64 g = 0; g < n; ++g) {
            if constexpr (sizeof(T) < 4)
                made[g] = low[g] % static_cast<Sum>(q);
            else
                made[g] = (low[g] % q + (high[g] % q << 32) % q) % q;
        }
    }

    // The same for a small q.  The rows with the same factor go into one sum of bytes, which is emptied before it can
    // overflow.
    SDIM_FE_INLINE void small_commutators(const T* x, const T* z, I64 half, U8* bytes, U32* low, U64* made) const {
        const I64 most = 255 / static_cast<I64>(q - 1);
        I64 held[kSmall] = {};
        std::fill(bytes, bytes + static_cast<I64>(q) * n, U8{0});
        std::fill(low, low + n, U32{0});
        const auto empty = [&](U64 factor) SDIM_VALUES_LAMBDA {
            U8* const sum = bytes + static_cast<I64>(factor) * n;
            for (I64 g = 0; g < n; ++g) low[g] += static_cast<U32>(factor) * sum[g];
            std::fill(sum, sum + n, U8{0});
            held[factor] = 0;
        };
        const auto put = [&](U64 factor, const T* row) SDIM_VALUES_LAMBDA {
            if (factor == 0) return;
            if (held[factor] == most) empty(factor);
            ++held[factor];
            U8* const sum = bytes + static_cast<I64>(factor) * n;
            for (I64 g = 0; g < n; ++g) sum[g] = static_cast<U8>(sum[g] + row[g]);
        };
        for (I64 a = 0; a < n; ++a) {
            const T* const row = rows + (4 * a + 2 * half) * n;
            put(z[a], row);
            put(x[a] ? q - x[a] : 0, row + n);
        }
        for (U64 factor = 1; factor < q; ++factor)
            if (held[factor]) empty(factor);
        for (I64 g = 0; g < n; ++g) made[g] = low[g] % static_cast<U32>(q);
    }

    SDIM_FE_INLINE void run() const {
        std::vector<Sum> low(static_cast<std::size_t>(n)), high(static_cast<std::size_t>(n));
        std::vector<U64> made(static_cast<std::size_t>(n));
        std::vector<U8> bytes(q < kSmall ? static_cast<std::size_t>(static_cast<I64>(q) * n) : 0);
        const auto commutators = [&](const T* x, const T* z, I64 half) SDIM_VALUES_LAMBDA {
            if constexpr (sizeof(T) == 1)
                if (q < kSmall) return small_commutators(x, z, half, bytes.data(), low.data(), made.data());
            large_commutators(x, z, half, low.data(), high.data(), made.data());
        };
        for (I64 k = 0; k < count; ++k) {
            const T *const x = px + k * n, *const z = pz + k * n;
            commutators(x, z, 0);
            U64 any = 0;
            for (I64 g = 0; g < n; ++g) any |= made[g];
            if (any) {
                out[k] = -1;
                continue;
            }
            // The stabilizers commute, so that the phases of their powers add up.
            commutators(x, z, 1);
            U64 total = 0;
            for (I64 g = 0; g < n; ++g)
                if (made[g]) total = (total + made[g] * static_cast<U64>(phases[g])) % q;
            out[k] = static_cast<I64>((static_cast<U64>(phase[k]) + q - total) % q);
        }
    }
};

// matrices[16 kind + 4 j + k] is the power of part k in the new part j, and shifts[4 kind + k] its weight in the phase.
template <class T>
struct ResidueGates {
    GateList gates;
    const I64 *matrices, *shifts;
    I64 n;
    U64 q;
    T* rows;
    I64* phases;

    SDIM_FE_INLINE void add(const T* in, U64 c, U32* sum) const {
        const U32 m = static_cast<U32>(q);
        if (c == 0) return;
        if (c == 1) {
            for (I64 g = 0; g < n; ++g) {
                const U32 s = sum[g] + in[g];
                sum[g] = s >= m ? s - m : s;
            }
        } else if (c == q - 1) {
            for (I64 g = 0; g < n; ++g) {
                const U32 s = sum[g] + m - in[g];
                sum[g] = s >= m ? s - m : s;
            }
        } else {
            const Times times(c, q);
            for (I64 g = 0; g < n; ++g) {
                const U32 s = sum[g] + static_cast<U32>(times(in[g]));
                sum[g] = s >= m ? s - m : s;
            }
        }
    }

    SDIM_FE_INLINE void run() const {
        std::vector<U32> made(static_cast<std::size_t>(5 * n));
        for (I64 r = 0, i = 0; r < gates.count; ++r) {
            const I64 kind = gates.kinds[r], parts = gates.pair[kind] ? 4 : 2;
            const I64 *const matrix = matrices + 16 * kind, *const shift = shifts + 4 * kind;
            for (; i < gates.ends[r]; ++i)
                for (I64 half = 0; half < 2; ++half) {
                    T* at[4];
                    for (I64 k = 0; k < parts; ++k)
                        at[k] = rows + (4 * (k < 2 ? gates.qudits[i] : gates.targets[i]) + 2 * half + (k & 1)) * n;
                    std::fill(made.begin(), made.end(), 0);
                    bool moved = false;
                    for (I64 k = 0; k < parts; ++k) {
                        moved |= shift[k] != 0;
                        add(at[k], static_cast<U64>(shift[k]), made.data() + 4 * n);
                        for (I64 j = 0; j < parts; ++j)
                            add(at[k], static_cast<U64>(matrix[4 * j + k]), made.data() + j * n);
                    }
                    for (I64 j = 0; j < parts; ++j) {
                        const U32* const from = made.data() + j * n;
                        for (I64 g = 0; g < n; ++g) at[j][g] = static_cast<T>(from[g]);
                    }
                    if (!moved) continue;
                    I64* const p = phases + half * n;
                    const I64 modulus = static_cast<I64>(q);
                    for (I64 g = 0; g < n; ++g) {
                        const I64 s = p[g] + made[static_cast<std::size_t>(4 * n + g)];
                        p[g] = s >= modulus ? s - modulus : s;
                    }
                }
        }
    }
};

// ---------------------------------------------------------------------------------------------- Python

template <class T, int D = 1>
using In = nb::ndarray<const T, nb::ndim<D>, nb::c_contig, nb::device::cpu>;
template <class T, int D = 1>
using InOut = nb::ndarray<T, nb::ndim<D>, nb::c_contig, nb::device::cpu>;

void need(bool good) {
    if (!good) throw std::invalid_argument("the arrays do not belong together");
}

template <class T>
I64 size(const T& array, int axis = 0) {
    return static_cast<I64>(array.shape(static_cast<std::size_t>(axis)));
}

template <class T>
void need_shape(const T& array, I64 rows, I64 columns) {
    need(size(array) == rows && size(array, 1) == columns);
}

using Block = In<I64, 2>;

void need_blocks(const Block& x, const Block& z, const Block& dx, const Block& dz, const In<I64>& p, const In<I64>& dp) {
    const I64 n = size(p);
    for (const Block* block : {&x, &z, &dx, &dz}) need_shape(*block, n, n);
    need(size(dp) == n);
}

void state_pack_qubits(Block x, Block z, In<I64> p, Block dx, Block dz, In<I64> dp, InOut<U64, 2> rows,
                       InOut<U64, 2> phases, const char* isa) {
    const I64 n = size(p), words = (n + 63) / 64;
    need_blocks(x, z, dx, dz, p, dp);
    need_shape(rows, 4 * n, words);
    need_shape(phases, 4, words);
    run_job(PackBits{{x.data(), z.data(), dx.data(), dz.data()}, {p.data(), dp.data()}, n, rows.data(), phases.data()},
            isa);
}

template <class T>
void state_pack_qudits(Block x, Block z, In<I64> p, Block dx, Block dz, In<I64> dp, U64 q, InOut<T, 2> rows,
                       InOut<I64, 2> phases, const char* isa) {
    const I64 n = size(p);
    need_blocks(x, z, dx, dz, p, dp);
    need(q > 2 && q < U64{1} << 31 && q - 1 <= static_cast<T>(-1));
    need_shape(rows, 4 * n, n);
    need_shape(phases, 2, n);
    run_job(PackResidues<T>{{x.data(), z.data(), dx.data(), dz.data()}, {p.data(), dp.data()}, n, q, rows.data(),
                            phases.data()},
            isa);
}

void state_values_qubits(In<U64, 2> rows, In<U64, 2> phases, I64 n, In<U64, 2> px, In<U64, 2> pz, In<I64> phase,
                         InOut<I64> out, const char* isa) {
    const I64 words = (n + 63) / 64, count = size(phase);
    need(n >= 0 && size(out) == count);
    need_shape(rows, 4 * n, words);
    need_shape(phases, 4, words);
    need_shape(px, count, words);
    need_shape(pz, count, words);
    for (I64 k = 0; k < count && n % 64; ++k)
        need(!((px.data()[(k + 1) * words - 1] | pz.data()[(k + 1) * words - 1]) >> (n % 64)));
    run_job(BitValues{rows.data(), phases.data(), n, px.data(), pz.data(), phase.data(), count, out.data()}, isa);
}

template <class T>
void state_values_qudits(In<T, 2> rows, In<I64, 2> phases, U64 q, In<T, 2> px, In<T, 2> pz, In<I64> phase,
                         InOut<I64> out, const char* isa) {
    const I64 n = size(phases, 1), count = size(phase);
    need(q > 2 && q < U64{1} << 31 && q - 1 <= static_cast<T>(-1) && size(out) == count);
    need_shape(rows, 4 * n, n);
    need_shape(phases, 2, n);
    need_shape(px, count, n);
    need_shape(pz, count, n);
    run_job(ResidueValues<T>{rows.data(), phases.data(), n, q, px.data(), pz.data(), phase.data(), count, out.data()},
            isa);
}

// Whether all operations are on qudits of the state, two different ones for a pair.
bool gates_fit(const In<I64>& ends, const In<I64>& kinds, const In<I64>& qudits, const In<I64>& targets,
               const In<I64>& pair, I64 n) {
    need(size(ends) == size(kinds) && size(qudits) == size(targets));
    I64 i = 0;
    for (I64 r = 0; r < size(ends); ++r) {
        const I64 kind = kinds.data()[r];
        need(ends.data()[r] >= i && ends.data()[r] <= size(qudits) && kind >= 0 && kind < size(pair));
        for (; i < ends.data()[r]; ++i) {
            const I64 a = qudits.data()[i], b = targets.data()[i];
            if (a < 0 || a >= n || (pair.data()[kind] && (b < 0 || b >= n || a == b))) return false;
        }
    }
    return true;
}

bool state_gates_qubits(In<I64> ends, In<I64> kinds, In<I64> qudits, In<I64> targets, In<I64> pair, In<U8, 2> table,
                        I64 n, InOut<U64, 2> rows, InOut<U64, 2> phases, const char* isa) {
    need(n >= 0);
    need_shape(table, size(pair), 16);
    need_shape(rows, 4 * n, (n + 63) / 64);
    need_shape(phases, 4, (n + 63) / 64);
    if (!gates_fit(ends, kinds, qudits, targets, pair, n)) return false;
    run_job(BitGates{{ends.data(), kinds.data(), qudits.data(), targets.data(), size(ends), pair.data()}, table.data(), n,
                     rows.data(), phases.data()},
            isa);
    return true;
}

template <class T>
bool state_gates_qudits(In<I64> ends, In<I64> kinds, In<I64> qudits, In<I64> targets, In<I64> pair, In<I64, 2> matrices,
                        In<I64, 2> shifts, U64 q, InOut<T, 2> rows, InOut<I64, 2> phases, const char* isa) {
    const I64 n = size(phases, 1);
    need(q > 2 && q < U64{1} << 31 && q - 1 <= static_cast<T>(-1));
    need_shape(matrices, size(pair), 16);
    need_shape(shifts, size(pair), 4);
    need_shape(rows, 4 * n, n);
    need_shape(phases, 2, n);
    if (!gates_fit(ends, kinds, qudits, targets, pair, n)) return false;
    run_job(ResidueGates<T>{{ends.data(), kinds.data(), qudits.data(), targets.data(), size(ends), pair.data()},
                            matrices.data(), shifts.data(), n, q, rows.data(), phases.data()},
            isa);
    return true;
}

template <class T>
void bind_qudits(nb::module_& m) {
    m.def("state_pack_qudits", &state_pack_qudits<T>);
    m.def("state_values_qudits", &state_values_qudits<T>);
    m.def("state_gates_qudits", &state_gates_qudits<T>);
}

}  // namespace

void bind_state_values(nb::module_& m) {
    m.def("state_pack_qubits", &state_pack_qubits);
    m.def("state_values_qubits", &state_values_qubits);
    m.def("state_gates_qubits", &state_gates_qubits);
    bind_qudits<U8>(m);
    bind_qudits<std::uint16_t>(m);
    bind_qudits<U32>(m);
}

}  // namespace sdim_native
