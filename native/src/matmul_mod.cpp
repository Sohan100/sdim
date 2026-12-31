// The product of two matrices modulo q, exact for every q below 2^31 and every length (sdim/_matmul_mod.py).
//
// Sums of products stay integers until the end, where each entry is reduced once.  There are two loops:
//   wide    32 x 32 -> 64 bit products in 64-bit sums.  As many products as fit are added, and then the upper halves
//           of the sums move to a second sum.
//   narrow  for q up to 2^14: 16-bit entries in pairs, whose products are added in 32 bits.  As many pairs as fit are
//           added, and then the sums move to 64 bits.  Only with AVX2 and AVX-512.
// The right factor is packed once, in panels of a few columns and kDepth steps.  A step is a row of it, or two rows in
// the narrow loop.  Threads share the rows of the left factor.
//
// Within a panel the sums of the even columns come first, then those of the odd ones, as the instructions leave them.
#include "cpu.hpp"
#include "frame_events_shared.hpp"
#include "interrupt.hpp"
#include "run_team.hpp"
#include "u128.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using Matrix = nb::ndarray<const I64, nb::ndim<2>, nb::c_contig, nb::device::cpu, sdim_native::as_given>;
using MatrixOut = nb::ndarray<I64, nb::ndim<2>, nb::c_contig, nb::device::cpu, sdim_native::as_given>;

constexpr I64 kDepth = 256;             // steps of a panel, which then fits the first cache
constexpr I64 kRows = 48;               // rows of the left factor at a time, a multiple of the rows of every tile
constexpr U64 kLow = 0xFFFFFFFFu;

// Adds the products of some rows of `a`, `apart` entries from one to the next, and a panel `b` of `steps` steps to the
// sums low + 2^32 high, whose rows are `stride` apart.  `room`: the steps after which the sums must be emptied.
using Tile = void (*)(const U32* a, I64 apart, const U32* b, I64 steps, I64 room, U64* low, U64* high, I64 stride);

struct Kernel {
    const Tile* tiles;      // tiles[r - 1] takes r rows
    I64 rows, columns;
    bool narrow;
};

constexpr I64 kPlainColumns = 8;

void plain_tile(const U32* a, I64, const U32* b, I64 steps, I64 room, U64* low, U64* high, I64) {
    constexpr I64 kHalf = kPlainColumns / 2;
    U64 sum[kPlainColumns] = {};
    for (I64 k = 0; k < steps;) {
        for (const I64 end = std::min(steps, k + room); k < end; ++k) {
            const U64 x = a[k];
            for (I64 j = 0; j < kPlainColumns; ++j) sum[j] += x * b[k * kPlainColumns + j];
        }
        for (I64 j = 0; j < kPlainColumns; ++j) {
            high[j / 2 + j % 2 * kHalf] += sum[j] >> 32;
            sum[j] &= kLow;
        }
    }
    for (I64 j = 0; j < kPlainColumns; ++j) low[j / 2 + j % 2 * kHalf] += sum[j];
}

constexpr Tile kPlainTiles[] = {plain_tile};

#ifdef SDIM_FE_X86

template <int R>
SDIM_FE_TARGET("avx2")
void wide_avx2(const U32* a, I64 apart, const U32* b, I64 steps, I64 room, U64* low, U64* high, I64 stride) {
    const __m256i mask = _mm256_set1_epi64x(static_cast<long long>(kLow));
    __m256i even[R], odd[R];
    for (int r = 0; r < R; ++r) even[r] = odd[r] = _mm256_setzero_si256();
    for (I64 k = 0; k < steps;) {
        for (const I64 end = std::min(steps, k + room); k < end; ++k) {
            const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 8 * k));
            const __m256i z = _mm256_srli_epi64(y, 32);
            for (int r = 0; r < R; ++r) {
                const __m256i x = _mm256_set1_epi32(static_cast<int>(a[r * apart + k]));
                even[r] = _mm256_add_epi64(even[r], _mm256_mul_epu32(x, y));
                odd[r] = _mm256_add_epi64(odd[r], _mm256_mul_epu32(x, z));
            }
        }
        for (int r = 0; r < R; ++r) {
            __m256i* const h = reinterpret_cast<__m256i*>(high + r * stride);
            _mm256_storeu_si256(h, _mm256_add_epi64(_mm256_loadu_si256(h), _mm256_srli_epi64(even[r], 32)));
            _mm256_storeu_si256(h + 1, _mm256_add_epi64(_mm256_loadu_si256(h + 1), _mm256_srli_epi64(odd[r], 32)));
            even[r] = _mm256_and_si256(even[r], mask);
            odd[r] = _mm256_and_si256(odd[r], mask);
        }
    }
    for (int r = 0; r < R; ++r) {
        __m256i* const l = reinterpret_cast<__m256i*>(low + r * stride);
        _mm256_storeu_si256(l, _mm256_add_epi64(_mm256_loadu_si256(l), even[r]));
        _mm256_storeu_si256(l + 1, _mm256_add_epi64(_mm256_loadu_si256(l + 1), odd[r]));
    }
}

template <int R>
SDIM_FE_TARGET("avx2")
void narrow_avx2(const U32* a, I64 apart, const U32* b, I64 steps, I64 room, U64* low, U64*, I64 stride) {
    const __m256i mask = _mm256_set1_epi64x(static_cast<long long>(kLow));
    for (I64 k = 0; k < steps;) {
        __m256i sum[R];
        for (int r = 0; r < R; ++r) sum[r] = _mm256_setzero_si256();
        for (const I64 end = std::min(steps, k + room); k < end; ++k) {
            const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 8 * k));
            for (int r = 0; r < R; ++r) {
                const __m256i x = _mm256_set1_epi32(static_cast<int>(a[r * apart + k]));
                sum[r] = _mm256_add_epi32(sum[r], _mm256_madd_epi16(x, y));
            }
        }
        for (int r = 0; r < R; ++r) {
            __m256i* const l = reinterpret_cast<__m256i*>(low + r * stride);
            _mm256_storeu_si256(l, _mm256_add_epi64(_mm256_loadu_si256(l), _mm256_and_si256(sum[r], mask)));
            _mm256_storeu_si256(l + 1, _mm256_add_epi64(_mm256_loadu_si256(l + 1), _mm256_srli_epi64(sum[r], 32)));
        }
    }
}

template <int R>
SDIM_FE_TARGET("avx512f,avx512bw")
void wide_avx512(const U32* a, I64 apart, const U32* b, I64 steps, I64 room, U64* low, U64* high, I64 stride) {
    const __m512i mask = _mm512_set1_epi64(static_cast<long long>(kLow));
    __m512i even[R], odd[R];
    for (int r = 0; r < R; ++r) even[r] = odd[r] = _mm512_setzero_si512();
    for (I64 k = 0; k < steps;) {
        for (const I64 end = std::min(steps, k + room); k < end; ++k) {
            const __m512i y = _mm512_loadu_si512(b + 16 * k);
            const __m512i z = _mm512_srli_epi64(y, 32);
            for (int r = 0; r < R; ++r) {
                const __m512i x = _mm512_set1_epi32(static_cast<int>(a[r * apart + k]));
                even[r] = _mm512_add_epi64(even[r], _mm512_mul_epu32(x, y));
                odd[r] = _mm512_add_epi64(odd[r], _mm512_mul_epu32(x, z));
            }
        }
        for (int r = 0; r < R; ++r) {
            U64* const h = high + r * stride;
            _mm512_storeu_si512(h, _mm512_add_epi64(_mm512_loadu_si512(h), _mm512_srli_epi64(even[r], 32)));
            _mm512_storeu_si512(h + 8, _mm512_add_epi64(_mm512_loadu_si512(h + 8), _mm512_srli_epi64(odd[r], 32)));
            even[r] = _mm512_and_si512(even[r], mask);
            odd[r] = _mm512_and_si512(odd[r], mask);
        }
    }
    for (int r = 0; r < R; ++r) {
        U64* const l = low + r * stride;
        _mm512_storeu_si512(l, _mm512_add_epi64(_mm512_loadu_si512(l), even[r]));
        _mm512_storeu_si512(l + 8, _mm512_add_epi64(_mm512_loadu_si512(l + 8), odd[r]));
    }
}

template <int R>
SDIM_FE_TARGET("avx512f,avx512bw")
void narrow_avx512(const U32* a, I64 apart, const U32* b, I64 steps, I64 room, U64* low, U64*, I64 stride) {
    const __m512i mask = _mm512_set1_epi64(static_cast<long long>(kLow));
    for (I64 k = 0; k < steps;) {
        __m512i sum[R];
        for (int r = 0; r < R; ++r) sum[r] = _mm512_setzero_si512();
        for (const I64 end = std::min(steps, k + room); k < end; ++k) {
            const __m512i y = _mm512_loadu_si512(b + 16 * k);
            for (int r = 0; r < R; ++r) {
                const __m512i x = _mm512_set1_epi32(static_cast<int>(a[r * apart + k]));
                sum[r] = _mm512_add_epi32(sum[r], _mm512_madd_epi16(x, y));
            }
        }
        for (int r = 0; r < R; ++r) {
            U64* const l = low + r * stride;
            _mm512_storeu_si512(l, _mm512_add_epi64(_mm512_loadu_si512(l), _mm512_and_si512(sum[r], mask)));
            _mm512_storeu_si512(l + 8, _mm512_add_epi64(_mm512_loadu_si512(l + 8), _mm512_srli_epi64(sum[r], 32)));
        }
    }
}

template <int... R>
constexpr std::array<Tile, sizeof...(R)> wide_avx2_tiles(std::integer_sequence<int, R...>) {
    return {wide_avx2<R + 1>...};
}
template <int... R>
constexpr std::array<Tile, sizeof...(R)> narrow_avx2_tiles(std::integer_sequence<int, R...>) {
    return {narrow_avx2<R + 1>...};
}
template <int... R>
constexpr std::array<Tile, sizeof...(R)> wide_avx512_tiles(std::integer_sequence<int, R...>) {
    return {wide_avx512<R + 1>...};
}
template <int... R>
constexpr std::array<Tile, sizeof...(R)> narrow_avx512_tiles(std::integer_sequence<int, R...>) {
    return {narrow_avx512<R + 1>...};
}
constexpr auto kWideAvx2 = wide_avx2_tiles(std::make_integer_sequence<int, 4>{});
constexpr auto kNarrowAvx2 = narrow_avx2_tiles(std::make_integer_sequence<int, 8>{});
constexpr auto kWideAvx512 = wide_avx512_tiles(std::make_integer_sequence<int, 12>{});
constexpr auto kNarrowAvx512 = narrow_avx512_tiles(std::make_integer_sequence<int, 16>{});

#endif

Kernel kernel_for(Isa isa, U64 q) {
#ifdef SDIM_FE_X86
    const bool narrow = q <= U64{1} << 14;
    if (isa == Isa::avx512)
        return narrow ? Kernel{kNarrowAvx512.data(), 16, 16, true} : Kernel{kWideAvx512.data(), 12, 16, false};
    if (isa == Isa::avx2)
        return narrow ? Kernel{kNarrowAvx2.data(), 8, 8, true} : Kernel{kWideAvx2.data(), 4, 8, false};
#endif
    (void)isa, (void)q;
    return {kPlainTiles, 1, kPlainColumns, false};
}

U64 mul_high(U64 a, U64 b) { return static_cast<U64>(static_cast<U128>(a) * static_cast<U128>(b) >> 64); }

// x mod q for any x, without a division.
struct Remainder {
    U64 q, inverse;
    explicit Remainder(U64 q_) : q(q_), inverse(~U64{0} / q_) {}
    U64 operator()(U64 x) const {
        U64 r = x - mul_high(x, inverse) * q;       // the quotient is at most one too small
        return r >= q ? r - q : r;
    }
};

struct Product {
    const I64 *a, *b;
    I64 m, n, p;
    U64 q;
    I64* out;
    Kernel kernel;

    I64 terms() const { return kernel.narrow ? 2 : 1; }                         // rows of b in a step
    I64 steps() const { return (n + terms() - 1) / terms(); }
    I64 width() const { return (p + kernel.columns - 1) / kernel.columns * kernel.columns; }

    // The steps that fit between two times that the sums are emptied.
    I64 room() const {
        const U64 square = (q - 1) * (q - 1);
        const U64 most = kernel.narrow ? kLow / (2 * square) : (~U64{0} - kLow) / square;
        return static_cast<I64>(std::min<U64>(most, U64{1} << 30));
    }

    // Steps first .. end of b, as panels one after the other.
    void pack_right(U32* packed, I64 first, I64 end) const {
        const I64 columns = kernel.columns, count = end - first;
        U32* const to = packed + first * width();
        for (I64 k = first; k < end; ++k)
            for (I64 term = 0; term < terms(); ++term) {
                const I64 row = k * terms() + term;
                if (row >= n) break;
                const I64* const from = b + row * p;
                for (I64 j = 0; j < p; j += columns) {
                    U32* const at = to + j * count + (k - first) * columns;
                    const I64 some = std::min(columns, p - j);
                    if (term == 0)
                        for (I64 c = 0; c < some; ++c) at[c] = static_cast<U32>(from[j + c]);
                    else
                        for (I64 c = 0; c < some; ++c) at[c] |= static_cast<U32>(from[j + c]) << 16;
                }
            }
    }

    void pack_left(U32* packed, I64 row, I64 rows, I64 first, I64 end) const {
        for (I64 r = 0; r < rows; ++r) {
            const I64* const from = a + (row + r) * n;
            U32* const to = packed + r * kDepth;
            if (!kernel.narrow) {
                for (I64 k = first; k < end; ++k) to[k - first] = static_cast<U32>(from[k]);
                continue;
            }
            const I64 pairs = std::min(end, n / 2);
            for (I64 k = first; k < pairs; ++k)
                to[k - first] = static_cast<U32>(from[2 * k]) | static_cast<U32>(from[2 * k + 1]) << 16;
            if (pairs < end) to[pairs - first] = static_cast<U32>(from[2 * pairs]);
        }
    }

    // Rows row .. row + rows of the product.  `sums` has 2 rows width() integers, `left` rows kDepth.
    void multiply(const U32* packed, I64 row, I64 rows, U32* left, U64* sums) const {
        const I64 wide = width(), columns = kernel.columns, all = steps(), most = room();
        U64 *const low = sums, *const high = sums + rows * wide;
        std::fill(sums, sums + 2 * rows * wide, U64{0});
        for (I64 first = 0; first < all; first += kDepth) {
            const I64 end = std::min(all, first + kDepth);
            pack_left(left, row, rows, first, end);
            for (I64 j = 0; j < wide; j += columns) {
                const U32* const panel = packed + first * wide + j * (end - first);
                for (I64 r = 0; r < rows; r += kernel.rows)
                    kernel.tiles[std::min(kernel.rows, rows - r) - 1](left + r * kDepth, kDepth, panel, end - first, most,
                                                                      low + r * wide + j, high + r * wide + j, wide);
            }
        }
        const Remainder mod(q);
        const U64 shift = (U64{1} << 32) % q;
        const I64 half = columns / 2;
        for (I64 r = 0; r < rows; ++r) {
            I64* const to = out + (row + r) * p;
            for (I64 j = 0; j < p; ++j) {
                const I64 at = r * wide + j / columns * columns + j % columns / 2 + j % 2 * half;
                U64 value = mod(low[at]);
                if (!kernel.narrow) value = mod(mod(high[at]) * shift + value);
                to[j] = static_cast<I64>(value);
            }
        }
    }
};

bool in_range(const I64* values, I64 count, U64 q) {
    U64 all = 0, below = ~U64{0};           // of numbers from 0 to q - 1 only the second has the upper bit
    for (I64 i = 0; i < count; ++i) {
        const U64 v = static_cast<U64>(values[i]);
        all |= v;
        below &= v - q;
    }
    return count == 0 || (!(all >> 63) && below >> 63);
}

void matmul_mod(Matrix a, Matrix b, I64 q, MatrixOut out, int threads, const char* isa_name) {
    Isa isa;
    if (!isa_from_name(isa_name, isa) || !isa_supported(isa))
        throw std::invalid_argument("this CPU or build has no kernels for this isa");
    if (q < 2 || q >= I64{1} << 31) throw std::invalid_argument("q must be from 2 to 2**31 - 1");
    const I64 m = static_cast<I64>(a.shape(0)), n = static_cast<I64>(a.shape(1)), p = static_cast<I64>(b.shape(1));
    if (static_cast<I64>(b.shape(0)) != n || static_cast<I64>(out.shape(0)) != m || static_cast<I64>(out.shape(1)) != p)
        throw std::invalid_argument("the shapes of the matrices do not fit");
    for (const void* at : {static_cast<const void*>(a.data()), static_cast<const void*>(b.data()),
                           static_cast<const void*>(out.data())})
        if (reinterpret_cast<std::uintptr_t>(at) % 8) throw std::invalid_argument("the matrices must be aligned");
    const Product work{a.data(), b.data(), m, n, p, static_cast<U64>(q), out.data(), kernel_for(isa, static_cast<U64>(q))};

    nb::gil_scoped_release release;
    if (!in_range(work.a, m * n, work.q) || !in_range(work.b, n * p, work.q))
        throw std::invalid_argument("the entries must be from 0 to q - 1");
    if (m == 0 || p == 0) return;
    const CountedRun counted;
    threads = std::max(1, threads / std::max(1, CountedRun::count()));
    RunTeam<> team(static_cast<int>(std::min<I64>(threads, (m + kRows - 1) / kRows)));
    std::vector<U32> packed(static_cast<std::size_t>(work.steps() * work.width()));
    team.each(work.steps(), kDepth, [&](int, I64 first, I64 end) {
        // One thread gets all steps at once.
        for (; first < end; first += kDepth) work.pack_right(packed.data(), first, std::min(end, first + kDepth));
    });
    struct Room {
        std::vector<U32> left;
        std::vector<U64> sums;
    };
    std::vector<Room> rooms(static_cast<std::size_t>(team.size()));
    Interrupt interrupt;
    team.each(m, kRows, [&](int thread, I64 first, I64 end) {
        Room& room = rooms[static_cast<std::size_t>(thread)];
        if (room.left.empty()) {
            const I64 rows = std::min(m, kRows);
            room.left.resize(static_cast<std::size_t>(rows * kDepth));
            room.sums.resize(static_cast<std::size_t>(2 * rows * work.width()));
        }
        for (; first < end; first += kRows) {
            if (thread == 0) interrupt(1000);
            work.multiply(packed.data(), first, std::min(kRows, end - first), room.left.data(), room.sums.data());
        }
    });
}

}  // namespace

void bind_matmul_mod(nb::module_& m) {
    using namespace nb::literals;
    m.def("matmul_mod", &matmul_mod, "a"_a.noconvert(), "b"_a.noconvert(), "q"_a, "out"_a.noconvert(), "threads"_a, "isa"_a);
}

}  // namespace sdim_native
