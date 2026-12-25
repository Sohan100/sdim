// Shots of a circuit from its records as affine forms of uniform symbols (symbol_run.cpp): a block of shots
// draws the symbols, and each record is a sum of a few of them.  sdim/_symbol_run.py has the numba twin.
//
// The symbols are the fills of docs/design/measurement-records.md: symbol f belongs to random record f, and a group of 64
// shots takes it from the generator with the number group * blocks + f / 1024.  So shot s depends on the key and s
// only, and it is the shot that record_rows.cpp gives.  At q = 2 a row of symbols is a bit per shot, otherwise an
// integer per shot.  Up to kWords groups go through the records at once.
#include "frame_events_shared.hpp"
#include "frame_small.hpp"
#include "symbol_draws.hpp"
#include "lengths.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;

constexpr I64 kWords = 8;               // groups of 64 shots
constexpr I64 kShots = 64 * kWords;
constexpr I64 kLastShot = std::numeric_limits<I64>::max() - kShots + 1;      // the end of the block of a shot below is an I64
constexpr I64 kFillBlock = 1024;        // symbols of one generator

struct ShotJob {
    U32 q;
    U64 key, gamma;
    I64 digit_words;        // the words that hold the 64 values of a symbol at q > 2
    I64 first, last, records, symbols;
    const I64* constant;
    const I64* start;
    const std::int32_t* symbol;
    const I64* coef;
    U8* out;
    I64 stride;             // bytes from shot to shot
    bool packed;            // at q = 2, eight records per byte, the first in the lowest bit
};

// Eight interleaved xoshiro256++ generators, as in record_rows.cpp.
struct Generators {
    U64 s[4][8];

    static U64 mix(U64 x) {
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    SDIM_FE_INLINE void seed(const ShotJob& J, I64 group, I64 symbol) {
        const I64 blocks = (J.symbols + kFillBlock - 1) / kFillBlock;
        const U64 first = (U64{6} << 61) + 32 * static_cast<U64>(group * blocks + symbol / kFillBlock);
        for (int j = 0; j < 8; ++j)
            for (int i = 0; i < 4; ++i) s[i][j] = mix(J.key + (first + static_cast<U64>(4 * j + i + 1)) * J.gamma);
    }
    SDIM_FE_INLINE void step(U64* out) {
        for (int j = 0; j < 8; ++j) {
            const U64 r = s[0][j] + s[3][j];
            out[j] = ((r << 23) | (r >> 41)) + s[0][j];
            const U64 t = s[1][j] << 17;
            s[2][j] ^= s[0][j];
            s[3][j] ^= s[1][j];
            s[1][j] ^= s[2][j];
            s[0][j] ^= s[3][j];
            s[2][j] ^= t;
            s[3][j] = (s[3][j] << 45) | (s[3][j] >> 19);
        }
    }
};

// --------------------------------------------------------------------------------------------
// q = 2

// The 64 x 64 bits of rows kUsed * i + w for each w, transposed.
template <I64 kUsed>
SDIM_FE_INLINE void transpose(U64* rows) {
    U64 m = 0x00000000FFFFFFFFull;
    for (int j = 32; j != 0; j >>= 1, m ^= m << j)
        for (int k = 0; k < 64; k += 2 * j)
            for (int i = k; i < k + j; ++i)
                for (I64 w = 0; w < kUsed; ++w) {
                    U64 &a = rows[kUsed * i + w], &b = rows[kUsed * (i + j) + w];
                    const U64 t = ((a >> j) ^ b) & m;
                    a ^= t << j;
                    b ^= t;
                }
}

struct SpreadTable {
    U64 byte[256];
    constexpr SpreadTable() : byte() {
        for (int v = 0; v < 256; ++v)
            for (int j = 0; j < 8; ++j)
                if (v >> j & 1) byte[v] |= U64{1} << (8 * j);
    }
};
constexpr SpreadTable kSpread;

// Tiles of 64 records that are written at once, a cache line of bits per shot.
constexpr I64 kGroup = 8;

// `groups` groups from `group` on, at most kUsed.  symbols has room for 8 symbols more.
template <I64 kUsed>
void bits_block(const ShotJob& J, I64 group, I64 groups, U64* symbols, U64* tiles) {
    if (groups < kUsed) std::fill(symbols, symbols + kUsed * J.symbols, 0);
    for (I64 g = 0; g < groups; ++g) {
        Generators draw;
        for (I64 f = 0; f < J.symbols; f += 8) {
            if (f % kFillBlock == 0) draw.seed(J, group + g, f);
            U64 words[8];
            draw.step(words);
            for (I64 i = 0; i < 8; ++i) symbols[kUsed * (f + i) + g] = words[i];
        }
    }
    const I64 start = 64 * group;
    const I64 from = std::max(J.first, start) - start, to = std::min(J.last, start + 64 * groups) - start;
    for (I64 begin = 0; begin < J.records; begin += 64 * kGroup) {
        const I64 count = std::min<I64>(64 * kGroup, J.records - begin);
        for (I64 r = 0; r < count; ++r) {
            const I64 record = begin + r;
            U64 sum[kUsed];
            const U64 constant = U64{0} - static_cast<U64>(J.constant[record]);
            for (I64 w = 0; w < kUsed; ++w) sum[w] = constant;
            for (I64 k = J.start[record]; k < J.start[record + 1]; ++k) {
                const U64* symbol = symbols + kUsed * J.symbol[k];
                for (I64 w = 0; w < kUsed; ++w) sum[w] ^= symbol[w];
            }
            std::memcpy(tiles + kUsed * r, sum, sizeof sum);
        }
        const I64 used = (count + 63) / 64;
        std::memset(tiles + kUsed * count, 0, static_cast<std::size_t>(8 * kUsed * (64 * used - count)));
        for (I64 t = 0; t < used; ++t) transpose<kUsed>(tiles + 64 * kUsed * t);
        const I64 whole = count / 8;
        for (I64 s = from; s < to; ++s) {
            const U64* at = tiles + kUsed * (s & 63) + (s >> 6);
            U64 row[kGroup];
            for (I64 t = 0; t < used; ++t) row[t] = at[64 * kUsed * t];
            U8* out = J.out + (start + s - J.first) * J.stride;
            if (J.packed) {
                out += begin / 8;
                if (count == 64 * kGroup) {
                    std::memcpy(out, row, sizeof row);
                } else {
                    const I64 words = count / 64, rest = (count % 64 + 7) / 8;
                    for (I64 w = 0; w < words; ++w) std::memcpy(out + 8 * w, row + w, 8);
                    for (I64 b = 0; b < rest; ++b) out[8 * words + b] = static_cast<U8>(row[words] >> (8 * b));
                }
                continue;
            }
            out += begin;
            for (I64 b = 0; b < whole; ++b)
                std::memcpy(out + 8 * b, &kSpread.byte[row[b >> 3] >> (8 * (b & 7)) & 255], 8);
            for (I64 r = 8 * whole; r < count; ++r) out[r] = static_cast<U8>(row[r >> 6] >> (r & 63) & 1);
        }
    }
}

// --------------------------------------------------------------------------------------------
// q > 2

template <class T>
struct Residues {
    using Wide = std::conditional_t<sizeof(T) == 1, std::uint16_t, std::conditional_t<sizeof(T) == 2, U32, U64>>;
    static constexpr int kBits = 8 * sizeof(T);
    T q;

    // t mod q for t < 2 q: t - q wraps around to more than t when t < q.
    SDIM_FE_INLINE T reduce(T t) const { return std::min<T>(t, static_cast<T>(t - q)); }

    // d += c s, over `width` entries.
    SDIM_FE_INLINE void add(T* __restrict d, const T* __restrict s, U32 c, I64 width) const {
        if (c == 1) {
            for (I64 i = 0; i < width; ++i) d[i] = reduce(static_cast<T>(d[i] + s[i]));
        } else if (c == q - U32{1}) {
            for (I64 i = 0; i < width; ++i) d[i] = reduce(static_cast<T>(d[i] + q - s[i]));
        } else {
            // c s mod q from the quotient ratio s / 2^kBits, which is at most 1 too small.
            const T ratio = static_cast<T>((U64{c} << kBits) / q), by = static_cast<T>(c);
            for (I64 i = 0; i < width; ++i) {
                const T k = static_cast<T>(static_cast<Wide>(static_cast<Wide>(ratio) * s[i]) >> kBits);
                const T product = static_cast<T>(static_cast<Wide>(by) * s[i] - static_cast<Wide>(k) * q);
                d[i] = reduce(static_cast<T>(d[i] + reduce(product)));
            }
        }
    }

    static SDIM_FE_INLINE U64 high(U64 x, U64 y) {      // floor(x y / 2^64) for y < 2^32
        return ((x >> 32) * y + ((x & 0xFFFFFFFFu) * y >> 32)) >> 32;
    }

    // The values of one symbol for the shots from .. to of a group.  Shot s takes digit s / count of word s % count,
    // in base q from the top.
    SDIM_FE_INLINE void draw(Generators& generators, I64 count, I64 from, I64 to, T* row) const {
        U64 words[64];
        for (I64 w = 0; w < count; w += 8) generators.step(words + w);
        const U64 base = q;
        if (to - from <= 8) {
            for (I64 s = from; s < to; ++s) {
                U64 x = words[s % count];
                for (I64 d = s / count; d > 0; --d) x *= base;
                row[s - from] = static_cast<T>(high(x, base));
            }
            return;
        }
        T all[64];
        for (I64 s = 0; s < 64; s += count)
            for (I64 w = 0; w < count; ++w) {
                all[s + w] = static_cast<T>(high(words[w], base));
                words[w] *= base;
            }
        std::copy(all + from, all + to, row);
    }
};

SDIM_FE_INLINE void transpose_bytes(const U8* from, I64 stride, U64* to) {
    for (I64 i = 0; i < 8; ++i) std::memcpy(to + i, from + stride * i, 8);
    U64 m = 0x00000000FFFFFFFFull;
    for (int j = 4; j != 0; j >>= 1, m ^= m << (8 * j))
        for (int k = 0; k < 8; k += 2 * j)
            for (int i = k; i < k + j; ++i) {
                const U64 t = ((to[i] >> (8 * j)) ^ to[i + j]) & m;
                to[i] ^= t << (8 * j);
                to[i + j] ^= t;
            }
}

constexpr I64 kTile = 64;       // records that are transposed at once

// The shots begin .. begin + to of at most kWords groups.  Rows of symbols and records have `width` entries, a multiple
// of 16, and entry 0 is shot `begin`, so that few shots of many symbols take little memory.
template <class T>
void ints_block(const ShotJob& J, I64 begin, I64 to, I64 width, T* symbols, T* tile) {
    const Residues<T> mod{static_cast<T>(J.q)};
    for (I64 at = 0; at < to;) {
        const I64 group = (begin + at) / 64, from = (begin + at) % 64, end = std::min<I64>(64, from + to - at);
        Generators draw;
        for (I64 s = 0; s < J.symbols; ++s) {
            if (s % kFillBlock == 0) draw.seed(J, group, s);
            mod.draw(draw, J.digit_words, from, end, symbols + width * s + at);
        }
        at += end - from;
    }
    for (I64 s = 0; to < width && s < J.symbols; ++s) std::fill(symbols + width * s + to, symbols + width * (s + 1), T{0});
    const auto row = [&](I64 s) { return reinterpret_cast<T*>(J.out + (begin + s - J.first) * J.stride); };
    for (I64 t = 0; t < J.records; t += kTile) {
        const I64 count = std::min(kTile, J.records - t);
        for (I64 r = 0; r < count; ++r) {
            T* sum = tile + width * r;
            std::fill_n(sum, width, static_cast<T>(J.constant[t + r]));
            for (I64 k = J.start[t + r]; k < J.start[t + r + 1]; ++k)
                mod.add(sum, symbols + width * J.symbol[k], static_cast<U32>(J.coef[k]), width);
        }
        I64 s = 0, whole = 0;
        if constexpr (sizeof(T) == 1) {
            whole = count & ~I64{7};
            for (; s + 8 <= to; s += 8)
                for (I64 r = 0; r < whole; r += 8) {
                    U64 square[8];
                    transpose_bytes(tile + width * r + s, width, square);
                    for (I64 i = 0; i < 8; ++i) std::memcpy(row(s + i) + t + r, square + i, 8);
                }
        }
        for (I64 i = 0; i < to; ++i) {
            T* out = row(i) + t;
            for (I64 r = i < s ? whole : 0; r < count; ++r) out[r] = tile[width * r + i];
        }
    }
}

// --------------------------------------------------------------------------------------------

// Places for entries of T at a multiple of 64 bytes.
template <class T>
class Aligned {
public:
    explicit Aligned(I64 size) : store_(new U8[static_cast<std::size_t>(size) * sizeof(T) + 64]) {
        const auto at = reinterpret_cast<std::uintptr_t>(store_.get());
        data_ = reinterpret_cast<T*>(store_.get() + (64 - at % 64) % 64);
    }
    T* data() const { return data_; }

private:
    std::unique_ptr<U8[]> store_;
    T* data_;
};

template <class T>
void run_ints(const ShotJob& J) {
    const I64 width = std::min(kShots, (J.last - J.first + 15) / 16 * 16);
    const Aligned<T> symbols(width * J.symbols), tile(width * kTile);
    for (I64 begin = J.first; begin < J.last;) {
        const I64 end = std::min({J.last, (begin / 64 + kWords) * 64, begin + width});
        ints_block<T>(J, begin, end - begin, width, symbols.data(), tile.data());
        begin = end;
    }
}

void run_shots(const ShotJob& J) {
    if (J.first == J.last) return;
    if (J.q == 2) {
        const I64 group = J.first / 64, end = (J.last - 1) / 64 + 1;
        if (end == group + 1) {
            const Aligned<U64> symbols(J.symbols + 8), tiles(64 * kGroup);
            return bits_block<1>(J, group, 1, symbols.data(), tiles.data());
        }
        const Aligned<U64> symbols(kWords * (J.symbols + 8)), tiles(64 * kWords * kGroup);
        for (I64 g = group; g < end; g += kWords)
            bits_block<kWords>(J, g, std::min(kWords, end - g), symbols.data(), tiles.data());
    } else if (J.q < 128) {
        run_ints<U8>(J);
    } else if (J.q < 32768) {
        run_ints<std::uint16_t>(J);
    } else {
        run_ints<U32>(J);
    }
}

template <class T>
using In = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Fills out with the shots first .. last.  Its rows are bytes: eight records each when packed, one record at
// q < 128, and else two or four bytes per record.
void symbol_shots(I64 q, U64 key, U64 gamma, I64 digit_words, I64 first, I64 last, I64 symbols, In<I64> constant, In<I64> start,
                  In<std::int32_t> symbol, In<I64> coef, nb::ndarray<U8, nb::ndim<2>, nb::c_contig, nb::device::cpu> out,
                  bool packed) {
    const I64 records = static_cast<I64>(constant.shape(0));
    const I64 width = packed ? (records + 7) / 8 : records * (q < 128 ? 1 : q < 32768 ? 2 : 4);
    if (q < 2 || q >= (I64{1} << 31) || digit_words < 1 || digit_words > 64 || (q > 2 && (digit_words % 8 || 64 % digit_words)) ||
        first < 0 || last < first || last > kLastShot || (packed && q != 2) ||
        static_cast<I64>(start.shape(0)) != records + 1 ||
        (symbol.shape(0) != coef.shape(0) && !(q == 2 && coef.shape(0) == 0)) ||
        static_cast<I64>(out.shape(0)) != last - first || static_cast<I64>(out.shape(1)) != width)
        throw std::invalid_argument("the arrays do not belong together");
    require(len_of(symbol) >= start.data()[records], "symbol_shots: symbol has the wrong length");
    const ShotJob job{static_cast<U32>(q), key, gamma, digit_words, first, last, records, symbols, constant.data(), start.data(),
                      symbol.data(), coef.data(), out.data(), width, packed};
    if (records == 0) return;
    nb::gil_scoped_release release;
    run_shots(job);
}

// The forms of the fixed records as relations: the terms with random records in the place of their symbols and with the
// other sign, and then the record itself.
void forms_as_relations(I64 q, In<I64> constant, In<I64> start, In<std::int32_t> symbol, In<I64> coef, In<I64> random,
                        nb::ndarray<I64, nb::ndim<1>, nb::c_contig, nb::device::cpu> ends,
                        nb::ndarray<I64, nb::ndim<1>, nb::c_contig, nb::device::cpu> rows,
                        nb::ndarray<I64, nb::ndim<1>, nb::c_contig, nb::device::cpu> factors,
                        nb::ndarray<I64, nb::ndim<1>, nb::c_contig, nb::device::cpu> constants) {
    const I64 records = static_cast<I64>(constant.shape(0)), terms = static_cast<I64>(symbol.shape(0));
    const I64 count = static_cast<I64>(constants.shape(0)), size = static_cast<I64>(rows.shape(0));
    bool good = static_cast<I64>(start.shape(0)) == records + 1 && static_cast<I64>(random.shape(0)) == records &&
                static_cast<I64>(ends.shape(0)) == count + 1 && static_cast<I64>(factors.shape(0)) == size &&
                (static_cast<I64>(coef.shape(0)) == terms || (q == 2 && coef.shape(0) == 0));
    std::vector<I64> free;
    I64 at = 0, d = 0;
    if (good) ends.data()[0] = 0;
    for (I64 r = 0; good && r < records; ++r) {
        if (random.data()[r] >= 0) {
            good = random.data()[r] == static_cast<I64>(free.size());
            free.push_back(r);
            continue;
        }
        const I64 from = start.data()[r], to = start.data()[r + 1];
        good = from >= 0 && from <= to && to <= terms && d < count && at + to - from < size;
        for (I64 k = from; good && k < to; ++k, ++at) {
            const I64 s = symbol.data()[k];
            good = s >= 0 && s < static_cast<I64>(free.size());
            if (!good) break;
            rows.data()[at] = free[static_cast<std::size_t>(s)];
            factors.data()[at] = q == 2 ? 1 : q - coef.data()[k];
        }
        if (!good) break;
        rows.data()[at] = r;
        factors.data()[at++] = 1;
        constants.data()[d++] = constant.data()[r];
        ends.data()[d] = at;
    }
    if (!good || d != count || at != size) throw std::invalid_argument("the arrays do not belong together");
}

}  // namespace

// The words that hold 64 values of a symbol, _digit_words of sdim/_symbol_run.py.
static I64 digit_words_of(U32 q) {
    if (q == 2) return 1;
    I64 values = 1, words = 8;
    for (U64 x = U64{q} * q; x <= U64{1} << 32; x *= q) ++values;
    while (64 / words > values) words *= 2;
    return words;
}

struct SymbolDraws::State {
    ShotJob job{};
    I64 group, place;       // of the shot
    I64 count = 0;
    Generators from;
    U64 words[8];           // at q = 2, those of eight symbols
};

SymbolDraws::SymbolDraws(U32 q, U64 seed, I64 shot, I64 blocks) : state_(new State) {
    State& s = *state_;
    s.job.q = q;
    stream_key_of(seed, s.job.key, s.job.gamma);
    s.job.digit_words = digit_words_of(q);
    s.job.symbols = blocks * kFillBlock;
    s.group = shot / 64;
    s.place = shot % 64;
}

SymbolDraws::~SymbolDraws() = default;

I64 SymbolDraws::blocks() const { return (state_->count + kFillBlock - 1) / kFillBlock; }

U32 SymbolDraws::next() {
    State& s = *state_;
    const I64 symbol = s.count++;
    if (symbol % kFillBlock == 0) s.from.seed(s.job, s.group, symbol);
    if (s.job.q == 2) {
        if (symbol % 8 == 0) s.from.step(s.words);
        return static_cast<U32>(s.words[symbol % 8] >> s.place & 1);
    }
    // The type of the row does not change what is drawn.
    U32 value;
    Residues<U32>{s.job.q}.draw(s.from, s.job.digit_words, s.place, s.place + 1, &value);
    return value;
}

void bind_symbol_shots(nb::module_& m) {
    m.def("symbol_shots", &symbol_shots);
    nb::class_<SymbolDraws>(m, "_SymbolDraws", "The random outcomes of shot 0 of a seed, one after the other.")
        .def("__init__", [](SymbolDraws* self, I64 q, U64 seed) {
            if (q < 2 || q >= (I64{1} << 31)) throw nb::value_error("q out of range");
            new (self) SymbolDraws(static_cast<U32>(q), seed, 0);
        }, nb::arg("q"), nb::arg("seed"))
        .def("next", [](SymbolDraws& self, nb::handle) { return self.next(); }, nb::arg("bits") = nb::none(),
             "The next outcome. It takes the argument of random.getrandbits and does not read it.");
    m.def("forms_as_relations", &forms_as_relations);
}

}  // namespace sdim_native
