// The rows of the event sampler at q = 2 in the layout of a sample: detectors and observables apart, as values of 1, 2,
// 4 or 8 bytes or as packed bits. They are written straight from the bits of a tile.
#include "first_call_place.hpp"
#include "poisson_rows.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SDIM_PO_X86 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_PO_TARGET(x) __attribute__((target(x)))
#else
#define SDIM_PO_TARGET(x)
#endif

namespace sdim_native {
namespace {

// 64 bits from bit c of `row` on, with zeros after its `size` bytes.
inline uint64_t bits_at(const uint8_t* row, int64_t size, int64_t c) {
    const int64_t byte = c >> 3;
    const auto shift = static_cast<unsigned>(c & 7);
    uint64_t lo = 0;
    if constexpr (std::endian::native == std::endian::little) {
        if (byte + 9 <= size) {
            std::memcpy(&lo, row + byte, 8);
            return shift ? lo >> shift | static_cast<uint64_t>(row[byte + 8]) << (64 - shift) : lo;
        }
    }
    for (int64_t i = byte; i < std::min(byte + 8, size); ++i) {
        lo |= static_cast<uint64_t>(row[i]) << (8 * (i - byte));
    }
    lo >>= shift;
    if (shift && byte + 8 < size) {
        lo |= static_cast<uint64_t>(row[byte + 8]) << (64 - shift);
    }
    return lo;
}

inline uint64_t low_bits(int64_t n) { return n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1; }

// Columns begin .. begin + n - 1 of a row as packed bits, with zeros after the last.
void copy_bits(const uint8_t* row, int64_t size, int64_t begin, int64_t n, uint8_t* out) {
    const int64_t bytes = (n + 7) >> 3;
    if ((begin & 7) == 0) {
        std::memcpy(out, row + (begin >> 3), static_cast<size_t>(bytes));
        if (n & 7) {
            out[bytes - 1] &= static_cast<uint8_t>(low_bits(n & 7));
        }
        return;
    }
    for (int64_t c = 0; c < n; c += 64) {
        const uint64_t w = bits_at(row, size, begin + c) & low_bits(n - c);
        for (int64_t i = c >> 3; i < std::min((c >> 3) + 8, bytes); ++i) {
            out[i] = static_cast<uint8_t>(w >> (8 * (i - (c >> 3))));
        }
    }
}

template <class T>
void spread_plain(const uint8_t* row, int64_t size, int64_t begin, int64_t n, T* out, bool) {
    for (int64_t c = 0; c < n; c += 64) {
        const uint64_t w = bits_at(row, size, begin + c);
        const int64_t m = std::min<int64_t>(64, n - c);
        for (int64_t i = 0; i < m; ++i) {
            out[c + i] = static_cast<T>(w >> i & 1);
        }
    }
}

// Whether at most one bit in 32 is on.
bool few_ones(const uint8_t* row, int64_t size, int64_t begin, int64_t n) {
    int64_t ones = 0;
    for (int64_t c = 0; c < n; c += 64) ones += std::popcount(bits_at(row, size, begin + c) & low_bits(n - c));
    return 32 * ones <= n;
}

// Writes the ones only, to an array of zeros.
template <class T>
void spread_ones(const uint8_t* row, int64_t size, int64_t begin, int64_t n, T* out, bool) {
    for (int64_t c = 0; c < n; c += 64) {
        for (uint64_t w = bits_at(row, size, begin + c) & low_bits(n - c); w; w &= w - 1) {
            out[c + std::countr_zero(w)] = 1;
        }
    }
}

#if defined(SDIM_PO_X86)
// The low bits of `part` as a vector of values.
template <class T>
SDIM_PO_TARGET("avx2")
inline __m256i values_avx2(uint32_t part) {
    __m256i v;
    if constexpr (sizeof(T) == 1) {
        const __m256i pick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2,
                                              2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i bit = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ull));
        v = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(part)), pick);
        v = _mm256_min_epu8(_mm256_and_si256(v, bit), _mm256_set1_epi8(1));
    } else if constexpr (sizeof(T) == 2) {
        const __m256i bit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
                                              16384, static_cast<short>(0x8000));
        v = _mm256_and_si256(_mm256_set1_epi16(static_cast<short>(part)), bit);
        v = _mm256_min_epu16(v, _mm256_set1_epi16(1));
    } else if constexpr (sizeof(T) == 4) {
        v = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(part)),
                              _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        v = _mm256_and_si256(v, _mm256_set1_epi32(1));
    } else {
        v = _mm256_srlv_epi64(_mm256_set1_epi64x(part), _mm256_setr_epi64x(0, 1, 2, 3));
        v = _mm256_and_si256(v, _mm256_set1_epi64x(1));
    }
    return v;
}

#define SDIM_PO_512 "avx512f,avx512bw,avx512vl,avx512dq"

template <class T>
SDIM_PO_TARGET(SDIM_PO_512)
inline __m512i values_avx512(uint64_t w) {
    if constexpr (sizeof(T) == 1) {
        return _mm512_maskz_set1_epi8(w, 1);
    } else if constexpr (sizeof(T) == 2) {
        return _mm512_maskz_set1_epi16(static_cast<__mmask32>(w), 1);
    } else if constexpr (sizeof(T) == 4) {
        return _mm512_maskz_set1_epi32(static_cast<__mmask16>(w), 1);
    } else {
        return _mm512_maskz_set1_epi64(static_cast<__mmask8>(w), 1);
    }
}

// Usual limit for writing whole vectors past the end of a row. The next row overwrites that part.
constexpr int64_t kOverRow = 512;

// The number of rows, from the first on, whose bits can be read 9 bytes at a time and whose values can be written in
// whole vectors of `values`, all inside the arrays.
template <class T>
int64_t rows_with_room(int64_t stride, int64_t n, int64_t begin, int64_t width, int64_t values) {
    // A byte row ending in a partial AVX2 vector needs scalar ends on most rows. For up to 2 KiB
    // such rows use cached stores, either here directly or inside a block of stream_rows.
    const bool partial = sizeof(T) == 1 && values == 32 && width < 2048 && width % 32 != 0;
    if (width * static_cast<int64_t>(sizeof(T)) > kOverRow && !partial) {
        return 0;
    }
    const int64_t read = ((begin + (width - 1) / 64 * 64) >> 3) + 9, write = (width + values - 1) / values * values;
    const int64_t readable = n * stride < read ? 0 : (n * stride - read) / stride + 1;
    const int64_t writable = n * width < write ? 0 : (n * width - write) / width + 1;
    return std::min({n, readable, writable});
}

#define SDIM_PO_SHORT(name, target, bytes, store)                                                              \
    template <class T>                                                                                         \
    SDIM_PO_TARGET(target)                                                                                     \
    SDIM_FIRST_CALL int64_t name(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, T* out) { \
        constexpr int64_t kValues = bytes / static_cast<int64_t>(sizeof(T));                                   \
        const int64_t most = rows_with_room<T>(stride, n, begin, width, kValues);                              \
        const uint8_t* row = rows + (begin >> 3);                                                              \
        const auto shift = static_cast<unsigned>(begin & 7);                                                   \
        for (int64_t i = 0; i < most; ++i, row += stride, out += width) {                                      \
            for (int64_t c = 0; c < width; c += 64) {                                                          \
                uint64_t w;                                                                                    \
                std::memcpy(&w, row + (c >> 3), 8);                                                            \
                w = w >> shift | static_cast<uint64_t>(row[(c >> 3) + 8]) << 1 << (63 - shift);                \
                for (int64_t k = 0; k < std::min<int64_t>(64, width - c); k += kValues) {                      \
                    store;                                                                                     \
                }                                                                                              \
            }                                                                                                  \
        }                                                                                                      \
        return most;                                                                                           \
    }

SDIM_PO_SHORT(short_rows_avx2, "avx2", 32,
              _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + c + k), values_avx2<T>(static_cast<uint32_t>(w >> k))))
SDIM_PO_SHORT(short_rows_avx512, SDIM_PO_512, 64,
              _mm512_storeu_si512(reinterpret_cast<void*>(out + c + k), values_avx512<T>(w >> k)))

// For at most 32 byte values a single vector suffices, even across a row boundary.
SDIM_PO_TARGET("avx2")
int64_t narrow_rows_avx2(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, uint8_t* out) {
    const int64_t most = rows_with_room<uint8_t>(stride, n, begin, width, 32);
    if (!most) return 0;
    const uint8_t* row = rows + (begin >> 3);
    for (int64_t i = 0; i < most; ++i) {
        uint32_t part;
        std::memcpy(&part, row + i * stride, sizeof(part));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i * width), values_avx2<uint8_t>(part));
    }
    return most;
}

// Expand four bytes of input at a time. For byte-aligned ranges the
// broadcast can read directly from memory, with no cross-word shift.
// As in short_rows_avx2, the next row overwrites the excess output.
// The final partial row always stays on the bounded writer below.
template <int Vectors>
SDIM_PO_TARGET("avx2")
int64_t aligned_rows_avx2(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, uint8_t* out) {
    const auto vectors = Vectors ? Vectors : (width + 31) / 32;
    const int64_t end = (begin >> 3) + vectors * 4;
    const int64_t most = n - (width != vectors * 32 || end > stride);
    const uint8_t* row = rows + (begin >> 3);
    for (int64_t i = 0; i < most; ++i, out += width) {
        for (int64_t k = 0; k < vectors; ++k) {
            uint32_t part;
            std::memcpy(&part, row + i * stride + k * 4, 4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + k * 32), values_avx2<uint8_t>(part));
        }
    }
    return most;
}


// Vectors of 32 bytes. With `stream` the whole vectors go around the caches.
template <class T>
SDIM_PO_TARGET("avx2")
SDIM_FIRST_CALL void spread_avx2(const uint8_t* row, int64_t size, int64_t begin, int64_t n, T* out, bool stream) {
    constexpr int64_t kValues = 32 / static_cast<int64_t>(sizeof(T));
    int64_t c = 0;
    const auto one_by_one = [&](int64_t end) {
        for (; c < end; ++c) {
            const int64_t at = begin + c;
            out[c] = static_cast<T>(row[at >> 3] >> (at & 7) & 1);
        }
    };
    // Up to a boundary of 32 bytes.
    const auto past = static_cast<int64_t>(reinterpret_cast<uintptr_t>(out) & 31);
    one_by_one(std::min(n, ((32 - past) & 31) / static_cast<int64_t>(sizeof(T))));
    while (c + kValues <= n) {
        uint64_t w = bits_at(row, size, begin + c);
        for (int64_t k = 0; k < 64 && c + kValues <= n; k += kValues, c += kValues) {
            const auto part = static_cast<uint32_t>(w >> k);
            const __m256i v = values_avx2<T>(part);
            if (stream) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(out + c), v);
            } else {
                _mm256_store_si256(reinterpret_cast<__m256i*>(out + c), v);
            }
        }
    }
    one_by_one(n);
}

// Stream whole cache lines straight from the bits, even when a line spans two rows.
// begin and width are multiples of 8, out is 8-byte aligned and each row spans at least one line.
SDIM_PO_TARGET("avx2")
void stream_bits_avx2(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, uint8_t* out) {
    const auto past = static_cast<int64_t>(reinterpret_cast<uintptr_t>(out) & 63);
    const int64_t head = (64 - past) & 63, tail = (past + (n & 63) * (width & 63)) & 63;
    spread_plain(rows, stride, begin, head, out, false);
    int64_t c = head;
    for (int64_t i = 0; i < n; ++i, out += width) {
        const uint8_t* row = rows + i * stride + (begin >> 3);
        const int64_t end = i == n - 1 ? width - tail : width;
        for (; c + 32 <= end; c += 32) {
            uint32_t w;
            std::memcpy(&w, row + (c >> 3), 4);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(out + c), values_avx2<uint8_t>(w));
        }
        if (i == n - 1) {
            spread_plain(row, width >> 3, c, tail, out + c, false);
            return;
        }
        if (c < width) {
            // The last 8, 16 or 24 bits and the first bits of the next row, skipping any padding.
            uint32_t last, next;
            std::memcpy(&last, row + (width >> 3) - 4, 4);
            std::memcpy(&next, row + stride, 4);
            const int left = static_cast<int>(width - c);
            const uint32_t w = (last >> (32 - left)) | (next << left);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(out + c), values_avx2<uint8_t>(w));
            c += 32;
        }
        c -= width;
    }
}

// Vectors of 64 bytes, and masked ones at the ends.
template <class T>
SDIM_PO_TARGET(SDIM_PO_512)
SDIM_FIRST_CALL void spread_avx512(const uint8_t* row, int64_t size, int64_t begin, int64_t n, T* out, bool stream) {
    constexpr int64_t kValues = 64 / static_cast<int64_t>(sizeof(T));
    const auto past = static_cast<int64_t>(reinterpret_cast<uintptr_t>(out) & 63);
    const int64_t head = std::min(n, ((64 - past) & 63) / static_cast<int64_t>(sizeof(T)));
    // The first `count` values from column c on.
    const auto part = [&](int64_t c, int64_t count) SDIM_PO_TARGET(SDIM_PO_512) {
        const uint64_t w = bits_at(row, size, begin + c), keep = low_bits(count);
        if constexpr (sizeof(T) == 1) {
            _mm512_mask_storeu_epi8(out + c, keep, values_avx512<T>(w));
        } else if constexpr (sizeof(T) == 2) {
            _mm512_mask_storeu_epi16(out + c, static_cast<__mmask32>(keep), values_avx512<T>(w));
        } else if constexpr (sizeof(T) == 4) {
            _mm512_mask_storeu_epi32(out + c, static_cast<__mmask16>(keep), values_avx512<T>(w));
        } else {
            _mm512_mask_storeu_epi64(out + c, static_cast<__mmask8>(keep), values_avx512<T>(w));
        }
    };
    if (head) {
        part(0, head);
    }
    int64_t c = head;
    while (c + kValues <= n) {
        const uint64_t w = bits_at(row, size, begin + c);
        for (int64_t k = 0; k < 64 && c + kValues <= n; k += kValues, c += kValues) {
            const __m512i v = values_avx512<T>(w >> k);
            if (stream) {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(out + c), v);
            } else {
                _mm512_store_si512(reinterpret_cast<void*>(out + c), v);
            }
        }
    }
    if (c < n) {
        part(c, n - c);
    }
}

// One column of rows of 8 or 16 bytes as bytes, 16 rows at a time. Returns the rows it wrote, from the first on.
SDIM_PO_TARGET(SDIM_PO_512)
int64_t one_column_avx512(const uint8_t* rows, int64_t stride, int64_t n, int64_t column, uint8_t* out) {
    const __m512i bit = _mm512_set1_epi64(static_cast<int64_t>(uint64_t{1} << (column & 63)));
    const __m128i one = _mm_set1_epi8(1);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16, rows += 16 * stride) {
        const auto words = [&](int k) SDIM_PO_TARGET(SDIM_PO_512) {
            return static_cast<uint32_t>(_mm512_test_epi64_mask(_mm512_loadu_si512(rows + 64 * k), bit));
        };
        uint32_t on = words(0) | words(1) << 8;
        if (stride == 16) {
            // Every second word of 32, gathered in the low 16 bits.
            on = (on | words(2) << 16 | words(3) << 24) >> (column >> 6) & 0x55555555u;
            on = (on | on >> 1) & 0x33333333u;
            on = (on | on >> 2) & 0x0F0F0F0Fu;
            on = (on | on >> 4) & 0x00FF00FFu;
            on = on | on >> 8;
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_maskz_mov_epi8(static_cast<__mmask16>(on), one));
    }
    return i;
}

#define SDIM_PO_STREAM(name, target, bytes, V, load, stream)                                      \
    SDIM_PO_TARGET(target)                                                                        \
    void name(const uint8_t* from, uint8_t* to, int64_t n) {                                      \
        const auto past = static_cast<int64_t>(reinterpret_cast<uintptr_t>(to) & (bytes - 1));    \
        const int64_t head = std::min<int64_t>(n, (bytes - past) & (bytes - 1));                  \
        std::memcpy(to, from, static_cast<size_t>(head));                                         \
        int64_t i = head;                                                                         \
        for (; i + bytes <= n; i += bytes) {                                                      \
            stream(reinterpret_cast<V*>(to + i), load(reinterpret_cast<const V*>(from + i)));     \
        }                                                                                         \
        std::memcpy(to + i, from + i, static_cast<size_t>(n - i));                                \
    }

SDIM_PO_STREAM(stream_avx2, "avx2", 32, __m256i, _mm256_load_si256, _mm256_stream_si256)
SDIM_PO_STREAM(stream_avx512, SDIM_PO_512, 64, __m512i, _mm512_load_si512, _mm512_stream_si512)
#endif

template <class T>
SDIM_FIRST_CALL void spread_rows(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, uint8_t* out,
                 Write how, Isa isa) {
    auto spread = how == Write::ones ? &spread_ones<T> : &spread_plain<T>;
    bool stream = how == Write::stream || how == Write::clear;
#if defined(SDIM_PO_X86)
    if (how == Write::ones) {
        // The same for every instruction set.
    } else if (isa == Isa::avx512) {
        spread = &spread_avx512<T>;
    } else if (isa == Isa::avx2) {
        spread = &spread_avx2<T>;
    }
    stream = stream && (isa == Isa::avx512 || isa == Isa::avx2);
    const int64_t row_bytes = width * static_cast<int64_t>(sizeof(T));
    if (stream && width > 1) {
        const bool shared = shares_lines(row_bytes, out);
        if constexpr (sizeof(T) == 1) {
            // Each row must hold a whole cache line. Then the partial head and
            // tail fit their own rows, even when only two rows are written.
            if (isa == Isa::avx2 && how == Write::stream && n >= 2 && width >= 64 && (shared || width > kSharedRow) &&
                (begin & 7) == 0 && (width & 7) == 0 && (reinterpret_cast<uintptr_t>(out) & 7) == 0) {
                const auto src = reinterpret_cast<uintptr_t>(rows), dst = reinterpret_cast<uintptr_t>(out);
                if (dst < src ? src - dst >= static_cast<size_t>(n) * width : dst - src >= static_cast<size_t>(n) * stride)
                    return stream_bits_avx2(rows, stride, n, begin, width, out);
            }
        }
        if (shared) {
            return stream_rows(n, row_bytes, out, isa, [&](int64_t i, int64_t count, uint8_t* to) {
                spread_rows<T>(rows + i * stride, stride, count, begin, width, to, Write::all, isa);
            });
        }
    }
#else
    (void)isa;
#endif
    T* to = reinterpret_cast<T*>(out);
    if (width == 1) {
        const uint8_t* row = rows + (begin >> 3);
        int64_t i = 0;
#if defined(SDIM_PO_X86)
        if (sizeof(T) == 1 && isa == Isa::avx512 && (stride == 8 || stride == 16)) {
            i = one_column_avx512(rows, stride, n, begin, out);
        }
#endif
        for (; i < n; ++i) {
            to[i] = static_cast<T>(row[i * stride] >> (begin & 7) & 1);
        }
        return;
    }
    int64_t i = 0;
#if defined(SDIM_PO_X86)
    if (how != Write::ones && isa == Isa::avx512) {
        i = short_rows_avx512(rows, stride, n, begin, width, to);
    } else if (how != Write::ones && isa == Isa::avx2) {
        if (sizeof(T) == 1 && 2 <= width && width <= 32 && (begin & 7) == 0) {
            i = narrow_rows_avx2(rows, stride, n, begin, width, out);
        } else if (sizeof(T) == 1 && n >= 2 && width >= 33 && width <= kOverRow && (begin & 7) == 0) {
            const auto src = reinterpret_cast<uintptr_t>(rows), dst = reinterpret_cast<uintptr_t>(out);
            if (dst < src ? src - dst >= static_cast<size_t>(n) * width : dst - src >= static_cast<size_t>(n) * stride) {
                if (width <= 64) i = aligned_rows_avx2<2>(rows, stride, n, begin, width, out);
                else if (width <= 96) i = aligned_rows_avx2<3>(rows, stride, n, begin, width, out);
                else if (width <= 128) i = aligned_rows_avx2<4>(rows, stride, n, begin, width, out);
                else i = aligned_rows_avx2<0>(rows, stride, n, begin, width, out);
            } else {
                i = short_rows_avx2(rows, stride, n, begin, width, to);
            }
        } else {
            i = short_rows_avx2(rows, stride, n, begin, width, to);
        }
    }
#endif
    // Not for values of up to 4 bytes with vectors, which write a whole row in less time than its ones.
    const bool whole = sizeof(T) <= 4 && (isa == Isa::avx512 || isa == Isa::avx2);
    const bool clear = !whole && (how == Write::all || how == Write::clear) && width * static_cast<int64_t>(sizeof(T)) >= kClearedRow;
    for (; i < n; ++i) {
        const uint8_t* row = rows + i * stride;
        if (clear && few_ones(row, (n - i) * stride, begin, width)) {
            std::memset(to + i * width, 0, static_cast<size_t>(width) * sizeof(T));
            spread_ones(row, (n - i) * stride, begin, width, to + i * width, false);
        } else {
            spread(row, (n - i) * stride, begin, width, to + i * width, stream);
        }
    }
}

}  // namespace

SDIM_FIRST_CALL void write_columns(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, int item,
                   uint8_t* out, Write how, Isa isa) {
    if (width == 0) {
        return;
    }
    // One column has the same bytes packed and as uint8.
    switch (item == 0 && width == 1 ? 1 : item) {
        case 1: return spread_rows<uint8_t>(rows, stride, n, begin, width, out, how, isa);
        case 2: return spread_rows<uint16_t>(rows, stride, n, begin, width, out, how, isa);
        case 4: return spread_rows<uint32_t>(rows, stride, n, begin, width, out, how, isa);
        case 8: return spread_rows<uint64_t>(rows, stride, n, begin, width, out, how, isa);
        default: break;
    }
    const int64_t bytes = (width + 7) >> 3;
    int64_t i = 0;
    if (std::endian::native == std::endian::little && width <= 64) {
        // 8 bytes for each row, whose end the next row overwrites.
        const uint8_t* row = rows + (begin >> 3);
        const auto shift = static_cast<unsigned>(begin & 7);
        const uint64_t keep = low_bits(width);
        for (; (begin >> 3) + 9 <= (n - i) * stride && 8 <= (n - i) * bytes; ++i) {
            uint64_t w;
            std::memcpy(&w, row + i * stride, 8);
            w = (w >> shift | static_cast<uint64_t>(row[i * stride + 8]) << 1 << (63 - shift)) & keep;
            std::memcpy(out + i * bytes, &w, 8);
        }
    }
    for (; i < n; ++i) {
        copy_bits(rows + i * stride, (n - i) * stride, begin, width, out + i * bytes);
    }
}

void stream_bytes(const uint8_t* from, uint8_t* to, int64_t n, Isa isa) {
#if defined(SDIM_PO_X86)
    return isa == Isa::avx512 ? stream_avx512(from, to, n) : stream_avx2(from, to, n);
#else
    (void)isa;
    std::memcpy(to, from, static_cast<size_t>(n));
#endif
}

void write_fence() {
#if defined(SDIM_PO_X86)
    _mm_sfence();
#endif
}

}  // namespace sdim_native
