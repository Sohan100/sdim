// The rows of the event sampler at q > 2 in the layout of a sample: detectors and observables apart, as values of 1, 2, 4
// or 8 bytes. They are written straight from the residues of a tile.
#include "poisson_rows.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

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

template <class From, class T>
void widen_plain(const From* row, int64_t n, T* out, bool) {
    if constexpr (sizeof(From) == sizeof(T)) {
        std::memcpy(out, row, static_cast<size_t>(n) * sizeof(T));
    } else {
        for (int64_t k = 0; k < n; ++k) {
            out[k] = row[k];
        }
    }
}

// Whether at most one word of 8 bytes in 8 has a residue that is not 0.
template <class From>
bool few_words(const From* row, int64_t n) {
    constexpr int64_t kValues = 8 / static_cast<int64_t>(sizeof(From));
    int64_t some = 0;
    for (int64_t k = 0; k + kValues <= n; k += kValues) {
        uint64_t word;
        std::memcpy(&word, row + k, 8);
        some += word != 0;
    }
    return 8 * kValues * some <= n;
}

// Writes the residues that are not 0, to an array of zeros.
template <class From, class T>
void write_words(const From* row, int64_t n, T* out) {
    constexpr int64_t kValues = 8 / static_cast<int64_t>(sizeof(From));
    int64_t k = 0;
    for (; k + kValues <= n; k += kValues) {
        uint64_t word;
        std::memcpy(&word, row + k, 8);
        if (word) widen_plain<From, T>(row + k, kValues, out + k, false);
    }
    widen_plain<From, T>(row + k, n - k, out + k, false);
}

#if defined(SDIM_PO_X86)
template <class From, class T>
SDIM_PO_TARGET("avx2")
inline __m256i load_avx2(const From* row) {
    if constexpr (sizeof(From) == sizeof(T)) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
    } else if constexpr (2 * sizeof(From) == sizeof(T)) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
        return sizeof(From) == 1   ? _mm256_cvtepu8_epi16(x)
               : sizeof(From) == 2 ? _mm256_cvtepu16_epi32(x)
                                   : _mm256_cvtepu32_epi64(x);
    } else if constexpr (4 * sizeof(From) == sizeof(T)) {
        const __m128i x = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row));
        return sizeof(From) == 1 ? _mm256_cvtepu8_epi32(x) : _mm256_cvtepu16_epi64(x);
    } else {
        int32_t four;
        std::memcpy(&four, row, 4);
        return _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(four));
    }
}

template <class From, class T>
SDIM_PO_TARGET("avx2")
void widen_avx2(const From* row, int64_t n, T* out, bool stream) {
    constexpr int64_t kValues = 32 / static_cast<int64_t>(sizeof(T));
    if (n < kValues) {
        return widen_plain<From, T>(row, n, out, false);
    }
    int64_t k = 0;
    if (stream) {
        // Up to a boundary of 32 bytes.
        k = static_cast<int64_t>((32 - (reinterpret_cast<uintptr_t>(out) & 31)) & 31) / static_cast<int64_t>(sizeof(T));
        widen_plain<From, T>(row, k, out, false);
        for (; k + kValues <= n; k += kValues) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(out + k), load_avx2<From, T>(row + k));
        }
        return widen_plain<From, T>(row + k, n - k, out + k, false);
    }
    for (; k + kValues <= n; k += kValues) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + k), load_avx2<From, T>(row + k));
    }
    // The last vector, which can write some values twice.
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + n - kValues), load_avx2<From, T>(row + n - kValues));
}

#define SDIM_PO_512 "avx512f,avx512bw,avx512vl,avx512dq"

template <class From, class T>
SDIM_PO_TARGET(SDIM_PO_512)
inline __m512i load_avx512(const From* row) {
    const __mmask64 all = ~__mmask64{0};
    if constexpr (sizeof(From) == sizeof(T)) {
        return _mm512_loadu_si512(row);
    } else if constexpr (2 * sizeof(From) == sizeof(T)) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
        return sizeof(From) == 1   ? _mm512_maskz_cvtepu8_epi16(static_cast<__mmask32>(all), x)
               : sizeof(From) == 2 ? _mm512_maskz_cvtepu16_epi32(static_cast<__mmask16>(all), x)
                                   : _mm512_maskz_cvtepu32_epi64(static_cast<__mmask8>(all), x);
    } else if constexpr (4 * sizeof(From) == sizeof(T)) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
        return sizeof(From) == 1 ? _mm512_maskz_cvtepu8_epi32(static_cast<__mmask16>(all), x)
                                 : _mm512_maskz_cvtepu16_epi64(static_cast<__mmask8>(all), x);
    } else {
        return _mm512_maskz_cvtepu8_epi64(static_cast<__mmask8>(all),
                                          _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row)));
    }
}

template <class From, class T>
SDIM_PO_TARGET(SDIM_PO_512)
void widen_avx512(const From* row, int64_t n, T* out, bool stream) {
    constexpr int64_t kValues = 64 / static_cast<int64_t>(sizeof(T));
    if (n < kValues) {
        return widen_avx2<From, T>(row, n, out, false);
    }
    int64_t k = 0;
    if (stream) {
        k = static_cast<int64_t>((64 - (reinterpret_cast<uintptr_t>(out) & 63)) & 63) / static_cast<int64_t>(sizeof(T));
        widen_plain<From, T>(row, k, out, false);
        for (; k + kValues <= n; k += kValues) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(out + k), load_avx512<From, T>(row + k));
        }
        return widen_plain<From, T>(row + k, n - k, out + k, false);
    }
    for (; k + kValues <= n; k += kValues) {
        _mm512_storeu_si512(out + k, load_avx512<From, T>(row + k));
    }
    _mm512_storeu_si512(out + n - kValues, load_avx512<From, T>(row + n - kValues));
}
#endif

template <class From, class T>
void widen_rows(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, uint8_t* out, Write how,
                Isa isa) {
    auto widen = &widen_plain<From, T>;
    bool stream = false;
#if defined(SDIM_PO_X86)
    if (isa == Isa::avx2 || isa == Isa::avx512) {
        widen = isa == Isa::avx512 ? &widen_avx512<From, T> : &widen_avx2<From, T>;
        stream = how == Write::stream || how == Write::clear;
    }
    const int64_t row_bytes = width * static_cast<int64_t>(sizeof(T));
    if (stream && shares_lines(row_bytes, out)) {
        return stream_rows(n, row_bytes, out, isa, [&](int64_t i, int64_t count, uint8_t* to) {
            widen_rows<From, T>(rows + i * stride, stride, count, begin, width, to, Write::all, isa);
        });
    }
#else
    (void)how;
    (void)isa;
#endif
    T* to = reinterpret_cast<T*>(out);
    if (width == 1) {
        for (int64_t i = 0; i < n; ++i) {
            to[i] = reinterpret_cast<const From*>(rows + i * stride)[begin];
        }
        return;
    }
    const bool clear = how != Write::stream && width * static_cast<int64_t>(sizeof(T)) >= kClearedRow && sizeof(From) < sizeof(T);
    for (int64_t i = 0; i < n; ++i) {
        const From* row = reinterpret_cast<const From*>(rows + i * stride) + begin;
        if (clear && few_words(row, width)) {
            std::memset(to + i * width, 0, static_cast<size_t>(width) * sizeof(T));
            write_words(row, width, to + i * width);
        } else {
            widen(row, width, to + i * width, stream);
        }
    }
}

template <class From>
void widen_to(const uint8_t* rows, int64_t stride, int64_t n, int64_t begin, int64_t width, int item, uint8_t* out,
              Write how, Isa isa) {
    switch (item) {
        case 1:
            if constexpr (sizeof(From) == 1) {
                return widen_rows<From, uint8_t>(rows, stride, n, begin, width, out, how, isa);
            }
            break;
        case 2:
            if constexpr (sizeof(From) <= 2) {
                return widen_rows<From, uint16_t>(rows, stride, n, begin, width, out, how, isa);
            }
            break;
        case 4: return widen_rows<From, uint32_t>(rows, stride, n, begin, width, out, how, isa);
        default: return widen_rows<From, uint64_t>(rows, stride, n, begin, width, out, how, isa);
    }
    throw std::invalid_argument("write_residues: the values of the output are smaller than those of the rows");
}

}  // namespace

void write_residues(const uint8_t* rows, int from, int64_t stride, int64_t n, int64_t begin, int64_t width, int item,
                    uint8_t* out, Write how, Isa isa) {
    if (width == 0) {
        return;
    }
    switch (from) {
        case 1: return widen_to<uint8_t>(rows, stride, n, begin, width, item, out, how, isa);
        case 2: return widen_to<uint16_t>(rows, stride, n, begin, width, item, out, how, isa);
        default: return widen_to<uint32_t>(rows, stride, n, begin, width, item, out, how, isa);
    }
}

}  // namespace sdim_native
