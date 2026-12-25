// Turns rows of values around, for the kernels of sdim::record_rows and sdim::frame_forward. All of it is inlined, so that a
// kernel for AVX2 or AVX-512 has it with its own instructions.

#pragma once

#include <bit>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_TV_INLINE inline __attribute__((always_inline))
#else
#define SDIM_TV_INLINE __forceinline
#endif

namespace sdim_native {

// A square of 8 / sizeof(T) values a side, one word for each row.
template <class T>
SDIM_TV_INLINE void transpose_values(uint64_t* w) {
    if constexpr (sizeof(T) == 1) {
        for (int k = 0; k < 8; k += 2) {
            const uint64_t t = ((w[k] >> 8) ^ w[k + 1]) & 0x00FF00FF00FF00FFull;
            w[k] ^= t << 8;
            w[k + 1] ^= t;
        }
        for (int k = 0; k < 8; k += (k & 1) ? 3 : 1) {
            const uint64_t t = ((w[k] >> 16) ^ w[k + 2]) & 0x0000FFFF0000FFFFull;
            w[k] ^= t << 16;
            w[k + 2] ^= t;
        }
        for (int k = 0; k < 4; ++k) {
            const uint64_t t = ((w[k] >> 32) ^ w[k + 4]) & 0x00000000FFFFFFFFull;
            w[k] ^= t << 32;
            w[k + 4] ^= t;
        }
    } else if constexpr (sizeof(T) == 2) {
        for (int k = 0; k < 4; k += 2) {
            const uint64_t t = ((w[k] >> 16) ^ w[k + 1]) & 0x0000FFFF0000FFFFull;
            w[k] ^= t << 16;
            w[k + 1] ^= t;
        }
        for (int k = 0; k < 2; ++k) {
            const uint64_t t = ((w[k] >> 32) ^ w[k + 2]) & 0x00000000FFFFFFFFull;
            w[k] ^= t << 32;
            w[k + 2] ^= t;
        }
    } else {
        const uint64_t t = ((w[0] >> 32) ^ w[1]) & 0x00000000FFFFFFFFull;
        w[0] ^= t << 32;
        w[1] ^= t;
    }
}

// transpose_rows in squares of 8 bytes a side.
template <class T>
SDIM_TV_INLINE void transpose_small(const T* from, int64_t from_stride, int64_t n, int64_t width, T* to, int64_t to_stride) {
    constexpr int64_t K = 8 / sizeof(T);
    int64_t i = 0;
    if constexpr (std::endian::native == std::endian::little) {
        for (; i + K <= n; i += K) {
            int64_t j = 0;
            for (; j + K <= width; j += K) {
                uint64_t w[K];
                for (int64_t k = 0; k < K; ++k) std::memcpy(w + k, from + (i + k) * from_stride + j, 8);
                transpose_values<T>(w);
                for (int64_t k = 0; k < K; ++k) std::memcpy(to + (j + k) * to_stride + i, w + k, 8);
            }
            for (; j < width; ++j) {
                for (int64_t k = 0; k < K; ++k) to[j * to_stride + i + k] = from[(i + k) * from_stride + j];
            }
        }
    }
    for (; i < n; ++i) {
        for (int64_t j = 0; j < width; ++j) to[j * to_stride + i] = from[i * from_stride + j];
    }
}

// to[j * to_stride + i] = from[i * from_stride + j] for i < n and j < width. Squares of a cache line a side go through a buffer,
// so that each line of the two arrays is visited once, however far apart the rows are.
template <class T>
SDIM_TV_INLINE void transpose_rows(const T* from, int64_t from_stride, int64_t n, int64_t width, T* to, int64_t to_stride) {
    constexpr int64_t L = 64 / sizeof(T);
    const int64_t whole = width >= L ? n / L * L : 0;
    alignas(64) T square[L * L];
    for (int64_t i = 0; i < whole; i += L) {
        int64_t j = 0;
        for (; j + L <= width; j += L) {
            transpose_small(from + i * from_stride + j, from_stride, L, L, square, L);
            for (int64_t k = 0; k < L; ++k) std::memcpy(to + (j + k) * to_stride + i, square + k * L, 64);
        }
        transpose_small(from + i * from_stride + j, from_stride, L, width - j, to + j * to_stride + i, to_stride);
    }
    transpose_small(from + whole * from_stride, from_stride, n - whole, width, to + whole, to_stride);
}

// The same as a call, for kernels with many versions. Words of 64 bits do the work, so other instructions wouldn't help.
template <class T>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void turn_rows(const T* from, int64_t from_stride, int64_t n, int64_t width, T* to, int64_t to_stride) {
    transpose_rows(from, from_stride, n, width, to, to_stride);
}

// The 8 low bits of `bits` as bytes 0 or 1, the lowest first in memory order of a little-endian word.
SDIM_TV_INLINE uint64_t bytes_of_bits(uint64_t bits) {
    const uint64_t one = ((bits & 0xFF) * 0x0101010101010101ull) & 0x8040201008040201ull;
    return (one + 0x7F7F7F7F7F7F7F7Full) >> 7 & 0x0101010101010101ull;
}

}  // namespace sdim_native
