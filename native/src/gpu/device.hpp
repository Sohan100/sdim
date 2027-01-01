// The small part of C++ that the kernels for a GPU are written in. docs/design/gpu.md has the plan.
//
// One source compiles in two ways. With clang for the target nvptx64 it becomes the PTX of sdim/_gpu_ptx. With any
// C++20 compiler it becomes plain functions, which tests/gpu/driver.cpp runs in loops, in any order and on several threads.
//
// A kernel is a function of its arguments and the number of a work item. Work items share memory only by the atomic functions
// below, which have no order among themselves, and there are no barriers. So every order of the items is allowed.
#pragma once

#if defined(__NVPTX__)
#define SDIM_FN static inline __attribute__((always_inline))
// Before a loop over a small array of the kernel, which then needs no memory.
#define SDIM_UNROLL _Pragma("clang loop unroll(full)")
#define SDIM_KERNEL(name, Args)                                                                                   \
    extern "C" __attribute__((nvptx_kernel)) void name(Args args) {                                               \
        const sdim_gpu::u64 item = static_cast<sdim_gpu::u64>(__nvvm_read_ptx_sreg_ctaid_x()) *                   \
                                       static_cast<sdim_gpu::u64>(__nvvm_read_ptx_sreg_ntid_x()) +                \
                                   static_cast<sdim_gpu::u64>(__nvvm_read_ptx_sreg_tid_x());                      \
        if (item < args.items) name##_item(args, item);                                                           \
    }
#else
#define SDIM_FN static inline
#define SDIM_UNROLL
// The driver of the tests finds its kernels, and the sizes of their arguments, by these names.
#define SDIM_KERNEL(name, Args)                                                                                   \
    extern "C" {                                                                                                  \
    extern const unsigned long long name##_bytes;                                                                 \
    const unsigned long long name##_bytes = sizeof(Args);                                                         \
    void name(const void* args, unsigned long long item) {                                                        \
        const Args& a = *static_cast<const Args*>(args);                                                          \
        if (item < a.items) name##_item(a, item);                                                                 \
    }                                                                                                             \
    }
#endif

namespace sdim_gpu {

using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using i32 = int;
using u64 = unsigned long long;
using i64 = long long;
static_assert(sizeof(u32) == 4 && sizeof(u64) == 8 && sizeof(void*) == 8);

// floor(x y / 2^64). For y below 2^32 the plain form is exact, and no kernel has a larger y.
SDIM_FN u64 high(u64 x, u64 y) {
#if defined(__NVPTX__)
    return static_cast<u64>((static_cast<unsigned __int128>(x) * y) >> 64);
#else
    return ((x >> 32) * y + ((x & 0xFFFFFFFFu) * y >> 32)) >> 32;
#endif
}

SDIM_FN u32 ones(u32 x) { return static_cast<u32>(__builtin_popcount(x)); }
// Of a number that is not 0.
SDIM_FN u32 trailing_zeros(u32 x) { return ones((x & (~x + 1)) - 1); }

SDIM_FN u32 load(const u32* at) { return __atomic_load_n(at, __ATOMIC_RELAXED); }
SDIM_FN u64 load(const u64* at) { return __atomic_load_n(at, __ATOMIC_RELAXED); }
SDIM_FN void flip(u32* at, u32 bits) { __atomic_fetch_xor(at, bits, __ATOMIC_RELAXED); }
SDIM_FN void add(u64* at, u64 more) { __atomic_fetch_add(at, more, __ATOMIC_RELAXED); }
SDIM_FN void lower(u64* at, u64 value) {
#if defined(__NVPTX__)
    __atomic_fetch_min(at, value, __ATOMIC_RELAXED);
#else
    u64 old = load(at);
    while (value < old && !__atomic_compare_exchange_n(at, &old, value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
#endif
}
// Writes `value` if *at is `old`. If not, `old` becomes what is there.
template <class T>
SDIM_FN bool swap(T* at, T& old, T value) {
    return __atomic_compare_exchange_n(at, &old, value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
}

}  // namespace sdim_gpu
