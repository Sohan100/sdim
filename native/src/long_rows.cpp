// The sums of long_rows.hpp for each instruction set.
#include "long_rows.hpp"

#include "sum_products.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define SDIM_LR_X86 1
#define SDIM_LR_TARGET(x) __attribute__((target(x)))
#endif

namespace sdim_native {
namespace {

// Rows of values of type C are added to a row of type T, which can be narrower: a sum of two values fits in C.
template <class C, class T>
SDIM_SP_INLINE void add_as(const LongRows& rows, const LongAdd* first, const LongAdd* last, T* row, C* sum, Isa isa) {
    constexpr int64_t L = 64 / sizeof(C);
    const int64_t width = rows.width(), size = (width + L - 1) / L * L;
    for (int64_t k = 0; k < width; ++k) sum[k] = static_cast<C>(row[k]);
    for (int64_t k = width; k < size; ++k) sum[k] = 0;
    sum_products<L>(sum, first, last, size, rows.q(), [&](const LongAdd& a) { return reinterpret_cast<const C*>(rows.row(a.row)); },
                    [](const LongAdd& a) { return a.factor; }, isa);
    for (int64_t k = 0; k < width; ++k) row[k] = static_cast<T>(sum[k]);
}

SDIM_SP_INLINE void add_any(const LongRows& rows, const LongAdd* first, const LongAdd* last, void* row, int item, uint64_t* sum, Isa isa) {
    const auto with = [&](auto* to) SDIM_SP_LAMBDA {
        switch (rows.bytes()) {
            case 1: return add_as(rows, first, last, to, reinterpret_cast<uint8_t*>(sum), isa);
            case 2: return add_as(rows, first, last, to, reinterpret_cast<uint16_t*>(sum), isa);
            default: return add_as(rows, first, last, to, reinterpret_cast<uint32_t*>(sum), isa);
        }
    };
    switch (item) {
        case 1: return with(static_cast<uint8_t*>(row));
        case 2: return with(static_cast<uint16_t*>(row));
        default: return with(static_cast<uint32_t*>(row));
    }
}

#ifdef SDIM_LR_X86
SDIM_LR_TARGET("avx2")
void add_avx2(const LongRows& rows, const LongAdd* first, const LongAdd* last, void* row, int item, uint64_t* sum) {
    add_any(rows, first, last, row, item, sum, Isa::avx2);
}

SDIM_LR_TARGET("avx512f,avx512bw,avx512dq,avx512vl,avx2,prefer-vector-width=512")
void add_avx512(const LongRows& rows, const LongAdd* first, const LongAdd* last, void* row, int item, uint64_t* sum) {
    add_any(rows, first, last, row, item, sum, Isa::avx512);
}
#endif

}  // namespace

void add_long_rows(const LongRows& rows, const LongAdd* first, const LongAdd* last, void* row, int item, std::vector<uint64_t>& space,
                   Isa isa) {
    const auto words = static_cast<size_t>((rows.width() + 63) / 64 * 8 * rows.bytes());
    if (space.size() < words) space.resize(words);
    uint64_t* const sum = space.data();
    switch (isa) {
#ifdef SDIM_LR_X86
        case Isa::avx512: return add_avx512(rows, first, last, row, item, sum);
        case Isa::avx2: return add_avx2(rows, first, last, row, item, sum);
#endif
        default: return add_any(rows, first, last, row, item, sum, isa);
    }
}

}  // namespace sdim_native
