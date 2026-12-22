// The kernel of the event sampler at q > 2, with rows of residues. docs/noise-events.md has the rules that fix every
// value, and sdim/_poisson_kernel.py is the same kernel in numba.
#include "poisson_rows.hpp"

#include "poisson_lanes.hpp"

namespace sdim_native {
namespace {

using namespace lanes;

// Products mod q of a residue and the value of an entry. At odd q the values are in Montgomery form.
struct Odd {
    uint64_t q, nprime;

    SDIM_PR_INLINE uint64_t times(uint64_t a, uint64_t value) const {
        const uint64_t t = a * value;
        const uint64_t m = (t & 0xFFFFFFFFu) * nprime & 0xFFFFFFFFu;
        const uint64_t r = (t + m * q) >> 32;
        return r >= q ? r - q : r;
    }
};

struct Even {
    uint64_t q, nprime;

    SDIM_PR_INLINE uint64_t times(uint64_t a, uint64_t value) const { return a * value % q; }
};

// floor(x * y / 2**64) for y < 2**32.
SDIM_PR_INLINE uint64_t high(uint64_t x, uint64_t y) {
    return ((x >> 32) * y + ((x & 0xFFFFFFFFu) * y >> 32)) >> 32;
}

template <class T, class Mod>
SDIM_PR_INLINE void add_entries(T* row, const uint64_t* e, int64_t n, uint64_t a, const Mod& mod) {
    for (int64_t k = 0; k < n; ++k) {
        T& to = row[e[k] & 0xFFFFFFFFu];
        const uint64_t sum = to + mod.times(a, e[k] >> 32);
        to = static_cast<T>(sum >= mod.q ? sum - mod.q : sum);
    }
}

// Lines whose sources all have kSize entries.
template <int kSize, class T, class Mod>
void add_lines(uint8_t* out, const uint64_t* entry, const Where& w, const uint64_t* words, const Round& at, int n,
               const int* which, const Mod& mod) {
    for (int j = 0; j < n; ++j) {
        const int i = which ? which[j] : j;
        const uint64_t a = 1 + high(w.values(words, i)[0], mod.q - 1);
        add_entries(reinterpret_cast<T*>(out + at.base[j]), entry + static_cast<size_t>(at.source[j]) * kSize, kSize, a,
                    mod);
    }
}

// Any other sources, whose rows are lists of entries.
template <class T, class Mod>
void add_lists(const EventPlanQ& p, const int64_t* f, const Where& w, const uint64_t* words, const Round& at, int n,
               const int* which, Seen& seen, uint8_t* out, const Mod& mod) {
    const int64_t rank = f[kRank];
    for (int j = 0; j < n; ++j) {
        const int i = which ? which[j] : j;
        const auto source = static_cast<int64_t>(at.source[j]);
        const uint64_t* value = w.values(words, i);
        const int64_t* row = p.entries + f[kRow] + source * rank;
        T* to = reinterpret_cast<T*>(out + at.base[j]);
        if (f[kKind] == kLine) {
            add_entries(to, p.entry + row[0], row[1] - row[0], 1 + high(value[0], mod.q - 1), mod);
            continue;
        }
        const uint64_t* factor = nullptr;
        if (f[kKind] == kOnce) {
            factor = first_event_factors(p, f, w, at, j, value[0], seen);
            if (!factor) {
                continue;
            }
        }
        uint64_t x = 0;
        for (int64_t r = 0; r < rank; ++r) {
            uint64_t a;
            if (factor) {
                a = factor[r];
            } else {
                if (r % p.per_word == 0) {
                    x = value[kLanes * (r / p.per_word)];
                }
                a = high(x, mod.q);
                x *= mod.q;
            }
            if (a) {
                add_entries(to, p.entry + row[r], row[r + 1] - row[r], a, mod);
            }
        }
    }
}

template <class V, class T, class Mod>
SDIM_PR_INLINE bool draw(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    const Mod mod{p.q, p.nprime};
    return draw_tiles<V>(
        p, first, n, out, few,
        [&p, mod](const int64_t* f, const Where& w, const uint64_t* words, const Round& at, int events,
                  const int* which, Seen& seen, uint8_t* tile) {
            const uint64_t* entry = p.entry + f[kEntry];
            switch (f[kKind] == kLine ? f[kWidth] : 0) {
                case 1: return add_lines<1, T>(tile, entry, w, words, at, events, which, mod);
                case 2: return add_lines<2, T>(tile, entry, w, words, at, events, which, mod);
                case 4: return add_lines<4, T>(tile, entry, w, words, at, events, which, mod);
                case 6: return add_lines<6, T>(tile, entry, w, words, at, events, which, mod);
                case 8: return add_lines<8, T>(tile, entry, w, words, at, events, which, mod);
                default: return add_lists<T>(p, f, w, words, at, events, which, seen, tile, mod);
            }
        });
}

// `draw` for the type of a row and the parity of q.
template <class V>
SDIM_PR_INLINE bool draw_typed(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    const bool odd = p.q % 2 != 0;
    if (p.q <= 1 << 8) {
        return odd ? draw<V, uint8_t, Odd>(p, first, n, out, few) : draw<V, uint8_t, Even>(p, first, n, out, few);
    }
    if (p.q <= 1 << 16) {
        return odd ? draw<V, uint16_t, Odd>(p, first, n, out, few) : draw<V, uint16_t, Even>(p, first, n, out, few);
    }
    return odd ? draw<V, uint32_t, Odd>(p, first, n, out, few) : draw<V, uint32_t, Even>(p, first, n, out, few);
}

#if defined(SDIM_PR_X86)
SDIM_PR_TARGET("avx2")
bool draw_avx2(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    return draw_typed<Avx2>(p, first, n, out, few);
}

SDIM_PR_TARGET(SDIM_PR_512)
bool draw_avx512(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few) {
    return draw_typed<Avx512>(p, first, n, out, few);
}
#endif

bool draw_with(const EventPlanQ& p, int64_t first, int64_t n, uint8_t* out, Few* few, Isa isa) {
    switch (isa) {
#if defined(SDIM_PR_X86)
        case Isa::avx512: return draw_avx512(p, first, n, out, few);
        case Isa::avx2: return draw_avx2(p, first, n, out, few);
#elif defined(SDIM_PR_NEON)
        case Isa::neon: return draw_typed<Neon>(p, first, n, out, few);
#endif
        default: return draw_typed<Scalar>(p, first, n, out, few);
    }
}

}  // namespace

int residue_bytes(uint64_t q) { return q <= 1 << 8 ? 1 : q <= 1 << 16 ? 2 : 4; }

void draw_event_rows(const EventPlanQ& plan, int64_t first, int64_t n, uint8_t* out, Isa isa) {
    draw_with(plan, first, n, out, nullptr, isa);
}

bool draw_few_rows(const EventPlanQ& plan, int64_t tile, int64_t first, int64_t n, uint8_t* out, Isa isa) {
    Few few;
    few.first = first;
    few.n = n;
    return draw_with(plan, tile, 1, out, &few, isa);
}

}  // namespace sdim_native
