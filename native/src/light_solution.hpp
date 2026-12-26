// The search of union-find for a lighter solution of a cluster at q = 2 and 3, on words of bits.
//
// A solution has a value mod q for each of the n edges of the cluster, and `rows` rows can be added to it. The result is the
// one of `Grower::try_all` and `Grower::descend` (decode_growth.cpp): the first lightest combination in the same order, and
// the same steps of the greedy descent.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

#include "cpu.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define SDIM_LIGHT_POPCNT 1
#define SDIM_LIGHT_INLINE inline __attribute__((always_inline))
#define SDIM_LIGHT_TARGET __attribute__((target("popcnt")))
#elif defined(_MSC_VER) && !defined(__clang__)
#define SDIM_LIGHT_INLINE __forceinline
#else
#define SDIM_LIGHT_INLINE inline
#endif

namespace sdim_native::light {

// The most edges of a cluster that the search takes.
constexpr int32_t kMostEdges = 256;

struct Search {
    int32_t edges, rows;
    const int32_t* begin;       // row k has the entries begin[k] .. begin[k + 1] - 1 of `cols` and `values`
    const int32_t* cols;
    const uint32_t* values;
    uint64_t* x;                // the solution, replaced by the lighter one
    int64_t weight, least;      // of x, and a weight that no solution goes below
    bool all;                   // every combination, or the greedy descent. At most 62 rows with `all`
};

// W words of values mod 2, or mod 3 as one plane for the ones and one for the twos.
template <int W, bool kThree>
struct Values {
    static constexpr int kPlanes = kThree ? 2 : 1;
    uint64_t w[kPlanes][W];

    SDIM_LIGHT_INLINE void clear() {
        for (auto& plane : w)
            for (uint64_t& word : plane) word = 0;
    }
    SDIM_LIGHT_INLINE void set(int32_t at, uint64_t value) {
        if (value != 0) w[value - 1][at >> 6] |= uint64_t{1} << (at & 63);
    }
    SDIM_LIGHT_INLINE uint64_t get(int32_t at) const {
        uint64_t value = (w[0][at >> 6] >> (at & 63)) & 1;
        if constexpr (kThree) value += 2 * ((w[1][at >> 6] >> (at & 63)) & 1);
        return value;
    }
    SDIM_LIGHT_INLINE uint64_t used(int i) const {
        if constexpr (kThree) return w[0][i] | w[1][i];
        else return w[0][i];
    }
    SDIM_LIGHT_INLINE int64_t weight() const {
        int64_t sum = 0;
        for (int i = 0; i < W; ++i) sum += std::popcount(used(i));
        return sum;
    }
    SDIM_LIGHT_INLINE bool meets(const Values& b) const {
        uint64_t both = 0;
        for (int i = 0; i < W; ++i) both |= used(i) & b.used(i);
        return both != 0;
    }
    SDIM_LIGHT_INLINE Values plus(const Values& b) const {
        Values sum;
        for (int i = 0; i < W; ++i) {
            if constexpr (kThree) {
                const uint64_t a1 = w[0][i], a2 = w[1][i], b1 = b.w[0][i], b2 = b.w[1][i];
                sum.w[0][i] = (a1 & ~(b1 | b2)) | (b1 & ~(a1 | a2)) | (a2 & b2);
                sum.w[1][i] = (a2 & ~(b1 | b2)) | (b2 & ~(a1 | a2)) | (a1 & b1);
            } else {
                sum.w[0][i] = w[0][i] ^ b.w[0][i];
            }
        }
        return sum;
    }
};

// Every combination of the rows of each part, in lexicographic order. The first lightest stays. Rows that share an edge
// belong together.
template <int W, bool kThree>
SDIM_LIGHT_INLINE void try_all(Values<W, kThree>& x, const Values<W, kThree>* row, int32_t rows, int64_t weight, int64_t least) {
    using V = Values<W, kThree>;
    constexpr int kLast = kThree ? 2 : 1;
    uint64_t done = 0;
    for (int32_t first = 0; first < rows && weight > least; ++first) {
        if ((done >> first) & 1) continue;
        uint64_t part = uint64_t{1} << first;
        for (uint64_t before = 0; before != part;) {
            before = part;
            for (int32_t k = first + 1; k < rows; ++k) {
                if ((part >> k) & 1) continue;
                for (int32_t j = first; j < rows; ++j) {
                    if (((part >> j) & 1) && row[j].meets(row[k])) {
                        part |= uint64_t{1} << k;
                        break;
                    }
                }
            }
        }
        done |= part;
        // The last row of the part is not stepped through: each of its multiples is weighed at once. step[t] is what the
        // solution gains when the t + 1 rows before it turn, the one next to it first.
        int32_t inner = rows - 1;
        while (!((part >> inner) & 1)) --inner;
        V step[64];
        int turned[64];
        int outer = 0;
        for (int32_t k = inner - 1; k >= first; --k) {
            if (!((part >> k) & 1)) continue;
            step[outer] = outer == 0 ? row[k] : step[outer - 1].plus(row[k]);
            turned[outer++] = 0;
        }
        const V last = row[inner];
        V now = x;
        int64_t lightest = weight;
        while (true) {
            V with = now;
            for (int times = 0;; ++times) {
                const int64_t to = with.weight();
                if (to < lightest) {
                    lightest = to;
                    x = with;
                }
                if (times == kLast) break;
                with = with.plus(last);
            }
            if (lightest <= least) break;
            int t = 0;
            while (t < outer && turned[t] == kLast) turned[t++] = 0;
            if (t == outer) break;    // every combination was tried
            ++turned[t];
            now = now.plus(step[t]);
        }
        weight = lightest;
    }
}

template <int W, bool kThree>
SDIM_LIGHT_INLINE void descend(Values<W, kThree>& x, const Values<W, kThree>* row, int32_t rows, int64_t weight) {
    for (bool improved = true; improved;) {
        improved = false;
        for (int32_t k = 0; k < rows; ++k) {
            Values<W, kThree> more = row[k];
            for (int times = 1; times <= (kThree ? 2 : 1); ++times) {
                if (times == 2) more = more.plus(row[k]);
                const auto with = x.plus(more);
                const int64_t to = with.weight();
                if (to >= weight) continue;
                x = with;
                weight = to;
                improved = true;
            }
        }
    }
}

template <int W, bool kThree>
SDIM_LIGHT_INLINE void run(const Search& s) {
    using V = Values<W, kThree>;
    V x, row[64 * W];
    x.clear();
    for (int32_t j = 0; j < s.edges; ++j) x.set(j, s.x[j]);
    for (int32_t k = 0; k < s.rows; ++k) {
        row[k].clear();
        for (int32_t p = s.begin[k]; p < s.begin[k + 1]; ++p) row[k].set(s.cols[p], s.values[p]);
    }
    if (s.all)
        try_all<W, kThree>(x, row, s.rows, s.weight, s.least);
    else
        descend<W, kThree>(x, row, s.rows, s.weight);
    for (int32_t j = 0; j < s.edges; ++j) s.x[j] = x.get(j);
}

template <bool kThree>
SDIM_LIGHT_INLINE void sized(const Search& s) {
    if (s.edges <= 64) run<1, kThree>(s);
    else if (s.edges <= 128) run<2, kThree>(s);
    else run<4, kThree>(s);
}

inline void plain(const Search& s, bool three) { three ? sized<true>(s) : sized<false>(s); }

#ifdef SDIM_LIGHT_POPCNT
SDIM_LIGHT_TARGET inline void counted(const Search& s, bool three) { three ? sized<true>(s) : sized<false>(s); }
#endif

// For at most kMostEdges edges and rows, at q = 2, or 3 with `three`.
inline void lighten(const Search& s, bool three) {
#ifdef SDIM_LIGHT_POPCNT
    static const bool there = isa_supported(Isa::avx2);    // which asks for POPCNT too
    if (there) return counted(s, three);
#endif
    plain(s, three);
}

}  // namespace sdim_native::light
