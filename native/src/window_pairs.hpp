// Exact corrections of small binary windows. The detector graph and its
// boundary stay fixed. Only the set of fired detectors changes.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <memory>
#include <vector>

namespace sdim_native {

class WindowPairs {
    // A score holds (cost, ambiguity, projection). Equal costs with different
    // projections make an ambiguous score. Joining two disjoint subproblems
    // adds their costs and XORs their projections. Changing a projection in
    // either one alone changes the combined projection too.
    using Score = uint64_t;
    static constexpr Score kMask = 65535, kTie = 65536, kCost = ~(kMask | kTie);
    static constexpr Score kMissing = Score{1} << 62;
    static constexpr int kMaxEvents = 32;

    static Score better(Score a, Score b) {
        if ((a & kCost) != (b & kCost)) return a < b ? a : b;
        return a == b ? a : a | kTie;
    }

    static Score add(Score a, Score b) {
        return ((a & kCost) + (b & kCost)) | ((a ^ b) & kMask) | ((a | b) & kTie);
    }

    // One byte describes the fired sites within a group of eight. Its table
    // gives the best correction internal to the group and the later sites
    // where a pair could improve the cost or change the projection.
    struct Group {
        Score local = 0;
        uint64_t later = 0;
    };

    int size_;
    std::vector<Score> single_, pairs_;
    std::vector<Group> groups_;
    std::vector<uint64_t> later_;

    explicit WindowPairs(int n)
        : size_(n), single_(n), pairs_(n * n, kMissing), groups_(n / 8 * 256), later_(n) {}

    Score pair(int i, int j) const { return pairs_[i * size_ + j]; }

    void prepare() {
        // All edge weights are positive. The intermediate vertices of every
        // shortest path are distinct. Floyd-Warshall can therefore propagate
        // the projections and ties with the distances. At most 72 sites
        // with 32-bit arc costs leave ample room in the cost field.
        for (int k = 0; k < size_; ++k) {
            const Score* through = pairs_.data() + k * size_;
            for (int x = 0; x < size_; ++x) {
                Score* row = pairs_.data() + x * size_;
                const Score left = row[k];
                if (left == kMissing || x == k) continue;
                for (int y = 0; y < size_; ++y)
                    if (through[y] != kMissing) row[y] = better(row[y], add(left, through[y]));
            }
        }
        for (int x = 0; x < size_; ++x) {
            for (int y = 0; y < size_; ++y) {
                Score& v = pairs_[x * size_ + y];
                const Score separate = add(single_[x], single_[y]);
                v = better(v, separate);
                // Omit a crossing only if two independent paths to the
                // boundary have the same cost and the same unique projection.
                if (y / 8 > x / 8 && ((v & kTie) || v != separate))
                    later_[x] |= uint64_t{1} << (y - 8);
            }
        }
        for (int base = 0; base < size_; base += 8) {
            Group* row = groups_.data() + (base / 8) * 256;
            for (unsigned bits = 1; bits < 256; ++bits) {
                const int x = base + std::countr_zero(bits);
                const unsigned rest = bits & (bits - 1);
                Score best = add(single_[x], row[rest].local);
                for (unsigned z = rest; z; z &= z - 1) {
                    const int y = base + std::countr_zero(z);
                    best = better(best, add(pair(x, y), row[rest ^ (z & (0u - z))].local));
                }
                row[bits] = {best, later_[x] | row[rest].later};
            }
        }
    }

    // The pair score already includes two paths to the boundary. For an
    // even set every pair of singletons can therefore be grouped, and for
    // an odd set just one singleton has to be chosen separately.
    Score four(int i, int j, int k, int l) const {
        return better(better(add(pair(i, j), pair(k, l)), add(pair(i, k), pair(j, l))),
                      add(pair(i, l), pair(j, k)));
    }

    Score few(int n, const int32_t* e) const {
        if (n == 1) return single_[e[0]];
        if (n == 2) return pair(e[0], e[1]);
        if (n == 3) {
            const int i = e[0], j = e[1], k = e[2];
            return better(better(add(single_[i], pair(j, k)), add(single_[j], pair(i, k))),
                          add(single_[k], pair(i, j)));
        }
        if (n == 4) return four(e[0], e[1], e[2], e[3]);
        const int32_t* v = e + (n == 6);
        const int a = v[0], b = v[1], c = v[2], d = v[3], f = v[4];
        auto first = [&](int i) { return n == 6 ? pair(e[0], i) : single_[i]; };
        Score best = add(first(a), four(b, c, d, f));
        best = better(best, add(first(b), four(a, c, d, f)));
        best = better(best, add(first(c), four(a, b, d, f)));
        best = better(best, add(first(d), four(a, b, c, f)));
        return better(best, add(first(f), four(a, b, c, d)));
    }

  public:
    // Eight sites followed by a suffix of at most 64. The caller also
    // checks that the incoming correction fits in the discarded prefix.
    static constexpr int kMaxSites = 72;

    template <class Tables>
    static std::unique_ptr<const WindowPairs> make(const Tables& t) {
        if (t.n < 8 || t.n % 8 || t.n > kMaxSites) return nullptr;
        auto out = std::unique_ptr<WindowPairs>(new WindowPairs(static_cast<int>(t.n)));
        for (int i = 0; i < out->size_; ++i) {
            const auto& node = t.nodes[i];
            // Even kMaxEvents paths together must fit below kMissing.
            if (node.m1 < 0 || uint64_t(node.m1) >= (kMissing >> 17) / kMaxEvents || node.label > kMask)
                return nullptr;
            out->single_[i] = (uint64_t(node.m1) << 17) | node.label | (node.tie ? kTie : 0);
            Score* row = out->pairs_.data() + i * out->size_;
            row[i] = 0;
            for (auto at = t.arc_start[i]; at < t.arc_start[i + 1]; ++at) {
                const auto& arc = t.arcs[at];
                if (!arc.dist || arc.mask > kMask) return nullptr;
                row[arc.node] = better(row[arc.node], (uint64_t(arc.dist) << 17) | arc.mask);
            }
        }
        out->prepare();
        return out;
    }

    // Scratch belongs to one decode call. The full set of remaining sites
    // after the first group fits in the key. Hash collisions only evict.
    class Lookup {
        const WindowPairs& t;
        struct Cached {
            uint64_t key = 0;
            Score score = 0;
        };
        std::array<Cached, 1024> cache_{};
        int budget_ = 0;

        Score suffix(uint64_t tail) {
            if (!tail) return 0;
            const uint64_t hash = tail * 0x9e3779b97f4a7c15ULL;
            Cached& entry = cache_[hash >> 54];
            if (entry.key == tail) return entry.score;
            const int shift = std::countr_zero(tail) & ~7;
            const unsigned group = unsigned(tail >> shift) & 255u;
            const Score best = split(8 + shift, group, group, tail ^ (uint64_t(group) << shift));
            if (best != kMissing) entry = {tail, best};
            return best;
        }

        // A site declined for a crossing stays available for internal
        // matching. No partial minimum is returned if the search runs out.
        Score split(int base, unsigned group, unsigned pending, uint64_t tail) {
            const Group* row = t.groups_.data() + (base / 8) * 256;
            if (!(row[pending].later & tail)) {
                const Score rest = suffix(tail);
                return rest == kMissing ? kMissing : add(row[group].local, rest);
            }
            int x;
            unsigned chosen;
            uint64_t options;
            do {
                x = base + std::countr_zero(pending);
                chosen = pending & (0u - pending);
                pending ^= chosen;
                options = t.later_[x] & tail;
            } while (!options);
            Score best = split(base, group, pending, tail);
            if (best == kMissing) return best;
            for (uint64_t y = options; y; y &= y - 1) {
                if (!budget_) return kMissing;
                --budget_;
                const Score sub = split(base, group ^ chosen, pending, tail ^ (y & (uint64_t{0} - y)));
                if (sub == kMissing) return sub;
                best = better(best, add(t.pair(x, 8 + std::countr_zero(y)), sub));
            }
            return best;
        }

      public:
        explicit Lookup(const WindowPairs& tables) : t(tables) {}

        // 0 for the general matcher, -1 for a genuine tie, 1 for a unique
        // projection. The set bits in prefix and suffix are the events e.
        int solve(int n, const int32_t* e, uint64_t prefix, uint64_t extra, int keep, uint64_t& mask) {
            if (n <= 0 || n > kMaxEvents) return 0;
            assert(keep >= 8 && keep <= 64 && keep % 8 == 0 && t.size_ - keep >= 8 && t.size_ - keep <= 64);
            assert((keep == 64 || !(prefix >> keep)) && (t.size_ - keep == 64 || !(extra >> (t.size_ - keep))));
            assert(std::popcount(prefix) + std::popcount(extra) == n);
            Score v;
            if (n <= 6) {
                v = t.few(n, e);
            } else {
                budget_ = 64;
                const unsigned group = unsigned(prefix & 255);
                v = split(0, group, group, (prefix >> 8) | (extra << (keep - 8)));
            }
            if (v == kMissing) return 0;
            if (v & kTie) return -1;
            mask = v & kMask;
            return 1;
        }
    };
};

}  // namespace sdim_native
