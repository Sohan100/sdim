// quick_count (poisson_rows.hpp) with the sums that it makes for a mean kept. A thread keeps the tables of the last means, since
// a sampler asks for the same few again and again, and so do new circuits of one kind. Then a count takes one search. The first
// samples of a new process are done sooner if the first count of a mean makes no table, so the caller can put it off to the second.
#pragma once

#include "poisson_rows.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace sdim_native {

class KeptCounts {
public:
    // quick_count(mean, u), to the last bit of every comparison. Without `at_once` the first count of a mean makes no table.
    static int64_t count(double mean, uint64_t u, bool at_once = true) {
        if (!(mean > 0.0 && mean <= kMostMean)) return quick_count(mean, u);
        thread_local KeptCounts kept;
        int at = 0;
        while (at < kTables && kept.means_[static_cast<size_t>(at)] != mean) ++at;
        if (at == kTables) {
            if (!at_once && std::find(kept.once_.begin(), kept.once_.end(), mean) == kept.once_.end()) {
                kept.once_[static_cast<size_t>(kept.next_once_)] = mean;
                kept.next_once_ = (kept.next_once_ + 1) % kTables;
                return quick_count(mean, u);
            }
            at = kept.next_;
            kept.next_ = (at + 1) % kTables;
            kept.means_[static_cast<size_t>(at)] = 0.0;
            kept.tables_[static_cast<size_t>(at)].make(mean);
            kept.means_[static_cast<size_t>(at)] = mean;
        }
        return kept.tables_[static_cast<size_t>(at)].find(u);
    }

private:
    static constexpr int kTables = 16;
    static constexpr double kMostMean = 4096.0;     // whose table has 1,200 sums

    struct Table {
        double sum = 0.0;
        int64_t first = 0;      // reached[k] is P(N <= first + k) * sum
        std::vector<double> reached;

        void make(double of) {
            const auto middle = static_cast<int64_t>(of);
            const double inverse = 1.0 / of;
            // The terms and the order of every sum are those of quick_count.
            double term = 1.0, below = 0.0, above = 0.0;
            int64_t low = middle;
            for (; low > 0 && term > 0x1p-60; --low) {
                term *= static_cast<double>(low) * inverse;
                below += term;
            }
            first = low - 1;
            const auto down = static_cast<size_t>(middle - low);
            reached.resize(down + 1);
            double now = below;
            term = 1.0;
            reached[down] = now;                    // for middle - 1
            for (size_t k = down; k > 0; --k) {     // term is that of low + k - 1
                term *= static_cast<double>(low + static_cast<int64_t>(k)) * inverse;
                now -= term;
                reached[k - 1] = now;
            }
            term = 1.0;
            now = below;
            for (int64_t n = middle; term > 0x1p-60;) {
                above += term;
                now += term;
                reached.push_back(now);
                term *= of / static_cast<double>(++n);
            }
            sum = below + above;
        }

        int64_t find(uint64_t u) const {
            constexpr double kError = 1e-10;
            const double x = (static_cast<double>(u >> 32) * 0x1p-32 + static_cast<double>(u & 0xFFFFFFFFu) * 0x1p-64) * sum;
            const double error = kError * sum;
            const auto at = std::upper_bound(reached.begin(), reached.end(), x);
            if (at == reached.begin() || at == reached.end()) return -1;
            const int64_t n = first + (at - reached.begin());
            return *at - x <= error || (n > 0 && x - at[-1] <= error) ? -1 : n;
        }
    };

    std::array<double, kTables> means_{};       // 0 for no table
    std::array<Table, kTables> tables_;
    std::array<double, kTables> once_{};        // the last means that had no table when a count was asked for
    int next_ = 0, next_once_ = 0;
};

}  // namespace sdim_native
