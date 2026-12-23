// The correction of section 19.8 of sdim/tableau/MAGIC.md at q = 2 for a model of any size.
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "magic_walk.hpp"

namespace sdim_magic {

class AnyCorrection {
public:
    struct Scratch {
        std::vector<uint32_t> count, place, left, sum, todo;
        std::vector<uint8_t> out;
        std::vector<uint64_t> bits;
    };

    AnyCorrection() = default;
    // Run r has the gauge columns col[ptr[r] .. ptr[r + 1] - 1], all below columns.
    AnyCorrection(const std::vector<int64_t>& ptr, const std::vector<int64_t>& col, int64_t columns)
        : ptr_(ptr), col_(col.begin(), col.end()), columns_(static_cast<size_t>(columns)) {}

    Scratch scratch() const {
        Scratch at;
        at.count.assign(columns_, 0);
        at.place.resize(columns_);
        at.sum.resize(columns_);
        return at;
    }

    // The odd terms that the offset holds once more (sdim_magic::correction), for any number of terms and columns.
    // The terms are those of the runs odd[0 .. n - 1], and flip(run) adds the image of a run.
    template <typename Flip>
    void operator()(const uint32_t* odd, size_t n, Scratch& at, Flip&& flip) const {
        if (n < 2) return;
        auto& left = at.left;
        left.assign(odd, odd + n);
        const auto each = [&](uint32_t run, auto&& use) {
            for (int64_t e = ptr_[run]; e < ptr_[run + 1]; ++e) use(col_[e]);
        };
        // A term with a column of its own and one without a column do not count, again and again. The sum of the places
        // of the terms with a column names the last one.
        auto& todo = at.todo;
        auto& out = at.out;
        todo.clear();
        out.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            const auto place = static_cast<uint32_t>(i);
            each(left[i], [&](uint32_t c) { at.sum[c] = at.count[c]++ ? at.sum[c] + place : place; });
        }
        for (size_t i = 0; i < n; ++i) {
            bool leaves = ptr_[left[i]] == ptr_[left[i] + 1];
            each(left[i], [&](uint32_t c) { leaves |= at.count[c] == 1; });
            if (leaves) out[i] = 1, todo.push_back(static_cast<uint32_t>(i));
        }
        while (!todo.empty()) {
            const uint32_t i = todo.back();
            todo.pop_back();
            each(left[i], [&](uint32_t c) {
                at.sum[c] -= i;
                if (--at.count[c] == 1 && !out[at.sum[c]]) out[at.sum[c]] = 1, todo.push_back(at.sum[c]);
            });
        }
        size_t kept = 0;
        for (size_t i = 0; i < n; ++i)
            if (!out[i]) left[kept++] = left[i];
        left.resize(kept);
        if (left.empty()) return;
        // The columns that are left, by the order in which they come up.
        uint32_t cols = 0;
        for (uint32_t r : left)
            each(r, [&](uint32_t c) {
                if (at.count[c]) {
                    at.count[c] = 0;
                    at.place[c] = cols++;
                }
            });
        const size_t m = left.size();
        if (m <= 64 && cols <= 64) {
            sdim_magic::Axis axis[64];
            const sdim_magic::Axis* terms[64];
            for (size_t i = 0; i < m; ++i) {
                axis[i].gauge = 0;
                each(left[i], [&](uint32_t c) { axis[i].gauge |= uint64_t{1} << at.place[c]; });
                axis[i].img = {};
                axis[i].img.toggle(static_cast<int>(i));
                terms[i] = &axis[i];
            }
            const int k = static_cast<int>(m);
            const auto flips = m <= 32 && cols <= 32 ? sdim_magic::correction_of_word(terms, k) : sdim_magic::correction_of_few(terms, k);
            for (uint64_t v = flips.word[0]; v; v &= v - 1) flip(left[std::countr_zero(v)]);
            return;
        }
        many(at, m, cols, flip);
    }

private:
    std::vector<int64_t> ptr_;
    std::vector<uint32_t> col_;
    size_t columns_ = 0;

    // correction_of_few with rows of any number of words.
    template <typename Flip>
    void many(Scratch& at, size_t m, uint32_t cols, Flip&& flip) const {
        const size_t made = (m + 63) / 64, wide = std::max<size_t>((cols + 63) / 64, made), step = wide + made;
        at.bits.assign(2 * m * step, 0);
        uint64_t* const rows = at.bits.data();     // a row to clear, and the terms it is made of
        uint64_t* const basis = rows + m * step;  // the null vectors, and then the radical
        const auto low = [](const uint64_t* v, size_t words) {
            for (size_t w = 0; w < words; ++w)
                if (v[w]) return static_cast<int64_t>(64 * w) + std::countr_zero(v[w]);
            return int64_t{-1};
        };
        const auto plus = [](uint64_t* to, const uint64_t* from, size_t words) {
            for (size_t w = 0; w < words; ++w) to[w] ^= from[w];
        };
        // Clears the rows from the top. put(i) takes the rows that end up empty.
        const auto clear = [&](size_t count, auto&& put) {
            std::vector<int64_t> of(64 * wide, -1);
            for (size_t i = 0; i < count; ++i) {
                uint64_t* const v = rows + i * step;
                int64_t p;
                while ((p = low(v, wide)) >= 0 && of[p] >= 0) plus(v, rows + of[p] * step, step);
                if (p >= 0) of[p] = static_cast<int64_t>(i);
                else put(v + wide);
            }
        };
        for (size_t i = 0; i < m; ++i) {
            for (int64_t e = ptr_[at.left[i]]; e < ptr_[at.left[i] + 1]; ++e) {
                const uint32_t c = at.place[col_[e]];
                rows[i * step + (c >> 6)] ^= uint64_t{1} << (c & 63);
            }
            rows[i * step + wide + (i >> 6)] |= uint64_t{1} << (i & 63);
        }
        size_t size = 0;
        clear(m, [&](const uint64_t* v) { std::copy(v, v + made, basis + made * size++); });
        std::fill(rows, rows + m * step, 0);
        for (size_t i = 0; i < size; ++i) {
            for (size_t j = 0; j < size; ++j) {
                int ones = 0;
                for (size_t w = 0; w < made; ++w) ones += std::popcount(basis[made * i + w] & basis[made * j + w]);
                rows[i * step + (j >> 6)] |= static_cast<uint64_t>(ones & 1) << (j & 63);
            }
            std::copy(basis + made * i, basis + made * (i + 1), rows + i * step + wide);
        }
        size_t count = 0;
        std::vector<uint64_t> c(made);
        clear(size, [&](const uint64_t* v) {
            std::copy(v, v + made, c.begin());
            const auto has = [&](const uint64_t* x, int64_t p) { return ((x[p >> 6] >> (p & 63)) & 1) != 0; };
            for (size_t j = 0; j < count; ++j)
                if (has(c.data(), low(basis + made * j, made))) plus(c.data(), basis + made * j, made);
            const int64_t p = low(c.data(), made);
            for (size_t j = 0; j < count; ++j)
                if (has(basis + made * j, p)) plus(basis + made * j, c.data(), made);
            std::copy(c.begin(), c.end(), basis + made * count++);
        });
        for (size_t j = 0; j < count; ++j) {
            int ones = 0;
            for (size_t w = 0; w < made; ++w) ones += std::popcount(basis[made * j + w]);
            if (ones & 2) flip(at.left[low(basis + made * j, made)]);
        }
    }
};

}  // namespace sdim_magic
