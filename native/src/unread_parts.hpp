// Connected components of a decoder graph, computed once when its tables are built.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sdim_native {

struct UnreadParts {
    std::vector<uint8_t> skip;  // One byte per detector, or empty when every detector stays.
    int64_t max_cells = 0;      // Upper bound for any one omitted cluster's elimination matrix.
};

// A boundary ends an edge. Two boundary edges do not join their components.
// A part with no boundary stays, since its syndrome can make the whole shot unsolvable.
class UnreadPartsBuilder {
    struct Part {
        int32_t parent = -1;  // Minus the number of detectors at a root.
        bool boundary = false;
        bool needed = false;
        int64_t edges = 0;
    };

    std::vector<Part> parts_;

    int32_t root(int64_t t) {
        if (t < 0 || t >= static_cast<int64_t>(parts_.size()))
            throw std::invalid_argument("detector outside the decoder graph");
        auto i = static_cast<int32_t>(t);
        while (parts_[i].parent >= 0) {
            const int32_t parent = parts_[i].parent;
            if (parts_[parent].parent >= 0) parts_[i].parent = parts_[parent].parent;
            i = parent;
        }
        return i;
    }

public:
    explicit UnreadPartsBuilder(int64_t detectors) {
        if (detectors < 0 || detectors > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument("invalid number of detectors in the decoder graph");
        parts_.resize(static_cast<std::size_t>(detectors));
    }

    // Add each edge once, using -1 or the detector count for its missing second end.
    void add(int64_t u, int64_t v, bool moves) {
        int32_t a = root(u);
        if (v == -1 || v == static_cast<int64_t>(parts_.size())) {
            parts_[a].boundary = true;
        } else {
            int32_t b = root(v);
            if (a != b) {
                if (parts_[a].parent > parts_[b].parent) std::swap(a, b);
                Part& big = parts_[a];
                Part& small = parts_[b];
                big.parent += small.parent;
                small.parent = a;
                big.boundary |= small.boundary;
                big.needed |= small.needed;
                big.edges += small.edges;
            }
        }
        ++parts_[a].edges;
        parts_[a].needed |= moves;
    }

    void keep(int64_t u) { parts_[root(u)].needed = true; }

    UnreadParts finish() {
        UnreadParts result;
        for (int64_t t = 0; t < static_cast<int64_t>(parts_.size()); ++t) {
            const int32_t r = root(t);
            const Part& part = parts_[r];
            if (part.needed || !part.boundary) continue;
            if (result.skip.empty()) result.skip.resize(parts_.size());
            result.skip[t] = 1;
            if (r != t) continue;
            const int64_t size = -part.parent;
            const int64_t limit = std::numeric_limits<int64_t>::max();
            const int64_t cells = part.edges >= limit / size ? limit : size * (part.edges + 1);
            result.max_cells = std::max(result.max_cells, cells);
        }
        return result;
    }
};

}  // namespace sdim_native
