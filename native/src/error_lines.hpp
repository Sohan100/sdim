// The model of a walk over a circuit object (error_walk.hpp) as lines before, blocks of lines that repeat with a shift of the
// detectors, and lines behind (native/core-error-model.md). Private.
#pragma once

#include "dem_parts.hpp"
#include "error_walk.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sdim_native {

// The noise gates of each section, to be merged into its lines. Sections lie plain, block, plain, ..., block, plain.
struct LineSections {
    struct Section {
        Walk::Written gates;
        int64_t shift = 0;          // to add to every detector of its lines
    };
    struct Repeated {
        int64_t count = 0, per_pass = 0;
    };
    std::vector<Section> sections;
    std::vector<Repeated> blocks;       // in the order of the circuit
    int64_t detectors = 0;              // of the written-out passes: targets from here on are observables
    bool stopped = false;
};

namespace lines_detail {

// The probability that `p` becomes after `times` rounds of merging it with each of `add`.
inline double merged_times(double p, const std::vector<double>& add, int64_t times) {
    constexpr int64_t kOneByOne = int64_t{1} << 20;
    int64_t done = 0;
    for (; done < times && done < kOneByOne; ++done) {
        const double before = p;
        for (const double x : add) p = merge_probabilities(p, x);
        if (p == before) return p;      // and so does every round after this one
    }
    if (done == times) return p;
    double one = 0.0;
    for (const double x : add) one = merge_probabilities(one, x);
    for (int64_t left = times - done; left; left >>= 1) {
        if (left & 1) p = merge_probabilities(p, one);
        one = merge_probabilities(one, one);
    }
    return p;
}

inline uint64_t inverse(uint64_t a, uint64_t q) {
    uint64_t out = 1;
    for (uint64_t e = q - 2; e; e >>= 1, a = a * a % q)
        if (e & 1) out = out * a % q;
    return out;
}

struct Hash {
    size_t operator()(const std::vector<int64_t>& v) const {
        uint64_t h = 1469598103934665603u;
        for (const int64_t x : v) h = (h ^ static_cast<uint64_t>(x)) * 1099511628211u;
        return static_cast<size_t>(h);
    }
};

struct Line {
    std::vector<size_t> gates;      // copies that give it, in the order of the circuit
    int64_t lowest = 0;             // its lowest detector, or the number of detectors where it has none
    bool merged = false;            // a rank-1 line, which other gates join
};

}  // namespace lines_detail

// The sections of the model, or false where they are too large to write out. It writes out span + 1 passes of each block (all
// of them where there are no more) and puts each line with a detector where its lowest detector lies: from that many passes
// on the lines repeat, which native/core-error-model.md argues.
inline bool line_sections(const Walk& walk, uint64_t q, LineSections& out) {
    using lines_detail::Line;
    const size_t n_blocks = walk.blocks.size();
    // By block in the order of the circuit; the walk has them the other way round.
    std::vector<int64_t> keep(n_blocks), span(n_blocks), per_pass(n_blocks), passes(n_blocks), written(n_blocks), more(n_blocks);
    for (size_t w = 0; w < n_blocks; ++w) {
        const size_t j = n_blocks - 1 - w;
        const Block& block = walk.blocks[w];
        passes[j] = block.copies + 1;
        span[j] = block.span;
        per_pass[j] = block.per_pass;
        written[j] = std::min(passes[j], block.span + 1);
        more[j] = passes[j] - written[j];
        keep[w] = written[j] - 1;
    }
    const std::vector<Block> list = walk.with_copies(keep);
    const auto [detectors, operations] = walk.totals_with(list);
    if (operations > kMostOperations || detectors > kMostDetectors) return false;
    const std::vector<Walk::Copy> copies = walk.order(list);
    const std::vector<size_t> first_probe = walk.first_probes();
    // The first written detector of each block.
    std::vector<int64_t> start(n_blocks);
    int64_t behind = 0;
    for (size_t w = 0; w < n_blocks; ++w) {
        const size_t j = n_blocks - 1 - w;
        const int64_t end = static_cast<int64_t>(walk.blocks[w].det_first) + behind + written[j] * per_pass[j];
        start[j] = detectors - end;
        behind += list[w].skipped();
    }
    // The section of a detector: the first `span` passes of a block go with what is in front of it, the pass after them
    // is the block, and the rest goes with what is behind.
    const auto section_at = [&](int64_t detector) {
        int32_t section = 0;
        for (size_t j = 0; j < n_blocks; ++j) {
            const int64_t own = start[j] + std::min(span[j], written[j]) * per_pass[j], end = start[j] + written[j] * per_pass[j];
            if (detector < own) break;
            if (detector < end) return static_cast<int32_t>(2 * j + 1);
            section = static_cast<int32_t>(2 * j + 2);
        }
        return section;
    };
    // A block is folded if it has more passes than are written out.
    const auto folded = [&](int32_t j) { return more[static_cast<size_t>(j)] > 0; };

    // The lines of the circuit with `written` passes of each block.
    std::vector<Line> lines;
    std::unordered_map<std::vector<int64_t>, size_t, lines_detail::Hash> by_targets;
    std::vector<int64_t> key;
    for (size_t c = 0; c < copies.size(); ++c) {
        if (c % (1 << 16) == 0 && walk.interrupted != nullptr && walk.interrupted()) {
            out.stopped = true;
            return true;
        }
        const size_t g = copies[c].gate;
        const bool table = walk.table_of[g] >= 0;
        if (!table && walk.gates.prob[g] <= 0.0) continue;
        int64_t rank = 0, lowest = detectors;
        key.clear();
        for (size_t p = first_probe[g + 1]; p-- > first_probe[g];) {
            const size_t before = key.size();
            walk.response(p, copies[c].det, detectors, [&](int64_t target, uint32_t value) {
                key.push_back(target);
                key.push_back(value);
                lowest = std::min(lowest, target);
            });
            rank += key.size() > before;
            key.push_back(-1);
        }
        if (!table && !rank) continue;
        if (table || rank > 1) {
            lines.push_back({{c}, lowest, false});
            continue;
        }
        key.erase(std::remove(key.begin(), key.end(), int64_t{-1}), key.end());
        const uint64_t scale = lines_detail::inverse(static_cast<uint64_t>(key[1]), q);
        for (size_t i = 1; i < key.size(); i += 2)
            key[i] = static_cast<int64_t>(static_cast<uint64_t>(key[i]) * scale % q);
        const auto [found, fresh] = by_targets.emplace(key, lines.size());
        if (fresh) lines.push_back({{}, lowest, true});
        lines[found->second].gates.push_back(c);
    }

    std::vector<double> pi_of(copies.size(), -1.0);
    std::vector<int32_t> section_of(copies.size(), -1);
    for (Line& line : lines) {
        const Walk::Copy& first = copies[line.gates.front()];
        const bool detector = line.lowest < detectors;
        // A rank-1 line that every pass adds to: of a block without detectors, or with observables only.
        bool accumulates = false;
        for (const size_t c : line.gates) {
            const int32_t j = copies[c].block;
            accumulates = accumulates || (line.merged && j >= 0 && folded(j) && (!detector || !per_pass[static_cast<size_t>(j)]));
        }
        int32_t section = detector ? section_at(line.lowest) : 2 * (first.block < 0 ? first.part : first.block);
        if (accumulates) {
            // Its probability over every pass, on the first of its gates.
            double p = 0.0;
            for (size_t i = 0; i < line.gates.size();) {
                const Walk::Copy& copy = copies[line.gates[i]];
                if (copy.block < 0 || !folded(copy.block) || (detector && per_pass[static_cast<size_t>(copy.block)])) {
                    p = merge_probabilities(p, walk.gates.pi[copy.gate]);
                    ++i;
                    continue;
                }
                std::vector<double> add;
                for (; i < line.gates.size() && copies[line.gates[i]].block == copy.block; ++i)
                    if (copies[line.gates[i]].part == copy.part) add.push_back(walk.gates.pi[copies[line.gates[i]].gate]);
                p = lines_detail::merged_times(p, add, passes[static_cast<size_t>(copy.block)]);
            }
            pi_of[line.gates.front()] = p;
            line.gates.resize(1);
        } else if (!line.merged && first.block >= 0 && folded(first.block) &&
                   (!detector || !per_pass[static_cast<size_t>(first.block)])) {
            // A mechanism of one gate that every pass has again, with the same targets: one for each pass of the block.
            section = first.part < span[static_cast<size_t>(first.block)] ? 2 * first.block : 2 * first.block + 1;
        }
        for (const size_t c : line.gates) section_of[c] = section;
    }

    out.detectors = detectors;
    out.sections.assign(2 * n_blocks + 1, {});
    out.blocks.clear();
    int64_t shift = 0;
    for (size_t s = 0; s < out.sections.size(); ++s) {
        LineSections::Section& section = out.sections[s];
        section.gates.probe_start.assign(1, 0);
        section.gates.ptr.assign(1, 0);
        section.shift = shift;
        if (!(s % 2)) continue;
        const size_t j = s / 2;
        // The pass that is the block stands for every one that isn't written out in front of it.
        out.blocks.push_back({std::max<int64_t>(passes[j] - span[j], 0), per_pass[j]});
        shift += more[j] * per_pass[j];
    }
    for (size_t c = 0; c < copies.size(); ++c) {
        if (section_of[c] < 0) continue;
        LineSections::Section& section = out.sections[static_cast<size_t>(section_of[c])];
        walk.append(section.gates, copies[c], first_probe, 0, detectors);
        if (pi_of[c] >= 0.0) section.gates.gates.pi.back() = pi_of[c];
    }
    return true;
}

}  // namespace sdim_native
