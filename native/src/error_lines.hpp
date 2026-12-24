// The model of a walk over a circuit object (error_walk.hpp) as lines before, blocks of lines that repeat with a shift of the
// detectors, and lines behind (native/core-error-model.md). Private.
#pragma once

#include "dem_parts.hpp"
#include "error_walk.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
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
    std::vector<size_t> gates;          // copies that give it, in the order of the circuit
    std::vector<int64_t> targets;       // and coefficients, one after the other
    bool merged = false;                // a rank-1 line, which other gates join
    int32_t section = -1;               // 2 * part, or 2 * block + 1
    bool drop = false;                  // a later pass of a line of a block
};

}  // namespace lines_detail

// False where the sections cannot be told apart with `window` written-out passes of each block. Blocks with no more passes
// than that are written out.
inline bool try_sections(const Walk& walk, uint64_t q, int64_t window, LineSections& out) {
    using lines_detail::Line;
    const size_t n_blocks = walk.blocks.size();
    std::vector<int64_t> keep(n_blocks), more(n_blocks), per_pass(n_blocks), passes(n_blocks), written(n_blocks);
    for (size_t w = 0; w < n_blocks; ++w) {
        const size_t j = n_blocks - 1 - w;      // blocks lie in the order of the walk, sections in that of the circuit
        passes[j] = walk.blocks[w].copies + 1;
        written[j] = std::min(passes[j], window);
        keep[w] = written[j] - 1;
        per_pass[j] = walk.blocks[w].per_pass;
        more[j] = passes[j] - written[j];
    }
    const std::vector<Block> list = walk.with_copies(keep);
    const std::vector<Walk::Copy> copies = walk.order(list);
    const std::vector<size_t> first_probe = walk.first_probes();
    const int64_t detectors = walk.totals_with(list).first;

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
        int64_t rank = 0;
        key.clear();
        for (size_t p = first_probe[g + 1]; p-- > first_probe[g];) {
            const size_t before = key.size();
            walk.response(p, copies[c].det, detectors, [&](int64_t target, uint32_t value) {
                key.push_back(target);
                key.push_back(value);
            });
            rank += key.size() > before;
            key.push_back(-1);
        }
        if (!table && !rank) continue;
        if (table || rank > 1) {
            lines.push_back({{c}, key, false, -1, false});
            continue;
        }
        key.erase(std::remove(key.begin(), key.end(), int64_t{-1}), key.end());
        const uint64_t scale = lines_detail::inverse(static_cast<uint64_t>(key[1]), q);
        for (size_t i = 1; i < key.size(); i += 2)
            key[i] = static_cast<int64_t>(static_cast<uint64_t>(key[i]) * scale % q);
        const auto [found, fresh] = by_targets.emplace(key, lines.size());
        if (fresh) lines.push_back({{}, key, true, -1, false});
        lines[found->second].gates.push_back(c);
    }

    // Each line to a section. The lines of one block only are sorted into orbits: the same gates and targets one pass later.
    std::vector<double> pi_of(copies.size(), -1.0);
    std::map<std::vector<int64_t>, std::map<int64_t, size_t>> orbits;
    std::vector<size_t> loose;      // lines of one block that are in no orbit
    const auto pass_of = [&](size_t c) { return static_cast<int64_t>(copies[c].part); };
    // A block is folded if it has more passes than are written out.
    const auto folded = [&](int32_t j) { return more[static_cast<size_t>(j)] > 0; };
    for (size_t l = 0; l < lines.size(); ++l) {
        Line& line = lines[l];
        const Walk::Copy& first = copies[line.gates.front()];
        // Targets in front are detectors. A detector target of a rank-1 line is the first of its key.
        const bool detector = !line.merged || line.targets[0] < detectors;
        bool accumulates = false, plain = false;
        int32_t block = -1, part = -1;
        int64_t low = 0, high = 0;
        for (const size_t c : line.gates) {
            const Walk::Copy& copy = copies[c];
            if (copy.block < 0 || !folded(copy.block)) {
                const int32_t at = copy.block < 0 ? copy.part : copy.block;
                // Across a folded block only an accumulating line may reach: the detectors on its two sides move apart.
                if (part >= 0)
                    for (int32_t j = std::min(part, at); j < std::max(part, at); ++j) plain = plain || folded(j);
                if (part < 0) part = at;
                continue;
            }
            const auto j = static_cast<size_t>(copy.block);
            if (line.merged && (!per_pass[j] || !detector)) accumulates = true;
            if (block >= 0 && block != copy.block) {
                plain = true;
                block = -2;
            } else if (block == -1) {
                block = copy.block;
                low = high = pass_of(c);
            } else if (block >= 0) {
                low = std::min(low, pass_of(c));
                high = std::max(high, pass_of(c));
            }
        }
        const int32_t home = first.block < 0 ? first.part : first.block;
        if (accumulates) {
            // Its probability over every pass, on the first of its gates.
            double p = 0.0;
            for (size_t i = 0; i < line.gates.size();) {
                const Walk::Copy& copy = copies[line.gates[i]];
                if (copy.block < 0 || !folded(copy.block)) {
                    p = merge_probabilities(p, walk.gates.pi[copy.gate]);
                    ++i;
                    continue;
                }
                const auto j = static_cast<size_t>(copy.block);
                std::vector<double> add;
                for (; i < line.gates.size() && copies[line.gates[i]].block == copy.block; ++i)
                    if (copies[line.gates[i]].part == copy.part) add.push_back(walk.gates.pi[copies[line.gates[i]].gate]);
                p = lines_detail::merged_times(p, add, passes[j]);
            }
            pi_of[line.gates.front()] = p;
            line.gates.resize(1);
            line.section = 2 * home;
            continue;
        }
        if (block == -1) {
            if (plain) return false;
            line.section = 2 * part;
            continue;
        }
        if (block == -2) return false;
        if (part >= 0 || plain) {
            // Lines of a block and of what is in front of it or behind it: they have to lie at that end of the block.
            if (plain) return false;
            const int64_t half = written[static_cast<size_t>(block)] / 2;
            if (part <= block ? part != block || high >= half : part != block + 1 || low < half) return false;
            line.section = 2 * part;
            continue;
        }
        // Targets and gates counted from the first pass that gives the line.
        std::vector<int64_t> orbit{block, line.merged};
        for (size_t i = 0; i < line.targets.size();) {
            if (line.targets[i] < 0) {
                orbit.push_back(line.targets[i++]);
                continue;
            }
            const int64_t target = line.targets[i];
            orbit.push_back(target < detectors ? target - low * per_pass[static_cast<size_t>(block)] : target + (int64_t{1} << 40));
            orbit.push_back(line.targets[i + 1]);
            i += 2;
        }
        for (const size_t c : line.gates) {
            orbit.push_back(static_cast<int64_t>(copies[c].gate));
            orbit.push_back(pass_of(c) - low);
        }
        if (!orbits[orbit].emplace(low, l).second) loose.push_back(l);
    }

    // The passes of a block that all its orbits have, and what is left of them at either end.
    std::vector<int64_t> count(n_blocks, -1);
    struct Run {
        int32_t block;
        std::vector<size_t> lines;
    };
    std::vector<Run> runs;
    for (const auto& [orbit, at] : orbits) {
        const auto block = static_cast<int32_t>(orbit[0]);
        const int64_t half = written[static_cast<size_t>(block)] / 2;
        std::vector<std::pair<int64_t, size_t>> found(at.begin(), at.end());
        size_t begin = 0, best = 0, length = 0;
        for (size_t i = 1; i <= found.size(); ++i) {
            if (i < found.size() && found[i].first == found[i - 1].first + 1) continue;
            if (i - begin > length) best = begin, length = i - begin;
            begin = i;
        }
        const bool periodic = static_cast<int64_t>(length) > half && found[best].first < half &&
                              found[best].first + static_cast<int64_t>(length) > half;
        Run run{block, {}};
        for (size_t i = 0; i < found.size(); ++i) {
            if (periodic && i >= best && i < best + length)
                run.lines.push_back(found[i].second);
            else
                loose.push_back(found[i].second);
        }
        if (!periodic) continue;
        int64_t& n = count[static_cast<size_t>(block)];
        if (n < 0 || static_cast<int64_t>(length) < n) n = static_cast<int64_t>(length);
        runs.push_back(std::move(run));
    }
    for (const Run& run : runs) {
        const auto n = static_cast<size_t>(count[static_cast<size_t>(run.block)]);
        for (size_t i = 0; i < run.lines.size(); ++i) {
            Line& line = lines[run.lines[i]];
            if (i == 0)
                line.section = 2 * run.block + 1;
            else if (i < n)
                line.drop = true;
            else
                line.section = 2 * run.block + 2;       // behind, at its place in the whole circuit
        }
    }
    for (const size_t l : loose) {
        Line& line = lines[l];
        const Walk::Copy& copy = copies[line.gates.front()];
        const int64_t half = written[static_cast<size_t>(copy.block)] / 2;
        int64_t low = copy.part, high = copy.part;
        for (const size_t c : line.gates) low = std::min(low, pass_of(c)), high = std::max(high, pass_of(c));
        if (high < half)
            line.section = 2 * copy.block;
        else if (low >= half)
            line.section = 2 * copy.block + 2;
        else
            return false;
    }

    out.detectors = detectors;
    out.sections.assign(2 * n_blocks + 1, {});
    out.blocks.clear();
    std::vector<int32_t> section_of(copies.size(), -1);
    for (const Line& line : lines)
        if (!line.drop)
            for (const size_t c : line.gates) section_of[c] = line.section;
    int64_t shift = 0;
    for (size_t s = 0; s < out.sections.size(); ++s) {
        LineSections::Section& section = out.sections[s];
        section.gates.probe_start.assign(1, 0);
        section.gates.ptr.assign(1, 0);
        section.shift = shift;
        if (s % 2) {
            const size_t j = s / 2;
            const bool is_folded = more[j] > 0;
            // A block whose lines all went elsewhere repeats nothing, and a written-out one has no passes left.
            const int64_t n = !is_folded ? 0 : count[j] < 0 ? passes[j] : count[j] + more[j];
            out.blocks.push_back({n, per_pass[j]});
            continue;
        }
        if (s) shift += more[s / 2 - 1] * per_pass[s / 2 - 1];
        section.shift = shift;
    }
    for (size_t c = 0; c < copies.size(); ++c) {
        if (section_of[c] < 0) continue;
        LineSections::Section& section = out.sections[static_cast<size_t>(section_of[c])];
        walk.append(section.gates, copies[c], first_probe, 0, detectors);
        if (pi_of[c] >= 0.0) section.gates.gates.pi.back() = pi_of[c];
    }
    return true;
}

// The sections of the model, or false where the walk's blocks are too intricate or too large to find them.
inline bool line_sections(const Walk& walk, uint64_t q, LineSections& out) {
    for (int64_t window = 8;; window *= 2) {
        std::vector<int64_t> keep;
        bool whole = true;
        for (const Block& block : walk.blocks) {
            keep.push_back(std::min(block.copies + 1, window) - 1);
            whole = whole && block.copies + 1 <= window;
        }
        const auto [detectors, operations] = walk.totals_with(walk.with_copies(keep));
        if (operations > kMostOperations || detectors > kMostDetectors) return false;
        if (try_sections(walk, q, window, out)) return true;
        if (whole) return false;
    }
}

}  // namespace sdim_native
