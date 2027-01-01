// The shots of sdim.magic.MagicSampler at q = 2, eight or sixteen blocks at a time: all of them (RowsOut), or those
// that a post-selected call keeps (KeptOut).
//
// Included by dem_walk.cpp, inside its unnamed namespace, after the lanes and magic_walk.hpp.
//
// The rows are those of magic_walk, since the stream of a block is read in the same order. A post-selected call
// saves the work of the rejected shots, not their draws. The detectors that no axis touches have the sum of the
// shot's faults as their value, whatever the gauge coins are. When one of them is masked and not zero the shot is
// rejected, and all that is left of it is the number of coins it would have drawn, which the stream skips. A shot
// that no such detector rejects is rotated in full and then tested on the whole mask.
#pragma once

// dem_walk.cpp has these already, so they add nothing inside the namespace.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "fork_lock.hpp"
#include "team.hpp"

// The shots of a block (sdim.dem._SAMPLE_CHUNK).
constexpr int64_t kKeptChunk = 256;

// Takes the last product of a hash. A table reads the low bits of what this returns, and they depend on the whole key.
inline uint64_t spread(uint64_t h) { return (h ^ h >> 32) * 0x9e3779b97f4a7c15ull >> 32; }

// The most bins. A lane keeps the least key of bins 8 .. 15 until one of them is read, since few models have
// more than 8 bins with many candidates.
constexpr int kKeptBins = 16;

// The blocks drawn at the same time.
constexpr int kKeptLanes = 8;

// walk_kept_lanes takes this many groups of lanes in turn, so that one waits for its numbers while the other works.
constexpr int kKeptGroups = 2;

// The gauge columns whose coins Shot::rotate draws for these positions: those of the runs with an odd term.
inline uint64_t coin_columns(const sdim_magic::Axes& axes, const uint64_t* value, const uint64_t* touched, int words) {
    uint64_t seen = 0;
    int end = 0;
    bool active = false;
    int word = 0;
    uint64_t left = touched[0];
    const auto settle = [&] {
        while (!left && ++word < words) left = touched[word];
        return word < words;
    };
    while (settle()) {
        const int bit = std::countr_zero(left);
        const int from = 64 * word + bit;
        const bool flips = (value[word] >> bit) & 1;
        left &= left - 1;
        if (from >= end) {
            end = axes.at[from].chain_end;
            active = false;
        }
        active ^= flips;
        if (!active) continue;
        const int stop = settle() ? std::min(end, 64 * word + std::countr_zero(left)) : end;
        for (int pos = from; pos < stop;) {
            const auto& a = axes.at[pos];
            const int next = std::min(stop, a.run_end);
            if (((axes.prefix[pos] - axes.prefix[next]) & 1) && a.img) seen |= a.gauge;
            pos = next;
        }
        if (word >= words) break;
    }
    return seen;
}

// coin_columns for at most 128 chain positions, on all of them at the same time.
struct CoinMap {
    uint64_t odd[2]{};     // the positions of odd weight in a run with a row img
    uint64_t single[2]{};  // the runs of one position
    uint64_t first[2]{};   // the first position of each chain
    uint64_t inner[2]{};   // all but the last one of each chain
    uint64_t gauge[128]{};
    uint8_t run_end[128]{};

    void read(const sdim_magic::Axes& axes) {
        for (int i = 0, chain = 0, run = 0; i < axes.size; ++i) {
            const auto& a = axes.at[i];
            const uint64_t bit = uint64_t{1} << (i & 63);
            const int w = i >> 6;
            if (i == chain) {
                first[w] |= bit;
                chain = a.chain_end;
            }
            if (i + 1 < chain) inner[w] |= bit;
            if (i == run) {
                run = a.run_end;
                if (run == i + 1) single[w] |= bit;
            }
            if (((axes.prefix[i] - axes.prefix[i + 1]) & 1) && a.img) odd[w] |= bit;
            gauge[i] = a.gauge;
            run_end[i] = static_cast<uint8_t>(a.run_end);
        }
    }

    static uint64_t running_parity(uint64_t v) {
        for (int k = 1; k < 64; k *= 2) v ^= v << k;
        return v;
    }

    uint64_t columns(const uint64_t* value, const uint64_t* touched) const {
        // The parity of the values up to each position, over all chains, and then from the chain's start: a chain
        // that starts at an odd parity is flipped. The sum below carries from its first position to its last one.
        const uint64_t p0 = running_parity(value[0]);
        const uint64_t p1 = running_parity(value[1]) ^ -(p0 >> 63);
        const uint64_t sum0 = ((p0 << 1) & first[0]) + inner[0];
        const uint64_t sum1 = ((p1 << 1 | p0 >> 63) & first[1]) + inner[1] + (sum0 < inner[0]);
        uint64_t left[2] = {(p0 ^ sum0 ^ inner[0]) & odd[0], (p1 ^ sum1 ^ inner[1]) & odd[1]};
        uint64_t seen = 0;
        for (int w = 0; w < 2; ++w)
            for (uint64_t v = left[w] & single[w]; v; v &= v - 1) seen |= gauge[64 * w + std::countr_zero(v)];
        left[0] &= ~single[0];
        left[1] &= ~single[1];
        // A run of several positions has a term for each piece between touched positions, odd with its weight.
        while (left[0] | left[1]) {
            const int from = left[0] ? std::countr_zero(left[0]) : 64 + std::countr_zero(left[1]);
            const auto below = [](int n, int w) {
                n -= 64 * w;
                return n <= 0 ? uint64_t{0} : n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1;
            };
            int stop = run_end[from];
            for (int w = 1; w >= 0; --w) {
                const uint64_t cut = touched[w] & ~below(from + 1, w);
                if (cut) stop = std::min(stop, 64 * w + std::countr_zero(cut));
            }
            int weight = 0;
            for (int w = 0; w < 2; ++w) {
                weight += std::popcount(left[w] & below(stop, w));
                left[w] &= ~below(stop, w);
            }
            if (weight & 1) seen |= gauge[from];
        }
        return seen;
    }
};

// The faults of a mechanism are entries of `words`, one per value of its generators' coefficients: entry
// offsets[k] + mask, of KeptPlan::kStride<Words> words, in groups of eight. The first four words of a group add up
// over the faults of a shot, and the last four collect. The first group holds the image (2 words), the values and
// the touched positions of the first 128 chain positions (2 each), the gauge columns whose coins a shot with this
// fault alone draws, and its chains (chain c is bit c mod 64), in this order. With Words = 4 a second group holds
// the values (2), two zeros, and the touched positions (2) of the other chain positions. Entry 0 of a mechanism is empty.
struct EntryView {
    uint64_t value[4]{}, touched[4]{};
    template <int Words>
    static EntryView of(const uint64_t* e) {
        EntryView v;
        for (int w = 0; w < Words; ++w) {
            v.value[w] = e[4 * (w & ~1) + 2 * (w < 2) + (w & 1)];
            v.touched[w] = e[4 * (w & ~1) + 4 + (w & 1)];
        }
        return v;
    }
};

// The rotation of a set of touched positions and values: the image as a function of the coins, in their order.
struct Turn {
    uint64_t value[4]{}, touched[4]{};
    sdim_magic::Affine<16, sdim_magic::Image> map;

    bool free() const { return !(touched[0] | touched[1] | touched[2] | touched[3]); }

    bool is(const EntryView& v) const {
        uint64_t off = 0;
        for (int w = 0; w < 4; ++w) off |= (value[w] ^ v.value[w]) | (touched[w] ^ v.touched[w]);
        return !off;
    }

    // False when it takes more coins than the map holds.
    bool make(const sdim_magic::Axes& axes, const EntryView& v) {
        sdim_magic::Shot shot;
        std::copy(v.value, v.value + 4, shot.value);
        std::copy(v.touched, v.touched + 4, shot.touched);
        std::copy(v.value, v.value + 4, value);
        std::copy(v.touched, v.touched + 4, touched);
        return map.prepare(axes, shot);
    }

    template <typename View>  // an EntryView or a Turn
    static uint64_t hash(const View& v) {
        uint64_t h = 0;
        for (int w = 0; w < 4; ++w)
            h = (std::rotl(h, 29) ^ v.value[w] ^ std::rotl(v.touched[w], 23)) * 0x9e3779b97f4a7c15ull;
        return spread(h);
    }
};

// The law of the shots with one set of odd axes. The image is `shift` and the sum of the vectors row[j] whose
// mask holds an odd number of the coins that are 1, where coin c is the c-th one the shot draws.
struct OddLaw {
    static constexpr int kRank = 8, kDraws = 32;
    // In place of the rank: more than kDraws coins, more than kRank vectors, and vectors not made yet.
    static constexpr int kNone = -1, kLong = -2, kLater = -3;
    uint64_t odd[2]{};  // empty for no law
    sdim_magic::Image shift;
    int draws = 0, rank = 0;
    std::array<uint32_t, kRank> mask{};
    std::array<sdim_magic::Image, kRank> row{};
};

// The rotations of shots with several faults that came up lately. One thread uses it at a time. What it holds
// changes the time of a shot, never its image or its draws.
class TurnCache {
    static constexpr size_t kPlaces = 4096, kLaws = 65536;
    struct Place {
        Turn turn;
        int credit = 0;  // the misses it outlives
        bool fits = false;
    };
    std::vector<Place> places;
    std::vector<uint32_t> seen;  // hashes of rotations that came up once, 16 for each place
    size_t made = 0;             // the maps since the tables have this size
    int looks = 0, hits = 0;
    bool off = false;

public:
    // The laws of the plan's OddMap, the last one of each place. The table grows with the laws it has to replace.
    std::vector<OddLaw> laws = std::vector<OddLaw>(64);
    size_t fresh = 0;

    template <typename Hash>
    OddLaw& law(uint64_t hash, Hash&& hash_of) {
        if (fresh > laws.size() && laws.size() < kLaws) [[unlikely]] {
            std::vector<OddLaw> wide(4 * laws.size());
            for (const OddLaw& l : laws)
                if (l.odd[0] | l.odd[1]) wide[hash_of(l.odd) % wide.size()] = l;
            laws = std::move(wide);
            fresh = 0;
        }
        return laws[hash & (laws.size() - 1)];
    }

    // Makes both tables with this many places or, when there is no memory for one of them, changes none. The maps
    // stay. `between` runs between the two, for a test.
    template <typename Between>
    void make_tables(size_t size, Between&& between) {
        std::vector<Place> new_places(size);
        between();
        std::vector<uint32_t> new_seen(16 * size);
        for (const Place& p : places)
            if (!p.turn.free()) new_places[Turn::hash(p.turn) % size] = p;
        places.swap(new_places);
        seen.swap(new_seen);
        made = 0;
    }

    // The rotation, or null when the shot has to work it out.
    const Turn* find(const sdim_magic::Axes& axes, const EntryView& v, uint64_t hash) {
        if (off) return nullptr;
        // Where fewer than a third of the shots find their rotation, the search costs more than it saves.
        if (++looks == 16384) {
            off = hits < looks / 3;
            looks = hits = 0;
        }
        if (places.empty()) make_tables(64, [] {});
        Place& at = places[hash % places.size()];
        if (at.turn.is(v)) {
            ++hits;
            at.credit = std::min(at.credit + 1, 3);
            return at.fits ? &at.turn : nullptr;
        }
        if (at.credit) {
            --at.credit;
            return nullptr;
        }
        // A map costs a few rotations, so only the second time is worth it.
        uint32_t& last = seen[hash % seen.size()];
        const uint32_t tag = static_cast<uint32_t>(hash >> 32) | 1;
        if (last != tag) {
            last = tag;
            return nullptr;
        }
        at.fits = at.turn.make(axes, v);
        at.credit = 1;
        // The tables grow with the maps, so that a sampler of a few shots does not pay for large ones.
        if (++made > places.size() / 4 && places.size() < kPlaces) [[unlikely]] {
            make_tables(8 * places.size(), [] {});
            return nullptr;
        }
        return at.fits ? &at.turn : nullptr;
    }
};

// For a chain of at most 128 positions in runs of one position, or of two positions of odd weight. The positions
// where a shot is active, the odd axes and the signs are then linear in its faults, so an entry holds them for its
// fault: its image with the signs of its active positions, and these positions in place of the values. Two active
// positions of a run are no odd axis, and add the image of the run once more.
struct OddMap {
    bool fits = false;
    uint64_t first[2]{};   // the first position of each chain
    uint64_t second[2]{};  // the second position of each run of two
    uint64_t turns[2]{};   // the first positions of the runs with an odd axis
    std::array<sdim_magic::Image, 128> sign{}, img{};
    std::array<uint64_t, 128> gauge{};

    void read(const sdim_magic::Axes& axes) {
        if (!axes.size || axes.size > 128) return;
        for (int i = 0, chain = 0, run = 0; i < axes.size; ++i) {
            const auto& a = axes.at[i];
            const uint64_t bit = uint64_t{1} << (i & 63);
            const int w = i >> 6;
            if (i == chain) {
                first[w] |= bit;
                chain = a.chain_end;
            }
            const unsigned eta = (axes.prefix[i] - axes.prefix[i + 1]) & 3;
            if (i < run) {
                second[w] |= bit;
            } else {
                run = a.run_end;
                if (run > i + 2) return;
                if ((eta & 1) && a.img) turns[w] |= bit;
            }
            if (run == i + 2 || (second[w] & bit)) {
                if (!(eta & 1)) return;
            }
            img[i] = a.img;
            gauge[i] = a.gauge;
            if (eta == 2 || ((eta & 1) && (((eta >> 1) ^ a.phase) & 1))) sign[i] = a.img;
        }
        fits = true;
    }

    // The positions where these values make a shot active.
    void activate(const sdim_magic::Axes& axes, const uint64_t* value, uint64_t* active) const {
        bool on = false;
        active[0] = active[1] = 0;
        for (int i = 0; i < axes.size; ++i) {
            on = (on && !((first[i >> 6] >> (i & 63)) & 1)) != (((value[i >> 6] >> (i & 63)) & 1) != 0);
            active[i >> 6] |= uint64_t{on} << (i & 63);
        }
    }

    sdim_magic::Image signs(const uint64_t* active) const {
        sdim_magic::Image out;
        for (int w = 0; w < 2; ++w)
            for (uint64_t v = active[w]; v; v &= v - 1) out ^= sign[64 * w + std::countr_zero(v)];
        return out;
    }

    // The first positions of the runs that are odd, and the second positions of those with two active positions.
    [[gnu::always_inline]] void split(const uint64_t* active, uint64_t* odd, uint64_t* both) const {
        const uint64_t a = active[0], b = active[1], a2 = a & second[0], b2 = b & second[1];
        odd[0] = (a ^ (a2 >> 1 | b2 << 63)) & turns[0];
        odd[1] = (b ^ (b2 >> 1)) & turns[1];
        both[0] = a2 & (a << 1);
        both[1] = b2 & (b << 1 | a >> 63);
    }

    // The gauge columns whose coins a shot draws. Pieces of a run that a touched position separates draw as well.
    uint64_t columns(const uint64_t* active, const uint64_t* touched) const {
        uint64_t odd[2], both[2], seen = 0;
        split(active, odd, both);
        for (int w = 0; w < 2; ++w)
            for (uint64_t v = odd[w] | (both[w] & touched[w]); v; v &= v - 1) seen |= gauge[64 * w + std::countr_zero(v)];
        return seen;
    }

    // The shot that Shot::rotate takes, from the sums of its entries.
    sdim_magic::Shot shot(const uint64_t* acc) const {
        sdim_magic::Shot out;
        const uint64_t a = acc[2], b = acc[3];
        out.image = {{acc[0], acc[1]}};
        out.image ^= signs(acc + 2);
        out.value[0] = a ^ ((a << 1) & ~first[0]);
        out.value[1] = b ^ ((b << 1 | a >> 63) & ~first[1]);
        out.touched[0] = acc[4];
        out.touched[1] = acc[5];
        return out;
    }

    // Sets the shift and the number of coins of a set of odd axes, and leaves the vectors for reduce. Most sets come
    // up once, and `once` gives the image of that shot without them.
    template <int Level>
    void start(const sdim_magic::Axes& axes, const uint64_t* odd, OddLaw& law) const {
#if SDIM_WALK_X86
        if constexpr (Level >= kLevelAvx2) return start_avx2(axes, odd, law);
#endif
        start_body(axes, odd, law);
    }

    template <int Level>
    void reduce(OddLaw& law) const {
#if SDIM_WALK_X86
        if constexpr (Level >= kLevelAvx2) return reduce_avx2(law);
#endif
        reduce_body(law);
    }

    // The sum of the images of the odd axes whose gauge row holds an odd number of the coins that are 1.
    template <int Level>
    sdim_magic::Image once(const OddLaw& law, uint32_t coins) const {
#if SDIM_WALK_X86
        if constexpr (Level >= kLevelAvx2) return once_avx2(law, coins);
#endif
        return once_body(law, coins);
    }

#if SDIM_WALK_X86
    SDIM_WALK_TARGET("avx2,popcnt") SDIM_WALK_FLATTEN
    void start_avx2(const sdim_magic::Axes& axes, const uint64_t* odd, OddLaw& law) const { start_body(axes, odd, law); }
    SDIM_WALK_TARGET("avx2,popcnt") SDIM_WALK_FLATTEN
    void reduce_avx2(OddLaw& law) const { reduce_body(law); }
    SDIM_WALK_TARGET("avx2,popcnt") SDIM_WALK_FLATTEN
    sdim_magic::Image once_avx2(const OddLaw& law, uint32_t coins) const { return once_body(law, coins); }
#endif

    void start_body(const sdim_magic::Axes& axes, const uint64_t* odd, OddLaw& law) const {
        const sdim_magic::Axis* terms[128];
        uint64_t seen = 0;
        int n = 0;
        for (int w = 0; w < 2; ++w)
            for (uint64_t v = odd[w]; v; v &= v - 1) {
                terms[n] = &axes.at[64 * w + std::countr_zero(v)];
                seen |= terms[n++]->gauge;
            }
        law.odd[0] = odd[0];
        law.odd[1] = odd[1];
        law.draws = std::popcount(seen);
        law.rank = law.draws > OddLaw::kDraws ? OddLaw::kNone : OddLaw::kLater;
        law.shift = n <= 32 && !(seen >> 32) ? sdim_magic::correction_of_word(terms, n) : sdim_magic::correction(terms, n);
    }

    // Calls f(i, columns) for each odd axis i, with the gauge columns that no earlier one has.
    template <typename F>
    void each(const OddLaw& law, F&& f) const {
        uint64_t seen = 0;
        for (int w = 0; w < 2; ++w)
            for (uint64_t v = law.odd[w]; v; v &= v - 1) {
                const int i = 64 * w + std::countr_zero(v);
                f(i, gauge[i] & ~seen);
                seen |= gauge[i];
            }
    }

    sdim_magic::Image once_body(const OddLaw& law, uint32_t coins) const {
        sdim_magic::Image out;
        uint64_t ones = 0;  // the columns whose coin is 1
        each(law, [&](int i, uint64_t columns) {
            for (; columns; columns &= columns - 1, coins >>= 1) ones |= (columns & -columns) & (uint64_t{0} - (coins & 1));
            const uint64_t on = uint64_t{0} - (std::popcount(gauge[i] & ones) & 1);
            out.word[0] ^= img[i].word[0] & on;
            out.word[1] ^= img[i].word[1] & on;
        });
        return out;
    }

    void reduce_body(OddLaw& law) const {
        std::array<sdim_magic::Image, 64> sum{};
        std::array<uint8_t, OddLaw::kDraws> order;
        int n = 0;
        each(law, [&](int i, uint64_t columns) {
            for (; columns; columns &= columns - 1) order[n++] = static_cast<uint8_t>(std::countr_zero(columns));
            for (uint64_t c = gauge[i]; c; c &= c - 1) sum[std::countr_zero(c)] ^= img[i];
        });
        std::array<sdim_magic::Image, OddLaw::kDraws> column;
        for (int c = 0; c < n; ++c) column[c] = sum[order[c]];
        law.rank = 0;
        law.mask.fill(0);
        for (int c = 0; c < n; ++c) {
            const sdim_magic::Image v = column[c];
            if (!v) continue;
            if (law.rank == OddLaw::kRank) {
                law.rank = OddLaw::kLong;
                return;
            }
            const int p = v.word[0] ? std::countr_zero(v.word[0]) : 64 + std::countr_zero(v.word[1]);
            uint32_t mask = uint32_t{1} << c;
            for (int k = c + 1; k < n; ++k) {
                const uint64_t bit = (column[k].word[p >> 6] >> (p & 63)) & 1;
                mask |= static_cast<uint32_t>(bit) << k;
                column[k].word[0] ^= v.word[0] & (uint64_t{0} - bit);
                column[k].word[1] ^= v.word[1] & (uint64_t{0} - bit);
            }
            law.mask[law.rank] = mask;
            law.row[law.rank++] = v;
        }
    }

    static uint64_t hash(const uint64_t* odd) {
        const uint64_t h = (odd[0] ^ std::rotl(odd[1] * 0xBF58476D1CE4E5B9ull, 31)) * 0x9E3779B97F4A7C15ull;
        return spread(h);
    }
};

// The rows of blocks that a small call has drawn for the next ones. The lanes take eight blocks in about the time of four.
struct DrawnAhead {
    static constexpr int64_t kBlocks = 8, kMost = 4;    // that are drawn together, and of the calls that do so
    std::vector<uint64_t> states;   // of the blocks that are here
    std::vector<uint8_t> rows;      // of kBlocks blocks, the detectors of all of them first
    uint64_t next[4] = {};          // the state of the block after the last call
    int item = 0, nd = 0;           // the layout of the rows
};

// Single-mechanism bins can index all effects of a shot by its coefficients.
// Keep these response tables separate from the general plan and its caches.
template <int Coins>
struct MagicResponses {
    struct Effect {
        uint64_t base, flip[Coins];
        int draws;
    };
    Effect effect[64];
    int mask[2], shift[2];
    uint8_t skip[2][256];
};
using SmallMagicRows = MagicResponses<1>;

struct KeptPlan {
    template <int Words>
    static constexpr int kStride = 4 * Words;
    int n_bins = 0;
    int width = 0;
    int pos_words = 2;
    double candidates = 0;  // of a block, on average
    sdim_native::Pace pace;  // of a block
    LaneBin bins[kKeptBins];
    std::unique_ptr<const SmallMagicRows> small;
    std::vector<uint8_t> meta8;
    std::vector<uint32_t> offsets;
    std::vector<uint64_t> info;  // the same of a mechanism in one word: offset << 32 | coin << 16 | class << 8 | mask
    std::vector<uint64_t> store;
    const uint64_t* words = nullptr;  // in `store`, on a cache line
    sdim_magic::Axes axes;
    CoinMap coins;  // with Words = 2
    OddMap odd;     // when it fits, `turns` is empty
    std::vector<Turn> turns;  // those of single faults, by turn_slot. A free place touches nothing

    // The place of these positions, or the free one where they belong.
    const Turn& turn(const EntryView& v, uint64_t hash) const {
        for (size_t at = hash;; ++at) {
            const Turn& t = turns[at & (turns.size() - 1)];
            if (t.free() || t.is(v)) return t;
        }
    }

    sdim_magic::Image masked;  // the detectors that must be 0
    sdim_magic::Image fixed;   // those of them that no axis touches

    // The caches that no walk uses now.
    mutable sdim_native::ForkLock lock;
    mutable std::vector<std::unique_ptr<TurnCache>> caches;
    mutable DrawnAhead ahead;   // a call takes it out while it draws
};

// Takes a cache of the plan for a walk, and gives it back.
struct TurnLease {
    const KeptPlan& p;
    std::unique_ptr<TurnCache> cache;

    explicit TurnLease(const KeptPlan& plan) : p(plan) {
        const std::lock_guard<sdim_native::ForkLock> guard(p.lock);
        if (p.caches.empty()) {
            p.caches.reserve(p.caches.capacity() + 1);
            cache = std::make_unique<TurnCache>();
        } else {
            cache = std::move(p.caches.back());
            p.caches.pop_back();
        }
    }
    TurnLease(const TurnLease&) = delete;
    TurnLease& operator=(const TurnLease&) = delete;
    ~TurnLease() {
        const std::lock_guard<sdim_native::ForkLock> guard(p.lock);
        p.caches.push_back(std::move(cache));
    }
};

// The kept rows of a block that are not zero, each with its place among the kept rows of the block.
struct KeptRow {
    int64_t at;
    sdim_magic::Image image;
};

struct KeptBlock {
    int lane;
    size_t from, to;  // its rows in the lane's list
    int64_t kept;     // the number of rows it keeps, zero ones included
};


#if SDIM_WALK_X86
// steps * 8 draws of each of the eight generators s[0 .. 3][l], to out[l]. Those not in `mask` stay as they are.
SDIM_WALK_TARGET("avx512f,avx512dq")
inline void draw_lanes_avx512(uint64_t (*s)[8], uint64_t* const* out, unsigned mask, int64_t steps) {
    __m512i s0 = _mm512_load_si512(s[0]), s1 = _mm512_load_si512(s[1]);
    __m512i s2 = _mm512_load_si512(s[2]), s3 = _mm512_load_si512(s[3]);
    for (int64_t t = 0; t < steps; ++t) {
        __m512i r[8], a[8];
        for (int j = 0; j < 8; ++j) {
            const __m512i five = _mm512_rol_epi64(_mm512_add_epi64(s1, _mm512_slli_epi64(s1, 2)), 7);
            r[j] = _mm512_add_epi64(five, _mm512_slli_epi64(five, 3));
            const __m512i x = _mm512_slli_epi64(s1, 17);
            s2 = _mm512_xor_si512(s2, s0);
            s3 = _mm512_xor_si512(s3, s1);
            s1 = _mm512_xor_si512(s1, s2);
            s0 = _mm512_xor_si512(s0, s3);
            s2 = _mm512_xor_si512(s2, x);
            s3 = _mm512_rol_epi64(s3, 45);
        }
        for (int j = 0; j < 8; j += 2) {
            a[j] = _mm512_unpacklo_epi64(r[j], r[j + 1]);
            a[j + 1] = _mm512_unpackhi_epi64(r[j], r[j + 1]);
        }
        for (int j = 0; j < 2; ++j) {
            const __m512i p = _mm512_shuffle_i64x2(a[j], a[2 + j], 0x88), q = _mm512_shuffle_i64x2(a[j], a[2 + j], 0xDD);
            const __m512i v = _mm512_shuffle_i64x2(a[4 + j], a[6 + j], 0x88);
            const __m512i w = _mm512_shuffle_i64x2(a[4 + j], a[6 + j], 0xDD);
            _mm512_storeu_si512(out[j] + 8 * t, _mm512_shuffle_i64x2(p, v, 0x88));
            _mm512_storeu_si512(out[4 + j] + 8 * t, _mm512_shuffle_i64x2(p, v, 0xDD));
            _mm512_storeu_si512(out[2 + j] + 8 * t, _mm512_shuffle_i64x2(q, w, 0x88));
            _mm512_storeu_si512(out[6 + j] + 8 * t, _mm512_shuffle_i64x2(q, w, 0xDD));
        }
    }
    const __mmask8 m = static_cast<__mmask8>(mask);
    _mm512_mask_store_epi64(s[0], m, s0);
    _mm512_mask_store_epi64(s[1], m, s1);
    _mm512_mask_store_epi64(s[2], m, s2);
    _mm512_mask_store_epi64(s[3], m, s3);
}

SDIM_WALK_TARGET("avx2")
inline void draw_lanes_avx2(uint64_t (*s)[8], uint64_t* const* out, unsigned mask, int64_t steps) {
    for (int h = 0; h < 8; h += 4) {
        if (!((mask >> h) & 15)) continue;
        __m256i v[4], old[4];
        for (int k = 0; k < 4; ++k) old[k] = v[k] = _mm256_load_si256(reinterpret_cast<const __m256i*>(s[k] + h));
        for (int64_t t = 0; t < 2 * steps; ++t) {
            __m256i r[4];
            for (int j = 0; j < 4; ++j) {
                const __m256i five = _mm256_add_epi64(v[1], _mm256_slli_epi64(v[1], 2));
                const __m256i turned = _mm256_or_si256(_mm256_slli_epi64(five, 7), _mm256_srli_epi64(five, 57));
                r[j] = _mm256_add_epi64(turned, _mm256_slli_epi64(turned, 3));
                const __m256i x = _mm256_slli_epi64(v[1], 17);
                v[2] = _mm256_xor_si256(v[2], v[0]);
                v[3] = _mm256_xor_si256(v[3], v[1]);
                v[1] = _mm256_xor_si256(v[1], v[2]);
                v[0] = _mm256_xor_si256(v[0], v[3]);
                v[2] = _mm256_xor_si256(v[2], x);
                v[3] = _mm256_or_si256(_mm256_slli_epi64(v[3], 45), _mm256_srli_epi64(v[3], 19));
            }
            for (int j = 0; j < 2; ++j) {
                const __m256i p = j ? _mm256_unpackhi_epi64(r[0], r[1]) : _mm256_unpacklo_epi64(r[0], r[1]);
                const __m256i q = j ? _mm256_unpackhi_epi64(r[2], r[3]) : _mm256_unpacklo_epi64(r[2], r[3]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[h + j] + 4 * t), _mm256_permute2x128_si256(p, q, 0x20));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[h + 2 + j] + 4 * t),
                                    _mm256_permute2x128_si256(p, q, 0x31));
            }
        }
        const __m256i bit = _mm256_set_epi64x(8, 4, 2, 1);
        const __m256i on = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x((mask >> h) & 15), bit), bit);
        for (int k = 0; k < 4; ++k)
            _mm256_store_si256(reinterpret_cast<__m256i*>(s[k] + h), _mm256_blendv_epi8(old[k], v[k], on));
    }
}
#endif

// The random numbers of the lanes, each with its own generator, and their logarithms. When the blocks take
// many draws, a refill makes numbers for every lane that has room, all at the same time.
struct KeptStreams {
    static constexpr int64_t kCap = 1024;
    alignas(64) uint64_t s[4][kKeptLanes];
    alignas(64) int64_t i[kKeptLanes]{}, n[kKeptLanes]{};
    int64_t step;  // the draws of a refill, a multiple of 8
    int level;
    bool together;
    bool logs;  // whether `ln` is filled: the lanes with vectors take the logarithms they need themselves
    unsigned live = 0;  // the lanes in use
    alignas(64) uint64_t buf[kKeptLanes][kCap];
    alignas(64) double ln[kKeptLanes][kCap];
    alignas(64) uint64_t unused[kCap];

    KeptStreams(double candidates, int level_) : level(level_), logs(level_ == kLevelScalar) {
        together = level != kLevelScalar && candidates > 128;
        step = std::clamp(static_cast<int64_t>(candidates / 32), int64_t{2}, int64_t{32}) * 8;
    }

    void start(int l, const uint64_t* state) {
        for (int k = 0; k < 4; ++k) s[k][l] = state[k];
        i[l] = n[l] = 0;
        live |= 1u << l;
    }

    // Makes numbers for lane l, at least step past i[l]. A lane that has skipped past its numbers drops as many.
    [[gnu::noinline]] void refill(const GeoTables& g, int l) {
        unsigned mask = 0;
        uint64_t* out[kKeptLanes];
        do {
            mask = 0;
            for (int j = 0; j < kKeptLanes; ++j) {
                out[j] = unused;
                const int64_t left = std::max<int64_t>(0, n[j] - i[j]);
                if (!((live >> j) & 1) || (j != l && (!together || left > kCap - step))) continue;
                mask |= 1u << j;
                if (left) {
                    std::memmove(buf[j], buf[j] + i[j], sizeof(uint64_t) * left);
                    if (logs) std::memmove(ln[j], ln[j] + i[j], sizeof(double) * left);
                }
                i[j] = std::max<int64_t>(0, i[j] - n[j]);
                out[j] = buf[j] + left;
                n[j] = left + step;
            }
#if SDIM_WALK_X86
            if (together && level == kLevelAvx512) {
                draw_lanes_avx512(s, out, mask, step / 8);
            } else if (together) {
                draw_lanes_avx2(s, out, mask, step / 8);
            } else
#endif
            {
                Rng rng{s[0][l], s[1][l], s[2][l], s[3][l]};
                for (int64_t t = 0; t < step; ++t) out[l][t] = rng.next();
                s[0][l] = rng.s0;
                s[1][l] = rng.s1;
                s[2][l] = rng.s2;
                s[3][l] = rng.s3;
            }
            for (int j = 0; logs && j < kKeptLanes; ++j)
                if ((mask >> j) & 1) ln_batch_scalar(g, out[j], ln[j] + (n[j] - step), step);
        } while (i[l] + 2 > n[l]);
    }

    uint64_t draw(const GeoTables& g, int l) {
        if (i[l] >= n[l]) refill(g, l);
        return buf[l][i[l]++];
    }
};

#if SDIM_WALK_X86
// The top bits of eight words, the first in the lowest bit.
SDIM_WALK_TARGET("avx512f,avx512dq") inline uint32_t top_bits_avx512(const uint64_t* r) {
    return _mm512_movepi64_mask(_mm512_loadu_si512(r));
}

SDIM_WALK_TARGET("avx2") inline uint32_t top_bits_avx2(const uint64_t* r) {
    const auto four = [&](int at) SDIM_WALK_TARGET("avx2") {
        return static_cast<uint32_t>(_mm256_movemask_pd(_mm256_loadu_pd(reinterpret_cast<const double*>(r + at))));
    };
    return four(0) | four(4) << 4;
}
#endif

// The next `count` coins of lane l, at most OddLaw::kDraws, the first in the lowest bit.
template <int Level>
[[gnu::always_inline]] inline uint32_t take_coins(const GeoTables& g, KeptStreams& st, int l, int count) {
    uint32_t coins = 0;
    if (st.i[l] + count > st.n[l]) [[unlikely]] {
        for (int c = 0; c < count; ++c) coins |= static_cast<uint32_t>(st.draw(g, l) >> 63) << c;
        return coins;
    }
    const uint64_t* const r = st.buf[l] + st.i[l];
    st.i[l] += count;
#if SDIM_WALK_X86
    // Most shots draw at most eight coins, and how many is hard to predict. The words after the last one are of the
    // same object.
    if constexpr (Level >= kLevelAvx2) {
        if (count <= 8) [[likely]]
            return (Level == kLevelAvx512 ? top_bits_avx512(r) : top_bits_avx2(r)) & ((uint32_t{1} << count) - 1);
    }
#endif
    for (int c = 0; c < count; ++c) coins |= static_cast<uint32_t>(r[c] >> 63) << c;
    return coins;
}

// The image of a shot without the laws of the OddMap.
inline sdim_magic::Image rotated_image(const GeoTables& g, const KeptPlan& p, KeptStreams& st, int l, const uint64_t* acc) {
    sdim_magic::Shot shot = p.odd.shot(acc);
    shot.rotate(p.axes, [&]() { return st.draw(g, l); });
    return shot.image;
}

// shot_image with an OddMap.
template <int Level>
[[gnu::always_inline]] inline sdim_magic::Image odd_image(const GeoTables& g, const KeptPlan& p, TurnCache& cache, KeptStreams& st, int l,
                                   const uint64_t* acc) {
    sdim_magic::Image image{{acc[0], acc[1]}};
    uint64_t odd[2], both[2];
    p.odd.split(acc + 2, odd, both);
    if (!((both[0] & acc[4]) | (both[1] & acc[5]))) [[likely]] {
        for (int w = 0; w < 2; ++w)
            for (uint64_t v = both[w]; v; v &= v - 1) image ^= p.odd.img[64 * w + std::countr_zero(v)];
        if (!(odd[0] | odd[1])) return image;
        OddLaw& law = cache.law(OddMap::hash(odd), OddMap::hash);
        if ((law.odd[0] ^ odd[0]) | (law.odd[1] ^ odd[1])) {
            ++cache.fresh;
            p.odd.start<Level>(p.axes, odd, law);
            if (law.rank != OddLaw::kNone) {
                image ^= law.shift;
                image ^= p.odd.once<Level>(law, take_coins<Level>(g, st, l, law.draws));
                return image;
            }
        } else if (law.rank == OddLaw::kLater) {
            p.odd.reduce<Level>(law);
        }
        if (law.rank != OddLaw::kNone) [[likely]] {
            const uint32_t coins = take_coins<Level>(g, st, l, law.draws);
            image ^= law.shift;
            if (law.rank == OddLaw::kLong) [[unlikely]] {
                image ^= p.odd.once<Level>(law, coins);
                return image;
            }
            // The masks after the last vector are 0, so most shots take the same number of steps.
            for (int j = 0; j < (law.rank <= 4 ? 4 : OddLaw::kRank); ++j) {
                const uint64_t on = uint64_t{0} - (std::popcount(coins & law.mask[j]) & 1);
                image.word[0] ^= law.row[j].word[0] & on;
                image.word[1] ^= law.row[j].word[1] & on;
            }
            return image;
        }
    }
    return rotated_image(g, p, st, l, acc);
}

// shot_image without an OddMap.
template <int Words>
sdim_magic::Image turned_image(const GeoTables& g, const KeptPlan& p, TurnCache& cache, KeptStreams& st, int l,
                               const uint64_t* acc) {
    sdim_magic::Image image{{acc[0], acc[1]}};
    const EntryView v = EntryView::of<Words>(acc);
    const uint64_t hash = Turn::hash(v);
    const Turn* t = &p.turn(v, hash);
    if (t->free()) t = cache.find(p.axes, v, hash);
    if (t) {
        image ^= t->map.base;
        for (int j = 0; j < t->map.draws; ++j) {
            const uint64_t coin = uint64_t{0} - (st.draw(g, l) >> 63);
            image.word[0] ^= coin & t->map.flip[j].word[0];
            image.word[1] ^= coin & t->map.flip[j].word[1];
        }
        return image;
    }
    sdim_magic::Shot shot;
    shot.image = image;
    std::copy(v.value, v.value + 4, shot.value);
    std::copy(v.touched, v.touched + 4, shot.touched);
    shot.rotate(p.axes, [&]() { return st.draw(g, l); });
    return shot.image;
}

// The image of a shot of lane l with the sums `acc` (the words of an entry). Takes its coins from the stream.
template <int Level, int Words>
[[gnu::always_inline]] inline sdim_magic::Image shot_image(const GeoTables& g, const KeptPlan& p, TurnCache& cache, KeptStreams& st, int l,
                                    const uint64_t* acc) {
    sdim_magic::Image image{{acc[0], acc[1]}};
    if (!acc[7]) return image;
    if (Words == 2 && p.odd.fits) return odd_image<Level>(g, p, cache, st, l, acc);
    return turned_image<Words>(g, p, cache, st, l, acc);
}

// What a walk does with the end of a shot. KeptOut lists the rows of the kept shots that are not zero.
struct KeptOut {
    static constexpr bool kAll = false, kMarks = false, kEvents = false;
    std::vector<KeptRow>* rows;
    KeptBlock* blocks;
    TurnCache* cache;

    void start(int64_t c, int lane) const { blocks[c] = {lane, rows[lane].size(), 0, 0}; }

    void stop(int64_t c, int lane, int64_t kept) const {
        blocks[c].to = rows[lane].size();
        blocks[c].kept = kept;
    }

    // `mixed`: two faults of the shot share a chain, so its coins are not the union of the coins of each.
    // `kept` counts the kept shots of the block.
    template <int Level, int Words>
    void end(const GeoTables& g, const KeptPlan& p, KeptStreams& st, int l, int lane, int64_t, int64_t, const uint64_t* acc,
             bool mixed, int64_t& kept) const {
        if ((acc[0] & p.fixed.word[0]) | (acc[1] & p.fixed.word[1])) {
            uint64_t seen = acc[6];
            if (mixed) {
                if constexpr (Words == 2) {
                    seen = p.odd.fits ? p.odd.columns(acc + 2, acc + 4) : p.coins.columns(acc + 2, acc + 4);
                } else {
                    const EntryView v = EntryView::of<Words>(acc);
                    seen = coin_columns(p.axes, v.value, v.touched, Words);
                }
            }
            st.i[l] += std::popcount(seen);
            return;
        }
        const auto image = shot_image<Level, Words>(g, p, *cache, st, l, acc);
        if ((image.word[0] & p.masked.word[0]) | (image.word[1] & p.masked.word[1])) return;
        if (image) rows[lane].push_back({kept, image});
        ++kept;
    }
};

// The kept shots of one whole block, for calls that take parts of it.
struct KeptTail {
    uint64_t gone[4]{};         // the shots that are not kept
    std::vector<KeptRow> rows;  // those that are not zero, with their places among the kept ones

    // The number of kept shots before shot s.
    int64_t before(int64_t s) const {
        int64_t n = s;
        for (int w = 0; w < 4 && 64 * w < s; ++w) {
            const int64_t left = s - 64 * w;
            n -= std::popcount(left >= 64 ? gone[w] : gone[w] & ((uint64_t{1} << left) - 1));
        }
        return n;
    }
};

// KeptOut of one block that also marks the shots it does not keep.
struct TailOut : KeptOut {
    static constexpr bool kMarks = true;
    uint64_t* gone;

    // Also called for a shot that the scalar walk rejects without `end`.
    void drop(int64_t shot) const { gone[shot >> 6] |= uint64_t{1} << (shot & 63); }

    template <int Level, int Words>
    void end(const GeoTables& g, const KeptPlan& p, KeptStreams& st, int l, int lane, int64_t c, int64_t shot,
             const uint64_t* acc, bool mixed, int64_t& kept) const {
        const int64_t had = kept;
        KeptOut::end<Level, Words>(g, p, st, l, lane, c, shot, acc, mixed, kept);
        if (kept == had) drop(shot);
    }
};

// RowsOut writes every shot into arrays: rows of one integer per target, or bit-packed ones (item = 0).
struct RowsOut {
    static constexpr bool kAll = true, kMarks = false, kEvents = false;
    uint8_t *det, *obs;
    int nd, width, item;
    int64_t ds, os;  // the bytes of a row
    TurnCache* cache;

    // The arrays may hold anything. A block clears its rows when it starts, so they are in the cache when it writes.
    void start(int64_t c, int) const {
        std::memset(det + c * kKeptChunk * ds, 0, static_cast<size_t>(kKeptChunk * ds));
        std::memset(obs + c * kKeptChunk * os, 0, static_cast<size_t>(kKeptChunk * os));
    }
    void stop(int64_t, int, int64_t) const {}

#if SDIM_WALK_X86
    // One byte per target.
    SDIM_WALK_TARGET("avx512f,avx512bw") void put_bytes(int64_t row, const sdim_magic::Image& image) const {
        const __m512i ones = _mm512_set1_epi8(1);
        uint64_t low = image.word[0], high = image.word[1];
        const uint64_t below = nd >= 64 ? ~uint64_t{0} : (uint64_t{1} << nd) - 1;
        if (low & below) _mm512_mask_storeu_epi8(det + row * ds, low & below, ones);
        if (high) [[unlikely]] {
            const uint64_t rest = nd >= 128 ? ~uint64_t{0} : nd <= 64 ? 0 : (uint64_t{1} << (nd - 64)) - 1;
            if (high & rest) _mm512_mask_storeu_epi8(det + row * ds + 64, high & rest, ones);
        }
        // The observables, moved down to bit 0.
        if (nd >= 64) {
            low = nd >= 128 ? 0 : high >> (nd - 64);
            high = 0;
        } else if (nd) {
            low = low >> nd | high << (64 - nd);
            high >>= nd;
        }
        if (low) _mm512_mask_storeu_epi8(obs + row * os, low, ones);
        if (high) [[unlikely]] _mm512_mask_storeu_epi8(obs + row * os + 64, high, ones);
    }

    // The same with AVX2, for 32 detectors or more. The last store takes the last 32 of them, so none leaves the row.
    SDIM_WALK_TARGET("avx2") void put_bytes_avx2(int64_t row, const sdim_magic::Image& image) const {
        const __m256i order = _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303);
        const __m256i bit = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ull)), one = _mm256_set1_epi8(1);
        const auto bits = [&](int from) {
            const uint64_t low = image.word[from >> 6] >> (from & 63);
            return low | ((from & 63) && from < 64 ? image.word[1] << (64 - (from & 63)) : 0);
        };
        for (int at = 0; at < nd; at += 32) {
            const int from = std::min(at, nd - 32);
            const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(bits(from))), order);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(det + row * ds + from),
                                _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit), one));
        }
        if (nd == 128) return;
        uint64_t rest = bits(nd);
        if (os <= 2) {
            for (int64_t t = 0; t < os; ++t) obs[row * os + t] = (rest >> t) & 1;
            return;
        }
        for (; rest; rest &= rest - 1) obs[row * os + std::countr_zero(rest)] = 1;
        if (nd < 64)
            for (uint64_t v = image.word[1] >> nd; v; v &= v - 1) obs[row * os + 64 + std::countr_zero(v)] = 1;
    }
#endif

    void put(int64_t row, const sdim_magic::Image& image) const {
        for (int w = 0; w < 2; ++w) {
            for (uint64_t v = image.word[w]; v; v &= v - 1) {
                const int t = 64 * w + std::countr_zero(v);
                uint8_t* to = t < nd ? det + row * ds : obs + row * os;
                const int at = t < nd ? t : t - nd;
                // The low byte of an integer comes first (the plan requires it).
                if (item) to[at * item] = 1;
                else to[at / 8] |= static_cast<uint8_t>(1 << (at % 8));
            }
        }
    }

    template <int Level, int Words>
    void end(const GeoTables& g, const KeptPlan& p, KeptStreams& st, int l, int, int64_t c, int64_t shot, const uint64_t* acc,
             bool, int64_t&) const {
        const auto image = shot_image<Level, Words>(g, p, *cache, st, l, acc);
        const int64_t row = c * kKeptChunk + shot;
#if SDIM_WALK_X86
        if constexpr (Level == kLevelAvx512) {
            if (item == 1) return put_bytes(row, image);
        }
        if constexpr (Level == kLevelAvx2) {
            if (item == 1 && nd >= 32) return put_bytes_avx2(row, image);
        }
#endif
        put(row, image);
    }
};

// The words of a fault. An Out with events has an index of them.
template <int Stride, typename Out>
[[gnu::always_inline]] inline const uint64_t* out_entry(const KeptPlan& p, const Out& out, uint64_t entry) {
    if constexpr (Out::kEvents) return p.words + Stride * static_cast<size_t>(out.plan->which[entry]);
    else return p.words + Stride * static_cast<size_t>(entry);
}

// Adds a fault to the list that ends at `to`, unless its coefficients are all 0.
[[gnu::always_inline]] inline void put_event(uint64_t*& to, uint64_t event) {
    *to = event;
    to += (event >> 40) != 0;
}

// The first candidate of every bin in a new block of lane l, as keys (see LaneBin).
template <typename Put>
inline void first_kept(const GeoTables& g, const KeptPlan& p, KeptStreams& st, int l, int64_t chunk, Put put) {
    for (int b = 0; b < p.n_bins; ++b) {
        const LaneBin& B = p.bins[b];
        const int64_t total = B.n_b * chunk;
        const uint64_t r = st.draw(g, l);
        double ln;
        ln_batch_scalar(g, &r, &ln, 1);
        const double skip = skip_from_ln(g, ln, r, B.lk, B.inv, total);
        const int64_t pos = skip < static_cast<double>(total) ? static_cast<int64_t>(skip) : total;
        put(b, static_cast<uint64_t>(pos / B.n_b) << 40 | static_cast<uint64_t>(b) << 32 | static_cast<uint64_t>(pos));
    }
}

// The lanes in turn, without vectors.
template <int Words, typename Out>
SDIM_WALK_ALIGN void walk_kept_scalar(const GeoTables& g, const KeptPlan& p, int64_t chunk, const uint64_t* states,
                                      int64_t n_blocks, const Out& out) {
    constexpr int kStride = KeptPlan::kStride<Words>;
    struct alignas(sdim_walk::kScalarStackAlignment) State {
        uint64_t acc[kStride];  // the words of the entries of the shot's faults, added and collected
        uint64_t mixed;        // not 0 when two faults of the shot share a chain
        uint64_t key, high;
        int64_t kept, c, shot;
        uint64_t K[kKeptBins];
        int64_t tot[kKeptBins];
    };
    State lanes[kKeptLanes];
    const auto streams = std::make_unique<KeptStreams>(p.candidates, kLevelScalar);
    KeptStreams& st = *streams;
    const int busy = static_cast<int>(std::min<int64_t>(kKeptLanes, n_blocks));
    int64_t next_c = 0;
    int live = 0;
    const int64_t n_bins = p.n_bins;
    const auto clear = [](State& L) {
        for (int w = 0; w < kStride; ++w) L.acc[w] = 0;
        L.mixed = 0;
    };
    const auto start = [&](int l) {
        State& L = lanes[l];
        if (next_c >= n_blocks) {
            L.c = -1;
            st.live &= ~(1u << l);
            return;
        }
        ++live;
        L.c = next_c++;
        st.start(l, states + 4 * L.c);
        for (int64_t b = 0; b < n_bins; ++b) L.tot[b] = p.bins[b].n_b * chunk;
        first_kept(g, p, st, l, chunk, [&](int b, uint64_t key) { L.K[b] = key; });
        for (int64_t b = n_bins; b < kKeptBins; ++b) L.K[b] = kKeyNone;
        L.high = min8(L.K + 8);
        L.key = min_u64(min8(L.K), L.high);
        L.kept = 0;
        L.shot = 0;
        clear(L);
        out.start(L.c, l);
    };
    const uint64_t fixed0 = p.fixed.word[0], fixed1 = p.fixed.word[1];
    for (int l = 0; l < busy; ++l) start(l);
    while (live > 0) {
        for (int l = 0; l < busy; ++l) {
            State& L = lanes[l];
            if (L.c < 0) [[unlikely]] continue;
            const uint64_t key = L.key;
            const int64_t s = static_cast<int64_t>(key >> 40);
            const bool next = s != L.shot;
            const bool open = Out::kAll || !((L.acc[0] & fixed0) | (L.acc[1] & fixed1));
            // Shots between two shots with a candidate have no fault, and stay.
            int64_t clean = s - L.shot - 1;
            uint64_t past = -static_cast<uint64_t>(next);
            if (next & (open | (L.mixed != 0) | (s >= chunk))) [[unlikely]] {
                out.template end<kLevelScalar, Words>(g, p, st, l, l, L.c, L.shot, L.acc, L.mixed != 0, L.kept);
                clear(L);
                L.kept += std::min(s, chunk) - L.shot - 1;
                L.shot = s;
                if (s >= chunk) [[unlikely]] {
                    out.stop(L.c, l, L.kept);
                    --live;
                    start(l);
                    continue;
                }
                past = 0;
            }
            // A shot that ended here is rejected, and no two of its faults share a chain.
            int64_t i = st.i[l] + static_cast<int64_t>(std::popcount(L.acc[6] & past));
            L.kept += clean & static_cast<int64_t>(past);
            if constexpr (Out::kMarks) {
                if (past) out.drop(L.shot);
            }
            L.shot = s;
            if (i + 2 > st.n[l]) [[unlikely]] {
                st.i[l] = i;
                st.refill(g, l);
                i = st.i[l];
            }
            const uint64_t* const buf = st.buf[l];
            const int64_t b = static_cast<int64_t>((key >> 32) & 255);
            const int64_t pos = static_cast<int64_t>(key & 0xFFFFFFFFull);
            const LaneBin& B = p.bins[b];
            L.K[b] = kKeyNone;
            if (b >= 8) [[unlikely]] L.high = min8(L.K + 8);
            const uint64_t others = min_u64(min8(L.K), L.high);
            const int64_t k = B.first + pos - s * B.n_b;
            const uint32_t meta = p.meta8[k];
            const uint32_t cls = meta >> kMetaShift;
            const uint32_t fires = -static_cast<uint32_t>((buf[i] >> 11) < B.thr[cls]);
            const int64_t at = i + B.coin[cls];
            st.i[l] = at + 1;
            const uint32_t mask = static_cast<uint32_t>(buf[at]) & ((uint32_t{1} << (meta & kMetaSlow)) - 1);
            const uint64_t* const e = out_entry<kStride>(p, out, p.offsets[k] + (mask & fires));
            if constexpr (Out::kEvents)
                put_event(out.at[l], static_cast<uint64_t>(k) | static_cast<uint64_t>(s) << 32 | uint64_t{mask & fires} << 40);
            L.mixed = (L.mixed & ~past) | (L.acc[7] & ~past & e[7]);
            for (int a = 0; a < kStride; a += 8) {
                for (int w = a; w < a + 4; ++w) L.acc[w] = (L.acc[w] & ~past) ^ e[w];
                for (int w = a + 4; w < a + 8; ++w) L.acc[w] = (L.acc[w] & ~past) | e[w];
            }
            const int64_t left = L.tot[b] - 1 - pos;
            const double x = st.ln[l][at] * B.inv;
            const double delta = (x + B.abs_inv) * kMargin;
            const double f = floor_exact(x);
            int64_t skip;
            if (static_cast<int>(x - f > delta) & static_cast<int>((f + 1.0) - x > delta)) [[likely]] {
                skip = static_cast<int64_t>(std::min(f, 4611686018427387904.0));
            } else {
                const double x2 = skip_from_ln(g, st.ln[l][at], buf[at], B.lk, B.inv, left);
                skip = x2 >= static_cast<double>(left) ? left : static_cast<int64_t>(x2);
            }
            skip = std::min(skip, left);
            const uint64_t np = static_cast<uint64_t>(pos + 1 + skip);
            const uint64_t nk = ((np * B.magic) >> B.shift) << 40 | static_cast<uint64_t>(b) << 32 | np;
            L.K[b] = nk;
            if (b >= 8) [[unlikely]] L.high = min_u64(L.high, nk);
            L.key = min_u64(nk, others);
        }
    }
}

#if SDIM_WALK_X86
// walk_kept_scalar with the eight lanes in one register. Each step takes the next candidate of every
// lane. The end of a shot that is not rejected on `fixed` alone, or whose faults share a chain, is left to
// Out::end.
template <int Words, typename Out>
SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd,avx512bw,avx2,bmi,bmi2,lzcnt,popcnt,sse4.1") SDIM_WALK_ALIGN
void walk_kept_lanes(const GeoTables& g, const KeptPlan& p, int64_t chunk, const uint64_t* states, int64_t n_blocks,
                     const Out& out) {
    constexpr int kStride = KeptPlan::kStride<Words>;
    struct Group {
        alignas(64) uint64_t K[kKeptBins][8];
        alignas(64) uint64_t acc[8][kStride];
        alignas(64) int64_t shot[8], kept[8];
        alignas(64) int64_t coins[8];  // of the shot, unless its faults share a chain
        __m512i key;
        int64_t c[8];
        int first_lane;  // of the group
        unsigned live = 0, open = 0, mixed = 0;
        KeptStreams st;
        explicit Group(double candidates) : st(candidates, kLevelAvx512) {}
    };
    // The numbers of the bins, two registers each.
    struct Tables {
        alignas(64) int64_t first[kKeptBins]{}, n_b[kKeptBins]{}, last[kKeptBins]{}, magic[kKeptBins]{}, shift[kKeptBins]{};
        alignas(64) double inv[kKeptBins]{}, abs_inv[kKeptBins]{};
        alignas(64) uint64_t thr[4 * kKeptBins]{};
    };
    const int n_bins = p.n_bins;
    Tables T;
    for (int b = 0; b < n_bins; ++b) {
        const LaneBin& B = p.bins[b];
        T.first[b] = B.first;
        T.n_b[b] = B.n_b;
        T.last[b] = B.n_b * chunk - 1;
        T.magic[b] = static_cast<int64_t>(B.magic);
        T.shift[b] = B.shift;
        T.inv[b] = B.inv;
        T.abs_inv[b] = B.abs_inv;
        for (int c = 0; c < 4; ++c) T.thr[4 * b + c] = B.thr[c];
    }
    std::unique_ptr<Group> groups[kKeptGroups];
    int64_t next_c = 0;
    const auto start = [&](Group& G, int l) {
        KeptStreams& st = G.st;
        const unsigned bit = 1u << l;
        G.mixed &= ~bit;
        G.shot[l] = G.kept[l] = G.coins[l] = 0;
        std::memset(G.acc[l], 0, sizeof G.acc[l]);
        if (next_c >= n_blocks) {
            // The lane takes no part any more. Its key is after those of all bins.
            for (int b = 0; b < n_bins; ++b) G.K[b][l] = kKeyNone;
            G.live &= ~bit;
            G.open &= ~bit;
            st.live &= ~bit;
            return;
        }
        G.live |= bit;
        G.open |= bit;
        G.c[l] = next_c++;
        st.start(l, states + 4 * G.c[l]);
        first_kept(g, p, st, l, chunk, [&](int b, uint64_t key) { G.K[b][l] = key; });
        out.start(G.c[l], G.first_lane + l);
    };
    const __m512i one = _mm512_set1_epi64(1), low32 = _mm512_set1_epi64(0xFFFFFFFFll);
    const __m512i lane_base = _mm512_set_epi64(7 * KeptStreams::kCap, 6 * KeptStreams::kCap, 5 * KeptStreams::kCap,
                                               4 * KeptStreams::kCap, 3 * KeptStreams::kCap, 2 * KeptStreams::kCap,
                                               KeptStreams::kCap, 0);
    const __m512i fixed = _mm512_set_epi64(0, 0, 0, 0, 0, 0, static_cast<int64_t>(p.fixed.word[1]),
                                           static_cast<int64_t>(p.fixed.word[0]));
    const __m512i chunks = _mm512_set1_epi64(chunk);
    const __m512d margin = _mm512_set1_pd(kMargin), oned = _mm512_set1_pd(1.0), most = _mm512_set1_pd(4611686018427387904.0);
    const auto pick = [](__m512i at, const int64_t* t) SDIM_WALK_TARGET("avx512f") {
        return _mm512_permutex2var_epi64(_mm512_load_si512(t), at, _mm512_load_si512(t + 8));
    };
    const auto pickd = [](__m512i at, const double* t) SDIM_WALK_TARGET("avx512f") {
        return _mm512_permutex2var_pd(_mm512_load_pd(t), at, _mm512_load_pd(t + 8));
    };
    const auto least = [n_bins](const Group& G) SDIM_WALK_TARGET("avx512f") {
        __m512i key = _mm512_load_si512(G.K[0]);
        for (int b = 1; b < n_bins; ++b) key = _mm512_min_epu64(key, _mm512_load_si512(G.K[b]));
        return key;
    };
    int n_groups = 0;
    for (auto& group : groups) {
        if (n_groups && next_c >= n_blocks) break;
        group = std::make_unique<Group>(p.candidates);
        group->first_lane = 8 * n_groups++;
        for (int l = 0; l < 8; ++l) start(*group, l);
        group->key = least(*group);
    }
    for (int turn = 0, idle = 0; idle < n_groups; turn = turn + 1 < n_groups ? turn + 1 : 0) {
        Group& G = *groups[turn];
        KeptStreams& st = G.st;
        if (!G.live) {
            ++idle;
            continue;
        }
        idle = 0;
        __m512i key = G.key;
        const __m512i s = _mm512_srli_epi64(key, 40);
        __m512i shot = _mm512_load_si512(G.shot);
        unsigned next = _mm512_cmpneq_epi64_mask(s, shot) & G.live;
        const unsigned over = _mm512_cmpge_epi64_mask(s, chunks) & G.live;
        if (unsigned slow = next & (G.open | G.mixed | over)) {
            alignas(64) int64_t to[8];
            _mm512_store_si512(to, s);
            for (; slow; slow &= slow - 1) {
                const int l = std::countr_zero(slow);
                const unsigned bit = 1u << l;
                out.template end<kLevelAvx512, Words>(g, p, st, l, G.first_lane + l, G.c[l], G.shot[l], G.acc[l],
                                                      (G.mixed & bit) != 0, G.kept[l]);
                // Shots between two shots with a candidate have no fault, and stay.
                G.kept[l] += std::min(to[l], chunk) - G.shot[l] - 1;
                if (over & bit) {
                    out.stop(G.c[l], G.first_lane + l, G.kept[l]);
                    start(G, l);
                    continue;
                }
                next &= ~bit;
                G.shot[l] = to[l];
                G.mixed &= ~bit;
                G.coins[l] = 0;
                std::memset(G.acc[l], 0, sizeof G.acc[l]);
            }
            if (over) {
                G.key = least(G);
                continue;
            }
            shot = _mm512_load_si512(G.shot);
        }
        // The shots of `next` are rejected, and no two of the faults of one share a chain.
        const __mmask8 past = static_cast<__mmask8>(next), live = static_cast<__mmask8>(G.live);
        __m512i i = _mm512_mask_add_epi64(_mm512_load_si512(st.i), past, _mm512_load_si512(st.i), _mm512_load_si512(G.coins));
        const __m512i kept = _mm512_load_si512(G.kept);
        _mm512_store_si512(G.kept, _mm512_mask_add_epi64(kept, past, kept, _mm512_sub_epi64(_mm512_sub_epi64(s, shot), one)));
        _mm512_store_si512(G.shot, _mm512_mask_mov_epi64(shot, live, s));
        unsigned dry = _mm512_cmpgt_epi64_mask(_mm512_add_epi64(_mm512_add_epi64(i, one), one), _mm512_load_si512(st.n)) & G.live;
        if (dry) [[unlikely]] {
            _mm512_store_si512(st.i, i);
            for (; dry; dry &= dry - 1) {
                const int l = std::countr_zero(dry);
                if (st.i[l] + 2 > st.n[l]) st.refill(g, l);
            }
            i = _mm512_load_si512(st.i);
        }
        const __m512i b = _mm512_and_si512(_mm512_srli_epi64(key, 32), _mm512_set1_epi64(kKeptBins - 1));
        const __m512i pos = _mm512_and_si512(key, low32);
        const __m512i none = _mm512_setzero_si512();
        const __m512i k = _mm512_sub_epi64(_mm512_add_epi64(pick(b, T.first), pos), _mm512_mul_epu32(s, pick(b, T.n_b)));
        const __m512i info = _mm512_mask_i64gather_epi64(none, live, k, p.info.data(), 8);
        const __m512i at0 = _mm512_add_epi64(i, lane_base);
        const __m512i r0 = _mm512_mask_i64gather_epi64(none, live, at0, st.buf, 8);
        const __m512i cls = _mm512_and_si512(_mm512_srli_epi64(info, 8), _mm512_set1_epi64(3));
        const __m512i thr = _mm512_mask_i64gather_epi64(none, live, _mm512_add_epi64(_mm512_slli_epi64(b, 2), cls), T.thr, 8);
        const __mmask8 coin = _mm512_mask_test_epi64_mask(live, info, _mm512_set1_epi64(1 << 16));
        const __mmask8 fires = _mm512_cmplt_epu64_mask(_mm512_srli_epi64(r0, 11), thr);
        const __m512i r = _mm512_mask_i64gather_epi64(r0, coin, _mm512_add_epi64(at0, one), st.buf, 8);
        i = _mm512_add_epi64(i, one);
        _mm512_store_si512(st.i, _mm512_mask_mov_epi64(_mm512_load_si512(st.i), live, _mm512_mask_add_epi64(i, coin, i, one)));
        const __m512i entry = _mm512_add_epi64(_mm512_srli_epi64(info, 32),
                                               _mm512_maskz_and_epi64(fires, _mm512_and_si512(r, info), _mm512_set1_epi64(63)));
        alignas(64) uint64_t entries[8], events[8];
        _mm512_store_si512(entries, entry);
        if constexpr (Out::kEvents) {
            const __m512i coins = _mm512_maskz_and_epi64(fires, _mm512_and_si512(r, info), _mm512_set1_epi64(63));
            _mm512_store_si512(events, _mm512_or_si512(_mm512_or_si512(k, _mm512_slli_epi64(s, 32)), _mm512_slli_epi64(coins, 40)));
        }
        unsigned open = 0, mixed = 0;
        SDIM_WALK_UNROLL(8)
        for (int l = 0; l < 8; ++l) {
            const __mmask8 keep = static_cast<__mmask8>(-static_cast<int>(~(next >> l) & 1));
            const __m512i a = _mm512_maskz_load_epi64(keep, G.acc[l]);
            const uint64_t* const from = out_entry<kStride>(p, out, entries[l]);
            const __m512i e = _mm512_load_si512(from);
            if constexpr (Out::kEvents) put_event(out.at[G.first_lane + l], events[l]);
            mixed |= static_cast<unsigned>(_mm512_test_epi64_mask(a, e) >> 7) << l;
            const __m512i sum = _mm512_mask_xor_epi64(_mm512_or_si512(a, e), 15, a, e);
            open |= static_cast<unsigned>(_mm512_test_epi64_mask(sum, fixed) == 0) << l;
            _mm512_store_si512(G.acc[l], sum);
            if constexpr (Words == 4) {
                const __m512i a2 = _mm512_maskz_load_epi64(keep, G.acc[l] + 8), e2 = _mm512_load_si512(from + 8);
                _mm512_store_si512(G.acc[l] + 8, _mm512_mask_xor_epi64(_mm512_or_si512(a2, e2), 15, a2, e2));
            }
            G.coins[l] = std::popcount(G.acc[l][6]);
        }
        G.open = (Out::kAll ? 255u : open) & G.live;
        G.mixed = ((G.mixed & ~next) | mixed) & G.live;
        // The next candidate of the bin.
        const __m512d ln = ln_avx512(g, r);
        const __m512i left = _mm512_sub_epi64(pick(b, T.last), pos);
        const __m512d x = _mm512_mul_pd(ln, pickd(b, T.inv));
        const __m512d delta = _mm512_mul_pd(_mm512_add_pd(x, pickd(b, T.abs_inv)), margin);
        const __m512d f = _mm512_roundscale_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        const __mmask8 sure = _mm512_cmp_pd_mask(_mm512_sub_pd(x, f), delta, _CMP_GT_OQ) &
                              _mm512_cmp_pd_mask(_mm512_sub_pd(_mm512_add_pd(f, oned), x), delta, _CMP_GT_OQ);
        __m512i skip = _mm512_cvttpd_epi64(_mm512_min_pd(f, most));
        if (unsigned rest = ~static_cast<unsigned>(sure) & G.live) [[unlikely]] {
            alignas(64) int64_t skips[8], lefts[8];
            alignas(64) uint64_t rs[8], bs[8];
            alignas(64) double lns[8];
            _mm512_store_si512(skips, skip);
            _mm512_store_si512(lefts, left);
            _mm512_store_si512(rs, r);
            _mm512_store_si512(bs, b);
            _mm512_store_pd(lns, ln);
            for (; rest; rest &= rest - 1) {
                const int l = std::countr_zero(rest);
                const LaneBin& B = p.bins[bs[l]];
                const double y = skip_from_ln(g, lns[l], rs[l], B.lk, B.inv, lefts[l]);
                skips[l] = y >= static_cast<double>(lefts[l]) ? lefts[l] : static_cast<int64_t>(y);
            }
            skip = _mm512_load_si512(skips);
        }
        const __m512i np = _mm512_add_epi64(_mm512_add_epi64(pos, one), _mm512_min_epi64(skip, left));
        const __m512i to = _mm512_srlv_epi64(_mm512_mullo_epi64(np, pick(b, T.magic)), pick(b, T.shift));
        const __m512i nk = _mm512_or_si512(_mm512_or_si512(_mm512_slli_epi64(to, 40), _mm512_slli_epi64(b, 32)), np);
        key = _mm512_set1_epi64(-1);
        SDIM_WALK_UNROLL(8)
        for (int a = 0; a < n_bins; ++a) {
            const __m512i old = _mm512_load_si512(G.K[a]);
            const __m512i now = _mm512_mask_mov_epi64(old, _mm512_mask_cmpeq_epi64_mask(live, b, _mm512_set1_epi64(a)), nk);
            _mm512_store_si512(G.K[a], now);
            key = _mm512_min_epu64(key, now);
        }
        G.key = key;
    }
}

// walk_kept_lanes with AVX2, eight lanes too. A key has 32 bits: shot << 24 | bin << 20 | the place in the bin, all ones
// for a bin that has no candidate left. The numbers of the next candidate are doubles, and exact, as they are
// below 2**32. It takes blocks of at most 256 shots and bins of fewer than 2**20 mechanisms (lanes_avx2).
struct NextPlace {
    double inv;    // LaneBin::inv
    double wide;   // more than the error of a skip, see walk_even_avx2
    double up;     // a little more than 1 / n_b, so that floor(t * up) = floor(t / n_b) for t < 2**31
    double n_b;
};

inline bool lanes_avx2(const KeptPlan& p, int64_t chunk) {
    bool fits = chunk <= 256;
    for (int b = 0; b < p.n_bins; ++b) fits = fits && p.bins[b].n_b < (int64_t{1} << 20) - 1 && p.bins[b].first < (int64_t{1} << 31);
    return fits;
}

template <int Words, typename Out>
SDIM_WALK_TARGET("avx2,popcnt") SDIM_WALK_ALIGN
void walk_kept_lanes_avx2(const GeoTables& g, const KeptPlan& p, int64_t chunk, const uint64_t* states, int64_t n_blocks,
                          const Out& out) {
    constexpr int kStride = KeptPlan::kStride<Words>;
    constexpr uint32_t kNone = ~uint32_t{0};
    struct Group {
        alignas(32) uint32_t K[kKeptBins][8];
        alignas(64) uint64_t acc[8][kStride];
        alignas(32) int32_t shot[8], clean[8];  // clean: shots kept since `kept` was last written
        alignas(32) int32_t coins[8];           // of the shot, unless its faults share a chain
        int64_t kept[8];
        __m256i key;
        int64_t c[8];
        int first_lane;  // of the group
        unsigned live = 0, open = 0, mixed = 0;
        KeptStreams st;
        explicit Group(double candidates) : st(candidates, kLevelAvx2) {}
    };
    const auto at = [](auto* q) SDIM_WALK_TARGET("avx2") { return reinterpret_cast<__m256i*>(q); };
    const auto load = [](const auto* q) SDIM_WALK_TARGET("avx2") { return _mm256_load_si256(reinterpret_cast<const __m256i*>(q)); };
    const auto mask_of = [](__m256i v) SDIM_WALK_TARGET("avx2") {
        return static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(v)));
    };
    const auto lanes_of = [](unsigned m) SDIM_WALK_TARGET("avx2") {
        const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        return _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>(m)), bit), bit);
    };
    const int n_bins = p.n_bins;
    alignas(32) NextPlace places[kKeptBins]{};
    alignas(32) int32_t firsts[kKeptBins]{};
    for (int b = 0; b < n_bins; ++b) {
        const LaneBin& B = p.bins[b];
        const double n_b = static_cast<double>(B.n_b);
        places[b] = {B.inv, (0x1p31 + 2 * B.abs_inv) * kMargin, 1.0 / n_b * (1.0 + 0x1p-50), n_b};
        firsts[b] = static_cast<int32_t>(B.first);
    }
    std::unique_ptr<Group> groups[kKeptGroups];
    int64_t next_c = 0;
    const auto start = [&](Group& G, int l) {
        KeptStreams& st = G.st;
        const unsigned bit = 1u << l;
        G.mixed &= ~bit;
        G.shot[l] = G.clean[l] = G.coins[l] = 0;
        G.kept[l] = 0;
        std::memset(G.acc[l], 0, sizeof G.acc[l]);
        if (next_c >= n_blocks) {
            // The lane takes no part any more.
            for (int b = 0; b < n_bins; ++b) G.K[b][l] = kNone;
            G.live &= ~bit;
            G.open &= ~bit;
            st.live &= ~bit;
            st.i[l] = st.n[l] = 0;
            return;
        }
        G.live |= bit;
        G.open |= bit;
        G.c[l] = next_c++;
        st.start(l, states + 4 * G.c[l]);
        first_kept(g, p, st, l, chunk, [&](int b, uint64_t key) {
            const uint64_t shot = key >> 40, place = (key & 0xFFFFFFFFull) - shot * static_cast<uint64_t>(p.bins[b].n_b);
            G.K[b][l] = shot >= static_cast<uint64_t>(chunk) ? kNone : static_cast<uint32_t>(shot << 24 | static_cast<uint64_t>(b) << 20 | place);
        });
        out.start(G.c[l], G.first_lane + l);
    };
    const auto least = [&](const Group& G) SDIM_WALK_TARGET("avx2") {
        __m256i key = load(G.K[0]);
        for (int b = 1; b < n_bins; ++b) key = _mm256_min_epu32(key, load(G.K[b]));
        return key;
    };
    const __m256i ones = _mm256_set1_epi32(-1), fixed = _mm256_setr_epi64x(static_cast<int64_t>(p.fixed.word[0]),
                                                                           static_cast<int64_t>(p.fixed.word[1]), 0, 0);
    alignas(64) static constexpr uint64_t kEmpty[16]{};
    int n_groups = 0;
    for (auto& group : groups) {
        if (n_groups && next_c >= n_blocks) break;
        group = std::make_unique<Group>(p.candidates);
        group->first_lane = 8 * n_groups++;
        for (int l = 0; l < 8; ++l) start(*group, l);
        group->key = least(*group);
    }
    for (int turn = 0, idle = 0; idle < n_groups; turn = turn + 1 < n_groups ? turn + 1 : 0) {
        Group& G = *groups[turn];
        KeptStreams& st = G.st;
        if (!G.live) {
            ++idle;
            continue;
        }
        idle = 0;
        const __m256i key = G.key;
        const __m256i s = _mm256_srli_epi32(key, 24);
        __m256i shot = load(G.shot);
        const unsigned over = mask_of(_mm256_cmpeq_epi32(key, ones)) & G.live;
        unsigned next = (~mask_of(_mm256_cmpeq_epi32(s, shot)) | over) & G.live;
        if (unsigned slow = next & (G.open | G.mixed | over)) {
            alignas(32) int32_t to[8];
            _mm256_store_si256(at(to), s);
            for (; slow; slow &= slow - 1) {
                const int l = std::countr_zero(slow);
                const unsigned bit = 1u << l;
                G.kept[l] += G.clean[l];
                G.clean[l] = 0;
                out.template end<kLevelAvx2, Words>(g, p, st, l, G.first_lane + l, G.c[l], G.shot[l], G.acc[l],
                                                    (G.mixed & bit) != 0, G.kept[l]);
                // Shots between two shots with a candidate have no fault, and stay.
                G.kept[l] += ((over & bit) ? chunk : to[l]) - G.shot[l] - 1;
                if (over & bit) {
                    out.stop(G.c[l], G.first_lane + l, G.kept[l]);
                    start(G, l);
                    continue;
                }
                next &= ~bit;
                G.shot[l] = to[l];
                G.mixed &= ~bit;
                G.coins[l] = 0;
                std::memset(G.acc[l], 0, sizeof G.acc[l]);
            }
            if (over) {
                G.key = least(G);
                continue;
            }
            shot = load(G.shot);
        }
        // The shots of `next` are rejected, and no two of the faults of one share a chain.
        const __m256i past = lanes_of(next), dead = _mm256_xor_si256(lanes_of(G.live), ones);
        const __m256i clean = _mm256_add_epi32(_mm256_sub_epi32(s, shot), ones);
        _mm256_store_si256(at(G.clean), _mm256_add_epi32(load(G.clean), _mm256_and_si256(clean, past)));
        _mm256_store_si256(at(G.shot), _mm256_blendv_epi8(s, shot, dead));
        const __m256i skipped = _mm256_and_si256(load(G.coins), past);
        unsigned dry = 0;
        for (int h = 0; h < 2; ++h) {
            const __m128i half = h ? _mm256_extracti128_si256(skipped, 1) : _mm256_castsi256_si128(skipped);
            const __m256i i = _mm256_add_epi64(load(st.i + 4 * h), _mm256_cvtepi32_epi64(half));
            _mm256_store_si256(at(st.i + 4 * h), i);
            const __m256i short_of = _mm256_cmpgt_epi64(_mm256_add_epi64(i, _mm256_set1_epi64x(2)), load(st.n + 4 * h));
            dry |= static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(short_of))) << (4 * h);
        }
        for (dry &= G.live; dry; dry &= dry - 1) [[unlikely]] {
            const int l = std::countr_zero(dry);
            if (st.i[l] + 2 > st.n[l]) st.refill(g, l);
        }
        const __m256i b = _mm256_and_si256(_mm256_srli_epi32(key, 20), _mm256_set1_epi32(15));
        const __m256i place = _mm256_and_si256(key, _mm256_set1_epi32((1 << 20) - 1));
        __m256i first = _mm256_permutevar8x32_epi32(load(firsts), b);
        if (n_bins > 8)
            first = _mm256_blendv_epi8(first, _mm256_permutevar8x32_epi32(load(firsts + 8), b), _mm256_cmpgt_epi32(b, _mm256_set1_epi32(7)));
        alignas(32) int32_t ks[8], bs[8];
        alignas(32) uint32_t ss[8];
        if constexpr (Out::kEvents) _mm256_store_si256(at(ss), s);
        alignas(32) uint64_t rs[8];
        _mm256_store_si256(at(ks), _mm256_andnot_si256(dead, _mm256_add_epi32(first, place)));
        _mm256_store_si256(at(bs), b);
        unsigned open = 0, mixed = 0;
        SDIM_WALK_UNROLL(8)
        for (int l = 0; l < 8; ++l) {
            const uint64_t info = p.info[static_cast<size_t>(static_cast<uint32_t>(ks[l]))];
            const int64_t i = st.i[l];
            const uint64_t r0 = st.buf[l][i];
            const uint64_t coin = (info >> 16) & 1;
            const bool fires = (r0 >> 11) < p.bins[bs[l]].thr[(info >> 8) & 3];
            const uint64_t r = st.buf[l][i + static_cast<int64_t>(coin)];
            rs[l] = r;
            st.i[l] = i + static_cast<int64_t>((1 + coin) & (uint64_t{0} - ((G.live >> l) & 1)));
            const uint64_t coins = r & info & 63 & (uint64_t{0} - fires);
            const uint64_t* const e = out_entry<kStride>(p, out, (info >> 32) + coins);
            if constexpr (Out::kEvents)
                put_event(out.at[G.first_lane + l], static_cast<uint64_t>(static_cast<uint32_t>(ks[l])) |
                                                        static_cast<uint64_t>(ss[l]) << 32 | (coins & (uint64_t{0} - ((G.live >> l) & 1))) << 40);
            const uint64_t* const a = (next >> l) & 1 ? kEmpty : G.acc[l];
            mixed |= static_cast<unsigned>((a[7] & e[7]) != 0) << l;
            const __m256i sum = _mm256_xor_si256(load(a), load(e));
            open |= static_cast<unsigned>(_mm256_testz_si256(sum, fixed)) << l;
            G.coins[l] = std::popcount(a[6] | e[6]);
            const __m256i all = _mm256_or_si256(load(a + 4), load(e + 4));
            if constexpr (Words == 4) {
                const __m256i sum2 = _mm256_xor_si256(load(a + 8), load(e + 8)), all2 = _mm256_or_si256(load(a + 12), load(e + 12));
                _mm256_store_si256(at(G.acc[l] + 8), sum2);
                _mm256_store_si256(at(G.acc[l] + 12), all2);
            }
            _mm256_store_si256(at(G.acc[l]), sum);
            _mm256_store_si256(at(G.acc[l] + 4), all);
        }
        G.open = (Out::kAll ? 255u : open) & G.live;
        G.mixed = ((G.mixed & ~next) | mixed) & G.live;
        // The next candidate of the bin.
        __m128i shots[2], spots[2];
        SDIM_WALK_UNROLL(2)
        for (int h = 0; h < 2; ++h) {
            const __m256d ln = ln_avx2(g, load(rs + 4 * h));
            const auto of = [&](int l) SDIM_WALK_TARGET("avx2") { return _mm256_load_pd(&places[bs[4 * h + l]].inv); };
            const __m256d q0 = of(0), q1 = of(1), q2 = of(2), q3 = of(3);
            const __m256d u0 = _mm256_unpacklo_pd(q0, q1), u1 = _mm256_unpackhi_pd(q0, q1);
            const __m256d u2 = _mm256_unpacklo_pd(q2, q3), u3 = _mm256_unpackhi_pd(q2, q3);
            const __m256d inv = _mm256_permute2f128_pd(u0, u2, 0x20), wide = _mm256_permute2f128_pd(u1, u3, 0x20);
            const __m256d up = _mm256_permute2f128_pd(u0, u2, 0x31), n_b = _mm256_permute2f128_pd(u1, u3, 0x31);
            const __m256d x = _mm256_min_pd(_mm256_mul_pd(ln, inv), _mm256_set1_pd(1073741824.5));
            const __m256d low = _mm256_floor_pd(_mm256_sub_pd(x, wide));
            __m256d skip = _mm256_floor_pd(_mm256_add_pd(x, wide));
            const unsigned sure = static_cast<unsigned>(_mm256_movemask_pd(_mm256_cmp_pd(low, skip, _CMP_EQ_OQ)));
            if (unsigned rest = ~sure & (G.live >> (4 * h)) & 15) [[unlikely]] {
                alignas(32) double skips[4], lns[4];
                _mm256_store_pd(skips, skip);
                _mm256_store_pd(lns, ln);
                for (; rest; rest &= rest - 1) {
                    const int l = std::countr_zero(rest), lane = 4 * h + l;
                    const LaneBin& B = p.bins[bs[lane]];
                    const int64_t left = B.n_b * (chunk - G.shot[lane]) - 1 - (ks[lane] - B.first);
                    skips[l] = std::min(skip_from_ln(g, lns[l], rs[lane], B.lk, B.inv, left), static_cast<double>(left));
                }
                skip = _mm256_floor_pd(_mm256_load_pd(skips));
            }
            const __m128i spot = h ? _mm256_extracti128_si256(place, 1) : _mm256_castsi256_si128(place);
            const __m256d t = _mm256_add_pd(_mm256_add_pd(_mm256_cvtepi32_pd(spot), _mm256_set1_pd(1.0)), skip);
            const __m256d q = _mm256_floor_pd(_mm256_mul_pd(t, up));
            shots[h] = _mm256_cvttpd_epi32(q);
            spots[h] = _mm256_cvttpd_epi32(_mm256_sub_pd(t, _mm256_mul_pd(q, n_b)));
        }
        const __m256i then = _mm256_add_epi32(s, _mm256_set_m128i(shots[1], shots[0]));
        const __m256i done = _mm256_or_si256(dead, _mm256_cmpgt_epi32(then, _mm256_set1_epi32(static_cast<int>(chunk) - 1)));
        const __m256i nk = _mm256_or_si256(_mm256_or_si256(_mm256_slli_epi32(then, 24), _mm256_slli_epi32(b, 20)),
                                           _mm256_or_si256(_mm256_set_m128i(spots[1], spots[0]), done));
        __m256i least_key = ones;
        SDIM_WALK_UNROLL(8)
        for (int a = 0; a < n_bins; ++a) {
            const __m256i now = _mm256_blendv_epi8(load(G.K[a]), nk, _mm256_cmpeq_epi32(b, _mm256_set1_epi32(a)));
            _mm256_store_si256(at(G.K[a]), now);
            least_key = _mm256_min_epu32(least_key, now);
        }
        G.key = least_key;
    }
}
#endif

// Draws the first `chunk` shots of each block. A block's shots come in order, so they are the same for every `chunk`.
template <int Words, typename Out>
void walk_kept_words(const KeptPlan& p, const uint64_t* states, int64_t n_blocks, const Out& out, int level, int64_t chunk) {
    // One or two blocks leave most lanes of a register empty. With many candidates two blocks are faster in lanes.
    if (n_blocks == 1 || (n_blocks == 2 && p.candidates < 400)) level = kLevelScalar;
#if SDIM_WALK_X86
    if (level == kLevelAvx512) return walk_kept_lanes<Words>(g_tables, p, chunk, states, n_blocks, out);
    if (level == kLevelAvx2 && lanes_avx2(p, chunk))
        return walk_kept_lanes_avx2<Words>(g_tables, p, chunk, states, n_blocks, out);
#endif
    walk_kept_scalar<Words>(g_tables, p, chunk, states, n_blocks, out);
}

template <typename Out>
void walk_kept(const KeptPlan& p, const uint64_t* states, int64_t n_blocks, const Out& out, int level,
               int64_t chunk = kKeptChunk) {
    if (p.pos_words == 2) walk_kept_words<2>(p, states, n_blocks, out, level, chunk);
    else walk_kept_words<4>(p, states, n_blocks, out, level, chunk);
}
