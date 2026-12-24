// The lane walk of magic_kept.hpp for models of any number of detectors at q = 2, up to 256 chain positions. Part of
// dem_walk.cpp, after magic_kept.hpp.
//
// The sums of a shot hold only its chain positions: bits 0 .. 255 those where it is active (an odd number of its
// faults come before, in the chain), bits 256 .. 511 those that a fault touches. Most shots with faults on the
// chains then have no term, which a few operations on these words show. The others go to the caller's rotation
// (sdim_walk::WideTurn), which draws their coins from the lane. The faults are listed, and flip the rows when the
// block is done.
#pragma once
#include <algorithm>
#include <vector>

struct WidePlan {
    KeptPlan walk;                // `store` has each pattern of the chain positions once
    std::vector<uint16_t> which;  // of the faults: their pattern in `store`
    Plan flips;                   // the lists of the detectors and observables alone
    sdim_walk::WideAxes axes;
    int64_t nd = 0;
};

// Rows of blocks 0 .. n - 1 through a sink of the lanes of `sdim.dem`.
template <typename Sink>
struct WideOut {
    static constexpr bool kAll = true, kMarks = false, kEvents = true;
    const WidePlan* plan;
    Sink sink;
    uint8_t *det, *obs;
    int64_t ds, os;  // the bytes of a row
    const sdim_walk::WideTurn* turn;
    std::vector<uint64_t>* list;  // per lane, its faults: mechanism | shot << 32 | coefficients << 40
    uint64_t** at;                // the end of each list
    uint64_t (*turned)[4];        // per lane, the shots of its block whose rows `rotate` has written

    // Whether the rows are cleared just before they are written. The blocks of all lanes together would not stay in the
    // cache until their faults come. For short rows one clear of the block is faster.
    bool late() const { return ds + os > kLateRow; }
    static constexpr int64_t kLateRow = 256;
    static constexpr int64_t kPiece = 1 << 16;      // the bytes of the rows that are cleared at once

    // Room for the faults of one more shot, which has a mechanism once at most.
    void room(int lane) const {
        const size_t used = static_cast<size_t>(at[lane] - list[lane].data());
        const size_t need = used + static_cast<size_t>(plan->walk.info.size()) + 1;
        if (need <= list[lane].size()) [[likely]] return;
        list[lane].resize(2 * need);
        at[lane] = list[lane].data() + used;
    }

    void clear(int64_t row, int64_t rows) const {
        std::memset(det + row * ds, 0, static_cast<size_t>(rows * ds));
        std::memset(obs + row * os, 0, static_cast<size_t>(rows * os));
    }

    // Calls apply(e) for the n faults of a block, whose rows start at lo. They are in the order of the shots.
    template <typename Shot, typename Apply>
    void each(int lane, int64_t lo, int64_t n, const Shot& shot, const Apply& apply) const {
        if (!late()) {
            for (int64_t e = 0; e < n; ++e) apply(e);
            return;
        }
        const uint64_t* const written = turned[lane];
        const auto left = [written](int64_t s) { return !(written[s >> 6] >> (s & 63) & 1); };
        const int64_t step = std::max<int64_t>(1, kPiece / (ds + os));
        for (int64_t s = 0, e = 0; s < kKeptChunk;) {
            const int64_t end = std::min(s + step, kKeptChunk);
            while (s < end) {
                int64_t stop = s;
                while (stop < end && left(stop)) ++stop;
                if (stop > s) clear(lo + s, stop - s);
                s = stop + 1;
            }
            s = end;
            for (; e < n && shot(e) < end; ++e) apply(e);
        }
    }

    void start(int64_t c, int lane) const {
        if (late())
            std::memset(turned[lane], 0, sizeof turned[lane]);
        else
            clear(c * kKeptChunk, kKeptChunk);
        at[lane] = list[lane].data();
        room(lane);
    }

    void stop(int64_t c, int lane, int64_t) const {
        const uint64_t* const ev = list[lane].data();
        const int64_t n = at[lane] - ev, lo = c * kKeptChunk;
        const uint32_t *const fx = fixed_lists(plan->flips), *const flip = plan->flips.flip.data(), *const foff = plan->flips.foff.data();
        const auto mech = [](uint64_t e) { return static_cast<uint32_t>(e); };
        const auto row = [lo](uint64_t e) { return lo + static_cast<int64_t>((e >> 32) & 255); };
        const auto mask = [](uint64_t e) { return static_cast<uint32_t>(e >> 40); };
        const auto shot = [ev](int64_t e) { return static_cast<int64_t>((ev[e] >> 32) & 255); };
        if (fx) {
            with_length(sink, [&]<int Len>() {
                each(lane, lo, n, shot, [&](int64_t e) {
                    if (e + kPrefetch < n) prefetch_fixed(fx, sink, mech(ev[e + kPrefetch]));
                    apply_fixed<Len>(fx, sink, mech(ev[e]), mask(ev[e]), row(ev[e]));
                });
            });
            return;
        }
        each(lane, lo, n, shot, [&](int64_t e) {
            const uint32_t* const fl = flip + foff[mech(ev[e])];
            for (uint32_t j = 1; j <= fl[0]; ++j)
                sink.flip(row(ev[e]), static_cast<int64_t>(fl[j] >> 5), (mask(ev[e]) >> (fl[j] & 31)) & 1);
        });
    }

    template <int Level, int Words>
    [[gnu::always_inline]] void end(const GeoTables& g, const KeptPlan&, KeptStreams& st, int l, int lane, int64_t c, int64_t shot,
                                    const uint64_t* acc, bool, int64_t&) const {
        if (plan->axes.turns(acc)) [[unlikely]] rotate(g, st, l, lane, c * kKeptChunk, shot, acc);
        room(lane);
    }

    [[gnu::noinline]] void rotate(const GeoTables& g, KeptStreams& st, int l, int lane, int64_t lo, int64_t shot,
                                 const uint64_t* acc) const {
        const int64_t row = lo + shot;
        if (late()) {
            clear(row, 1);
            turned[lane][shot >> 6] |= uint64_t{1} << (shot & 63);
        }
        struct Source {
            const GeoTables& g;
            KeptStreams& st;
            int l;
        } source{g, st, l};
        turn->turn(turn->self, acc, acc + 4, &source, [](void* s) {
            const Source& from = *static_cast<Source*>(s);
            return from.st.draw(from.g, from.l);
        }, det + row * ds, obs + row * os);
    }
};
