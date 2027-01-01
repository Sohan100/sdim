// Looks for repeated rows where a layer of measurements begins, so that most rows are read once and only for
// their gate.  A layer has a key of its first row and the rows before it.  Layers with one key at equal
// distances give the period.  same() then compares all operations that a run wants to leave out.
#include "repeated_rows.hpp"

#include <algorithm>
#include <cstring>

namespace sdim_native {
namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;

constexpr I64 kWindow = 8;      // rows in the key of a layer
constexpr I64 kRounds = 4;      // the fewest layers with one key that are a stretch
constexpr int kDistances = 4;   // a layer that comes several times in a round is compared with this many

bool known(I64 g) { return (g >= 1 && g <= 16) || g == 22 || g == 33; }
bool measures(I64 g) { return g >= 14 && g <= 16; }
constexpr U64 kMeasures = U64{7} << 14;
bool has_target(I64 g) { return g >= 9 && g <= 13; }

U64 mix(U64 h, U64 x) {
    h = (h ^ x) * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 32);
}

// Whether two parts of the operands are equal.
bool same_operands(const Operands& of, I64 a, I64 b, I64 size) {
    constexpr I64 kBlock = 64;
    for (I64 k = 0; k < size;) {
        I64 other = 0;
        for (const I64 end = std::min(size, k + kBlock); k < end; ++k) other |= of.at(a + k) ^ of.at(b + k);
        if (other) return false;
    }
    return true;
}

}  // namespace

U64 RepeatedRows::key(I64 place) const {
    U64 key = 0;
    for (I64 k = std::max<I64>(0, place - kWindow + 1); k <= place; ++k) {
        if (list_) {        // every run is a place
            const CoreRun& run = list_[k];
            key = mix(key, static_cast<U64>(run.gate) << 32 ^ static_cast<U64>(run.count));
            key = mix(key, static_cast<U64>(run.at[0]) << 32 ^ static_cast<U64>(has_target(run.gate) ? run.at[1] : 0));
            continue;
        }
        const I64 r = row(k), g = a_.list.gate(r), begin = start(r), end = a_.list.end(r);
        key = mix(key, static_cast<U64>(g) << 32 ^ static_cast<U64>(end - begin));
        if (end > begin) key = mix(key, static_cast<U64>(a_.qudits.at(begin)));
        if (end > begin && has_target(g)) key = mix(key, static_cast<U64>(a_.targets.at(begin)));
    }
    return key;
}

RepeatedRows::RepeatedRows(const RowArrays& arrays) : a_(arrays) { find(); }

RepeatedRows::RepeatedRows(const RunPlaces& runs, bool loops)
    : a_{RowList(runs, nullptr), {}, {}, nullptr, nullptr, runs.size()}, list_(runs.flat() ? runs.list() : nullptr), runs_(&runs), loops_(loops || !runs.flat()) {
    if (loops_ || a_.rows == 0) return;
    gates_.reserve(static_cast<std::size_t>(a_.rows));
    for (I64 place = 0; place < a_.rows; ++place) {
        const I64 gate = list_[place].gate;
        gates_.push_back(gate == kMeasureReset ? kCoreReset : gate);
    }
    a_.list = RowList(runs, gates_.data());
    find();
}

const RepeatedRows::Stretch* RepeatedRows::find_loop(std::size_t k) const {
    if (k < walked_) {
        walked_ = 0;
        loop_at_ = 0;
        walk_ = {0, 1, 0};
    }
    for (RunPlaces::Rounds r; walked_ <= k;) {
        if (!runs_->rounds_from(loop_at_, r)) return nullptr;
        loop_at_ = r.end;
        // With the rounds before the loop that are the same, such as the first one of a memory.
        // Not further back than the last stretch, since many equal loops in a row would then all be compared again for each.
        I64 first = r.first;
        while (first - r.size >= walk_.end && same(first, first + r.size, r.size) == r.size) first -= r.size;
        if (r.end - first < kRounds * r.size) continue;
        walk_ = {first, r.size, r.end};
        loop_first_ = r.first;
        ++walked_;
    }
    return &walk_;
}

void RepeatedRows::find() {
    // One pass that notes which gates there are, and where a layer begins if every row has a gate that is known.
    std::vector<Layer> layer;
    U64 gates = 0;
    I64 large = 0;
    bool before = false;
    constexpr I64 kBlock = 16;
    for (I64 begin = 0; begin < a_.rows; begin += kBlock) {
        const I64 end = std::min(a_.rows, begin + kBlock);
        U64 here = 0;
        for (I64 r = begin; r < end; ++r) {
            here |= U64{1} << (a_.list.gate(r) & 63);
            large |= a_.list.gate(r);
        }
        gates |= here;
        if (!(here & kMeasures)) before = false;
        if (!(here & kMeasures) || (before && !(here & ~kMeasures))) continue;
        for (I64 r = begin; r < end; ++r) {
            const bool now = measures(a_.list.gate(r));
            if (now && !before) layer.push_back({r, 0});
            before = now;
        }
    }
    if (large & ~I64{63}) gates = ~U64{0};
    U64 all_known = 0;
    for (I64 g = 0; g < 64; ++g) all_known |= U64{known(g)} << g;
    const bool feedback = gates >> 33 & 1;
    scalars_ = feedback || (gates >> 22 & 1);
    if (static_cast<I64>(layer.size()) < kRounds) return;
    I64 places = a_.rows;
    if (gates & ~all_known) {
        rows_.reserve(static_cast<std::size_t>(a_.rows));
        layer.clear();
        before = false;
        for (I64 r = 0; r < a_.rows; ++r) {
            const I64 g = a_.list.gate(r);
            if (!known(g)) continue;
            if (measures(g) && !before) layer.push_back({static_cast<I64>(rows_.size()), 0});
            before = measures(g);
            rows_.push_back(r);
        }
        places = static_cast<I64>(rows_.size());
    }
    for (Layer& l : layer) l.key = key(l.place);
    if (feedback) {
        I64 measured = 0;
        for (I64 i = 0; i < places; ++i) {
            const I64 r = row(i), g = a_.list.gate(r);
            measured_.push_back(measured);
            if (g == 14 || g == 15) measured += a_.list.end(r) - start(r);
        }
    }

    const I64 count = static_cast<I64>(layer.size());
    if (count < kRounds) return;
    // The next layer with the same key, or `count`.  Keys that share a slot only cut a list short.
    std::size_t slots = 16;
    while (slots < 2 * layer.size()) slots *= 2;
    std::vector<I64> latest(slots, count), next(layer.size(), count);
    for (I64 k = count - 1; k >= 0; --k) {
        const U64 key = layer[static_cast<std::size_t>(k)].key;
        I64& slot = latest[static_cast<std::size_t>(key >> 20) & (slots - 1)];
        if (slot < count && layer[static_cast<std::size_t>(slot)].key == key) next[static_cast<std::size_t>(k)] = slot;
        slot = k;
    }
    const auto place = [&](I64 k) { return layer[static_cast<std::size_t>(k)].place; };
    I64 floor = 0, steps = 16 * count;
    for (I64 k = 0; k < count && steps > 0; ++k) {
        I64 other = k;
        for (int tries = 0; tries < kDistances; ++tries) {
            other = next[static_cast<std::size_t>(other)];
            if (other == count) break;
            const I64 period = place(other) - place(k);
            I64 last = k, rounds = 1;
            for (I64 at = other; at < count; at = next[static_cast<std::size_t>(at)], --steps) {
                if (place(at) < place(last) + period) continue;
                if (place(at) > place(last) + period) break;
                last = at;
                ++rounds;
            }
            if (rounds < kRounds) continue;
            I64 first = place(k);
            while (first > floor && place(k) - first < period && equal(first - 1 + period, first - 1)) --first;
            floor = place(last) + 1;
            stretches_.push_back({first, period, std::min(places, place(last) + period)});
            k = last;
            break;
        }
    }
}

bool RepeatedRows::equal(I64 i, I64 j) const {
    if (runs_) {        // every run is a place
        const CoreRun &a = list_ ? list_[i] : runs_->run(i), &b = list_ ? list_[j] : runs_->run(j);
        if (a.gate != b.gate || a.count != b.count || a.kind != b.kind) return false;
        const auto words = static_cast<std::size_t>(has_target(a.gate) ? 2 * a.count : a.count);
        return a.at == b.at || std::memcmp(a.at, b.at, words * sizeof *a.at) == 0;
    }
    const I64 a = row(i), b = row(j), from_a = start(a), from_b = start(b), size = a_.list.end(a) - from_a;
    const I64 g = a_.list.gate(a);
    if (g != a_.list.gate(b) || size != a_.list.end(b) - from_b) return false;
    if (size <= 0) return true;
    if (!same_operands(a_.qudits, from_a, from_b, size)) return false;
    if (has_target(g)) return same_operands(a_.targets, from_a, from_b, size);
    if (g == 22 || g == 33)
        if (a_.first[a] != a_.first[b] || a_.second[a] != a_.second[b]) return false;
    if (g == 33) {
        const I64 moved = measured_[static_cast<std::size_t>(i)] - measured_[static_cast<std::size_t>(j)];
        for (I64 k = 0; k < size; ++k)
            if (a_.targets.at(from_a + k) - a_.targets.at(from_b + k) != moved) return false;
    }
    return true;
}

// Whether equal() holds at all places from .. to, by whole arrays.  false says nothing.
bool RepeatedRows::all_equal(I64 from, I64 to, I64 shift) const {
    if (runs_ || from >= to || !measured_.empty()) return false;
    const I64 a = row(from), count = row(to - 1) + 1 - a, b = row(from - shift);
    if (row(to - 1 - shift) + 1 - b != count) return false;
    const auto alike = [](const I64* x, const I64* y, I64 size) {
        return std::memcmp(x, y, static_cast<std::size_t>(size) * sizeof(I64)) == 0;
    };
    if (scalars_ && !(alike(a_.first + a, a_.first + b, count) && alike(a_.second + a, a_.second + b, count)))
        return false;
    const I64 i = start(a), j = start(b), size = a_.list.end(a + count - 1) - i;
    I64 other = 0;
    for (I64 k = 0; k < count; ++k)
        other |= ((a_.list.end(a + k) - a_.list.end(b + k)) ^ (i - j)) | (a_.list.gate(a + k) ^ a_.list.gate(b + k));
    return other == 0 && same_operands(a_.qudits, i, j, size) && same_operands(a_.targets, i, j, size);
}

I64 RepeatedRows::same(I64 from, I64 to, I64 shift) const {
    if (all_equal(from, to, shift)) return to - from;
    I64 i = from;
    while (i < to) {
        // The rounds of a loop are the same.
        if (loops_ && i - shift >= loop_first_ && to <= walk_.end && shift % walk_.period == 0) return to - from;
        if (!equal(i, i - shift)) break;
        ++i;
    }
    return i - from;
}

I64 RepeatedRows::lookback(I64 from, I64 to) const {
    I64 most = 0;
    if (measured_.empty()) return most;
    for (I64 i = from; i < to; ++i) {
        const I64 r = row(i);
        if (a_.list.gate(r) != 33) continue;
        for (I64 k = start(r); k < a_.list.end(r); ++k)
            most = std::max(most, measured_[static_cast<std::size_t>(i)] - a_.targets.at(k));
    }
    return most;
}

}  // namespace sdim_native
