// The records of a long shot with equal rounds kept once (folded_records.hpp).
#include "folded_records.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace sdim_native {

using I64 = std::int64_t;
using U8 = std::uint8_t;
using U32 = std::uint32_t;

namespace {

constexpr I64 kLongLoop = 4096;     // the records of all rounds of a loop that has blocks of its own
constexpr I64 kBlock = 256;         // the fewest records in a block of several rounds

template <class F>
auto with_type(std::size_t width, F&& f) {
    if (width == 1) return f(U8{});
    if (width == 2) return f(std::uint16_t{});
    return f(U32{});
}

}  // namespace

FoldedRecords::FoldedRecords(const RunPlaces& places, U32 q)
    : flag_(q <= 128 ? 0x80u : q <= 32768 ? 0x8000u : 0x80000000u), width_(q <= 128 ? 1 : q <= 32768 ? 2 : 4) {
    // A state often comes back after two rounds, or after q rounds that each add the same. At large q a loop is mostly shorter than that.
    const I64 back = q > 16 ? 2 : q % 2 ? 2 * I64{q} : I64{q};
    std::size_t kinds = 0;
    for (const RunPlaces::Loop& loop : places.loops()) {
        Layout made{loop.rounds, loop.records, 1, {}, {}, kinds};
        I64 from = 0;
        for (const std::int32_t l : loop.inside) {
            const RunPlaces::Loop& inner = places.loops()[static_cast<std::size_t>(l)];
            if (inner.rounds * inner.records < kLongLoop) continue;
            made.inside.push_back(l);
            made.parts.push_back(inner.record - from);
            from = inner.record + inner.rounds * inner.records;
        }
        made.parts.push_back(loop.records - from);
        if (made.inside.empty() && loop.records) made.group = std::min(loop.rounds, back * ((kBlock + back * loop.records - 1) / (back * loop.records)));
        kinds += made.parts.size();
        layouts_.push_back(std::move(made));
    }
    latest_.resize(kinds);
    open_.push_back({0, 0, 0});
    next_block();
}

// Sets the size and kind of the block that comes next, with size 0 after the last one.
void FoldedRecords::next_block() {
    filled_ = block_size_ = 0;
    while (!open_.empty() && block_size_ == 0) {
        Open& top = open_.back();
        const Layout& loop = layouts_[static_cast<std::size_t>(top.loop)];
        if (loop.inside.empty()) {
            const I64 rounds = loop.records ? std::min(loop.group, loop.rounds - top.round) : 0;
            if (rounds == 0) {
                open_.pop_back();
                continue;
            }
            top.round += rounds;
            kind_ = loop.id;
            block_size_ = rounds * loop.records;
            continue;
        }
        // The steps of a round are a part, a loop, a part, and so on.
        if (top.step == 2 * loop.inside.size() + 1) {
            top.step = 0;
            if (++top.round == loop.rounds) {
                open_.pop_back();
                continue;
            }
        }
        const std::size_t step = top.step++;
        if (step & 1) {
            open_.push_back({loop.inside[step >> 1], 0, 0});
        } else {
            kind_ = loop.id + (step >> 1);
            block_size_ = loop.parts[step >> 1];
        }
    }
    if (block_size_ > room_) {
        block_.reset(new U8[static_cast<std::size_t>(block_size_) * width_]);
        room_ = block_size_;
    }
}

I64 FoldedRecords::equal_blocks() const {
    if (open_.empty()) return 0;
    const Open& top = open_.back();
    const Layout& loop = layouts_[static_cast<std::size_t>(top.loop)];
    return loop.inside.empty() && top.round && block_size_ == loop.group * loop.records ? (loop.rounds - top.round) / loop.group : 0;
}

U32 FoldedRecords::symbol(const U8* at, I64 k) const {
    return with_type(width_, [&](auto zero) -> U32 {
        std::memcpy(&zero, at + static_cast<std::size_t>(k) * sizeof zero, sizeof zero);
        return zero;
    });
}

template <class T>
void FoldedRecords::put(const U32* values, I64 count) {
    T* const to = reinterpret_cast<T*>(block_.get()) + filled_;
    for (I64 k = 0; k < count; ++k) to[k] = static_cast<T>(values[k]);
}

// Notes the records of the block that differ from those at `from`. -1, with nothing noted, for more than `most`.
template <class T>
I64 FoldedRecords::changed(const U8* from, I64 most) {
    const T *const a = reinterpret_cast<const T*>(block_.get()), *const b = reinterpret_cast<const T*>(from);
    constexpr I64 kStep = 64;
    I64 found = 0;
    for (I64 begin = 0; begin < block_size_; begin += kStep) {
        const I64 end = std::min(block_size_, begin + kStep);
        if (std::memcmp(a + begin, b + begin, static_cast<std::size_t>(end - begin) * sizeof(T)) == 0) continue;
        for (I64 k = begin; k < end; ++k)
            if (a[k] != b[k]) {
                changes_.push_back({size_ - block_size_ + k, a[k]});
                ++found;
            }
        if (found > most) {
            changes_.resize(changes_.size() - static_cast<std::size_t>(found));
            return -1;
        }
    }
    return found;
}

// Ends the block. With `whole` the piece that it becomes has no changes, so that it can go on for more blocks.
void FoldedRecords::seal(bool whole) {
    const Layout& loop = *std::prev(std::upper_bound(layouts_.begin(), layouts_.end(), kind_, [](std::size_t k, const Layout& l) { return k < l.id; }));
    const I64 period = loop.inside.empty() ? loop.group * loop.records : block_size_;
    const I64 most = whole ? 0 : block_size_ * static_cast<I64>(width_) / (2 * static_cast<I64>(sizeof(Change)));
    const U8* at = latest_[kind_];
    if (!at || with_type(width_, [&](auto zero) { return changed<decltype(zero)>(at, most); }) < 0) {
        // The memory may have been made for a larger block.
        if (room_ > block_size_) {
            kept_.emplace_back(new U8[static_cast<std::size_t>(block_size_) * width_]);
            std::memcpy(kept_.back().get(), block_.get(), static_cast<std::size_t>(block_size_) * width_);
        } else {
            kept_.push_back(std::move(block_));
            room_ = 0;
        }
        at = kept_.back().get();
        if (block_size_ == period) latest_[kind_] = at;     // not the last rounds of a loop, which are fewer
        bytes_ += static_cast<std::size_t>(block_size_) * width_;
    }
    const I64 first = size_ - block_size_;
    if (!pieces_.empty() && pieces_.back().at == at && pieces_.back().period == period && (first - pieces_.back().first) % period == 0) pieces_.back().end = size_;
    else pieces_.push_back({first, size_, period, at});
}

void FoldedRecords::take(const U32* values, I64 count, const I64* random, I64 randoms) {
    const I64* const stop = random + randoms;
    randoms_ += randoms;
    while (count > 0) {
        const I64 part = std::min(count, block_size_ - filled_);
        if (part <= 0) throw std::logic_error("a shot has more records than its circuit");
        with_type(width_, [&](auto zero) { put<decltype(zero)>(values, part); });
        for (; random != stop && *random < size_ + part; ++random) {
            const auto at = static_cast<std::size_t>(filled_ + *random - size_);
            // The flag is the highest bit of a symbol.
            with_type(width_, [&](auto zero) {
                auto* const to = reinterpret_cast<decltype(zero)*>(block_.get()) + at;
                *to = static_cast<decltype(zero)>(*to | flag_);
            });
        }
        filled_ += part;
        size_ += part;
        values += part;
        count -= part;
        if (filled_ == block_size_) {
            seal(false);
            next_block();
        }
    }
}

void FoldedRecords::repeat(const U32* values, I64 count, I64 times) {
    if (count == 0) return;
    I64 left = count * times, at = 0;
    while (left > 0) {
        const bool own = filled_ == 0;          // whether all of the block comes from here
        while (left > 0 && filled_ < block_size_) {
            const I64 part = std::min({left, block_size_ - filled_, count - at});
            with_type(width_, [&](auto zero) { put<decltype(zero)>(values + at, part); });
            at = (at + part) % count;
            filled_ += part;
            size_ += part;
            left -= part;
        }
        if (filled_ < block_size_) return;
        if (block_size_ == 0) throw std::logic_error("a shot has more records than its circuit");
        const I64 more = own && block_size_ % count == 0 ? std::min(equal_blocks(), left / block_size_) : 0;
        seal(more > 0);
        if (more) {
            size_ += more * block_size_;
            left -= more * block_size_;
            pieces_.back().end = size_;
            Open& top = open_.back();
            top.round += more * layouts_[static_cast<std::size_t>(top.loop)].group;
        }
        next_block();
    }
}

U32 FoldedRecords::value(I64 record) const {
    if (record >= size_ - filled_) return symbol(block_.get(), record - (size_ - filled_)) & ~flag_;
    const auto change = std::lower_bound(changes_.begin(), changes_.end(), record, [](const Change& c, I64 r) { return c.record < r; });
    if (change != changes_.end() && change->record == record) return change->symbol & ~flag_;
    const Piece& piece = *std::upper_bound(pieces_.begin(), pieces_.end(), record, [](I64 r, const Piece& p) { return r < p.end; });
    return symbol(piece.at, (record - piece.first) % piece.period) & ~flag_;
}

void FoldedRecords::write(I64* out) const {
    if (block_size_) throw std::logic_error("a shot has fewer records than its circuit");
    for (const Piece& piece : pieces_) {
        const I64 size = piece.end - piece.first, once = std::min(size, piece.period);
        I64* const to = out + piece.first;
        with_type(width_, [&](auto zero) {
            const auto* const from = reinterpret_cast<const decltype(zero)*>(piece.at);
            const U32 mask = ~flag_;
            for (I64 k = 0; k < once; ++k) to[k] = from[k] & mask;
        });
        for (I64 k = once; k < size; k += once) std::memcpy(to + k, to, static_cast<std::size_t>(std::min(once, size - k)) * sizeof *to);
    }
    for (const Change& change : changes_) out[change.record] = change.symbol & ~flag_;
}

bool FoldedRecords::Reader::next(U32& value, bool& random) {
    if (piece_ == of_.pieces_.size()) return false;
    const Piece& piece = of_.pieces_[piece_];
    U32 symbol;
    if (change_ < of_.changes_.size() && of_.changes_[change_].record == at_) symbol = of_.changes_[change_++].symbol;
    else symbol = of_.symbol(piece.at, (at_ - piece.first) % piece.period);
    if (++at_ == piece.end) ++piece_;
    value = symbol & ~of_.flag_;
    random = symbol & of_.flag_;
    return true;
}

}  // namespace sdim_native
