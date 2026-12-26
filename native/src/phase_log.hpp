// What a run of residue_shot.cpp does to the phases of its strings, so that they can run again without the strings.
//
// A shot of the same circuit whose random outcomes are others has the same strings and pivots. Only the phases differ, by a
// linear function of what the outcomes differ by. So the log has the products of strings, the coefficients with which the
// pending strings enter the others, and the measurements. A replay starts from phases of 0 and gives the differences.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sdim_native {

class PhaseLog {
public:
    enum Kind : std::uint32_t { product, inverse_product, collapse, fixed, random, reset };

    // At odd q below 2^31. A log of more than `most_bytes` stops and is of no use.
    PhaseLog(std::int64_t q, std::size_t strings, std::size_t most_bytes)
        : q_(static_cast<std::uint64_t>(q)), strings_(strings), most_(most_bytes) {}

    bool full() const { return full_; }
    std::size_t bytes() const { return events_.size() * 4 + small_.size() + middle_.size() * 2 + large_.size() * 4; }
    std::int64_t records() const { return records_; }
    std::int64_t dimension() const { return static_cast<std::int64_t>(q_); }

    // String i times string j or its inverse.
    void multiply(std::int32_t i, std::int32_t j, bool inverse) { add(inverse ? inverse_product : product, i, static_cast<std::uint32_t>(j)); }
    // Pending strings from .. to - 1 enter string i, coefficient(j) times. Coefficients are asked for in order.
    void begin_collapse(std::int32_t i, int from, int to) { add(collapse, i, static_cast<std::uint32_t>(from << 8 | to)); }
    void coefficient(std::uint32_t c) {
        if (full_) return;
        if (q_ < 256) small_.push_back(static_cast<std::uint8_t>(c));
        else if (q_ < 65536) middle_.push_back(static_cast<std::uint16_t>(c));
        else large_.push_back(c);
    }
    // A record from string i, or from its inverse. A random one makes string i times `scale` pending string j.
    void read(std::int32_t i, bool negative) { ++records_, add(fixed, i, negative); }
    void draw(std::int32_t i, bool negative, int j, std::uint32_t scale) {
        ++records_;
        add(random, i, static_cast<std::uint32_t>(j << 1 | negative));
        if (!full_) events_.push_back(scale);
    }
    // String i has phase 0 again.
    void clear(std::int32_t i) { add(reset, i, 0); }

    // row[k] is record k of any shot whose noise is that of the wanted one, and next() gives the wanted values of the random
    // records in order. Turns the row into the wanted one.
    template <class Next>
    void replay(std::int64_t* row, Next&& next) const {
        if (q_ < 256) run(row, next, small_.data());
        else if (q_ < 65536) run(row, next, middle_.data());
        else run(row, next, large_.data());
    }

private:
    void add(Kind kind, std::int32_t i, std::uint32_t with) {
        if (full_) return;
        events_.push_back(static_cast<std::uint32_t>(i) << 3 | kind);
        events_.push_back(with);
        if (bytes() > most_) {
            full_ = true;
            for (auto* v : {&events_, &large_}) std::vector<std::uint32_t>().swap(*v);
            std::vector<std::uint8_t>().swap(small_);
            std::vector<std::uint16_t>().swap(middle_);
        }
    }

    template <class C, class Next>
    void run(std::int64_t* row, Next& next, const C* coefs) const {
        using U64 = std::uint64_t;
        const U64 q = q_;
        std::vector<U64> phase(strings_, 0);
        U64 pending[256] = {};
        // So many products of two numbers below q, and a phase, fit in 64 bits.
        const int together = q <= 65536 ? 256 : 3;
        for (std::size_t at = 0; at < events_.size(); at += 2) {
            const std::uint32_t head = events_[at], with = events_[at + 1];
            U64& p = phase[head >> 3];
            switch (static_cast<Kind>(head & 7)) {
                case product: p += phase[with]; if (p >= q) p -= q; break;
                case inverse_product: p += q - phase[with]; if (p >= q) p -= q; break;
                case collapse: {
                    U64 sum = p;
                    int some = 0;
                    for (std::uint32_t j = with >> 8; j < (with & 255); ++j) {
                        sum += U64{*coefs++} * pending[j];
                        if (++some == together) sum %= q, some = 0;
                    }
                    p = sum % q;
                    break;
                }
                case fixed: {
                    const U64 v = static_cast<U64>(*row) + (with && p ? q - p : p);
                    *row++ = static_cast<std::int64_t>(v >= q ? v - q : v);
                    break;
                }
                case random: {
                    const std::int64_t wanted = next(), less = wanted - *row;
                    *row++ = wanted;
                    U64 target = static_cast<U64>(less < 0 ? less + static_cast<std::int64_t>(q) : less);
                    if ((with & 1) && target) target = q - target;
                    const U64 difference = p >= target ? p - target : p + q - target;
                    pending[with >> 1] = difference * events_[at + 2] % q;
                    p = target;
                    ++at;
                    break;
                }
                case reset: p = 0; break;
            }
        }
    }

    std::uint64_t q_;
    std::size_t strings_, most_;
    std::int64_t records_ = 0;
    bool full_ = false;
    std::vector<std::uint32_t> events_, large_;
    std::vector<std::uint8_t> small_;
    std::vector<std::uint16_t> middle_;
};

}  // namespace sdim_native
