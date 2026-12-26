// column_shot at an odd prime q.
//
// With D(x, z) = w^(xz/2) X^x Z^z, the product of two commuting strings adds their exponents and their phases, and
// the product of X_a and Z_a adds a known constant besides. All products in a shot are of these two kinds. So the
// z half of a string is never read, and it is not kept: a string is n entries mod q and a phase mod q, and
// everything below is linear. A collapse of Z_a with x_p != 0 and outcome s subtracts from every other string R the
// multiple x_p(R) / x_p(Z_a) of Z_a w^-s, and leaves X_a with x_p = 1.
//
// H negates one string, which costs O(1): neg_ says which strings stand for their negative.
#include "column_shot.hpp"
#include "signal_watch.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <new>

namespace sdim_native {

namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U16 = std::uint16_t;

#if defined(_MSC_VER) && !defined(__clang__)
#define SDIM_INLINE __forceinline
#define SDIM_RESTRICT __restrict
#else
#define SDIM_INLINE inline __attribute__((always_inline))
#define SDIM_RESTRICT __restrict__
#endif

// d += c s mod q on `count` words, for entries in [0, q) in words of B bits and q < 2^(B-1). c s mod q is
// s c - floor(s w / 2^B) q or that minus q, with w = floor(c 2^B / q) (Shoup).
template <class Word, class Wide>
SDIM_INLINE void add_multiple(Word* SDIM_RESTRICT d, const Word* SDIM_RESTRICT s, I64 count, Word c, Word w, Word q) {
    constexpr int bits = 8 * static_cast<int>(sizeof(Word));
    for (I64 k = 0; k < count; ++k) {
        const Word high = static_cast<Word>((static_cast<Wide>(s[k]) * w) >> bits);
        Word t = static_cast<Word>(static_cast<Word>(s[k] * static_cast<Wide>(c)) - static_cast<Word>(high * static_cast<Wide>(q)));
        t = std::min(t, static_cast<Word>(t - q));
        t = static_cast<Word>(t + d[k]);
        d[k] = std::min(t, static_cast<Word>(t - q));
    }
}
template <class Word>
SDIM_INLINE void add_words(Word* SDIM_RESTRICT d, const Word* SDIM_RESTRICT s, I64 count, Word q) {
    for (I64 k = 0; k < count; ++k) {
        const Word t = static_cast<Word>(d[k] + s[k]);
        d[k] = std::min(t, static_cast<Word>(t - q));
    }
}
template <class Word>
SDIM_INLINE void subtract_words(Word* SDIM_RESTRICT d, const Word* SDIM_RESTRICT s, I64 count, Word q) {
    for (I64 k = 0; k < count; ++k) {
        const Word t = static_cast<Word>(d[k] - s[k]);
        d[k] = std::min(t, static_cast<Word>(t + q));
    }
}
// d += s mod 3 for 64 entries per word. Blocks of 8 words hold the bits of value 1 and then the bits of value 2.
SDIM_INLINE void add_trits(U64* SDIM_RESTRICT d, const U64* SDIM_RESTRICT s, I64 blocks, bool negative) {
    for (I64 b = 0; b < blocks; ++b, d += 16, s += 16) {
        const U64 *one = negative ? s + 8 : s, *two = negative ? s : s + 8;
        for (int k = 0; k < 8; ++k) {
            const U64 a = d[k], e = d[k + 8], f = one[k], g = two[k];
            // The sum is 0, 1 or 2: 1 where exactly one side is 1 and the other 0, or both are 2, and so on.
            const U64 na = ~(a | e), nf = ~(f | g);
            d[k] = (a & nf) | (na & f) | (e & g);
            d[k + 8] = (e & nf) | (na & g) | (a & f);
        }
    }
}

// The kernels for one instruction set.
#define SDIM_RESIDUE_KERNELS(NAME, TARGET)                                                                          \
    struct NAME {                                                                                                   \
        TARGET static void multiple(U16* d, const U16* s, I64 n, U16 c, U16 w, U16 q) { add_multiple<U16, U32>(d, s, n, c, w, q); } \
        TARGET static void multiple(U32* d, const U32* s, I64 n, U32 c, U32 w, U32 q) { add_multiple<U32, U64>(d, s, n, c, w, q); } \
        TARGET static void add(U16* d, const U16* s, I64 n, U16 q) { add_words(d, s, n, q); }                        \
        TARGET static void add(U32* d, const U32* s, I64 n, U32 q) { add_words(d, s, n, q); }                        \
        TARGET static void subtract(U16* d, const U16* s, I64 n, U16 q) { subtract_words(d, s, n, q); }              \
        TARGET static void subtract(U32* d, const U32* s, I64 n, U32 q) { subtract_words(d, s, n, q); }              \
        TARGET static void trits(U64* d, const U64* s, I64 n, bool negative) { add_trits(d, s, n, negative); }       \
    };
SDIM_RESIDUE_KERNELS(Base, )
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define SDIM_RESIDUE_X86 1
SDIM_RESIDUE_KERNELS(Avx2, __attribute__((target("avx2"))))
SDIM_RESIDUE_KERNELS(Avx512, __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,prefer-vector-width=512"))))
#endif

// Entries mod q in words of one kind, in blocks of 64 bytes.
template <class Word_, class Wide, class K>
struct Entries {
    using Word = Word_;
    static constexpr I64 kEntries = 64 / sizeof(Word), kWords = kEntries;   // per block
    Word q;
    explicit Entries(I64 q_) : q(static_cast<Word>(q_)) {}
    static U32 get(const Word* v, I64 p) { return v[p]; }
    static void set(Word* v, I64 p, U32 value) { v[p] = static_cast<Word>(value); }
    // An entry of a block that is not zero, or -1.
    static I64 find(const Word* v) {
        U64 w[8];
        std::memcpy(w, v, 64);
        for (int k = 0; k < 8; ++k)
            if (w[k])
                for (I64 p = k * kEntries / 8;; ++p)
                    if (v[p]) return p;
        return -1;
    }
    void add(Word* d, const Word* s, I64 blocks, U32 c) const {
        if (c == 1) K::add(d, s, blocks * kEntries, q);
        else if (c == static_cast<U32>(q) - 1) K::subtract(d, s, blocks * kEntries, q);
        else K::multiple(d, s, blocks * kEntries, static_cast<Word>(c), static_cast<Word>((static_cast<Wide>(c) << (8 * sizeof(Word))) / q), q);
    }
};
// Entries mod 3, two bits each.
template <class K>
struct Trits {
    using Word = U64;
    static constexpr I64 kEntries = 512, kWords = 16;
    explicit Trits(I64) {}
    static U32 get(const U64* v, I64 p) {
        const U64* b = v + (p >> 9) * 16 + ((p >> 6) & 7);
        return static_cast<U32>((b[0] >> (p & 63)) & 1) + 2 * static_cast<U32>((b[8] >> (p & 63)) & 1);
    }
    static void set(U64* v, I64 p, U32 value) {
        U64 *b = v + (p >> 9) * 16 + ((p >> 6) & 7), bit = U64{1} << (p & 63);
        b[0] = (b[0] & ~bit) | (value == 1 ? bit : 0);
        b[8] = (b[8] & ~bit) | (value == 2 ? bit : 0);
    }
    static I64 find(const U64* v) {
        for (int k = 0; k < 8; ++k)
            if (const U64 w = v[k] | v[k + 8]) return 64 * k + std::countr_zero(w);
        return -1;
    }
    void add(U64* d, const U64* s, I64 blocks, U32 c) const { K::trits(d, s, blocks, c == 2); }
};

// Zeroed bytes at a multiple of 64.
class Block {
public:
    explicit Block(std::size_t bytes) : raw_(std::calloc(bytes + 64, 1)) {
        if (!raw_) throw std::bad_alloc();
        data_ = reinterpret_cast<void*>((reinterpret_cast<std::uintptr_t>(raw_) + 63) & ~std::uintptr_t{63});
    }
    ~Block() { std::free(raw_); }
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;
    void* data() const { return data_; }

private:
    void *raw_, *data_;
};

constexpr int kBatch = 16;

template <class F>
class Residues {
    using Word = typename F::Word;

public:
    Residues(I64 n, I64 q, PhaseLog* log)
        : log_(log), f_(q), n_(n), q_(static_cast<U64>(q)), half_((static_cast<U64>(q) + 1) / 2), blocks_((n + F::kEntries - 1) / F::kEntries),
          tile_((blocks_ + 63) / 64), stride_(blocks_ * F::kWords),
          memory_(static_cast<std::size_t>(2 * n * stride_) * sizeof(Word)),
          pending_(static_cast<std::size_t>(kBatch * stride_) * sizeof(Word)), mask_(2 * n), phase_(2 * n), neg_(2 * n),
          alive_(2 * n), seen_(2 * n), string_(2 * n) {
        for (I64 a = 0; a < n; ++a) {
            f_.set(x(static_cast<std::int32_t>(n + a)), a, 1);
            mask_[n + a] = tile_of(a);
            string_[2 * a] = static_cast<std::int32_t>(a);
            string_[2 * a + 1] = static_cast<std::int32_t>(n + a);
        }
    }
    std::int32_t& zs(I64 a) { return string_[2 * a]; }
    std::int32_t& xs(I64 a) { return string_[2 * a + 1]; }
    void set_alive(I64 a, unsigned bits) {
        alive_[zs(a)] = bits & 1;
        alive_[xs(a)] = (bits >> 1) & 1;
    }
    void negate(std::int32_t i) { neg_[i] ^= 1; }
    // After a reset, whose string has no phase whatever the outcome was.
    void log_reset(std::int32_t i) {
        if (log_) log_->clear(i);
    }
    // The phase of the operator that string i stands for, plus v.
    void shift(std::int32_t i, U64 v) { phase_[i] = (phase_[i] + (neg_[i] ? q_ - v : v)) % q_; }
    U64 half() const { return half_; }
    // The blocks of 64 bytes added so far.
    I64 work() const { return work_; }

    // Operator i times operator j or its inverse.
    void multiply(std::int32_t i, std::int32_t j, bool inverse) {
        if (seen_[i] != seen_[j]) {
            const int to = std::max(seen_[i], seen_[j]);
            catch_up(seen_[i] < to ? i : j, to);
        }
        const U32 c = (inverse != (neg_[i] != neg_[j])) ? static_cast<U32>(q_ - 1) : 1;
        add(i, x(j), mask_[j], c);
        if (log_) log_->multiply(i, j, c != 1);
        phase_[i] = (phase_[i] + (c == 1 ? phase_[j] : q_ - phase_[j])) % q_;
    }

    template <class Record>
    U64 measure(I64 a, bool keep_x, const ColumnDraw& draw, Record record) {
        const std::int32_t i = zs(a);
        catch_up(i, count_);
        const I64 p = pivot(i);
        if (p < 0) {
            const U64 value = neg_[i] ? (q_ - phase_[i]) % q_ : phase_[i];
            record(static_cast<I64>(value), true);
            if (log_) log_->read(i, neg_[i]);
            return value;
        }
        const U64 outcome = static_cast<U64>(draw.call(draw.self));
        record(static_cast<I64>(outcome), false);
        if (count_ == kBatch) flush();
        // The pending string is the one that a string R gets x_p(R) times: -1 at p, and the phase to match.
        const int j = count_++;
        const U64 target = neg_[i] ? (q_ - outcome) % q_ : outcome;
        const U64 scale = q_ - inverse(f_.get(x(i), p));
        Word* g = pending(j);
        std::fill_n(g, stride_, Word{0});
        pending_mask_[j] = mask_[i];
        add_to(g, x(i), mask_[i], static_cast<U32>(scale));
        pending_phase_[j] = (phase_[i] + q_ - target) % q_ * scale % q_;
        pivot_[j] = p;
        pivot_tiles_ |= tile_of(p);
        if (log_) log_->draw(i, neg_[i], j, static_cast<std::uint32_t>(scale));

        clear(i);
        phase_[i] = target;
        const std::int32_t h = xs(a);
        if (keep_x) {
            catch_up(h, count_);
            f_.set(x(h), p, neg_[h] ? static_cast<U32>(q_ - 1) : 1);
            mask_[h] |= tile_of(p);
        }
        seen_[i] = seen_[h] = static_cast<std::uint8_t>(count_);
        return outcome;
    }

private:
    Word* x(std::int32_t i) { return static_cast<Word*>(memory_.data()) + stride_ * i; }
    Word* pending(int j) { return static_cast<Word*>(pending_.data()) + stride_ * j; }
    U64 tile_of(I64 entry) const { return U64{1} << (entry / F::kEntries / tile_); }

    void add_to(Word* d, const Word* s, U64 tiles, U32 c) {
        if (blocks_ <= 2) {
            work_ += blocks_;
            f_.add(d, s, blocks_, c);
            return;
        }
        // Tiles that follow each other in one call.
        while (tiles) {
            const int first = std::countr_zero(tiles), run = std::countr_one(tiles >> first);
            const I64 at = first * tile_, count = std::min(run * tile_, blocks_ - at);
            work_ += count;
            f_.add(d + at * F::kWords, s + at * F::kWords, count, c);
            if (first + run >= 64) break;
            tiles &= ~U64{0} << (first + run);
        }
    }
    void add(std::int32_t i, const Word* s, U64 tiles, U32 c) {
        add_to(x(i), s, tiles, c);
        mask_[i] |= tiles;
    }
    void clear(std::int32_t i) {
        for (U64 m = mask_[i]; m; m &= m - 1) {
            const I64 at = std::countr_zero(m) * tile_, count = std::min(tile_, blocks_ - at);
            std::fill_n(x(i) + at * F::kWords, count * F::kWords, Word{0});
        }
        mask_[i] = 0;
    }
    // An entry of string i that is not zero, or -1: one in a tile that has a pivot already, where there is one.
    I64 pivot(std::int32_t i) {
        const Word* v = x(i);
        for (U64 m : {mask_[i] & pivot_tiles_, mask_[i] & ~pivot_tiles_})
            for (; m; m &= m - 1) {
                const I64 at = std::countr_zero(m) * tile_, end = std::min(at + tile_, blocks_);
                for (I64 b = at; b < end; ++b)
                    if (const I64 p = F::find(v + b * F::kWords); p >= 0) return b * F::kEntries + p;
            }
        mask_[i] = 0;
        return -1;
    }
    U64 inverse(U64 v) const {
        I64 a = static_cast<I64>(v), b = static_cast<I64>(q_), s = 1, t = 0;
        while (b) {
            const I64 k = a / b;
            a -= k * b, std::swap(a, b);
            s -= k * t, std::swap(s, t);
        }
        return static_cast<U64>(s < 0 ? s + static_cast<I64>(q_) : s);
    }
    // Applies the pending collapses [seen_[i], to) to string i.
    void catch_up(std::int32_t i, int to) {
        if (mask_[i] & pivot_tiles_) {
            if (log_ && seen_[i] < to) log_->begin_collapse(i, seen_[i], to);
            for (int j = seen_[i]; j < to; ++j) {
                const U32 c = f_.get(x(i), pivot_[j]);
                if (log_) log_->coefficient(c);
                if (c) {
                    add(i, pending(j), pending_mask_[j], c);
                    phase_[i] = (phase_[i] + c * pending_phase_[j]) % q_;
                }
            }
        }
        if (seen_[i] < to) seen_[i] = static_cast<std::uint8_t>(to);
    }
    void flush() {
        for (std::int32_t i = 0; i < 2 * n_; ++i) {
#if defined(__GNUC__) || defined(__clang__)
            if (i + 4 < 2 * n_ && alive_[i + 4]) __builtin_prefetch(x(i + 4) + pivot_[0] / F::kEntries * F::kWords, 1);
#endif
            if (alive_[i]) catch_up(i, count_);
            seen_[i] = 0;
        }
        count_ = 0;
        pivot_tiles_ = 0;
    }

    PhaseLog* log_;     // or null
    F f_;
    I64 n_;
    U64 q_, half_;
    I64 blocks_, tile_, stride_;        // blocks of a string and of a tile of a mask, words of a string
    Block memory_, pending_;
    std::vector<U64> mask_, phase_;
    std::vector<std::uint8_t> neg_, alive_, seen_;
    std::vector<std::int32_t> string_;
    U64 pending_mask_[kBatch] = {}, pending_phase_[kBatch] = {}, pivot_tiles_ = 0;
    I64 pivot_[kBatch] = {};
    int count_ = 0;
    I64 work_ = 0;
};

template <class F>
I64 run(const FlatOps& ops, const std::uint8_t* live, const ColumnDraw& draw, std::vector<I64>& values,
         std::vector<std::uint8_t>& deterministic, PhaseLog* log) {
    Residues<F> t(ops.n, ops.d, log);
    const U64 q = static_cast<U64>(ops.d);
    for (I64 a = 0; a < ops.n; ++a) t.set_alive(a, live[ops.count + a]);
    const auto record = [&](I64 value, bool fixed) {
        values.push_back(value);
        deterministic.push_back(fixed);
    };
    const auto h = [&](I64 a, bool inverse) {
        std::swap(t.zs(a), t.xs(a));
        t.negate(inverse ? t.zs(a) : t.xs(a));
    };
    SignalWatch watch;
    for (const OpBlock& block : ops.blocks) {
        for (I64 i = block.start; i < block.end; ++i) {
            watch.look(20 + ops.n / 8);
            const I64 a = ops.qudits[i];
            const unsigned after = live[i];
            switch (block.op) {
                case Op::pauli:
                    if (block.a) t.shift(t.zs(a), static_cast<U64>(block.a));
                    if (block.b) t.shift(t.xs(a), q - static_cast<U64>(block.b));
                    continue;
                case Op::h: case Op::h_inv: h(a, block.op == Op::h_inv); continue;
                case Op::p: case Op::p_inv:
                    if (after & 2) {
                        t.multiply(t.xs(a), t.zs(a), block.op == Op::p);
                        t.shift(t.xs(a), block.op == Op::p ? t.half() : q - t.half());
                    }
                    break;
                case Op::cnot: case Op::cnot_inv: {
                    const I64 b = ops.targets[i];
                    if (after & 4) t.multiply(t.zs(b), t.zs(a), block.op == Op::cnot_inv);
                    if (after & 2) t.multiply(t.xs(a), t.xs(b), block.op == Op::cnot);
                    t.set_alive(b, after >> 2);
                    break;
                }
                case Op::cz: case Op::cz_inv: {
                    const I64 b = ops.targets[i];
                    if (after & 2) t.multiply(t.xs(a), t.zs(b), block.op == Op::cz);
                    if (after & 8) t.multiply(t.xs(b), t.zs(a), block.op == Op::cz);
                    t.set_alive(b, after >> 2);
                    break;
                }
                case Op::swap: {
                    const I64 b = ops.targets[i];
                    std::swap(t.zs(a), t.zs(b));
                    std::swap(t.xs(a), t.xs(b));
                    continue;
                }
                case Op::measure: t.measure(a, after & 2, draw, record); break;
                case Op::reset:
                    if (const U64 v = t.measure(a, after & 2, draw, record)) t.shift(t.zs(a), q - v);
                    t.log_reset(t.zs(a));
                    break;
                case Op::measure_x:
                    h(a, true);
                    t.measure(a, after & 1, draw, record);
                    h(a, false);
                    break;
            }
            t.set_alive(a, after);
        }
    }
    return t.work();
}

template <class K>
I64 run_with(const FlatOps& ops, const std::uint8_t* live, const ColumnDraw& draw, std::vector<I64>& values,
              std::vector<std::uint8_t>& deterministic, PhaseLog* log) {
    if (ops.d == 3) return run<Trits<K>>(ops, live, draw, values, deterministic, log);
    if (ops.d < (1 << 15)) return run<Entries<U16, U32, K>>(ops, live, draw, values, deterministic, log);
    return run<Entries<U32, U64, K>>(ops, live, draw, values, deterministic, log);
}

}  // namespace

I64 residue_shot(const FlatOps& ops, const std::uint8_t* live, Isa isa, ColumnDraw draw, std::vector<I64>& values,
                 std::vector<std::uint8_t>& deterministic, PhaseLog* log) {
#ifdef SDIM_RESIDUE_X86
    if (isa == Isa::avx512) return run_with<Avx512>(ops, live, draw, values, deterministic, log);
    if (isa == Isa::avx2) return run_with<Avx2>(ops, live, draw, values, deterministic, log);
#endif
    (void)isa;
    return run_with<Base>(ops, live, draw, values, deterministic, log);
}

}  // namespace sdim_native
