// See column_shot.hpp.
//
// The phase of a string is kept with the string, and not with the generators, so that a deterministic outcome
// is a read, and collapses in a row share one pass over the strings. Both ideas are those of Nasrallah and
// Kholodov (arXiv 2612.28715). The strings are never transposed.
//
// A string is i^r X^x Z^z over the n input qudits. Where the string Z_a of a measured qudit a has an x bit p, the
// outcome s is random, and the state after it is that of a Clifford V in front of U with V^-1 Z_a V = (-1)^s Z_p.
// It takes any other string R that commutes with Z_a as follows: with x_p = 0 it clears z_p, and with x_p = 1 it
// multiplies R by g = (-1)^s Z_a, clears x_p and sets z_p. The string X_a is the only one that does not commute,
// and ends with x_p = 1. This map respects products. So two strings that lack the same collapses can be
// multiplied as they are, and collapses can wait: `pending_` holds up to 64 of them, and seen_ says how many of
// those a string has had. For a string that lacks some, with b its x bits at their pivots, the g_j that multiply
// it are the bits of c = T b, for a triangular T over GF(2), and its z bits at the pivots become W c.
//
// The products of a batch are made without the writes at the pivots between them. A phase then goes wrong only
// where some g_l has an x bit at the pivot of an earlier g_m, which needs a gate between the two measurements.
// With d_m the difference between the z bit that collapse m writes at its pivot and the one that the products
// alone leave there, the sign that is missing is the parity of c_l d_m x(g_l, p_m) over all m < l.
#include "column_shot.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <cstdlib>
#include <new>

#if defined(_MSC_VER) && !defined(__clang__)
#define SDIM_INLINE __forceinline
#else
#define SDIM_INLINE inline __attribute__((always_inline))
#endif

namespace sdim_native {

namespace {

using I64 = std::int64_t;
using U64 = std::uint64_t;

constexpr I64 kVector = 8;      // words of the unit of a tile, one 512-bit vector
constexpr int kBatch = 64;

SDIM_INLINE int parity(U64 v) {
    v ^= v >> 32;
    v ^= v >> 16;
    v ^= v >> 8;
    v ^= v >> 4;
    return static_cast<int>((0x6996u >> (v & 15)) & 1);
}

// x and z of dst times those of src over [0, count) words (a multiple of kVector): the XOR of both halves, and
// into acc the words whose parity is that of z_dst & x_src.
SDIM_INLINE void multiply_words(U64* dx, U64* dz, const U64* sx, const U64* sz, I64 count, U64* acc) {
    for (I64 at = 0; at < count; at += kVector)
        for (I64 k = 0; k < kVector; ++k) {
            acc[k] ^= dz[at + k] & sx[at + k];
            dx[at + k] ^= sx[at + k];
            dz[at + k] ^= sz[at + k];
        }
}
SDIM_INLINE U64 fold(const U64* acc) {
    U64 v = 0;
    for (I64 k = 0; k < kVector; ++k) v ^= acc[k];
    return v;
}

// Zeroed words at a multiple of 64 bytes. A large block comes from the system as zero pages, so it costs time only
// where the shot writes.
class Words {
public:
    Words() = default;
    explicit Words(std::size_t count) { reset(count); }
    ~Words() { std::free(block_); }
    Words(const Words&) = delete;
    Words& operator=(const Words&) = delete;
    U64* data() const { return data_; }
    void reset(std::size_t count) {
        std::free(block_);
        block_ = std::calloc(count + 8, sizeof(U64));
        if (!block_) throw std::bad_alloc();
        data_ = reinterpret_cast<U64*>((reinterpret_cast<std::uintptr_t>(block_) + 63) & ~std::uintptr_t{63});
        size_ = count;
    }
    void at_least(std::size_t count) { if (size_ < count) reset(count); }

private:
    void* block_ = nullptr;
    U64* data_ = nullptr;
    std::size_t size_ = 0;
};

class Columns {
public:
    Columns(I64 n)
        : n_(n), half_((n + 511) / 512 * kVector), tile_((half_ / kVector + 63) / 64 * kVector),
          words_(static_cast<std::size_t>(4 * n * half_)), batch_(static_cast<std::size_t>(2 * kBatch * half_)),
          mask_(2 * n), batch_mask_(kBatch), phase_(2 * n), alive_(2 * n), seen_(2 * n), string_(2 * n), slot_(n) {
        for (I64 q = 0; q < n; ++q) {
            z(q)[q >> 6] = x(n + q)[q >> 6] = U64{1} << (q & 63);
            mask_[q] = mask_[n + q] = tile_of(q);
            string_[2 * q] = static_cast<std::int32_t>(q);
            string_[2 * q + 1] = static_cast<std::int32_t>(n + q);
        }
    }

    std::int32_t& zs(I64 q) { return string_[2 * q]; }
    std::int32_t& xs(I64 q) { return string_[2 * q + 1]; }
    void set_alive(I64 q, unsigned bits) {
        alive_[zs(q)] = bits & 1;
        alive_[xs(q)] = (bits >> 1) & 1;
    }
    void flip(std::int32_t i) { phase_[i] ^= 2; }

    // String i times string j, and i^extra.
    SDIM_INLINE void multiply(std::int32_t i, std::int32_t j, int extra) {
        if (seen_[i] != seen_[j]) {
            const int to = std::max(seen_[i], seen_[j]);
            catch_up(seen_[i] < to ? i : j, to);
        }
        phase_[i] = static_cast<std::uint8_t>((phase_[i] + phase_[j] + extra + times(i, x(j), z(j), mask_[j])) & 3);
        mask_[i] |= mask_[j];
    }

    // The outcome of qudit a, whether it was deterministic, and what is left of its two strings. keep_x: whether
    // something reads the string X_a later.
    template <class Record>
    SDIM_INLINE int measure(I64 a, bool keep_x, const ColumnDraw& draw, Record record) {
        const std::int32_t i = zs(a);
        catch_up(i, count_);
        I64 p = pivot(i);
        if (p == kNone) {
            const int value = phase_[i] >> 1;
            record(value, true);
            return value;
        }
        const int value = draw.call(draw.self);
        record(value, false);
        if (count_ == kBatch || p == kTaken) flush();
        if (p == kTaken) p = pivot(i);
        const int j = count_;
        U64 *gx = batch_.data() + 2 * j * half_, *gz = gx + half_;
        std::memcpy(gx, x(i), sizeof(U64) * static_cast<std::size_t>(2 * half_));
        batch_mask_[j] = mask_[i];
        batch_phase_[j] = static_cast<std::uint8_t>((phase_[i] + 2 * value) & 3);
        const std::int32_t h = xs(a);
        if (keep_x) catch_up(h, count_);
        append(gx, gz, p);

        clear(i);
        z(i)[p >> 6] = U64{1} << (p & 63);
        mask_[i] = tile_of(p);
        phase_[i] = static_cast<std::uint8_t>(2 * value);
        if (keep_x) {
            const U64 bit = U64{1} << (p & 63);
            const bool c = x(h)[p >> 6] & bit;
            if (c) {
                phase_[h] = static_cast<std::uint8_t>((phase_[h] + batch_phase_[j] + times(h, gx, gz, batch_mask_[j])) & 3);
                mask_[h] |= batch_mask_[j];
            }
            x(h)[p >> 6] |= bit;
            z(h)[p >> 6] = (z(h)[p >> 6] & ~bit) | (c ? bit : 0);
            mask_[h] |= tile_of(p);
        }
        seen_[i] = seen_[h] = static_cast<std::uint8_t>(count_);
        return value;
    }

private:
    U64* x(std::int32_t i) { return words_.data() + 2 * half_ * i; }
    U64* z(std::int32_t i) { return words_.data() + 2 * half_ * i + half_; }
    U64 tile_of(I64 position) const { return U64{1} << ((position >> 6) / tile_); }

    // Multiplies the bits of string i by (gx, gz) on the tiles of m. Returns twice the parity of z_i & gx.
    SDIM_INLINE int times(std::int32_t i, const U64* gx, const U64* gz, U64 m) {
        U64 *dx = x(i), *dz = z(i);
        U64 acc[kVector] = {};
        if (half_ == kVector) {
            multiply_words(dx, dz, gx, gz, kVector, acc);
        } else {
            for (; m; m &= m - 1) {
                const I64 at = std::countr_zero(m) * tile_;
                multiply_words(dx + at, dz + at, gx + at, gz + at, std::min(tile_, half_ - at), acc);
            }
        }
        return 2 * parity(fold(acc));
    }
    void clear(std::int32_t i) {
        for (U64 m = mask_[i]; m; m &= m - 1) {
            const I64 at = std::countr_zero(m) * tile_, size = std::min(tile_, half_ - at);
            std::fill_n(x(i) + at, size, 0);
            std::fill_n(z(i) + at, size, 0);
        }
    }

    static constexpr I64 kNone = -1, kTaken = -2;

    // An x bit of string i that is no pivot of a pending collapse, kTaken where all its x bits are, or kNone where
    // it has none. One in a word that holds a pivot already, where there is one, so that a pass reads few words
    // of each string.
    SDIM_INLINE I64 pivot(std::int32_t i) {
        const U64* v = x(i);
        for (int g = 0; g < groups_; ++g)
            if (const U64 w = v[group_word_[g]] & ~group_bits_[g]) return 64 * group_word_[g] + std::countr_zero(w);
        bool taken = false;
        for (U64 m = mask_[i]; m; m &= m - 1) {
            const I64 at = std::countr_zero(m) * tile_, end = std::min(at + tile_, half_);
            for (I64 b = at; b < end; b += kVector) {
                U64 any = 0;
                for (I64 k = 0; k < kVector; ++k) any |= v[b + k];
                if (!any) continue;
                taken = true;
                for (I64 k = b; k < b + kVector; ++k)
                    if (v[k] && !is_group(k)) return 64 * k + std::countr_zero(v[k]);
            }
        }
        return taken ? kTaken : kNone;
    }

    bool is_group(I64 word) const {
        return std::find(group_word_.begin(), group_word_.begin() + groups_, word) != group_word_.begin() + groups_;
    }
    // The bits of v at the pivots of the pending collapses [from, to), by collapse.
    SDIM_INLINE U64 at_pivots(const U64* v, int from, int to) const {
        U64 out = 0;
        if (to - from <= 12) {
            for (int j = from; j < to; ++j) out |= ((v[pivots_[j] >> 6] >> (pivots_[j] & 63)) & 1) << j;
            return out;
        }
        for (int g = 0; g < groups_; ++g)
            for (U64 w = v[group_word_[g]] & group_bits_[g]; w; w &= w - 1)
                out |= U64{1} << slot_[64 * group_word_[g] + std::countr_zero(w)];
        return out & between(from, to);
    }
    static U64 below(int k) { return k >= 64 ? ~U64{0} : (U64{1} << k) - 1; }
    static U64 between(int from, int to) { return below(to) & ~below(from); }

    // Adds the collapse with string (gx, gz) and pivot p, which has had all the earlier ones.
    void append(const U64* gx, const U64* gz, I64 p) {
        const int j = count_++;
        // c_j = b_j + the c_l of the earlier l whose g_l has the x bit p. to_c_[l] are the c that b_l enters.
        U64 users = 0;
        for (int l = 0; l < j; ++l)
            users |= static_cast<U64>((batch_.data()[2 * l * half_ + (p >> 6)] >> (p & 63)) & 1) << l;
        for (int l = 0; l < j; ++l) to_c_[l] |= static_cast<U64>(parity(to_c_[l] & users)) << j;
        to_c_[j] = U64{1} << j;
        to_z_[j] = U64{1} << j | at_pivots(gz, 0, j);
        // For the signs above: the x bits of g_j at the earlier pivots, and the z bits of each g at the later ones.
        x_before_[j] = at_pivots(gx, 0, j);
        if (j == 0) crossed_ = false;
        crossed_ |= x_before_[j] != 0;
        z_after_[j] = 0;
        for (int l = 0; l <= j; ++l)
            z_after_[l] |= static_cast<U64>((batch_.data()[(2 * l + 1) * half_ + (p >> 6)] >> (p & 63)) & 1) << j;
        pivots_[j] = p;
        slot_[p] = static_cast<std::uint8_t>(j);
        pivot_tiles_ |= tile_of(p);
        for (int g = 0; g < groups_; ++g)
            if (group_word_[g] == p >> 6) {
                group_bits_[g] |= U64{1} << (p & 63);
                return;
            }
        group_word_[groups_] = p >> 6;
        group_bits_[groups_++] = U64{1} << (p & 63);
    }

    // Which of the pending collapses [from, to) multiply string i.
    SDIM_INLINE U64 choice(std::int32_t i, int from, int to) {
        U64 c = 0;
        for (U64 b = at_pivots(x(i), from, to); b; b &= b - 1) c ^= to_c_[std::countr_zero(b)];
        return c & below(to);
    }
    // 2 where the products chosen by c would miss a sign of string i, as it is before them, else 0.
    SDIM_INLINE std::uint8_t missing_sign(std::int32_t i, U64 c, int from, int to) {
        U64 d = c ^ at_pivots(z(i), from, to);
        for (U64 m = c; m; m &= m - 1) d ^= z_after_[std::countr_zero(m)];
        d &= between(from, to);
        U64 odd = 0;
        for (U64 m = c; m; m &= m - 1) odd ^= d & x_before_[std::countr_zero(m)];
        return static_cast<std::uint8_t>(2 * parity(odd));
    }
    // Writes the z bits at the pivots of the collapses [from, to), after their products.
    SDIM_INLINE void write_pivots(std::int32_t i, U64 c, int from, int to) {
        U64 bits = 0;
        for (U64 m = c; m; m &= m - 1) bits ^= to_z_[std::countr_zero(m)];
        U64* v = z(i);
        if (from == 0 && to == count_)
            for (int g = 0; g < groups_; ++g) v[group_word_[g]] &= ~group_bits_[g];
        else
            for (int j = from; j < to; ++j) v[pivots_[j] >> 6] &= ~(U64{1} << (pivots_[j] & 63));
        bits &= between(from, to);
        if (bits) mask_[i] |= pivot_tiles_;
        for (; bits; bits &= bits - 1) {
            const I64 p = pivots_[std::countr_zero(bits)];
            v[p >> 6] |= U64{1} << (p & 63);
        }
    }

    // Applies the pending collapses [seen_[i], to) to string i alone.
    SDIM_INLINE void catch_up(std::int32_t i, int to) {
        if (seen_[i] >= to) return;
        if (mask_[i] & pivot_tiles_) {
            const int from = seen_[i];
            const U64 c = choice(i, from, to);
            if (crossed_ && c) phase_[i] ^= missing_sign(i, c, from, to);
            multiply_chosen(i, c);
            write_pivots(i, c, from, to);
        }
        seen_[i] = static_cast<std::uint8_t>(to);
    }
    SDIM_INLINE void multiply_chosen(std::int32_t i, U64 c) {
        for (; c; c &= c - 1) {
            const int j = std::countr_zero(c);
            const U64* g = batch_.data() + 2 * j * half_;
            phase_[i] = static_cast<std::uint8_t>((phase_[i] + batch_phase_[j] + times(i, g, g + half_, batch_mask_[j])) & 3);
            mask_[i] |= batch_mask_[j];
        }
    }

    // Applies all pending collapses to every string that something still reads.
    SDIM_INLINE void flush() {
        todo_.clear();
        chosen_.clear();
        I64 products = 0;
        for (I64 s = 0; s < 2 * n_; ++s) {
            const std::int32_t i = static_cast<std::int32_t>(s);
            if (alive_[i] && seen_[i] < count_ && (mask_[i] & pivot_tiles_)) {
                const U64 c = choice(i, seen_[i], count_);
                if (c) {
                    if (crossed_) phase_[i] ^= missing_sign(i, c, seen_[i], count_);
                    todo_.push_back(i);
                    chosen_.push_back(c);
                    products += std::popcount(c);
                } else {
                    write_pivots(i, 0, seen_[i], count_);
                }
            }
        }
        // Products of `bits` neighbours at a time from tables, where that is less work than one by one.
        const I64 strings = static_cast<I64>(todo_.size());
        int bits = 0;
        I64 best = products;
        for (const int b : {2, 4, 8}) {
            const I64 groups = (count_ + b - 1) / b, cost = groups * (strings + (I64{1} << b));
            if (cost < best) best = cost, bits = b;
        }
        if (bits == 0) {
            for (I64 k = 0; k < strings; ++k) multiply_chosen(todo_[k], chosen_[k]);
        } else {
            multiply_tables(bits);
        }
        for (I64 k = 0; k < strings; ++k) write_pivots(todo_[k], chosen_[k], seen_[todo_[k]], count_);
        std::fill(seen_.begin(), seen_.end(), std::uint8_t{0});
        count_ = groups_ = 0;
        pivot_tiles_ = 0;
    }

    // The products chosen_ of todo_, a chunk of the words at a time, so that the tables stay in the cache.
    SDIM_INLINE void multiply_tables(int bits) {
        const int groups = (count_ + bits - 1) / bits, size = 1 << bits;
        const I64 strings = static_cast<I64>(todo_.size());
        U64 tiles = 0;
        for (int j = 0; j < count_; ++j) tiles |= batch_mask_[j];
        const I64 chunk = std::min(half_, bits == 8 ? 2 * kVector : 8 * kVector);
        table_.at_least(static_cast<std::size_t>(2 * chunk * groups * size));
        signs_.assign(static_cast<std::size_t>(strings), 0);
        entry_signs_.assign(static_cast<std::size_t>(groups * size) * kVector, 0);
        for (I64 at = 0; at < half_; at += chunk) {
            const I64 count = std::min(chunk, half_ - at);
            U64 used = 0;
            for (I64 t = at / tile_; t <= (at + count - 1) / tile_; ++t) used |= U64{1} << t;
            if (!(used & tiles)) continue;
            for (int g = 0; g < groups; ++g) {
                U64* t = table_.data() + 2 * chunk * size * g;
                std::fill_n(t, 2 * chunk, 0);
                for (int e = 1; e < size; ++e) {
                    // The entry without its last factor, times that factor.
                    const int top = std::bit_width(static_cast<unsigned>(e)) - 1, rest = e ^ (1 << top), j = bits * g + top;
                    U64* d = t + 2 * chunk * e;
                    if (j >= count_) break;
                    const U64 *s = t + 2 * chunk * rest, *f = batch_.data() + 2 * j * half_ + at;
                    U64 *acc = entry_signs_.data() + (g * size + e) * kVector;
                    for (I64 b = 0; b < count; b += kVector)
                        for (I64 k = 0; k < kVector; ++k) {
                            acc[k] ^= s[chunk + b + k] & f[b + k];
                            d[b + k] = s[b + k] ^ f[b + k];
                            d[chunk + b + k] = s[chunk + b + k] ^ f[half_ + b + k];
                        }
                }
            }
            for (I64 k = 0; k < strings; ++k) {
                U64 *dx = x(todo_[k]) + at, *dz = z(todo_[k]) + at;
                U64 acc[kVector] = {};
                const U64 c = chosen_[k];
                for (int g = 0; g < groups; ++g) {
                    const int e = static_cast<int>((c >> (bits * g)) & static_cast<U64>(size - 1));
                    if (!e) continue;
                    const U64* s = table_.data() + 2 * chunk * (size * g + e);
                    multiply_words(dx, dz, s, s + chunk, count, acc);
                }
                signs_[static_cast<std::size_t>(k)] ^= fold(acc);
            }
        }
        entry_phase_.assign(static_cast<std::size_t>(groups * size), 0);
        for (int g = 0; g < groups; ++g)
            for (int e = 1; e < size; ++e) {
                const int top = std::bit_width(static_cast<unsigned>(e)) - 1, rest = e ^ (1 << top), j = bits * g + top;
                if (j >= count_) break;
                entry_phase_[g * size + e] = static_cast<std::uint8_t>(
                    (entry_phase_[g * size + rest] + batch_phase_[j]
                     + 2 * parity(fold(entry_signs_.data() + (g * size + e) * kVector))) & 3);
            }
        for (I64 k = 0; k < strings; ++k) {
            const std::int32_t i = todo_[k];
            int phase = phase_[i] + 2 * parity(signs_[static_cast<std::size_t>(k)]);
            for (int g = 0; g < groups; ++g) phase += entry_phase_[g * size + ((chosen_[k] >> (bits * g)) & static_cast<U64>(size - 1))];
            phase_[i] = static_cast<std::uint8_t>(phase & 3);
            mask_[i] |= tiles;
        }
    }

    I64 n_, half_, tile_;       // words of the x half, a multiple of kVector, and of a tile of a mask
    Words words_, batch_;
    std::vector<U64> mask_, batch_mask_;        // the tiles that may be nonzero, in the x or the z half
    std::vector<std::uint8_t> phase_, alive_, seen_;
    std::vector<std::int32_t> string_;          // the strings Z_a and X_a of each qudit
    std::vector<std::uint8_t> slot_;            // the pending collapse of a pivot
    std::array<std::uint8_t, kBatch> batch_phase_{};
    std::array<U64, kBatch> to_c_{}, to_z_{}, x_before_{}, z_after_{};
    bool crossed_ = false;
    std::array<I64, kBatch> pivots_{}, group_word_{};   // the words that hold pivots, and which bits
    std::array<U64, kBatch> group_bits_{};
    U64 pivot_tiles_ = 0;
    int count_ = 0, groups_ = 0;
    std::vector<std::int32_t> todo_;
    std::vector<U64> chosen_, signs_, entry_signs_;
    std::vector<std::uint8_t> entry_phase_;
    Words table_;
};

SDIM_INLINE void run(const FlatOps& ops, const std::uint8_t* live, const ColumnDraw& draw, std::vector<I64>& values,
                     std::vector<std::uint8_t>& deterministic) {
    Columns t(ops.n);
    for (I64 q = 0; q < ops.n; ++q) t.set_alive(q, live[ops.count + q]);
    const auto record = [&](int value, bool fixed) {
        values.push_back(value);
        deterministic.push_back(fixed);
    };
    for (const OpBlock& block : ops.blocks) {
        for (I64 i = block.start; i < block.end; ++i) {
            const I64 q = ops.qudits[i];
            const unsigned after = live[i];
            switch (block.op) {
                case Op::pauli:
                    if (block.a) t.flip(t.zs(q));
                    if (block.b) t.flip(t.xs(q));
                    continue;
                case Op::h: case Op::h_inv: std::swap(t.zs(q), t.xs(q)); continue;
                case Op::p: if (after & 2) t.multiply(t.xs(q), t.zs(q), 1); break;
                case Op::p_inv: if (after & 2) t.multiply(t.xs(q), t.zs(q), 3); break;
                case Op::cnot: case Op::cnot_inv: {
                    const I64 u = ops.targets[i];
                    if (after & 4) t.multiply(t.zs(u), t.zs(q), 0);
                    if (after & 2) t.multiply(t.xs(q), t.xs(u), 0);
                    t.set_alive(u, after >> 2);
                    break;
                }
                case Op::cz: case Op::cz_inv: {
                    const I64 u = ops.targets[i];
                    if (after & 2) t.multiply(t.xs(q), t.zs(u), 0);
                    if (after & 8) t.multiply(t.xs(u), t.zs(q), 0);
                    t.set_alive(u, after >> 2);
                    break;
                }
                case Op::swap: {
                    const I64 u = ops.targets[i];
                    std::swap(t.zs(q), t.zs(u));
                    std::swap(t.xs(q), t.xs(u));
                    continue;
                }
                case Op::measure: t.measure(q, after & 2, draw, record); break;
                case Op::reset:
                    if (t.measure(q, after & 2, draw, record)) t.flip(t.zs(q));
                    break;
                case Op::measure_x:
                    std::swap(t.zs(q), t.xs(q));
                    t.measure(q, after & 1, draw, record);
                    std::swap(t.zs(q), t.xs(q));
                    break;
            }
            t.set_alive(q, after);
        }
    }
}

using Run = void (*)(const FlatOps&, const std::uint8_t*, const ColumnDraw&, std::vector<I64>&, std::vector<std::uint8_t>&);

void run_base(const FlatOps& ops, const std::uint8_t* live, const ColumnDraw& draw, std::vector<I64>& values,
              std::vector<std::uint8_t>& deterministic) {
    run(ops, live, draw, values, deterministic);
}
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define SDIM_COLUMN_X86 1
__attribute__((target("avx2,bmi,bmi2,popcnt,lzcnt")))
void run_avx2(const FlatOps& ops, const std::uint8_t* live, const ColumnDraw& draw, std::vector<I64>& values,
              std::vector<std::uint8_t>& deterministic) {
    run(ops, live, draw, values, deterministic);
}
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,bmi,bmi2,popcnt,lzcnt,prefer-vector-width=512")))
void run_avx512(const FlatOps& ops, const std::uint8_t* live, const ColumnDraw& draw, std::vector<I64>& values,
                std::vector<std::uint8_t>& deterministic) {
    run(ops, live, draw, values, deterministic);
}
#endif

}  // namespace

std::vector<std::uint8_t> column_liveness(const FlatOps& ops) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(ops.count + ops.n));
    // The strings that something reads after the operation at hand, from the last operation back.
    std::uint8_t* now = out.data() + ops.count;
    const auto swapped = [](unsigned v) { return static_cast<std::uint8_t>((v & 1) << 1 | v >> 1); };
    for (auto block = ops.blocks.rbegin(); block != ops.blocks.rend(); ++block) {
        for (I64 i = block->end; i-- > block->start;) {
            std::uint8_t& q = now[ops.qudits[i]];
            out[i] = q;
            switch (block->op) {
                case Op::pauli: break;
                case Op::h: case Op::h_inv: q = swapped(q); break;
                case Op::p: case Op::p_inv: q |= q >> 1; break;
                case Op::cnot: case Op::cnot_inv: {
                    std::uint8_t& u = now[ops.targets[i]];
                    out[i] = static_cast<std::uint8_t>(out[i] | u << 2);
                    q |= u & 1;
                    u |= q & 2;
                    break;
                }
                case Op::cz: case Op::cz_inv: {
                    std::uint8_t& u = now[ops.targets[i]];
                    out[i] = static_cast<std::uint8_t>(out[i] | u << 2);
                    const unsigned xq = q >> 1, xu = u >> 1;
                    u = static_cast<std::uint8_t>(u | xq);
                    q = static_cast<std::uint8_t>(q | xu);
                    break;
                }
                case Op::swap: std::swap(q, now[ops.targets[i]]); break;
                case Op::measure: case Op::reset: q |= 1; break;
                case Op::measure_x: q |= 2; break;
            }
        }
    }
    return out;
}

void column_shot(const FlatOps& ops, const std::uint8_t* live, Isa isa, ColumnDraw draw, std::vector<I64>& values,
                 std::vector<std::uint8_t>& deterministic) {
    Run call = run_base;
#ifdef SDIM_COLUMN_X86
    if (isa == Isa::avx512) call = run_avx512;
    else if (isa == Isa::avx2) call = run_avx2;
#endif
    (void)isa;
    call(ops, live, draw, values, deterministic);
}

}  // namespace sdim_native
