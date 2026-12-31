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
#include "signal_watch.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <new>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define SDIM_COLUMN_X86 1
#endif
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
// The words of a half that a pass with tables takes at a time.
template <int bits>
constexpr I64 kTableChunk = bits == 8 ? 32 : 8;
constexpr std::size_t kAhead = 3;        // strings that such a pass asks the memory for in advance

SDIM_INLINE int parity(U64 v) {
    v ^= v >> 32;
    v ^= v >> 16;
    v ^= v >> 8;
    v ^= v >> 4;
    return static_cast<int>((0x6996u >> (v & 15)) & 1);
}

// kVector words, which the compiler puts in the registers that the instruction set of the caller has.
#if defined(__GNUC__) || defined(__clang__)
typedef U64 Vector __attribute__((vector_size(64), may_alias));
SDIM_INLINE const Vector& vector_at(const U64* v) { return *reinterpret_cast<const Vector*>(v); }
SDIM_INLINE Vector& vector_at(U64* v) { return *reinterpret_cast<Vector*>(v); }
#else
struct Vector {
    U64 w[kVector];
    U64 operator[](I64 k) const { return w[k]; }
    Vector& operator^=(const Vector& o) { for (I64 k = 0; k < kVector; ++k) w[k] ^= o.w[k]; return *this; }
    friend Vector operator^(Vector a, const Vector& b) { a ^= b; return a; }
    friend Vector operator|(Vector a, const Vector& b) { for (I64 k = 0; k < kVector; ++k) a.w[k] |= b.w[k]; return a; }
    friend Vector operator&(Vector a, const Vector& b) { for (I64 k = 0; k < kVector; ++k) a.w[k] &= b.w[k]; return a; }
};
SDIM_INLINE const Vector& vector_at(const U64* v) { return *reinterpret_cast<const Vector*>(v); }
SDIM_INLINE Vector& vector_at(U64* v) { return *reinterpret_cast<Vector*>(v); }
#endif

// x and z of dst times those of src over [0, count) words (a multiple of kVector): the XOR of both halves, and
// into acc the words whose parity is that of z_dst & x_src.
SDIM_INLINE void multiply_words(U64* dx, U64* dz, const U64* sx, const U64* sz, I64 count, Vector& acc) {
    for (I64 at = 0; at < count; at += kVector) {
        Vector &ax = vector_at(dx + at), &az = vector_at(dz + at);
        const Vector bx = vector_at(sx + at);
        acc ^= az & bx;
        ax ^= bx;
        az ^= vector_at(sz + at);
    }
}
SDIM_INLINE U64 fold(const Vector& acc) {
    return acc[0] ^ acc[1] ^ acc[2] ^ acc[3] ^ acc[4] ^ acc[5] ^ acc[6] ^ acc[7];
}
SDIM_INLINE void prefetch(const U64* at, I64 count) {
#if defined(__GNUC__) || defined(__clang__)
    for (I64 k = 0; k < count; k += kVector) __builtin_prefetch(at + k, 1);
#else
    (void)at, (void)count;
#endif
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
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        // Large pages where there are any: a pass reads a few lines of every string.
        constexpr std::uintptr_t page = std::uintptr_t{1} << 21;
        const std::uintptr_t begin = (reinterpret_cast<std::uintptr_t>(block_) + page - 1) & ~(page - 1);
        const std::uintptr_t end = (reinterpret_cast<std::uintptr_t>(block_) + count * sizeof(U64)) & ~(page - 1);
        if (end > begin && end - begin >= 2 * page) madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE);
#endif
        size_ = count;
    }
    void at_least(std::size_t count) { if (size_ < count) reset(count); }

private:
    void* block_ = nullptr;
    U64* data_ = nullptr;
    std::size_t size_ = 0;
};

// kBmi2: whether PEXT and PDEP may be used, on x86-64.
template <bool kBmi2>
class Columns {
public:
    static constexpr bool kLive = true;
    Columns(I64 n)
        : n_(n), half_((n + 511) / 512 * kVector), tile_((half_ / kVector + 63) / 64 * kVector),
          words_(static_cast<std::size_t>(4 * n * half_)), batch_(static_cast<std::size_t>(2 * kBatch * half_)),
          mask_(2 * n), batch_mask_(kBatch), phase_(2 * n), alive_(2 * n), seen_(2 * n), string_(2 * n), slot_(n),
          indexed_(n >= kIndexed) {
        for (I64 q = 0; q < n; ++q) {
            z(q)[q >> 6] = x(n + q)[q >> 6] = U64{1} << (q & 63);
            mask_[q] = mask_[n + q] = tile_of(q);
            string_[2 * q] = static_cast<std::int32_t>(q);
            string_[2 * q + 1] = static_cast<std::int32_t>(n + q);
        }
        if (indexed_) {
            head_.assign(static_cast<std::size_t>(n), -1);
            weight_.assign(static_cast<std::size_t>(2 * n), 1);
            stamp_.assign(static_cast<std::size_t>(2 * n), 0);
            links_.reserve(static_cast<std::size_t>(8 * n));
            for (I64 q = 0; q < n; ++q) {
                link(q, static_cast<std::int32_t>(q));
                link(q, static_cast<std::int32_t>(n + q));
            }
        }
    }

    std::int32_t& zs(I64 q) { return string_[2 * q]; }
    std::int32_t& xs(I64 q) { return string_[2 * q + 1]; }
    void set_alive(I64 q, unsigned bits) {
        alive_[zs(q)] = bits & 1;
        alive_[xs(q)] = (bits >> 1) & 1;
    }
    void flip(std::int32_t i) { phase_[i] ^= 2; }

    // Before a block of gates that multiply strings. On many qubits they bring most strings up to date one by one,
    // which one pass over all strings does for less.
    SDIM_INLINE void before_products(I64 gates) {
        if (count_ >= 4 && 4 * gates >= n_) flush();
    }

    // String i times string j, and i^extra.
    SDIM_INLINE void multiply(std::int32_t i, std::int32_t j, int extra) {
        if (seen_[i] != seen_[j]) {
            const int to = std::max(seen_[i], seen_[j]);
            catch_up(seen_[i] < to ? i : j, to);
        }
        if (indexed_) join(i, x(j), z(j), mask_[j], weight_[j]);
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
        if (indexed_) batch_weight_[j] = weight_[i];
        batch_phase_[j] = static_cast<std::uint8_t>((phase_[i] + 2 * value) & 3);
        const std::int32_t h = xs(a);
        if (keep_x) catch_up(h, count_);
        append(gx, gz, p);

        clear(i);
        z(i)[p >> 6] = U64{1} << (p & 63);
        mask_[i] = tile_of(p);
        phase_[i] = static_cast<std::uint8_t>(2 * value);
        if (indexed_) {
            dense_ -= weight_[i] == kDense;
            weight_[i] = 1;
            link(p, i);
        }
        if (keep_x) {
            const U64 bit = U64{1} << (p & 63);
            const bool c = x(h)[p >> 6] & bit;
            if (indexed_ && c) join(h, gx, gz, batch_mask_[j], batch_weight_[j]);
            if (indexed_ && !c) {
                add_position(h, p);
            }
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
    // From kIndexed qubits on, head_ and links_ list for each input qubit the strings that have or had a bit there,
    // so that a pass finds the strings with a bit at a pivot without a look at the others. A string leaves the
    // index when its weight, counted without cancellations, passes kSparse. Every pass looks at those that left.
    static constexpr I64 kIndexed = 4096;
    static constexpr int kSparse = 24, kDense = 255;
    struct Link { std::int32_t string, next; };
    void link(I64 p, std::int32_t i) {
        links_.push_back({i, head_[p]});
        head_[p] = static_cast<std::int32_t>(links_.size() - 1);
    }
    void make_dense(std::int32_t i) {
        weight_[i] = kDense;
        // The index costs more than it saves once many strings have left it, and is given up for this shot.
        if (++dense_ <= n_ / 2) return;
        indexed_ = false;
        links_ = {};
    }
    void add_position(std::int32_t i, I64 p) {
        if (weight_[i] == kDense) return;
        if (((x(i)[p >> 6] | z(i)[p >> 6]) >> (p & 63)) & 1) return;
        if (++weight_[i] > kSparse) make_dense(i);
        else link(p, i);
    }
    // Before a product of string i with (gx, gz) of that weight and mask.
    SDIM_INLINE void join(std::int32_t i, const U64* gx, const U64* gz, U64 tiles, int weight) {
        if (weight_[i] == kDense) return;
        if (weight_[i] + weight > kSparse) {
            make_dense(i);
            return;
        }
        const U64 *dx = x(i), *dz = z(i);
        for (U64 m = tiles; m; m &= m - 1) {
            const I64 at = std::countr_zero(m) * tile_, end = std::min(at + tile_, half_);
            for (I64 k = at; k < end; ++k)
                for (U64 w = (gx[k] | gz[k]) & ~(dx[k] | dz[k]); w; w &= w - 1) {
                    link(64 * k + std::countr_zero(w), i);
                    ++weight_[i];
                }
        }
    }
    // The strings that a pass has to look at, once each.
    SDIM_INLINE void find_candidates() {
        candidates_.clear();
        const auto consider = [&](std::int32_t i) {
            if (alive_[i] && seen_[i] < count_ && (mask_[i] & pivot_tiles_)) candidates_.push_back(i);
        };
        if (!indexed_) {
            for (std::int32_t i = 0; i < 2 * n_; ++i) consider(i);
            return;
        }
        ++pass_;
        // In the order of the memory, which a pass over many of them needs.
        for (std::int32_t i = 0; i < 2 * n_; ++i)
            if (weight_[i] == kDense) consider(i);
        for (int j = 0; j < count_; ++j)
            for (std::int32_t at = head_[pivots_[j]]; at >= 0; at = links_[at].next) {
                const std::int32_t i = links_[at].string;
                if (stamp_[i] == pass_ || weight_[i] == kDense) continue;
                stamp_[i] = pass_;
                consider(i);
            }
    }
    // After a pass: only the strings with a bit at a pivot stay in its list. Links are never reused, and all lists
    // are made anew when most links are dead.
    void trim_lists() {
        for (int j = 0; j < count_; ++j) {
            const I64 p = pivots_[j];
            std::int32_t* from = &head_[p];
            while (*from >= 0) {
                const Link& l = links_[*from];
                const bool stays = alive_[l.string] && weight_[l.string] != kDense
                    && (((x(l.string)[p >> 6] | z(l.string)[p >> 6]) >> (p & 63)) & 1);
                if (stays) from = &links_[*from].next;
                else *from = l.next;
            }
        }
        if (links_.size() < static_cast<std::size_t>(4 * kSparse * n_)) return;
        std::vector<Link> old;
        old.swap(links_);
        for (I64 p = 0; p < n_; ++p) {
            std::int32_t at = head_[p];
            head_[p] = -1;
            ++pass_;
            for (; at >= 0; at = old[at].next) {
                const std::int32_t i = old[at].string;
                if (stamp_[i] == pass_ || !alive_[i] || weight_[i] == kDense) continue;
                stamp_[i] = pass_;
                link(p, i);
            }
        }
    }

    U64* x(std::int32_t i) { return words_.data() + 2 * half_ * i; }
    U64* z(std::int32_t i) { return words_.data() + 2 * half_ * i + half_; }
    U64 tile_of(I64 position) const { return U64{1} << ((position >> 6) / tile_); }

    // Multiplies the bits of string i by (gx, gz) on the tiles of m. Returns twice the parity of z_i & gx.
    SDIM_INLINE int times(std::int32_t i, const U64* gx, const U64* gz, U64 m) {
        U64 *dx = x(i), *dz = z(i);
        Vector acc{};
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
    SDIM_INLINE void clear(std::int32_t i) {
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
    SDIM_INLINE void append(const U64* gx, const U64* gz, I64 p) {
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
            if (indexed_) join(i, g, g + half_, batch_mask_[j], batch_weight_[j]);
            phase_[i] = static_cast<std::uint8_t>((phase_[i] + batch_phase_[j] + times(i, g, g + half_, batch_mask_[j])) & 3);
            mask_[i] |= batch_mask_[j];
        }
    }

    // For a whole pass, choice and write_pivots with the pivots in the order of their positions: the pivots of
    // word group_word_[g] are then the bits from place_[g] on, and tables by bytes do the rest. late_[k] has the
    // pivots of the collapses [k, count_), in that order.
    SDIM_INLINE void make_pivot_tables() {
        std::array<int, kBatch> bit_of{};
        for (int g = 0, at = 0; g < groups_; ++g) {
            place_[g] = at;
            for (U64 w = group_bits_[g]; w; w &= w - 1) bit_of[slot_[64 * group_word_[g] + std::countr_zero(w)]] = at++;
        }
        std::array<U64, kBatch> pick{}, put{};
        for (int j = 0; j < count_; ++j) {
            pick[bit_of[j]] = to_c_[j];
            for (U64 m = to_z_[j]; m; m &= m - 1) put[j] |= U64{1} << bit_of[std::countr_zero(m)];
        }
        for (int byte = 0; byte < 8; ++byte)
            for (int bit = 0; bit < 8; ++bit)
                for (int e = 0; e < 1 << bit; ++e) {
                    pick_[byte][(1 << bit) + e] = pick_[byte][e] ^ pick[8 * byte + bit];
                    put_[byte][(1 << bit) + e] = put_[byte][e] ^ put[8 * byte + bit];
                }
        late_[count_] = 0;
        for (int j = count_ - 1; j >= 0; --j) late_[j] = late_[j + 1] | U64{1} << bit_of[j];
    }
    using ByteTables = std::array<std::array<U64, 256>, 8>;
    SDIM_INLINE static U64 by_bytes(const ByteTables& t, U64 v) {
        U64 out = 0;
        for (int byte = 0; byte < 8; ++byte, v >>= 8) out ^= t[byte][v & 255];
        return out;
    }
    // The bits of v at the set bits of m, moved together, and back.
    SDIM_INLINE static U64 gather(U64 v, U64 m) {
        U64 out = 0;
#if defined(SDIM_COLUMN_X86) && (defined(__GNUC__) || defined(__clang__))
        if constexpr (kBmi2) {
            __asm__("pextq %2, %1, %0" : "=r"(out) : "r"(v), "r"(m));
            return out;
        }
#endif
        for (int at = 0; m; m &= m - 1, ++at) out |= ((v >> std::countr_zero(m)) & 1) << at;
        return out;
    }
    SDIM_INLINE static U64 scatter(U64 v, U64 m) {
        U64 out = 0;
#if defined(SDIM_COLUMN_X86) && (defined(__GNUC__) || defined(__clang__))
        if constexpr (kBmi2) {
            __asm__("pdepq %2, %1, %0" : "=r"(out) : "r"(v), "r"(m));
            return out;
        }
#endif
        for (; m; m &= m - 1, v >>= 1) out |= (v & 1) << std::countr_zero(m);
        return out;
    }
    SDIM_INLINE void put_pivots(std::int32_t i, U64 c) {
        const U64 late = late_[seen_[i]], bits = by_bytes(put_, c) & late;
        U64* v = z(i);
        for (int g = 0; g < groups_; ++g) {
            U64& word = v[group_word_[g]];
            word = (word & ~scatter(late >> place_[g], group_bits_[g])) | scatter(bits >> place_[g], group_bits_[g]);
        }
        if (bits) mask_[i] |= pivot_tiles_;
    }

    // Applies all pending collapses to every string that something still reads.
    SDIM_INLINE void flush() {
        todo_.clear();
        chosen_.clear();
        I64 products = 0;
        const bool tables = n_ >= 128;
        if (tables) make_pivot_tables();
        find_candidates();
        const std::size_t all = candidates_.size();
        constexpr I64 ahead = 12;
        for (std::size_t at = 0; at < all; ++at) {
            const std::int32_t i = candidates_[at];
            if (at + ahead < all)
                for (int g = 0; g < groups_; ++g) prefetch(x(candidates_[at + ahead]) + group_word_[g], 1);
            U64 c = 0;
            if (tables) {
                U64 b = 0;
                for (int g = 0; g < groups_; ++g) b |= gather(x(i)[group_word_[g]], group_bits_[g]) << place_[g];
                c = by_bytes(pick_, b & late_[seen_[i]]);
            } else {
                c = choice(i, seen_[i], count_);
            }
            if (c) {
                if (crossed_) phase_[i] ^= missing_sign(i, c, seen_[i], count_);
                if (indexed_ && weight_[i] != kDense) {
                    multiply_chosen(i, c);
                    if (tables) put_pivots(i, c);
                    else write_pivots(i, c, seen_[i], count_);
                    continue;
                }
                todo_.push_back(i);
                chosen_.push_back(c);
                products += std::popcount(c);
            } else if (tables) {
                put_pivots(i, 0);
            } else {
                write_pivots(i, 0, seen_[i], count_);
            }
        }
        // Products of `bits` neighbours at a time from tables, where that is less work than one by one.
        const I64 strings = static_cast<I64>(todo_.size());
        int bits = 0;
        I64 best = products;
        for (const int b : {4, 8}) {
            const I64 cost = kBatch / b * (strings + (I64{1} << b)) + kBatch * kBatch / 8;
            if (cost < best) best = cost, bits = b;
        }
        if (bits == 0) {
            for (I64 k = 0; k < strings; ++k) multiply_chosen(todo_[k], chosen_[k]);
        } else if (bits == 4) {
            multiply_tables<4>();
        } else {
            multiply_tables<8>();
        }
        for (I64 k = 0; k < strings; ++k) {
            const std::int32_t i = todo_[k];
            if (!tables) {
                write_pivots(i, chosen_[k], seen_[i], count_);
                continue;
            }
            if (k + ahead < strings)
                for (int g = 0; g < groups_; ++g) prefetch(z(todo_[k + ahead]) + group_word_[g], 1);
            put_pivots(i, chosen_[k]);
        }
        if (indexed_) trim_lists();
        std::fill(seen_.begin(), seen_.end(), std::uint8_t{0});
        count_ = groups_ = 0;
        pivot_tiles_ = 0;
    }

    // The products chosen_ of todo_, from tables of the XORs of `bits` neighbours, a chunk of the words at a time so
    // that the tables stay in the cache. The sign of a product of several g_l is a form of c alone, from the
    // parities of z(g_l) & x(g_m) for l < m, so the loops over the words only take the parity of z(R) & x(product).
    template <int bits>
    SDIM_INLINE void multiply_tables() {
        constexpr int groups = kBatch / bits, size = 1 << bits;
        const I64 strings = static_cast<I64>(todo_.size());
        const std::size_t many = static_cast<std::size_t>(strings);
        U64 tiles = 0;
        for (int j = 0; j < count_; ++j) tiles |= batch_mask_[j];
        const I64 chunk = std::min(half_, tile_ > kTableChunk<bits> ? tile_ : kTableChunk<bits> / tile_ * tile_);
        table_.at_least(static_cast<std::size_t>(2 * chunk * groups * size));
        signs_.assign(many, 0);
        for (I64 at = 0; at < half_; at += chunk) {
            const I64 count = std::min(chunk, half_ - at);
            if (!(tiles & between(static_cast<int>(at / tile_), static_cast<int>((at + count + tile_ - 1) / tile_)))) continue;
            for (int g = 0; g < groups; ++g) {
                U64* t = table_.data() + 2 * chunk * size * g;
                std::fill_n(t, 2 * chunk, 0);
                for (int e = 1; e < size; ++e) {
                    // The entry without its last factor, times that factor.
                    const int top = std::bit_width(static_cast<unsigned>(e)) - 1, j = bits * g + top;
                    if (j >= count_) break;
                    U64* d = t + 2 * chunk * e;
                    const U64 *a = t + 2 * chunk * (e ^ (1 << top)), *f = batch_.data() + 2 * j * half_ + at;
                    for (I64 k = 0; k < count; k += kVector) {
                        vector_at(d + k) = vector_at(a + k) ^ vector_at(f + k);
                        vector_at(d + chunk + k) = vector_at(a + chunk + k) ^ vector_at(f + half_ + k);
                    }
                }
            }
            for (std::size_t k = 0; k < many; ++k) {
                U64 *dx = x(todo_[k]) + at, *dz = z(todo_[k]) + at;
                if (k + kAhead < many) {
                    prefetch(x(todo_[k + kAhead]) + at, count);
                    prefetch(z(todo_[k + kAhead]) + at, count);
                }
                const U64* from[groups];
                U64 c = chosen_[k];
                for (int g = 0; g < groups; ++g, c >>= bits)
                    from[g] = table_.data() + 2 * chunk * (size * g + static_cast<I64>(c & (size - 1)));
                Vector acc{};
                for (I64 b = 0; b < count; b += kVector) {
                    Vector tx = vector_at(from[0] + b), tz = vector_at(from[0] + chunk + b);
                    for (int g = 1; g < groups; ++g) {
                        tx ^= vector_at(from[g] + b);
                        tz ^= vector_at(from[g] + chunk + b);
                    }
                    Vector &rx = vector_at(dx + b), &rz = vector_at(dz + b);
                    acc ^= rz & tx;
                    rx ^= tx;
                    rz ^= tz;
                }
                signs_[k] ^= fold(acc);
            }
        }
        // odd[m]: the l < m with an odd overlap of z(g_l) and x(g_m).
        U64 odd[kBatch] = {}, half = 0, whole = 0;
        for (int m = 0; m < count_; ++m) {
            half |= static_cast<U64>(batch_phase_[m] & 1) << m;
            whole |= static_cast<U64>(batch_phase_[m] >> 1) << m;
            const U64* gx = batch_.data() + 2 * m * half_;
            for (int l = 0; l < m; ++l) {
                const U64* gz = batch_.data() + (2 * l + 1) * half_;
                Vector acc{};
                for (U64 t = batch_mask_[l] & batch_mask_[m]; t; t &= t - 1)
                    for (I64 b = std::countr_zero(t) * tile_, end = std::min(b + tile_, half_); b < end; b += kVector)
                        acc ^= vector_at(gz + b) & vector_at(gx + b);
                odd[m] |= static_cast<U64>(parity(fold(acc))) << l;
            }
        }
        for (std::size_t k = 0; k < many; ++k) {
            const std::int32_t i = todo_[k];
            const U64 c = chosen_[k];
            U64 sum = signs_[k];
            for (U64 m = c; m; m &= m - 1) sum ^= c & odd[std::countr_zero(m)];
            // Twice the parity of the sum, and the phases of the factors.
            const int factors = std::popcount(c & half) + 2 * std::popcount(c & whole);
            phase_[i] = static_cast<std::uint8_t>((phase_[i] + 2 * parity(sum) + factors) & 3);
            mask_[i] |= tiles;
        }
    }

    I64 n_, half_, tile_;       // words of the x half, a multiple of kVector, and of a tile of a mask
    Words words_, batch_;
    std::vector<U64> mask_, batch_mask_;        // the tiles that may be nonzero, in the x or the z half
    std::vector<std::uint8_t> phase_, alive_, seen_;
    std::vector<std::int32_t> string_;          // the strings Z_a and X_a of each qudit
    std::vector<std::uint8_t> slot_;            // the pending collapse of a pivot
    std::array<std::uint8_t, kBatch> batch_phase_{}, batch_weight_{};
    bool indexed_;
    std::vector<std::int32_t> head_, candidates_, stamp_;
    std::vector<Link> links_;
    std::vector<std::uint8_t> weight_;
    std::int32_t pass_ = 0;
    I64 dense_ = 0;
    std::array<U64, kBatch> to_c_{}, to_z_{}, x_before_{}, z_after_{};
    bool crossed_ = false;
    std::array<I64, kBatch> pivots_{}, group_word_{};   // the words that hold pivots, and which bits
    std::array<U64, kBatch> group_bits_{};
    ByteTables pick_{}, put_{};
    std::array<U64, kBatch + 1> late_{};
    std::array<int, kBatch> place_{};
    U64 pivot_tiles_ = 0;
    int count_ = 0, groups_ = 0;
    std::vector<std::int32_t> todo_;
    std::vector<U64> chosen_, signs_;
    Words table_;
};

// The same strings for at most 64 W qudits, with W words per half. Every collapse is one pass over all strings at
// once, without a batch, masks or liveness: at these sizes the pass costs less than keeping track of them.
template <int W>
class SmallColumns {
public:
    static constexpr bool kLive = false;
    explicit SmallColumns(I64 n) : n_(static_cast<int>(n)), count_((2 * n_ + 7) & ~7) {
        for (int w = 0; w < W; ++w) {
            std::fill_n(x_[w], count_, 0);
            std::fill_n(z_[w], count_, 0);
        }
        std::fill_n(phase_, count_, 0);
        for (int q = 0; q < n_; ++q) {
            z_[q >> 6][q] = x_[q >> 6][n_ + q] = U64{1} << (q & 63);
            string_[2 * q] = q;
            string_[2 * q + 1] = n_ + q;
        }
    }
    std::int32_t& zs(I64 q) { return string_[2 * q]; }
    std::int32_t& xs(I64 q) { return string_[2 * q + 1]; }
    void set_alive(I64, unsigned) {}
    void before_products(I64) {}
    void flip(std::int32_t i) { phase_[i] ^= 2; }

    SDIM_INLINE void multiply(std::int32_t i, std::int32_t j, int extra) {
        U64 acc = 0;
        for (int w = 0; w < W; ++w) {
            acc ^= z_[w][i] & x_[w][j];
            x_[w][i] ^= x_[w][j];
            z_[w][i] ^= z_[w][j];
        }
        phase_[i] = (phase_[i] + phase_[j] + static_cast<U64>(extra) + 2 * odd(acc)) & 3;
    }

    template <class Record>
    SDIM_INLINE int measure(I64 a, bool, const ColumnDraw& draw, Record record) {
        const std::int32_t i = zs(a), h = xs(a);
        int word = 0;
        while (word < W && !x_[word][i]) ++word;
        if (word == W) {
            const int value = static_cast<int>(phase_[i] >> 1);
            record(value, true);
            return value;
        }
        const int value = draw.call(draw.self);
        record(value, false);
        const int p = std::countr_zero(x_[word][i]);
        U64 gx[W], gz[W];
        for (int w = 0; w < W; ++w) gx[w] = x_[w][i], gz[w] = z_[w][i];
        const U64 phase = (phase_[i] + 2 * static_cast<U64>(value)) & 3, bit = U64{1} << p;
        // See the head of this file: a string with x_p = 1 is multiplied by g, and the old x_p becomes z_p.
        U64 *px = x_[word], *pz = z_[word];
        int hits = 0;
        // The last collapse says whether to expect few strings to multiply. Both ways give the same strings.
        // With three words or more it passes over eights without any, and most have none. With fewer that gains little, and
        // compilers then make slower code of the gates.
        const int step = W < 3 ? count_ : 8;
        if (sparse_)
            for (int e = 0; e < count_; e += step) {
                if constexpr (W >= 3) {
                    U64 any = 0;
                    for (int s = e; s < e + step; ++s) any |= px[s];
                    if (!((any >> p) & 1)) continue;
                }
                for (int s = e; s < e + step; ++s) {
                    hit_[hits] = s;
                    hits += static_cast<int>((px[s] >> p) & 1);
                }
            }
        if (sparse_ && 4 * hits <= count_) {
            for (int k = 0; k < hits; ++k) {
                const int s = hit_[k];
                U64 acc = 0;
                for (int w = 0; w < W; ++w) {
                    acc ^= z_[w][s] & gx[w];
                    x_[w][s] ^= gx[w];
                    z_[w][s] ^= gz[w];
                }
                phase_[s] = (phase_[s] + phase + 2 * odd(acc)) & 3;
            }
            for (int s = 0; s < count_; ++s) pz[s] &= ~bit;
            for (int k = 0; k < hits; ++k) pz[hit_[k]] |= bit;
        } else if constexpr (W == 1) {
            const U64 gx0 = gx[0], gz0 = gz[0];
            U64 many = 0;
            for (int s = 0; s < count_; ++s) {
                const U64 has = (px[s] >> p) & 1, all = U64{0} - has;
                const U64 sign = 2 * odd(pz[s] & gx0);
                px[s] ^= gx0 & all;
                pz[s] = ((pz[s] ^ (gz0 & all)) & ~bit) | (has << p);
                phase_[s] = (phase_[s] + ((phase + sign) & all)) & 3;
                many += has;
            }
            sparse_ = 4 * many <= static_cast<U64>(count_);
        } else {
            // One word of all strings after another, which compilers turn into vectors.
            U64 many = 0;
            for (int s = 0; s < count_; ++s) {
                const U64 has = (px[s] >> p) & 1;
                all_[s] = U64{0} - has;
                many += has;
            }
            sparse_ = 4 * many <= static_cast<U64>(count_);
            std::fill_n(sign_, count_, 0);
            for (int w = 0; w < W; ++w) {
                const U64 gxw = gx[w], gzw = gz[w];
                U64 *xw = x_[w], *zw = z_[w];
                for (int s = 0; s < count_; ++s) {
                    sign_[s] ^= zw[s] & gxw;
                    xw[s] ^= gxw & all_[s];
                    zw[s] ^= gzw & all_[s];
                }
            }
            for (int s = 0; s < count_; ++s) {
                pz[s] = (pz[s] & ~bit) | (all_[s] & bit);
                phase_[s] = (phase_[s] + ((phase + 2 * odd(sign_[s])) & all_[s])) & 3;
            }
        }
        px[h] |= bit;
        for (int w = 0; w < W; ++w) x_[w][i] = z_[w][i] = 0;
        pz[i] = bit;
        phase_[i] = 2 * static_cast<U64>(value);
        return value;
    }

private:
    SDIM_INLINE static U64 odd(U64 v) {
        v ^= v >> 32;
        v ^= v >> 16;
        v ^= v >> 8;
        v ^= v >> 4;
        v ^= v >> 2;
        v ^= v >> 1;
        return v & 1;
    }
    int n_, count_;
    alignas(64) U64 x_[W][128 * W];
    alignas(64) U64 z_[W][128 * W];
    alignas(64) U64 phase_[128 * W];
    alignas(64) U64 all_[128 * W], sign_[128 * W];
    std::int32_t string_[128 * W], hit_[128 * W + 1];
    bool sparse_ = true;
};

template <class State>
SDIM_INLINE void run_on(const FlatOps& ops, const std::uint8_t* live, const ColumnDraw& draw, std::vector<I64>& values,
                     std::vector<std::uint8_t>& deterministic) {
    // GCC's ASan fake stack can put a 64-byte-aligned SmallColumns at
    // offset 32. Use aligned allocation there, keeping the stack checks on.
#if defined(__SANITIZE_ADDRESS__)
    const auto state = std::make_unique<State>(ops.n);
    State& t = *state;
#else
    State t(ops.n);
#endif
    if constexpr (State::kLive)
        for (I64 q = 0; q < ops.n; ++q) t.set_alive(q, live[ops.count + q]);
    const auto record = [&](int value, bool fixed) {
        values.push_back(value);
        deterministic.push_back(fixed);
    };
    SignalWatch watch;
    for (const OpBlock& block : ops.blocks) {
        switch (block.op) {
            case Op::p: case Op::p_inv: case Op::cnot: case Op::cnot_inv: case Op::cz: case Op::cz_inv:
                t.before_products(block.end - block.start);
                break;
            default: break;
        }
        for (I64 i = block.start; i < block.end; ++i) {
            watch.look(20 + ops.n / 8);
            const I64 q = ops.qudits[i];
            const unsigned after = State::kLive ? live[i] : 15;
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

// One function per state and instruction set. What they call in a loop is SDIM_INLINE: a member that is left out
// of line is compiled for the base instruction set. Those of the smallest circuits are SDIM_HOT.
#define SDIM_RUN(name, ...)                                                                                          \
    template <class State>                                                                                           \
    __VA_ARGS__ void name(const FlatOps& ops, const std::uint8_t* live, const ColumnDraw& draw,                      \
                          std::vector<I64>& values, std::vector<std::uint8_t>& deterministic) {                      \
        run_on<State>(ops, live, draw, values, deterministic);                                                       \
    }
SDIM_RUN(run_base, )
SDIM_RUN(small_base, SDIM_HOT)
#if defined(SDIM_COLUMN_X86) && (defined(__GNUC__) || defined(__clang__))
#define SDIM_AVX2 __attribute__((target("avx2,popcnt")))
#define SDIM_AVX2_PEXT __attribute__((target("avx2,bmi,bmi2,popcnt,lzcnt")))
#define SDIM_AVX512 \
    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,bmi,bmi2,popcnt,lzcnt,prefer-vector-width=512")))
SDIM_RUN(run_avx2, SDIM_AVX2)
SDIM_RUN(run_avx2_pext, SDIM_AVX2_PEXT)
SDIM_RUN(run_avx512, SDIM_AVX512)
SDIM_RUN(small_avx2, SDIM_HOT SDIM_AVX2)
SDIM_RUN(small_avx2_pext, SDIM_HOT SDIM_AVX2_PEXT)
SDIM_RUN(small_avx512, SDIM_HOT SDIM_AVX512)
#endif
#undef SDIM_RUN

// The function for an instruction set. Bmi is the state to use where PEXT and the like are.
template <class State, class Bmi>
Run choose(Isa isa, bool pext) {
#if defined(SDIM_COLUMN_X86)
    if (isa == Isa::avx512) return run_avx512<Bmi>;
    if (isa == Isa::avx2) return pext ? run_avx2_pext<Bmi> : run_avx2<State>;
#endif
    (void)isa;
    (void)pext;
    return run_base<State>;
}

SDIM_HOT Run choose_smallest(Isa isa, bool pext) {
    using State = SmallColumns<1>;
#if defined(SDIM_COLUMN_X86)
    if (isa == Isa::avx512) return small_avx512<State>;
    if (isa == Isa::avx2) return pext ? small_avx2_pext<State> : small_avx2<State>;
#endif
    (void)isa;
    (void)pext;
    return small_base<State>;
}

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

SDIM_HOT void column_shot(const FlatOps& ops, const std::uint8_t* live, Isa isa, bool pext, ColumnDraw draw,
                 std::vector<I64>& values, std::vector<std::uint8_t>& deterministic) {
    const Run call = ops.n <= 64              ? choose_smallest(isa, pext)
                     : ops.n <= 128           ? choose<SmallColumns<2>, SmallColumns<2>>(isa, pext)
                     : ops.n <= kSmallColumns ? choose<SmallColumns<3>, SmallColumns<3>>(isa, pext)
                                              : choose<Columns<false>, Columns<true>>(isa, pext);
    call(ops, live, draw, values, deterministic);
}

}  // namespace sdim_native
