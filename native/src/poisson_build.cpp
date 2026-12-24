// The plan of the event sampler (sdim._poisson_build.build_plan) for a model of a prime dimension, from its list
// of mechanisms or from flat arrays. Every array has the bytes of the numba builder, but at q = 2 the entries of a
// source can have another order. They are added bits, so the rows are the same.
//
// docs/noise-events.md defines the tables by exact integers and floors. The numbers here have up to four limbs of 64
// bits. A floor comes from a lower bound of known error, and where that does not decide it, from a product.
#include "numpy_out.hpp"
#include "model_store.hpp"
#include "poisson_rows.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

enum { kKind, kEvery, kValues, kFirst, kBits, kCell, kCount, kThreshold, kRoom, kRank, kRow, kWidth, kEntry };
enum : uint8_t { kFixed, kLine, kSpan, kOnce };
constexpr int kGuideBits = 10, kMaskBits = 4, kFieldRows = 4;

// --------------------------------------------------------------------------
// Whole numbers of 64-bit limbs, the lowest first.

inline void mul_wide(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) {
#if defined(__GNUC__) && defined(__SIZEOF_INT128__)
    const auto p = static_cast<unsigned __int128>(a) * b;
    lo = static_cast<uint64_t>(p);
    hi = static_cast<uint64_t>(p >> 64);
#else
    const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, b0 = b & 0xFFFFFFFFu, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    lo = (mid << 32) | (p00 & 0xFFFFFFFFu);
    hi = a1 * b1 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

inline uint64_t mul_high(uint64_t a, uint64_t b) {
    uint64_t lo, hi;
    mul_wide(a, b, lo, hi);
    return hi;
}

struct Pair {
    uint64_t hi, lo;
};

// floor(x * y / 2**128).
inline Pair mul_high(Pair x, Pair y) {
    uint64_t al, ah, bl, bh, cl, ch;
    mul_wide(x.hi, y.lo, al, ah);
    mul_wide(x.lo, y.hi, bl, bh);
    mul_wide(x.hi, y.hi, cl, ch);
    uint64_t t = mul_high(x.lo, y.lo) + al;
    uint64_t carry = t < al;
    t += bl;
    carry += t < bl;
    uint64_t lo = cl + ah;
    uint64_t hi = ch + (lo < ah);
    lo += bh;
    hi += lo < bh;
    lo += carry;
    hi += lo < carry;
    return {hi, lo};
}

struct Wide {
    static constexpr int kLimbs = 5;
    uint64_t w[kLimbs] = {};

    Wide() = default;
    Wide(uint64_t low) { w[0] = low; }

    void add(const Wide& o) {
        uint64_t carry = 0;
        for (int i = 0; i < kLimbs; ++i) {
            const uint64_t t = w[i] + carry;
            carry = t < carry;
            w[i] = t + o.w[i];
            carry += w[i] < t;
        }
    }

    void subtract(const Wide& o) {
        uint64_t borrow = 0;
        for (int i = 0; i < kLimbs; ++i) {
            const uint64_t t = o.w[i] + borrow;
            borrow = t < borrow;
            borrow += w[i] < t;
            w[i] -= t;
        }
    }

    bool less(const Wide& o) const {
        for (int i = kLimbs - 1; i >= 0; --i) {
            if (w[i] != o.w[i]) {
                return w[i] < o.w[i];
            }
        }
        return false;
    }

    int length() const {
        for (int i = kLimbs - 1; i >= 0; --i) {
            if (w[i]) {
                return 64 * i + 64 - std::countl_zero(w[i]);
            }
        }
        return 0;
    }

    Wide shifted(int left) const {
        Wide out;
        const int limbs = left / 64, bits = left % 64;
        for (int i = kLimbs - 1; i >= limbs; --i) {
            out.w[i] = w[i - limbs] << bits;
            if (bits && i > limbs) {
                out.w[i] |= w[i - limbs - 1] >> (64 - bits);
            }
        }
        return out;
    }

    Pair low() const { return {w[1], w[0]}; }
};

// x * y for x below 2**256.
inline Wide times(const Wide& x, uint64_t y) {
    Wide out;
    uint64_t carry = 0;
    for (int i = 0; i < Wide::kLimbs; ++i) {
        uint64_t lo, hi;
        mul_wide(x.w[i], y, lo, hi);
        out.w[i] = lo + carry;
        carry = hi + (out.w[i] < lo);
    }
    return out;
}

// floor(n / d) for d > 0, by long division with digits of 32 bits (Knuth's algorithm D).
Wide quotient(const Wide& n, const Wide& d) {
    constexpr int kDigits = 2 * Wide::kLimbs;
    const auto digit = [](const Wide& x, int i) { return static_cast<uint32_t>(x.w[i / 2] >> (32 * (i % 2))); };
    const int length = d.length(), dn = (length + 31) / 32, shift = 32 * dn - length;
    Wide out;
    uint32_t v[kDigits], u[kDigits + 1];    // d and n, shifted so that the top bit of v is set
    const Wide shifted = d.shifted(shift);
    for (int i = 0; i < dn; ++i) {
        v[i] = digit(shifted, i);
    }
    for (int i = 0; i <= kDigits; ++i) {
        const uint64_t high = i < kDigits ? digit(n, i) : 0, low = i ? digit(n, i - 1) : 0;
        u[i] = static_cast<uint32_t>(high << shift | (shift ? low >> (32 - shift) : 0));
    }
    int un = kDigits + 1;
    while (un > 1 && u[un - 1] == 0) {
        --un;
    }
    if (un <= kDigits) {
        ++un;       // the digit above the highest one, which is 0
    }
    for (int j = un - dn - 1; j >= 0; --j) {
        const uint64_t top = uint64_t{u[j + dn]} << 32 | u[j + dn - 1];
        uint64_t q = top / v[dn - 1], r = top % v[dn - 1];
        while (q >> 32 || (dn > 1 && q * v[dn - 2] > (r << 32 | u[j + dn - 2]))) {
            --q;
            r += v[dn - 1];
            if (r >> 32) {
                break;
            }
        }
        int64_t borrow = 0;
        uint64_t carry = 0;
        for (int i = 0; i < dn; ++i) {
            carry += q * v[i];
            borrow += static_cast<int64_t>(u[i + j]) - static_cast<int64_t>(carry & 0xFFFFFFFFu);
            u[i + j] = static_cast<uint32_t>(borrow);
            carry >>= 32;
            borrow >>= 32;
        }
        borrow += static_cast<int64_t>(u[j + dn]) - static_cast<int64_t>(carry);
        u[j + dn] = static_cast<uint32_t>(borrow);
        if (borrow < 0) {
            --q;
            carry = 0;
            for (int i = 0; i < dn; ++i) {
                carry += uint64_t{u[i + j]} + v[i];
                u[i + j] = static_cast<uint32_t>(carry);
                carry >>= 32;
            }
            u[j + dn] += static_cast<uint32_t>(carry);
        }
        out.w[j / 2] |= q << (32 * (j % 2));
    }
    return out;
}

// --------------------------------------------------------------------------
// The rates of a probability, and the sources.

struct Three {
    uint64_t w[3];
};

inline Three plus(const Three& x, const Three& y) {
    Three t;
    t.w[0] = x.w[0] + y.w[0];
    uint64_t carry = t.w[0] < y.w[0];
    t.w[1] = x.w[1] + carry;
    carry = t.w[1] < carry;
    t.w[1] += y.w[1];
    carry += t.w[1] < y.w[1];
    t.w[2] = x.w[2] + y.w[2] + carry;
    return t;
}

inline Three times(const Three& x, uint32_t n) {
    Three t;
    uint64_t high;
    mul_wide(x.w[0], n, t.w[0], high);
    uint64_t low = high;
    mul_wide(x.w[1], n, t.w[1], high);
    t.w[1] += low;
    low = high + (t.w[1] < low);
    t.w[2] = x.w[2] * n + low;
    return t;
}

// The distinct probabilities of a model, in the order of their first mechanism.
struct Probabilities {
    std::vector<double> value;
    std::vector<int32_t> slot = std::vector<int32_t>(64, -1);

    int32_t index(double p) {
        const uint64_t bits = std::bit_cast<uint64_t>(p);
        if (!value.empty() && std::bit_cast<uint64_t>(value[last_]) == bits) {
            return last_;
        }
        size_t at = hash(bits);
        while (slot[at] >= 0 && std::bit_cast<uint64_t>(value[static_cast<size_t>(slot[at])]) != bits) {
            at = (at + 1) & (slot.size() - 1);
        }
        if (slot[at] < 0) {
            slot[at] = static_cast<int32_t>(value.size());
            value.push_back(p);
            last_ = slot[at];
            if (2 * value.size() > slot.size()) {
                slot.assign(2 * slot.size(), -1);
                for (size_t i = 0; i < value.size(); ++i) {
                    size_t to = hash(std::bit_cast<uint64_t>(value[i]));
                    while (slot[to] >= 0) {
                        to = (to + 1) & (slot.size() - 1);
                    }
                    slot[to] = static_cast<int32_t>(i);
                }
            }
            return last_;
        }
        return last_ = slot[at];
    }

private:
    size_t hash(uint64_t bits) const { return (bits * 0x9E3779B97F4A7C15ull >> 32) & (slot.size() - 1); }
    int32_t last_ = 0;
};

struct Source {
    int64_t entry;      // its first entry, and its number of them
    int32_t entries;
    int32_t rate;       // of its probability until every source is read, then in the list of all rates. -1 for none
    int32_t target;     // the smallest
    int32_t row;        // its first row, if it is listed
    int32_t rank;
    int32_t set = -1;   // of choices
    uint8_t kind = kSpan;
    bool every = false;     // one event in every shot
    bool listed = false;    // its entries are terms, not masks
    bool tabled = false;
};

// What a mechanism with a table adds, for each source: the kind, the sum of rows of a FIXED source as bits, and the
// rate. Mechanisms of equal tables and equal responses share it.
struct Part {
    uint8_t kind;
    bool every;
    uint64_t element;
    int32_t rate, set;
};

// An array of numbers that grows. A large one moves to a larger place without a copy where realloc can do that.
template <class T>
struct Grow {
    struct Free {
        void operator()(T* at) const { std::free(at); }
    };
    std::unique_ptr<T[], Free> p;
    size_t n = 0, room = 0;

    // Room for `more` values past the end.
    T* need(size_t more) {
        if (room - n < more) {
            const size_t larger = std::max(2 * room, n + more);
            void* made = std::realloc(p.get(), larger * sizeof(T));
            if (made == nullptr) {
                throw std::bad_alloc();
            }
            static_cast<void>(p.release());
            p.reset(static_cast<T*>(made));
            room = larger;
        }
        return p.get() + n;
    }
};

struct Term {
    int32_t target;
    int32_t value;
};

// What depends on q > 2 alone. It is kept for the next model, which often has the same q.
struct Residues {
    static constexpr size_t kEntries = 8;

    // The generators of most mechanisms have a few entries, all 1 or q - 1, and the mechanisms of a model have few shapes:
    // the order of the targets, the signs and the ends of the rows. This is the reduced form of a shape.
    struct Shape {
        uint64_t order, rest;
        int32_t entries, rank;
        int32_t end[kFieldRows];            // of each row
        uint8_t from[2 * kEntries];         // the entry of the generators with the target
        uint64_t value[2 * kEntries];       // in the high half
    };

    uint64_t q = 0;
    std::vector<uint64_t> scaled;           // v 2**32 mod q in the high half, or empty
    uint64_t computed = 0;                  // entries of the model made without `scaled`
    std::vector<Shape> shapes;
    std::array<int16_t, 1024> at;           // of a shape by its hash, or -1

    void start(uint64_t of) {
        computed = 0;       // each model counts on its own
        if (q == of) {
            return;
        }
        q = 0;      // until all is done
        shapes.clear();
        at.fill(-1);
        scaled.clear();
        q = of;
    }

    uint64_t entry(int32_t target, uint64_t v) {
        return (scaled.empty() ? scale(v) : scaled[v]) | static_cast<uint32_t>(target);
    }

    // At a small q this makes the table once it has made q values, so a small model does not pay for it.
    uint64_t scale(uint64_t v) {
        if (q <= 4096 && computed++ == q) {
            std::vector<uint64_t> all(q);
            for (uint64_t u = 0; u < q; ++u) {
                all[u] = (u << 32) % q << 32;
            }
            scaled.swap(all);
        }
        return (v << 32) % q << 32;
    }
};

// The generators of a mechanism while they are read, as far as they decide its shape.
struct Small {
    int32_t target[Residues::kEntries];
    uint32_t one = 0, minus = 0, ends = 0;  // the entries 1 and q - 1, and the end of each row
    uint64_t outside = 0;                   // the top bit is set if a target is outside the model

    Small() { std::fill(target, target + Residues::kEntries, INT32_MAX); }

    void add(size_t i, int64_t to, int64_t v, int64_t last, int64_t width) {
        one |= static_cast<uint32_t>(v == 1) << (i & 31);
        minus |= static_cast<uint32_t>(v == last) << (i & 31);
        outside |= static_cast<uint64_t>(to) | (static_cast<uint64_t>(width - 1) - static_cast<uint64_t>(to));
        target[i % Residues::kEntries] = static_cast<int32_t>(to);
    }

    void end_row(size_t n) { ends |= uint32_t{1} << (n & 31); }

#if defined(__SSE2__)
    // add() for the first n entries, up to kEntries, of arrays with room for kEntries. No branch depends on n.
    void add_all(size_t n, const int64_t* to, const int64_t* v, int64_t last, int64_t width) {
        const auto halves = [](const int64_t* at, __m128i& low, __m128i& high) {
            const __m128 a = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(at)));
            const __m128 b = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(at + 2)));
            low = _mm_castps_si128(_mm_shuffle_ps(a, b, 0x88));
            high = _mm_castps_si128(_mm_shuffle_ps(a, b, 0xDD));
        };
        const __m128i count = _mm_set1_epi32(static_cast<int>(n)), zero = _mm_setzero_si128();
        const __m128i ones = _mm_set1_epi32(1), lasts = _mm_set1_epi32(static_cast<int32_t>(last));
        const __m128i most = _mm_set1_epi32(INT32_MAX), widths = _mm_set1_epi32(static_cast<int32_t>(width));
        __m128i lane = _mm_setr_epi32(0, 1, 2, 3), wrong = zero;
        for (int k = 0; k < 8; k += 4) {
            const __m128i in = _mm_cmpgt_epi32(count, lane);
            __m128i low, high;
            halves(v + k, low, high);
            const __m128i good = _mm_and_si128(in, _mm_cmpeq_epi32(high, zero));
            const auto bits = [&](__m128i x) {
                return static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(_mm_and_si128(good, x)))) << k;
            };
            one |= bits(_mm_cmpeq_epi32(low, ones));
            minus |= bits(_mm_cmpeq_epi32(low, lasts));
            halves(to + k, low, high);
            // Not below the width, which is below 2**31, or negative, or with a high half.
            const __m128i fits = _mm_andnot_si128(_mm_cmpgt_epi32(zero, low),
                                                  _mm_and_si128(_mm_cmpgt_epi32(widths, low), _mm_cmpeq_epi32(high, zero)));
            wrong = _mm_or_si128(wrong, _mm_andnot_si128(fits, in));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(target + k),
                             _mm_or_si128(_mm_and_si128(in, low), _mm_andnot_si128(in, most)));
            lane = _mm_add_epi32(lane, _mm_set1_epi32(4));
        }
        outside |= static_cast<uint64_t>(_mm_movemask_epi8(wrong) != 0) << 63;
    }
#endif

    // Whether these are n entries, 1 to kEntries, all 1 or q - 1, with targets of the model.
    bool has_shape(size_t n) const {
        return n - 1 < Residues::kEntries && (one | minus) == (uint32_t{1} << n) - 1 && outside >> 63 == 0;
    }
};

// Bit 8 j + i tells whether t[j] < t[i], so equal numbers have the same order.
inline uint64_t order_bits(const int32_t* t) {
    uint64_t bits = 0;
#if defined(__SSE2__)
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t));
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t + 4));
    const auto row = [&](int j) {
        const __m128i x = _mm_set1_epi32(t[j]);
        return _mm_packs_epi32(_mm_cmpgt_epi32(a, x), _mm_cmpgt_epi32(b, x));
    };
    for (int j = 0; j < 8; j += 2) {
        bits |= static_cast<uint64_t>(_mm_movemask_epi8(_mm_packs_epi16(row(j), row(j + 1)))) << (8 * j);
    }
#else
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 8; ++i) {
            bits |= static_cast<uint64_t>(t[j] < t[i]) << (8 * j + i);
        }
    }
#endif
    return bits;
}

struct Names {
    PyObject *probability = nullptr, *generators = nullptr, *table = nullptr;

    bool ok() {
        if (probability == nullptr) {
            probability = PyUnicode_InternFromString("probability");
            generators = PyUnicode_InternFromString("generators");
            table = PyUnicode_InternFromString("table");
        }
        if (probability && generators && table) {
            return true;
        }
        PyErr_Clear();
        return false;
    }
};

Names names;

bool exact_int(PyObject* value, int64_t& out) {
    if (!PyLong_CheckExact(value)) {
        return false;
    }
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_LIMITED_API)
    auto* integer = reinterpret_cast<PyLongObject*>(value);
    if (PyUnstable_Long_IsCompact(integer)) {
        out = static_cast<int64_t>(PyUnstable_Long_CompactValue(integer));
        return true;
    }
#endif
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = v;
    return true;
}

uint64_t inverse_mod(uint64_t a, uint64_t q) {
    if (a == q - 1) {
        return a;
    }
    int64_t r0 = static_cast<int64_t>(q), r1 = static_cast<int64_t>(a), t0 = 0, t1 = 1;
    while (r1 > 1) {
        const int64_t k = r0 / r1;
        std::swap(r0 -= k * r1, r1);
        std::swap(t0 -= k * t1, t1);
    }
    return static_cast<uint64_t>(t1 < 0 ? t1 + static_cast<int64_t>(q) : t1);
}

// The large arrays of a Model. A thread keeps them for its next model, since new pages from the system cost more than
// reading a model of ten thousand mechanisms again.
struct Buffers {
    static constexpr size_t kMostBytes = size_t{1} << 22;   // of all that a thread keeps
    std::vector<Source> sources;
    Grow<uint32_t> masks;
    Grow<uint64_t> terms;
    Grow<int32_t> row_end;

    static Buffers& kept() {
        thread_local Buffers buffers;
        return buffers;
    }
    size_t bytes() const {
        return sources.capacity() * sizeof(Source) + masks.room * sizeof(uint32_t) + terms.room * sizeof(uint64_t) +
               row_end.room * sizeof(int32_t);
    }
    void clear() {
        sources.clear();
        masks.n = terms.n = row_end.n = 0;
    }
};

// The sources of a model. read() is false for a model that the Python builder takes.
class Model {
public:
    Probabilities probabilities;

private:
    // Taken from the thread, not shared: a call of Python in the middle can make another plan.
    Buffers buffers_ = std::exchange(Buffers::kept(), Buffers{});

public:
    std::vector<Source>& sources = buffers_.sources;
    Grow<uint32_t>& masks = buffers_.masks;     // q = 2: target * 16 + the rows of the source that have it
    // The rows of the listed sources, by target, as the entries of the plan at q > 2, and the targets at q = 2.
    Grow<uint64_t>& terms = buffers_.terms;
    Grow<int32_t>& row_end = buffers_.row_end;  // of each row of the listed sources, in `terms`
    std::vector<Three> table_rates;

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model() {
        if (buffers_.bytes() <= Buffers::kMostBytes) {
            buffers_.clear();
            Buffers::kept() = std::move(buffers_);
        }
    }

    // table_index(table) numbers the distinct tables. table_parts(index, rank, responses) gives the parts of a
    // mechanism, as tuples of a kind, whether every shot has an event, an element, three limbs of a rate and a set.
    // `responses` has a tuple for each generator, in terms of the rows.
    Model(uint64_t q, int64_t width, nb::handle table_index, nb::handle table_parts)
        : q_(q), width_(width), table_index_(table_index), table_parts_(table_parts) {
        if (q > 2) {
            thread_local Residues kept;
            kept.start(q);
            residues_ = &kept;
        }
    }

    // Mechanism i has the generators first[i] .. first[i + 1] - 1, and generator g the entries
    // offset[g] .. offset[g + 1] - 1.
    bool read(size_t n, const double* probability, const int64_t* first, const int64_t* offset, const int64_t* target,
              const int64_t* value, const int64_t* table, const std::vector<nb::object>& tables) {
        if (!start(n)) {
            return false;
        }
        if (q_ == 2 && table == nullptr) {
            return read_bits(n, probability, first, offset, target, value);
        }
        const auto last = static_cast<int64_t>(q_ - 1);
        [[maybe_unused]] const int64_t end = offset[first[n]];
        for (size_t i = 0; i < n; ++i) {
            const auto r = static_cast<size_t>(first[i + 1] - first[i]);
            nb::handle of;
            if (table && table[i] >= 0) {
                of = tables[static_cast<size_t>(table[i])];
            }
            const int64_t* row = offset + first[i];
            const auto entries = static_cast<size_t>(row[r] - row[0]);
            Small small;
            if (q_ != 2 && entries <= Residues::kEntries) {
#if defined(__SSE2__)
                const bool room = row[0] + static_cast<int64_t>(Residues::kEntries) <= end;
                if (room) {
                    small.add_all(entries, target + row[0], value + row[0], last, width_);
                }
#else
                constexpr bool room = false;
#endif
                for (size_t e = room ? entries : 0; e < entries; ++e) {
                    const auto at = row[0] + static_cast<int64_t>(e);
                    small.add(e, target[at], value[at], last, width_);
                }
                for (size_t g = 1; g <= r; ++g) {
                    small.end_row(static_cast<size_t>(row[g] - row[0]));
                }
            }
            if (!add(probability[i], r, row, target, value, of, small)) {
                return false;
            }
        }
        return true;
    }

    bool read(PyObject* list, PyTypeObject* type) {
        const auto n = static_cast<size_t>(PyList_GET_SIZE(list));
        const getattrofunc get = type->tp_getattro;
        if (get == nullptr || !start(n)) {
            return false;
        }
        const auto last = static_cast<int64_t>(q_ - 1);
        std::vector<int64_t> offset(8), target(32), value(32);      // of one mechanism
        for (size_t i = 0; i < n; ++i) {
            // Reading a field can run Python code that changes the list, so it is read again for each mechanism.
            if (static_cast<size_t>(PyList_GET_SIZE(list)) != n) {
                return false;
            }
            PyObject* mechanism = PyList_GET_ITEM(list, static_cast<Py_ssize_t>(i));
            if (Py_TYPE(mechanism) != type) {
                return false;
            }
            const nb::object hold = nb::borrow(mechanism);
            const nb::object p = nb::steal(get(mechanism, names.probability));
            const nb::object table = nb::steal(get(mechanism, names.table));
            const nb::object generators = nb::steal(get(mechanism, names.generators));
            if (!p.is_valid() || !table.is_valid() || !generators.is_valid()) {
                PyErr_Clear();
                return false;
            }
            if (!PyFloat_CheckExact(p.ptr()) || !PyList_CheckExact(generators.ptr())) {
                return false;
            }
            const auto r = static_cast<size_t>(PyList_GET_SIZE(generators.ptr()));
            if (offset.size() <= r) {
                offset.resize(2 * r + 2);
            }
            Small small;
            size_t end = 0;
            for (size_t g = 0; g < r; ++g) {
                PyObject* generator = PyList_GET_ITEM(generators.ptr(), static_cast<Py_ssize_t>(g));
                if (!PyDict_CheckExact(generator)) {
                    return false;
                }
                const size_t most = end + static_cast<size_t>(PyDict_GET_SIZE(generator));
                if (most > target.size()) {
                    target.resize(2 * most);
                    value.resize(2 * most);
                }
                Py_ssize_t at = 0;
                PyObject *key, *item;
                for (; end < most; ++end) {
                    int64_t t, v;
                    if (!PyDict_Next(generator, &at, &key, &item) || !exact_int(key, t) || !exact_int(item, v)) {
                        return false;
                    }
                    target[end] = t;
                    value[end] = v;
                    if (q_ != 2) {
                        small.add(end, t, v, last, width_);
                    }
                }
                small.end_row(end);
                offset[g + 1] = static_cast<int64_t>(end);
            }
            if (!add(PyFloat_AS_DOUBLE(p.ptr()), r, offset.data(), target.data(), value.data(),
                     table.is_none() ? nb::handle() : nb::handle(table), small)) {
                return false;
            }
        }
        return true;
    }

private:
    bool start(size_t n) {
        if (n > INT32_MAX) {
            return false;
        }
        sources.reserve(n);
        if (q_ == 2) {
            seen_.assign(static_cast<size_t>(width_), -1);
            place_.resize(static_cast<size_t>(width_));
        }
        return true;
    }

    bool add(double probability, size_t r, const int64_t* offset, const int64_t* target, const int64_t* value,
             nb::handle table, const Small& small) {
        if (terms.n > INT32_MAX - 24 || row_end.n > INT32_MAX - kFieldRows) {
            return false;
        }
        if (table.is_valid()) {
            return add_any(-1, r, offset, target, value, table);
        }
        if (!(probability >= 0.0 && probability <= 1.0)) {
            return false;
        }
        const int32_t which = probabilities.index(probability);
        if (q_ == 2) {
            return r <= kFieldRows ? add_qubit(which, r, offset, target, value)
                                   : add_any(which, r, offset, target, value, table);
        }
        return add_shape(which, r, offset, target, value, small);
    }

    // `read` at q = 2 for a model without tables.
    bool read_bits(size_t n, const double* probability, const int64_t* first, const int64_t* offset,
                   const int64_t* target, const int64_t* value) {
        // One more than the entries, since the short way below writes a place that it may not keep.
        masks.need(static_cast<size_t>(offset[first[n]]) + 1);
        const auto width = static_cast<uint64_t>(width_);
        double last = -1.0;
        int32_t which = -1;
        for (size_t i = 0; i < n; ++i) {
            const double p = probability[i];
            if (p != last || which < 0) {
                if (!(p >= 0.0 && p <= 1.0)) {
                    return false;
                }
                which = probabilities.index(p);
                last = p;
            }
            const int64_t* row = offset + first[i];
            const int64_t r = first[i + 1] - first[i];
            if (r == 1 || r == 2) {
                // One or two generators with one or two entries each, of different targets and odd coefficients.
                const int64_t n1 = row[1] - row[0], n2 = r == 2 ? row[2] - row[1] : 1;
                if (((n1 - 1) | (n2 - 1)) >> 1 == 0) {
                    const int64_t *t1 = target + row[0], *v1 = value + row[0];
                    uint32_t* out = masks.p.get() + masks.n;
                    const auto a = static_cast<uint64_t>(t1[0]), b = static_cast<uint64_t>(t1[n1 - 1]);
                    bool good = a < width && b < width && (v1[0] & v1[n1 - 1] & 1) != 0 && (n1 == 1) == (a == b);
                    uint64_t least = std::min(a, b);
                    out[0] = static_cast<uint32_t>(a) << kMaskBits | 1u;
                    uint32_t second = static_cast<uint32_t>(b) << kMaskBits | 1u;
                    int32_t found = static_cast<int32_t>(n1), rank = 1;
                    if (r == 1) {
                        out[n1 - 1] = second;
                    } else if (good) {
                        const int64_t *t2 = target + row[1], *v2 = value + row[1];
                        const auto c = static_cast<uint64_t>(t2[0]), d = static_cast<uint64_t>(t2[n2 - 1]);
                        good = c < width && d < width && (v2[0] & v2[n2 - 1] & 1) != 0 && (n2 == 1) == (c == d);
                        least = std::min(least, std::min(c, d));
                        // The entries of the first generator with 3 for a target of both, then the other targets with 2.
                        const bool two = n2 == 2, in_a = a == c || a == d, in_b = b == c || b == d;
                        out[0] |= static_cast<uint32_t>(in_a) << 1;
                        second |= static_cast<uint32_t>(in_b) << 1;
                        out[n1 - 1] = second;
                        out[found] = static_cast<uint32_t>(c) << kMaskBits | 2u;
                        found += c != a && c != b;
                        out[found] = static_cast<uint32_t>(d) << kMaskBits | 2u;
                        found += two && d != a && d != b;
                        // Two equal generators are the only ones of rank 1.
                        rank = 1 + !(n1 == n2 && in_a && in_b);
                        if (rank == 1) {
                            out[0] &= ~2u;
                            out[n1 - 1] &= ~2u;
                        }
                    }
                    if (good) {
                        sources.push_back({static_cast<int64_t>(masks.n), found, which, static_cast<int32_t>(least), 0, rank});
                        masks.n += static_cast<size_t>(found);
                        continue;
                    }
                }
            }
            if (!(r <= static_cast<int64_t>(kFieldRows)
                      ? add_qubit(which, static_cast<size_t>(r), row, target, value)
                      : add(p, static_cast<size_t>(r), row, target, value, nb::handle(), Small()))) {
                return false;
            }
        }
        return true;
    }

    bool outside(int64_t target) const { return static_cast<uint64_t>(target) >= static_cast<uint64_t>(width_); }

    bool add_qubit(int32_t which, size_t r, const int64_t* offset, const int64_t* target, const int64_t* value) {
        const size_t begin = masks.n;
        const int32_t stamp = ++stamp_;
        int32_t least = INT32_MAX;
        uint32_t* out = masks.need(static_cast<size_t>(offset[r] - offset[0])) - masks.n;
        for (size_t g = 0; g < r; ++g) {
            for (int64_t e = offset[g]; e < offset[g + 1]; ++e) {
                if (outside(target[e])) {
                    return false;
                }
                if ((value[e] & 1) == 0) {
                    continue;
                }
                const auto to = static_cast<size_t>(target[e]);
                if (seen_[to] != stamp) {
                    seen_[to] = stamp;
                    place_[to] = masks.n;
                    out[masks.n++] = static_cast<uint32_t>(to) << kMaskBits;
                    least = std::min(least, static_cast<int32_t>(to));
                }
                out[place_[to]] ^= 1u << g;
            }
        }
        if (masks.n == begin) {
            return true;    // no effect
        }
        // The masks are the columns of the generators. In echelon form their lowest bits are the first
        // independent generators.
        uint32_t basis[kFieldRows] = {};
        size_t rank = 0;
        for (size_t i = begin; i < masks.n && rank < r; ++i) {
            uint32_t x = out[i] & 15u;
            while (x) {
                const int p = std::countr_zero(x);
                if (basis[p] == 0) {
                    basis[p] = x;
                    ++rank;
                    break;
                }
                x ^= basis[p];
            }
        }
        if (rank < r) {
            for (size_t i = begin; i < masks.n; ++i) {
                uint32_t y = 0;
                int k = 0;
                for (size_t p = 0; p < r; ++p) {
                    if (basis[p]) {
                        y |= (out[i] >> p & 1u) << k++;
                    }
                }
                out[i] = (out[i] & ~15u) | y;
            }
        }
        sources.push_back({static_cast<int64_t>(begin), static_cast<int32_t>(masks.n - begin), which, least, 0,
                           static_cast<int32_t>(rank)});
        return true;
    }

    void add_end() {
        *row_end.need(1) = static_cast<int32_t>(terms.n);
        ++row_end.n;
    }

    // Generators at q > 2 without a table.
    bool add_shape(int32_t which, size_t r, const int64_t* offset, const int64_t* target, const int64_t* value,
                   const Small& small) {
        constexpr size_t kEntries = Residues::kEntries;
        const auto general = [&] {
            return add_reduced(which, r, offset, target, value) ||
                   add_any(which, r, offset, target, value, nb::handle());
        };
        if (!small.has_shape(static_cast<size_t>(offset[r] - offset[0]))) {
            return general();
        }
        const int32_t* t = small.target;
        const uint64_t order = order_bits(t), rest = uint64_t{small.ends} << 32 | small.minus;
        std::vector<Residues::Shape>& shapes = residues_->shapes;
        size_t at = (order ^ rest * 0xD6E8FEB86659FD93ull) * 0x9E3779B97F4A7C15ull >> 54;
        int16_t which_shape;
        while ((which_shape = residues_->at[at]) >= 0 &&
               ((shapes[static_cast<size_t>(which_shape)].order ^ order) |
                (shapes[static_cast<size_t>(which_shape)].rest ^ rest))) {
            at = (at + 1) % residues_->at.size();
        }
        if (which_shape < 0) {
            const size_t before = sources.size();
            const bool done = general();
            if (done && sources.size() > before && 2 * shapes.size() < residues_->at.size() &&
                keep_shape(order, rest, t)) {
                residues_->at[at] = static_cast<int16_t>(shapes.size() - 1);
            }
            return done;
        }
        const Residues::Shape& s = shapes[static_cast<size_t>(which_shape)];
        sources.push_back({static_cast<int64_t>(terms.n), s.entries, which, t[s.from[0]],
                           static_cast<int32_t>(row_end.n), s.rank});
        sources.back().listed = true;
        // Whole arrays, whose length the processor can predict.
        uint64_t* out = terms.need(2 * kEntries);
        const size_t whole = s.entries > static_cast<int32_t>(kEntries) ? 2 * kEntries : kEntries;
        for (size_t i = 0; i < whole; ++i) {
            out[i] = s.value[i] | static_cast<uint32_t>(t[s.from[i]]);
        }
        int32_t* end = row_end.need(kFieldRows);
        for (size_t p = 0; p < kFieldRows; ++p) {
            end[p] = static_cast<int32_t>(terms.n) + s.end[p];
        }
        terms.n += static_cast<size_t>(s.entries);
        row_end.n += static_cast<size_t>(s.rank);
        return true;
    }

    // Keeps the last source as the reduced form of a shape with the targets t. False if it is too large.
    bool keep_shape(uint64_t order, uint64_t rest, const int32_t* t) {
        constexpr size_t kEntries = Residues::kEntries;
        const Source& made = sources.back();
        if (made.rank > static_cast<int32_t>(kFieldRows) || made.entries > static_cast<int32_t>(2 * kEntries)) {
            return false;
        }
        Residues::Shape s{};
        s.order = order;
        s.rest = rest;
        s.entries = made.entries;
        s.rank = made.rank;
        for (int32_t i = 0; i < made.entries; ++i) {
            const uint64_t x = terms.p[static_cast<size_t>(made.entry + i)];
            s.from[i] = static_cast<uint8_t>(std::find(t, t + kEntries, static_cast<int32_t>(x)) - t);
            s.value[i] = x >> 32 << 32;
        }
        for (int32_t p = 0; p < made.rank; ++p) {
            s.end[p] = row_end.p[static_cast<size_t>(made.row + p)] - static_cast<int32_t>(made.entry);
        }
        residues_->shapes.push_back(s);
        return true;
    }

    // Appends the rows of up to kFieldRows generators that need no elimination: the smallest target of each is in no
    // other. The rows only have to be scaled and sorted then. False, with nothing appended, for other generators.
    bool add_reduced(int32_t which, size_t r, const int64_t* offset, const int64_t* target, const int64_t* value) {
        const auto q = static_cast<int64_t>(q_);
        const auto most = static_cast<size_t>(offset[r] - offset[0]);
        if (r > kFieldRows || most > 24) {
            return false;
        }
        Term read[24];
        size_t end[kFieldRows + 1] = {}, order[kFieldRows], rows = 0, n = 0;
        for (size_t g = 0; g < r; ++g) {
            const size_t begin = n;
            for (int64_t e = offset[g]; e < offset[g + 1]; ++e) {
                int64_t v = value[e];
                if (outside(target[e])) {
                    return false;
                }
                if (v < 0 || v >= q) {
                    v %= q;
                    v += v < 0 ? q : 0;
                }
                if (v == 0) {
                    continue;
                }
                const Term x{static_cast<int32_t>(target[e]), static_cast<int32_t>(v)};
                size_t j = n++;
                for (; j > begin && read[j - 1].target > x.target; --j) {
                    read[j] = read[j - 1];
                }
                read[j] = x;
            }
            if (n > begin) {
                size_t k = rows++;
                for (; k > 0 && read[end[order[k - 1]]].target > read[begin].target; --k) {
                    order[k] = order[k - 1];
                }
                order[k] = rows - 1;
                end[rows] = n;
            }
        }
        for (size_t p = 0; rows > 1 && p < rows; ++p) {
            int same = 0;
            for (size_t i = 0; i < n; ++i) {
                same += read[i].target == read[end[p]].target;
            }
            if (same > 1) {
                return false;
            }
        }
        if (rows == 0) {
            return true;
        }
        Source made{static_cast<int64_t>(terms.n), static_cast<int32_t>(n), which, read[end[order[0]]].target,
                    static_cast<int32_t>(row_end.n), static_cast<int32_t>(rows)};
        uint64_t* out = terms.need(n);
        for (size_t p = 0; p < rows; ++p) {
            const Term* from = read + end[order[p]];
            const size_t size = end[order[p] + 1] - end[order[p]];
            const auto lead = static_cast<uint64_t>(from[0].value);
            const uint64_t scale = lead == 1 ? 1 : inverse_mod(lead, q_);
            for (size_t i = 0; i < size; ++i) {
                *out++ = residues_->entry(from[i].target, times(static_cast<uint64_t>(from[i].value), scale));
            }
            terms.n += size;
            add_end();
        }
        made.listed = true;
        sources.push_back(made);
        return true;
    }

    // Any mechanism. Without a table its rows are the reduced row echelon form of the generators at q > 2, and the
    // first independent ones at q = 2. With a table they are the reduced form at every q.
    bool add_any(int32_t which, size_t r, const int64_t* offset, const int64_t* target, const int64_t* value,
                 nb::handle table) {
        const auto q = static_cast<int64_t>(q_);
        read_.clear();
        for (size_t g = 0; g < r; ++g) {
            for (int64_t e = offset[g]; e < offset[g + 1]; ++e) {
                if (outside(target[e])) {
                    return false;
                }
                int64_t v = value[e];
                if (v < 0 || v >= q) {
                    v %= q;
                    v += v < 0 ? q : 0;
                }
                if (v) {
                    read_.push_back({static_cast<int32_t>(target[e]), static_cast<int32_t>(g), static_cast<uint64_t>(v)});
                }
            }
        }
        const size_t n = read_.size();
        if (n == 0) {
            return true;
        }
        // By target. Most mechanisms have a few entries.
        if (n <= 24) {
            for (size_t i = 1; i < n; ++i) {
                const Read x = read_[i];
                size_t j = i;
                for (; j > 0 && read_[j - 1].target > x.target; --j) {
                    read_[j] = read_[j - 1];
                }
                read_[j] = x;
            }
        } else {
            std::sort(read_.begin(), read_.end(), [](const Read& a, const Read& b) {
                return a.target != b.target ? a.target < b.target : a.row < b.row;
            });
        }
        columns_.clear();
        for (const Read& x : read_) {
            if (columns_.empty() || columns_.back() != x.target) {
                columns_.push_back(x.target);
            }
        }
        const size_t w = columns_.size();
        if (r > SIZE_MAX / 64 / w || r * w > size_t{1} << 28) {
            return false;
        }
        matrix_.assign(r * w, 0);
        size_t c = 0;
        for (const Read& x : read_) {
            c += columns_[c] != x.target;
            matrix_[static_cast<size_t>(x.row) * w + c] = x.value;
        }
        if (table.is_valid()) {
            original_ = matrix_;
            return add_parts(parts(table, r, w, reduce(r, w)), w);
        }
        const size_t rank = q_ == 2 ? independent(r, w) : reduce(r, w);
        if (q_ == 2 && rank <= kFieldRows) {
            add_masks(rank, w, which, false);
        } else {
            add_rows(rank, w, which);
        }
        return true;
    }

    // Appends the first rank rows of the matrix as a listed source.
    Source& add_rows(size_t rank, size_t w, int32_t rate) {
        Source made{static_cast<int64_t>(terms.n), 0, rate, INT32_MAX, static_cast<int32_t>(row_end.n),
                    static_cast<int32_t>(rank)};
        for (size_t p = 0; p < rank; ++p) {
            uint64_t* out = terms.need(w);
            for (size_t i = 0; i < w; ++i) {
                const uint64_t v = matrix_[p * w + i];
                if (v) {
                    *out++ = q_ == 2 ? static_cast<uint32_t>(columns_[i]) : residues_->entry(columns_[i], v);
                    ++terms.n;
                    made.target = std::min(made.target, columns_[i]);
                }
            }
            add_end();
        }
        made.entries = static_cast<int32_t>(static_cast<int64_t>(terms.n) - made.entry);
        made.listed = true;
        sources.push_back(made);
        return sources.back();
    }

    // Appends the first rank rows as a source with masks, or with `sum` the sum of the rows in the bits of `element`.
    Source& add_masks(size_t rank, size_t w, int32_t rate, bool sum, uint64_t element = 0) {
        Source made{static_cast<int64_t>(masks.n), 0, rate, INT32_MAX, 0, sum ? 1 : static_cast<int32_t>(rank)};
        uint32_t* out = masks.need(w);
        for (size_t i = 0; i < w; ++i) {
            uint32_t mask = 0;
            for (size_t p = 0; p < rank; ++p) {
                const auto bit = static_cast<uint32_t>(matrix_[p * w + i]);
                mask ^= sum ? bit & static_cast<uint32_t>(element >> p) : bit << p;
            }
            if (mask) {
                *out++ = static_cast<uint32_t>(columns_[i]) << kMaskBits | mask;
                ++masks.n;
                made.target = std::min(made.target, columns_[i]);
            }
        }
        made.entries = static_cast<int32_t>(static_cast<int64_t>(masks.n) - made.entry);
        sources.push_back(made);
        return sources.back();
    }

    // The parts of a mechanism whose matrix is reduced to `rank` rows with the pivots pivot_.
    const std::vector<Part>& parts(nb::handle table, size_t r, size_t w, size_t rank) {
        rank_ = rank;
        auto known = std::find_if(tables_.rbegin(), tables_.rend(),
                                  [&](const auto& t) { return t.first.ptr() == table.ptr(); });
        if (known == tables_.rend()) {
            tables_.emplace_back(nb::borrow(table), nb::cast<uint64_t>(table_index_(table)));
            known = tables_.rbegin();
        }
        // The value of a generator at the pivot of a row is its coefficient of that row.
        key_.assign({known->second, r, rank});
        for (size_t g = 0; g < r; ++g) {
            for (size_t p = 0; p < rank; ++p) {
                key_.push_back(original_[g * w + pivot_[p]]);
            }
        }
        const auto found = recipes_.find(key_);
        if (found != recipes_.end()) {
            return found->second;
        }
        nb::list responses;
        for (size_t g = 0; g < r; ++g) {
            nb::list row;
            for (size_t p = 0; p < rank; ++p) {
                row.append(key_[3 + g * rank + p]);
            }
            responses.append(nb::tuple(row));
        }
        std::vector<Part> made;
        for (nb::handle part : table_parts_(known->second, rank, responses)) {
            made.push_back({nb::cast<uint8_t>(part[0]), nb::cast<bool>(part[1]), nb::cast<uint64_t>(part[2]),
                            static_cast<int32_t>(table_rates.size()), nb::cast<int32_t>(part[6])});
            table_rates.push_back({{nb::cast<uint64_t>(part[3]), nb::cast<uint64_t>(part[4]),
                                    nb::cast<uint64_t>(part[5])}});
        }
        return recipes_.emplace(key_, std::move(made)).first->second;
    }

    bool add_parts(const std::vector<Part>& all, size_t w) {
        for (const Part& part : all) {
            Source& made = part.kind == kFixed ? add_masks(rank_, w, part.rate, true, part.element)
                                               : add_rows(rank_, w, part.rate);
            made.kind = part.kind;
            made.every = part.every;
            made.set = part.set;
            made.tabled = true;
        }
        return true;
    }

    // Moves the rows of the matrix that are not a sum of rows before them to the front, at q = 2.
    size_t independent(size_t r, size_t w) {
        size_t done = 0;
        original_.assign(r * w, 0);     // these rows in echelon form
        pivot_.clear();
        for (size_t g = 0; g < r; ++g) {
            const uint64_t* from = matrix_.data() + g * w;
            uint64_t* rest = original_.data() + done * w;
            std::copy_n(from, w, rest);
            for (size_t p = 0; p < done; ++p) {
                if (rest[pivot_[p]]) {
                    for (size_t i = 0; i < w; ++i) {
                        rest[i] ^= original_[p * w + i];
                    }
                }
            }
            const uint64_t* lead = std::find(rest, rest + w, uint64_t{1});
            if (lead != rest + w) {
                pivot_.push_back(static_cast<size_t>(lead - rest));
                std::copy_n(from, w, matrix_.data() + done * w);
                ++done;
            }
        }
        return done;
    }

    // x mod q for x < q**2. A division of 32 bits is much faster than one of 64 on many CPUs.
    uint64_t mod(uint64_t x) const {
        return q_ <= 65536 ? static_cast<uint32_t>(x) % static_cast<uint32_t>(q_) : x % q_;
    }

    uint64_t times(uint64_t a, uint64_t b) const { return b == 1 ? a : mod(a * b); }

    size_t reduce(size_t r, size_t w) {
        uint64_t* a = matrix_.data();
        size_t done = 0;
        pivot_.clear();
        for (size_t c = 0; c < w && done < r; ++c) {
            size_t p = done;
            while (p < r && a[p * w + c] == 0) {
                ++p;
            }
            if (p == r) {
                continue;
            }
            uint64_t* pivot = a + done * w;
            if (p != done) {
                std::swap_ranges(a + p * w, a + p * w + w, pivot);
            }
            if (pivot[c] != 1) {
                const uint64_t scale = inverse_mod(pivot[c], q_);
                for (size_t i = c; i < w; ++i) {
                    if (pivot[i]) {
                        pivot[i] = times(pivot[i], scale);
                    }
                }
            }
            for (p = 0; p < r; ++p) {
                uint64_t* row = a + p * w;
                if (p == done || row[c] == 0) {
                    continue;
                }
                const uint64_t scale = q_ - row[c];
                for (size_t i = c; i < w; ++i) {
                    if (pivot[i]) {
                        row[i] = mod(row[i] + scale * pivot[i]);
                    }
                }
            }
            pivot_.push_back(c);
            ++done;
        }
        return done;
    }

    struct Read {
        int32_t target, row;
        uint64_t value;
    };

    uint64_t q_;
    int64_t width_;
    int32_t stamp_ = -1;
    std::vector<int32_t> seen_;
    std::vector<size_t> place_;
    std::vector<Read> read_;
    Residues* residues_ = nullptr;
    std::vector<int32_t> columns_;
    std::vector<uint64_t> matrix_, original_;
    std::vector<size_t> pivot_;     // the column of the first value of each row
    size_t rank_ = 0;
    nb::handle table_index_, table_parts_;
    std::vector<std::pair<nb::object, uint64_t>> tables_;   // by identity, with their numbers
    std::vector<uint64_t> key_;
    std::map<std::vector<uint64_t>, std::vector<Part>> recipes_;
};

// --------------------------------------------------------------------------
// Choice tables (sdim._poisson_tables.choice_table).

// Sets left[x] to the difference of the floors of 2**64 S / L for the partial sums S of k rates with the sum L.
// Source x has the rate weights[rate(x)]. `share` and `seen` have room for each of the weights, and seen[r] is not
// `stamp` before.
template <class Rate>
void choice_weights(int64_t k, const Three& sum, const std::vector<Three>& weights, Rate rate, uint64_t* left,
                    std::vector<Pair>& share, std::vector<int64_t>& seen, int64_t stamp) {
    Wide whole;
    std::copy(sum.w, sum.w + 3, whole.w);
    const int shift = 192 - whole.length();
    const Wide scaled = whole.shifted(shift);
    // inverse = floor(2**255 / (top + 1)) < 2**128 for the top 128 bits of `scaled`. The high half of its product with
    // the top 128 bits of a scaled rate R is less than 4 below 2**63 * 2**64 R / L, and never above it.
    Wide top;
    top.w[0] = scaled.w[1];
    top.w[1] = scaled.w[2];
    top.add(Wide(1));
    const Pair inverse = quotient(Wide(1).shifted(255), top).low();
    constexpr uint64_t below = (uint64_t{1} << 63) - 1;
    // Limbs 1 and 2 of R shifted left, for a shift of `limbs` limbs and `bits` bits.
    const int limbs = shift / 64, bits = shift % 64;
    const auto high = [&](const Three& rate) {
        const uint64_t z[5] = {0, 0, rate.w[0], rate.w[1], rate.w[2]};
        const uint64_t *at = z + 2 - limbs, a = at[0], b = at[1], c = at[2];
        return Pair{c << bits | b >> 1 >> (63 - bits), b << bits | a >> 1 >> (63 - bits)};
    };
    uint64_t before = 0;
    Pair total{0, 0};       // of the products, less than 4 (x + 1) below 2**63 * 2**64 S / L
    Wide part;              // S of the first `summed` sources
    int64_t summed = 0;
    for (int64_t x = 0; x < k - 1; ++x) {
        const auto r = static_cast<size_t>(rate(x));
        if (seen[r] != stamp) {
            seen[r] = stamp;
            share[r] = mul_high(high(weights[r]), inverse);
        }
        total.lo += share[r].lo;
        total.hi += share[r].hi + (total.lo < share[r].lo);
        uint64_t reached = total.hi << 1 | total.lo >> 63;
        if ((total.lo & below) > below - 4 * static_cast<uint64_t>(x + 1)) {
            // The floor is this or one more, which is common: equal rates in a block of 2**k sources. It is below 2**64,
            // since S < L.
            for (; summed <= x; ++summed) {
                Wide add;
                const Three& of = weights[static_cast<size_t>(rate(summed))];
                std::copy(of.w, of.w + 3, add.w);
                part.add(add);
            }
            reached += reached != ~uint64_t{0} && !part.shifted(64).less(times(whole, reached + 1));
        }
        left[x] = reached - before;
        before = reached;
    }
    left[k - 1] = 0 - before;   // 2**64 - before
}

// The alias table of k weights that sum to 2**64, in 2**bits cells of a threshold and an alias.
void fill_choice(int64_t k, int bits, uint64_t* left, int32_t* small, int32_t* large, uint64_t* table) {
    const int64_t cells = int64_t{1} << bits;
    const uint64_t room = uint64_t{1} << (64 - bits);
    if (left[k - 1] == 0 && std::all_of(left, left + k, [](uint64_t w) { return w == 0; })) {
        // The last source has the whole weight 2**64, which does not fit.
        for (int64_t x = 0; x < cells; ++x) {
            table[2 * x] = 0;
            table[2 * x + 1] = static_cast<uint64_t>(k - 1);
        }
        return;
    }
    std::fill(left + k, left + cells, 0);
    int64_t ns = 0, nl = 0;
    for (int64_t x = 0; x < cells; ++x) {
        table[2 * x] = 0;
        table[2 * x + 1] = static_cast<uint64_t>(x);
        const bool less = left[x] < room;
        small[ns] = static_cast<int32_t>(x);
        large[nl] = static_cast<int32_t>(x);
        ns += less;
        nl += !less;
    }
    while (ns > 0) {
        const int32_t x = small[--ns];
        const int32_t g = large[nl - 1];
        table[2 * static_cast<size_t>(x)] = left[x];
        table[2 * static_cast<size_t>(x) + 1] = static_cast<uint64_t>(g);
        left[g] -= room - left[x];
        if (left[g] < room) {
            --nl;
            small[ns++] = g;
        }
    }
}

// --------------------------------------------------------------------------
// Count tables (sdim._poisson_build._fast_count_table, which has the proof of the error).

struct Counts {
    int64_t first = 0;
    std::vector<uint64_t> thresholds;
};

// False if two bounds of a floor differ, or the mean is 0 or above 2**16 events.
bool count_table(const Wide& mean, Counts& out) {
    const Wide one = Wide(1).shifted(128);
    if (mean.length() == 0 || Wide(uint64_t{1} << 16).shifted(128).less(mean)) {
        return false;
    }
    const auto middle = static_cast<int64_t>(mean.w[2]);
    std::vector<Pair> down, up;
    down.reserve(static_cast<size_t>(std::min<int64_t>(middle, 256)));
    up.reserve(256);
    Pair inverse{0, 0};
    if (middle) {
        Wide n;     // (2**128 - 1) * 2**128
        n.w[2] = n.w[3] = ~uint64_t{0};
        inverse = quotient(n, mean).low();
    }
    const Pair start{uint64_t{1} << 48, 0};
    Pair term = start;
    for (int64_t n = middle; n > 0; --n) {
        const auto k = static_cast<uint64_t>(n);
        term = mul_high(term, Pair{inverse.hi * k + mul_high(inverse.lo, k), inverse.lo * k});
        if ((term.hi | term.lo) == 0) {
            break;
        }
        down.push_back(term);
    }
    term = start;
    const uint64_t digits[4] = {mean.w[1] >> 32, mean.w[1] & 0xFFFFFFFFu, mean.w[0] >> 32, mean.w[0] & 0xFFFFFFFFu};
    // The factors mean / n in digits of 32 bits, by long division for 8 numbers n at once.
    //
    // Every number here is a whole double. n is below 2**17 and a rest below n, so x is below 2**49, and x / n is a
    // whole number or at least 2**-17 away from one, far more than the errors of rounding. So the whole number
    // nearest to x / n - 1/2 is the floor, or 1 less if x / n is whole. Adding 3 * 2**51 rounds to it, since the
    // doubles from 2**52 to 2**53 are the whole numbers.
    constexpr int kBatch = 8;
    constexpr double kWhole = 6755399441055744.0;   // 3 * 2**51
    for (uint64_t n = static_cast<uint64_t>(middle) + 1; (term.hi | term.lo) != 0; n += kBatch) {
        double by[kBatch], rest[kBatch], f[4][kBatch];
        for (int j = 0; j < kBatch; ++j) {
            by[j] = static_cast<double>(static_cast<int64_t>(n + static_cast<uint64_t>(j)));
            rest[j] = static_cast<double>(middle);     // below every n
        }
        for (int i = 0; i < 4; ++i) {
            const auto digit = static_cast<double>(static_cast<int64_t>(digits[i]));
            for (int j = 0; j < kBatch; ++j) {
                const double x = rest[j] * 4294967296.0 + digit;
                const double near = (x / by[j] - 0.5 + kWhole) - kWhole;
                const double left = x - near * by[j];
                f[i][j] = left >= by[j] ? near + 1.0 : near;
                rest[j] = left >= by[j] ? left - by[j] : left;
            }
        }
        const auto word = [&f](int i, int j) {
            return static_cast<uint64_t>(static_cast<int64_t>(f[i][j])) << 32 |
                   static_cast<uint64_t>(static_cast<int64_t>(f[i + 1][j]));
        };
        for (int j = 0; j < kBatch && (term.hi | term.lo) != 0; ++j) {
            up.push_back(term);
            term = mul_high(term, Pair{word(0, j), word(2, j)});
        }
    }
    const auto n_down = static_cast<uint64_t>(down.size()), n_up = static_cast<uint64_t>(up.size());
    const uint64_t first = static_cast<uint64_t>(middle) - n_down, n = static_cast<uint64_t>(middle) + n_up;
    const Wide next = Wide(n + 1).shifted(128);
    Wide room = next;
    room.subtract(mean);
    uint64_t error = n_up * (quotient(next, room).w[0] + 1);
    if (first) {
        Wide gap = mean;
        gap.subtract(Wide(first).shifted(128));
        const Wide ratio = quotient(mean, gap);
        const bool small = ratio.length() <= 64 && ratio.w[0] < first;
        error += (n_down + 1) * std::min(first, small ? ratio.w[0] + 1 : first);
    }
    error = 3 * (error + n_down * (n_down + 1) / 2 + n_up * (n_up + 1) / 2);
    std::vector<Pair> sums(down.rbegin(), down.rend());
    sums.insert(sums.end(), up.begin(), up.end());
    Pair total{0, 0};
    for (Pair& s : sums) {
        total.lo += s.lo;
        total.hi += s.hi + (total.lo < s.lo);
        s = total;
    }
    Wide less;
    less.w[0] = total.lo;
    less.w[1] = total.hi;
    Wide more = less;
    more.add(Wide(error));
    const int more_bits = more.length(), less_bits = less.length();
    const Wide low_inverse = quotient(Wide(1).shifted(more_bits + 127), more);
    const Pair below = low_inverse.less(one) ? low_inverse.low() : Pair{~uint64_t{0}, ~uint64_t{0}};
    Wide high_inverse = quotient(Wide(1).shifted(less_bits + 127), less);
    high_inverse.add(Wide(1));
    if (!high_inverse.less(one)) {
        return false;
    }
    const Pair above = high_inverse.low();
    const int bs = 128 - more_bits, as = 128 - less_bits;   // 1 to 15
    const uint64_t ones = ~uint64_t{0};
    out.thresholds.clear();
    int64_t skip = 0;
    for (const Pair& s : sums) {
        const Pair a = mul_high(Pair{s.hi << bs | s.lo >> (64 - bs), s.lo << bs}, below);
        const uint64_t low = a.hi << 1 | a.lo >> 63;
        const uint64_t lo = s.lo + error, hi = s.hi + (lo < error);
        uint64_t high = ones;
        if (hi >> (64 - as) == 0) {
            Pair b = mul_high(Pair{hi << as | lo >> (64 - as), lo << as}, above);
            b.lo += 1;
            b.hi += b.lo == 0;
            high = b.hi >> 63 ? ones : b.hi << 1 | b.lo >> 63;
        }
        if (low != high) {
            return false;
        }
        if (low == 0) {
            ++skip;
            continue;
        }
        out.thresholds.push_back(low);
        if (low == ones) {
            out.first = static_cast<int64_t>(first) + skip;
            return skip > 0 || first == 0;
        }
    }
    return false;
}

// --------------------------------------------------------------------------
// The plan.

nb::object entry_array(RawArray<uint32_t>&& values, size_t n) {
    nb::capsule owner(values.data.get(), [](void* p) noexcept { delete[] static_cast<uint32_t*>(p); });
    return nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>>(values.data.release(), {n}, owner).cast();
}

}  // namespace

void make_counts(int64_t* blocks, size_t nb, const uint64_t* mean, int64_t shots, nb::handle slow_counts,
                 std::vector<uint64_t>& counts, std::vector<int32_t>& guide) {
    // Blocks of equal means share the work, not the table.
    constexpr size_t kGuide = size_t{1} << kGuideBits;
    counts.clear();
    guide.assign(nb * kGuide, 0);
    std::vector<size_t> made;
    const int shift = std::countr_zero(static_cast<uint64_t>(shots));
    for (size_t b = 0; b < nb; ++b) {
        int64_t* f = blocks + b * kBlockFields;
        f[kThreshold] = static_cast<int64_t>(counts.size());
        if (f[kEvery]) {
            f[kRoom] = shots;
            continue;
        }
        const auto same = std::find_if(made.begin(), made.end(), [&](size_t o) {
            return std::equal(mean + 3 * o, mean + 3 * o + 3, mean + 3 * b);
        });
        if (same != made.end()) {
            const int64_t* o = blocks + *same * kBlockFields;
            const int64_t k = o[kRoom] - o[kCount];
            f[kCount] = o[kCount];
            f[kRoom] = o[kRoom];
            const size_t at = counts.size();
            counts.resize(at + static_cast<size_t>(k));
            std::copy_n(counts.begin() + o[kThreshold], k, counts.begin() + static_cast<int64_t>(at));
            std::copy_n(guide.begin() + static_cast<int64_t>(*same * kGuide), kGuide,
                        guide.begin() + static_cast<int64_t>(b * kGuide));
            continue;
        }
        Wide total;
        std::copy(mean + 3 * b, mean + 3 * b + 3, total.w);
        total = total.shifted(shift);
        Counts c;
        if (!count_table(total, c)) {
            const nb::object slow = slow_counts(total.w[0], total.w[1], total.w[2]);
            c.first = nb::cast<int64_t>(slow[0]);
            c.thresholds.clear();
            for (nb::handle t : nb::cast<nb::list>(slow[1])) {
                c.thresholds.push_back(nb::cast<uint64_t>(t));
            }
        }
        f[kCount] = c.first;
        f[kRoom] = c.first + static_cast<int64_t>(c.thresholds.size());
        // Entry g is the number of thresholds that are at most g 2**(64 - kGuideBits).
        size_t g = 0;
        for (size_t k = 0; k < c.thresholds.size() && g < kGuide; ++k) {
            const auto end = static_cast<size_t>(((c.thresholds[k] - 1) >> (64 - kGuideBits)) + 1);
            for (; g < end; ++g) {
                guide[b * kGuide + g] = static_cast<int32_t>(k);
            }
        }
        for (; g < kGuide; ++g) {
            guide[b * kGuide + g] = static_cast<int32_t>(c.thresholds.size());
        }
        counts.insert(counts.end(), c.thresholds.begin(), c.thresholds.end());
        made.push_back(b);
    }
}

namespace {

using Doubles = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Integers = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Whether 0 = x[0] <= x[1] <= ... <= x[n] = end.
bool offsets(const Integers& x, size_t n, size_t end) {
    const int64_t* p = x.data();
    bool ok = x.shape(0) == n + 1 && p[0] == 0 && p[n] == static_cast<int64_t>(end);
    for (size_t i = 0; ok && i < n; ++i) {
        ok = p[i] <= p[i + 1];
    }
    return ok;
}

bool can_plan(int64_t q, int64_t width) {
    return q >= 2 && q <= INT32_MAX && width >= 1 &&
           width <= (q == 2 ? int64_t{1} << (32 - kMaskBits) : int64_t{INT32_MAX});
}

// The rates of a probability, which most models share with the models before them.
struct KnownRate {
    double p = -1.0;
    int64_t q = 0;
    bool always = false;
    Three all{}, one_row{};

    // `rates` as in poisson_plan. The reference holds until the next call.
    static const KnownRate& of(double p, int64_t q, nb::handle rates) {
        thread_local std::array<KnownRate, 256> kept;
        const uint64_t bits = std::bit_cast<uint64_t>(p) ^ static_cast<uint64_t>(q);
        KnownRate& at = kept[bits * 0x9E3779B97F4A7C15ull >> 56];
        if (at.p != p || at.q != q) {
            const nb::object made = rates(p, q);
            KnownRate next{p, q, nb::cast<bool>(made[0]), {}, {}};
            for (int j = 0; j < 3; ++j) {
                next.all.w[j] = nb::cast<uint64_t>(made[1 + j]);
                next.one_row.w[j] = nb::cast<uint64_t>(made[4 + j]);
            }
            at = next;
        }
        return at;
    }
};

// The sources of a plan in the order of its blocks, and what it takes to write the choice table and the entries of one
// block. A call that draws a few shots reads few blocks.
class PlanParts : public LaterParts {
public:
    Model model;
    std::vector<int32_t> order;         // the sources in the order of the plan
    std::vector<int64_t> first;         // of each block in `order`, then the number of sources
    std::vector<Three> mean;            // of each block
    struct Start {
        int64_t entry, row;
    };
    std::vector<Start> starts;          // of each block in the entries and in the rows, then the end
    size_t most = 2;                    // cells of a block

    PlanParts(int64_t q, int64_t width, nb::handle table_index, nb::handle table_parts)
        : model(static_cast<uint64_t>(q), width, table_index, table_parts), q_(q) {}

    // The arrays that `write` fills, which stay where they are.
    void point(const EventArrays& out) {
        blocks_ = out.blocks.data();
        cells_ = out.cells.get();
        entry_ = out.entry.get();
        wide_entry_ = out.wide_entry.get();
        rows_ = q_ == 2 ? const_cast<int64_t*>(out.short_entries.data()) : out.entries.get();
    }

    size_t blocks() const override { return mean.size(); }
    int64_t sources(size_t b) const override { return first[b + 1] - first[b]; }
    bool fixed(size_t b) const override { return q_ == 2 && (blocks_ + b * kBlockFields)[kWidth] != 0; }

    void write_cells(size_t b) override {
        const int64_t* f = blocks_ + b * kBlockFields;
        if (!f[kEvery]) {
            const int64_t k = sources(b);
            const Source* all = model.sources.data();
            const int32_t* of = order.data() + first[b];
            if (!left_) {
                stack_.reset(new int32_t[2 * most + 2]);
                share_.resize(model.table_rates.size());
                seen_.assign(model.table_rates.size(), -1);
                left_.reset(new uint64_t[most]);    // the last one, so that a failed allocation is tried again
            }
            choice_weights(k, mean[b], model.table_rates, [&](int64_t x) { return all[of[x]].rate; }, left_.get(), share_,
                           seen_, static_cast<int64_t>(b));
            fill_choice(k, static_cast<int>(f[kBits]), left_.get(), stack_.get(), stack_.get() + most + 1,
                        cells_ + 2 * f[kCell]);
        }
    }

    void write_entries(size_t b, int64_t only, const uint8_t* made) override {
        const int64_t* f = blocks_ + b * kBlockFields;
        const Source* all = model.sources.data();
        const int32_t* of = order.data() + first[b];
        const auto source = [&](int64_t i) -> const Source& { return all[of[i]]; };
        const int64_t k = sources(b);
        if (q_ != 2) {
            write_residues(b, f, k, source);
        } else if (!fixed(b)) {
            write_lists(b, k, source);
        } else {
            write_masks(b, f[kWidth], std::max<int64_t>(only, 0), only < 0 ? k : only + 1, made, source);
        }
    }

private:
    template <class Get>
    void write_masks(size_t b, int64_t size, int64_t begin, int64_t end, const uint8_t* made, const Get& source) {
        const uint32_t* from = model.masks.p.get();
        uint32_t* to = entry_ + starts[b].entry + begin * size;
        for (int64_t i = begin; i < end; ++i, to += size) {
            if (made && made[i]) {
                continue;
            }
            const Source& s = source(i);
            for (int64_t e = 0; e < s.entries; ++e) {
                to[e] = from[s.entry + e];
            }
            for (int64_t e = s.entries; e < size; ++e) {
                to[e] = 0;
            }
        }
    }

    // The rows of sources without masks at q = 2.
    template <class Get>
    void write_lists(size_t b, int64_t k, const Get& source) {
        int64_t at = starts[b].entry;
        const uint64_t* terms = model.terms.p.get();
        const int32_t* row_end = model.row_end.p.get();
        int64_t* end = rows_ + starts[b].row;
        *end = at;
        for (int64_t i = 0; i < k; ++i) {
            const Source& s = source(i);
            int64_t e = s.entry;
            for (int32_t r = 0; r < s.rank; ++r) {
                for (const int64_t stop = row_end[s.row + r]; e < stop; ++e) {
                    entry_[at++] = static_cast<uint32_t>(terms[e]) << kMaskBits | 1u;
                }
                *++end = at;
            }
        }
    }

    template <class Get>
    void write_residues(size_t b, const int64_t* f, int64_t k, const Get& source) {
        // Each source as a whole array of kSlack values, whose length the processor can predict. The next source covers
        // what is too much, so the last ones of a block have their own length.
        constexpr int64_t kSlack = 8;
        const uint64_t* from = model.terms.p.get();
        const int32_t* row_end = model.row_end.p.get();
        int64_t at = starts[b].entry;
        const int64_t stop = b + 1 < mean.size() ? starts[b + 1].entry : starts.back().entry;
        int64_t* end = rows_ + starts[b].row;
        *end++ = at;
        int64_t* const last = end + k * f[kRank];
        for (int64_t i = 0; i < k; ++i) {
            const Source& s = source(i);
            uint64_t* to = wide_entry_ + at;
            const bool whole = at + kSlack <= stop && s.entries <= kSlack &&
                               static_cast<size_t>(s.entry + kSlack) <= model.terms.n;
            std::memcpy(to, from + s.entry, static_cast<size_t>(whole ? kSlack : s.entries) * sizeof(uint64_t));
            if (f[kWidth]) {
                // One row, with at most one entry less than the width.
                for (int64_t e = s.entries; e < f[kWidth]; ++e) {
                    to[e] = 0;
                }
                at += f[kWidth];
                *end++ = at;
                continue;
            }
            const int32_t* e = row_end + s.row;
            if (end + kFieldRows <= last && static_cast<size_t>(s.row) + kFieldRows <= model.row_end.n &&
                s.rank <= static_cast<int32_t>(kFieldRows)) {
                for (size_t r = 0; r < kFieldRows; ++r) {
                    end[r] = at + e[r] - s.entry;
                }
            } else {
                for (int32_t r = 0; r < s.rank; ++r) {
                    end[r] = at + e[r] - s.entry;
                }
            }
            end += s.rank;
            at += s.entries;
        }
    }

    int64_t q_;
    const int64_t* blocks_ = nullptr;
    uint64_t *cells_ = nullptr, *wide_entry_ = nullptr;
    uint32_t* entry_ = nullptr;
    int64_t* rows_ = nullptr;
    // Kept from block to block.
    std::unique_ptr<uint64_t[]> left_;
    std::unique_ptr<int32_t[]> stack_;
    std::vector<Pair> share_;
    std::vector<int64_t> seen_;
};

// The plan of the model in `parts`, which was read, without the contents of its cells, entry and entries, which
// parts.write_cells(b) and parts.write_entries(b) set for block b. False for a model that the Python builder takes.
bool plan_arrays(PlanParts& parts, const EventRules& rules, bool with_counts, EventArrays& out) {
    Model& model = parts.model;
    const int64_t q = rules.q, width = rules.width, shots = rules.shots, block_sources = rules.block_sources,
                  per_word = rules.per_word;
    const uint64_t limit = rules.limit;
    const nb::handle rates = rules.rates, slow_counts = rules.slow_counts;
    // The rates of the tables, then two for each probability.
    std::vector<Three>& weights = model.table_rates;
    const size_t tabled = weights.size();
    std::vector<uint8_t> always;
    for (const double p : model.probabilities.value) {
        const KnownRate& known = KnownRate::of(p, q, rates);
        always.push_back(known.always);
        weights.push_back(known.all);
        weights.push_back(known.one_row);
    }

    // The sources with a rate, their keys 1 to 4 as one number, and the order.
    std::vector<Source>& sources = model.sources;
    size_t n = 0;
    std::vector<int64_t> distinct;
    std::vector<int32_t> key_of(sources.size());
    std::array<int16_t, 2048> known;    // the place of a key in `distinct`, or -1
    known.fill(-1);
    // What a source gets from its probability, at 2 * probability + (its rank is 1).
    struct Kind {
        int32_t rate;
        uint8_t kind;
        bool every, never;
    };
    std::vector<Kind> kinds(2 * always.size());
    for (size_t i = 0; i < kinds.size(); ++i) {
        const bool every = always[i / 2] != 0, single = i % 2 == 1 && !every;
        const size_t rate = tabled + i / 2 * 2 + single;
        const Three& r = weights[rate];
        kinds[i] = {static_cast<int32_t>(rate), static_cast<uint8_t>(!single ? kSpan : q == 2 ? kFixed : kLine), every,
                    !every && (r.w[0] | r.w[1] | r.w[2]) == 0};
    }
    constexpr uint8_t kSizes[9] = {0, 1, 2, 4, 4, 6, 6, 8, 8};
    int32_t last_at = 0;
    for (Source& s : sources) {
        if (!s.tabled) {
            const Kind& k = kinds[2 * static_cast<size_t>(s.rate) + (s.rank == 1)];
            if (k.never) {
                continue;
            }
            s.every = k.every;
            s.kind = k.kind;
            s.rate = k.rate;
        }
        // 9 for 9 to 16 entries, and so on.
        const int64_t size = s.entries <= 8 ? kSizes[s.entries] : 5 + std::bit_width(static_cast<uint32_t>(s.entries - 1));
        const int64_t rank = s.listed && s.kind != kLine ? s.rank : 0;
        const int64_t key = (int64_t{s.every} << 2 | s.kind) << 48 | rank << 8 | size;
        // Most keys have a small number.
        const uint64_t code = static_cast<uint64_t>(size) << 7 | static_cast<uint64_t>(rank) << 3 |
                              static_cast<uint64_t>(s.every) << 2 | s.kind;
        if (code < known.size() && rank < 16 && known[code] >= 0) {
            last_at = known[code];
        } else {
            const auto at = std::find(distinct.begin(), distinct.end(), key);
            last_at = static_cast<int32_t>(at - distinct.begin());
            if (at == distinct.end()) {
                if (distinct.size() >= 4096) {
                    return false;
                }
                distinct.push_back(key);
            }
            if (code < known.size() && rank < 16) {
                known[code] = static_cast<int16_t>(last_at);
            }
        }
        key_of[n] = last_at;
        if (&sources[n] != &s) {
            sources[n] = s;
        }
        ++n;
    }
    sources.resize(n);
    const size_t n_keys = distinct.size();
    std::vector<int32_t> place(n_keys);     // of a key in increasing order
    std::vector<int64_t> sorted = distinct;
    std::sort(sorted.begin(), sorted.end());
    for (size_t k = 0; k < n_keys; ++k) {
        place[k] = static_cast<int32_t>(std::lower_bound(sorted.begin(), sorted.end(), distinct[k]) - sorted.begin());
    }
    std::vector<int32_t>& order = parts.order;
    order.resize(n);
    const size_t slots = n_keys * static_cast<size_t>(width);
    if (slots <= std::min(16 * n, static_cast<size_t>(INT32_MAX))) {
        // One counting sort by the key and the target.
        RawArray<int32_t> slot(n);
        std::vector<int32_t> start(slots + 1, 0), base(n_keys);
        for (size_t k = 0; k < n_keys; ++k) {
            base[k] = place[k] * static_cast<int32_t>(width);
        }
        for (size_t s = 0; s < n; ++s) {
            const int32_t at = base[static_cast<size_t>(key_of[s])] + sources[s].target;
            slot[s] = at;
            ++start[static_cast<size_t>(at) + 1];
        }
        for (size_t t = 0; t < slots; ++t) {
            start[t + 1] += start[t];
        }
        for (size_t s = 0; s < n; ++s) {
            order[static_cast<size_t>(start[static_cast<size_t>(slot[s])]++)] = static_cast<int32_t>(s);
        }
    } else {
        for (size_t s = 0; s < n; ++s) {
            order[s] = static_cast<int32_t>(s);
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const auto x = static_cast<size_t>(a), y = static_cast<size_t>(b);
            return std::tuple(place[static_cast<size_t>(key_of[x])], sources[x].target, a) <
                   std::tuple(place[static_cast<size_t>(key_of[y])], sources[y].target, b);
        });
    }

    const auto source = [&](int64_t i) -> const Source& {
        return sources[static_cast<size_t>(order[static_cast<size_t>(i)])];
    };
    const auto weight = [&](int64_t i) -> const Three& {
        return weights[static_cast<size_t>(source(i).rate)];
    };

    // The blocks.
    std::vector<int64_t>& first = parts.first;
    std::vector<Three>& mean = parts.mean;
    const auto over = [&](const Three& t) {
        return t.w[2] > limit || (t.w[2] == limit && (t.w[1] | t.w[0]) != 0);
    };
    // The sources of a key, begin .. end - 1, one after the other.
    const auto split = [&](int64_t begin, int64_t end) {
        Three sum{};
        for (int64_t i = begin; i < end; ++i) {
            const Three& add = weight(i);
            Three t = plus(sum, add);
            if (i == begin || source(i).every || over(t) || i - first.back() == block_sources) {
                first.push_back(i);
                mean.push_back(add);
                t = add;
            }
            mean.back() = sum = t;
        }
    };
    if (n_keys * weights.size() <= n) {
        // A key whose sources fit in one block needs only the number of its sources with each rate.
        std::vector<int32_t> number(n_keys * weights.size(), 0);
        for (size_t s = 0; s < n; ++s) {
            ++number[static_cast<size_t>(key_of[s]) * weights.size() + static_cast<size_t>(sources[s].rate)];
        }
        int64_t begin = 0;
        for (size_t k = 0; k < n_keys; ++k) {
            const auto key = static_cast<size_t>(std::find(distinct.begin(), distinct.end(), sorted[k]) - distinct.begin());
            const int32_t* of = number.data() + key * weights.size();
            Three sum{};
            int64_t end = begin;
            for (size_t r = 0; r < weights.size(); ++r) {
                if (of[r]) {
                    end += of[r];
                    sum = plus(sum, times(weights[r], static_cast<uint32_t>(of[r])));
                }
            }
            if (sorted[k] >> 50 != 0 || over(sum) || end - begin > block_sources) {
                split(begin, end);
            } else {
                first.push_back(begin);
                mean.push_back(sum);
            }
            begin = end;
        }
    } else {
        for (int64_t begin = 0, end; begin < static_cast<int64_t>(n); begin = end) {
            const int32_t key = key_of[static_cast<size_t>(order[static_cast<size_t>(begin)])];
            for (end = begin + 1; end < static_cast<int64_t>(n) &&
                                  key_of[static_cast<size_t>(order[static_cast<size_t>(end)])] == key; ++end) {
            }
            split(begin, end);
        }
    }
    const size_t nb_ = first.size();
    first.push_back(static_cast<int64_t>(n));

    std::vector<int64_t>& blocks = out.blocks;
    blocks.assign(nb_ * kBlockFields, 0);
    int64_t cells = 0, most = 2;
    for (size_t b = 0; b < nb_; ++b) {
        const Source& s = source(first[b]);
        const int64_t k = first[b + 1] - first[b];
        int64_t* f = blocks.data() + b * kBlockFields;
        f[kKind] = s.kind;
        f[kEvery] = s.every;
        f[kValues] = !s.listed ? 0 : s.kind == kSpan ? (s.rank + per_word - 1) / per_word : 1;
        f[kFirst] = first[b];
        f[kBits] = s.every ? 0 : std::max<int64_t>(1, std::bit_width(static_cast<uint64_t>(k - 1)));
        f[kCell] = cells;
        f[kRank] = s.rank;
        const int64_t size = s.entries <= 1 ? 1 : s.entries <= 8 ? s.entries + (s.entries & 1)
                                                                 : int64_t{1} << std::bit_width(static_cast<uint32_t>(s.entries - 1));
        f[kWidth] = q == 2 ? (s.listed ? 0 : size) : size <= 8 && s.rank == 1 ? size : 0;
        if (!s.every) {
            cells += int64_t{1} << f[kBits];
            most = std::max(most, int64_t{1} << f[kBits]);
        }
    }

    // Where the entries and the rows of each block start. At q = 2 the blocks with masks come first, without rows.
    parts.starts.resize(nb_ + 1);
    int64_t at = 0, row = 0;
    const auto place_block = [&](size_t b) {
        int64_t* f = blocks.data() + b * kBlockFields;
        const int64_t k = first[b + 1] - first[b];
        parts.starts[b] = {at, row};
        if (f[kWidth]) {
            at += k * f[kWidth];
        } else {
            for (int64_t i = first[b]; i < first[b + 1]; ++i) {
                at += source(i).entries;
            }
        }
        if (q != 2 || !f[kWidth]) {
            f[kRow] = row;
            row += k * f[kRank];
        }
    };
    for (const bool masks : {true, false}) {
        for (size_t b = 0; b < nb_; ++b) {
            int64_t* f = blocks.data() + b * kBlockFields;
            if (masks) {
                f[kEntry] = at;
            }
            if ((q != 2 || f[kWidth] != 0) == masks) {
                place_block(b);
            }
        }
    }
    parts.starts[nb_] = {at, row};
    parts.most = static_cast<size_t>(most);
    out.cells = std::unique_ptr<uint64_t[]>(new uint64_t[static_cast<size_t>(std::max<int64_t>(1, 2 * cells))]);
    out.n_entry = static_cast<size_t>(at);
    out.n_entries = static_cast<size_t>(row) + 1;
    if (q == 2) {
        out.entry = std::unique_ptr<uint32_t[]>(new uint32_t[std::max<size_t>(1, out.n_entry)]);
        out.short_entries.assign(out.n_entries, 0);
    } else {
        out.wide_entry = std::unique_ptr<uint64_t[]>(new uint64_t[std::max<size_t>(1, out.n_entry)]);
        out.entries = std::unique_ptr<int64_t[]>(new int64_t[out.n_entries]);
        out.entries[0] = 0;
    }
    if (with_counts) {
        make_counts(blocks.data(), nb_, mean.empty() ? nullptr : mean[0].w, shots, slow_counts, out.counts, out.guide);
    }
    RawArray<uint64_t> mean_words(3 * nb_);
    for (size_t b = 0; b < nb_; ++b) {
        std::copy(mean[b].w, mean[b].w + 3, mean_words.data.get() + 3 * b);
    }
    out.mean = std::move(mean_words.data);
    std::vector<int64_t>& choice = out.choice;    // of each source, if there are any
    if (std::any_of(sources.begin(), sources.end(), [](const Source& s) { return s.set >= 0; })) {
        choice.resize(n);
        for (size_t i = 0; i < n; ++i) {
            choice[i] = source(static_cast<int64_t>(i)).set;
        }
    }
    out.n_cells = static_cast<size_t>(cells);
    parts.point(out);
    return true;
}

template <class T>
RawArray<T> raw(std::unique_ptr<T[]>&& data) {
    RawArray<T> out(0);
    out.data = std::move(data);
    return out;
}

// The arrays blocks, cells, counts, guide, entries, entry, choice and mean of build_plan, without the cells of the sets, or None for a model that the Python
// builder takes. `mechanisms` is the list of a model, or its flat arrays as a tuple: the probability of each mechanism,
// its first generator, the first entry of each generator, both with the end of the last one, the target and the
// coefficient, any integer, of each entry, then the table of each mechanism, negative for none, or None for a model
// without tables, and the list of tables. rates(p) gives (one event in every shot, three limbs of the rate, three of the share of a source of
// one row), and slow_counts(low, middle, high) the first count and the thresholds of a mean in limbs.
nb::object poisson_plan(nb::handle mechanisms, nb::handle mechanism_type, int64_t q, int64_t width, int64_t shots,
                        int64_t block_sources, uint64_t limit, int64_t per_word, nb::handle rates,
                        nb::handle slow_counts, nb::handle table_index, nb::handle table_parts,
                        bool with_counts) {
    if (!PyType_Check(mechanism_type.ptr()) || !can_plan(q, width) || !names.ok()) {
        return nb::none();
    }
    PlanParts parts(q, width, table_index, table_parts);
    Model& model = parts.model;
    if (PyTuple_CheckExact(mechanisms.ptr())) {
        const auto [probability, first, offset, target, value, table, listed] =
            nb::cast<std::tuple<Doubles, Integers, Integers, Integers, Integers, std::optional<Integers>, nb::list>>(
                mechanisms, false);
        std::vector<nb::object> tables;
        for (const nb::handle t : listed) {
            tables.push_back(nb::borrow(t));
        }
        const size_t n = probability.shape(0), entries = target.shape(0);
        if (offset.shape(0) == 0 || value.shape(0) != entries || !offsets(first, n, offset.shape(0) - 1) ||
            !offsets(offset, offset.shape(0) - 1, entries)) {
            throw std::invalid_argument("the arrays are not those of a model");
        }
        if (table && (table->shape(0) != n || std::any_of(table->data(), table->data() + n, [&](int64_t t) {
                return t >= static_cast<int64_t>(tables.size());
            }))) {
            throw std::invalid_argument("a mechanism has a table that is not in the list");
        }
        if (!model.read(n, probability.data(), first.data(), offset.data(), target.data(), value.data(),
                        table ? table->data() : nullptr, tables)) {
            return nb::none();
        }
    } else if (!PyList_CheckExact(mechanisms.ptr()) ||
               !model.read(mechanisms.ptr(), reinterpret_cast<PyTypeObject*>(mechanism_type.ptr()))) {
        return nb::none();
    }
    EventArrays a;
    if (!plan_arrays(parts, {q, width, shots, block_sources, limit, per_word, rates, slow_counts}, with_counts, a)) {
        return nb::none();
    }
    for (size_t b = 0; b < parts.blocks(); ++b) {
        parts.write_cells(b);
        parts.write_entries(b, -1, nullptr);
    }
    const size_t blocks = a.n_blocks();
    nb::object entries, entry;
    if (q == 2) {
        entries = numpy_array<int64_t>(std::move(a.short_entries));
        entry = entry_array(raw(std::move(a.entry)), a.n_entry);
    } else {
        entries = numpy_array<int64_t>(raw(std::move(a.entries)), a.n_entries);
        entry = numpy_array<uint64_t>(raw(std::move(a.wide_entry)), a.n_entry);
    }
    return nb::make_tuple(numpy_array<int64_t>(std::move(a.blocks), blocks, kBlockFields),
                          numpy_array<uint64_t>(raw(std::move(a.cells)), a.n_cells, 2),
                          numpy_array<uint64_t>(std::move(a.counts)), numpy_array<int32_t>(std::move(a.guide)), entries,
                          entry, numpy_array<int64_t>(std::move(a.choice)),
                          numpy_array<uint64_t>(raw(std::move(a.mean)), blocks, 3));
}

}  // namespace

bool plan_of_columns(const ModelColumnsView& m, const EventRules& rules, EventArrays& out) {
    if (!can_plan(rules.q, rules.width)) {
        return false;
    }
    auto parts = std::make_unique<PlanParts>(rules.q, rules.width, nb::handle(), nb::handle());
    if (!parts->model.read(m.n_mech, m.probability, m.first, m.offset, m.target, m.coefficient, nullptr, {}) ||
        !plan_arrays(*parts, rules, false, out)) {
        return false;
    }
    out.later = std::move(parts);
    return true;
}

void bind_poisson_build(nb::module_& m) {
    m.def("poisson_plan", &poisson_plan, "mechanisms"_a, "mechanism_type"_a, "q"_a, "width"_a, "shots"_a,
          "block_sources"_a, "limit"_a, "per_word"_a, "rates"_a, "slow_counts"_a, "table_index"_a, "table_parts"_a,
          "with_counts"_a);
}

}  // namespace sdim_native
