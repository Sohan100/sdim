// The plan of the event sampler (sdim._poisson_build.build_plan) for a model of a prime dimension, from its list
// of mechanisms or from flat arrays. Every array has the bytes of the numba builder.
//
// docs/noise-events.md defines the tables by exact integers and floors. The numbers here have up to four limbs of 64
// bits. A floor comes from a lower bound of known error, and where that does not decide it, from a product.
#include "numpy_out.hpp"
#include "model_store.hpp"
#include "poisson_rate.hpp"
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
#include <numeric>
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

enum { kKind, kEvery, kValues, kFirst, kMany, kCell, kCount, kThreshold, kRoom, kRank, kRow, kWidth, kEntry };
enum : uint8_t { kFixed, kLine, kSpan, kOnce };
constexpr int kGuideBits = 10, kMaskBits = 4, kFieldRows = 4;

// --------------------------------------------------------------------------
// Whole numbers of 64-bit limbs, the lowest first.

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
                slot.assign(8 * slot.size(), -1);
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

    void clear() {
        value.clear();
        slot.assign(64, -1);
        last_ = 0;
    }
    size_t bytes() const { return value.capacity() * sizeof(double) + slot.capacity() * sizeof(int32_t); }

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
    uint64_t computed = 0;                  // entries made without `scaled`
    std::vector<Shape> shapes;
    std::array<int16_t, 1024> at;           // of a shape by its hash, or -1

    void start(uint64_t of) {
        if (q == of) {
            return;
        }
        q = 0;      // until all is done
        shapes.clear();
        at.fill(-1);
        scaled.clear();
        computed = 0;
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
    Probabilities probabilities;
    std::vector<Three> rates;

    static Buffers& kept() {
        thread_local Buffers buffers;
        return buffers;
    }
    size_t bytes() const {
        return sources.capacity() * sizeof(Source) + masks.room * sizeof(uint32_t) + terms.room * sizeof(uint64_t) +
               row_end.room * sizeof(int32_t) + probabilities.bytes() + rates.capacity() * sizeof(Three);
    }
    void clear() {
        sources.clear();
        probabilities.clear();
        rates.clear();
        masks.n = terms.n = row_end.n = 0;
    }
};

// The sources of a model. read() is false for a model that the Python builder takes.
class Model {
    // Taken from the thread, not shared: a call of Python in the middle can make another plan.
    Buffers buffers_ = std::exchange(Buffers::kept(), Buffers{});

public:
    std::vector<Source>& sources = buffers_.sources;
    Grow<uint32_t>& masks = buffers_.masks;     // q = 2: target * 16 + the rows of the source that have it
    // The rows of the listed sources, by target, as the entries of the plan at q > 2, and the targets at q = 2.
    Grow<uint64_t>& terms = buffers_.terms;
    Grow<int32_t>& row_end = buffers_.row_end;  // of each row of the listed sources, in `terms`
    Probabilities& probabilities = buffers_.probabilities;
    std::vector<Three>& table_rates = buffers_.rates;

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

    bool read(const ListCopy& copy) {
        const size_t n = copy.probability.size();
        if (!start(n)) {
            return false;
        }
        const auto last = static_cast<int64_t>(q_ - 1);
        std::vector<int64_t> offset(8), target(32), value(32);      // of one mechanism
        for (size_t i = 0; i < n; ++i) {
            const int32_t* row = copy.offset.data() + copy.first[i];
            const auto r = static_cast<size_t>(copy.first[i + 1] - copy.first[i]);
            const auto entries = static_cast<size_t>(row[r] - row[0]);
            if (q_ == 2 && r <= kFieldRows) {
                if (!add_qubit(probabilities.index(copy.probability[i]), r, row, copy.target.data(), copy.value.data())) {
                    return false;
                }
                continue;
            }
            if (offset.size() <= r) {
                offset.resize(2 * r + 2);
            }
            if (entries > target.size()) {
                target.resize(2 * entries);
                value.resize(2 * entries);
            }
            Small small;
            for (size_t e = 0; e < entries; ++e) {
                target[e] = copy.target[static_cast<size_t>(row[0]) + e];
                value[e] = copy.value[static_cast<size_t>(row[0]) + e];
                if (q_ != 2) {
                    small.add(e, target[e], value[e], last, width_);
                }
            }
            for (size_t g = 1; g <= r; ++g) {
                offset[g] = row[g] - row[0];
                small.end_row(static_cast<size_t>(offset[g]));
            }
            if (!add(copy.probability[i], r, offset.data(), target.data(), value.data(), nb::handle(), small)) {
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

    bool outside(int64_t target) const { return static_cast<uint64_t>(target) >= static_cast<uint64_t>(width_); }

    template <class T>
    bool add_qubit(int32_t which, size_t r, const T* offset, const T* target, const T* value) {
        const size_t begin = masks.n;
        const int32_t stamp = ++stamp_;
        int32_t least = INT32_MAX;
        uint32_t* out = masks.need(static_cast<size_t>(offset[r] - offset[0])) - masks.n;
        for (size_t g = 0; g < r; ++g) {
            for (T e = offset[g]; e < offset[g + 1]; ++e) {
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
// Blocks (sdim._poisson_build._cut_blocks).

// The sources of a block with largest rates between two powers of 2.
struct ClassShare {
    size_t of;              // the class
    int64_t many;
    uint64_t cells;         // of the table of classes, 0 in a block of one class
};

struct Block {
    size_t first;           // of its parts
    Three mean;             // of its candidates in a shot
    Wide cell;              // the rate of a cell of the table of classes
};

// Sources that agree in the keys and in e, with 2**(e - 1) < rate <= 2**e. Those with one event in every shot are one
// class for each key, with e = 0, and each of them is a block of its own.
struct RateClass {
    size_t group;
    int e;
    int64_t many;
    Three largest;
    size_t rate = 0;        // the weight that is the largest
};

bool above(const Three& x, const Three& y) {
    return x.w[2] != y.w[2] ? x.w[2] > y.w[2] : x.w[1] != y.w[1] ? x.w[1] > y.w[1] : x.w[0] > y.w[0];
}

Wide widened(const Three& x) {
    Wide out;
    std::copy(x.w, x.w + 3, out.w);
    return out;
}

Three narrowed(const Wide& x) { return {{x.w[0], x.w[1], x.w[2]}}; }

// The blocks of one group, whose classes order[from] .. order[to - 1] come from the largest rate down. Puts the classes
// into the order of their blocks.
void cut_group(const std::vector<RateClass>& classes, std::vector<size_t>& order, size_t from, size_t to,
               const EventRules& rules, std::vector<Block>& blocks, std::vector<ClassShare>& parts) {
    const Wide events = Wide(rules.limit).shifted(128);
    std::vector<size_t> shared;
    size_t next = from;
    for (size_t i = from; i < to; ++i) {
        const size_t c = order[i];
        const RateClass& k = classes[c];
        const Wide load = times(widened(k.largest), static_cast<uint64_t>(k.many));
        if (k.many <= rules.block_sources && !events.less(load)) {
            shared.push_back(c);
            continue;
        }
        order[next++] = c;
        const Wide fit = quotient(events, widened(k.largest));
        const int64_t fits = fit.length() > 40 ? rules.block_sources : static_cast<int64_t>(fit.w[0]);
        const int64_t step = std::clamp<int64_t>(fits, 1, rules.block_sources);
        for (int64_t at = 0; at < k.many; at += step) {
            const int64_t many = std::min(step, k.many - at);
            blocks.push_back({parts.size(), narrowed(times(widened(k.largest), static_cast<uint64_t>(many))), {}});
            parts.push_back({c, many, 0});
        }
    }
    std::copy(shared.begin(), shared.end(), order.begin() + static_cast<std::ptrdiff_t>(next));
    for (size_t i = 0; i < shared.size();) {
        const size_t first = parts.size();
        Wide load;
        int64_t many = 0;
        for (; i < shared.size(); ++i) {
            const RateClass& k = classes[shared[i]];
            Wide more = times(widened(k.largest), static_cast<uint64_t>(k.many));
            more.add(load);
            if (many && (events.less(more) || many + k.many > rules.block_sources ||
                         widened(k.largest).shifted(rules.rate_span).less(load))) {
                break;
            }
            load = more;
            many += k.many;
            parts.push_back({shared[i], k.many, 0});
        }
        const uint64_t n = parts.size() - first;
        if (n == 1) {
            blocks.push_back({first, narrowed(load), {}});
            continue;
        }
        Wide cell = quotient(load, Wide(static_cast<uint64_t>(rules.class_cells) * n));
        if (cell.length() == 0) {
            cell = Wide(1);
        }
        uint64_t all = 0;
        for (size_t p = first; p < parts.size(); ++p) {
            Wide up = cell;
            up.subtract(Wide(1));
            up.add(times(widened(classes[parts[p].of].largest), static_cast<uint64_t>(parts[p].many)));
            all += parts[p].cells = quotient(up, cell).w[0];
        }
        blocks.push_back({first, narrowed(times(cell, all)), cell});
    }
}

// floor(rate 2**(64 - bits)) for a rate below 2**bits.
uint64_t first_word(const Three& rate, int bits) {
    if (bits <= 64) {
        return rate.w[0] << (64 - bits);
    }
    const int limb = (bits - 64) / 64, right = (bits - 64) % 64;
    return rate.w[limb] >> right | (limb < 2 && right ? rate.w[limb + 1] << (64 - right) : 0);
}

// Whether first_word is surely the same for each of rate .. rate + margin - 1.
bool same_word(const Three& rate, int bits, uint64_t margin) {
    const int right = std::clamp(bits - 64, 0, 63);
    const uint64_t cut = rate.w[0] & ((uint64_t{1} << right) - 1);
    return margin <= uint64_t{1} << right && cut <= (uint64_t{1} << right) - margin;
}

// Whether r - 1 surely has one length for each r of rate .. rate + margin - 1. Then only its lowest limb depends on r.
bool same_length(const Three& rate, uint64_t margin) {
    return (rate.w[1] | rate.w[2]) != 0 && rate.w[0] != 0 && rate.w[0] <= ~uint64_t{0} - margin;
}

// The largest rest of a word with which a candidate stays, for a rate of a class whose largest rate has `bits` bits.
uint64_t keep_bound(const Three& rate, int bits, uint64_t scale) {
    const uint64_t r = first_word(rate, bits);
    uint64_t lo, hi;
    mul_wide(r, scale, lo, hi);
    const uint64_t bound = hi >> 63 ? ~uint64_t{0} : hi << 1 | lo >> 63;
    return bound ? bound - 1 : 0;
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

// The plan of a model that was read. False for one that the Python builder takes.
bool plan_arrays(Model& model, const EventRules& rules, bool with_counts, EventArrays& out) {
    const int64_t q = rules.q, shots = rules.shots, per_word = rules.per_word;
    const nb::handle rates = rules.rates, slow_counts = rules.slow_counts;
    // The rates of the tables, then two for each probability.
    std::vector<Three>& weights = model.table_rates;
    const size_t tabled = weights.size();
    std::vector<uint8_t> always;
    const std::vector<double>& probabilities = model.probabilities.value;
    weights.resize(tabled + 2 * probabilities.size());
    // Most weights come from close_rate first and can be up to `margin` - 1 too small. The largest rate of a class and any
    // weight for which the difference matters become exact below. No order depends on it, since the rates of two
    // probabilities differ by more. The rates of tables have no such gap to the others.
    std::vector<uint8_t> close(probabilities.size(), 0);
    const uint64_t margin = kClose + rules.doubt;
    const auto settle = [&](size_t i) {
        const double p = probabilities[i];
        Three* to = weights.data() + tabled + 2 * i;
        close[i] = 0;
        if (exact_rate(p, to[0], rules.doubt)) {
            to[1] = without_zero(to[0], static_cast<uint64_t>(q));
            return false;
        }
        const nb::object made = rates(p, q);
        for (int j = 0; j < 6; ++j) {
            to[j / 3].w[j % 3] = nb::cast<uint64_t>(made[j + 1]);
        }
        return nb::cast<bool>(made[0]);
    };
    for (size_t i = 0; i < probabilities.size(); ++i) {
        Three rate;
        if (tabled == 0 && rules.doubt < uint64_t{1} << 62 && close_rate(probabilities[i], rate)) {
            Three* to = weights.data() + tabled + 2 * i;
            to[0] = rate;
            to[1] = without_zero(rate, static_cast<uint64_t>(q));
            // Their classes have to be sure, so rate - 1 and rate + margin - 2 need as many bits.
            close[i] = same_length(to[0], margin) && same_length(to[1], margin);
        }
        always.push_back(!close[i] && settle(i));
    }
    // The exact weight r, for one that can be close.
    const auto exact = [&](size_t r) -> const Three& {
        if (r >= tabled && close[(r - tabled) / 2]) {
            settle((r - tabled) / 2);
        }
        return weights[r];
    };

    // The sources with a rate, their keys 1 to 4 as one number, and the order.
    std::vector<Source>& sources = model.sources;
    size_t n = 0;
    std::vector<int64_t> distinct;
    std::vector<RateClass> classes;
    std::vector<int32_t> class_of(sources.size());
    constexpr size_t kRates = 192;      // a rate is below 2**192
    std::vector<int32_t> numbers;       // of the class with each e, or -1, kRates for each key
    std::vector<uint8_t> e_of(weights.size());
    for (size_t r = 0; r < weights.size(); ++r) {
        if (weights[r].w[2] == 0 && weights[r].w[1] != 0 && weights[r].w[0] != 0) {
            e_of[r] = static_cast<uint8_t>(64 + std::bit_width(weights[r].w[1]));
            continue;
        }
        Wide less = widened(weights[r]);
        if (less.length()) {
            less.subtract(Wide(1));
        }
        e_of[r] = static_cast<uint8_t>(less.length());
    }
    std::array<int16_t, 2048> known;    // the place of a key in `distinct`, or -1
    known.fill(-1);
    int32_t last_at = 0;
    for (Source& s : sources) {
        if (!s.tabled) {
            s.every = always[static_cast<size_t>(s.rate)] != 0;
            const bool single = s.rank == 1 && !s.every;
            s.kind = !single ? kSpan : q == 2 ? kFixed : kLine;
            s.rate = static_cast<int32_t>(tabled + 2 * static_cast<size_t>(s.rate) + single);
            const Three& r = weights[static_cast<size_t>(s.rate)];
            if (!s.every && (r.w[0] | r.w[1] | r.w[2]) == 0) {
                continue;
            }
        }
        int64_t size = s.entries;
        if (size > 8) {
            size = 5 + std::bit_width(static_cast<uint32_t>(size - 1));     // 9 for 9 to 16, and so on
        } else if (size > 1) {
            size += size & 1;
        }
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
                numbers.resize(numbers.size() + kRates, -1);
            }
            if (code < known.size() && rank < 16) {
                known[code] = static_cast<int16_t>(last_at);
            }
        }
        const auto rate = static_cast<size_t>(s.every ? 0 : s.rate);
        const int e = s.every ? 0 : e_of[rate];
        int32_t& number = numbers[static_cast<size_t>(last_at) * kRates + static_cast<size_t>(e)];
        if (number < 0) {
            number = static_cast<int32_t>(classes.size());
            classes.push_back({static_cast<size_t>(last_at), e, 0, {}});
        }
        RateClass& of = classes[static_cast<size_t>(number)];
        ++of.many;
        if (!s.every && above(weights[rate], of.largest)) {
            of.largest = weights[rate];
            of.rate = rate;
        }
        class_of[n] = number;
        if (&sources[n] != &s) {
            sources[n] = s;
        }
        ++n;
    }
    sources.resize(n);
    for (RateClass& c : classes) {
        if (c.many && !(distinct[c.group] >> 50)) {
            c.largest = exact(c.rate);
        }
    }
    // The classes in the order of their blocks, and the blocks.
    std::vector<size_t> class_order(classes.size());
    std::iota(class_order.begin(), class_order.end(), size_t{0});
    std::sort(class_order.begin(), class_order.end(), [&](size_t a, size_t b) {
        const RateClass &x = classes[a], &y = classes[b];
        return x.group != y.group ? distinct[x.group] < distinct[y.group] : x.e > y.e;
    });
    std::vector<Block> cut;
    std::vector<ClassShare> parts;
    for (size_t from = 0, to; from < class_order.size(); from = to) {
        const RateClass& k = classes[class_order[from]];
        for (to = from + 1; to < class_order.size() && classes[class_order[to]].group == k.group; ++to) {
        }
        if (distinct[k.group] >> 50) {
            for (int64_t i = 0; i < k.many; ++i) {      // one event in every shot
                cut.push_back({parts.size(), {}, {}});
                parts.push_back({class_order[from], 1, 0});
            }
        } else {
            cut_group(classes, class_order, from, to, rules, cut, parts);
        }
    }
    const size_t nb_ = cut.size();
    cut.push_back({parts.size(), {}, {}});

    // The sources of a class keep their order.
    std::vector<int32_t> order(n);
    {
        std::vector<int64_t> next(classes.size());
        int64_t at = 0;
        for (const size_t c : class_order) {
            next[c] = at;
            at += classes[c].many;
        }
        for (size_t s = 0; s < n; ++s) {
            order[static_cast<size_t>(next[static_cast<size_t>(class_of[s])]++)] = static_cast<int32_t>(s);
        }
    }

    const auto source = [&](int64_t i) -> const Source& {
        return sources[static_cast<size_t>(order[static_cast<size_t>(i)])];
    };

    std::vector<int64_t> first(nb_ + 1, 0);
    for (size_t b = 0; b < nb_; ++b) {
        first[b + 1] = first[b];
        for (size_t p = cut[b].first; p < cut[b + 1].first; ++p) {
            first[b + 1] += parts[p].many;
        }
    }

    std::vector<int64_t>& blocks = out.blocks;
    blocks.assign(nb_ * kBlockFields, 0);
    int64_t cells = 0, packed = 0, listed = 0;
    for (size_t b = 0; b < nb_; ++b) {
        const Source& s = source(first[b]);
        const int64_t k = first[b + 1] - first[b];
        int64_t* f = blocks.data() + b * kBlockFields;
        f[kKind] = s.kind;
        f[kEvery] = s.every;
        f[kValues] = !s.listed ? 0 : s.kind == kSpan ? (s.rank + per_word - 1) / per_word : 1;
        f[kFirst] = first[b];
        f[kCell] = -1;
        if (!s.every) {
            uint64_t in_table = 0;
            for (size_t p = cut[b].first; p < cut[b + 1].first; ++p) {
                in_table += parts[p].cells;
            }
            f[kMany] = static_cast<int64_t>(static_cast<uint64_t>(k) | in_table << 32);
            bool drops = in_table != 0;
            const Three& largest = classes[parts[cut[b].first].of].largest;
            int32_t last = -1;
            for (int64_t i = first[b]; !drops && i < first[b + 1]; ++i) {
                if (source(i).rate != last) {
                    last = source(i).rate;
                    drops = above(largest, weights[static_cast<size_t>(last)]);
                }
            }
            if (drops) {
                f[kCell] = cells;
                cells += k + (k & 1) + static_cast<int64_t>(in_table + (in_table & 1));
            }
        }
        f[kRank] = s.rank;
        const int64_t size = s.entries <= 1 ? 1 : s.entries <= 8 ? s.entries + (s.entries & 1)
                                                                 : int64_t{1} << std::bit_width(static_cast<uint32_t>(s.entries - 1));
        f[kWidth] = q == 2 ? (s.listed ? 0 : size) : size <= 8 && s.rank == 1 ? size : 0;
        if (f[kWidth]) {
            packed += k * f[kWidth];
        } else {
            for (int64_t i = first[b]; i < first[b + 1]; ++i) {
                listed += source(i).entries;
            }
        }
    }

    RawArray<uint64_t> table(static_cast<size_t>(cells));
    for (size_t b = 0; b < nb_; ++b) {
        const int64_t* f = blocks.data() + b * kBlockFields;
        if (f[kCell] < 0) {
            continue;
        }
        uint64_t* to = table.data.get() + f[kCell];
        const int64_t k = first[b + 1] - first[b];
        if (k & 1) {
            to[k] = 0;
        }
        uint64_t* in_table = to + k + (k & 1);
        size_t filled = 0;
        int64_t i = 0;
        for (size_t p = cut[b].first; p < cut[b + 1].first; ++p) {
            const ClassShare& part = parts[p];
            const Three& largest = classes[part.of].largest;
            const int bits = widened(largest).length();
            const Wide scale = part.cells ? quotient(Wide(static_cast<uint64_t>(part.many)).shifted(63 + bits),
                                                     times(cut[b].cell, part.cells))
                                          : quotient(Wide(1).shifted(63 + bits), widened(largest));
            const uint64_t by = scale.length() > 64 ? ~uint64_t{0} : scale.w[0];
            std::fill_n(in_table + filled, part.cells,
                        static_cast<uint64_t>(part.many) << 32 | static_cast<uint64_t>(i));
            filled += part.cells;
            int32_t last = -1;
            uint64_t bound = 0;
            for (const int64_t end = i + part.many; i < end; ++i) {
                const int32_t rate = source(first[b] + i).rate;
                if (rate != last) {
                    last = rate;
                    const auto of = static_cast<size_t>(rate);
                    if (of >= tabled && close[(of - tabled) / 2] && !same_word(weights[of], bits, margin)) {
                        settle((of - tabled) / 2);
                    }
                    const Three& r = weights[of];
                    bound = !part.cells && !above(largest, r) ? ~uint64_t{0} : keep_bound(r, bits, by);
                }
                to[i] = bound;
            }
        }
        if (filled & 1) {
            in_table[filled] = 0;
        }
    }

    RawArray<uint64_t> mean_words(3 * nb_);
    for (size_t b = 0; b < nb_; ++b) {
        std::copy(cut[b].mean.w, cut[b].mean.w + 3, mean_words.data.get() + 3 * b);
    }
    if (with_counts) {
        make_counts(blocks.data(), nb_, mean_words.data.get(), shots, slow_counts, out.counts, out.guide);
    }

    // The entries.
    if (q == 2) {
        // The blocks with masks, then the rows of the others.
        RawArray<uint32_t> entry(static_cast<size_t>(packed + listed));
        const uint32_t* from = model.masks.p.get();
        int64_t at = 0;
        for (size_t b = 0; b < nb_; ++b) {
            int64_t* f = blocks.data() + b * kBlockFields;
            f[kEntry] = at;
            const int64_t size = f[kWidth];
            for (int64_t i = first[b]; i < (size ? first[b + 1] : first[b]); ++i) {
                const Source& s = source(i);
                uint32_t* to = entry.data.get() + at;
                for (int64_t k = 0; k < s.entries; ++k) {
                    to[k] = from[s.entry + k];
                }
                for (int64_t k = s.entries; k < size; ++k) {
                    to[k] = 0;
                }
                at += size;
            }
        }
        std::vector<int64_t>& rows = out.short_entries;
        rows.assign(1, listed ? at : 0);
        const uint64_t* terms = model.terms.p.get();
        const int32_t* row_end = model.row_end.p.get();
        for (size_t b = 0; b < nb_; ++b) {
            int64_t* f = blocks.data() + b * kBlockFields;
            if (f[kWidth]) {
                continue;
            }
            f[kRow] = static_cast<int64_t>(rows.size()) - 1;
            for (int64_t i = first[b]; i < first[b + 1]; ++i) {
                const Source& s = source(i);
                int64_t e = s.entry;
                for (int32_t r = 0; r < s.rank; ++r) {
                    for (const int64_t end = row_end[s.row + r]; e < end; ++e) {
                        entry[static_cast<size_t>(at++)] = static_cast<uint32_t>(terms[e]) << kMaskBits | 1u;
                    }
                    rows.push_back(at);
                }
            }
        }
        out.entry = std::move(entry.data);
        out.n_entry = static_cast<size_t>(packed + listed);
        out.n_entries = rows.size();
    } else {
        // Each source as a whole array of kSlack values, whose length the processor can predict. The next source covers
        // what is too much.
        constexpr int64_t kSlack = 8;
        int64_t n_rows = 0;
        for (const Source& s : sources) {
            n_rows += s.rank;
        }
        const auto size = static_cast<size_t>(packed + listed);
        RawArray<uint64_t> entry(size + kSlack);
        RawArray<int64_t> rows(static_cast<size_t>(n_rows + 1 + kFieldRows));
        model.terms.need(kSlack);
        model.row_end.need(kFieldRows);
        const uint64_t* from = model.terms.p.get();
        const int32_t* row_end = model.row_end.p.get();
        int64_t at = 0, row = 0;
        rows[0] = 0;
        for (size_t b = 0; b < nb_; ++b) {
            int64_t* f = blocks.data() + b * kBlockFields;
            f[kRow] = row;
            f[kEntry] = at;
            for (int64_t i = first[b]; i < first[b + 1]; ++i) {
                const Source& s = source(i);
                uint64_t* to = entry.data.get() + at;
                std::memcpy(to, from + s.entry, kSlack * sizeof(uint64_t));
                if (s.entries > kSlack) {
                    std::memcpy(to, from + s.entry, static_cast<size_t>(s.entries) * sizeof(uint64_t));
                }
                int64_t* end = rows.data.get() + row + 1;
                row += s.rank;
                if (f[kWidth]) {
                    // One row, with at most one entry less than the width.
                    to[s.entries] = 0;
                    at += f[kWidth];
                    *end = at;
                    continue;
                }
                const int32_t* e = row_end + s.row;
                for (int32_t r = 0; r < kFieldRows; ++r) {
                    end[r] = at + e[r] - s.entry;
                }
                for (int32_t r = kFieldRows; r < s.rank; ++r) {
                    end[r] = at + e[r] - s.entry;
                }
                at += s.entries;
            }
        }
        out.wide_entry = std::move(entry.data);
        out.n_entry = size;
        out.entries = std::move(rows.data);
        out.n_entries = static_cast<size_t>(n_rows + 1);
    }
    out.mean = std::move(mean_words.data);
    std::vector<int64_t>& choice = out.choice;    // of each source, if there are any
    if (std::any_of(sources.begin(), sources.end(), [](const Source& s) { return s.set >= 0; })) {
        choice.resize(n);
        for (size_t i = 0; i < n; ++i) {
            choice[i] = source(static_cast<int64_t>(i)).set;
        }
    }
    out.cells = std::move(table.data);
    out.n_cells = static_cast<size_t>(cells / 2);
    return true;
}

template <class T>
RawArray<T> raw(std::unique_ptr<T[]>&& data) {
    RawArray<T> out(0);
    out.data = std::move(data);
    return out;
}

// The arrays blocks, cells, counts, guide, entries, entry, choice and mean of build_plan, without the cells of the sets,
// or None for a model that the Python builder takes. `mechanisms` is the list of a model, or its flat arrays as a tuple: the probability of each mechanism,
// its first generator, the first entry of each generator, both with the end of the last one, the target and the
// coefficient, any integer, of each entry, then the table of each mechanism, negative for none, or None for a model
// without tables, and the list of tables. rates(p) gives (one event in every shot,
// three limbs of the rate, three of the share of a source of one row), and slow_counts(low, middle, high) the first count and the thresholds of a mean in limbs.
nb::object poisson_plan(nb::handle mechanisms, nb::handle mechanism_type, int64_t q, int64_t width, int64_t shots,
                        int64_t block_sources, uint64_t limit, int rate_span, int64_t class_cells, int64_t per_word,
                        nb::handle rates,
                        nb::handle slow_counts, nb::handle table_index, nb::handle table_parts,
                        bool with_counts, uint64_t doubt) {
    if (!PyType_Check(mechanism_type.ptr()) || !can_plan(q, width) || !names.ok()) {
        return nb::none();
    }
    Model model(static_cast<uint64_t>(q), width, table_index, table_parts);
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
    if (!plan_arrays(model, {q, width, shots, block_sources, limit, rate_span, class_cells, per_word, rates,
                             slow_counts, doubt}, with_counts, a)) {
        return nb::none();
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

namespace {

// Copies a list first and builds the sources from the copy later: the pass over many small objects alone takes less time
// than one that does both, since the processor waits for several of them at once.
bool copy_list(PyObject* list, PyTypeObject* type, int64_t width, ListCopy& copy) {
    const getattrofunc get = type->tp_getattro;
    const auto n = static_cast<size_t>(PyList_GET_SIZE(list));
    if (get == nullptr) {
        return false;
    }
    copy.clear();
    copy.probability.reserve(n);
    copy.first.reserve(n + 1);
    size_t entries = 0;     // copy.target and copy.value are longer, so that an entry needs no check for room
    copy.target.resize(copy.target.capacity());
    copy.value.resize(copy.target.size());
    const int64_t limit = std::min<int64_t>(width, INT32_MAX);
    const nb::int_ one(1);
    int32_t other = 0;
    for (size_t i = 0; i < n; ++i) {
        // Reading a field can run Python code that changes the list, so it is read again for each mechanism.
        if (static_cast<size_t>(PyList_GET_SIZE(list)) != n) {
            return false;
        }
        const nb::object mechanism = nb::borrow(PyList_GET_ITEM(list, static_cast<Py_ssize_t>(i)));
        if (Py_TYPE(mechanism.ptr()) != type) {
            return false;
        }
        const nb::object p = nb::steal(get(mechanism.ptr(), names.probability));
        const nb::object table = nb::steal(get(mechanism.ptr(), names.table));
        const nb::object generators = nb::steal(get(mechanism.ptr(), names.generators));
        if (!p.is_valid() || !table.is_valid() || !generators.is_valid()) {
            PyErr_Clear();
            return false;
        }
        if (!table.is_none() || !PyFloat_CheckExact(p.ptr()) || !PyList_CheckExact(generators.ptr())) {
            return false;
        }
        const double x = PyFloat_AS_DOUBLE(p.ptr());
        if (!(x >= 0.0 && x <= 1.0)) {
            return false;
        }
        copy.probability.push_back(x);
        const Py_ssize_t rank = PyList_GET_SIZE(generators.ptr());
        if (copy.offset.size() + static_cast<size_t>(rank) > INT32_MAX) {
            return false;
        }
        for (Py_ssize_t g = 0; g < rank; ++g) {
            PyObject* generator = PyList_GET_ITEM(generators.ptr(), g);
            if (!PyDict_CheckExact(generator)) {
                return false;
            }
            const size_t end = entries + static_cast<size_t>(PyDict_GET_SIZE(generator));
            if (end > copy.target.size()) {
                if (end > INT32_MAX) {
                    return false;
                }
                copy.target.resize(std::max(2 * end, 6 * n));
                copy.value.resize(copy.target.size());
            }
            // Nothing here runs Python code, so the dict stays as it is.
            Py_ssize_t at = 0;
            PyObject *key, *item;
            for (; entries < end; ++entries) {
                int64_t t, v = 1;
                if (!PyDict_Next(generator, &at, &key, &item) || !exact_int(key, t) || t < 0 || t >= limit ||
                    (item != one.ptr() && (!exact_int(item, v) || v != static_cast<int32_t>(v)))) {
                    return false;
                }
                copy.target[entries] = static_cast<int32_t>(t);
                copy.value[entries] = static_cast<int32_t>(v);
                other |= static_cast<int32_t>(v) ^ 1;
            }
            copy.offset.push_back(static_cast<int32_t>(end));
        }
        copy.first.push_back(static_cast<int32_t>(copy.offset.size() - 1));
    }
    copy.target.resize(entries);
    copy.value.resize(entries);
    copy.ones = other == 0;
    return true;
}

}  // namespace

bool plan_of_list(nb::handle mechanisms, nb::handle type, const EventRules& rules, EventArrays& out, ListCopy& copy) {
    if (!PyList_CheckExact(mechanisms.ptr()) || PyList_GET_SIZE(mechanisms.ptr()) == 0 || !PyType_Check(type.ptr()) ||
        !can_plan(rules.q, rules.width) || !names.ok()) {
        return false;
    }
    Model model(static_cast<uint64_t>(rules.q), rules.width, nb::handle(), nb::handle());
    return copy_list(mechanisms.ptr(), reinterpret_cast<PyTypeObject*>(type.ptr()), rules.width, copy) &&
           model.read(copy) && plan_arrays(model, rules, false, out);
}

bool plan_of_columns(const ModelColumnsView& m, const EventRules& rules, EventArrays& out) {
    if (!can_plan(rules.q, rules.width)) {
        return false;
    }
    Model model(static_cast<uint64_t>(rules.q), rules.width, nb::handle(), nb::handle());
    return model.read(m.n_mech, m.probability, m.first, m.offset, m.target, m.coefficient, nullptr, {}) &&
           plan_arrays(model, rules, false, out);
}

void bind_poisson_build(nb::module_& m) {
    m.def("poisson_plan", &poisson_plan, "mechanisms"_a, "mechanism_type"_a, "q"_a, "width"_a, "shots"_a,
          "block_sources"_a, "limit"_a, "rate_span"_a, "class_cells"_a, "per_word"_a, "rates"_a, "slow_counts"_a, "table_index"_a, "table_parts"_a,
          "with_counts"_a, "doubt"_a = 0);
}

}  // namespace sdim_native
