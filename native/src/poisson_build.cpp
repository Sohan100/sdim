// The plan of the event sampler (sdim._poisson_build.build_plan) for a model of a prime dimension without tables, from
// its list of mechanisms or from flat arrays. Every array has the bytes of the numba builder.
//
// docs/noise-events.md defines the tables by exact integers and floors. The numbers here have up to four limbs of 64
// bits. A floor comes from a lower bound of known error, and where that does not decide it, from a product.
#include "numpy_out.hpp"
#include "poisson_rows.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

enum { kKind, kEvery, kValues, kFirst, kBits, kCell, kCount, kThreshold, kRoom, kRank, kRow, kWidth, kEntry };
enum : uint8_t { kFixed, kLine, kSpan };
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

struct Rate {
    bool every = false;   // one event in every shot
    Three all{}, share{};  // the rate, and its part that is not the event 0 of a single row

    static bool zero(const Three& x) { return (x.w[0] | x.w[1] | x.w[2]) == 0; }
};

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
    int32_t probability;
    int32_t target;     // the smallest
    int32_t row;        // at q > 2 its first row
    int32_t rank;
};

template <class T>
struct Grow {
    std::unique_ptr<T[]> p;
    size_t n = 0, room = 0;

    // Room for `more` values past the end.
    T* need(size_t more) {
        if (room - n < more) {
            room = std::max(2 * room, n + more);
            std::unique_ptr<T[]> q(new T[room]);
            if (n) {
                std::memcpy(q.get(), p.get(), n * sizeof(T));
            }
            p = std::move(q);
        }
        return p.get() + n;
    }
};

struct Term {
    int32_t target;
    int32_t value;
};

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

// The sources of a model. read() is false for a model that the Python builder takes.
class Model {
public:
    Probabilities probabilities;
    std::vector<Source> sources;
    Grow<uint32_t> masks;     // q = 2: target * 16 + the rows of the source that have it
    Grow<Term> terms;         // q > 2: the rows, by target
    std::vector<int32_t> row_end;

    Model(uint64_t q, int64_t width) : q_(q), width_(width) {}

    // Mechanism i has the generators first[i] .. first[i + 1] - 1, and generator g the entries
    // offset[g] .. offset[g + 1] - 1.
    bool read(size_t n, const double* probability, const int64_t* first, const int64_t* offset, const int64_t* target,
              const int64_t* value) {
        if (!start(n)) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const auto r = static_cast<size_t>(first[i + 1] - first[i]);
            if (!add(probability[i], r, offset + first[i], target, value)) {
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
        std::vector<int64_t> offset, target, value;     // of one mechanism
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
            if (!PyFloat_CheckExact(p.ptr()) || !table.is_none() || !PyList_CheckExact(generators.ptr())) {
                return false;
            }
            const auto r = static_cast<size_t>(PyList_GET_SIZE(generators.ptr()));
            offset.assign(1, 0);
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
                while (PyDict_Next(generator, &at, &key, &item)) {
                    if (end == most || !exact_int(key, target[end]) || !exact_int(item, value[end])) {
                        return false;
                    }
                    ++end;
                }
                offset.push_back(static_cast<int64_t>(end));
            }
            if (!add(PyFloat_AS_DOUBLE(p.ptr()), r, offset.data(), target.data(), value.data())) {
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

    bool add(double probability, size_t r, const int64_t* offset, const int64_t* target, const int64_t* value) {
        if (!(probability >= 0.0 && probability <= 1.0)) {
            return false;
        }
        const int32_t which = probabilities.index(probability);
        return q_ == 2 ? add_qubit(which, r, offset, target, value) : add_odd(which, r, offset, target, value);
    }

    bool outside(int64_t target) const { return static_cast<uint64_t>(target) >= static_cast<uint64_t>(width_); }

    bool add_qubit(int32_t which, size_t r, const int64_t* offset, const int64_t* target, const int64_t* value) {
        if (r > kFieldRows) {
            return false;
        }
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

    // The reduced row echelon form of the generators.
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
                    static_cast<int32_t>(row_end.size()), static_cast<int32_t>(rows)};
        Term* out = terms.need(n);
        for (size_t p = 0; p < rows; ++p) {
            const Term* from = read + end[order[p]];
            const size_t size = end[order[p] + 1] - end[order[p]];
            const auto lead = static_cast<uint64_t>(from[0].value);
            const uint64_t scale = lead == 1 ? 1 : inverse_mod(lead, q_);
            for (size_t i = 0; i < size; ++i) {
                *out++ = {from[i].target, static_cast<int32_t>(times(static_cast<uint64_t>(from[i].value), scale))};
            }
            terms.n += size;
            row_end.push_back(static_cast<int32_t>(terms.n));
        }
        sources.push_back(made);
        return true;
    }

    bool add_odd(int32_t which, size_t r, const int64_t* offset, const int64_t* target, const int64_t* value) {
        if (terms.n > INT32_MAX - 24 || row_end.size() > INT32_MAX - kFieldRows) {
            return false;
        }
        if (add_reduced(which, r, offset, target, value)) {
            return true;
        }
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
        Source made{static_cast<int64_t>(terms.n), 0, which, read_[0].target, static_cast<int32_t>(row_end.size()), 0};
        if (r == 1) {
            Term* out = terms.need(n);
            const uint64_t scale = read_[0].value == 1 ? 1 : inverse_mod(read_[0].value, q_);
            for (size_t i = 0; i < n; ++i) {
                out[i] = {read_[i].target, static_cast<int32_t>(times(read_[i].value, scale))};
            }
            terms.n += n;
            row_end.push_back(static_cast<int32_t>(terms.n));
            made.rank = 1;
        } else {
            columns_.clear();
            for (const Read& x : read_) {
                if (columns_.empty() || columns_.back() != x.target) {
                    columns_.push_back(x.target);
                }
            }
            const size_t w = columns_.size();
            matrix_.assign(r * w, 0);
            size_t c = 0;
            for (const Read& x : read_) {
                c += columns_[c] != x.target;
                matrix_[static_cast<size_t>(x.row) * w + c] = x.value;
            }
            const size_t rank = reduce(r, w);
            for (size_t p = 0; p < rank; ++p) {
                Term* out = terms.need(w);
                for (size_t i = 0; i < w; ++i) {
                    const uint64_t v = matrix_[p * w + i];
                    *out = {columns_[i], static_cast<int32_t>(v)};
                    out += v != 0;
                    terms.n += v != 0;
                }
                row_end.push_back(static_cast<int32_t>(terms.n));
            }
            made.rank = static_cast<int32_t>(rank);
        }
        if (terms.n > INT32_MAX || row_end.size() > INT32_MAX) {
            return false;
        }
        made.entries = static_cast<int32_t>(static_cast<int64_t>(terms.n) - made.entry);
        sources.push_back(made);
        return true;
    }

    // x mod q for x < q**2. A division of 32 bits is much faster than one of 64 on many CPUs.
    uint64_t mod(uint64_t x) const {
        return q_ <= 65536 ? static_cast<uint32_t>(x) % static_cast<uint32_t>(q_) : x % q_;
    }

    uint64_t times(uint64_t a, uint64_t b) const { return b == 1 ? a : mod(a * b); }

    size_t reduce(size_t r, size_t w) {
        uint64_t* a = matrix_.data();
        size_t done = 0;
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
    std::vector<int32_t> columns_;
    std::vector<uint64_t> matrix_;
};

// --------------------------------------------------------------------------
// Choice tables (sdim._poisson_tables.choice_table).

// Sets left[x] to the difference of the floors of 2**64 S / L for the partial sums S of the k rates.
template <class Weight>
void choice_weights(int64_t k, const Three& sum, Weight weight, uint64_t* left) {
    Wide whole;
    std::copy(sum.w, sum.w + 3, whole.w);
    const int shift = 192 - whole.length();
    const Wide scaled = whole.shifted(shift);
    // inverse = floor(2**255 / (top + 1)) < 2**128 for the top 128 bits of `scaled`. The high half of its product with
    // the top 128 bits of the scaled S is at most 3 below 2**63 * 2**64 S / L.
    Wide top;
    top.w[0] = scaled.w[1];
    top.w[1] = scaled.w[2];
    top.add(Wide(1));
    const Pair inverse = quotient(Wide(1).shifted(255), top).low();
    constexpr uint64_t below = (uint64_t{1} << 63) - 1;
    Wide part;
    uint64_t reached = 0;
    for (int64_t x = 0; x < k; ++x) {
        const uint64_t before = reached;
        if (x == k - 1) {
            left[x] = 0 - before;   // 2**64 - before
            break;
        }
        const Three& add = weight(x);
        uint64_t t = part.w[0] + add.w[0];
        uint64_t carry = t < add.w[0];
        part.w[0] = t;
        t = part.w[1] + carry;
        carry = t < carry;
        t += add.w[1];
        carry += t < add.w[1];
        part.w[1] = t;
        part.w[2] += add.w[2] + carry;
        const Wide s = part.shifted(shift);
        const Pair product = mul_high(Pair{s.w[2], s.w[1]}, inverse);
        reached = product.hi << 1 | product.lo >> 63;
        if ((product.lo & below) >= below - 4) {
            // The floor is this or one more, which is common: equal rates in a block of 2**k sources. It is below 2**64,
            // since S < L.
            reached += reached != ~uint64_t{0} && !part.shifted(64).less(times(whole, reached + 1));
        }
        left[x] = reached - before;
    }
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

// The arrays blocks, cells, counts, guide, entries and entry of build_plan, or None for a model that the Python
// builder takes. `mechanisms` is the list of a model, or its flat arrays as a tuple: the probability of each mechanism,
// its first generator, the first entry of each generator, both with the end of the last one, and the target and the
// coefficient, any integer, of each entry. rates(p) gives (one event in every shot, three limbs of the rate, three of the share of a source of
// one row), and slow_counts(low, middle, high) the first count and the thresholds of a mean in limbs.
nb::object poisson_plan(nb::handle mechanisms, nb::handle mechanism_type, int64_t q, int64_t width, int64_t shots,
                        int64_t block_sources, uint64_t limit, int64_t per_word, nb::handle rates,
                        nb::handle slow_counts) {
    if (!PyType_Check(mechanism_type.ptr()) || q < 2 || q > INT32_MAX ||
        width < 1 || width > (q == 2 ? int64_t{1} << (32 - kMaskBits) : int64_t{INT32_MAX}) || !names.ok()) {
        return nb::none();
    }
    Model model(static_cast<uint64_t>(q), width);
    if (PyTuple_CheckExact(mechanisms.ptr())) {
        const auto [probability, first, offset, target, value] =
            nb::cast<std::tuple<Doubles, Integers, Integers, Integers, Integers>>(mechanisms, false);
        const size_t n = probability.shape(0), entries = target.shape(0);
        if (offset.shape(0) == 0 || value.shape(0) != entries || !offsets(first, n, offset.shape(0) - 1) ||
            !offsets(offset, offset.shape(0) - 1, entries)) {
            throw std::invalid_argument("the arrays are not those of a model");
        }
        if (!model.read(n, probability.data(), first.data(), offset.data(), target.data(), value.data())) {
            return nb::none();
        }
    } else if (!PyList_CheckExact(mechanisms.ptr()) ||
               !model.read(mechanisms.ptr(), reinterpret_cast<PyTypeObject*>(mechanism_type.ptr()))) {
        return nb::none();
    }
    std::vector<Rate> rate(model.probabilities.value.size());
    for (size_t i = 0; i < rate.size(); ++i) {
        const nb::object made = rates(model.probabilities.value[i], q);
        rate[i].every = nb::cast<bool>(made[0]);
        for (int j = 0; j < 3; ++j) {
            rate[i].all.w[j] = nb::cast<uint64_t>(made[1 + j]);
            rate[i].share.w[j] = nb::cast<uint64_t>(made[4 + j]);
        }
    }

    // The sources with a rate, their keys 1 to 4 as one number, and the order.
    std::vector<Source>& sources = model.sources;
    size_t n = 0;
    std::vector<int64_t> distinct;
    std::vector<int32_t> key_of(sources.size());
    int64_t last = -1;
    int32_t last_at = 0;
    for (const Source& s : sources) {
        const Rate& r = rate[static_cast<size_t>(s.probability)];
        const bool single = s.rank == 1 && !r.every;
        if (!r.every && Rate::zero(single ? r.share : r.all)) {
            continue;
        }
        int64_t size = s.entries;
        if (size > 8) {
            size = 5 + std::bit_width(static_cast<uint32_t>(size - 1));     // 9 for 9 to 16, and so on
        } else if (size > 1) {
            size += size & 1;
        }
        const int64_t kind = !single ? kSpan : q == 2 ? kFixed : kLine;
        const int64_t listed = q != 2 && !single ? s.rank : 0;
        const int64_t key = (int64_t{r.every} << 2 | kind) << 48 | listed << 8 | size;
        if (key != last) {
            const auto at = std::find(distinct.begin(), distinct.end(), key);
            last_at = static_cast<int32_t>(at - distinct.begin());
            if (at == distinct.end()) {
                if (distinct.size() >= 4096) {
                    return nb::none();
                }
                distinct.push_back(key);
            }
            last = key;
        }
        key_of[n] = last_at;
        sources[n++] = s;
    }
    sources.resize(n);
    const size_t n_keys = distinct.size();
    std::vector<int32_t> place(n_keys);     // of a key in increasing order
    std::vector<int64_t> sorted = distinct;
    std::sort(sorted.begin(), sorted.end());
    for (size_t k = 0; k < n_keys; ++k) {
        place[k] = static_cast<int32_t>(std::lower_bound(sorted.begin(), sorted.end(), distinct[k]) - sorted.begin());
    }
    std::vector<int32_t> order(n), by_target(n);
    if (static_cast<size_t>(width) <= 16 * n) {
        std::vector<int32_t> start(static_cast<size_t>(width) + 1, 0);
        for (const Source& s : sources) {
            ++start[static_cast<size_t>(s.target) + 1];
        }
        for (size_t t = 0; t < static_cast<size_t>(width); ++t) {
            start[t + 1] += start[t];
        }
        for (size_t s = 0; s < n; ++s) {
            by_target[static_cast<size_t>(start[static_cast<size_t>(sources[s].target)]++)] = static_cast<int32_t>(s);
        }
    } else {
        for (size_t s = 0; s < n; ++s) {
            by_target[s] = static_cast<int32_t>(s);
        }
        std::stable_sort(by_target.begin(), by_target.end(), [&](int32_t a, int32_t b) {
            return sources[static_cast<size_t>(a)].target < sources[static_cast<size_t>(b)].target;
        });
    }
    std::vector<int64_t> ends(n_keys + 1, 0);
    for (size_t s = 0; s < n; ++s) {
        ++ends[static_cast<size_t>(place[static_cast<size_t>(key_of[s])]) + 1];
    }
    for (size_t k = 0; k < n_keys; ++k) {
        ends[k + 1] += ends[k];
    }
    for (const int32_t s : by_target) {
        order[static_cast<size_t>(ends[static_cast<size_t>(place[static_cast<size_t>(key_of[static_cast<size_t>(s)])])]++)] = s;
    }

    const auto source = [&](int64_t i) -> const Source& {
        return sources[static_cast<size_t>(order[static_cast<size_t>(i)])];
    };
    const auto weight = [&](int64_t i) -> const Three& {
        const Source& s = source(i);
        const Rate& r = rate[static_cast<size_t>(s.probability)];
        return s.rank == 1 && !r.every ? r.share : r.all;
    };

    // The blocks.
    std::vector<int64_t> first;
    std::vector<Three> mean;
    Three sum{};
    int32_t block_key = -1;
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
        const auto s = static_cast<size_t>(order[static_cast<size_t>(i)]);
        const Three& add = weight(i);
        const bool every = rate[static_cast<size_t>(sources[s].probability)].every;
        Three t;
        t.w[0] = sum.w[0] + add.w[0];
        uint64_t carry = t.w[0] < add.w[0];
        t.w[1] = sum.w[1] + carry;
        carry = t.w[1] < carry;
        t.w[1] += add.w[1];
        carry += t.w[1] < add.w[1];
        t.w[2] = sum.w[2] + add.w[2] + carry;
        const bool full = t.w[2] > limit || (t.w[2] == limit && (t.w[1] | t.w[0]) != 0);
        if (key_of[s] != block_key || every || full || i - first.back() == block_sources) {
            first.push_back(i);
            mean.push_back(add);
            t = add;
            block_key = key_of[s];
        }
        mean.back() = sum = t;
    }
    const size_t nb_ = first.size();
    first.push_back(static_cast<int64_t>(n));

    std::vector<int64_t> blocks(nb_ * kBlockFields, 0);
    int64_t cells = 0, most = 2, packed = 0, listed = 0;
    for (size_t b = 0; b < nb_; ++b) {
        const Source& s = source(first[b]);
        const Rate& r = rate[static_cast<size_t>(s.probability)];
        const int64_t k = first[b + 1] - first[b];
        const bool single = s.rank == 1 && !r.every;
        int64_t* f = blocks.data() + b * kBlockFields;
        f[kKind] = !single ? kSpan : q == 2 ? kFixed : kLine;
        f[kEvery] = r.every;
        f[kValues] = q == 2 ? 0 : single ? 1 : (s.rank + per_word - 1) / per_word;
        f[kFirst] = first[b];
        f[kBits] = r.every ? 0 : std::max<int64_t>(1, std::bit_width(static_cast<uint64_t>(k - 1)));
        f[kCell] = cells;
        f[kRank] = s.rank;
        const int64_t size = s.entries <= 1 ? 1 : s.entries <= 8 ? s.entries + (s.entries & 1)
                                                                 : int64_t{1} << std::bit_width(static_cast<uint32_t>(s.entries - 1));
        f[kWidth] = q == 2 || (size <= 8 && s.rank == 1) ? size : 0;
        if (!r.every) {
            cells += int64_t{1} << f[kBits];
            most = std::max(most, int64_t{1} << f[kBits]);
        }
        if (f[kWidth]) {
            packed += k * f[kWidth];
        } else {
            for (int64_t i = first[b]; i < first[b + 1]; ++i) {
                listed += source(i).entries;
            }
        }
    }

    RawArray<uint64_t> table(static_cast<size_t>(2 * cells));
    {
        RawArray<uint64_t> left(static_cast<size_t>(most));
        RawArray<int32_t> small(static_cast<size_t>(most) + 1), large(static_cast<size_t>(most) + 1);
        for (size_t b = 0; b < nb_; ++b) {
            const int64_t* f = blocks.data() + b * kBlockFields;
            if (f[kEvery]) {
                continue;
            }
            const int64_t k = first[b + 1] - first[b];
            choice_weights(k, mean[b], [&](int64_t x) -> const Three& { return weight(first[b] + x); },
                           left.data.get());
            fill_choice(k, static_cast<int>(f[kBits]), left.data.get(), small.data.get(), large.data.get(),
                        table.data.get() + 2 * f[kCell]);
        }
    }

    // The counts. Blocks of equal means share the work, not the table.
    std::vector<uint64_t> counts;
    constexpr size_t kGuide = size_t{1} << kGuideBits;
    std::vector<int32_t> guide(nb_ * kGuide, 0);
    std::vector<size_t> made;
    const int shift = std::countr_zero(static_cast<uint64_t>(shots));
    for (size_t b = 0; b < nb_; ++b) {
        int64_t* f = blocks.data() + b * kBlockFields;
        f[kThreshold] = static_cast<int64_t>(counts.size());
        if (f[kEvery]) {
            f[kRoom] = shots;
            continue;
        }
        const auto same = std::find_if(made.begin(), made.end(), [&](size_t o) {
            return std::equal(mean[o].w, mean[o].w + 3, mean[b].w);
        });
        if (same != made.end()) {
            const int64_t* o = blocks.data() + *same * kBlockFields;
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
        std::copy(mean[b].w, mean[b].w + 3, total.w);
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

    // The entries.
    nb::object entry_out, entries_out;
    if (q == 2) {
        RawArray<uint32_t> entry(static_cast<size_t>(packed));
        const uint32_t* from = model.masks.p.get();
        int64_t at = 0;
        for (size_t b = 0; b < nb_; ++b) {
            int64_t* f = blocks.data() + b * kBlockFields;
            f[kEntry] = at;
            const int64_t size = f[kWidth];
            for (int64_t i = first[b]; i < first[b + 1]; ++i) {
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
        entry_out = entry_array(std::move(entry), static_cast<size_t>(packed));
        entries_out = numpy_array<int64_t>(std::vector<int64_t>(1, 0));
    } else {
        const auto uq = static_cast<uint64_t>(q);
        std::vector<uint64_t> scaled;   // v 2**32 mod q for small q
        if (q <= 4096) {
            scaled.resize(static_cast<size_t>(q));
            for (uint64_t v = 0; v < uq; ++v) {
                scaled[v] = (v << 32) % uq;
            }
        }
        RawArray<uint64_t> entry(static_cast<size_t>(packed + listed));
        std::vector<int64_t> rows(1, 0);
        rows.reserve(model.row_end.size() + 1);
        const Term* from = model.terms.p.get();
        int64_t at = 0;
        for (size_t b = 0; b < nb_; ++b) {
            int64_t* f = blocks.data() + b * kBlockFields;
            f[kRow] = static_cast<int64_t>(rows.size()) - 1;
            f[kEntry] = at;
            for (int64_t i = first[b]; i < first[b + 1]; ++i) {
                const Source& s = source(i);
                int64_t e = s.entry;
                const int64_t begin = at;
                for (int32_t r = 0; r < s.rank; ++r) {
                    for (const int64_t end = model.row_end[static_cast<size_t>(s.row + r)]; e < end; ++e) {
                        const auto v = static_cast<uint64_t>(from[e].value);
                        const uint64_t m = scaled.empty() ? (v << 32) % uq : scaled[v];
                        entry[static_cast<size_t>(at++)] = m << 32 | static_cast<uint64_t>(from[e].target);
                    }
                    if (f[kWidth]) {
                        while (at < begin + f[kWidth]) {
                            entry[static_cast<size_t>(at++)] = 0;
                        }
                    }
                    rows.push_back(at);
                }
            }
        }
        entry_out = numpy_array<uint64_t>(std::move(entry), static_cast<size_t>(packed + listed));
        entries_out = numpy_array<int64_t>(std::move(rows));
    }
    return nb::make_tuple(numpy_array<int64_t>(std::move(blocks), nb_, kBlockFields),
                          numpy_array<uint64_t>(std::move(table), static_cast<size_t>(cells), 2),
                          numpy_array<uint64_t>(std::move(counts)), numpy_array<int32_t>(std::move(guide)), entries_out,
                          entry_out);
}

}  // namespace

void bind_poisson_build(nb::module_& m) {
    m.def("poisson_plan", &poisson_plan, "mechanisms"_a, "mechanism_type"_a, "q"_a, "width"_a, "shots"_a,
          "block_sources"_a, "limit"_a, "per_word"_a, "rates"_a, "slow_counts"_a);
}

}  // namespace sdim_native
