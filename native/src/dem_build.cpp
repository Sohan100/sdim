// The per-gate passes of sdim.dem.DetectorErrorModel.from_circuit: reading the plain noise gates
// (_noise_rows) and making the error mechanisms from the unit-fault responses (_Compiled.mechanisms).
// Each returns None for anything other than the plain case, and the Python code then does the work
// itself, so every error but a merge's is raised by Python. Probabilities are only compared and divided
// (one IEEE division, as Python's float division) here, and merged in integer arithmetic exactly as
// sdim.dem._merge_pair merges them (merge_pair_exact, with its ValueError).
#include "compile.hpp"
#include "dem_parts.hpp"
#include "model_store.hpp"
#include "numpy_out.hpp"
#include "scratch_lease.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>

#include <algorithm>
#include <cmath>
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include "signals.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {


bool exact_int(PyObject* value, int64_t& out) {
    if (!PyLong_CheckExact(value)) return false;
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
    out = static_cast<int64_t>(v);
    return true;
}

PyObject* interned(const char* text) {
    PyObject* s = PyUnicode_InternFromString(text);
    if (s == nullptr) throw nb::python_error();
    return s;
}

// The fields of an ErrorMechanism, in the order its __init__ sets them.
PyObject** mechanism_fields() {
    static PyObject* names[4] = {nullptr};
    const char* raw[4] = {"probability", "generators", "source", "table"};
    // One by one, since a call that found no memory for a name leaves it for the next call.
    for (int f = 0; f < 4; ++f)
        if (names[f] == nullptr) names[f] = interned(raw[f]);
    return names;
}

// int64 modular inverse of a mod q (0 < a < q), or 0 when gcd(a, q) != 1.
int64_t inverse_mod(int64_t a, int64_t d) {
    int64_t r0 = d, r1 = a, s0 = 0, s1 = 1;
    while (r1 != 0) {
        const int64_t q = r0 / r1;
        int64_t t = r0 - q * r1;
        r0 = r1;
        r1 = t;
        t = s0 - q * s1;
        s0 = s1;
        s1 = t;
    }
    if (r0 != 1) return 0;
    return s0 < 0 ? s0 + d : s0;
}

// sdim.dem._merge_pair in integer arithmetic: a + b - a * b of two doubles in [0, 1], rounded once
// to the nearest double (ties to even), as Python's division of the exact ints gives it.  Each
// input is m * 2**x (m < 2**53, x >= -1074), so every term is an integer in units of 2**-kOffset
// and the exact value fits in kLimbs 64-bit limbs.
constexpr int kOffset = 2200;
constexpr int kLimbs = 36;

// a * b as hi * 2**64 + lo, in 64-bit arithmetic (MSVC has no unsigned __int128).
void mul_wide(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) {
    const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, b0 = b & 0xFFFFFFFFu, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    lo = (mid << 32) | (p00 & 0xFFFFFFFFu);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

struct Wide {
    uint64_t limb[kLimbs] = {};

    // Adds (or subtracts, for sign < 0) (hi * 2**64 + lo) * 2**shift.
    void add(uint64_t lo, uint64_t hi, int shift, int sign) {
        int k = shift / 64;
        const int r = shift % 64;
        uint64_t parts[3] = {lo, hi, 0};
        if (r) {
            parts[2] = parts[1] >> (64 - r);
            parts[1] = (parts[1] << r) | (parts[0] >> (64 - r));
            parts[0] <<= r;
        }
        uint64_t carry = 0;
        for (int j = 0; k < kLimbs; ++j, ++k) {
            const uint64_t part = j < 3 ? parts[j] : 0;
            if (j >= 3 && carry == 0) break;
            if (sign > 0) {
                const uint64_t s = limb[k] + part;
                const uint64_t t = s + carry;
                carry = (s < part ? 1 : 0) + (t < carry ? 1 : 0);
                limb[k] = t;
            } else {
                const uint64_t sub = part + carry;
                const uint64_t high = sub < carry ? 1 : 0;
                carry = high + (limb[k] < sub ? 1 : 0);
                limb[k] -= sub;
            }
        }
    }
    bool bit(int i) const { return i >= 0 && ((limb[i / 64] >> (i % 64)) & 1); }
    bool any_below(int i) const {
        for (int k = 0; k < kLimbs && 64 * k < i; ++k) {
            const int top = i - 64 * k;
            const uint64_t mask = top >= 64 ? ~uint64_t{0} : ((uint64_t{1} << top) - 1);
            if (limb[k] & mask) return true;
        }
        return false;
    }
    int top() const {
        for (int k = kLimbs - 1; k >= 0; --k)
            if (limb[k]) return 64 * k + 63 - std::countl_zero(limb[k]);
        return -1;
    }
    uint64_t bits_from(int lsb, int count) const {  // bits lsb .. lsb + count - 1, count <= 53
        uint64_t out = 0;
        for (int c = count - 1; c >= 0; --c) out = (out << 1) | (bit(lsb + c) ? 1 : 0);
        return out;
    }
};

void decode(double x, uint64_t& m, int& e) {
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    const int field = static_cast<int>((bits >> 52) & 0x7FF);
    m = bits & ((uint64_t{1} << 52) - 1);
    if (field) m |= uint64_t{1} << 52;
    e = field ? field - 1075 : -1074;
}

[[noreturn]] void refuse_merge(double x) {
    char* text = PyOS_double_to_string(x, 'r', 0, Py_DTSF_ADD_DOT_0, nullptr);
    if (text == nullptr) throw nb::python_error();
    std::string message = std::string("cannot merge a mechanism with probability ") + text + ": it is not in [0, 1]";
    PyMem_Free(text);
    throw nb::value_error(message.c_str());
}

// a * b = p + e exactly (Dekker's product), when every partial product below stays a normal number.
// It needs each operation rounded on its own: this file is compiled without fused multiply-adds.
inline void two_product(double a, double b, double& p, double& e) {
    p = a * b;
    constexpr double split = 134217729.0;  // 2**27 + 1
    double t = split * a;
    const double ah = t - (t - a), al = a - ah;
    t = split * b;
    const double bh = t - (t - b), bl = b - bh;
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

// a + b = s + e exactly (Knuth's two-sum).
inline void two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    const double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

// merge_pair_exact's result from double-double arithmetic, or false where it cannot be sure of it:
// an operand below 2**-400 (where the products could leave the normal range) or a sum within the
// error bound of the midpoint between two doubles.  Then the integer path decides.
bool merge_pair_fast(double a, double b, double& out) {
    if (!(a >= 0x1p-400 && b >= 0x1p-400)) return false;
    double ph, pl, sh, sl, th, tl, x, err;
    two_product(a, b, ph, pl);  // a b = ph + pl
    two_sum(a, b, sh, sl);      // a + b = sh + sl
    two_sum(sh, -ph, th, tl);   // sh - ph = th + tl, so a + b - a b = th + tl + sl - pl exactly
    // Within 2**-52 (|tl| + |sl| + |pl|) of tl + sl - pl: two roundings, each below 2**-53 of that sum.
    const double low = (tl + sl) - pl;
    two_sum(th, low, x, err);   // th + low = x + err exactly
    const double bound = 0x1p-50 * ((std::fabs(tl) + std::fabs(sl)) + std::fabs(pl));
    // a + b - a b lies within `bound` of x + err, with x positive and at most 1.  x is its rounding
    // when that whole interval lies strictly inside the half-gaps to the doubles next to x.
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    const uint64_t up_bits = bits + 1, down_bits = bits - 1;
    double up, down;
    std::memcpy(&up, &up_bits, sizeof up);
    std::memcpy(&down, &down_bits, sizeof down);
    if (err + bound < (up - x) * 0.5 && err - bound > (down - x) * 0.5) {
        out = x;
        return true;
    }
    return false;
}

double merge_pair_exact(double a, double b) {
    if (!(0.0 <= a && a <= 1.0)) refuse_merge(a);
    if (!(0.0 <= b && b <= 1.0)) refuse_merge(b);
    double fast;
    if (merge_pair_fast(a, b, fast)) return fast;
    uint64_t ma, mb;
    int ea, eb;
    decode(a, ma, ea);
    decode(b, mb, eb);
    Wide n;
    if (ma) n.add(ma, 0, ea + kOffset, 1);
    if (mb) n.add(mb, 0, eb + kOffset, 1);
    if (ma && mb) {
        uint64_t lo, hi;
        mul_wide(ma, mb, lo, hi);
        n.add(lo, hi, ea + eb + kOffset, -1);
    }
    const int t = n.top();
    if (t < 0) return 0.0;
    // The lowest bit kept: 53 bits from the top, or the bit of 2**-1074 below the normal range.
    int lsb = std::max(t - 52, kOffset - 1074);
    uint64_t q = n.bits_from(lsb, t - lsb + 1);
    if (n.bit(lsb - 1) && (n.any_below(lsb - 1) || (q & 1))) ++q;
    if (q == (uint64_t{1} << 53)) {
        q >>= 1;
        ++lsb;
    }
    const int exponent = lsb - kOffset;  // the value is q * 2**exponent
    uint64_t bits;
    if (q >= (uint64_t{1} << 52))
        bits = (static_cast<uint64_t>(exponent + 52 + 1023) << 52) | (q - (uint64_t{1} << 52));
    else
        bits = q;  // subnormal: exponent == -1074
    double out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

// dem_mechanisms' working vectors (of no Python objects), kept per thread between calls.
struct MechScratch {
    std::vector<int64_t> code, ir, q0, q1, rank, scaled, lo, hi;
    std::vector<char> keep, solo;
    std::vector<Py_ssize_t> ones;
    std::vector<std::size_t> first, next, tail, slots;
    void trim() {
        trim_vectors(kScratchBound, code, ir, q0, q1, rank, scaled, lo, hi, keep, solo, ones, first, next, tail, slots);
    }
};

// The probe layout of dem_mechanisms' n gates (probe_start, ptr and val): false for anything but
// non-empty probe ranges, ordered pointers and values in 1 .. d - 1.
bool probe_layout_ok(Py_ssize_t n, int64_t d, const int64_t* start, const int64_t* ptr, const int64_t* val,
                     int64_t n_probes, int64_t n_entries) {
    if (start[0] != 0 || start[n] != n_probes || ptr[0] != 0 || ptr[n_probes] > n_entries) return false;
    for (Py_ssize_t i = 0; i < n; ++i)
        if (start[i + 1] <= start[i]) return false;
    for (int64_t k = 0; k < n_probes; ++k)
        if (ptr[k + 1] < ptr[k]) return false;
    for (int64_t e = 0; e < ptr[n_probes]; ++e)
        if (val[e] <= 0 || val[e] >= d) return false;
    return true;
}

// The source names, written out by hand: PyUnicode_FromFormat costs more than the rest of a
// mechanism.
void put_text(char*& at, const char* text, Py_ssize_t size) {
    for (Py_ssize_t k = 0; k < size; ++k) *at++ = text[k];
}

// The ASCII text of a class name or channel (nullptr for anything else).
const char* ascii_chars(PyObject* text, Py_ssize_t& size) {
    if (!PyUnicode_IS_ASCII(text)) return nullptr;
    size = PyUnicode_GET_LENGTH(text);
    return reinterpret_cast<const char*>(PyUnicode_DATA(text));
}

// "N1[text]@ir:q0" or "N2[text]@ir:q0,q1" ("[text]" left out for a null text, of at most 64 ASCII
// characters otherwise).
Py_ssize_t write_source(char (&buffer)[160], bool two, PyObject* text, int64_t ir, int64_t q0, int64_t q1) {
    char* at = buffer;
    put_text(at, two ? "N2" : "N1", 2);
    if (text != nullptr) {
        Py_ssize_t size = 0;
        const char* chars = ascii_chars(text, size);
        *at++ = '[';
        put_text(at, chars, size);
        *at++ = ']';
    }
    *at++ = '@';
    write_int(at, ir);
    put_text(at, ":q", 2);
    write_int(at, q0);
    if (two) {
        put_text(at, ",q", 2);
        write_int(at, q1);
    }
    return at - buffer;
}

nb::object source_name(const char* buffer, Py_ssize_t size) {
    PyObject* s = PyUnicode_FromKindAndData(PyUnicode_1BYTE_KIND, buffer, size);
    if (s == nullptr) throw nb::python_error();
    return nb::steal(s);
}

// The largest of the first n_used targets (-1 for none), or false for a negative target.
bool max_target_of(const int64_t* tgt, int64_t n_used, int64_t& max_target) {
    max_target = -1;
    for (int64_t e = 0; e < n_used; ++e) {
        if (tgt[e] < 0) return false;
        if (tgt[e] > max_target) max_target = tgt[e];
    }
    return true;
}

// One int object per target, made on first use and shared by every generator.
class TargetInts {
public:
    explicit TargetInts(int64_t max_target) : ints_(static_cast<std::size_t>(max_target + 1)) {}
    PyObject* get(int64_t t) {
        nb::object& v = ints_[static_cast<std::size_t>(t)];
        if (!v.is_valid()) {
            v = nb::steal(PyLong_FromLongLong(t));
            if (!v.is_valid()) throw nb::python_error();
        }
        return v.ptr();
    }

private:
    std::vector<nb::object> ints_;
};

// The generator {tgt[e]: values[e] for e in lo .. hi - 1}, a new reference.
PyObject* generator_line(int64_t lo, int64_t hi, const int64_t* tgt, const int64_t* values, TargetInts& targets) {
    PyObject* g = PyDict_New();
    if (g == nullptr) throw nb::python_error();
    for (int64_t e = lo; e < hi; ++e) {
        PyObject* key = targets.get(tgt[e]);
        PyObject* value = PyLong_FromLongLong(values ? values[e] : 1);
        const int rc = value == nullptr ? -1 : PyDict_SetItem(g, key, value);
        Py_XDECREF(value);
        if (rc < 0) {
            Py_DECREF(g);
            throw nb::python_error();
        }
    }
    return g;
}

// The rank-1 gates of dem_mechanisms that give a mechanism (w.ones), with their one non-empty
// response (entries w.lo .. w.hi - 1), scaled into w.scaled so its first value is 1 (left as it is,
// and marked w.solo, when that value is not invertible mod d).
// For d = 2 probe_layout_ok guarantees every entry is 1. A null scaled column
// represents those ones even if a later Python callback changes val.
const int64_t* scale_rank_one(MechScratch& w, Py_ssize_t n, int64_t d, const int64_t* start, const int64_t* ptr,
                              const int64_t* val, int64_t n_used) {
    w.ones.clear();
    w.lo.clear();
    w.hi.clear();
    w.solo.clear();
    if (d != 2) w.scaled.resize(static_cast<std::size_t>(n_used));
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!w.keep[i] || w.rank[i] != 1) continue;
        int64_t k = start[i];
        while (ptr[k + 1] == ptr[k]) ++k;
        if (d != 2) {
            const int64_t inv = inverse_mod(val[ptr[k]], d);
            for (int64_t e = ptr[k]; e < ptr[k + 1]; ++e) w.scaled[e] = inv == 0 ? val[e] : val[e] * inv % d;
            w.solo.push_back(inv == 0);
        }
        w.ones.push_back(i);
        w.lo.push_back(ptr[k]);
        w.hi.push_back(ptr[k + 1]);
    }
    return d == 2 ? nullptr : w.scaled.data();
}

// Hash and equality of the scaled lines j of scale_rank_one (targets and scaled values).
struct ScaledLines {
    const std::vector<int64_t>& lo;
    const std::vector<int64_t>& hi;
    const int64_t* tgt;
    const int64_t* sv;
};

struct ScaledLineHash {
    const ScaledLines* s;
    std::size_t operator()(std::size_t j) const {
        uint64_t h = static_cast<uint64_t>(s->hi[j] - s->lo[j]) * 0xD6E8FEB86659FD93ULL;
        for (int64_t e = s->lo[j]; e < s->hi[j]; ++e) {
            uint64_t x = static_cast<uint64_t>(s->tgt[e]) * 0x9E3779B97F4A7C15ULL;
            if (s->sv) x ^= static_cast<uint64_t>(s->sv[e]) * 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 31;
            x *= 0x94D049BB133111EBULL;
            x ^= x >> 29;
            h = (h ^ x) * 0x100000001B3ULL;
        }
        return static_cast<std::size_t>(h);
    }
};

struct ScaledLineEqual {
    const ScaledLines* s;
    bool operator()(std::size_t a, std::size_t b) const {
        const auto &lo = s->lo, &hi = s->hi;
        if (hi[a] - lo[a] != hi[b] - lo[b]) return false;
        for (int64_t e = 0; e < hi[a] - lo[a]; ++e)
            if (s->tgt[lo[a] + e] != s->tgt[lo[b] + e] ||
                (s->sv && s->sv[lo[a] + e] != s->sv[lo[b] + e])) return false;
        return true;
    }
};

constexpr std::size_t kNoLine = ~std::size_t{0};

// The rank-1 lines of scale_rank_one grouped by equal scaled line, in order of first appearance:
// each group's probability (its lines' probability(gate) merged in order by merge_pair_exact), its first line
// (w.first) and its other lines (a list through w.next, from w.next[first] to w.tail, in order;
// kNoLine ends it). A solo line is a group of its own.
template <class Probability>
std::vector<double> group_rank_one(MechScratch& w, Probability probability, const int64_t* tgt, const int64_t* sv) {
    const std::vector<Py_ssize_t>& ones = w.ones;
    const ScaledLines lines{w.lo, w.hi, tgt, sv};
    // Store group indices plus one in a table at most half full. Compare the
    // first line of each candidate group, never the hash alone.
    std::size_t small[64] = {};
    const bool compact = ones.size() <= 32;
    if (!compact) w.slots.assign(std::bit_ceil(ones.size() * 2), 0);
    auto* slots = compact ? small : w.slots.data();
    const std::size_t mask = (compact ? 64 : w.slots.size()) - 1;
    std::vector<double> prob;
    if (compact) prob.reserve(ones.size());
    std::vector<std::size_t>&first = w.first, &next = w.next, &tail = w.tail;
    first.clear();
    tail.clear();
    next.assign(ones.size(), kNoLine);
    for (std::size_t j = 0; j < ones.size(); ++j) {
        std::size_t g;
        if (sv && w.solo[j]) {
            g = prob.size();
        } else {
            auto slot = ScaledLineHash{&lines}(j) & mask;
            while (slots[slot] && !ScaledLineEqual{&lines}(first[slots[slot] - 1], j))
                slot = (slot + 1) & mask;
            if (!slots[slot]) slots[slot] = prob.size() + 1;
            g = slots[slot] - 1;
        }
        const double pj = probability(ones[j]);
        if (g == prob.size()) {
            prob.push_back(pj);
            first.push_back(j);
            tail.push_back(j);
        } else {
            prob[g] = merge_pair_exact(prob[g], pj);
            next[tail[g]] = j;
            tail[g] = j;
        }
    }
    return prob;
}

// Whether gate i changes a detector or observable, and its number of generators. A gate of a table has one for each of its
// coordinates, the empty ones included, so it is never taken for a line. It changes nothing if its rows are zero wherever the
// response is not empty.
bool count_responses(const int64_t* start, const int64_t* ptr, Py_ssize_t i, const RowTables* tables, int64_t& rank) {
    int64_t responses = 0;
    unsigned filled = 0;
    for (int64_t k = start[i]; k < start[i + 1]; ++k) {
        const bool some = ptr[k + 1] > ptr[k];
        responses += some;
        filled |= static_cast<unsigned>(some) << ((k - start[i]) & 31);
    }
    if (tables == nullptr || tables->table[i] < 0) {
        rank = responses;
        return responses > 0;
    }
    rank = start[i + 1] - start[i];
    return (filled & (*tables->support)[static_cast<std::size_t>(tables->table[i])]) != 0;
}

// Reads the n gates of dem_mechanisms' lists (codes, channels, ir_index, q0, q1, prob, pi) into w:
// code, IR index, qudits, rank, and whether the gate gives a mechanism; holds each pi in pi_of.
// False for a gate left to Python.
bool read_gates(PyObject* const* lists, PyObject* names, Py_ssize_t n_codes, Py_ssize_t n, const int64_t* start,
                const int64_t* ptr, const RowTables* tables, MechScratch& w, std::vector<nb::object>& pi_of) {
    std::vector<int64_t>&code = w.code, &ir = w.ir, &q0 = w.q0, &q1 = w.q1, &rank = w.rank;
    std::vector<char>& keep = w.keep;
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!exact_int(PyList_GET_ITEM(lists[0], i), code[i]) || !exact_int(PyList_GET_ITEM(lists[2], i), ir[i]) ||
            !exact_int(PyList_GET_ITEM(lists[3], i), q0[i]) || !exact_int(PyList_GET_ITEM(lists[4], i), q1[i]))
            return false;
        if (code[i] < 0 || code[i] >= n_codes) return false;
        PyObject* name = PyList_GET_ITEM(names, code[i]);
        // Table gates (codes 4 and 5) are left to Python without `tables`, and so are codes without a known name.
        const bool tabled = code[i] == 4 || code[i] == 5;
        if (tables != nullptr && tabled != (tables->table[i] >= 0)) return false;
        if (name == Py_None ? code[i] > 3 && !(tabled && tables != nullptr) : !PyUnicode_CheckExact(name)) return false;
        if (name == Py_None && code[i] < 3 && !PyUnicode_CheckExact(PyList_GET_ITEM(lists[1], i)))
            return false;
        PyObject* p = PyList_GET_ITEM(lists[5], i);
        if (!PyFloat_CheckExact(p) || !PyFloat_CheckExact(PyList_GET_ITEM(lists[6], i))) return false;
        pi_of[static_cast<std::size_t>(i)] = nb::borrow(PyList_GET_ITEM(lists[6], i));
        const bool seen = count_responses(start, ptr, i, tables, rank[i]);
        keep[i] = seen && !(PyFloat_AS_DOUBLE(p) <= 0.0);
    }
    return true;
}

// Holds the text of each gate's source name (its class name, else its channel, else nullptr for
// code 3) in text_of, and whether it names two qudits in two_of. False for a text that is not
// ASCII or is longer than 64 characters.
bool read_source_texts(PyObject* const* lists, PyObject* names, Py_ssize_t n, const std::vector<int64_t>& code,
                       std::vector<char>& two_of, std::vector<nb::object>& text_of) {
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* name = PyList_GET_ITEM(names, code[i]);
        PyObject* text = name != Py_None ? name : code[i] >= 3 && code[i] <= 5 ? nullptr : PyList_GET_ITEM(lists[1], i);
        Py_ssize_t size = 0;
        if (text != nullptr && (ascii_chars(text, size) == nullptr || size > 64)) return false;
        two_of[static_cast<std::size_t>(i)] = name != Py_None ? code[i] > 8 : code[i] == 3 || code[i] == 5;
        text_of[static_cast<std::size_t>(i)] = nb::borrow(text);
    }
    return true;
}

// A new NumPy array of n values of T, to be written through `at`.
template <class T>
struct Column {
    nb::object array;
    T* at = nullptr;

    explicit Column(std::size_t n) {
        auto& np = numpy_out_detail::numpy();
        void* data = nullptr;
        PyObject* made = np.ok() ? np.empty(np.dtype<T>(), 1, n, 0, data) : nullptr;
        if (made == nullptr) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ImportError, "sdim._native cannot make NumPy arrays");
            throw nb::python_error();
        }
        array = nb::steal(made);
        at = static_cast<T*>(data);
    }
};

// The columns of a sdim._model_store.ModelStore of a built model with the given numbers of
// mechanisms, generators, entries and gates in its sources: its arrays, made once at their size.
struct ModelColumns {
    Column<double> probability;
    Column<int64_t> first, offset, target, coefficient, source_first, source_rows;
    std::vector<std::string> names;     // "N1[ch]@" or "N2[ch]@", what a source starts with
    int64_t n_generators = 0, n_entries = 0, n_gates = 0;

    ModelColumns(std::size_t mechanisms, std::size_t generators, std::size_t entries, std::size_t gates)
        : probability(mechanisms), first(mechanisms + 1), offset(generators + 1), target(entries),
          coefficient(entries), source_first(mechanisms + 1), source_rows(4 * gates) {
        *first.at++ = 0;
        *offset.at++ = 0;
        *source_first.at++ = 0;
    }
    void add_generator(const int64_t* targets, const int64_t* values, int64_t size) {
        for (int64_t e = 0; e < size; ++e) target.at[e] = targets[e];
        for (int64_t e = 0; e < size; ++e) coefficient.at[e] = values ? values[e] : 1;
        target.at += size;
        coefficient.at += size;
        n_entries += size;
        ++n_generators;
        *offset.at++ = n_entries;
    }
    void add_gate(int64_t name, int64_t ir, int64_t q0, int64_t q1) {
        source_rows.at[0] = name;
        source_rows.at[1] = ir;
        source_rows.at[2] = q0;
        source_rows.at[3] = q1;
        source_rows.at += 4;
        ++n_gates;
    }
    void close(double p) {
        *probability.at++ = p;
        *first.at++ = n_generators;
        *source_first.at++ = n_gates;
    }
    nb::object finish() {
        nb::object texts = nb::steal(PyTuple_New(static_cast<Py_ssize_t>(names.size())));
        if (!texts.is_valid()) throw nb::python_error();
        for (std::size_t k = 0; k < names.size(); ++k)
            PyTuple_SET_ITEM(texts.ptr(), static_cast<Py_ssize_t>(k),
                             source_name(names[k].data(), static_cast<Py_ssize_t>(names[k].size())).release().ptr());
        return nb::make_tuple(probability.array, first.array, offset.array, target.array, coefficient.array,
                              source_first.array, source_rows.array, texts);
    }
};

// mechanisms_core's result as columns: the same mechanisms in the same order. Gate i has the
// probability pi[i] and its source starts with names[name[i]]. With `tables`, its `of_mechanism` and `used` are filled.
nb::object model_columns(MechScratch& w, Py_ssize_t n, int64_t d, bool merge, const int64_t* start, const int64_t* ptr,
                         const int64_t* tgt, const int64_t* val, const double* pi, const int64_t* ir, const int64_t* q0,
                         const int64_t* q1, const int64_t* name, std::vector<std::string>&& names,
                         RowTables* tables = nullptr) {
    // The sizes: a merged line has one generator, and any other gate its non-empty responses.
    std::vector<double> lines;
    const int64_t* sv = nullptr;
    std::size_t mechanisms = 0, generators = 0, entries = 0, gates = 0;
    if (merge) {
        sv = scale_rank_one(w, n, d, start, ptr, val, ptr[start[n]]);
        lines = group_rank_one(w, [&](Py_ssize_t i) { return pi[i]; }, tgt, sv);
        mechanisms = generators = lines.size();
        gates = w.ones.size();
        for (std::size_t g = 0; g < lines.size(); ++g)
            entries += static_cast<std::size_t>(w.hi[w.first[g]] - w.lo[w.first[g]]);
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        const auto at = static_cast<std::size_t>(i);
        if (!w.keep[at] || (merge && w.rank[at] == 1)) continue;
        ++mechanisms;
        ++gates;
        generators += static_cast<std::size_t>(w.rank[at]);
        entries += static_cast<std::size_t>(ptr[start[i + 1]] - ptr[start[i]]);
    }
    ModelColumns out(mechanisms, generators, entries, gates);
    out.names = std::move(names);
    auto add_source = [&](Py_ssize_t i) { out.add_gate(name[i], ir[i], q0[i], q1[i]); };
    for (std::size_t g = 0; g < lines.size(); ++g) {
        const std::size_t j = w.first[g];
        out.add_generator(tgt + w.lo[j], sv ? sv + w.lo[j] : nullptr, w.hi[j] - w.lo[j]);
        for (std::size_t m = j; m != kNoLine; m = w.next[m]) add_source(w.ones[m]);
        out.close(lines[g]);
    }
    std::vector<int64_t> number;        // of each table among those used
    if (tables != nullptr) {
        number.assign(tables->support->size(), -1);
        tables->of_mechanism.assign(mechanisms, -1);
        tables->used.clear();
    }
    std::size_t made = lines.size();
    for (Py_ssize_t i = 0; i < n; ++i) {
        const auto at = static_cast<std::size_t>(i);
        if (!w.keep[at] || (merge && w.rank[at] == 1)) continue;
        const bool all = tables != nullptr && tables->table[i] >= 0;
        if (all) {
            int64_t& t = number[static_cast<std::size_t>(tables->table[i])];
            if (t < 0) {
                t = static_cast<int64_t>(tables->used.size());
                tables->used.push_back(tables->table[i]);
            }
            tables->of_mechanism[made] = t;
        }
        ++made;
        for (int64_t k = start[i]; k < start[i + 1]; ++k)
            if (all || ptr[k + 1] != ptr[k]) out.add_generator(tgt + ptr[k], val + ptr[k], ptr[k + 1] - ptr[k]);
        add_source(i);
        out.close(pi[i]);
    }
    return out.finish();
}

// What a source starts with for a gate of `text` (a class key or a channel, null for none).
std::string source_start(bool two, PyObject* text) {
    std::string name = two ? "N2" : "N1";
    if (text != nullptr) {
        Py_ssize_t size = 0;
        const char* chars = ascii_chars(text, size);
        name.append("[").append(chars, static_cast<std::size_t>(size)).append("]");
    }
    name.push_back('@');
    return name;
}

// model_columns for the gates that mechanisms_core has read from its lists.
nb::object model_columns_of_lists(MechScratch& w, Py_ssize_t n, int64_t d, bool merge, const int64_t* start,
                                  const int64_t* ptr, const int64_t* tgt, const int64_t* val,
                                  const std::vector<nb::object>& pi_of, const std::vector<char>& two_of,
                                  const std::vector<nb::object>& text_of, RowTables* tables) {
    std::vector<double> pi(static_cast<std::size_t>(n));
    std::vector<int64_t> name(static_cast<std::size_t>(n));
    std::vector<std::string> names;
    std::unordered_map<std::string, int64_t> numbered;
    for (std::size_t i = 0; i < pi.size(); ++i) {
        pi[i] = PyFloat_AS_DOUBLE(pi_of[i].ptr());
        if (i > 0 && text_of[i].ptr() == text_of[i - 1].ptr() && two_of[i] == two_of[i - 1]) {
            name[i] = name[i - 1];
            continue;
        }
        std::string text = source_start(two_of[i] != 0, text_of[i].ptr());
        auto [at, first_seen] = numbered.try_emplace(text, static_cast<int64_t>(names.size()));
        if (first_seen) names.push_back(std::move(text));
        name[i] = at->second;
    }
    return model_columns(w, n, d, merge, start, ptr, tgt, val, pi.data(), w.ir.data(), w.q0.data(), w.q1.data(),
                         name.data(), std::move(names), tables);
}

// The str of every mechanism's source (see SourceTexts). A mechanism of one pick shares its str with
// the others of that text, and with share > 0 those of the same picks share theirs within each run
// of `share` mechanisms, as sdim.dem._unpack_line_batches does.
class SourceStrs {
public:
    SourceStrs(const SourceTexts& texts, int64_t share)
        : texts_(texts), share_(share), made_(texts.picked() ? texts.texts() : 0) {}

    nb::object get(std::size_t i) {
        if (!texts_.picked()) return made(i);
        const int64_t* picks = texts_.picks(i);
        const std::size_t count = texts_.count(i);
        if (count == 1) {
            nb::object& one = made_[static_cast<std::size_t>(*picks)];
            if (!one.is_valid()) one = made(i);
            return one;
        }
        if (share_ <= 0) return made(i);
        if (i % static_cast<std::size_t>(share_) == 0) shared_.clear();
        nb::object& one = shared_[std::string(reinterpret_cast<const char*>(picks), count * sizeof(int64_t))];
        if (!one.is_valid()) one = made(i);
        return one;
    }

private:
    nb::object made(std::size_t i) {
        text_.clear();
        texts_.append(text_, i);
        PyObject* text = PyUnicode_DecodeUTF8(text_.data(), static_cast<Py_ssize_t>(text_.size()), nullptr);
        if (text == nullptr) throw nb::python_error();
        return nb::steal(text);
    }

    const SourceTexts& texts_;
    int64_t share_;
    std::string text_;
    std::vector<nb::object> made_;
    std::unordered_map<std::string, nb::object> shared_;
};

// The list of mechanisms that the columns of a ModelStore hold, made as mechanisms_core makes it.
nb::object model_mechanisms(nb::handle cls, ConstDoubleVector probability, ConstInt64Vector first_arr,
                            ConstInt64Vector offset_arr, ConstInt64Vector target_arr, ConstInt64Vector coef_arr,
                            ConstInt64Vector source_first, nb::handle source_rows, nb::handle names,
                            std::optional<ConstInt64Vector> pick_first_arr, std::optional<ConstInt64Vector> pick_arr,
                            int64_t share) {
    // cls.__new__ can run Python code, but the arrays of a store are read-only and held by the caller.
    const std::size_t m = probability.shape(0);
    const I64Span first = span(first_arr), offset = span(offset_arr), target = span(target_arr);
    const I64Span coef = span(coef_arr);
    if (!PyType_Check(cls.ptr()) || reinterpret_cast<PyTypeObject*>(cls.ptr())->tp_new == nullptr)
        throw nb::type_error("cls must be a class");
    const SourceTexts texts(m, source_first, source_rows, names, pick_first_arr, pick_arr);
    if (offset.n == 0 || coef.n != target.n || !splits(first, m, offset.n - 1) ||
        !splits(offset, offset.n - 1, target.n))
        throw nb::value_error("the columns of the model do not fit together");
    int64_t max_target = -1;
    if (!max_target_of(target.p, static_cast<int64_t>(target.n), max_target) || max_target >= (int64_t{1} << 26))
        throw nb::value_error("a target is negative or 2**26 or more");
    auto* type = reinterpret_cast<PyTypeObject*>(cls.ptr());
    TargetInts targets(max_target);
    SourceStrs sources(texts, share);
    nb::object empty = nb::steal(PyTuple_New(0));
    if (!empty.is_valid()) throw nb::python_error();
    PyObject** fields = mechanism_fields();
    nb::list out;
    nb::object p;
    for (std::size_t i = 0; i < m; ++i) {
        nb::object obj = nb::steal(type->tp_new(type, empty.ptr(), nullptr));
        if (!obj.is_valid()) throw nb::python_error();
        const int64_t lo = first.p[i], hi = first.p[i + 1];
        nb::object gens = nb::steal(PyList_New(static_cast<Py_ssize_t>(hi - lo)));
        if (!gens.is_valid()) throw nb::python_error();
        for (int64_t g = lo; g < hi; ++g)
            PyList_SET_ITEM(gens.ptr(), static_cast<Py_ssize_t>(g - lo),
                            generator_line(offset.p[g], offset.p[g + 1], target.p, coef.p, targets));
        nb::object source = sources.get(i);
        // Neighbours of one probability share its float.
        const double value = probability.data()[i];
        if (!p.is_valid() || std::memcmp(&value, &probability.data()[i - 1], sizeof value) != 0) {
            p = nb::steal(PyFloat_FromDouble(value));
            if (!p.is_valid()) throw nb::python_error();
        }
        PyObject* values[4] = {p.ptr(), gens.ptr(), source.ptr(), Py_None};
        for (int f = 0; f < 4; ++f)
            if (PyObject_SetAttr(obj.ptr(), fields[f], values[f]) < 0) throw nb::python_error();
        out.append(obj);
    }
    return out;
}

// fields[key] = made if fields[key] is `held`. No other thread runs between the look and the change, so an assignment of
// theirs is never lost.
void replace_held(nb::dict fields, nb::str key, nb::handle held, nb::handle made) {
    PyObject* now = PyDict_GetItemWithError(fields.ptr(), key.ptr());
    if (now == nullptr && PyErr_Occurred()) throw nb::python_error();
    if (now == held.ptr() && PyDict_SetItem(fields.ptr(), key.ptr(), made.ptr()) < 0) throw nb::python_error();
}

// sdim.dem.DetectorErrorModel.merge_lines on the columns of a ModelStore: (probability, first, offset,
// target, coefficient, pick_first, pick) of the merged model, whose mechanism i joins the sources of
// the mechanisms pick[pick_first[i]] .. .  None for a line whose targets do not increase or whose
// coefficients are not in 1 .. d - 1, which merge_lines sorts and reduces dict by dict.
nb::object model_merge_lines(int64_t d, ConstDoubleVector probability, ConstInt64Vector first_arr,
                             ConstInt64Vector offset_arr, ConstInt64Vector target_arr, ConstInt64Vector coef_arr) {
    const std::size_t m = probability.shape(0);
    const I64Span first = span(first_arr), offset = span(offset_arr), target = span(target_arr);
    const I64Span coef = span(coef_arr);
    if (offset.n == 0 || coef.n != target.n || !splits(first, m, offset.n - 1) || !splits(offset, offset.n - 1, target.n))
        throw nb::value_error("the columns of the model do not fit together");
    if (d < 2 || d >= (int64_t{1} << 31)) return nb::none();
    ScratchLease<MechScratch> lease;
    MechScratch& w = *lease;
    w.ones.clear();
    w.lo.clear();
    w.hi.clear();
    w.solo.clear();
    w.scaled.resize(target.n);
    std::vector<std::size_t> others;
    for (std::size_t i = 0; i < m; ++i) {
        if (first.p[i + 1] - first.p[i] != 1) {
            others.push_back(i);
            continue;
        }
        const int64_t lo = offset.p[first.p[i]], hi = offset.p[first.p[i] + 1];
        if (lo == hi) return nb::none();
        for (int64_t e = lo; e < hi; ++e)
            if (coef.p[e] < 1 || coef.p[e] >= d || (e > lo && target.p[e] <= target.p[e - 1])) return nb::none();
        const int64_t inv = coef.p[lo] == 1 ? 1 : inverse_mod(coef.p[lo], d);
        for (int64_t e = lo; e < hi; ++e) w.scaled[e] = inv <= 1 ? coef.p[e] : coef.p[e] * inv % d;
        w.solo.push_back(inv == 0);
        w.ones.push_back(static_cast<Py_ssize_t>(i));
        w.lo.push_back(lo);
        w.hi.push_back(hi);
    }
    std::vector<double> prob = group_rank_one(
        w, [&](Py_ssize_t i) { return probability.data()[i]; }, target.p, w.scaled.data());
    std::vector<int64_t> out_first{0}, out_offset{0}, out_target, out_coef, pick_first{0}, pick;
    const std::size_t n_lines = prob.size();
    out_target.reserve(target.n);
    out_coef.reserve(target.n);
    out_first.reserve(n_lines + others.size() + 1);
    pick_first.reserve(n_lines + others.size() + 1);
    pick.reserve(m);
    auto add = [&](int64_t lo, int64_t hi, const int64_t* values) {
        out_target.insert(out_target.end(), target.p + lo, target.p + hi);
        out_coef.insert(out_coef.end(), values + lo, values + hi);
        out_offset.push_back(static_cast<int64_t>(out_target.size()));
    };
    auto close = [&]() {
        out_first.push_back(static_cast<int64_t>(out_offset.size()) - 1);
        pick_first.push_back(static_cast<int64_t>(pick.size()));
    };
    for (std::size_t g = 0; g < n_lines; ++g) {
        const std::size_t j = w.first[g];
        add(w.lo[j], w.hi[j], w.scaled.data());
        for (std::size_t k = j; k != kNoLine; k = w.next[k]) pick.push_back(static_cast<int64_t>(w.ones[k]));
        close();
    }
    for (std::size_t i : others) {
        for (int64_t g = first.p[i]; g < first.p[i + 1]; ++g) add(offset.p[g], offset.p[g + 1], coef.p);
        prob.push_back(probability.data()[i]);
        pick.push_back(static_cast<int64_t>(i));
        close();
    }
    return nb::make_tuple(numpy_array<double>(std::move(prob)), numpy_array<int64_t>(std::move(out_first)),
                          numpy_array<int64_t>(std::move(out_offset)), numpy_array<int64_t>(std::move(out_target)),
                          numpy_array<int64_t>(std::move(out_coef)), numpy_array<int64_t>(std::move(pick_first)),
                          numpy_array<int64_t>(std::move(pick)));
}

// The merged probability of each group of lines and its first line: group[j] is the group of line j,
// numbered in order of first appearance, and the lines of a group merge in order as merge_pair_exact does.
nb::object merge_line_groups(ConstInt64Vector group, ConstDoubleVector probability) {
    if (group.shape(0) != probability.shape(0)) throw nb::value_error("one probability per line is needed");
    std::vector<double> merged;
    std::vector<int64_t> first;
    for (std::size_t j = 0; j < group.shape(0); ++j) {
        const int64_t g = group.data()[j];
        const double p = probability.data()[j];
        if (g < 0 || g > static_cast<int64_t>(merged.size())) throw nb::value_error("the groups are not in order");
        const auto at = static_cast<std::size_t>(g);
        if (at == merged.size()) {
            merged.push_back(p);
            first.push_back(static_cast<int64_t>(j));
        } else {
            merged[at] = merge_pair_exact(merged[at], p);
        }
    }
    return nb::make_tuple(numpy_array<double>(std::move(merged)), numpy_array<int64_t>(std::move(first)));
}

// See dem_mechanisms below.
nb::object dem_mechanisms(nb::handle cls, nb::handle class_names, int64_t d, bool merge,
                          nb::handle codes_obj, nb::handle channels_obj, nb::handle ir_obj, nb::handle q0_obj,
                          nb::handle q1_obj, nb::handle prob_obj, nb::handle pi_obj, ConstInt64Vector probe_start,
                          ConstInt64Vector ptr_arr, ConstInt64Vector tgt_arr, ConstInt64Vector val_arr,
                          bool arrays, std::optional<ConstInt64Vector> table, std::optional<ConstInt64Vector> support) {
    if (table && support) {
        const auto* of = support->data();
        const std::vector<uint8_t> bits(of, of + support->shape(0));
        if (!PyList_CheckExact(codes_obj.ptr()) || !arrays ||
            table->shape(0) != static_cast<std::size_t>(PyList_GET_SIZE(codes_obj.ptr()))) return nb::none();
        for (std::size_t i = 0; i < table->shape(0); ++i)
            if (table->data()[i] >= static_cast<int64_t>(bits.size())) return nb::none();
        RowTables rows{table->data(), &bits, {}, {}};
        nb::object columns = mechanisms_core(cls, class_names, d, merge, codes_obj, channels_obj, ir_obj, q0_obj, q1_obj,
                                             prob_obj, pi_obj, span(probe_start), span(ptr_arr), span(tgt_arr),
                                             span(val_arr), true, &rows);
        if (columns.is_none()) return columns;
        return nb::make_tuple(columns, numpy_array<int64_t>(std::move(rows.of_mechanism)),
                              numpy_array<int64_t>(std::move(rows.used)));
    }
    if (arrays)     // no Python code runs before the arrays are made
        return mechanisms_core(cls, class_names, d, merge, codes_obj, channels_obj, ir_obj, q0_obj, q1_obj, prob_obj,
                               pi_obj, span(probe_start), span(ptr_arr), span(tgt_arr), span(val_arr), true);
    // Python constructors can edit the arrays after validation. The fused path already owns its responses.
    auto snapshot = [](ConstInt64Vector a) {
        if (a.shape(0) == 0) return std::vector<int64_t>{};
        return std::vector<int64_t>(a.data(), a.data() + a.shape(0));
    };
    const auto start = snapshot(probe_start), ptr = snapshot(ptr_arr);
    const auto tgt = snapshot(tgt_arr), val = snapshot(val_arr);
    return mechanisms_core(cls, class_names, d, merge, codes_obj, channels_obj, ir_obj, q0_obj, q1_obj, prob_obj,
                           pi_obj, span(start), span(ptr), span(tgt), span(val), false);
}

}  // namespace

nb::object model_columns_of_rows(const NoiseRowInts& rows, I64Span ir_index, PyObject* class_names, int64_t d,
                                 bool merge, I64Span probe_start, I64Span ptr_in, I64Span tgt_in, I64Span val_in) {
    const std::size_t n = rows.codes.size();
    const auto count = static_cast<Py_ssize_t>(n);
    const auto n_probes = static_cast<int64_t>(ptr_in.n) - 1;
    if (d < 2 || d >= (int64_t{1} << 31) || !PyList_CheckExact(class_names) || rows.pi.size() != n ||
        rows.prob.size() != n || rows.gate.size() != n || probe_start.n != n + 1 || n_probes < 0 ||
        val_in.n != tgt_in.n)
        return nb::none();
    if (n == 0) return ModelColumns(0, 0, 0, 0).finish();
    const int64_t *start = probe_start.p, *ptr = ptr_in.p, *tgt = tgt_in.p, *val = val_in.p;
    if (!probe_layout_ok(count, d, start, ptr, val, n_probes, static_cast<int64_t>(tgt_in.n))) return nb::none();
    int64_t max_target = -1;
    if (!max_target_of(tgt, ptr[n_probes], max_target) || max_target >= (int64_t{1} << 26)) return nb::none();
    ScratchLease<MechScratch> lease;
    MechScratch& w = *lease;
    w.rank.resize(n);
    w.keep.resize(n);
    w.ir.resize(n);
    w.code.resize(n);
    // The table of each row, if there is any.
    RowTables tables;
    std::vector<uint8_t> support;
    const bool tabled = !rows.table.empty();
    if (tabled) {
        if (rows.table.size() != n || rows.tables == nullptr) return nb::none();
        for (int64_t t = 0; t < rows.tables->size(); ++t) support.push_back(static_cast<uint8_t>(rows.tables->support(t)));
        tables.table = rows.table.data();
        tables.support = &support;
    }
    // The number of each code's name, and the names, in the order they are met.
    const Py_ssize_t n_codes = PyList_GET_SIZE(class_names);
    std::vector<int64_t> name_of(static_cast<std::size_t>(n_codes), -1);
    std::vector<std::string> names;
    for (std::size_t i = 0; i < n; ++i) {
        const int64_t code = rows.codes[i], gate = rows.gate[i];
        if (code < 0 || code >= n_codes || gate < 0 || gate >= static_cast<int64_t>(ir_index.n)) return nb::none();
        int64_t& name = name_of[static_cast<std::size_t>(code)];
        if (name < 0) {
            PyObject* text = PyList_GET_ITEM(class_names, code);
            Py_ssize_t size = 0;
            if (text != Py_None) {
                if (!PyUnicode_CheckExact(text) || ascii_chars(text, size) == nullptr || size > 64) return nb::none();
                names.push_back(source_start(code > 8, text));
            } else {
                // The channels d, f and p of N1, a depolarizing N2, and the tables of both.
                if (code > 3 && !(tabled && code <= 5)) return nb::none();
                names.push_back(code == 0 ? "N1[d]@" : code == 1 ? "N1[f]@" : code == 2 ? "N1[p]@" : code == 4 ? "N1@" : "N2@");
            }
            name = static_cast<int64_t>(names.size()) - 1;
        }
        w.code[i] = name;
        w.ir[i] = ir_index.p[gate];
        const bool seen = count_responses(start, ptr, static_cast<Py_ssize_t>(i), tabled ? &tables : nullptr, w.rank[i]);
        w.keep[i] = seen && !(rows.prob[i] <= 0.0);
    }
    nb::object columns = model_columns(w, count, d, merge, start, ptr, tgt, val, rows.pi.data(), w.ir.data(), rows.q0.data(),
                                       rows.q1.data(), w.code.data(), std::move(names), tabled ? &tables : nullptr);
    if (tables.used.empty()) return columns;
    return columns + nb::make_tuple(nb::make_tuple(numpy_array<int64_t>(std::move(tables.of_mechanism)),
                                                   rows.tables->arrays(tables.used)));
}

double merge_probabilities(double a, double b) { return merge_pair_exact(a, b); }

nb::object mechanisms_core(nb::handle cls, nb::handle class_names, int64_t d, bool merge,
                           nb::handle codes_obj, nb::handle channels_obj, nb::handle ir_obj, nb::handle q0_obj,
                           nb::handle q1_obj, nb::handle prob_obj, nb::handle pi_obj, I64Span probe_start,
                           I64Span ptr_arr, I64Span tgt_arr, I64Span val_arr, bool arrays, RowTables* tables) {
    if (!PyType_Check(cls.ptr()) || d < 2 || d >= (int64_t{1} << 31)) return nb::none();
    auto* type = reinterpret_cast<PyTypeObject*>(cls.ptr());
    if (type->tp_new == nullptr) return nb::none();
    PyObject* lists[7] = {codes_obj.ptr(), channels_obj.ptr(), ir_obj.ptr(), q0_obj.ptr(),
                          q1_obj.ptr(), prob_obj.ptr(), pi_obj.ptr()};
    for (PyObject* l : lists)
        if (!PyList_CheckExact(l)) return nb::none();
    const Py_ssize_t n = PyList_GET_SIZE(lists[0]);
    for (PyObject* l : lists)
        if (PyList_GET_SIZE(l) != n) return nb::none();
    PyObject* names = class_names.ptr();
    if (!PyList_CheckExact(names)) return nb::none();
    const Py_ssize_t n_codes = PyList_GET_SIZE(names);
    if (probe_start.n != static_cast<std::size_t>(n) + 1) return nb::none();
    const int64_t* start = probe_start.p;
    const int64_t* ptr = ptr_arr.p;
    const int64_t* tgt = tgt_arr.p;
    const int64_t* val = val_arr.p;
    const auto n_probes = static_cast<int64_t>(ptr_arr.n) - 1;
    const auto n_entries = static_cast<int64_t>(tgt_arr.n);
    if (n_probes < 0 || static_cast<int64_t>(val_arr.n) != n_entries) return nb::none();
    if (n == 0) return arrays ? ModelColumns(0, 0, 0, 0).finish() : nb::steal(PyList_New(0));
    if (!probe_layout_ok(n, d, start, ptr, val, n_probes, n_entries)) return nb::none();

    // Per gate: code, IR index, qudits, rank, and whether it gives a mechanism.
    ScratchLease<MechScratch> lease;
    MechScratch& w = *lease;
    std::vector<int64_t>&ir = w.ir, &q0 = w.q0, &q1 = w.q1, &rank = w.rank;
    std::vector<char>& keep = w.keep;
    for (auto* v : {&w.code, &ir, &q0, &q1, &rank}) v->assign(static_cast<std::size_t>(n), 0);
    keep.assign(static_cast<std::size_t>(n), 0);
    // cls.__new__ and __setattr__ are Python code that can change the lists while the mechanisms are
    // made: what is read of them later (pi and the source texts) is held here, where no Python code
    // runs, and the lists are not read again.
    std::vector<nb::object> pi_of(static_cast<std::size_t>(n)), text_of(static_cast<std::size_t>(n));
    std::vector<char> two_of(static_cast<std::size_t>(n));
    if (!read_gates(lists, names, n_codes, n, start, ptr, tables, w, pi_of)) return nb::none();
    if (!read_source_texts(lists, names, n, w.code, two_of, text_of)) return nb::none();
    char buffer[160];
    auto format_source = [&](Py_ssize_t i) {
        const auto at = static_cast<std::size_t>(i);
        return write_source(buffer, two_of[at], text_of[at].ptr(), ir[i], q0[i], q1[i]);
    };
    auto source = [&](Py_ssize_t i) { return source_name(buffer, format_source(i)); };
    int64_t max_target = -1;
    if (!max_target_of(tgt, ptr[n_probes], max_target)) return nb::none();
    if (max_target >= (int64_t{1} << 26)) return nb::none();
    if (arrays) return model_columns_of_lists(w, n, d, merge, start, ptr, tgt, val, pi_of, two_of, text_of, tables);
    TargetInts targets(max_target);
    nb::object empty = nb::steal(PyTuple_New(0));
    if (!empty.is_valid()) throw nb::python_error();
    PyObject** fields = mechanism_fields();
    nb::list out;
    auto add = [&](PyObject* probability, nb::object generators, nb::object src) {
        nb::object obj = nb::steal(type->tp_new(type, empty.ptr(), nullptr));
        if (!obj.is_valid()) throw nb::python_error();
        PyObject* values[4] = {probability, generators.ptr(), src.ptr(), Py_None};
        for (int f = 0; f < 4; ++f)
            if (PyObject_SetAttr(obj.ptr(), fields[f], values[f]) < 0) throw nb::python_error();
        out.append(obj);
    };
    // The non-empty responses of gate i, unscaled.
    auto generators = [&](Py_ssize_t i) -> nb::object {
        nb::object gens = nb::steal(PyList_New(0));
        if (!gens.is_valid()) throw nb::python_error();
        for (int64_t k = start[i]; k < start[i + 1]; ++k) {
            if (ptr[k + 1] == ptr[k]) continue;
            nb::object g = nb::steal(generator_line(ptr[k], ptr[k + 1], tgt, val, targets));
            if (PyList_Append(gens.ptr(), g.ptr()) < 0) throw nb::python_error();
        }
        return gens;
    };

    if (merge) {
        const int64_t* sv = scale_rank_one(w, n, d, start, ptr, val, ptr[n_probes]);
        const std::vector<Py_ssize_t>& ones = w.ones;
        const std::vector<int64_t>&lo = w.lo, &hi = w.hi;
        const std::vector<double> prob = group_rank_one(
            w, [&](Py_ssize_t i) { return PyFloat_AS_DOUBLE(pi_of[static_cast<std::size_t>(i)].ptr()); }, tgt, sv);
        const std::vector<std::size_t>&first = w.first, &next = w.next;
        std::string joined;
        for (std::size_t g = 0; g < prob.size(); ++g) {
            const std::size_t j = first[g];
            nb::object gens = nb::steal(PyList_New(1));
            if (!gens.is_valid()) throw nb::python_error();
            PyList_SET_ITEM(gens.ptr(), 0, generator_line(lo[j], hi[j], tgt, sv, targets));
            nb::object src;
            if (next[j] == kNoLine) {
                src = source(ones[j]);
            } else {
                joined.assign(buffer, format_source(ones[j]));
                for (std::size_t m = next[j]; m != kNoLine; m = next[m]) {
                    joined.push_back('+');
                    joined.append(buffer, format_source(ones[m]));
                }
                src = source_name(joined.data(), static_cast<Py_ssize_t>(joined.size()));
            }
            nb::object p = nb::steal(PyFloat_FromDouble(prob[g]));
            if (!p.is_valid()) throw nb::python_error();
            add(p.ptr(), gens, src);
        }
        for (Py_ssize_t i = 0; i < n; ++i)
            if (keep[i] && rank[i] > 1) add(pi_of[static_cast<std::size_t>(i)].ptr(), generators(i), source(i));
        return out;
    }
    for (Py_ssize_t i = 0; i < n; ++i)
        if (keep[i]) add(pi_of[static_cast<std::size_t>(i)].ptr(), generators(i), source(i));
    return out;
}

namespace {
// The keys noise_rows reads.
enum Key { PARAMS, GATE_ID, QUDIT, TARGET, PAULI_PROBS, NOISE_CHANNEL, CHANNEL, PROB, PROB_DIST, TAG, N_KEYS };

PyObject* key(int k) {
    static PyObject* keys[N_KEYS] = {nullptr};
    if (keys[0] == nullptr) {
        const char* raw[N_KEYS] = {"params", "gate_id", "qudit_index", "target_index", "pauli_probs",
                                   "noise_channel", "channel", "prob", "prob_dist", "tag"};
        for (int f = 0; f < N_KEYS; ++f) keys[f] = interned(raw[f]);
    }
    return keys[k];
}

// The columns of sdim.dem._noise_rows for n gates, gate i given by gate(i, params, g, q0, q1, ir_index)
// (borrowed params and ir_index; false for a gate of another kind). None unless every gate is a
// plain one that _noise_rows reads without raising and _plain_noise_gate accepts: params an exact
// dict of str keys without pauli_probs or prob_dist, an N1 channel d, f or p, prob an exact float or
// int (present for N1), and a probability at most the fully mixing value.
//
// With `class_rows` (not None), a gate whose params are an exact dict holding pauli_probs alone is
// read as well when class_rows(pauli_probs, num_qudits) returns its split: a tuple of (channel, code,
// pi) per subgroup, which gives the gate one row per subgroup with prob and pi both pi, as
// _noise_rows reads a table of class keys (sdim.dem._class_rows).  It returns None for a table of
// Pauli keys, and raises where _noise_rows raises; either way the result is None, so _noise_rows
// takes its own path and raises the same error.  With ints->only and d, class_rows is also called for a
// table that NoiseTables does not read and, with 0 qudits, for a prob_dist, and it returns a PauliTable
// without class keys.  An N2 gate of class keys on one qudit twice also
// gives None.  The last column holds each row's gate, or None when `ints` is given (which holds the
// gates then).  With ints->only the result is an empty tuple, and ints holds the rows' numbers.
template <class Gate>
nb::object rows_of(Py_ssize_t n, Gate gate, int64_t n1_id, int64_t n_qudits, double den1, double den2, double den4,
                   NoiseRowInts* ints = nullptr, PyObject* class_rows = nullptr, int64_t d = 0) {
    static PyObject* channel_names[4] = {nullptr};
    if (channel_names[0] == nullptr) {
        const char* raw[4] = {"d", "f", "p", "d2"};
        for (int f = 0; f < 4; ++f) channel_names[f] = interned(raw[f]);
    }
    // Stage only nonconstant columns. The table column is all None, and the fused
    // store path reads the gate indices from ints instead of a Python list.
    struct Column {
        std::vector<PyObject*> v;
        ~Column() {
            for (PyObject* o : v) Py_DECREF(o);
        }
    };
    Column cols[10];
    for (int c = 0; c < 8 && !(ints != nullptr && ints->only); ++c) cols[c].v.reserve(static_cast<size_t>(n));
    if (ints == nullptr) cols[9].v.reserve(static_cast<size_t>(n));
    if (class_rows == Py_None) class_rows = nullptr;
    // The rows written so far: one per gate unless a gate of class keys has another number of them.
    Py_ssize_t n_rows = 0;
    // The split of the params read last, when they hold class keys: (channel, code, pi) per subgroup.
    struct SplitRow {
        nb::object channel, code, pi;
        int64_t code_int;
    };
    std::vector<SplitRow> parsed_split;
    bool parsed_is_class = false;
    int64_t parsed_table = -1;      // the number of its table, if the gate has one without class keys
    double parsed_total = 0.0;
    const double limit = 1.0 + 1e-12;
    PyObject* parsed_params = nullptr;
    int64_t parsed_gate = 0;
    nb::object parsed_channel, parsed_prob, parsed_pi, parsed_code, parsed_gate_obj;
    nb::object params_ref;  // keeps parsed_params alive
    int64_t parsed_code_int = 0;
    if (ints != nullptr) {
        ints->codes.clear();
        ints->q0.clear();
        ints->q1.clear();
        ints->gate.clear();
        ints->codes.reserve(static_cast<size_t>(n));
        ints->q0.reserve(static_cast<size_t>(n));
        ints->q1.reserve(static_cast<size_t>(n));
        ints->gate.reserve(static_cast<size_t>(n));
        ints->prob.clear();
        ints->pi.clear();
        ints->classes = false;
        ints->table.clear();
        ints->tables.reset();
        if (ints->only) {
            ints->prob.reserve(static_cast<size_t>(n));
            ints->pi.reserve(static_cast<size_t>(n));
        }
    }
    const bool numbers = ints != nullptr && ints->only;
    // A caller that gives no d, as the compile of magic circuits, gets None for a table without class keys.
    const bool with_tables = numbers && d != 0;
    // Sets column c of row n_rows to `value` (a new reference).
    auto put = [&](int c, PyObject* value) { cols[c].v.push_back(value); };
    // A new reference to the int v: one object per qudit index of the circuit, shared by the rows.
    std::vector<nb::object> qudit_ints(static_cast<size_t>(std::min<int64_t>(std::max<int64_t>(n_qudits, 0), 1 << 20)));
    auto int_of = [&](int64_t v) -> PyObject* {
        if (v >= 0 && static_cast<uint64_t>(v) < qudit_ints.size()) {
            nb::object& o = qudit_ints[static_cast<size_t>(v)];
            if (!o.is_valid()) {
                o = nb::steal(PyLong_FromLongLong(v));
                if (!o.is_valid()) throw nb::python_error();
            }
            return o.inc_ref().ptr();
        }
        PyObject* made = PyLong_FromLongLong(v);
        if (made == nullptr) throw nb::python_error();
        return made;
    };
    auto put_gate = [&](Py_ssize_t i) {
        nb::object made = nb::steal(PyLong_FromSsize_t(i));
        if (!made.is_valid()) throw nb::python_error();
        put(9, made.ptr());
        made.release();
    };
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *params = nullptr, *ir_index = nullptr;
        int64_t g = 0, q0 = 0, q1 = -1;
        nb::object hold;  // keeps params alive
        if (!gate(i, params, g, q0, q1, ir_index, hold)) return nb::none();
        nb::object ir_obj = nb::steal(ir_index);  // gate gives a new reference
        const bool n1 = g == n1_id;
        if (n1) q1 = -1;
        if (params != parsed_params || g != parsed_gate) {
            if (!PyDict_CheckExact(params)) return nb::none();
            // Only str keys, so the lookups below run no Python code.
            Py_ssize_t pos = 0;
            PyObject *k, *value;
            while (PyDict_Next(params, &pos, &k, &value))
                if (!PyUnicode_CheckExact(k)) return nb::none();
            PyObject* table = PyDict_GetItemWithError(params, key(PAULI_PROBS));
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return nb::none();
            }
            parsed_is_class = false;
            parsed_table = -1;
            bool listed = table != nullptr && table != Py_None;
            nb::object split_ref;       // the split of a table of class keys
            int64_t sites = n1 ? 1 : 2;
            if (!listed && with_tables && !n1) {
                table = PyDict_GetItemWithError(params, key(PROB_DIST));
                listed = table != nullptr && table != Py_None;
                sites = 0;
            } else if (listed && PyDict_GET_SIZE(params) != 1 &&
                       (PyDict_GET_SIZE(params) != 2 || PyDict_GetItemWithError(params, key(TAG)) == nullptr)) {
                return nb::none();
            }
            if (listed) {
                if (class_rows == nullptr) return nb::none();
                const nb::object held = nb::borrow(table);
                if (with_tables && ints->tables == nullptr && !starts_with_class_key(table)) ints->tables = std::make_shared<NoiseTables>(d);
                if (with_tables && ints->tables != nullptr) {
                    NoiseTables& tables = *ints->tables;
                    parsed_table = tables.known(table, sites);
                    if (parsed_table < 0 && sites != 0) {
                        parsed_table = tables.read(table, 2 * sites);
                        if (parsed_table >= 0 && tables.rows(parsed_table) > 64) tables.keep(table, sites, parsed_table);
                    }
                }
                if (with_tables && parsed_table < 0 && ints->careful && !plain_table(table)) return nb::none();
                if (parsed_table < 0) {
                    nb::object num_qudits = nb::steal(PyLong_FromLongLong(sites));
                    if (!num_qudits.is_valid()) throw nb::python_error();
                    nb::object split = nb::steal(PyObject_CallFunctionObjArgs(class_rows, table, num_qudits.ptr(), nullptr));
                    if (!split.is_valid()) {
                        if (!sdim_native::drop_expected_error()) throw nb::python_error();
                        return nb::none();
                    }
                    if (!PyTuple_CheckExact(split.ptr())) {
                        if (!with_tables || split.is_none()) return nb::none();
                        if (ints->tables == nullptr) ints->tables = std::make_shared<NoiseTables>(d);
                        parsed_table = ints->tables->adopt(split.ptr(), n1 ? 2 : 4);
                        if (parsed_table < 0) return nb::none();
                        ints->tables->keep(table, sites, parsed_table);
                    }
                    split_ref = std::move(split);
                }
                if (parsed_table >= 0) {
                    parsed_total = ints->tables->total(parsed_table);
                    params_ref = nb::borrow(params);
                    parsed_params = params;
                    parsed_gate = g;
                }
            }
            if (listed && parsed_table < 0) {
                const nb::object split = std::move(split_ref);
                parsed_split.clear();
                const Py_ssize_t k = PyTuple_GET_SIZE(split.ptr());
                for (Py_ssize_t r = 0; r < k; ++r) {
                    PyObject* row = PyTuple_GET_ITEM(split.ptr(), r);
                    if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3) return nb::none();
                    PyObject* code_obj = PyTuple_GET_ITEM(row, 1);
                    PyObject* pi_obj = PyTuple_GET_ITEM(row, 2);
                    int64_t code_int;
                    if (!PyUnicode_CheckExact(PyTuple_GET_ITEM(row, 0)) || !exact_int(code_obj, code_int) ||
                        !PyFloat_CheckExact(pi_obj))
                        return nb::none();
                    parsed_split.push_back({nb::borrow(PyTuple_GET_ITEM(row, 0)), nb::borrow(code_obj),
                                            nb::borrow(pi_obj), code_int});
                }
                parsed_gate_obj = nb::steal(PyLong_FromLongLong(g));
                if (!parsed_gate_obj.is_valid()) throw nb::python_error();
                parsed_is_class = true;
                params_ref = nb::borrow(params);
                parsed_params = params;
                parsed_gate = g;
            }
        }
        if (parsed_table >= 0) {
            if (!n1 && q1 < 0 && q1 >= -n_qudits) q1 += n_qudits;
            if (q0 < 0 && q0 >= -n_qudits) q0 += n_qudits;
            ints->table.resize(ints->codes.size(), -1);
            ints->table.push_back(parsed_table);
            ints->codes.push_back(n1 ? 4 : 5);
            ints->q0.push_back(q0);
            ints->q1.push_back(q1);
            ints->gate.push_back(static_cast<int64_t>(i));
            ints->prob.push_back(parsed_total);
            ints->pi.push_back(parsed_total < 1.0 ? parsed_total : 1.0);
            continue;
        }
        if (parsed_is_class) {
            if (!n1 && q1 < 0 && q1 >= -n_qudits) q1 += n_qudits;
            if (q0 < 0 && q0 >= -n_qudits) q0 += n_qudits;
            if (!n1 && q0 == q1) return nb::none();
            if (numbers) ints->classes = true;
            for (const SplitRow& row : parsed_split) {
                if (ints != nullptr) {
                    ints->codes.push_back(row.code_int);
                    ints->q0.push_back(q0);
                    ints->q1.push_back(q1);
                    ints->gate.push_back(static_cast<int64_t>(i));
                } else {
                    put_gate(i);
                }
                if (numbers) {
                    // model_columns_of names a row by its code alone.
                    if (row.code_int >= 0 && row.code_int < 4 &&
                        PyUnicode_Compare(row.channel.ptr(), channel_names[row.code_int]) != 0)
                        return nb::none();
                    ints->prob.push_back(PyFloat_AS_DOUBLE(row.pi.ptr()));
                    ints->pi.push_back(PyFloat_AS_DOUBLE(row.pi.ptr()));
                    continue;
                }
                PyObject* made[2] = {int_of(q0), int_of(q1)};
                PyObject* values[8] = {ir_obj.ptr(), parsed_gate_obj.ptr(), made[0], made[1], row.channel.ptr(),
                                       row.code.ptr(), row.pi.ptr(), row.pi.ptr()};
                for (int c = 0; c < 8; ++c) {
                    if (c != 2 && c != 3) Py_INCREF(values[c]);
                    put(c, values[c]);
                }
                ++n_rows;
            }
            continue;
        }
        if (params != parsed_params || g != parsed_gate) {
            int code;
            double den;
            if (n1) {
                PyObject* channel = PyDict_GetItemWithError(params, key(NOISE_CHANNEL));
                if (channel == nullptr) channel = PyDict_GetItemWithError(params, key(CHANNEL));
                if (channel == nullptr) channel = channel_names[0];
                if (!PyUnicode_CheckExact(channel)) return nb::none();
                code = -1;
                for (int c = 0; c < 3; ++c)
                    if (PyUnicode_Compare(channel, channel_names[c]) == 0) code = c;
                if (code < 0) return nb::none();
                den = code == 0 ? den2 : den1;
                parsed_channel = nb::borrow(channel);
            } else {
                PyObject* dist = PyDict_GetItemWithError(params, key(PROB_DIST));
                if (dist != nullptr && dist != Py_None) return nb::none();
                code = 3;
                den = den4;
                parsed_channel = nb::borrow(channel_names[3]);
            }
            PyObject* prob = PyErr_Occurred() ? nullptr : PyDict_GetItemWithError(params, key(PROB));
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return nb::none();
            }
            double p;
            if (prob == nullptr) {
                if (n1) return nb::none();
                p = 0.0;
                parsed_prob = nb::steal(PyFloat_FromDouble(p));
            } else if (PyFloat_CheckExact(prob)) {
                p = PyFloat_AS_DOUBLE(prob);
                parsed_prob = nb::borrow(prob);
            } else if (PyLong_CheckExact(prob)) {
                // float(int): correctly rounded, OverflowError (left to Python) beyond the doubles.
                p = PyLong_AsDouble(prob);
                if (p == -1.0 && PyErr_Occurred()) {
                    PyErr_Clear();
                    return nb::none();
                }
                parsed_prob = nb::steal(PyFloat_FromDouble(p));
            } else {
                return nb::none();
            }
            const double pi = p / den;
            if (pi > limit) return nb::none();
            parsed_pi = nb::steal(PyFloat_FromDouble(1.0 < pi ? 1.0 : pi));
            parsed_code = nb::steal(PyLong_FromLong(code));
            parsed_code_int = code;
            parsed_gate_obj = nb::steal(PyLong_FromLongLong(g));
            if (!parsed_prob.is_valid() || !parsed_pi.is_valid() || !parsed_code.is_valid() ||
                !parsed_gate_obj.is_valid())
                throw nb::python_error();
            params_ref = nb::borrow(params);
            parsed_params = params;
            parsed_gate = g;
        }
        if (!n1 && q1 < 0 && q1 >= -n_qudits) q1 += n_qudits;
        if (q0 < 0 && q0 >= -n_qudits) q0 += n_qudits;
        if (ints != nullptr) {
            ints->codes.push_back(parsed_code_int);
            ints->q0.push_back(q0);
            ints->q1.push_back(q1);
            ints->gate.push_back(static_cast<int64_t>(i));
        } else {
            put_gate(i);
        }
        if (numbers) {
            ints->prob.push_back(PyFloat_AS_DOUBLE(parsed_prob.ptr()));
            ints->pi.push_back(PyFloat_AS_DOUBLE(parsed_pi.ptr()));
            continue;
        }
        PyObject* made[2] = {int_of(q0), int_of(q1)};
        PyObject* values[8] = {ir_obj.release().ptr(), parsed_gate_obj.ptr(), made[0], made[1], parsed_channel.ptr(),
                               parsed_code.ptr(), parsed_prob.ptr(), parsed_pi.ptr()};
        for (int c = 0; c < 8; ++c) {
            if (c != 0 && c != 2 && c != 3) Py_INCREF(values[c]);
            put(c, values[c]);
        }
        ++n_rows;
    }
    if (numbers) {
        if (!ints->table.empty()) ints->table.resize(ints->codes.size(), -1);
        return nb::steal(PyTuple_New(0));
    }
    nb::object lists[10];
    for (int c = 0; c < 10; ++c) {
        if (c == 9 && ints != nullptr) {
            lists[c] = nb::none();
            continue;
        }
        lists[c] = nb::steal(PyList_New(n_rows));
        if (!lists[c].is_valid()) throw nb::python_error();
        if (c == 8) {
            for (Py_ssize_t r = 0; r < n_rows; ++r) PyList_SET_ITEM(lists[c].ptr(), r, Py_NewRef(Py_None));
            continue;
        }
        std::vector<PyObject*>& v = cols[c].v;
        for (Py_ssize_t r = 0; r < n_rows; ++r) PyList_SET_ITEM(lists[c].ptr(), r, v[static_cast<size_t>(r)]);
        v.clear();  // the list holds the references now
    }
    return nb::make_tuple(lists[0], lists[1], lists[2], lists[3], lists[4], lists[5], lists[6], lists[7], lists[8],
                          lists[9]);
}

// See noise_rows below.
nb::object noise_rows(nb::handle noise_obj, int64_t n1_id, int64_t n_qudits, double den1, double den2, double den4,
                      nb::handle class_rows) {
    PyObject* noise = noise_obj.ptr();
    if (!PyList_CheckExact(noise)) return nb::none();
    const Py_ssize_t n = PyList_GET_SIZE(noise);
    auto gate = [&](Py_ssize_t i, PyObject*& params, int64_t& g, int64_t& q0, int64_t& q1, PyObject*& ir_index,
                    nb::object& hold) {
        if (PyList_GET_SIZE(noise) != n) return false;
        PyObject* item = PyList_GET_ITEM(noise, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) < 2) return false;
        PyObject* instr = PyTuple_GET_ITEM(item, 0);
        ir_index = PyTuple_GET_ITEM(item, 1);
        if (!PyLong_CheckExact(ir_index)) return false;
        nb::object attrs[4];
        for (int f = 0; f < 4; ++f) {
            attrs[f] = nb::steal(PyObject_GetAttr(instr, key(f)));
            if (!attrs[f].is_valid()) {
                if (!sdim_native::drop_expected_error()) throw nb::python_error();
                return false;
            }
        }
        if (!exact_int(attrs[1].ptr(), g) || !exact_int(attrs[2].ptr(), q0)) return false;
        if (g != n1_id && !exact_int(attrs[3].ptr(), q1)) return false;
        params = attrs[0].ptr();
        hold = attrs[0];
        Py_INCREF(ir_index);
        return true;
    };
    return rows_of(n, gate, n1_id, n_qudits, den1, den2, den4, nullptr, class_rows.ptr());
}

// See noise_rows_arrays below.
}  // namespace

nb::object noise_rows_core(I64Span gid, I64Span q0s, I64Span q1s, I64Span block_of, PyObject* params_list,
                           I64Span ir_indices, int64_t n1_id, int64_t n_qudits, double den1, double den2,
                           double den4, NoiseRowInts* ints, PyObject* class_rows, int64_t d) {
    const auto n = static_cast<Py_ssize_t>(gid.n);
    if (!PyList_CheckExact(params_list) || q0s.n != gid.n || q1s.n != gid.n || block_of.n != gid.n ||
        ir_indices.n != gid.n)
        return nb::none();
    auto gate = [&](Py_ssize_t i, PyObject*& params, int64_t& g, int64_t& q0, int64_t& q1, PyObject*& ir_index,
                    nb::object& hold) {
        const int64_t b = block_of.p[i];
        if (b < 0 || b >= PyList_GET_SIZE(params_list)) return false;
        params = PyList_GET_ITEM(params_list, b);
        g = gid.p[i];
        q0 = q0s.p[i];
        q1 = q1s.p[i];
        if (ints != nullptr && ints->only) {
            // The list of params and what it holds are the caller's; no IR index is asked for.
            ir_index = nullptr;
            return true;
        }
        hold = nb::borrow(params);
        ir_index = PyLong_FromLongLong(ir_indices.p[i]);
        if (ir_index == nullptr) throw nb::python_error();
        return true;
    };
    return rows_of(n, gate, n1_id, n_qudits, den1, den2, den4, ints, class_rows, d);
}

nb::object noise_rows_arrays(ConstInt64Vector gid, ConstInt64Vector q0s, ConstInt64Vector q1s,
                             ConstInt64Vector block_of, nb::handle block_params, ConstInt64Vector ir_indices,
                             int64_t n1_id, int64_t n_qudits, double den1, double den2, double den4) {
    return noise_rows_core(span(gid), span(q0s), span(q1s), span(block_of), block_params.ptr(), span(ir_indices),
                           n1_id, n_qudits, den1, den2, den4, nullptr);
}

namespace {
}  // namespace

void bind_dem_build(nb::module_& m) {
    m.def("replace_held", &replace_held, "fields"_a, "key"_a, "held"_a, "made"_a);
    m.def("model_mechanisms", &model_mechanisms, "cls"_a, "probability"_a.noconvert(), "first"_a.noconvert(),
          "offset"_a.noconvert(), "target"_a.noconvert(), "coefficient"_a.noconvert(), "source_first"_a.noconvert(),
          "source_rows"_a.noconvert(), "names"_a.none(), "pick_first"_a.noconvert().none(), "pick"_a.noconvert().none(),
          "share"_a,
          "The list of mechanisms (instances of `cls`) that the columns of a sdim._model_store.ModelStore hold.");
    m.def("model_merge_lines", &model_merge_lines, "d"_a, "probability"_a.noconvert(), "first"_a.noconvert(),
          "offset"_a.noconvert(), "target"_a.noconvert(), "coefficient"_a.noconvert(),
          "sdim.dem.DetectorErrorModel.merge_lines on the columns of a ModelStore, or None where it needs dicts.");
    m.def("merge_line_groups", &merge_line_groups, "group"_a.noconvert(), "probability"_a.noconvert(),
          "The merged probability of each group of lines, and its first line.");
    m.def("dem_mechanisms", &dem_mechanisms, "cls"_a, "class_names"_a, "d"_a, "merge"_a,
          "codes"_a, "channels"_a, "ir_index"_a, "q0"_a, "q1"_a, "prob"_a, "pi"_a,
          "probe_start"_a.noconvert(), "ptr"_a.noconvert(), "tgt"_a.noconvert(), "val"_a.noconvert(), "arrays"_a = false,
          "table"_a = nb::none(), "support"_a = nb::none(),
          "The mechanisms of sdim.dem._Compiled.mechanisms for gates without a table, made as instances of "
          "`cls` (cls.__new__ and the attributes probability, generators, source and table), merging as "
          "sdim.dem._merge_pair does (merge_pair below). Response arrays are read before the first constructor "
          "runs. None, with nothing made, for anything else. With `arrays`, the columns of a "
          "sdim._model_store.ModelStore instead of the list. With `table` and `support` too, a gate can have a table: "
          "the number in table[i], with bit j of support[table[i]] set if a row of it is not 0 at coordinate j, and "
          "-1 for none. The result is then (the columns, the table of each mechanism or -1, the tables that these "
          "numbers stand for).");
    m.def("merge_pair", &merge_pair_exact, "a"_a, "b"_a,
          "sdim.dem._merge_pair: a + b - a * b of two floats in [0, 1] rounded once (ties to even), in integer "
          "arithmetic, with the same ValueError outside [0, 1].");
    m.def("noise_rows", &noise_rows, "noise"_a, "n1_id"_a, "n_qudits"_a, "den1"_a, "den2"_a, "den4"_a,
          "class_rows"_a = nb::none(),
          "The columns of sdim.dem._noise_rows for plain N1 / N2 gates (a dict of str keys with prob and the "
          "channel d, f or p), and with class_rows (sdim.dem._class_rows(d)) for gates of class keys too, or "
          "None for anything else, a gate that would raise included.");
    m.def("noise_rows_arrays", &noise_rows_arrays, "gate_ids"_a, "q0"_a, "q1"_a, "block_of"_a, "block_params"_a,
          "ir_index"_a, "n1_id"_a, "n_qudits"_a, "den1"_a, "den2"_a, "den4"_a,
          "noise_rows for gates given as arrays: gate i has gate id gate_ids[i], qudits q0[i] and q1[i] (read "
          "for N2 only), params block_params[block_of[i]] and IR index ir_index[i].");
}

}  // namespace sdim_native
