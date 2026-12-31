// The first questions about a file that was just read, answered in one call from the arrays of
// xdem_read: one shot, the law of some lines, and the number of lines that rotate.
//
// Each repeats a routine of sdim/_magic_xdem.py bit for bit: the draw of XdemModel.sample at one
// shot with an int seed (NumPy's SeedSequence, PCG64 and binomial), _law_bits and
// _half_weight_solution, and the unconditioned part of law.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "numpy_out.hpp"
#include "seed_mixer.hpp"
#include "u128.hpp"
#include "xdem_one.hpp"

namespace nb = nanobind;

namespace {

template <typename T>
using Column = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu, sdim_native::as_given>;
using Indices = Column<int64_t>;
using Weights = Column<double>;

// C-contiguous views can start one byte into a backing store. The native
// reader produces aligned arrays, but a private caller may supply a view.
// Copy only such columns before any typed read or binary search.
template <typename T>
Column<T> file_column(nb::handle input) {
    auto values = nb::cast<Column<T>>(input);
    const size_t n = values.shape(0);
    if (!n) return values;
    if (n > SIZE_MAX / sizeof(T) || !values.data()) throw nb::value_error("xdem: invalid column size");
    if (reinterpret_cast<uintptr_t>(values.data()) % alignof(T) == 0) return values;
    std::unique_ptr<T[]> data(new T[n]);
    std::memcpy(data.get(), values.data(), n * sizeof(T));
    nb::capsule owner(data.get(), [](void* raw) noexcept { delete[] static_cast<T*>(raw); });
    return Column<T>(data.release(), {n}, owner);
}

using Row = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// ------------------------------------------------------------------- NumPy's stream
// np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key)) for a seed below 2**64.
struct Pcg64 {
    using U128 = sdim_native::U128;
    U128 state, inc;

    Pcg64(uint64_t value, std::initializer_list<uint32_t> key) {
        // A spawn key pads the entropy to the four words of the pool.
        const uint32_t entropy[4] = {static_cast<uint32_t>(value), static_cast<uint32_t>(value >> 32), 0, 0};
        sdim_native::SeedMixer mixer;
        uint32_t pool[4];
        for (int i = 0; i < 4; ++i) pool[i] = mixer.hashmix(entropy[i]);
        for (int src = 0; src < 4; ++src)
            for (int dst = 0; dst < 4; ++dst)
                if (src != dst) pool[dst] = mixer.mix(pool[dst], mixer.hashmix(pool[src]));
        for (uint32_t word : key)
            for (int dst = 0; dst < 4; ++dst) pool[dst] = mixer.mix(pool[dst], mixer.hashmix(word));
        uint32_t h = 0x8b51f9ddu;
        uint64_t seed[4] = {};
        for (int i = 0; i < 8; ++i) {
            uint32_t v = pool[i % 4] ^ h;
            h *= 0x58f38dedu;
            v *= h;
            seed[i / 2] |= static_cast<uint64_t>(v ^ (v >> 16)) << (32 * (i % 2));
        }
        inc = ((U128{seed[2]} << 64 | seed[3]) << 1) | 1;
        state = ((U128{seed[0]} << 64 | seed[1]) + inc) * multiplier() + inc;
    }

    static U128 multiplier() { return (U128{0x2360ed051fc65da4ULL} << 64) | 0x4385df649fccf645ULL; }

    static uint64_t word(U128 value) {
        return std::rotr(static_cast<uint64_t>(value ^ (value >> 64)),
                         static_cast<int>(static_cast<uint64_t>(value >> 122)));
    }

    uint64_t next() {
        state = state * multiplier() + inc;
        return word(state);
    }

    // Each positive, non-complemented line uses exactly one word when
    // u < 1-p by more than the Bernoulli margin. Probe four at a time
    // with interleaved odd/even PCG64 states. Commit only whole quiet
    // groups. The first uncertain one starts afresh at its original word.
    size_t quiet_prefix(const double* rates, size_t lines) {
        if (lines < 128) return 0;
        const U128 jump = multiplier() * multiplier(), delta = inc * multiplier() + inc;
        U128 odd = state * multiplier() + inc;
        const auto unit = [](U128 x) { return static_cast<double>(word(x) >> 11) * 0x1p-53; };
        size_t i = 0;
        for (; i + 4 <= lines; i += 4) {
            const U128 b = state * jump + delta, c = odd * jump + delta, d = b * jump + delta;
            const double draws[] = {unit(odd), unit(b), unit(c), unit(d)};
            bool quiet = true;
            for (size_t j = 0; j < 4; ++j) {
                const double p = rates[i + j];
                quiet &= p > 0;
                quiet &= p <= 0.5;
                quiet &= draws[j] + p < 1.0 - 2e-10;
            }
            if (!quiet) break;
            state = d;
            odd = c * jump + delta;
        }
        return i;
    }

    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }

    // Generator.binomial(1, p): NumPy inverts, and for p above 1/2 it inverts 1 - p.
    int bernoulli(double p) {
        if (p == 0.0) return 0;
        const bool flipped = !(p <= 0.5);
        const double r = flipped ? 1.0 - p : p, q = 1.0 - r;
        // The ordinary decision is against q. Keep the original rounded
        // mass and restart test near either boundary, including q == 1.
        double u = uniform();
        if (std::abs(u - q) > 1e-10 && u < 1.0 - 1e-10)
            return static_cast<int>((u > q) != flipped);
        const double qn = std::exp(1.0 * std::log(q)), np = 1.0 * r;
        const int bound = static_cast<int>(std::min(1.0, np + 10.0 * std::sqrt(np * q + 1)));
        int x = 0;
        double px = qn;
        while (u > px) {
            if (++x > bound) {
                x = 0;
                px = qn;
                u = uniform();
            } else {
                u -= px;
                px = ((1 - x + 1) * r * px) / (x * q);
            }
        }
        return flipped ? 1 - x : x;
    }
};

// ------------------------------------------------------------------- bit rows
using Bits = std::vector<uint64_t>;

bool get(const Bits& v, size_t i) { return (v[i >> 6] >> (i & 63)) & 1; }
void flip(Bits& v, size_t i) { v[i >> 6] ^= uint64_t{1} << (i & 63); }
void add(Bits& v, const Bits& other) {
    for (size_t i = 0; i < v.size(); ++i) v[i] ^= other[i];
}
// The lowest set bit, or -1.
int64_t lowest(const Bits& v) {
    for (size_t i = 0; i < v.size(); ++i)
        if (v[i]) return static_cast<int64_t>(64 * i) + std::countr_zero(v[i]);
    return -1;
}

// A reduced basis {pivot: row}, each pivot set in its own row only (_insert, _reduce_into).
using Basis = std::map<int64_t, Bits>;

void reduce(const Basis& basis, Bits& v) {
    for (const auto& [pivot, row] : basis)
        if (get(v, pivot)) add(v, row);
}

void insert(Basis& basis, Bits v) {
    reduce(basis, v);
    const int64_t low = lowest(v);
    if (low < 0) return;
    for (auto& [pivot, row] : basis)
        if (get(row, low)) add(row, v);
    basis.emplace(low, std::move(v));
}

// Rows reduced by one another in the order given, with the combination that made each
// (the two eliminations of _half_weight_solution). Returns the combinations that gave zero.
std::vector<Bits> relations(const std::vector<Bits>& rows, size_t words) {
    std::map<int64_t, std::pair<Bits, Bits>> basis;
    std::vector<Bits> zero;
    for (size_t i = 0; i < rows.size(); ++i) {
        Bits v = rows[i], comb(words);
        flip(comb, i);
        int64_t low;
        while ((low = lowest(v)) >= 0) {
            const auto found = basis.find(low);
            if (found == basis.end()) break;
            add(v, found->second.first);
            add(comb, found->second.second);
        }
        if (low >= 0)
            basis.emplace(low, std::make_pair(std::move(v), std::move(comb)));
        else
            zero.push_back(std::move(comb));
    }
    return zero;
}

Bits half_weight_solution(const std::vector<Bits>& kappas) {
    const size_t words = (kappas.size() + 63) / 64;
    Bits y(words);
    const std::vector<Bits> kernel = relations(kappas, words);
    if (kernel.empty()) return y;
    const size_t k = kernel.size(), kwords = (k + 63) / 64;
    std::vector<Bits> gram(k, Bits(kwords));
    for (size_t i = 0; i < k; ++i)
        for (size_t j = 0; j < k; ++j) {
            int parity = 0;
            for (size_t w = 0; w < words; ++w) parity ^= std::popcount(kernel[i][w] & kernel[j][w]) & 1;
            if (parity) flip(gram[i], j);
        }
    Basis radical;
    for (const Bits& comb : relations(gram, kwords)) {
        Bits s(words);
        for (size_t j = 0; j < k; ++j)
            if (get(comb, j)) add(s, kernel[j]);
        insert(radical, std::move(s));
    }
    for (const auto& [pivot, s] : radical) {
        int weight = 0;
        for (uint64_t word : s) weight += std::popcount(word);
        if ((weight / 2) & 1) flip(y, pivot);
    }
    return y;
}

// ------------------------------------------------------------------- the file
struct File {
    Weights p;
    Indices ptr, idx;
    Indices where, x_ptr, x, rot_ptr, rot, late_ptr, late;
    size_t lines = 0, specials = 0, nd = 0, no = 0, words = 1;

    // The arrays are those of xdem_read; their ranges are checked where they are used.
    File(nb::handle p_, size_t nd_, size_t no_)
        : p(file_column<double>(p_)), lines(p.shape(0)), nd(nd_), no(no_),
          words(std::max<size_t>((nd_ + no_ + 63) / 64, 1)) {}

    void columns(nb::handle ptr_, nb::handle idx_, nb::handle special) {
        ptr = file_column<int64_t>(ptr_);
        idx = file_column<int64_t>(idx_);
        if (ptr.shape(0) != lines + 1) throw nb::value_error("xdem: inconsistent buffer sizes");
        if (special.is_none()) return;
        nb::tuple row = nb::cast<nb::tuple>(special);
        if (row.size() != 7) throw nb::value_error("xdem: the special lines are seven arrays");
        where = file_column<int64_t>(row[0]);
        x_ptr = file_column<int64_t>(row[1]);
        x = file_column<int64_t>(row[2]);
        rot_ptr = file_column<int64_t>(row[3]);
        rot = file_column<int64_t>(row[4]);
        late_ptr = file_column<int64_t>(row[5]);
        late = file_column<int64_t>(row[6]);
        specials = where.shape(0);
        if (x_ptr.shape(0) != specials + 1 || rot_ptr.shape(0) != specials + 1 || late_ptr.shape(0) != specials + 1)
            throw nb::value_error("xdem: inconsistent buffer sizes");
    }

    static std::pair<int64_t, int64_t> range(const Indices& offsets, const Indices& values, size_t s) {
        const int64_t first = offsets.data()[s], last = offsets.data()[s + 1];
        if (first < 0 || last < first || static_cast<uint64_t>(last) > values.shape(0))
            throw nb::value_error("xdem: invalid range");
        return {first, last};
    }

    // The position of line i among the special lines, or -1.
    int64_t special(int64_t i) const {
        if (!specials) return -1;
        const int64_t* end = where.data() + specials;
        const int64_t* at = std::lower_bound(where.data(), end, i);
        return at != end && *at == i ? at - where.data() : -1;
    }

    void targets(size_t i, Bits& out) const {
        const auto [first, last] = range(ptr, idx, i);
        for (int64_t k = first; k < last; ++k) {
            const int64_t column = idx.data()[k];
            if (column < 0 || static_cast<uint64_t>(column) >= nd + no) throw nb::value_error("xdem: invalid column");
            flip(out, column);
        }
    }
};

// The axes of pack_axes (xdem_read.cpp): for each, the sign and the lengths and values of img,
// gauge and hidden.
struct Axes {
    std::vector<int64_t> flat;
    std::vector<size_t> start;

    explicit Axes(nb::bytes packed) : flat(packed.size() / sizeof(int64_t)) {
        if (!flat.empty()) std::memcpy(flat.data(), packed.c_str(), flat.size() * sizeof(int64_t));
        for (size_t at = 0; at < flat.size();) {
            start.push_back(at++);
            for (int field = 0; field < 3; ++field) {
                if (at >= flat.size() || flat[at] < 0 || static_cast<uint64_t>(flat[at]) >= flat.size() - at)
                    throw nb::value_error("xdem: truncated axes");
                at += static_cast<size_t>(flat[at]) + 1;
            }
        }
    }

    int64_t sign(size_t a) const { return flat[start[a]]; }
    // img (field 0) or gauge (field 1) of axis a.
    std::pair<const int64_t*, const int64_t*> field(size_t a, int which) const {
        const int64_t* at = flat.data() + start[a] + 1;
        if (which) at += *at + 1;
        return {at + 1, at + 1 + *at};
    }
};

// _law_bits of the lines `fired`, which are increasing and each listed once.
void law_bits(const File& file, const Axes& axes, const std::vector<int64_t>& fired, Bits& offset,
              std::vector<Bits>& coins) {
    std::map<int64_t, int> eta;
    std::map<int64_t, bool> tau;
    offset.assign(file.words, 0);
    coins.clear();
    for (int64_t i : fired) {
        file.targets(i, offset);
        const int64_t s = file.special(i);
        if (s < 0) continue;
        auto [r, r_end] = File::range(file.rot_ptr, file.rot, s);
        auto [l, l_end] = File::range(file.late_ptr, file.late, s);
        while (r < r_end || l < l_end) {
            const int64_t a = r < r_end ? file.rot.data()[r] >> 1 : INT64_MAX;
            const int64_t b = l < l_end ? file.late.data()[l] >> 1 : INT64_MAX;
            const int64_t axis = std::min(a, b);
            int e = 0;
            if (a == axis) e += file.rot.data()[r++] & 1 ? -1 : 1;
            if (b == axis) e += file.late.data()[l++] & 1 ? -1 : 1;
            e &= 3;
            if (!e) continue;
            if (tau[axis]) e = (4 - e) & 3;
            eta[axis] = (eta[axis] + e) & 3;
        }
        const auto [first, last] = File::range(file.x_ptr, file.x, s);
        for (int64_t k = first; k < last; ++k) tau[file.x.data()[k]] ^= true;
    }
    auto img = [&](int64_t a) {
        if (a < 0 || static_cast<size_t>(a) >= axes.start.size()) throw nb::value_error("xdem: invalid axis");
        Bits out(file.words);
        const auto [first, last] = axes.field(a, 0);
        for (const int64_t* column = first; column < last; ++column) {
            if (*column < 0 || static_cast<uint64_t>(*column) >= file.nd + file.no)
                throw nb::value_error("xdem: invalid axis image");
            flip(out, *column);
        }
        return out;
    };
    std::vector<int64_t> odd;
    for (const auto& [a, e] : eta) {
        if (!e) continue;
        const Bits row = img(a);
        if (lowest(row) < 0) continue;
        if (e == 2) add(offset, row);
        else odd.push_back(a);
    }
    if (odd.empty()) return;
    std::map<int64_t, Bits> rows;  // of the gauges in use
    for (int64_t a : odd) {
        const Bits row = img(a);
        const auto [first, last] = axes.field(a, 1);
        for (const int64_t* k = first; k < last; ++k) add(rows.try_emplace(*k, file.words).first->second, row);
    }
    Basis basis;
    // A gauge is named by its place among these, so that the size of its number does not matter.
    std::map<int64_t, size_t> place;
    for (auto& [k, row] : rows) {
        place.emplace(k, place.size());
        insert(basis, row);
    }
    std::vector<Bits> kappas(odd.size(), Bits((place.size() + 63) / 64));
    for (size_t j = 0; j < odd.size(); ++j) {
        const auto [first, last] = axes.field(odd[j], 1);
        for (const int64_t* k = first; k < last; ++k) flip(kappas[j], place.at(*k));
    }
    const Bits y = half_weight_solution(kappas);
    for (size_t j = 0; j < odd.size(); ++j) {
        const int64_t a = odd[j];
        const int h = ((4 - eta[a]) & 3) >> 1;
        if ((h + axes.sign(a) + get(y, j)) & 1) add(offset, img(a));
    }
    reduce(basis, offset);
    for (auto& [pivot, row] : basis) coins.push_back(std::move(row));
}

// XdemModel.sample(1, seed=seed): fill a zeroed unpacked row (obs absent)
// or two separately packed zeroed rows. Both callers share the same draw.
template <bool as_read>
void fill_one(uint64_t seed, File& file, nb::handle ptr, nb::handle idx, nb::handle special,
              const nb::bytes& packed, uint8_t* out, uint8_t* obs, bool bit_packed) {
    const size_t nd = file.nd, no = file.no;
    Pcg64 rng(seed, {0});
    std::vector<int64_t> fired;
    const double* prob = file.p.data();
    for (size_t i = rng.quiet_prefix(prob, file.lines); i < file.lines; ++i)
        if (rng.bernoulli(prob[i])) fired.push_back(static_cast<int64_t>(i));
    if (fired.empty()) return;
    // An unchanged reader already checked its columns. Convert them only if
    // needed, reusing the original list of firings without replaying the seed.
    if constexpr (as_read) file.columns(ptr, idx, special);
    const bool special_fired = file.specials && std::any_of(fired.begin(), fired.end(),
        [&](int64_t i) { return file.special(i) >= 0; });
    Bits row(file.words);
    if (!special_fired) {
        for (int64_t i : fired) file.targets(i, row);
    } else {
        std::vector<Bits> coins;
        law_bits(file, Axes(packed), fired, row, coins);
        // The coins of the shots 0 to 255: the high bit of each byte, low byte first.
        Pcg64 flips(seed, {1, 0});
        uint64_t bits = 0;
        for (size_t c = 0; c < coins.size(); ++c) {
            if (c % 8 == 0) bits = flips.next();
            if ((bits >> (8 * (c % 8) + 7)) & 1) add(row, coins[c]);
        }
    }
    for (size_t j = 0; j < nd + no; ++j) {
        if (!get(row, j)) continue;
        if (!bit_packed) out[j] = 1;
        else if (j < nd) out[j / 8] |= static_cast<uint8_t>(1u << (j % 8));
        else obs[(j - nd) / 8] |= static_cast<uint8_t>(1u << ((j - nd) % 8));
    }
}

template <bool as_read>
void xdem_one(uint64_t seed, nb::handle p, nb::handle ptr, nb::handle idx, nb::handle special, nb::bytes packed,
              size_t nd, size_t no, Row det, std::optional<Row> obs) {
    File file(p, nd, no);
    // Direct callers retain eager buffer checks, even when no line fires.
    if constexpr (!as_read) file.columns(ptr, idx, special);
    if (det.shape(0) != 1 || det.shape(1) != (obs ? (nd + 7) / 8 : nd + no) ||
        (obs && (obs->shape(0) != 1 || obs->shape(1) != (no + 7) / 8)))
        throw nb::value_error("xdem_one: inconsistent output sizes");
    fill_one<as_read>(seed, file, ptr, idx, special, packed, det.data(), obs ? obs->data() : nullptr, obs.has_value());
}

#if !defined(Py_GIL_DISABLED)
// The short, unchanged reader's two arrays can be allocated where they
// are filled. Leave wide rows and unrecognized allocators to the caller.
nb::object one_packed(uint64_t seed, nb::tuple flat, nb::handle empty) {
    if (flat.size() != 7 || !PyBytes_CheckExact(flat[4].ptr()) ||
        !PyLong_CheckExact(flat[5].ptr()) || !PyLong_CheckExact(flat[6].ptr())) return nb::none();
    const auto nd = nb::cast<int64_t>(flat[5]), no = nb::cast<int64_t>(flat[6]);
    if (nd < 0 || nd > 256 || no < 0 || no > 256 - nd) return nb::none();
    auto& np = sdim_native::numpy_out_detail::numpy();
    if (!np.ok() || !np.new_from_descr || np.empty_fn != empty.ptr()) return nb::none();
    const auto row = [&](int64_t bits, void*& data) {
        const auto width = static_cast<size_t>((bits + 7) / 8);
        auto* array = np.empty(np.u8, 2, 1, width, data);
        if (!array) throw nb::python_error();
        if (width && data) std::memset(data, 0, width);
        return nb::steal(array);
    };
    void *d = nullptr, *o = nullptr;
    nb::object det = row(nd, d), obs = row(no, o);
    if ((!d && nd) || (!o && no)) return nb::none();
    File file(flat[0], static_cast<size_t>(nd), static_cast<size_t>(no));
    fill_one<true>(seed, file, flat[1], flat[2], flat[3], nb::cast<nb::bytes>(flat[4]),
                   static_cast<uint8_t*>(d), static_cast<uint8_t*>(o), true);
    return nb::make_tuple(det, obs);
}

#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_LIMITED_API) && !defined(PYPY_VERSION)
// Called under the GIL after the same live binding check as the Python
// path. Borrow no pointers across calls and retain no model or array.
template <bool dense>
nb::object checked_one(uint64_t seed, nb::dict state, bool explicit_thread, nb::tuple fields) {
    // _ONE_FIELDS carries interned dictionary keys and stock callables.
    enum { Record, Gauge, Detectors, Observables, Axes, Lines, Rates, Deferred,
           LineType, ArrayType, Isa, Empty, Count };
    if (!PyDict_CheckExact(state.ptr()) || !PyTuple_CheckExact(fields.ptr()) || fields.size() != Count)
        return nb::none();
    auto field = [&](int i) { return PyTuple_GET_ITEM(fields.ptr(), i); };
    for (int i = Record; i <= Deferred; ++i)
        if (!PyUnicode_CheckExact(field(i))) return nb::none();
    auto get = [&](int i) {
        PyObject* value = PyDict_GetItemWithError(state.ptr(), field(i));
        if (!value && PyErr_Occurred()) throw nb::python_error();
        return value;
    };
    auto exact_type = [](PyObject* obj, PyObject* type) {
        return reinterpret_cast<PyObject*>(Py_TYPE(obj)) == type;
    };
    auto size = [](PyObject* obj) -> long {
        if (!PyLong_CheckExact(obj)) return -1;
        int overflow = 0;
        const long n = PyLong_AsLongAndOverflow(obj, &overflow);
        return overflow ? -1 : n;
    };
    PyObject* record = get(Record);
    if (!record || !PyTuple_CheckExact(record) || PyTuple_GET_SIZE(record) != 2) return nb::none();
    // Own the record during subsequent attribute lookups and the ISA call.
    nb::tuple held = nb::borrow<nb::tuple>(record);
    PyObject* raw = PyTuple_GET_ITEM(held.ptr(), 0);
    PyObject* gauge = PyTuple_GET_ITEM(held.ptr(), 1);
    if (!PyTuple_CheckExact(raw) || PyTuple_GET_SIZE(raw) != 7 || !PyLong_CheckExact(gauge)) return nb::none();
    auto col = [&](int i) { return PyTuple_GET_ITEM(raw, i); };
    if (get(Gauge) != gauge || get(Detectors) != col(5) || get(Observables) != col(6) ||
        !PyBytes_CheckExact(col(4)) || !exact_type(col(0), field(ArrayType))) return nb::none();
    PyObject* axes = get(Axes);
    if (axes && (PyBytes_GET_SIZE(col(4)) || !PyList_CheckExact(axes) || PyList_GET_SIZE(axes))) return nb::none();
    if (PyObject* lines = get(Lines)) {
        if (!exact_type(lines, field(LineType))) return nb::none();
        nb::object row = nb::borrow<nb::object>(lines);
        nb::object rates = nb::steal(PyObject_GetAttr(row.ptr(), field(Rates)));
        if (!rates.ptr()) throw nb::python_error();
        if (rates.ptr() != col(0)) return nb::none();
    }
    if (col(3) == Py_None) {
        // A plain read validates its CSR columns even on a silent shot.
        // Inspect metadata only. The draw handles any unaligned values.
        const Py_ssize_t n = PyObject_Length(col(0));
        if (n < 0) throw nb::python_error();
        for (int j : {1, 2}) {
            if (!exact_type(col(j), field(ArrayType))) return nb::none();
            Py_buffer view{};
            if (PyObject_GetBuffer(col(j), &view, PyBUF_RECORDS_RO)) {
                if (!PyErr_ExceptionMatches(PyExc_BufferError) && !PyErr_ExceptionMatches(PyExc_ValueError) &&
                    !PyErr_ExceptionMatches(PyExc_TypeError)) throw nb::python_error();
                PyErr_Clear();
                return nb::none();
            }
            const char* f = view.format;
            if (f && (*f == '@' || *f == '=')) ++f;
            const bool valid = f && (*f == 'l' || *f == 'q') && !f[1] && view.itemsize == 8 &&
                view.ndim == 1 && view.shape && PyBuffer_IsContiguous(&view, 'C') &&
                (j == 2 || (view.shape[0] > 0 && view.shape[0] - 1 == n));
            PyBuffer_Release(&view);
            if (!valid) return nb::none();
        }
    } else if (explicit_thread) {
        PyObject* deferred = get(Deferred);
        if (axes || !deferred || !PyTuple_CheckExact(deferred) || PyTuple_GET_SIZE(deferred) != 2)
            return nb::none();
        const long count = size(PyTuple_GET_ITEM(deferred, 1)), g = size(gauge);
        const long nd = size(col(5)), no = size(col(6));
        if (count < 1 || count > 256 || g < 0 || g > 64 || nd < 0 || nd > 256 || no < 0 || no > 256 - nd)
            return nb::none();
        const Py_ssize_t n = PyObject_Length(col(0));
        if (n < 0) throw nb::python_error();
        if (n > 65536) return nb::none();
        nb::object isa = nb::steal(PyObject_CallNoArgs(field(Isa)));
        if (!isa.ptr()) throw nb::python_error();
    }
    if constexpr (!dense) return one_packed(seed, nb::borrow<nb::tuple>(raw), nb::handle(field(Empty)));

    // Ordinary dense draws expose two views of a single zeroed output.
    const long nd = size(col(5)), no = size(col(6));
    if (nd < 0 || nd > 256 || no < 0 || no > 256 - nd) return nb::none();
    auto& np = sdim_native::numpy_out_detail::numpy();
    if (!np.ok() || !np.new_from_descr || np.empty_fn != field(Empty)) return nb::none();
    void* data = nullptr;
    const size_t width = static_cast<size_t>(nd + no);
    auto* array = np.empty(np.u8, 2, 1, width, data);
    if (!array) throw nb::python_error();
    nb::object out = nb::steal(array);
    if (width && !data) return nb::none();
    if (width) std::memset(data, 0, width);
    const auto flat = nb::borrow<nb::tuple>(raw);
    File file(flat[0], static_cast<size_t>(nd), static_cast<size_t>(no));
    // Preserve the original eager checks for a plain read and lazy checks
    // for an extended read, including silent shots.
    if (col(3) == Py_None) {
        file.columns(flat[1], flat[2], flat[3]);
        fill_one<false>(seed, file, flat[1], flat[2], flat[3], nb::cast<nb::bytes>(flat[4]),
                        static_cast<uint8_t*>(data), nullptr, false);
    } else {
        fill_one<true>(seed, file, flat[1], flat[2], flat[3], nb::cast<nb::bytes>(flat[4]),
                       static_cast<uint8_t*>(data), nullptr, false);
    }
    return nb::make_tuple(out, nd);
}
#endif
#endif

// XdemModel.law(lines) without postselect, for a list of ints that are line numbers:
// (offset, coins, marginals, all_zero), or None for the Python code.
nb::object xdem_law(nb::list lines, nb::handle p, nb::handle ptr, nb::handle idx, nb::handle special,
                    nb::bytes packed, size_t nd, size_t no) {
    File file(p, nd, no);
    file.columns(ptr, idx, special);
    std::vector<int64_t> ids;
    ids.reserve(lines.size());
    for (nb::handle item : lines) {
        if (!PyLong_CheckExact(item.ptr())) return nb::none();
        const long long i = PyLong_AsLongLong(item.ptr());
        if (i == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return nb::none();
        }
        if (i < 0 || static_cast<uint64_t>(i) >= file.lines) return nb::none();
        ids.push_back(i);
    }
    // a line listed twice did not fire
    std::sort(ids.begin(), ids.end());
    std::vector<int64_t> fired;
    for (size_t i = 0; i < ids.size();) {
        size_t j = i + 1;
        while (j < ids.size() && ids[j] == ids[i]) ++j;
        if ((j - i) % 2) fired.push_back(ids[i]);
        i = j;
    }
    Bits offset;
    std::vector<Bits> coins;
    law_bits(file, Axes(packed), fired, offset, coins);
    const size_t n = nd + no;
    std::vector<uint8_t> off(n), matrix(coins.size() * n);
    for (size_t j = 0; j < n; ++j) off[j] = get(offset, j);
    for (size_t c = 0; c < coins.size(); ++c)
        for (size_t j = 0; j < n; ++j) matrix[c * n + j] = get(coins[c], j);
    // on the observables: a bit is uniform if a coin holds it, and all are zero with 2**-rank
    Basis kept;
    Bits point(std::max<size_t>((no + 63) / 64, 1));
    std::vector<uint8_t> free(no);
    for (size_t k = 0; k < no; ++k)
        if (off[nd + k]) flip(point, k);
    for (size_t c = 0; c < coins.size(); ++c) {
        Bits v(point.size());
        for (size_t k = 0; k < no; ++k)
            if (matrix[c * n + nd + k]) {
                flip(v, k);
                free[k] = 1;
            }
        insert(kept, std::move(v));
    }
    std::vector<double> marginals(no);
    for (size_t k = 0; k < no; ++k) marginals[k] = free[k] ? 0.5 : static_cast<double>(off[nd + k]);
    reduce(kept, point);
    const double all_zero = lowest(point) >= 0 ? 0.0 : std::ldexp(1.0, -static_cast<int>(kept.size()));
    const size_t shape[2] = {coins.size(), n};
    nb::object cmat = sdim_native::numpy_array(std::move(matrix)).attr("reshape")(shape[0], shape[1]);
    return nb::make_tuple(sdim_native::numpy_array(std::move(off)), cmat,
                          sdim_native::numpy_array(std::move(marginals)), all_zero);
}

// Portable128 on two numbers, for its tests: every operation, each result as (hi, lo).
nb::tuple u128_ops(uint64_t a_hi, uint64_t a_lo, uint64_t b_hi, uint64_t b_lo, int shift) {
    using P = sdim_native::Portable128;
    if (shift < 0 || shift > 127) throw nb::value_error("u128_ops: a shift is 0 to 127");
    const P a(a_hi, a_lo), b(b_hi, b_lo);
    auto pair = [](P v) { return nb::make_tuple(v.hi, v.lo); };
    uint64_t high = 0;
    const uint64_t low = sdim_native::mul_64(a_lo, b_lo, high);
    return nb::make_tuple(pair(a + b), pair(a * b), pair(a | b), pair(a ^ b), pair(a & b), pair(a << shift),
                          pair(a >> shift), a == b, a < b, nb::make_tuple(high, low));
}

// The number of lines with a rot or late field.
size_t xdem_rotating(nb::tuple special) {
    if (special.size() != 7) throw nb::value_error("xdem_rotating: the special lines are seven arrays");
    const Indices rot_ptr = file_column<int64_t>(special[3]), late_ptr = file_column<int64_t>(special[5]);
    if (rot_ptr.shape(0) != late_ptr.shape(0) || !rot_ptr.shape(0)) throw nb::value_error("xdem_rotating: sizes");
    size_t count = 0;
    for (size_t s = 0; s + 1 < rot_ptr.shape(0); ++s)
        count += rot_ptr.data()[s + 1] > rot_ptr.data()[s] || late_ptr.data()[s + 1] > late_ptr.data()[s];
    return count;
}

}  // namespace

namespace sdim_native {

void register_xdem_one(nb::module_& m) {
    const auto bind_one = [&](const char* name, auto draw) {
        m.def(name, draw, nb::arg("seed"), nb::arg("p"), nb::arg("ptr"), nb::arg("idx"),
              nb::arg("special").none(), nb::arg("axes"), nb::arg("nd"), nb::arg("no"), nb::arg("det").noconvert(),
              nb::arg("obs").noconvert().none());
    };
    bind_one("xdem_one", &xdem_one<false>);
    bind_one("_xdem_one_as_read", &xdem_one<true>);
    m.attr("_stock_xdem_one") = m.attr("xdem_one");
    m.attr("_stock_xdem_one_as_read") = m.attr("_xdem_one_as_read");
#if !defined(Py_GIL_DISABLED)
    m.def("_xdem_one_packed", &one_packed, nb::arg("seed"), nb::arg("flat").noconvert(), nb::arg("empty"));
    m.attr("_stock_xdem_one_packed") = m.attr("_xdem_one_packed");
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_LIMITED_API) && !defined(PYPY_VERSION)
    m.def("_xdem_checked_one", &checked_one<false>, nb::arg("seed"), nb::arg("state").noconvert(),
          nb::arg("explicit_thread").noconvert(), nb::arg("fields").noconvert());
    m.attr("_stock_xdem_checked_one") = m.attr("_xdem_checked_one");
    m.def("_xdem_checked_dense_one", &checked_one<true>, nb::arg("seed"), nb::arg("state").noconvert(),
          nb::arg("explicit_thread").noconvert(), nb::arg("fields").noconvert());
    m.attr("_stock_xdem_checked_dense_one") = m.attr("_xdem_checked_dense_one");
#endif
#endif
    m.def("xdem_law", &xdem_law, nb::arg("lines"), nb::arg("p"), nb::arg("ptr"), nb::arg("idx"),
          nb::arg("special").none(), nb::arg("axes"), nb::arg("nd"), nb::arg("no"));
    m.def("xdem_rotating", &xdem_rotating);
    m.def("u128_ops", &u128_ops);
}

}  // namespace sdim_native
