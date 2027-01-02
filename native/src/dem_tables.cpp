// The tables of noise channels with rates of their own, for which the error model has no subgroup.
//
// NoiseTables reads `pauli_probs` and keeps every different table once. It takes the place of sdim.dem._table_of_pauli_probs and
// of the PauliTable objects, which are made when somebody reads the list of mechanisms.
//
// `table_lines` replaces each mechanism that has a table by its first-order lines, as sdim.dem._table_lines makes them. The other
// mechanisms stay as they are. The result is a model without tables, so whatever reads the columns of a
// sdim._model_store.ModelStore can read it: the edges of the decoders and DetectorErrorModel.to_lines.
//
// A sum of probabilities is math.fsum, which is exact before its one rounding. A line has the probability
// min(1, fsum * q / (q - 1)), with the two operations in this order, as in Python. This file is compiled with -ffp-contract=off.
#include "dem_tables.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

#include "compile.hpp"
#include "model_store.hpp"
#include "numpy_out.hpp"
#include "signals.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

// math.fsum of finite numbers in [-1, 1], as CPython computes it. Its partial sums do not overlap, so each one is below 2**-53 of
// the next, and there are at most 24 of them.
class ExactSum {
public:
    void clear() { n_ = 0; }
    void add(double x) {
        int kept = 0;
        for (int j = 0; j < n_; ++j) {
            double y = partial_[j];
            if (std::fabs(x) < std::fabs(y)) std::swap(x, y);
            const double hi = x + y;
            const double rest = hi - x;
            const double lo = y - rest;
            if (lo != 0.0) partial_[kept++] = lo;
            x = hi;
        }
        n_ = kept;
        if (x != 0.0) partial_[n_++] = x;
    }
    double round() const {
        int n = n_;
        if (n == 0) return 0.0;
        double hi = partial_[--n], lo = 0.0;
        while (n > 0) {
            const double x = hi, y = partial_[--n];
            hi = x + y;
            const double rest = hi - x;
            lo = y - rest;
            if (lo != 0.0) break;
        }
        // Halfway cases are rounded by the sign of what is left.
        if (n > 0 && ((lo < 0.0 && partial_[n - 1] < 0.0) || (lo > 0.0 && partial_[n - 1] > 0.0))) {
            const double y = lo * 2.0, x = hi + y;
            if (y == x - hi) hi = x;
        }
        return hi;
    }

private:
    double partial_[64];
    int n_ = 0;
};

uint64_t mixed(uint64_t h, uint64_t x) {
    x *= 0x9E3779B97F4A7C15ULL;
    x ^= x >> 31;
    h = (h ^ x) * 0xD6E8FEB86659FD93ULL;
    return h ^ (h >> 29);
}

// Room for `more` numbers, without a move of all the others for each of many tables.
template <class T>
void make_room(std::vector<T>& v, std::size_t more) {
    const std::size_t size = v.size();
    if (size + more > v.capacity()) v.reserve(std::max(size + more, size + size / 2));
}

// The vector as an array that holds on to little more than its numbers.
template <class T>
nb::object packed(std::vector<T>& v) {
    if (v.capacity() > v.size() + v.size() / 4) v.shrink_to_fit();
    return numpy_array<T>(std::move(v));
}

// Lets Python handle a signal once in so many entries of a table, about a millisecond.
constexpr std::size_t kLook = std::size_t{1} << 15;
void look_for_signals() {
    if (PyErr_CheckSignals() < 0) throw nb::python_error();
}

}  // namespace

int64_t NoiseTables::read(PyObject* probs, int64_t width) {
    if (!PyDict_CheckExact(probs)) return -1;
    const Py_ssize_t size = PyDict_GET_SIZE(probs);
    const std::size_t c0 = coefficients_.size(), p0 = probabilities_.size();
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    ExactSum sum;
    std::size_t count = 0;
    bool good = true;
    try {
        while (good && PyDict_Next(probs, &pos, &key, &value)) {
            good = PyTuple_CheckExact(key) && PyTuple_GET_SIZE(key) == width && PyFloat_CheckExact(value);
            if (!good) break;
            int64_t row[4], any = 0;
            for (Py_ssize_t j = 0; good && j < width; ++j) {
                good = instruction_int64(PyTuple_GET_ITEM(key, j), row[j]) && row[j] >= 0 && row[j] < d_;
                any |= good ? row[j] : 0;
            }
            const double p = PyFloat_AS_DOUBLE(value);
            good = good && any != 0 && p > 0.0 && p <= 1.0;
            if (!good) break;
            if (count == 0) {
                // Room for a large table at once, which grows nothing twice.
                const auto n = static_cast<std::size_t>(size);
                if (n > 64) {
                    make_room(coefficients_, n * static_cast<std::size_t>(width));
                    make_room(probabilities_, n);
                }
            } else {
                const int64_t* before = coefficients_.data() + coefficients_.size() - width;
                good = std::lexicographical_compare(before, before + width, row, row + width);
                if (!good) break;
            }
            coefficients_.insert(coefficients_.end(), row, row + width);
            probabilities_.push_back(p);
            sum.add(p);
            if (++count % kLook == 0) look_for_signals();
        }
        // A handler can have changed the dict.
        good = good && static_cast<Py_ssize_t>(count) == size && PyDict_GET_SIZE(probs) == size;
        if (good) {
            const double total = sum.round();
            sum.add(-1.0);
            if (sum.round() <= 0.0) return add(width, c0, p0, total);
        }
    } catch (...) {
        drop(c0, p0);
        throw;
    }
    drop(c0, p0);
    return -1;
}

int64_t NoiseTables::adopt(PyObject* table, int64_t width) {
    using Rows = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    nb::object coefficients = nb::getattr(nb::handle(table), "coefficients", nb::none());
    nb::object probabilities = nb::getattr(nb::handle(table), "probabilities", nb::none());
    Rows rows;
    ConstDoubleVector p;
    if (!nb::try_cast(coefficients, rows, false) || !nb::try_cast(probabilities, p, false)) return -1;
    const std::size_t n = p.shape(0);
    if (rows.shape(0) != n || (n != 0 && rows.shape(1) != static_cast<std::size_t>(width))) return -1;
    const std::size_t c0 = coefficients_.size(), p0 = probabilities_.size(), w = static_cast<std::size_t>(width);
    ExactSum sum;
    try {
        make_room(coefficients_, n * w);
        make_room(probabilities_, n);
        for (std::size_t k = 0; k < n; ++k) {
            // The constructor of a PauliTable takes more, but no gate gives it.
            if (!(p.data()[k] > 0.0 && p.data()[k] <= 1.0)) {
                drop(c0, p0);
                return -1;
            }
            sum.add(p.data()[k]);
            coefficients_.insert(coefficients_.end(), rows.data() + k * w, rows.data() + (k + 1) * w);
            probabilities_.push_back(p.data()[k]);
            if ((k + 1) % kLook == 0) look_for_signals();
        }
        return add(width, c0, p0, sum.round());
    } catch (...) {
        drop(c0, p0);
        throw;
    }
}

void NoiseTables::drop(std::size_t coefficient, std::size_t probability) {
    coefficients_.resize(coefficient);
    probabilities_.resize(probability);
}

// The table that the arrays end with, as a new one or as the one before with the same rows.
int64_t NoiseTables::add(int64_t width, std::size_t c0, std::size_t p0, double total) {
    const auto rows = static_cast<int64_t>(probabilities_.size() - p0);
    const int64_t* c = coefficients_.data() + c0;
    const double* p = probabilities_.data() + p0;
    const std::size_t entries = static_cast<std::size_t>(rows * width);
    uint64_t hash = mixed(static_cast<uint64_t>(width), static_cast<uint64_t>(rows));
    unsigned support = 0;
    for (std::size_t e = 0; e < entries; ++e) {
        hash = mixed(hash, static_cast<uint64_t>(c[e]));
        support |= static_cast<unsigned>(c[e] != 0) << (e % static_cast<std::size_t>(width));
        if ((e + 1) % (4 * kLook) == 0) look_for_signals();
    }
    for (int64_t k = 0; k < rows; ++k) hash = mixed(hash, std::bit_cast<uint64_t>(p[k]));
    const auto [from, to] = numbers_.equal_range(hash);
    for (auto at = from; at != to; ++at) {
        const Table& other = tables_[static_cast<std::size_t>(at->second)];
        if (other.width == width && other.rows == rows &&
            std::equal(c, c + entries, coefficients_.data() + other.coefficient) &&
            (rows == 0 || std::memcmp(p, probabilities_.data() + other.probability,
                                      static_cast<std::size_t>(rows) * sizeof(double)) == 0)) {
            drop(c0, p0);
            return at->second;
        }
    }
    const auto number = static_cast<int64_t>(tables_.size());
    tables_.push_back({width, rows, c0, p0, total, support});
    numbers_.emplace(hash, number);
    return number;
}

nb::object NoiseTables::arrays(const std::vector<int64_t>& used) {
    std::vector<int64_t> width, first{0}, coefficients;
    std::vector<double> probabilities;
    std::size_t n_coefficients = 0, n_rows = 0;
    bool as_they_are = used.size() == tables_.size();
    for (std::size_t k = 0; k < used.size(); ++k) {
        const Table& t = tables_[static_cast<std::size_t>(used[k])];
        as_they_are = as_they_are && used[k] == static_cast<int64_t>(k);
        n_rows += static_cast<std::size_t>(t.rows);
        n_coefficients += static_cast<std::size_t>(t.rows * t.width);
        width.push_back(t.width);
        first.push_back(static_cast<int64_t>(n_rows));
    }
    if (as_they_are) {
        // Nothing is read from this object any more.
        coefficients = std::move(coefficients_);
        probabilities = std::move(probabilities_);
        tables_.clear();
        numbers_.clear();
        sources_.clear();
    } else {
        coefficients.reserve(n_coefficients);
        probabilities.reserve(n_rows);
        for (const int64_t k : used) {
            const Table& t = tables_[static_cast<std::size_t>(k)];
            const int64_t* c = coefficients_.data() + t.coefficient;
            const double* p = probabilities_.data() + t.probability;
            coefficients.insert(coefficients.end(), c, c + t.rows * t.width);
            probabilities.insert(probabilities.end(), p, p + t.rows);
        }
    }
    return nb::make_tuple(numpy_array<int64_t>(std::move(width)), numpy_array<int64_t>(std::move(first)),
                          packed(coefficients), packed(probabilities));
}

bool starts_with_class_key(PyObject* probs) {
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    if (!PyDict_CheckExact(probs) || !PyDict_Next(probs, &pos, &key, &value) || !PyTuple_CheckExact(key)) return false;
    for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(key); ++j)
        if (PyUnicode_CheckExact(PyTuple_GET_ITEM(key, j))) return true;
    return false;
}

bool plain_table(PyObject* probs) {
    if (!PyDict_CheckExact(probs)) {
        // A prob_dist. An array of another type can hold objects.
        nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::device::cpu> dist;
        return std::strcmp(Py_TYPE(probs)->tp_name, "numpy.ndarray") == 0 && nb::try_cast(nb::handle(probs), dist, false);
    }
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    std::size_t count = 0;
    while (PyDict_Next(probs, &pos, &key, &value)) {
        if (!plain_value(value)) return false;
        if (PyTuple_CheckExact(key)) {
            for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(key); ++j)
                if (!plain_value(PyTuple_GET_ITEM(key, j))) return false;
        } else if (!plain_value(key)) {
            return false;
        }
        if (++count % kLook == 0) look_for_signals();
    }
    return true;
}

namespace {

int64_t inverse(int64_t a, int64_t d) {
    int64_t r0 = d, r1 = a, t0 = 0, t1 = 1;
    while (r1 > 1) {
        const int64_t k = r0 / r1;
        r0 -= k * r1;
        t0 -= k * t1;
        std::swap(r0, r1);
        std::swap(t0, t1);
    }
    return t1 < 0 ? t1 + d : t1;
}

// The lines of `table_lines`. Each has one generator.
struct TableLines {
    std::vector<double> probability;
    std::vector<int64_t> first{0}, offset{0}, target, coefficient, origin;
};

struct TableColumns {
    I64Span table, width, first, coefficient;
    const double* probability;
    std::vector<int64_t> at;        // where the coefficients of each table start
};

// The first-order lines of one mechanism at a time.
class Expander {
public:
    Expander(const ModelColumnsView& model, const TableColumns& tables, int64_t d, int64_t limit, TableLines& out)
        : m_(model), t_(tables), d_(d), limit_(limit), out_(out) {}

    // False if the mechanism gives more than `limit` lines.
    bool expand(std::size_t i, int64_t table, Signals& signals) {
        const int64_t width = t_.width.p[table], rows = t_.first.p[table + 1] - t_.first.p[table];
        const int64_t* coefficients = t_.coefficient.p + t_.at[static_cast<std::size_t>(table)];
        const double* p = t_.probability + t_.first.p[table];
        const std::size_t m = matrix(i, width);
        const std::size_t first_line = out_.offset.size() - 1;
        line_of_.resize(static_cast<std::size_t>(rows));
        slots_.clear();
        for (int64_t k = 0; k < rows; ++k) {
            signals.work(8 + m * static_cast<std::size_t>(width));
            line_of_[static_cast<std::size_t>(k)] = line(coefficients + k * width, width, m, first_line);
            if (limit_ >= 0 && static_cast<int64_t>(out_.offset.size() - 1 - first_line) > limit_) return false;
        }
        const std::size_t lines = out_.offset.size() - 1 - first_line;
        // The rows of each line, in order.
        next_.assign(static_cast<std::size_t>(rows), -1);
        head_.assign(lines, -1);
        for (int64_t k = rows - 1; k >= 0; --k) {
            signals.work(8);
            const int64_t g = line_of_[static_cast<std::size_t>(k)];
            if (g < 0) continue;
            next_[static_cast<std::size_t>(k)] = head_[static_cast<std::size_t>(g)];
            head_[static_cast<std::size_t>(g)] = k;
        }
        const auto q = static_cast<double>(d_), less = static_cast<double>(d_ - 1);
        for (std::size_t g = 0; g < lines; ++g) {
            signals.work(8);
            double sum = p[head_[g]];
            if (next_[static_cast<std::size_t>(head_[g])] >= 0) {
                sum_.clear();
                for (int64_t k = head_[g]; k >= 0; k = next_[static_cast<std::size_t>(k)]) {
                    signals.work(8);
                    sum_.add(p[k]);
                }
                sum = sum_.round();
            }
            const double pl = sum * q / less;
            out_.probability.push_back(pl < 1.0 ? pl : 1.0);
            out_.first.push_back(static_cast<int64_t>(first_line + g + 1));
            out_.origin.push_back(static_cast<int64_t>(i));
        }
        return true;
    }

private:
    // Puts the generators of mechanism i in rows of `matrix_`, over its targets in increasing order, and returns their number.
    std::size_t matrix(std::size_t i, int64_t width) {
        const int64_t g0 = m_.first[i], e0 = m_.offset[g0], e1 = m_.offset[g0 + width];
        cols_.assign(m_.target + e0, m_.target + e1);
        std::sort(cols_.begin(), cols_.end());
        cols_.erase(std::unique(cols_.begin(), cols_.end()), cols_.end());
        const std::size_t m = cols_.size();
        matrix_.assign(m * static_cast<std::size_t>(width), 0);
        for (int64_t j = 0; j < width; ++j)
            for (int64_t e = m_.offset[g0 + j]; e < m_.offset[g0 + j + 1]; ++e) {
                const auto u = static_cast<std::size_t>(std::lower_bound(cols_.begin(), cols_.end(), m_.target[e]) - cols_.begin());
                const int64_t v = m_.coefficient[e];
                matrix_[static_cast<std::size_t>(j) * m + u] = v >= 0 && v < d_ ? v : ((v % d_) + d_) % d_;
            }
        values_.resize(m);
        return m;
    }

    // The line that the shift of a row spans, counted from first_line, where a new one is added. -1 for no shift.
    int64_t line(const int64_t* row, int64_t width, std::size_t m, std::size_t first_line) {
        std::size_t lead = m;
        for (std::size_t u = m; u-- > 0;) {
            // At most four products below 2**62, which fit in 64 bits.
            uint64_t sum = 0;
            for (int64_t j = 0; j < width; ++j)
                sum += static_cast<uint64_t>(row[j]) * static_cast<uint64_t>(matrix_[static_cast<std::size_t>(j) * m + u]);
            values_[u] = static_cast<int64_t>(d_ == 2 ? sum & 1 : sum % static_cast<uint64_t>(d_));
            if (values_[u] != 0) lead = u;
        }
        if (lead == m) return -1;
        const int64_t scale = values_[lead] == 1 ? 1 : inverse(values_[lead], d_);
        const std::size_t start = out_.target.size();
        uint64_t hash = 0;
        for (std::size_t u = lead; u < m; ++u) {
            if (values_[u] == 0) continue;
            const int64_t v = scale == 1 ? values_[u] : values_[u] * scale % d_;
            out_.target.push_back(cols_[u]);
            out_.coefficient.push_back(v);
            hash = mixed(mixed(hash, static_cast<uint64_t>(u)), static_cast<uint64_t>(v));
        }
        const std::size_t size = out_.target.size() - start, lines = out_.offset.size() - 1 - first_line;
        const auto same = [&](std::size_t g) {
            const auto a = static_cast<std::size_t>(out_.offset[first_line + g]);
            return static_cast<std::size_t>(out_.offset[first_line + g + 1]) - a == size &&
                   std::equal(out_.target.begin() + static_cast<std::ptrdiff_t>(a),
                              out_.target.begin() + static_cast<std::ptrdiff_t>(a + size),
                              out_.target.begin() + static_cast<std::ptrdiff_t>(start)) &&
                   std::equal(out_.coefficient.begin() + static_cast<std::ptrdiff_t>(a),
                              out_.coefficient.begin() + static_cast<std::ptrdiff_t>(a + size),
                              out_.coefficient.begin() + static_cast<std::ptrdiff_t>(start));
        };
        std::size_t found = lines;
        if (lines <= kFew) {
            for (found = 0; found < lines && !same(found); ++found) {}
            if (found == lines) hashes_[lines] = hash;
        } else {
            if (slots_.empty()) {
                more_.assign(hashes_, hashes_ + kFew + 1);
                fill_slots(8 * kFew);
            } else if (2 * more_.size() > slots_.size()) {
                fill_slots(2 * slots_.size());
            }
            std::size_t s = hash & (slots_.size() - 1);
            while (slots_[s] >= 0 && (more_[static_cast<std::size_t>(slots_[s])] != hash || !same(static_cast<std::size_t>(slots_[s]))))
                s = (s + 1) & (slots_.size() - 1);
            if (slots_[s] >= 0) {
                found = static_cast<std::size_t>(slots_[s]);
            } else {
                slots_[s] = static_cast<int64_t>(lines);
                more_.push_back(hash);
            }
        }
        if (found < lines) {
            out_.target.resize(start);
            out_.coefficient.resize(start);
        } else {
            out_.offset.push_back(static_cast<int64_t>(out_.target.size()));
        }
        return static_cast<int64_t>(found);
    }

    void fill_slots(std::size_t size) {
        slots_.assign(size, -1);
        for (std::size_t g = 0; g < more_.size(); ++g) {
            std::size_t s = more_[g] & (size - 1);
            while (slots_[s] >= 0) s = (s + 1) & (size - 1);
            slots_[s] = static_cast<int64_t>(g);
        }
    }

    static constexpr std::size_t kFew = 16;     // up to so many lines a new one is compared with each of them
    const ModelColumnsView& m_;
    const TableColumns& t_;
    const int64_t d_, limit_;
    TableLines& out_;
    std::vector<int64_t> cols_, matrix_, values_, line_of_, next_, head_, slots_;
    std::vector<uint64_t> more_;
    uint64_t hashes_[kFew + 1];
    ExactSum sum_;
};

// See alias_tables below. This is sdim.dem._vose_alias on probabilities / math.fsum(probabilities), with the same operations in
// the same order.
nb::object alias_tables(ConstInt64Vector first, ConstDoubleVector probability) {
    const std::size_t tables = first.shape(0) ? first.shape(0) - 1 : 0, size = probability.shape(0);
    const int64_t* at = first.data();
    if (first.shape(0) == 0 || at[0] != 0 || at[tables] != static_cast<int64_t>(size) || !std::is_sorted(at, at + tables + 1)) {
        return nb::none();
    }
    RawArray<uint64_t> keep(size);
    RawArray<int64_t> alias(size);
    std::vector<double> scaled, accept;
    std::vector<int64_t> small, large;
    std::size_t done = 0;
    for (std::size_t t = 0; t < tables; ++t) {
        const auto from = static_cast<std::size_t>(at[t]), n = static_cast<std::size_t>(at[t + 1]) - from;
        const double* p = probability.data() + from;
        ExactSum sum;
        for (std::size_t i = 0; i < n; ++i) {
            if (!(p[i] >= 0.0 && p[i] <= 1.0)) return nb::none();
            sum.add(p[i]);
        }
        const double total = sum.round();
        if (n && !(total > 0.0)) return nb::none();
        scaled.resize(n);
        accept.assign(n, 1.0);
        small.clear();
        large.clear();
        uint64_t* const k = keep.data.get() + from;
        int64_t* const a = alias.data.get() + from;
        for (std::size_t i = 0; i < n; ++i) {
            scaled[i] = p[i] / total * static_cast<double>(n);
            a[i] = static_cast<int64_t>(i);
            (scaled[i] < 1.0 ? small : large).push_back(static_cast<int64_t>(i));
            if (++done % kLook == 0) look_for_signals();
        }
        while (!small.empty() && !large.empty()) {
            if (++done % kLook == 0) look_for_signals();
            const auto s = static_cast<std::size_t>(small.back()), g = static_cast<std::size_t>(large.back());
            small.pop_back();
            accept[s] = scaled[s];
            a[s] = static_cast<int64_t>(g);
            const double both = scaled[g] + scaled[s];
            scaled[g] = both - 1.0;
            if (scaled[g] < 1.0) {
                large.pop_back();
                small.push_back(static_cast<int64_t>(g));
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            k[i] = a[i] == static_cast<int64_t>(i)
                       ? UINT64_MAX
                       : std::max(static_cast<uint64_t>(accept[i] * 18446744073709551616.0), uint64_t{p[i] > 0.0});
        }
    }
    return nb::make_tuple(numpy_array<uint64_t>(std::move(keep), size), numpy_array<int64_t>(std::move(alias), size));
}

// See table_lines below.
nb::object table_lines(nb::handle columns, ConstInt64Vector table, ConstInt64Vector width, ConstInt64Vector first,
                       ConstInt64Vector coefficient, ConstDoubleVector probability, int64_t d, int64_t limit) {
    ModelColumnsView model;
    if (d < 2 || d >= (int64_t{1} << 31) || !model.read(columns.ptr())) return nb::none();
    TableColumns tables{span(table), span(width), span(first), span(coefficient), probability.data(), {}};
    const std::size_t n = model.n_mech, n_tables = tables.width.n;
    if (tables.table.n != n || !splits(tables.first, n_tables, probability.shape(0))) return nb::none();
    std::size_t at = 0;
    for (std::size_t t = 0; t < n_tables; ++t) {
        tables.at.push_back(static_cast<int64_t>(at));
        if (tables.width.p[t] != 2 && tables.width.p[t] != 4) return nb::none();
        at += static_cast<std::size_t>(tables.width.p[t] * (tables.first.p[t + 1] - tables.first.p[t]));
    }
    if (at != tables.coefficient.n) return nb::none();
    for (std::size_t i = 0; i < n; ++i) {
        const int64_t t = tables.table.p[i];
        if (t >= static_cast<int64_t>(n_tables) || (t >= 0 && model.first[i + 1] - model.first[i] != tables.width.p[t])) return nb::none();
    }
    TableLines out;
    bool good = true;
    try {
        nb::gil_scoped_release release;
        for (std::size_t k = 0; k < at; ++k) good = good && tables.coefficient.p[k] >= 0 && tables.coefficient.p[k] < d;
        // Most gates have a few rows of a few entries each.
        for (auto* v : {&out.target, &out.coefficient}) v->reserve(2 * model.n_targets);
        out.probability.reserve(2 * n);
        for (auto* v : {&out.first, &out.offset, &out.origin}) v->reserve(2 * n + 1);
        Signals signals;
        Expander expander(model, tables, d, limit, out);
        for (std::size_t i = 0; good && i < n; ++i) {
            const int64_t t = tables.table.p[i];
            if (t >= 0) {
                good = expander.expand(i, t, signals);
                continue;
            }
            const int64_t g0 = model.first[i], g1 = model.first[i + 1], e0 = model.offset[g0], e1 = model.offset[g1];
            signals.work(static_cast<std::size_t>(e1 - e0) + 8);
            const auto shift = static_cast<int64_t>(out.target.size()) - e0;
            out.target.insert(out.target.end(), model.target + e0, model.target + e1);
            out.coefficient.insert(out.coefficient.end(), model.coefficient + e0, model.coefficient + e1);
            for (int64_t g = g0; g < g1; ++g) out.offset.push_back(model.offset[g + 1] + shift);
            out.first.push_back(static_cast<int64_t>(out.offset.size()) - 1);
            out.probability.push_back(model.probability[i]);
            out.origin.push_back(static_cast<int64_t>(i));
        }
    } catch (const Raised&) {
        throw nb::python_error();
    }
    if (!good) return nb::none();
    return nb::make_tuple(
        nb::make_tuple(numpy_array<double>(std::move(out.probability)), numpy_array<int64_t>(std::move(out.first)),
                       numpy_array<int64_t>(std::move(out.offset)), numpy_array<int64_t>(std::move(out.target)),
                       numpy_array<int64_t>(std::move(out.coefficient))),
        numpy_array<int64_t>(std::move(out.origin)));
}

}  // namespace

void bind_dem_tables(nb::module_& m) {
    m.def("alias_tables", &alias_tables, "first"_a.noconvert(), "probability"_a.noconvert(),
          "(keep, alias) of sdim.dem.PauliTable.alias_table for each table of a sdim._model_store.PauliTables, one table after the "
          "other. None for arrays that do not fit together and for probabilities without such a table.");
    m.def("table_lines", &table_lines, "columns"_a, "table"_a.noconvert(), "width"_a.noconvert(), "first"_a.noconvert(),
          "coefficient"_a.noconvert(), "probability"_a.noconvert(), "d"_a, "limit"_a = -1,
          "(the columns of a sdim._model_store.ModelStore, the mechanism that each of its mechanisms comes from) for the "
          "arrays of a TableStore of a prime dimension d, with the first-order lines of sdim.dem._table_lines in the place of each "
          "mechanism that has a table. None for arrays that do not fit together and where a table gives more than `limit` "
          "lines, if that is not negative.");
}

}  // namespace sdim_native
