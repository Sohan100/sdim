// Finds the faults of a circuit that cause given errors, for sdim._explain. The walk of error_walk.hpp says what each unit error
// of each noise gate flips, with alike rounds of a loop kept once, and error_index.hpp lists the gates by the detectors and
// observables that they reach. An error is solved for at the gates that reach all of its own. native/error-explanations.md describes it.
#include "error_explain.hpp"

#include "dem_parts.hpp"
#include "error_index.hpp"
#include "slot_objects.hpp"
#include "signals.hpp"

#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <string_view>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using namespace error_index_types;

U64 inverse_mod(U64 a, U64 d) {
    I64 r0 = static_cast<I64>(d), r1 = static_cast<I64>(a % d), x0 = 0, x1 = 1;
    while (r1) {
        const I64 k = r0 / r1, r = r0 - k * r1, x = x0 - k * x1;
        r0 = r1, r1 = r, x0 = x1, x1 = x;
    }
    return static_cast<U64>(x0 < 0 ? x0 + static_cast<I64>(d) : x0);
}

struct Location {
    I64 number;
    U32 gate;
    Powers powers;
};

// The powers of the unit errors of a gate that add up to an error, mod a prime q.
class Solver {
public:
    explicit Solver(const ErrorIndex& index) : index_(index), d_(index.d) {}

    // The error, by rising target.
    std::vector<std::pair<I64, U32>> error;

    // Calls f(powers) for each fault of the gate that adds the error, with `det` added to the detectors of the gate.
    template <typename F>
    void faults(const Gate& gate, I64 det, F&& f) {
        const size_t n = gate.end - gate.first;
        wanted_.assign(n, 0);
        const U32* targets = index_.targets.data() + gate.first;
        size_t e = 0;
        for (const auto& [target, value] : error) {
            const I64 at = target < index_.boundary ? target - det : target;
            while (e < n && targets[e] < at) ++e;
            if (e == n || targets[e] != at) return;
            wanted_[e++] = value;
        }
        if (index_.bits) {
            sums(gate, f);
        } else if (gate.table >= 0 && !index_.tables[static_cast<size_t>(gate.table)].classes) {
            rows(gate, index_.tables[static_cast<size_t>(gate.table)], f);
        } else {
            Powers powers{};
            if (!solve(index_.coefs.data() + 4 * gate.first, wanted_.data(), wanted_.size(), gate.present, powers)) return;
            if (gate.table < 0) {
                f(powers);
                return;
            }
            // Only the listed classes: null vectors are added until the powers are in one of them.
            const U32 masks = index_.tables[static_cast<size_t>(gate.table)].masks;
            for (U32 choice = 0; choice < 1u << nulls_; ++choice) {
                Powers sum = powers;
                U32 mask = 0;
                for (size_t j = 0; j < 4; ++j) {
                    U64 value = sum[j];
                    for (size_t i = 0; i < nulls_; ++i)
                        if (choice >> (nulls_ - 1 - i) & 1) value += null_[i][j];
                    sum[j] = static_cast<U32>(value % d_);
                    mask |= U32{sum[j] != 0} << j;
                }
                if (masks >> mask & 1) {
                    f(sum);
                    return;
                }
            }
        }
    }

    // The next gates are asked for with their detectors `det` lower than those of the error.
    void move(I64 det) {
        det_ = det;
        sketched_ = false;
    }

    // Whether the sums of the gate leave a fault possible that causes the error. Few gates that have none pass.
    bool possible(const Gate& gate) {
        if (gate.sketch == Sketches::kNone) return true;
        const size_t rows = index_.sketches.rows();
        if (!sketched_) {
            sums_.assign(rows, 0);
            for (const auto& [target, value] : error) index_.sketches.add(sums_.data(), 1, target < index_.boundary ? target - det_ : target, value);
            sketched_ = true;
        }
        const U64* columns = index_.sums.data() + gate.sketch;
        if (d_ == 2) {
            U64 sum[16] = {0};
            for (U32 m = 1; m < 16; ++m) {
                sum[m] = sum[m & (m - 1)] ^ columns[std::countr_zero(m)];
                if (sum[m] == sums_[0]) return true;
            }
            return false;
        }
        Powers powers{};
        return solve(columns, sums_.data(), rows, 15, powers);
    }

    // The faults of a gate that add nothing, as a basis.
    std::vector<Powers> invisible(const Gate& gate) {
        std::vector<Powers> out;
        if (gate.table >= 0) return out;
        wanted_.assign(gate.end - gate.first, 0);
        if (!index_.bits) {
            Powers powers{};
            solve(index_.coefs.data() + 4 * gate.first, wanted_.data(), wanted_.size(), gate.present, powers);
            out.assign(null_, null_ + nulls_);
            return out;
        }
        U32 span = 1;       // bit m for a sum m of the basis so far
        for (U32 m = 1; m < 16; ++m) {
            if (m & ~U32{gate.present} || !adds(gate, m)) continue;
            if (span >> m & 1) continue;
            out.push_back({m & 1, m >> 1 & 1, m >> 2 & 1, m >> 3 & 1});
            U32 more = span;
            for (U32 k = 0; k < 16; ++k)
                if (span >> k & 1) more |= 1u << (k ^ m);
            span = more;
        }
        return out;
    }

private:
    // q = 2: whether the unit errors in m add up to what is wanted.
    bool adds(const Gate& gate, U32 m) const {
        const U32* c = index_.coefs.data() + 4 * gate.first;
        for (size_t e = 0; e < wanted_.size(); ++e, c += 4) {
            U32 value = wanted_[e];
            for (size_t j = 0; j < 4; ++j) value ^= m >> j & c[j];
            if (value & 1) return false;
        }
        return true;
    }

    // q = 2: the first sum in the order in which X and Z of the first qudit count before those of the second.
    template <typename F>
    void sums(const Gate& gate, F&& f) const {
        const size_t n = wanted_.size();
        U32 found = 0;
        if (n <= 64) {
            U64 column[4] = {0, 0, 0, 0}, want = 0;
            const U32* c = index_.coefs.data() + 4 * gate.first;
            for (size_t e = 0; e < n; ++e, c += 4) {
                want |= U64{wanted_[e]} << e;
                for (size_t j = 0; j < 4; ++j) column[j] |= U64{c[j]} << e;
            }
            U64 sum[16] = {0};
            for (U32 m = 1; m < 16 && !found; ++m) {
                sum[m] = sum[m & (m - 1)] ^ column[std::countr_zero(m)];
                if (!(m & ~U32{gate.present}) && sum[m] == want) found = m;
            }
        } else {
            for (U32 m = 1; m < 16 && !found; ++m)
                if (!(m & ~U32{gate.present}) && adds(gate, m)) found = m;
        }
        if (found) f(Powers{found & 1, found >> 1 & 1, found >> 2 & 1, found >> 3 & 1});
    }

    // The Paulis of a table that add a multiple of the error other than 0.
    template <typename F>
    void rows(const Gate& gate, const Table& table, F&& f) const {
        for (const Powers& row : table.rows) {
            const U32* c = index_.coefs.data() + 4 * gate.first;
            U64 scale = 0;
            bool same = true;
            for (size_t e = 0; e < wanted_.size() && same; ++e, c += 4) {
                U64 total = 0;
                for (size_t j = 0; j < 4; ++j) total += U64{row[j]} * c[j] % d_;
                total %= d_;
                if (wanted_[e] == 0 || total == 0) {
                    same = wanted_[e] == total;
                    continue;
                }
                if (!scale) scale = total * inverse_mod(wanted_[e], d_) % d_;
                same = total == scale * wanted_[e] % d_;
            }
            if (same && scale) f(row);
        }
    }

    // Gauss-Jordan elimination over `count` rows of 4 coefficients, for the unknowns in `present`. The solution has 0 for the
    // unknowns that are free, and null_ gets a vector for each of those.
    template <typename T>
    bool solve(const T* c, const T* wanted, size_t count, unsigned present, Powers& powers) {
        size_t of[4], size = 0;
        for (size_t j = 0; j < 4; ++j)
            if (present >> j & 1) of[size++] = j;
        // Rows are taken one by one into a reduced matrix of at most `size` rows.
        U64 matrix[4][5];
        size_t pivot[4], rank = 0;
        for (size_t e = 0; e < count; ++e, c += 4) {
            U64 row[5] = {0, 0, 0, 0, 0};
            for (size_t j = 0; j < size; ++j) row[j] = c[of[j]];
            row[size] = wanted[e];
            for (size_t i = 0; i < rank; ++i) {
                const U64 factor = row[pivot[i]];
                if (!factor) continue;
                for (size_t j = 0; j <= size; ++j) row[j] = (row[j] + (d_ - factor) * matrix[i][j]) % d_;
            }
            size_t p = 0;
            while (p < size && !row[p]) ++p;
            if (p == size) {
                if (row[size]) return false;
                continue;
            }
            const U64 inverse = inverse_mod(row[p], d_);
            for (size_t j = 0; j <= size; ++j) row[j] = row[j] * inverse % d_;
            for (size_t i = 0; i < rank; ++i) {
                const U64 factor = matrix[i][p];
                if (!factor) continue;
                for (size_t j = 0; j <= size; ++j) matrix[i][j] = (matrix[i][j] + (d_ - factor) * row[j]) % d_;
            }
            size_t at = rank++;
            for (; at > 0 && pivot[at - 1] > p; --at) {
                std::copy_n(matrix[at - 1], 5, matrix[at]);
                pivot[at] = pivot[at - 1];
            }
            std::copy_n(row, 5, matrix[at]);
            pivot[at] = p;
        }
        powers = {};
        for (size_t i = 0; i < rank; ++i) powers[of[pivot[i]]] = static_cast<U32>(matrix[i][size]);
        nulls_ = 0;
        for (size_t free = 0; free < size; ++free) {
            if (std::find(pivot, pivot + rank, free) != pivot + rank) continue;
            Powers& vector = null_[nulls_++];
            vector = {};
            vector[of[free]] = 1;
            for (size_t i = 0; i < rank; ++i) vector[of[pivot[i]]] = static_cast<U32>((d_ - matrix[i][free]) % d_);
        }
        return true;
    }

    const ErrorIndex& index_;
    U64 d_;
    std::vector<U32> wanted_;       // of the error, for each entry of the gate
    std::vector<U64> sums_;         // of the error, once a gate has asked for them
    I64 det_ = 0;
    bool sketched_ = false;
    Powers null_[4];
    size_t nulls_ = 0;
};

// Errors as rows of (target, value), and the locations of each one in arrays.
struct Explained {
    std::shared_ptr<const ErrorIndex> index;
    std::vector<I64> targets;
    std::vector<U32> values;
    std::vector<size_t> ends, location_ends;
    std::vector<Location> locations;
};

struct IndexHandle {
    std::shared_ptr<const ErrorIndex> index;
};

// Keeps the first of the errors that are the same, with the entries in the order of the last one.
void keep_distinct(Explained& out) {
    const size_t n = out.ends.size();
    std::unordered_map<U64, std::vector<size_t>> known;
    known.reserve(n);
    std::vector<size_t> last, start{0};
    std::vector<std::pair<I64, U32>> a, b;
    const auto entries = [&](size_t i, std::vector<std::pair<I64, U32>>& to) {
        to.clear();
        for (size_t e = i ? out.ends[i - 1] : 0; e < out.ends[i]; ++e) to.emplace_back(out.targets[e], out.values[e]);
        std::sort(to.begin(), to.end());
    };
    for (size_t i = 0; i < n; ++i) {
        entries(i, a);
        U64 hash = a.size();
        for (const auto& [target, value] : a) {
            hash = (hash ^ static_cast<U64>(target)) * 0x9E3779B97F4A7C15u;
            hash = (hash ^ (hash >> 29) ^ value) * 0xBF58476D1CE4E5B9u;
        }
        std::vector<size_t>& list = known[hash];
        bool found = false;
        for (const size_t k : list) {
            entries(last[k], b);
            if (a == b) {
                last[k] = i;
                found = true;
                break;
            }
        }
        if (found) continue;
        list.push_back(last.size());
        last.push_back(i);
    }
    if (last.size() == n) return;
    std::vector<I64> targets;
    std::vector<U32> values;
    std::vector<size_t> ends;
    for (const size_t i : last) {
        for (size_t e = i ? out.ends[i - 1] : 0; e < out.ends[i]; ++e) {
            targets.push_back(out.targets[e]);
            values.push_back(out.values[e]);
        }
        ends.push_back(targets.size());
    }
    out.targets.swap(targets);
    out.values.swap(values);
    out.ends.swap(ends);
}

void explain(Explained& out, bool one_location) {
    const ErrorIndex& index = *out.index;
    Solver solver(index);
    SignalChecks signals;
    std::vector<Free> free, best_free;
    std::vector<Span> spans, best;
    std::vector<Location> found;
    std::vector<U32> scratch;
    out.location_ends.reserve(out.ends.size());
    size_t work = 0;
    for (size_t i = 0; i < out.ends.size(); ++i) {
        solver.error.clear();
        for (size_t e = i ? out.ends[i - 1] : 0; e < out.ends[i]; ++e) solver.error.emplace_back(out.targets[e], out.values[e]);
        std::sort(solver.error.begin(), solver.error.end());
        found.clear();
        // The gates that reach the target which the fewest reach. A detector goes before an observable, since it says the round.
        best.clear();
        size_t least = std::numeric_limits<size_t>::max();
        for (const auto& [target, value] : solver.error) {
            const bool observable = target >= index.boundary;
            if (observable && least != std::numeric_limits<size_t>::max()) break;
            spans.clear();
            free.clear();
            index.gather(0, target, observable, Span{nullptr, 0, 0, 0, 0, 0}, free, spans);
            size_t total = 0;
            for (const Span& span : spans) total += span.count;
            if (total < least) {
                least = total;
                best.swap(spans);
                best_free.swap(free);
            }
            if (!total) break;
        }
        for (const Span& span : best) {
            solver.move(span.det);
            U64 need = 0;
            for (const auto& [target, value] : solver.error)
                need |= U64{1} << (static_cast<U64>(target < index.boundary ? target - span.det : target) & 63);
            for (size_t k = 0; k < span.count; ++k) {
                if ((++work & 4095) == 0) signals.check();
                const U32 g = span.gates[k];
                const Gate& gate = index.gates[g];
                if ((need & ~gate.seen) || !solver.possible(gate)) continue;
                solver.faults(gate, span.det, [&](const Powers& powers) {
                    // Once for each round of the blocks whose round doesn't matter.
                    const size_t from = found.size();
                    found.push_back({gate.number + span.number, g, powers});
                    for (size_t j = span.free; j < span.free_end; ++j) {
                        const size_t end = found.size();
                        // The first location is in the round furthest in front.
                        if (one_location) {
                            for (size_t l = from; l < end; ++l) found[l].number += (best_free[j].times - 1) * best_free[j].shift;
                            continue;
                        }
                        for (I64 t = 1; t < best_free[j].times; ++t) {
                            if ((++work & 4095) == 0) signals.check();
                            for (size_t l = from; l < end; ++l) {
                                Location more = found[l];
                                more.number += t * best_free[j].shift;
                                found.push_back(more);
                            }
                        }
                    }
                });
            }
        }
        const auto before = [](const Location& a, const Location& b) { return a.number < b.number; };
        if (one_location && !found.empty()) {
            out.locations.push_back(*std::min_element(found.begin(), found.end(), before));
        } else {
            std::stable_sort(found.begin(), found.end(), before);
            out.locations.insert(out.locations.end(), found.begin(), found.end());
        }
        out.location_ends.push_back(out.locations.size());
    }
}

// (target, value) for each entry that isn't 0 mod q.
void read_entry(Explained& out, I64 target, I64 value, I64 d) {
    value %= d;
    if (value < 0) value += d;
    if (!value) return;
    out.targets.push_back(target);
    out.values.push_back(static_cast<U32>(value));
}

bool small_int(PyObject* object, I64& out) {
    if (!PyLong_CheckExact(object)) return false;
    int overflow = 0;
    out = PyLong_AsLongLongAndOverflow(object, &overflow);
    return !overflow && out < I64{1} << 62 && out > -(I64{1} << 62);
}

// The entries of a dict {number: value} of ints. False for anything else.
bool read_dict(Explained& out, PyObject* dict, I64 base, I64 d) {
    if (!PyDict_CheckExact(dict)) return false;
    PyObject *key = nullptr, *value = nullptr;
    Py_ssize_t at = 0;
    while (PyDict_Next(dict, &at, &key, &value)) {
        I64 k = 0, v = 0;
        if (!small_int(key, k) || !small_int(value, v)) return false;
        read_entry(out, base + k, v, d);
    }
    return true;
}

nb::object finished(Explained&& out, bool one_location, bool distinct) {
    {
        nb::gil_scoped_release released;
        if (distinct) keep_distinct(out);
        explain(out, one_location);
    }
    return nb::cast(std::make_unique<Explained>(std::move(out)));
}

// Explains the errors in a list of objects with dicts `detectors` and `observables`. None if one of them has something else.
nb::object explain_objects(const IndexHandle& self, nb::list errors, bool one_location) {
    Explained out;
    out.index = self.index;
    const I64 d = static_cast<I64>(out.index->d), base = out.index->boundary;
    const nb::object detectors = nb::steal(PyUnicode_InternFromString("detectors"));
    check(detectors.is_valid());
    const nb::object observables = nb::steal(PyUnicode_InternFromString("observables"));
    check(observables.is_valid());
    const size_t n = errors.size();
    out.ends.reserve(n);
    for (size_t i = 0; i < errors.size(); ++i) {
        if ((i & 4095) == 4095 && PyErr_CheckSignals() != 0) throw nb::python_error();
        const nb::object error = nb::borrow(errors[i]);
        const size_t from = out.targets.size();
        const nb::object seen = nb::steal(PyObject_GetAttr(error.ptr(), detectors.ptr()));
        if (!seen.is_valid()) {
            if (!sdim_native::drop_expected_error()) throw nb::python_error();
            return nb::none();
        }
        if (!read_dict(out, seen.ptr(), 0, d)) return nb::none();
        const size_t middle = out.targets.size();
        const nb::object flipped = nb::steal(PyObject_GetAttr(error.ptr(), observables.ptr()));
        if (!flipped.is_valid()) {
            if (!sdim_native::drop_expected_error()) throw nb::python_error();
            return nb::none();
        }
        if (!read_dict(out, flipped.ptr(), base, d)) return nb::none();
        // Numbers that overlap are left to Python: a detector above the last one, or a negative observable.
        if (middle != out.targets.size()) {
            for (size_t e = from; e < middle; ++e)
                if (out.targets[e] >= base) return nb::none();
            for (size_t e = middle; e < out.targets.size(); ++e)
                if (out.targets[e] < base) return nb::none();
        }
        out.ends.push_back(out.targets.size());
    }
    return finished(std::move(out), one_location, false);
}

// A 1-d int64 array of NumPy, read through the buffer protocol, which raises an error where nb::ndarray ends the process when
// there is no memory.
class Int64Buffer {
public:
    explicit Int64Buffer(nb::handle array) {
        check(PyObject_GetBuffer(array.ptr(), &view_, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) == 0);
        const std::string_view format = view_.format ? view_.format : "B";
        if (view_.ndim != 1 || view_.itemsize != 8 || (format != "l" && format != "q")) {
            PyBuffer_Release(&view_);
            throw nb::type_error("an int64 array is needed");
        }
    }
    Int64Buffer(const Int64Buffer&) = delete;
    Int64Buffer& operator=(const Int64Buffer&) = delete;
    ~Int64Buffer() { PyBuffer_Release(&view_); }

    const I64* data() const { return static_cast<const I64*>(view_.buf); }
    size_t size() const { return static_cast<size_t>(view_.shape[0]); }

private:
    Py_buffer view_{};
};

// Explains the generators of a ModelStore, which isn't empty ones. With `distinct` each effect once.
nb::object explain_generators(const IndexHandle& self, nb::handle offsets, nb::handle targets, nb::handle values, bool one_location,
                              bool distinct) {
    const Int64Buffer offset(offsets), target(targets), value(values);
    Explained out;
    out.index = self.index;
    const I64 d = static_cast<I64>(out.index->d);
    const size_t n = offset.size();
    if (!n || target.size() != value.size()) return nb::none();
    for (size_t g = 0; g + 1 < n; ++g) {
        const I64 from = offset.data()[g], end = offset.data()[g + 1];
        if (from < 0 || end < from || end > static_cast<I64>(target.size())) return nb::none();
        if (from == end) continue;
        for (I64 e = from; e < end; ++e) read_entry(out, target.data()[e], value.data()[e], d);
        out.ends.push_back(out.targets.size());
    }
    return finished(std::move(out), one_location, distinct);
}

// Makes the objects of sdim._explain.
class ObjectMaker {
public:
    // The classes are ExplainedError, FaultLocation and Pauli.
    ObjectMaker(nb::object owner, const Explained& explained, nb::handle error, nb::handle location, nb::handle pauli,
                nb::handle class_names)
        : owner_(std::move(owner)), explained_(explained), index_(*explained.index), solver_(index_), types_(tuple_of({error.ptr(), location.ptr(), pauli.ptr(), class_names.ptr()})),
          error_(error, {"detectors", "observables", "locations", "detector_coordinates"}),
          location_(location, {"instruction", "tick", "source", "qudits", "pauli", "invisible", "record", "probability",
                               "record_value", "qudit_coordinates"}),
          pauli_(pauli, {"dimension", "factors", "phase"}), class_names_(class_names),
          nothing_(made(PyTuple_New(0))), dimension_(number(static_cast<I64>(index_.d))), zero_(number(0)) {
        no_coordinates_[0] = plain(tuple_of({nothing_.ptr()}));
        no_coordinates_[1] = plain(tuple_of({nothing_.ptr(), nothing_.ptr()}));
        if (index_.d == 2)
            for (U32 i = 0; i < 4; ++i) pair_[i] = numbers(i & 1, i >> 1);
    }

    // The objects of the errors first .. end - 1.
    nb::list objects(size_t first, size_t end) {
        if (end > explained_.ends.size() || first > end) throw nb::index_error();
        if (known_.size() > size_t{1} << 16) known_.clear();
        const nb::object out = made(PyList_New(0));
        for (size_t i = first; i < end; ++i) check(PyList_Append(out.ptr(), error(i).ptr()) == 0);
        return nb::borrow<nb::list>(out);
    }

private:
    nb::object error(size_t i) {
        const nb::object detectors = made(PyDict_New()), observables = made(PyDict_New());
        for (size_t e = i ? explained_.ends[i - 1] : 0; e < explained_.ends[i]; ++e) {
            const I64 target = explained_.targets[e];
            const bool seen = target < index_.boundary;
            const nb::object key = number(seen ? target : target - I64{index_.boundary}), value = number(explained_.values[e]);
            check(PyDict_SetItem((seen ? detectors : observables).ptr(), key.ptr(), value.ptr()) == 0);
        }
        const size_t first = i ? explained_.location_ends[i - 1] : 0, end = explained_.location_ends[i];
        // Collected first, since a list with empty places may not be seen by other code, as a signal handler.
        const nb::object locations = made(PyList_New(0));
        for (size_t l = first; l < end; ++l) {
            if ((++count_ & 4095) == 0 && PyErr_CheckSignals() != 0) throw nb::python_error();
            check(PyList_Append(locations.ptr(), location(explained_.locations[l]).ptr()) == 0);
        }
        const nb::object coordinates = made(PyDict_New());
        return error_.make(nothing_.ptr(), {detectors.ptr(), observables.ptr(), locations.ptr(), coordinates.ptr()});
    }

    // What the locations of a gate in one round share.
    struct Known {
        CircuitPlaces::Place place;
        nb::object instruction, tick, source, qudits, probability;
        nb::object invisible;
        std::vector<std::pair<Powers, nb::object>> paulis;
    };

    nb::object pauli(const Gate& gate, const nb::object& qudits, const Powers& powers) const {
        const nb::object factors = made(PyDict_New());
        const bool two = gate.q1 >= 0, turned = two && gate.q1 < gate.q0;
        for (size_t i = 0; i < (two ? 2 : 1); ++i) {
            const size_t k = turned ? 1 - i : i;
            const U32 x = powers[2 * k], z = powers[2 * k + 1];
            if (!x && !z) continue;
            const nb::object pair = index_.d == 2 ? pair_[x | z << 1] : numbers(x, z);
            check(PyDict_SetItem(factors.ptr(), PyTuple_GET_ITEM(qudits.ptr(), static_cast<Py_ssize_t>(k)), pair.ptr()) == 0);
        }
        return pauli_.make(nothing_.ptr(), {dimension_.ptr(), factors.ptr(), zero_.ptr()});
    }

    // sdim.dem._noise_source.
    nb::object source(const Gate& gate, I64 at) const {
        const auto number = static_cast<long long>(at);
        const nb::object key = nb::borrow(nb::borrow<nb::list>(class_names_)[static_cast<size_t>(gate.code)]);
        if (!key.is_none())
            return made(gate.q1 >= 0 ? PyUnicode_FromFormat("N2[%U]@%lld:q%d,q%d", key.ptr(), number, gate.q0, gate.q1)
                                     : PyUnicode_FromFormat("N1[%U]@%lld:q%d", key.ptr(), number, gate.q0));
        if (gate.q1 >= 0) return made(PyUnicode_FromFormat("N2@%lld:q%d,q%d", number, gate.q0, gate.q1));
        if (gate.code < 3) return made(PyUnicode_FromFormat("N1[%c]@%lld:q%d", "dfp"[gate.code], number, gate.q0));
        return made(PyUnicode_FromFormat("N1@%lld:q%d", number, gate.q0));
    }

    Known& known(const Gate& gate, I64 number_of) {
        if (const auto found = known_.find(number_of); found != known_.end()) return found->second;
        Known out;      // kept only when all of it is made
        out.place = index_.places.at(number_of);
        out.instruction = number(out.place.instruction);
        out.tick = number(out.place.tick);
        out.source = source(gate, number_of);
        if (gate.q1 >= 0) {
            out.qudits = numbers(static_cast<U32>(gate.q0), static_cast<U32>(gate.q1));
        } else {
            const nb::object only = number(gate.q0);
            out.qudits = plain(tuple_of({only.ptr()}));
        }
        out.probability = made(PyFloat_FromDouble(gate.p));
        const nb::object invisible = made(PyList_New(0));
        for (const Powers& powers : solver_.invisible(gate))
            check(PyList_Append(invisible.ptr(), pauli(gate, out.qudits, powers).ptr()) == 0);
        out.invisible = made(PyList_AsTuple(invisible.ptr()));
        return known_.emplace(number_of, std::move(out)).first->second;
    }

    nb::object location(const Location& found) {
        const Gate& gate = index_.gates[found.gate];
        Known& all = known(gate, found.number);
        nb::object record = nb::none(), value = nb::none();
        for (size_t k = 0; k < (gate.q1 >= 0 ? 2 : 1); ++k) {
            if (!all.place.basis[k]) continue;
            const U32 power = found.powers[2 * k + (all.place.basis[k] == 'X')];
            if (!power) continue;
            record = number(all.place.record[k]);
            value = number(power);
        }
        // The Paulis of one gate are made once, as they are often the same.
        PyObject* applied = nullptr;
        for (const auto& [powers, object] : all.paulis)
            if (powers == found.powers) applied = object.ptr();
        if (applied == nullptr) {
            all.paulis.emplace_back(found.powers, pauli(gate, all.qudits, found.powers));
            applied = all.paulis.back().second.ptr();
            if (all.paulis.size() > 16) std::swap(all.paulis.front(), all.paulis.back()), all.paulis.resize(1), applied = all.paulis.front().second.ptr();
        }
        return location_.make(nothing_.ptr(), {all.instruction.ptr(), all.tick.ptr(), all.source.ptr(), all.qudits.ptr(), applied,
                                               all.invisible.ptr(), record.ptr(), all.probability.ptr(), value.ptr(),
                                               no_coordinates_[gate.q1 >= 0].ptr()});
    }

    nb::object owner_;          // keeps `explained_`
    const Explained& explained_;
    const ErrorIndex& index_;
    Solver solver_;
    nb::object types_;          // keeps the classes
    SlotClass<4> error_;
    SlotClass<10> location_;
    SlotClass<3> pauli_;
    nb::handle class_names_;
    nb::object nothing_, dimension_, zero_, no_coordinates_[2], pair_[4];
    std::unordered_map<I64, Known> known_;
    size_t count_ = 0;
};

}  // namespace

nb::object error_index(std::shared_ptr<const CircuitCore> core, const Walk& walk, nb::list tables) {
    if (!ErrorIndex::fits(*core)) return nb::none();
    std::unordered_map<I64, I32> by_kind;
    std::vector<Table> made;
    for (nb::handle entry : tables) {
        const nb::tuple parts = nb::cast<nb::tuple>(entry);
        const I64 kind = nb::cast<I64>(parts[0]);
        Table table;
        table.classes = nb::cast<bool>(parts[1]);
        const nb::list numbers = nb::cast<nb::list>(parts[2]);
        const size_t width = kind & 1 ? 4 : 2, n = numbers.size();
        if (table.classes) {
            for (nb::handle mask : numbers) table.masks |= 1u << (nb::cast<U32>(mask) & 15);
        } else {
            if (n % width) return nb::none();
            for (size_t i = 0; i < n; i += width) {
                Powers row{};
                for (size_t j = 0; j < width; ++j) row[j] = nb::cast<U32>(numbers[i + j]);
                table.rows.push_back(row);
            }
        }
        by_kind[kind] = static_cast<I32>(made.size());
        made.push_back(std::move(table));
    }
    std::shared_ptr<ErrorIndex> index;
    {
        nb::gil_scoped_release released;
        index = std::make_shared<ErrorIndex>(std::move(core), walk);
        index->tables = std::move(made);
        index->use_tables(by_kind);
        index->sketch();
    }
    return nb::cast(IndexHandle{std::move(index)});
}

void bind_error_explain(nb::module_& m) {
    nb::class_<IndexHandle>(m, "_ErrorIndex")
        .def_prop_ro("num_detectors", [](const IndexHandle& self) { return self.index->boundary; })
        .def("explain", &explain_objects)
        .def("explain_generators", &explain_generators);
    nb::class_<Explained>(m, "_ExplainedErrors")
        .def("__len__", [](const Explained& self) { return self.ends.size(); })
        .def("locations", [](const Explained& self) { return self.locations.size(); })
        .def("maker", [](nb::handle_t<Explained> self, nb::handle error, nb::handle location, nb::handle pauli, nb::handle class_names) {
            return std::make_unique<ObjectMaker>(nb::borrow(self), nb::cast<const Explained&>(self), error, location, pauli, class_names);
        });
    nb::class_<ObjectMaker>(m, "_ErrorObjects").def("objects", &ObjectMaker::objects);
}

}  // namespace sdim_native
