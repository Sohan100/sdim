// The first row of a call for a dense circuit (docs/design/measurement-records.md, "The first row").
//
// FirstRow keeps the relations between the records, as sum of factor * record = constant with the factor 1 at the last record.
// From any row of the circuit it makes the one with the same noise whose random records are the fills of a seed. The two rows
// differ by a solution of the relations with constants 0.
#include "compile.hpp"
#include "cpu.hpp"
#include "symbol_draws.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define SDIM_FR_X86 1
#define SDIM_FR_AVX2 __attribute__((target("avx2,popcnt")))
#endif
#if defined(__GNUC__) || defined(__clang__)
#define SDIM_FR_INLINE inline __attribute__((always_inline))
#else
#define SDIM_FR_INLINE __forceinline
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using In = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Row = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// a % q plus b % q times 2**32, modulo q < 2**31
inline uint64_t join_halves(uint64_t low, uint64_t high, uint64_t q) { return (((high % q) << 32) + low % q) % q; }

// The sum of a[k] * b[k] modulo q
template <class T>
SDIM_FR_INLINE uint64_t dot(const T* a, const T* b, int64_t n, uint64_t q) {
    if constexpr (sizeof(T) == 4) {
        uint64_t low = 0, high = 0;
        for (int64_t k = 0; k < n; ++k) {
            const uint64_t x = uint64_t{a[k]} * b[k];
            low += x & 0xFFFFFFFF;
            high += x >> 32;
        }
        return join_halves(low, high, q);
    } else {
        using Part = std::conditional_t<sizeof(T) == 1, uint32_t, uint64_t>;
        constexpr int64_t kPart = int64_t{1} << 16;     // products of two bytes that fit in 32 bits
        uint64_t sum = 0;
        for (int64_t from = 0; from < n; from += kPart) {
            const int64_t to = std::min(n, from + kPart);
            Part part = 0;
            for (int64_t k = from; k < to; ++k) part += static_cast<Part>(uint32_t{a[k]} * b[k]);
            sum += part;
        }
        return sum % q;
    }
}

struct Term {
    uint32_t record, factor;
};

class FirstRow {
public:
    FirstRow(int64_t q, int64_t records, const In& ends, const In& rows, const In& coefs) : q_(q), records_(records) {
        const auto count = static_cast<int64_t>(ends.shape(0)) - 1, terms = static_cast<int64_t>(rows.shape(0));
        bool good = q >= 2 && q < int64_t{1} << 31 && records >= 0 && records < int64_t{1} << 31 && count >= 0 &&
                    static_cast<int64_t>(coefs.shape(0)) == terms && ends.data()[0] == 0 && ends.data()[count] == terms;
        int64_t last = -1, long_bytes = 0;
        const int64_t width = q == 2 ? 0 : q <= 256 ? 1 : q <= 65536 ? 2 : 4;
        for (int64_t i = 0; good && i < count; ++i) {
            const int64_t begin = ends.data()[i], end = ends.data()[i + 1];
            good = begin < end && end <= terms;
            if (!good) break;
            const int64_t lead = rows.data()[end - 1];
            good = lead > last && lead < records && coefs.data()[end - 1] == 1;
            int64_t first = lead;
            for (int64_t t = begin; good && t < end - 1; ++t) {
                const int64_t r = rows.data()[t], c = coefs.data()[t];
                good = r >= 0 && r < lead && c > 0 && c < q;
                first = std::min(first, r);
            }
            last = lead;
            long_bytes += width ? (lead - first) * width : (lead + 63) / 64 * 8 - first / 64 * 8;
        }
        if (!good) throw nb::value_error("FirstRow: the arguments are not valid");
        // A relation is a row with a value for each record from its first one on, or a list if that takes less.
        whole_ = long_bytes <= terms * static_cast<int64_t>(sizeof(Term));
        relations_.reserve(static_cast<size_t>(count));
        data_.reserve(static_cast<size_t>((whole_ ? long_bytes : terms * static_cast<int64_t>(sizeof(Term))) + 8 * count));
        for (int64_t i = 0; i < count; ++i) {
            const int64_t begin = ends.data()[i], end = ends.data()[i + 1] - 1, lead = rows.data()[end];
            const int64_t* r = rows.data();
            const int64_t* c = coefs.data();
            int64_t first = lead;
            for (int64_t t = begin; t < end; ++t) first = std::min(first, r[t]);
            Relation one{lead, first, 0, data_.size()};
            if (!whole_) {
                one.size = end - begin;
                auto* to = reinterpret_cast<Term*>(grown(one.size * static_cast<int64_t>(sizeof(Term))));
                for (int64_t t = begin; t < end; ++t) to[t - begin] = {static_cast<uint32_t>(r[t]), static_cast<uint32_t>(c[t])};
            } else if (width == 0) {
                one.first = first / 64;
                one.size = first < lead ? (lead + 63) / 64 - one.first : 0;
                auto* to = reinterpret_cast<uint64_t*>(grown(8 * one.size));
                for (int64_t t = begin; t < end; ++t) to[r[t] / 64 - one.first] |= uint64_t{1} << r[t] % 64;
            } else {
                one.size = lead - first;
                uint8_t* to = grown(one.size * width);
                for (int64_t t = begin; t < end; ++t) {
                    if (width == 1) to[r[t] - first] = static_cast<uint8_t>(c[t]);
                    if (width == 2) reinterpret_cast<uint16_t*>(to)[r[t] - first] = static_cast<uint16_t>(c[t]);
                    if (width == 4) reinterpret_cast<uint32_t*>(to)[r[t] - first] = static_cast<uint32_t>(c[t]);
                }
            }
            relations_.push_back(one);
        }
        data_.shrink_to_fit();
    }

    int64_t records() const { return records_; }
    int64_t bytes() const { return static_cast<int64_t>(8 * data_.size() + relations_.size() * sizeof(Relation)); }

    void fill(uint64_t seed, const Row& row) const {
        int64_t* v = row.data();
        bool good = static_cast<int64_t>(row.shape(0)) == records_;
        for (int64_t j = 0; good && j < records_; ++j) good = v[j] >= 0 && v[j] < q_;
        if (!good) throw nb::value_error("FirstRow.fill: the row has another length, or a value outside 0 .. q - 1");
        nb::gil_scoped_release unlocked;
        SymbolDraws draws(static_cast<uint32_t>(q_), seed, 0);
#ifdef SDIM_FR_X86
        if (best_isa() == Isa::avx2 || best_isa() == Isa::avx512) return any_avx2(draws, v);
#endif
        any(draws, v);
    }

private:
    struct Relation {
        int64_t lead, first, size;      // `size` values from record `first` on, of words at q = 2, or that many terms
        size_t begin;                   // in data_
    };

    uint8_t* grown(int64_t bytes) {
        const size_t old = data_.size();
        data_.resize(old + static_cast<size_t>((bytes + 7) / 8));
        return reinterpret_cast<uint8_t*>(data_.data() + old);
    }

    // change(j) is what record j changes by, and keep(j, x) notes it.
    template <class Change, class Keep>
    SDIM_FR_INLINE void go(SymbolDraws& draws, int64_t* v, const Change& change, const Keep& keep) const {
        const Relation *next = relations_.data(), *last = next + relations_.size();
        const auto q = static_cast<uint64_t>(q_);
        for (int64_t j = 0; j < records_; ++j) {
            const auto old = static_cast<uint64_t>(v[j]);
            uint64_t by, now;
            if (next != last && next->lead == j) {
                by = change(*next++);
                by = by ? q - by : 0;
                now = old + by;
                now -= now >= q ? q : 0;
            } else {
                now = draws.next();
                by = now >= old ? now - old : now + q - old;
            }
            keep(j, by);
            v[j] = static_cast<int64_t>(now);
        }
    }

    template <class T>
    SDIM_FR_INLINE void rows_of(SymbolDraws& draws, int64_t* v) const {
        std::vector<T> by(static_cast<size_t>(records_));
        const auto q = static_cast<uint64_t>(q_);
        go(draws, v, [&](const Relation& r) { return dot(reinterpret_cast<const T*>(data_.data() + r.begin), by.data() + r.first, r.size, q); },
           [&](int64_t j, uint64_t x) { by[static_cast<size_t>(j)] = static_cast<T>(x); });
    }

    SDIM_FR_INLINE void any(SymbolDraws& draws, int64_t* v) const {
        const auto q = static_cast<uint64_t>(q_);
        if (!whole_) {
            std::vector<uint32_t> by(static_cast<size_t>(records_));
            go(draws, v, [&](const Relation& r) {
                const auto* t = reinterpret_cast<const Term*>(data_.data() + r.begin);
                uint64_t low = 0, high = 0;
                for (int64_t k = 0; k < r.size; ++k) {
                    const uint64_t x = uint64_t{t[k].factor} * by[t[k].record];
                    low += x & 0xFFFFFFFF;
                    high += x >> 32;
                }
                return join_halves(low, high, q);
            }, [&](int64_t j, uint64_t x) { by[static_cast<size_t>(j)] = static_cast<uint32_t>(x); });
        } else if (q_ == 2) {
            std::vector<uint64_t> by(static_cast<size_t>((records_ + 63) / 64));
            go(draws, v, [&](const Relation& r) {
                const uint64_t *a = data_.data() + r.begin, *b = by.data() + r.first;
                uint64_t x = 0;
                for (int64_t k = 0; k < r.size; ++k) x ^= a[k] & b[k];
                return static_cast<uint64_t>(std::popcount(x) & 1);
            }, [&](int64_t j, uint64_t x) { by[static_cast<size_t>(j / 64)] |= x << j % 64; });
        } else if (q_ <= 256) {
            rows_of<uint8_t>(draws, v);
        } else if (q_ <= 65536) {
            rows_of<uint16_t>(draws, v);
        } else {
            rows_of<uint32_t>(draws, v);
        }
    }

#ifdef SDIM_FR_X86
    SDIM_FR_AVX2 void any_avx2(SymbolDraws& draws, int64_t* v) const { any(draws, v); }
#endif

    int64_t q_, records_;
    bool whole_ = true;
    std::vector<Relation> relations_;
    std::vector<uint64_t> data_;
};

// The random outcomes of shot 0 of a seed, each less the next number of a list.
class ShiftedDraws {
public:
    ShiftedDraws(int64_t q, uint64_t seed, const In& less)
        : q_(checked(q)), less_(less.data(), less.data() + less.shape(0)) {
        for (const int64_t x : less_) {
            if (x < 0 || x >= q) throw nb::value_error("a number outside 0 .. q - 1");
        }
        from_ = std::make_unique<SymbolDraws>(static_cast<uint32_t>(q), seed, 0);
    }

    int64_t next() {
        const int64_t less = at_ < less_.size() ? less_[at_++] : 0, x = int64_t{from_->next()} - less;
        return x < 0 ? x + q_ : x;
    }

private:
    static int64_t checked(int64_t q) {
        if (q < 2 || q >= int64_t{1} << 31) throw nb::value_error("q out of range");
        return q;
    }

    int64_t q_;
    std::vector<int64_t> less_;
    size_t at_ = 0;
    std::unique_ptr<SymbolDraws> from_;
};

}  // namespace

void bind_first_row(nb::module_& m) {
    nb::class_<FirstRow>(m, "_FirstRow", "The relations of a circuit, for the first row of a call.")
        .def(nb::init<int64_t, int64_t, const In&, const In&, const In&>(), "q"_a, "records"_a, "ends"_a, "rows"_a, "coefs"_a)
        .def_prop_ro("bytes", &FirstRow::bytes)
        .def_prop_ro("records", &FirstRow::records)
        .def("fill", &FirstRow::fill, "seed"_a, "row"_a,
             "Turns a row into the one with the same noise whose random records are the fills of shot 0 of the seed.");
    nb::class_<ShiftedDraws>(m, "_ShiftedDraws", "The random outcomes of shot 0 of a seed, each less the next number of a list.")
        .def(nb::init<int64_t, uint64_t, const In&>(), "q"_a, "seed"_a, "less"_a)
        .def("next", [](ShiftedDraws& self, nb::handle) { return self.next(); }, "bits"_a = nb::none(),
             "The next outcome. It takes the argument of random.getrandbits and does not read it.");
}

}  // namespace sdim_native
