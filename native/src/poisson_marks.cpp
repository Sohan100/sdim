// Sparse detector rows of the event sampler straight from its events, for models whose rows are wide and mostly zero.
//
// poisson_lanes.hpp draws the events, so a shot has the values that the dense kernels give it (poisson_rows.cpp,
// poisson_rows_q.cpp). Each shot of a tile has a record here: a bit for each column, a summary bit for each word of
// those bits, and at q > 2 a residue for each column. An event marks what it touches, and the row is read back from
// the marks in the order of the columns, which leaves the record at zero again. A column whose residues cancel is left
// out. The records are kept from call to call, so a call costs what its events do and nothing for each column. Where
// rows have many entries, drawing a dense tile and reading it (poisson_sparse.cpp) is faster, with the same result.
#include "poisson_sparse.hpp"

#include "poisson_lanes.hpp"
#include "poisson_rows.hpp"
#include "numpy_out.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace sdim_native {
namespace {

using namespace lanes;
namespace nb = nanobind;

// Products mod q of a residue and the value of an entry, as in poisson_rows_q.cpp.
struct OddProduct {
    uint64_t q, nprime;

    SDIM_PR_INLINE uint64_t times(uint64_t a, uint64_t value) const {
        const uint64_t t = a * value;
        const uint64_t m = (t & 0xFFFFFFFFu) * nprime & 0xFFFFFFFFu;
        const uint64_t r = (t + m * q) >> 32;
        return r >= q ? r - q : r;
    }
};

struct EvenProduct {
    uint64_t q, nprime;

    SDIM_PR_INLINE uint64_t times(uint64_t a, uint64_t value) const { return a * value % q; }
};

// floor(x * y / 2**64) for y < 2**32.
SDIM_PR_INLINE uint64_t high_product(uint64_t x, uint64_t y) {
    return ((x >> 32) * y + ((x & 0xFFFFFFFFu) * y >> 32)) >> 32;
}

// The records of the shots of a tile, all zero between tiles. T is the type of a residue. At q = 2 there are none.
template <class T>
struct Marks {
    size_t words = 0, summaries = 0, stride = 0;  // of one shot, in words of 64 bits
    size_t width = 0;
    std::vector<uint64_t> bits;                   // words, then summaries, for each shot
    std::vector<T> residue;                       // `width` for each shot at q > 2
    bool clean = true;                            // false while events are in the records
    bool touched = false;                         // whether an event came since the last read_marks

    void shape(size_t shots, size_t columns, bool residues) {
        words = (columns + 63) / 64;
        summaries = (words + 63) / 64;
        stride = words + summaries;
        width = columns;
        if (!clean) {
            bits.clear();
            residue.clear();
        }
        // Zeros stay zeros, so a record of another size needs no new ones.
        bits.resize(std::max(bits.size(), shots * stride + 1), 0);
        if (residues) {
            residue.resize(std::max(residue.size(), shots * columns + 1), 0);
        }
        clean = false;
        touched = false;
    }

    size_t bytes() const { return 8 * bits.size() + sizeof(T) * residue.size(); }
};

// The records of a thread, kept from call to call: new pages for them would cost more than a small call. Records
// above kKeptBytes are freed again.
constexpr size_t kKeptBytes = size_t{1} << 23;

template <class T>
Marks<T>& thread_marks() {
    static thread_local Marks<T> marks;
    return marks;
}

template <class T>
void release(Marks<T>& marks) {
    marks.clean = true;
    if (marks.bytes() > kKeptBytes) {
        marks = Marks<T>();
    }
}

// q = 2: a flip of column t. `one` is 0 for an entry that the event does not take.
SDIM_PR_INLINE void flip_bit(uint64_t* record, size_t words, uint64_t t, uint64_t one) {
    record[t >> 6] ^= one << (t & 63);
    record[words + (t >> 12)] |= uint64_t{1} << ((t >> 6) & 63);
}

template <class Entry>
struct Flip {
    const EventPlan2<Entry>& p;
    Marks<uint8_t>& marks;

    SDIM_PR_INLINE void operator()(const int64_t* f, const Where& w, const uint64_t* words, const Round& at, int n,
                                   const int* which, Seen& seen, uint8_t*) const {
        marks.touched = marks.touched || n > 0;
        const int64_t width = f[kWidth];
        if (width) {
            const Entry* entry = p.entry + f[kEntry];
            for (int i = 0; i < n; ++i) {
                const Entry* e = entry + static_cast<size_t>(at.source[i]) * static_cast<size_t>(width);
                uint64_t* record = marks.bits.data() + at.base[i] * marks.stride;
                const unsigned pick = at.pick[i];
                for (int64_t k = 0; k < width; ++k) {
                    flip_bit(record, marks.words, static_cast<uint64_t>(e[k]) >> kMaskBits,
                             (0x6996u >> (e[k] & pick)) & 1u);
                }
            }
            return;
        }
        const int64_t rank = f[kRank];
        const bool once = f[kKind] == kOnce;
        for (int j = 0; j < n; ++j) {
            const int i = which ? which[j] : j;
            const uint64_t source = at.source[j];
            const uint64_t* value = w.values(words, i);
            const int64_t* row = p.entries + f[kRow] + static_cast<int64_t>(source) * rank;
            const uint64_t* factor = nullptr;
            if (once) {
                factor = first_event_factors(p, f, w, at, j, value[0], seen);
                if (!factor) {
                    continue;
                }
            }
            uint64_t* record = marks.bits.data() + at.base[j] * marks.stride;
            for (int64_t r = 0; r < rank; ++r) {
                const bool take = once ? factor[r] != 0 : (value[8 * (r >> 5)] >> (63 - (r & 31))) & 1;
                if (take) {
                    for (int64_t e = row[r]; e < row[r + 1]; ++e) {
                        flip_bit(record, marks.words, static_cast<uint64_t>(p.entry[e]) >> kMaskBits, 1);
                    }
                }
            }
        }
    }
};

template <class T, class Mod>
struct AddResidues {
    const EventPlanQ& p;
    Marks<T>& marks;
    Mod mod;

    SDIM_PR_INLINE void add(uint64_t shot, const uint64_t* e, int64_t n, uint64_t a) const {
        uint64_t* record = marks.bits.data() + shot * marks.stride;
        T* row = marks.residue.data() + shot * marks.width;
        for (int64_t k = 0; k < n; ++k) {
            const uint64_t t = e[k] & 0xFFFFFFFFu;
            const uint64_t sum = uint64_t{row[t]} + mod.times(a, e[k] >> 32);
            row[t] = static_cast<T>(sum >= mod.q ? sum - mod.q : sum);
            record[t >> 6] |= uint64_t{1} << (t & 63);
            record[marks.words + (t >> 12)] |= uint64_t{1} << ((t >> 6) & 63);
        }
    }

    SDIM_PR_INLINE void operator()(const int64_t* f, const Where& w, const uint64_t* words, const Round& at, int n,
                                   const int* which, Seen& seen, uint8_t*) const {
        marks.touched = marks.touched || n > 0;
        const int64_t width = f[kKind] == kLine ? f[kWidth] : 0;
        const int64_t rank = f[kRank];
        for (int j = 0; j < n; ++j) {
            const int i = which ? which[j] : j;
            const auto source = static_cast<int64_t>(at.source[j]);
            const uint64_t* value = w.values(words, i);
            const uint64_t shot = at.base[j];
            if (width) {
                add(shot, p.entry + f[kEntry] + source * width, width, 1 + high_product(value[0], mod.q - 1));
                continue;
            }
            const int64_t* row = p.entries + f[kRow] + source * rank;
            if (f[kKind] == kLine) {
                add(shot, p.entry + row[0], row[1] - row[0], 1 + high_product(value[0], mod.q - 1));
                continue;
            }
            const uint64_t* factor = nullptr;
            if (f[kKind] == kOnce) {
                factor = first_event_factors(p, f, w, at, j, value[0], seen);
                if (!factor) {
                    continue;
                }
            }
            uint64_t x = 0;
            for (int64_t r = 0; r < rank; ++r) {
                uint64_t a;
                if (factor) {
                    a = factor[r];
                } else {
                    if (r % p.per_word == 0) {
                        x = value[kLanes * (r / p.per_word)];
                    }
                    a = high_product(x, mod.q);
                    x *= mod.q;
                }
                if (a) {
                    add(shot, p.entry + row[r], row[r + 1] - row[r], a);
                }
            }
        }
    }
};

// A NumPy array that takes over a vector. numpy_out.hpp knows fewer types.
template <class T>
nb::object owned_array(std::vector<T>&& values) {
    auto* data = new std::vector<T>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(data->data(), {data->size()}, owner).cast();
}

// Appends shots lo .. hi - 1 of the records and leaves every record at zero.
template <class T>
void read_marks(Marks<T>& marks, size_t shots, size_t lo, size_t hi, size_t detectors, bool residues, SparseOut& out) {
    const size_t observables = marks.width - detectors;
    if (!marks.touched) {
        if (hi > lo) {
            out.counts.resize(out.counts.size() + (hi - lo), 0);
            out.obs.resize(out.obs.size() + (hi - lo) * observables, 0);
        }
        return;
    }
    marks.touched = false;
    for (size_t shot = 0; shot < shots; ++shot) {
        const bool keep = shot >= lo && shot < hi;
        uint64_t* record = marks.bits.data() + shot * marks.stride;
        T* row = residues ? marks.residue.data() + shot * marks.width : nullptr;
        const size_t before = out.cols.size(), obs_at = out.obs.size();
        if (keep) {
            out.obs.resize(obs_at + observables, 0);
        }
        for (size_t s = 0; s < marks.summaries; ++s) {
            // Eight summaries at once, for rows with many of them.
            while (s + 8 <= marks.summaries) {
                uint64_t any = 0;
                for (size_t k = 0; k < 8; ++k) {
                    any |= record[marks.words + s + k];
                }
                if (any != 0) {
                    break;
                }
                s += 8;
            }
            if (s == marks.summaries) {
                break;
            }
            for (uint64_t m = record[marks.words + s]; m != 0; m &= m - 1) {
                const size_t word = 64 * s + static_cast<size_t>(std::countr_zero(m));
                for (uint64_t b = record[word]; b != 0; b &= b - 1) {
                    const size_t t = 64 * word + static_cast<size_t>(std::countr_zero(b));
                    uint32_t v = 1;
                    if (residues) {
                        v = row[t];
                        row[t] = 0;
                        if (v == 0) {
                            continue;
                        }
                    }
                    if (!keep) {
                        continue;
                    }
                    if (t < detectors) {
                        out.cols.push_back(static_cast<int64_t>(t));
                        if (residues) {
                            out.values.push_back(v);
                        }
                    } else {
                        out.obs[obs_at + (t - detectors)] = v;
                    }
                }
                record[word] = 0;
            }
            record[marks.words + s] = 0;
        }
        if (keep) {
            out.counts.push_back(static_cast<int64_t>(out.cols.size() - before));
        }
    }
}

// Draws tiles first .. first + n - 1 and appends the shots from .. to - 1, counted from the first shot of the first
// tile. With `few` (one tile) only those shots are drawn, without count tables, and false says that they need them.
template <class V, class T, class Plan, class Add>
SDIM_PR_INLINE bool sparse_tiles(const Plan& p, int64_t first, int64_t n, int64_t from, int64_t to, Marks<T>& marks,
                                 size_t detectors, bool residues, Few* few, SparseOut& out, Add add) {
    // At q = 2 an event of a small span with a pick of 0 flips nothing. The other blocks get only the events that stay.
    const auto flips = [residues](const int64_t* f) { return !residues && f[kWidth] != 0; };
    // There are no rows, and at.base is the shot.
    if (few) {
        if (!draw_tiles<V>(p, first, 1, nullptr, few, flips, add, [](int64_t) {})) {
            return false;
        }
        const auto wanted = static_cast<size_t>(few->n);
        read_marks(marks, wanted, 0, wanted, detectors, residues, out);
        return true;
    }
    const auto shots = static_cast<size_t>(p.shots);
    return draw_tiles<V>(p, first, n, nullptr, nullptr, flips, add, [&](int64_t j) {
        const int64_t at = j * p.shots;
        const auto lo = static_cast<size_t>(std::clamp<int64_t>(from - at, 0, p.shots));
        const auto hi = static_cast<size_t>(std::clamp<int64_t>(to - at, 0, p.shots));
        read_marks(marks, shots, lo, hi, detectors, residues, out);
    });
}

struct Call {
    int64_t first, n, from, to;
    size_t columns, detectors;
    uint64_t q, nprime;
    int64_t per_word;
};

template <class V, class Entry>
SDIM_PR_INLINE bool draw_bits(const EventPlan2<Entry>& p, const Call& c, Few* few, SparseOut& out) {
    Marks<uint8_t>& marks = thread_marks<uint8_t>();
    marks.shape(static_cast<size_t>(few ? few->n : p.shots), c.columns, false);
    const bool drawn = sparse_tiles<V>(p, c.first, c.n, c.from, c.to, marks, c.detectors, false, few, out,
                                       Flip<Entry>{p, marks});
    // Without the count tables the events of some blocks can be in the records.
    if (drawn) {
        release(marks);
    }
    return drawn;
}

template <class V, class T, class Mod>
SDIM_PR_INLINE bool draw_typed(const EventPlanQ& p, const Call& c, Few* few, SparseOut& out) {
    Marks<T>& marks = thread_marks<T>();
    marks.shape(static_cast<size_t>(few ? few->n : p.shots), c.columns, true);
    const bool drawn = sparse_tiles<V>(p, c.first, c.n, c.from, c.to, marks, c.detectors, true, few, out,
                                       AddResidues<T, Mod>{p, marks, {p.q, p.nprime}});
    if (drawn) {
        release(marks);
    }
    return drawn;
}

template <class V>
SDIM_PR_INLINE bool draw_residues(const EventPlanQ& p, const Call& c, Few* few, SparseOut& out) {
    const bool odd = p.q % 2 != 0;
    if (p.q <= 1 << 8) {
        return odd ? draw_typed<V, uint8_t, OddProduct>(p, c, few, out)
                   : draw_typed<V, uint8_t, EvenProduct>(p, c, few, out);
    }
    if (p.q <= 1 << 16) {
        return odd ? draw_typed<V, uint16_t, OddProduct>(p, c, few, out)
                   : draw_typed<V, uint16_t, EvenProduct>(p, c, few, out);
    }
    return odd ? draw_typed<V, uint32_t, OddProduct>(p, c, few, out)
               : draw_typed<V, uint32_t, EvenProduct>(p, c, few, out);
}

#if defined(SDIM_PR_X86)
template <class Entry>
SDIM_PR_TARGET("avx2")
bool bits_avx2(const EventPlan2<Entry>& p, const Call& c, Few* few, SparseOut& out) {
    return draw_bits<Avx2>(p, c, few, out);
}
template <class Entry>
SDIM_PR_TARGET(SDIM_PR_512)
bool bits_avx512(const EventPlan2<Entry>& p, const Call& c, Few* few, SparseOut& out) {
    return draw_bits<Avx512>(p, c, few, out);
}
SDIM_PR_TARGET("avx2")
bool residues_avx2(const EventPlanQ& p, const Call& c, Few* few, SparseOut& out) {
    return draw_residues<Avx2>(p, c, few, out);
}
SDIM_PR_TARGET(SDIM_PR_512)
bool residues_avx512(const EventPlanQ& p, const Call& c, Few* few, SparseOut& out) {
    return draw_residues<Avx512>(p, c, few, out);
}
#endif

template <class Entry>
bool bits_with(const EventPlan2<Entry>& p, const Call& c, Few* few, SparseOut& out, Isa isa) {
    switch (isa) {
#if defined(SDIM_PR_X86)
        case Isa::avx512: return bits_avx512(p, c, few, out);
        case Isa::avx2: return bits_avx2(p, c, few, out);
#elif defined(SDIM_PR_NEON)
        case Isa::neon: return draw_bits<Neon>(p, c, few, out);
#endif
        default: return draw_bits<Scalar>(p, c, few, out);
    }
}

bool residues_with(const EventPlanQ& p, const Call& c, Few* few, SparseOut& out, Isa isa) {
    switch (isa) {
#if defined(SDIM_PR_X86)
        case Isa::avx512: return residues_avx512(p, c, few, out);
        case Isa::avx2: return residues_avx2(p, c, few, out);
#elif defined(SDIM_PR_NEON)
        case Isa::neon: return draw_residues<Neon>(p, c, few, out);
#endif
        default: return draw_residues<Scalar>(p, c, few, out);
    }
}

template <class T>
using Array = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Table = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Cells = nb::ndarray<const uint64_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;
using Mean = nb::ndarray<const uint64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Entries = nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu, nb::ro>;

// The sparse rows of whole tiles of a plan of sdim._poisson_build, or of `few` shots of a tile.
// Returns (counts, columns, values, observables), values None at q = 2 and observables flat, or None when the few
// shots need the count tables. It trusts the contents of the arrays, as EventRows does.
nb::object sparse_rows(Table blocks, Cells cells, Array<uint64_t> counts, Array<int32_t> guide, Array<int64_t> entries,
                       Entries entry, Array<int64_t> choice, Table choices, Array<uint64_t> factors, Mean mean,
                       int64_t shots, uint64_t start, uint64_t gamma, uint64_t stream, uint64_t q, uint64_t nprime,
                       int64_t per_word, int64_t columns, int64_t detectors, int64_t first, int64_t n, int64_t from,
                       int64_t to, bool few, const std::string& isa_text) {
    Isa isa;
    if (!isa_from_name(isa_text, isa) || !isa_supported(isa)) {
        throw std::invalid_argument("isa \"" + isa_text + "\" is not supported on this CPU");
    }
    const bool wide = entry.dtype() == nb::dtype<uint64_t>();
    if (!wide && entry.dtype() != nb::dtype<uint32_t>()) {
        throw std::invalid_argument("entry must be uint32 or uint64");
    }
    if (q < 2 || q >= uint64_t{1} << 31 || per_word < 1 || (q > 2 && !wide)) {
        throw std::invalid_argument("q must be below 2**31, with entries of 64 bits above 2");
    }
    if (blocks.shape(1) != kBlockFields || choices.shape(1) != 4 || mean.shape(0) != blocks.shape(0) ||
        (guide.shape(0) != 0 && guide.shape(0) != blocks.shape(0) << kGuideBits)) {
        throw std::invalid_argument("the arrays do not have the shapes of a plan");
    }
    if (shots < 1 || (shots & (shots - 1)) != 0 || detectors < 0 || columns < detectors || first < 0 || n < 0 ||
        from < 0 || from > to || (few && (n != 1 || to > shots))) {
        throw std::invalid_argument("the tiles and shots do not fit together");
    }
    if (!few && guide.shape(0) == 0 && blocks.shape(0) != 0) {
        throw std::invalid_argument("whole tiles need a plan with count tables");
    }
    const EventPlan2<uint64_t> head{blocks.data(), static_cast<int64_t>(blocks.shape(0)), cells.data(),
                                    counts.data(), guide.data(), entries.data(),
                                    static_cast<const uint64_t*>(entry.data()), choice.data(), choices.data(),
                                    factors.data(), shots, 1, start, gamma, stream, mean.data()};
    const Call call{first, n, from, to, static_cast<size_t>(columns), static_cast<size_t>(detectors), q, nprime,
                    per_word};
    SparseOut out;
    Few some;
    some.first = from;
    some.n = to - from;
    Few* wanted = few ? &some : nullptr;
    bool drawn;
    {
        nb::gil_scoped_release release;
        out.counts.reserve(static_cast<size_t>(to - from));
        out.obs.reserve(static_cast<size_t>(to - from) * static_cast<size_t>(columns - detectors));
        if (q != 2) {
            EventPlanQ p{head, q, nprime, per_word, nullptr};
            drawn = residues_with(p, call, wanted, out, isa);
        } else if (wide) {
            drawn = bits_with(head, call, wanted, out, isa);
        } else {
            const EventPlan2<uint32_t> narrow{head.blocks, head.n_blocks, head.cells, head.counts, head.guide,
                                              head.entries, static_cast<const uint32_t*>(entry.data()), head.choice,
                                              head.choices, head.factors, shots, 1, start, gamma, stream, head.mean};
            drawn = bits_with(narrow, call, wanted, out, isa);
        }
    }
    if (!drawn) {
        return nb::none();
    }
    const size_t n_rows = out.counts.size(), n_cols = out.cols.size();
    nb::object values = q == 2 ? nb::none() : owned_array(std::move(out.values));
    return nb::make_tuple(numpy_array<int64_t>(std::move(out.counts), n_rows),
                          numpy_array<int64_t>(std::move(out.cols), n_cols), values,
                          owned_array(std::move(out.obs)));
}

template <class Plan>
Call call_of(const Plan& p, const SparseTiles& w, uint64_t q, uint64_t nprime, int64_t per_word) {
    const int64_t to = w.n ? w.from + w.n : w.tiles * p.shots;
    return {w.first, w.tiles, w.from, to, static_cast<size_t>(w.columns), static_cast<size_t>(w.detectors), q, nprime, per_word};
}

}  // namespace

template <class Entry>
bool event_rows(const EventPlan2<Entry>& plan, const SparseTiles& which, SparseOut& out, Isa isa) {
    Few few;
    few.first = which.from;
    few.n = which.n;
    // With a stride of 1 the row of an event is its shot.
    EventPlan2<Entry> own = plan;
    own.stride = 1;
    return bits_with(own, call_of(plan, which, 2, 0, 1), which.n ? &few : nullptr, out, isa);
}
template bool event_rows(const EventPlan2<uint32_t>&, const SparseTiles&, SparseOut&, Isa);
template bool event_rows(const EventPlan2<uint64_t>&, const SparseTiles&, SparseOut&, Isa);

bool event_rows(const EventPlanQ& plan, const SparseTiles& which, SparseOut& out, Isa isa) {
    Few few;
    few.first = which.from;
    few.n = which.n;
    EventPlanQ own = plan;
    own.stride = 1;
    return residues_with(own, call_of(plan, which, plan.q, plan.nprime, plan.per_word), which.n ? &few : nullptr, out, isa);
}

void bind_poisson_marks(nb::module_& m) {
    m.def("poisson_marks", &sparse_rows);
}

}  // namespace sdim_native
