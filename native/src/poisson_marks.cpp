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

// The records of a thread, kept from call to call: new pages for them would cost more than a small call. Records
// above kKeptBytes are freed again.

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

// Where the events of a shot go. SamePlace: to the record of the shot, with the columns as they are.
struct Spot {
    uint64_t record;
    int64_t shift = 0;      // of the detectors
    bool drawn = true;      // false for an event of a shot that nobody asked for
};
struct SamePlace {
    SDIM_PR_INLINE Spot spot(uint64_t shot) const { return {shot}; }
    SDIM_PR_INLINE uint64_t column(uint64_t t, const Spot&) const { return t; }
    void next_tile() {}
};
// PassPlace: to the record of the shot of the model, with the detectors of its pass.
struct PassPlace {
    uint64_t shots, passes;
    int64_t shift, step;
    uint64_t detectors;     // of the section
    int64_t observables;    // from its first observable to that of the model
    uint64_t tile_shots;
    uint64_t shot, pass;    // of the first shot of the tile

    PassPlace(const Passes& s, const PassRows& rows, int64_t from, int64_t size)
        : shots(static_cast<uint64_t>(rows.shots)), passes(static_cast<uint64_t>(s.passes)), shift(s.shift), step(s.step),
          detectors(static_cast<uint64_t>(s.detectors)), observables(rows.detectors - s.detectors),
          tile_shots(static_cast<uint64_t>(size)), shot(static_cast<uint64_t>(from * size) % shots),
          pass(static_cast<uint64_t>(from * size) / shots) {}

    SDIM_PR_INLINE Spot spot(uint64_t at) const {
        const uint64_t all = shot + at, more = all < shots ? 0 : all / shots, p = pass + more;
        return {all - more * shots, shift + static_cast<int64_t>(p) * step, p < passes};
    }
    SDIM_PR_INLINE uint64_t column(uint64_t t, const Spot& to) const {
        return t + static_cast<uint64_t>(t < detectors ? to.shift : observables);
    }
    void next_tile() {
        shot += tile_shots;
        pass += shot / shots;
        shot %= shots;
    }
};

// q = 2: a flip of column t. `one` is 0 for an entry that the event does not take.
SDIM_PR_INLINE void flip_bit(uint64_t* record, size_t words, uint64_t t, uint64_t one) {
    record[t >> 6] ^= one << (t & 63);
    record[words + (t >> 12)] |= uint64_t{1} << ((t >> 6) & 63);
}

template <class Entry, class Place>
struct Flip {
    const EventPlan2<Entry>& p;
    Marks<uint8_t>& marks;
    const Place& place;

    SDIM_PR_INLINE void operator()(const int64_t* f, const Where& w, const uint64_t* words, const Round& at, int n,
                                   const int* which, Seen& seen, uint8_t*) const {
        marks.touched = marks.touched || n > 0;
        const Place here = place;       // a copy, since the marks could be its numbers for all that the compiler knows
        const int64_t width = f[kWidth];
        if (width) {
            const Entry* entry = p.entry + f[kEntry];
            for (int i = 0; i < n; ++i) {
                const Entry* e = entry + static_cast<size_t>(at.source[i]) * static_cast<size_t>(width);
                const Spot to = here.spot(at.base[i]);
                if (!to.drawn) {
                    continue;
                }
                uint64_t* record = marks.bits.data() + to.record * marks.stride;
                const unsigned pick = at.pick[i];
                for (int64_t k = 0; k < width; ++k) {
                    flip_bit(record, marks.words, here.column(static_cast<uint64_t>(e[k]) >> kMaskBits, to),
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
            const Spot to = here.spot(at.base[j]);
            if (!to.drawn) {
                continue;
            }
            uint64_t* record = marks.bits.data() + to.record * marks.stride;
            for (int64_t r = 0; r < rank; ++r) {
                const bool take = once ? factor[r] != 0 : (value[8 * (r >> 5)] >> (63 - (r & 31))) & 1;
                if (take) {
                    for (int64_t e = row[r]; e < row[r + 1]; ++e) {
                        flip_bit(record, marks.words, here.column(static_cast<uint64_t>(p.entry[e]) >> kMaskBits, to), 1);
                    }
                }
            }
        }
    }
};

template <class T, class Mod, class Place>
struct AddResidues {
    const EventPlanQ& p;
    Marks<T>& marks;
    Mod mod;
    const Place& place;

    SDIM_PR_INLINE void add(const Place& here, const Spot& to, const uint64_t* e, int64_t n, uint64_t a) const {
        uint64_t* record = marks.bits.data() + to.record * marks.stride;
        T* row = marks.residue.data() + to.record * marks.width;
        for (int64_t k = 0; k < n; ++k) {
            const uint64_t t = here.column(e[k] & 0xFFFFFFFFu, to);
            const uint64_t sum = uint64_t{row[t]} + mod.times(a, e[k] >> 32);
            row[t] = static_cast<T>(sum >= mod.q ? sum - mod.q : sum);
            record[t >> 6] |= uint64_t{1} << (t & 63);
            record[marks.words + (t >> 12)] |= uint64_t{1} << ((t >> 6) & 63);
        }
    }

    SDIM_PR_INLINE void operator()(const int64_t* f, const Where& w, const uint64_t* words, const Round& at, int n,
                                   const int* which, Seen& seen, uint8_t*) const {
        marks.touched = marks.touched || n > 0;
        const Place here = place;       // a copy, since the marks could be its numbers for all that the compiler knows
        const int64_t width = f[kKind] == kLine ? f[kWidth] : 0;
        const int64_t rank = f[kRank];
        for (int j = 0; j < n; ++j) {
            const int i = which ? which[j] : j;
            const auto source = static_cast<int64_t>(at.source[j]);
            const uint64_t* value = w.values(words, i);
            const Spot to = here.spot(at.base[j]);
            if (!to.drawn) {
                continue;
            }
            if (width) {
                add(here, to, p.entry + f[kEntry] + source * width, width, 1 + high_product(value[0], mod.q - 1));
                continue;
            }
            const int64_t* row = p.entries + f[kRow] + source * rank;
            if (f[kKind] == kLine) {
                add(here, to, p.entry + row[0], row[1] - row[0], 1 + high_product(value[0], mod.q - 1));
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
                    add(here, to, p.entry + row[r], row[r + 1] - row[r], a);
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

// At q = 2 an event of a small span with a pick of 0 flips nothing. The other blocks get only the events that stay.
struct FlipsOf {
    bool residues;
    SDIM_PR_INLINE bool operator()(const int64_t* f) const { return !residues && f[kWidth] != 0; }
};

// Draws tiles first .. first + n - 1 and appends the shots from .. to - 1, counted from the first shot of the first
// tile. With `few` (one tile) only those shots are drawn, without count tables, and false says that they need them.
template <class V, class T, class Plan, class Add>
SDIM_PR_INLINE bool sparse_tiles(const Plan& p, int64_t first, int64_t n, int64_t from, int64_t to, Marks<T>& marks,
                                 size_t detectors, bool residues, Few* few, SparseOut& out, Add add) {
    const FlipsOf flips{residues};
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

// Draws tiles for the passes of a section, whose events stay in the records.
template <class V, class Plan, class Add>
SDIM_PR_INLINE bool pass_tiles(const Plan& p, int64_t first, int64_t n, bool residues, PassPlace& place, Add add) {
    return draw_tiles<V>(p, first, n, nullptr, nullptr, FlipsOf{residues}, add, [&](int64_t) { place.next_tile(); });
}

// What to draw: the shots of tiles as rows, or with `place` the events of `n` tiles into `passes`.
struct Call {
    int64_t first, n, from, to;
    size_t columns, detectors;
    uint64_t q, nprime;
    int64_t per_word;
    PassPlace* place = nullptr;
    PassRows* passes = nullptr;
};

template <class V, class Entry>
SDIM_PR_INLINE bool draw_bits(const EventPlan2<Entry>& p, const Call& c, Few* few, SparseOut& out) {
    if (c.place) {
        return pass_tiles<V>(p, c.first, c.n, false, *c.place, Flip<Entry, PassPlace>{p, c.passes->bytes, *c.place});
    }
    Marks<uint8_t>& marks = thread_marks<uint8_t>();
    marks.shape(static_cast<size_t>(few ? few->n : p.shots), c.columns, false);
    const bool drawn = sparse_tiles<V>(p, c.first, c.n, c.from, c.to, marks, c.detectors, false, few, out,
                                       Flip<Entry, SamePlace>{p, marks, SamePlace{}});
    // Without the count tables the events of some blocks can be in the records.
    if (drawn) {
        release(marks);
    }
    return drawn;
}

template <class T>
Marks<T>& marks_of(PassRows& rows) {
    if constexpr (sizeof(T) == 1) {
        return rows.bytes;
    } else if constexpr (sizeof(T) == 2) {
        return rows.pairs;
    } else {
        return rows.words;
    }
}

template <class V, class T, class Mod>
SDIM_PR_INLINE bool draw_typed(const EventPlanQ& p, const Call& c, Few* few, SparseOut& out) {
    if (c.place) {
        return pass_tiles<V>(p, c.first, c.n, true, *c.place,
                             AddResidues<T, Mod, PassPlace>{p, marks_of<T>(*c.passes), {p.q, p.nprime}, *c.place});
    }
    Marks<T>& marks = thread_marks<T>();
    marks.shape(static_cast<size_t>(few ? few->n : p.shots), c.columns, true);
    const bool drawn = sparse_tiles<V>(p, c.first, c.n, c.from, c.to, marks, c.detectors, true, few, out,
                                       AddResidues<T, Mod, SamePlace>{p, marks, {p.q, p.nprime}, SamePlace{}});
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

namespace {

// `use` with the records for residues below q.
template <class Use>
void with_marks(PassRows& rows, uint64_t q, Use use) {
    if (q <= 1 << 8) {
        use(rows.bytes);
    } else if (q <= 1 << 16) {
        use(rows.pairs);
    } else {
        use(rows.words);
    }
}

Call pass_call(const Passes& s, int64_t from, int64_t tiles, PassPlace& place, PassRows& rows, uint64_t q, uint64_t nprime,
               int64_t per_word) {
    return {s.first + from, tiles, 0, 0, 0, 0, q, nprime, per_word, &place, &rows};
}

}  // namespace

void begin_pass_rows(PassRows& rows, uint64_t q, int64_t shots, int64_t detectors, int64_t observables) {
    rows.shots = shots, rows.detectors = detectors, rows.observables = observables;
    with_marks(rows, q, [&](auto& marks) {
        marks.shape(static_cast<size_t>(shots), static_cast<size_t>(detectors + observables), q != 2);
    });
}

void read_pass_rows(PassRows& rows, uint64_t q, SparseOut& out) {
    with_marks(rows, q, [&](auto& marks) {
        const auto shots = static_cast<size_t>(rows.shots);
        read_marks(marks, shots, 0, shots, static_cast<size_t>(rows.detectors), q != 2, out);
        marks.clean = true;
    });
}

template <class Entry>
bool pass_events(const EventPlan2<Entry>& plan, const Passes& section, int64_t from, int64_t tiles, PassRows& rows, Isa isa) {
    EventPlan2<Entry> own = plan;
    own.stride = 1;
    PassPlace place(section, rows, from, plan.shots);
    SparseOut none;
    return bits_with(own, pass_call(section, from, tiles, place, rows, 2, 0, 1), nullptr, none, isa);
}
template bool pass_events(const EventPlan2<uint32_t>&, const Passes&, int64_t, int64_t, PassRows&, Isa);
template bool pass_events(const EventPlan2<uint64_t>&, const Passes&, int64_t, int64_t, PassRows&, Isa);

bool pass_events(const EventPlanQ& plan, const Passes& section, int64_t from, int64_t tiles, PassRows& rows, Isa isa) {
    EventPlanQ own = plan;
    own.stride = 1;
    PassPlace place(section, rows, from, plan.shots);
    SparseOut none;
    return residues_with(own, pass_call(section, from, tiles, place, rows, plan.q, plan.nprime, plan.per_word), nullptr, none, isa);
}

void bind_poisson_marks(nb::module_& m) {
    m.def("poisson_marks", &sparse_rows);
}

}  // namespace sdim_native
