// The lists of fired mechanisms of the event sampler, the native twin of sdim/_poisson_fired.py. docs/design/noise-events.md has
// the law and the draws.
//
// A tile makes a record for each event of the first draw and for each zero event: its shot, its mechanism and its numbers.
// The records are sorted by shot and mechanism, and the numbers of equal ones are added.
#include "poisson_rows.hpp"

#include "poisson_lanes.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using namespace lanes;

template <class T>
using Array = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <class T>
using Table = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
template <class T>
using Out = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

Isa checked_isa(const std::string& text) {
    Isa isa;
    if (!isa_from_name(text, isa) || !isa_supported(isa)) {
        throw std::invalid_argument("isa \"" + text + "\" is not supported on this CPU");
    }
    return isa;
}

struct Record {
    uint64_t key;      // the shot in the high half, the mechanism in the low one
    uint64_t numbers;  // packed, or their place in Space::wide or Space::draws
};

// What an event of a table says: the kind and the number of its effect, and the word that picks a row.
enum class What : uint32_t { element, choice, zero };
struct TableDraw {
    What what;
    uint32_t effect;
    uint64_t word;
};

struct Term {
    uint32_t column, value;
};

// A row of FiredPlan.forms.
struct Form {
    int64_t gens, rank, free;
    bool packed;                       // the numbers fit in one word
    size_t first;                      // of its rows in Forms::ends
    std::array<uint64_t, 16> sums{};   // at q = 2 what the coefficients of a small span add, packed
};

// The words of one count, one set of cells and one set of blocks.
struct Blocks {
    const int64_t* fields;
    int64_t n;
    const uint64_t* cells;
    const uint64_t* counts;
    const int32_t* guide;
    const uint64_t* mean;  // or null
    bool counted;
};

// The lists of some shots: mechanisms, then their numbers one after the other.
struct Part {
    std::vector<uint32_t> index, numbers;
};

struct Space {
    std::vector<Record> records, other;
    std::vector<uint32_t> wide;
    std::vector<TableDraw> draws;
};

SDIM_PR_INLINE uint64_t high_word(uint64_t x, uint64_t y) {
    // floor(x * y / 2**64) for y < 2**32.
    return ((x >> 32) * y + (((x & 0xFFFFFFFFu) * y) >> 32)) >> 32;
}

SDIM_PR_INLINE uint64_t choose(const uint64_t* cells, int64_t bits, uint64_t x) {
    const int rest = static_cast<int>(64 - bits);
    const uint64_t cell = x >> rest;
    return (x & ((uint64_t{1} << rest) - 1)) < cells[2 * cell] ? cell : cells[2 * cell + 1];
}

struct Plan {
    Blocks events, zeros;
    int64_t shots, per_word, mechanisms;
    uint64_t start, gamma, stream, q;
    int width;  // the bits of a packed number
    int64_t most = 1;   // generators of a mechanism
    const int64_t* choice;
    const int64_t* choices;
    const uint64_t* choice_cells;
    const int64_t* steps;
    const int32_t* origin;
    const int32_t* element;
    const int32_t* zero_origin;
    const int32_t* form;
    const int64_t* effect_ptr;
    const int64_t* effects;
    const int64_t* effect_rows;
    const uint64_t* effect_cells;
    const Form* forms;
    const size_t* ends;     // the terms of row r of the forms are ends[r] .. ends[r + 1] - 1
    const Term* terms;
};

// The number of events of block b for the word u, or -1 if it needs a count table.
SDIM_PR_INLINE int64_t count_of(const Blocks& at, int64_t b, uint64_t u, int64_t shots) {
    const int64_t* f = at.fields + b * kBlockFields;
    if (f[kEvery]) {
        return shots;
    }
    if (!at.counted) {
        const uint64_t* m = at.mean + 3 * b;
        return quick_count((static_cast<double>(m[2]) + static_cast<double>(m[1]) * 0x1p-64 +
                            static_cast<double>(m[0]) * 0x1p-128) * static_cast<double>(shots), u);
    }
    int64_t k = at.guide[(b << kGuideBits) + static_cast<int64_t>(u >> (64 - kGuideBits))];
    const uint64_t* c = at.counts + f[kThreshold];
    const int64_t last = f[kRoom] - f[kCount];
    while (k < last && c[k] <= u) {
        ++k;
    }
    return f[kCount] + k;
}

// Adds a times row r of the forms to sums[..].
SDIM_PR_INLINE void add_row(const Plan& p, size_t r, uint64_t a, uint64_t* sums) {
    for (size_t t = p.ends[r]; t < p.ends[r + 1]; ++t) {
        const Term term = p.terms[t];
        const uint64_t s = sums[term.column] + a * term.value;
        sums[term.column] = s < p.q ? s : s % p.q;
    }
}

// The numbers of an event of a mechanism without a table. `at` has the value words of the event and `mark` those of its
// marks, each kLanes apart.
template <bool kQubits>
SDIM_PR_INLINE uint64_t numbers_of(const Plan& p, const Form& f, int64_t kind, int64_t values, unsigned pick,
                                   const uint64_t* at, const uint64_t* mark, std::vector<uint64_t>& sums, Space& space) {
    if constexpr (kQubits) {
        if (f.packed && (kind < 0 || values == 0) && f.rank <= 4) {
            uint64_t out = kind < 0 ? 0 : f.sums[pick & ((1u << f.rank) - 1)];
            // The digits of a word in base 2 are its bits from the top.
            for (int64_t c = 0; c < f.free; ++c) {
                if ((mark[kLanes * (c >> 5)] >> (63 - (c & 31))) & 1) {
                    for (size_t t = p.ends[f.first + f.rank + c]; t < p.ends[f.first + f.rank + c + 1]; ++t) {
                        out ^= uint64_t{1} << p.terms[t].column;
                    }
                }
            }
            return out;
        }
    }
    std::fill_n(sums.data(), f.gens, uint64_t{0});
    if (kind == kFixed) {
        add_row(p, f.first, 1, sums.data());
    } else if (kind == kLine) {
        add_row(p, f.first, 1 + high_word(at[0], p.q - 1), sums.data());
    } else if (kind == kSpan && values == 0) {
        for (int64_t r = 0; r < f.rank; ++r) {
            if ((pick >> r) & 1) {
                add_row(p, f.first + r, 1, sums.data());
            }
        }
    }
    const auto spread = [&](const uint64_t* words, size_t first, int64_t n) {
        uint64_t x = 0;
        for (int64_t r = 0; r < n; ++r) {
            if (r % p.per_word == 0) {
                x = words[kLanes * (r / p.per_word)];
            }
            const uint64_t a = high_word(x, p.q);
            x *= p.q;
            if (a) {
                add_row(p, first + r, a, sums.data());
            }
        }
    };
    if (kind == kSpan && values) {
        spread(at, f.first, f.rank);
    }
    if (f.free) {
        spread(mark, f.first + f.rank, f.free);
    }
    if (f.packed) {
        uint64_t out = 0;
        for (int64_t g = 0; g < f.gens; ++g) {
            out |= sums[g] << (p.width * g);
        }
        return out;
    }
    const uint64_t place = space.wide.size();
    space.wide.insert(space.wide.end(), sums.begin(), sums.begin() + f.gens);
    return place;
}

// The records of tile `tile` for its shots lo .. hi - 1. False if a count needs its table.
template <class V, bool kQubits>
SDIM_PR_INLINE bool draw_records(const Plan& p, int64_t tile, uint64_t lo, uint64_t hi, uint64_t* words, uint64_t* marks,
                                 std::vector<uint64_t>& sums, Space& space) {
    space.records.clear();
    space.wide.clear();
    space.draws.clear();
    // Keep the same alignment as draw_tiles on GCC's ASan fake stack.
#if defined(__SANITIZE_ADDRESS__)
    const auto states = std::make_unique<State[]>(2);
    const std::unique_ptr<Round> group(new Round);
    State& st = states[0];
    State& mark_state = states[1];
    Round& at = *group;
#else
    State st{}, mark_state{};     // V::fill reads all lanes, also those that are not seeded
    Round at;
#endif
    const int64_t pairs = p.events.n + p.zeros.n;
    const uint64_t size = hi - lo;
    for (int64_t b = 0; b < pairs; ++b) {
        const bool zero = b >= p.events.n;
        const Blocks& from = zero ? p.zeros : p.events;
        const int64_t k = zero ? b - p.events.n : b;
        const int64_t* f = from.fields + k * kBlockFields;
        const uint64_t mark_first =
            (uint64_t{7} << 61) + 32 * (static_cast<uint64_t>(tile) * static_cast<uint64_t>(pairs) + static_cast<uint64_t>(b));
        const uint64_t first = zero ? mark_first
                                    : ((4 + p.stream) << 61) + 32 * (static_cast<uint64_t>(tile) *
                                                                         static_cast<uint64_t>(p.events.n) +
                                                                     static_cast<uint64_t>(b));
        seed_lanes(st, p.start, p.gamma, first, 0, 1);
        const int64_t n = count_of(from, k, step_lane(st, 0), p.shots);
        if (n < 0) {
            return false;
        }
        if (n == 0) {
            continue;
        }
        const int lanes = static_cast<int>(std::min<int64_t>(n, kLanes));
        seed_lanes(st, p.start, p.gamma, first, 1, lanes);
        for (int lane = 1; lane < lanes; ++lane) {
            step_lane(st, lane);
        }
        const int64_t more = zero ? 0 : p.steps[b];
        if (more) {
            seed_lanes(mark_state, p.start, p.gamma, mark_first, 0, lanes);
        }
        const int64_t kind = zero ? -1 : f[kKind];
        const int32_t* origin = (zero ? p.zero_origin : p.origin) + f[kFirst];
        const int64_t values = f[kValues];
        Where w;
        w.all_stay = f[kCell] < 0;
        w.cells = from.cells + (w.all_stay ? 0 : f[kCell]);
        w.many = static_cast<uint64_t>(f[kMany]) & 0xFFFFFFFFu;
        w.in_table = static_cast<uint64_t>(f[kMany]) >> 32;
        w.table = w.cells + w.many + (w.many & 1);
        w.base = 0;
        w.stride = 1;       // so that the row of an event is its shot
        w.shot_mask = static_cast<uint64_t>(p.shots - 1);
        // A bit above the coefficients, so that an event whose coefficients are all 0 differs from one that is dropped.
        // A fixed row is always taken.
        w.always = kind == kFixed ? 17 : 16;
        w.batch = kLanes * (1 + values);
        w.group = kLanes + kBatches * w.batch;
        for (int64_t done = 0; done < n; done += kEvents) {
            const int now = static_cast<int>(std::min<int64_t>(n - done, kEvents));
            V::fill(st, words, (now + kBatches * kLanes - 1) / (kBatches * kLanes) * w.group / kLanes, lanes);
            if (more) {
                V::fill(mark_state, marks, (now + kLanes - 1) / kLanes * more, lanes);
            }
            if (f[kEvery]) {
                for (int i = 0; i < now; ++i) {
                    at.source[i] = 0;
                    at.base[i] = static_cast<uint64_t>(done + i);
                    at.pick[i] = ((words[(i >> 5) * w.group + (i & 7)] >> (16 * ((i >> 3) & 3) + kCoefficientBit)) & 15) | 16;
                }
            } else {
                V::locate(w, words, now, at);
            }
            const size_t before = space.records.size();
            space.records.resize(before + static_cast<size_t>(now));
            Record* to = space.records.data() + before;
            for (int i = 0; i < now; ++i) {
                const uint64_t shot = at.base[i];
                if (shot - lo >= size || !at.pick[i]) {
                    continue;
                }
                const uint32_t s = at.source[i];
                const auto m = static_cast<uint32_t>(origin[s]);
                const uint64_t* value = w.values(words, i);
                const uint64_t* mark = zero ? value : marks + kLanes * (i >> 3) * more + (i & 7);
                to->key = shot << 32 | m;
                const int32_t form = p.form[m];
                if (form >= 0) {
                    to->numbers = numbers_of<kQubits>(p, p.forms[form], kind, values, at.pick[i], value, mark, sums, space);
                } else {
                    TableDraw draw{What::zero, 0, (zero ? values : more) ? *mark : 0};
                    if (kind == kOnce) {
                        const int64_t* c = p.choices + 4 * p.choice[f[kFirst] + s];
                        draw.what = What::choice;
                        draw.effect = 1 + static_cast<uint32_t>(
                                              choose(p.choice_cells + 2 * c[kChoiceCell], c[kChoiceBits], *value));
                    } else if (!zero) {
                        draw.what = What::element;
                        draw.effect = static_cast<uint32_t>(p.element[f[kFirst] + s]);
                    }
                    to->numbers = space.draws.size();
                    space.draws.push_back(draw);
                }
                ++to;
            }
            space.records.resize(static_cast<size_t>(to - space.records.data()));
        }
    }
    return true;
}

// Sorts the records by key, equal keys in their order: digits of the mechanism, then the shot.
void sort_records(Space& space, int64_t mechanisms) {
    const size_t n = space.records.size();
    if (n < 2) {
        return;
    }
    int bits = 1;
    while ((mechanisms - 1) >> bits) {
        ++bits;
    }
    const int passes = (bits + 9) / 10, digit = (bits + passes - 1) / passes;
    space.other.resize(n);
    std::vector<uint32_t> ends(size_t{1} << std::max(digit, 10));
    for (int pass = 0; pass <= passes; ++pass) {
        const int shift = pass == passes ? 32 : pass * digit;
        // A shot is below 1024.
        const uint64_t mask = pass == passes ? 1023 : (uint64_t{1} << digit) - 1;
        std::fill(ends.begin(), ends.end(), 0u);
        for (const Record& r : space.records) {
            ++ends[(r.key >> shift) & mask];
        }
        uint32_t sum = 0;
        for (uint32_t& e : ends) {
            const uint32_t here = e;
            e = sum;
            sum += here;
        }
        Record* other = space.other.data();
        for (const Record& r : space.records) {
            other[ends[(r.key >> shift) & mask]++] = r;
        }
        space.records.swap(space.other);
    }
}

// Appends the lists of the sorted records. fired[s] gets the number of mechanisms of shot s.
void write_lists(const Plan& p, const Space& space, int64_t* fired, Part& out) {
    const size_t n = space.records.size();
    const Record* r = space.records.data();
    const uint64_t mask = (uint64_t{1} << p.width) - 1;
    size_t i = 0;
    while (i < n) {
        const uint64_t key = r[i].key;
        size_t end = i + 1;
        while (end < n && r[end].key == key) {
            ++end;
        }
        const auto m = static_cast<uint32_t>(key);
        const int32_t form = p.form[m];
        if (form >= 0) {
            const Form& f = p.forms[form];
            const size_t at = out.numbers.size();
            out.numbers.resize(at + static_cast<size_t>(f.gens));
            uint32_t* to = out.numbers.data() + at;
            if (f.packed) {
                uint64_t x = r[i].numbers;
                if (p.q == 2) {
                    for (size_t k = i + 1; k < end; ++k) {
                        x ^= r[k].numbers;
                    }
                } else {
                    for (size_t k = i + 1; k < end; ++k) {
                        uint64_t sum = 0;
                        for (int64_t g = 0; g < f.gens; ++g) {
                            uint64_t a = ((x >> (p.width * g)) & mask) + ((r[k].numbers >> (p.width * g)) & mask);
                            a -= a >= p.q ? p.q : 0;
                            sum |= a << (p.width * g);
                        }
                        x = sum;
                    }
                }
                for (int64_t g = 0; g < f.gens; ++g) {
                    to[g] = static_cast<uint32_t>((x >> (p.width * g)) & mask);
                }
            } else {
                std::copy_n(space.wide.data() + r[i].numbers, f.gens, to);
                for (size_t k = i + 1; k < end; ++k) {
                    const uint32_t* more = space.wide.data() + r[k].numbers;
                    for (int64_t g = 0; g < f.gens; ++g) {
                        const uint64_t a = uint64_t{to[g]} + more[g];
                        to[g] = static_cast<uint32_t>(a >= p.q ? a - p.q : a);
                    }
                }
            }
        } else {
            size_t k = i;
            const TableDraw* draw = &space.draws[r[i].numbers];
            uint32_t effect = 0;
            if (draw->what == What::choice) {
                effect = draw->effect;      // of the first event
            } else if (draw->what == What::element) {
                while (k < end && space.draws[r[k].numbers].what == What::element) {
                    effect ^= space.draws[r[k++].numbers].effect;
                }
                if (effect) {
                    ++effect;
                } else if (k == end) {
                    i = end;
                    continue;
                } else {
                    draw = &space.draws[r[k].numbers];
                }
            }
            const int64_t* e = p.effects + 3 * (p.effect_ptr[-1 - static_cast<int64_t>(form)] + effect);
            const uint64_t pick = e[0] ? choose(p.effect_cells + 2 * e[1], e[0], draw->word) : 0;
            out.numbers.push_back(static_cast<uint32_t>(p.effect_rows[e[2] + static_cast<int64_t>(pick)]));
        }
        out.index.push_back(m);
        ++fired[key >> 32];
        i = end;
    }
}

template <class V, bool kQubits>
SDIM_PR_INLINE bool draw_part(const Plan& p, int64_t lo, int64_t hi, int64_t* fired, Part& out) {
    int64_t longest = 1;
    for (const Blocks* at : {&p.events, &p.zeros}) {
        for (int64_t b = 0; b < at->n; ++b) {
            longest = std::max(longest, at->fields[b * kBlockFields + kValues]);
        }
    }
    int64_t marks = 1;
    for (int64_t b = 0; b < p.events.n; ++b) {
        marks = std::max(marks, p.steps[b]);
    }
    const auto round_words = static_cast<size_t>(kLanes * kGroups * (1 + kBatches * (1 + longest)));
    const auto mark_words = static_cast<size_t>(kEvents * marks);
    std::vector<uint64_t> room(round_words + mark_words + 16), sums(static_cast<size_t>(p.most));
    uint64_t* words = room.data() + ((64 - reinterpret_cast<uintptr_t>(room.data()) % 64) % 64) / 8;
    Space space;
    for (int64_t tile = lo / p.shots; tile * p.shots < hi; ++tile) {
        const int64_t first = tile * p.shots;
        if (!draw_records<V, kQubits>(p, tile, static_cast<uint64_t>(std::max<int64_t>(lo - first, 0)),
                                      static_cast<uint64_t>(std::min(hi - first, p.shots)), words, words + round_words,
                                      sums, space)) {
            return false;
        }
        sort_records(space, p.mechanisms);
        write_lists(p, space, fired + (first - lo), out);
    }
    return true;
}

bool draw_plain(const Plan& p, int64_t lo, int64_t hi, int64_t* fired, Part& out) {
    return p.q == 2 ? draw_part<Scalar, true>(p, lo, hi, fired, out) : draw_part<Scalar, false>(p, lo, hi, fired, out);
}

#if defined(SDIM_PR_X86)
SDIM_PR_TARGET("avx2") bool draw_avx2(const Plan& p, int64_t lo, int64_t hi, int64_t* fired, Part& out) {
    return p.q == 2 ? draw_part<Avx2, true>(p, lo, hi, fired, out) : draw_part<Avx2, false>(p, lo, hi, fired, out);
}

SDIM_PR_TARGET(SDIM_PR_512) bool draw_avx512(const Plan& p, int64_t lo, int64_t hi, int64_t* fired, Part& out) {
    return p.q == 2 ? draw_part<Avx512, true>(p, lo, hi, fired, out) : draw_part<Avx512, false>(p, lo, hi, fired, out);
}
#elif defined(SDIM_PR_NEON)
bool draw_neon(const Plan& p, int64_t lo, int64_t hi, int64_t* fired, Part& out) {
    return p.q == 2 ? draw_part<Neon, true>(p, lo, hi, fired, out) : draw_part<Neon, false>(p, lo, hi, fired, out);
}
#endif

bool draw_with(const Plan& p, int64_t lo, int64_t hi, int64_t* fired, Part& out, Isa isa) {
#if defined(SDIM_PR_X86)
    if (isa == Isa::avx512) {
        return draw_avx512(p, lo, hi, fired, out);
    }
    if (isa == Isa::avx2) {
        return draw_avx2(p, lo, hi, fired, out);
    }
#elif defined(SDIM_PR_NEON)
    if (isa == Isa::neon) {
        return draw_neon(p, lo, hi, fired, out);
    }
#endif
    (void)isa;
    return draw_plain(p, lo, hi, fired, out);
}

// The arrays of a FiredPlan and of the EventPlan behind it.
class FiredRows {
public:
    FiredRows(uint64_t q, int64_t shots, int64_t per_word, Array<int64_t> steps, Array<int32_t> origin,
              Array<int32_t> element, Array<int32_t> form, Table<int64_t> forms, Array<uint32_t> matrix,
              Array<int64_t> effect_ptr, Table<int64_t> effects, Array<int64_t> effect_rows, Table<uint64_t> effect_cells,
              Table<int64_t> zeros, Array<int32_t> zero_origin, Table<uint64_t> zero_cells, Array<uint64_t> zero_counts,
              Array<int32_t> zero_guide)
        : steps_(steps), origin_(origin), element_(element), form_(form), effect_ptr_(effect_ptr), effects_(effects),
          effect_rows_(effect_rows), effect_cells_(effect_cells), zeros_(zeros), zero_origin_(zero_origin),
          zero_cells_(zero_cells), zero_counts_(zero_counts), zero_guide_(zero_guide) {
        if (q < 2 || q >= uint64_t{1} << 31 || per_word < 1 || shots < 1 || shots > 1024 || (shots & (shots - 1)) != 0) {
            throw std::invalid_argument("q must be from 2 to 2**31 - 1, and shots a power of two up to 1024");
        }
        if (forms.shape(1) != 4 || effects.shape(1) != 3 || zeros.shape(1) != kBlockFields || effect_cells.shape(1) != 2 ||
            zero_cells.shape(1) != 2 || zero_guide.shape(0) != zeros.shape(0) << kGuideBits) {
            throw std::invalid_argument("the arrays do not have the shapes of a plan");
        }
        int width = 1;
        while ((q - 1) >> width) {
            ++width;
        }
        ends_.push_back(0);
        for (size_t i = 0; i < forms.shape(0); ++i) {
            const int64_t* row = forms.data() + 4 * i;
            Form f;
            f.gens = row[0];
            f.rank = row[1];
            f.free = row[2];
            f.packed = f.gens * width <= 64;
            f.first = ends_.size() - 1;
            if (f.rank < 0 || f.free < 0 || f.rank + f.free != f.gens || row[3] < 0 ||
                static_cast<size_t>(row[3] + f.gens * f.gens) > matrix.shape(0)) {
                throw std::invalid_argument("a form does not fit the matrix");
            }
            for (int64_t r = 0; r < f.gens; ++r) {
                uint64_t bits = 0;
                for (int64_t c = 0; c < f.gens; ++c) {
                    if (const uint32_t v = matrix.data()[row[3] + r * f.gens + c]) {
                        terms_.push_back({static_cast<uint32_t>(c), v});
                        bits |= f.packed ? uint64_t{1} << c : 0;
                    }
                }
                ends_.push_back(terms_.size());
                if (q == 2 && f.packed && r < f.rank && f.rank <= 4) {
                    for (unsigned x = 0; x < 16; ++x) {
                        f.sums[x] ^= (x >> r) & 1 ? bits : 0;
                    }
                }
            }
            forms_.push_back(f);
            plan_.most = std::max(plan_.most, f.gens);
        }
        plan_.shots = shots;
        plan_.per_word = per_word;
        plan_.mechanisms = static_cast<int64_t>(form.shape(0));
        plan_.q = q;
        plan_.width = width;
        plan_.steps = steps_.data();
        plan_.origin = origin_.data();
        plan_.element = element_.data();
        plan_.zero_origin = zero_origin_.data();
        plan_.form = form_.data();
        plan_.effect_ptr = effect_ptr_.data();
        plan_.effects = effects_.data();
        plan_.effect_rows = effect_rows_.data();
        plan_.effect_cells = effect_cells_.data();
        plan_.forms = forms_.data();
        plan_.ends = ends_.data();
        plan_.terms = terms_.data();
        plan_.zeros = {zeros_.data(), static_cast<int64_t>(zeros_.shape(0)), zero_cells_.data(), zero_counts_.data(),
                       zero_guide_.data(), nullptr, true};
    }

    // The lists of shots first .. first + n - 1 of a stream, with n the length of `fired`, which gets the number of
    // mechanisms of each shot. blocks, cells, counts, guide, mean, choice and choices are arrays of the EventPlan. None if
    // the guide is empty and a number of events needs its count table.
    std::unique_ptr<Part> draw(Table<int64_t> blocks, Table<uint64_t> cells, Array<uint64_t> counts, Array<int32_t> guide,
                               Table<uint64_t> mean, Array<int64_t> choice, Table<int64_t> choices, uint64_t start,
                               uint64_t gamma, uint64_t stream, int64_t first, Out<int64_t> fired,
                               const std::string& isa_text) const {
        const Isa isa = checked_isa(isa_text);
        const size_t nb = blocks.shape(0);
        if (blocks.shape(1) != kBlockFields || steps_.shape(0) != nb || mean.shape(0) != nb || mean.shape(1) != 3 ||
            (guide.shape(0) != 0 && guide.shape(0) != nb << kGuideBits) || first < 0) {
            throw std::invalid_argument("the arrays are not those of the plan");
        }
        Plan p = plan_;
        p.events = {blocks.data(), static_cast<int64_t>(nb), cells.data(), counts.data(), guide.data(), mean.data(),
                    guide.shape(0) != 0};
        p.choice = choice.data();
        p.choices = choices.data();
        p.choice_cells = cells.data();
        p.start = start;
        p.gamma = gamma;
        p.stream = stream;
        auto out = std::make_unique<Part>();
        const auto n = static_cast<int64_t>(fired.shape(0));
        int64_t* to = fired.data();
        bool done;
        {
            nb::gil_scoped_release release;
            std::fill_n(to, n, int64_t{0});
            done = draw_with(p, first, first + n, to, *out, isa);
        }
        return done ? std::move(out) : nullptr;
    }

    // Writes a part as int64: its mechanisms, where the numbers of each end, counted from `before`, and the numbers.
    void write(const Part& part, Out<int64_t> index, Out<int64_t> ends, Out<int64_t> numbers, int64_t before) const {
        const size_t n = part.index.size();
        if (index.shape(0) != n || ends.shape(0) != n || numbers.shape(0) != part.numbers.size()) {
            throw std::invalid_argument("the arrays do not have the size of the part");
        }
        int64_t *to = index.data(), *end = ends.data(), *number = numbers.data();
        nb::gil_scoped_release release;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t m = part.index[i];
            const int32_t form = plan_.form[m];
            before += form < 0 ? 1 : forms_[static_cast<size_t>(form)].gens;
            to[i] = m;
            end[i] = before;
        }
        std::copy(part.numbers.begin(), part.numbers.end(), number);
    }

private:
    Array<int64_t> steps_;
    Array<int32_t> origin_, element_, form_;
    Array<int64_t> effect_ptr_;
    Table<int64_t> effects_;
    Array<int64_t> effect_rows_;
    Table<uint64_t> effect_cells_;
    Table<int64_t> zeros_;
    Array<int32_t> zero_origin_;
    Table<uint64_t> zero_cells_;
    Array<uint64_t> zero_counts_;
    Array<int32_t> zero_guide_;
    std::vector<Form> forms_;
    std::vector<size_t> ends_;
    std::vector<Term> terms_;
    Plan plan_{};
};

}  // namespace

void bind_poisson_fired(nb::module_& m) {
    nb::class_<Part>(m, "FiredPart")
        .def_prop_ro("sizes", [](const Part& p) { return nb::make_tuple(p.index.size(), p.numbers.size()); });
    nb::class_<FiredRows>(m, "FiredRows")
        .def(nb::init<uint64_t, int64_t, int64_t, Array<int64_t>, Array<int32_t>, Array<int32_t>, Array<int32_t>,
                      Table<int64_t>, Array<uint32_t>, Array<int64_t>, Table<int64_t>, Array<int64_t>, Table<uint64_t>,
                      Table<int64_t>, Array<int32_t>, Table<uint64_t>, Array<uint64_t>, Array<int32_t>>())
        .def("draw", &FiredRows::draw)
        .def("write", &FiredRows::write);
}

}  // namespace sdim_native
