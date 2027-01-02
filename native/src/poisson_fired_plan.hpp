// The plan of the lists of fired mechanisms (sdim._poisson_fired.build_fired_plan) for a model of a prime dimension whose
// tables, if it has any, are arrays. Every array has the bytes of the Python builder. poisson_build.cpp includes this file once, after its
// Model and plan_arrays, which give the ranks, the order of the sources and the blocks.
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

namespace sdim_native {
namespace {

// The forms of mechanisms (FiredPlan.forms and FiredPlan.matrix), each once, in the order in which they are found.
class FormsOf {
public:
    std::vector<int64_t> forms;
    std::vector<uint32_t> matrix;

    explicit FormsOf(uint64_t q) : q_(q), slots_(256, -1) {}

    // The form of n generators of which none depends on others, at q = 2.
    int32_t independent(size_t n) {
        if (n >= same_.size()) {
            same_.resize(n + 1, -1);
        }
        if (same_[n] < 0) {
            std::vector<uint32_t> made(n * n, 0);
            for (size_t i = 0; i < n; ++i) {
                made[i * n + i] = 1;
            }
            same_[n] = number(n, n, std::move(made));
        }
        return same_[n];
    }

    // Room for the coordinates of n generators in w columns, row by row, for `find`.
    uint32_t* room(size_t n, size_t w) {
        key_.assign(2 + n * w, 0);
        key_[0] = static_cast<uint32_t>(n);
        key_[1] = static_cast<uint32_t>(w);
        return key_.data() + 2;
    }

    // The form of the generators in `room`. At q > 2 the columns are the rows of the source.
    int32_t find() {
        uint64_t h = 0;
        for (const uint32_t x : key_) {
            h = (h ^ x) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        size_t at = h & (slots_.size() - 1);
        for (; slots_[at] >= 0; at = (at + 1) & (slots_.size() - 1)) {
            const Known& k = known_[static_cast<size_t>(slots_[at])];
            if (k.hash == h && k.key == key_) {
                return k.form;
            }
        }
        const int32_t form = solve();
        if (key_.size() > 4096) {
            return form;    // too large to keep
        }
        slots_[at] = static_cast<int32_t>(known_.size());
        known_.push_back({h, form, key_});
        if (2 * known_.size() > slots_.size()) {
            slots_.assign(4 * slots_.size(), -1);
            for (size_t i = 0; i < known_.size(); ++i) {
                size_t to = known_[i].hash & (slots_.size() - 1);
                while (slots_[to] >= 0) {
                    to = (to + 1) & (slots_.size() - 1);
                }
                slots_[to] = static_cast<int32_t>(i);
            }
        }
        return form;
    }

private:
    struct Known {
        uint64_t hash;
        int32_t form;
        std::vector<uint32_t> key;
    };

    int32_t number(size_t n, size_t rank, std::vector<uint32_t>&& made) {
        const auto [at, fresh] = numbers_.try_emplace({n, rank, std::move(made)}, static_cast<int32_t>(numbers_.size()));
        if (fresh) {
            const std::vector<uint32_t>& rows = std::get<2>(at->first);
            for (const size_t x : {n, rank, n - rank, matrix.size()}) {
                forms.push_back(static_cast<int64_t>(x));
            }
            matrix.insert(matrix.end(), rows.begin(), rows.end());
        }
        return at->second;
    }

    // As `_solutions` of sdim._poisson_fired. Row p of `left` is reduced to column p, and `made` says how to make it.
    int32_t solve() {
        const size_t n = key_[0], w = key_[1];
        const uint32_t* coordinates = key_.data() + 2;
        std::vector<uint64_t> left(w * w), made(w * n), row(w), how(n);
        std::vector<uint8_t> have(w, 0);
        std::vector<uint32_t> basic, free, out;
        const auto add = [&](uint64_t* to, const uint64_t* from, uint64_t a, size_t size) {
            for (size_t i = 0; i < size; ++i) {
                to[i] = (to[i] + a * from[i]) % q_;
            }
        };
        for (size_t g = 0; g < n; ++g) {
            std::copy_n(coordinates + g * w, w, row.begin());
            std::fill(how.begin(), how.end(), 0);
            how[g] = 1;
            for (size_t p = 0; p < w; ++p) {
                if (have[p] && row[p]) {
                    const uint64_t a = q_ - row[p];
                    add(row.data(), left.data() + p * w, a, w);
                    add(how.data(), made.data() + p * n, a, n);
                }
            }
            const auto pivot = static_cast<size_t>(
                std::find_if(row.begin(), row.end(), [](uint64_t x) { return x != 0; }) - row.begin());
            if (pivot == w) {
                free.insert(free.end(), how.begin(), how.end());
                continue;
            }
            const uint64_t scale = inverse_mod(row[pivot], q_);
            for (size_t i = 0; i < w; ++i) {
                left[pivot * w + i] = row[i] * scale % q_;
            }
            for (size_t i = 0; i < n; ++i) {
                made[pivot * n + i] = how[i] * scale % q_;
            }
            have[pivot] = 1;
            for (size_t p = 0; p < w; ++p) {
                if (p != pivot && have[p] && left[p * w + pivot]) {
                    const uint64_t a = q_ - left[p * w + pivot];
                    add(left.data() + p * w, left.data() + pivot * w, a, w);
                    add(made.data() + p * n, made.data() + pivot * n, a, n);
                }
            }
            basic.push_back(static_cast<uint32_t>(g));
        }
        if (q_ == 2) {
            // The rows of the source are its first independent generators.
            out.assign(basic.size() * n, 0);
            for (size_t i = 0; i < basic.size(); ++i) {
                out[i * n + basic[i]] = 1;
            }
        } else {
            out.assign(made.begin(), made.end());
        }
        out.insert(out.end(), free.begin(), free.end());
        return number(n, basic.size(), std::move(out));
    }

    uint64_t q_;
    std::vector<int32_t> same_, slots_;
    std::vector<uint32_t> key_;
    std::vector<Known> known_;
    std::map<std::tuple<size_t, size_t, std::vector<uint32_t>>, int32_t> numbers_;
};

// Puts the coordinates of the r generators of a mechanism of lower rank at q = 2 into `forms`: one column for each set of
// generators that share a target. No other property of the targets matters for how the generators depend on each other.
template <class T>
void read_sets(size_t r, const T* offset, const T* target, const T* value, FormsOf& forms) {
    std::vector<std::pair<T, uint32_t>> odd;
    for (size_t g = 0; g < r; ++g) {
        for (T e = offset[g]; e < offset[g + 1]; ++e) {
            if (value[e] & 1) {
                odd.emplace_back(target[e], static_cast<uint32_t>(g));
            }
        }
    }
    std::sort(odd.begin(), odd.end());
    std::vector<std::vector<uint32_t>> sets;
    for (size_t i = 0; i < odd.size(); ++i) {
        if (i == 0 || odd[i].first != odd[i - 1].first) {
            sets.emplace_back();
        }
        sets.back().push_back(odd[i].second);
    }
    std::sort(sets.begin(), sets.end());
    sets.erase(std::unique(sets.begin(), sets.end()), sets.end());
    uint32_t* to = forms.room(r, sets.size());
    for (size_t c = 0; c < sets.size(); ++c) {
        for (const uint32_t g : sets[c]) {
            to[g * sets.size() + c] = 1;
        }
    }
}

// The same for up to kFieldRows generators, without a sort. `mask` has a zero for each target and keeps it.
template <class T>
void read_masks(size_t r, const T* offset, const T* target, const T* value, std::vector<uint8_t>& mask, FormsOf& forms) {
    for (size_t g = 0; g < r; ++g) {
        for (T e = offset[g]; e < offset[g + 1]; ++e) {
            mask[static_cast<size_t>(target[e])] ^= static_cast<uint8_t>((value[e] & 1) << g);
        }
    }
    uint32_t sets = 0;
    for (T e = offset[0]; e < offset[r]; ++e) {
        sets |= uint32_t{1} << std::exchange(mask[static_cast<size_t>(target[e])], uint8_t{0});
    }
    sets &= ~uint32_t{1};
    const auto w = static_cast<size_t>(std::popcount(sets));
    uint32_t* to = forms.room(r, w);
    for (size_t c = 0; c < w; ++c, sets &= sets - 1) {
        for (size_t g = 0; g < r; ++g) {
            to[g * w + c] = static_cast<uint32_t>(std::countr_zero(sets)) >> g & 1u;
        }
    }
}

// The model of `parts` is read, from these arrays. None for one that the Python builder takes.
template <class T>
nb::object fired_plan_of(PlanParts& parts, const EventRules& rules, size_t n, const double* probability, const T* first,
                         const T* offset, const T* target, const T* value, const TableArrays* tables = nullptr) {
    Model& model = parts.model;
    const auto q = static_cast<uint64_t>(rules.q);
    const auto values_steps = [&](size_t free) {
        return static_cast<int32_t>(value_words(static_cast<int64_t>(free), rules.per_word));
    };
    FormsOf forms(q);
    RawArray<int32_t> form(n);
    RawArray<int64_t> numbers(n);
    std::vector<int32_t> steps(n);
    std::vector<uint8_t> mask(q == 2 ? static_cast<size_t>(rules.width) : 0, 0);
    // The zero events as sources of their own. Their value steps are the rank, so that these tell the blocks apart.
    PlanParts zero(2, 1, nb::handle(), nb::handle());
    std::vector<Three>& zero_rates = zero.model.table_rates;
    std::vector<int32_t> zero_rate(2 * model.probabilities.value.size(), -1);
    size_t next = 0;        // the source of the next mechanism with an effect
    size_t tabled = 0;      // the next of model.recipes
    TableEffects effects;
    std::map<std::vector<uint64_t>, int32_t> effect_of;     // the number of what effects has for a key of Model::Recipe
    for (size_t i = 0; i < n; ++i) {
        look_at_signals(i, size_t{1} << 12);
        const T* row = offset + first[i];
        const auto r = static_cast<size_t>(first[i + 1] - first[i]);
        if (tables && tables->table[i] >= 0) {
            const Model::Recipe* recipe = model.recipes[tabled++];
            const std::vector<uint64_t> empty{static_cast<uint64_t>(tables->table[i]), r, 0};
            const std::vector<uint64_t>& key = recipe ? recipe->first : empty;
            const auto [known, fresh] = effect_of.try_emplace(key, static_cast<int32_t>(effect_of.size()));
            if (fresh && !effects.add(*tables, key[0], r, key[2], key.data() + 3, q)) {
                return nb::none();
            }
            for (size_t left = recipe ? recipe->second.size() : 0; left > 0; --left) {
                model.sources[next++].origin = static_cast<int32_t>(i);
            }
            const TableEffects::Zero& of = effects.zero[static_cast<size_t>(known->second)];
            form[i] = -1 - known->second;
            numbers[i] = 1;
            steps[i] = of.steps;
            if (row[r] == row[0] || !(of.every || of.rate.w[0] | of.rate.w[1] | of.rate.w[2])) {
                continue;
            }
            Source made{0, 1, 0, 0, of.zero_steps};
            made.listed = made.tabled = true;
            made.kind = kSpan;      // so that these blocks come after those without a table
            made.every = of.every;
            made.origin = static_cast<int32_t>(i);
            if (!of.every) {
                made.rate = static_cast<int32_t>(zero_rates.size());
                zero_rates.push_back(of.rate);
            }
            zero.model.sources.push_back(made);
            continue;
        }
        bool effect = false;
        for (T e = row[0]; e < row[r] && !effect; ++e) {
            effect = value[e] % static_cast<int64_t>(q) != 0;
        }
        size_t rank = 0;
        const Source* source = nullptr;
        if (effect) {
            if (next == model.sources.size()) {
                return nb::none();
            }
            model.sources[next].origin = static_cast<int32_t>(i);
            source = &model.sources[next++];
            rank = static_cast<size_t>(source->rank);
        }
        numbers[i] = static_cast<int64_t>(r);
        steps[i] = values_steps(r - rank);
        if (q == 2 && rank == r) {
            form[i] = forms.independent(r);
        } else {
            if (q != 2) {
                // The value of a generator at the first target of a row is its coefficient of the row.
                uint32_t* to = forms.room(r, rank);
                for (size_t p = 0; p < rank; ++p) {
                    const int64_t at = p ? model.row_end.p[static_cast<size_t>(source->row) + p - 1] : source->entry;
                    const auto lead = static_cast<T>(static_cast<uint32_t>(model.terms.p[static_cast<size_t>(at)]));
                    for (size_t g = 0; g < r; ++g) {
                        for (T e = row[g]; e < row[g + 1]; ++e) {
                            if (target[e] == lead) {
                                const int64_t v = value[e] % static_cast<int64_t>(q);
                                to[g * rank + p] = static_cast<uint32_t>(v < 0 ? v + static_cast<int64_t>(q) : v);
                            }
                        }
                    }
                }
            } else if (r <= static_cast<size_t>(kFieldRows)) {
                read_masks(r, row, target, value, mask, forms);
            } else {
                read_sets(r, row, target, value, forms);
            }
            form[i] = forms.find();
        }
        const double p = probability[i];
        if (rank > 1 || row[r] == row[0] || !(p > 0.0) || (p == 1.0 && rank == 1)) {
            continue;
        }
        Source made{0, 1, 0, 0, steps[i]};
        made.listed = made.tabled = true;
        made.kind = kFixed;
        made.every = p == 1.0;
        made.origin = static_cast<int32_t>(i);
        if (!made.every) {
            int32_t& known = zero_rate[2 * static_cast<size_t>(model.probabilities.index(p)) + rank];
            if (known < 0) {
                Three rate;
                if (!exact_rate(p, rate, rules.doubt)) {
                    const nb::object words = rules.rates(p, rules.q);
                    for (int j = 0; j < 3; ++j) {
                        rate.w[j] = nb::cast<uint64_t>(words[j + 1]);
                    }
                }
                if (rank == 1) {
                    const Wide share = quotient(widened(rate), Wide(q));
                    std::copy_n(share.w, 3, rate.w);
                }
                known = static_cast<int32_t>(zero_rates.size());
                zero_rates.push_back(rate);
            }
            const Three& rate = zero_rates[static_cast<size_t>(known)];
            if ((rate.w[0] | rate.w[1] | rate.w[2]) == 0) {
                continue;
            }
            made.rate = known;
        }
        zero.model.sources.push_back(made);
    }
    EventArrays events, zeros;
    EventRules zero_rules = rules;
    zero_rules.q = 2;
    if (next != model.sources.size() || !plan_arrays(parts, rules, false, events) ||
        !plan_arrays(zero, zero_rules, false, zeros)) {
        return nb::none();
    }

    const auto origins = [](const PlanParts& of) {
        RawArray<int32_t> out(of.order.size());
        for (size_t i = 0; i < of.order.size(); ++i) {
            out[i] = of.model.sources[static_cast<size_t>(of.order[i])].origin;
        }
        return out;
    };
    RawArray<int32_t> origin = origins(parts), zero_origin = origins(zero);
    std::vector<int64_t> marks(parts.blocks(), 0);
    for (size_t b = 0; b < marks.size(); ++b) {
        for (int64_t i = parts.first[b]; i < parts.first[b + 1]; ++i) {
            marks[b] = std::max<int64_t>(marks[b], steps[static_cast<size_t>(origin[static_cast<size_t>(i)])]);
        }
    }
    const size_t many = parts.order.size(), zero_many = zero.order.size(), zero_blocks = zero.blocks();
    std::vector<int64_t> blocks(zero_blocks * kBlockFields, 0);
    for (size_t b = 0; b < zero_blocks; ++b) {
        zero.write_cells(b);
        const int64_t* f = zeros.blocks.data() + b * kBlockFields;
        int64_t* to = blocks.data() + b * kBlockFields;
        for (const int k : {kEvery, kFirst, kMany, kCell}) {
            to[k] = f[k];
        }
        to[kValues] = f[kRank];
    }
    make_counts(blocks.data(), zero_blocks, zeros.mean.get(), rules.shots, rules.slow_counts, zeros.counts, zeros.guide);
    const size_t n_forms = forms.forms.size() / 4;
    nb::tuple plan = nb::make_tuple(
        numpy_array<int64_t>(std::move(marks)), numpy_array<int32_t>(std::move(origin), many),
        numpy_array<int32_t>(std::move(form), n), numpy_array<int64_t>(std::move(forms.forms), n_forms, 4),
        numpy_array<uint32_t>(std::move(forms.matrix)), numpy_array<int64_t>(std::move(blocks), zero_blocks, kBlockFields),
        numpy_array<int32_t>(std::move(zero_origin), zero_many),
        numpy_array<uint64_t>(raw(std::move(zeros.cells)), zeros.n_cells, 2), numpy_array<uint64_t>(std::move(zeros.counts)),
        numpy_array<int32_t>(std::move(zeros.guide)), numpy_array<int64_t>(std::move(numbers), n));
    if (!tables) {
        return plan;
    }
    RawArray<int32_t> element(many);
    for (size_t i = 0; i < many; ++i) {
        const Source& s = model.sources[static_cast<size_t>(parts.order[i])];
        element[i] = s.tabled ? s.element : s.kind == kFixed;
    }
    const size_t n_effects = effects.effects.size() / 3, n_cells = effects.cells.size() / 2;
    return plan + nb::make_tuple(numpy_array<int32_t>(std::move(element), many), numpy_array<int64_t>(std::move(effects.ptr)),
                                 numpy_array<int64_t>(std::move(effects.effects), n_effects, 3),
                                 numpy_array<int64_t>(std::move(effects.rows)),
                                 numpy_array<uint64_t>(std::move(effects.cells), n_cells, 2));
}

// `model` is the list of a model, the columns of its ModelStore, or a pair of the columns and the TableArrays of its TableStore.
// The arrays of a FiredPlan without those for tables, which come last for a TableStore, or None for a model that the Python
// builder takes.
nb::object fired_plan(nb::handle model, nb::handle mechanism_type, int64_t q, int64_t width, int64_t shots,
                      int64_t block_sources, uint64_t limit, int rate_span, int64_t class_cells, int64_t per_word,
                      nb::handle rates, nb::handle slow_counts) {
    if (!PyType_Check(mechanism_type.ptr()) || !can_plan(q, width) || q >= int64_t{1} << 31 || !names.ok() || shots < 1 ||
        block_sources < 1 || per_word < 1 || class_cells < 1 || rate_span < 0 || rate_span > 128) {
        return nb::none();
    }
    const EventRules rules{q, width, shots, block_sources, limit, rate_span, class_cells, per_word, rates, slow_counts};
    PlanParts parts(q, width, nb::handle(), nb::handle());
    if (PyList_CheckExact(model.ptr())) {
        ListCopy c;
        if (!copy_list(model.ptr(), reinterpret_cast<PyTypeObject*>(mechanism_type.ptr()), width, c) ||
            !parts.model.read(c)) {
            return nb::none();
        }
        return fired_plan_of(parts, rules, c.probability.size(), c.probability.data(), c.first.data(), c.offset.data(),
                             c.target.data(), c.value.data());
    }
    ModelColumnsView m;
    TableArrays arrays;
    const bool tabled = PyTuple_CheckExact(model.ptr()) && PyTuple_GET_SIZE(model.ptr()) == 2;
    if (!m.read(tabled ? PyTuple_GET_ITEM(model.ptr(), 0) : model.ptr()) ||
        (tabled && !arrays.read(PyTuple_GET_ITEM(model.ptr(), 1), m.n_mech))) {
        return nb::none();
    }
    const TableArrays* tables = tabled ? &arrays : nullptr;
    parts.model.keep_recipes = tabled;
    if (!parts.model.read(m.n_mech, m.probability, m.first, m.offset, m.target, m.coefficient, nullptr, {}, tables)) {
        return nb::none();
    }
    return fired_plan_of(parts, rules, m.n_mech, m.probability, m.first, m.offset, m.target, m.coefficient, tables);
}

}  // namespace
}  // namespace sdim_native
