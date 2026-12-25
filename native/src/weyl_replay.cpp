// The tableau of WeylTableau at the end of a shot whose records are known, with the columns that its methods in
// sdim/tableau/tableau_composite.py leave. A measurement with a fixed outcome changes nothing there, so only the random ones
// run. Those take O(n^3) for n qudits and gates O(n), whatever q < 2^31 is.
#include "core_engines.hpp"
#include "numpy_out.hpp"
#include "prime_power_frame.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace sdim_native {

using I32 = std::int32_t;
using I64 = std::int64_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

namespace {

U64 inverse_or_0(U64 k, U64 m) { return m == 1 ? 0 : inverse_mod(k % m, m); }

// Numbers mod the order of the Paulis, q or 2q. T is 32 bits where x + f y fits for x, y < order and f < q, and else 64 bits.
template <class T>
struct Order {
    static constexpr bool kSmall = std::is_same_v<T, U32>;
    U64 m;
    U32 low = static_cast<U32>((U64{1} << 32) / m);
    explicit Order(U64 order) : m(order) {}
    T operator()(U64 v) const { return static_cast<T>(v % m); }
    T reduce(T v) const {
        if constexpr (kSmall) {
            const T r = v - static_cast<T>(U64{v} * low >> 32) * static_cast<T>(m);     // below 2 m
            return std::min<T>(r, r - static_cast<T>(m));
        } else {
            return v % m;
        }
    }
    T add(T a, T b) const {
        const T s = a + b;
        return s >= m ? static_cast<T>(s - m) : s;
    }
    T minus(T a) const { return a ? static_cast<T>(m - a) : a; }
};

template <class T>
class Replay {
public:
    Replay(I64 n, U64 q) : n_(n), q_(q), even_(q % 2 == 0), order_(even_ ? 2 * q : q), width_(n) {
        rows_.assign(static_cast<std::size_t>(2 * n * (2 * n + 1)), 0);
        phases_.assign(static_cast<std::size_t>(2 * n + 1), 0);
        for (I64 i = 0; i < n; ++i) row(i)[i] = 1;
        factors_.resize(static_cast<std::size_t>(2 * n + 1));
        products_.resize(static_cast<std::size_t>(2 * n + 1));
        filled_.resize(static_cast<std::size_t>(2 * n + 1));
    }

    void run(const CoreRecords& records, const std::vector<CoreRun>& runs) {
        const auto& kinds = records.core->kinds();
        std::size_t record = 0, error = 0;
        I64 gates = 0;
        const auto measured = [&](I64 a, bool in_x) {
            const U64 m = static_cast<U64>(records.values.at(record));
            if (!records.deterministic.at(record++)) {
                if (in_x) hadamard(a, true);
                collapse(a, m);
                if (in_x) hadamard(a, false);
            }
            return m;
        };
        for (const CoreRun& run : runs) {
            const I32* const w = run.at;
            for (I64 k = 0; k < run.count; ++k) {
                const bool two = run.gate >= kCoreCnot && run.gate <= kCoreSwap;
                const I64 a = two ? w[2 * k] : w[k], b = two ? w[2 * k + 1] : 0;
                switch (run.gate) {
                    case 1: pauli(a, 1, 0); break;
                    case 2: pauli(a, q_ - 1, 0); break;
                    case 3: pauli(a, 0, 1); break;
                    case 4: pauli(a, 0, q_ - 1); break;
                    case 5: case 6: hadamard(a, run.gate == 6); break;
                    case 7: case 8: add(a, n_ + a, run.gate == 8); break;
                    case 9: case 10: cnot(a, b, run.gate == 10); break;
                    case 11: case 12:
                        add(a, n_ + b, run.gate == 12);
                        add(b, n_ + a, run.gate == 12);
                        break;
                    case kCoreSwap:
                        std::swap_ranges(row(a), row(a) + width_, row(b));
                        std::swap_ranges(row(n_ + a), row(n_ + a) + width_, row(n_ + b));
                        break;
                    case kCoreMul: {
                        const U64 f = kinds[static_cast<std::size_t>(run.kind)].factor % q_;
                        scale(a, inverse_or_0(f, order_.m));
                        scale(n_ + a, f);
                        break;
                    }
                    case kCoreM: case kCoreMX: measured(a, run.gate == kCoreMX); break;
                    case kMeasureReset: measured(a, false); [[fallthrough]];
                    case kCoreReset: pauli(a, (q_ - measured(a, false)) % q_, 0); break;
                    case kCoreN1:
                    case kCoreN2: {
                        // The errors of a run, by their places in it.
                        const int size = run.gate == kCoreN2 ? 2 : 1;
                        for (; error < records.errors.size() && records.errors[error].gate < gates + run.count; ++error) {
                            const auto& e = records.errors[error];
                            for (int i = 0; i < size; ++i) pauli(w[size * (e.gate - gates) + i], e.error.x[i] % q_, e.error.z[i] % q_);
                        }
                        gates += run.count;
                        k = run.count;
                        break;
                    }
                    default: throw std::logic_error("the tableau doesn't know this gate");
                }
            }
        }
        if (record != records.values.size() || error != records.errors.size()) throw std::logic_error("the shot has other records");
    }

    nanobind::object arrays() const {
        std::vector<I64> z, x, phases(phases_.begin(), phases_.begin() + width_);
        for (I64 r = 0; r < 2 * n_; ++r) {
            const T* const from = rows_.data() + r * stride();
            (r < n_ ? z : x).insert((r < n_ ? z : x).end(), from, from + width_);
        }
        const auto rows = static_cast<std::size_t>(n_), columns = static_cast<std::size_t>(width_);
        return nanobind::make_tuple(numpy_array<I64>(std::move(z), rows, columns), numpy_array<I64>(std::move(x), rows, columns),
                                    numpy_array<I64>(std::move(phases)));
    }

private:
    struct Pivot {
        U64 phase = 0;
        std::vector<T> at;      // z and x
    };

    I64 stride() const { return 2 * n_ + 1; }
    T* row(I64 r) { return rows_.data() + r * stride(); }

    void add(I64 to, I64 from, bool minus) {
        T* const d = row(to);
        const T* const s = row(from);
        const Order<T> order = order_;
        if (minus) for (I64 j = 0; j < width_; ++j) d[j] = order.add(d[j], order.minus(s[j]));
        else for (I64 j = 0; j < width_; ++j) d[j] = order.add(d[j], s[j]);
    }
    void hadamard(I64 a, bool inverse) {
        T* const z = row(a);
        T* const x = row(n_ + a);
        const Order<T> order = order_;
        for (I64 j = 0; j < width_; ++j) {
            const T old = z[j];
            z[j] = inverse ? order.minus(x[j]) : x[j];
            x[j] = inverse ? old : order.minus(old);
        }
    }
    void cnot(I64 a, I64 b, bool inverse) {
        add(a, b, !inverse);
        add(n_ + b, n_ + a, inverse);
    }
    void scale(I64 r, U64 k) {
        for (I64 j = 0; j < width_; ++j) row(r)[j] = order_(U64{row(r)[j]} * k);
    }
    // X^x Z^z
    void pauli(I64 a, U64 x, U64 z) {
        if (x) for (I64 j = 0; j < width_; ++j) phases_[j] = (phases_[j] + x * (row(a)[j] % q_)) % q_;
        if (z) for (I64 j = 0; j < width_; ++j) phases_[j] = (phases_[j] + (q_ - z) * (row(n_ + a)[j] % q_)) % q_;
    }

    void take(I64 slot, Pivot& out) const {
        out.phase = phases_[static_cast<std::size_t>(slot)];
        out.at.resize(static_cast<std::size_t>(2 * n_));
        for (I64 r = 0; r < 2 * n_; ++r) out.at[r] = rows_[static_cast<std::size_t>(r * stride() + slot)];
    }
    void put(I64 slot, const Pivot& from) {
        phases_[static_cast<std::size_t>(slot)] = from.phase;
        for (I64 r = 0; r < 2 * n_; ++r) row(r)[slot] = from.at[r];
    }

    // a^i b^j, for i and j mod the order.
    Pivot combine(const Pivot& a, U64 i, const Pivot& b, U64 j) const {
        Pivot out;
        out.phase = (i % q_ * a.phase % q_ + j % q_ * b.phase % q_) % q_;
        if (even_) {
            U64 product = 0;
            for (I64 r = 0; r < n_; ++r) {
                product = (product + U64{a.at[r]} * b.at[n_ + r] % order_.m) % order_.m;
                product = (product + U64{order_.minus(a.at[n_ + r])} * b.at[r] % order_.m) % order_.m;
            }
            if (product % q_) throw std::runtime_error("Stabilizer generators do not commute; the tableau is inconsistent.");
            out.phase = (out.phase + (q_ - i % q_ * (j % q_) % q_) * (product / 2 % q_)) % q_;
        }
        out.at.resize(a.at.size());
        for (std::size_t r = 0; r < a.at.size(); ++r) out.at[r] = order_(U64{a.at[r]} * i % order_.m + U64{b.at[r]} * j % order_.m);
        return out;
    }

    bool is_identity(const Pivot& a) const {
        return std::all_of(a.at.begin(), a.at.end(), [&](T v) { return v % q_ == 0; });
    }
    static void no_phase(U64 phase) {
        if (phase) throw std::runtime_error("The stabilizer group contains a nontrivial multiple of the identity.");
    }

    // WeylTableau._eliminate_row on the generators in the slots columns_, in this order. False if the row is 0.
    bool eliminate(I64 at, Pivot& pivot) {
        const T* const entries = row(at);
        const auto entry = [&](I64 slot) { return static_cast<U64>(entries[slot]) % q_; };
        U64 least = q_;
        std::size_t first = columns_.size();
        for (std::size_t i = 0; i < columns_.size(); ++i) {
            const U64 v = entry(columns_[i]);
            if (!v) continue;
            const U64 g = std::gcd(v, q_), all = std::gcd(least, g);
            if (all != least || first == columns_.size()) first = g == all ? i : columns_.size() + 1;
            else if (first == columns_.size() + 1 && g == all) first = i;
            least = all;
        }
        if (first == columns_.size()) return false;
        const bool merged = first > columns_.size();
        if (merged) {
            first = 0;
            while (!entry(columns_[first])) ++first;
            Pivot one, two;
            for (std::size_t i = first + 1; i < columns_.size(); ++i) {
                const U64 b = entry(columns_[i]);
                if (!b) continue;
                const U64 a = entry(columns_[first]);
                I64 g = static_cast<I64>(a), r = static_cast<I64>(b), x = 1, next_x = 0, y = 0, next_y = 1;
                while (r) {
                    const I64 k = g / r;
                    g = std::exchange(r, g - k * r);
                    x = std::exchange(next_x, x - k * next_x);
                    y = std::exchange(next_y, y - k * next_y);
                }
                const I64 m = static_cast<I64>(order_.m);
                const auto mod = [&](I64 v) { return static_cast<U64>((v % m + m) % m); };
                take(columns_[first], one);
                take(columns_[i], two);
                put(columns_[first], combine(one, mod(x), two, mod(y)));
                put(columns_[i], combine(one, mod(-(static_cast<I64>(b) / g)), two, mod(static_cast<I64>(a) / g)));
                if (std::gcd(static_cast<U64>(g), q_) == least) break;
            }
        }
        const I64 slot = columns_[first];
        take(slot, pivot);
        const U64 g = std::gcd(entry(slot), q_), part = q_ / g, inverse = inverse_or_0(entry(slot) / g, part);
        std::fill_n(factors_.begin(), width_, T{0});
        bool any = false;
        for (const I64 c : columns_) {
            const U64 v = entry(c);
            if (!v || c == slot) continue;
            factors_[c] = static_cast<T>((part - v / g % part) % part * inverse % part);
            any = true;
        }
        changed_.clear();
        if (any) {
            for (const I64 c : columns_) if (c != slot && entry(c)) changed_.push_back(c);
            add_pivot(pivot);
        }
        // Columns that became the identity go. Without a merge only the changed ones can.
        const std::vector<I64>& seen = merged ? columns_ : changed_;
        gone_.clear();
        if (!seen.empty()) {
            find_filled();
            for (const I64 c : seen) {
                if (c == slot || filled_[c]) continue;
                no_phase(phases_[c]);
                gone_.push_back(c);
            }
        }
        std::erase_if(columns_, [&](I64 c) { return c == slot || std::find(gone_.begin(), gone_.end(), c) != gone_.end(); });
        Pivot power;
        power.phase = part % q_ * pivot.phase % q_;
        power.at.resize(pivot.at.size());
        for (std::size_t r = 0; r < pivot.at.size(); ++r) power.at[r] = order_(U64{pivot.at[r]} * part);
        if (is_identity(power)) {
            no_phase(power.phase);
        } else {
            put(slot, power);
            columns_.push_back(slot);
        }
        return true;
    }

    // Each column times the power factors_ of the pivot.
    void add_pivot(const Pivot& pivot) {
        const Order<T> order = order_;
        const T* const f = factors_.data();
        const I64 width = width_;
        if (even_) {
            U64* const sum = products_.data();
            std::fill_n(sum, width, U64{0});
            for (I64 r = 0; r < 2 * n_; ++r) {
                // z of the column with x of the pivot, minus x with z.
                const U64 p = r < n_ ? pivot.at[n_ + r] : order.minus(pivot.at[r - n_]);
                if (!p) continue;
                const T* const x = row(r);
                if constexpr (Order<T>::kSmall) for (I64 j = 0; j < width; ++j) sum[j] += p * x[j];
                else for (I64 j = 0; j < width; ++j) sum[j] += p * x[j] % order.m;
            }
        }
        for (const I64 c : changed_) {
            U64 by = pivot.phase;
            if (even_) {
                const U64 product = products_[c] % order.m;
                if (product % q_) throw std::runtime_error("Stabilizer generators do not commute; the tableau is inconsistent.");
                by += q_ - product / 2 % q_;
            }
            phases_[c] = (phases_[c] + f[c] * (by % q_)) % q_;
        }
        for (I64 r = 0; r < 2 * n_; ++r) {
            const T p = pivot.at[r];
            if (!p) continue;
            T* const x = row(r);
            for (I64 j = 0; j < width; ++j) x[j] = order.reduce(x[j] + p * f[j]);
        }
    }

    // Which slots have an entry that is not 0 mod q.
    void find_filled() {
        T* const some = filled_.data();
        const T q = static_cast<T>(q_);
        std::fill_n(some, width_, T{0});
        for (I64 r = 0; r < 2 * n_; ++r) {
            const T* const x = row(r);
            for (I64 j = 0; j < width_; ++j) some[j] |= (x[j] != 0) & (x[j] != q);
        }
    }

    // WeylTableau.measure_z with the outcome m, which is random.
    void collapse(I64 a, U64 m) {
        columns_.resize(static_cast<std::size_t>(width_));
        std::iota(columns_.begin(), columns_.end(), I64{0});
        std::vector<std::uint8_t> done(static_cast<std::size_t>(2 * n_), 0);
        std::vector<Pivot> pivots;
        Pivot pivot;
        const bool found = eliminate(n_ + a, pivot);
        done[n_ + a] = 1;
        const U64 s = found ? q_ / std::gcd(U64{pivot.at[n_ + a]} % q_, q_) : 1;
        if (s == 1) throw std::runtime_error("the outcome is not random");
        Pivot target;
        target.at.assign(static_cast<std::size_t>(2 * n_), 0);
        target.at[a] = order_(order_.m - s % order_.m);
        // The first row where the target is not 0, from the top each time.
        while (true) {
            I64 r = 0;
            while (r < 2 * n_ && (done[r] || target.at[r] % q_ == 0)) ++r;
            if (r == 2 * n_) break;
            done[r] = 1;
            if (!eliminate(r, pivot)) throw std::runtime_error("Measured operator is not in the stabilizer group; the tableau is inconsistent.");
            const U64 t = target.at[r] % q_, b = pivot.at[r] % q_, g = std::gcd(b, q_), part = q_ / g;
            if (t % g) throw std::runtime_error("Measured operator is not in the stabilizer group; the tableau is inconsistent.");
            target = combine(target, 1, pivot, (part - t / g % part) % part * inverse_or_0(b / g, part) % part);
            pivots.push_back(pivot);
        }
        if (s * m % q_ != target.phase) throw std::runtime_error("the outcome is not an allowed one");
        for (I64 r = 0; r < 2 * n_; ++r) {
            if (!done[r] && eliminate(r, pivot)) pivots.push_back(pivot);
        }
        find_filled();
        for (const I64 c : columns_) if (filled_[c]) throw std::runtime_error("Echelon form left a non-identity column; the tableau is inconsistent.");
        Pivot measured;
        measured.phase = m;
        measured.at.assign(static_cast<std::size_t>(2 * n_), 0);
        measured.at[a] = 1;
        pivots.push_back(std::move(measured));
        width_ = static_cast<I64>(pivots.size());
        if (width_ > stride()) throw std::logic_error("too many generators");
        for (I64 j = 0; j < width_; ++j) phases_[j] = pivots[j].phase;
        for (I64 r = 0; r < 2 * n_; ++r) {
            T* const to = row(r);
            for (I64 j = 0; j < width_; ++j) to[j] = pivots[j].at[r];
        }
    }

    I64 n_;
    U64 q_;
    bool even_;
    Order<T> order_;
    I64 width_;                 // generators, or slots during a measurement
    std::vector<T> rows_;       // a row for z of each qudit, then for x, with an entry for each generator
    std::vector<U64> phases_;
    std::vector<I64> columns_, changed_, gone_;
    std::vector<T> factors_, filled_;
    std::vector<U64> products_;
};

template <class T>
nanobind::object replay(const CoreRecords& records, const CoreRuns& runs) {
    std::unique_ptr<Replay<T>> made;
    {
        nanobind::gil_scoped_release unlocked;
        made = std::make_unique<Replay<T>>(records.core->qudits(), static_cast<U64>(records.core->dimension()));
        made->run(records, runs.runs);
    }
    return made->arrays();
}

}  // namespace

nanobind::object weyl_blocks(const CoreRecords& records) {
    CoreRuns listed;
    if (!list_runs(*records.core, CoreList::all, kMostRuns, listed)) return nanobind::none();
    return records.core->dimension() < 32768 ? replay<U32>(records, listed) : replay<U64>(records, listed);
}

}  // namespace sdim_native
