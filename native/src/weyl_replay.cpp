// The tableau of WeylTableau at the end of a shot whose records are known, with the columns that its methods in
// sdim/tableau/tableau_composite.py leave. A measurement with a fixed outcome changes nothing there, so only the random ones
// run. A gate takes O(n) for n qudits, whatever q < 2^31 is. A random measurement goes through the 2 n rows and takes O(n^2),
// and O(n) more for each generator that each pivot changes, so at most O(n^3). Ctrl+C ends the run.
#include "core_engines.hpp"
#include "folded_records.hpp"
#include "long_run.hpp"
#include "numpy_out.hpp"
#include "prime_power_frame.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace sdim_native {

using I32 = std::int32_t;
using U16 = std::uint16_t;
using I64 = std::int64_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

namespace {

U64 inverse_or_0(U64 k, U64 m) { return m == 1 ? 0 : inverse_mod(k % m, m); }

// Numbers mod the order of the Paulis, q or 2q. T is the narrowest of 16, 32 and 64 bits where x + f y fits for
// x, y < order and f < q.
template <class T>
struct Order {
    static constexpr bool kSmall = sizeof(T) < 8;
    static constexpr int kBits = kSmall ? 8 * static_cast<int>(sizeof(T)) : 32;
    U64 m;
    U32 low = static_cast<U32>((U64{1} << kBits) / m);
    explicit Order(U64 order) : m(order) {}
    T operator()(U64 v) const { return static_cast<T>(v % m); }
    T reduce(T v) const {
        if constexpr (kSmall) {
            using Wide = std::conditional_t<sizeof(T) == 2, U32, U64>;
            const T r = static_cast<T>(v - static_cast<T>(Wide{v} * low >> kBits) * static_cast<U32>(m));       // below 2 m
            return std::min<T>(r, static_cast<T>(r - m));
        } else {
            return v % m;
        }
    }
    T add(T a, T b) const {
        const T s = static_cast<T>(a + b), less = static_cast<T>(s - m);
        return s >= m ? less : s;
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
        order_of_.resize(static_cast<std::size_t>(n));
        std::iota(order_of_.begin(), order_of_.end(), I64{0});
        live_.resize(static_cast<std::size_t>(2 * n + 1));
        stamps_.resize(static_cast<std::size_t>(2 * n + 1));
        factors_.resize(static_cast<std::size_t>(2 * n + 1));
        products_.resize(static_cast<std::size_t>(2 * n + 1));
        filled_.resize(static_cast<std::size_t>(2 * n + 1));
    }

    void run(const CoreRecords& records, const CoreRuns& listed) {
        const auto& kinds = records.core->kinds();
        std::size_t error = 0;
        ShotReader reader(records);
        I64 gates = 0;
        const auto measured = [&](I64 a, bool in_x) {
            I64 value = 0;
            bool deterministic = false;
            if (!reader.next(value, deterministic)) throw std::logic_error("the shot has other records");
            const U64 m = static_cast<U64>(value);
            if (!deterministic) {
                if (in_x) hadamard(a, true);
                collapse(a, m);
                if (in_x) hadamard(a, false);
            }
            return m;
        };
        RunWalk runs(listed);
        while (const CoreRun* const next = runs.next()) {
            const CoreRun& run = *next;
            const I32* const w = run.at;
            for (I64 k = 0; k < run.count; ++k) {
                if (k % 256 == 0) look_();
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
        I64 value = 0;
        bool deterministic = false;
        if (reader.next(value, deterministic) || error != records.errors.size()) throw std::logic_error("the shot has other records");
    }

    nanobind::object arrays() const {
        std::vector<I64> z, x, phases;
        for (const I64 c : order_of_) phases.push_back(static_cast<I64>(phases_[c]));
        const std::size_t rows = static_cast<std::size_t>(n_), columns = order_of_.size();
        z.reserve(rows * columns);
        x.reserve(rows * columns);
        for (I64 r = 0; r < 2 * n_; ++r) {
            const T* const from = rows_.data() + r * stride();
            for (const I64 c : order_of_) (r < n_ ? z : x).push_back(from[c]);
        }
        return nanobind::make_tuple(numpy_array<I64>(std::move(z), rows, columns), numpy_array<I64>(std::move(x), rows, columns),
                                    numpy_array<I64>(std::move(phases)));
    }

private:
    struct Pivot {
        U64 phase = 0;
        std::vector<T> at;      // z and x
    };
    // A generator of the next tableau, in its slot if that keeps it, or else a copy.
    struct Next {
        I64 slot;
        Pivot copy;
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

    // The live slots with an entry in this row that is not 0 mod q, in the order that the columns have in WeylTableau.
    void find_columns(const T* entries) {
        columns_.clear();
        const T q = static_cast<T>(q_);
        for (I64 from = 0; from < width_; from += 64) {
            const I64 to = std::min<I64>(from + 64, width_);
            T some = 0;
            for (I64 j = from; j < to; ++j) some = static_cast<T>(some | (live_[j] & (entries[j] != 0) & (entries[j] != q)));
            if (!some) continue;
            for (I64 j = from; j < to; ++j) if (live_[j] && entries[j] != 0 && entries[j] != q) columns_.push_back(j);
        }
        std::sort(columns_.begin(), columns_.end(), [&](I64 a, I64 b) { return stamps_[a] < stamps_[b]; });
    }

    // WeylTableau._eliminate_row on the live generators. False if the row is 0. The pivot goes to the end of next_, and to
    // `pivot` if that is given.
    bool eliminate(I64 at, Pivot* pivot) {
        look_();
        const T* const entries = row(at);
        find_columns(entries);
        if (columns_.empty()) return false;
        const auto entry = [&](I64 slot) { return static_cast<U64>(entries[slot]) % q_; };
        // The first column whose entry has the least gcd with q, if one has the gcd of all.
        U64 least = q_;
        for (const I64 c : columns_) least = std::gcd(least, entry(c));
        std::size_t first = 0;
        while (first < columns_.size() && std::gcd(entry(columns_[first]), q_) != least) ++first;
        const bool merged = first == columns_.size();
        if (merged) {
            first = 0;
            Pivot one, two;
            for (std::size_t i = 1; i < columns_.size(); ++i) {
                look_();
                const U64 a = entry(columns_[0]), b = entry(columns_[i]);
                I64 g = static_cast<I64>(a), r = static_cast<I64>(b), x = 1, next_x = 0, y = 0, next_y = 1;
                while (r) {
                    const I64 k = g / r;
                    g = std::exchange(r, g - k * r);
                    x = std::exchange(next_x, x - k * next_x);
                    y = std::exchange(next_y, y - k * next_y);
                }
                const I64 m = static_cast<I64>(order_.m);
                const auto mod = [&](I64 v) { return static_cast<U64>((v % m + m) % m); };
                take(columns_[0], one);
                take(columns_[i], two);
                put(columns_[0], combine(one, mod(x), two, mod(y)));
                put(columns_[i], combine(one, mod(-(static_cast<I64>(b) / g)), two, mod(static_cast<I64>(a) / g)));
                if (std::gcd(static_cast<U64>(g), q_) == least) break;
            }
        }
        const I64 slot = columns_[first];
        const U64 g = std::gcd(entry(slot), q_), part = q_ / g, inverse = inverse_or_0(entry(slot) / g, part);
        changed_.clear();
        for (const I64 c : columns_) if (c != slot && entry(c)) changed_.push_back(c);
        // With g = 1 the power of the pivot that stays below is the identity, so nobody has to look at the column.
        Pivot own;
        Pivot& of = pivot ? *pivot : own;
        if (pivot || g > 1 || !changed_.empty()) take(slot, of);
        if (!changed_.empty()) {
            std::fill_n(factors_.begin(), width_, T{0});
            for (const I64 c : changed_) factors_[c] = static_cast<T>((part - entry(c) / g % part) % part * inverse % part);
            add_pivot(of);
        }
        // Columns that became the identity go. Only the changed ones can.
        const std::vector<I64>& seen = merged ? columns_ : changed_;
        if (!seen.empty()) {
            // A few columns alone, which mostly have an entry near the top.
            const bool few = is_few(seen.size());
            if (!few) find_filled(seen);
            for (const I64 c : seen) {
                if (c == slot || (few ? is_filled(c) : filled_[c] != 0)) continue;
                no_phase(phases_[c]);
                live_[c] = 0;
            }
        }
        live_[slot] = 0;
        if (g > 1) {
            Pivot power;
            power.phase = part % q_ * of.phase % q_;
            power.at.resize(of.at.size());
            for (std::size_t r = 0; r < of.at.size(); ++r) power.at[r] = order_(U64{of.at[r]} * part);
            if (!is_identity(power)) {
                put(slot, power);
                live_[slot] = 1;
                stamps_[slot] = stamp_++;
                next_.push_back({-1, of});
                return true;
            }
            no_phase(power.phase);
        }
        next_.push_back({slot, {}});
        return true;
    }

    // Whether to go through so many columns one by one and not through whole rows.
    bool is_few(std::size_t columns) const { return static_cast<I64>(columns) * 16 < width_; }
    bool is_filled(I64 slot) const {
        const T* at = rows_.data() + slot;
        for (I64 r = 0; r < 2 * n_; ++r, at += stride()) if (*at != 0 && *at != q_) return true;
        return false;
    }

    // For each column that changes, z of the column with x of the pivot, minus x with z, mod the order.
    template <class Sum>
    void add_products(const Pivot& pivot, bool few, std::vector<Sum>& sums) {
        const Order<T> order = order_;
        const I64 width = width_;
        sums.resize(static_cast<std::size_t>(stride()));
        Sum* const sum = sums.data();
        std::fill_n(sum, width, Sum{0});
        for (I64 r = 0; r < 2 * n_; ++r) {
            const Sum p = r < n_ ? pivot.at[n_ + r] : order.minus(pivot.at[r - n_]);
            if (!p) continue;
            const T* const x = row(r);
            if constexpr (!Order<T>::kSmall) {
                if (few) for (const I64 j : changed_) sum[j] += p * x[j] % order.m;
                else for (I64 j = 0; j < width; ++j) sum[j] += p * x[j] % order.m;
            } else {
                if (few) for (const I64 j : changed_) sum[j] += p * x[j];
                else for (I64 j = 0; j < width; ++j) sum[j] += p * x[j];
            }
        }
        for (const I64 c : changed_) products_[c] = sum[c] % order.m;
    }

    // Each column times the power factors_ of the pivot.
    void add_pivot(const Pivot& pivot) {
        const Order<T> order = order_;
        const T* const f = factors_.data();
        const I64 width = width_;
        const bool few = is_few(changed_.size());
        using Factor = std::conditional_t<sizeof(T) == 2, U32, T>;      // 16 bits would become int, which can overflow
        if (even_) {
            if (Order<T>::kSmall && static_cast<U64>(2 * n_) < (U64{1} << 32) / (order.m * order.m)) add_products(pivot, few, short_products_);
            else add_products(pivot, few, products_);
        }
        for (const I64 c : changed_) {
            U64 by = pivot.phase;
            if (even_) {
                const U64 product = products_[c];
                if (product % q_) throw std::runtime_error("Stabilizer generators do not commute; the tableau is inconsistent.");
                by += q_ - product / 2 % q_;
            }
            phases_[c] = (phases_[c] + f[c] * (by % q_)) % q_;
        }
        for (I64 r = 0; r < 2 * n_; ++r) {
            const T p = pivot.at[r];
            if (!p) continue;
            T* const x = row(r);
            if (few) for (const I64 j : changed_) x[j] = order.reduce(static_cast<T>(x[j] + Factor{p} * f[j]));
            else for (I64 j = 0; j < width; ++j) x[j] = order.reduce(static_cast<T>(x[j] + Factor{p} * f[j]));
        }
    }

    // Which of the slots `seen` have an entry that is not 0 mod q. The last rows are the first ones because an elimination empties
    // the rows from the top.
    void find_filled(const std::vector<I64>& seen) {
        T* const some = filled_.data();
        const T q = static_cast<T>(q_);
        std::fill_n(some, width_, T{0});
        for (I64 r = 2 * n_; r-- > 0;) {
            const T* const x = row(r);
            for (I64 j = 0; j < width_; ++j) some[j] = static_cast<T>(some[j] | ((x[j] != 0) & (x[j] != q)));
            if (r % 8 == 0 && std::all_of(seen.begin(), seen.end(), [&](I64 c) { return some[c] != 0; })) return;
        }
    }

    // WeylTableau.measure_z with the outcome m, which is random.
    void collapse(I64 a, U64 m) {
        std::fill(live_.begin(), live_.end(), T{0});
        stamp_ = 0;
        for (const I64 c : order_of_) live_[c] = 1, stamps_[c] = stamp_++;
        next_.clear();
        std::vector<std::uint8_t> done(static_cast<std::size_t>(2 * n_), 0);
        Pivot pivot;
        const bool found = eliminate(n_ + a, &pivot);
        next_.clear();          // it does not commute with the measured operator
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
            if (!eliminate(r, &pivot)) throw std::runtime_error("Measured operator is not in the stabilizer group; the tableau is inconsistent.");
            const U64 t = target.at[r] % q_, b = pivot.at[r] % q_, g = std::gcd(b, q_), part = q_ / g;
            if (t % g) throw std::runtime_error("Measured operator is not in the stabilizer group; the tableau is inconsistent.");
            target = combine(target, 1, pivot, (part - t / g % part) % part * inverse_or_0(b / g, part) % part);
        }
        if (s * m % q_ != target.phase) throw std::runtime_error("the outcome is not an allowed one");
        for (I64 r = 0; r < 2 * n_; ++r) if (!done[r]) eliminate(r, nullptr);
        for (I64 c = 0; c < width_; ++c) {
            if (live_[c] && is_filled(c)) throw std::runtime_error("Echelon form left a non-identity column; the tableau is inconsistent.");
        }
        Next measured{-1, {}};
        measured.copy.phase = m;
        measured.copy.at.assign(static_cast<std::size_t>(2 * n_), 0);
        measured.copy.at[a] = 1;
        next_.push_back(std::move(measured));
        if (static_cast<I64>(next_.size()) > stride()) throw std::logic_error("too many generators");
        // The copies go to the first slots that are free.
        std::fill(live_.begin(), live_.end(), T{0});
        for (const Next& each : next_) if (each.slot >= 0) live_[each.slot] = 1;
        order_of_.clear();
        I64 free = 0;
        for (const Next& each : next_) {
            I64 slot = each.slot;
            if (slot < 0) {
                while (live_[free]) ++free;
                slot = free++;
                put(slot, each.copy);
            }
            order_of_.push_back(slot);
        }
        width_ = *std::max_element(order_of_.begin(), order_of_.end()) + 1;
    }

    I64 n_;
    U64 q_;
    bool even_;
    Order<T> order_;
    I64 width_;                 // slots in use
    std::vector<T> rows_;       // a row for z of each qudit, then for x, with an entry for each slot
    std::vector<U64> phases_;
    std::vector<I64> order_of_;         // the slot of each generator
    std::vector<T> live_;               // 1 for the slots of the generators that a measurement still has to sort
    std::vector<I64> stamps_;           // and their order
    I64 stamp_ = 0;
    std::vector<Next> next_;
    std::vector<I64> columns_, changed_;
    SignalLook look_;
    std::vector<T> factors_, filled_;
    std::vector<U64> products_;
    std::vector<U32> short_products_;
};

template <class T>
nanobind::object replay(const CoreRecords& records, const CoreRuns& runs) {
    std::unique_ptr<Replay<T>> made;
    without_gil([&] {
        made = std::make_unique<Replay<T>>(records.core->qudits(), static_cast<U64>(records.core->dimension()));
        made->run(records, runs);
    });
    return made->arrays();
}

}  // namespace

nanobind::object weyl_blocks(const CoreRecords& records) {
    CoreRuns listed;
    if (!list_runs(*records.core, CoreList::all, kMostLooped, listed, true, kWritten)) return nanobind::none();
    const U64 q = static_cast<U64>(records.core->dimension()), order = q % 2 ? q : 2 * q;
    if (order * q <= U64{1} << 16) return replay<U16>(records, listed);
    return q < 32768 ? replay<U32>(records, listed) : replay<U64>(records, listed);
}

}  // namespace sdim_native
