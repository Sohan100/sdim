// Flows of a Clifford circuit, for sdim._flows: whether given ones hold, generators of all of them, and the records that make
// given ones hold. All three carry Paulis from the end of the circuit to its start. native/flows.md describes it.
#include "flows.hpp"

#include "signals.hpp"
#include "slot_objects.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using I32 = std::int32_t;
using I64 = std::int64_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

// Loops of fewer rounds are walked round by round.
constexpr I64 kFewRounds = 8;

// ---------------------------------------------------------------- the gates, backwards

// The powers of W(x, z) on a qudit.
struct Powers {
    U32 x = 0, z = 0;
    explicit operator bool() const { return x || z; }
    bool operator==(const Powers&) const = default;
};

// U^dag W U = w^e W' for the Clifford gates U, as sdim._flows has them.
class Gates {
public:
    explicit Gates(I64 q) : q_(static_cast<U64>(q)), half_((q_ + 1) / 2) {}

    U32 add(U32 a, U32 b) const {
        const U64 sum = U64{a} + b;
        return static_cast<U32>(sum >= q_ ? sum - q_ : sum);
    }
    U32 negative(U32 a) const { return a ? static_cast<U32>(q_ - a) : 0; }
    U32 subtract(U32 a, U32 b) const { return add(a, negative(b)); }
    U32 times(U64 a, U64 b) const { return static_cast<U32>(a * b % q_); }
    U32 half() const { return static_cast<U32>(half_); }
    U64 q() const { return q_; }
    U32 inverse(U32 a) const {
        I64 r0 = static_cast<I64>(q_), r1 = a, x0 = 0, x1 = 1;
        while (r1) {
            const I64 k = r0 / r1, r = r0 - k * r1, x = x0 - k * x1;
            r0 = r1, r1 = r, x0 = x1, x1 = x;
        }
        return static_cast<U32>(x0 < 0 ? x0 + static_cast<I64>(q_) : x0);
    }

    // Gates 1 to 8 and MUL. Gives e.
    U32 one(const CoreKind& kind, Powers& p) const {
        const U32 x = p.x, z = p.z;
        const bool two = q_ == 2;
        switch (kind.gate) {
            case 1: return z;
            case 2: return negative(z);
            case 3: return negative(x);
            case 4: return x;
            case 5: p = {z, negative(x)}; return two ? x & z : 0;
            case 6: p = {negative(z), x}; return two ? x & z : 0;
            case 7:
                p.z = subtract(z, x);
                return two ? x & (z ^ 1) : times(x, half_);
            case 8:
                p.z = add(z, x);
                return two ? x & z : negative(times(x, half_));
            default:
                p = {times(x, kind.inverse), times(z, kind.factor)};
                return 0;
        }
    }

    // CNOT, CNOT_INV, CZ and CZ_INV with a the control. Gives e.
    U32 two(I32 gate, Powers& a, Powers& b) const {
        U32 e = 0;
        if (gate == 9 || gate == 10) {
            if (q_ == 2) e = a.x & b.z & (b.x ^ a.z ^ 1);
            b.x = gate == 9 ? subtract(b.x, a.x) : add(b.x, a.x);
            a.z = gate == 9 ? add(a.z, b.z) : subtract(a.z, b.z);
        } else {
            if (q_ == 2) e = a.x & b.x & (a.z ^ b.z);
            a.z = gate == 11 ? subtract(a.z, b.x) : add(a.z, b.x);
            b.z = gate == 11 ? subtract(b.z, a.x) : add(b.z, a.x);
        }
        return e;
    }

private:
    U64 q_, half_;
};

// ---------------------------------------------------------------- the circuit, backwards

// The rows of the circuit or of a body, with a loop as one row.
struct Level {
    struct Item {
        I64 row;
        I32 inner;              // of a loop the number of its level, else -1
    };
    std::vector<Item> items;
    I64 records = 0;            // of one round
};

// False for a row that sdim._flows refuses or that isn't known here.
bool known(const CoreKind& kind) {
    const I32 g = kind.gate;
    if (g == 0 || g == kCoreTick || g == kCoreDetector || g == kCoreObservable) return true;
    if (kind.shape == CoreShape::one)
        return (g >= 1 && g <= 8) || g == kCoreM || g == kCoreMX || g == kCoreReset || g == kMeasureReset || g == kCoreMul || g == kCoreN1;
    return kind.shape == CoreShape::two && ((g >= kCoreCnot && g <= kCoreSwap) || g == kCoreN2);
}

// The level of the rows [first, end), or -1 for a row that isn't known.
I32 read_level(const CircuitCore& core, I64 first, I64 end, std::vector<Level>& levels) {
    const auto self = static_cast<I32>(levels.size());
    levels.emplace_back();
    Level level;
    level.items.reserve(static_cast<size_t>(end - first));
    for (I64 row = first; row < end; ++row) {
        const CoreKind& kind = core.kind(row);
        if (kind.shape == CoreShape::loop) {
            const I64 body = core.body(row);
            const I32 inner = read_level(core, row + 1, row + 1 + body, levels);
            if (inner < 0) return -1;
            level.items.push_back({row, inner});
            level.records += core.rounds(row) * levels[static_cast<size_t>(inner)].records;
            row += body;
            continue;
        }
        if (!known(kind)) return -1;
        const I32 g = kind.gate;
        if (g == 0 || (g >= kCoreN1 && g <= kCoreTick)) continue;
        if (g == kCoreM || g == kCoreMX || g == kMeasureReset) level.records += core.end(row) - core.start(row);
        level.items.push_back({row, -1});
    }
    levels[static_cast<size_t>(self)] = std::move(level);
    return self;
}

// Carries a State through the circuit from its end. The State has one(kind, a), two(gate, a, b), swap(a, b), reset(a) and
// measure(a, x_basis, record), which give false to end the walk, and loop(...), which walks the rounds of a loop.
template <typename State>
class Backwards {
public:
    Backwards(const CircuitCore& core, const std::vector<Level>& levels, State& state)
        : measured(levels[0].records), core_(core), levels_(levels), state_(state) {}

    bool walk(const Level& level) {
        for (auto item = level.items.rbegin(); item != level.items.rend(); ++item) {
            if ((++steps_ & 4095) == 0) signals_.check();
            if (item->inner >= 0) {
                if (!state_.loop(*this, levels_[static_cast<size_t>(item->inner)], core_.rounds(item->row))) return false;
            } else if (!step(item->row)) {
                return false;
            }
        }
        return true;
    }

    I64 measured;       // records in front of here

private:
    bool step(I64 row) {
        const CoreKind& kind = core_.kind(row);
        const I32 g = kind.gate;
        const I32* w = core_.words() + core_.start(row);
        const I64 words = core_.end(row) - core_.start(row);
        if (kind.shape == CoreShape::two) {
            for (I64 i = words - 2; i >= 0; i -= 2) {
                if (g == kCoreSwap)
                    state_.swap(w[i], w[i + 1]);
                else
                    state_.two(g, w[i], w[i + 1]);
            }
            return true;
        }
        if (g == kCoreM || g == kCoreMX || g == kCoreReset || g == kMeasureReset) {
            for (I64 i = words; i-- > 0;) {
                if ((g == kCoreReset || g == kMeasureReset) && !state_.reset(w[i])) return false;
                if (g != kCoreReset && !state_.measure(w[i], g == kCoreMX, --measured)) return false;
            }
            return true;
        }
        for (I64 i = words; i-- > 0;) state_.one(kind, w[i]);
        return true;
    }

    const CircuitCore& core_;
    const std::vector<Level>& levels_;
    State& state_;
    Signals signals_;
    size_t steps_ = 0;
};

// ---------------------------------------------------------------- given flows

struct Factor {
    U32 flow;
    I32 qudit;
    Powers powers;
};

struct Term {
    I64 record;
    U32 flow, value;
};

struct Given {
    std::vector<Factor> input, output;
    std::vector<Term> terms;            // by rising record and flow, each once and not 0
    std::vector<U32> start, end;        // the phases of the outputs and of the inputs
};

bool read_int(PyObject* object, I64& out) {
    if (!PyLong_CheckExact(object)) return false;
    int overflow = 0;
    out = PyLong_AsLongLongAndOverflow(object, &overflow);
    return !overflow;
}

nb::object field(nb::handle object, PyObject* name) {
    PyObject* found = PyObject_GetAttr(object.ptr(), name);
    if (!found && PyErr_ExceptionMatches(PyExc_AttributeError)) {
        PyErr_Clear();
        return nb::object();
    }
    return made(found);
}

// The names of the fields that FlowReader reads. They are made once and stay.
struct Names {
    PyObject *input, *output, *records, *dimension, *phase, *factors;

    static const Names& get() {
        static const Names names = [] {
            const auto name = [](const char* text) { return made(PyUnicode_InternFromString(text)).release().ptr(); };
            return Names{name("input"), name("output"), name("records"), name("dimension"), name("phase"), name("factors")};
        }();
        return names;
    }
};

// Reads flows. False for one that sdim._flows refuses or that holds something else than ints in their ranges.
class FlowReader {
public:
    FlowReader(I64 qudits, I64 q, I64 records) : n_(qudits), q_(q), records_(records) {}

    bool read(nb::list flows, Given& out) {
        const size_t count = flows.size();
        if (count >= (size_t{1} << 31)) return false;
        for (size_t f = 0; f < count; ++f) {
            const nb::object flow = nb::borrow(flows[f]);
            const auto number = static_cast<U32>(f);
            if (!pauli(field(flow, names_.input), number, out.input, out.end) || !pauli(field(flow, names_.output), number, out.output, out.start))
                return false;
            const nb::object terms = field(flow, names_.records);
            if (!terms.is_valid() || !PyDict_CheckExact(terms.ptr())) return false;
            PyObject *key = nullptr, *value = nullptr;
            Py_ssize_t at = 0;
            while (PyDict_Next(terms.ptr(), &at, &key, &value)) {
                I64 record = 0, power = 0;
                if (!read_int(key, record) || !read_int(value, power) || record < -records_ || record >= records_) return false;
                power %= q_;
                out.terms.push_back({record < 0 ? record + records_ : record, number, static_cast<U32>(power < 0 ? power + q_ : power)});
            }
        }
        const auto before = [](const Term& a, const Term& b) { return a.record != b.record ? a.record < b.record : a.flow < b.flow; };
        std::sort(out.terms.begin(), out.terms.end(), before);
        // One record can be named twice, from the start and from the end.
        size_t kept = 0;
        for (size_t i = 0; i < out.terms.size();) {
            Term sum = out.terms[i];
            U64 value = 0;
            for (; i < out.terms.size() && out.terms[i].record == sum.record && out.terms[i].flow == sum.flow; ++i) value += out.terms[i].value;
            sum.value = static_cast<U32>(value % static_cast<U64>(q_));
            if (sum.value) out.terms[kept++] = sum;
        }
        out.terms.resize(kept);
        return true;
    }

private:
    bool pauli(const nb::object& object, U32 flow, std::vector<Factor>& out, std::vector<U32>& phases) const {
        if (!object.is_valid()) return false;
        const nb::object dimension = field(object, names_.dimension), phase = field(object, names_.phase), factors = field(object, names_.factors);
        I64 value = 0;
        if (!dimension.is_valid() || !read_int(dimension.ptr(), value) || value != q_) return false;
        if (!phase.is_valid() || !read_int(phase.ptr(), value) || value < 0 || value >= q_) return false;
        phases.push_back(static_cast<U32>(value));
        if (!factors.is_valid() || !PyDict_CheckExact(factors.ptr())) return false;
        PyObject *key = nullptr, *pair = nullptr;
        Py_ssize_t at = 0;
        while (PyDict_Next(factors.ptr(), &at, &key, &pair)) {
            I64 qudit = 0, x = 0, z = 0;
            if (!read_int(key, qudit) || qudit < 0 || qudit >= n_ || !PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2 ||
                !read_int(PyTuple_GET_ITEM(pair, 0), x) || !read_int(PyTuple_GET_ITEM(pair, 1), z) || x < 0 || x >= q_ || z < 0 ||
                z >= q_ || (!x && !z))
                return false;
            out.push_back({flow, static_cast<I32>(qudit), {static_cast<U32>(x), static_cast<U32>(z)}});
        }
        return true;
    }

    I64 n_, q_, records_;
    const Names& names_ = Names::get();
};

// Walks the rounds of a loop for a State that holds given flows. Rounds that bring the Paulis back to what they were at a mark
// (Brent's cycle search), without a record that a flow names, are jumped over: they only add the same phases each time.
template <typename State, typename Pass>
bool walk_rounds(State& state, Pass& pass, const Level& body, I64 rounds) {
    I64 left = rounds, power = 1, since = 0;
    const bool look = rounds >= kFewRounds;
    typename State::Mark at;
    if (look) state.mark(at);
    while (left > 0) {
        if (!pass.walk(body)) return false;
        --left;
        if (!look || !left) continue;
        ++since;
        if (state.same(at)) {
            // The rounds in front of the next record that a flow names.
            const I64 next = state.next_record();
            const I64 free = body.records ? std::min(left, (pass.measured - 1 - next) / body.records) : left;
            const I64 times = free / since;
            if (times) state.repeat(at, static_cast<U64>(times));
            left -= times * since;
            pass.measured -= times * since * body.records;
            state.mark(at);
            power = 1;
            since = 0;
        } else if (since == power) {
            state.mark(at);
            power *= 2;
            since = 0;
        }
    }
    return true;
}

// At q = 2: bit f % 64 of word f / 64 is flow f. With `One` there is one word.
template <bool One>
class BitFlows {
public:
    BitFlows(const Given& given, size_t n) : given_(given), words_(One ? 1 : (given.start.size() + 63) / 64),
                                             bits_(2 * n * words_, 0), sign_(words_, 0), next_(given.terms.size()) {
        for (const Factor& f : given.output) flip(f);
        for (size_t f = 0; f < given.start.size(); ++f)
            if (given.start[f] != given.end[f]) sign_[f / 64] ^= U64{1} << (f % 64);
    }

    struct Mark {
        std::vector<U64> bits, sign;
        size_t next = 0;
    };
    void mark(Mark& at) const { at.bits = bits_, at.sign = sign_, at.next = next_; }
    bool same(const Mark& at) const { return at.next == next_ && at.bits == bits_; }
    void repeat(const Mark& at, U64 times) {
        if (times & 1) sign_ = at.sign;
    }
    I64 next_record() const { return next_ ? given_.terms[next_ - 1].record : -1; }

    template <typename Pass>
    bool loop(Pass& pass, const Level& body, I64 rounds) { return walk_rounds(*this, pass, body, rounds); }

    void one(const CoreKind& kind, I32 a) {
        U64 *x = x_of(a), *z = z_of(a), *s = sign_.data();
        const size_t words = count();
        switch (kind.gate) {
            case 1: case 2: for (size_t w = 0; w < words; ++w) s[w] ^= z[w]; break;
            case 3: case 4: for (size_t w = 0; w < words; ++w) s[w] ^= x[w]; break;
            case 5: case 6: for (size_t w = 0; w < words; ++w) s[w] ^= x[w] & z[w], std::swap(x[w], z[w]); break;
            case 7: for (size_t w = 0; w < words; ++w) s[w] ^= x[w] & ~z[w], z[w] ^= x[w]; break;
            case 8: for (size_t w = 0; w < words; ++w) s[w] ^= x[w] & z[w], z[w] ^= x[w]; break;
            default: break;     // MUL by 1
        }
    }

    void two(I32 gate, I32 a, I32 b) {
        U64 *xa = x_of(a), *za = z_of(a), *xb = x_of(b), *zb = z_of(b), *s = sign_.data();
        const size_t words = count();
        if (gate <= 10) {
            for (size_t w = 0; w < words; ++w) {
                s[w] ^= xa[w] & zb[w] & ~(xb[w] ^ za[w]);
                xb[w] ^= xa[w];
                za[w] ^= zb[w];
            }
        } else {
            for (size_t w = 0; w < words; ++w) {
                s[w] ^= xa[w] & xb[w] & (za[w] ^ zb[w]);
                za[w] ^= xb[w];
                zb[w] ^= xa[w];
            }
        }
    }

    void swap(I32 a, I32 b) { std::swap_ranges(x_of(a), x_of(a) + 2 * count(), x_of(b)); }

    bool reset(I32 a) {
        U64 *x = x_of(a), *z = z_of(a), bad = 0;
        for (size_t w = 0; w < count(); ++w) bad |= x[w], z[w] = 0;
        return !bad;
    }

    bool measure(I32 a, bool x_basis, I64 record) {
        U64 *gets = x_basis ? x_of(a) : z_of(a), *other = x_basis ? z_of(a) : x_of(a), bad = 0;
        for (; next_ && given_.terms[next_ - 1].record == record; --next_) {
            const U32 f = given_.terms[next_ - 1].flow;
            gets[f / 64] ^= U64{1} << (f % 64);
        }
        for (size_t w = 0; w < count(); ++w) bad |= other[w];
        return !bad;
    }

    bool matches(bool is_unsigned) {
        for (const Factor& f : given_.input) flip(f);
        const auto empty = [](U64 word) { return !word; };
        return std::all_of(bits_.begin(), bits_.end(), empty) && (is_unsigned || std::all_of(sign_.begin(), sign_.end(), empty));
    }

private:
    size_t count() const { return One ? 1 : words_; }
    U64* x_of(I32 a) { return bits_.data() + 2 * static_cast<size_t>(a) * count(); }
    U64* z_of(I32 a) { return x_of(a) + count(); }
    void flip(const Factor& f) {
        const U64 bit = U64{1} << (f.flow % 64);
        if (f.powers.x) x_of(f.qudit)[f.flow / 64] ^= bit;
        if (f.powers.z) z_of(f.qudit)[f.flow / 64] ^= bit;
    }

    const Given& given_;
    size_t words_;
    std::vector<U64> bits_, sign_;
    size_t next_;       // the terms in front of here
};

// At any q: for each qudit the flows with a factor there, by rising number.
class ListedFlows {
public:
    struct Entry {
        U32 flow;
        Powers powers;
        bool operator==(const Entry&) const = default;
    };

    ListedFlows(const Given& given, size_t n, I64 q) : given_(given), gates_(q), at_(n), phase_(given.start), next_(given.terms.size()) {
        // The factors come by rising flow.
        for (const Factor& f : given.output) at_[static_cast<size_t>(f.qudit)].push_back({f.flow, f.powers});
    }

    struct Mark {
        std::vector<std::vector<Entry>> at;
        std::vector<U32> phase;
        size_t next = 0;
    };
    void mark(Mark& to) const { to.at = at_, to.phase = phase_, to.next = next_; }
    bool same(const Mark& to) const { return to.next == next_ && to.at == at_; }
    void repeat(const Mark& to, U64 times) {
        for (size_t f = 0; f < phase_.size(); ++f)
            phase_[f] = gates_.add(phase_[f], gates_.times(gates_.subtract(phase_[f], to.phase[f]), times % gates_.q()));
    }
    I64 next_record() const { return next_ ? given_.terms[next_ - 1].record : -1; }

    template <typename Pass>
    bool loop(Pass& pass, const Level& body, I64 rounds) { return walk_rounds(*this, pass, body, rounds); }

    void one(const CoreKind& kind, I32 a) {
        for (Entry& e : at_[static_cast<size_t>(a)]) turn(e.flow, gates_.one(kind, e.powers));
    }

    void two(I32 gate, I32 a, I32 b) {
        std::vector<Entry>&here = at_[static_cast<size_t>(a)], &there = at_[static_cast<size_t>(b)];
        if (here.empty() && there.empty()) return;
        first_.clear();
        second_.clear();
        size_t i = 0, j = 0;
        while (i < here.size() || j < there.size()) {
            const U64 u = i < here.size() ? here[i].flow : ~U64{0}, v = j < there.size() ? there[j].flow : ~U64{0};
            const auto flow = static_cast<U32>(std::min(u, v));
            Powers p = u <= v ? here[i++].powers : Powers{}, r = v <= u ? there[j++].powers : Powers{};
            turn(flow, gates_.two(gate, p, r));
            if (p) first_.push_back({flow, p});
            if (r) second_.push_back({flow, r});
        }
        here.swap(first_);
        there.swap(second_);
    }

    void swap(I32 a, I32 b) { at_[static_cast<size_t>(a)].swap(at_[static_cast<size_t>(b)]); }

    bool reset(I32 a) {
        std::vector<Entry>& here = at_[static_cast<size_t>(a)];
        for (const Entry& e : here)
            if (e.powers.x) return false;
        here.clear();
        return true;
    }

    bool measure(I32 a, bool x_basis, I64 record) {
        std::vector<Entry>& here = at_[static_cast<size_t>(a)];
        for (const Entry& e : here)
            if (x_basis ? e.powers.z : e.powers.x) return false;
        if (!next_ || given_.terms[next_ - 1].record != record) return true;
        size_t first = next_;
        while (first && given_.terms[first - 1].record == record) --first;
        first_.clear();
        size_t i = 0, j = first;
        while (i < here.size() || j < next_) {
            const U64 u = i < here.size() ? here[i].flow : ~U64{0}, v = j < next_ ? given_.terms[j].flow : ~U64{0};
            Entry e{static_cast<U32>(std::min(u, v)), {}};
            if (u <= v) e.powers = here[i++].powers;
            if (v <= u) {
                const U32 value = given_.terms[j++].value;
                if (x_basis)
                    e.powers.x = gates_.subtract(e.powers.x, value);
                else
                    e.powers.z = gates_.add(e.powers.z, value);
            }
            if (e.powers) first_.push_back(e);
        }
        here.swap(first_);
        next_ = first;
        return true;
    }

    bool matches(bool is_unsigned) const {
        size_t left = 0;
        for (const auto& here : at_) left += here.size();
        if (left != given_.input.size()) return false;
        for (const Factor& f : given_.input) {
            const auto& here = at_[static_cast<size_t>(f.qudit)];
            const auto found = std::lower_bound(here.begin(), here.end(), f.flow, [](const Entry& e, U32 flow) { return e.flow < flow; });
            if (found == here.end() || found->flow != f.flow || !(found->powers == f.powers)) return false;
        }
        return is_unsigned || phase_ == given_.end;
    }

private:
    void turn(U32 flow, U32 e) {
        if (e) phase_[flow] = gates_.add(phase_[flow], e);
    }

    const Given& given_;
    Gates gates_;
    std::vector<std::vector<Entry>> at_;
    std::vector<U32> phase_;
    std::vector<Entry> first_, second_;
    size_t next_;       // the terms in front of here
};

template <typename State>
bool hold(const CircuitCore& core, const std::vector<Level>& levels, State&& state, bool is_unsigned) {
    Backwards<std::remove_reference_t<State>> pass(core, levels, state);
    return pass.walk(levels[0]) && state.matches(is_unsigned);
}

// ---------------------------------------------------------------- all flows

struct Place {
    I32 qudit;
    Powers powers;
    bool operator==(const Place&) const = default;
};

struct Read {
    I64 record;
    U32 value;
};

// A flow of the part of the circuit after some point, as sdim._flows._Row: phase + the value of the product `here` at that point
// is the value of W(out) after the circuit plus the records.
struct Row {
    std::vector<Place> here, out;       // by rising qudit
    std::vector<Read> records;          // by falling record, as the walk reaches them
    U32 phase = 0;
    size_t size() const { return here.size() + out.size() + records.size(); }
};

class RowSums {
public:
    explicit RowSums(const Gates& gates) : gates_(gates) {}

    // row *= other ** factor, as flows.
    void combine(Row& row, const Row& other, U32 factor) {
        const U32 here = add(row.here, other.here, factor);
        finish(row, other, factor, here);
    }

    // `combine` for all but `here`, whose sum gave the phase `e`.
    void finish(Row& row, const Row& other, U32 factor, U32 e) {
        const U32 out = add(row.out, other.out, factor);
        if (gates_.q() == 2)
            row.phase ^= other.phase ^ (((e + 4 - out) % 4) / 2);
        else
            row.phase = gates_.add(gates_.add(row.phase, gates_.times(factor, other.phase)), gates_.subtract(e, out));
        if (other.records.empty()) return;
        // The records above all of the other row's stay where they are. In a long row that is most of them.
        const auto from = std::partition_point(row.records.begin(), row.records.end(),
                                               [&](const Read& a) { return a.record > other.records.front().record; });
        reads_.assign(from, row.records.end());
        row.records.erase(from, row.records.end());
        auto a = reads_.begin();
        const auto end = reads_.end();
        for (const Read& b : other.records) {
            while (a != end && a->record > b.record) row.records.push_back(*a++);
            U32 value = gates_.times(factor, b.value);
            if (a != end && a->record == b.record) value = gates_.add(value, (a++)->value);
            if (value) row.records.push_back({b.record, value});
        }
        row.records.insert(row.records.end(), a, end);
    }

    // u += factor * v. Gives e with W(u) W(factor * v) = w^e W(u + factor * v), at q = 2 with i for w.
    U32 add(std::vector<Place>& u, const std::vector<Place>& v, U32 factor) {
        if (v.empty()) return 0;
        places_.clear();
        U64 total = 0;
        auto p = u.begin();
        const auto end = u.end();
        for (const Place& r : v) {
            while (p != end && p->qudit < r.qudit) places_.push_back(*p++);
            const U32 c = gates_.times(r.powers.x, factor), d = gates_.times(r.powers.z, factor);
            Powers sum{c, d};
            if (p != end && p->qudit == r.qudit) {
                const U32 a = p->powers.x, b = p->powers.z;
                sum = {gates_.add(a, c), gates_.add(b, d)};
                if (gates_.q() == 2)
                    total += a * b + c * d + 4 - sum.x * sum.z + 2 * b * c;
                else
                    total += gates_.times(gates_.subtract(gates_.times(c, b), gates_.times(a, d)), gates_.half());
                ++p;
            }
            if (sum) places_.push_back({r.qudit, sum});
        }
        places_.insert(places_.end(), p, end);
        u.swap(places_);
        return static_cast<U32>(total % (gates_.q() == 2 ? 4 : gates_.q()));
    }

private:
    const Gates& gates_;
    std::vector<Place> places_;
    std::vector<Read> reads_;
};

// A basis of the flows of a circuit: sdim._flows._generator_rows. Rows with the same product `here` form a group that holds it
// once, so that a check which is measured in every round is carried through the gates once and not once for each record.
class Generators {
public:
    Generators(const Gates& gates, size_t n) : gates_(gates), sums_(gates), touching_(n) {
        for (size_t k = 0; k < n; ++k)
            for (const Powers p : {Powers{1, 0}, Powers{0, 1}}) {
                const Place at{static_cast<I32>(k), p};
                add(at, Row{{}, {at}, {}, 0});
            }
    }

    template <typename Pass>
    bool loop(Pass& pass, const Level& body, I64 rounds) {
        while (rounds-- > 0)
            if (!pass.walk(body)) return false;
        return true;
    }

    void one(const CoreKind& kind, I32 a) {
        for (const U32 g : on(a)) {
            Group& group = groups_[g];
            group.phase = gates_.add(group.phase, gates_.one(kind, find(group, a)->powers));
        }
    }

    void two(I32 gate, I32 a, I32 b) {
        either(a, b);
        for (const U32 g : waiting_) {
            Group& group = groups_[g];
            const auto first = find(group, a), second = find(group, b);
            const bool had_a = first != group.here.end(), had_b = second != group.here.end();
            Powers p = had_a ? first->powers : Powers{}, r = had_b ? second->powers : Powers{};
            if (!p.x && !(gate <= 10 ? r.z : r.x)) continue;       // most rows are not changed
            group.phase = gates_.add(group.phase, gates_.two(gate, p, r));
            place(g, a, p, had_a);
            place(g, b, r, had_b);
        }
    }

    void swap(I32 a, I32 b) {
        either(a, b);
        for (const U32 g : waiting_) {
            std::vector<Place>& here = groups_[g].here;
            for (Place& p : here) p.qudit = p.qudit == a ? b : p.qudit == b ? a : p.qudit;
            const auto by_qudit = [](const Place& p, const Place& r) { return p.qudit < r.qudit; };
            if (!std::is_sorted(here.begin(), here.end(), by_qudit)) std::sort(here.begin(), here.end(), by_qudit);
        }
        on(a).swap(on(b));
    }

    bool reset(I32 a) {
        collapse(a, false);
        // What is left there is a Z, whose value the reset fixes.
        waiting_.clear();
        waiting_.swap(on(a));
        for (const U32 g : waiting_) groups_[g].here.erase(find(groups_[g], a));
        for (const U32 g : waiting_) join(g);
        return true;
    }

    bool measure(I32 a, bool x_basis, I64 record) {
        collapse(a, x_basis);
        // The measured operator has the value of the record just before the measurement.
        const Powers p = x_basis ? Powers{static_cast<U32>(gates_.q() - 1), 0} : Powers{0, 1};
        join(add({a, p}, Row{{}, {}, {{record, 1}}, 0}));
        return true;
    }

    // The rows by rising number.
    std::vector<Row> take() {
        for (const Group& group : groups_)
            for (const U32 number : group.rows) {
                rows_[number].here = group.here;
                rows_[number].phase = gates_.add(rows_[number].phase, group.phase);
            }
        std::vector<Row> out;
        out.reserve(rows_.size());
        for (size_t i = 0; i < rows_.size(); ++i)
            if (!gone_[i]) out.push_back(std::move(rows_[i]));
        return out;
    }

private:
    // The phase of a row is its own plus that of its group. Rows without a factor left are in no group.
    struct Group {
        std::vector<Place> here;
        std::vector<U32> rows;
        U32 phase = 0;
        bool used = false;
    };

    void release(U32 g) {
        groups_[g].here.clear();
        groups_[g].rows.clear();
        groups_[g].used = false;
        free_.push_back(g);
    }

    std::vector<U32>& on(I32 qudit) { return touching_[static_cast<size_t>(qudit)]; }

    // Adds a row with one factor and gives its group.
    U32 add(const Place& at, Row&& row) {
        const auto number = static_cast<U32>(rows_.size());
        rows_.push_back(std::move(row));
        gone_.push_back(0);
        U32 g = static_cast<U32>(groups_.size());
        if (free_.empty()) {
            groups_.emplace_back();
        } else {
            g = free_.back();
            free_.pop_back();
        }
        Group& group = groups_[g];
        group.here.assign(1, at);
        group.rows.assign(1, number);
        group.phase = 0;
        group.used = true;
        on(at.qudit).push_back(g);
        return g;
    }

    // Takes a group apart that has no factor left, or puts it to another one with the same product.
    void join(U32 g) {
        Group& group = groups_[g];
        if (!group.used) return;        // another one took it in
        if (group.here.empty()) {
            for (const U32 number : group.rows) rows_[number].phase = gates_.add(rows_[number].phase, group.phase);
            release(g);
            return;
        }
        for (const U32 h : on(group.here.front().qudit)) {
            if (h == g || groups_[h].here != group.here) continue;
            const bool larger = group.rows.size() > groups_[h].rows.size();
            const U32 from = larger ? h : g, to = larger ? g : h;
            Group &less = groups_[from], &more = groups_[to];
            const U32 shift = gates_.subtract(less.phase, more.phase);
            for (const U32 number : less.rows) {
                rows_[number].phase = gates_.add(rows_[number].phase, shift);
                more.rows.push_back(number);
            }
            for (const Place& p : less.here) drop(on(p.qudit), from);
            release(from);
            return;
        }
    }

    // Puts the groups with a factor on `a` or `b` into `waiting_`, each once.
    void either(I32 a, I32 b) {
        waiting_ = on(a);
        for (const U32 g : on(b))
            if (find(groups_[g], a) == groups_[g].here.end()) waiting_.push_back(g);
    }

    static std::vector<Place>::iterator find(Group& group, I32 qudit) {
        const auto at = std::lower_bound(group.here.begin(), group.here.end(), qudit, [](const Place& p, I32 q) { return p.qudit < q; });
        return at != group.here.end() && at->qudit == qudit ? at : group.here.end();
    }

    static void drop(std::vector<U32>& list, U32 number) {
        const auto at = std::find(list.begin(), list.end(), number);
        if (at == list.end()) return;
        *at = list.back();
        list.pop_back();
    }

    // Writes the factor of a group on a qudit.
    void place(U32 g, I32 qudit, const Powers& p, bool had) {
        std::vector<Place>& here = groups_[g].here;
        const auto at = std::lower_bound(here.begin(), here.end(), qudit, [](const Place& e, I32 q) { return e.qudit < q; });
        if (had && p) {
            at->powers = p;
        } else if (had) {
            here.erase(at);
            drop(on(qudit), g);
        } else if (p) {
            here.insert(at, {qudit, p});
            on(qudit).push_back(g);
        }
    }

    // Removes one row that doesn't commute with a Z or X collapse of a qudit: the shortest, and of those the lowest number.
    void collapse(I32 a, bool x_basis) {
        const auto part = [&](U32 g) { return x_basis ? find(groups_[g], a)->powers.z : find(groups_[g], a)->powers.x; };
        waiting_.clear();
        size_t least = ~size_t{0};
        U32 pivot = 0, home = 0;
        for (const U32 g : on(a)) {
            if (!part(g)) continue;
            waiting_.push_back(g);
            const size_t here = groups_[g].here.size();
            for (const U32 number : groups_[g].rows) {
                const size_t size = here + rows_[number].size();
                if (size < least || (size == least && number < pivot)) least = size, pivot = number, home = g;
            }
        }
        if (waiting_.empty()) return;
        Row taken = std::move(rows_[pivot]);
        gone_[pivot] = 1;
        taken.here = groups_[home].here;
        taken.phase = gates_.add(taken.phase, groups_[home].phase);
        drop(groups_[home].rows, pivot);
        const U32 inverse = gates_.inverse(part(home));
        for (const U32 g : waiting_) {
            Group& group = groups_[g];
            const U32 factor = gates_.times(gates_.negative(part(g)), inverse);
            before_.clear();
            for (const Place& p : taken.here) before_.push_back(find(group, p.qudit) != group.here.end());
            const U32 e = sums_.add(group.here, taken.here, factor);
            for (const U32 number : group.rows) sums_.finish(rows_[number], taken, factor, e);
            for (size_t i = 0; i < taken.here.size(); ++i) {
                const I32 qudit = taken.here[i].qudit;
                const bool now = find(group, qudit) != group.here.end();
                if (now && !before_[i]) on(qudit).push_back(g);
                if (!now && before_[i]) drop(on(qudit), g);
            }
        }
        for (const U32 g : waiting_)
            if (groups_[g].here.empty()) join(g);
    }

    const Gates& gates_;
    RowSums sums_;
    std::vector<Row> rows_;                     // `here` stays empty until `take`
    std::vector<char> gone_, before_;
    std::vector<Group> groups_;
    std::vector<U32> free_;                     // groups that nothing uses
    std::vector<std::vector<U32>> touching_;    // the groups with a factor on each qudit
    std::vector<U32> waiting_;
};

std::vector<Row> generator_rows(const CircuitCore& core, const std::vector<Level>& levels, const Gates& gates) {
    Generators state(gates, static_cast<size_t>(core.qudits()));
    Backwards<Generators> pass(core, levels, state);
    pass.walk(levels[0]);
    return state.take();
}

// The records that make given Paulis a flow, as sdim._flows.solve_flow_measurements finds them.
class Records {
public:
    Records(std::vector<Row>&& rows, const Gates& gates, size_t n) : gates_(gates), sums_(gates), rows_(std::move(rows)), pivots_(4 * n) {
        // Short rows first, so that the pivots stay short.
        std::vector<size_t> order(rows_.size()), sizes(rows_.size());
        std::iota(order.begin(), order.end(), size_t{0});
        for (size_t i = 0; i < rows_.size(); ++i) sizes[i] = rows_[i].size();
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return sizes[a] < sizes[b]; });
        Signals signals;
        for (const size_t i : order) {
            signals.check();
            U32 value = 0;
            const size_t where = reduce(rows_[i], value);
            if (where != kNowhere)
                pivots_[where] = {&rows_[i], gates_.inverse(value)};
            else if (rows_[i].phase && !constant_)
                constant_ = &rows_[i];
        }
    }

    // Whether records make the row nothing. They are minus those that it is left with.
    bool solve(Row& row) {
        U32 value = 0;
        if (reduce(row, value) != kNowhere) return false;
        if (row.phase && constant_)
            sums_.combine(row, *constant_, gates_.times(gates_.negative(row.phase), gates_.inverse(constant_->phase)));
        return !row.phase;
    }

private:
    static constexpr size_t kNowhere = ~size_t{0};

    // Takes pivots off until the first factor of the row has none, and gives its place and value.
    size_t reduce(Row& row, U32& value) {
        while (!row.here.empty() || !row.out.empty()) {
            const bool after = row.here.empty();
            const Place& first = after ? row.out.front() : row.here.front();
            const size_t where = 4 * static_cast<size_t>(first.qudit) + (after ? 2 : 0) + (first.powers.x ? 0 : 1);
            value = first.powers.x ? first.powers.x : first.powers.z;
            const auto& [pivot, inverse] = pivots_[where];
            if (!pivot) return where;
            sums_.combine(row, *pivot, gates_.times(gates_.negative(value), inverse));
        }
        return kNowhere;
    }

    const Gates& gates_;
    RowSums sums_;
    std::vector<Row> rows_;
    std::vector<std::pair<const Row*, U32>> pivots_;
    const Row* constant_ = nullptr;     // without a Pauli and with a phase: a measurement that always gives one value
};

bool readable(const CircuitCore& core, std::vector<Level>& levels) {
    const I64 q = core.dimension();
    return !core.in_loop() && q >= 2 && q < I64{1} << 31 && read_level(core, 0, core.rows(), levels) == 0;
}

}  // namespace

nb::object flows_hold(std::shared_ptr<const CircuitCore> core, nb::list flows, bool is_unsigned) {
    std::vector<Level> levels;
    if (!readable(*core, levels)) return nb::none();
    const I64 q = core->dimension();
    const auto n = static_cast<size_t>(core->qudits());
    Given given;
    if (!FlowReader(core->qudits(), q, levels[0].records).read(flows, given)) return nb::none();
    bool out = false;
    {
        nb::gil_scoped_release released;
        const size_t count = given.start.size();
        if (q != 2)
            out = hold(*core, levels, ListedFlows(given, n, q), is_unsigned);
        else if (count <= 64)
            out = hold(*core, levels, BitFlows<true>(given, n), is_unsigned);
        else
            out = hold(*core, levels, BitFlows<false>(given, n), is_unsigned);
    }
    return nb::bool_(out);
}

nb::object flow_generators(std::shared_ptr<const CircuitCore> core, nb::handle flow, nb::handle pauli) {
    std::vector<Level> levels;
    if (!readable(*core, levels)) return nb::none();
    const Gates gates(core->dimension());
    std::vector<Row> rows;
    {
        nb::gil_scoped_release released;
        rows = generator_rows(*core, levels, gates);
    }
    const SlotClass<3> flow_class(flow, {"input", "output", "records"}), pauli_class(pauli, {"dimension", "factors", "phase"});
    const nb::object nothing = made(PyTuple_New(0)), dimension = number(core->dimension());
    nb::object small[4];
    if (gates.q() == 2)
        for (U32 i = 0; i < 4; ++i) small[i] = numbers(i & 1, i >> 1);
    const auto product = [&](const std::vector<Place>& places, U32 phase) {
        const nb::object factors = made(PyDict_New()), power = number(phase);
        for (const Place& p : places) {
            const nb::object key = number(p.qudit), pair = gates.q() == 2 ? small[p.powers.x | p.powers.z << 1] : numbers(p.powers.x, p.powers.z);
            check(PyDict_SetItem(factors.ptr(), key.ptr(), pair.ptr()) == 0);
        }
        return pauli_class.make(nothing.ptr(), {dimension.ptr(), factors.ptr(), power.ptr()});
    };
    const nb::object out = made(PyList_New(0));
    for (const Row& row : rows) {
        const nb::object input = product(row.here, 0), output = product(row.out, gates.negative(row.phase)), records = made(PyDict_New());
        for (auto r = row.records.rbegin(); r != row.records.rend(); ++r) {
            const nb::object key = number(r->record), value = number(r->value);
            check(PyDict_SetItem(records.ptr(), key.ptr(), value.ptr()) == 0);
        }
        check(PyList_Append(out.ptr(), flow_class.make(nothing.ptr(), {input.ptr(), output.ptr(), records.ptr()}).ptr()) == 0);
    }
    return out;
}

nb::object solve_flows(std::shared_ptr<const CircuitCore> core, nb::list flows) {
    std::vector<Level> levels;
    if (!readable(*core, levels)) return nb::none();
    const Gates gates(core->dimension());
    const auto n = static_cast<size_t>(core->qudits());
    Given given;
    // The records of the flows don't count here. A flow with one that the circuit doesn't have is left to Python too.
    if (!FlowReader(core->qudits(), core->dimension(), levels[0].records).read(flows, given)) return nb::none();
    std::vector<Row> wanted(given.start.size());
    std::vector<char> solved(wanted.size());
    {
        nb::gil_scoped_release released;
        for (const Factor& f : given.input) wanted[f.flow].here.push_back({f.qudit, f.powers});
        for (const Factor& f : given.output) wanted[f.flow].out.push_back({f.qudit, f.powers});
        Records records(generator_rows(*core, levels, gates), gates, n);
        Signals signals;
        for (size_t f = 0; f < wanted.size(); ++f) {
            signals.check();
            Row& row = wanted[f];
            const auto by_qudit = [](const Place& p, const Place& r) { return p.qudit < r.qudit; };
            std::sort(row.here.begin(), row.here.end(), by_qudit);
            std::sort(row.out.begin(), row.out.end(), by_qudit);
            row.phase = gates.subtract(given.end[f], given.start[f]);
            solved[f] = records.solve(row);
        }
    }
    const nb::object out = made(PyList_New(0));
    for (size_t f = 0; f < wanted.size(); ++f) {
        nb::object one = nb::none();
        if (solved[f]) {
            one = made(PyDict_New());
            for (auto r = wanted[f].records.rbegin(); r != wanted[f].records.rend(); ++r) {
                const nb::object key = number(r->record), value = number(gates.negative(r->value));
                check(PyDict_SetItem(one.ptr(), key.ptr(), value.ptr()) == 0);
            }
        }
        check(PyList_Append(out.ptr(), one.ptr()) == 0);
    }
    return out;
}

}  // namespace sdim_native
