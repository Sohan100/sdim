// The time reverse of a circuit with its detectors, observables and chosen flows, for sdim._time_reverse. One walk from the end
// of the circuit carries their Paulis and writes the inverse gates. native/time-reverse.md describes it.
#include "time_reverse.hpp"

#include "circuit_store.hpp"
#include "flow_types.hpp"
#include "signal_checks.hpp"
#include "slot_objects.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

using namespace flow_types;

// Room that lists have from the start, so that a small circuit asks for memory a few times only.
constexpr size_t kRoom = 256;
// Loops of fewer rounds are walked round by round.
constexpr I64 kFewRounds = 8;

constexpr const char* kNames[kCoreMul + 1] = {"I",    "X",        "X_INV", "Z",      "Z_INV", "H",    "H_INV", "P",
                                              "P_INV", "CNOT",     "CNOT_INV", "CZ",  "CZ_INV", "SWAP", "M",    "M_X",
                                              "RESET", "",         "",      "",       "",      "TICK", "MUL"};
constexpr I32 inverse_of(I32 gate) { return gate >= 1 && gate <= 12 ? ((gate - 1) ^ 1) + 1 : gate; }

void check(bool done) {
    if (!done) throw nb::python_error();
}

// A row of the store with its operations in the object, which joins neighbours of one kind.
struct Item {
    I32 gate;
    I32 inner = -1;             // of a loop the number of its level
    I64 rounds = 0;             // of a loop
    I64 row = 0, first = 0;     // in the object: the row, and the first of its operations
    I64 count = 0;              // operations
    I32 head = 0;               // in the store
    I64 param = -1;
    bool own = false;
};

struct Level {
    std::vector<Item> items;
    I64 records = 0;            // of one round
    bool annotated = false;     // whether a detector or observable is in it
};

// Goes through the store and the object together.
class Levels {
public:
    Levels(const CircuitCore& core, const StoreView& view) : core_(core), view_(view) {}

    bool read() { return read(0, view_.count) == 0 && row_ == core_.rows() && !at_; }
    const Level& operator[](I32 i) const { return levels_[static_cast<size_t>(i)]; }

private:
    I32 read(I64 first, I64 end) {
        const auto self = static_cast<I32>(levels_.size());
        levels_.emplace_back();
        Level level;
        level.items.reserve(static_cast<size_t>(end - first));
        for (I64 r = first; r < end; ++r) {
            const StoreRow& row = view_.rows[r];
            Item item;
            item.gate = row.gate;
            if (row.gate == kLoopGate) {
                if (row.param > 0 && row.body > 0) {
                    if (at_ || row_ >= core_.rows() || core_.kind(row_).shape != CoreShape::loop || core_.rounds(row_) != row.param) return -1;
                    item.rounds = row.param;
                    const I64 last = row_ + 1 + core_.body(row_);
                    ++row_;
                    item.inner = read(r + 1, r + 1 + row.body);
                    if (item.inner < 0 || row_ != last || at_) return -1;
                    const Level& inner = levels_[static_cast<size_t>(item.inner)];
                    level.records += item.rounds * inner.records;
                    level.annotated = level.annotated || inner.annotated;
                    level.items.push_back(item);
                }
                r += row.body;
                continue;
            }
            item.count = row.end - view_.start(r);
            item.head = row.head;
            item.param = row.param;
            item.own = (row.kind & kOwnValues) != 0;
            if (row_ >= core_.rows() || (row.kind & kOddRow) || core_.kind(row_).gate != row.gate) return -1;
            item.row = row_;
            const I32 g = row.gate;
            const CoreShape shape = core_.kind(row_).shape;
            if (g == kCoreDetector || g == kCoreObservable || g == kCoreTick) {
                if (at_) return -1;
                for (I64 i = 0; i < item.count; ++i, ++row_)
                    if (row_ >= core_.rows() || core_.kind(row_).gate != g) return -1;
                level.annotated = level.annotated || g != kCoreTick;
            } else {
                const bool two = (g >= kCoreCnot && g <= kCoreSwap) || g == kCoreN2;
                if (g < 0 || g > kCoreMul || shape != (two ? CoreShape::two : CoreShape::one)) return -1;
                const I64 size = (core_.end(row_) - core_.start(row_)) / (two ? 2 : 1);
                item.first = at_;
                at_ += item.count;
                if (at_ > size) return -1;
                if (at_ == size) ++row_, at_ = 0;
                if (g == kCoreM || g == kCoreMX) level.records += item.count;
            }
            level.items.push_back(item);
        }
        levels_[static_cast<size_t>(self)] = std::move(level);
        return self;
    }

    const CircuitCore& core_;
    const StoreView& view_;
    std::vector<Level> levels_;
    I64 row_ = 0, at_ = 0;      // the next operation of the object
};

// Writes the operations of the reverse. Neighbours with one gate become one row. Rows wait here and go to the store together.
class Output {
public:
    Output(nb::handle store, nb::handle gate_data, nb::handle from, nb::handle copied)
        : writer_(store.ptr()), gate_data_(gate_data), copied_(copied), heads_(nb::borrow(store_slot(from.ptr(), store_slots.heads))),
          params_(nb::borrow(store_slot(from.ptr(), store_slots.params))),
          heads_out_(static_cast<size_t>(PyList_GET_SIZE(heads_.ptr())), -1), slots_(static_cast<size_t>(PyList_GET_SIZE(params_.ptr())), -1) {
        std::fill(std::begin(known_), std::end(known_), I64{-1});
        rows_.reserve(kRoom);
        qudits_.reserve(kRoom);
        targets_.reserve(kRoom);
    }

    bool ready() const { return writer_.ready(); }

    void gate(I32 g, I64 a, I64 b = 0) {
        if (g != gate_) {
            row(g, head(g), kNoParams, g >= kCoreCnot && g <= kCoreSwap ? kHasQudits | kHasTargets : kHasQudits);
            gate_ = g;
        }
        operation(a, b);
    }

    void tick() {
        row(kCoreTick, head(kCoreTick), kNoParams, 0);
        operation(0, 0);
    }

    void multiply(U32 factor, I64 a) {
        const auto [at, is_new] = factors_.try_emplace(factor, 0);
        if (is_new) {
            const nb::object value = made(PyLong_FromUnsignedLong(factor));
            at->second = writer_.param(value.ptr());
            check(at->second >= 0);
        }
        row(kCoreMul, head(kCoreMul), at->second, kHasQudits);
        operation(a, 0);
    }

    // Noise keeps the names and parameters that it has in the store.
    void noise(const Item& item, const I32* words) {
        I64& at = heads_out_[static_cast<size_t>(item.head)];
        if (at < 0) {
            PyObject* h = PyList_GET_ITEM(heads_.ptr(), item.head);
            at = writer_.head(part(h, 0), part(h, 1), part(h, 2), part(h, 3), part(h, 4), -1, part(h, 5));
            check(at >= 0);
        }
        const bool two = item.gate == kCoreN2;
        row(item.gate, at, item.param >= 0 ? param(item.param) : kNoParams, kHasQudits | (two ? kHasTargets : 0) | (item.own ? kOwnValues : 0));
        for (I64 i = item.count; i-- > 0;) operation(words[two ? 2 * i : i], two ? words[2 * i + 1] : 0);
    }

    // Gives the store what waits here.
    void flush() {
        gate_ = -1;
        if (rows_.empty()) return;
        check(writer_.append_rows(rows_.data(), static_cast<I64>(rows_.size()), qudits_.data(), targets_.data(), static_cast<I64>(qudits_.size())));
        rows_.clear();
        qudits_.clear();
        targets_.clear();
    }

    void open(I64 rounds) {
        flush();
        check(writer_.open_loop(rounds));
    }
    void close() {
        flush();
        check(writer_.close_loop());
    }

    // Whether the parameters of a detector or observable are its sum alone.
    bool plain_sum(const Item& item) const {
        PyObject* keys = part(PyList_GET_ITEM(heads_.ptr(), item.head), 4);
        if (PyTuple_GET_SIZE(keys) == 1) return is_expr(PyTuple_GET_ITEM(keys, 0));
        if (PyTuple_GET_SIZE(keys) || item.param < 0) return false;
        PyObject* params = PyList_GET_ITEM(params_.ptr(), item.param);
        PyObject *key = nullptr, *value = nullptr;
        Py_ssize_t at = 0;
        return PyDict_CheckExact(params) && PyDict_GET_SIZE(params) == 1 && PyDict_Next(params, &at, &key, &value) && is_expr(key);
    }

    // Detectors or observables with one head: number i has the records up to ends[i].
    void sums(const Item& item, const std::vector<I64>& records, const std::vector<I64>& values, const std::vector<I64>& ends, I64 q, I64 made_records) {
        const nb::object keys = made(PyTuple_New(1)), fixed = made(PyTuple_New(1));
        PyTuple_SET_ITEM(keys.ptr(), 0, made(PyUnicode_InternFromString("expr")).release().ptr());
        PyTuple_SET_ITEM(fixed.ptr(), 0, nb::none().release().ptr());
        PyObject* h = PyList_GET_ITEM(heads_.ptr(), item.head);
        const I64 at = writer_.head(part(h, 0), part(h, 1), part(h, 2), part(h, 3), keys.ptr(), -1, fixed.ptr());
        check(at >= 0);
        check(writer_.terms_rows(at, item.gate, records.data(), ends.data(), static_cast<I64>(ends.size()), q, made_records, values.data()));
    }

private:
    static PyObject* part(PyObject* head, Py_ssize_t i) { return PyTuple_GET_ITEM(head, i); }
    static bool is_expr(PyObject* key) { return PyUnicode_CheckExact(key) && PyUnicode_CompareWithASCIIString(key, "expr") == 0; }

    void row(I32 g, I64 head, I64 param, I32 kind) {
        if (rows_.size() >= 1 << 14) flush();
        gate_ = -1;
        rows_.push_back({g, static_cast<I32>(head), 0, param, kind, 0});
    }
    // One more operation of the last row.
    void operation(I64 a, I64 b) {
        qudits_.push_back(a);
        targets_.push_back(b);
        ++rows_.back().end;
    }

    I64 head(I32 g) {
        I64& at = known_[g];
        if (at < 0) {
            const nb::object id = made(PyLong_FromLong(g)), name = made(PyUnicode_InternFromString(kNames[g]));
            const nb::object keys = made(PyTuple_New(g == kCoreMul));
            if (g == kCoreMul) PyTuple_SET_ITEM(keys.ptr(), 0, made(PyUnicode_InternFromString("a")).release().ptr());
            at = writer_.head(gate_data_.ptr(), id.ptr(), name.ptr(), name.ptr(), keys.ptr());
            check(at >= 0);
        }
        return at;
    }

    I64 param(I64 slot) {
        I64& at = slots_[static_cast<size_t>(slot)];
        if (at < 0) {
            nb::object value = nb::borrow(PyList_GET_ITEM(params_.ptr(), slot));
            if (!fixed(value.ptr())) value = made(PyObject_CallOneArg(copied_.ptr(), value.ptr()));
            at = writer_.param(value.ptr());
            check(at >= 0);
        }
        return at;
    }

    // Whether nobody can change a value.
    static bool fixed(PyObject* value) {
        if (PyUnicode_CheckExact(value) || PyFloat_CheckExact(value) || PyLong_CheckExact(value) || value == Py_None) return true;
        if (!PyTuple_CheckExact(value)) return false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(value); ++i)
            if (!fixed(PyTuple_GET_ITEM(value, i))) return false;
        return true;
    }

    StoreWriter writer_;
    nb::handle gate_data_, copied_;
    nb::object heads_, params_;                 // of the store that is reversed
    I64 known_[kCoreMul + 1];                   // the heads of the gates
    std::vector<I64> heads_out_, slots_;        // where the heads and parameters of the store are in the new one, or -1
    std::unordered_map<U32, I64> factors_;
    I32 gate_ = -1;                             // of the last row, if more operations can join it
    std::vector<StoreRow> rows_;                // that wait, each with its number of operations as `end`
    std::vector<I64> qudits_, targets_;
};

// The terms of the records in front of the walk. Those of the nearest records are found by number in a ring, the others in a map.
class Terms {
public:
    struct Term {
        U32 target, value;
    };

    explicit Terms(I64 records) : ring_(static_cast<size_t>(std::bit_ceil(static_cast<U64>(std::clamp<I64>(records, 1, kNear)))), -1) { nodes_.reserve(kRoom); }

    // `front` is the number of records in front of the walk, and `record` one of them.
    void add(I64 front, I64 record, U32 target, U32 value) {
        I64& first = front - record <= static_cast<I64>(ring_.size()) ? slot(record) : far_.try_emplace(record, -1).first->second;
        nodes_.push_back({{target, value}, first});
        first = static_cast<I64>(nodes_.size()) - 1;
        ++size_;
    }

    // Takes the terms of the record next to the walk out, by rising target. Terms of one target are added up, and left out if
    // they cancel. Gives whether there was a term with a coefficient other than 0.
    bool take(I64 record, const Gates& gates, std::vector<Term>& out) {
        out.clear();
        if (!size_) return false;
        I64& first = slot(record);
        list(first, out);
        first = -1;
        if (!far_.empty()) {
            const auto found = far_.find(record);
            if (found != far_.end()) {
                list(found->second, out);
                far_.erase(found);
            }
        }
        size_ -= out.size();
        if (!size_) nodes_.clear();
        if (out.size() > 1) std::sort(out.begin(), out.end(), [](const Term& a, const Term& b) { return a.target < b.target; });
        bool named = false;
        for (const Term& term : out) named |= term.value != 0;
        size_t kept = 0;
        for (size_t i = 0; i < out.size();) {
            Term sum = out[i++];
            for (; i < out.size() && out[i].target == sum.target; ++i) sum.value = gates.add(sum.value, out[i].value);
            if (sum.value) out[kept++] = sum;
        }
        out.resize(kept);
        return named;
    }

    size_t size() const { return size_; }
    // The last record with a term, or -1.
    I64 last(I64 front) {
        I64 out = -1;
        for (const auto& entry : far_) out = std::max(out, entry.first);
        for (I64 record = front - 1; record > out && front - record <= static_cast<I64>(ring_.size()); --record)
            if (slot(record) >= 0) return record;
        return out;
    }

private:
    static constexpr I64 kNear = 4096;
    struct Node {
        Term term;
        I64 next;
    };

    I64& slot(I64 record) { return ring_[static_cast<size_t>(record) & (ring_.size() - 1)]; }
    void list(I64 at, std::vector<Term>& out) const {
        for (; at >= 0; at = nodes_[static_cast<size_t>(at)].next) out.push_back(nodes_[static_cast<size_t>(at)].term);
    }

    std::vector<I64> ring_;     // the number of the first node of a record, or -1
    std::unordered_map<I64, I64> far_;
    std::vector<Node> nodes_;
    size_t size_ = 0;
};

class Reversal {
public:
    Reversal(const CircuitCore& core, const Levels& levels, const Given& given, Output& out, bool keep_measurements)
        : core_(core), levels_(levels), given_(given), out_(out), gates_(core.dimension()), keep_(keep_measurements),
          at_(static_cast<size_t>(core.qudits())), record_(levels[0].records), detector_(core.totals().detectors),
          observable_(core.totals().observables), detectors_(detector_), first_flow_(detector_ + observable_), terms_(record_) {
        reads_.reserve(kRoom);
        order_.reserve(kRoom);
        for (Entries* list : {&first_, &second_}) list->reserve(8);
        for (const Factor& f : given.output) at_[static_cast<size_t>(f.qudit)].push_back({target_of(f.flow), f.powers});
        for (const flow_types::Term& t : given.terms) terms_.add(record_, t.record, target_of(t.flow), t.value);
    }

    // False where Python has to answer.
    bool run() {
        if (!walk(levels_[0])) return false;
        out_.flush();
        return starts() && annotate();
    }

    // {record: value} for each flow.
    nb::object records() {
        nb::object list = made(PyList_New(static_cast<Py_ssize_t>(given_.start.size())));
        for (size_t f = 0; f < given_.start.size(); ++f) {
            const nb::object dict = made(PyDict_New());
            const size_t target = static_cast<size_t>(first_flow_) + f;
            for (I64 i = ends_[target]; i < ends_[target + 1];) {
                const I64 record = sorted_[static_cast<size_t>(i)].record;
                U32 sum = 0;
                for (; i < ends_[target + 1] && sorted_[static_cast<size_t>(i)].record == record; ++i) sum = gates_.add(sum, sorted_[static_cast<size_t>(i)].value);
                if (!sum) continue;
                const nb::object key = made(PyLong_FromLongLong(record)), value = made(PyLong_FromUnsignedLong(sum));
                check(PyDict_SetItem(dict.ptr(), key.ptr(), value.ptr()) == 0);
            }
            PyList_SET_ITEM(list.ptr(), static_cast<Py_ssize_t>(f), nb::object(dict).release().ptr());
        }
        return list;
    }

private:
    struct Entry {
        U32 target;
        Powers powers;
        bool operator==(const Entry&) const = default;
    };
    using Entries = std::vector<Entry>;

    // A record of the reverse that a target needs.
    struct Read {
        I64 record;
        U32 target, value;
    };

    struct Mark {
        std::vector<Entries> at;
        size_t reads = 0, terms = 0;
    };

    U32 target_of(U32 flow) const { return static_cast<U32>(first_flow_) + flow; }
    Entries& on(I32 qudit) { return at_[static_cast<size_t>(qudit)]; }

    bool walk(const Level& level) {
        for (auto item = level.items.rbegin(); item != level.items.rend(); ++item) {
            if ((++steps_ & 1023) == 0) signals_.check();
            if (item->inner >= 0 ? !loop(levels_[item->inner], item->rounds) : !step(*item)) return false;
        }
        return true;
    }

    // Rounds that leave every Pauli as it was, and that nothing needs a record of, are alike and become a loop of the reverse.
    bool loop(const Level& body, I64 rounds) {
        const bool look = rounds >= kFewRounds && !body.annotated;
        I64 left = rounds, power = 1, since = 0;
        Mark mark;
        const auto set = [&] { mark.at = at_, mark.reads = reads_.size(), mark.terms = terms_.size(), since = 0; };
        if (look) set();
        while (left > 0) {
            if (!walk(body)) return false;
            --left;
            if (!look || !left) continue;
            ++since;
            if (mark.reads == reads_.size() && mark.terms == terms_.size() && mark.at == at_) {
                // The rounds in front of the next record that something names.
                const I64 free = body.records && terms_.size() ? std::min(left, (record_ - 1 - terms_.last(record_)) / body.records) : left;
                const I64 times = free / since;
                if (times > 1) {
                    out_.open(times);
                    const I64 before = made_;
                    for (I64 i = 0; i < since; ++i)
                        if (!walk(body)) return false;
                    out_.close();
                    made_ += (times - 1) * (made_ - before);
                    record_ -= (times - 1) * since * body.records;
                    left -= times * since;
                }
                set();
                power = 1;
            } else if (since == power) {
                set();
                power *= 2;
            }
        }
        return true;
    }

    bool step(const Item& item) {
        const I32 g = item.gate;
        if (g == kCoreTick) {
            for (I64 i = 0; i < item.count; ++i) out_.tick();
            return true;
        }
        if (g == kCoreDetector || g == kCoreObservable) return annotation(item);
        const CoreKind& kind = core_.kind(item.row);
        const bool two = kind.shape == CoreShape::two;
        const I32* w = core_.words() + core_.start(item.row) + item.first * (two ? 2 : 1);
        if (g == kCoreN1 || g == kCoreN2) {
            out_.noise(item, w);
            return true;
        }
        for (I64 i = item.count; i-- > 0;) {
            if (two) {
                const I32 a = w[2 * i], b = w[2 * i + 1];
                if (g == kCoreSwap)
                    on(a).swap(on(b));
                else
                    carry(g, on(a), on(b));
                out_.gate(inverse_of(g), a, b);
            } else if (g == kCoreM || g == kCoreMX) {
                if (!measure(w[i], g)) return false;
            } else if (g == kCoreReset) {
                Entries& here = on(w[i]);
                for (const Entry& e : here) {
                    if (e.powers.x) return false;
                    reads_.push_back({made_, e.target, e.powers.z});
                }
                here.clear();
                out_.gate(kCoreM, w[i]);
                ++made_;
            } else {
                if (g != 0)
                    for (Entry& e : on(w[i])) gates_.one(kind, e.powers);
                if (g == kCoreMul)
                    out_.multiply(kind.inverse, w[i]);
                else
                    out_.gate(inverse_of(g), w[i]);
            }
        }
        return true;
    }

    void carry(I32 gate, Entries& here, Entries& there) {
        if (here.empty() && there.empty()) return;
        first_.clear();
        second_.clear();
        size_t i = 0, j = 0;
        while (i < here.size() || j < there.size()) {
            const U64 u = i < here.size() ? here[i].target : ~U64{0}, v = j < there.size() ? there[j].target : ~U64{0};
            const auto target = static_cast<U32>(std::min(u, v));
            Powers p = u <= v ? here[i++].powers : Powers{}, r = v <= u ? there[j++].powers : Powers{};
            gates_.two(gate, p, r);
            if (p) first_.push_back({target, p});
            if (r) second_.push_back({target, r});
        }
        here.swap(first_);
        there.swap(second_);
    }

    bool measure(I32 a, I32 gate) {
        const bool x_basis = gate == kCoreMX;
        Entries& here = on(a);
        for (const Entry& e : here)
            if (x_basis ? e.powers.z : e.powers.x) return false;
        const bool named = terms_.take(--record_, gates_, used_);
        const bool reset = named && here.empty() && !keep_;
        if (!used_.empty()) {
            first_.clear();
            size_t i = 0, j = 0;
            while (i < here.size() || j < used_.size()) {
                const U64 u = i < here.size() ? here[i].target : ~U64{0}, v = j < used_.size() ? used_[j].target : ~U64{0};
                Entry e{static_cast<U32>(std::min(u, v)), {}};
                if (u <= v) e.powers = here[i++].powers;
                if (v <= u) {
                    const U32 value = used_[j++].value;
                    if (x_basis)
                        e.powers.x = gates_.subtract(e.powers.x, value);
                    else
                        e.powers.z = gates_.add(e.powers.z, value);
                    if (!reset) reads_.push_back({made_, e.target, gates_.negative(value)});
                }
                if (e.powers) first_.push_back(e);
            }
            here.swap(first_);
        }
        if (reset) {
            out_.gate(kCoreReset, a);
            if (x_basis) out_.gate(5, a);
        } else {
            out_.gate(gate, a);
            ++made_;
        }
        return true;
    }

    // The rows of a detector hold its records and, for some shapes, their coefficients.
    bool annotation(const Item& item) {
        if (!out_.plain_sum(item)) return false;
        const bool observable = item.gate == kCoreObservable;
        for (I64 r = item.row + item.count; r-- > item.row;) {
            const CoreShape shape = core_.kind(r).shape;
            const auto target = static_cast<U32>(observable ? detectors_ + --observable_ : --detector_);
            const I32* w = core_.words() + core_.start(r);
            const I64 words = core_.end(r) - core_.start(r);
            if (shape != CoreShape::records && shape != CoreShape::terms) return false;
            const bool terms = shape == CoreShape::terms;
            for (I64 i = 0; i < words; i += terms ? 2 : 1) {
                const I64 record = record_ + w[i];
                if (record < 0 || w[i] >= 0) return false;
                terms_.add(record_, record, target, terms ? static_cast<U32>(w[i + 1]) : 1);
            }
            order_.push_back(&item);
        }
        return true;
    }

    // Whether only the flows are left at the start, each with its input.
    bool starts() const {
        size_t left = 0;
        for (const Entries& here : at_) left += here.size();
        if (left != given_.input.size()) return false;
        for (const Factor& f : given_.input) {
            const Entries& here = at_[static_cast<size_t>(f.qudit)];
            const U32 target = target_of(f.flow);
            const auto found = std::lower_bound(here.begin(), here.end(), target, [](const Entry& e, U32 t) { return e.target < t; });
            if (found == here.end() || found->target != target || !(found->powers == f.powers)) return false;
        }
        return true;
    }

    // Sorts the reads by target and writes the detectors and observables in their old order.
    bool annotate() {
        const size_t targets = static_cast<size_t>(first_flow_) + given_.start.size();
        ends_.assign(targets + 2, 0);
        for (const Read& r : reads_) ++ends_[r.target + size_t{2}];
        for (size_t t = 2; t < ends_.size(); ++t) ends_[t] += ends_[t - 1];
        sorted_.resize(reads_.size());
        for (const Read& r : reads_) sorted_[static_cast<size_t>(ends_[r.target + size_t{1}]++)] = r;
        std::vector<I64> records, values, ends;
        for (std::vector<I64>* list : {&records, &values, &ends}) list->reserve(kRoom);
        size_t detector = 0, observable = static_cast<size_t>(detectors_);
        for (size_t i = order_.size(); i;) {
            const Item& first = *order_[i - 1];
            records.clear();
            values.clear();
            ends.clear();
            for (; i && order_[i - 1]->gate == first.gate && order_[i - 1]->head == first.head; --i) {
                const size_t target = first.gate == kCoreObservable ? observable++ : detector++;
                for (I64 k = ends_[target]; k < ends_[target + 1]; ++k) {
                    records.push_back(sorted_[static_cast<size_t>(k)].record - made_);
                    values.push_back(sorted_[static_cast<size_t>(k)].value);
                }
                ends.push_back(static_cast<I64>(records.size()));
            }
            out_.sums(first, records, values, ends, core_.dimension(), made_);
        }
        return true;
    }

    const CircuitCore& core_;
    const Levels& levels_;
    const Given& given_;
    Output& out_;
    Gates gates_;
    const bool keep_;
    std::vector<Entries> at_;           // for each qudit the targets with a factor there, by rising number
    I64 record_, made_ = 0;             // records in front of here, and records of the reverse so far
    I64 detector_, observable_;         // in front of here
    const I64 detectors_, first_flow_;
    Terms terms_;
    std::vector<Terms::Term> used_;
    std::vector<Read> reads_, sorted_;
    std::vector<I64> ends_;             // the reads of target t are sorted_[ends_[t]] to sorted_[ends_[t + 1]]
    std::vector<const Item*> order_;    // the detectors and observables, from the last one
    Entries first_, second_;
    SignalChecks signals_;
    size_t steps_ = 0;
};

}  // namespace

nb::object time_reverse(std::shared_ptr<const CircuitCore> core, nb::handle store, nb::handle out, nb::handle gate_data, nb::list flows,
                        bool keep_measurements, nb::handle copied) {
    const I64 q = core->dimension();
    if (core->in_loop() || q >= I64{1} << 31) return nb::none();
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    Levels levels(*core, view);
    if (!levels.read()) return nb::none();
    const I64 targets = core->totals().detectors + core->totals().observables + static_cast<I64>(flows.size());
    if (targets >= I64{1} << 31) return nb::none();
    Given given;
    if (!FlowReader(core->qudits(), q, levels[0].records).read(flows, given)) return nb::none();
    Output output(out, gate_data, store, copied);
    if (!output.ready()) return nb::none();
    Reversal reversal(*core, levels, given, output, keep_measurements);
    if (!reversal.run()) return nb::none();
    return reversal.records();
}

}  // namespace sdim_native
