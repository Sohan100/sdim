// The loops of a circuit's flat arrays (native/circuit-store.md): writing them out, and joining the calls
// of circuits that share their instructions.  sdim.circuit._OperationStore has the same in Python
// (_unfold, _slice, _put_calls and the first case of join).
#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

#include "circuit_store.hpp"
#include "compile.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {

namespace {

constexpr std::int64_t kMaxOperands = std::int64_t{1} << 60;

nb::object take(PyObject* made) {
    if (made == nullptr) throw nb::python_error();
    return nb::steal(made);
}

nb::object bytes_of(std::int64_t size) {
    return take(PyByteArray_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(size)));
}

template <class T>
T* data_of(const nb::object& buffer) {
    return reinterpret_cast<T*>(PyByteArray_AS_STRING(buffer.ptr()));
}

void copy_bytes(void* to, const void* from, std::int64_t size) {
    if (size > 0) std::memcpy(to, from, static_cast<std::size_t>(size));
}

void set_slot(PyObject* store, Py_ssize_t offset, const nb::object& value) {
    PyObject*& slot = store_slot(store, offset);
    PyObject* old = slot;
    slot = Py_NewRef(value.ptr());
    Py_XDECREF(old);
}

bool is_dict(PyObject* params, std::int64_t slot) {
    return slot >= 0 && slot < PyList_GET_SIZE(params) && PyDict_CheckExact(PyList_GET_ITEM(params, slot));
}

nb::object index_object(std::int64_t v) { return take(PyLong_FromLongLong(v)); }

// Makes a list of exact type list shorter, without an allocation, so that it cannot fail.
void cut(PyObject* list, Py_ssize_t size) {
    while (PyList_GET_SIZE(list) > size) {
        const Py_ssize_t last = PyList_GET_SIZE(list) - 1;
        PyObject* item = PyList_GET_ITEM(list, last);
        Py_SET_SIZE(list, last);
        Py_DECREF(item);
    }
}

// Takes the nodes from `nodes` on and the rows from `rows` on out of a store, after a join that failed. No step
// allocates or shrinks memory, so that this works also while there is none.
void cut_store(PyObject* store, Py_ssize_t nodes, std::int64_t rows) {
    for (const Py_ssize_t offset : {store_slots.nodes, store_slots.starts}) {
        PyObject* list = store_slot(store, offset);
        if (list != nullptr && PyList_CheckExact(list)) cut(list, nodes);
    }
    PyObject *array = store_slot(store, store_slots.rows), *odd = store_slot(store, store_slots.odd);
    const auto size = static_cast<Py_ssize_t>(rows * static_cast<std::int64_t>(sizeof(StoreRow)));
    if (array != nullptr && PyByteArray_CheckExact(array) && PyByteArray_GET_SIZE(array) > size) {
        Py_SET_SIZE(array, size);
        PyByteArray_AS_STRING(array)[size] = '\0';
    }
    if (odd == nullptr || !PyDict_CheckExact(odd)) return;
    for (bool found = true; found;) {
        found = false;
        Py_ssize_t at = 0;
        PyObject *key = nullptr, *value = nullptr;
        while (!found && PyDict_Next(odd, &at, &key, &value)) {
            std::int64_t row = 0;
            found = instruction_int64(key, row) && row >= rows;
        }
        if (!found) return;
        const nb::object held = nb::borrow(key);
        if (PyDict_DelItem(odd, held.ptr()) < 0) {
            PyErr_Clear();
            return;
        }
    }
}

// Enters a node that starts at row `at` in nodes, starts and leaves. Takes it out again if it is destroyed
// before keep(), which an allocation that fails in between does.
class NewNode {
public:
    // `rows` is the number of rows that the store has now.
    NewNode(PyObject* store, const nb::object& leaf, const nb::object& at, std::int64_t rows)
        : store_(nb::borrow(store)), rows_(rows), nodes_(nb::borrow(store_slot(store, store_slots.nodes))), starts_(nb::borrow(store_slot(store, store_slots.starts))),
          leaves_(nb::borrow(store_slot(store, store_slots.leaves))), key_(take(PyLong_FromVoidPtr(leaf.ptr()))),
          size_(PyList_GET_SIZE(nodes_.ptr())) {
        const int held = PyDict_Contains(leaves_.ptr(), key_.ptr());
        if (held < 0) throw nb::python_error();
        fresh_ = held == 0;
        if (PyDict_SetItem(leaves_.ptr(), key_.ptr(), leaf.ptr()) < 0 || PyList_Append(starts_.ptr(), at.ptr()) < 0
            || PyList_Append(nodes_.ptr(), leaf.ptr()) < 0) {
            nb::python_error error;
            undo();
            throw error;
        }
    }
    ~NewNode() {
        if (!kept_) undo();
    }
    NewNode(const NewNode&) = delete;
    NewNode& operator=(const NewNode&) = delete;

    void keep() { kept_ = true; }

private:
    void undo() {
        cut_store(store_.ptr(), size_, rows_);
        if (fresh_ && PyDict_DelItem(leaves_.ptr(), key_.ptr()) < 0) PyErr_Clear();
    }

    nb::object store_;
    std::int64_t rows_;
    nb::object nodes_, starts_, leaves_, key_;
    Py_ssize_t size_;
    bool fresh_ = false, kept_ = false;
};

// The tuple of the odd row b.
PyObject* odd_tuple(PyObject* odd, std::int64_t b) {
    const nb::object index = index_object(b);
    PyObject* held = PyDict_GetItemWithError(odd, index.ptr());
    if (held == nullptr) {
        if (PyErr_Occurred()) throw nb::python_error();
        throw nb::value_error("an odd row without its tuple");
    }
    return held;
}

// The records that an odd call leaves: one per qudit of M (14) and M_X (15).
std::int64_t odd_records(PyObject* block) {
    if (!PyTuple_CheckExact(block) || PyTuple_GET_SIZE(block) < 3) return 0;
    std::int64_t gate = 0;
    if (!instruction_int64(PyTuple_GET_ITEM(block, 2), gate) || (gate != 14 && gate != 15)) return 0;
    const Py_ssize_t n = PyObject_Size(PyTuple_GET_ITEM(block, 0));
    if (n < 0) throw nb::python_error();
    return n;
}

// The call of an odd row in another round, with lists and a dict of its own.
nb::object odd_copy(PyObject* block) {
    const Py_ssize_t n = PyTuple_GET_SIZE(block);
    nb::object made = take(PyTuple_New(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* x = PyTuple_GET_ITEM(block, i);
        PyObject* own = i < 4 && PyList_CheckExact(x) ? PyList_GetSlice(x, 0, PyList_GET_SIZE(x))
                        : i == 4 && PyDict_CheckExact(x) ? PyDict_Copy(x) : Py_NewRef(x);
        if (own == nullptr) throw nb::python_error();
        PyTuple_SET_ITEM(made.ptr(), i, own);
    }
    return made;
}

struct OpenLoop {
    std::int64_t row, last;         // the loop's row and the last row of its body
    std::int64_t round, times;
    std::int64_t copy, scope;       // of the code around it
    std::int64_t copies;            // how many copies of a call the code around it has
    bool shared;
};

// _OperationStore._unfold: (rows, qudits, targets, params, odd, terms, term_ends, covered, taken) with the
// loops written out.  Changes nothing in the store.
nb::object store_unfold(nb::handle store, std::int64_t covered, std::int64_t taken) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    const std::int64_t count = view.count;
    PyObject* old_odd = store_slot(store.ptr(), store_slots.odd);
    if (old_odd == nullptr || !PyDict_CheckExact(old_odd)) throw nb::type_error("not the arrays of an _OperationStore");
    for (std::int64_t b = 0; b < count; ++b) {
        const StoreRow& row = view.rows[b];
        if (row.end < view.start(b)) throw nb::value_error("the rows of an _OperationStore are not in order");
        if (row.gate == kLoopGate && (row.body < 0 || row.body > count - b - 1 || row.param < 0))
            throw nb::value_error("a loop of the circuit is not closed");
        if (row.gate != kLoopGate && row.param < -1 && -2 - row.param >= view.term_blocks && !(row.kind & kOddRow))
            throw nb::value_error("a row without its terms");
    }

    // The rows and operands that the calls before a loop's end add up to, the loops written out.
    std::vector<std::int64_t> written(static_cast<std::size_t>(count), 0);      // per loop, of one round
    std::int64_t total_rows = 0, total_operands = 0;
    {
        struct Frame { std::int64_t row, last, times, rows, operands; };
        std::vector<Frame> stack{{-1, count - 1, 1, 0, 0}};
        for (std::int64_t b = 0;; ++b) {
            while (stack.size() > 1 && b > stack.back().last) {
                const Frame done = stack.back();
                stack.pop_back();
                written[static_cast<std::size_t>(done.row)] = done.rows;
                Frame& outer = stack.back();
                const bool many = (done.rows && done.times > (kMaxRows - outer.rows) / done.rows)
                                  || (done.operands && done.times > (kMaxOperands - 1 - outer.operands) / done.operands);
                if (many) {
                    PyErr_SetString(PyExc_OverflowError,
                                    "the loops of the circuit hold too many operations to write them out");
                    throw nb::python_error();
                }
                outer.rows += done.rows * done.times;
                outer.operands += done.operands * done.times;
            }
            if (b >= count) break;
            const StoreRow& row = view.rows[b];
            if (row.gate == kLoopGate) {
                stack.push_back({b, b + row.body, row.param, 0, 0});
            } else {
                ++stack.back().rows;
                stack.back().operands += row.end - view.start(b);
            }
        }
        total_rows = stack.back().rows;
        total_operands = stack.back().operands;
    }

    nb::object rows = bytes_of(total_rows * static_cast<std::int64_t>(sizeof(StoreRow)));
    nb::object qudits = bytes_of(total_operands * 8), targets = bytes_of(total_operands * 8);
    nb::object params = take(PyList_GetSlice(view.params, 0, PyList_GET_SIZE(view.params)));
    nb::object odd = take(PyDict_New());
    auto* to = data_of<StoreRow>(rows);
    auto *q = data_of<char>(qudits), *t = data_of<char>(targets);
    // The arrays can move once Python code runs, which the copies below do.  These hold them.
    const nb::object held_rows = nb::borrow(store_slot(store.ptr(), store_slots.rows)),
                     held_qudits = nb::borrow(store_slot(store.ptr(), store_slots.qudits)),
                     held_targets = nb::borrow(store_slot(store.ptr(), store_slots.targets)),
                     held_terms = nb::borrow(store_slot(store.ptr(), store_slots.terms)),
                     held_ends = nb::borrow(store_slot(store.ptr(), store_slots.term_ends)),
                     held_odd = nb::borrow(old_odd);
    const auto *old_q = data_of<char>(held_qudits), *old_t = data_of<char>(held_targets);

    std::vector<std::int64_t> pairs, pair_ends;     // the new terms, after the old ones
    const std::int64_t old_pairs = view.term_blocks ? view.term_ends[view.term_blocks - 1] : 0;
    std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> slots;        // (slot, copy): the copy's slot
    std::map<std::pair<PyObject*, std::int64_t>, nb::object> tuples;
    std::vector<OpenLoop> stack;
    std::int64_t copy = 0, copies = 1, scope = 0, records = 0, at = 0, end = 0;
    std::int64_t new_covered = 0, new_taken = 0;
    std::int64_t b = 0;
    while (true) {
        while (!stack.empty() && b > stack.back().last) {
            OpenLoop& loop = stack.back();
            if (++loop.round < loop.times) {
                if (loop.shared) scope = records;
                else copy = loop.copy + loop.round * loop.copies;
                b = loop.row + 1;
            } else {
                copy = loop.copy;
                copies = loop.copies;
                scope = loop.scope;
                stack.pop_back();
            }
        }
        // The first covered rows and the first taken ones are whole loops, so they end outside of any.
        if (stack.empty()) {
            if (b <= covered) new_covered = at;
            if (b <= taken) new_taken = at;
        }
        if (b >= count) break;
        const StoreRow row = view.rows[b];
        if (row.gate == kLoopGate) {
            if (row.param == 0 || written[static_cast<std::size_t>(b)] == 0) {
                b += row.body + 1;
                continue;
            }
            const bool shared = row.kind & kSharedRounds;
            stack.push_back({b, b + row.body, 0, row.param, copy, scope, copies, shared});
            if (shared) scope = records;
            else copies *= row.param;
            ++b;
            continue;
        }
        const std::int64_t from = view.start(b), n = row.end - from;
        copy_bytes(q + 8 * end, old_q + 8 * from, 8 * n);
        copy_bytes(t + 8 * end, old_t + 8 * from, 8 * n);
        end += n;
        StoreRow made = row;
        made.end = end;
        std::int64_t measured = row.gate == 14 || row.gate == 15 ? n : 0;
        if (row.kind & kOddRow) {
            PyObject* block = odd_tuple(held_odd.ptr(), b);
            measured = odd_records(block);
            nb::object own = nb::borrow(block);
            if (copy) {
                nb::object& known = tuples[{block, copy}];
                if (!known.is_valid()) known = odd_copy(block);
                own = known;
            }
            const nb::object index = index_object(at);
            if (PyDict_SetItem(odd.ptr(), index.ptr(), own.ptr()) < 0) throw nb::python_error();
        } else if (row.param <= -2 && (row.kind & kAbsoluteTerms)) {
            const std::int64_t block = -2 - row.param;
            for (std::int64_t i = block ? view.term_ends[block - 1] : 0; i < view.term_ends[block]; ++i) {
                std::int64_t record = view.terms[2 * i];
                if (record < 0) record += records - scope;
                if (record < 0) throw nb::value_error("a sum of records in a loop looks back past the first record of the circuit");
                pairs.push_back(record);
                pairs.push_back(view.terms[2 * i + 1]);
            }
            made.param = -2 - view.term_blocks - static_cast<std::int64_t>(pair_ends.size());
            pair_ends.push_back(old_pairs + static_cast<std::int64_t>(pairs.size() / 2));
        } else if (copy && is_dict(params.ptr(), row.param)) {
            // A dict belongs to one copy of the call.
            const auto [known, fresh] = slots.try_emplace({row.param, copy}, PyList_GET_SIZE(params.ptr()));
            if (fresh) {
                const nb::object own = take(PyDict_Copy(PyList_GET_ITEM(params.ptr(), row.param)));
                if (PyList_Append(params.ptr(), own.ptr()) < 0) throw nb::python_error();
            }
            made.param = known->second;
        }
        to[at++] = made;
        records += measured;
        ++b;
    }

    nb::object terms = nb::borrow(held_terms), term_ends = nb::borrow(held_ends);
    if (!pair_ends.empty()) {
        terms = bytes_of(16 * old_pairs + static_cast<std::int64_t>(pairs.size()) * 8);
        copy_bytes(data_of<char>(terms), view.terms, 16 * old_pairs);
        copy_bytes(data_of<char>(terms) + 16 * old_pairs, pairs.data(), static_cast<std::int64_t>(pairs.size()) * 8);
        term_ends = bytes_of(8 * (view.term_blocks + static_cast<std::int64_t>(pair_ends.size())));
        copy_bytes(data_of<char>(term_ends), view.term_ends, 8 * view.term_blocks);
        copy_bytes(data_of<char>(term_ends) + 8 * view.term_blocks, pair_ends.data(),
                   8 * static_cast<std::int64_t>(pair_ends.size()));
    }
    return nb::make_tuple(rows, qudits, targets, params, odd, terms, term_ends, new_covered, new_taken);
}

// What a store of some rows of another one holds.
struct Slice {
    nb::object rows, qudits, targets, terms, ends, heads, params, odd;
    bool folded = false;
};

// The rows start to stop of a store, whole loops, with the heads, params and terms they use.
Slice slice_of(nb::handle store, std::int64_t start, std::int64_t stop) {
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    if (start < 0 || start > stop || stop > view.count) throw nb::index_error("row out of range");
    const std::int64_t first = view.start(start), last = stop > start ? view.rows[stop - 1].end : first;
    const std::int64_t n = stop - start;
    nb::object rows = bytes_of(n * static_cast<std::int64_t>(sizeof(StoreRow)));
    nb::object qudits = take(PyByteArray_FromStringAndSize(
        PyByteArray_AS_STRING(store_slot(store.ptr(), store_slots.qudits)) + 8 * first, 8 * (last - first)));
    nb::object targets = take(PyByteArray_FromStringAndSize(
        PyByteArray_AS_STRING(store_slot(store.ptr(), store_slots.targets)) + 8 * first, 8 * (last - first)));
    nb::object heads;
    auto* to = data_of<StoreRow>(rows);
    copy_bytes(to, view.rows + start, n * static_cast<std::int64_t>(sizeof(StoreRow)));
    bool folded = false, any_odd = false;
    // The slots, blocks and heads that the rows use, in order, as in Python.
    std::vector<std::int64_t> slots, blocks, used_heads;
    const bool whole = start == 0 && stop == view.count;
    for (std::int64_t i = 0; i < n; ++i) {
        to[i].end -= first;
        folded = folded || to[i].gate == kLoopGate;
        any_odd = any_odd || (to[i].kind & kOddRow && to[i].gate != kLoopGate);
        if (whole || to[i].gate == kLoopGate) continue;
        if (to[i].param >= 0) slots.push_back(to[i].param);
        else if (to[i].param <= -2) blocks.push_back(-2 - to[i].param);
        if (to[i].kind & kOddRow) to[i].head = 0;
        else used_heads.push_back(to[i].head);
    }
    nb::object params, terms, ends;
    if (whole) {
        heads = take(PyList_GetSlice(view.heads, 0, PyList_GET_SIZE(view.heads)));
        params = take(PyList_GetSlice(view.params, 0, PyList_GET_SIZE(view.params)));
        terms = take(PyByteArray_FromObject(store_slot(store.ptr(), store_slots.terms)));
        ends = take(PyByteArray_FromObject(store_slot(store.ptr(), store_slots.term_ends)));
    } else {
        for (auto* used : {&slots, &blocks, &used_heads}) {
            std::sort(used->begin(), used->end());
            used->erase(std::unique(used->begin(), used->end()), used->end());
        }
        params = take(PyList_New(0));
        for (const std::int64_t slot : slots) {
            if (slot >= PyList_GET_SIZE(view.params)) throw nb::value_error("a row without its parameters");
            if (PyList_Append(params.ptr(), PyList_GET_ITEM(view.params, slot)) < 0) throw nb::python_error();
        }
        heads = take(PyList_New(0));
        for (const std::int64_t head : used_heads) {
            if (head < 0 || head >= PyList_GET_SIZE(view.heads)) throw nb::value_error("a row without its head");
            if (PyList_Append(heads.ptr(), PyList_GET_ITEM(view.heads, head)) < 0) throw nb::python_error();
        }
        std::vector<std::int64_t> pairs, pair_ends;
        for (const std::int64_t block : blocks) {
            if (block >= view.term_blocks) throw nb::value_error("a row without its terms");
            pairs.insert(pairs.end(), view.terms + 2 * (block ? view.term_ends[block - 1] : 0),
                         view.terms + 2 * view.term_ends[block]);
            pair_ends.push_back(static_cast<std::int64_t>(pairs.size() / 2));
        }
        const auto place = [](const std::vector<std::int64_t>& used, std::int64_t x) {
            return static_cast<std::int64_t>(std::lower_bound(used.begin(), used.end(), x) - used.begin());
        };
        for (std::int64_t i = 0; i < n; ++i) {
            if (to[i].gate == kLoopGate) continue;
            if (to[i].param >= 0) to[i].param = place(slots, to[i].param);
            else if (to[i].param <= -2) to[i].param = -2 - place(blocks, -2 - to[i].param);
            if (!(to[i].kind & kOddRow)) to[i].head = static_cast<std::int32_t>(place(used_heads, to[i].head));
        }
        terms = bytes_of(static_cast<std::int64_t>(pairs.size()) * 8);
        copy_bytes(data_of<char>(terms), pairs.data(), static_cast<std::int64_t>(pairs.size()) * 8);
        ends = bytes_of(static_cast<std::int64_t>(pair_ends.size()) * 8);
        copy_bytes(data_of<char>(ends), pair_ends.data(), static_cast<std::int64_t>(pair_ends.size()) * 8);
    }
    nb::object odd = take(PyDict_New());
    if (any_odd) {
        const nb::object from = nb::borrow(store_slot(store.ptr(), store_slots.odd));
        for (std::int64_t i = 0; i < n; ++i) {
            if (!(to[i].kind & kOddRow) || to[i].gate == kLoopGate) continue;
            const nb::object block = nb::borrow(odd_tuple(from.ptr(), start + i)), index = index_object(i);
            if (PyDict_SetItem(odd.ptr(), index.ptr(), block.ptr()) < 0) throw nb::python_error();
        }
    }
    return {rows, qudits, targets, terms, ends, heads, params, odd, folded};
}

// _OperationStore._slice into the new store `made`.
void store_slice(nb::handle store, nb::handle made, std::int64_t start, std::int64_t stop) {
    check_store(store);
    check_store(made);
    const Slice some = slice_of(store, start, stop);
    PyObject* s = made.ptr();
    set_slot(s, store_slots.rows, some.rows);
    set_slot(s, store_slots.qudits, some.qudits);
    set_slot(s, store_slots.targets, some.targets);
    set_slot(s, store_slots.heads, some.heads);
    set_slot(s, store_slots.params, some.params);
    set_slot(s, store_slots.odd, some.odd);
    set_slot(s, store_slots.terms, some.terms);
    set_slot(s, store_slots.term_ends, some.ends);
    set_slot(s, store_slots.folded, nb::borrow(some.folded ? Py_True : Py_False));
}

// How many pairs of heads the joins have compared, for the tests: about one per head that is there already,
// however many the store has.
std::int64_t heads_compared = 0;

bool same_repr(PyObject* a, PyObject* b) {
    if (a == b) return true;
    const nb::object x = take(PyObject_Repr(a)), y = take(PyObject_Repr(b));
    const int same = PyObject_RichCompareBool(x.ptr(), y.ptr(), Py_EQ);
    if (same < 0) throw nb::python_error();
    return same == 1;
}

bool equal(PyObject* a, PyObject* b) {
    if (a == b) return true;
    const int same = PyObject_RichCompareBool(a, b, Py_EQ);
    if (same < 0) throw nb::python_error();
    return same == 1;
}

// Whether two heads hold the same objects (equal keys of sdim.circuit._head_key).
bool same_objects(PyObject* a, PyObject* b) {
    ++heads_compared;
    if (a == b) return true;
    const auto x = [&](Py_ssize_t i) { return PyTuple_GET_ITEM(a, i); };
    const auto y = [&](Py_ssize_t i) { return PyTuple_GET_ITEM(b, i); };
    if (x(0) != y(0) || x(2) != y(2) || !equal(x(1), y(1)) || !equal(x(3), y(3)) || !equal(x(4), y(4))) return false;
    const Py_ssize_t n = PyTuple_GET_SIZE(x(5));
    if (PyTuple_GET_SIZE(y(5)) != n) return false;
    for (Py_ssize_t i = 0; i < n; ++i)
        if (!same_repr(PyTuple_GET_ITEM(x(5), i), PyTuple_GET_ITEM(y(5), i))) return false;
    return true;
}

// _OperationStore._head_at for the heads of one join.  The store keeps a hash table of its first `indexed`
// heads in `_head_table`: a bytearray with that number and then 2^k places, at most half of them taken.
class HeadIndex {
public:
    HeadIndex(PyObject* store, PyObject* heads) : slot_(store_slot(store, store_slots.head_table)), heads_(heads) {
        if (slot_ == nullptr || !PyByteArray_CheckExact(slot_) || places() < 8 || indexed() > PyList_GET_SIZE(heads_)) resize(8);
        while (indexed() < PyList_GET_SIZE(heads_)) {
            const std::int64_t i = indexed();
            find(PyList_GET_ITEM(heads_, i), i);
            count() = i + 1;
        }
    }

    // The index of a head with the same objects, added if there is none.
    std::int64_t add(PyObject* head) {
        const std::int64_t next = PyList_GET_SIZE(heads_), found = find(head, next);
        if (found == next) {
            if (PyList_Append(heads_, head) < 0) {
                resize(8);          // made again by the next join
                throw nb::python_error();
            }
            count() = next + 1;
        }
        return found;
    }

private:
    struct Place {
        std::uint32_t hash;
        std::int32_t index;         // of the head, from 1 on, or 0 for a free place
    };

    std::int64_t& count() { return *reinterpret_cast<std::int64_t*>(PyByteArray_AS_STRING(slot_)); }
    std::int64_t indexed() { return count(); }
    std::int64_t places() const { return PyByteArray_GET_SIZE(slot_) / static_cast<Py_ssize_t>(sizeof(Place)) - 1; }
    Place* first() { return reinterpret_cast<Place*>(PyByteArray_AS_STRING(slot_)) + 1; }

    static std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
        h = (h ^ v) * 0x9E3779B97F4A7C15ull;
        return h ^ (h >> 32);
    }

    static std::uint32_t hash(PyObject* head) {
        if (!PyTuple_CheckExact(head) || PyTuple_GET_SIZE(head) != 6 || !PyTuple_CheckExact(PyTuple_GET_ITEM(head, 5)))
            throw nb::type_error("not a head");
        std::uint64_t h = mix(0, reinterpret_cast<std::uintptr_t>(PyTuple_GET_ITEM(head, 0)));
        h = mix(h, reinterpret_cast<std::uintptr_t>(PyTuple_GET_ITEM(head, 2)));
        const auto add = [&](PyObject* value) {
            const Py_hash_t v = PyObject_Hash(value);
            if (v == -1) throw nb::python_error();
            h = mix(h, static_cast<std::uint64_t>(v));
        };
        for (const Py_ssize_t i : {1, 3, 4}) add(PyTuple_GET_ITEM(head, i));
        PyObject* fixed = PyTuple_GET_ITEM(head, 5);
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(fixed); ++i) add(take(PyObject_Repr(PyTuple_GET_ITEM(fixed, i))).ptr());
        return static_cast<std::uint32_t>(h ^ (h >> 29));
    }

    // An empty table of that many places.
    void resize(std::int64_t places) {
        const nb::object made = bytes_of((places + 1) * static_cast<std::int64_t>(sizeof(Place)));
        std::memset(PyByteArray_AS_STRING(made.ptr()), 0, static_cast<std::size_t>(PyByteArray_GET_SIZE(made.ptr())));
        PyObject* old = slot_;
        slot_ = Py_NewRef(made.ptr());
        Py_XDECREF(old);
    }

    // The index of the first head with the objects of `head`, else `next`, which is entered for it.
    std::int64_t find(PyObject* head, std::int64_t next) {
        const std::uint32_t h = hash(head);
        if (2 * (next + 1) > places()) {
            const nb::object old = nb::borrow(slot_);
            const std::int64_t size = places(), held = count();
            const auto* from = reinterpret_cast<const Place*>(PyByteArray_AS_STRING(old.ptr())) + 1;
            resize(std::max<std::int64_t>(4 * size, 8));
            count() = held;
            const std::uint64_t mask = static_cast<std::uint64_t>(places()) - 1;
            for (std::int64_t i = 0; i < size; ++i) {
                if (!from[i].index) continue;
                std::uint64_t at = from[i].hash & mask;
                while (first()[at].index) at = (at + 1) & mask;
                first()[at] = from[i];
            }
        }
        const std::uint64_t mask = static_cast<std::uint64_t>(places()) - 1;
        std::uint64_t at = h & mask;
        for (; first()[at].index; at = (at + 1) & mask) {
            const std::int64_t i = first()[at].index - 1;
            if (first()[at].hash == h && i < PyList_GET_SIZE(heads_) && same_objects(PyList_GET_ITEM(heads_, i), head)) return i;
        }
        first()[at] = {h, static_cast<std::int32_t>(next + 1)};
        return next;
    }

    PyObject*& slot_;
    PyObject* heads_;
};

// Adds n bytes after the first `size` of a buffer of the store (_OperationStore._extend).
char* extend(nb::handle store, const char* name, Py_ssize_t offset, std::int64_t size, const nb::object& more) {
    if (PyByteArray_GET_SIZE(more.ptr()) == 0) return nullptr;
    PyObject* buffer = store_slot(store.ptr(), offset);
    const std::int64_t added = PyByteArray_GET_SIZE(more.ptr());
    if (PyByteArray_Resize(buffer, static_cast<Py_ssize_t>(size + added)) == 0) {
        copy_bytes(PyByteArray_AS_STRING(buffer) + size, PyByteArray_AS_STRING(more.ptr()), added);
        return PyByteArray_AS_STRING(buffer) + size;
    }
    if (!PyErr_ExceptionMatches(PyExc_BufferError)) throw nb::python_error();
    PyErr_Clear();
    // Something views it: Python puts a copy in its place.
    store.attr("_extend")(name, size, more);
    return PyByteArray_AS_STRING(store_slot(store.ptr(), offset)) + size;
}

// Calls to append: those of a store, or of the tuple of arrays that shared_of keeps for one.
struct CallArrays {
    explicit CallArrays(PyObject* calls) {
        if (!PyTuple_CheckExact(calls)) {
            check_store(calls);
            if (!view.read(calls)) throw nb::python_error();
            qudits = PyByteArray_AS_STRING(store_slot(calls, store_slots.qudits));
            targets = PyByteArray_AS_STRING(store_slot(calls, store_slots.targets));
            odd = store_slot(calls, store_slots.odd);
            return;
        }
        const char* data[5];
        Py_ssize_t size[5];
        bool good = PyTuple_GET_SIZE(calls) == 8;
        for (int i = 0; good && i < 5; ++i) {
            PyObject* held = PyTuple_GET_ITEM(calls, i);
            if (PyBytes_CheckExact(held)) data[i] = PyBytes_AS_STRING(held), size[i] = PyBytes_GET_SIZE(held);
            else if (PyByteArray_CheckExact(held)) data[i] = PyByteArray_AS_STRING(held), size[i] = PyByteArray_GET_SIZE(held);
            else good = false;
        }
        if (!good || !PyList_CheckExact(PyTuple_GET_ITEM(calls, 5)) || !PyList_CheckExact(PyTuple_GET_ITEM(calls, 6))
            || !PyDict_CheckExact(PyTuple_GET_ITEM(calls, 7)))
            throw nb::type_error("not the arrays of calls");
        view.rows = reinterpret_cast<const StoreRow*>(data[0]);
        view.count = size[0] / static_cast<Py_ssize_t>(sizeof(StoreRow));
        view.heads = PyTuple_GET_ITEM(calls, 5);
        view.params = PyTuple_GET_ITEM(calls, 6);
        view.terms = reinterpret_cast<const std::int64_t*>(data[3]);
        view.term_ends = reinterpret_cast<const std::int64_t*>(data[4]);
        view.term_blocks = size[4] / 8;
        const std::int64_t end = view.start(view.count);
        if (end > size[1] / 8 || end > size[2] / 8
            || (view.term_blocks && view.term_ends[view.term_blocks - 1] > size[3] / 16))
            throw nb::value_error("the arrays of calls are too short");
        qudits = data[1], targets = data[2], odd = PyTuple_GET_ITEM(calls, 7);
    }

    StoreView view;
    const char *qudits = nullptr, *targets = nullptr;
    PyObject* odd = nullptr;
};

// _OperationStore._put_calls: appends the rows of the store `calls`, or of arrays of calls.  `known` is what an earlier call for
// the same store returned, or None: (its heads here, its first slot of params, its first block of terms).
nb::object store_put_calls(nb::handle store, nb::handle calls, nb::object known) {
    check_store(store);
    CallArrays held(calls.ptr());
    const StoreView& from = held.view;
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    const std::int64_t end = view.start(view.count), count = view.count;
    if (known.is_none()) {
        nb::object index = take(PyBytes_FromStringAndSize(nullptr, 4 * PyList_GET_SIZE(from.heads)));
        auto* heads = reinterpret_cast<std::int32_t*>(PyBytes_AS_STRING(index.ptr()));
        HeadIndex all(store.ptr(), view.heads);
        for (Py_ssize_t h = 0; h < PyList_GET_SIZE(from.heads); ++h)
            heads[h] = static_cast<std::int32_t>(all.add(PyList_GET_ITEM(from.heads, h)));
        const std::int64_t slot = PyList_GET_SIZE(view.params), blocks = view.term_blocks;
        const std::int64_t pairs = blocks ? view.term_ends[blocks - 1] : 0;
        if (PyList_SetSlice(view.params, slot, slot, from.params) < 0) throw nb::python_error();
        if (from.term_blocks) {
            const std::int64_t used = from.term_ends[from.term_blocks - 1];
            nb::object more = take(PyByteArray_FromStringAndSize(reinterpret_cast<const char*>(from.terms), 16 * used));
            extend(store, "terms", store_slots.terms, 16 * pairs, more);
            more = bytes_of(8 * from.term_blocks);
            auto* ends = data_of<std::int64_t>(more);
            for (std::int64_t i = 0; i < from.term_blocks; ++i) ends[i] = from.term_ends[i] + pairs;
            extend(store, "term_ends", store_slots.term_ends, 8 * blocks, more);
        }
        known = nb::make_tuple(index, slot, blocks);
    }
    const nb::object index = known[0];
    const auto slot = nb::cast<std::int64_t>(known[1]), block = nb::cast<std::int64_t>(known[2]);
    const auto* heads = reinterpret_cast<const std::int32_t*>(PyBytes_AS_STRING(index.ptr()));
    const std::int64_t num_heads = PyBytes_GET_SIZE(index.ptr()) / 4;
    nb::object rows = bytes_of(from.count * static_cast<std::int64_t>(sizeof(StoreRow)));
    auto* to = data_of<StoreRow>(rows);
    bool folded = false, any_odd = false;
    for (std::int64_t i = 0; i < from.count; ++i) {
        StoreRow row = from.rows[i];
        row.end += end;
        if (row.gate == kLoopGate) {
            folded = true;
        } else {
            any_odd = any_odd || row.kind & kOddRow;
            if (row.head < num_heads) row.head = heads[row.head];
            if (row.param >= 0) row.param += slot;
            else if (row.param <= -2) row.param -= block;
        }
        to[i] = row;
    }
    const std::int64_t size = 8 * from.start(from.count);
    nb::object operands = take(PyByteArray_FromStringAndSize(held.qudits, size));
    extend(store, "qudits", store_slots.qudits, 8 * end, operands);
    operands = take(PyByteArray_FromStringAndSize(held.targets, size));
    extend(store, "targets", store_slots.targets, 8 * end, operands);
    if (any_odd) {
        const nb::object odd = nb::borrow(held.odd);
        for (std::int64_t i = 0; i < from.count; ++i) {
            if (!(to[i].kind & kOddRow) || to[i].gate == kLoopGate) continue;
            const nb::object held = nb::borrow(odd_tuple(odd.ptr(), i)), at = index_object(count + i);
            if (PyDict_SetItem(store_slot(store.ptr(), store_slots.odd), at.ptr(), held.ptr()) < 0) throw nb::python_error();
        }
    }
    extend(store, "rows", store_slots.rows, count * static_cast<std::int64_t>(sizeof(StoreRow)), rows);
    if (folded) set_slot(store.ptr(), store_slots.folded, nb::borrow(Py_True));
    return known;
}

// The last nodes of the store x are those in `more`: they become the body of a loop of 2 rounds.
bool second_round(PyObject* x, PyObject* more) {
    const auto get = [&](Py_ssize_t offset) { return store_slot(x, offset); };
    PyObject *nodes = get(store_slots.nodes), *starts = get(store_slots.starts), *odd = get(store_slots.odd);
    PyObject* loops = get(store_slots.open_loops);
    if (odd == nullptr || !PyDict_CheckExact(odd) || PyDict_GET_SIZE(odd) || loops == nullptr || !PyList_CheckExact(loops)
        || PyList_GET_SIZE(loops))
        return false;
    const nb::object body = take(PyList_AsTuple(more)), two = index_object(2);
    const nb::object node = take(PyTuple_Pack(2, body.ptr(), two.ptr()));
    // Making them can run a collection, and that Python code: look again.
    const Py_ssize_t size = PyTuple_GET_SIZE(body.ptr()), count = PyList_GET_SIZE(nodes);
    PyObject* held = get(store_slots.rows);
    if (size == 0 || size > count || PyList_GET_SIZE(starts) != count || held == nullptr || !PyByteArray_CheckExact(held))
        return false;
    for (Py_ssize_t i = 0; i < size; ++i)
        if (PyList_GET_ITEM(nodes, count - size + i) != PyTuple_GET_ITEM(body.ptr(), i)) return false;
    const auto rows = static_cast<std::int64_t>(PyByteArray_GET_SIZE(held) / static_cast<Py_ssize_t>(sizeof(StoreRow)));
    std::int64_t at = 0;
    if (!instruction_int64(PyList_GET_ITEM(starts, count - size), at) || at < 0 || at >= rows || rows >= kMaxRows)
        return false;
    const nb::object covered = index_object(rows + 1);
    if (PyByteArray_Resize(held, static_cast<Py_ssize_t>((rows + 1) * static_cast<std::int64_t>(sizeof(StoreRow)))) < 0)
        throw nb::python_error();
    StoreRow* all = reinterpret_cast<StoreRow*>(PyByteArray_AS_STRING(held));
    std::memmove(all + at + 1, all + at, static_cast<std::size_t>(rows - at) * sizeof(StoreRow));
    StoreRow loop{};
    loop.gate = kLoopGate;
    loop.end = at ? all[at - 1].end : 0;
    loop.param = 2;
    loop.kind = kSharedRounds;
    loop.body = static_cast<std::int32_t>(rows - at);
    all[at] = loop;
    // Nothing from the resize on can fail.
    PyList_SetItem(nodes, count - size, Py_NewRef(node.ptr()));
    cut(nodes, count - size + 1);
    cut(starts, count - size + 1);
    set_slot(x, store_slots.covered, covered);
    set_slot(x, store_slots.folded, nb::borrow(Py_True));
    return true;
}

// The commonest cases of _OperationStore.join, `a += b` once more for the b that a already ends with, or with
// some rounds of: makes a loop of 2 rounds, or raises the count of a's last loop.  False, with no change, in
// every other case.  `made` is _SHARED_MADE[0]: a checked at that count shares no instruction that code has
// been given.
bool store_again(nb::handle a, nb::handle b, std::int64_t made) {
    check_store(a);
    check_store(b);
    PyObject *x = a.ptr(), *y = b.ptr();
    const auto get = [](PyObject* s, Py_ssize_t offset) { return store_slot(s, offset); };
    const auto number = [&](PyObject* s, Py_ssize_t offset) {
        std::int64_t v = -1;
        PyObject* held = get(s, offset);
        return held != nullptr && instruction_int64(held, v) ? v : -1;
    };
    const auto rows_of = [&](PyObject* s) {
        PyObject* rows = get(s, store_slots.rows);
        return rows != nullptr && PyByteArray_CheckExact(rows)
                   ? static_cast<std::int64_t>(PyByteArray_GET_SIZE(rows) / static_cast<Py_ssize_t>(sizeof(StoreRow))) : -2;
    };
    for (PyObject* s : {x, y}) {
        PyObject *pending = get(s, store_slots.pending), *nodes = get(s, store_slots.nodes);
        if (get(s, store_slots.closed) != Py_False || number(s, store_slots.readers) != 0 || pending == nullptr
            || !PyList_CheckExact(pending) || PyList_GET_SIZE(pending) || nodes == nullptr || !PyList_CheckExact(nodes)
            || PyList_GET_SIZE(nodes) == 0 || number(s, store_slots.covered) != rows_of(s))
            return false;
    }
    PyObject *nodes = get(x, store_slots.nodes), *starts = get(x, store_slots.starts), *more = get(y, store_slots.nodes);
    PyObject* derived = get(x, store_slots.derived);
    if (x == y || get(x, store_slots.short_form) != Py_None
        || get(x, store_slots.cache) != Py_None || derived == nullptr || !PyDict_CheckExact(derived)
        || PyDict_GET_SIZE(derived) || get(x, store_slots.exposed) != Py_False || number(x, store_slots.checked) != made
        || starts == nullptr || !PyList_CheckExact(starts) || PyList_GET_SIZE(starts) != PyList_GET_SIZE(nodes))
        return false;
    const Py_ssize_t last = PyList_GET_SIZE(nodes) - 1;
    PyObject* loop = PyList_GET_ITEM(nodes, last);
    const Py_ssize_t size = PyList_GET_SIZE(more);
    bool ends_with = size <= last + 1;
    for (Py_ssize_t i = 0; ends_with && i < size; ++i)
        ends_with = PyList_GET_ITEM(nodes, last + 1 - size + i) == PyList_GET_ITEM(more, i);
    if (ends_with) return second_round(x, more);
    if (get(x, store_slots.folded) != Py_True || !PyTuple_CheckExact(loop) || PyTuple_GET_SIZE(loop) != 2) return false;
    PyObject* body = PyTuple_GET_ITEM(loop, 0);
    if (!PyTuple_CheckExact(body) || PyTuple_GET_SIZE(body) != PyList_GET_SIZE(more)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(body); ++i)
        if (PyTuple_GET_ITEM(body, i) != PyList_GET_ITEM(more, i)) return false;
    std::int64_t times = 0, at = 0;
    if (!instruction_int64(PyTuple_GET_ITEM(loop, 1), times) || times >= std::int64_t{1} << 62
        || !instruction_int64(PyList_GET_ITEM(starts, last), at) || at < 0 || at >= rows_of(x))
        return false;
    StoreRow& row = reinterpret_cast<StoreRow*>(PyByteArray_AS_STRING(get(x, store_slots.rows)))[at];
    if (row.gate != kLoopGate || row.param != times) return false;
    const nb::object count = index_object(times + 1), held = nb::borrow(body);
    const nb::object longer = take(PyTuple_Pack(2, held.ptr(), count.ptr()));
    // Making them can run a collection, and that Python code.
    if (rows_of(x) <= at || PyList_GET_SIZE(nodes) != last + 1 || PyList_GET_ITEM(nodes, last) != loop) return false;
    reinterpret_cast<StoreRow*>(PyByteArray_AS_STRING(get(x, store_slots.rows)))[at].param = times + 1;
    if (PyList_SetItem(nodes, last, Py_NewRef(longer.ptr())) < 0) throw nb::python_error();
    return true;
}

// The slots of sdim.circuit._Shared.
struct SharedSlots {
    PyObject* type = nullptr;
    Py_ssize_t store = -1, made = -1, rows = -1;

    bool read(PyObject* shared) {
        if (shared == type) return true;
        if (!PyType_Check(shared)) return false;
        const Py_ssize_t s = slot_offset(shared, "_store"), m = slot_offset(shared, "made"), r = slot_offset(shared, "rows");
        if (s < 0 || m < 0 || r < 0) return false;
        store = s, made = m, rows = r;
        Py_XSETREF(type, Py_NewRef(shared));
        return true;
    }
};
SharedSlots shared_slots;

// No collection, and so no Python code, runs while one lives.
class NoCollection {
public:
    NoCollection() : on_(PyGC_Disable()) {}
    ~NoCollection() { if (on_) PyGC_Enable(); }
    NoCollection(const NoCollection&) = delete;
    NoCollection& operator=(const NoCollection&) = delete;

private:
    int on_;
};

nb::object new_object(PyObject* type) {
    static PyObject* const none = take(PyTuple_New(0)).release().ptr();
    auto* t = reinterpret_cast<PyTypeObject*>(type);
    return take(t->tp_new(t, none, nullptr));
}

// A new _Shared of `rows` calls whose store _Shared.store makes from these arrays.
nb::object shared_of(const nb::object& arrays, std::int64_t rows) {
    const nb::object leaf = new_object(shared_slots.type);
    set_slot(leaf.ptr(), shared_slots.store, arrays);
    set_slot(leaf.ptr(), shared_slots.made, nb::none());
    set_slot(leaf.ptr(), shared_slots.rows, index_object(rows));
    return leaf;
}

// The arrays of all calls of a store without loops.
nb::object all_arrays(PyObject* y) {
    const nb::object arrays = take(PyTuple_New(8));
    Py_ssize_t i = 0;
    for (const Py_ssize_t offset : {store_slots.rows, store_slots.qudits, store_slots.targets, store_slots.terms, store_slots.term_ends}) {
        PyObject* held = store_slot(y, offset);
        PyTuple_SET_ITEM(arrays.ptr(), i++, take(PyBytes_FromStringAndSize(PyByteArray_AS_STRING(held), PyByteArray_GET_SIZE(held))).release().ptr());
    }
    for (const Py_ssize_t offset : {store_slots.heads, store_slots.params}) {
        PyObject* held = store_slot(y, offset);
        PyTuple_SET_ITEM(arrays.ptr(), i++, take(PyList_GetSlice(held, 0, PyList_GET_SIZE(held))).release().ptr());
    }
    PyTuple_SET_ITEM(arrays.ptr(), i, take(PyDict_Copy(store_slot(y, store_slots.odd))).release().ptr());
    return arrays;
}

// Puts the rows of x from `covered` on in a node, as _OperationStore._cover does.  False, with no change, for
// rows with a loop.
bool cover(PyObject* x, std::int64_t covered, std::int64_t rows) {
    if (covered == rows) return true;
    nb::object arrays;
    if (covered == 0 && store_slot(x, store_slots.folded) == Py_False) {
        arrays = all_arrays(x);
    } else {
        const Slice some = slice_of(x, covered, rows);
        if (some.folded) return false;
        arrays = nb::make_tuple(some.rows, some.qudits, some.targets, some.terms, some.ends, some.heads, some.params, some.odd);
    }
    const nb::object leaf = shared_of(arrays, rows - covered), all = index_object(rows);
    NewNode node(x, leaf, index_object(covered), rows);
    set_slot(x, store_slots.covered, all);
    node.keep();
    return true;
}

// Appends the calls of a leaf, whose rows are `calls` (a store or arrays), behind the count_x covered rows of x.
// False, with no change, where they are one more round of the end of x.
bool put_leaf(PyObject* x, const nb::object& leaf, const nb::object& calls, std::int64_t count_x, std::int64_t count_calls,
              std::int64_t made) {
    const nb::object key = take(PyLong_FromVoidPtr(leaf.ptr())), at = index_object(count_x);
    const nb::object count = index_object(made), covered = index_object(count_x + count_calls);
    // One more round of a loop, or the second one, is store_again's or Python's.
    const Py_ssize_t held = PyList_GET_SIZE(store_slot(x, store_slots.nodes));
    PyObject* last = held ? PyList_GET_ITEM(store_slot(x, store_slots.nodes), held - 1) : nullptr;
    if (last == leaf.ptr()) return false;
    if (last != nullptr && PyTuple_CheckExact(last)) {
        PyObject* body = PyTuple_GET_SIZE(last) == 2 ? PyTuple_GET_ITEM(last, 0) : nullptr;
        if (body == nullptr || !PyTuple_CheckExact(body)
            || (PyTuple_GET_SIZE(body) == 1 && PyTuple_GET_ITEM(body, 0) == leaf.ptr()))
            return false;
    }
    PyObject* known = PyDict_GetItemWithError(store_slot(x, store_slots.joined), key.ptr());
    if (known == nullptr && PyErr_Occurred()) throw nb::python_error();
    // All that can fail comes before the rows, which store_put_calls appends last.  None in `joined` is as good
    // as no entry, and a value in the place of another needs no allocation.
    const nb::object before_calls = known == nullptr ? nb::none() : nb::borrow(known), fresh = take(PyDict_New());
    if (known == nullptr && PyDict_SetItem(store_slot(x, store_slots.joined), key.ptr(), Py_None) < 0) throw nb::python_error();
    NewNode node(x, leaf, at, count_x);
    const nb::object now = store_put_calls(x, calls, before_calls);
    node.keep();
    set_slot(x, store_slots.covered, covered);
    set_slot(x, store_slots.checked, count);
    if (PyDict_SetItem(store_slot(x, store_slots.joined), key.ptr(), now.ptr()) < 0) PyErr_Clear();
    // Last, as dropping what they hold can run other code.
    set_slot(x, store_slots.cache, nb::none());
    set_slot(x, store_slots.bare, nb::none());
    set_slot(x, store_slots.derived, fresh);
    return true;
}

// store_put_calls and a node for items[start:stop], pairs (_Shared, its arrays or store), into a store that only
// this thread knows and whose rows are all covered. Gives the index of the first item it leaves to Python: one that
// is no such pair, that has a loop, or that repeats the end of the store.
std::int64_t store_join_items(nb::handle store, nb::handle items, std::int64_t start, std::int64_t stop, std::int64_t made) {
    check_store(store);
    if (!PyList_CheckExact(items.ptr())) throw nb::type_error("not a list");
    const NoCollection guard;
    for (; start < stop && start < PyList_GET_SIZE(items.ptr()); ++start) {
        const nb::object item = nb::borrow(PyList_GET_ITEM(items.ptr(), start));
        if (!PyTuple_CheckExact(item.ptr()) || PyTuple_GET_SIZE(item.ptr()) != 2) break;
        const nb::object leaf = nb::borrow(PyTuple_GET_ITEM(item.ptr(), 0)), calls = nb::borrow(PyTuple_GET_ITEM(item.ptr(), 1));
        if (PyTuple_CheckExact(leaf.ptr())) break;
        StoreView view;
        if (!view.read(store.ptr())) throw nb::python_error();
        std::int64_t count;
        {
            const CallArrays held(calls.ptr());
            count = held.view.count;
            if (PyTuple_CheckExact(calls.ptr()) ? false : store_slot(calls.ptr(), store_slots.folded) != Py_False) break;
        }
        if (!count || view.count + count >= kMaxRows || !put_leaf(store.ptr(), leaf, calls, view.count, count, made)) break;
    }
    return start;
}

// _OperationStore.join in its commonest other case, `a += b` for a b without loops that a does not end with,
// both read by nobody.  In every other case False, and the calls are as they were.
bool store_behind(PyObject* x, PyObject* y, std::int64_t made, PyObject* shared) {
    if (x == y) return false;
    if (!shared_slots.read(shared)) {
        if (PyErr_Occurred()) throw nb::python_error();
        return false;
    }
    const auto list = [](PyObject* s, Py_ssize_t offset) {
        PyObject* held = store_slot(s, offset);
        return held != nullptr && PyList_CheckExact(held) ? PyList_GET_SIZE(held) : Py_ssize_t{-1};
    };
    const auto dict = [](PyObject* s, Py_ssize_t offset) {
        PyObject* held = store_slot(s, offset);
        return held != nullptr && PyDict_CheckExact(held);
    };
    const auto is_int = [](PyObject* s, Py_ssize_t offset, std::int64_t value) {
        std::int64_t v = 0;
        PyObject* held = store_slot(s, offset);
        return held != nullptr && instruction_int64(held, v) && v == value;
    };
    // Python also puts a copy in the place of an array that something views.
    const auto free_bytes = [](PyObject* s, Py_ssize_t offset) {
        PyObject* held = store_slot(s, offset);
        return held != nullptr && PyByteArray_CheckExact(held) && reinterpret_cast<PyByteArrayObject*>(held)->ob_exports == 0;
    };
    std::int64_t rows[2];
    for (int k = 0; k < 2; ++k) {
        PyObject* s = k ? y : x;
        for (const Py_ssize_t offset : {store_slots.rows, store_slots.qudits, store_slots.targets, store_slots.terms, store_slots.term_ends})
            if (!free_bytes(s, offset)) return false;
        rows[k] = PyByteArray_GET_SIZE(store_slot(s, store_slots.rows)) / static_cast<Py_ssize_t>(sizeof(StoreRow));
        if (store_slot(s, store_slots.closed) != Py_False || !is_int(s, store_slots.readers, 0) || list(s, store_slots.pending) != 0
            || list(s, store_slots.open_loops) != 0 || store_slot(s, store_slots.short_form) != Py_None || rows[k] == 0
            || list(s, store_slots.nodes) < 0 || list(s, store_slots.starts) != list(s, store_slots.nodes)
            || list(s, store_slots.heads) < 0 || list(s, store_slots.params) < 0
            || !dict(s, store_slots.odd) || !dict(s, store_slots.leaves) || !dict(s, store_slots.known_heads)
            || !dict(s, store_slots.joined))
            return false;
        if (list(s, store_slots.nodes)
            && (store_slot(s, store_slots.exposed) != Py_False || !is_int(s, store_slots.checked, made)))
            return false;
    }
    std::int64_t before = 0;
    if (!instruction_int64(store_slot(x, store_slots.covered), before) || before < 0 || before > rows[0]
        || (before == 0) != (list(x, store_slots.nodes) == 0) || store_slot(y, store_slots.folded) != Py_False || rows[0] + rows[1] >= kMaxRows
        || store_slot(y, store_slots.lock) == nullptr)
        return false;
    const NoCollection guard;
    nb::object leaf, calls;
    if (list(y, store_slots.nodes) == 0) {
        if (!is_int(y, store_slots.covered, 0) || !cover(x, before, rows[0])) return false;
        cover(y, 0, rows[1]);
        leaf = nb::borrow(PyList_GET_ITEM(store_slot(y, store_slots.nodes), 0));
        calls = nb::borrow(y);
    } else {
        PyObject* held = PyList_GET_ITEM(store_slot(y, store_slots.nodes), 0);
        if (list(y, store_slots.nodes) != 1 || !is_int(y, store_slots.covered, rows[1])
            || reinterpret_cast<PyObject*>(Py_TYPE(held)) != shared_slots.type)
            return false;
        PyObject* store = store_slot(held, shared_slots.store);
        if (store == nullptr || reinterpret_cast<PyObject*>(Py_TYPE(store)) != store_class || !cover(x, before, rows[0]))
            return false;
        leaf = nb::borrow(held);
        calls = nb::borrow(store);
    }
    return put_leaf(x, leaf, calls, rows[0], rows[1], made);
}

PyObject* interned(const char* text) { return take(PyUnicode_InternFromString(text)).release().ptr(); }

// store_again or else store_behind for two circuits given by their __dict__: also what Circuit.__iadd__ checks
// before them.  `shared` is the class _Shared.
bool circuit_again(nb::handle a, nb::handle b, std::int64_t made, nb::handle shared) {
    if (!PyDict_CheckExact(a.ptr()) || !PyDict_CheckExact(b.ptr())) return false;
    // An initialization that throws is run again by the next call.
    static PyObject* const names[3] = {interned("dimension"), interned("num_qudits"), interned("operations")};
    nb::object held[2][3];
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 2; ++k) {
            PyObject* value = PyDict_GetItemWithError((k ? b : a).ptr(), names[i]);
            if (value == nullptr) {
                PyErr_Clear();
                return false;
            }
            held[k][i] = nb::borrow(value);
        }
    }
    std::int64_t numbers[2][2];
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < 2; ++i)
            if (!PyLong_CheckExact(held[k][i].ptr()) || !instruction_int64(held[k][i].ptr(), numbers[k][i])) return false;
    PyObject *x = held[0][2].ptr(), *y = held[1][2].ptr();
    if (numbers[0][0] != numbers[1][0] || numbers[0][1] < numbers[1][1] || PyList_CheckExact(x) || PyList_CheckExact(y)
        || reinterpret_cast<PyObject*>(Py_TYPE(x)) != store_class || Py_TYPE(x) != Py_TYPE(y))
        return false;
    return store_again(held[0][2], held[1][2], made) || store_behind(x, y, made, shared.ptr());
}

}  // namespace

void bind_circuit_loops(nb::module_& m) {
    m.def("store_unfold", &store_unfold, "store"_a, "covered"_a, "taken"_a,
          "The arrays of a store with its loops written out (see sdim.circuit._OperationStore._unfold).");
    m.def("store_slice", &store_slice, "store"_a, "made"_a, "start"_a, "stop"_a);
    m.def("store_again", &store_again, "store"_a, "more"_a, "made"_a);
    m.def("circuit_again", &circuit_again, "circuit"_a, "more"_a, "made"_a, "shared"_a);
    m.def("store_heads_compared", [] { return heads_compared; }, "How many pairs of heads the joins have compared, for the tests.");
    m.def("store_join_items", &store_join_items, "store"_a, "items"_a, "start"_a, "stop"_a, "made"_a);
    m.def("store_cover", [](nb::handle store, nb::handle shared) {
        check_store(store);
        PyObject *x = store.ptr(), *nodes = store_slot(x, store_slots.nodes);
        std::int64_t readers = 1;
        const auto free_bytes = [&](Py_ssize_t offset) {
            PyObject* held = store_slot(x, offset);
            return held != nullptr && PyByteArray_CheckExact(held);
        };
        // _cover of a store that shares no calls yet and holds no loop. False, with no change, for others.
        if (!shared_slots.read(shared.ptr()) || nodes == nullptr || !PyList_CheckExact(nodes) || PyList_GET_SIZE(nodes)
            || store_slot(x, store_slots.closed) != Py_False || store_slot(x, store_slots.folded) != Py_False
            || store_slot(x, store_slots.short_form) != Py_None || !free_bytes(store_slots.rows)
            || !instruction_int64(store_slot(x, store_slots.readers), readers) || readers
            || PyList_GET_SIZE(store_slot(x, store_slots.pending)) || PyList_GET_SIZE(store_slot(x, store_slots.open_loops)))
            return false;
        const NoCollection guard;
        return cover(x, 0, PyByteArray_GET_SIZE(store_slot(x, store_slots.rows)) / static_cast<Py_ssize_t>(sizeof(StoreRow)));
    }, "store"_a, "shared"_a);
    m.def("store_cut", [](nb::handle store, std::int64_t nodes, std::int64_t rows) {
        check_store(store);
        if (nodes < 0 || rows < 0) throw nb::value_error("a negative number of nodes or rows");
        cut_store(store.ptr(), nodes, rows);
    }, "store"_a, "nodes"_a, "rows"_a);
    m.def("store_put_calls", &store_put_calls, "store"_a, "calls"_a, "known"_a.none());
}

}  // namespace sdim_native
