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

// _OperationStore._slice into the new store `made`.
void store_slice(nb::handle store, nb::handle made, std::int64_t start, std::int64_t stop) {
    check_store(store);
    check_store(made);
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
    nb::object heads = take(PyList_GetSlice(view.heads, 0, PyList_GET_SIZE(view.heads)));
    auto* to = data_of<StoreRow>(rows);
    copy_bytes(to, view.rows + start, n * static_cast<std::int64_t>(sizeof(StoreRow)));
    bool folded = false, any_odd = false;
    // The slots and blocks that the rows use, in order, as in Python.
    std::vector<std::int64_t> slots, blocks;
    const bool whole = start == 0 && stop == view.count;
    for (std::int64_t i = 0; i < n; ++i) {
        to[i].end -= first;
        folded = folded || to[i].gate == kLoopGate;
        any_odd = any_odd || (to[i].kind & kOddRow && to[i].gate != kLoopGate);
        if (whole || to[i].gate == kLoopGate) continue;
        if (to[i].param >= 0) slots.push_back(to[i].param);
        else if (to[i].param <= -2) blocks.push_back(-2 - to[i].param);
    }
    nb::object params, terms, ends;
    if (whole) {
        params = take(PyList_GetSlice(view.params, 0, PyList_GET_SIZE(view.params)));
        terms = take(PyByteArray_FromObject(store_slot(store.ptr(), store_slots.terms)));
        ends = take(PyByteArray_FromObject(store_slot(store.ptr(), store_slots.term_ends)));
    } else {
        for (auto* used : {&slots, &blocks}) {
            std::sort(used->begin(), used->end());
            used->erase(std::unique(used->begin(), used->end()), used->end());
        }
        params = take(PyList_New(0));
        for (const std::int64_t slot : slots) {
            if (slot >= PyList_GET_SIZE(view.params)) throw nb::value_error("a row without its parameters");
            if (PyList_Append(params.ptr(), PyList_GET_ITEM(view.params, slot)) < 0) throw nb::python_error();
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
    PyObject* s = made.ptr();
    set_slot(s, store_slots.rows, rows);
    set_slot(s, store_slots.qudits, qudits);
    set_slot(s, store_slots.targets, targets);
    set_slot(s, store_slots.heads, heads);
    set_slot(s, store_slots.params, params);
    set_slot(s, store_slots.odd, odd);
    set_slot(s, store_slots.terms, terms);
    set_slot(s, store_slots.term_ends, ends);
    set_slot(s, store_slots.folded, nb::borrow(folded ? Py_True : Py_False));
}

bool equal(PyObject* a, PyObject* b) {
    if (a == b) return true;
    const int same = PyObject_RichCompareBool(a, b, Py_EQ);
    if (same < 0) throw nb::python_error();
    return same == 1;
}

// Whether two heads are of one kind of call: the same gate table and gate name in it, and equal rest.
bool equal_heads(PyObject* a, PyObject* b) {
    if (a == b) return true;
    if (!PyTuple_CheckExact(a) || !PyTuple_CheckExact(b) || PyTuple_GET_SIZE(a) != 6 || PyTuple_GET_SIZE(b) != 6) return false;
    return PyTuple_GET_ITEM(a, 0) == PyTuple_GET_ITEM(b, 0) && PyTuple_GET_ITEM(a, 2) == PyTuple_GET_ITEM(b, 2)
           && equal(PyTuple_GET_ITEM(a, 1), PyTuple_GET_ITEM(b, 1)) && equal(PyTuple_GET_ITEM(a, 3), PyTuple_GET_ITEM(b, 3))
           && equal(PyTuple_GET_ITEM(a, 4), PyTuple_GET_ITEM(b, 4)) && equal(PyTuple_GET_ITEM(a, 5), PyTuple_GET_ITEM(b, 5));
}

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

// _OperationStore._put_calls: appends the rows of the store `calls`.  `known` is what an earlier call for
// the same store returned, or None: (its heads here, its first slot of params, its first block of terms).
nb::object store_put_calls(nb::handle store, nb::handle calls, nb::object known) {
    check_store(store);
    check_store(calls);
    StoreView from, view;
    if (!from.read(calls.ptr()) || !view.read(store.ptr())) throw nb::python_error();
    const std::int64_t end = view.start(view.count), count = view.count;
    if (known.is_none()) {
        nb::object index = take(PyBytes_FromStringAndSize(nullptr, 4 * PyList_GET_SIZE(from.heads)));
        auto* heads = reinterpret_cast<std::int32_t*>(PyBytes_AS_STRING(index.ptr()));
        for (Py_ssize_t h = 0; h < PyList_GET_SIZE(from.heads); ++h) {
            PyObject* head = PyList_GET_ITEM(from.heads, h);
            Py_ssize_t i = 0;
            while (i < PyList_GET_SIZE(view.heads) && !equal_heads(PyList_GET_ITEM(view.heads, i), head)) ++i;
            if (i == PyList_GET_SIZE(view.heads) && PyList_Append(view.heads, head) < 0) throw nb::python_error();
            heads[h] = static_cast<std::int32_t>(i);
        }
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
    nb::object operands = take(PyByteArray_FromStringAndSize(
        PyByteArray_AS_STRING(store_slot(calls.ptr(), store_slots.qudits)), size));
    extend(store, "qudits", store_slots.qudits, 8 * end, operands);
    operands = take(PyByteArray_FromStringAndSize(PyByteArray_AS_STRING(store_slot(calls.ptr(), store_slots.targets)), size));
    extend(store, "targets", store_slots.targets, 8 * end, operands);
    if (any_odd) {
        const nb::object odd = nb::borrow(store_slot(calls.ptr(), store_slots.odd));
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
    const nb::object made = take(PyList_New(0));
    if (PyList_Append(made.ptr(), node.ptr()) < 0) throw nb::python_error();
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
    if (PyList_SetSlice(starts, count - size + 1, count, nullptr) < 0
        || PyList_SetSlice(nodes, count - size, count, made.ptr()) < 0)
        throw nb::python_error();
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

// store_again for two circuits given by their __dict__: also what Circuit.__iadd__ checks before it.
bool circuit_again(nb::handle a, nb::handle b, std::int64_t made) {
    if (!PyDict_CheckExact(a.ptr()) || !PyDict_CheckExact(b.ptr())) return false;
    static PyObject* const names[3] = {PyUnicode_InternFromString("dimension"), PyUnicode_InternFromString("num_qudits"),
                                       PyUnicode_InternFromString("operations")};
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
    return store_again(held[0][2], held[1][2], made);
}

}  // namespace

void bind_circuit_loops(nb::module_& m) {
    m.def("store_unfold", &store_unfold, "store"_a, "covered"_a, "taken"_a,
          "The arrays of a store with its loops written out (see sdim.circuit._OperationStore._unfold).");
    m.def("store_slice", &store_slice, "store"_a, "made"_a, "start"_a, "stop"_a);
    m.def("store_again", &store_again, "store"_a, "more"_a, "made"_a);
    m.def("circuit_again", &circuit_again, "circuit"_a, "more"_a, "made"_a);
    m.def("store_put_calls", &store_put_calls, "store"_a, "calls"_a, "known"_a.none());
}

}  // namespace sdim_native
