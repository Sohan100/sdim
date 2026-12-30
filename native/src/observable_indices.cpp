// The Stim indices of a circuit's observables (see sdim/_observable_sums.py): the attribute that holds one in an
// instruction, and whether circuits that run one after another have an index more than once.
#include "circuit_store.hpp"

#include <Python.h>
#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <unordered_set>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {

PyObject* stim_index_name() {
    static PyObject* name = nullptr;
    if (name == nullptr) name = PyUnicode_InternFromString("_stim_index");
    return name;
}

bool set_stim_index(PyObject* instruction, std::int64_t index) {
    PyObject* name = stim_index_name();
    nb::object value = nb::steal(PyLong_FromLongLong(index));
    return name != nullptr && value.is_valid() && PyObject_SetAttr(instruction, name, value.ptr()) == 0;
}

namespace {

constexpr long kObservable = 20;

enum State : long { kNone = 0, kDistinct = 1, kRepeated = 2, kUnknown = 3 };

using Seen = std::unordered_set<std::int64_t>;

// Only a call with the gate id of an observable can have an index, and few heads say which ids there are.
bool has_observable(PyObject* heads) {
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(heads); ++i) {
        PyObject* head = PyList_GET_ITEM(heads, i);
        if (!PyTuple_Check(head) || PyTuple_GET_SIZE(head) < 2) return true;
        PyObject* id = PyTuple_GET_ITEM(head, 1);
        if (!PyLong_CheckExact(id)) return true;
        int overflow = 0;
        if (PyLong_AsLongAndOverflow(id, &overflow) == kObservable && !overflow) return true;
    }
    return false;
}

// Runs no Python code.
State scan_rows(PyObject* store, Seen& seen) {
    StoreView view;
    if (!view.read(store)) throw nb::python_error();
    // An odd call keeps its row's index and has no head.
    PyObject* odd = store_slot(store, store_slots.odd);
    if (!(PyDict_Check(odd) && PyDict_GET_SIZE(odd)) && !has_observable(view.heads)) return kNone;
    State state = kNone;
    std::int64_t repeated = -1;     // the last row of the loops around this one that run more than once
    for (std::int64_t b = 0; b < view.count; ++b) {
        const StoreRow& row = view.rows[b];
        if (row.body == 0) continue;
        if (row.gate == kLoopGate) {
            if (row.param == 0) b += row.body;
            else if (row.param > 1) repeated = std::max(repeated, b + row.body);
            continue;
        }
        if (b <= repeated || !seen.insert(row.body - 1).second) return kRepeated;
        state = kDistinct;
    }
    return state;
}

State store_state(PyObject* store) {
    PyObject*& kept = store_slot(store, store_slots.indexed);
    PyObject* version = store_slot(store, store_slots.version);
    PyObject* rows = store_slot(store, store_slots.rows);
    if (version == nullptr || rows == nullptr || !PyLong_CheckExact(version) || !PyByteArray_CheckExact(rows))
        throw nb::type_error("not the arrays of an _OperationStore");
    const long long now = PyLong_AsLongLong(version), size = PyByteArray_GET_SIZE(rows);
    if (now == -1 && PyErr_Occurred()) throw nb::python_error();
    if (kept != nullptr && PyTuple_CheckExact(kept) && PyTuple_GET_SIZE(kept) == 3
        && PyLong_AsLongLong(PyTuple_GET_ITEM(kept, 0)) == now && PyLong_AsLongLong(PyTuple_GET_ITEM(kept, 1)) == size)
        return static_cast<State>(PyLong_AsLong(PyTuple_GET_ITEM(kept, 2)));
    Seen seen;
    const State state = scan_rows(store, seen);
    PyObject* made = Py_BuildValue("(LLl)", now, size, static_cast<long>(state));
    if (made == nullptr) throw nb::python_error();
    // The tuple allocation can run the garbage collector and with it other code, whose change the key then shows.
    Py_XSETREF(store_slot(store, store_slots.indexed), made);
    return state;
}

State scan_list(PyObject* operations, Seen& seen) {
    static PyObject* gate_id = nullptr;
    if (gate_id == nullptr && (gate_id = PyUnicode_InternFromString("gate_id")) == nullptr) throw nb::python_error();
    PyObject* name = stim_index_name();
    if (name == nullptr) throw nb::python_error();
    State state = kNone;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(operations); ++i) {
#if defined(__GNUC__)
        // In a long list the time goes into waiting for the instructions: the object, then its fields.
        if (i + 24 < PyList_GET_SIZE(operations)) {
            const char* ahead = reinterpret_cast<const char*>(PyList_GET_ITEM(operations, i + 24));
            __builtin_prefetch(ahead);
            __builtin_prefetch(ahead + 64);
        }
#endif
        nb::object op = nb::borrow(PyList_GET_ITEM(operations, i));
        nb::object id = nb::steal(PyObject_GetAttr(op.ptr(), gate_id));
        if (!id.is_valid()) throw nb::python_error();
        if (!PyLong_CheckExact(id.ptr())) return kUnknown;
        int overflow = 0;
        if (PyLong_AsLongAndOverflow(id.ptr(), &overflow) != kObservable || overflow) continue;
        nb::object index = nb::steal(PyObject_GetAttr(op.ptr(), name));
        if (!index.is_valid()) {
            if (!PyErr_ExceptionMatches(PyExc_AttributeError)) throw nb::python_error();
            PyErr_Clear();
            continue;
        }
        const long long k = PyLong_CheckExact(index.ptr()) ? PyLong_AsLongLongAndOverflow(index.ptr(), &overflow) : -1;
        if (k < 0 || overflow) return kUnknown;
        if (!seen.insert(k).second) return kRepeated;
        state = kDistinct;
    }
    return state;
}

// Whether the circuits have an index more than once, or None where only Python code can tell.
nb::object indices_repeat(nb::handle circuits) {
    if (!PyList_CheckExact(circuits.ptr())) return nb::none();
    static PyObject* key = nullptr;
    if (key == nullptr && (key = PyUnicode_InternFromString("operations")) == nullptr) throw nb::python_error();
    int indexed = 0;
    Seen common;
    for (int pass = 0; pass < 2; ++pass) {
        const bool alone = PyList_GET_SIZE(circuits.ptr()) == 1;
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(circuits.ptr()); ++i) {
            nb::object circuit = nb::borrow(PyList_GET_ITEM(circuits.ptr(), i));
            nb::object fields = nb::steal(PyObject_GenericGetDict(circuit.ptr(), nullptr));
            if (!fields.is_valid()) {
                PyErr_Clear();
                return nb::none();
            }
            nb::object operations = nb::borrow(PyDict_GetItemWithError(fields.ptr(), key));
            if (!operations.is_valid()) {
                if (PyErr_Occurred()) throw nb::python_error();
                return nb::none();
            }
            State state;
            if (PyList_CheckExact(operations.ptr())) {
                Seen own;
                state = scan_list(operations.ptr(), pass || alone ? common : own);
            } else if ((PyObject*)Py_TYPE(operations.ptr()) == store_class
                       && store_slot(operations.ptr(), store_slots.rows) == nullptr) {
                // A single deferred text has no repeated index. Stim texts can
                // share an index across circuits. Let the reader in Python open
                // the stores in that case before it compares their rows.
                if (!alone) return nb::none();
                state = kNone;
            } else if (is_store(operations.ptr())) {
                state = pass ? scan_rows(operations.ptr(), common) : store_state(operations.ptr());
            } else {
                PyErr_Clear();
                return nb::none();
            }
            if (state == kUnknown) return nb::none();
            if (state == kRepeated) return nb::bool_(true);
            indexed += state == kDistinct;
        }
        if (indexed < 2) return nb::bool_(false);
        common.clear();
    }
    return nb::bool_(false);
}

}  // namespace

void bind_observable_indices(nb::module_& m) {
    m.def("indices_repeat", &indices_repeat, "circuits"_a,
          "Whether the circuits of a list have a Stim index of an observable more than once, or None.");
}

}  // namespace sdim_native
