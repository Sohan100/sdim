// The compile-time kernels of sdim._native: the reference shot of the frame samplers on the
// stabilizer tableau (tableau_run.cpp) and the circuit passes of the samplers' set-up (compile.cpp).
#pragma once

#include "cpu.hpp"

#include <nanobind/nanobind.h>
#include <cstdint>
#include <exception>
#include <new>
#include <vector>

namespace sdim_native {

inline bool plain_value(PyObject* v) {
    return v == Py_None || PyLong_CheckExact(v) || PyFloat_CheckExact(v) || PyUnicode_CheckExact(v) || PyBool_Check(v);
}

// The list compilers leave subclasses, bools and integers outside int64 to Python.
inline bool instruction_int64(PyObject* value, int64_t& out) {
    if (!PyLong_CheckExact(value)) return false;
#if PY_VERSION_HEX >= 0x030C0000
    if (PyUnstable_Long_IsCompact(reinterpret_cast<PyLongObject*>(value))) {
        out = PyUnstable_Long_CompactValue(reinterpret_cast<PyLongObject*>(value));
        return true;
    }
#else
    // An int of at most one digit, whose size is its sign.
    const Py_ssize_t size = Py_SIZE(value);
    if (size >= -1 && size <= 1) {
        out = size == 0 ? 0 : size * static_cast<int64_t>(reinterpret_cast<PyLongObject*>(value)->ob_digit[0]);
        return true;
    }
#endif
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

// f as a plain C function, which no C++ exception may leave.
template <PyObject* (*f)(PyObject*, PyObject* const*, Py_ssize_t)>
SDIM_HOT PyObject* guarded(PyObject* self, PyObject* const* args, Py_ssize_t nargs) noexcept {
    try {
        return f(self, args, nargs);
    } catch (nanobind::python_error& e) {
        e.restore();
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    }
    return nullptr;
}

// A tuple of the items of the list `list`, or None when the list changed while the tuple was
// allocated.  Unlike PySequence_Tuple it is safe when that allocation runs the cyclic GC (Python 3.11).
nanobind::object list_items(nanobind::handle list);

void bind_tableau_run(nanobind::module_& m);
void bind_reference_model(nanobind::module_& m);  // reference_model.cpp
void bind_compile(nanobind::module_& m);
void bind_dem_build(nanobind::module_& m);  // dem_build.cpp
void bind_dem_core(nanobind::module_& m);  // dem_core.cpp
void bind_frame_prep(nanobind::module_& m);  // frame_prep.cpp
void bind_first_call(nanobind::module_& m);  // first_call.cpp
void bind_circuit_append(nanobind::module_& m);  // circuit_append.cpp
// append_known of circuit_append.cpp for C++ callers: 1 appended, 0 Python is to handle it, -1 an error.
int append_call(PyObject* circuit, PyObject* gate_name, PyObject* control, PyObject* target, PyObject* kwargs);
// Whether the function is sdim._native.gate_table_copy, and a call of it, which raises its errors.
bool is_gate_table_copy(PyObject* function);
void fill_gate_table(PyObject* gate_data, PyObject* gate_type, PyObject* templates, PyObject* aliases, PyObject* count);
// The columns of sdim._native's store_arrays, and its list of params: circuit_store.cpp. With texts, the
// list is for the caller alone: a detector without other parameters has its text there instead of a dict.
nanobind::object flat_columns(nanobind::handle store, std::vector<int64_t>& ends, std::vector<int64_t>& gates,
                              std::vector<int64_t>& kinds, std::vector<int64_t>& qudits, std::vector<int64_t>& targets,
                              bool texts = false, bool sums = true);
// Whether no gate of a store is forbidden and no parameter is an object that no gate takes, found without a copy. A table
// passes, and the reader of the columns looks at all of it.
bool plain_rows(nanobind::handle store, const bool* forbidden, std::size_t n_gates);
void bind_circuit_store(nanobind::module_& m);  // circuit_store.cpp
void bind_circuit_loops(nanobind::module_& m);  // circuit_loops.cpp
void bind_state_echelon(nanobind::module_& m);  // state_echelon.cpp
void bind_store_detectors(nanobind::module_& m);  // store_detectors.cpp
void bind_loop_prep(nanobind::module_& m);  // loop_prep.cpp
// The params of a row as the compile passes read them (see store_params_list): circuit_store.cpp.
nanobind::object row_params_to_read(nanobind::handle store, std::int64_t row);
void bind_dem_fused(nanobind::module_& m);  // dem_fused.cpp
void bind_dem_tables(nanobind::module_& m);  // dem_tables.cpp
void bind_dem_sampler(nanobind::module_& m);  // dem_sampler.cpp
void bind_frame_fused(nanobind::module_& m);  // frame_fused.cpp
void bind_frame_detectors(nanobind::module_& m);  // frame_detectors.cpp
void bind_frame_packed_setup(nanobind::module_& m);  // frame_packed_setup.cpp
void bind_frame_packed_out(nanobind::module_& m);  // frame_packed_out.cpp
void bind_cache_checks(nanobind::module_& m);  // cache_checks.cpp
void bind_store_checks(nanobind::module_& m);  // store_checks.cpp
void bind_observable_indices(nanobind::module_& m);  // observable_indices.cpp
void bind_fault_checks(nanobind::module_& m);  // fault_checks.cpp
void bind_dem_edges(nanobind::module_& m);  // dem_edges.cpp
void bind_frame_first(nanobind::module_& m);  // frame_first.cpp
void bind_decode_growth(nanobind::module_& m);    // decode_growth.cpp
void bind_decode_lift(nanobind::module_& m);      // decode_lift.cpp
void bind_dem_fast(nanobind::module_& m);         // dem_fast.cpp
void bind_decode_match(nanobind::module_& m);     // decode_match.cpp
void bind_decode_match_folded(nanobind::module_& m);  // decode_match_folded.cpp
void bind_match_reach(nanobind::module_& m);      // match_reach.cpp
void bind_tie_events(nanobind::module_& m);       // tie_events.cpp
void bind_decode_presolve(nanobind::module_& m);  // decode_presolve.cpp
void bind_decode_tables(nanobind::module_& m);    // decode_tables.cpp
void bind_phase_space(nanobind::module_& m);     // phase_space.cpp
void bind_frame_forward(nanobind::module_& m);   // frame_forward.cpp
void bind_periods(nanobind::module_& m);  // periods.cpp
void bind_frame_small(nanobind::module_& m);     // frame_small.cpp
void bind_circuit_core(nanobind::module_& m);    // circuit_core_calls.cpp
void bind_kept_rows(nanobind::module_& m);       // kept_rows.cpp
void bind_record_relations(nanobind::module_& m);  // record_relations.cpp
void bind_power_relations(nanobind::module_& m);   // power_relations.cpp
void bind_record_rows(nanobind::module_& m);     // record_rows.cpp
void bind_noise_rates(nanobind::module_& m);     // noise_rates.cpp
void bind_core_records(nanobind::module_& m);    // core_records.cpp
void bind_text_shot(nanobind::module_& m);       // text_shot.cpp
void bind_fixed_detectors(nanobind::module_& m); // fixed_detectors.cpp
void bind_first_row(nanobind::module_& m);       // first_row.cpp
void bind_next_records(nanobind::module_& m);    // next_records.cpp
void bind_m2d(nanobind::module_& m);             // m2d.cpp
void bind_shot_text(nanobind::module_& m);       // shot_text.cpp
void bind_graphlike_split(nanobind::module_& m);  // graphlike_split.cpp
void bind_correlated_match(nanobind::module_& m);  // correlated_match.cpp

}  // namespace sdim_native
