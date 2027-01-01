// sdim.dem._compile on a circuit held as an _OperationStore in one call: the passes of
// dem_parts.hpp one after the other, with the array steps between them that _compile does in
// NumPy (the fields of the store, the split of the noise gates, the incidence of the records).
#include "compile.hpp"
#include "numpy_out.hpp"
#include "dem_parts.hpp"
#include "scratch_lease.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

nb::object n_det_obj(int64_t v) { return nb::int_(v); }

nb::object to_numpy(std::vector<int64_t>&& values) {
    return numpy_array<int64_t>(std::move(values));
}

// The working vectors of dem_compile_store (see scratch_lease.hpp); the passes' results that hold
// Python objects stay in the call, and borrow only their vectors from here.
struct FusedScratch {
    std::vector<int64_t> ir_index, noise_gid, noise_q, noise_t, block_of, op_gid, op_qa, op_qb, op_scalar, rptr,
        rtgt, rcoef, gate_op, recs, tgts, coefs;
    NoiseRowInts row_ints;
    StoreIr ir;
    DemPrep prep;

    void trim() {
        trim_vectors(kScratchBound, ir_index, noise_gid, noise_q, noise_t, block_of, op_gid, op_qa, op_qb, op_scalar,
                     rptr, rtgt, rcoef, gate_op, recs, tgts, coefs,
                     row_ints.codes, row_ints.q0, row_ints.q1, row_ints.gate, row_ints.prob, row_ints.pi, ir.ir,
                     ir.noise_kind, ir.noise_mode, ir.detector_at, ir.detector_seen, ir.noise_log_q, prep.qb,
                     prep.mul_a, prep.mul_inv, prep.rec_of_op);
    }
};

// Lends `a`'s vectors to `b` until it goes, which swaps them back.
struct Borrow {
    std::vector<int64_t>& a;
    std::vector<int64_t>& b;
    Borrow(std::vector<int64_t>& a_, std::vector<int64_t>& b_) : a(a_), b(b_) { a.swap(b); }
    ~Borrow() { a.swap(b); }
};

// The unit-fault responses of `_compile` (its arguments of _Compiled after the dimension) for the
// store's block arrays, or None where `_compile` would take another path or raise: nothing here
// raises an error of its own, so the caller then runs `_compile`'s own steps, which raise theirs in
// their order.  The noise gates are read from the store (noise_rows_arrays), the IR of the other
// gates is the store's (store_ir) without them, and the detectors take the cached terms of
// `resolve` (store_terms).
template <typename Column>
nb::object dem_compile_store(const Column& ends, const Column& gate_ids, const Column& kinds, nb::list params,
                             const Column& qudits, const Column& targets, int64_t n_qudits, nb::handle dimension,
                             int64_t d, nb::handle resolve,
                             int64_t n1_id, double den1,
                             double den2, double den4, DemInt64 probe_count, DemInt64 probe_qudit,
                             DemInt64 probe_kind, DemInt64 code_two_qudit, nb::handle class_rows,
                             nb::handle names, bool merge) {
    const size_t blocks = ends.size();
    const size_t count = qudits.size();
    if (gate_ids.size() != blocks || kinds.size() != blocks || targets.size() != count ||
        static_cast<size_t>(PyList_GET_SIZE(params.ptr())) != blocks)
        return nb::none();
    // Count the noise rows while checking the block ends.
    size_t n_noise = 0;
    int64_t last = 0;
    for (size_t b = 0; b < blocks; ++b) {
        const int64_t end = ends.data()[b];
        if (end < last) return nb::none();
        const int64_t g = gate_ids.data()[b];
        if (g == 17 || g == 18) n_noise += static_cast<size_t>(end - last);
        last = end;
    }
    if (static_cast<size_t>(last) != count || n_qudits < 0) return nb::none();
    ScratchLease<FusedScratch> lease;
    FusedScratch& sc = *lease;
    std::vector<int64_t>& ir_index = sc.ir_index;
    std::vector<int64_t>& noise_gid = sc.noise_gid;
    std::vector<int64_t>& noise_q = sc.noise_q;
    std::vector<int64_t>& noise_t = sc.noise_t;
    std::vector<int64_t>& block_of = sc.block_of;
    ir_index.resize(n_noise);
    noise_gid.resize(n_noise);
    noise_q.resize(n_noise);
    noise_t.resize(n_noise);
    block_of.resize(n_noise);
    // The checks and split of split_noise_core, directly on blocks. No expanded
    // gate ids or None masks, and the block of each noise gate is already known.
    size_t start = 0, omitted = 0, next = 0;
    for (size_t b = 0; b < blocks; ++b) {
        const size_t end = static_cast<size_t>(ends.data()[b]);
        if (end < start || end > count) return nb::none();
        const int64_t g = gate_ids.data()[b], kind = kinds.data()[b];
        const bool check_q = (kind & 1) && (g < 19 || g > 21);
        const bool check_t = (kind & 2) && ((g >= 9 && g <= 13) || g == 18);
        if (check_q)
            for (size_t i = start; i < end; ++i)
                if (qudits.data()[i] < -n_qudits || qudits.data()[i] >= n_qudits) return nb::none();
        if (check_t)
            for (size_t i = start; i < end; ++i)
                if (targets.data()[i] < -n_qudits || targets.data()[i] >= n_qudits) return nb::none();
        if (g == 17 || g == 18) {
            if (end - start > n_noise - next) return nb::none();
            for (size_t i = start; i < end; ++i, ++next) {
                ir_index[next] = static_cast<int64_t>(i - omitted);
                noise_gid[next] = g;
                noise_q[next] = qudits.data()[i];
                noise_t[next] = targets.data()[i];
                block_of[next] = static_cast<int64_t>(b);
            }
        } else if (g == 0) {
            omitted += end - start;
        }
        start = end;
    }
    if (next != n_noise) return nb::none();
    NoiseRowInts& row_ints = sc.row_ints;
    row_ints.only = !names.is_none();
    nb::object rows = noise_rows_core(span(noise_gid), span(noise_q), span(noise_t), span(block_of), params.ptr(),
                                      span(ir_index), n1_id, n_qudits, den1, den2, den4, &row_ints,
                                      class_rows.ptr());
    // One row per gate, or per subgroup of a gate of class keys (row_ints.gate holds each row's gate).
    if (rows.is_none() || row_ints.gate.size() != row_ints.codes.size()) return nb::none();
    // From here on nothing depends on `names`, so a refusal is one for the call without it as well.
    const nb::object refused = row_ints.only ? nb::object(nb::bool_(false)) : nb::object(nb::none());
    // The DEM reads no noise modes, so none are computed.
    StoreIr& ir = sc.ir;
    // noise_rows_core has read every noise gate's params (a table of class keys included), and the noise
    // rows are dropped below.
    if (!store_ir_core(span(ends), span(gate_ids), span(kinds), params.ptr(), span(qudits), span(targets), n_qudits,
                       dimension, nb::none(), ir, true))
        return nb::none();
    StoreTerms terms;
    Borrow borrow_recs(sc.recs, terms.recs), borrow_tgts(sc.tgts, terms.tgts), borrow_coefs(sc.coefs, terms.coefs);
    if (!store_terms_core(span(ends), span(gate_ids), params.ptr(), span(ir.detector_at), span(ir.detector_seen),
                          resolve, terms) ||
        !terms.error.is_none())
        return refused;

    // The IR rows of the gates other than noise gates.
    const size_t n_rows = ir.ir.size() / 4;
    // ir_index is strictly increasing, so the intervals between noise rows
    // are exactly the rows to keep. A callback may have shortened the IR.
    if (n_noise && static_cast<size_t>(ir_index.back()) >= n_rows) return nb::none();
    const size_t n_ops = n_rows - n_noise;
    std::vector<int64_t>& op_gid = sc.op_gid;
    std::vector<int64_t>& op_qa = sc.op_qa;
    std::vector<int64_t>& op_qb = sc.op_qb;
    std::vector<int64_t>& op_scalar = sc.op_scalar;
    op_gid.resize(n_ops);
    op_qa.resize(n_ops);
    op_qb.resize(n_ops);
    op_scalar.resize(n_ops);
    for (size_t k = 0, from = 0; k <= n_noise; ++k) {
        const size_t to = k == n_noise ? n_rows : static_cast<size_t>(ir_index[k]);
        for (size_t r = from; r < to; ++r) {
            const int64_t* row = ir.ir.data() + 4 * r;
            op_gid[r - k] = row[0];
            op_qa[r - k] = row[1];
            op_qb[r - k] = row[2];
            op_scalar[r - k] = row[3];
        }
        from = to + 1;
    }
    DemPrep& prep = sc.prep;
    if (!dem_prep_core(span(op_gid), span(op_qa), span(op_qb), span(op_scalar), n_qudits, d, prep) || prep.error != 0)
        return refused;
    const int64_t n_recs = prep.n_recs;

    // The incidence: (record, target, coefficient) sorted by record and then target, stably.
    const std::vector<int64_t>& inc_rec = terms.recs;
    const std::vector<int64_t>& inc_tgt = terms.tgts;
    const std::vector<int64_t>& inc_coef = terms.coefs;
    const size_t n_inc = inc_rec.size();
    if (inc_tgt.size() != n_inc || inc_coef.size() != n_inc) return nb::none();
    std::vector<int64_t>& rptr = sc.rptr;
    std::vector<int64_t>& rtgt = sc.rtgt;
    std::vector<int64_t>& rcoef = sc.rcoef;
    rptr.assign(static_cast<size_t>(n_recs) + 1, 0);
    for (int64_t r : inc_rec) {
        if (r < 0 || r >= n_recs) return nb::none();
        ++rptr[static_cast<size_t>(r) + 1];
    }
    // Start each write cursor at its row's first slot. Filling the row advances
    // rptr[r + 1] to its final end offset, including for empty records.
    int64_t offset = 0;
    for (size_t r = 1; r < rptr.size(); ++r) {
        const int64_t length = rptr[r];
        rptr[r] = offset;
        offset += length;
    }
    rtgt.resize(n_inc);
    rcoef.resize(n_inc);
    // store_terms_core numbers targets in order within each kind, even when
    // detectors and observables alternate. Scatter detectors first and then
    // observables, retaining input order for equal (record, target) pairs.
    const auto scatter = [&](bool logical) {
        for (size_t k = 0; k < n_inc; ++k) {
            if ((inc_tgt[k] >= terms.n_det) != logical) continue;
            const size_t at = static_cast<size_t>(rptr[static_cast<size_t>(inc_rec[k]) + 1]++);
            rtgt[at] = inc_tgt[k];
            rcoef[at] = inc_coef[k];
        }
    };
    if (terms.n_det) scatter(false);
    if (terms.n_obs) scatter(true);

    // The rows of the noise gates, each probed after the gate before the row's gate.
    std::vector<int64_t>& gate_op = sc.gate_op;
    const size_t n_noise_rows = row_ints.codes.size();
    gate_op.resize(n_noise_rows);
    for (size_t k = 0; k < n_noise_rows; ++k) {
        const int64_t g = row_ints.gate[k];
        if (g < 0 || static_cast<size_t>(g) >= n_noise) return nb::none();
        // Exactly g earlier noise rows precede noise gate g in the IR.
        gate_op[k] = ir_index[static_cast<size_t>(g)] - g - 1;
    }
    DemResponses out;
    if (dem_responses_core(span(op_gid), span(op_qa), span(prep.qb), span(prep.mul_a), span(prep.mul_inv),
                           span(prep.rec_of_op), span(rptr), span(rtgt), span(rcoef), span(row_ints.codes),
                           span(row_ints.q0), span(row_ints.q1), span(gate_op), span(probe_count), span(probe_qudit),
                           span(probe_kind), span(code_two_qudit), d, n_qudits, out) != 0)
        return refused;
    if (row_ints.only) {
        nb::object columns = model_columns_of_rows(row_ints, span(ir_index), names.ptr(), d, merge,
                                                   span(out.probe_start), span(out.ptr), span(out.tgt), span(out.val));
        if (columns.is_none()) return columns;
        return nb::make_tuple(terms.n_det, terms.n_obs, terms.det_labels, terms.obs_labels, columns);
    }
    return nb::make_tuple(n_det_obj(terms.n_det), n_det_obj(terms.n_obs), terms.det_labels, terms.obs_labels,
                          rows[0], rows[1], rows[5], rows[4], rows[2], rows[3], rows[6], rows[7], rows[8],
                          to_numpy(std::move(out.probe_start)), to_numpy(std::move(out.ptr)),
                          to_numpy(std::move(out.tgt)), to_numpy(std::move(out.val)));
}

// Whether value is a list or tuple of plain values.
bool plain_items(PyObject* value) {
    if (!PyList_CheckExact(value) && !PyTuple_CheckExact(value)) return false;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(value); ++i)
        if (!plain_value(PySequence_Fast_GET_ITEM(value, i))) return false;
    return true;
}

#ifndef Py_GIL_DISABLED
// The key of sdim.dem._class_cache_key. The table can be a live dict, so collect
// strong references before allocating any tuples, even if an allocation runs GC.
// Any non-built-in entry stays with the ordinary validator and cannot hit the cache.
nb::object dem_class_cache_key(nb::handle table, nb::handle dimension, nb::handle sites) {
    constexpr Py_ssize_t max_entries = 15;
    int64_t arity;
    if (!PyDict_CheckExact(table.ptr()) || !PyLong_CheckExact(dimension.ptr()) ||
        !instruction_int64(sites.ptr(), arity) || (arity != 1 && arity != 2)) return nb::none();
    const Py_ssize_t count = PyDict_GET_SIZE(table.ptr());
    if (count > max_entries) return nb::none();
    nb::object saved[2 * max_entries];
    Py_ssize_t pos = 0, used = 0;
    PyObject *key, *value;
    while (PyDict_Next(table.ptr(), &pos, &key, &value)) {
        if (used >= count || (!PyFloat_CheckExact(value) && !PyLong_CheckExact(value))) return nb::none();
        if (PyTuple_CheckExact(key)) {
            if (PyTuple_GET_SIZE(key) != 2 * arity) return nb::none();
            for (Py_ssize_t k = 0; k < 2 * arity; ++k) {
                PyObject* digit = PyTuple_GET_ITEM(key, k);
                if (!PyLong_CheckExact(digit) && !PyUnicode_CheckExact(digit)) return nb::none();
            }
        } else if (!PyUnicode_CheckExact(key)) {
            return nb::none();
        }
        saved[2 * used] = nb::borrow(key);
        saved[2 * used + 1] = nb::borrow(value);
        ++used;
    }
    if (used != count) return nb::none();
    nb::object entries = nb::steal(PyTuple_New(count));
    if (!entries.is_valid()) throw nb::python_error();
    for (Py_ssize_t i = 0; i < count; ++i) {
        value = saved[2 * i + 1].ptr();
        PyObject* item = PyTuple_Pack(3, saved[2 * i].ptr(), reinterpret_cast<PyObject*>(Py_TYPE(value)), value);
        if (item == nullptr) throw nb::python_error();
        PyTuple_SET_ITEM(entries.ptr(), i, item);
    }
    return nb::make_tuple(dimension, sites, entries);
}
#endif

// For a fresh DEM only. A class table can expand a noise gate into several
// independent rows. The existing split still performs all validation and the
// expansion. Restrict the probe to bounded dictionaries that cannot run user
// callbacks during hashing, equality checks or probability conversion.
bool plain_class_table(PyObject* params, PyObject* key, PyObject* value, int width) {
    if (!PyDict_CheckExact(value) || PyDict_GET_SIZE(params) != 1 || !PyDict_GET_SIZE(value) ||
        PyDict_GET_SIZE(value) >= (1 << width) ||
        PyUnicode_CompareWithASCIIString(key, "pauli_probs") != 0) return false;
    Py_ssize_t pos = 0;
    PyObject *name, *prob;
    while (PyDict_Next(value, &pos, &name, &prob)) {
        if (!PyTuple_CheckExact(name) || PyTuple_GET_SIZE(name) != width || !PyFloat_CheckExact(prob)) return false;
        bool starred = false;
        for (int i = 0; i < width; ++i) {
            PyObject* digit = PyTuple_GET_ITEM(name, i);
            if (PyLong_CheckExact(digit) && !PyObject_IsTrue(digit)) continue;
            if (!PyUnicode_CheckExact(digit) || PyUnicode_GET_LENGTH(digit) != 1 ||
                PyUnicode_CompareWithASCIIString(digit, "*") != 0) return false;
            starred = true;
        }
        if (!starred) return false;
    }
    return true;
}

// Whether the keys of a dict are strings and its values plain. Another object is not looked into.
bool plain_params(PyObject* params, bool indices, int width = 0) {
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_CheckExact(params) && PyDict_Next(params, &pos, &key, &value))
        if (!PyUnicode_CheckExact(key) || !(plain_value(value) || (indices && plain_items(value)) ||
                                           (width && plain_class_table(params, key, value, width)))) return false;
    return true;
}

// flat_columns for a store whose params are all plain, as store_columns reads blocks with
// plain_only: params lookup and table conversion can run user code, which a try must not. Else None.
nb::object plain_columns(nb::handle store, std::vector<int64_t>& ends, std::vector<int64_t>& ids,
                         std::vector<int64_t>& kinds, std::vector<int64_t>& qudits, std::vector<int64_t>& targets,
                         bool indices, bool classes = false) {
    nb::object params = flat_columns(store, ends, ids, kinds, qudits, targets, true);
    for (Py_ssize_t b = 0; b < PyList_GET_SIZE(params.ptr()); ++b) {
        const int width = !classes ? 0 : ids[b] == 17 ? 2 : ids[b] == 18 ? 4 : 0;
        if (!plain_params(PyList_GET_ITEM(params.ptr(), b), indices, width)) return nb::none();
    }
    return params;
}

}  // namespace

nb::object block_columns(nb::handle blocks, std::vector<int64_t>& ends, std::vector<int64_t>& ids,
                         std::vector<int64_t>& kinds, std::vector<int64_t>& qudits, std::vector<int64_t>& targets,
                         bool indices) {
    return PyList_CheckExact(blocks.ptr())
        ? store_columns(nb::borrow<nb::list>(blocks), PyList_GET_SIZE(blocks.ptr()), ends, ids, kinds, qudits, targets, true)
        : plain_columns(blocks, ends, ids, kinds, qudits, targets, indices);
}

nb::object instruction_columns(nb::handle operations, nb::handle cls, nb::handle names, std::vector<int64_t>& ends,
                               std::vector<int64_t>& ids, std::vector<int64_t>& kinds, std::vector<int64_t>& qudits,
                               std::vector<int64_t>& targets) {
    enum { kId, kQudit, kTarget, kParams, kFields };
    static PyObject* const* const fields = [] {
        static PyObject* made[kFields + 1];
        const char* const names[kFields + 1] = {"gate_id", "qudit_index", "target_index", "params", "name"};
        for (int f = 0; f <= kFields; ++f) made[f] = PyUnicode_InternFromString(names[f]);
        return made;
    }();
    // After an attribute that did not read: Python then meets the same error, but another one goes on from here.
    const auto unread = [] {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError) && !PyErr_ExceptionMatches(PyExc_TypeError)) throw nb::python_error();
        PyErr_Clear();
    };
    if (!PyList_CheckExact(operations.ptr()) || !PyDict_CheckExact(names.ptr())) return nb::none();
    nb::list params;
    PyObject* last_params = nullptr;  // of the last block, which `params` keeps alive
    bool named = false;               // whether the gate of the last block is one of `names`
    const Py_ssize_t count = PyList_GET_SIZE(operations.ptr());
    qudits.reserve(static_cast<size_t>(count));
    targets.reserve(static_cast<size_t>(count));
    for (Py_ssize_t i = 0; i < count; ++i) {
        // Reading an attribute can run Python code, which could change the list.
        if (PyList_GET_SIZE(operations.ptr()) != count) return nb::none();
        const nb::object item = nb::borrow(PyList_GET_ITEM(operations.ptr(), i));
        if (reinterpret_cast<PyObject*>(Py_TYPE(item.ptr())) != cls.ptr()) return nb::none();
        nb::object value[kFields];
        for (int f = 0; f < kFields; ++f) {
            value[f] = nb::steal(PyObject_GetAttr(item.ptr(), fields[f]));
            if (!value[f].is_valid()) {
                unread();
                return nb::none();
            }
        }
        int64_t id, qudit = 0, target = 0;
        const bool on = !value[kQudit].is_none(), two = !value[kTarget].is_none();
        if (!instruction_int64(value[kId].ptr(), id) || (on && !instruction_int64(value[kQudit].ptr(), qudit)) ||
            (two && !instruction_int64(value[kTarget].ptr(), target)))
            return nb::none();
        const int64_t kind = static_cast<int64_t>(on) | static_cast<int64_t>(two) << 1;
        if (!i || named || id != ids.back() || kind != kinds.back() || value[kParams].ptr() != last_params) {
            if (!PyDict_CheckExact(value[kParams].ptr()) || !plain_params(value[kParams].ptr(), true)) return nb::none();
            PyObject* const wanted = PyDict_GetItemWithError(names.ptr(), value[kId].ptr());
            if (!wanted && PyErr_Occurred()) throw nb::python_error();
            named = wanted != nullptr;
            if (named) {
                const nb::object name = nb::steal(PyObject_GetAttr(item.ptr(), fields[kFields]));
                if (!name.is_valid()) unread();
                if ((on && !two) || !name.is_valid() || !PyUnicode_CheckExact(name.ptr()) ||
                    PyUnicode_Compare(wanted, name.ptr()) != 0)
                    return nb::none();
            }
            ids.push_back(id);
            kinds.push_back(kind);
            ends.push_back(i);
            params.append(value[kParams]);
            last_params = value[kParams].ptr();
        }
        ends.back() = static_cast<int64_t>(i) + 1;
        qudits.push_back(qudit);
        targets.push_back(target);
    }
    return params;
}

namespace {

// blocks is an _OperationStore without odd rows and loops, or a list of tuples of calls.
nb::object dem_from_blocks(nb::handle blocks, int64_t n_qudits, nb::handle dimension, int64_t d, nb::handle resolve,
                           int64_t n1_id, double den1, double den2, double den4, DemInt64 probe_count,
                           DemInt64 probe_qudit, DemInt64 probe_kind, DemInt64 code_two_qudit, nb::handle class_rows,
                           nb::handle names, bool merge, DemBool forbidden) {
    // Most refusals are a T gate or a table without class keys, so look for them before the columns are copied.
    if (!PyList_CheckExact(blocks.ptr()) && !plain_rows(blocks, forbidden.data(), forbidden.shape(0)))
        return nb::none();
    std::vector<int64_t> ends, ids, kinds, qudits, targets;
    nb::object params = PyList_CheckExact(blocks.ptr())
        ? block_columns(blocks, ends, ids, kinds, qudits, targets)
        : plain_columns(blocks, ends, ids, kinds, qudits, targets, false, true);
    if (params.is_none()) return params;
    for (int64_t id : ids)
        if (static_cast<size_t>(id) >= forbidden.shape(0) || forbidden.data()[id]) return nb::none();
    return dem_compile_store(ends, ids, kinds, nb::borrow<nb::list>(params), qudits, targets, n_qudits, dimension,
                             d, resolve, n1_id, den1, den2, den4, probe_count, probe_qudit, probe_kind, code_two_qudit,
                             class_rows, names, merge);
}

}  // namespace

void bind_dem_fused(nb::module_& m) {
#ifndef Py_GIL_DISABLED
    m.def("dem_class_cache_key", &dem_class_cache_key, "table"_a.none(), "dimension"_a.none(), "sites"_a.none(),
          "Return the typed class cache key, or None if the split needs an uncached read.");
#endif
    m.def("dem_from_blocks", &dem_from_blocks,
          "Fresh extraction from store blocks; defer forbidden gates to the usual Python error path.");
    m.def("dem_compile_store", &dem_compile_store<DemInt64>, "ends"_a.noconvert(), "gate_ids"_a.noconvert(),
          "kinds"_a.noconvert(), "params"_a, "qudits"_a.noconvert(), "targets"_a.noconvert(), "n_qudits"_a,
          "dimension"_a, "d"_a, "resolve"_a, "n1_id"_a, "den1"_a, "den2"_a, "den4"_a,
          "probe_count"_a.noconvert(), "probe_qudit"_a.noconvert(), "probe_kind"_a.noconvert(),
          "code_two_qudit"_a.noconvert(), "class_rows"_a = nb::none(),
          "names"_a = nb::none(), "merge"_a = true,
          "The arguments of sdim.dem._Compiled after the dimension for a circuit held as a store, from its block "
          "arrays in one call, or None where sdim.dem._compile takes another path or raises.");
}

}  // namespace sdim_native
