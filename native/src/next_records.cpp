// Program.sample_measurements for a few shots, with a plan that the program keeps, in one call from Python.
//
// It looks at everything that sdim.program and sdim._measurement_records.few_records look at, through the same names. When something is
// different from what a kept plan needs, it says so before it has drawn or changed anything, and the longer way answers the call. The
// rows, the draws from both generators and the state of the program are those of the longer way.
#include "compile.hpp"
#include "frame_small.hpp"
#include "numpy_out.hpp"
#include "output_pool.hpp"
#include "record_draw.hpp"
#include "scratch_lease.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

// The first array of a process comes from numpy.empty if it is too small for the pool, and up to kFirstBytes for few shots. To ask
// NumPy for what the pool needs takes longer. With more shots the pages that the second call finds in the pool are worth more.
constexpr uint64_t kFirstBytes = uint64_t{1} << 18;
constexpr int64_t kFirstShots = 64;

#define SDIM_NEXT_NAMES(X) \
    X(_AUTO_DTYPES) X(np) X(dtype) X(iinfo) \
    X(COMPOSITE) X(EVENTS) X(PendingIdentity) X(Program) X(_OperationStore) X(_PROGRAM_APPLY_GATE) X(_Pending) X(_exposed) X(_RECORD_DTYPES) X(_check_sample_dtype) \
    X(_FEW_SHOTS) X(_SMALL_BYTES) X(_THREAD_NS) X(shot_ns) \
    X(_TABLE_CALLS) X(_TABLE_SHOTS) X(__dict__) X(_lock) X(acquire) X(release) X(_calls) X(_chain) X(_default_isa) X(_draw_seed) \
    X(_fallback_threads) X(_native) X(_native_module) X(_own_shots) X(_pending_reference) X(_record_plan) X(_reference_seed) \
    X(_reference_records) X(_measurement_results) X(_lazy_tableau) X(_stabilizer_tableau) X(_sample_dtype) X(apply_gate) X(circuits) \
    X(closed) X(columns) X(dimension) X(expect) X(exposed) X(few) X(folded) X(from_table) X(initial) X(initial_tableau) X(itemsize) X(kept_core) \
    X(native) X(native_isa) X(nodes) X(noise) X(noisy) X(num_qudits) X(operations) X(params) X(pending) X(piece) X(plan) X(records) X(reset_columns) X(results) \
    X(rows) X(same_noise) X(seed) X(tableau) X(tables) X(unread) X(version)

struct Names {
#define X(name) PyObject* name = PyUnicode_InternFromString(#name);
    SDIM_NEXT_NAMES(X)
#undef X
    PyObject* frame_chain = PyUnicode_InternFromString("sdim.frame_chain");
};
const Names& names() {
    static const Names* const kept = new Names;     // for the life of the process
    return *kept;
}

nb::object checked(PyObject* made) {
    if (made == nullptr) throw nb::python_error();
    return nb::steal(made);
}
nb::object attr(nb::handle of, PyObject* name) { return checked(PyObject_GetAttr(of.ptr(), name)); }
// Null if it isn't there.
nb::object entry(nb::handle dict, PyObject* name) {
    PyObject* const found = PyDict_GetItemWithError(dict.ptr(), name);
    if (found == nullptr && PyErr_Occurred()) throw nb::python_error();
    return nb::borrow(found);
}
nb::object global(nb::handle module_dict, PyObject* name) {
    nb::object found = entry(module_dict, name);
    if (!found.is_valid()) throw nb::attribute_error(PyUnicode_AsUTF8(name));
    return found;
}
void put(nb::handle dict, PyObject* name, nb::handle value) {
    if (PyDict_SetItem(dict.ptr(), name, value.ptr()) != 0) throw nb::python_error();
}
bool truth(nb::handle value) {
    const int found = PyObject_IsTrue(value.ptr());
    if (found < 0) throw nb::python_error();
    return found != 0;
}
bool equal(nb::handle a, nb::handle b) {
    const int found = PyObject_RichCompareBool(a.ptr(), b.ptr(), Py_EQ);
    if (found < 0) throw nb::python_error();
    return found != 0;
}
Py_ssize_t length(nb::handle of) {
    const Py_ssize_t found = PyObject_Size(of.ptr());
    if (found < 0) throw nb::python_error();
    return found;
}
int64_t number(nb::handle value) {
    const long long found = PyLong_AsLongLong(value.ptr());
    if (found == -1 && PyErr_Occurred()) throw nb::python_error();
    return found;
}
bool is_size(nb::handle value, nb::handle of) { return number(value) == length(of); }
bool is_type(nb::handle value, nb::handle type) { return reinterpret_cast<PyObject*>(Py_TYPE(value.ptr())) == type.ptr(); }

// The detectors of a call, for values of any size. A thread keeps it, since new pages for each call take longer than the shots.
struct Room {
    std::vector<uint64_t> words;
    void trim() { trim_vectors(size_t{4} << 20, words); }
};

// The lock of a program for a block. No code of Python runs between the lock and the block, so a signal handler can't leave it held.
class Held {
public:
    explicit Held(nb::handle program) : lock_(attr(program, names()._lock)) {
        checked(PyObject_CallMethodNoArgs(lock_.ptr(), names().acquire));
    }
    ~Held() {
        nb::error_scope kept;
        Py_XDECREF(PyObject_CallMethodNoArgs(lock_.ptr(), names().release));
        PyErr_Clear();
    }
    Held(const Held&) = delete;
    Held& operator=(const Held&) = delete;

private:
    nb::object lock_;
};

class RecordCalls {
public:
    // The namespaces of the modules sdim.program, _measurement_records, _frame_forward, _sampling, _streams and _backend.
    RecordCalls(nb::dict program, nb::dict records, nb::dict frames, nb::dict sampling, nb::dict streams,
                nb::dict backend)
        : program_(std::move(program)), records_(std::move(records)), frames_(std::move(frames)), sampling_(std::move(sampling)), streams_(std::move(streams)),
          backend_(std::move(backend)),
          native_(global(backend_, names()._native)), isa_of_(global(backend_, names().native_isa)) {}

    // The array of a call, or None for one that the longer way has to answer. With `made` this is the call that has just made
    // the plan, and the last shot of the program can be any.
    nb::object next(nb::handle program, int64_t shots, nb::handle dtype, nb::handle bit_packed, nb::handle reset_columns, bool made) const {
        const Names& N = names();
        // few_records must convert user arguments before choosing a plan. A callback may change the circuit.
        if (!PyBool_Check(bit_packed.ptr()) || !PyBool_Check(reset_columns.ptr())) return nb::none();
        const Held held(program);
        const nb::object state = attr(program, N.__dict__), kept = entry(state, N._record_plan), pending = entry(state, N._pending_reference);
        if (!kept.is_valid() || kept.is_none()) return nb::none();
        if (!made && (!pending.is_valid() || !is_type(pending, global(records_, N._Pending)))) return nb::none();
        if (!has_usual_shots(program, state)) return nb::none();
        const nb::object plan = item(kept, 1), noise = attr(plan, N.noise);
        const bool packed = truth(bit_packed);
        // The other layout has another plan. But one without RESET columns serves both if each record has a column.
        if (!attr(plan, N.reset_columns).is(reset_columns) && (!truth(reset_columns) || !equal(attr(plan, N.columns), attr(plan, N.records)))) return nb::none();
        if (!made && (!attr(pending, N.plan).is(noise) || !attr(pending, N.initial).is_none() || !truth(attr(pending, N.results))
                      || !truth(attr(pending, N.tableau)))) {
            return nb::none();
        }
        const nb::object start_of = entry(state, N.initial_tableau), circuits = attr(program, N.circuits);
        if (!start_of.is_valid() || !is_type(start_of, global(program_, N.PendingIdentity)) || !PyList_CheckExact(circuits.ptr())
            || PyList_GET_SIZE(circuits.ptr()) != 1) {
            return nb::none();
        }
        RecordSizes sizes;
        const nb::object circuit = nb::borrow(PyList_GET_ITEM(circuits.ptr(), 0)), rows = attr(plan, N.rows), frame = attr(noise, N.native);
        const SmallFrame* const events = small_frame_of(frame);
        if (events == nullptr || !record_sizes(rows, sizes) || (packed && sizes.q != 2)) return nb::none();
        const nb::object q = attr(circuit, N.dimension);
        if (!PyLong_Check(q.ptr()) || number(q) != sizes.q || !is_same(circuit, q, item(kept, 0))) return nb::none();
        if (number(attr(plan, N.few)) < shots || number(attr(plan, N.piece)) < shots) return nb::none();
        if (truth(attr(plan, N.tables)) && !truth(checked(PyObject_CallMethodNoArgs(plan.ptr(), N.same_noise)))) return nb::none();
        Isa isa;
        if (!usual_isa(isa)) return nb::none();
        const nb::object type = dtype_of(dtype, q);
        if (type.is_none()) return nb::none();
        // Above _FEW_SHOTS a large output or much work is for the way with threads. few_records has asked if it calls this.
        if (!made && shots > number(global(program_, N._FEW_SHOTS))) {
            // RecordPlan.is_small
            const int64_t row = packed ? (sizes.columns + 7) / 8 : sizes.columns * number(attr(type, N.itemsize));
            if (shots * row > number(global(records_, N._SMALL_BYTES))) return nb::none();
            const double work = static_cast<double>(shots) * nb::cast<double>(attr(plan, N.shot_ns));
            if (work >= 2 * static_cast<double>(number(global(frames_, N._THREAD_NS)))) return nb::none();
        }
        const bool noisy = truth(attr(plan, N.noisy));
        if (noisy && !fits(*events, sizes)) return nb::none();
        return answer(program, state, plan, noise, rows, *events, sizes, shots, type, packed, noisy, isa);
    }

    // For the garbage collector: a module keeps this object, which has its namespace.
    static int traverse(PyObject* self, visitproc visit, void* arg) {
        Py_VISIT(Py_TYPE(self));
        if (!nb::inst_ready(self)) return 0;
        const auto* own = nb::inst_ptr<RecordCalls>(self);
        for (const nb::object* held : own->held()) Py_VISIT(held->ptr());
        return 0;
    }
    static int clear(PyObject* self) {
        const auto* own = nb::inst_ptr<RecordCalls>(self);
        for (const nb::object* held : own->held()) const_cast<nb::object*>(held)->reset();
        return 0;
    }

private:
    std::array<const nb::object*, 8> held() const { return {&program_, &records_, &frames_, &sampling_, &streams_, &backend_, &native_, &isa_of_}; }

    static nb::object item(nb::handle tuple, Py_ssize_t i) { return checked(PySequence_GetItem(tuple.ptr(), i)); }

    // Whether the events are those of the detectors of the rows.
    static bool fits(const SmallFrame& events, const RecordSizes& sizes) {
        int64_t detectors, observables, q;
        return events.sizes(detectors, observables, q) && detectors == sizes.detectors && observables == 0 && q == sizes.q;
    }

    // Draws from the two generators, leaves the shot without noise and makes the rows.
    nb::object answer(nb::handle program, nb::handle state, nb::handle plan, nb::handle noise, nb::handle rows, const SmallFrame& events,
                      const RecordSizes& sizes, int64_t shots, nb::handle type, bool packed, bool noisy, Isa isa) const {
        const Names& N = names();
        const int bytes = packed ? 1 : static_cast<int>(number(attr(type, N.itemsize)));
        const int64_t columns = packed ? (sizes.columns + 7) / 8 : sizes.columns;
        const uint64_t size = static_cast<uint64_t>(shots * columns) * static_cast<uint64_t>(bytes);
        const bool large = size >= output_pool::kMinBytes;
        const nb::object item_type = packed ? attr(plan, N.dtype) : nb::borrow(type);      // packed rows are at q = 2, where that is uint8
        auto& np = numpy_out_detail::numpy();
        const nb::object plain = nb::steal(large && (size > kFirstBytes || shots > kFirstShots) ? nullptr : np.first_empty());
        if (!large && !plain.is_valid() && !np.ok()) throw nb::python_error();
        expect(plan, shots);
        uint64_t start, gamma;
        const nb::object seed = checked(PyObject_CallNoArgs(global(frames_, N._draw_seed).ptr()));
        const uint64_t bits = PyLong_AsUnsignedLongLong(seed.ptr());
        if (PyErr_Occurred()) throw nb::python_error();
        stream_key_of(bits, start, gamma);
        leave(program, state, global(records_, N._Pending), noise);

        void* data = nullptr;
        nb::object out;
        if (large && !plain.is_valid()) {
            const Py_ssize_t dims[2] = {static_cast<Py_ssize_t>(shots), static_cast<Py_ssize_t>(columns)};
            out = checked(output_pool::new_array(item_type.ptr(), 2, dims, false, nullptr));
            data = nb::cast<nb::ndarray<nb::c_contig, nb::ndim<2>>>(out).data();
        } else {
            const auto rows_out = static_cast<size_t>(shots), columns_out = static_cast<size_t>(columns);
            out = checked(plain.is_valid() ? np.call_empty(plain.ptr(), item_type.ptr(), 2, rows_out, columns_out, data)
                                           : np.empty(item_type.ptr(), 2, rows_out, columns_out, data));
        }
        const bool from_table = truth(attr(plan, N.from_table));
        const int item = packed ? 0 : bytes;
        if (noisy && draw_records(rows, start, gamma, shots, events, from_table, static_cast<uint8_t*>(data), item, isa)) return out;
        ScratchLease<Room> room;
        uint8_t* det = nullptr;
        if (noisy) {
            const size_t words = static_cast<size_t>(shots * sizes.det_stride) / 8 + 1;
            if (room->words.size() < words) room->words.resize(words);
            det = reinterpret_cast<uint8_t*>(room->words.data());
            events.draw(start, gamma, shots, det, det, sizes.det_item, isa, from_table);
        }
        draw_records(rows, start, gamma, shots, det, static_cast<uint8_t*>(data), item, isa);
        return out;
    }

    // What sdim.program._record_fills finds out, and that nothing has taken the place of the extension.
    bool has_usual_shots(nb::handle program, nb::handle state) const {
        const Names& N = names();
        if (!truth(global(streams_, N.EVENTS)) || !truth(global(streams_, N.COMPOSITE))) return false;
        if (truth(global(backend_, N._fallback_threads)) || !global(backend_, N._native).is(native_)
            || !truth(global(backend_, N._native_module))) {
            return false;
        }
        if (entry(PyImport_GetModuleDict(), N.frame_chain).is_valid() && !checked(PyObject_CallNoArgs(global(program_, N._chain).ptr())).is_none()) {
            return false;
        }
        const nb::object kind = global(program_, N.Program);
        if (!is_type(program, kind)) return !truth(checked(PyObject_CallOneArg(global(program_, N._own_shots).ptr(), program.ptr())));
        return !entry(state, N.apply_gate).is_valid() && attr(kind, N.apply_gate).is(global(program_, N._PROGRAM_APPLY_GATE));
    }

    // _OperationStore.exposed, which only has to look further if there are nodes.
    static bool is_exposed(nb::handle store) {
        const Names& N = names();
        return truth(attr(store, N._exposed)) || (truth(attr(store, N.nodes)) && truth(checked(PyObject_CallMethodNoArgs(store.ptr(), N.exposed))));
    }

    // Whether the circuit is as it was when the plan was made with this key, see _is_core and _store_key.
    bool is_same(nb::handle circuit, nb::handle q, nb::handle key) const {
        const Names& N = names();
        // A circuit of another class can be without one.
        PyObject* const own = PyObject_GetAttr(circuit.ptr(), N.__dict__);
        if (own == nullptr) {
            if (!PyErr_ExceptionMatches(PyExc_AttributeError)) throw nb::python_error();
            PyErr_Clear();
            return false;
        }
        const nb::object state = nb::steal(own);
        if (!PyDict_Check(state.ptr())) return false;
        const nb::object store = entry(state, N.operations);
        if (!store.is_valid() || !is_type(store, global(program_, N._OperationStore)) || truth(attr(store, N.closed))) return false;
        const nb::object first = item(key, 0), n = attr(circuit, N.num_qudits);
        if (!PyUnicode_Check(first.ptr())) {        // (store, version, rows, pending, params, n, q, None)
            return first.is(store) && length(key) == 8 && !truth(attr(store, N.folded))
                   && !(truth(attr(store, N.nodes)) && truth(checked(PyObject_CallMethodNoArgs(store.ptr(), N.exposed))))
                   && equal(item(key, 1), attr(store, N.version)) && is_size(item(key, 2), attr(store, N.rows))
                   && is_size(item(key, 3), attr(store, N.pending)) && is_size(item(key, 4), attr(store, N.params))
                   && equal(item(key, 5), n) && equal(item(key, 6), q) && item(key, 7).is_none();
        }
        if (PyUnicode_CompareWithASCIIString(first.ptr(), "core") != 0 || length(key) != 5) return false;       // ("core", core, n, q, params)
        const nb::object core = item(key, 1), unread = attr(store, N.unread), params = item(key, 4);
        if (!equal(item(key, 2), n) || !equal(item(key, 3), q)) return false;
        if (!unread.is_none()) return item(item(unread, 1), 0).is(core);
        const nb::object known = attr(store, N.kept_core);
        if (known.is_none()) return false;
        const nb::object found = item(known, 2);
        if (found.is_none() || !item(found, 0).is(core) || truth(attr(store, N.pending)) || !equal(item(known, 0), attr(store, N.version))
            || !is_size(item(known, 1), attr(store, N.rows)) || is_exposed(store)) {
            return false;
        }
        const nb::object now = attr(store, N.params);
        if (!params.is_none()) return is_size(params, now);
        const nb::object all = checked(PySequence_Fast(now.ptr(), "params"));
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(all.ptr()); ++i) {
            if (PyDict_CheckExact(PySequence_Fast_GET_ITEM(all.ptr(), i))) return false;
        }
        return true;
    }

    bool usual_isa(Isa& isa) const {
        const Names& N = names();
        const nb::object now = global(backend_, N.native_isa);
        nb::object name = now.is(isa_of_) ? global(backend_, N._default_isa) : nb::none();
        if (name.is_none() && now.is(isa_of_)) {
            // What the first call of native_isa finds and keeps, without its way through Python, if the user has not chosen one.
            const char* const chosen = std::getenv("SDIM_NATIVE_ISA");
            if (chosen == nullptr || *chosen == '\0') {
                const std::string_view best = isa_name(best_isa());
                name = nb::str(best.data(), best.size());
                put(backend_, N._default_isa, name);
            }
        }
        if (name.is_none()) name = checked(PyObject_CallNoArgs(now.ptr()));
        if (!PyUnicode_Check(name.ptr())) return false;
        const char* const text = PyUnicode_AsUTF8(name.ptr());
        if (text == nullptr) throw nb::python_error();
        return isa_from_name(text, isa) && isa_supported(isa);
    }

    // Reuse the answers of _sample_dtype. Its cache is the default argument, even if a module
    // attribute has been replaced. With a custom converter, few_records also handles the draw.
    nb::object dtype_of(nb::handle dtype, nb::handle q) const {
        if (!PyLong_CheckExact(q.ptr())) return nb::none();
        const Names& N = names();
        const nb::object usual = entry(sampling_, N._RECORD_DTYPES);
        if (!usual.is_valid() || !PyTuple_CheckExact(usual.ptr()) || PyTuple_GET_SIZE(usual.ptr()) != 7) return nb::none();
        PyObject* const convert = PyTuple_GET_ITEM(usual.ptr(), 0);
        if (!PyFunction_Check(convert) || entry(records_, N._sample_dtype).ptr() != convert) return nb::none();
        PyObject* const defaults = PyFunction_GetDefaults(convert);
        if (defaults == nullptr || !PyTuple_CheckExact(defaults) || PyTuple_GET_SIZE(defaults) != 1) return nb::none();
        PyObject* const cache = PyTuple_GET_ITEM(defaults, 0);
        if (cache != PyTuple_GET_ITEM(usual.ptr(), 2) || !PyDict_CheckExact(cache)) return nb::none();

        nb::object key;
        if (PyType_CheckExact(dtype.ptr()) || PyUnicode_CheckExact(dtype.ptr())) {
            key = checked(PyTuple_Pack(2, dtype.ptr(), q.ptr()));
            if (nb::object found = entry(nb::handle(cache), key.ptr()); found.is_valid()) return found;
            // A Python class can supply a dtype descriptor. Resolve it in Python only once.
            if (PyType_CheckExact(dtype.ptr()) && (PyType_GetFlags(reinterpret_cast<PyTypeObject*>(dtype.ptr())) & Py_TPFLAGS_HEAPTYPE)) {
                return nb::none();
            }
        } else {
            // A dtype object runs no code of the user, since NumPy lets no Python class derive from np.dtype.
            PyObject* const kind = PyTuple_GET_ITEM(usual.ptr(), 4);
            if (!PyType_Check(kind) || !PyObject_TypeCheck(dtype.ptr(), reinterpret_cast<PyTypeObject*>(kind))) return nb::none();
        }
        // Only a cache miss reads NumPy and the fallback checker. Defer it if any lookup can run a hook.
        PyObject* const check = PyTuple_GET_ITEM(usual.ptr(), 1);
        PyObject* const numpy = PyTuple_GET_ITEM(usual.ptr(), 3);
        if (entry(sampling_, N._check_sample_dtype).ptr() != check
            || entry(sampling_, N.np).ptr() != numpy || !PyModule_CheckExact(numpy)
            || entry(sampling_, N._AUTO_DTYPES).ptr() != PyTuple_GET_ITEM(usual.ptr(), 6)) return nb::none();
        PyObject* const module = PyModule_GetDict(numpy);
        if (module == nullptr) throw nb::python_error();
        if (entry(nb::handle(module), N.dtype).ptr() != PyTuple_GET_ITEM(usual.ptr(), 4)
            || entry(nb::handle(module), N.iinfo).ptr() != PyTuple_GET_ITEM(usual.ptr(), 5)) return nb::none();
        // Finish _sample_dtype without looking up the same key twice. As in Python, descriptors
        // have no cache key and only the first 256 entries are kept.
        nb::object result = checked(PyObject_CallFunctionObjArgs(check, dtype.ptr(), q.ptr(), nullptr));
        if (key.is_valid() && length(nb::handle(cache)) < 256) put(nb::handle(cache), key.ptr(), result);
        return result;
    }

    // RecordPlan.expect, which can make a table in some calls.
    void expect(nb::handle plan, int64_t shots) const {
        const Names& N = names();
        const int64_t calls = number(attr(plan, N._calls)), most = number(global(records_, N._TABLE_CALLS));
        if (calls >= most) return;
        if (calls + 1 == most || shots >= number(global(records_, N._TABLE_SHOTS))) {
            checked(PyObject_CallMethodOneArg(plan.ptr(), N.expect, nb::int_(shots).ptr()));
        } else if (PyObject_SetAttr(plan.ptr(), N._calls, nb::int_(calls + 1).ptr()) != 0) {
            throw nb::python_error();
        }
    }

    // _leave of sdim._measurement_records: the shot without noise becomes the last one of the program.
    void leave(nb::handle program, nb::handle state, nb::handle kind, nb::handle noise) const {
        const Names& N = names();
        const nb::object seed = checked(PyObject_CallMethodNoArgs(program.ptr(), N._reference_seed));
        const nb::object none = nb::none(), shot = checked(PyType_GenericNew(reinterpret_cast<PyTypeObject*>(kind.ptr()), nullptr, nullptr));
        if (PyObject_SetAttr(shot.ptr(), N.plan, noise.ptr()) != 0 || PyObject_SetAttr(shot.ptr(), N.seed, seed.ptr()) != 0
            || PyObject_SetAttr(shot.ptr(), N.initial, none.ptr()) != 0) {
            throw nb::python_error();
        }
        put(state, N._pending_reference, shot);
        // Another method can have left results or a tableau.
        put(state, N._reference_records, none);
        put(state, N._measurement_results, none);
        put(state, N._stabilizer_tableau, none);
        if (entry(state, N._lazy_tableau).is_valid() && PyDict_DelItem(state.ptr(), N._lazy_tableau) != 0) throw nb::python_error();
    }

    nb::object program_, records_, frames_, sampling_, streams_, backend_, native_, isa_of_;
};

}  // namespace

void bind_next_records(nb::module_& m) {
    static PyType_Slot slots[] = {{Py_tp_traverse, reinterpret_cast<void*>(&RecordCalls::traverse)},
                                  {Py_tp_clear, reinterpret_cast<void*>(&RecordCalls::clear)},
                                  {0, nullptr}};
    nb::class_<RecordCalls>(m, "_RecordCalls", nb::type_slots(slots))
        .def(nb::init<nb::dict, nb::dict, nb::dict, nb::dict, nb::dict, nb::dict>())
        .def("next", &RecordCalls::next, nb::arg("program"), nb::arg("shots"), nb::arg("dtype").none(), nb::arg("bit_packed").none(),
             nb::arg("reset_columns").none(), nb::arg("made") = false);
}

}  // namespace sdim_native
