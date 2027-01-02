// The Python module sdim._native.
//
// sdim imports it lazily, through sdim._backend, and never at `import sdim`.
// The build forces array_args.hpp into every source. The editable build's check of the sources alone
// compiles without it and without this definition.
#if defined(SDIM_FORCES_ARRAY_ARGS) && !defined(SDIM_ARRAY_ARGS)
#error "compile every source of the extension with array_args.hpp forced in (native/CMakeLists.txt)"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#include "flip_simulator.hpp"
#include "axpy_mod.hpp"
#include "numpy_out.hpp"
#include "qubit_sweep.hpp"
#include "compile.hpp"
#include "cpu.hpp"
#include "environment.hpp"
#include "dem_walk.hpp"
#include "dem_chain.hpp"
#include "frame_events.hpp"
#include "poisson_rate.hpp"
#include "xdem_one.hpp"
#include "magic_plan.hpp"
#include "magic_shots.hpp"
#include "xdem_shots.hpp"
#include "xdem_read.hpp"
#include "xdem_write.hpp"
#include "xdem_text.hpp"
#include "stim_read.hpp"
#include "frame_kernel.hpp"
#include "fault_count.hpp"
#include "chp_text.hpp"
#include "tableau_gates.hpp"
#include "text_write.hpp"
#include "poisson_rows.hpp"
#include "poisson_sparse.hpp"
#include "utf8_of.hpp"
#include "gpu_out.hpp"
#include "shot_decoder.hpp"

namespace sdim_native {
void bind_magic_compile(nanobind::module_& m);   // magic_compile.cpp
}

namespace nb = nanobind;
using namespace nb::literals;
using sdim_native::XdemProbabilities;
using sdim_native::xdem_index;
using sdim_native::xdem_probability;

namespace sdim_native {
void bind_clifford_string(nb::module_& m);  // clifford_string.cpp
void bind_matmul_mod(nb::module_& m);  // matmul_mod.cpp
void bind_pauli_bits(nb::module_& m);   // pauli_bits.cpp
void bind_pauli_string(nb::module_& m);  // pauli_string.cpp
void bind_pauli_digits(nb::module_& m); // pauli_digits.cpp
void bind_pauli_run(nb::module_& m);    // pauli_run.cpp
void bind_pauli_rows(nb::module_& m);   // pauli_rows.cpp
void bind_pauli_store(nb::module_& m);  // pauli_store.cpp
void bind_pauli_tiles(nb::module_& m);  // pauli_tiles.cpp
void bind_symbol_run(nb::module_& m);   // symbol_run.cpp
void bind_prime_power_frame(nb::module_& m);     // prime_power_frame.cpp
void bind_symbol_shots(nb::module_& m); // symbol_shots.cpp
void bind_feedback_rewrite(nb::module_& m); // feedback_rewrite.cpp
void bind_tableau_algebra(nb::module_& m);  // tableau_algebra.cpp
void bind_worker_wait(nb::module_& m);      // worker_wait.cpp
void bind_state_values(nb::module_& m);  // state_values.cpp
}

namespace {

using Int64Vector = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using BoolVector = nb::ndarray<bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// glibc before 2.39 (bug 19924) has __tls_get_addr take a slow path, on every thread-local
// access of every module (libpython's included), while the thread's DTV generation is behind the
// newest loaded module that has thread-local storage, and it catches up only when the thread
// accesses the thread-local storage of that module.  This module is usually the newest, being
// loaded on the first circuit operation, so one access at load keeps the importing thread on the
// fast path; without it the interpreter ran ~20% slower afterwards.  Nothing reads the value.
// sdim/_tls.py does the same for NumPy's extension.
thread_local volatile int tls_generation_touch = 0;

template <typename T>
void bind_dense_rows(nb::module_& m) {
    using sdim_native::as_given;
    using Indices = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given>;
    using Values = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu, as_given>;
    using Rows = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu, as_given>;
    m.def("scatter_rows", [](Indices offsets, Indices cols, Values values, Rows out) {
        const auto n = out.shape(0), width = out.shape(1), entries = cols.shape(0);
        if (offsets.shape(0) != n + 1 || entries != values.shape(0))
            throw nb::value_error("inconsistent sparse row shapes");
        if (reinterpret_cast<std::uintptr_t>(offsets.data()) % alignof(int64_t) ||
            reinterpret_cast<std::uintptr_t>(cols.data()) % alignof(int64_t) ||
            reinterpret_cast<std::uintptr_t>(values.data()) % alignof(T) ||
            reinterpret_cast<std::uintptr_t>(out.data()) % alignof(T))
            throw nb::value_error("scatter_rows needs aligned arrays");
        if (offsets.data()[0] != 0 || static_cast<uint64_t>(offsets.data()[n]) != entries)
            throw nb::value_error("sparse offsets must cover every entry");
        nb::gil_scoped_release release;
        std::size_t pos = 0;
        for (std::size_t r = 0; r < n; ++r) {
            const auto end = static_cast<uint64_t>(offsets.data()[r + 1]);
            if (end < pos || end > entries)
                throw nb::value_error("sparse offsets must be nondecreasing and within the entry array");
            for (; pos < end; ++pos) {
                auto c = cols.data()[pos];
                if (c < 0) c += static_cast<int64_t>(width);
                if (static_cast<uint64_t>(c) >= width)
                    throw nb::index_error("detector index out of bounds");
                out.data()[r * width + static_cast<std::size_t>(c)] = values.data()[pos];
            }
        }
    }, "offsets"_a.noconvert(), "columns"_a.noconvert(), "values"_a.noconvert(), "out"_a.noconvert());
}

sdim_native::Isa resolve_isa(const std::string& name) {
    if (name == "auto") {
        return sdim_native::best_isa();
    }
    sdim_native::Isa isa;
    if (!sdim_native::isa_from_name(name, isa)) {
        throw nb::value_error(("unknown isa '" + name + "': use 'auto', 'scalar', 'sse2', 'avx2', 'avx512' or 'neon'").c_str());
    }
    if (!sdim_native::isa_supported(isa)) {
        throw nb::value_error(("isa '" + name + "' is not supported by this CPU or this build of sdim._native").c_str());
    }
    return isa;
}

// See instruction_fields below.
bool read_instruction_fields(nb::handle operations, int64_t* gid, int64_t* qudit, int64_t* target,
                             bool* qudit_none, bool* target_none, std::size_t count) {
    PyObject* ops = operations.ptr();
    if (!PyList_CheckExact(ops) || static_cast<std::size_t>(PyList_GET_SIZE(ops)) != count) return false;
    PyObject* names[3] = {PyUnicode_InternFromString("gate_id"), PyUnicode_InternFromString("qudit_index"),
                          PyUnicode_InternFromString("target_index")};
    bool ok = names[0] && names[1] && names[2];
    for (std::size_t i = 0; ok && i < count; ++i) {
        // Reading an attribute can run Python code, which could change the list.
        if (static_cast<std::size_t>(PyList_GET_SIZE(ops)) != count) {
            ok = false;
            break;
        }
        PyObject* item = PyList_GET_ITEM(ops, static_cast<Py_ssize_t>(i));
        Py_INCREF(item);
        for (int f = 0; ok && f < 3; ++f) {
            PyObject* value = PyObject_GetAttr(item, names[f]);
            if (value == nullptr) {
                ok = false;
                break;
            }
            int64_t v = 0;
            if (f == 0) {
                ok = sdim_native::instruction_int64(value, gid[i]);
            } else if (value == Py_None) {
                (f == 1 ? qudit_none : target_none)[i] = true;
                (f == 1 ? qudit : target)[i] = 0;
            } else {
                ok = sdim_native::instruction_int64(value, v);
                (f == 1 ? qudit_none : target_none)[i] = false;
                (f == 1 ? qudit : target)[i] = v;
            }
            Py_DECREF(value);
        }
        Py_DECREF(item);
    }
    for (PyObject* name : names) Py_XDECREF(name);
    if (PyErr_Occurred()) PyErr_Clear();
    return ok;
}

// See fill_sample_pack below. False, with pack partly written, when an index is out of range.
template <typename T>
bool fill_sample_pack(ConstInt64Vector order, ConstInt64Vector n_gens, ConstInt64Vector sizes, ConstInt64Vector ent_tgt,
                      ConstInt64Vector ent_val, ConstInt64Vector gen_ptr, ConstInt64Vector ent_ptr,
                      ConstInt64Vector block_off, std::optional<ConstInt64Vector> mech_table,
                      nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu> pack) {
    const std::size_t n_order = order.shape(0), n_mech = n_gens.shape(0), n_gen = sizes.shape(0),
                      n_ent = ent_tgt.shape(0), n_pack = pack.shape(0);
    if (block_off.shape(0) != n_order + 1 || gen_ptr.shape(0) != n_mech + 1 || ent_ptr.shape(0) != n_gen + 1 ||
        ent_val.shape(0) != n_ent || (mech_table && mech_table->shape(0) != n_mech))
        return false;
    const int64_t* table = mech_table ? mech_table->data() : nullptr;
    T* out = pack.data();
    nb::gil_scoped_release release;
    for (std::size_t k = 0; k < n_order; ++k) {
        const int64_t m = order.data()[k];
        const int64_t off = block_off.data()[k];
        if (m < 0 || static_cast<uint64_t>(m) >= n_mech || off < 0) return false;
        const int64_t g0 = gen_ptr.data()[m], g1 = gen_ptr.data()[m + 1];
        if (g0 < 0 || g1 < g0 || static_cast<uint64_t>(g1) > n_gen || g1 - g0 != n_gens.data()[m]) return false;
        uint64_t pos = static_cast<uint64_t>(off);
        if (pos >= n_pack) return false;
        const int64_t t = table ? table[m] : -1;
        out[pos++] = static_cast<T>(t >= 0 ? -1 - t : n_gens.data()[m]);
        for (int64_t g = g0; g < g1; ++g) {
            const int64_t e0 = ent_ptr.data()[g], e1 = ent_ptr.data()[g + 1];
            if (e0 < 0 || e1 < e0 || static_cast<uint64_t>(e1) > n_ent || e1 - e0 != sizes.data()[g]) return false;
            if (pos + 1 + 2 * static_cast<uint64_t>(e1 - e0) > n_pack) return false;
            out[pos++] = static_cast<T>(e1 - e0);
            for (int64_t e = e0; e < e1; ++e) {
                out[pos++] = static_cast<T>(ent_tgt.data()[e]);
                out[pos++] = static_cast<T>(ent_val.data()[e]);
            }
        }
        if (pos != static_cast<uint64_t>(block_off.data()[k + 1])) return false;
    }
    return true;
}

// See line_groups below. -1 when cptr does not describe lines within the entries.
int64_t line_groups(ConstInt64Vector cptr, ConstInt64Vector ctgt, ConstInt64Vector cval, Int64Vector out) {
    const std::size_t n_ptr = cptr.shape(0);
    if (n_ptr == 0 || out.shape(0) + 1 != n_ptr || ctgt.shape(0) != cval.shape(0)) return -1;
    const std::size_t n = n_ptr - 1;
    const int64_t* ptr = cptr.data();
    const int64_t* tgt = ctgt.data();
    const int64_t* val = cval.data();
    int64_t* group = out.data();
    const auto entries = static_cast<int64_t>(ctgt.shape(0));
    for (std::size_t i = 0; i < n; ++i)
        if (ptr[i] < 0 || ptr[i] > ptr[i + 1] || ptr[i + 1] > entries) return -1;
    nb::gil_scoped_release release;
    std::size_t size = 16;
    while (size < 2 * n) size <<= 1;
    // Each slot holds -1 or the first line of a group; its group is group[that line].
    std::vector<int64_t> slot(size, -1);
    int64_t n_groups = 0;
    // Without the GIL other threads may change the arrays, and out may share memory with them:
    // every offset is checked again where it is read.
    for (std::size_t i = 0; i < n; ++i) {
        const int64_t a = ptr[i], b = ptr[i + 1];
        if (a < 0 || a > b || b > entries) return -1;
        uint64_t h = static_cast<uint64_t>(b - a) * 0xD6E8FEB86659FD93ULL;
        for (int64_t e = a; e < b; ++e) {
            uint64_t x = static_cast<uint64_t>(tgt[e]) * 0x9E3779B97F4A7C15ULL;
            x ^= static_cast<uint64_t>(val[e]) * 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 31;
            x *= 0x94D049BB133111EBULL;
            x ^= x >> 29;
            h = (h ^ x) * 0x100000001B3ULL + static_cast<uint64_t>(e - a);
        }
        std::size_t s = static_cast<std::size_t>(h ^ (h >> 32)) & (size - 1);
        for (;;) {
            const int64_t j = slot[s];
            if (j < 0) {
                slot[s] = static_cast<int64_t>(i);
                group[i] = n_groups++;
                break;
            }
            const int64_t c = ptr[j], d = ptr[j + 1];
            if (c < 0 || c > d || d > entries) return -1;
            const int64_t len = d - c;
            bool same = len == b - a;
            for (int64_t e = 0; same && e < len; ++e)
                same = tgt[c + e] == tgt[a + e] && val[c + e] == val[a + e];
            if (same) {
                group[i] = group[j];
                break;
            }
            s = (s + 1) & (size - 1);
        }
    }
    return n_groups;
}

// See make_instructions below. Returns None (with no error set) when the arguments are not of the
// expected kinds; raises (a Python error) only when allocating an instance fails.
nb::object make_instructions(nb::handle cls, nb::handle gate_data, nb::handle gate_name, nb::handle controls,
                             nb::handle targets, nb::handle gate_id, nb::handle name, nb::handle params) {
    if (!PyType_Check(cls.ptr())) return nb::none();
    auto* type = reinterpret_cast<PyTypeObject*>(cls.ptr());
    const bool has_targets = targets.ptr() != Py_None;
    if ((!PyList_CheckExact(controls.ptr()) && !PyTuple_CheckExact(controls.ptr()))
        || (has_targets && !PyList_CheckExact(targets.ptr()) && !PyTuple_CheckExact(targets.ptr())))
        return nb::none();
    // Tuples of the qudits as given: cls.__setattr__ (Python code) runs below and may change the
    // lists, whose items must stay alive and in range meanwhile.
    nb::object c_items =
        PyList_CheckExact(controls.ptr()) ? sdim_native::list_items(controls) : nb::borrow(controls);
    if (c_items.is_none()) return nb::none();
    nb::object t_items = !has_targets                       ? nb::none()
                         : PyList_CheckExact(targets.ptr()) ? sdim_native::list_items(targets)
                                                            : nb::borrow(targets);
    if (has_targets && t_items.is_none()) return nb::none();
    PyObject* c = c_items.ptr();
    PyObject* t = t_items.ptr();
    const Py_ssize_t count = PyTuple_GET_SIZE(c);
    if (has_targets && PyTuple_GET_SIZE(t) != count) return nb::none();
    if (type->tp_new == nullptr) return nb::none();
    static PyObject* names[7] = {nullptr};
    if (names[0] == nullptr) {
        const char* raw[7] = {"gate_data", "gate_name", "qudit_index", "target_index", "gate_id", "name", "params"};
        for (int f = 0; f < 7; ++f) {
            names[f] = PyUnicode_InternFromString(raw[f]);
            if (names[f] == nullptr) throw nb::python_error();
        }
    }
    nb::object empty = nb::steal(PyTuple_New(0));
    if (!empty.is_valid()) throw nb::python_error();
    nb::object out = nb::steal(PyList_New(count));
    if (!out.is_valid()) throw nb::python_error();
    // Each instance is filled as soon as it is made, field by field in __init__'s order, so every
    // one of them keeps the class's shared keys (see sdim.circuit._make_instructions).
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* obj = type->tp_new(type, empty.ptr(), nullptr);
        if (obj == nullptr) throw nb::python_error();
        PyList_SET_ITEM(out.ptr(), i, obj);
        PyObject* values[7] = {gate_data.ptr(), gate_name.ptr(), PyTuple_GET_ITEM(c, i),
                               has_targets ? PyTuple_GET_ITEM(t, i) : Py_None, gate_id.ptr(), name.ptr(),
                               params.ptr()};
        for (int f = 0; f < 7; ++f) {
            if (PyObject_SetAttr(obj, names[f], values[f]) < 0) throw nb::python_error();
        }
    }
    return out;
}

// See flat_generators below. Returns None for anything but lists of plain dicts of Python ints in int64.
nb::object flat_generators(nb::handle mechanisms) {
    PyObject* mechs = mechanisms.ptr();
    if (!PyList_CheckExact(mechs)) return nb::none();
    PyObject* name = PyUnicode_InternFromString("generators");
    if (name == nullptr) {
        PyErr_Clear();
        return nb::none();
    }
    // The generator lists, held so that the second pass reads the same objects.
    std::vector<nb::object> lists;
    const auto n_mechs = static_cast<std::size_t>(PyList_GET_SIZE(mechs));
    lists.reserve(n_mechs);
    std::size_t n_gens = 0, n_entries = 0;
    bool ok = true;
    for (std::size_t i = 0; ok && i < static_cast<std::size_t>(PyList_GET_SIZE(mechs)); ++i) {
        PyObject* mech = PyList_GET_ITEM(mechs, static_cast<Py_ssize_t>(i));
        Py_INCREF(mech);
        PyObject* gens = PyObject_GetAttr(mech, name);
        Py_DECREF(mech);
        if (gens == nullptr || !PyList_CheckExact(gens)) {
            Py_XDECREF(gens);
            ok = false;
            break;
        }
        lists.push_back(nb::steal(gens));
        const auto k = static_cast<std::size_t>(PyList_GET_SIZE(gens));
        for (std::size_t g = 0; g < k; ++g) {
            PyObject* gen = PyList_GET_ITEM(gens, static_cast<Py_ssize_t>(g));
            if (!PyDict_CheckExact(gen)) {
                ok = false;
                break;
            }
            n_entries += static_cast<std::size_t>(PyDict_GET_SIZE(gen));
        }
        n_gens += k;
    }
    Py_DECREF(name);
    if (PyErr_Occurred()) PyErr_Clear();
    if (!ok || lists.size() != n_mechs || static_cast<std::size_t>(PyList_GET_SIZE(mechs)) != n_mechs)
        return nb::none();
    // Only list and dict reads below, which run no Python code. A generators property of a later
    // mechanism could still have changed an earlier list or dict, so every write is bounds-checked.
    // Owned here until the capsules below own them, so that a failed allocation frees those before it.
    std::unique_ptr<int64_t[]> counts(new int64_t[n_mechs + 1]), sizes(new int64_t[n_gens + 1]),
        tgt(new int64_t[n_entries + 1]), val(new int64_t[n_entries + 1]);
    std::size_t gi = 0, ei = 0;
    for (std::size_t i = 0; ok && i < n_mechs; ++i) {
        PyObject* gens = lists[i].ptr();
        const auto k = static_cast<std::size_t>(PyList_GET_SIZE(gens));
        counts[i] = static_cast<int64_t>(k);
        for (std::size_t g = 0; ok && g < k; ++g) {
            PyObject* gen = PyList_GET_ITEM(gens, static_cast<Py_ssize_t>(g));
            if (!PyDict_CheckExact(gen) || gi >= n_gens ||
                static_cast<std::size_t>(PyDict_GET_SIZE(gen)) > n_entries - ei) {
                ok = false;
                break;
            }
            const auto size = static_cast<std::size_t>(PyDict_GET_SIZE(gen));
            sizes[gi++] = static_cast<int64_t>(size);
            Py_ssize_t pos = 0;
            PyObject *key, *value;
            while (PyDict_Next(gen, &pos, &key, &value)) {
                if (ei >= n_entries || !sdim_native::instruction_int64(key, tgt[ei]) ||
                    !sdim_native::instruction_int64(value, val[ei])) {
                    ok = false;
                    break;
                }
                ++ei;
            }
        }
    }
    auto release = [](void* p) noexcept { delete[] static_cast<int64_t*>(p); };
    if (!ok || gi != n_gens || ei != n_entries) return nb::none();
    nb::capsule own_counts(counts.get(), release);
    int64_t* counts_data = counts.release();
    nb::capsule own_sizes(sizes.get(), release);
    int64_t* sizes_data = sizes.release();
    nb::capsule own_tgt(tgt.get(), release);
    int64_t* tgt_data = tgt.release();
    nb::capsule own_val(val.get(), release);
    int64_t* val_data = val.release();
    return nb::make_tuple(sdim_native::numpy_wrap<int64_t>(counts_data, n_mechs, 0, own_counts),
                          sdim_native::numpy_wrap<int64_t>(sizes_data, n_gens, 0, own_sizes),
                          sdim_native::numpy_wrap<int64_t>(tgt_data, n_entries, 0, own_tgt),
                          sdim_native::numpy_wrap<int64_t>(val_data, n_entries, 0, own_val));
}

// Canonical axes before any detector shift or error. Decline the whole
// line on a miss, leaving order, bounds and spelling diagnostics to Python.
nb::object xdem_axis(nb::handle line, int expected, int nd, int no, int gauge, int hidden) {
    if (nd < 0 || no < 0 || no > INT32_MAX - nd ||
        !PyUnicode_CheckExact(line.ptr()) || !PyUnicode_IS_ASCII(line.ptr())) return nb::none();
    const auto text = sdim_native::utf8_of(line.ptr());
    if (!text || !text->starts_with("axis Q")) return nb::none();
    const char* at = text->data();
    const char* end = at + text->size();
    at += 6;
    int id;
    if (!xdem_index(at, end, INT32_MAX, id) || id != expected) return nb::none();
    int sign = std::string_view(at, end - at).starts_with(" sign -");
    if (sign) at += 7;
    nb::list img, g, h;
    int field = 0, prev = -1;
    while (at < end) {
        if (*at++ != ' ' || at == end) return nb::none();
        const std::string_view rest(at, end - at);
        int next = rest.starts_with("img ") ? 1 : rest.starts_with("gauge ") ? 2 : rest.starts_with("hidden ") ? 3 : 0;
        if (next) {
            if (next <= field || (field && prev < 0)) return nb::none();
            field = next;
            prev = -1;
            at += field == 1 ? 3 : field == 2 ? 5 : 6;
            continue;
        }
        const char kind = *at++;
        int j;
        if (field == 1 && (kind == 'D' || kind == 'L')) {
            if (!xdem_index(at, end, kind == 'D' ? nd : no, j)) return nb::none();
            if (kind == 'L') j += nd;
        } else if ((field == 2 && kind == 'g') || (field == 3 && kind == 'h')) {
            if (!xdem_index(at, end, field == 2 ? gauge : hidden, j)) return nb::none();
        } else return nb::none();
        if (j <= prev) return nb::none();
        (field == 1 ? img : field == 2 ? g : h).append(j);
        prev = j;
    }
    if (prev < 0) return nb::none();
    return nb::make_tuple(sign, img, g, h);
}

template <size_t N>
bool xdem_bits(nb::handle indices, std::array<uint64_t, N>& words) {
    if (!PyFrozenSet_CheckExact(indices.ptr())) return false;
    for (nb::handle index : indices) {
        if (!PyLong_CheckExact(index.ptr())) return false;
        int overflow;
        const long j = PyLong_AsLongAndOverflow(index.ptr(), &overflow);
        if (overflow || j < 0 || static_cast<size_t>(j) >= 64 * N) return false;
        words[j >> 6] |= uint64_t{1} << (j & 63);
    }
    return true;
}

// Match the reader's pivot and relation order. Replay rank failures in
// Python for their diagnostic, including precedence over operator errors.
nb::object xdem_axis_kernel(nb::tuple axes) {
    if (axes.size() > 128) return nb::none();
    struct Row {
        std::array<uint64_t, 1> gauge, hidden;
        std::array<uint64_t, 2> img, comb;
    };
    std::array<Row, 64> gauge{}, hidden{};
    nb::list kernel;
    for (size_t a = 0; a < axes.size(); ++a) {
        nb::handle axis = axes[a];
        Row row{};
        if (!xdem_bits(axis.attr("gauge"), row.gauge) || !xdem_bits(axis.attr("img"), row.img) ||
            !xdem_bits(axis.attr("hidden"), row.hidden)) return nb::none();
        row.comb[a >> 6] = uint64_t{1} << (a & 63);
        while (row.gauge[0]) {
            Row& pivot = gauge[std::countr_zero(row.gauge[0])];
            if (!pivot.gauge[0]) {
                pivot = row;
                break;
            }
            row.gauge[0] ^= pivot.gauge[0];
            row.hidden[0] ^= pivot.hidden[0];
            for (int i = 0; i < 2; ++i) {
                row.img[i] ^= pivot.img[i];
                row.comb[i] ^= pivot.comb[i];
            }
        }
        if (row.gauge[0]) continue;
        if (row.img[0] || row.img[1]) return nb::none();
        while (row.hidden[0]) {
            Row& pivot = hidden[std::countr_zero(row.hidden[0])];
            if (!pivot.hidden[0]) {
                pivot = row;
                break;
            }
            row.hidden[0] ^= pivot.hidden[0];
            for (int i = 0; i < 2; ++i) row.comb[i] ^= pivot.comb[i];
        }
        if (row.hidden[0]) continue;
        if (row.comb[1]) kernel.append((nb::int_(row.comb[1]) << nb::int_(64)) | nb::int_(row.comb[0]));
        else kernel.append(row.comb[0]);
    }
    return kernel;
}

struct XdemErrorReader {
    struct Fields {
        int axes;
        nb::object x, rot, late;
    };
    struct SuffixHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
    };
    std::unordered_map<std::string, Fields, SuffixHash, std::equal_to<>> suffixes;

    struct Row {
        double p;
        nb::object targets, x, rot, late;
    };
    bool read(nb::handle line, int nd, int no, int axes, Row& row, XdemProbabilities* cache = nullptr,
              std::vector<int64_t>* columns = nullptr, size_t min_suffix = 64);
    template <bool defer_operators = false>
    nb::object batch(nb::tuple rows, int nd, int no, int axes, nb::handle line_type,
                     bool compact, int64_t base, int64_t offset);
};

nb::object copy_rotations(nb::handle dict) {
    nb::object copy = nb::steal(PyDict_Copy(dict.ptr()));
    if (!copy.is_valid()) throw nb::python_error();
    return copy;
}

// An error(p) in a file with axes, with no detector shift.
// Only strictly increasing targets and fields separated by single spaces.
bool XdemErrorReader::read(nb::handle line, int nd, int no, int axes, Row& row, XdemProbabilities* cache,
                           std::vector<int64_t>* columns, size_t min_suffix) {
    if (nd < 0 || no < 0 || no > INT32_MAX - nd || axes <= 0 ||
        !PyUnicode_CheckExact(line.ptr()) || !PyUnicode_IS_ASCII(line.ptr())) return false;
    const auto bytes = sdim_native::utf8_of(line.ptr());
    if (!bytes) return false;
    const std::string_view text = *bytes;
    const char* at = xdem_probability(text, row.p, cache);
    if (!at) return false;
    const char* end = text.data() + text.size() - (cache && text.ends_with('\n'));
    // Batches build the final frozenset directly. The single-line API returns
    // a list because the Python reader also needs the sorted columns.
    row.targets = nb::steal(cache ? PyFrozenSet_New(nullptr) : PyList_New(0));
    if (!row.targets.is_valid()) throw nb::python_error();
    int prev = -1;
    while (end - at >= 2 && *at == ' ' && (at[1] == 'D' || at[1] == 'L')) {
        const char kind = at[1];
        at += 2;
        int j;
        if (!xdem_index(at, end, kind == 'D' ? nd : no, j)) return false;
        if (kind == 'L') j += nd;
        if (j <= prev) return false;
        if (columns) columns->push_back(j);
        nb::int_ col(j);
        if ((cache ? PySet_Add(row.targets.ptr(), col.ptr()) : PyList_Append(row.targets.ptr(), col.ptr())) < 0)
            throw nb::python_error();
        prev = j;
    }
    if (columns && at == end) return true;
    // Probe before allocating field containers. Only the reader owns keys;
    // a hit borrows the input spelling and copies both mutable dictionaries.
    std::string_view suffix(at, end - at);
    if (suffix.size() > min_suffix && suffix.size() <= 4097 && suffix.starts_with(" x ")) {
        suffix.remove_prefix(1);
        auto it = suffixes.find(suffix);
        if (it != suffixes.end() && it->second.axes == axes) {
            const Fields& f = it->second;
            row.x = f.x;
            row.rot = copy_rotations(f.rot);
            row.late = copy_rotations(f.late);
            return true;
        }
    } else {
        suffix = {};
    }
    nb::list x;
    nb::dict rot, late;
    int field = 0;
    while (at < end) {
        if (*at++ != ' ' || at == end) return false;
        const std::string_view rest(at, static_cast<size_t>(end - at));
        int next = rest.starts_with("x ") ? 1 : rest.starts_with("rot ") ? 2 : rest.starts_with("late ") ? 3 : 0;
        if (next) {
            if (next <= field || (field && prev < 0)) return false;
            field = next;
            prev = -1;
            at += field == 1 ? 1 : field == 2 ? 3 : 4;
            continue;
        }
        if (!field) return false;
        int j, sign = 1;
        if (field != 1) {
            if (*at != '+' && *at != '-') return false;
            sign = *at++ == '+' ? 1 : -1;
        }
        if (at == end || *at++ != 'Q' || !xdem_index(at, end, axes, j) || j <= prev) return false;
        if (field == 1) x.append(j);
        else (field == 2 ? rot : late)[nb::int_(j)] = sign;
        prev = j;
    }
    const bool store = !suffix.empty() && suffixes.size() < 512;
    if (cache || store) {
        row.x = nb::steal(PyFrozenSet_New(x.ptr()));
        if (!row.x.is_valid()) throw nb::python_error();
    } else {
        row.x = std::move(x);
    }
    if (store)
        suffixes.try_emplace(std::string(suffix), Fields{axes, row.x, copy_rotations(rot), copy_rotations(late)});
    row.rot = std::move(rot);
    row.late = std::move(late);
    return true;
}

// The tuple owns the probability spellings until this batch returns. On a miss
// discard the whole batch so Python can replay shifts, repeats and diagnostics.
template <bool defer_operators>
nb::object XdemErrorReader::batch(nb::tuple rows, int nd, int no, int axes, nb::handle line_type,
                                  bool compact, int64_t base, int64_t offset) {
    if (!PyTuple_CheckExact(rows.ptr()) || base < 0 || offset < 0 ||
        rows.size() > static_cast<size_t>(INT64_MAX - base)) return nb::none();
    XdemProbabilities probabilities;
    std::vector<std::pair<size_t, Row>> pending;
    pending.reserve(rows.size());
    nb::dict special, first;
    std::vector<double> p;
    std::vector<int64_t> ends, idx;
    if (compact) {
        p.reserve(rows.size());
        ends.reserve(rows.size());
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        Row row;
        if (!read(rows[i], nd, no, axes, row, &probabilities, compact ? &idx : nullptr,
                  rows.size() >= 64 ? 16 : 64)) return nb::none();
        if (compact) {
            if (idx.size() > static_cast<uint64_t>(INT64_MAX - offset)) return nb::none();
            p.push_back(row.p);
            ends.push_back(offset + static_cast<int64_t>(idx.size()));
            if (!row.x.is_valid()) continue;
        }
        pending.emplace_back(i, std::move(row));
    }
    // A late miss replays the batch in Python. Only construct admitted rows.
    nb::list lines;
    for (const auto& [i, row] : pending) {
        nb::float_ weight(row.p);
        PyObject* args[] = {weight.ptr(), row.targets.ptr(), row.x.ptr(), row.rot.ptr(), row.late.ptr()};
        nb::object line = nb::steal(PyObject_Vectorcall(line_type.ptr(), args, 5, nullptr));
        if (!line.is_valid()) throw nb::python_error();
        // Standalone callers need constructed fields. Model loads wait for
        // later constructors to finish repairing earlier lines.
        if constexpr (!defer_operators) {
            nb::object x = nb::getattr(line, "x");
            if (nb::len(x) && !first.contains(x)) first[x] = i;
        }
        if (compact) special[nb::int_(base + static_cast<int64_t>(i))] = line;
        else lines.append(line);
    }
    auto bytes = [](const auto& v) { return nb::bytes(v.data(), v.size() * sizeof(v[0])); };
    if (compact) return nb::make_tuple(special, first, bytes(p), bytes(ends), bytes(idx));
    return nb::make_tuple(lines, first, nb::none(), nb::none(), nb::none());
}

// Decode complete rows from one UTF-8 block. Publish no partial columns on a miss.
nb::object compact_xdem(nb::handle block, int nd, int no, int64_t offset) {
    if (nd < 0 || no < 0 || no > INT32_MAX - nd || offset < 0 ||
        !PyUnicode_CheckExact(block.ptr()) || !PyUnicode_IS_ASCII(block.ptr())) return nb::none();
    const auto text = sdim_native::utf8_of(block.ptr());
    if (!text || text->empty()) return nb::none();
    const char* at = text->data();
    const char* end = at + text->size();
    std::vector<double> prob;
    std::vector<int64_t> ptr, idx;
    prob.reserve(text->size() / 24);
    ptr.reserve(text->size() / 24);
    idx.reserve(text->size() / 8);
    XdemProbabilities probabilities;
    auto* cache = text->size() >= 1024 ? &probabilities : nullptr;
    while (at != end) {
        double p;
        if (prob.size() == 512 && probabilities.hits < 64) cache = nullptr;
        at = xdem_probability(std::string_view(at, end - at), p, cache);
        if (!at) return nb::none();
        int prev = -1;
        do {
            if (end - at < 3 || *at != ' ' || (at[1] != 'D' && at[1] != 'L')) return nb::none();
            const bool det = at[1] == 'D';
            at += 2;
            int j;
            if (!xdem_index(at, end, det ? nd : no, j)) return nb::none();
            const int col = det ? j : nd + j;
            if (col <= prev || offset == INT64_MAX) return nb::none();
            idx.push_back(col);
            ++offset;
            prev = col;
        } while (at != end && *at != '\n');
        prob.push_back(p);
        ptr.push_back(offset);
        if (at != end) ++at;
    }
    auto bytes = [](const auto& v) { return nb::bytes(v.data(), v.size() * sizeof(v[0])); };
    return nb::make_tuple(bytes(prob), bytes(ptr), bytes(idx));
}

// A headerless DEM gives only lower bounds from its declarations. Keep L
// targets above every D until the last error has established the width.
template <bool infer>
nb::object plain_xdem(nb::tuple lines, int nd, int no, int64_t offset) {
    if (nd < 0 || no < 0 || no > INT32_MAX - nd || offset < 0 || !lines.size()) return nb::none();
    const int64_t logical_base = infer ? INT32_MAX : nd;
    std::vector<double> prob;
    std::vector<int64_t> ptr, idx;
    // Views are valid only for this batch: the tuple keeps its ASCII strings alive.
    XdemProbabilities probabilities;
    auto* cache = PyTuple_CheckExact(lines.ptr()) && lines.size() >= 64 ? &probabilities : nullptr;
    for (nb::handle line : lines) {
        if (!PyUnicode_CheckExact(line.ptr()) || !PyUnicode_IS_ASCII(line.ptr())) return nb::none();
        const auto bytes = sdim_native::utf8_of(line.ptr());
        if (!bytes) return nb::none();
        const std::string_view text = *bytes;
        double p;
        // Do not pay a hash per line in models with mostly distinct probabilities.
        if (prob.size() == 512 && probabilities.hits < 64) cache = nullptr;
        const char* at = xdem_probability(text, p, cache);
        if (!at) return nb::none();
        const char* end = text.data() + text.size() - text.ends_with('\n');
        int64_t prev = -1;
        do {
            if (end - at < 3 || *at != ' ' || (at[1] != 'D' && at[1] != 'L')) return nb::none();
            bool det = at[1] == 'D';
            at += 2;
            int j;
            if (!xdem_index(at, end, infer ? INT32_MAX : (det ? nd : no), j)) return nb::none();
            if constexpr (infer) {
                if (det) nd = std::max(nd, j + 1);
                else no = std::max(no, j + 1);
            }
            const int64_t col = det ? j : logical_base + j;
            if (col <= prev || offset == INT64_MAX) return nb::none();
            idx.push_back(col);
            ++offset;
            prev = col;
        } while (at != end);
        prob.push_back(p);
        ptr.push_back(offset);
    }
    auto bytes = [](const auto& v) { return nb::bytes(v.data(), v.size() * sizeof(v[0])); };
    if constexpr (infer) {
        if (no > INT32_MAX - nd) return nb::none();
        if (no) {
            for (auto& col : idx)
                if (col >= logical_base) col = col - logical_base + nd;
        }
        return nb::make_tuple(nd, no, bytes(prob), bytes(ptr), bytes(idx));
    }
    return nb::make_tuple(bytes(prob), bytes(ptr), bytes(idx));
}

// Expand the full reader's validated buffers without making a memoryview slice per line.
nb::list plain_xdem_lines(nb::bytes probabilities, nb::bytes ends, nb::bytes columns, nb::handle line_type) {
    const size_t n = probabilities.size() / sizeof(double);
    const size_t count = columns.size() / sizeof(int64_t);
    if (probabilities.size() % sizeof(double) || ends.size() != n * sizeof(int64_t) ||
        columns.size() % sizeof(int64_t)) {
        throw nb::value_error("plain_xdem_lines: inconsistent buffer sizes");
    }
    const char* p = probabilities.c_str();
    const char* ptr = ends.c_str();
    const char* idx = columns.c_str();
    nb::list lines;
    // Reuse immutable column numbers across rows without allocating by a
    // potentially sparse declared detector width.
    std::vector<nb::object> numbers(std::min<size_t>(n, 65536));
    size_t at = 0;
    for (size_t i = 0; i < n; ++i) {
        int64_t stop;
        std::memcpy(&stop, ptr + i * sizeof(stop), sizeof(stop));
        if (stop < 0 || static_cast<size_t>(stop) < at || static_cast<size_t>(stop) > count)
            throw nb::value_error("plain_xdem_lines: invalid target range");
        nb::object targets = nb::steal(PyFrozenSet_New(nullptr));
        if (!targets.is_valid()) throw nb::python_error();
        for (; at < static_cast<size_t>(stop); ++at) {
            int64_t col;
            std::memcpy(&col, idx + at * sizeof(col), sizeof(col));
            nb::object temp;
            nb::object& value = static_cast<uint64_t>(col) < numbers.size() ? numbers[col] : temp;
            if (!value.is_valid()) value = nb::steal(PyLong_FromLongLong(col));
            if (!value.is_valid() || PySet_Add(targets.ptr(), value.ptr()) < 0) throw nb::python_error();
        }
        double prob;
        std::memcpy(&prob, p + i * sizeof(prob), sizeof(prob));
        nb::float_ weight(prob);
        PyObject* args[] = {weight.ptr(), targets.ptr()};
        nb::object line = nb::steal(PyObject_Vectorcall(line_type.ptr(), args, 2, nullptr));
        if (!line.is_valid() || PyList_Append(lines.ptr(), line.ptr()) < 0) throw nb::python_error();
    }
    if (at != count) throw nb::value_error("plain_xdem_lines: unused targets");
    return lines;
}

// A narrow plain line needs no sorted column list when sampling packed bytes.
nb::object plain_xdem_masks(nb::list targets, int width) {
    if (width < 0 || width > 64 || !PyList_CheckExact(targets.ptr())) return nb::none();
    const auto n = PyList_GET_SIZE(targets.ptr());
    std::vector<uint64_t> masks(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (PyList_GET_SIZE(targets.ptr()) != n) return nb::none();
        nb::object row = nb::borrow(PyList_GET_ITEM(targets.ptr(), i));
        if (!PyFrozenSet_CheckExact(row.ptr())) return nb::none();
        nb::object it = nb::steal(PyObject_GetIter(row.ptr()));
        if (!it.is_valid()) throw nb::python_error();
        uint64_t mask = 0;
        while (PyObject* item = PyIter_Next(it.ptr())) {
            int64_t col;
            const bool ok = sdim_native::instruction_int64(item, col);
            Py_DECREF(item);
            if (!ok || col < 0 || col >= width) return nb::none();
            mask |= uint64_t{1} << col;
        }
        if (PyErr_Occurred()) throw nb::python_error();
        masks[static_cast<size_t>(i)] = mask;
    }
    return sdim_native::numpy_array(std::move(masks));
}

using PackedRows = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using LineMasks = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, sdim_native::as_given>;
// The functions on the fired lines of extended error models refuse arrays that aren't aligned.
using GivenIds = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, sdim_native::as_given>;
using GivenOffsets = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, sdim_native::as_given>;
using ByteCounts = nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

void check_count_buffers(const int64_t* wide, size_t size, const ByteCounts& packed) {
    const auto a = reinterpret_cast<uintptr_t>(wide), b = reinterpret_cast<uintptr_t>(packed.data());
    if (a % alignof(int64_t)) throw nb::value_error("unaligned XDEM counts");
    if (packed.shape(0) && (a <= b ? b - a < size * sizeof(int64_t) : a - b < packed.shape(0)))
        throw nb::value_error("XDEM count arrays overlap");
}

bool xdem_pack_counts(GivenIds counts, ByteCounts packed) {
    const size_t n = counts.shape(0);
    if (packed.shape(0) != n) throw nb::value_error("inconsistent XDEM count arrays");
    check_count_buffers(counts.data(), n, packed);
    const auto* src = counts.data();
    auto* dst = packed.data();
    uint64_t bits = 0;
    for (size_t i = 0; i < n; ++i) {
        bits |= static_cast<uint64_t>(src[i]);
        dst[i] = static_cast<uint8_t>(src[i]);
    }
    return bits <= UINT8_MAX;
}

void xdem_offsets(ByteCounts packed, GivenOffsets offsets) {
    const size_t n = packed.shape(0);
    if (offsets.shape(0) != n + 1) throw nb::value_error("inconsistent XDEM offset arrays");
    check_count_buffers(offsets.data(), n + 1, packed);
    const auto* src = packed.data();
    auto* dst = offsets.data();
    uint64_t end = 0;
    dst[0] = 0;
    for (size_t i = 0; i < n; ++i) {
        end += src[i];
        dst[i + 1] = static_cast<int64_t>(end);
    }
}

struct XdemRanges {
    GivenIds hits, offsets;
    size_t shots;
    const std::vector<size_t>* fired = nullptr;  // the lines with hits, in order, where a check has just listed them

    template <size_t minimum = 1, bool sparse = false, typename Visit>
    void each(Visit visit) const {
        if (reinterpret_cast<uintptr_t>(hits.data()) % alignof(int64_t) ||
            reinterpret_cast<uintptr_t>(offsets.data()) % alignof(int64_t))
            throw nb::value_error("unaligned XDEM ranges");
        if (!offsets.shape(0) || offsets.data()[0] != 0)
            throw nb::value_error("XDEM offsets must start at zero");
        // Keep the addresses in locals. A byte store of the visitor may alias the array headers.
        const int64_t* const ends = offsets.data();
        const size_t lines = offsets.shape(0) - 1, size = hits.shape(0);
        size_t start = 0, i = 0;
        if (minimum == 1 && fired) {
            for (const size_t line : *fired) {
                const auto begin = static_cast<uint64_t>(ends[line]), end = static_cast<uint64_t>(ends[line + 1]);
                if (end < begin || end > size) throw nb::value_error("invalid XDEM range");
                visit(line, begin, end);
            }
            return;
        }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if constexpr (sparse) i = sparse_ranges<minimum>(start, visit);
#endif
        for (;; ++i) {
            i = next_line<minimum>(ends, start, i, lines);
            // Skipped lines with one hit can overrun the hits, so check where they end.
            if constexpr (minimum > 1) start = static_cast<uint64_t>(ends[i]);
            if (start > size) throw nb::value_error("invalid XDEM range");
            if (i == lines) break;
            const auto end = static_cast<uint64_t>(ends[i + 1]);
            if (end < start || end > size) throw nb::value_error("invalid XDEM range");
            if (end - start >= minimum) visit(i, start, end);
            start = end;
        }
        if (start != size) throw nb::value_error("XDEM ranges must cover all firings");
    }

    // The first line from i with at least `minimum` hits or with a decreasing end, or `lines`. Most lines of a
    // small batch are idle. In a loop of its own this takes one load for each, with nothing kept on the stack.
    template <size_t minimum>
    static size_t next_line(const int64_t* ends, uint64_t start, size_t i, size_t lines) {
        if constexpr (minimum == 1)
            while (i < lines && static_cast<uint64_t>(ends[i + 1]) == start) ++i;
        else
            while (i < lines && static_cast<uint64_t>(ends[i + 1]) - static_cast<uint64_t>(ends[i]) < minimum) ++i;
        return i;
    }

    static bool separate(const PackedRows& rows, const GivenIds& offsets) {
        if (!rows.shape(0) || !rows.shape(1)) return true;
        const auto a = reinterpret_cast<uintptr_t>(rows.data()), b = reinterpret_cast<uintptr_t>(offsets.data());
        return a <= b ? (b - a) / rows.shape(1) >= rows.shape(0) : (a - b) / sizeof(int64_t) >= offsets.shape(0);
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    // Select nonempty rows for XOR and rows with at least two hits for collisions.
    // Unsigned deltas keep decreases in the mask for the ordered bounds checks.
    template <size_t minimum, typename Visit>
    __attribute__((target("avx2"))) size_t sparse_ranges(size_t& start, Visit& visit) const {
        static_assert(minimum == 1 || minimum == 2);
        const int64_t* const ends = offsets.data();
        const size_t lines = offsets.shape(0) - 1, size = hits.shape(0);
        size_t i = 0;
        for (; lines - i >= 64; i += 64) {
            uint64_t empty = 0;
            for (size_t j = 0; j < 64; j += 4) {
                const auto* p = ends + i + j;
                const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 1));
                __m256i skip;
                if constexpr (minimum == 1) {
                    skip = _mm256_cmpeq_epi64(a, b);
                } else {
                    const auto pairs = _mm256_srli_epi64(_mm256_sub_epi64(b, a), 1);
                    skip = _mm256_cmpeq_epi64(pairs, _mm256_setzero_si256());
                }
                empty |= static_cast<uint64_t>(_mm256_movemask_pd(_mm256_castsi256_pd(skip))) << j;
            }
            for (uint64_t active = ~empty; active; active &= active - 1) {
                const size_t line = i + std::countr_zero(active);
                if constexpr (minimum == 2) start = static_cast<uint64_t>(ends[line]);
                const auto end = static_cast<uint64_t>(ends[line + 1]);
                if (end < start || end > size) throw nb::value_error("invalid XDEM range");
                if (end - start >= minimum) visit(line, start, end);
                start = end;
            }
            if constexpr (minimum == 2) {
                // A skipped singleton can overrun the hits buffer, including at the block boundary.
                start = static_cast<uint64_t>(ends[i + 64]);
                if (start > size) throw nb::value_error("invalid XDEM range");
            }
        }
        return i;
    }
#endif

    size_t shot(size_t j) const {
        const auto s = static_cast<uint64_t>(hits.data()[j]);
        if (s >= shots) throw nb::index_error("XDEM shot out of bounds");
        return s;
    }
};

// The file kernel takes the lines of each shot, in file order. The firing
// stream already exists here. Do not draw, change or borrow its storage.
nb::object xdem_group_lines(GivenIds hits, GivenIds offsets, int64_t shots) {
    if (shots < 0) throw nb::value_error("negative XDEM shot count");
    // Keep the temporary cursor compact and leave larger calls to the original kernel.
    constexpr size_t limit = size_t{1} << 24;
    const size_t n = hits.shape(0);
    if (static_cast<uint64_t>(shots) > limit || n > limit - static_cast<size_t>(shots)) return nb::none();
    const XdemRanges ranges{hits, offsets, static_cast<size_t>(shots)};
    std::vector<int64_t> cuts(ranges.shots + 1);
    sdim_native::RawArray<int64_t> lines(n);
    {
        nb::gil_scoped_release release;
        // When both indices fit in 16 bits one validated traversal captures
        // all the information needed by the scatter. Limit scratch to 4 MiB.
        std::unique_ptr<uint32_t[]> pairs;
        if (n && n <= (size_t{1} << 20) && ranges.shots <= 65536 && offsets.shape(0) <= 65537)
            pairs.reset(new (std::nothrow) uint32_t[n]);
        if (pairs) {
            const auto collect = [&](size_t line, size_t begin, size_t end) {
                const auto high = static_cast<uint32_t>(line) << 16;
                for (size_t i = begin; i < end; ++i) {
                    const size_t shot = ranges.shot(i);
                    ++cuts[shot];
                    pairs[i] = high | static_cast<uint32_t>(shot);
                }
            };
            if (offsets.shape(0) > 4096 && n * 2 < offsets.shape(0) && sdim_native::isa_supported(sdim_native::Isa::avx2))
                ranges.each<1, true>(collect);
            else
                ranges.each(collect);
            for (size_t i = 1; i < cuts.size(); ++i) cuts[i] += cuts[i - 1];
            // Each end becomes the beginning of its interval. Only read
            // our snapshot, in reverse so each shot keeps file order.
            for (size_t i = n; i-- > 0;) {
                const uint32_t pair = pairs[i];
                const size_t at = static_cast<size_t>(--cuts[pair & 65535u]);
                lines[at] = static_cast<int64_t>(pair >> 16);
            }
        } else {
            ranges.each([&](size_t, size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) ++cuts[ranges.shot(i) + 1];
            });
            for (size_t i = 1; i < cuts.size(); ++i) cuts[i] += cuts[i - 1];
            std::vector<uint32_t> next(cuts.begin(), cuts.end() - 1);
            ranges.each([&](size_t line, size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) {
                    const size_t shot = ranges.shot(i);
                    const uint32_t at = next[shot]++;
                    // Also check the second read against the first. Each of the n
                    // writes owns a different position in its shot's interval.
                    if (at >= cuts[shot + 1]) throw nb::value_error("inconsistent XDEM shot counts");
                    lines[at] = static_cast<int64_t>(line);
                }
            });
        }
    }
    return nb::make_tuple(sdim_native::numpy_array(std::move(cuts)), sdim_native::numpy_array(std::move(lines), n));
}

template <typename Stamp, bool short_rows = false, bool sparse = false>
std::vector<int64_t> repeated_lines(const XdemRanges& ranges) {
    std::vector<Stamp> last(ranges.shots);
    std::vector<int64_t> bad;
    auto check = [&](size_t line, size_t start, size_t end) {
        if constexpr (short_rows) {
            const size_t count = end - start;
            if (count <= 4 && ranges.hits.shape(0) - start >= 4) {
                // Mask lookahead lanes by row length. On invalid IDs replay the
                // original loop, which stops at the first duplicate.
                const auto* p = ranges.hits.data() + start;
                const uint64_t a = p[0], b = p[1], c = p[2], d = p[3];
                if ((a < ranges.shots) & (b < ranges.shots) & (c < ranges.shots) & (d < ranges.shots)) {
                    if (((count >= 2) & (a == b)) |
                        ((count >= 3) & ((a == c) | (b == c))) |
                        ((count == 4) & ((a == d) | (b == d) | (c == d))))
                        bad.push_back(static_cast<int64_t>(line));
                    return;
                }
            }
        }
        const auto stamp = static_cast<Stamp>(line + 1);
        for (size_t j = start; j < end; ++j) {
            // The duplicate case writes back exactly the stamp already there.
            if (std::exchange(last[ranges.shot(j)], stamp) == stamp) {
                bad.push_back(static_cast<int64_t>(line));
                break;
            }
        }
    };
    // A single hit cannot collide. Check sparse shot IDs consecutively,
    // falling back to the original walk for diagnostic ordering.
    const size_t n = ranges.hits.shape(0);
    if (n && n <= ranges.offsets.shape(0) / (sparse ? 1 : 2) &&
        !(reinterpret_cast<uintptr_t>(ranges.hits.data()) % alignof(int64_t))) {
        size_t i = 0;
        while (i < n && static_cast<uint64_t>(ranges.hits.data()[i]) < ranges.shots) ++i;
        if (i == n) {
            ranges.each<2, sparse>(check);
            return bad;
        }
    }
    ranges.each(check);
    return bad;
}

template <bool short_rows, bool sparse = false>
nb::object xdem_repeats(GivenIds hits, GivenIds offsets, size_t shots) {
    const XdemRanges ranges{hits, offsets, shots};
    std::vector<int64_t> bad;
    {
        nb::gil_scoped_release release;
        if (offsets.shape(0) <= 65536)
            bad = repeated_lines<uint16_t>(ranges);
        else if (offsets.shape(0) - 1 <= UINT32_MAX) {
            if (sparse && sdim_native::isa_supported(sdim_native::Isa::avx2))
                bad = repeated_lines<uint32_t, short_rows, true>(ranges);
            else
                bad = repeated_lines<uint32_t, short_rows>(ranges);
        } else
            bad = repeated_lines<uint64_t>(ranges);
    }
    return sdim_native::numpy_array(std::move(bad));
}

void xor_xdem_masks(PackedRows det, PackedRows obs, int nd, GivenIds hits, GivenIds offsets,
                    LineMasks masks) {
    const size_t d = det.shape(1), o = obs.shape(1);
    if (nd < 0 || nd > 64 || d != static_cast<size_t>((nd + 7) / 8) || o > 8 ||
        det.shape(0) != obs.shape(0) || offsets.shape(0) != masks.shape(0) + 1 ||
        reinterpret_cast<uintptr_t>(masks.data()) % alignof(uint64_t))
        throw nb::value_error("inconsistent XDEM mask arrays");
    const XdemRanges ranges{hits, offsets, det.shape(0)};
    const uint64_t low = nd == 64 ? UINT64_MAX : (uint64_t{1} << nd) - 1;
    nb::gil_scoped_release release;
    ranges.each([&](size_t line, size_t start, size_t end) {
        uint64_t bits = masks.data()[line] & low;
        const uint64_t logical = nd == 64 ? 0 : masks.data()[line] >> nd;
        if (d == 3) {
            // A three-byte row has no aligned word view. Visit the shot just once.
            for (size_t j = start; j < end; ++j) {
                auto* row = det.data() + 3 * ranges.shot(j);
                row[0] ^= static_cast<uint8_t>(bits);
                row[1] ^= static_cast<uint8_t>(bits >> 8);
                row[2] ^= static_cast<uint8_t>(bits >> 16);
            }
        } else {
            for (size_t i = 0; i < d; ++i, bits >>= 8)
                if (const auto byte = static_cast<uint8_t>(bits))
                    for (size_t j = start; j < end; ++j) det.data()[d * ranges.shot(j) + i] ^= byte;
        }
        for (size_t i = 0; i < o; ++i)
            if (const auto byte = static_cast<uint8_t>(logical >> (8 * i)))
                for (size_t j = start; j < end; ++j) obs.data()[o * ranges.shot(j) + i] ^= byte;
    });
}

// Validate the live hit and target columns before writing, so malformed
// or aliased inputs remain available to the original bounds-checked writer.
bool live_xdem_output(const PackedRows& out, const GivenIds& hits, const GivenIds& offsets,
                      const GivenIds& ptr, const GivenIds& idx) {
    if (out.shape(1) && out.shape(0) > SIZE_MAX / out.shape(1)) return false;
    const auto safe = [&](const GivenIds& a) {
        // XdemRanges checks alignment even for a zero-length hit array.
        return reinterpret_cast<uintptr_t>(a.data()) % alignof(int64_t) == 0 &&
               a.shape(0) <= SIZE_MAX / sizeof(int64_t) && (!a.shape(0) || XdemRanges::separate(out, a));
    };
    return safe(hits) && safe(offsets) && safe(ptr) && safe(idx);
}

// Whether two nonnegative offset columns start at zero, never decrease and end at the sizes of
// what they index. The high bit of an unsigned difference of two nonnegative int64 is set for a decrease.
bool live_xdem_offsets(const GivenIds& hits, const GivenIds& offsets, const GivenIds& ptr,
                       const GivenIds& idx) {
    const size_t count = offsets.shape(0);
    if (!count || count != ptr.shape(0)) return false;
    const int64_t* f = offsets.data();
    const int64_t* t = ptr.data();
    if (f[0] || t[0] || static_cast<uint64_t>(f[count - 1]) != hits.shape(0) ||
        static_cast<uint64_t>(t[count - 1]) != idx.shape(0)) return false;
    uint64_t bad = 0;
    for (size_t i = 1; i < count; ++i) {
        const auto a = static_cast<uint64_t>(f[i]), b = static_cast<uint64_t>(t[i]);
        bad |= a | b | (a - static_cast<uint64_t>(f[i - 1])) | (b - static_cast<uint64_t>(t[i - 1]));
    }
    return !(bad >> 63);
}

// Whether every value is in [0, limit), for a limit below 2^63, without a branch for each value.
bool live_xdem_below(const GivenIds& values, uint64_t limit) {
    const size_t n = values.shape(0);
    if (!n) return true;
    if (!limit || limit >> 63) return false;
    const int64_t* value = values.data();
    uint64_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto v = static_cast<uint64_t>(value[i]);
        bad |= v | (limit - 1 - v);
    }
    return !(bad >> 63);
}

// The same check where most lines did not fire, or where a wide line that did not fire can be most of
// the file. It reads the targets of the lines that fired and no others, and lists these lines in `fired`.
template <bool avx2>
bool live_fired_columns(size_t shots, size_t width, const GivenIds& hits, const GivenIds& offsets,
                        const GivenIds& ptr, const GivenIds& idx, std::vector<size_t>* fired) {
    if (!live_xdem_offsets(hits, offsets, ptr, idx) || !live_xdem_below(hits, shots)) return false;
    const int64_t* const t = ptr.data();
    const int64_t* const targets = idx.data();
    const size_t size = idx.shape(0);
    bool valid = true;
    const XdemRanges ranges{hits, offsets, shots};
    ranges.each<1, avx2>([&](size_t line, size_t, size_t) {
        const auto lo = static_cast<uint64_t>(t[line]), hi = static_cast<uint64_t>(t[line + 1]);
        if (lo > hi || hi > size) {
            valid = false;
            return;
        }
        for (size_t k = lo; k < hi; ++k)
            if (static_cast<uint64_t>(targets[k]) >= width) valid = false;
        if (fired) fired->push_back(line);
    });
    return valid;
}

// Like the fallback, accept a wrong target of a line that did not fire. `fired` becomes the list of the lines
// that fired if they are few, so that the writer need not look for them again.
bool live_xdem_columns(XdemRanges& ranges, std::vector<size_t>& fired, size_t width, const GivenIds& ptr,
                       const GivenIds& idx, bool avx2) {
    const GivenIds &hits = ranges.hits, &offsets = ranges.offsets;
    const size_t count = offsets.shape(0), shots = ranges.shots;
    const bool few = hits.shape(0) < count / 8;
    // Where many lines fired, lines with few targets are read together first.
    if (!avx2 && !few && idx.shape(0) / 4 <= count && live_xdem_offsets(hits, offsets, ptr, idx) &&
        live_xdem_below(hits, shots) && live_xdem_below(idx, width))
        return true;
    auto* const list = few ? &fired : nullptr;
    if (!(avx2 ? live_fired_columns<true> : live_fired_columns<false>)(shots, width, hits, offsets, ptr, idx, list))
        return false;
    ranges.fired = list;
    return true;
}

// Dense rows combine detector and observable columns. Consume the live
// hits, including redraws, without building a plan or touching the RNG.
bool xor_xdem_dense(PackedRows out, GivenIds hits, GivenIds offsets,
                    GivenIds ptr, GivenIds idx, bool sparse) {
    const size_t shots = out.shape(0), width = out.shape(1);
    if (!live_xdem_output(out, hits, offsets, ptr, idx)) return false;
    XdemRanges ranges{hits, offsets, shots};
    std::vector<size_t> fired;
    sparse = sparse && sdim_native::isa_supported(sdim_native::Isa::avx2);
    nb::gil_scoped_release release;
    if (!live_xdem_columns(ranges, fired, width, ptr, idx, sparse)) return false;
    uint8_t* const rows = out.data();
    const int64_t* const targets = idx.data();
    const int64_t* const starts = ptr.data();
    const int64_t* const shot_of = hits.data();
    const size_t size = idx.shape(0);
    // As in the packed kernel, check each live address even with the GIL
    // released. A concurrent edit must never become an unchecked access.
    const auto write = [=](size_t line, size_t start, size_t end) {
        const auto lo = static_cast<uint64_t>(starts[line]);
        const auto hi = static_cast<uint64_t>(starts[line + 1]);
        if (lo > hi || hi > size) throw nb::value_error("invalid XDEM target range");
        if (lo == hi) return;
        for (size_t j = start; j < end; ++j) {
            const auto s = static_cast<uint64_t>(shot_of[j]);
            if (s >= shots) throw nb::index_error("XDEM shot out of bounds");
            auto* row = rows + width * s;
            for (size_t k = lo; k < hi; ++k) {
                const auto t = static_cast<uint64_t>(targets[k]);
                if (t >= width) throw nb::index_error("XDEM target out of bounds");
                row[t] ^= 1;
            }
        }
    };
    if (sparse) ranges.each<1, true>(write);
    else ranges.each(write);
    return true;
}

template <bool sparse>
void write_xdem_ranges(PackedRows det, PackedRows obs, size_t nd, GivenIds hits, GivenIds offsets,
                     GivenIds ptr, GivenIds idx, uint64_t width,
                     const std::vector<size_t>* fired = nullptr) {
    const size_t d = det.shape(1), o = obs.shape(1);
    if (d != nd / 8 + (nd % 8 != 0) || det.shape(0) != obs.shape(0) || ptr.shape(0) != offsets.shape(0) ||
        !ptr.shape(0) || reinterpret_cast<uintptr_t>(ptr.data()) % alignof(int64_t) ||
        reinterpret_cast<uintptr_t>(idx.data()) % alignof(int64_t) || ptr.data()[0] != 0 ||
        static_cast<uint64_t>(ptr.data()[ptr.shape(0) - 1]) != idx.shape(0))
        throw nb::value_error("inconsistent XDEM target arrays");
    const XdemRanges ranges{hits, offsets, det.shape(0), fired};
    if constexpr (sparse) {
        // Look ahead only when a store cannot change a later offset.
        if (!XdemRanges::separate(det, offsets) || !XdemRanges::separate(obs, offsets) ||
            !XdemRanges::separate(det, hits) || !XdemRanges::separate(obs, hits) ||
            !sdim_native::isa_supported(sdim_native::Isa::avx2))
            return write_xdem_ranges<false>(det, obs, nd, hits, offsets, ptr, idx, width, fired);
    }
    const bool can_preload = sparse && XdemRanges::separate(det, idx) && XdemRanges::separate(obs, idx);
    // Group only dense, multi-shot rows with disjoint inputs. A caller may
    // alias output with metadata, in which case every load stays in order.
    const auto separate = [&](const PackedRows& rows) {
        return XdemRanges::separate(rows, hits) && XdemRanges::separate(rows, offsets) &&
               XdemRanges::separate(rows, ptr) && XdemRanges::separate(rows, idx);
    };
    const bool dense = !sparse && ranges.shots > 1 && offsets.shape(0) > 65536 &&
                       hits.shape(0) > (offsets.shape(0) - 1) / 2 && separate(det) && separate(obs);
    // Byte stores may alias the array headers, so the loops use copies of the addresses.
    uint8_t* const dets = det.data();
    uint8_t* const logicals = obs.data();
    const int64_t* const targets = idx.data();
    const int64_t* const starts = ptr.data();
    const int64_t* const shot_of = hits.data();
    const size_t size = idx.shape(0), shots = det.shape(0);
    const auto shot = [=](size_t j) {
        const auto s = static_cast<uint64_t>(shot_of[j]);
        if (s >= shots) throw nb::index_error("XDEM shot out of bounds");
        return static_cast<size_t>(s);
    };
    nb::gil_scoped_release release;
    ranges.each<1, sparse>([=](size_t line, size_t start, size_t end) {
        const auto lo = static_cast<uint64_t>(starts[line]);
        const auto hi = static_cast<uint64_t>(starts[line + 1]);
        if (lo > hi || hi > size) throw nb::value_error("invalid XDEM target range");
        if constexpr (sparse) {
            if (end - start == 1 && can_preload && 2 <= hi - lo && hi - lo <= 4) {
                // A two- or three-target row repeats one or both interior loads.
                // Mask those updates off instead of predicting the row length.
                const uint64_t a = targets[lo], b = targets[lo + 1];
                const uint64_t c = targets[hi - 2], e = targets[hi - 1];
                if ((a < nd) & (b < nd) & (c < nd) & (e < nd)) {
                    auto* row = dets + d * shot(start);
                    row[a >> 3] ^= static_cast<uint8_t>(1u << (a & 7));
                    row[b >> 3] ^= static_cast<uint8_t>(unsigned(hi - lo >= 3) << (b & 7));
                    row[c >> 3] ^= static_cast<uint8_t>(unsigned(hi - lo == 4) << (c & 7));
                    row[e >> 3] ^= static_cast<uint8_t>(1u << (e & 7));
                    return;
                }
            }
        }
        // Most detector pairs share a shot row. Load the hit and compute the row address only once.
        if (hi - lo == 2) {
            const auto x = static_cast<uint64_t>(targets[lo]);
            const auto y = static_cast<uint64_t>(targets[lo + 1]);
            if (x < nd && y < nd) {
                for (size_t j = start; j < end; ++j) {
                    auto* row = dets + d * shot(j);
                    row[x >> 3] ^= static_cast<uint8_t>(1u << (x & 7));
                    row[y >> 3] ^= static_cast<uint8_t>(1u << (y & 7));
                }
                return;
            }
        }
        if constexpr (!sparse) {
            constexpr size_t capacity = 32;
            if (dense && 3 <= hi - lo && hi - lo <= 4 && end - start <= capacity) {
                const uint64_t a = targets[lo], b = targets[lo + 1];
                const uint64_t c = targets[lo + 2], e = targets[hi - 1];
                if ((a < nd) & (b < nd) & (c < nd) & (e < nd)) {
                    const auto rest = [&](uint8_t* row) {
                        row[b >> 3] ^= static_cast<uint8_t>(1u << (b & 7));
                        row[c >> 3] ^= static_cast<uint8_t>(1u << (c & 7));
                        if (hi - lo == 4) row[e >> 3] ^= static_cast<uint8_t>(1u << (e & 7));
                    };
                    // Check shots while applying the first target, in the original
                    // order. A bad shot leaves exactly that target's valid prefix.
                    const auto first = [&](size_t j) {
                        auto* row = dets + d * shot(j);
                        row[a >> 3] ^= static_cast<uint8_t>(1u << (a & 7));
                        return row;
                    };
                    if (end - start == 1) {
                        rest(first(start));
                    } else {
                        std::array<uint8_t*, capacity> rows;
                        for (size_t j = start; j < end; ++j) rows[j - start] = first(j);
                        for (size_t j = 0; j < end - start; ++j) rest(rows[j]);
                    }
                    return;
                }
            }
        }
        if constexpr (sparse) {
            // A row with one firing uses the same detector and observable
            // pointers for every target. Check the first target before the shot.
            if (end - start == 1 && lo < hi && static_cast<uint64_t>(targets[lo]) < nd) {
                const auto s = shot(start);
                auto* row = dets + d * s;
                for (size_t k = lo; k < hi; ++k) {
                    const auto t = static_cast<uint64_t>(targets[k]);
                    if (t < nd) {
                        row[t >> 3] ^= static_cast<uint8_t>(1u << (t & 7));
                    } else {
                        const auto bit = t - nd;
                        if (t >= width || (bit >> 3) >= o) throw nb::index_error("XDEM target out of bounds");
                        logicals[s * o + (bit >> 3)] ^= static_cast<uint8_t>(1u << (bit & 7));
                    }
                }
                return;
            }
        }
        for (size_t k = lo; k < hi; ++k) {
            const auto t = static_cast<uint64_t>(targets[k]);
            const auto bit = t < nd ? t : t - nd;
            const size_t stride = t < nd ? d : o;
            // An edit after preflight must not turn an unused padding bit on.
            if (t >= width || (bit >> 3) >= stride) throw nb::index_error("XDEM target out of bounds");
            auto* rows = t < nd ? dets : logicals;
            const auto mask = static_cast<uint8_t>(1u << (bit & 7));
            for (size_t j = start; j < end; ++j) rows[stride * shot(j) + (bit >> 3)] ^= mask;
        }
    });
}

template <bool sparse>
void xor_xdem_ranges(PackedRows det, PackedRows obs, size_t nd, GivenIds hits, GivenIds offsets,
                     GivenIds ptr, GivenIds idx) {
    // The original entry point only knows the physical observable width.
    write_xdem_ranges<sparse>(det, obs, nd, hits, offsets, ptr, idx, UINT64_MAX);
}

// An editable reader can still hold the original flat columns. Use the
// established split writer only after checking the logical widths, including
// padding in the last byte of each output, and all active target IDs.
bool xor_xdem_full(PackedRows det, PackedRows obs, size_t nd, size_t no, GivenIds hits,
                   GivenIds offsets, GivenIds ptr, GivenIds idx, bool sparse) {
    const size_t shots = det.shape(0);
    if (no > SIZE_MAX - nd || obs.shape(0) != shots ||
        det.shape(1) != nd / 8 + (nd % 8 != 0) || obs.shape(1) != no / 8 + (no % 8 != 0) ||
        !live_xdem_output(det, hits, offsets, ptr, idx) || !live_xdem_output(obs, hits, offsets, ptr, idx))
        return false;
    if (shots && det.shape(1) && obs.shape(1)) {
        const auto d = reinterpret_cast<uintptr_t>(det.data()), o = reinterpret_cast<uintptr_t>(obs.data());
        if (d <= o ? o - d < shots * det.shape(1) : d - o < shots * obs.shape(1)) return false;
    }
    sparse = sparse && sdim_native::isa_supported(sdim_native::Isa::avx2);
    XdemRanges ranges{hits, offsets, shots};
    std::vector<size_t> fired;
    {
        nb::gil_scoped_release release;
        if (!live_xdem_columns(ranges, fired, nd + no, ptr, idx, sparse)) return false;
    }
    if (sparse) write_xdem_ranges<true>(det, obs, nd, hits, offsets, ptr, idx, nd + no, ranges.fired);
    else write_xdem_ranges<false>(det, obs, nd, hits, offsets, ptr, idx, nd + no, ranges.fired);
    return true;
}

}  // namespace

NB_MODULE(_native, m) {
    sdim_native::bind_qubit_sweep(m);
    sdim_native::bind_magic_compile(m);
    sdim_native::bind_worker_wait(m);
    (void)sdim_native::best_isa();       // asks the CPU now, not in the first call of a kernel
    tls_generation_touch = 1;
    m.doc() = "The optional C++ kernels of sdim. Use them through sdim._backend.";
    m.def("plain_xdem", &plain_xdem<false>);
    m.def("compact_xdem", &compact_xdem);
    m.def("plain_xdem_lines", &plain_xdem_lines);
    m.def("plain_dem", [](nb::tuple lines, int nd, int no) { return plain_xdem<true>(lines, nd, no, 0); });
    m.def("xdem_axis", &xdem_axis);
    m.def("xdem_axis_kernel", &xdem_axis_kernel);
    nb::class_<XdemErrorReader>(m, "XdemErrorReader").def(nb::init<>())
        .def("__call__", [](XdemErrorReader& reader, nb::handle line, int nd, int no, int axes) -> nb::object {
            XdemErrorReader::Row row;
            if (!reader.read(line, nd, no, axes, row)) return nb::none();
            return nb::make_tuple(row.p, row.targets, row.x, row.rot, row.late);
        })
        .def("batch", &XdemErrorReader::batch<false>)
        .def("model_batch", &XdemErrorReader::batch<true>)
        .def("compact_batch", [](XdemErrorReader& reader, nb::tuple rows, int nd, int no, int axes,
                                 nb::handle line_type, int64_t base, int64_t offset) {
            return reader.batch(rows, nd, no, axes, line_type, true, base, offset);
        })
        .def("eager_batch", [](XdemErrorReader& reader, nb::tuple rows, int nd, int no, int axes, nb::handle line_type) {
            return reader.batch(rows, nd, no, axes, line_type, false, 0, 0);
        });
    m.def("plain_xdem_masks", &plain_xdem_masks, "targets"_a.noconvert(), "width"_a);
    m.def("xdem_pack_counts", &xdem_pack_counts, "counts"_a.noconvert(), "packed"_a.noconvert());
    m.def("xdem_offsets", &xdem_offsets, "packed"_a.noconvert(), "offsets"_a.noconvert());
    m.def("_xdem_group_lines", &xdem_group_lines, "hits"_a.noconvert(), "offsets"_a.noconvert(), "shots"_a);
    m.attr("_stock_xdem_group_lines") = m.attr("_xdem_group_lines");
    m.def("xdem_repeats", &xdem_repeats<false>, "hits"_a.noconvert(), "offsets"_a.noconvert(), "shots"_a);
    m.def("_xdem_sparse_repeats", &xdem_repeats<true, true>, "hits"_a.noconvert(), "offsets"_a.noconvert(), "shots"_a);
    m.attr("_stock_xdem_repeats") = m.attr("xdem_repeats");
    m.attr("_stock_xdem_sparse_repeats") = m.attr("_xdem_sparse_repeats");
    m.def("xdem_short_repeats", &xdem_repeats<true>, "hits"_a.noconvert(), "offsets"_a.noconvert(), "shots"_a);
    m.def("xor_xdem_masks", &xor_xdem_masks, "det"_a.noconvert(), "obs"_a.noconvert(), "nd"_a,
          "hits"_a.noconvert(), "offsets"_a.noconvert(), "masks"_a.noconvert());
    m.def("_xor_xdem_dense", &xor_xdem_dense, "out"_a.noconvert(), "hits"_a.noconvert(),
          "offsets"_a.noconvert(), "ptr"_a.noconvert(), "idx"_a.noconvert(), "sparse"_a = false);
    m.attr("_stock_xor_xdem_dense") = m.attr("_xor_xdem_dense");
    m.def("_xor_xdem_full", &xor_xdem_full, "det"_a.noconvert(), "obs"_a.noconvert(), "nd"_a, "no"_a,
          "hits"_a.noconvert(), "offsets"_a.noconvert(), "ptr"_a.noconvert(), "idx"_a.noconvert(),
          "sparse"_a = false);
    m.attr("_stock_xor_xdem_full") = m.attr("_xor_xdem_full");
    // Preserve the strict writer above. Only the guarded reader asks
    // whether the binding accepts these exact arrays, before any writes.
    m.def("_try_xor_xdem_full", &xor_xdem_full, "det"_a.noconvert(), "obs"_a.noconvert(), "nd"_a, "no"_a,
          "hits"_a.noconvert(), "offsets"_a.noconvert(), "ptr"_a.noconvert(), "idx"_a.noconvert(), "sparse"_a);
    m.def("_try_xor_xdem_full", [](nb::handle, nb::handle, nb::handle, nb::handle, nb::handle,
                                   nb::handle, nb::handle, nb::handle, nb::handle) { return false; });
    m.attr("_stock_try_xor_xdem_full") = m.attr("_try_xor_xdem_full");
    m.def("xor_xdem_ranges", &xor_xdem_ranges<false>, "det"_a.noconvert(), "obs"_a.noconvert(), "nd"_a,
          "hits"_a.noconvert(), "offsets"_a.noconvert(), "ptr"_a.noconvert(), "idx"_a.noconvert());
    m.def("_xor_xdem_sparse", &xor_xdem_ranges<true>, "det"_a.noconvert(), "obs"_a.noconvert(), "nd"_a,
          "hits"_a.noconvert(), "offsets"_a.noconvert(), "ptr"_a.noconvert(), "idx"_a.noconvert());
    m.attr("_stock_xor_xdem_ranges") = m.attr("xor_xdem_ranges");
    m.attr("_stock_xor_xdem_sparse") = m.attr("_xor_xdem_sparse");
    sdim_native::bind_tableau_run(m);
    sdim_native::bind_reference_model(m);
    sdim_native::bind_compile(m);
    sdim_native::bind_dem_build(m);
    sdim_native::bind_dem_core(m);
    sdim_native::bind_frame_prep(m);
    sdim_native::bind_first_call(m);
    sdim_native::bind_circuit_append(m);
    sdim_native::bind_clifford_string(m);
    sdim_native::bind_matmul_mod(m);
    sdim_native::bind_pauli_bits(m);
    sdim_native::bind_pauli_string(m);
    sdim_native::bind_circuit_store(m);
    sdim_native::bind_circuit_loops(m);
    sdim_native::bind_state_echelon(m);
    sdim_native::bind_store_detectors(m);
    sdim_native::bind_loop_prep(m);
    sdim_native::bind_dem_fused(m);
    sdim_native::bind_dem_tables(m);
    sdim_native::bind_dem_sampler(m);
    sdim_native::bind_frame_fused(m);
    sdim_native::bind_frame_detectors(m);
    sdim_native::bind_frame_packed_setup(m);
    sdim_native::bind_frame_packed_out(m);
    sdim_native::bind_cache_checks(m);
    sdim_native::bind_store_checks(m);
    sdim_native::bind_observable_indices(m);
    sdim_native::bind_fault_checks(m);
    sdim_native::bind_dem_edges(m);
    sdim_native::bind_graphlike_split(m);
    sdim_native::bind_correlated_match(m);
    sdim_native::bind_frame_first(m);
    sdim_native::bind_decode_growth(m);
    sdim_native::bind_decode_lift(m);
    sdim_native::bind_dem_fast(m);
    sdim_native::bind_decode_match(m);
    sdim_native::bind_decode_match_folded(m);
    sdim_native::bind_match_reach(m);
    sdim_native::bind_tie_events(m);
    sdim_native::bind_decode_presolve(m);
    sdim_native::bind_decode_tables(m);
    sdim_native::bind_phase_space(m);
    sdim_native::bind_pauli_digits(m);
    sdim_native::bind_pauli_run(m);
    sdim_native::bind_pauli_rows(m);
    sdim_native::bind_pauli_store(m);
    sdim_native::bind_pauli_tiles(m);
    sdim_native::bind_symbol_run(m);
    sdim_native::bind_prime_power_frame(m);
    sdim_native::bind_symbol_shots(m);
    sdim_native::bind_feedback_rewrite(m);
    sdim_native::bind_tableau_algebra(m);
    sdim_native::bind_state_values(m);
    sdim_native::bind_output_pool(m);
    sdim_native::bind_text_write(m);
    sdim_native::bind_loop_text(m);
    sdim_native::bind_stim_write(m);
    sdim_native::bind_periods(m);
    sdim_native::bind_text_read(m);
    sdim_native::bind_dem_text_read(m);
    sdim_native::bind_stim_read(m);
    sdim_native::bind_frame_kernel(m);
    sdim_native::bind_fault_count(m);
    sdim_native::bind_chp_text(m);
    sdim_native::bind_tableau_gates(m);
    sdim_native::bind_flip_simulator(m);

    sdim_native::bind_frame_events(m);
    sdim_native::bind_poisson_rows(m);
    sdim_native::bind_poisson_build(m);
    sdim_native::bind_poisson_rate(m);
    sdim_native::bind_frame_forward(m);
    sdim_native::bind_poisson_new(m);
    sdim_native::bind_frame_small(m);
    sdim_native::bind_circuit_core(m);
    sdim_native::bind_kept_rows(m);
    sdim_native::bind_record_relations(m);
    sdim_native::bind_power_relations(m);
    sdim_native::bind_record_rows(m);
    sdim_native::bind_core_records(m);
    sdim_native::bind_text_shot(m);
    sdim_native::bind_fixed_detectors(m);
    sdim_native::bind_noise_rates(m);
    sdim_native::bind_first_row(m);
    sdim_native::bind_next_records(m);
    sdim_native::bind_m2d(m);
    sdim_native::bind_shot_text(m);
    sdim_native::bind_poisson_sparse(m);
    sdim_native::bind_gpu_out(m);
    sdim_native::bind_sample_decode(m);
    sdim_native::bind_poisson_marks(m);
    sdim_native::bind_loop_rows(m);
    sdim_native::bind_poisson_fired(m);

    bind_dense_rows<uint8_t>(m);
    bind_dense_rows<uint16_t>(m);
    bind_dense_rows<uint32_t>(m);
    bind_dense_rows<int64_t>(m);
    register_dem_walk(m);
    register_xdem_read(m);
    sdim_native::register_xdem_one(m);
    sdim_native::register_xdem_shots(m);
    sdim_native::register_magic_shots(m);
    sdim_state::register_magic_order(m);
    sdim_state::register_magic_state(m);
    register_xdem_write(m);
    register_dem_chain(m);

    m.def("best_isa", [] { return std::string(sdim_native::isa_name(sdim_native::best_isa())); },
          "The instruction set the kernels use by default on this CPU.");
    // best_isa, or None if SDIM_NATIVE_ISA is set. os.environ writes the variables of the process, and reading them here is faster.
    m.def("default_isa", []() -> nb::object {
        sdim_native::VariableRoom room;
        if (sdim_native::environment_variable("SDIM_NATIVE_ISA", room) != nullptr) return nb::none();
        const std::string_view name = sdim_native::isa_name(sdim_native::best_isa());
        return nb::str(name.data(), name.size());
    });

    m.def("supported_isas", [] {
        std::vector<std::string> out;
        for (auto isa : sdim_native::supported_isas()) {
            out.emplace_back(sdim_native::isa_name(isa));
        }
        return out;
    }, "Every instruction set this build and this CPU support, scalar first.");

    m.def("x86_isas_from_cpuid", [](uint32_t max_leaf, uint32_t leaf1_ecx, uint32_t leaf1_edx, uint32_t leaf7_ebx,
                                    uint32_t max_ext_leaf, uint32_t ext1_ecx, uint64_t xcr0, bool os_zmm) {
        const sdim_native::X86Words w{max_leaf, leaf1_ecx, leaf1_edx, leaf7_ebx, max_ext_leaf, ext1_ecx, xcr0, os_zmm};
        std::vector<std::string> out;
        for (auto isa : sdim_native::x86_isas(w)) out.emplace_back(sdim_native::isa_name(isa));
        return out;
    }, "max_leaf"_a, "leaf1_ecx"_a, "leaf1_edx"_a, "leaf7_ebx"_a, "max_ext_leaf"_a, "ext1_ecx"_a, "xcr0"_a, "os_zmm"_a,
       "The x86-64 instruction sets that supported_isas() would list (after scalar) for a CPU with these CPUID "
       "words and XCR0, on any machine. For tests.");

    m.def("chain_kernel_from_cpuid", [](const std::string& isa, uint32_t max_leaf, uint32_t leaf1_ecx,
                                        uint32_t leaf1_edx, uint32_t leaf7_ebx, uint32_t max_ext_leaf,
                                        uint32_t ext1_ecx, uint64_t xcr0, bool os_zmm) {
        const sdim_native::X86Words w{max_leaf, leaf1_ecx, leaf1_edx, leaf7_ebx, max_ext_leaf, ext1_ecx, xcr0, os_zmm};
        return std::string(sdim_native::isa_name(sdim_native::x86_bmi_kernel(isa, w)));
    }, "isa"_a, "max_leaf"_a, "leaf1_ecx"_a, "leaf1_edx"_a, "leaf7_ebx"_a, "max_ext_leaf"_a, "ext1_ecx"_a, "xcr0"_a,
       "os_zmm"_a,
       "The kernel (\"scalar\", \"avx2\" or \"avx512\") that chain_walk runs for `isa` on an x86-64 CPU with these "
       "CPUID words and XCR0, on any machine. For tests.");

    m.def("x86_fast_pext_from_cpuid", [](uint32_t max_leaf, uint32_t leaf1_eax, uint32_t leaf7_ebx, uint32_t max_ext_leaf,
                                         uint32_t ext1_ecx, bool amd) {
        sdim_native::X86Words w;
        w.max_leaf = max_leaf, w.leaf1_eax = leaf1_eax, w.leaf7_ebx = leaf7_ebx, w.max_ext_leaf = max_ext_leaf;
        w.ext1_ecx = ext1_ecx, w.amd = amd;
        return sdim_native::x86_fast_pext(w);
    }, "max_leaf"_a, "leaf1_eax"_a, "leaf7_ebx"_a, "max_ext_leaf"_a, "ext1_ecx"_a, "amd"_a,
       "Whether kernels use PEXT and PDEP on a CPU with these CPUID words, on any machine. For tests.");
    m.def("has_fast_pext", &sdim_native::has_fast_pext, "Whether they do on this CPU.");

    // The arrays as they are given, since copies of two that overlap would not.
    using GivenY = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, sdim_native::as_given>;
    using GivenX = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu, sdim_native::as_given>;
    m.def("axpy_mod", [](GivenY y, GivenX x, int64_t c, int64_t q, const std::string& isa) {
        if (q < 2 || q >= (int64_t{1} << 31)) {
            throw nb::value_error("q must be in 2 .. 2**31 - 1");
        }
        if (c < 0 || c >= q) {
            throw nb::value_error("c must be in [0, q)");
        }
        if (x.shape(0) != y.shape(0)) {
            throw nb::value_error("x and y must have the same length");
        }
        sdim_native::Isa chosen = resolve_isa(isa);
        int64_t* py = y.data();
        const int64_t* px = x.data();
        std::size_t n = y.shape(0);
        // The SIMD loops read a block of x before they write the block of y, so x and y must be
        // the same array or not overlap (sdim._backend copies x otherwise).
        const auto ax = reinterpret_cast<std::uintptr_t>(px), ay = reinterpret_cast<std::uintptr_t>(py);
        const std::uintptr_t bytes = n * sizeof(int64_t);
        if (ax != ay && n > 0 && ax < ay + bytes && ay < ax + bytes) {
            throw nb::value_error("x and y overlap without being the same array; pass a copy of x");
        }
        sdim_native::AlignedCopy own_y, own_x;      // y gets its values back when own_y goes, also after an error
        const std::size_t step = sizeof(int64_t);
        if (sdim_native::AlignedCopy::needed(py, step)) [[unlikely]] {
            if (!own_y.take(py, step, 1, &n, &step, true)) throw std::bad_alloc();
            py = static_cast<int64_t*>(own_y.data());
        }
        if (sdim_native::AlignedCopy::needed(px, step)) [[unlikely]] {
            if (!own_x.take(const_cast<int64_t*>(px), step, 1, &n, &step, false)) throw std::bad_alloc();
            px = static_cast<const int64_t*>(own_x.data());
        }
        unsigned bad;
        {
            nb::gil_scoped_release release;
            bad = sdim_native::axpy_mod(py, px, n, static_cast<uint64_t>(c), static_cast<uint64_t>(q), chosen);
        }
        if (bad & sdim_native::kBadY) {
            throw nb::value_error("every entry of y must be in [0, q)");
        }
        if (bad & sdim_native::kBadX) {
            throw nb::value_error("every entry of x must be in [0, q)");
        }
    }, "y"_a.noconvert(), "x"_a.noconvert(), "c"_a, "q"_a, "isa"_a = "auto",
       "y[i] = (y[i] + c * x[i]) mod q in place. Every entry of x and y must be in [0, q): the check "
       "runs in the same pass, and a ValueError leaves y with unspecified values. x and y are the "
       "same array or do not overlap.");

    m.def("instruction_fields", [](nb::handle operations, Int64Vector gid, Int64Vector qudit, Int64Vector target,
                                   BoolVector qudit_none, BoolVector target_none) {
        const auto count = gid.shape(0);
        if (qudit.shape(0) != count || target.shape(0) != count || qudit_none.shape(0) != count ||
            target_none.shape(0) != count)
            throw nb::value_error("the output arrays must have the same length");
        return read_instruction_fields(operations, gid.data(), qudit.data(), target.data(), qudit_none.data(),
                                       target_none.data(), count);
    }, "operations"_a, "gate_id"_a.noconvert(), "qudit"_a.noconvert(), "target"_a.noconvert(),
       "qudit_none"_a.noconvert(), "target_none"_a.noconvert(),
       "Reads gate_id, qudit_index and target_index of every object of the list `operations` into "
       "the arrays, with None as True in the masks (and 0 in the values). Returns False, with the "
       "arrays unspecified, unless `operations` is a list as long as the arrays, every gate_id is a "
       "Python int and every index a Python int or None, all within int64; bools, int subclasses "
       "and attributes that raise give False too.");

    m.def("fill_sample_pack", &fill_sample_pack<int64_t>, "order"_a.noconvert(), "n_gens"_a.noconvert(),
          "sizes"_a.noconvert(), "ent_tgt"_a.noconvert(), "ent_val"_a.noconvert(), "gen_ptr"_a.noconvert(),
          "ent_ptr"_a.noconvert(), "block_off"_a.noconvert(), "mech_table"_a.noconvert().none(),
          "pack"_a.noconvert(),
          "Writes the blocks of sdim.dem._sample_plan into pack (int64 or int32): for the k-th mechanism m "
          "of order, from block_off[k], -(mech_table[m] + 1) for a table mechanism and n_gens[m] otherwise, "
          "then for each generator g its size followed by its (target, value) pairs. Returns False, with "
          "pack partly written, when an index or a block size is inconsistent.");
    m.def("fill_sample_pack", &fill_sample_pack<int32_t>, "order"_a.noconvert(), "n_gens"_a.noconvert(),
          "sizes"_a.noconvert(), "ent_tgt"_a.noconvert(), "ent_val"_a.noconvert(), "gen_ptr"_a.noconvert(),
          "ent_ptr"_a.noconvert(), "block_off"_a.noconvert(), "mech_table"_a.noconvert().none(),
          "pack"_a.noconvert());

    m.def("line_groups", &line_groups, "cptr"_a.noconvert(), "ctgt"_a.noconvert(), "cval"_a.noconvert(),
          "out"_a.noconvert(),
          "Numbers the lines (entries cptr[i]:cptr[i + 1] of ctgt / cval) in out: two lines get the same "
          "number when their entries are equal, and the numbers are 0, 1, ... in order of first "
          "appearance. Returns the number of groups, or -1 (out unspecified) when cptr is not a "
          "non-decreasing list of offsets within the entries or the lengths do not match.");

    m.def("make_instructions", &make_instructions, "cls"_a, "gate_data"_a, "gate_name"_a, "controls"_a,
          "targets"_a.none(), "gate_id"_a, "name"_a, "params"_a,
          "A list of len(controls) new instances of `cls`, each made by cls.__new__(cls) and given the "
          "attributes gate_data, gate_name, qudit_index (controls[i]), target_index (targets[i], or None "
          "when targets is None), gate_id, name and params in that order. None, with nothing made, "
          "unless cls is a type and controls (and targets) are lists or tuples of the same length.");

    m.def("flat_generators", &flat_generators, "mechanisms"_a,
          "(n_gens, sizes, targets, values) as int64 arrays for a list of mechanisms whose `generators` "
          "are lists of plain dicts from Python ints to Python ints, all within int64: the number of "
          "generators of each mechanism, the size of each generator, and the keys and values of every "
          "generator in dict order. None for anything else.");
}
